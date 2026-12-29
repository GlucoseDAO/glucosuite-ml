# /// script
# requires-python = ">=3.11"
# dependencies = ["python-dotenv>=1.0", "numpy>=2.0", "pandas>=2.2", "xlrd>=2.0", "python-calamine"]
# ///
"""An OpenRouter vision model on a whole food dataset no model of ours trained on (the owner's major rule).

    uv run --script scripts/rm13_vlm_unseen.py --dataset {dfood-tj,acetada,danish-carbs,danish-carbs-ref} --root DIR --model qwen/qwen4-35b-a3b \
        --cache DIR --out OUT_DIR [--parallel 8] [--limit N] [--per-group K] [--sample N] [--group REGEX] [--seed 0]

`--dfood DIR` is the older spelling of `--dataset dfood-tj --root DIR`. The dataset is read by
`score_food_onnx_unseen.py`'s own loader, so the photos kept and the truths are the ones the exported models are
scored on, and `predictions.csv` (id, one truth column per target, `pred_<target>`) goes straight into
`food_paired_compare.py`. Mass is scored where the dataset gives it (ACETADA does, DFood-TJ does not).

The same prompt, call and parsing as `food_photo_eval.py`'s `or:` estimator (the key from OPENROUTER_API_KEY or the
clone's git-ignored `.env`, never printed). Each answer is cached as `CACHE/<image id>.or_<model>.txt` with its USAGE
line, so a rerun asks only what is missing; a failed call is left uncached and counted. Scored as
`score_food_onnx_unseen.py` scores the exported food models, so the rows sit side by side: per output (carbs, protein,
fat, kcal) the MAE with a 95 % interval over photos, the error of guessing this dataset's own mean, the bias and the
median ratio of answer to truth; a photo whose answer has no number for an output is left out of that output and
counted. The spend is the sum of the USAGE costs. Written to OUT_DIR: `scores.json`, `predictions.csv`.

A set too large to ask whole is drawn from, seeded, before any call: `--per-group K` keeps K photos of each group
(a row's `group`, else the first group of `--group REGEX` matched in its id, else the id), `--sample N` then keeps N
photos. The draw is made on the ids in sorted order, so two views of a set with the same ids (ECUSTFD's top and side)
draw the same pairs, and a rerun draws the same photos and asks only what is not cached. `scores.json` records it.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from food_photo_eval import answer, openrouter, openrouter_key, safe  # noqa: E402
from score_food_onnx_unseen import LOADERS  # noqa: E402

# target -> the key in the model's JSON answer
FIELDS = {"mass": "mass_g", "kcal": "kcal", "carbs": "carbs_g", "protein": "protein_g", "fat": "fat_g"}


def summarise(pred: np.ndarray, truth: np.ndarray, draws: int = 2000, seed: int = 7) -> dict:
    err = pred - truth
    rng = np.random.default_rng(seed)
    boot = np.abs(err)[rng.integers(0, len(err), (draws, len(err)))].mean(1)
    ok = truth > 0
    return {"photos": int(len(err)), "mae": float(np.abs(err).mean()), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "own_mean_guess_mae": float(np.abs(truth - truth.mean()).mean()),
            "bias": float(err.mean()), "median_ratio": float(np.median(pred[ok] / truth[ok])) if ok.any() else None}


def choose(rows: list[dict], per_group: int | None = None, sample: int | None = None, group: str = "",
           seed: int = 0) -> list[dict]:
    """A seeded draw of the rows, made on the ids in sorted order: K per group, then N in all; rows kept in id order."""
    pattern = re.compile(group) if group else None

    def key(r: dict) -> str:
        if r.get("group") not in (None, ""):
            return str(r["group"])
        m = pattern.search(str(r["id"])) if pattern else None
        return m.group(1) if m else str(r["id"])

    ordered = sorted(rows, key=lambda r: str(r["id"]))
    rng = random.Random(seed)
    if per_group is not None:
        by: dict[str, list[dict]] = {}
        for r in ordered:
            by.setdefault(key(r), []).append(r)
        ordered = sorted((r for g in sorted(by) for r in rng.sample(by[g], min(per_group, len(by[g])))),
                         key=lambda r: str(r["id"]))
    if sample is not None and sample < len(ordered):
        ordered = sorted(rng.sample(ordered, sample), key=lambda r: str(r["id"]))
    return ordered


def cost(text: str) -> float:
    for line in text.splitlines():
        if line.startswith("USAGE "):
            try:
                return float(json.loads(line[6:]).get("cost") or 0.0)
            except (json.JSONDecodeError, TypeError, ValueError):
                return 0.0
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", choices=sorted(LOADERS))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--dfood", type=Path, help="the older spelling of --dataset dfood-tj --root DIR")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--per-group", type=int, help="ask K photos of each group, drawn with --seed")
    parser.add_argument("--sample", type=int, help="ask N photos, drawn with --seed (after --per-group)")
    parser.add_argument("--group", default="", help="regular expression whose first group, matched in a row's id, "
                        "names its group where the row has none (ECUSTFD: '^([a-z_]+\\d{3})')")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cached-only", action="store_true", help="ask nothing; score the cached answers alone")
    args = parser.parse_args()
    if args.dfood:
        args.dataset, args.root = "dfood-tj", args.dfood
    if not (args.dataset and args.root):
        parser.error("give --dataset and --root (or --dfood)")
    load, label = LOADERS[args.dataset]
    rows, notes = load(args.root)
    if args.limit:
        rows = rows[: args.limit]
    whole = len(rows)
    if args.per_group is not None or args.sample is not None:
        rows = choose(rows, args.per_group, args.sample, args.group, args.seed)
        notes = {**notes, "drawn": {"from": whole, "per_group": args.per_group, "sample": args.sample,
                                    "group": args.group, "seed": args.seed, "photos": len(rows)}}
    targets = [t for t in FIELDS if all(t in r for r in rows)]  # a NaN truth leaves that photo out of that target
    args.cache.mkdir(parents=True, exist_ok=True)
    name = safe(f"or:{args.model}")
    path = {str(r["id"]): args.cache / f"{safe(str(r['id']))}.{name}.txt" for r in rows}
    photo = {str(r["id"]): r["path"] for r in rows}
    todo = [i for i, p in path.items() if not p.exists()]
    not_cached = len(todo) if args.cached_only else 0
    if args.cached_only:
        todo = []
    key = openrouter_key() if todo else ""
    failed = []

    def call(i):
        try:
            path[i].write_text(openrouter(args.model, photo[i], key))
        except Exception as error:  # left uncached, so a rerun asks again
            failed.append((i, type(error).__name__))

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(call, todo))
    texts = {i: p.read_text() for i, p in path.items() if p.exists()}
    got = {i: answer(t) or {} for i, t in texts.items()}
    scores = {"model": args.model, "dataset": label, "photos": len(rows), "answered": len(texts),
              "failed_calls": len(failed), "not_cached": not_cached, "failed_by_kind": dict(sorted(
                  {k: sum(1 for _, e in failed if e == k) for _, k in failed}.items())),
              "spend_usd": round(sum(cost(t) for t in texts.values()), 4), **notes}
    for t in targets:
        known = [r for r in rows if np.isfinite(float(r[t]))]
        keep = [r for r in known if isinstance(got.get(str(r["id"]), {}).get(FIELDS[t]), (int, float))]
        pred = np.array([float(got[str(r["id"])][FIELDS[t]]) for r in keep])
        tr = np.array([float(r[t]) for r in keep])
        scores[t] = (summarise(pred, tr) | {"no_number": len(known) - len(keep), "no_truth": len(rows) - len(known)}
                     if keep else {"photos": 0})
    out = []
    for r in rows:
        g = got.get(str(r["id"]), {})
        out.append({"id": r["id"], **{t: r[t] for t in targets},
                    **{f"pred_{t}": g.get(FIELDS[t]) if isinstance(g.get(FIELDS[t]), (int, float)) else None
                       for t in targets}})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    with open(args.out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", *targets, *(f"pred_{t}" for t in targets)])
        w.writeheader()
        w.writerows(out)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
