# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "fastexcel", "numpy>=2.0", "scikit-learn>=1.10"]
# ///
"""Does a model that sees a dish from above and from the side at once judge it better than one that sees it from
above only? Heads on frozen encoder embeddings, trained on Nutrition5k, scored on sets they never trained on.

    uv run --script scripts/food_two_view.py --food FOOD_DIR --emb OVERHEAD/embeddings.parquet \
        --emb SIDES/embeddings.parquet --extra ECUSTFD_TRUTHS.csv --out OUT_DIR

The embeddings are `food_encoder_embed.py` builds of one model, read together as `food_encoder_heads.py` reads
them (the manifests must agree). They hold:

- `n5k_train`, `n5k_test`: Nutrition5k's overhead photo of each dish, id the dish;
- `n5k_side`: one frame per side camera of a dish, id `DISH/camera_X` (`food_n5k_side_frames.py`);
- optionally a pair of sets `ecustfd_top` and `ecustfd_side`, the two views of one ECUSTFD portion under one id
  (`score_food_onnx_unseen.py --dataset ecustfd-top --export-list ecustfd_top`), with their weighed grams in
  `--extra` (set, id, mass), as the export writes them.

Three heads, each a ridge per target on standardised features, its penalty chosen by 5-fold cross-validation
grouped by dish, all fitted on the same rows (one per training dish and side camera, so every head sees each dish
equally often):

- `overhead`: the overhead photo alone, the control: what the app does today;
- `side`: the side photo alone;
- `two_sides`: two side photos of the dish (two cameras; for ECUSTFD two shots of the portion), side by side. The
  control for having two pictures at all: a gain of `both` over it is the overhead view's, not the second picture's;
- `both`: the overhead and a side embedding side by side, so one head reads the two views at once. This is the
  two-view model; averaging two one-photo answers is not, since no part of it ever sees both views.

Every row needs a second side photo of its dish or portion (the next camera or shot in order, wrapping round), so a
dish or portion with only one side photo has no row in any head.

Scored on the Nutrition5k test dishes (each with each of its side cameras) and on ECUSTFD (top in the overhead
place, side in the side place), mass and carbs where the set gives them. The intervals are over dishes (Nutrition5k)
or portions (ECUSTFD), not over photos: ECUSTFD shoots each portion several times, and those photos are not
independent. `diff_vs_overhead` is the head's error minus the control's, row by row; below 0 means it did better,
and an interval across 0 means we could not tell which did better.

Written to OUT_DIR (new): `HEAD/TEST/predictions.csv` (the shape `food_paired_compare.py` reads), `summary.csv`
(head, test, target, n rows, groups, MAE, its interval, the training-mean guess's MAE, the difference against the
control and its interval) and `manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

HEADS = ("overhead", "side", "two_sides", "both")
CONTROL = "overhead"


def vectors(emb: pl.DataFrame, sets: set[str]) -> dict[tuple[str, str], np.ndarray]:
    cols = [c for c in emb.columns if c.startswith("emb_")]
    part = emb.filter(pl.col("set").is_in(sorted(sets)))
    matrix = part.select(cols).to_numpy().astype(np.float64)
    return {(s, i): matrix[k] for k, (s, i) in enumerate(part.select("set", "id").iter_rows())}


def n5k_rows(emb: pl.DataFrame, which: str, truth: dict[str, dict]) -> list[dict]:
    """One row per dish of WHICH (`n5k_train` or `n5k_test`) and side camera: its two views and its truths.

    A dish with no side frame, or no truth, has no row: every head is fitted and scored on the same rows."""
    over = vectors(emb, {which})
    side = vectors(emb, {"n5k_side"})
    rows = []
    for (_, view_id), vec in sorted(side.items()):
        dish = view_id.split("/")[0]
        if (which, dish) in over and dish in truth:
            rows.append({"id": view_id, "group": dish, "top": over[(which, dish)], "side": vec,
                         **{t: truth[dish].get(t) for t in ("mass", "carbs")}})
    return with_second_side(rows)


def pair_rows(emb: pl.DataFrame, top_set: str, side_set: str, truth: dict[str, dict]) -> list[dict]:
    """One row per id held in both view sets: an ECUSTFD pair, grouped by its portion (the id before `(`)."""
    top, side = vectors(emb, {top_set}), vectors(emb, {side_set})
    rows = []
    for (_, i), vec in sorted(top.items()):
        if (side_set, i) in side and i in truth:
            rows.append({"id": i, "group": i.split("(")[0], "top": vec, "side": side[(side_set, i)],
                         **{t: truth[i].get(t) for t in ("mass", "carbs")}})
    return with_second_side(rows)


def with_second_side(rows: list[dict]) -> list[dict]:
    """Each row given `side2`, the next side photo of its group in id order (wrapping round); a group with only one
    side photo is dropped, so every head is fitted and scored on the same rows."""
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    out = []
    for group in sorted(by_group):
        members = sorted(by_group[group], key=lambda r: r["id"])
        if len(members) < 2:
            continue
        for k, r in enumerate(members):
            out.append({**r, "side2": members[(k + 1) % len(members)]["side"]})
    return out


def features(rows: list[dict], head: str) -> np.ndarray:
    if head == "overhead":
        return np.stack([r["top"] for r in rows])
    if head == "side":
        return np.stack([r["side"] for r in rows])
    if head == "two_sides":
        return np.hstack([np.stack([r["side"] for r in rows]), np.stack([r["side2"] for r in rows])])
    return np.hstack([np.stack([r["top"] for r in rows]), np.stack([r["side"] for r in rows])])


def clustered_interval(values: np.ndarray, groups: list[str], draws: int = 2000, seed: int = 7):
    """95 % interval of the mean of VALUES, resampling whole groups with replacement."""
    names = sorted(set(groups))
    index = {g: k for k, g in enumerate(names)}
    sums, counts = np.zeros(len(names)), np.zeros(len(names))
    for v, g in zip(values, groups):
        sums[index[g]] += v
        counts[index[g]] += 1
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        pick = rng.integers(0, len(names), len(names))
        means.append(sums[pick].sum() / counts[pick].sum())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fit_and_score(train: list[dict], tests: dict[str, list[dict]], targets=("mass", "carbs")):
    """Each head per target fitted on TRAIN; returns {(head, test, target): (ids, groups, truth, pred, guess)}."""
    from food_encoder_heads import fit_ridge

    out = {}
    for target in targets:
        rows = [r for r in train if r[target] is not None]
        if not rows:
            continue
        y = np.array([r[target] for r in rows])
        groups = np.array([r["group"] for r in rows])
        for head in HEADS:
            x = features(rows, head)
            mu, sd = x.mean(0), x.std(0) + 1e-8
            model, alpha = fit_ridge((x - mu) / sd, y, groups)
            for name, test in tests.items():
                scored = [r for r in test if r[target] is not None]
                if not scored:
                    continue
                pred = model.predict((features(scored, head) - mu) / sd)
                out[(head, name, target)] = {"ids": [r["id"] for r in scored], "groups": [r["group"] for r in scored],
                                             "truth": np.array([r[target] for r in scored]), "pred": pred,
                                             "guess": float(y.mean()), "alpha": alpha}
    return out


def summarise(results: dict) -> list[dict]:
    lines = []
    for (head, test, target), r in sorted(results.items()):
        err = np.abs(r["pred"] - r["truth"])
        lo, hi = clustered_interval(err, r["groups"])
        line = {"head": head, "test": test, "target": target, "n": len(err), "groups": len(set(r["groups"])),
                "mae": float(err.mean()), "lo": lo, "hi": hi,
                "guess_mae": float(np.abs(r["truth"] - r["guess"]).mean()), "alpha": r["alpha"],
                "diff_vs_overhead": None, "diff_lo": None, "diff_hi": None}
        control = results.get((CONTROL, test, target))
        if head != CONTROL and control is not None:
            assert control["ids"] == r["ids"]
            diff = err - np.abs(control["pred"] - control["truth"])
            line["diff_vs_overhead"] = float(diff.mean())
            line["diff_lo"], line["diff_hi"] = clustered_interval(diff, r["groups"])
        lines.append(line)
    return lines


def write(results: dict, lines: list[dict], out: Path) -> None:
    by_view: dict[tuple[str, str], dict[str, dict]] = {}
    for (head, test, target), r in results.items():
        rows = by_view.setdefault((head, test), {})
        for i, t, p in zip(r["ids"], r["truth"], r["pred"]):
            rows.setdefault(i, {})[target] = float(t)
            rows[i][f"pred_{target}"] = float(p)
    for (head, test), rows in sorted(by_view.items()):
        folder = out / head / test
        folder.mkdir(parents=True, exist_ok=True)
        fields = ["id"] + [c for t in ("mass", "carbs") for c in (t, f"pred_{t}") if any(c in v for v in rows.values())]
        with (folder / "predictions.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for i in sorted(rows):
                w.writerow({"id": i, **rows[i]})
    with (out / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True, action="append")
    parser.add_argument("--extra", type=Path, help="truths of the ECUSTFD view sets: set, id, mass")
    parser.add_argument("--pair", default="ecustfd_top,ecustfd_side", help="the two view sets of --extra")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    from food_encoder_heads import TESTS, extra_truths, labels, n5k_meta, read_embeddings

    emb = read_embeddings(args.emb)
    meta = n5k_meta(args.food)
    train = n5k_rows(emb, "n5k_train", {d: {"mass": m["mass"], "carbs": m["carbs"]} for d, m in meta.items()})
    test_ids = emb.filter(pl.col("set") == "n5k_test").select("set", "id")
    test_truth = {r["id"]: {"mass": r["mass"], "carbs": r["carbs"]} for r in labels(args.food, test_ids).to_dicts()}
    tests = {"n5k_test": n5k_rows(emb, "n5k_test", test_truth)}
    if args.extra:
        top_set, side_set = args.pair.split(",")
        extra = extra_truths(args.extra)
        truth = {i: {"mass": v.get("mass"), "carbs": v.get("carbs")} for (s, i), v in extra.items() if s == top_set}
        tests["ecustfd"] = pair_rows(emb, top_set, side_set, truth)
    if not train or not all(tests.values()):
        raise SystemExit(f"no rows: train {len(train)}, tests {({k: len(v) for k, v in tests.items()})}")
    print(f"train rows {len(train)} over {len({r['group'] for r in train})} dishes; "
          + ", ".join(f"{k} {len(v)} rows" for k, v in tests.items()), flush=True)
    results = fit_and_score(train, tests)
    lines = summarise(results)
    args.out.mkdir(parents=True, exist_ok=True)
    write(results, lines, args.out)
    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({
        "emb": [str(e) for e in args.emb], "extra": str(args.extra) if args.extra else None,
        "code": f"scripts/food_two_view.py at {commit}", "train_rows": len(train),
        "train_dishes": len({r["group"] for r in train}), "tests": {k: len(v) for k, v in tests.items()},
        "control": CONTROL}, indent=1) + "\n")
    for line in lines:
        diff = "" if line["diff_vs_overhead"] is None else \
            f"  vs overhead {line['diff_vs_overhead']:+.1f} [{line['diff_lo']:+.1f}, {line['diff_hi']:+.1f}]"
        print(f"{line['test']:9} {line['target']:5} {line['head']:8} {line['mae']:7.1f} "
              f"(guess {line['guess_mae']:.1f}){diff}")


if __name__ == "__main__":
    main()
