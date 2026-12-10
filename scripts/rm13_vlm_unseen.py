# /// script
# requires-python = ">=3.11"
# dependencies = ["python-dotenv>=1.0", "numpy>=2.0", "pandas>=2.2", "xlrd>=2.0"]
# ///
"""An OpenRouter vision model on DFood-TJ, a whole food dataset no model of ours trained on (the owner's major rule).

    uv run --script scripts/rm13_vlm_unseen.py --dfood DFOODTJ_F_NUTR_DIR --model qwen/qwen4-35b-a3b --cache DIR \
        --out OUT_DIR [--parallel 8] [--limit N]

The same prompt, call and parsing as `food_photo_eval.py`'s `or:` estimator (the key from OPENROUTER_API_KEY or the
clone's git-ignored `.env`, never printed). Each answer is cached as `CACHE/<image id>.or_<model>.txt` with its USAGE
line, so a rerun asks only what is missing; a failed call is left uncached and counted. Scored as
`score_food_onnx_unseen.py` scores the exported food models, so the rows sit side by side: per output (carbs, protein,
fat, kcal) the MAE with a 95 % interval over photos, the error of guessing this dataset's own mean, the bias and the
median ratio of answer to truth; a photo whose answer has no number for an output is left out of that output and
counted. The spend is the sum of the USAGE costs. Written to OUT_DIR: `scores.json`, `predictions.csv`.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from food_photo_eval import answer, openrouter, openrouter_key, safe  # noqa: E402

FIELDS = {"carbs": ("carbs_g", "Carbohydrate (g)"), "protein": ("protein_g", "Protein (g)"),
          "fat": ("fat_g", "Fat (g)"), "kcal": ("kcal", "Calorie (kcal)")}


def summarise(pred: np.ndarray, truth: np.ndarray, draws: int = 2000, seed: int = 7) -> dict:
    err = pred - truth
    rng = np.random.default_rng(seed)
    boot = np.abs(err)[rng.integers(0, len(err), (draws, len(err)))].mean(1)
    ok = truth > 0
    return {"photos": int(len(err)), "mae": float(np.abs(err).mean()), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "own_mean_guess_mae": float(np.abs(truth - truth.mean()).mean()),
            "bias": float(err.mean()), "median_ratio": float(np.median(pred[ok] / truth[ok])) if ok.any() else None}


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
    parser.add_argument("--dfood", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import pandas as pd

    truth = pd.read_excel(args.dfood / "truth/truth.xls").dropna(subset=["Image ID"])
    truth["id"] = truth["Image ID"].astype(int).map(lambda i: f"{i:06d}")
    truth = truth[truth["id"].map(lambda i: (args.dfood / "img" / f"{i}.png").is_file())].reset_index(drop=True)
    if args.limit:
        truth = truth.iloc[: args.limit]
    args.cache.mkdir(parents=True, exist_ok=True)
    name = safe(f"or:{args.model}")
    path = {i: args.cache / f"{i}.{name}.txt" for i in truth["id"]}
    todo = [i for i, p in path.items() if not p.exists()]
    key = openrouter_key() if todo else ""
    failed = []

    def call(i):
        try:
            path[i].write_text(openrouter(args.model, args.dfood / "img" / f"{i}.png", key))
        except Exception as error:  # left uncached, so a rerun asks again
            failed.append((i, type(error).__name__))

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(call, todo))
    texts = {i: p.read_text() for i, p in path.items() if p.exists()}
    got = {i: answer(t) or {} for i, t in texts.items()}
    scores = {"model": args.model, "dataset": "DFood-TJ F-Nutr (V3)", "photos": len(truth), "answered": len(texts),
              "failed_calls": len(failed), "spend_usd": round(sum(cost(t) for t in texts.values()), 4)}
    rows = []
    for t, (field, col) in FIELDS.items():
        keep = [k for k, i in enumerate(truth["id"]) if isinstance(got.get(i, {}).get(field), (int, float))]
        pred = np.array([float(got[truth["id"][k]][field]) for k in keep])
        tr = truth[col].to_numpy(dtype=float)[keep]
        scores[t] = summarise(pred, tr) | {"no_number": len(truth) - len(keep)} if keep else {"photos": 0}
    for i in truth["id"]:
        rows.append({"id": i, **{t: got.get(i, {}).get(f) for t, (f, _) in FIELDS.items()}})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(args.out / "predictions.csv", index=False)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
