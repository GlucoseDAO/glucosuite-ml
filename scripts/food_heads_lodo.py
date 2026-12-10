# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "fastexcel", "numpy>=2.0", "scikit-learn>=1.10"]
# ///
"""Leave one food dataset out: heads trained on the others, scored on every dish of the one left out (RM13).

    uv run --script scripts/food_heads_lodo.py --food FOOD_DIR --emb EMB_DIR/embeddings.parquet --out OUT_DIR

The owner's question (2026-12-10): does a model work on a whole dataset it never trained on, not only on a held-out
part of datasets it did? A held-out part shares its kitchen, plates and camera with the training part, so it
flatters. Here each dataset (n5k, nv, fpb, omni; `omni` when the embeddings hold OmniFood8K) is left out in turn:
ridge heads, as `food_encoder_heads.py` fits them (standardised on the training rows, penalty by 5-fold
cross-validation grouped by dish), are trained on the training photos of the other datasets and scored on all
photos of the left-out one, training and test parts alike. A dish photographed from several views is scored once,
on the mean of its views' predictions.

Per left-out dataset and target (mass for all; kcal, carbs, protein, fat where it has them): the mean absolute
error with a 95 % interval over dishes, the mean guess (the training rows' mean), the bias (mean of prediction minus
truth) and the scale (median of prediction over truth), since a head that learned one dataset's portions can be off
by a factor on another. Written to OUT_DIR (new): `summary.csv`, `predictions.csv`, `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_heads import TARGETS, fit_ridge, interval, labels  # noqa: E402


def dataset_of(s: str) -> str:
    return s.split("_")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    from sklearn.preprocessing import StandardScaler
    emb = pl.read_parquet(args.emb)
    lab = labels(args.food, emb).with_columns(pl.col("set").map_elements(dataset_of, return_dtype=pl.Utf8).alias("dataset"))
    x_all = emb.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)
    is_train = lab["set"].str.ends_with("_train").to_numpy()
    summary, preds = [], []
    for held in sorted(lab["dataset"].unique().to_list()):
        held_mask = (lab["dataset"] == held).to_numpy()
        for t in TARGETS:
            known = lab[t].is_not_null().to_numpy()
            tr = is_train & ~held_mask & known
            te = held_mask & known
            if tr.sum() < 50 or te.sum() == 0:
                continue
            scaler = StandardScaler().fit(x_all[tr])
            y = lab[t].to_numpy()[tr].astype(float)
            model, alpha = fit_ridge(scaler.transform(x_all[tr]), y, lab["group"].to_numpy()[tr])
            p = np.clip(model.predict(scaler.transform(x_all[te])), 0, None)
            per = (pl.DataFrame({"group": lab["group"].to_numpy()[te], "pred": p, "truth": lab[t].to_numpy()[te].astype(float)})
                   .group_by("group").agg(pl.col("pred").mean(), pl.col("truth").first()).sort("group"))
            err = (per["pred"] - per["truth"]).to_numpy()
            lo, hi = interval(err)
            truth = per["truth"].to_numpy()
            ratio = per["pred"].to_numpy()[truth > 0] / truth[truth > 0]
            summary.append({"held_out": held, "target": t, "dishes": per.height, "mae": float(np.abs(err).mean()), "lo": lo,
                            "hi": hi, "mean_guess_mae": float(np.abs(y.mean() - truth).mean()), "bias": float(err.mean()),
                            "scale": float(np.median(ratio)) if len(ratio) else None, "trained_on": int(tr.sum()), "alpha": alpha})
            preds += [{"held_out": held, "target": t, "dish": g, "pred": float(a), "truth": float(b)}
                      for g, a, b in per.iter_rows()]
            print(summary[-1], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(summary).write_csv(args.out / "summary.csv")
    pl.DataFrame(preds).write_csv(args.out / "predictions.csv")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({"emb": str(args.emb), "food": str(args.food),
        "code": f"scripts/food_heads_lodo.py at {commit}", "datasets": sorted(lab["dataset"].unique().to_list())}, indent=1) + "\n")


if __name__ == "__main__":
    main()
