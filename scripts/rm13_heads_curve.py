# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "scikit-learn>=1.10"]
# ///
"""Would more labelled food photos help a frozen-encoder head? Its learning curve on the three tests (RM13).

    uv run --script scripts/rm13_heads_curve.py --food FOOD_DIR --emb EMB.parquet [EMB.parquet ...] --out OUT.csv

The heads of `food_encoder_heads.py` (its labels, its standardisation, its ridge with the penalty chosen by
dish-grouped folds), retrained on a share of the training dishes: 10, 25, 50 and 100 %, each share drawn three
times (seeds 0, 1, 2), the same share from every source, whole dishes at a time (a NutritionVerse dish's photos stay
together). Pool `all` only (every labelled training photo), measured as the food table measures: carbs on
Nutrition5k and NutritionVerse, plate mass on FPB. Written: one row per encoder, test, share and seed with its MAE.
Reading the curve: an error still falling steeply from 50 to 100 % says more labelled photos of that kind would pay;
a flat one says they would not.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_heads import fit_ridge, labels  # noqa: E402

SHARES = (0.1, 0.25, 0.5, 1.0)
SEEDS = (0, 1, 2)
MEASURE = {"n5k_test": "carbs", "nv_test": "carbs", "fpb_test": "mass"}


def subsample(groups: np.ndarray, sets: np.ndarray, share: float, seed: int) -> np.ndarray:
    """A mask keeping `share` of each training source's groups, whole groups at a time."""
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(groups), bool)
    for s in np.unique(sets):
        mine = sets == s
        names = np.unique(groups[mine])
        chosen = set(rng.choice(names, max(1, int(round(share * len(names)))), replace=False))
        keep |= mine & np.isin(groups, list(chosen))
    return keep


def curve(food: Path, emb_path: Path) -> list[dict]:
    from sklearn.preprocessing import StandardScaler

    emb = pl.read_parquet(emb_path)
    lab = labels(food, emb)
    x = emb.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)
    train = lab["set"].str.ends_with("_train").to_numpy()
    x = StandardScaler().fit(x[train]).transform(x)
    sets, groups = lab["set"].to_numpy(), lab["group"].to_numpy()
    encoder = emb_path.parent.name.removeprefix("food-emb-").removesuffix("-v1")
    rows = []
    for target in sorted(set(MEASURE.values())):
        labelled = train & lab[target].is_not_null().to_numpy()
        y_all = lab[target].to_numpy().astype(float)
        for share in SHARES:
            for seed in SEEDS if share < 1 else (0,):
                ok = labelled & subsample(groups, sets, share, seed)
                model, alpha = fit_ridge(x[ok], y_all[ok], groups[ok])
                for test, measure in MEASURE.items():
                    if measure != target:
                        continue
                    te = (sets == test) & lab[target].is_not_null().to_numpy()
                    pred = np.clip(model.predict(x[te]), 0, None)
                    rows.append(dict(encoder=encoder, test=test, target=target, share=share, seed=seed,
                                     train_photos=int(ok.sum()), alpha=alpha,
                                     mae=float(np.abs(pred - y_all[te]).mean())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--emb", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for e in args.emb for r in curve(args.food, e)]
    frame = pl.DataFrame(rows)
    frame.write_csv(args.out)
    with pl.Config(tbl_rows=60, tbl_width_chars=200, float_precision=1):
        print(frame.group_by("encoder", "test", "share").agg(pl.col("mae").mean(), pl.col("mae").min().alias("min"),
              pl.col("mae").max().alias("max"), pl.col("train_photos").mean()).sort("encoder", "test", "share"))


if __name__ == "__main__":
    main()
