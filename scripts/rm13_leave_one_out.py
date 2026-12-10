# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "scikit-learn>=1.10"]
# ///
"""Does a food head trained on some datasets carry to a whole dataset it never saw? Leave one dataset out (RM13).

    uv run --script scripts/rm13_leave_one_out.py --food FOOD_DIR --emb EMB.parquet [EMB.parquet ...] --out OUT.csv

From `food_encoder_heads.py`'s labels: each photo's dataset is its source (Nutrition5k, NutritionVerse, FPB), train
and test photos of a source pooled into one whole dataset. For each target a source gives (mass from all three;
carbs, protein, fat, kcal from Nutrition5k and NutritionVerse), the ridge head is fitted on every other source that
carries the target and scored on every photo of the held-out source, one row per dish (a NutritionVerse dish's photos
averaged). Controls: the training sources' mean (what guessing gives), and the held-out source's own mean, the
a constant no model trained elsewhere can know (for an absolute error the median would do a little better). MAE with a 95 % bootstrap over dishes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_heads import TARGETS, fit_ridge, labels  # noqa: E402

SOURCE = {"n5k_train": "Nutrition5k", "n5k_test": "Nutrition5k", "nv_train": "NutritionVerse",
          "nv_test": "NutritionVerse", "fpb_train": "FPB", "fpb_test": "FPB"}


def bootstrap(v: np.ndarray, draws: int = 2000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (draws, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run(food: Path, emb_path: Path) -> list[dict]:
    from sklearn.preprocessing import StandardScaler

    emb = pl.read_parquet(emb_path)
    lab = labels(food, emb).with_columns(source=pl.col("set").replace_strict(SOURCE, default=None))
    x = emb.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)
    src, groups = lab["source"].to_numpy(), lab["group"].to_numpy()
    encoder = emb_path.parent.name.removeprefix("food-emb-").removesuffix("-v1")
    rows = []
    for target in TARGETS:
        has = lab[target].is_not_null().to_numpy() & (src != None)  # noqa: E711
        y = lab[target].to_numpy().astype(float)
        sources = sorted({s for s in src[has]})
        if len(sources) < 2:
            continue
        for held in sources:
            tr, te = has & (src != held), has & (src == held)
            scaler = StandardScaler().fit(x[tr])
            model, alpha = fit_ridge(scaler.transform(x[tr]), y[tr], groups[tr])
            pred = np.clip(model.predict(scaler.transform(x[te])), 0, None)
            per = (pl.DataFrame({"g": groups[te], "p": pred, "t": y[te]}).group_by("g")
                   .agg(pl.col("p").mean(), pl.col("t").mean()))
            p, t = per["p"].to_numpy(), per["t"].to_numpy()
            for method, guess in (("ridge", p), ("training mean", np.full(len(t), y[tr].mean())),
                                  ("held-out mean", np.full(len(t), t.mean()))):
                e = np.abs(guess - t)
                lo, hi = bootstrap(e)
                rows.append(dict(encoder=encoder, target=target, held_out=held, trained_on="+".join(s for s in sources if s != held),
                                 dishes=len(t), method=method, mae=float(e.mean()), lo=lo, hi=hi))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--emb", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pl.DataFrame([r for e in args.emb for r in run(args.food, e)])
    frame.write_csv(args.out)
    with pl.Config(tbl_rows=80, tbl_width_chars=220, float_precision=1, fmt_str_lengths=40):
        print(frame.filter(pl.col("target").is_in(["mass", "carbs"])))


if __name__ == "__main__":
    main()
