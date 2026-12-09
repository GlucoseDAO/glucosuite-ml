# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "lightgbm>=4.5", "scikit-learn>=1.5"]
# ///
"""Does the wrist add to a glucose forecast? Two arms on BIG IDEAs' cases, the wrist the only difference (RM8).

    uv run --script scripts/rm8_wrist_arms.py --cases CASES_DIR --out OUT_DIR [--predictions R80/predictions.parquet]

CASES_DIR is what `build_bigideas_cases.py` wrote (`grid.parquet`, `origins.parquet`). For each origin and
horizon (30, 60, 90, 120 min) a model (--model: gradient-boosted, a shrunk one, or ridge) learns the error of a base forecast: R.80's when
--predictions gives it (`benchmark_heldout.py --predictions`, subject_id `<cohort>:<person>`), else the last value.

- arm `glucose`: the glucose history (last value, its change over 15, 30 and 60 min, mean and spread over 2 h),
  the carbs logged in the last 2 h and the minutes since the last meal, the hour of day;
- arm `glucose+wrist`: the same, plus over the last 30 and 120 min: heart rate, RMSSD, skin conductance and its
  change, skin temperature and its change, movement (mean and spread), and the share of bins with beats.

Every feature reads the grid up to and including the origin's bin, never after. Both arms use the same model,
settings and seed, fitted leave-one-person-out, so each person is forecast by a model that never saw them. Written
to OUT_DIR: `predictions.parquet` (person, t, minutes, truth, base, glucose, glucose+wrist), `summary.csv` (MARD
pooled per arm and horizon, with a 95 % interval over people for the wrist arm minus the glucose arm, 5,000
bootstrap draws) and `run.json`. A wrist value missing stays missing; the model handles it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl

HORIZONS = (30, 60, 90, 120)
STEP = 5
# --model gbm: the first run's settings (4762178) overfitted 16 people and lost to R.80 alone; --model gbm-shrunk and
# ridge were fixed before any rescoring (2026-12-09), for a correction that can keep R.80's level
MODELS = {
    "gbm": dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, random_state=7, verbose=-1),
    "gbm-shrunk": dict(n_estimators=100, learning_rate=0.02, num_leaves=4, min_child_samples=150, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, random_state=7, verbose=-1),
    "ridge": dict(alpha=100.0),
}
WRIST = ("hr", "rmssd_ms", "eda", "temp", "acc_mean", "acc_sd")


def window(a: np.ndarray, i: int, steps: int) -> np.ndarray:
    return a[max(0, i - steps + 1): i + 1]


def nanmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def features(grid: pl.DataFrame, origins: pl.DataFrame) -> pl.DataFrame:
    """One row per origin: glucose features (`g_*`) and wrist features (`w_*`), from bins up to the origin only."""
    out = []
    for (pid,), g in grid.sort("person", "t").group_by("person", maintain_order=True):
        t0 = g["t"][0]
        cols = {c: g[c].cast(pl.Float64).to_numpy() for c in ("glucose", "carbs_g", "beats", *WRIST)}
        carbs = np.nan_to_num(cols["carbs_g"])
        for o in origins.filter(pl.col("person") == pid).iter_rows(named=True):
            i = int((o["t"] - t0).total_seconds() // (STEP * 60))
            glu = cols["glucose"]
            g_now = glu[i]

            def back(minutes):
                j = i - minutes // STEP
                return g_now - glu[j] if j >= 0 and np.isfinite(glu[j]) else np.nan
            last_meal = np.flatnonzero(carbs[: i + 1] > 0)
            row = {"person": pid, "t": o["t"], "g_now": g_now, "g_d15": back(15), "g_d30": back(30), "g_d60": back(60),
                   "g_mean120": nanmean(window(glu, i, 24)), "g_sd120": float(np.nanstd(window(glu, i, 24))),
                   "g_carbs120": float(window(carbs, i, 24).sum()),
                   "g_since_meal": float(min((i - last_meal[-1]) * STEP, 600)) if len(last_meal) else 600.0,
                   "g_hour_sin": np.sin(2 * np.pi * o["t"].hour / 24), "g_hour_cos": np.cos(2 * np.pi * o["t"].hour / 24)}
            for minutes in (30, 120):
                steps = minutes // STEP
                for c in WRIST:
                    row[f"w_{c}_{minutes}"] = nanmean(window(cols[c], i, steps))
                row[f"w_beat_share_{minutes}"] = float(np.isfinite(window(cols["beats"], i, steps)).mean())
            for c in ("eda", "temp"):
                row[f"w_{c}_change"] = row[f"w_{c}_30"] - nanmean(window(cols[c], i - 6, 6)) if i >= 6 else np.nan
            out.append(row)
    return pl.DataFrame(out)


def ridge_fit_predict(x_train, y_train, x_test, alpha: float) -> np.ndarray:
    """Ridge on standardised features; a missing value becomes the training median, with a 0/1 column saying so."""
    med = np.nanmedian(x_train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def prep(x):
        miss = ~np.isfinite(x)
        return np.hstack([np.where(miss, med, x), miss.astype(float)])
    a, b = prep(x_train), prep(x_test)
    mu, sd = a.mean(0), a.std(0)
    sd[sd == 0] = 1.0
    a, b = (a - mu) / sd, (b - mu) / sd
    coef = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (y_train - y_train.mean()))
    return y_train.mean() + b @ coef


def leave_one_person_out(x: np.ndarray, y: np.ndarray, people: np.ndarray, model: str = "gbm") -> np.ndarray:
    pred = np.full(len(y), np.nan)
    for p in np.unique(people):
        test, train = people == p, (people != p) & np.isfinite(y)
        if model == "ridge":
            pred[test] = ridge_fit_predict(x[train], y[train], x[test], MODELS["ridge"]["alpha"])
        else:
            from lightgbm import LGBMRegressor
            pred[test] = LGBMRegressor(**MODELS[model]).fit(x[train], y[train]).predict(x[test])
    return pred


def bootstrap_difference(frame: pl.DataFrame, a: str, b: str, draws: int = 5000) -> tuple[float, float, float]:
    """Pooled MARD of column a minus column b, and its 95 % interval over people resampled with replacement."""
    per = (frame.group_by("person").agg(n=pl.len(), ea=(pl.col(a) - pl.col("truth")).abs().truediv(pl.col("truth")).sum(),
                                        eb=(pl.col(b) - pl.col("truth")).abs().truediv(pl.col("truth")).sum()).sort("person"))
    n, ea, eb = (per[c].to_numpy() for c in ("n", "ea", "eb"))
    rng = np.random.default_rng(7)
    picks = rng.integers(0, len(n), size=(draws, len(n)))
    diffs = 100 * (ea[picks].sum(1) - eb[picks].sum(1)) / n[picks].sum(1)
    return float(100 * (ea.sum() - eb.sum()) / n.sum()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="R.80's forecasts per origin (benchmark_heldout.py --predictions)")
    parser.add_argument("--model", choices=list(MODELS), default="gbm", help="the correction model, the same in both arms")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version")
    began = time.time()
    grid, origins = pl.read_parquet(args.cases / "grid.parquet"), pl.read_parquet(args.cases / "origins.parquet")
    feats = features(grid, origins)
    g_cols = [c for c in feats.columns if c.startswith("g_")]
    w_cols = [c for c in feats.columns if c.startswith("w_")]
    base_name = "last value"
    if args.predictions:
        pred = pl.read_parquet(args.predictions)
        models = pred["model"].unique().to_list()
        if len(models) != 1:
            raise SystemExit(f"--predictions holds {len(models)} models ({models}); give one")
        base_name = models[0]
        pred = pred.with_columns(pl.col("subject_id").str.split(":").list.last().alias("person"),
                                 pl.col("time").dt.cast_time_unit("us").alias("t"))
    parts = []
    for h in HORIZONS:
        frame = feats.join(origins.select("person", "t", pl.col(f"truth_{h}").alias("truth")), on=["person", "t"])
        if args.predictions:
            frame = frame.join(pred.filter(pl.col("minutes") == h).select("person", "t", pl.col("forecast").alias("base")),
                               on=["person", "t"], how="left")
            missing = frame["base"].null_count()
            if missing:
                print(f"{h} min: {missing} origins without a {base_name} forecast; scored without them", flush=True)
                frame = frame.drop_nulls("base")
        else:
            frame = frame.with_columns(base=pl.col("g_now"))
        frame = frame.drop_nulls("truth")
        y = (frame["truth"] - frame["base"]).to_numpy()
        people = frame["person"].to_numpy()
        arms = {"glucose": g_cols, "glucose+wrist": g_cols + w_cols}
        for arm, cols in arms.items():
            x = frame.select(cols).to_numpy().astype(np.float64)
            frame = frame.with_columns(pl.Series(arm, frame["base"].to_numpy() + leave_one_person_out(x, y, people, args.model)))
        parts.append(frame.select("person", "t", pl.lit(h).alias("minutes"), "truth", "base", "glucose", "glucose+wrist"))
        print(f"{h} min done, {time.time() - began:.0f} s", flush=True)
    preds = pl.concat(parts)
    rows = []
    for (h,), f in preds.group_by("minutes", maintain_order=True):
        row = {"minutes": h, "origins": f.height, "people": f["person"].n_unique()}
        for arm in ("base", "glucose", "glucose+wrist"):
            row[f"mard_{arm}"] = round(float(100 * ((f[arm] - f["truth"]).abs() / f["truth"]).mean()), 3)
        d, lo, hi = bootstrap_difference(f, "glucose+wrist", "glucose")
        row.update(wrist_minus_glucose=round(d, 3), ci_low=round(lo, 3), ci_high=round(hi, 3))
        d, lo, hi = bootstrap_difference(f, "glucose", "base")
        row.update(glucose_minus_base=round(d, 3), ci_low_base=round(lo, 3), ci_high_base=round(hi, 3))
        rows.append(row)
    summary = pl.DataFrame(rows).sort("minutes")
    args.out.mkdir(parents=True, exist_ok=True)
    preds.write_parquet(args.out / "predictions.parquet")
    summary.write_csv(args.out / "summary.csv")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "run.json").write_text(json.dumps({"cases": str(args.cases), "base": base_name, "code": commit, "model": args.model, "params": MODELS[args.model],
                                                    "glucose_features": g_cols, "wrist_features": w_cols,
                                                    "seconds": round(time.time() - began)}, indent=1) + "\n")
    with pl.Config(tbl_cols=20, tbl_width_chars=220):
        print(summary)


if __name__ == "__main__":
    main()
