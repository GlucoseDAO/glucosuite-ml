# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "lightgbm>=4.5", "scikit-learn>=1.5"]
# ///
"""A flag on the watch's own heart rate when it is likely wrong, from the watch alone (RM12, Astra's idea 5).

    uv run --script scripts/rm12_hr_flag.py --motion MOTION.parquet --windows WINDOWS.parquet --out OUT_DIR

MOTION is `build_galaxyppg_motion.py`'s output (watch-only features per window); WINDOWS is the GalaxyPPG HRV build
it is keyed to, whose `polar` rows give the chest strap's heart rate. The heart rate a user sees is the watch's own
(`watch_hr`). A window is wrong when it is more than 10 bpm from the chest's. Only windows with both are scored.

Methods, fitted on the training people of person-grouped folds (GroupKFold):
- `motion` (the control Astra named): the wrist's movement alone, enmo, as the score;
- `logistic`: logistic regression on the watch features, standardised: enmo, acceleration spread, the pulse-band
  share of motion, the motion's peak frequency, how much motion sits at the watch's heart rate, how far the motion
  peak is from it, and the heart rate itself;
- `lightgbm`: the same features, fixed settings: 200 trees, 7 leaves, learning rate 0.05, 10 windows a leaf.

Scored out of fold: AUROC for "wrong", with a 95 % bootstrap over people; and at equal coverage, the share of
windows still wrong after flagging the top 10 % and 20 % by each score, and the heart-rate MAE of what is kept. Few
windows are wrong, mostly in a few people, and that is said beside the numbers.
Written to OUT_DIR: `windows.csv` (out-of-fold scores), `summary.csv`, `run.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from rm11_af_score import auroc  # noqa: E402

KEYS = ["participant", "session", "window_s", "start_ms"]
FEATURES = ["enmo_mg", "acc_mag_sd", "motion_band_share", "motion_peak_hz", "hr_overlap_share", "peak_gap_bpm", "watch_hr"]
WRONG_BPM = 10.0
COVERAGE_FLAGGED = (0.10, 0.20)


def table(motion: pl.DataFrame, windows: pl.DataFrame) -> pl.DataFrame:
    chest = windows.filter(pl.col("source") == "polar").select(*KEYS, chest_hr=pl.col("hr"))
    return (motion.join(chest, on=KEYS, how="inner")
            .filter(pl.col("watch_hr").is_not_null() & pl.col("chest_hr").is_not_null())
            .with_columns(err=(pl.col("watch_hr") - pl.col("chest_hr")).abs(),
                          peak_gap_bpm=pl.col("peak_minus_hr_bpm").abs())
            .with_columns(wrong=pl.col("err") > WRONG_BPM)
            .sort(KEYS))


def scores(frame: pl.DataFrame, folds: int, seed: int) -> dict[str, np.ndarray]:
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    x = frame.select(FEATURES).to_numpy().astype(float)
    y = frame["wrong"].to_numpy()
    people = frame["participant"].to_numpy()
    out = {"motion": np.nan_to_num(frame["enmo_mg"].to_numpy().astype(float), nan=0.0),
           "logistic": np.full(len(y), np.nan), "lightgbm": np.full(len(y), np.nan)}
    for train, test in GroupKFold(n_splits=folds).split(x, y, people):
        if y[train].sum() == 0:
            continue
        logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
        out["logistic"][test] = logit.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        gbm = lgb.LGBMClassifier(n_estimators=200, num_leaves=7, learning_rate=0.05, min_child_samples=10,
                                 random_state=seed, verbose=-1, n_jobs=len(os.sched_getaffinity(0)))
        out["lightgbm"][test] = gbm.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return out


def kept_after_flagging(score: np.ndarray, y: np.ndarray, err: np.ndarray, share: float) -> tuple[float, float]:
    """Flag the top `share` of windows by score; the share still wrong among the rest, and their heart-rate MAE."""
    order = np.argsort(-score, kind="stable")
    keep = np.ones(len(score), bool)
    keep[order[: int(round(share * len(score)))]] = False
    return float(y[keep].mean()), float(err[keep].mean())


def summarise(frame: pl.DataFrame, out: dict[str, np.ndarray], draws: int, seed: int) -> pl.DataFrame:
    y = frame["wrong"].to_numpy()
    err = frame["err"].to_numpy().astype(float)
    people = frame["participant"].to_numpy()
    names = np.unique(people)
    rng = np.random.default_rng(seed)
    rows = [dict(method="none", windows=len(y), wrong=int(y.sum()), people=len(names),
                 people_with_wrong=int(len(np.unique(people[y]))), wrong_share=float(y.mean()), mae=float(err.mean()))]
    for method, score in out.items():
        ok = ~np.isnan(score)
        s, yy, ee, pp = score[ok], y[ok], err[ok], people[ok]
        boots = []
        for _ in range(draws):
            pick = rng.choice(names, len(names))
            idx = np.concatenate([np.flatnonzero(pp == p) for p in pick])
            if 0 < yy[idx].sum() < len(idx):
                boots.append(auroc(yy[idx], s[idx]))
        row = dict(method=method, windows=int(ok.sum()), wrong=int(yy.sum()), auroc=auroc(yy, s),
                   auroc_lo=float(np.nanpercentile(boots, 2.5)), auroc_hi=float(np.nanpercentile(boots, 97.5)))
        for share in COVERAGE_FLAGGED:
            wrong_left, mae_left = kept_after_flagging(s, yy, ee, share)
            row[f"wrong_left_flag{int(share * 100)}"] = wrong_left
            row[f"mae_left_flag{int(share * 100)}"] = mae_left
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    frame = table(pl.read_parquet(args.motion), pl.read_parquet(args.windows))
    if frame.is_empty() or not frame["wrong"].any():
        sys.exit("no window with both heart rates, or none wrong: nothing to score; refusing")
    out = scores(frame, args.folds, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.select(*KEYS, "watch_hr", "chest_hr", "err", "wrong").with_columns(
        [pl.Series(k, v) for k, v in out.items()]).write_csv(args.out / "windows.csv")
    summary = summarise(frame, out, args.draws, args.seed)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(motion=str(args.motion.name), windows=str(args.windows.name),
                                                       wrong_bpm=WRONG_BPM, folds=args.folds, seed=args.seed,
                                                       draws=args.draws, features=FEATURES), indent=2) + "\n")
    with pl.Config(tbl_cols=20, tbl_width_chars=250, float_precision=3):
        print(summary)


if __name__ == "__main__":
    main()
