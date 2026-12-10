# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "lightgbm>=4.5", "scikit-learn>=1.5"]
# ///
"""Eating from the wrist, for a "log a meal?" reminder: WISDM's smartwatch, scored by person (RM12, Astra's idea 7).

    uv run --script scripts/rm12_eating.py --wisdm WISDM_DIR --out OUT_DIR [--folds 5] [--seed 0]

WISDM_DIR is the unzipped `wisdm-dataset` (`raw/watch/accel`, `raw/watch/gyro`: subject, activity code, time in ns,
x, y, z, at 20 Hz). 51 people did 18 activities for 3 minutes each, the watch on the dominant hand. Eating is soup
(H), chips (I), pasta (J) and a sandwich (L); everything else, drinking (K) included, is not eating.

Windows of 10 s (200 samples), back to back within each person's activity, the last partial window dropped. The
watch's accelerometer and gyroscope windows are paired by their order within the activity: the two sensors start
together and share the rate. Features per window, per sensor: each axis's mean, spread and 10th and 90th
percentiles, the magnitude's mean and spread, its power in 0.3-1, 1-3 and 3-8 Hz, and the lag of its strongest
autocorrelation within 0.5 to 5 s (a repeated hand-to-mouth gesture).

Methods, on person-grouped folds (GroupKFold): `motion` (the accelerometer magnitude's spread alone, a plain
movement score; high or low may mean eating, so its AUROC is reported as found) and `lightgbm` on every feature
(fixed: 300 trees, 15 leaves, learning rate 0.05). Scored out of fold: AUROC for eating with a 95 % bootstrap
over people; at the threshold that catches 80 % of eating windows, the share of each other activity flagged as
eating, which is what a user would see as a false reminder.

This is a scripted protocol: eating is 4 of 18 activities here and far rarer in a day, and the activities are clean
blocks, so a reminder's false alarms in daily life are not measured here; the per-activity rates show which daily
motions it would confuse.
Written to OUT_DIR: `windows.csv`, `summary.csv`, `confusions.csv`, `run.json`.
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

RATE = 20
WINDOW = 10 * RATE
EATING = {"H": "soup", "I": "chips", "J": "pasta", "L": "sandwich"}
NAMES = {"A": "walking", "B": "jogging", "C": "stairs", "D": "sitting", "E": "standing", "F": "typing",
         "G": "brushing teeth", "H": "soup", "I": "chips", "J": "pasta", "K": "drinking", "L": "sandwich",
         "M": "kicking", "O": "catch", "P": "dribbling", "Q": "writing", "R": "clapping", "S": "folding"}
BANDS = ((0.3, 1.0), (1.0, 3.0), (3.0, 8.0))


def read(path: Path) -> pl.DataFrame:
    """One raw WISDM file: subject, activity, time, x, y, z (each line ends with ';')."""
    frame = pl.read_csv(path, has_header=False, new_columns=["subject", "activity", "t", "x", "y", "z"],
                        schema_overrides={"subject": pl.Int64, "activity": pl.String, "t": pl.Int64, "x": pl.Float64,
                                          "y": pl.Float64, "z": pl.String}, truncate_ragged_lines=True)
    return frame.with_columns(pl.col("z").str.strip_chars(";").cast(pl.Float64, strict=False)).drop_nulls()


def window_features(xyz: np.ndarray) -> dict[str, float]:
    """Features of one window of shape (WINDOW, 3)."""
    out: dict[str, float] = {}
    for i, axis in enumerate("xyz"):
        v = xyz[:, i]
        out.update({f"{axis}_mean": v.mean(), f"{axis}_sd": v.std(), f"{axis}_p10": np.percentile(v, 10),
                    f"{axis}_p90": np.percentile(v, 90)})
    mag = np.linalg.norm(xyz, axis=1)
    out.update({"mag_mean": mag.mean(), "mag_sd": mag.std()})
    centred = mag - mag.mean()
    power = np.abs(np.fft.rfft(centred)) ** 2
    freqs = np.fft.rfftfreq(len(centred), 1 / RATE)
    for lo, hi in BANDS:
        out[f"pow_{lo}_{hi}"] = float(power[(freqs >= lo) & (freqs < hi)].sum() / max(power[1:].sum(), 1e-12))
    ac = np.correlate(centred, centred, "full")[len(centred) - 1:]
    ac = ac / ac[0] if ac[0] > 0 else ac
    lags = np.arange(int(0.5 * RATE), int(5 * RATE))
    best = lags[int(np.argmax(ac[lags]))]
    out.update({"ac_lag_s": best / RATE, "ac_peak": float(ac[best])})
    return out


def windows(sensor: pl.DataFrame, prefix: str) -> pl.DataFrame:
    rows = []
    for (subject, activity), part in sensor.sort("t").group_by("subject", "activity", maintain_order=True):
        xyz = part.select("x", "y", "z").to_numpy()
        for k in range(len(xyz) // WINDOW):
            feats = window_features(xyz[k * WINDOW:(k + 1) * WINDOW])
            rows.append({"subject": subject, "activity": activity, "k": k, **{f"{prefix}_{n}": v for n, v in feats.items()}})
    return pl.DataFrame(rows)


def build(root: Path) -> pl.DataFrame:
    parts = {}
    for sensor in ("accel", "gyro"):
        files = sorted((root / "raw" / "watch" / sensor).glob("data_*_watch.txt"))
        if not files:
            sys.exit(f"no watch {sensor} files under {root / 'raw' / 'watch' / sensor}; refusing")
        parts[sensor] = pl.concat([windows(read(f), sensor) for f in files])
    frame = parts["accel"].join(parts["gyro"], on=["subject", "activity", "k"], how="inner")
    return frame.with_columns(eating=pl.col("activity").is_in(list(EATING))).sort("subject", "activity", "k")


def scores(frame: pl.DataFrame, folds: int, seed: int) -> dict[str, np.ndarray]:
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    cols = [c for c in frame.columns if c.startswith(("accel_", "gyro_"))]
    x = frame.select(cols).to_numpy().astype(np.float32)
    y = frame["eating"].to_numpy()
    people = frame["subject"].to_numpy()
    out = {"motion": frame["accel_mag_sd"].to_numpy().astype(float), "lightgbm": np.full(len(y), np.nan)}
    for train, test in GroupKFold(n_splits=folds).split(x, y, people):
        model = lgb.LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, random_state=seed, verbose=-1,
                                   n_jobs=len(os.sched_getaffinity(0)))
        out["lightgbm"][test] = model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return out


def confusions(frame: pl.DataFrame, score: np.ndarray, catch: float = 0.8) -> pl.DataFrame:
    """At the threshold catching `catch` of eating windows, the share of each activity's windows flagged."""
    y = frame["eating"].to_numpy()
    threshold = np.quantile(score[y], 1 - catch)
    flagged = score >= threshold
    acts = frame["activity"].to_numpy()
    return pl.DataFrame([{"activity": NAMES.get(a, a), "eating": a in EATING, "windows": int((acts == a).sum()),
                          "flagged": float(flagged[acts == a].mean())} for a in sorted(set(acts))]).sort("flagged", descending=True)


def summarise(frame: pl.DataFrame, out: dict[str, np.ndarray], draws: int, seed: int) -> pl.DataFrame:
    y = frame["eating"].to_numpy()
    people = frame["subject"].to_numpy()
    names = np.unique(people)
    index = {p: np.flatnonzero(people == p) for p in names}
    rng = np.random.default_rng(seed)
    rows = []
    for method, score in out.items():
        boots = []
        for _ in range(draws):
            idx = np.concatenate([index[p] for p in rng.choice(names, len(names))])
            boots.append(auroc(y[idx], score[idx]))
        rows.append(dict(method=method, windows=len(y), eating=int(y.sum()), people=len(names), auroc=auroc(y, score),
                         auroc_lo=float(np.percentile(boots, 2.5)), auroc_hi=float(np.percentile(boots, 97.5))))
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wisdm", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    frame = build(args.wisdm)
    out = scores(frame, args.folds, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.select("subject", "activity", "k", "eating").with_columns([pl.Series(k, v) for k, v in out.items()]).write_csv(args.out / "windows.csv")
    summary = summarise(frame, out, args.draws, args.seed)
    summary.write_csv(args.out / "summary.csv")
    conf = confusions(frame, out["lightgbm"])
    conf.write_csv(args.out / "confusions.csv")
    (args.out / "run.json").write_text(json.dumps(dict(windows=frame.height, people=frame["subject"].n_unique(),
                                                       window_s=WINDOW / RATE, folds=args.folds, seed=args.seed), indent=2) + "\n")
    with pl.Config(tbl_rows=30, tbl_width_chars=200, float_precision=3):
        print(summary)
        print(conf)


if __name__ == "__main__":
    main()
