# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""Sleep-Accel's Apple Watch nights cut into 30-second epochs in DREAMT's schema (RM12), so the same scorers run on both.

    uv run --script scripts/build_sleep_accel_epochs.py --src SLEEP_ACCEL_DIR --out OUT_DIR [--people 1066528,...]

SLEEP_ACCEL_DIR is the PhysioNet release (`sleep-accel-1.0.0`, Walch et al. 2019, ODC-By 1.0), read where it lies:
per subject `labels/<id>_labeled_sleep.txt` (seconds from the start of the polysomnography, stage), `motion/<id>_
acceleration.txt` (seconds, x, y, z in g, about 50 Hz), `heart_rate/<id>_heartrate.txt` (seconds, bpm, every few
seconds) and `steps/<id>_steps.txt` (seconds, steps per 10-minute bin). All four share the clock.

Epoch k covers [30k, 30k + 30) s, the label row at 30k. Its `stage`: 0 W, 1 N1, 2 N2, 3 and 4 N3 (the old S3 and S4),
5 R; -1 (unscored) and any other code are dropped and counted in the manifest. Features, as `build_dreamt_epochs.py`
computes them (its columns, its units: g):

- `enmo` (mean of max(|acc| - 1 g, 0)), `acc_sd` (spread of |acc|), `acc_counts` (sum of |acc| changes; it grows
  with the sampling rate, about 50 Hz here against DREAMT's 64 Hz, so it is not comparable across the two as a
  number);
- `hr`, `hr_sd` from the watch's heart rate (null with fewer than one or two readings);
- `eda`, `temp`: null, the watch records neither;
- `steps_10min`: the count of the 10-minute step bin the epoch starts in (the release gives no finer steps;
  nothing is spread over the epochs); null outside the step record;
- `hours`: time since the polysomnography began; `samples`: accelerometer samples in the epoch.

An epoch without accelerometer samples keeps its stage with null movement; the manifest counts them. Nothing is
filled. Written to OUT_DIR (new, never one a run reads): `epochs.parquet` and `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

STAGES = ("W", "N1", "N2", "N3", "R")
CODES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "N3", 5: "R"}
EPOCH_S = 30
STEP_BIN_S = 600


def table(path: Path, names: list[str]) -> pl.DataFrame:
    """A whitespace- or comma-separated file without a header, as float columns."""
    rows = [line.replace(",", " ").split() for line in path.read_text().splitlines() if line.strip()]
    bad = [r for r in rows if len(r) != len(names)]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} rows without {len(names)} values, first {bad[0]}")
    return pl.DataFrame(np.asarray(rows, dtype=np.float64).reshape(-1, len(names)), schema=names, orient="row")


def epochs(src: Path, sid: str) -> tuple[pl.DataFrame, dict]:
    labels = table(src / "labels" / f"{sid}_labeled_sleep.txt", ["t", "code"])
    motion = table(src / "motion" / f"{sid}_acceleration.txt", ["t", "x", "y", "z"]).sort("t")
    hr = table(src / "heart_rate" / f"{sid}_heartrate.txt", ["t", "hr"]).sort("t")
    steps_path = src / "steps" / f"{sid}_steps.txt"
    steps = table(steps_path, ["t", "steps"]).sort("t") if steps_path.exists() else None
    labels = labels.with_columns((pl.col("t") // EPOCH_S).cast(pl.Int64).alias("epoch"),
                                 pl.col("code").cast(pl.Int64).replace_strict(CODES, default=None, return_dtype=pl.Utf8).alias("stage"))
    counts = {"labelled": labels.height, "unscored_or_other": int(labels["stage"].null_count())}
    labels = labels.filter(pl.col("stage").is_not_null()).unique("epoch", keep="first").sort("epoch")
    motion = motion.with_columns((pl.col("t") // EPOCH_S).cast(pl.Int64).alias("epoch"),
                                 (pl.col("x") ** 2 + pl.col("y") ** 2 + pl.col("z") ** 2).sqrt().alias("mag"))
    motion = motion.with_columns(pl.col("mag").diff().abs().alias("dmag"))
    move = motion.group_by("epoch").agg(enmo=(pl.col("mag") - 1).clip(lower_bound=0).mean(), acc_sd=pl.col("mag").std(),
                                        acc_counts=pl.col("dmag").sum(), samples=pl.len())
    beat = hr.with_columns((pl.col("t") // EPOCH_S).cast(pl.Int64).alias("epoch")).group_by("epoch").agg(
        hr=pl.col("hr").mean(), hr_sd=pl.col("hr").std())
    out = (labels.select("epoch", "stage").join(move, on="epoch", how="left").join(beat, on="epoch", how="left")
           .with_columns(pl.lit(sid).alias("sid"), (pl.col("epoch") * EPOCH_S / 3600).alias("hours"),
                         pl.lit(None, dtype=pl.Float64).alias("eda"), pl.lit(None, dtype=pl.Float64).alias("temp")))
    if steps is not None and steps.height:
        starts = steps["t"].to_numpy()
        at = out["epoch"].to_numpy() * EPOCH_S
        i = np.searchsorted(starts, at, side="right") - 1
        inside = (i >= 0) & (at < starts[np.clip(i, 0, None)] + STEP_BIN_S)
        values = steps["steps"].to_numpy()[np.clip(i, 0, None)]
        out = out.with_columns(pl.Series("steps_10min", np.where(inside, values, np.nan)).fill_nan(None))
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias("steps_10min"))
    out = out.with_columns(pl.col("samples").fill_null(0))
    counts.update({"epochs": out.height, "no_motion": int((out["samples"] == 0).sum()), "no_hr": int(out["hr"].null_count())})
    counts.update({s: int((out["stage"] == s).sum()) for s in STAGES})
    cols = ["sid", "epoch", "hours", "stage", "enmo", "acc_sd", "acc_counts", "hr", "hr_sd", "eda", "temp", "samples", "steps_10min"]
    return out.sort("epoch").select(cols), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", default="")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    people = sorted(p.name.split("_")[0] for p in (args.src / "labels").glob("*_labeled_sleep.txt"))
    if args.people:
        wanted = set(args.people.split(","))
        if wanted - set(people):
            raise SystemExit(f"not in the release: {sorted(wanted - set(people))}")
        people = [p for p in people if p in wanted]
    if not people:
        raise SystemExit(f"no labels/*_labeled_sleep.txt under {args.src}")
    parts, per = [], {}
    for sid in people:
        frame, per[sid] = epochs(args.src, sid)
        parts.append(frame)
        print(f"{sid}: {per[sid]}", flush=True)
    epochs_table = pl.concat(parts)
    args.out.mkdir(parents=True, exist_ok=True)
    epochs_table.write_parquet(args.out / "epochs.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    totals = epochs_table["stage"].value_counts().sort("stage").to_dicts()
    (args.out / "manifest.json").write_text(json.dumps({
        "source": str(args.src), "licence": "ODC-By 1.0 (PhysioNet sleep-accel 1.0.0): attribution to Walch et al. 2019",
        "code": f"scripts/build_sleep_accel_epochs.py at {commit}", "epoch_s": EPOCH_S, "participants": len(per),
        "schema": "build_dreamt_epochs.py's, plus steps_10min; eda and temp null; acc_counts not comparable across devices",
        "stages_kept": totals, "per_participant": per}, indent=1) + "\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
