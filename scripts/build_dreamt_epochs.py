# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20"]
# ///
"""DREAMT's wrist recordings cut into 30-second sleep epochs with their stage and wrist features (RM10).

    uv run --script scripts/build_dreamt_epochs.py --src DREAMT_DIR --out OUT_DIR [--people S002,S003]

DREAMT_DIR is the PhysioNet release (`dreamt-2.2.0`), read where it lies: one `data_64Hz/<SID>_whole_df.csv` per
participant, Empatica E4 signals at 64 Hz with the polysomnography stage of each sample. Its licence is the
PhysioNet Restricted Health Data License 1.5.0: research use only, access never shared, no attempt to identify
anyone. So OUT_DIR stays on the cluster beside it, nothing of it is committed, and only aggregates are reported.

Per participant, epoch k covers [30k, 30k + 30) s from the recording's start (the release shifts every clock to 0).
`stage` is the stage most samples of the epoch carry, among W, N1, N2, N3, R; epochs of the preparation before
lights out (`P`) and epochs whose majority is not a stage are left out, and counted in the manifest. Features:

- movement: `enmo` (mean of max(|acc| - 1 g, 0), E4 units 1/64 g), `acc_sd` (spread of |acc|), `acc_counts`
  (sum of |acc| changes, a stand-in for actigraphy counts);
- `hr`, `hr_sd` from the E4's heart rate; `eda`; `temp`;
- `hours`: time since the recording began.

The release's IBI column is forward-filled at 64 Hz, so its beats cannot be told apart exactly: no RMSSD here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import polars as pl

STAGES = ("W", "N1", "N2", "N3", "R")
EPOCH_S = 30


def epochs(path: Path, sid: str) -> tuple[pl.DataFrame, dict]:
    df = pl.read_csv(path, columns=["TIMESTAMP", "ACC_X", "ACC_Y", "ACC_Z", "TEMP", "EDA", "HR", "Sleep_Stage"],
                     schema_overrides={"Sleep_Stage": pl.Utf8})
    df = df.with_columns((pl.col("TIMESTAMP") // EPOCH_S).cast(pl.Int64).alias("epoch"),
                         ((pl.col("ACC_X") ** 2 + pl.col("ACC_Y") ** 2 + pl.col("ACC_Z") ** 2).sqrt() / 64).alias("mag"))
    df = df.with_columns(pl.col("mag").diff().abs().alias("dmag"))
    stage = (df.group_by("epoch", "Sleep_Stage").len().sort("epoch", "len", "Sleep_Stage", descending=[False, True, False])
             .group_by("epoch", maintain_order=True).first().select("epoch", pl.col("Sleep_Stage").alias("stage")))
    feats = df.group_by("epoch").agg(
        enmo=(pl.col("mag") - 1).clip(lower_bound=0).mean(), acc_sd=pl.col("mag").std(), acc_counts=pl.col("dmag").sum(),
        hr=pl.col("HR").mean(), hr_sd=pl.col("HR").std(), eda=pl.col("EDA").mean(), temp=pl.col("TEMP").mean(), samples=pl.len())
    out = stage.join(feats, on="epoch").sort("epoch").with_columns(pl.lit(sid).alias("sid"), (pl.col("epoch") * EPOCH_S / 3600).alias("hours"))
    counts = {"epochs": out.height, "preparation": int((out["stage"] == "P").sum()),
              "not_a_stage": int((~out["stage"].is_in(STAGES + ("P",))).sum())}
    kept = out.filter(pl.col("stage").is_in(STAGES))
    counts.update({s: int((kept["stage"] == s).sum()) for s in STAGES})
    return kept.select("sid", "epoch", "hours", "stage", pl.exclude("sid", "epoch", "hours", "stage")), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", default="")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    files = sorted((args.src / "data_64Hz").glob("*_whole_df.csv"))
    if args.people:
        wanted = set(args.people.split(","))
        files = [f for f in files if f.name.split("_")[0] in wanted]
    parts, per = [], {}
    for f in files:
        sid = f.name.split("_")[0]
        frame, per[sid] = epochs(f, sid)
        parts.append(frame)
        print(f"{sid}: {per[sid]}", flush=True)
    table = pl.concat(parts)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out / "epochs.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    totals = table["stage"].value_counts().sort("stage").to_dicts()
    (args.out / "manifest.json").write_text(json.dumps({
        "source": str(args.src), "licence": "PhysioNet Restricted Health Data License 1.5.0: research only, access not shared, stays on the cluster",
        "code": f"scripts/build_dreamt_epochs.py at {commit}", "epoch_s": EPOCH_S, "participants": len(per),
        "stages_kept": totals, "per_participant": per}, indent=1) + "\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
