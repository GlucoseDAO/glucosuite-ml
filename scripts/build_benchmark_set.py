#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.0"]
# ///
"""Build the private benchmark set: the held-out people of a MetaboNet split, in the app's units.

    uv run scripts/build_benchmark_set.py --table train.parquet --split manifest_v1.json --out DIR

Reads a MetaboNet table and a split manifest (people marked `tune_new` and `confirm_new` were never
fitted on), and writes one Parquet file per role with the four channels of docs/model-contract.md
(glucose mg/dL, basal U/h, bolus U, carbs g; basal missing for people who inject) plus the watch channels the table carries (heart rate,
steps). Rows keep the table's own five-minute timestamps; nothing is resampled, filled or shifted.

The output is private. MetaboNet grants no right to redistribute its source datasets, and OhioT1DM
is under a data use agreement, so the folder stays on the machine that built it: pass an --out
outside the repository or under the ignored data/output/. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROLES = ("tune_new", "confirm_new")
SCHEMA = "glucowatch-benchmark-set-v2"
# The table stores basal as units delivered in a five-minute row; the app's channel is U/h.
BASAL_ROWS_PER_HOUR = 12
# A person who injects has a long-acting dose in `basal`, written at the step it was given. That is
# not a delivery rate, so it is kept missing, as the exporters' models are trained and served.
INJECTIONS = "MDI"
COLUMNS = {
    "glucose_mgdl": pl.col("CGM"),
    "basal_u_per_h": pl.when(pl.col("insulin_delivery_modality") == INJECTIONS).then(None)
                       .otherwise(pl.col("basal") * BASAL_ROWS_PER_HOUR),
    "bolus_u": pl.col("bolus"),
    "carbs_g": pl.col("carbs"),
    "heart_rate_bpm": pl.col("heartrate"),
    "steps": pl.col("steps"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def commit_of(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def held_out(split: dict) -> pl.DataFrame:
    rows = [(s["subject_id"], s["cohort"], s["role"]) for s in split["subjects"] if s["role"] in ROLES]
    return pl.DataFrame(rows, schema=["subject_id", "cohort", "role"], orient="row")


def build(table: Path, split: dict) -> pl.DataFrame:
    subject = pl.col("source_file").fill_null("unknown") + pl.lit(":") + pl.col("id").cast(pl.Utf8)
    return (
        pl.scan_parquet(table)
        .with_columns(subject.alias("subject_id"))
        .join(held_out(split).lazy(), on="subject_id", how="inner")
        .select("subject_id", "cohort", "role", pl.col("date").alias("time"),
                *(expr.cast(pl.Float32).alias(name) for name, expr in COLUMNS.items()))
        .sort("subject_id", "time")
        .collect()
    )


def summary(frame: pl.DataFrame) -> dict:
    counted = [pl.col(name).is_not_null().sum().alias(name) for name in COLUMNS]
    by_cohort = (frame.group_by("cohort").agg(pl.col("subject_id").n_unique().alias("people"),
                                              pl.len().alias("rows"), *counted).sort("cohort"))
    return {
        "people": frame["subject_id"].n_unique(),
        "rows": frame.height,
        "rows_with_value": {name: int(frame[name].is_not_null().sum()) for name in COLUMNS},
        "cohorts": by_cohort.to_dicts(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", type=Path, required=True, help="MetaboNet table (Parquet)")
    parser.add_argument("--split", type=Path, required=True, help="Split manifest naming each person's role")
    parser.add_argument("--out", type=Path, required=True, help="Private output folder")
    args = parser.parse_args()

    split = json.loads(args.split.read_text())
    expected = {role: sum(1 for s in split["subjects"] if s["role"] == role) for role in ROLES}
    frame = build(args.table, split)
    args.out.mkdir(parents=True, exist_ok=True)

    roles = {}
    for role in ROLES:
        part = frame.filter(pl.col("role") == role).drop("role")
        path = args.out / f"{role}.parquet"
        part.write_parquet(path, compression="zstd")
        roles[role] = {"file": path.name, "sha256": sha256(path), "people_expected": expected[role],
                       **summary(part)}
        if roles[role]["people"] != expected[role]:
            raise SystemExit(f"{role}: {roles[role]['people']} people in the table, {expected[role]} in the split")

    manifest = {
        "schema": SCHEMA,
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "private": True,
        "licence": "No redistribution. MetaboNet grants no rights to its source datasets; each cohort "
                   "keeps its own terms, and OhioT1DM is under a data use agreement.",
        "source": {"table": args.table.name, "table_sha256": sha256(args.table),
                   "table_repository_commit": commit_of(args.table.resolve().parent),
                   "split": args.split.name, "split_schema": split.get("schema"),
                   "split_content_hash": split.get("content_hash"), "split_seed": split.get("split_seed")},
        "builder_commit": commit_of(Path(__file__).resolve().parent),
        "units": {"glucose_mgdl": "mg/dL",
                  "basal_u_per_h": f"U/h (table value x {BASAL_ROWS_PER_HOUR}; missing on rows of "
                                   f"people who inject, modality {INJECTIONS})",
                  "bolus_u": "U", "carbs_g": "g", "heart_rate_bpm": "beats per minute",
                  "steps": "as the table has it"},
        "grid": "the table's own five-minute rows; missing kept missing",
        "roles": roles,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({role: {k: v for k, v in value.items() if k != "cohorts"} for role, value in roles.items()}, indent=2))


if __name__ == "__main__":
    main()
