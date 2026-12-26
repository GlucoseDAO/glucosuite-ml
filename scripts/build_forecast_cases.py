#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "polars>=1.0"]
# ///
"""Cut forecast cases from a benchmark set: one origin per row, with the answer at each horizon.

    uv run --script scripts/build_forecast_cases.py --set DIR/confirm_new.parquet --out CASES_DIR

The set is one role's Parquet file written by `build_benchmark_set.py`. Each person's rows are put
on the five-minute grid, prepared by the masked-history rule of `docs/model-contract.md`, and the
steps that may serve as origins are picked; the glucose reading `n` minutes after each origin
becomes that case's answer. The history itself is not copied: a stream model reads a person's whole
stretch up to the origin, so the cases travel with the set they were cut from, and
`benchmark_heldout.py --targets cases.parquet` scores exactly these origins and these answers
rather than cutting its own.

Why cut them at all, when the scorer can cut origins itself: a case file fixes the comparison. Two
models run months apart are then asked the same questions, a model cannot be helped by a stride
that happens to suit it, and the answers are written down once, so a later run cannot read a value
the set would have let it see.

`cases.parquet` holds `subject_id`, `cohort`, `time` and one `target_<minutes>` column per horizon,
null where the set has no reading there. An origin with no answer at any horizon is not a case.
`manifest.json` records the rule, the source file and its hash, and the counts.

The output is as private as the set: MetaboNet grants no right to redistribute its sources, so pass
an --out outside the repository. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from forecast_history import HORIZONS, STEP_MINUTES, grid, masked_history, origin_clock, origins

SCHEMA = "glucowatch-forecast-cases-v1"
# The scorer's own defaults, so a case file cut with nothing passed asks what the scorer would ask.
CHUNK_STEPS = 12
STRIDE_STEPS = 72
WARM_STEPS = 288
BRIDGE_STEPS = 288
BASAL_CARRY_STEPS = 24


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


def horizons_of(text: str | None) -> tuple[int, ...]:
    """The horizons to answer, in minutes: the scorer's own unless the caller names others."""
    if not text:
        return HORIZONS
    wanted = tuple(int(part) for part in text.replace(" ", "").split(",") if part)
    if not wanted:
        raise SystemExit("--horizons names no horizon")
    bad = [n for n in wanted if n <= 0 or n % STEP_MINUTES]
    if bad:
        raise SystemExit(f"--horizons: {bad} are not positive multiples of {STEP_MINUTES} minutes")
    return tuple(sorted(set(wanted)))


def person_cases(person: pl.DataFrame, horizons: tuple[int, ...], chunk: int, stride: int,
                 warm: int, bridge: int, carry: int) -> list[dict]:
    """One row per origin of this person: its time, and the prepared glucose at each horizon."""
    prepared, start_of = masked_history(grid(person), bridge, carry)
    longest = max(horizons) // STEP_MINUTES
    wanted = origins(prepared, start_of, chunk, stride, warm, longest)
    first = origin_clock(person["time"][0])
    glucose = prepared[:, 0]
    rows = []
    for origin in wanted.tolist():
        answers = {}
        for minutes in horizons:
            value = glucose[origin + minutes // STEP_MINUTES]
            answers[f"target_{minutes}"] = float(value) if np.isfinite(value) else None
        if all(value is None for value in answers.values()):
            continue
        rows.append(dict(time=first + np.timedelta64(origin * STEP_MINUTES, "m"), **answers))
    return rows


def cases_frame(rows: list[dict], horizons: tuple[int, ...]) -> pl.DataFrame:
    """The case table, with its columns in a fixed order and a fixed type whether it is empty or not."""
    schema = {"subject_id": pl.Utf8, "cohort": pl.Utf8, "time": pl.Datetime("us"),
              **{f"target_{minutes}": pl.Float32 for minutes in horizons}}
    return pl.DataFrame(rows, schema=schema).sort("subject_id", "time")


def counts(frame: pl.DataFrame, horizons: tuple[int, ...]) -> dict:
    """How many cases, people and answers there are, overall and per cohort."""
    answered = {f"target_{minutes}": int(frame[f"target_{minutes}"].is_not_null().sum()) for minutes in horizons}
    per_cohort = [dict(cohort=row["cohort"], people=row["people"], cases=row["cases"])
                  for row in (frame.group_by("cohort")
                              .agg(people=pl.col("subject_id").n_unique(), cases=pl.len())
                              .sort("cohort").to_dicts())]
    return dict(cases=frame.height, people=int(frame["subject_id"].n_unique()),
                answered=answered, cohorts=per_cohort)


def build(set_path: Path, out: Path, *, horizons: tuple[int, ...] = HORIZONS, chunk: int = CHUNK_STEPS,
          stride: int = STRIDE_STEPS, warm: int = WARM_STEPS, bridge: int = BRIDGE_STEPS,
          carry: int = BASAL_CARRY_STEPS, people: int | None = None) -> dict:
    """Cut the cases, write `cases.parquet` and `manifest.json`, and return the manifest."""
    frame = pl.read_parquet(set_path)
    missing = [name for name in ("subject_id", "cohort", "time") if name not in frame.columns]
    if missing:
        raise SystemExit(f"{set_path.name}: not a benchmark set role file; it has no {', '.join(missing)}")
    groups = list(frame.group_by("subject_id", maintain_order=True))
    groups = groups[:people] if people else groups
    rows = []
    for key, group in groups:
        for row in person_cases(group, horizons, chunk, stride, warm, bridge, carry):
            rows.append(dict(subject_id=key[0], cohort=group["cohort"][0], **row))
    table = cases_frame(rows, horizons)
    out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out / "cases.parquet")
    manifest = dict(
        schema=SCHEMA, built=datetime.now(timezone.utc).isoformat(timespec="seconds"), private=True,
        licence="No redistribution: the cases name the people of a private benchmark set and carry its readings.",
        source=dict(set=set_path.name, set_sha256=sha256(set_path), set_folder=set_path.parent.name),
        builder_commit=commit_of(Path(__file__).resolve().parent),
        rule=dict(step_minutes=STEP_MINUTES, horizons=list(horizons), chunk_steps=chunk, stride_steps=stride,
                  warm_steps=warm, history_bridge_steps=bridge, history_basal_carry_steps=carry,
                  answer="the prepared glucose at the origin plus the horizon; null where the set has none"),
        **counts(table, horizons))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", type=Path, required=True, help="One role's Parquet file of a benchmark set")
    parser.add_argument("--out", type=Path, required=True, help="Private folder for cases.parquet and manifest.json")
    parser.add_argument("--horizons", help=f"Minutes ahead to answer, comma separated (default {','.join(map(str, HORIZONS))})")
    parser.add_argument("--chunk-steps", type=int, default=CHUNK_STEPS, help="Stream chunk an origin must end")
    parser.add_argument("--stride-steps", type=int, default=STRIDE_STEPS, help="Steps between origins in a stretch (72 = 6 h)")
    parser.add_argument("--warm-steps", type=int, default=WARM_STEPS, help="Steps of a stretch before its first origin")
    parser.add_argument("--bridge-steps", type=int, default=BRIDGE_STEPS, help="Gap in steps that still continues a stretch")
    parser.add_argument("--basal-carry-steps", type=int, default=BASAL_CARRY_STEPS, help="Steps a basal rate is carried")
    parser.add_argument("--people", type=int, help="Only the first N people, for a trial")
    args = parser.parse_args()

    manifest = build(args.set, args.out, horizons=horizons_of(args.horizons), chunk=args.chunk_steps,
                     stride=args.stride_steps, warm=args.warm_steps, bridge=args.bridge_steps,
                     carry=args.basal_carry_steps, people=args.people)
    print(f"{manifest['cases']} cases, {manifest['people']} people, into {args.out}")
    for name, answered in manifest["answered"].items():
        print(f"  {name}: {answered} answered")


if __name__ == "__main__":
    main()
