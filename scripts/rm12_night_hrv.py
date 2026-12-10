# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""Does a night of a watch's raw pulse follow a ring's nightly HRV? Agreement by person and night (RM12).

    uv run --script scripts/rm12_night_hrv.py --nights NIGHTS.parquet --out OUT_DIR [--draws 5000] [--seed 0]

NIGHTS has one row per person and night: `person`, `night`, the watch's `watch_rmssd` and `watch_hr` (from its raw
PPG inside the ring's sleep window) and the ring's `ref_rmssd` and `ref_hr`. A night missing either side of a pair is
left out of that pair, and counted.

For each pair (RMSSD in ms, heart rate in bpm):
- bias and MAE over nights, with 95 % bootstrap intervals over people;
- the null: each person's watch nights paired with their own other nights at random (shuffled within person),
  so an MAE no lower than the null's carries nothing of the night;
- between people: the correlation of person means (does the watch tell who has a high HRV);
- within a person: the correlation of each night's deviation from the person's own mean, pooled (does it follow a
  person's good and bad nights, the trend a user would read). People with fewer than 5 nights are left out of this
  one.
Written to OUT_DIR: `summary.csv`, `run.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

PAIRS = {"rmssd": ("watch_rmssd", "ref_rmssd"), "hr": ("watch_hr", "ref_hr")}
MIN_NIGHTS = 5


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def shuffled_within(frame: pl.DataFrame, column: str, rng: np.random.Generator) -> np.ndarray:
    """`column` with each person's values permuted among that person's own rows."""
    out = frame[column].to_numpy().astype(float).copy()
    people = frame["person"].to_numpy()
    for p in np.unique(people):
        idx = np.flatnonzero(people == p)
        out[idx] = out[rng.permutation(idx)]
    return out


def measures(frame: pl.DataFrame, watch: str, ref: str, rng: np.random.Generator) -> dict:
    w = frame[watch].to_numpy().astype(float)
    r = frame[ref].to_numpy().astype(float)
    means = frame.group_by("person").agg(pl.col(watch).mean().alias("w"), pl.col(ref).mean().alias("r"))
    dev = (frame.with_columns(n=pl.len().over("person")).filter(pl.col("n") >= MIN_NIGHTS)
           .with_columns(dw=pl.col(watch) - pl.col(watch).mean().over("person"),
                         dr=pl.col(ref) - pl.col(ref).mean().over("person")))
    return dict(bias=float(np.mean(w - r)), mae=float(np.mean(np.abs(w - r))),
                null_mae=float(np.mean(np.abs(shuffled_within(frame, watch, rng) - r))),
                between_r=corr(means["w"].to_numpy(), means["r"].to_numpy()),
                within_r=corr(dev["dw"].to_numpy(), dev["dr"].to_numpy()))


def summarise(nights: pl.DataFrame, draws: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name, (watch, ref) in PAIRS.items():
        frame = nights.filter(pl.col(watch).is_not_null() & pl.col(ref).is_not_null()
                              & pl.col(watch).is_not_nan() & pl.col(ref).is_not_nan()).sort("person", "night")
        if frame.is_empty():
            continue
        point = measures(frame, watch, ref, rng)
        people = frame["person"].unique().to_numpy()
        groups = {p: frame.filter(pl.col("person") == p) for p in people}
        boot: dict[str, list] = {k: [] for k in point}
        for b in range(draws):
            pick = rng.choice(people, len(people))
            sample = pl.concat([groups[p].with_columns(person=pl.lit(f"{p}#{i}")) for i, p in enumerate(pick)])
            for k, v in measures(sample, watch, ref, rng).items():
                if v is not None:
                    boot[k].append(v)
        row = dict(pair=name, people=len(people), nights=frame.height, left_out=nights.height - frame.height)
        for k, v in point.items():
            row[k] = v
            if boot[k]:
                row[f"{k}_lo"], row[f"{k}_hi"] = (float(x) for x in np.percentile(boot[k], [2.5, 97.5]))
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    nights = pl.read_parquet(args.nights)
    missing = [c for c in ("person", "night", *[c for p in PAIRS.values() for c in p]) if c not in nights.columns]
    if missing:
        raise SystemExit(f"{args.nights}: no column {', '.join(missing)}; refusing")
    summary = summarise(nights, args.draws, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(nights=args.nights.name, draws=args.draws, seed=args.seed,
                                                       min_nights_within=MIN_NIGHTS), indent=2) + "\n")
    with pl.Config(tbl_cols=30, tbl_width_chars=300, float_precision=3):
        print(summary)


if __name__ == "__main__":
    main()
