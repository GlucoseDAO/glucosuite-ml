# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""Does HRV from the wrist agree with the chest ECG? Scores GalaxyPPG's windows against the Polar H10 (RM9).

    uv run --script scripts/rm9_hrv_score.py --windows WINDOWS.parquet --out OUT_DIR [--draws 5000] [--seed 0]

WINDOWS is what `build_galaxyppg_hrv.py` wrote: one row per participant, session, window length, window start
and source, `polar` the reference. Each other source's window is paired with the chest's same window. For every
source, metric (hr, rmssd_ms, sdnn_ms), window length and condition (still, motion, all):

- yield: the share of the chest's valid windows the source also gives a value for (null is a missing answer,
  never a zero);
- on the windows both have: bias (source minus chest), mean absolute error, 95 % limits of agreement
  (bias +- 1.96 SD), the mean absolute percentage error, and the MAE's 95 % bootstrap interval over people;
- a null: the same MAE after pairing each source window with a different window of the same person and
  condition (shuffled within person). An MAE near the null says the source tracks the person, not the window.

Motion is the sessions walking, jogging and running; every other session is still. Written to OUT_DIR:
`agreement.csv` and `run.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

REFERENCE = "polar"
METRICS = ("hr", "rmssd_ms", "sdnn_ms")
MOTION = ("walking", "jogging", "running")
KEY = ("participant", "session", "window_s", "start_ms")


def paired(windows: pl.DataFrame) -> pl.DataFrame:
    """Each non-reference window beside the chest's same window, with its condition."""
    chest = windows.filter(pl.col("source") == REFERENCE).select(*KEY, *(pl.col(m).alias(f"ref_{m}") for m in METRICS))
    other = windows.filter(pl.col("source") != REFERENCE)
    return (other.join(chest, on=list(KEY), how="inner")
            .with_columns(condition=pl.when(pl.col("session").is_in(MOTION)).then(pl.lit("motion")).otherwise(pl.lit("still"))))


def shuffled(values: np.ndarray, people: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The values permuted within each person, so every pairing stays inside one person."""
    out = values.copy()
    for person in np.unique(people):
        where = np.flatnonzero(people == person)
        out[where] = values[rng.permutation(where)]
    return out


def agreement(pairs: pl.DataFrame, draws: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    groups = [("all", pairs)] + [(c, pairs.filter(pl.col("condition") == c)) for c in ("still", "motion")]
    for condition, part in groups:
        for (source, window), block in sorted(part.group_by("source", "window_s"), key=lambda g: g[0]):
            for metric in METRICS:
                reference_valid = block.filter(pl.col(f"ref_{metric}").is_not_null())
                both = reference_valid.filter(pl.col(metric).is_not_null())
                row = dict(source=source, window_s=window, condition=condition, metric=metric,
                           reference_windows=reference_valid.height, windows=both.height,
                           people=both["participant"].n_unique(),
                           yield_=both.height / reference_valid.height if reference_valid.height else None)
                if both.height >= 2:
                    est, ref = both[metric].to_numpy(), both[f"ref_{metric}"].to_numpy()
                    people = both["participant"].to_numpy()
                    diff = est - ref
                    sd = float(diff.std(ddof=1))
                    names = np.unique(people)
                    per = {p: (np.abs(diff[people == p]).sum(), (people == p).sum()) for p in names}
                    picks = rng.integers(0, len(names), (draws, len(names)))
                    sums = np.array([per[p][0] for p in names]); counts = np.array([per[p][1] for p in names])
                    boot = sums[picks].sum(1) / counts[picks].sum(1)
                    null = np.abs(shuffled(est, people, rng) - ref)
                    row.update(bias=float(diff.mean()), mae=float(np.abs(diff).mean()),
                               mae_lo=float(np.percentile(boot, 2.5)), mae_hi=float(np.percentile(boot, 97.5)),
                               loa_lo=float(diff.mean() - 1.96 * sd), loa_hi=float(diff.mean() + 1.96 * sd),
                               mape=float(100 * np.mean(np.abs(diff) / ref)), null_mae=float(null.mean()))
                rows.append(row)
    table = pl.DataFrame(rows)
    return table.rename({"yield_": "yield"}) if table.height else table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    table = agreement(paired(pl.read_parquet(args.windows)), args.draws, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / "agreement.csv")
    (args.out / "run.json").write_text(json.dumps(dict(windows=str(args.windows.name), draws=args.draws, seed=args.seed,
                                                       motion=list(MOTION), reference=REFERENCE), indent=2) + "\n")
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=2):
        print(table.filter(pl.col("window_s") == 60))


if __name__ == "__main__":
    main()
