# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""Two sleep methods compared person by person, on the people both of them scored (RM10).

    uv run --script scripts/sleep_paired_compare.py --scores SCORES.csv [--scores SCORES.csv ...] \
        --reference METHOD --out OUT_DIR [--draws 5000] [--seed 0]

SCORES.csv is what `rm10_sleep_score.py` and `rm10_asleep_score.py` write: one row per person, task and method,
with accuracy, Cohen's kappa and macro F1. Several files are read as one table, so a method scored in a run of
its own compares with the controls without rescoring them.

A mean of two means says nothing about whether one method beats the other, because people differ far more than
methods do: a night that every method reads well lifts them all. So each method is set against the reference on
the people both scored, the difference taken per person, and the interval drawn over people by bootstrap. The
comparison is only as paired as the people are: a method that scored fewer people is compared on those, and the
count is in the table.

Writes OUT_DIR/paired.csv: task, method, reference, people, metric, difference, its 95 % interval, and in how
many of the people the method came out ahead. A positive difference means the method beat the reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

METRICS = ("accuracy", "kappa", "macro_f1")


def paired(scores: pl.DataFrame, reference: str, draws: int = 5000, seed: int = 0) -> pl.DataFrame:
    """Every method against the reference, task by task, over the people both of them scored."""
    if reference not in set(scores["method"]):
        raise SystemExit(f"no method called {reference} in the scores: {sorted(set(scores['method']))}")
    rng = np.random.default_rng(seed)
    rows = []
    for task in sorted(set(scores["task"].cast(pl.Utf8))):
        here = scores.with_columns(pl.col("task").cast(pl.Utf8)).filter(pl.col("task") == task)
        base = here.filter(pl.col("method") == reference)
        if base.height == 0:
            continue
        for method in sorted(set(here["method"]) - {reference}):
            mine = here.filter(pl.col("method") == method)
            both = mine.join(base, on="person", how="inner", suffix="_ref").sort("person")
            if both.height == 0:
                continue
            picks = rng.integers(0, both.height, (draws, both.height))
            for metric in METRICS:
                gap = both[metric].to_numpy() - both[f"{metric}_ref"].to_numpy()
                boot = gap[picks].mean(1)
                rows.append(dict(task=task, method=method, reference=reference, people=both.height, metric=metric,
                                 difference=float(gap.mean()), lo=float(np.percentile(boot, 2.5)),
                                 hi=float(np.percentile(boot, 97.5)), ahead_in=int((gap > 0).sum())))
    if not rows:
        raise SystemExit(f"nothing to compare against {reference}")
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scores", type=Path, action="append", required=True)
    parser.add_argument("--reference", required=True, help="the method the others are measured against")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scores = pl.concat([pl.read_csv(path) for path in args.scores], how="vertical_relaxed")
    table = paired(scores, args.reference, args.draws, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / "paired.csv")
    with pl.Config(tbl_rows=100, tbl_cols=12, tbl_width_chars=200, float_precision=3):
        print(table)


if __name__ == "__main__":
    main()
