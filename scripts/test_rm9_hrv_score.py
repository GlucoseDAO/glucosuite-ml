"""rm9_hrv_score.py: agreement against the chest, on the real windows (GALAXYPPG_WINDOWS) and on derived copies."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
import rm9_hrv_score as score

WINDOWS = Path(os.environ.get("GALAXYPPG_WINDOWS", "/nonexistent"))
real = pytest.mark.skipif(not WINDOWS.exists(), reason="GALAXYPPG_WINDOWS unset or missing: not tested")


def chest(windows: pl.DataFrame) -> pl.DataFrame:
    return windows.filter(pl.col("source") == score.REFERENCE)


def with_source(windows: pl.DataFrame, name: str, change) -> pl.DataFrame:
    """The chest's own windows, renamed as a source and changed by `change` (an expression per metric)."""
    copy = chest(windows).with_columns(pl.lit(name).alias("source"), *(change(pl.col(m)).alias(m) for m in score.METRICS))
    return pl.concat([chest(windows), copy])


def row(table: pl.DataFrame, source: str, metric: str, condition: str = "all", window: int = 60) -> dict:
    hit = table.filter((pl.col("source") == source) & (pl.col("metric") == metric)
                       & (pl.col("condition") == condition) & (pl.col("window_s") == window))
    assert hit.height == 1
    return hit.row(0, named=True)


@real
def test_the_chest_against_itself_agrees_exactly():
    windows = pl.read_parquet(WINDOWS)
    table = score.agreement(score.paired(with_source(windows, "copy", lambda c: c)), draws=200, seed=0)
    for metric in score.METRICS:
        r = row(table, "copy", metric)
        assert r["yield"] == 1.0 and r["windows"] == r["reference_windows"]
        assert r["bias"] == 0 and r["mae"] == 0 and r["loa_lo"] == 0 and r["loa_hi"] == 0


@real
def test_an_offset_is_its_own_bias_and_error():
    windows = pl.read_parquet(WINDOWS)
    table = score.agreement(score.paired(with_source(windows, "plus5", lambda c: c + 5)), draws=200, seed=0)
    r = row(table, "plus5", "rmssd_ms")
    assert r["bias"] == pytest.approx(5) and r["mae"] == pytest.approx(5)
    assert r["mae_lo"] == pytest.approx(5) and r["mae_hi"] == pytest.approx(5)
    assert r["loa_lo"] == pytest.approx(5) and r["loa_hi"] == pytest.approx(5)


@real
def test_yield_counts_missing_answers_and_conditions_partition_the_windows():
    windows = pl.read_parquet(WINDOWS)
    ref = chest(windows).filter(pl.col("window_s") == 60)
    keep = ref["start_ms"].to_numpy() % 2 == 0
    def half(c):
        return pl.when(pl.col("start_ms") % 2 == 0).then(c).otherwise(None)
    table = score.agreement(score.paired(with_source(windows, "half", half)), draws=200, seed=0)
    valid = ref.filter(pl.col("hr").is_not_null())
    r = row(table, "half", "hr")
    assert r["reference_windows"] == valid.height
    assert r["windows"] == valid.filter(pl.col("start_ms") % 2 == 0).height
    assert r["yield"] == pytest.approx(r["windows"] / r["reference_windows"])
    parts = [row(table, "half", "hr", c)["reference_windows"] for c in ("still", "motion")]
    assert sum(parts) == r["reference_windows"]
    assert keep.any() and not keep.all()


@real
def test_the_null_is_worse_than_a_faithful_copy_with_noise():
    windows = pl.read_parquet(WINDOWS)
    rng = np.random.default_rng(1)
    ref = chest(windows)
    noisy = ref.with_columns(pl.lit("noisy").alias("source"),
                             *(pl.col(m) + pl.Series(rng.normal(0, 1, ref.height)) for m in score.METRICS))
    table = score.agreement(score.paired(pl.concat([ref, noisy])), draws=200, seed=0)
    r = row(table, "noisy", "rmssd_ms")
    assert r["mae"] < r["null_mae"]


def test_shuffle_stays_within_each_person():
    values = np.arange(10, dtype=float)
    people = np.array(list("aaaaabbbbb"))
    out = score.shuffled(values, people, np.random.default_rng(0))
    assert set(out[:5]) == set(values[:5]) and set(out[5:]) == set(values[5:])


def test_empty_windows_give_an_empty_table():
    empty = pl.DataFrame(schema=dict(participant=pl.Utf8, session=pl.Utf8, window_s=pl.Int64, start_ms=pl.Int64,
                                     source=pl.Utf8, beats=pl.Int64, coverage=pl.Float64,
                                     **{m: pl.Float64 for m in score.METRICS}))
    assert score.agreement(score.paired(empty), draws=10, seed=0).height == 0
