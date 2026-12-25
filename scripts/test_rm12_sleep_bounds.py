"""rm12_sleep_bounds: the night's two times from epoch guesses, and the scoring against PSG."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import rm12_sleep_bounds as sb

EPOCHS = Path(os.environ.get("DREAMT_EPOCHS", "/nonexistent"))
real = pytest.mark.skipif(not EPOCHS.exists(), reason="DREAMT_EPOCHS unset or missing: not tested")


def night(pattern: list[tuple[bool, int]]) -> np.ndarray:
    return np.concatenate([np.full(n, v, bool) for v, n in pattern])


def test_bounds_take_the_first_and_last_sustained_runs():
    sleep = night([(False, 30), (True, 5), (False, 3), (True, 25), (False, 10), (True, 40), (False, 6), (True, 8), (False, 4)])
    onset, end = sb.bounds(sleep, run=20)
    assert onset == 30 + 5 + 3  # the 5-epoch run is too short to open the night
    assert end == 30 + 5 + 3 + 25 + 10 + 40  # the closing 8-epoch run is too short to extend it


def test_bounds_without_a_sustained_run_are_unknown():
    assert sb.bounds(night([(False, 10), (True, 19), (False, 10)]), run=20) == (None, None)
    assert sb.bounds(np.zeros(0, bool), run=20) == (None, None)


def test_bounds_of_a_run_of_exactly_the_length():
    assert sb.bounds(night([(False, 3), (True, 20)]), run=20) == (3, 23)


def test_truth_bounds_are_first_and_last_sleep_epochs():
    assert sb.truth_bounds(night([(False, 4), (True, 1), (False, 2), (True, 3), (False, 5)])) == (4, 10)
    assert sb.truth_bounds(np.zeros(6, bool)) == (None, None)


def test_score_of_a_perfect_guess_is_zero_and_of_a_shift_is_the_shift():
    stages = ["W"] * 40 + ["N2"] * 100 + ["W"] * 30
    table = pl.DataFrame({"sid": ["a"] * len(stages), "epoch": list(range(len(stages))), "stage": stages})
    truth = np.array([s != "W" for s in stages])
    shifted = np.roll(truth, 6)  # six epochs later: onset and final wake both 3 minutes late
    rows = {r["method"]: r for r in sb.score(table, {"perfect": truth, "shifted": shifted}, {"a": (40.0, 30.0)})}
    assert rows["perfect"]["onset_err_min"] == 0 and rows["perfect"]["wake_err_min"] == 0
    assert rows["perfect"]["tst_err_min"] == 0 and rows["perfect"]["kappa"] == pytest.approx(1.0)
    assert rows["shifted"]["onset_err_min"] == 3.0 and rows["shifted"]["wake_err_min"] == 3.0
    assert rows["latency"]["onset_err_min"] == 0 and rows["latency"]["wake_err_min"] == 0
    assert rows["latency"]["kappa"] is None


def test_a_night_with_no_onset_found_is_counted_not_filled():
    stages = ["W"] * 10 + ["N2"] * 30 + ["W"] * 10
    table = pl.DataFrame({"sid": ["a"] * 50, "epoch": list(range(50)), "stage": stages})
    rows = {r["method"]: r for r in sb.score(table, {"none": np.zeros(50, bool)}, {"a": (10.0, 10.0)})}
    assert rows["none"]["found"] is False and rows["none"]["onset_err_min"] is None
    summary = sb.summarise(pl.DataFrame(list(rows.values())), 50, 0)
    assert summary.filter(pl.col("method") == "none")["found"].item() == 0


@real
def test_on_dreamt_every_person_is_scored_once_per_method_and_errors_are_minutes():
    pytest.importorskip("lightgbm")  # the feature method needs it; the data alone is not enough to run this
    pytest.importorskip("sklearn")
    epochs = pl.read_parquet(EPOCHS)
    people = epochs["sid"].unique().sort().to_list()[:15]
    table, out, latency = sb.guesses(epochs.filter(pl.col("sid").is_in(people)), 3, 0)
    scores = pl.DataFrame(sb.score(table, out, latency))
    counts = scores.group_by("method").len()
    assert set(counts["method"]) == {"latency", "cole-kripke", "features"}
    assert counts["len"].n_unique() == 1 and counts["len"][0] <= len(people)
    longest = epochs.filter(pl.col("sid").is_in(people)).group_by("sid").len()["len"].max() * sb.EPOCH_MIN
    for metric in ("onset_err_min", "wake_err_min"):
        values = scores[metric].drop_nulls()
        assert (values >= 0).all() and (values <= longest).all()
