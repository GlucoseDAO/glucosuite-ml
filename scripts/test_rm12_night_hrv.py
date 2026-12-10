"""rm12_night_hrv: agreement measures on synthetic nights whose truth is known."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import rm12_night_hrv as nh


def nights(watch_from_ref, people=8, per=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(people):
        level = 30 + 8 * p
        for n in range(per):
            ref = level + rng.normal(0, 6)
            rows.append(dict(person=f"p{p}", night=n, ref_rmssd=ref, watch_rmssd=watch_from_ref(ref, rng),
                             ref_hr=60.0 + p, watch_hr=61.0 + p))
    return pl.DataFrame(rows)


def test_a_watch_equal_to_the_ring_plus_an_offset_has_that_bias_and_tracks_both_ways():
    frame = nights(lambda r, rng: r + 5)
    m = nh.measures(frame, "watch_rmssd", "ref_rmssd", np.random.default_rng(1))
    assert m["bias"] == pytest.approx(5) and m["mae"] == pytest.approx(5)
    assert m["between_r"] == pytest.approx(1) and m["within_r"] == pytest.approx(1)
    assert m["null_mae"] > m["mae"]


def test_a_watch_that_knows_the_person_but_not_the_night_tracks_between_not_within():
    frame = nights(lambda r, rng: 0.0).with_columns(watch_rmssd=pl.col("ref_rmssd").mean().over("person") + 0.0)
    frame = frame.with_columns(watch_rmssd=pl.col("watch_rmssd") + pl.Series(np.random.default_rng(2).normal(0, 6, frame.height)))
    m = nh.measures(frame, "watch_rmssd", "ref_rmssd", np.random.default_rng(1))
    assert m["between_r"] > 0.9
    assert abs(m["within_r"]) < 0.3


def test_the_shuffle_stays_inside_each_person():
    frame = nights(lambda r, rng: r)
    out = nh.shuffled_within(frame, "watch_rmssd", np.random.default_rng(0))
    for p in frame["person"].unique():
        mine = (frame["person"] == p).to_numpy()
        assert sorted(out[mine]) == pytest.approx(sorted(frame.filter(pl.col("person") == p)["watch_rmssd"].to_list()))


def test_summary_counts_nights_left_out_for_a_missing_side():
    frame = nights(lambda r, rng: r + 1, people=4, per=6).with_columns(
        watch_rmssd=pl.when(pl.col("night") == 0).then(None).otherwise(pl.col("watch_rmssd")))
    s = nh.summarise(frame, 50, 0)
    row = s.filter(pl.col("pair") == "rmssd").row(0, named=True)
    assert row["nights"] == 20 and row["left_out"] == 4
