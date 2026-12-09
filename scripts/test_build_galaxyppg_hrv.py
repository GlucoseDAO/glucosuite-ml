"""build_galaxyppg_hrv.py: the cleaning and window rules, and the beat finder on the real watch signal (GALAXYPPG_ZIP)."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
ZIP = Path(os.environ.get("GALAXYPPG_ZIP", "/nonexistent"))
real = pytest.mark.skipif(not ZIP.is_file(), reason="GALAXYPPG_ZIP unset or missing: not tested")


def test_clean_keeps_plausible_intervals_close_to_the_one_before():
    from build_galaxyppg_hrv import clean
    t = np.arange(8, dtype=float)
    rr = np.array([800, 810, 250, 820, 1200, 830, 2100, 840], dtype=float)
    kept_t, kept = clean(t, rr)
    # 250 and 2100 are out of range; 820 follows 250 (+228 %), 1200 jumps 46 % over 820, 830 falls 31 % from 1200
    assert kept.tolist() == [800, 810]
    assert kept_t.tolist() == [0, 1]


def test_a_window_gives_values_only_when_its_beats_cover_half_of_it():
    from build_galaxyppg_hrv import window_stats
    rr = np.array([1000.0, 1100.0, 900.0, 1000.0])
    t = np.cumsum(rr)
    full = window_stats(t, rr, 0, 10)
    assert full["coverage"] == 0.4 and full["rmssd_ms"] is None
    some = window_stats(t, rr, 0, 6)
    assert some["rmssd_ms"] == pytest.approx(np.sqrt(np.mean(np.diff(rr) ** 2)))
    assert some["hr"] == pytest.approx(60000 / rr.mean()) and some["sdnn_ms"] == pytest.approx(rr.std(ddof=1))


@real
def test_the_beats_found_do_not_depend_on_the_signal_sign():
    pytest.importorskip("neurokit2", reason="neurokit2 not installed: not tested")
    from build_galaxyppg_hrv import ppg_beats, read
    df = read(zipfile.ZipFile(ZIP), "Dataset/P03/GalaxyWatch/PPG.csv").filter(pl.col("status") == 0).sort("timestamp").head(25 * 600)
    t, x = df["timestamp"].to_numpy().astype(float), df["ppg"].to_numpy().astype(float)
    a_t, a_rr, a = ppg_beats(t, x)
    b_t, b_rr, b = ppg_beats(t, -x)
    assert len(a_t) > 100
    np.testing.assert_array_equal(a_t, b_t)
    assert a["runs"] == b["runs"] and a["flipped"] + b["flipped"] == a["runs"]
    np.testing.assert_array_equal(ppg_beats(t, x, "slope")[0], ppg_beats(t, -x, "slope")[0])


@real
def test_chest_intervals_are_shifted_from_utc_plus_9():
    from build_galaxyppg_hrv import POLAR_OFFSET_MS, polar, read
    z = zipfile.ZipFile(ZIP)
    t, rr = polar(z, "P03")
    raw = read(z, "Dataset/P03/PolarH10/IBI.csv")
    assert (raw["phoneTimestamp"].to_numpy() - t == POLAR_OFFSET_MS).all() and (rr == raw["duration"].to_numpy()).all()
    watch = read(z, "Dataset/P03/GalaxyWatch/PPG.csv")["timestamp"]
    assert abs(t[0] - watch[0]) < 3600 * 1000


@real
def test_best_lag_finds_a_known_shift_of_the_real_chest_signal():
    from build_galaxyppg_hrv import beat_hr, best_lag, clean, polar
    t, rr = clean(*polar(zipfile.ZipFile(ZIP), "P03"))
    ref = beat_hr(t, rr)
    lag, err = best_lag(ref, beat_hr(t - 37_000, rr))
    assert lag == 37 and err == 0
    assert best_lag(ref.head(100), ref) == (None, None)


def test_steepest_rise_is_found_between_samples():
    from build_galaxyppg_hrv import steepest_rise
    step = 10.0
    t = np.arange(0, 1000, step)
    for true in (503.7, 512.0, 498.2):
        x = np.tanh((t - true) / 40.0)  # steepest exactly at `true`
        peak = len(t) - 1
        got = steepest_rise(x, t, int(np.searchsorted(t, true + 150)), step)
        assert abs(got - true) < 1.0, (true, got)
