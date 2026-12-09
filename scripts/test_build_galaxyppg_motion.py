"""build_galaxyppg_motion.py: motion features per window, checked on signals whose answer is known, and on the real
GalaxyPPG zip with the HRV build's windows (GALAXYPPG_ZIP, GALAXYPPG_WINDOWS)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pl = pytest.importorskip("polars")
ZIP = Path(os.environ.get("GALAXYPPG_ZIP", "/nonexistent"))
WINDOWS = Path(os.environ.get("GALAXYPPG_WINDOWS", "/nonexistent"))
real = pytest.mark.skipif(not (ZIP.is_file() and WINDOWS.is_file()), reason="GALAXYPPG_ZIP or GALAXYPPG_WINDOWS unset: not tested")
G = 9.80665


def wrist(seconds: float, hz: float, amp: float, axis: int = 0, fs: float = 25.0, seed: int = 0):
    """A still wrist (gravity on z) with a sine of `hz` on one axis and a little noise; times in ms."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds * 1000, 1000 / fs)
    xyz = np.zeros((len(t), 3)) + rng.normal(0, 0.01, (len(t), 3))
    xyz[:, 2] += G
    xyz[:, axis] += amp * np.sin(2 * np.pi * hz * t / 1000)
    return t, xyz


def test_still_wrist_has_no_enmo_and_little_band_power():
    from build_galaxyppg_motion import window_motion
    t, xyz = wrist(60, 1.5, 0.0)
    m = window_motion(t, xyz, 0, 60, 70.0, 40.0)
    assert m["enmo_mg"] < 5
    assert abs(m["acc_mag_mean"] - G) < 0.05
    assert m["acc_coverage"] == pytest.approx(1.0, abs=0.01)


def test_a_swing_at_the_heart_rate_overlaps_it_and_one_elsewhere_does_not():
    from build_galaxyppg_motion import window_motion
    t, xyz = wrist(60, 1.5, 2.0, axis=1)  # 90 per minute, on the y axis only
    at_hr = window_motion(t, xyz, 0, 60, 90.0, 40.0)
    assert at_hr["motion_peak_hz"] == pytest.approx(1.5, abs=0.05)
    assert at_hr["motion_band_share"] > 0.9
    assert at_hr["hr_overlap_share"] > 0.9
    assert at_hr["peak_minus_hr_bpm"] == pytest.approx(0, abs=3)
    away = window_motion(t, xyz, 0, 60, 60.0, 40.0)  # heart at 60: 1.0 Hz, harmonic 2.0 Hz, swing at 1.5 Hz
    assert away["hr_overlap_share"] < 0.1
    assert away["peak_minus_hr_bpm"] == pytest.approx(30, abs=3)
    harmonic = window_motion(t, xyz, 0, 60, 45.0, 40.0)  # the swing at twice the heart rate still counts
    assert harmonic["hr_overlap_share"] > 0.9


def test_half_coverage_gives_level_but_no_spectrum_and_no_hr_gives_no_overlap():
    from build_galaxyppg_motion import window_motion
    t, xyz = wrist(60, 1.5, 2.0)
    keep = t < 20_000  # a third of the window
    sparse = window_motion(t[keep], xyz[keep], 0, 60, 90.0, 40.0)
    assert sparse["acc_coverage"] < 0.5 and sparse["enmo_mg"] is not None
    assert sparse["motion_band_share"] is None and sparse["hr_overlap_share"] is None
    no_hr = window_motion(t, xyz, 0, 60, None, 40.0)
    assert no_hr["motion_band_share"] is not None and no_hr["hr_overlap_share"] is None
    empty = window_motion(t, xyz, 120_000, 60, 90.0, 40.0)
    assert empty["acc_samples"] == 0 and empty["acc_mag_mean"] is None


def test_mean_hr_only_inside_the_window():
    from build_galaxyppg_motion import mean_hr
    t = np.array([0, 30_000, 59_999, 60_000], dtype=float)
    hr = np.array([60, 70, 80, 200], dtype=float)
    assert mean_hr(t, hr, 0, 60) == pytest.approx(70)
    assert mean_hr(t, hr, 120_000, 60) is None


@real
def test_real_build_has_one_row_per_window(tmp_path):
    import subprocess
    import sys
    script = Path(__file__).with_name("build_galaxyppg_motion.py")
    windows = pl.read_parquet(WINDOWS).filter(pl.col("participant") == "P02")
    sub = tmp_path / "windows.parquet"
    windows.write_parquet(sub)
    subprocess.run([sys.executable, str(script), "--zip", str(ZIP), "--windows", str(sub), "--out", str(tmp_path / "out")], check=True)
    motion = pl.read_parquet(tmp_path / "out" / "motion.parquet")
    keys = ["participant", "session", "window_s", "start_ms"]
    assert set(motion.select(keys).iter_rows()) == set(windows.select(keys).unique().iter_rows())
    rest = motion.filter(pl.col("session").str.starts_with("rest") | (pl.col("session") == "baseline"))
    walk = motion.filter(pl.col("session").str.contains("walk|run|jog"))
    if walk.height and rest.height:
        assert walk["enmo_mg"].median() > rest["enmo_mg"].median()
