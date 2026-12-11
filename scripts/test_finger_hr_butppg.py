"""Tests for finger_hr_butppg: the peak counter on pulses of known rate, folds by person, and BUT PPG when present."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("scipy")
pytest.importorskip("polars")
import finger_hr_butppg as m  # noqa: E402

BUT = Path(os.environ.get("BUT_PPG_DIR", "/nonexistent"))


def pulse(bpm: float, seconds: float = 10, noise: float = 0.2, seed: int = 0) -> np.ndarray:
    """A camera-like pulse: a fundamental and a weaker harmonic on a drifting baseline, with noise."""
    t = np.arange(int(seconds * m.FS)) / m.FS
    f = bpm / 60
    rng = np.random.default_rng(seed)
    return (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t + 0.7) + 3 * t / seconds + 120
            + noise * rng.standard_normal(len(t)))


@pytest.mark.parametrize("bpm", [45, 62, 83, 120, 170])
def test_peak_finds_known_rate(bpm):
    got = m.peak_features(pulse(bpm))["hr_peak"]
    assert abs(got - bpm) <= 1.5


def test_clear_pulse_has_clearer_peak_than_noise():
    clear = m.peak_features(pulse(75, noise=0.1))
    noisy = m.peak_features(np.random.default_rng(3).standard_normal(300) + 120)
    assert clear["peak_share"] > noisy["peak_share"]
    assert clear["entropy"] < noisy["entropy"]
    assert clear["autocorr"] > noisy["autocorr"]


def test_folds_keep_each_person_in_one_fold():
    people = np.repeat(np.arange(30), 7)
    f = m.folds(people, 5, seed=7)
    for p in np.unique(people):
        assert len(set(f[people == p].tolist())) == 1
    assert set(f.tolist()) == set(range(5))


def test_mae_ci_brackets_mean():
    err = np.abs(np.random.default_rng(1).normal(0, 5, 200))
    people = np.repeat(np.arange(20), 10)
    mean, lo, hi = m.mae_ci(err, people, n=300)
    assert lo <= mean <= hi


@pytest.mark.skipif(not BUT.exists(), reason="BUT_PPG_DIR unset or missing: not tested")
def test_but_ppg_reads_in_time_order_and_matches_ecg_on_good_records():
    pytest.importorskip("wfdb")
    good = m.load(BUT).filter((m.pl.col("site") == 1) & (m.pl.col("quality") == 1))
    # both storage layouts: the first people's one-sample signals and the later people's R, G, B channels
    d = m.pl.concat([good.filter(m.pl.col("person") < 110).head(10), good.filter(m.pl.col("person") >= 140).head(20)])
    assert d.filter(m.pl.col("person") >= 140).height == 20
    errs = []
    for r in d.iter_rows(named=True):
        x = m.read_ppg(BUT, r["id"])
        assert len(x) == 300
        errs.append(abs(m.peak_features(x)["hr_peak"] - r["hr"]))
    assert np.median(errs) <= 3


@pytest.mark.parametrize("bpm", [50, 75, 110, 150])
def test_beat_counting_finds_known_rate(bpm):
    assert abs(m.interval_hr(m.clean(pulse(bpm, noise=0.1))) - bpm) <= 3


def test_steady_pulse_agrees_with_itself_and_noise_does_not():
    clear = m.peak_features(pulse(72, noise=0.1))
    rng = np.random.default_rng(5)
    noisy = [m.peak_features(rng.standard_normal(300) + 120) for _ in range(20)]
    assert clear["halves_bpm"] <= 3 and clear["beats_vs_peak_bpm"] <= 3
    assert np.median([f["halves_bpm"] for f in noisy]) > clear["halves_bpm"] + 5
    assert np.median([f["beats_vs_peak_bpm"] for f in noisy]) > clear["beats_vs_peak_bpm"] + 5
    assert clear["harmonic2"] > np.median([f["harmonic2"] for f in noisy])


def test_flat_share_sees_a_clipped_camera():
    x = pulse(70, noise=0.05)
    clipped = np.clip(x, None, np.percentile(x, 60))
    assert m.peak_features(clipped)["flat_share"] > m.peak_features(x)["flat_share"] + 0.2
