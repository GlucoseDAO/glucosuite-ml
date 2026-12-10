"""score_rppg_ubfc.py: heart rate and RMSSD on a synthetic pulse whose answer is known."""
import numpy as np
import pytest

pytest.importorskip("scipy")


def pulse_with_beats(ibi_ms, fs=30.0):
    """A pulse wave whose beats fall at the given intervals: one cosine cycle per beat."""
    t_beats = np.concatenate([[0.0], np.cumsum(ibi_ms) / 1000])
    t = np.arange(0, t_beats[-1], 1 / fs)
    k = np.searchsorted(t_beats, t, side="right") - 1
    phase = (t - t_beats[k]) / np.diff(t_beats)[k]
    return np.cos(2 * np.pi * phase)


def test_heart_rate_of_a_steady_pulse():
    from score_rppg_ubfc import heart_rate
    x = pulse_with_beats(np.full(40, 750.0))  # 80 bpm for 30 s
    assert heart_rate(x, 30.0) == pytest.approx(80.0, abs=1.0)


def test_rmssd_follows_beat_to_beat_change():
    from score_rppg_ubfc import rmssd
    steady = pulse_with_beats(np.full(40, 800.0))
    alternating = pulse_with_beats(np.tile([760.0, 840.0], 20))  # successive differences of 80 ms
    assert rmssd(steady, 30.0) < 25  # 30 fps quantises peaks to 33 ms
    assert rmssd(alternating, 30.0) == pytest.approx(80.0, abs=25)
    assert rmssd(alternating, 30.0) > rmssd(steady, 30.0)
    assert rmssd(pulse_with_beats(np.full(5, 800.0)), 30.0) is None  # too few beats is unknown, not zero
