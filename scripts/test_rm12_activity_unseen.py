"""rm12_activity_unseen: resampling, the label order, and a minute's windows."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
import rm12_activity_unseen as au  # noqa: E402


def test_resample_puts_samples_on_a_20_hz_grid():
    t = np.arange(0, 2000, 40.0)  # 25 Hz for 2 s
    xyz = np.stack([t, 2 * t, np.zeros_like(t)], axis=1)
    out = au.resample(t, xyz)
    assert len(out) == 40  # 0 .. 1950 ms in 50 ms steps (the last sample is at 1960)
    assert out[:, 0] == pytest.approx(np.arange(40) * 50.0)
    assert out[:, 1] == pytest.approx(np.arange(40) * 100.0)


def test_eating_wins_over_sitting_and_unlabelled_is_none():
    assert au.label_of({"label:EATING": 1, "label:SITTING": 1}) == "eating"
    assert au.label_of({"label:SITTING": 1, "label:OR_standing": 0}) == "sitting"
    assert au.label_of({"label:SITTING": 0}) is None


def test_a_minute_becomes_whole_windows_in_m_per_s2(tmp_path):
    t = np.arange(0, 21000, 40.0)  # 21 s at 25 Hz
    rows = np.stack([t, np.zeros_like(t), np.zeros_like(t), np.full_like(t, 1000.0)], axis=1)  # 1 g on z
    f = tmp_path / "1.m_watch_acc.dat"
    np.savetxt(f, rows)
    w = au.minute_windows(f)
    assert w.shape == (2, 200, 3)
    assert w[..., 2] == pytest.approx(9.81)


def test_alignment_recovers_a_renamed_and_flipped_axis():
    source = np.array([9.0, -3.0, 1.0])
    truth = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], float)  # how the other watch names the axes
    target = truth @ source
    m = au.align_axes(source, target)
    assert m @ target == pytest.approx(source)
    assert len(au.signed_permutations()) == 48
