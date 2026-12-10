"""rm12_c24_on_extrasensory: a minute becomes Capture-24-shaped windows, in g at 25 Hz."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")
import rm12_c24_on_extrasensory as ce  # noqa: E402


def test_a_minute_becomes_250_sample_windows_in_g(tmp_path):
    t = np.arange(0, 21000, 40.0)  # 21 s at 25 Hz
    rows = np.stack([t, np.zeros_like(t), np.full_like(t, -500.0), np.full_like(t, 1000.0)], axis=1)
    f = tmp_path / "1.m_watch_acc.dat"
    np.savetxt(f, rows)
    w = ce.minute_windows_g(f)
    assert w.shape == (2, 250, 3)
    assert w[..., 1] == pytest.approx(-0.5) and w[..., 2] == pytest.approx(1.0)


def test_too_short_a_minute_is_none(tmp_path):
    f = tmp_path / "2.m_watch_acc.dat"
    np.savetxt(f, np.zeros((10, 4)))
    assert ce.minute_windows_g(f) is None
