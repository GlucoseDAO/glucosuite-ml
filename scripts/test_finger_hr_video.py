"""Tests for finger_hr_video: a sub-step pulse survives the video round trip."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("imageio")
pytest.importorskip("imageio_ffmpeg")
pytest.importorskip("cv2")
pl = pytest.importorskip("polars")
import finger_hr_video as fv  # noqa: E402


def test_banded_column_keeps_the_fraction():
    for v in (232.0, 232.25, 232.7, 254.99):
        assert abs(fv.banded(v).mean() - v) <= 1 / fv.H


def test_sub_step_pulse_survives_the_codec(tmp_path):
    t = np.arange(300) / fv.FPS
    # a pulse of 0.7 steps peak to peak in all three colours, as on a real fingertip (the reference recording's red,
    # green and blue each move about 0.3 steps, together); a red-only pulse this small is lost in H.264's colour planes
    pulse = 0.35 * np.sin(2 * np.pi * 1.3 * t)
    red = 232.5 + pulse
    pl.DataFrame({"t_ns": (t * 1e9).astype(np.int64), "red_mean": red, "green_mean": 60.2 + pulse,
                  "blue_mean": 43.6 + pulse}).write_csv(tmp_path / "r.csv")
    fv.make(str(tmp_path / "r.csv"), str(tmp_path / "r.mp4"), crf=4)
    got = fv.red_means(str(tmp_path / "r.mp4"))
    assert len(got) == 300
    assert np.corrcoef(got, red)[0, 1] > 0.9
