"""rm12_eating: reading WISDM's raw lines, window features, and the confusion threshold."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import rm12_eating as ea


def test_read_strips_the_line_end_and_keeps_every_column(tmp_path):
    f = tmp_path / "data_1600_accel_watch.txt"
    f.write_text("1600,A,10,1.0,2.0,3.0;\n1600,H,20,0.5,-1.0,9.8;\n")
    frame = ea.read(f)
    assert frame.rows() == [(1600, "A", 10, 1.0, 2.0, 3.0), (1600, "H", 20, 0.5, -1.0, 9.8)]


def test_a_repeated_gesture_shows_as_its_period():
    t = np.arange(ea.WINDOW) / ea.RATE
    xyz = np.stack([np.zeros_like(t), np.zeros_like(t), 9.8 + np.sin(2 * np.pi * t / 2.0)], axis=1)  # along gravity, every 2 s
    feats = ea.window_features(xyz)
    assert feats["ac_lag_s"] == pytest.approx(2.0, abs=0.1)
    assert feats["pow_0.3_1.0"] > 0.9  # 0.5 Hz lies in the lowest band


def test_windows_cut_whole_windows_per_activity():
    n = ea.WINDOW * 2 + 50
    frame = pl.DataFrame({"subject": [1] * n, "activity": ["H"] * n, "t": list(range(n)),
                          "x": np.random.default_rng(0).normal(size=n), "y": [0.0] * n, "z": [9.8] * n})
    out = ea.windows(frame, "accel")
    assert out["k"].to_list() == [0, 1]


def test_confusions_catch_the_share_of_eating_asked():
    frame = pl.DataFrame({"activity": ["H"] * 10 + ["A"] * 10, "eating": [True] * 10 + [False] * 10})
    score = np.concatenate([np.arange(10, 20), np.arange(0, 10)]).astype(float)
    conf = {r["activity"]: r["flagged"] for r in ea.confusions(frame, score, 0.8).iter_rows(named=True)}
    assert conf["soup"] == pytest.approx(0.8, abs=0.1) and conf["walking"] == 0.0
