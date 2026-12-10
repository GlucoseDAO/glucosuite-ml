"""rm12_hr_flag: the label from the chest strap, and flagging at equal coverage."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import rm12_hr_flag as hf

B = Path(os.environ.get("GALAXYPPG_BENCH", "/nonexistent"))
real = pytest.mark.skipif(not (B / "galaxyppg-motion-v1").exists(), reason="GALAXYPPG_BENCH unset or missing: not tested")


def test_flagging_the_wrong_windows_first_leaves_none_wrong():
    y = np.array([False, True, False, True, False])
    err = np.array([1.0, 20.0, 2.0, 15.0, 1.0])
    left, mae = hf.kept_after_flagging(np.array([0, 9, 1, 8, 0.5]), y, err, 0.4)
    assert left == 0.0 and mae == pytest.approx(4 / 3)
    left, _ = hf.kept_after_flagging(np.array([9, 0, 8, 1, 7]), y, err, 0.4)  # flags two right ones
    assert left == pytest.approx(2 / 3)


def test_table_labels_by_the_chest_and_drops_windows_without_both():
    key = dict(participant="P1", session="rest", window_s=60)
    motion = pl.DataFrame([{**key, "start_ms": t, "watch_hr": hr, "peak_minus_hr_bpm": -3.0} for t, hr in ((0, 70.0), (1, 95.0), (2, None))])
    windows = pl.DataFrame([{**key, "start_ms": t, "source": s, "hr": hr} for t, s, hr in
                            ((0, "polar", 72.0), (1, "polar", 80.0), (2, "polar", 70.0), (0, "watch_ppg", 99.0))])
    t = hf.table(motion, windows)
    assert t["start_ms"].to_list() == [0, 1]
    assert t["wrong"].to_list() == [False, True]  # 2 bpm off, then 15 bpm off
    assert t["peak_gap_bpm"].to_list() == [3.0, 3.0]


@real
def test_on_galaxyppg_every_method_scores_the_same_windows():
    frame = hf.table(pl.read_parquet(B / "galaxyppg-motion-v1" / "motion.parquet"),
                     pl.read_parquet(B / "galaxyppg-hrv-v2" / "windows.parquet"))
    out = hf.scores(frame, 5, 0)
    assert {k: len(v) for k, v in out.items()} == {k: frame.height for k in out}
    assert frame["wrong"].sum() > 0 and (frame["err"] >= 0).all()
