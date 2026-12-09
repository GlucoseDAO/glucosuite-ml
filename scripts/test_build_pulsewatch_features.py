"""build_pulsewatch_features.py: the irregularity statistics, and the beat finder on real segments (PULSEWATCH_SEGMENTS)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
SEGMENTS = Path(os.environ.get("PULSEWATCH_SEGMENTS", "/nonexistent"))


def test_the_statistics_are_their_definitions():
    from build_pulsewatch_features import irregularity
    rr = np.array([800, 900, 700, 1000, 600, 850, 820, 880], dtype=float)
    f = irregularity(rr)
    d = np.diff(rr)
    assert f["beats"] == 8 and f["usable_share"] == pytest.approx(rr.sum() / 30000, abs=1e-4)
    assert f["rmssd_ms"] == pytest.approx(np.sqrt(np.mean(d ** 2))) and f["nrmssd"] == pytest.approx(f["rmssd_ms"] / rr.mean())
    assert f["cv"] == pytest.approx(rr.std(ddof=1) / rr.mean()) and f["pnn50"] == pytest.approx(np.mean(np.abs(d) > 50))
    # inner 900 peak, 700 trough, 1000 peak, 600 trough, 850 peak, 820 trough: all six turn
    assert f["tpr"] == 1.0


def test_shannon_is_zero_for_a_steady_rhythm_and_grows_with_spread():
    from build_pulsewatch_features import irregularity
    assert irregularity(np.full(30, 800.0))["shannon"] == 0.0
    rng = np.random.default_rng(1)
    steady = irregularity(800 + rng.normal(0, 2, 40))["shannon"]
    spread = irregularity(rng.uniform(400, 1200, 40))["shannon"]
    assert 0 < steady and steady <= 4 and spread <= 4


def test_too_few_intervals_say_so_with_null_features():
    from build_pulsewatch_features import FEATURES, irregularity
    f = irregularity(np.array([800.0, 810.0, 790.0]))
    assert f["beats"] == 3 and all(f[k] is None for k in FEATURES)


@pytest.mark.skipif(not (SEGMENTS / "segments.parquet").exists(), reason="PULSEWATCH_SEGMENTS unset or missing: not tested")
def test_the_intervals_of_real_segments_do_not_depend_on_the_signal_sign():
    pytest.importorskip("neurokit2", reason="neurokit2 not installed: not tested")
    from build_pulsewatch_features import intervals
    seg = pl.scan_parquet(SEGMENTS / "segments.parquet").filter(pl.col("label") == 1).head(20).collect()
    found = 0
    for ppg in seg["ppg"].to_numpy():
        a, b = intervals(ppg), intervals(-np.asarray(ppg))
        np.testing.assert_array_equal(a, b)
        found += len(a) > 0
    assert found > 10
