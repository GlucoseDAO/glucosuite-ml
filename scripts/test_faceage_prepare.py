"""Tests for faceage_prepare: the per-year cap, the held split, and the B3FD and AFAD readers on the real sets."""
from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("polars")
pytest.importorskip("PIL")
import faceage_prepare as fpr  # noqa: E402

RAW = Path(os.environ.get("FACEAGE_RAW_DIR", "/nonexistent"))


def test_capped_keeps_at_most_n_per_year_and_repeats():
    cands = [{"age": a + f, "k": i} for i, (a, f) in enumerate([(20, 0.0)] * 7 + [(20, 0.6)] * 3 + [(61, 0.2)] * 2)]
    got = fpr.capped(cands, 4)
    by = Counter(int(c["age"]) for c in got)
    assert by == {20: 4, 61: 2}
    assert [c["k"] for c in got] == [c["k"] for c in fpr.capped(cands, 4)]
    assert fpr.capped([], 3) == [] and len(fpr.capped(cands, 100)) == len(cands)


def test_held_is_a_stable_tenth():
    groups = [f"g{i}" for i in range(5000)]
    share = sum(fpr.held(g) for g in groups) / len(groups)
    assert 0.08 < share < 0.12 and [fpr.held(g) for g in groups[:50]] == [fpr.held(g) for g in groups[:50]]


@pytest.mark.skipif(not (RAW / "afad" / "AFAD-Full").exists(), reason="FACEAGE_RAW_DIR unset or no AFAD: not tested")
def test_afad_reads_age_from_the_folder(tmp_path):
    rows, skipped = [], Counter()
    (tmp_path / "img").mkdir()
    fpr.afad(RAW, tmp_path, rows, skipped, per_year=2, ages=(15, 40, 70))
    assert sorted(int(r["age"]) for r in rows) == [15, 15, 40, 40, 70, 70] and all(r["source"] == "afad" for r in rows)
    assert all(not r["group"].endswith(".jpg") for r in rows)
    assert all((tmp_path / "img" / f"{r['id']}.jpg").exists() for r in rows)


@pytest.mark.skipif(not (RAW / "b3fd" / "B3FD_metadata").exists(), reason="FACEAGE_RAW_DIR unset or no B3FD: not tested")
def test_b3fd_ages_and_people(tmp_path):
    rows, skipped = [], Counter()
    (tmp_path / "img").mkdir()
    fpr.b3fd(RAW, tmp_path, rows, skipped, per_year=1)
    ages = [int(r["age"]) for r in rows]
    assert len(ages) == len(set(ages)) and min(ages) >= 1 and max(ages) <= 100 and len(ages) > 60
    assert all(r["group"].startswith("b3fd_") and len(r["group"]) > 5 for r in rows)
