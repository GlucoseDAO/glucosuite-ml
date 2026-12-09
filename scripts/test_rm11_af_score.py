"""rm11_af_score.py: its AUROC, its threshold and the subject split, on derived cases."""
from __future__ import annotations

import numpy as np
import pytest

pl = pytest.importorskip("polars")
import rm11_af_score as score


def test_auroc_is_one_when_every_positive_outscores_every_negative_and_half_for_ties():
    truth = np.array([0, 0, 1, 1])
    assert score.auroc(truth, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert score.auroc(truth, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert score.auroc(truth, np.ones(4)) == pytest.approx(0.5)


def test_auroc_matches_the_pairwise_count():
    rng = np.random.default_rng(3)
    truth = rng.integers(0, 2, 200)
    values = np.round(rng.normal(truth, 1.0), 1)  # rounding makes ties
    pos, neg = values[truth == 1], values[truth == 0]
    pairs = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    assert score.auroc(truth, values) == pytest.approx(pairs)


def test_auroc_without_one_class_is_unknown():
    assert np.isnan(score.auroc(np.ones(3, dtype=int), np.arange(3.0)))


def test_youden_finds_the_separating_cut():
    truth = np.array([0] * 50 + [1] * 50)
    values = np.concatenate([np.linspace(0, 1, 50), np.linspace(2, 3, 50)])
    cut = score.youden_threshold(truth, values)
    assert 1 < cut <= 2
    assert np.all((values >= cut) == (truth == 1))


def test_a_separable_case_is_found_by_subject_and_majority_stays_at_chance():
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    rows = []
    for s in range(20):
        af = s < 6
        for _ in range(30):
            base = rng.normal(0.3 if af else 0.05, 0.03)
            rows.append(dict(subject=f"s{s}", label=1 if af else 0, beats=30, usable_share=1.0, mean_rr_ms=800.0,
                             rmssd_ms=base * 800, nrmssd=base, cv=base, pnn50=base, tpr=0.5 + base, shannon=2 + base))
    table = pl.DataFrame(rows)
    calls = score.out_of_fold(table, folds=4, seed=0)
    summary = score.summarise(table, calls, draws=50, seed=0)
    by = {r["method"]: r for r in summary.iter_rows(named=True)}
    assert by["majority"]["auroc"] == pytest.approx(0.5) and by["majority"]["sensitivity"] == 0
    assert by["nrmssd"]["auroc"] > 0.95 and by["features"]["auroc"] > 0.95
    assert by["features"]["af_subjects"] == 6 and by["features"]["subjects"] == 20
