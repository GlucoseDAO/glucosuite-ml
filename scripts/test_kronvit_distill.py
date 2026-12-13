"""Tests for kronvit_distill.aligned_features, which pairs each training face with the teacher's feature of that face."""
import numpy as np
import pytest

from kronvit_distill import aligned_features

IDS = np.array(["a", "b", "c", "d"])
FEATS = np.arange(12, dtype=np.float32).reshape(4, 3)


def test_rows_follow_the_requested_order():
    want = ["c", "a", "d"]
    got = aligned_features(IDS, FEATS, want)
    for k, row in zip(want, got):
        assert np.array_equal(row, FEATS[list(IDS).index(k)])


def test_shuffled_store_gives_the_same_rows():
    perm = np.array([2, 0, 3, 1])
    want = list(IDS)
    assert np.array_equal(aligned_features(IDS[perm], FEATS[perm], want), aligned_features(IDS, FEATS, want))


def test_missing_id_refused():
    with pytest.raises(ValueError, match="no teacher feature"):
        aligned_features(IDS, FEATS, ["a", "zz"])


def test_duplicate_id_refused():
    with pytest.raises(ValueError, match="twice"):
        aligned_features(np.array(["a", "a", "c", "d"]), FEATS, ["c"])


def test_length_mismatch_refused():
    with pytest.raises(ValueError, match="feature rows"):
        aligned_features(IDS[:3], FEATS, ["a"])
