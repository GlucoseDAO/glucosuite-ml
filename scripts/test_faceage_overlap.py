"""Tests for faceage_overlap's pure parts: nearest pHash and cosine, and the same-person threshold's calibration."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from faceage_overlap import calibrate, chunks, nearest_cosine, nearest_phash  # noqa: E402


def test_nearest_phash_finds_the_closest_and_counts_bits():
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 2, (50, 64)).astype(bool)
    train = ref[[3, 17]].copy()
    train[0, :5] ^= True  # 5 bits flipped
    i, d = nearest_phash(train, ref)
    assert i.tolist() == [3, 17] and d.tolist() == [5, 0]


def test_nearest_cosine_picks_the_most_similar():
    ref = np.eye(4, dtype=np.float32)
    train = np.array([[0.1, 0.9, 0, 0], [0, 0, 0.6, 0.8]], np.float32)
    train /= np.linalg.norm(train, axis=1, keepdims=True)
    i, c = nearest_cosine(train, ref)
    assert i.tolist() == [1, 3] and np.allclose(c, [0.9 / np.hypot(0.1, 0.9), 0.8])


def test_nearest_refuses_empty_references():
    with pytest.raises(ValueError):
        nearest_phash(np.zeros((1, 64), bool), np.zeros((0, 64), bool))
    with pytest.raises(ValueError):
        nearest_cosine(np.zeros((1, 4), np.float32), np.zeros((0, 4), np.float32))


def clustered(people=60, per=8, dim=32, spread=0.3, seed=1):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(people, dim))
    emb = np.repeat(centres, per, axis=0) + spread * rng.normal(size=(people * per, dim))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb.astype(np.float32), np.repeat(np.arange(people), per)


def test_calibration_threshold_separates_people_and_keeps_its_false_match_rate():
    emb, person = clustered()
    cal = calibrate(emb, person, 0.01)
    rng = np.random.default_rng(9)
    a, b = rng.integers(0, len(emb), 50_000), rng.integers(0, len(emb), 50_000)
    diff = person[a] != person[b]
    fm = np.mean(np.sum(emb[a[diff]] * emb[b[diff]], axis=1) >= cal["threshold"])
    assert abs(fm - 0.01) < 0.005 and cal["same_person_above"] > 0.9


def test_calibration_refuses_too_few_people():
    emb, person = clustered(people=10)
    with pytest.raises(ValueError, match="only 10 people"):
        calibrate(emb, person, 0.001)


def test_chunks_cover_every_item_once_in_order():
    xs = list(range(23))
    parts = chunks(xs, 4)
    assert sum(parts, []) == xs and len(parts) <= 4 and chunks([], 3) == []
