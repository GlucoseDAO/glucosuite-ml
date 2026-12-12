"""Tests for faceage_overlap's pure parts: nearest pHash and cosine, and the same-person threshold's calibration."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from faceage_overlap import calibrate, chunks, nearest_cosine, nearest_phash, phash_bits, read_faces  # noqa: E402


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


def test_calibration_holds_for_the_nearest_of_many_strangers():
    """The threshold is set so the nearest of `refs` different people passes it for about `false_match` of faces,
    measured here on fresh draws; a per-pair threshold would pass far more."""
    emb, person = clustered(people=400, per=10, spread=0.6)
    refs = 300
    cal = calibrate(emb, person, 0.02, refs)
    rng = np.random.default_rng(11)
    hits = []
    for i in rng.integers(0, len(emb), 2000):
        others = np.flatnonzero(person != person[i])
        hits.append((emb[rng.choice(others, refs)] @ emb[i]).max() >= cal["threshold"])
    assert abs(np.mean(hits) - 0.02) < 0.012 and cal["references"] == refs
    a, b = rng.integers(0, len(emb), 50_000), rng.integers(0, len(emb), 50_000)
    diff = person[a] != person[b]
    per_pair = np.quantile(np.sum(emb[a[diff]] * emb[b[diff]], axis=1), 1 - 0.02)
    assert cal["threshold"] > per_pair


def test_calibration_refuses_too_few_faces_for_the_rate():
    emb, person = clustered(people=30, per=4)
    with pytest.raises(ValueError, match="too few to place"):
        calibrate(emb, person, 0.001, 50)


def test_calibration_refuses_too_few_people():
    emb, person = clustered(people=10)
    with pytest.raises(ValueError, match="only 10 people"):
        calibrate(emb, person, 0.01, 50)


def test_chunks_cover_every_item_once_in_order():
    xs = list(range(23))
    parts = chunks(xs, 4)
    assert sum(parts, []) == xs and len(parts) <= 4 and chunks([], 3) == []


def test_read_faces_matches_phash_and_the_centre_crop(tmp_path):
    """One read gives each file's pHash (as phash_bits computes it) and its centre-80 % crop at 160 px; an empty list
    gives empty arrays of the right shape."""
    pytest.importorskip("imagehash")
    from PIL import Image
    rng = np.random.default_rng(3)
    paths = []
    for k, (w, h) in enumerate([(200, 200), (250, 300)]):
        a = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        a[: h // 2] = 255  # a bright top half, so the crop's position shows
        p = tmp_path / f"{k}.png"
        Image.fromarray(a).save(p)
        paths.append(p)
    bits, crops = read_faces(paths)
    assert bits.shape == (2, 64) and crops.shape == (2, 160, 160, 3) and crops.dtype == np.uint8
    for p, b, c in zip(paths, bits, crops):
        assert (b == phash_bits(p)).all()
        im = Image.open(p).convert("RGB")
        w, h = im.size
        want = np.asarray(im.crop((int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9))).resize((160, 160), Image.BILINEAR))
        assert (c == want).all()
    b0, c0 = read_faces([])
    assert b0.shape == (0, 64) and c0.shape == (0, 160, 160, 3)
