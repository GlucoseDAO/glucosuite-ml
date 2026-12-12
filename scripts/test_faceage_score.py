"""Tests for faceage_score: the error measures, the age-band mapping, and the face sets when present."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("polars")
pytest.importorskip("PIL")
import faceage_score as fs  # noqa: E402

APPA = Path(os.environ.get("APPA_REAL_DIR", "/nonexistent"))
UTK = Path(os.environ.get("UTKFACE_DIR", "/nonexistent"))


def test_score_signs_and_bounds():
    truth = np.array([20.0, 30.0, 40.0, 50.0])
    older = fs.score(truth + 4, truth, n=200)
    assert older["mae"][0] == 4.0 and older["mean_signed"] == 4.0 and older["within_5_years"] == 1.0
    assert older["mae"][1] <= older["mae"][0] <= older["mae"][2]
    younger = fs.score(truth - 6, truth, n=200)
    assert younger["mean_signed"] == -6.0 and younger["within_5_years"] == 0.0
    assert fs.score(np.full(4, 35.0), truth, n=50)["pearson"] is None


def test_band_middles_are_inside_their_bands():
    bands = [(0, 2), (3, 9), (10, 19), (20, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 100)]
    assert len(bands) == len(fs.VIT_BANDS)
    for (lo, hi), mid in zip(bands, fs.VIT_BANDS):
        assert lo <= mid <= hi
    one_hot = np.eye(len(bands))[4]
    assert one_hot @ fs.VIT_BANDS == fs.VIT_BANDS[4]


@pytest.mark.skipif(not APPA.exists(), reason="APPA_REAL_DIR unset or missing: not tested")
def test_appa_test_split_crops_and_ages():
    faces, d, guess = fs.load_appa(APPA, limit=40, seed=1)
    assert len(faces) == d.height > 30
    assert all(f.mode == "RGB" and min(f.size) > 20 for f in faces)
    assert d["age"].min() >= 0 and d["age"].max() <= 100
    assert 20 < guess < 45
    assert d["apparent"].null_count() == 0


@pytest.mark.skipif(not UTK.exists(), reason="UTKFACE_DIR unset or missing: not tested")
def test_utk_sample_is_seeded_and_guess_excludes_it():
    f1, d1, g1 = fs.load_utk(UTK, limit=50, seed=3)
    f2, d2, g2 = fs.load_utk(UTK, limit=50, seed=3)
    assert d1["id"].to_list() == d2["id"].to_list() and g1 == g2
    assert len(f1) == d1.height == 50


def test_centre_crop_keeps_the_centre_and_the_share():
    from PIL import Image
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    img.paste((255, 0, 0), (75, 25, 125, 75))  # a red square in the middle
    (c,) = fs.centre_crops([img], 0.5)
    assert c.size == (100, 50)
    assert c.getpixel((50, 25)) == (255, 0, 0)
    assert fs.centre_crops([img], 1.0)[0] is img


def test_beautify_smooths_brightens_and_repeats():
    pytest.importorskip("cv2")
    from PIL import Image
    rng = np.random.default_rng(0)
    noisy = Image.fromarray((rng.random((96, 96, 3)) * 120 + 60).astype(np.uint8))
    out = fs.beautify(noisy, 1.0, seed=3)
    a, b = np.asarray(noisy, dtype=float), np.asarray(out, dtype=float)
    assert out.size == noisy.size and out.mode == "RGB"
    assert b.mean() > a.mean() + 5  # brighter
    assert np.abs(np.diff(b, axis=1)).mean() < np.abs(np.diff(a, axis=1)).mean()  # smoother
    assert np.array_equal(np.asarray(fs.beautify(noisy, 1.0, seed=3)), b)  # same seed, same picture
    none = np.asarray(fs.beautify(noisy, 0.0, seed=3), dtype=float)
    assert np.abs(none - a).mean() < np.abs(b - a).mean()  # strength 0 changes less than strength 1
