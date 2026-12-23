"""Tests for faceage_package_dinov3: the app's preparation reproduces the chosen centre crop, and bad shares refuse."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("PIL")
pytest.importorskip("polars")
import faceage_package_dinov3 as fp  # noqa: E402
from PIL import Image  # noqa: E402


def test_resize_for_the_chosen_shares_and_refusals():
    assert [fp.resize_for(s) for s in (1.0, 0.8, 0.65, 0.5)] == [224, 280, 345, 448]
    for bad in (0.0, 0.2, 1.2):
        with pytest.raises(ValueError):
            fp.resize_for(bad)


@pytest.mark.parametrize("share", [1.0, 0.8, 0.65])
def test_app_preparation_matches_crop_then_resize(share):
    """A smooth picture: the app's resize-then-centre-crop must equal cutting the centre share and resizing it to 224,
    up to resampling (a large error would mean the manifest feeds the model another framing than it was scored on)."""
    y, x = np.mgrid[0:400, 0:360].astype(np.float32)
    img = Image.fromarray((np.stack([x / 360, y / 400, (x + y) / 760], -1) * 255).astype(np.uint8))
    got = fp.app_pixels(img, fp.resize_for(share))
    w, h = img.size
    side = min(w, h) * share
    box = ((w - side) / 2, (h - side) / 2, (w + side) / 2, (h + side) / 2)
    want = np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR, box=box), np.float32).transpose(2, 0, 1) / 255
    assert got.shape == (3, 224, 224) and got.min() >= 0 and got.max() <= 1
    assert np.abs(got - want).mean() < 0.01


def test_the_manifest_error_is_this_run_s_own_miss_and_the_guess_it_beats():
    """The number a page shows beside the age must be computed from the same predictions the card reports,
    and the guess beside it must be what guessing these faces' mean age would miss by."""
    import faceage_score as fs

    rng = np.random.default_rng(3)
    truth = rng.uniform(5, 85, 400)
    pred = truth + rng.normal(0, 6, 400)
    got = fs.measured_error(pred, truth, "APPA-REAL test faces, run as the app runs it")
    assert got["mae"] == round(float(np.abs(pred - truth).mean()), 2)
    assert got["low"] <= got["mae"] <= got["high"]
    assert got["guess"] == round(float(np.abs(truth - truth.mean()).mean()), 3)
    assert got["mae"] < got["guess"]  # a reader of faces that cannot beat the mean age is not worth showing
    assert got["on"] == "APPA-REAL test faces, run as the app runs it: 400 faces"
