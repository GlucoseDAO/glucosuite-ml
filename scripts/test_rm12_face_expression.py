"""rm12_face_expression: label mapping, preparation, balanced accuracy."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import rm12_face_expression as fe


def test_seven_way_drops_contempt_and_follows_fer_order():
    probs = np.arange(8, dtype=float)[None, :]  # score = AffectNet index
    out = fe.seven_way(probs)[0]
    assert out.tolist() == [fe.AFFECTNET.index(fe.FER_TO_AFFECTNET[f]) for f in fe.FER]
    assert fe.AFFECTNET.index("contempt") not in out.tolist()


def test_prepare_normalises_a_grey_image_per_channel():
    size, mean, sd = fe.prep_settings("enet_b0_8_va_mtl")
    x = fe.prepare(Image.new("L", (48, 48), 255), size, mean, sd)
    assert x.shape == (3, 224, 224)
    assert x[:, 0, 0] == pytest.approx([(1 - m) / s for m, s in zip(mean, sd)], rel=1e-5)
    assert fe.prep_settings("mbf_va_mtl")[0] == 112


def test_balanced_accuracy_weights_labels_equally():
    truth = np.array([0, 0, 0, 0, 1])
    pred = np.array([0, 0, 0, 0, 0])
    assert fe.balanced(truth, pred) == pytest.approx(0.5)
    assert np.mean(pred == truth) == pytest.approx(0.8)
