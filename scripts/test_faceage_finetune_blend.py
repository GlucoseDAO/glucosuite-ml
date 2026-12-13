"""Tests for faceage_finetune.blend_target, the distillation target."""
import numpy as np
import pytest

from faceage_finetune import blend_target

AGE = np.array([20.0, 35.0, 70.0])
TEACHER = np.array([24.0, 33.0, 60.0])


def test_ends_and_middle():
    assert np.allclose(blend_target(AGE, TEACHER, 0.0), AGE)
    assert np.allclose(blend_target(AGE, TEACHER, 1.0), TEACHER)
    mid = blend_target(AGE, TEACHER, 0.5)
    assert np.allclose(mid - AGE, TEACHER - mid)


def test_moves_towards_teacher_by_weight():
    w = 0.3
    out = blend_target(AGE, TEACHER, w)
    assert np.allclose(out - AGE, w * (TEACHER - AGE), atol=1e-5)


@pytest.mark.parametrize("age,teacher,w", [(AGE, TEACHER[:2], 0.5), (AGE, TEACHER, 1.5), (AGE, TEACHER * np.nan, 0.5)])
def test_refuses_bad_input(age, teacher, w):
    with pytest.raises(ValueError):
        blend_target(age, teacher, w)
