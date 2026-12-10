"""finetune_food_encoder.py: the dish split and the target scaling, on inputs whose answer is known."""
import numpy as np
import pytest

pytest.importorskip("polars")


def test_split_keeps_whole_dishes_and_is_fixed():
    from finetune_food_encoder import split_groups
    groups = [f"d{i // 3}" for i in range(60)]  # 20 dishes, 3 photos each
    held = split_groups(groups, 0.1, 7)
    assert held == split_groups(groups, 0.1, 7) and len(held) == 2 and held <= set(groups)
    photos_held = [g for g in groups if g in held]
    assert len(photos_held) == 6  # every photo of a held dish goes with it


def test_target_scale_ignores_unknown_values():
    from finetune_food_encoder import target_scale
    y = np.array([[100.0, np.nan], [300.0, 10.0], [np.nan, 30.0]])
    mu, sd = target_scale(y)
    assert mu[0] == pytest.approx(np.log1p([100, 300]).mean()) and mu[1] == pytest.approx(np.log1p([10, 30]).mean())
    assert (sd > 0).all()
    const = target_scale(np.array([[5.0], [5.0]]))[1]
    assert const[0] == 1.0  # a constant column is not divided by zero
