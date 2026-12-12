import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("PIL")
from simulate_meal_forecast import food_input, record  # noqa: E402


def test_food_input_is_the_centre_224_of_a_256_short_side(tmp_path):
    from PIL import Image
    a = np.zeros((300, 600, 3), np.uint8)
    a[:, 300:] = 255  # right half white: the centre crop straddles the edge evenly
    p = tmp_path / "x.png"
    Image.fromarray(a).save(p)
    x = food_input(p)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32 and 0 <= x.min() and x.max() <= 1
    assert x[0, :, :, :100].max() < 0.05 and x[0, :, :, 124:].min() > 0.95


def test_record_logs_every_channel_and_its_two_meals_with_boluses():
    r = record()
    assert r.shape == (144, 4) and np.isfinite(r).all()
    assert np.flatnonzero(r[:, 3]).tolist() == np.flatnonzero(r[:, 2]).tolist() == [24, 84]
