"""build_food_captions.py: what a caption says, in its order, and nothing past what is known."""
from __future__ import annotations


def test_caption_orders_items_and_rounds():
    from build_food_captions import caption
    got = caption(429.6, {"broccoli": 80.4, "white rice": 150.2, "chicken thigh": 120.0, "salt": 0.2},
                  {"carbs": 62.4, "protein": 38.0, "fat": 14.49, "kcal": 559.7})
    assert got == "430 g: white rice 150 g, chicken thigh 120 g, broccoli 80 g; 62 g carbs, 38 g protein, 14 g fat, 560 kcal"


def test_caption_without_macros_or_items():
    from build_food_captions import caption
    assert caption(78.0, {"broccoli": 78.0}, {"carbs": None, "kcal": None}) == "78 g: broccoli 78 g"
    assert caption(None, {}, {}) == "unknown weight"
