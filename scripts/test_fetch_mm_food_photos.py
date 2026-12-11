"""Tests for fetch_mm_food_photos: label parsing, the fixed sample and the shrink, on rows taken from the table."""
import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from fetch_mm_food_photos import parse_labels, sample, shrink  # noqa: E402

# Two rows as they stand in MM-Food-100K.csv (rows 0 and 3), plus edges built from them.
FRIED = {"food_type": "Restaurant food", "portion_size": '["chicken:300g"]',
         "nutritional_profile": '{"fat_g":25.0,"protein_g":30.0,"calories_kcal":400,"carbohydrate_g":15.0}'}
BANANAS = {"food_type": "Raw vegetables and fruits", "portion_size": '["Bananas: 10 pieces (about 1kg)"]',
           "nutritional_profile": '{"fat_g":3.0,"protein_g":12.0,"calories_kcal":1050,"carbohydrate_g":270.0}'}


def test_labels_read_every_nutrient_and_grams():
    assert parse_labels(FRIED) == {"kcal": 400.0, "carbs": 15.0, "protein": 30.0, "fat": 25.0, "mass": 300.0}


def test_mass_is_unknown_when_a_portion_is_not_in_grams():
    lab = parse_labels(BANANAS)
    assert lab["mass"] is None and lab["carbs"] == 270.0
    two = dict(FRIED, portion_size='["noodles:200g","beef:100g","sauce: 2 spoons"]')
    assert parse_labels(two)["mass"] is None
    assert parse_labels(dict(FRIED, portion_size='["noodles:200g","beef: 100.5 g"]'))["mass"] == 300.5


def test_a_missing_or_negative_nutrient_drops_the_row():
    assert parse_labels(dict(FRIED, nutritional_profile='{"fat_g":25.0,"protein_g":30.0,"calories_kcal":400}')) is None
    assert parse_labels(dict(FRIED, nutritional_profile='{"fat_g":-1,"protein_g":30,"calories_kcal":400,"carbohydrate_g":1}')) is None
    assert parse_labels(dict(FRIED, nutritional_profile="not json")) is None


def test_sample_keeps_plates_only_and_is_fixed_by_seed():
    rows = [FRIED, BANANAS, dict(FRIED, food_type="Packaged food"), dict(FRIED, food_type="Homemade food")] * 5
    a, b = sample(rows, 6, 7), sample(rows, 6, 7)
    assert [i for i, _, _ in a] == [i for i, _, _ in b] == sorted(i for i, _, _ in a)
    assert {r["food_type"] for _, r, _ in a} <= {"Restaurant food", "Homemade food"}
    assert len(sample(rows, 100, 7)) == 10  # all kept rows when fewer than asked


def test_shrink_sets_short_side_and_never_enlarges():
    def jpeg(w, h):
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (200, 100, 50)).save(buf, "PNG")
        return buf.getvalue()
    assert Image.open(io.BytesIO(shrink(jpeg(2000, 1000)))).size == (1024, 512)
    assert Image.open(io.BytesIO(shrink(jpeg(300, 400)))).size == (300, 400)
