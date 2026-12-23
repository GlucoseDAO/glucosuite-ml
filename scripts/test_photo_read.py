"""Tests for photo_read: a phone photo is read upright, and a turned one is counted as turned.

The real photos are the Danish home-meal set's, which is where the fault was found; where that folder is not on
this machine the tests build the same thing with Pillow, writing the tag a phone writes.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("PIL")
import photo_read as pr  # noqa: E402
from PIL import Image  # noqa: E402

# the food folder is this machine's own, so it is named by FOOD_ROOT and the real-photo test skips without it
FOOD_ROOT = os.environ.get("FOOD_ROOT")
DANISH = sorted(Path(FOOD_ROOT).glob("danish-carbs/**/Images")) if FOOD_ROOT else []


def written(tmp_path: Path, tag: int) -> Path:
    """A tall picture saved with an orientation tag, as a phone saves one held sideways."""
    img = Image.new("RGB", (60, 40))
    for x in range(60):
        for y in range(40):
            img.putpixel((x, y), (x * 4 % 256, y * 6 % 256, 0))
    path = tmp_path / f"turn{tag}.jpg"
    exif = img.getexif()
    exif[pr.TAG] = tag
    img.save(path, "JPEG", exif=exif, quality=95)
    return path


def test_a_photo_that_says_it_is_turned_comes_back_turned(tmp_path):
    path = written(tmp_path, 6)
    assert pr.orientation(path) == 6
    flat = Image.open(path)
    assert flat.size == (60, 40)          # what Pillow gives a scoring run that forgets the tag
    assert pr.open_upright(path).size == (40, 60)   # what the person, and every browser, sees


def test_a_photo_with_nothing_to_turn_is_returned_as_it_is(tmp_path):
    img = Image.new("RGB", (30, 20), (10, 20, 30))
    path = tmp_path / "plain.jpg"
    img.save(path, "JPEG")
    assert pr.orientation(path) == 1
    assert pr.open_upright(path).size == (30, 20)
    assert pr.open_upright(path).mode == "RGB"


def test_the_turn_is_the_one_the_tag_asks_for(tmp_path):
    """Tag 6 is a quarter turn: the pixel in the top left must be the one the turn brings there."""
    path = written(tmp_path, 6)
    flat = Image.open(path).convert("RGB")
    up = pr.open_upright(path)
    assert up.getpixel((0, 0)) == flat.getpixel((0, flat.height - 1))


def test_counting_turned_photos(tmp_path):
    paths = [written(tmp_path, 6), written(tmp_path, 1), written(tmp_path, 3)]
    assert pr.turned(paths) == 2


@pytest.mark.skipif(not DANISH, reason="the Danish home-meal photos are not on this machine (set FOOD_ROOT)")
def test_the_real_set_this_was_found_on_is_mostly_turned():
    photos = sorted(p for p in DANISH[0].glob("**/*.jpeg"))[:60]
    assert photos, "the folder holds no jpeg"
    turned = pr.turned(photos)
    assert turned > 0
    one = next(p for p in photos if pr.orientation(p) != 1)
    flat, up = Image.open(one), pr.open_upright(one)
    assert (up.width, up.height) == (flat.height, flat.width)  # a quarter turn swaps the sides
