# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11"]
# ///
"""Open a photo the way its owner sees it: upright.

A phone usually writes the sensor's pixels as they came and adds an EXIF tag saying how to turn them. Every viewer
turns the picture; Pillow's `Image.open` does not. A scoring run that forgets this feeds a model sideways plates
and scores it on them, and a browser page that shows the photo upright then disagrees with that run on the same
file. 94 of the 238 photos of the Danish home-meal run carry such a tag.

    from photo_read import open_upright
    image = open_upright(path)      # RGB, turned as the tag asks, the tag gone

`orientation(path)` says what the tag held, for a run that wants to report how many of its photos were turned.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

TAG = 274  # EXIF Orientation


def orientation(path: str | Path) -> int:
    """The photo's EXIF orientation, 1 where it is upright already or says nothing."""
    with Image.open(path) as im:
        try:
            return int(im.getexif().get(TAG, 1) or 1)
        except Exception:  # a broken EXIF block is not a reason to refuse the photo
            return 1


def upright(image: Image.Image) -> Image.Image:
    """The image turned as its own tag asks, in RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


def open_upright(path: str | Path) -> Image.Image:
    """The photo as a person sees it: opened, turned, RGB."""
    with Image.open(path) as im:
        return upright(im)


def turned(paths) -> int:
    """How many of these photos carry a turn, for a run that should say so in its own output."""
    return sum(1 for p in paths if orientation(p) != 1)
