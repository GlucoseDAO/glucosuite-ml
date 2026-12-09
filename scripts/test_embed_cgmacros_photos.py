"""embed_cgmacros_photos.py: which photos are embedded (the model itself runs only on a GPU, in its job)."""
from __future__ import annotations

from pathlib import Path

import pytest

pl = pytest.importorskip("polars")


def cases(root: Path, present: list[str]) -> pl.DataFrame:
    for name in present:
        (root / "CGMacros-001" / "photos").mkdir(parents=True, exist_ok=True)
        (root / "CGMacros-001" / "photos" / name).write_bytes(b"")
    return pl.DataFrame({"subject": [1, 1, 1, 2], "meal": [0, 1, 2, 0],
                         "photo": ["CGMacros-001/photos/a.jpg", None, "CGMacros-001/photos/c.jpg", "CGMacros-002/photos/x.jpg"],
                         "photo_exists": [True, False, True, False]})


def test_only_meals_with_a_photo_in_order(tmp_path):
    from embed_cgmacros_photos import photos
    rows, without = photos(cases(tmp_path, ["a.jpg", "c.jpg"]), tmp_path)
    assert [(s, m) for s, m, _ in rows] == [(1, 0), (1, 2)]
    assert all(p.is_file() for _, _, p in rows) and without == 2


def test_a_photo_said_to_exist_but_gone_is_refused(tmp_path):
    from embed_cgmacros_photos import photos
    with pytest.raises(SystemExit, match="c.jpg"):
        photos(cases(tmp_path, ["a.jpg"]), tmp_path)
