"""Which dishes food_photo_vlm.py asks: the test dishes estimates.csv names, never every photo by accident."""
import csv
import tempfile
import unittest
from pathlib import Path

from food_photo_vlm import photos_to_ask


def folder(root: Path, photos: list[str], test: list[str] | None) -> Path:
    for dish in photos:
        (root / "img" / dish).mkdir(parents=True)
        (root / "img" / dish / "rgb.png").write_bytes(b"")
    (root / "img" / "no_photo").mkdir(parents=True)  # a dish folder without rgb.png is never a photo
    if test is not None:
        with (root / "estimates.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["dish", "estimator", "carbs_g"])
            writer.writeheader()
            for dish in test:
                for who in ("claude", "codex"):  # one row per estimator: a dish repeats
                    writer.writerow({"dish": dish, "estimator": who, "carbs_g": 1})
    return root


class PhotosToAskTest(unittest.TestCase):
    def test_only_the_dishes_estimates_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            photos = [f"dish_{i}" for i in range(10)]
            test = photos[3:6]
            out = folder(Path(tmp), photos, test)
            self.assertEqual(photos_to_ask(out), sorted(test))

    def test_all_photos_on_purpose(self):
        with tempfile.TemporaryDirectory() as tmp:
            photos = [f"dish_{i}" for i in range(4)]
            out = folder(Path(tmp), photos, photos[:1])
            self.assertEqual(photos_to_ask(out, all_photos=True), sorted(photos))

    def test_refuses_without_estimates(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = folder(Path(tmp), ["a", "b"], None)
            with self.assertRaises(SystemExit) as caught:
                photos_to_ask(out)
            self.assertIn("--all-photos", str(caught.exception))
            self.assertEqual(photos_to_ask(out, all_photos=True), ["a", "b"])

    def test_refuses_a_test_dish_without_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = folder(Path(tmp), ["a"], ["a", "no_photo"])
            with self.assertRaises(SystemExit) as caught:
                photos_to_ask(out)
            self.assertIn("no_photo", str(caught.exception))

    def test_empty_estimates_asks_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = folder(Path(tmp), ["a"], [])
            self.assertEqual(photos_to_ask(out), [])


if __name__ == "__main__":
    unittest.main()
