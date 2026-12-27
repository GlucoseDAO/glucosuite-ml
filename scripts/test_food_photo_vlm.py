"""Which dishes food_photo_vlm.py asks, and where a model too big for one card is allowed to put its weights."""
import csv
import tempfile
import unittest
from pathlib import Path

from food_photo_vlm import HEADROOM_BYTES, photos_to_ask, placement, refuse_offload

GB = 1 << 30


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


class WhereTheWeightsMayGo(unittest.TestCase):
    """placement() and refuse_offload(): several cards, and never a quiet fall back to host memory."""

    def test_one_card_is_the_plain_map_and_no_budget(self):
        self.assertEqual(placement(1, [11 * GB]), ("cuda", None))

    def test_several_cards_get_what_they_have_free_less_the_headroom(self):
        where, budget = placement(3, [11 * GB, 10 * GB, 11 * GB])
        self.assertEqual(where, "auto")
        self.assertEqual(sorted(budget), [0, 1, 2])
        self.assertEqual(budget[0], f"{(11 * GB - HEADROOM_BYTES) // 2**20}MiB")
        self.assertEqual(budget[1], f"{(10 * GB - HEADROOM_BYTES) // 2**20}MiB")

    def test_only_the_cards_asked_for_are_offered(self):
        _, budget = placement(2, [11 * GB] * 4)
        self.assertEqual(sorted(budget), [0, 1])

    def test_a_card_someone_else_is_using_is_refused_by_name(self):
        with self.assertRaises(SystemExit) as caught:
            placement(2, [11 * GB, 1 * GB])  # 1 GB free: the headroom alone eats it
        self.assertIn("card 1", str(caught.exception))

    def test_more_cards_than_the_job_can_see(self):
        with self.assertRaises(SystemExit) as caught:
            placement(4, [11 * GB, 11 * GB])
        self.assertIn("2 card(s)", str(caught.exception))

    def test_no_card_at_all(self):
        with self.assertRaises(SystemExit):
            placement(0, [11 * GB])

    def test_weights_on_the_cards_pass(self):
        refuse_offload({"model.layers.0": 0, "model.layers.1": 1, "lm_head": "cuda:1"})

    def test_a_layer_in_host_memory_is_refused(self):
        with self.assertRaises(SystemExit) as caught:
            refuse_offload({"model.layers.0": 0, "model.layers.31": "cpu"})
        self.assertIn("model.layers.31", str(caught.exception))
        self.assertIn("--cards", str(caught.exception))

    def test_a_layer_on_disk_is_refused_and_counted(self):
        bad = {f"model.layers.{i}": "disk" for i in range(5)}
        with self.assertRaises(SystemExit) as caught:
            refuse_offload({**bad, "model.layers.9": 0})
        self.assertIn("5 layer(s)", str(caught.exception))

    def test_the_plain_map_has_nothing_to_check(self):
        refuse_offload("cuda")
        refuse_offload(None)


if __name__ == "__main__":
    unittest.main()
