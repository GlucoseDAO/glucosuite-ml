#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""uv run scripts/test_published_models_figure.py

The drawing itself is checked by looking at the picture (run log, "A figure of every published model"); what
is tested here is the arithmetic that decides which way a bar points, and the reading of the data file the
figure and the reports share.
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("figure", Path(__file__).with_name("published_models_figure.py"))
figure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figure)

REAL = Path(__file__).with_name("published_models.toml")


class UnderOneIsAlwaysBetter(unittest.TestCase):
    def test_an_error_smaller_than_the_cheap_answer_is_under_one(self):
        self.assertAlmostEqual(figure.share({"id": "a", "error": 5.6, "cheap": 15.8, "lower_is_better": True}),
                               5.6 / 15.8)

    def test_a_score_higher_than_the_cheap_answer_is_also_under_one(self):
        """An accuracy is better when it is larger, so the share is turned over."""
        self.assertAlmostEqual(figure.share({"id": "a", "error": 0.60, "cheap": 0.25, "lower_is_better": False}),
                               0.25 / 0.60)

    def test_a_model_no_better_than_the_cheap_answer_sits_on_one(self):
        self.assertEqual(figure.share({"id": "a", "error": 2.0, "cheap": 2.0, "lower_is_better": True}), 1.0)
        self.assertEqual(figure.share({"id": "b", "error": 0.5, "cheap": 0.5, "lower_is_better": False}), 1.0)

    def test_a_model_worse_than_the_cheap_answer_goes_over_one(self):
        self.assertGreater(figure.share({"id": "a", "error": 30.0, "cheap": 28.0, "lower_is_better": True}), 1.0)
        self.assertGreater(figure.share({"id": "b", "error": 0.4, "cheap": 0.5, "lower_is_better": False}), 1.0)

    def test_a_cheap_answer_of_zero_is_refused_rather_than_divided_by(self):
        with self.assertRaises(SystemExit):
            figure.share({"id": "a", "error": 1.0, "cheap": 0.0, "lower_is_better": True})


class TheDataFileTheReportsShare(unittest.TestCase):
    def test_the_real_file_reads_and_every_drawn_model_has_both_numbers(self):
        drawn, unproven = figure.read(REAL)
        self.assertTrue(drawn and unproven)
        for model in drawn:
            self.assertTrue({"id", "says", "tested_on", "error", "cheap", "unit"} <= set(model), model["id"])

    def test_every_model_in_the_file_beats_the_cheap_answer(self):
        """If one ever stops doing so, the collection review's bar says it should leave the collection."""
        drawn, _ = figure.read(REAL)
        for model in drawn:
            self.assertLess(figure.share(model), 1.0, model["id"])

    def test_an_unproven_model_carries_no_numbers_and_is_kept_apart(self):
        drawn, unproven = figure.read(REAL)
        self.assertIn("gait-steps-phone-pocket", [m["id"] for m in unproven])
        for model in unproven:
            self.assertNotIn("error", model)
        self.assertNotIn("gait-steps-phone-pocket", [m["id"] for m in drawn])

    def test_a_model_with_neither_a_result_nor_the_unproven_mark_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "models.toml"
            path.write_text('[[model]]\nid = "a"\nsays = "x"\ntested_on = "y"\n')
            with self.assertRaises(SystemExit) as refused:
                figure.read(path)
            self.assertIn("neither a result nor untested_elsewhere", str(refused.exception))

    def test_both_numbers_appear_in_a_bar_label_in_their_own_unit(self):
        drawn, _ = figure.read(REAL)
        food = next(m for m in drawn if m["id"] == "food-photo-nutrition-finetuned")
        self.assertEqual(figure.label(food), "16 against 28 grams of carbohydrate")


if __name__ == "__main__":
    unittest.main()
