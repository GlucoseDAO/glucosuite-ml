#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.0"]
# ///
"""uv run scripts/test_build_benchmark_set.py"""
import importlib.util
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import polars as pl

SPEC = importlib.util.spec_from_file_location("build", Path(__file__).with_name("build_benchmark_set.py"))
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


def table(path: Path) -> Path:
    rows = [
        # source, id, modality, minute, CGM, basal per row, bolus, carbs
        ("A", "1", "AID", 0, 100.0, 0.1, 2.0, 30.0),
        ("A", "1", "AID", 5, None, 0.05, None, None),
        ("B", "7", "MDI", 0, 180.0, 20.0, 4.0, None),
        ("A", "2", "AID", 0, 90.0, 0.2, None, None),
        ("C", "9", "AID", 0, 110.0, 0.3, None, None),
    ]
    pl.DataFrame({
        "source_file": [r[0] for r in rows], "id": [r[1] for r in rows],
        "insulin_delivery_modality": [r[2] for r in rows],
        "date": [datetime(2026, 1, 1, 0, r[3]) for r in rows],
        "CGM": [r[4] for r in rows], "basal": [r[5] for r in rows],
        "bolus": [r[6] for r in rows], "carbs": [r[7] for r in rows],
        "heartrate": [None, 61.0, None, None, None], "steps": [None] * 5,
    }, schema_overrides={"steps": pl.Float64}).write_parquet(path)
    return path


SPLIT = {"subjects": [
    {"subject_id": "A:1", "cohort": "A", "role": "confirm_new"},
    {"subject_id": "B:7", "cohort": "B", "role": "tune_new"},
    {"subject_id": "A:2", "cohort": "A", "role": "fit"},
]}


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.frame = build.build(table(Path(self.folder.name) / "t.parquet"), SPLIT)

    def tearDown(self):
        self.folder.cleanup()

    def test_only_held_out_people_are_kept(self):
        self.assertEqual(sorted(self.frame["subject_id"].unique()), ["A:1", "B:7"])

    def test_basal_per_row_becomes_units_per_hour(self):
        pump = self.frame.filter(pl.col("subject_id") == "A:1").sort("time")
        self.assertAlmostEqual(pump["basal_u_per_h"][0], 1.2, places=5)
        self.assertAlmostEqual(pump["basal_u_per_h"][1], 0.6, places=5)

    def test_an_injected_dose_is_not_a_basal_rate(self):
        pens = self.frame.filter(pl.col("subject_id") == "B:7")
        self.assertIsNone(pens["basal_u_per_h"][0])
        self.assertEqual(pens["bolus_u"][0], 4.0)

    def test_other_channels_keep_their_values_and_their_gaps(self):
        pump = self.frame.filter(pl.col("subject_id") == "A:1").sort("time")
        self.assertEqual(pump["glucose_mgdl"].to_list(), [100.0, None])
        self.assertEqual(pump["bolus_u"].to_list(), [2.0, None])
        self.assertEqual(pump["carbs_g"].to_list(), [30.0, None])
        self.assertEqual(pump["heart_rate_bpm"].to_list(), [None, 61.0])


if __name__ == "__main__":
    unittest.main()
