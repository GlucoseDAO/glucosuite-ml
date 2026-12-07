#!/usr/bin/env python3
"""python scripts/test_workshop.py"""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from workshop_forecast import append, forecast, parse_entries
from workshop_score import BASELINE, load, nearest, render, score

T0 = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)


def readings(values):
    return [(T0 + timedelta(minutes=5 * i), float(v)) for i, v in enumerate(values)]


class StarterTest(unittest.TestCase):
    def test_the_starter_repeats_the_last_value(self):
        self.assertEqual(forecast(readings([100, 110, 120])), {30: 120.0, 60: 120.0, 120: 120.0})

    def test_entries_are_sorted_and_implausible_ones_dropped(self):
        ms = int(T0.timestamp() * 1000)
        rows = [dict(date=ms + 300000, sgv=110), dict(date=ms, sgv=100), dict(date=ms + 600000, sgv=5), dict(sgv=90)]
        self.assertEqual(parse_entries(rows), [(T0, 100.0), (T0 + timedelta(minutes=5), 110.0)])


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name)
        self.readings = readings([100] * 6 + [150] + [100] * 6)  # 150 at +30 min

    def tearDown(self):
        self.folder.cleanup()

    def test_a_forecast_is_scored_against_the_reading_at_its_time(self):
        append(self.path / "forecasts-ada.csv", "ada", T0, {30: 135, 60: 100})
        result = score(load(self.path), self.readings)
        self.assertEqual(result[("ada", 30)], dict(n=1, mae=15.0, mard=10.0))
        self.assertEqual(result[("ada", 60)]["mae"], 0.0)
        self.assertAlmostEqual(result[(BASELINE, 30)]["mae"], 50.0)

    def test_a_forecast_whose_time_has_not_come_is_left_out(self):
        append(self.path / "forecasts-ada.csv", "ada", T0, {120: 100})
        self.assertEqual(score(load(self.path), self.readings), {})

    def test_the_baseline_counts_each_origin_once_however_many_people_forecast_it(self):
        for name in ("ada", "bob"):
            append(self.path / f"forecasts-{name}.csv", name, T0, {30: 140})
        result = score(load(self.path), self.readings)
        self.assertEqual(result[(BASELINE, 30)]["n"], 1)
        self.assertIn("ada", render(result))

    def test_a_repeated_forecast_replaces_the_earlier_one(self):
        append(self.path / "forecasts-ada.csv", "ada", T0, {30: 100})
        append(self.path / "forecasts-ada.csv", "ada", T0, {30: 150})
        self.assertEqual(score(load(self.path), self.readings)[("ada", 30)], dict(n=1, mae=0.0, mard=0.0))

    def test_no_reading_within_two_and_a_half_minutes_means_no_score(self):
        self.assertIsNone(nearest(self.readings[:1], T0 + timedelta(minutes=3)))
        self.assertEqual(nearest(self.readings, T0 + timedelta(minutes=29)), 150.0)


if __name__ == "__main__":
    unittest.main()
