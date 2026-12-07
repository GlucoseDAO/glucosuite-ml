#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "onnxruntime>=1.22", "polars>=1.0"]
# ///
"""uv run scripts/test_workshop_models.py"""
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from workshop_models import HOURS, forecasts, glucose_grid

T0 = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)


class GridTest(unittest.TestCase):
    def test_the_latest_reading_is_the_last_step_and_therapy_is_missing(self):
        raw = glucose_grid([(T0 - timedelta(minutes=10), 100.0), (T0 - timedelta(minutes=4, seconds=50), 110.0), (T0, 120.0)])
        self.assertEqual(raw.shape, (HOURS * 12, 4))
        self.assertEqual(raw[-3:, 0].tolist(), [100.0, 110.0, 120.0])
        self.assertTrue(np.isnan(raw[:-3, 0]).all())
        self.assertTrue(np.isnan(raw[:, 1:]).all())

    def test_a_reading_older_than_the_window_is_dropped(self):
        raw = glucose_grid([(T0 - timedelta(hours=HOURS + 1), 90.0), (T0, 120.0)])
        self.assertEqual(int(np.isfinite(raw[:, 0]).sum()), 1)


class ForecastTest(unittest.TestCase):
    class Model:
        meta, horizon = {}, 12

        def __init__(self, value):
            self.value = value

        def run(self, prepared, start_of, wanted):
            return {int(wanted[0]): np.full(self.horizon, self.value)}

    def test_only_horizons_the_model_reaches_and_only_plausible_values(self):
        readings = [(T0 - timedelta(minutes=5 * i), 100.0) for i in range(30)][::-1]
        result = forecasts({"ok": self.Model(130.0), "broken": self.Model(float("nan")), "wild": self.Model(900.0)}, readings)
        self.assertEqual(result, {"ok": {30: 130.0, 60: 130.0}})


if __name__ == "__main__":
    unittest.main()
