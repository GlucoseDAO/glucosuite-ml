#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "onnxruntime>=1.22", "polars>=1.0"]
# ///
"""uv run scripts/test_benchmark_heldout.py"""
import unittest

import numpy as np

from benchmark_heldout import masked_history, origins, score

NAN = np.nan


def record(glucose, basal=None, bolus=None, carbs=None):
    steps = len(glucose)
    columns = [glucose] + [c if c is not None else [NAN] * steps for c in (basal, bolus, carbs)]
    return np.array(columns, dtype=np.float32).T


class MaskedHistoryTest(unittest.TestCase):
    def test_nothing_before_the_first_reading(self):
        out, start = masked_history(record([NAN, NAN, 100, 110], basal=[1, 1, 1, 1]), bridge=288, carry=24)
        self.assertTrue(np.isnan(out[:2]).all())
        self.assertEqual(start.tolist(), [-1, -1, 2, 2])

    def test_a_long_gap_starts_a_new_stretch_and_a_short_one_does_not(self):
        glucose = [100, NAN, NAN, 100, NAN, NAN, NAN, 100]
        _, start = masked_history(record(glucose), bridge=2, carry=24)
        self.assertEqual(start.tolist(), [0, 0, 0, 0, 0, 0, 0, 7])

    def test_zero_or_negative_glucose_is_not_a_reading(self):
        out, _ = masked_history(record([100, 0, -1, 90]), bridge=288, carry=24)
        self.assertTrue(np.isnan(out[1:3, 0]).all())

    def test_basal_is_carried_forward_only_so_far(self):
        out, _ = masked_history(record([100] * 6, basal=[NAN, 0.8, NAN, NAN, NAN, NAN]), bridge=288, carry=2)
        np.testing.assert_array_equal(out[:, 1], np.array([NAN, 0.8, 0.8, 0.8, NAN, NAN], dtype=np.float32))

    def test_events_are_missing_until_the_stretch_logs_one_then_zero(self):
        out, _ = masked_history(record([100] * 5, bolus=[NAN, 0, 2, NAN, NAN], carbs=[NAN] * 5), bridge=288, carry=24)
        np.testing.assert_array_equal(out[:, 2], np.array([NAN, NAN, 2, 0, 0], dtype=np.float32))
        self.assertTrue(np.isnan(out[:, 3]).all())

    def test_a_new_stretch_forgets_basal_and_logged_events(self):
        glucose = [100, NAN, NAN, NAN, 100, 100]
        out, _ = masked_history(record(glucose, basal=[1, NAN, NAN, NAN, NAN, NAN], bolus=[3, NAN, NAN, NAN, NAN, NAN]),
                                bridge=2, carry=24)
        self.assertTrue(np.isnan(out[4:, 1]).all())
        self.assertTrue(np.isnan(out[4:, 2]).all())


class OriginsTest(unittest.TestCase):
    def test_origins_end_a_chunk_hold_a_reading_and_leave_room_for_truth(self):
        glucose = [100.0] * 40
        glucose[23] = NAN
        prepared, start = masked_history(record(glucose), bridge=288, carry=24)
        found = origins(prepared, start, chunk=4, stride=4, warm=8, horizon=6)
        self.assertEqual(found.tolist(), [7, 11, 15, 19, 27, 31])


class StreamTest(unittest.TestCase):
    def test_every_step_up_to_an_origin_is_read_once_and_padding_is_marked(self):
        from benchmark_heldout import Stream

        class Session:
            def __init__(self, log):
                self.log = log

            def run(self, names, feed):
                if "history" in feed:
                    self.log.append(feed["history"][0, feed["valid"][0], 0].tolist())
                    return [feed[n.removesuffix("_next")] + feed["valid"].sum() for n in names]
                return [np.full((1, 3), feed["m"][0, 0] * 1000 + np.nan_to_num(feed["glucose_tail"][0, -1]))]

        stream, read = Stream.__new__(Stream), []
        stream.history, stream.decode = Session(read), Session(read)
        stream.chunk, stream.tail, stream.horizon = 4, 2, 3
        stream.memory, stream.outputs = {"m": (1,)}, ["m_next"]
        prepared, start = masked_history(record([float(v) for v in range(1, 15)]), bridge=288, carry=24)
        out = stream.run(prepared, start, np.array([5, 9]))
        self.assertEqual(read, [[1, 2, 3, 4], [5, 6], [7, 8, 9, 10]])
        self.assertEqual(out[5][0], 6 * 1000 + 6)
        self.assertEqual(out[9][0], 10 * 1000 + 10)


class ScoreTest(unittest.TestCase):
    def test_error_is_taken_at_the_horizon_step_and_skips_missing_truth(self):
        truth = np.full(200, 100.0)
        truth[16] = NAN
        forecasts = {10: np.full(120, 110.0), 20: np.full(120, 90.0)}
        rows = {row["minutes"]: row for row in score(truth, forecasts, 120)}
        self.assertEqual(rows[30]["n"], 1)
        self.assertEqual(rows[60]["n"], 2)
        self.assertAlmostEqual(rows[60]["abs_sum"], 20.0)
        self.assertAlmostEqual(rows[60]["ape_sum"], 0.2)


if __name__ == "__main__":
    unittest.main()
