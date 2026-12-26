#!/usr/bin/env python3
"""The case cutter: are the questions it writes down the ones the scorer would have asked?"""
from __future__ import annotations

import datetime
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from build_forecast_cases import SCHEMA, build, cases_frame, counts, horizons_of, person_cases
from forecast_history import CHANNELS, STEP_MINUTES, grid, masked_history, origins

START = datetime.datetime(2026, 3, 1, 0, 0)


def person(steps: int, *, subject: str = "ohio:591", cohort: str = "ohio",
           glucose: np.ndarray | None = None) -> pl.DataFrame:
    """A person's rows on the five-minute grid, in the layout build_benchmark_set.py writes."""
    if glucose is None:
        glucose = 120 + 30 * np.sin(np.arange(steps) / 17.0)
    return pl.DataFrame(dict(
        subject_id=[subject] * steps, cohort=[cohort] * steps,
        time=[START + datetime.timedelta(minutes=STEP_MINUTES * i) for i in range(steps)],
        glucose_mgdl=np.asarray(glucose, dtype=np.float32),
        basal_u_per_h=np.full(steps, 0.8, dtype=np.float32),
        bolus_u=np.zeros(steps, dtype=np.float32),
        carbs_g=np.zeros(steps, dtype=np.float32)))


SMALL = dict(horizons=(30, 60), chunk=12, stride=24, warm=48, bridge=288, carry=24)


class CasesAreTheScorersOwnOrigins(unittest.TestCase):
    def test_every_case_sits_on_an_origin_the_shared_rule_picks(self):
        rows = person(400)
        cases = person_cases(rows, (30, 60), 12, 24, 48, 288, 24)
        prepared, start_of = masked_history(grid(rows), 288, 24)
        wanted = origins(prepared, start_of, 12, 24, 48, 60 // STEP_MINUTES)
        from_cases = [int((case["time"] - np.datetime64(START, "s")) / np.timedelta64(STEP_MINUTES, "m"))
                      for case in cases]
        self.assertEqual(from_cases, wanted.tolist())
        self.assertGreater(len(from_cases), 3)

    def test_the_answer_is_the_prepared_reading_that_many_minutes_later(self):
        rows = person(400)
        prepared, _ = masked_history(grid(rows), 288, 24)
        for case in person_cases(rows, (30, 60), 12, 24, 48, 288, 24):
            at = int((case["time"] - np.datetime64(START, "s")) / np.timedelta64(STEP_MINUTES, "m"))
            for minutes in (30, 60):
                expected = float(prepared[at + minutes // STEP_MINUTES, 0])
                self.assertAlmostEqual(case[f"target_{minutes}"], expected, places=4)

    def test_the_scorer_reading_the_cases_asks_exactly_those_origins(self):
        """The round trip that matters: what the cutter wrote, the scorer's own reader gets back."""
        from benchmark_heldout import given_origins
        rows = person(400)
        cases = cases_frame([dict(subject_id="ohio:591", cohort="ohio", **case)
                             for case in person_cases(rows, (30, 60), 12, 24, 48, 288, 24)], (30, 60))
        prepared, start_of = masked_history(grid(rows), 288, 24)
        slots, truth, dropped = given_origins(rows, cases, prepared, start_of)
        self.assertEqual(dropped, 0)
        self.assertEqual(slots.tolist(), origins(prepared, start_of, 12, 24, 48, 12).tolist())
        for slot in slots.tolist():
            self.assertAlmostEqual(float(truth[slot + 6]), float(prepared[slot + 6, 0]), places=4)

    def test_the_cases_are_the_scorers_origins_less_the_unanswerable_ones(self):
        """The general relationship, on a person whose first origin has both its answers missing."""
        steps = 400
        glucose = 120 + 30 * np.sin(np.arange(steps) / 17.0)
        glucose[[53, 59]] = np.nan  # the 30 and 60 minute answers of the origin at step 47
        rows = person(steps, glucose=glucose)
        prepared, start_of = masked_history(grid(rows), 288, 24)
        wanted = origins(prepared, start_of, 12, 24, 48, 60 // STEP_MINUTES)
        cut = [int((case["time"] - np.datetime64(START, "s")) / np.timedelta64(STEP_MINUTES, "m"))
               for case in person_cases(rows, (30, 60), 12, 24, 48, 288, 24)]
        self.assertTrue(set(cut) <= set(wanted.tolist()))
        unanswerable = [o for o in wanted.tolist()
                        if not np.isfinite(prepared[o + 6, 0]) and not np.isfinite(prepared[o + 12, 0])]
        self.assertEqual(sorted(set(wanted.tolist()) - set(cut)), unanswerable)
        self.assertGreater(len(unanswerable), 0)

    def test_an_origin_whose_answers_are_all_missing_is_not_a_case(self):
        steps = 400
        glucose = 120 + 30 * np.sin(np.arange(steps) / 17.0)
        full = person(steps)
        kept = person_cases(full, (30, 60), 12, 24, 48, 288, 24)
        blind = glucose.copy()
        at = int((kept[1]["time"] - np.datetime64(START, "s")) / np.timedelta64(STEP_MINUTES, "m"))
        blind[at + 30 // STEP_MINUTES] = np.nan
        blind[at + 60 // STEP_MINUTES] = np.nan
        after = person_cases(person(steps, glucose=blind), (30, 60), 12, 24, 48, 288, 24)
        self.assertEqual([case["time"] for case in after],
                         [case["time"] for case in kept if case is not kept[1]])

    def test_an_origin_answered_at_one_horizon_only_is_still_a_case(self):
        steps = 400
        glucose = 120 + 30 * np.sin(np.arange(steps) / 17.0)
        kept = person_cases(person(steps), (30, 60), 12, 24, 48, 288, 24)
        at = int((kept[1]["time"] - np.datetime64(START, "s")) / np.timedelta64(STEP_MINUTES, "m"))
        glucose[at + 30 // STEP_MINUTES] = np.nan
        after = person_cases(person(steps, glucose=glucose), (30, 60), 12, 24, 48, 288, 24)
        self.assertEqual(len(after), len(kept))
        self.assertIsNone(after[1]["target_30"])
        self.assertIsNotNone(after[1]["target_60"])


class TheWholeRunOnDisk(unittest.TestCase):
    def build(self, frame: pl.DataFrame, **kwargs):
        folder = Path(tempfile.mkdtemp())
        source = folder / "confirm_new.parquet"
        frame.write_parquet(source)
        out = folder / "cases"
        manifest = build(source, out, **{**SMALL, **kwargs})
        return out, manifest, pl.read_parquet(out / "cases.parquet")

    def test_two_people_both_appear_and_the_counts_match_the_table(self):
        frame = pl.concat([person(400), person(400, subject="bris:12", cohort="bris")])
        out, manifest, table = self.build(frame)
        self.assertEqual(manifest["schema"], SCHEMA)
        self.assertEqual(manifest["cases"], table.height)
        self.assertEqual(manifest["people"], 2)
        self.assertEqual(sorted(table["subject_id"].unique()), ["bris:12", "ohio:591"])
        self.assertEqual([row["cohort"] for row in manifest["cohorts"]], ["bris", "ohio"])
        self.assertEqual(sum(row["cases"] for row in manifest["cohorts"]), table.height)
        self.assertEqual(json.loads((out / "manifest.json").read_text())["cases"], table.height)

    def test_the_manifest_hashes_the_set_it_read(self):
        import hashlib
        frame = person(400)
        out, manifest, _ = self.build(frame)
        source = out.parent / "confirm_new.parquet"
        self.assertEqual(manifest["source"]["set_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())

    def test_the_columns_are_the_horizons_asked_for_and_nothing_else(self):
        _, _, table = self.build(person(400), horizons=(30, 120))
        self.assertEqual(table.columns, ["subject_id", "cohort", "time", "target_30", "target_120"])

    def test_only_the_first_people_are_cut_when_a_trial_asks(self):
        frame = pl.concat([person(400), person(400, subject="bris:12", cohort="bris")])
        _, manifest, table = self.build(frame, people=1)
        self.assertEqual(manifest["people"], 1)
        self.assertEqual(table["subject_id"].unique().to_list(), ["ohio:591"])

    def test_a_table_that_is_not_a_benchmark_set_is_refused(self):
        folder = Path(tempfile.mkdtemp())
        source = folder / "wrong.parquet"
        pl.DataFrame(dict(id=[1], date=[START])).write_parquet(source)
        with self.assertRaises(SystemExit) as caught:
            build(source, folder / "cases", **SMALL)
        self.assertIn("subject_id", str(caught.exception))

    def test_a_person_too_short_to_hold_an_origin_yields_no_case_and_keeps_the_columns(self):
        _, manifest, table = self.build(person(40))
        self.assertEqual(manifest["cases"], 0)
        self.assertEqual(manifest["people"], 0)
        self.assertEqual(table.columns, ["subject_id", "cohort", "time", "target_30", "target_60"])


class HorizonsAndCounts(unittest.TestCase):
    def test_horizons_default_to_the_scorers_own(self):
        from forecast_history import HORIZONS
        self.assertEqual(horizons_of(None), HORIZONS)

    def test_horizons_are_sorted_and_deduplicated(self):
        self.assertEqual(horizons_of("60, 30,60"), (30, 60))

    def test_a_horizon_off_the_grid_is_refused(self):
        for text in ("7", "0", "-30"):
            with self.assertRaises(SystemExit):
                horizons_of(text)

    def test_counts_say_how_many_answers_each_horizon_has(self):
        table = cases_frame([dict(subject_id="a", cohort="c", time=START, target_30=100.0, target_60=None),
                             dict(subject_id="a", cohort="c", time=START, target_30=110.0, target_60=120.0)],
                            (30, 60))
        self.assertEqual(counts(table, (30, 60))["answered"], {"target_30": 2, "target_60": 1})


class TheChannelsAreTheContracts(unittest.TestCase):
    def test_the_grid_reads_the_four_channels_of_the_contract(self):
        self.assertEqual(CHANNELS, ("glucose_mgdl", "basal_u_per_h", "bolus_u", "carbs_g"))
        self.assertEqual(grid(person(10)).shape, (10, 4))


class TheScorerReadsTheCaseFile(unittest.TestCase):
    """`read_set` must take a case file as it stands; the MetaboNet-layout path must still work."""

    def files(self):
        folder = Path(tempfile.mkdtemp())
        source = folder / "confirm_new.parquet"
        person(400).write_parquet(source)
        out = folder / "cases"
        build(source, out, **SMALL)
        return source, out / "cases.parquet"

    def test_a_case_file_is_taken_as_it_stands(self):
        from benchmark_heldout import read_set
        source, cases = self.files()
        frame, answers = read_set(source, cases)
        self.assertEqual(sorted(answers), ["ohio:591"])
        self.assertEqual(frame["glucose_mgdl"].to_list(), pl.read_parquet(source)["glucose_mgdl"].to_list())
        self.assertIn("target_30", answers["ohio:591"].columns)

    def test_a_metabonet_layout_table_is_still_converted(self):
        from benchmark_heldout import read_set
        folder = Path(tempfile.mkdtemp())
        raw = folder / "train.parquet"
        steps = 40
        pl.DataFrame(dict(
            id=[591] * steps, source_file=["ohio"] * steps,
            date=[START + datetime.timedelta(minutes=STEP_MINUTES * i) for i in range(steps)],
            CGM=np.full(steps, 120.0), basal=np.full(steps, 0.1), bolus=np.zeros(steps),
            carbs=np.zeros(steps), heartrate=np.full(steps, 70.0), steps=np.zeros(steps),
            insulin_delivery_modality=["pump"] * steps)).write_parquet(raw)
        targets = folder / "targets.parquet"
        pl.DataFrame(dict(id=[591], source_file=["ohio"], date=[START], target_30=[130.0])).write_parquet(targets)
        frame, answers = read_set(raw, targets)
        self.assertEqual(sorted(answers), ["ohio:591"])
        self.assertEqual(frame["subject_id"][0], "ohio:591")
        self.assertAlmostEqual(frame["basal_u_per_h"][0], 1.2, places=4)

    def test_with_no_targets_the_set_is_read_whole_and_nothing_is_answered(self):
        from benchmark_heldout import read_set
        source, _ = self.files()
        frame, answers = read_set(source, None)
        self.assertEqual(answers, {})
        self.assertEqual(frame.height, 400)


if __name__ == "__main__":
    unittest.main()
