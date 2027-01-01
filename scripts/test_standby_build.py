"""standby_build on the real releases: minutes equal the raw rows they summarise, events match the papers' tables,
and HUPA-UCM's grid holds raw readings only (never the authors' interpolated values).

The data lie on the cluster (scripts/standby_datasets.toml); set STANDBY_RAW to their download folder. Each test
skips when its files are absent or the variable is unset.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("python_calamine")
import standby_build as sb  # noqa: E402

RAW = sb.RAW_DEFAULT or Path("/nonexistent")
SETS = sb.datasets()
P1 = RAW / SETS["stanford-phase1"]["archive"]
P2 = RAW / SETS["stanford-phase2"]["archive"]
HUPA = RAW / SETS["hupa-ucm"]["root"]
need_p1 = pytest.mark.skipif(not P1.is_file(), reason="Stanford phase 1 zip absent")
need_p2 = pytest.mark.skipif(not P2.is_file(), reason="Stanford phase 2 zip absent")
need_hupa = pytest.mark.skipif(not HUPA.is_dir(), reason="HUPA-UCM absent")
SMALL = "AHYR55C"  # a phase-1 person whose heart-rate file is small (0.4 MB)


def raw_minutes(archive: Path, member: str, value: str) -> dict:
    """Minute -> list of raw values, read with the csv module, independently of the builder."""
    out = defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for r in csv.DictReader(io.StringIO(z.read(member).decode())):
            t = dt.datetime.strptime(r["datetime"], "%Y-%m-%d %H:%M:%S").replace(second=0)
            out[t].append(float(r[value]))
    return out


@need_p1
def test_a_minute_is_the_mean_of_its_raw_heart_rates_and_the_sum_of_its_steps(tmp_path):
    people = sb.stanford_members(P1, "phase1")
    m = people[SMALL]
    r = sb.build_person((P1, "stanford-phase1", SMALL, m, tmp_path))
    d = pl.read_parquet(tmp_path / f"{SMALL}.parquet")
    hr_raw = {}
    for member in m["hr"]:
        for t, vs in raw_minutes(P1, member, "heartrate").items():
            kept = sorted(set(v for v in vs if sb.HR_MIN <= v <= sb.HR_MAX))
            if kept:
                hr_raw[t] = kept
    got = {t: (h, n) for t, h, n in d.select("minute", "hr", "hr_n").drop_nulls().iter_rows()}
    assert set(got) == set(hr_raw)  # a minute with no raw reading is absent, never zero
    for t in list(hr_raw)[:: max(1, len(hr_raw) // 500)]:
        assert got[t][0] == pytest.approx(sum(hr_raw[t]) / len(hr_raw[t]), abs=1e-3)
    steps_raw = defaultdict(float)
    for member in m["steps"]:
        for t, vs in raw_minutes(P1, member, "steps").items():
            steps_raw[t] += sum(set(vs)) if len(vs) > 1 else vs[0]
    steps = dict(d.select("minute", "steps").drop_nulls().iter_rows())
    assert set(steps) == set(steps_raw)
    assert sum(steps.values()) == pytest.approx(sum(steps_raw.values()))
    assert r["hr_minutes"] == len(hr_raw) and r["days_with_data"] >= 1


@need_p1
def test_implausible_heart_rates_are_dropped_and_counted():
    reasons = Counter()
    df = pl.DataFrame({"datetime": ["2020-01-01 00:00:05", "2020-01-01 00:00:10.000", "2020-01-01 00:00:15",
                                    "2020-01-01 00:01:00", "bad"],
                       "heartrate": ["60", "71", "250", "20", "70"]})
    out = sb.minute_hr(df, reasons)
    # several readings in one minute: their mean and their count
    assert out.height == 1 and out["hr"].item() == pytest.approx(65.5) and out["hr_n"].item() == 2
    assert reasons["heart rate outside 30-220 bpm"] == 2 and reasons["heart-rate row with an unreadable time"] == 1


@need_p1
@need_p2
def test_events_match_the_papers_tables():
    ev = sb.events_table(RAW, SETS, ["stanford-phase1", "stanford-phase2"])
    p1 = ev.filter(pl.col("set") == "stanford-phase1")
    p2 = ev.filter(pl.col("set") == "stanford-phase2")
    assert Counter(p1["kind"].to_list()) == {"COVID-19": 32, "other illness": 15}  # Mishra 2020: 32 and 15
    assert p2.height == 84 and p2["test_date"].null_count() == 0  # Alavi 2022: 84 positives, each with a test date
    # the anchor is the onset where given and the test date otherwise, never anything else
    for onset, test, anchor, kind in ev.select("onset", "test_date", "anchor", "anchor_kind").iter_rows():
        assert anchor == (onset if onset is not None else test)
        assert kind == ("symptom onset" if onset is not None else "test date")
    # onset comes before or with the positive test for nearly everyone (dates shifted per person, not per row)
    both = ev.drop_nulls(["onset", "test_date"])
    assert (both["test_date"] >= both["onset"]).mean() > 0.9


@need_p2
def test_phase2_names_each_persons_device():
    people = sb.stanford_members(P2, "phase2")
    devices = Counter(p["device"] for p in people.values())
    assert set(devices) == {"Fitbit", "NonFitbit"} and devices["Fitbit"] > 900 and devices["NonFitbit"] > 900
    assert all(p["hr"] for p in people.values())


@need_hupa
def test_hupa_grid_holds_raw_glucose_and_raw_heart_rate_only():
    person = "HUPA0002P"
    reasons = Counter()
    d, info = sb.build_hupa_person(HUPA / "Raw_Data" / person, HUPA / "Preprocessed" / f"{person}.csv", reasons)
    raw = []
    for f in sorted((HUPA / "Raw_Data" / person / "free_style_sensor").glob("*.csv")):
        raw += sb.glucose_readings(f)
    by_bin = defaultdict(list)
    for t, v, src in raw:
        if src == info["source"]:
            by_bin[t.replace(minute=t.minute - t.minute % 5, second=0)].append(v)
    got = dict(d.select("time", "glucose").drop_nulls().iter_rows())
    assert got and set(got) <= set(by_bin)
    for t, v in got.items():
        assert v == pytest.approx(sum(by_bin[t]) / len(by_bin[t]))
    # far fewer readings than the interpolated grid: Libre history is every 15 min
    assert info["glucose_bins"] < 0.5 * info["preprocessed_glucose_bins"]
    # raw heart rate: a bin has a value exactly when the Fitbit file has a reading in it
    hr = sb.fitbit_day_files(HUPA / "Raw_Data" / person, "heart")
    bins = set(hr.filter(pl.col("v").is_between(sb.HR_MIN, sb.HR_MAX))["t"].dt.truncate("5m").to_list())
    grid = set(d["time"].to_list())
    assert set(d.filter(pl.col("hr").is_not_null())["time"].to_list()) == bins & grid


@need_hupa
def test_hupa_source_choice_follows_the_authors_series():
    # HUPA0001P wore both a Libre and the Medtronic pump's sensor; the authors' series is the pump's
    reasons = Counter()
    _, info = sb.build_hupa_person(HUPA / "Raw_Data" / "HUPA0001P", HUPA / "Preprocessed" / "HUPA0001P.csv", reasons)
    assert info["source"] == "medtronic"
    assert info["sources"]["medtronic"]["median_abs_diff"] < info["sources"]["libre"]["median_abs_diff"]


def test_a_malformed_or_empty_export_gives_no_readings(tmp_path):
    (tmp_path / "empty.csv").write_text("")
    (tmp_path / "junk.csv").write_text("a;b;c\n1;2;3\n")
    assert sb.glucose_readings(tmp_path / "empty.csv") == []
    assert sb.glucose_readings(tmp_path / "junk.csv") == []


def test_times_in_every_export_format_parse():
    assert sb.parse_time("2018/06/13 17:19") == dt.datetime(2018, 6, 13, 17, 19)
    assert sb.parse_time("17/1/20 10:04") == dt.datetime(2020, 1, 17, 10, 4)
    assert sb.parse_time("17-11-2021 11:52") == dt.datetime(2021, 11, 17, 11, 52)
    assert sb.parse_time("28/06/2018 5:16:34") == dt.datetime(2018, 6, 28, 5, 16, 34)
    assert sb.parse_time("not a time") is None
    assert sb.parse_number("7,5") == 7.5 and sb.parse_number("Alto") is None


def test_sleep_stages_become_minutes_and_fractional_seconds_parse():
    df = pl.DataFrame({"datetime": ["2020-01-01 23:00:00.000", "2020-01-01 23:03:00"],
                       "stage_duration": ["180", "120"], "stage": ["wake", "light"]})
    d = sb.minute_sleep(df).sort("minute")
    assert d["asleep"].to_list() == [False, False, False, True, True]
    assert d["minute"][0] == dt.datetime(2020, 1, 1, 23, 0)


@need_p2
def test_an_empty_file_in_the_release_is_counted_and_skipped(tmp_path):
    # P111659's Apple step file is empty (1 byte); its heart rate is still built and the empty file is counted
    people = sb.stanford_members(P2, "phase2")
    r = sb.build_person_safe((P2, "stanford-phase2", "P111659", people["P111659"], tmp_path))
    assert "failed" not in r
    assert r["reasons"]["empty steps file"] == 1 and r["hr_minutes"] > 0 and r["step_minutes"] == 0


def test_a_twelve_hour_clock_in_an_apple_export_parses():
    reasons = Counter()
    df = pl.DataFrame({"datetime": ["2025-02-23 9:58:00 am", "2025-02-23 12:05:10 pm", "2025-02-23 12:01:00 am"],
                       "heartrate": ["80", "90", "60"]})
    out = sb.minute_hr(df, reasons).sort("minute")
    assert out["minute"].to_list() == [dt.datetime(2025, 2, 23, 0, 1), dt.datetime(2025, 2, 23, 9, 58),
                                       dt.datetime(2025, 2, 23, 12, 5)]
    assert reasons["heart-rate row with an unreadable time"] == 0
