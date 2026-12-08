"""build_bigideas_cases.py against a real slice of BIG IDEAs person 001, the expected values computed from the raw CSVs."""
from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")

# the unpacked release; unset, these tests are skipped and say so
SRC = Path(os.environ.get("BIG_IDEAS_DIR", "/nonexistent"))
SCRIPT = Path(__file__).with_name("build_bigideas_cases.py")
pytestmark = pytest.mark.skipif(not (SRC / "001").is_dir(), reason="BIG_IDEAS_DIR unset or missing: not tested")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("bi")
    person = root / "src" / "001"
    person.mkdir(parents=True)
    for name in ("Dexcom", "Food_Log"):
        shutil.copy(SRC / "001" / f"{name}_001.csv", person)
    for name in ("ACC", "EDA", "IBI", "TEMP"):
        with (SRC / "001" / f"{name}_001.csv").open() as src, (person / f"{name}_001.csv").open("w") as dst:
            # beats end before the other signals do, so bins with a signal and no beat exist
            for i, line in enumerate(src):
                if i > (3000 if name == "IBI" else 60000):
                    break
                dst.write(line)
    out = root / "out"
    subprocess.run([sys.executable, str(SCRIPT), "--src", str(root / "src"), "--out", str(out)], check=True, capture_output=True)
    return person, out, pl.read_parquet(out / "grid.parquet"), pl.read_parquet(out / "origins.parquet")


def floor5(t: datetime) -> datetime:
    return t.replace(minute=t.minute - t.minute % 5, second=0, microsecond=0)


def test_rmssd_and_hr_match_the_raw_beats(built):
    person, _, grid, _ = built
    beats = [(datetime.fromisoformat(r[0]), float(r[1])) for r in csv.reader((person / "IBI_001.csv").open()) if r[0][:1].isdigit()]
    bins: dict[datetime, list] = {}
    for (t0, i0), (t1, i1) in zip(beats, beats[1:]):
        if abs((t1 - t0).total_seconds() - i1) < 0.05:
            bins.setdefault(floor5(t1), []).append(((i1 - i0) * 1000) ** 2)
    lo, hi = grid["t"].min(), grid["t"].max()
    some = [b for b, v in bins.items() if len(v) >= 20 and lo <= b <= hi][:5]
    assert some
    rows = {r["t"]: r for r in grid.filter(pl.col("t").is_in(some)).to_dicts()}
    for b in some:
        assert math.isclose(rows[b]["rmssd_ms"], math.sqrt(sum(bins[b]) / len(bins[b])), rel_tol=1e-9)
        ibis = [i for t, i in beats if floor5(t) == b]
        assert math.isclose(rows[b]["hr"], 60 / (sum(ibis) / len(ibis)), rel_tol=1e-9)


def test_glucose_and_carbs_are_the_raw_values(built):
    person, _, grid, _ = built
    egv = {}
    with (person / "Dexcom_001.csv").open() as f:
        for r in csv.DictReader(f):
            if r["Event Type"] == "EGV" and r["Glucose Value (mg/dL)"]:
                egv[floor5(datetime.fromisoformat(r["Timestamp (YYYY-MM-DDThh:mm:ss)"]))] = float(r["Glucose Value (mg/dL)"])
    got = {r["t"]: r["glucose"] for r in grid.drop_nulls("glucose").select("t", "glucose").to_dicts()}
    assert got == egv
    lo, hi = grid["t"].min(), grid["t"].max() + timedelta(minutes=5)
    carbs = sum(float(r["total_carb"] or 0) for r in csv.DictReader((person / "Food_Log_001.csv").open())
                if r["time_begin"] and lo <= datetime.fromisoformat(r["time_begin"]) < hi)
    assert math.isclose(grid["carbs_g"].sum(), carbs)


def test_origins_read_truth_from_the_grid_after_a_day(built):
    _, _, grid, origins = built
    assert origins.height > 0
    lookup = dict(zip(grid["t"].to_list(), grid["glucose"].to_list()))
    first = grid.drop_nulls("glucose")["t"].min()
    for r in origins.to_dicts():
        assert r["t"].minute == 0 and r["t"] - first >= timedelta(hours=24)
        for h in (30, 60, 90, 120):
            assert r[f"truth_{h}"] == lookup.get(r["t"] + timedelta(minutes=h))


def test_a_missing_wrist_bin_stays_null(built):
    _, _, grid, _ = built
    # the wrist slice ends long before the glucose record: later bins have glucose and no wrist value
    late = grid.filter(pl.col("t") > grid["t"].max() - timedelta(days=1))
    assert late["glucose"].count() > 0 and late["eda"].count() == 0 and late["beats"].count() == 0


def test_refuses_to_write_over_a_built_version(built):
    person, out, _, _ = built
    result = subprocess.run([sys.executable, str(SCRIPT), "--src", str(person.parent), "--out", str(out)], capture_output=True, text=True)
    assert result.returncode != 0 and "not empty" in result.stderr


def test_every_wrist_signal_keeps_its_own_bins(built):
    person, _, grid, _ = built
    lo, hi = grid["t"].min(), grid["t"].max()
    eda = {floor5(datetime.fromisoformat(r[0])) for r in csv.reader((person / "EDA_001.csv").open()) if r[0][:1].isdigit()}
    assert grid.drop_nulls("eda")["t"].to_list() == sorted(b for b in eda if lo <= b <= hi)


def test_a_food_log_without_header_is_read_by_its_known_layout_or_refused(tmp_path):
    import build_bigideas_cases as b
    raw = SRC / "003" / "Food_Log_003.csv"
    rows = [r for r in csv.reader(raw.open()) if r]
    got = b.meals(raw)
    assert got.height == len(rows) and math.isclose(got["carbs_g"].sum(), sum(float(r[8] or 0) for r in rows))
    odd = tmp_path / "Food_Log_x.csv"
    odd.write_text("\n".join(",".join(r[:10]) for r in rows[:3]) + "\n")
    with pytest.raises(SystemExit, match="does not know"):
        b.meals(odd)
