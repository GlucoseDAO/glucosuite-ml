"""build_loneliness_night_hrv.py: Oura's 5-minute rows (zeros as unknown, nights split at gaps) and the clock check;
with LONELINESS_DIR set, one real participant's windows."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("neurokit2")
REAL = Path(os.environ.get("LONELINESS_DIR", "/nonexistent"))
real = pytest.mark.skipif(not REAL.is_dir(), reason="LONELINESS_DIR unset or missing: not tested")
H = 3_600_000


def test_oura_windows_nulls_and_nights(tmp_path):
    from build_loneliness_night_hrv import oura_windows
    f = tmp_path / "o.csv"
    rows = ["timestamp,OURA_sleep_rmssd_5min,OURA_sleep_hr_5min,OURA_sleep_hypnogram_5min,other",
            f"{0},0.0,0.0,4.0,x", f"{300_000},31.0,80.0,2.0,x", f"{600_000},40.0,70.0,1.0,x",
            f"{600_000},40.0,70.0,1.0,x",  # a repeated row counts once
            f"{20 * H},50.0,60.0,3.0,x", f"{5 * H},,,,y"]  # not a sleep row
    f.write_text("\n".join(rows) + "\n")
    o = oura_windows(f)
    assert o["t"].to_list() == [0, 300_000, 600_000, 20 * H]
    assert o["oura_rmssd"].to_list() == [None, 31.0, 40.0, 50.0] and o["oura_hr"].to_list()[0] is None
    assert o["night"].to_list() == [0, 0, 0, 1]


def test_lag_check_finds_a_shifted_clock():
    from build_loneliness_night_hrv import lag_check
    t = [k * 300_000 for k in range(40)]
    hr = [60 + (k % 7) * 5 for k in range(40)]
    shifted = pl.DataFrame({"t": t, "oura_hr": [float(x) for x in hr], "watch_hrm": [float(hr[k - 2]) if k >= 2 else None for k in range(40)]})
    got = lag_check(shifted)
    assert got["best_lag_min"] == -10 and got["median_abs_bpm_best"] == 0
    assert got["median_abs_bpm_lag0"] > 0


def test_watch_files_with_decimal_commas(tmp_path):
    from build_loneliness_night_hrv import watch_samples
    (tmp_path / "data_1.csv").write_text('timestamp,ppg,hrm,accx\n2,"2128966,50","61,00","-1,86"\n1,"2132615,00","0,00","0,63"\n')
    (tmp_path / "data_2.csv").write_text("timestamp,ppg,hrm,accx\n3,587786.0,62.0,-0.01\n1,1.0,1.0,1.0\n")
    w = watch_samples(tmp_path)
    assert w["timestamp"].to_list() == [1, 2, 3]  # sorted, a repeated time kept once
    assert w["ppg"].to_list()[1:] == [2128966.5, 587786.0] and w["hrm"].to_list()[1] == 61.0


@real
def test_one_real_participant(tmp_path):
    import subprocess
    import sys
    script = Path(__file__).with_name("build_loneliness_night_hrv.py")
    subprocess.run([sys.executable, str(script), "--src", str(REAL), "--out", str(tmp_path / "o"), "--people", "Participant_1"], check=True)
    w = pl.read_parquet(tmp_path / "o" / "windows.parquet")
    assert w["oura_hr"].count() > 0 and w["watch_rmssd"].count() > 0
    assert w["watch_hr"].drop_nulls().is_between(30, 150).all()
