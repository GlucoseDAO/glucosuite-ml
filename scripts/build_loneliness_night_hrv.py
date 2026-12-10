# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "scipy>=1.13", "neurokit2>=0.2.10", "pandas>=2.2"]
# ///
"""Night HRV from a Galaxy Watch's raw 25 Hz pulse beside an Oura ring's, 5 minutes at a time (RM12, night HRV).

    uv run --script scripts/build_loneliness_night_hrv.py --src LONELINESS_DIR --out OUT_DIR [--people Participant_1]

LONELINESS_DIR is the unzipped Dryad set "Loneliness and well-being in Finnish immigrants" (doi
10.5061/dryad.qz612jmrn, CC0): per `Participant_N/`, `Oura/oura_data_Participant_N.csv` and `Watch/data_*.csv`
(Galaxy Watch raw sensors: `timestamp` in ms, `ppg`, `hrm` the watch's own heart rate, motion; recordings of about
10 minutes through day and night). The `30sec_*` files are left out.

Oura's export carries a row every 5 minutes of sleep with its own `OURA_sleep_rmssd_5min`, `OURA_sleep_hr_5min` and
`OURA_sleep_hypnogram_5min` (1 deep, 2 light, 3 REM, 4 awake), at absolute times; a 0 there is a 5 minutes without a
value and is kept as null. Each such window [t, t + 5 min) is a row: the watch's PPG inside it goes through the
GalaxyPPG beat pipeline of `build_galaxyppg_hrv.py` unchanged (sign by skewness, Elgendi peaks, 300 to 2000 ms and
Malik's 20 % rule, a value only with half the window covered by kept intervals), giving `watch_rmssd`, `watch_hr`,
`watch_beats`, `watch_cover`; `watch_hrm` is the mean of the watch's own nonzero heart rate there. Nights are the
runs of 5-minute rows with no gap over an hour; a night's values are the medians of its windows that have both
RMSSDs, with their count (`nights.parquet`, nights with 3 or more such windows).

Clocks are not moved: the manifest gives, per person, the median |watch hrm - Oura hr| at lag 0 and at the best lag
within 15 minutes, so a misaligned clock shows rather than being fitted away.

Written to OUT_DIR (new): `windows.parquet`, `nights.parquet`, `manifest.json`. CC0 data; still people's health
records: aggregates only in chat.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from build_galaxyppg_hrv import clean, ppg_beats, window_stats  # noqa: E402  the RM9 pipeline, unchanged

WINDOW_S = 300
NIGHT_GAP_MS = 60 * 60 * 1000


def oura_windows(path: Path) -> pl.DataFrame:
    """Oura's 5-minute sleep rows: t (ms), oura_rmssd, oura_hr (null for 0), stage, night (run with no gap over 1 h)."""
    cols = ["timestamp", "OURA_sleep_rmssd_5min", "OURA_sleep_hr_5min", "OURA_sleep_hypnogram_5min"]
    o = pl.read_csv(path, columns=cols, infer_schema_length=0)
    o = o.filter(pl.col("OURA_sleep_hr_5min").is_not_null()).select(
        pl.col("timestamp").cast(pl.Int64).alias("t"),
        pl.col("OURA_sleep_rmssd_5min").cast(pl.Float64).alias("oura_rmssd"),
        pl.col("OURA_sleep_hr_5min").cast(pl.Float64).alias("oura_hr"),
        pl.col("OURA_sleep_hypnogram_5min").cast(pl.Float64).alias("stage"),
    ).unique("t").sort("t").with_columns(
        pl.when(pl.col("oura_rmssd") > 0).then(pl.col("oura_rmssd")),
        pl.when(pl.col("oura_hr") > 0).then(pl.col("oura_hr")))
    return o.with_columns((pl.col("t").diff().fill_null(0) > NIGHT_GAP_MS).cum_sum().alias("night"))


def watch_samples(folder: Path) -> pl.DataFrame | None:
    files = sorted(folder.glob("data_*.csv"))
    if not files:
        return None
    # some participants' files write numbers with a decimal comma, quoted ("2128966,00"): read as text, then convert
    parts = [pl.read_csv(f, columns=["timestamp", "ppg", "hrm"], schema_overrides={"ppg": pl.Utf8, "hrm": pl.Utf8})
             .with_columns(pl.col("ppg", "hrm").str.replace(",", ".", literal=True).cast(pl.Float64))
             for f in files]
    return pl.concat(parts).unique("timestamp", keep="first").sort("timestamp")


def window_values(t: np.ndarray, ppg: np.ndarray, hrm: np.ndarray, start: int) -> dict:
    inside = (t >= start) & (t < start + WINDOW_S * 1000)
    out = {"watch_samples": int(inside.sum()), "watch_rmssd": None, "watch_hr": None, "watch_beats": 0,
           "watch_cover": 0.0, "watch_hrm": None}
    h = hrm[inside]
    h = h[h > 0]
    if len(h):
        out["watch_hrm"] = float(h.mean())
    if inside.sum() < 25 * 60:  # under a minute of pulse: nothing to find beats in
        return out
    try:
        bt, rr, _ = ppg_beats(t[inside].astype(np.float64), ppg[inside].astype(np.float64))
    except (ValueError, IndexError):
        return out
    if len(bt) < 2:
        return out
    kt, kr = clean(bt, rr)
    s = window_stats(kt, kr, float(start), WINDOW_S)
    out.update(watch_rmssd=s["rmssd_ms"], watch_hr=s["hr"], watch_beats=s["beats"], watch_cover=s["coverage"])
    return out


def lag_check(rows: pl.DataFrame) -> dict:
    """Median |watch hrm - Oura hr| at lag 0 and the best shift of whole 5-minute steps within 15 minutes."""
    both = rows.filter(pl.col("watch_hrm").is_not_null() & pl.col("oura_hr").is_not_null())
    if both.height < 10:
        return {"windows": both.height}
    at0 = float((both["watch_hrm"] - both["oura_hr"]).abs().median())
    best = (0, at0)
    o = rows.select("t", "oura_hr")
    for k in (-3, -2, -1, 1, 2, 3):
        j = rows.select("t", "watch_hrm").with_columns(pl.col("t") + k * WINDOW_S * 1000).join(o, on="t").drop_nulls()
        if j.height >= 10:
            e = float((j["watch_hrm"] - j["oura_hr"]).abs().median())
            if e < best[1]:
                best = (k * 5, e)
    return {"windows": both.height, "median_abs_bpm_lag0": at0, "best_lag_min": best[0], "median_abs_bpm_best": best[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", default="")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    people = sorted(p.name for p in args.src.glob("Participant_*") if p.is_dir())
    if args.people:
        people = [p for p in people if p in set(args.people.split(","))]
    rows, per, clocks = [], {}, {}
    for uid in people:
        oura_files = sorted((args.src / uid / "Oura").glob("oura_data_*.csv"))
        watch = watch_samples(args.src / uid / "Watch")
        if not oura_files or watch is None:
            per[uid] = "no Oura" if not oura_files else "no watch data files"
            continue
        o = oura_windows(oura_files[0])
        t, ppg, hrm = (watch[c].to_numpy() for c in ("timestamp", "ppg", "hrm"))
        got = [{"participant": uid, **r, **window_values(t, ppg, hrm, r["t"])} for r in o.iter_rows(named=True)]
        frame = pl.DataFrame(got, infer_schema_length=None)
        clocks[uid] = lag_check(frame)
        rows.append(frame)
        per[uid] = {"oura_windows": o.height, "nights": int(o["night"].n_unique()),
                    "with_watch_rmssd": int(frame["watch_rmssd"].count()), "with_both": int(frame.filter(
                        pl.col("watch_rmssd").is_not_null() & pl.col("oura_rmssd").is_not_null()).height)}
        print(f"{uid}: {per[uid]}; clock {clocks[uid]}", flush=True)
    windows = pl.concat(rows, how="diagonal_relaxed")
    both = windows.filter(pl.col("watch_rmssd").is_not_null() & pl.col("oura_rmssd").is_not_null())
    nights = both.group_by("participant", "night").agg(
        pl.len().alias("windows"), pl.col("t").min().alias("first_t"),
        pl.col("watch_rmssd").median(), pl.col("oura_rmssd").median(),
        pl.col("watch_hr").median(), pl.col("oura_hr").median(), pl.col("watch_hrm").median()).filter(
        pl.col("windows") >= 3).sort("participant", "night")
    args.out.mkdir(parents=True, exist_ok=True)
    windows.write_parquet(args.out / "windows.parquet")
    nights.write_parquet(args.out / "nights.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({
        "source": str(args.src), "licence": "CC0 (Dryad doi 10.5061/dryad.qz612jmrn); health records: aggregates only",
        "code": f"scripts/build_loneliness_night_hrv.py at {commit}", "window_s": WINDOW_S,
        "pipeline": "build_galaxyppg_hrv.py ppg_beats (peak), clean, window_stats, unchanged",
        "windows": windows.height, "windows_with_both": both.height, "nights_with_3_or_more": nights.height,
        "people_with_nights": nights["participant"].n_unique(), "per_participant": per, "clocks": clocks}, indent=1) + "\n")
    print(json.dumps({"windows": windows.height, "with_both": both.height, "nights": nights.height}))


if __name__ == "__main__":
    main()
