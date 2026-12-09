# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "scipy>=1.13", "neurokit2>=0.2.10", "pandas>=2.2"]
# ///
"""HRV per window from a watch's pulse signal and from a chest ECG, side by side: GalaxyPPG (RM9).

    uv run --script scripts/build_galaxyppg_hrv.py --zip GalaxyPPG.zip --out OUT_DIR [--people P02,P03] [--window 60,300]

GalaxyPPG (Zenodo 14635823, CC BY 4.0) is read inside its zip, where it lies. Per participant and per session of
its `Event.csv` (ENTER to EXIT), cut into back-to-back windows of each --window length in seconds, four sources of
beat intervals give mean heart rate, RMSSD and SDNN:

- `polar`: the Polar H10 chest strap's beat intervals (from its ECG): the reference;
- `watch_ibi`: the Galaxy Watch5's own beat intervals (`HR.csv`, `ibiStatus` 0), timed by the row that carried them;
- `watch_ppg`: beats found by us in the watch's 25 Hz green PPG (`status` 0): each run without a gap upsampled to
  100 Hz and cleaned, its sign chosen so the cleaned pulse is skewed upward (a pulse rises fast and falls slowly;
  Elgendi 2016's skewness index), peaks found by NeuroKit2 (Elgendi), intervals between successive peaks. The sign
  is read from the watch signal alone, never from the chest's; the manifest counts the runs flipped;
- `e4_ibi`: the Empatica E4's beat intervals.

Every source is cleaned by one rule: intervals of 300 to 2000 ms, and none that differs by more than 20 % from the
one before (Malik). A window gives a value only when its kept intervals cover at least half of it; otherwise
its values are null, and `coverage` says how much there was. Nothing is filled.

The Polar timestamps are UTC+9 by the README (`phoneTimestamp`), the others UTC: 9 h are taken off, and the
manifest checks it per participant by the lag at which the chest and the watch's heart rates agree best.

Written to OUT_DIR (new, never one a run reads): `windows.parquet` (participant, session, window_s, start, source,
beats, coverage, hr, rmssd_ms, sdnn_ms) and `manifest.json`.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

POLAR_OFFSET_MS = 9 * 3600 * 1000
SOURCES = ("polar", "watch_ibi", "watch_ppg", "e4_ibi")
FLIPS: dict[str, dict] = {}


def read(z: zipfile.ZipFile, name: str) -> pl.DataFrame | None:
    try:
        return pl.read_csv(io.BytesIO(z.read(name)), infer_schema_length=10000)
    except KeyError:
        return None


def clean(t_ms: np.ndarray, rr_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intervals of 300-2000 ms that differ by at most 20 % from the previous interval (the previous raw one)."""
    keep = (rr_ms >= 300) & (rr_ms <= 2000)
    prev = np.concatenate([[np.nan], rr_ms[:-1]])
    keep &= ~(np.abs(rr_ms - prev) > 0.2 * prev)
    return t_ms[keep], rr_ms[keep]


def polar(z, uid):
    df = read(z, f"Dataset/{uid}/PolarH10/IBI.csv")
    if df is None:
        return None
    return df["phoneTimestamp"].to_numpy().astype(np.float64) - POLAR_OFFSET_MS, df["duration"].to_numpy().astype(np.float64)


def watch_ibi(z, uid):
    df = read(z, f"Dataset/{uid}/GalaxyWatch/HR.csv")
    if df is None:
        return None
    t, rr = [], []
    for ts, ibi, status in zip(df["timestamp"], df["ibi"], df["ibiStatus"]):
        values = json.loads(ibi) if isinstance(ibi, str) else []
        states = json.loads(status) if isinstance(status, str) else []
        for v, s in zip(values, states):
            if s == 0:
                t.append(ts)
                rr.append(v)
    return np.asarray(t, dtype=np.float64), np.asarray(rr, dtype=np.float64)


def watch_ppg(z, uid):
    df = read(z, f"Dataset/{uid}/GalaxyWatch/PPG.csv")
    if df is None:
        return None
    df = df.filter(pl.col("status") == 0).sort("timestamp")
    t, rr, FLIPS[uid] = ppg_beats(df["timestamp"].to_numpy().astype(np.float64), df["ppg"].to_numpy().astype(np.float64))
    return t, rr


def ppg_beats(t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Beat times and intervals (ms) from a 25 Hz PPG, and how many runs were read with their sign flipped."""
    import neurokit2 as nk
    from scipy.signal import resample_poly
    beats_t, flipped, runs = [], 0, 0
    # runs without a gap over 200 ms, each at least 10 s, processed alone
    cuts = np.flatnonzero(np.diff(t) > 200) + 1
    for seg_t, seg_x in zip(np.split(t, cuts), np.split(x, cuts)):
        if len(seg_t) < 250:
            continue
        up = resample_poly(seg_x, 4, 1)
        up_t = np.linspace(seg_t[0], seg_t[0] + (len(up) - 1) * 10.0, len(up))
        cleaned = nk.ppg_clean(up, sampling_rate=100)
        runs += 1
        if skew(cleaned) < 0:
            cleaned, flipped = -cleaned, flipped + 1
        _, info = nk.ppg_peaks(cleaned, sampling_rate=100, method="elgendi")
        peaks = np.asarray(info["PPG_Peaks"], dtype=int)
        if len(peaks) > 1:
            pt = up_t[peaks]
            beats_t.append(np.column_stack([pt[1:], np.diff(pt)]))
    counts = {"runs": runs, "flipped": flipped}
    if not beats_t:
        return np.array([]), np.array([]), counts
    b = np.concatenate(beats_t)
    return b[:, 0], b[:, 1], counts


def skew(x: np.ndarray) -> float:
    x = x - x.mean()
    sd = x.std()
    return float((x ** 3).mean() / sd ** 3) if sd > 0 else 0.0


def e4_ibi(z, uid):
    df = read(z, f"Dataset/{uid}/E4/IBI.csv")
    if df is None:
        return None
    cols = df.columns
    return df[cols[0]].to_numpy().astype(np.float64) / 1000, df[cols[1]].to_numpy().astype(np.float64) / 1000


def window_stats(t: np.ndarray, rr: np.ndarray, start: float, length_s: int) -> dict:
    inside = (t >= start) & (t < start + length_s * 1000)
    w = rr[inside]
    coverage = float(w.sum() / (length_s * 1000)) if len(w) else 0.0
    out = {"beats": int(len(w)), "coverage": round(coverage, 3), "hr": None, "rmssd_ms": None, "sdnn_ms": None}
    if coverage >= 0.5 and len(w) >= 3:
        out.update(hr=float(60000 / w.mean()), rmssd_ms=float(np.sqrt(np.mean(np.diff(w) ** 2))), sdnn_ms=float(w.std(ddof=1)))
    return out


def sessions(z, uid) -> list[tuple[str, float, float]]:
    ev = read(z, f"Dataset/{uid}/Event.csv")
    if ev is None:
        return []
    out, open_ = [], {}
    for ts, name, status in ev.sort("timestamp").iter_rows():
        if status == "ENTER":
            open_[name] = ts
        elif status == "EXIT" and name in open_:
            out.append((name, float(open_.pop(name)), float(ts)))
    return out


def lag_check(polar_beats, watch_hr: pl.DataFrame | None) -> float | None:
    """Seconds by which the watch's heart rate must move to agree best with the chest's (|lag| <= 120 s searched)."""
    if polar_beats is None or watch_hr is None:
        return None
    w = watch_hr.filter(pl.col("hrStatus") == 1)
    if w.height < 600:
        return None
    t, rr = polar_beats
    sec = np.floor(t / 1000).astype(np.int64)
    p = pl.DataFrame({"s": sec, "hr": 60000 / rr}).group_by("s").agg(pl.col("hr").mean())
    ws = w.select((pl.col("timestamp") // 1000).alias("s"), pl.col("hr").cast(pl.Float64).alias("w")).group_by("s").agg(pl.col("w").mean())
    best, best_err = None, np.inf
    for lag in range(-120, 121):
        j = p.join(ws.with_columns(pl.col("s") + lag), on="s")
        if j.height > 300:
            err = float((j["hr"] - j["w"]).abs().median())
            if err < best_err:
                best, best_err = lag, err
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", default="")
    parser.add_argument("--window", default="60,300", help="window lengths in seconds, comma-separated")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    lengths = [int(x) for x in args.window.split(",")]
    z = zipfile.ZipFile(args.zip)
    people = args.people.split(",") if args.people else sorted({n.split("/")[1] for n in z.namelist() if n.count("/") >= 2 and n.split("/")[1].startswith("P")})
    rows, lags, missing = [], {}, {}
    for uid in people:
        beats = {"polar": polar(z, uid), "watch_ibi": watch_ibi(z, uid), "watch_ppg": watch_ppg(z, uid), "e4_ibi": e4_ibi(z, uid)}
        missing[uid] = sorted(k for k, v in beats.items() if v is None)
        lags[uid] = lag_check(beats["polar"], read(z, f"Dataset/{uid}/GalaxyWatch/HR.csv"))
        if lags[uid] is not None and abs(lags[uid]) > 10:
            raise SystemExit(f"{uid}: chest and watch agree best at a lag of {lags[uid]} s; the clocks are not what the README says")
        cleaned = {k: clean(*v) for k, v in beats.items() if v is not None and len(v[0])}
        for name, start, end in sessions(z, uid):
            for length in lengths:
                s = start
                while s + length * 1000 <= end:
                    for source in SOURCES:
                        stats = window_stats(*cleaned[source], s, length) if source in cleaned else \
                            {"beats": 0, "coverage": 0.0, "hr": None, "rmssd_ms": None, "sdnn_ms": None}
                        rows.append({"participant": uid, "session": name, "window_s": length, "start_ms": int(s), "source": source, **stats})
                    s += length * 1000
        print(f"{uid}: lag {lags[uid]} s; missing {missing[uid] or 'none'}", flush=True)
    windows = pl.DataFrame(rows, schema_overrides={"hr": pl.Float64, "rmssd_ms": pl.Float64, "sdnn_ms": pl.Float64})
    args.out.mkdir(parents=True, exist_ok=True)
    windows.write_parquet(args.out / "windows.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    given = windows.group_by("source", "window_s").agg(windows=pl.len(), with_value=pl.col("rmssd_ms").count()).sort("window_s", "source")
    manifest = {"source": str(args.zip), "licence": "CC BY 4.0 (Zenodo 14635823)", "code": f"scripts/build_galaxyppg_hrv.py at {commit}",
                "polar_clock": "phoneTimestamp taken as UTC+9 (README), 9 h subtracted",
                "lag_check_s": lags, "watch_ppg_runs_flipped": FLIPS, "sources_missing": missing, "windows": given.to_dicts()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["windows"], indent=1))


if __name__ == "__main__":
    main()
