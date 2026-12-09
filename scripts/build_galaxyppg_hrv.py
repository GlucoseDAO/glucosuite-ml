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
- `watch_ppg_slope`: the same beats timed at the steepest rise before each peak, between samples (added after the
  first scoring found the peak-timed HRV at the null; chosen from the literature before rescoring, not tuned);
- `e4_ibi`: the Empatica E4's beat intervals.

Every source is cleaned by one rule: intervals of 300 to 2000 ms, and none that differs by more than 20 % from the
one before (Malik). A window gives a value only when its kept intervals cover at least half of it; otherwise
its values are null, and `coverage` says how much there was. Nothing is filled.

The Polar timestamps are UTC+9 by the README (`phoneTimestamp`): 9 h are taken off. The devices still differ by
seconds to a minute and a half (P15's chest by 44 s from its watch, every E4 by 30 to 50 s from the chest), so the
watch's clock, which the session log shares, is the reference: the chest is moved onto it by the lag at which their
heart rates agree best, and the E4's beats onto the moved chest. Each lag is in the manifest. The alignment reads
heart rate, so the windows' heart-rate agreement is a little flattered by it; RMSSD and SDNN are not fitted.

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
SOURCES = ("polar", "watch_ibi", "watch_ppg", "watch_ppg_slope", "e4_ibi")
FLIPS: dict[str, dict] = {}
MAX_ALIGN_BPM = 5.0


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


def watch_ppg_slope(z, uid):
    df = read(z, f"Dataset/{uid}/GalaxyWatch/PPG.csv")
    if df is None:
        return None
    df = df.filter(pl.col("status") == 0).sort("timestamp")
    t, rr, _ = ppg_beats(df["timestamp"].to_numpy().astype(np.float64), df["ppg"].to_numpy().astype(np.float64), "slope")
    return t, rr


def steepest_rise(cleaned: np.ndarray, up_t: np.ndarray, peak: int, step_ms: float) -> float | None:
    """The time of the steepest rise in the 300 ms before a peak, between samples by a parabola through the slope."""
    lo = max(0, peak - int(round(300 / step_ms)))
    d = np.diff(cleaned[lo: peak + 1])
    if len(d) < 3:
        return None
    k = int(np.argmax(d))
    offset = 0.0
    if 0 < k < len(d) - 1:
        den = d[k - 1] - 2 * d[k] + d[k + 1]
        offset = 0.5 * (d[k - 1] - d[k + 1]) / den if den != 0 else 0.0
    return float(up_t[lo + k] + (0.5 + offset) * step_ms) if -0.5 <= offset <= 0.5 else None


def ppg_beats(t: np.ndarray, x: np.ndarray, fiducial: str = "peak") -> tuple[np.ndarray, np.ndarray, dict]:
    """Beat times and intervals (ms) from a 25 Hz PPG, and how many runs were read with their sign flipped.
    fiducial `peak`: the systolic peak; `slope`: the steepest rise before it (Peralta et al. 2019 recommend it for
    pulse-rate variability), timed between samples. A run's sample period is its own measured mean (40.1 to 40.4 ms)."""
    import neurokit2 as nk
    from scipy.signal import resample_poly
    beats_t, flipped, runs = [], 0, 0
    # runs without a gap over 200 ms, each at least 10 s, processed alone
    cuts = np.flatnonzero(np.diff(t) > 200) + 1
    for seg_t, seg_x in zip(np.split(t, cuts), np.split(x, cuts)):
        if len(seg_t) < 250:
            continue
        step = (seg_t[-1] - seg_t[0]) / (len(seg_t) - 1) / 4
        up = resample_poly(seg_x, 4, 1)
        up_t = seg_t[0] + np.arange(len(up)) * step
        cleaned = nk.ppg_clean(up, sampling_rate=100)
        runs += 1
        if skew(cleaned) < 0:
            cleaned, flipped = -cleaned, flipped + 1
        _, info = nk.ppg_peaks(cleaned, sampling_rate=100, method="elgendi")
        peaks = np.asarray(info["PPG_Peaks"], dtype=int)
        if fiducial == "slope":
            found = [steepest_rise(cleaned, up_t, p, step) for p in peaks]
            pt = np.array([f for f in found if f is not None])
        else:
            pt = up_t[peaks]
        if len(pt) > 1:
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


def beat_hr(t: np.ndarray, rr: np.ndarray) -> pl.DataFrame:
    """Heart rate per whole second from beat intervals (`s`, `hr`)."""
    return pl.DataFrame({"s": np.floor(t / 1000).astype(np.int64), "hr": 60000 / rr}).group_by("s").agg(pl.col("hr").mean())


def best_lag(ref: pl.DataFrame | None, other: pl.DataFrame | None) -> tuple[int | None, float | None]:
    """The shift in seconds (|lag| <= 120) that, added to `other`'s clock, makes its heart rate agree best with
    `ref`'s, and the median absolute difference there (bpm). (None, None) with under 5 minutes in common."""
    if ref is None or other is None or ref.height < 300 or other.height < 300:
        return None, None
    best, best_err = None, None
    for lag in range(-120, 121):
        j = ref.join(other.with_columns(pl.col("s") + lag).rename({"hr": "o"}), on="s")
        if j.height > 300:
            err = float((j["hr"] - j["o"]).abs().median())
            if best_err is None or err < best_err:
                best, best_err = lag, err
    return best, best_err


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
        beats = {"polar": polar(z, uid), "watch_ibi": watch_ibi(z, uid), "watch_ppg": watch_ppg(z, uid),
                 "watch_ppg_slope": watch_ppg_slope(z, uid), "e4_ibi": e4_ibi(z, uid)}
        missing[uid] = sorted(k for k, v in beats.items() if v is None)
        # the watch's clock is the reference (the session log shares it): the chest is moved onto it by heart rate,
        # then the E4's beats onto the moved chest
        hr = read(z, f"Dataset/{uid}/GalaxyWatch/HR.csv")
        watch_hr = None if hr is None else (hr.filter(pl.col("hrStatus") == 1)
                                            .select((pl.col("timestamp") // 1000).alias("s"), pl.col("hr").cast(pl.Float64))
                                            .group_by("s").agg(pl.col("hr").mean()))
        lags[uid] = {}
        if beats["polar"] is not None:
            lag, err = best_lag(watch_hr, beat_hr(*clean(*beats["polar"])))
            lags[uid]["chest_to_watch"] = {"s": lag, "median_abs_bpm": err}
            if lag is not None:
                if err > MAX_ALIGN_BPM:
                    raise SystemExit(f"{uid}: chest and watch agree to {err:.1f} bpm at best (lag {lag} s); not aligned")
                beats["polar"] = (beats["polar"][0] + lag * 1000, beats["polar"][1])
            if beats["e4_ibi"] is not None and len(beats["e4_ibi"][0]):
                lag, err = best_lag(beat_hr(*clean(*beats["polar"])), beat_hr(*clean(*beats["e4_ibi"])))
                lags[uid]["e4_to_chest"] = {"s": lag, "median_abs_bpm": err}
                if lag is None or err > MAX_ALIGN_BPM:
                    beats["e4_ibi"] = None
                    missing[uid].append("e4_ibi (not aligned)")
                else:
                    beats["e4_ibi"] = (beats["e4_ibi"][0] + lag * 1000, beats["e4_ibi"][1])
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
        print(f"{uid}: lags {lags[uid]}; missing {missing[uid] or 'none'}", flush=True)
    windows = pl.DataFrame(rows, schema_overrides={"hr": pl.Float64, "rmssd_ms": pl.Float64, "sdnn_ms": pl.Float64})
    args.out.mkdir(parents=True, exist_ok=True)
    windows.write_parquet(args.out / "windows.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    given = windows.group_by("source", "window_s").agg(windows=pl.len(), with_value=pl.col("rmssd_ms").count()).sort("window_s", "source")
    manifest = {"source": str(args.zip), "licence": "CC BY 4.0 (Zenodo 14635823)", "code": f"scripts/build_galaxyppg_hrv.py at {commit}",
                "clocks": "the chest's phoneTimestamp taken as UTC+9 (README), 9 h subtracted; then the chest moved onto the watch's clock by the lag at which their heart rates agree best, and the E4's beats onto the moved chest's (search 120 s either way; refused above 5 bpm median difference); without a watch the chest keeps its own clock",
                "lags": lags, "watch_ppg_runs_flipped": FLIPS, "sources_missing": missing, "windows": given.to_dicts()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["windows"], indent=1))


if __name__ == "__main__":
    main()
