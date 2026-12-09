# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "scipy>=1.13"]
# ///
"""Wrist motion per window, from the Galaxy Watch alone, for the windows of a GalaxyPPG HRV build (RM12).

    uv run --script scripts/build_galaxyppg_motion.py --zip GalaxyPPG.zip --windows HRV_DIR/windows.parquet --out OUT_DIR

For each window `windows.parquet` holds (participant, session, window_s, start_ms; the build of
`build_galaxyppg_hrv.py`, on the watch's clock, which the session log shares), the watch's 3-axis accelerometer
(`GalaxyWatch/ACC.csv`, about 25 Hz, m/s^2) gives:

- `acc_samples`, `acc_coverage`: samples in the window, and the share of it they cover at the measured rate;
- `acc_mag_mean`, `acc_mag_sd` (m/s^2) and `enmo_mg` (the mean of max(|a| / g - 1, 0), in milli-g): how much the
  wrist moves;
- the motion spectrum: each axis detrended and its Welch spectrum summed over the axes (so arm swing along one axis
  is not lost in the magnitude), on a 25 Hz grid; `motion_band_share` is the share of the power above 0.1 Hz that
  lies in the pulse band, 0.5 to 4 Hz (30 to 240 bpm), and `motion_peak_hz` the band's strongest frequency;
- `watch_hr`: the watch's own heart rate in the window (`HR.csv`, `hrStatus` 1), and against it
  `hr_overlap_share`, the share of the band's motion power within 0.1 Hz of that heart rate or its second harmonic,
  and `peak_minus_hr_bpm`, the motion peak minus that heart rate. This is how much the motion could pass for the
  pulse: when a step or a swing beats at the heart's rate, a PPG peak finder can lock onto it.

Every feature is read from the watch only, so a flag fitted on them can run on a watch; the chest's heart rate in
`windows.parquet` stays the label. A window with under half its accelerometer coverage gets null spectrum
features; one without a watch heart rate gets null overlap. Nothing is filled.

Written to OUT_DIR (new, never one a run reads): `motion.parquet`, one row per window of `windows.parquet`, joined to
it on (participant, session, window_s, start_ms), and `manifest.json`.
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
from scipy.signal import welch

G = 9.80665
FS = 25.0
BAND = (0.5, 4.0)
NEAR_HZ = 0.1
KEYS = ["participant", "session", "window_s", "start_ms"]
NULL_SPECTRUM = {"motion_band_share": None, "motion_peak_hz": None, "hr_overlap_share": None, "peak_minus_hr_bpm": None}


def read(z: zipfile.ZipFile, name: str) -> pl.DataFrame | None:
    try:
        return pl.read_csv(io.BytesIO(z.read(name)))
    except KeyError:
        return None


def spectrum(t_ms: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and the Welch power summed over the axes, each axis detrended, on a uniform FS grid."""
    grid = np.arange(t_ms[0], t_ms[-1], 1000 / FS)
    power = None
    for axis in range(3):
        y = np.interp(grid, t_ms, xyz[:, axis])
        f, p = welch(y, fs=FS, nperseg=min(len(y), int(FS * 20)), detrend="linear")
        power = p if power is None else power + p
    return f, power


def window_motion(t_ms: np.ndarray, xyz: np.ndarray, start: float, length_s: int, watch_hr: float | None,
                  period_ms: float) -> dict:
    inside = (t_ms >= start) & (t_ms < start + length_s * 1000)
    t, a = t_ms[inside], xyz[inside]
    out = {"acc_samples": int(inside.sum()), "acc_coverage": float(min(1.0, inside.sum() * period_ms / (length_s * 1000))),
           "acc_mag_mean": None, "acc_mag_sd": None, "enmo_mg": None, "watch_hr": watch_hr, **NULL_SPECTRUM}
    if len(t) < 2:
        return out
    mag = np.linalg.norm(a, axis=1)
    out.update(acc_mag_mean=float(mag.mean()), acc_mag_sd=float(mag.std()),
               enmo_mg=float(np.maximum(mag / G - 1, 0).mean() * 1000))
    if out["acc_coverage"] < 0.5:
        return out
    f, p = spectrum(t, a)
    above = f > 0.1
    band = (f >= BAND[0]) & (f <= BAND[1])
    total, in_band = float(p[above].sum()), float(p[band].sum())
    if total <= 0:
        return out
    peak = float(f[band][np.argmax(p[band])])
    out.update(motion_band_share=in_band / total, motion_peak_hz=peak)
    if watch_hr is not None and in_band > 0:
        hz = watch_hr / 60
        near = band & ((np.abs(f - hz) <= NEAR_HZ) | (np.abs(f - 2 * hz) <= NEAR_HZ))
        out.update(hr_overlap_share=float(p[near].sum()) / in_band, peak_minus_hr_bpm=peak * 60 - watch_hr)
    return out


def mean_hr(hr_t: np.ndarray, hr: np.ndarray, start: float, length_s: int) -> float | None:
    inside = (hr_t >= start) & (hr_t < start + length_s * 1000)
    return float(hr[inside].mean()) if inside.any() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True, help="windows.parquet of a build_galaxyppg_hrv.py run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    windows = pl.read_parquet(args.windows).select(KEYS).unique().sort(KEYS)
    z = zipfile.ZipFile(args.zip)
    rows, missing, rates = [], {}, {}
    for uid, group in windows.group_by("participant", maintain_order=True):
        uid = uid[0]
        acc = read(z, f"Dataset/{uid}/GalaxyWatch/ACC.csv")
        hr = read(z, f"Dataset/{uid}/GalaxyWatch/HR.csv")
        if acc is None:
            missing[uid] = "no watch ACC.csv"
            rows += [{**dict(zip(KEYS, k)), "acc_samples": 0, "acc_coverage": 0.0, "acc_mag_mean": None, "acc_mag_sd": None,
                      "enmo_mg": None, "watch_hr": None, **NULL_SPECTRUM} for k in group.iter_rows()]
            continue
        acc = acc.sort("timestamp").unique("timestamp", keep="first", maintain_order=True)
        t = acc["timestamp"].to_numpy().astype(np.float64)
        xyz = acc.select("x", "y", "z").to_numpy().astype(np.float64)
        period = float(np.median(np.diff(t)))
        rates[uid] = round(1000 / period, 2)
        if hr is None:
            missing[uid] = "no watch HR.csv"
            hr_t, hr_v = np.array([]), np.array([])
        else:
            hr = hr.filter((pl.col("hrStatus") == 1) & (pl.col("hr") > 0))
            hr_t, hr_v = hr["timestamp"].to_numpy().astype(np.float64), hr["hr"].to_numpy().astype(np.float64)
        for k in group.iter_rows():
            key = dict(zip(KEYS, k))
            rows.append({**key, **window_motion(t, xyz, key["start_ms"], key["window_s"],
                                                mean_hr(hr_t, hr_v, key["start_ms"], key["window_s"]), period)})
        print(f"{uid}: {group.height} windows, accelerometer {rates[uid]} Hz", flush=True)
    motion = pl.DataFrame(rows, infer_schema_length=None).sort(KEYS)
    if motion.height != windows.height:
        raise SystemExit(f"{motion.height} motion rows for {windows.height} windows")
    args.out.mkdir(parents=True, exist_ok=True)
    motion.write_parquet(args.out / "motion.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    manifest = {"source": str(args.zip), "windows": str(args.windows), "licence": "CC BY 4.0 (Zenodo 14635823)",
                "code": f"scripts/build_galaxyppg_motion.py at {commit}", "join_on": KEYS,
                "accelerometer_hz": rates, "missing": missing,
                "rows": motion.height, "with_spectrum": motion["motion_band_share"].count(),
                "with_overlap": motion["hr_overlap_share"].count()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("rows", "with_spectrum", "with_overlap", "missing")}, indent=1))


if __name__ == "__main__":
    main()
