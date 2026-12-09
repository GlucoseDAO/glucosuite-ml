# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "scipy>=1.13", "neurokit2>=0.2.10", "pandas>=2.2"]
# ///
"""Beat-interval irregularity of each PulseWatch segment, the classical AF features, as a table (RM11).

    uv run --script scripts/build_pulsewatch_features.py --segments SEGMENTS_DIR --out OUT_DIR [--workers 4]

SEGMENTS_DIR is what `build_pulsewatch_segments.py` wrote. For each 30 s segment of 50 Hz PPG: the signal is cleaned
(NeuroKit2, 0.5-8 Hz), its sign chosen so the pulse is skewed upward (as RM9: read from the signal alone), and its
peaks found (Elgendi). Intervals outside 300-2000 ms are dropped; no interval is dropped for differing from the one
before, since that irregularity is what AF is. From the kept intervals:

- `beats`, `usable_share` (kept intervals' sum over 30 s: the signal-quality share), `mean_rr_ms`;
- `rmssd_ms`, `nrmssd` (RMSSD over the mean), `cv` (SD over the mean), `pnn50`;
- `tpr`: turning-point ratio, the share of inner intervals that are a local peak or trough (about 2/3 when random);
- `shannon`: Shannon entropy (bits) of the intervals in 16 equal bins between their 5th and 95th percentile.

A segment with fewer than 5 kept intervals gets null features (its `beats` and `usable_share` still said). Written:
`features.parquet` (subject, key, label and the features) and `manifest.json`. Labels are carried, never used.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl

FS = 50
MIN_INTERVALS = 5
FEATURES = ("mean_rr_ms", "rmssd_ms", "nrmssd", "cv", "pnn50", "tpr", "shannon")


def skew(x: np.ndarray) -> float:
    x = x - x.mean()
    sd = x.std()
    return float((x ** 3).mean() / sd ** 3) if sd > 0 else 0.0


def intervals(ppg: np.ndarray) -> np.ndarray:
    """Successive peak-to-peak intervals (ms) of a 50 Hz PPG, 300-2000 ms only."""
    import neurokit2 as nk
    x = np.asarray(ppg, dtype=np.float64)
    if not np.isfinite(x).all() or x.std() == 0:
        return np.array([])
    cleaned = nk.ppg_clean(x, sampling_rate=FS)
    if skew(cleaned) < 0:
        cleaned = -cleaned
    try:
        _, info = nk.ppg_peaks(cleaned, sampling_rate=FS, method="elgendi")
    except Exception:
        return np.array([])
    rr = np.diff(np.asarray(info["PPG_Peaks"], dtype=float)) * 1000 / FS
    return rr[(rr >= 300) & (rr <= 2000)]


def irregularity(rr: np.ndarray) -> dict:
    out = {"beats": int(len(rr)), "usable_share": round(float(rr.sum() / 30000), 4)} | {f: None for f in FEATURES}
    if len(rr) < MIN_INTERVALS:
        return out
    d = np.diff(rr)
    mean, rmssd = rr.mean(), float(np.sqrt(np.mean(d ** 2)))
    inner = rr[1:-1]
    turning = ((inner > rr[:-2]) & (inner > rr[2:])) | ((inner < rr[:-2]) & (inner < rr[2:]))
    lo, hi = np.percentile(rr, [5, 95])
    if hi > lo:
        counts, _ = np.histogram(np.clip(rr, lo, hi), bins=16, range=(lo, hi))
        p = counts[counts > 0] / counts.sum()
        shannon = float(-(p * np.log2(p)).sum())
    else:
        shannon = 0.0
    out.update(mean_rr_ms=float(mean), rmssd_ms=rmssd, nrmssd=rmssd / mean, cv=float(rr.std(ddof=1) / mean),
               pnn50=float((np.abs(d) > 50).mean()), tpr=float(turning.mean()), shannon=shannon)
    return out


def one(item) -> dict:
    subject, key, label, ppg = item
    return {"subject": subject, "key": key, "label": label, **irregularity(intervals(ppg))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    seg = pl.read_parquet(args.segments / "segments.parquet")
    items = zip(seg["subject"].to_list(), seg["key"].to_list(), seg["label"].to_list(), seg["ppg"].to_numpy())
    with Pool(args.workers) as pool:
        rows = list(pool.imap(one, items, chunksize=500))
    table = pl.DataFrame(rows, schema_overrides={f: pl.Float64 for f in FEATURES})
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out / "features.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    with_values = table.group_by("label").agg(segments=pl.len(), with_features=pl.col("rmssd_ms").count(),
                                              median_usable=pl.col("usable_share").median()).sort("label")
    manifest = {"segments": str(args.segments), "code": f"scripts/build_pulsewatch_features.py at {commit}",
                "min_intervals": MIN_INTERVALS, "by_label": with_values.to_dicts()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["by_label"]))


if __name__ == "__main__":
    main()
