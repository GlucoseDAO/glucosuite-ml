# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "scipy>=1.13", "onnxruntime"]
# ///
"""A reference walk for the app's check of the pocket step finder: raw sensor events in, the expected output out.

    uv run --script scripts/gait_reference_pair.py --wisdm WISDM_RAW_DIR --model gait_steps_thigh.onnx --out DIR \
        [--subject 1644] [--seconds 30]

The walk comes from WISDM (https://archive.ics.uci.edu/dataset/507, CC BY 4.0): an Android phone in a trouser
pocket, accelerometer (gravity included) and gyroscope at about 20 Hz, timestamps in ns, activity `A` (walking).
The FDA walkway data the model trained on may not be shared, so it is not used here. This pair checks the app's
plumbing (reading events, resampling, the graph, peak picking), not how well the model finds steps.

Resampling, as the app does it: one clock at 100 Hz from the later of the two sensors' first events to the earlier
of their last, each axis interpolated linearly between its own events.

Written to DIR: `reference_events.csv` (timestamp_ns, sensor, x, y, z; the raw events of the walk, in time order),
`reference_strike.csv` (sample, strike; the model's output on the resampled walk), `reference.json` (sample count,
start time, steps found with threshold 0.3 and 25 samples apart, their mean interval and its coefficient of
variation, and the tolerance for the check).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

RATE = 100
THRESHOLD, MIN_GAP = 0.3, 25


def read_wisdm(path: Path, subject: int, activity: str = "A") -> np.ndarray:
    """(timestamp_ns, x, y, z) rows of one subject and activity, in time order; refuses none."""
    rows = []
    for line in path.read_text().splitlines():
        parts = line.strip().rstrip(";").split(",")
        if len(parts) == 6 and parts[0] == str(subject) and parts[1] == activity:
            rows.append((int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])))
    if not rows:
        raise SystemExit(f"no rows for subject {subject}, activity {activity} in {path}")
    out = np.array(rows, dtype=np.float64)
    return out[np.argsort(out[:, 0], kind="stable")]


def resample(acc: np.ndarray, gyr: np.ndarray, rate: int = RATE) -> tuple[np.ndarray, int]:
    """[6, T] float32 on one clock from the later first event to the earlier last; and the clock's start in ns."""
    t0, t1 = max(acc[0, 0], gyr[0, 0]), min(acc[-1, 0], gyr[-1, 0])
    if t1 <= t0:
        raise SystemExit("the two sensors do not overlap in time")
    step = 1e9 / rate
    clock = t0 + step * np.arange(int((t1 - t0) // step) + 1)
    chans = [np.interp(clock, s[:, 0], s[:, k]) for s in (acc, gyr) for k in (1, 2, 3)]
    return np.stack(chans).astype(np.float32), int(t0)


def steps(score: np.ndarray) -> np.ndarray:
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(score, height=THRESHOLD, distance=MIN_GAP)
    return peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wisdm", type=Path, required=True, help="WISDM's raw folder (phone/accel, phone/gyro)")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subject", type=int, default=1644)
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    import onnxruntime as ort
    acc = read_wisdm(args.wisdm / "phone" / "accel" / f"data_{args.subject}_accel_phone.txt", args.subject)
    gyr = read_wisdm(args.wisdm / "phone" / "gyro" / f"data_{args.subject}_gyro_phone.txt", args.subject)
    start = max(acc[0, 0], gyr[0, 0])
    end = start + args.seconds * 1e9
    acc = acc[(acc[:, 0] >= start - 1e8) & (acc[:, 0] <= end + 1e8)]
    gyr = gyr[(gyr[:, 0] >= start - 1e8) & (gyr[:, 0] <= end + 1e8)]
    x, t0 = resample(acc, gyr)
    score = ort.InferenceSession(str(args.model)).run(None, {"sensors": x[None]})[0][0]
    found = steps(score)
    gaps = np.diff(found) / RATE
    args.out.mkdir(parents=True, exist_ok=True)
    events = sorted([(int(r[0]), "accelerometer", *r[1:]) for r in acc] + [(int(r[0]), "gyroscope", *r[1:]) for r in gyr])
    with (args.out / "reference_events.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ns", "sensor", "x", "y", "z"])
        w.writerows(events)
    with (args.out / "reference_strike.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "strike"])
        w.writerows((i, f"{v:.6f}") for i, v in enumerate(score))
    (args.out / "reference.json").write_text(json.dumps({
        "source": f"WISDM subject {args.subject}, activity A (walking), phone in trouser pocket; CC BY 4.0",
        "samples": int(x.shape[1]), "rate_hz": RATE, "clock_start_ns": t0,
        "steps": int(found.size), "step_samples": found.tolist(),
        "mean_interval_s": float(gaps.mean()) if gaps.size else None,
        "interval_cv": float(gaps.std(ddof=1) / gaps.mean()) if gaps.size > 2 else None,
        "tolerance": "strike within 1e-3 per sample; the same step count; step samples within 1"}, indent=1) + "\n")
    print(f"{x.shape[1]} samples, {found.size} steps, mean interval {gaps.mean():.3f} s")


if __name__ == "__main__":
    main()
