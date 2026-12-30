# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy>=1.11"]
# ///
"""Which fingertip heart rates of MCD-rPPG its ECG confirms, so a model is not marked wrong for a sensor's miss.

    uv run --script scripts/mcd_ecg_reference.py --mcd MCD_DIR --windows RUN/windows.csv [RUN/windows.csv ...] --out FILE.csv

The face-video scores take the Welch peak of the fingertip PPG as the truth. A loose or moving fingertip gives a false
one: person 7445 after squats reads 85, 85, 34, 84 and 30 bpm in five windows of one recording. Each recording also
has 30 s of 12-lead ECG at 500 Hz (`ecg/<person>_<step>.json`). It carries no clock time, so it cannot be laid under a
given window; it says what the person's heart rate was around the recording.

The ECG's rate is 60 over the median gap between R peaks, per lead; the recording's rate is the median over the leads,
taken only where at least half of the 12 are within 3 bpm of it, else it is unknown. Three files (5214, 5904 and 8001
at rest) hold two ECGs one after the other: their mean is taken when both are within 5 bpm of it, else it is unknown. A window is `ok` (1) when the
fingertip's rate is within `--within` bpm (15: heart rate settles over the three minutes after squats) of it, 0 when it
is not, and is left out of the file when the ECG is missing or unknown. No model's answer is read.

Writes FILE.csv: `person,step,window,hr_fingertip,hr_ecg,ok`, and prints the counts.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def lead_rate(x: np.ndarray, fs: float) -> float:
    """Heart rate of one ECG lead from its R peaks, NaN with fewer than five beats."""
    from scipy.signal import butter, filtfilt, find_peaks
    if np.ptp(x) == 0 or not np.isfinite(x).all():
        return float("nan")
    b, a = butter(2, [8 / (fs / 2), 25 / (fs / 2)], btype="band")  # the QRS complex's band: P, T and drift are out
    e = filtfilt(b, a, x) ** 2
    k = int(0.1 * fs)
    e = np.convolve(e, np.ones(k) / k, mode="same")
    tops, _ = find_peaks(e, distance=int(0.3 * fs), height=0.25 * np.percentile(e, 98))
    return float(60 * fs / np.median(np.diff(tops))) if len(tops) >= 5 else float("nan")


def recording_rate(leads: np.ndarray, fs: float) -> float:
    """The leads' median rate, NaN unless at least half of all leads are within 3 bpm of it."""
    r = np.array([lead_rate(x, fs) for x in leads])
    if np.isnan(r).all():
        return float("nan")
    m = float(np.nanmedian(r))
    return m if np.mean(np.abs(r - m) <= 3) >= 0.5 else float("nan")


def documents(text: str) -> list[dict]:
    """Every JSON document of a file, in order."""
    out, at, decoder = [], 0, json.JSONDecoder()
    while at < len(text):
        d, at = decoder.raw_decode(text, at)
        out.append(d)
        while at < len(text) and text[at].isspace():
            at += 1
    return out


def ecg_rate(path: Path) -> float:
    """The file's heart rate; of two ECGs in one file the mean, NaN unless all are known and within 5 bpm of it."""
    rates = []
    for d in documents(path.read_text().strip()):
        n = min(len(x["values"]) for x in d["data"])
        rates.append(recording_rate(np.array([x["values"][:n] for x in d["data"]], float), float(d["frequency"])) if n
                     else float("nan"))
    m = float(np.mean(rates)) if rates else float("nan")
    return m if all(abs(x - m) <= 5 for x in rates) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mcd", type=Path, required=True)
    ap.add_argument("--windows", type=Path, nargs="+", required=True)
    ap.add_argument("--within", type=float, default=15.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: write a new version")
    truth: dict[tuple[str, str, int], float] = {}
    for path in a.windows:
        with path.open() as f:
            for r in csv.DictReader(f):
                truth[(r["person"], r["step"], int(r["window"]))] = float(r["hr_truth"])
    rates, missing = {}, 0
    for video in sorted({k[:2] for k in truth}):
        path = a.mcd / "ecg" / f"{video[0]}_{video[1]}.json"
        missing += not path.is_file()
        rates[video] = ecg_rate(path) if path.is_file() else float("nan")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ok = n = 0
    with a.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "step", "window", "hr_fingertip", "hr_ecg", "ok"])
        for k, t in sorted(truth.items()):
            e = rates[k[:2]]
            if np.isfinite(e):
                good = abs(t - e) <= a.within
                w.writerow([*k, f"{t:.2f}", f"{e:.2f}", int(good)])
                ok, n = ok + good, n + 1
    known = np.isfinite(list(rates.values()))
    print(json.dumps({"recordings": len(rates), "ecg_missing": missing, "ecg_rate_unknown": int((~known).sum()) - missing,
                      "windows": len(truth), "windows_checked": n, "windows_confirmed": int(ok)}, indent=1))


if __name__ == "__main__":
    main()
