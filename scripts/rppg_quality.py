# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy>=1.11", "scikit-learn>=1.4"]
# ///
"""A quality gate for selfie heart rate: which 30-second windows of ME-rPPG's pulse to trust, from the pulse alone.

    uv run --script scripts/rppg_quality.py --run RUN_DIR --out OUT_DIR [--readout LOW TILT HARMONIC] [--test RUN_DIR]

RUN_DIR is a `score_rppg_mcd.py --save-pulse` run: `windows.csv` (one row per window, with the model's and the
fingertip's heart rate) and `pulse/<person>_<step>.npz` (each window's model pulse on the 30 Hz grid). The gate reads
only the model's pulse and the frames without a face; the fingertip truth is used for the labels and the scores, never
as a feature. Features, per window:

- **snr:** the share of the 42-180 bpm band's power within 6 bpm of the dominant peak and of its first harmonic;
- **peak_ratio:** the dominant peak's power over the highest peak more than 12 bpm away from it;
- **half_gap:** bpm between the heart rates of the window's two 15-second halves;
- **no_face:** the share of the video's frames where no face was found.

A logistic regression on these predicts "within 5 bpm of the fingertip". It is scored by 5-fold cross-validation
grouped by person, so a person is never in the folds that fit and the fold that tests: AUROC, and at several shares of
windows kept, the mean miss, the share within 5 bpm and the share off by more than 10, with 95 % intervals over people
(2,000 bootstrap draws). The snr alone, with no fitting, is reported beside as the plain baseline.

`--readout` picks the pulse's peak as `rppg_ensemble.weighted` does (power times rate to the TILT, plus HARMONIC times
the power at twice the rate for a peak, nothing below LOW bpm) instead of taking the highest peak from 42 bpm; the
features are then read from that weighted spectrum. The setting is kept in `quality.json`, and `rppg_gate_onnx.py`
builds it into the graph.

`--test` names a second run on people `--run` does not hold (checked): the gate fitted on all of `--run` is scored on
them too, at the same shares and at the app's cut of 0.7. Their windows are also played slower (`slowed`): the first
SLOW of each window stretched to its full length, so a true 70 bpm becomes 49. That stands in for slow resting hearts,
which MCD-rPPG does not have. Counted there, for the readout and for the highest peak, on windows whose slowed truth
is under 55 bpm: the mean miss, the share within 5 bpm and the share read at 1.5 times the truth or more. The slow
wave of movement is slowed with the pulse, so this shows whether a slow pulse is taken for its overtone, no more.

Writes `OUT_DIR/quality.json` (the scores and the coefficients of the gate fitted on everyone) and
`OUT_DIR/windows.csv` (each window's features and its cross-validated probability).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rppg_ensemble  # noqa: E402

GOOD_BPM, BIG_BPM = 5.0, 10.0
FEATURES = ("snr", "peak_ratio", "half_gap", "no_face")
KEEP = (1.0, 0.8, 0.6, 0.4)
APP_CUT = 0.7  # rppg_face_package.QUALITY_MIN
SLOW, SLOW_BPM = 0.7, 55.0


def spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(bpm, power) of x over 42-180 bpm, Welch with the same settings as score_rppg_ubfc.heart_rate."""
    from scipy.signal import welch
    p, q = welch(x - x.mean(), fs, nfft=int(1e5 / fs), nperseg=min(len(x) - 1, 256))
    bpm = p * 60
    keep = (bpm >= 42) & (bpm <= 180)
    return bpm[keep], q[keep]


def scored(x: np.ndarray, fs: float, readout: dict | None, slack: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(bpm, what the readout takes the highest of): the spectrum itself, or its weighted form under `readout`."""
    if readout is None:
        return spectrum(x, fs)
    bpm, s = rppg_ensemble.weighted(*rppg_ensemble.spectra((x - x.mean())[None], fs), **readout, slack=slack)
    return bpm, s[0]


def features(x: np.ndarray, fs: float, readout: dict | None = None) -> dict:
    """The gate's features of one window of model pulse (see the module's docstring); NaN-free for any finite x."""
    bpm, q = scored(x, fs, readout)
    total = q.sum()
    if not np.isfinite(total) or total <= 0:
        return {"snr": 0.0, "peak_ratio": 1.0, "half_gap": 120.0, "hr": float("nan")}
    k = int(np.argmax(q))
    hr = float(bpm[k])
    near = (np.abs(bpm - hr) <= 6) | (np.abs(bpm - 2 * hr) <= 6)
    far = np.abs(bpm - hr) > 12
    second = q[far].max() if far.any() else 0.0
    half = len(x) // 2
    h1, h2 = (float(b[np.argmax(p)]) for b, p in (scored(x[s], fs, readout) for s in (slice(0, half), slice(half, None))))
    return {"snr": float(q[near].sum() / total), "peak_ratio": float(q[k] / second) if second > 0 else 1e3,
            "half_gap": abs(h1 - h2), "hr": hr}


def person_folds(person: np.ndarray, k: int = 5, seed: int = 7) -> np.ndarray:
    """A fold number per row, the same for every row of one person; people dealt to folds at random."""
    people = np.unique(person)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(people), np.arange(len(people)) % k))
    return np.array([fold_of[p] for p in person])


def matrix(rows: list[dict]) -> np.ndarray:
    x = np.array([[r[f] for f in FEATURES] for r in rows], float)
    x[:, 1] = np.log(np.clip(x[:, 1], 1e-3, 1e3))  # peak_ratio spans orders of magnitude
    return x


def cross_validated(x: np.ndarray, good: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Each row's probability of 'good' from a gate fitted on the other folds only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = np.full(len(x), np.nan)
    for f in np.unique(folds):
        test = folds == f
        gate = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[~test], good[~test])
        out[test] = gate.predict_proba(x[test])[:, 1]
    return out


def kept_scores(score: np.ndarray, err: np.ndarray, person: np.ndarray, share: float, draws: int = 2000,
                seed: int = 7, cut: float | None = None) -> dict:
    """At the score cut that keeps SHARE of windows (or at CUT itself, when given): mean miss, within 5 bpm, off by more than 10, each with a 95 %
    interval from resampling people (a person's windows travel together)."""
    if cut is None:
        cut = np.quantile(score, 1 - share) if share < 1 else -np.inf
    kept = score >= cut
    people = np.unique(person)
    by = {p: np.flatnonzero((person == p) & kept) for p in people}

    def stats(idx: np.ndarray) -> tuple[float, float, float]:
        e = err[idx]
        return float(e.mean()), float((e <= GOOD_BPM).mean()), float((e > BIG_BPM).mean())

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        idx = np.concatenate([by[p] for p in rng.choice(people, len(people))])
        if len(idx):
            boot.append(stats(idx))
    lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    point = stats(np.flatnonzero(kept))
    names = ("mae_bpm", "within_5", "over_10")
    return {"share_kept": float(kept.mean()), "windows": int(kept.sum()), "people": int(len({*person[kept]})),
            **{n: [round(v, 3), round(a, 3), round(b, 3)] for n, v, a, b in zip(names, point, lo, hi)}}


def auroc(score: np.ndarray, good: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(good, score))


def load(run: Path, readout: dict | None) -> tuple[list[dict], list[np.ndarray], float]:
    """A run's windows with their features and their heart rate under the readout, their pulses, and the pulse's rate. The
    heart rate is the one the gate answers, never `windows.csv`'s, whose highest peak may be as low as 30 bpm."""
    with (run / "windows.csv").open() as f:
        table = list(csv.DictReader(f))
    rows, xs, missing, fs = [], [], set(), float("nan")
    pulses: dict[tuple[str, str], np.ndarray] = {}
    for r in table:
        key = (r["person"], r["step"])
        if key not in pulses:
            path = run / "pulse" / f"{key[0]}_{key[1]}.npz"
            if not path.is_file():
                missing.add(key)
                continue
            with np.load(path) as z:
                pulses[key], fs = z["model"], float(z["hz"])
        x = pulses[key][int(r["window"])]
        feat = features(x, fs, readout)
        rows.append({"person": r["person"], "step": r["step"], "window": int(r["window"]), **feat,
                     "no_face": int(r["frames_without_face"]) / max(int(r["frames"]), 1),
                     "hr_model": feat["hr"], "hr_truth": float(r["hr_truth"])})
        xs.append(x)
    if missing:
        raise SystemExit(f"{len(missing)} videos in {run}/windows.csv have no pulse file, e.g. {sorted(missing)[0]}")
    return rows, xs, fs


def slowed(xs: list[np.ndarray], truth: np.ndarray, fs: float, readout: dict | None) -> dict:
    """The readout and the highest peak on the windows played at SLOW speed whose truth is then under SLOW_BPM."""
    t = truth * SLOW
    pick = np.flatnonzero((t < SLOW_BPM) & (t >= 42))
    out: dict = {"speed": SLOW, "windows": int(len(pick)), "truth_bpm": [round(float(v), 1) for v in (t[pick].min(), t[pick].max())]
                 if len(pick) else None}
    if not len(pick):
        return out
    slow = [np.interp(np.arange(len(xs[i])) * SLOW, np.arange(len(xs[i])), xs[i]) for i in pick]
    for name, r in (("readout", readout), ("highest_peak", None)):
        hr = np.array([features(x, fs, r)["hr"] for x in slow])
        err = np.abs(hr - t[pick])
        out[name] = {"mae_bpm": round(float(err.mean()), 2), "within_5": round(float((err <= GOOD_BPM).mean()), 3),
                     "read_at_1.5_times_or_more": round(float((hr >= 1.5 * t[pick]).mean()), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="a score_rppg_mcd.py --save-pulse output folder")
    ap.add_argument("--readout", type=float, nargs=3, metavar=("LOW", "TILT", "HARMONIC"),
                    help="how the pulse's peak is picked (default: the highest from 42 bpm)")
    ap.add_argument("--test", type=Path, help="a second run, of people --run does not hold, to score the fitted gate on")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: write a new version")
    readout = dict(zip(("low", "tilt", "harmonic"), a.readout)) if a.readout else None
    rows, _, _ = load(a.run, readout)
    person = np.array([r["person"] for r in rows])
    err = np.abs(np.array([r["hr_model"] - r["hr_truth"] for r in rows]))
    good = err <= GOOD_BPM
    x = matrix(rows)
    folds = person_folds(person)
    prob = cross_validated(x, good, folds)
    snr = x[:, 0]

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, good)
    scaler, logit = final.named_steps["standardscaler"], final.named_steps["logisticregression"]
    result = {"run": str(a.run), "windows": len(rows), "people": int(len(np.unique(person))),
              "good_bpm": GOOD_BPM, "big_bpm": BIG_BPM, "share_good": float(good.mean()),
              "auroc": {"gate_cross_validated": round(auroc(prob, good), 3), "snr_alone": round(auroc(snr, good), 3)},
              "fitted_on_everyone": {"features": list(FEATURES), "peak_ratio": "log, clipped to 1e-3..1e3",
                                     "mean": scaler.mean_.round(6).tolist(), "scale": scaler.scale_.round(6).tolist(),
                                     "coef": logit.coef_[0].round(6).tolist(), "intercept": round(float(logit.intercept_[0]), 6)}}
    result["gate"] = {k: v for k, v in zip(map(str, KEEP), [kept_scores(prob, err, person, s) for s in KEEP])}
    result["snr_alone"] = {k: v for k, v in zip(map(str, KEEP), [kept_scores(snr, err, person, s) for s in KEEP])}
    result["readout"] = readout
    if a.test:
        held, xs, fs = load(a.test, readout)
        who = np.array([r["person"] for r in held])
        both = set(who) & set(person)
        if both:
            raise SystemExit(f"{len(both)} people are in both --run and --test, e.g. {sorted(both)[0]}")
        truth = np.array([r["hr_truth"] for r in held])
        miss = np.abs(np.array([r["hr_model"] for r in held]) - truth)
        p = final.predict_proba(matrix(held))[:, 1]
        result["test"] = {"run": str(a.test), "windows": len(held), "people": int(len(np.unique(who))),
                          "auroc": round(auroc(p, miss <= GOOD_BPM), 3),
                          "gate": {str(s): kept_scores(p, miss, who, s) for s in KEEP},
                          f"gate_at_{APP_CUT}": kept_scores(p, miss, who, 1.0, cut=APP_CUT),
                          "slowed": slowed(xs, truth, fs, readout)}
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "windows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "step", "window", *FEATURES, "hr_model", "hr_truth", "fold", "p_good"])
        for r, fo, p in zip(rows, folds, prob):
            w.writerow([r["person"], r["step"], r["window"], *(f"{r[k]:.5g}" for k in FEATURES),
                        f"{r['hr_model']:.2f}", f"{r['hr_truth']:.2f}", int(fo), f"{p:.4f}"])
    (a.out / "quality.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("windows", "people", "share_good", "auroc", "gate", "snr_alone", "readout", "test") if k in result}, indent=1))


if __name__ == "__main__":
    main()
