# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy>=1.11", "scikit-learn>=1.4"]
# ///
"""A quality gate for selfie heart rate: which 30-second windows of ME-rPPG's pulse to trust, from the pulse alone.

    uv run --script scripts/rppg_quality.py --run RUN_DIR --out OUT_DIR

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

Writes `OUT_DIR/quality.json` (the scores and the coefficients of the gate fitted on everyone) and
`OUT_DIR/windows.csv` (each window's features and its cross-validated probability).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

GOOD_BPM, BIG_BPM = 5.0, 10.0
FEATURES = ("snr", "peak_ratio", "half_gap", "no_face")
KEEP = (1.0, 0.8, 0.6, 0.4)


def spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(bpm, power) of x over 42-180 bpm, Welch with the same settings as score_rppg_ubfc.heart_rate."""
    from scipy.signal import welch
    p, q = welch(x - x.mean(), fs, nfft=int(1e5 / fs), nperseg=min(len(x) - 1, 256))
    bpm = p * 60
    keep = (bpm >= 42) & (bpm <= 180)
    return bpm[keep], q[keep]


def features(x: np.ndarray, fs: float) -> dict:
    """The gate's features of one window of model pulse (see the module's docstring); NaN-free for any finite x."""
    bpm, q = spectrum(x, fs)
    total = q.sum()
    if not np.isfinite(total) or total <= 0:
        return {"snr": 0.0, "peak_ratio": 1.0, "half_gap": 120.0, "hr": float("nan")}
    k = int(np.argmax(q))
    hr = float(bpm[k])
    near = (np.abs(bpm - hr) <= 6) | (np.abs(bpm - 2 * hr) <= 6)
    far = np.abs(bpm - hr) > 12
    second = q[far].max() if far.any() else 0.0
    half = len(x) // 2
    h1, h2 = (float(spectrum(x[s], fs)[0][np.argmax(spectrum(x[s], fs)[1])]) for s in (slice(0, half), slice(half, None)))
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
                seed: int = 7) -> dict:
    """At the score cut that keeps SHARE of windows: mean miss, within 5 bpm, off by more than 10, each with a 95 %
    interval from resampling people (a person's windows travel together)."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="a score_rppg_mcd.py --save-pulse output folder")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: write a new version")
    with (a.run / "windows.csv").open() as f:
        table = list(csv.DictReader(f))
    rows, missing = [], set()
    pulses: dict[tuple[str, str], np.ndarray] = {}
    for r in table:
        key = (r["person"], r["step"])
        if key not in pulses:
            path = a.run / "pulse" / f"{key[0]}_{key[1]}.npz"
            if not path.is_file():
                missing.add(key)
                continue
            with np.load(path) as z:
                pulses[key] = z["model"]
                fs = float(z["hz"])
        if key in missing:
            continue
        x = pulses[key][int(r["window"])]
        feat = features(x, fs)
        rows.append({"person": r["person"], "step": r["step"], "window": int(r["window"]), **feat,
                     "no_face": int(r["frames_without_face"]) / max(int(r["frames"]), 1),
                     "hr_model": float(r["hr_model"]), "hr_truth": float(r["hr_truth"])})
    if missing:
        raise SystemExit(f"{len(missing)} videos in windows.csv have no pulse file, e.g. {sorted(missing)[0]}")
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
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "windows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "step", "window", *FEATURES, "hr_model", "hr_truth", "fold", "p_good"])
        for r, fo, p in zip(rows, folds, prob):
            w.writerow([r["person"], r["step"], r["window"], *(f"{r[k]:.5g}" for k in FEATURES),
                        f"{r['hr_model']:.2f}", f"{r['hr_truth']:.2f}", int(fo), f"{p:.4f}"])
    (a.out / "quality.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("windows", "people", "share_good", "auroc", "gate", "snr_alone")}, indent=1))


if __name__ == "__main__":
    main()
