# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy", "polars>=1.0", "wfdb>=6.3", "scikit-learn", "torch"]
# ///
"""Heart rate from a fingertip on the phone camera, scored on BUT PPG against the ECG heart rate.

    uv run --script scripts/finger_hr_butppg.py --data BUT_PPG_DIR --out OUT_DIR [--site finger|ear|all]

BUT PPG 2.0.0 (Nemcova et al. 2021, https://physionet.org/content/butppg/2.0.0/ , CC BY 4.0): 3,888 ten-second
recordings from 50 people on a Xiaomi Mi9 and a Huawei P20 Pro, the fingertip on the rear camera with the flash on
(site 1) or the ear on the front camera (site 0). The PPG is the inverted mean red value of each frame at 30 Hz, which
is what the app would compute on the phone. Truth: the heart rate from a chest ECG (`quality-hr-ann.csv`), and a
quality label (1 when most annotators read the heart rate from the PPG within 5 bpm of the ECG).

Three heart-rate estimates per recording, each scored on people it never saw (5 folds by person):
- guess: the mean heart rate of the training people;
- peak: the spectral peak between 40 and 180 bpm of the detrended, band-passed signal (no training);
- cnn: a small 1D CNN on the normalised signal, trained on the other folds' people.
And a "finger not placed well" check trained to predict the quality label: boosted trees on features of how clear
and steady the pulse is (peak share of power, spectral entropy, autocorrelation at the peak's lag, signal spread,
second-harmonic power, the two halves' rate difference, beat counting against the peak, frames at the extremes,
drift against pulse), beside the first check (a logistic model on the first four) as its control; reported as AUROC
and as the heart-rate error on the recordings it accepts, with the share it accepts.

Written to OUT_DIR (new): `recordings.csv` (one row per recording, every estimate), `scores.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import signal

FS = 30.0
LO_BPM, HI_BPM = 40.0, 180.0


def load(data: Path) -> pl.DataFrame:
    q = pl.read_csv(data / "quality-hr-ann.csv", encoding="utf8-lossy")
    s = pl.read_csv(data / "subject-info.csv", encoding="utf8-lossy")
    q = q.rename({q.columns[0]: "ID"})
    s = s.rename({s.columns[0]: "ID", "Ear/finger": "site", "Motion": "motion"})
    return q.join(s.select("ID", "site", "motion"), on="ID").with_columns(
        (pl.col("ID") // 1000).alias("person")).rename({"ID": "id", "Quality": "quality", "HR": "hr"})


def read_ppg(data: Path, rid: int) -> np.ndarray:
    """The inverted red mean of each frame, in time order.

    BUT PPG stores it two ways: 48 records as one signal per sample (300 one-sample signals, already the inverted red
    mean), the rest as three signals PPG_R, PPG_G, PPG_B of 300 samples each (the raw colour means). Flattening the
    second kind interleaves the colours and breaks the time axis, so the red channel is taken and inverted.
    """
    import wfdb
    rec = wfdb.read_record(str(data / str(rid) / f"{rid}_PPG"), layout="uniform")
    p = np.asarray(rec.signals.values, dtype=float)
    names = [c.logical.name for c in rec.metadata.channels]
    if "PPG_R" in names:
        return -p[:, names.index("PPG_R")]
    if p.shape[0] == 1:
        return p[0]
    raise SystemExit(f"record {rid}: unknown PPG layout {p.shape}, signals {names[:4]}")


def clean(x: np.ndarray) -> np.ndarray:
    x = signal.detrend(np.nan_to_num(x, nan=float(np.nanmean(x)) if np.isfinite(x).any() else 0.0))
    b, a = signal.butter(3, [LO_BPM / 60 / (FS / 2), HI_BPM / 60 / (FS / 2)], btype="band")
    return signal.filtfilt(b, a, x)


def spectrum(y: np.ndarray, n: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies in bpm and power of the Hann-windowed signal, zero-padded to n."""
    f = np.fft.rfftfreq(n, 1 / FS) * 60
    return f, np.abs(np.fft.rfft(y * np.hanning(len(y)), n)) ** 2


def spectral_hr(y: np.ndarray) -> float:
    f, p = spectrum(y)
    band = (f >= LO_BPM) & (f <= HI_BPM)
    return float(f[band][int(np.argmax(p[band]))])


def interval_hr(y: np.ndarray) -> float:
    """Heart rate from the median time between pulse peaks, at least 0.33 s apart (180 bpm)."""
    peaks, _ = signal.find_peaks(y, distance=max(1, int(FS * 60 / HI_BPM)), prominence=0.3 * np.std(y))
    if len(peaks) < 3:
        return float("nan")
    return float(60 * FS / np.median(np.diff(peaks)))


def peak_features(x: np.ndarray) -> dict:
    """Heart rate from the spectral peak, and features that say how clear and how steady the pulse is."""
    y = clean(x)
    f, p = spectrum(y)
    band = (f >= LO_BPM) & (f <= HI_BPM)
    fb, pb = f[band], p[band]
    hr = float(fb[int(np.argmax(pb))])
    total = float(pb.sum()) or 1.0
    share = float(pb[np.abs(fb - hr) <= 6].sum() / total)
    pn = pb / total
    entropy = float(-(pn[pn > 0] * np.log(pn[pn > 0])).sum() / np.log(len(pn)))
    lag = int(round(FS * 60 / hr))
    z = (y - y.mean()) / (y.std() or 1.0)
    ac = float(np.dot(z[:-lag], z[lag:]) / (len(z) - lag)) if 0 < lag < len(z) else 0.0
    # the second harmonic: a real pulse wave carries power at twice its rate
    h2 = float(p[np.abs(f - 2 * hr) <= 6].sum() / (p[np.abs(f - hr) <= 6].sum() or 1.0))
    # the two halves should agree on the rate, and so should counting beats
    half = len(y) // 2
    halves = abs(spectral_hr(clean(x[:half])) - spectral_hr(clean(x[half:])))
    ihr = interval_hr(y)
    beats_vs_peak = abs(ihr - hr) if np.isfinite(ihr) else 60.0
    # frames at the signal's own extremes: a camera pinned at its limit, or a finger lifted
    lo, hi = np.min(x), np.max(x)
    flat = float(np.mean((x <= lo + 0.01 * (hi - lo)) | (x >= hi - 0.01 * (hi - lo)))) if hi > lo else 1.0
    # how far the slow drift moves relative to the pulse: a moving finger swamps the pulse
    drift = float(np.log((np.std(signal.detrend(x)) + 1e-9) / (np.std(y) + 1e-9)))
    return {"hr_peak": hr, "peak_share": share, "entropy": entropy, "autocorr": ac,
            "log_spread": float(np.log(np.std(x) + 1e-9)), "harmonic2": h2, "halves_bpm": halves,
            "beats_vs_peak_bpm": beats_vs_peak, "flat_share": flat, "drift": drift}


def norm(x: np.ndarray) -> np.ndarray:
    y = clean(x)
    return ((y - y.mean()) / (y.std() or 1.0)).astype(np.float32)


def make_cnn():
    import torch.nn as nn
    layers, ch = [], 1
    for out in (16, 32, 32, 64):
        layers += [nn.Conv1d(ch, out, 7, padding=3), nn.BatchNorm1d(out), nn.ReLU(), nn.MaxPool1d(2)]
        ch = out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ch, 1))


def fit_cnn(xs: np.ndarray, hr: np.ndarray, seed: int, epochs: int):
    import torch
    torch.manual_seed(seed)
    net = make_cnn()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    mu, sd = float(hr.mean()), float(hr.std())
    X = torch.tensor(xs[:, None, :]); Y = torch.tensor(((hr - mu) / sd).astype(np.float32))[:, None]
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X), generator=g).split(64):
            xb = X[idx]
            shift = int(torch.randint(0, 31, (1,), generator=g))  # crop jitter: the app's window starts anywhere
            xb = torch.roll(xb, shift, dims=2)
            loss = torch.nn.functional.smooth_l1_loss(net(xb), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net, mu, sd


def predict_cnn(model, xs: np.ndarray) -> np.ndarray:
    import torch
    net, mu, sd = model
    with torch.no_grad():
        return net(torch.tensor(xs[:, None, :])).numpy()[:, 0] * sd + mu


def folds(people: np.ndarray, k: int, seed: int) -> np.ndarray:
    u = np.array(sorted(set(people.tolist())))
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    of = {p: i % k for i, p in enumerate(u)}
    return np.array([of[p] for p in people])


def mae_ci(err: np.ndarray, people: np.ndarray, seed: int = 0, n: int = 2000) -> list:
    """Mean absolute error with a 95 % interval from resampling people."""
    u = np.unique(people)
    by = {p: err[people == p] for p in u}
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([by[p] for p in rng.choice(u, len(u))]).mean() for _ in range(n)]
    return [round(float(err.mean()), 2), round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)]


def summary(d: pl.DataFrame, col: str) -> dict:
    err = (d[col] - d["hr"]).abs().to_numpy()
    return {"n": d.height, "people": d["person"].n_unique(), "mae": mae_ci(err, d["person"].to_numpy()),
            "within_5_bpm": round(float((err <= 5).mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--site", choices=["finger", "ear", "all"], default="finger")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)

    d = load(a.data)
    if a.site != "all":
        d = d.filter(pl.col("site") == (1 if a.site == "finger" else 0))
    sigs, bad = [], {}
    for rid in d["id"].to_list():
        x = read_ppg(a.data, rid)
        if len(x) < 200 or not np.isfinite(x).any():
            bad[rid] = f"{len(x)} samples"
        sigs.append(x)
    if bad:
        raise SystemExit(f"{len(bad)} recordings unreadable or short, e.g. {list(bad.items())[:3]}")
    n = min(len(x) for x in sigs)
    feats = pl.DataFrame([peak_features(x) for x in sigs])
    d = pl.concat([d, feats], how="horizontal")
    xs = np.stack([norm(x[:n]) for x in sigs])

    fold = folds(d["person"].to_numpy(), a.folds, a.seed)
    hr = d["hr"].to_numpy().astype(float)
    guess, cnn, qprob, qlin = (np.zeros(len(d)) for _ in range(4))
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fcols = ["peak_share", "entropy", "autocorr", "log_spread"]  # the first check's features, kept as its control
    gcols = fcols + ["harmonic2", "halves_bpm", "beats_vs_peak_bpm", "flat_share", "drift"]
    F, G = d.select(fcols).to_numpy(), d.select(gcols).to_numpy()
    qual = d["quality"].to_numpy()
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        guess[te] = hr[tr].mean()
        cnn[te] = predict_cnn(fit_cnn(xs[tr], hr[tr], a.seed + k, a.epochs), xs[te])
        lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(F[tr], qual[tr])
        qlin[te] = lin.predict_proba(F[te])[:, 1]
        gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                            random_state=a.seed).fit(G[tr], qual[tr])
        qprob[te] = gb.predict_proba(G[te])[:, 1]
    d = d.with_columns(pl.Series("hr_guess", guess), pl.Series("hr_cnn", cnn), pl.Series("fold", fold),
                       pl.Series("quality_prob", qprob), pl.Series("quality_prob_first", qlin))
    d.write_csv(a.out / "recordings.csv")

    from sklearn.metrics import roc_auc_score
    scores = {"site": a.site, "folds": a.folds, "epochs": a.epochs, "seed": a.seed, "samples": n,
              "quality_good_share": round(float(qual.mean()), 3)}
    for name, sub in [("all", d), ("good_quality", d.filter(pl.col("quality") == 1)),
                      ("at_rest", d.filter(pl.col("motion") == "0"))]:
        scores[name] = {m: summary(sub, f"hr_{m}") for m in ("guess", "peak", "cnn")}
    scores["quality_check_auroc"] = round(float(roc_auc_score(qual, qprob)), 3)
    scores["quality_check_auroc_first"] = round(float(roc_auc_score(qual, qlin)), 3)
    for t in (0.7, 0.5, 0.3):
        acc = d.filter(pl.col("quality_prob") >= t)
        scores[f"accepted_at_{t}"] = {"share": round(acc.height / d.height, 3),
                                      **{m: summary(acc, f"hr_{m}") for m in ("peak", "cnn")}} if acc.height else None
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
