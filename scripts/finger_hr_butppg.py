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
And a "finger not placed well" check: a logistic model on the peak method's spectral features (peak share of power,
spectral entropy, autocorrelation at the peak's lag, signal spread), trained to predict the quality label; reported as
AUROC and as the heart-rate error on the recordings it accepts, with the share it accepts.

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


def peak_features(x: np.ndarray) -> dict:
    """Heart rate from the spectral peak, and features that say how clear the peak is."""
    y = clean(x)
    n = 4096
    f = np.fft.rfftfreq(n, 1 / FS) * 60
    p = np.abs(np.fft.rfft(y * np.hanning(len(y)), n)) ** 2
    band = (f >= LO_BPM) & (f <= HI_BPM)
    fb, pb = f[band], p[band]
    i = int(np.argmax(pb))
    hr = float(fb[i])
    total = float(pb.sum()) or 1.0
    near = np.abs(fb - hr) <= 6
    share = float(pb[near].sum() / total)
    pn = pb / total
    entropy = float(-(pn[pn > 0] * np.log(pn[pn > 0])).sum() / np.log(len(pn)))
    lag = int(round(FS * 60 / hr))
    z = (y - y.mean()) / (y.std() or 1.0)
    ac = float(np.dot(z[:-lag], z[lag:]) / (len(z) - lag)) if 0 < lag < len(z) else 0.0
    return {"hr_peak": hr, "peak_share": share, "entropy": entropy, "autocorr": ac,
            "log_spread": float(np.log(np.std(x) + 1e-9))}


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
    guess, cnn, qprob = np.zeros(len(d)), np.zeros(len(d)), np.zeros(len(d))
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fcols = ["peak_share", "entropy", "autocorr", "log_spread"]
    F = d.select(fcols).to_numpy()
    qual = d["quality"].to_numpy()
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        guess[te] = hr[tr].mean()
        cnn[te] = predict_cnn(fit_cnn(xs[tr], hr[tr], a.seed + k, a.epochs), xs[te])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(F[tr], qual[tr])
        qprob[te] = clf.predict_proba(F[te])[:, 1]
    d = d.with_columns(pl.Series("hr_guess", guess), pl.Series("hr_cnn", cnn), pl.Series("fold", fold),
                       pl.Series("quality_prob", qprob))
    d.write_csv(a.out / "recordings.csv")

    from sklearn.metrics import roc_auc_score
    scores = {"site": a.site, "folds": a.folds, "epochs": a.epochs, "seed": a.seed, "samples": n,
              "quality_good_share": round(float(qual.mean()), 3)}
    for name, sub in [("all", d), ("good_quality", d.filter(pl.col("quality") == 1)),
                      ("at_rest", d.filter(pl.col("motion") == "0"))]:
        scores[name] = {m: summary(sub, f"hr_{m}") for m in ("guess", "peak", "cnn")}
    scores["quality_check_auroc"] = round(float(roc_auc_score(qual, qprob)), 3)
    for t in (0.5, 0.3):
        acc = d.filter(pl.col("quality_prob") >= t)
        scores[f"accepted_at_{t}"] = {"share": round(acc.height / d.height, 3),
                                      **{m: summary(acc, f"hr_{m}") for m in ("peak", "cnn")}} if acc.height else None
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
