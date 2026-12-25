# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy", "polars>=1.0", "wfdb>=6.3", "scikit-learn", "torch", "onnx", "onnxruntime",
#                 "onnxscript"]
# ///
"""Fingertip heart rate as one ONNX graph for the app's camera input, scored and exported from BUT PPG.

    uv run --script scripts/finger_hr_export.py --data BUT_PPG_DIR --out OUT_DIR

The app (glucowatch any-model, `kind: camera`) records the rear camera with the torch on, takes the mean red value
of each frame, puts it on a 30 Hz clock and feeds `ppg` as float32 [1, 1, T], T from 10 to 60 s of samples. The
graph does all the rest, so the app adds no signal code:
- invert, remove the linear drift, band-pass 40-180 bpm (a fixed FIR filter);
- the power spectrum over 40-180 bpm in 0.5 bpm steps (a DFT built in the graph for any T), its peak = the rate;
- `beat` [1, T]: the signal kept within 12 bpm of the peak, scaled so a beat's peak is near 1; the app's rule
  (local maxima above 0.5, at least 10 samples apart) then finds one event per beat, and heart rate = 60 / mean
  interval. The narrow band smooths beat-to-beat changes, so the spread is not an HRV measure;
- `quality` [1]: a logistic model on three features of the same spectrum (power share near the peak, spectral
  entropy, log signal spread), trained on BUT PPG's quality label. The app shows a trusted rate from 0.7, and from 0.4 a greyed-out
  uncertain one (the manifest's `quality.show_from`), never stored.

With `--steadiest` (v2) the exported graph runs all of this on every 10 s window of the recording, 1 s apart, and
reports only the window with the highest quality (`Steadiest`); a 10 s recording gives exactly the plain graph.

BUT PPG (https://physionet.org/content/butppg/2.0.0/ , CC BY 4.0), fingertip records, 5 folds by person: the
quality model is scored on people it never saw, with the app's own event rule on the graph's output; then it is
fitted on all people and exported. Written to OUT_DIR (new): `finger_hr.onnx`, `anymodel.json`, `scores.json`,
`reference.csv` (one good recording as the app would record it: t_ns, red_mean, green_mean, blue_mean),
`reference.json` (its expected beats, bpm and quality), `recordings.csv`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).parent))
import finger_hr_butppg as fh  # noqa: E402

FS = 30.0
THRESHOLD, MIN_GAP, QUALITY_MIN = 0.5, 10, 0.7
# from here up to QUALITY_MIN the app shows the rate greyed out as uncertain, never stored (glucowatch #27); on BUT PPG
# by person that band is 18 % of recordings, 45 % of them within 5 bpm (12.5 bpm mean miss), against 76 % above 0.7
QUALITY_SHOW_FROM = 0.4


class FingerHR(torch.nn.Module):
    def __init__(self, fs: float = FS, lo: float = 40.0, hi: float = 180.0, step: float = 0.5, taps: int = 61):
        super().__init__()
        self.fs = fs
        self.register_buffer("bpm", torch.arange(lo, hi + step / 2, step, dtype=torch.float32))
        fir = signal.firwin(taps, [lo / 60, hi / 60], pass_zero=False, fs=fs).astype(np.float32)
        self.register_buffer("fir", torch.tensor(fir)[None, None, :])
        self.pad = taps // 2
        self.register_buffer("w", torch.zeros(3))
        self.register_buffer("b", torch.zeros(()))
        self.register_buffer("mu", torch.zeros(3))
        self.register_buffer("sd", torch.ones(3))

    def parts(self, ppg: torch.Tensor):
        x = -ppg[:, 0, :]
        t = torch.arange(x.shape[-1], dtype=torch.float32, device=x.device)[None, :] / self.fs
        tc = t - t.mean(dim=-1, keepdim=True)
        xc = x - x.mean(dim=-1, keepdim=True)
        slope = (tc * xc).sum(-1, keepdim=True) / (tc * tc).sum(-1, keepdim=True)
        x = xc - slope * tc
        spread = torch.log(x.std(dim=-1) + 1e-6)
        y = torch.nn.functional.conv1d(x[:, None, :], self.fir, padding=self.pad)[:, 0, :]
        n = torch.arange(y.shape[-1], dtype=torch.float32, device=y.device)[None, :]
        win = 0.5 - 0.5 * torch.cos(2 * math.pi * n / (y.shape[-1] - 1))
        ang = 2 * math.pi * (self.bpm / 60)[:, None] * t[0][None, :]
        cos, sin = torch.cos(ang), torch.sin(ang)
        yw = y * win
        c, s = yw @ cos.T, yw @ sin.T
        p = c * c + s * s
        k = torch.argmax(p, dim=-1)
        hr = self.bpm[k]
        total = p.sum(-1) + 1e-12
        share = (p * (torch.abs(self.bpm[None, :] - hr[:, None]) <= 6)).sum(-1) / total
        pn = p / total[:, None]
        entropy = -(pn * torch.log(pn + 1e-12)).sum(-1) / math.log(self.bpm.shape[0])
        keep = (torch.abs(self.bpm[None, :] - hr[:, None]) <= 12).float()
        # rebuilt from the untapered signal: the taper that sharpens the spectrum would fade the first and last beats
        rec = ((y @ cos.T) * keep) @ cos + ((y @ sin.T) * keep) @ sin
        rec = rec - rec.mean(-1, keepdim=True)
        beat = rec / (rec.std(dim=-1, keepdim=True) * math.sqrt(2) + 1e-9)
        feats = torch.stack([share, entropy, spread], dim=-1)
        return beat, feats, hr

    def forward(self, ppg: torch.Tensor):
        beat, feats, _ = self.parts(ppg)
        quality = torch.sigmoid(((feats - self.mu) / self.sd) @ self.w + self.b)
        return beat, quality


class Steadiest(torch.nn.Module):
    """v2: the same graph on every 10 s window of a longer recording (1 s apart), and only the window with the highest
    quality speaks. A finger that shifts for a few seconds of a 30 s measurement no longer sinks the whole reading,
    as on the first real phone (a Samsung S22: slow brightness waves, best 10 s window 0.65 against 0.14 for the
    whole). `beat` is that window's beats in place and zero elsewhere, so the app's rule counts only them; `quality`
    is that window's. A 10 s input is one window, exactly the plain graph. Windows are cut and put back with fixed
    identity convolutions, standard ONNX operators for any T of at least WINDOW samples."""

    def __init__(self, net: FingerHR, window: int = 300, stride: int = 30):
        super().__init__()
        self.net, self.window, self.stride = net, window, stride
        self.register_buffer("eye", torch.eye(window, dtype=torch.float32).reshape(window, 1, window))

    def forward(self, ppg: torch.Tensor):
        x = ppg[:, 0:1, :]
        wins = torch.nn.functional.conv1d(x, self.eye, stride=self.stride)  # [1, window, W]
        wins = wins[0].transpose(0, 1)[:, None, :]  # [W, 1, window]
        beat_w, q_w = self.net(wins)  # [W, window], [W]
        best = torch.argmax(q_w)
        pick = (torch.arange(q_w.shape[0], device=q_w.device) == best).float()
        cols = (beat_w * pick[:, None]).transpose(0, 1)[None]  # [1, window, W]
        placed = torch.nn.functional.conv_transpose1d(cols, self.eye, stride=self.stride)[:, 0, :]
        beat = torch.nn.functional.pad(placed, (0, ppg.shape[-1] - placed.shape[-1]))
        return beat, torch.max(q_w)[None]


def example_signal(bpm: float = 75, seconds: float = 20, noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """A fingertip's red channel under the torch: near saturation, dipping with each beat, drifting, noisy.

    The graph is exported against this rather than against silence. The quality head divides by the spread of
    the signal, so on a flat input the module and its ONNX copy differ over a nothing and the export is refused.
    """
    t = np.arange(int(seconds * FS)) / FS
    f = bpm / 60
    rng = np.random.default_rng(seed)
    pulse = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t + 0.7)
    return 240 - 1.5 * pulse - 2 * t / seconds + noise * rng.standard_normal(len(t))


def app_events(beat: np.ndarray) -> np.ndarray:
    """The app's rule: local maxima above THRESHOLD, of two closer than MIN_GAP the higher kept (scipy's)."""
    peaks, _ = signal.find_peaks(beat, height=THRESHOLD, distance=MIN_GAP)
    return peaks


def app_bpm(beat: np.ndarray) -> float:
    e = app_events(beat)
    return float(60 * FS / np.mean(np.diff(e))) if len(e) >= 2 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steadiest", action="store_true",
                    help="v2: export the graph that reports the steadiest 10 s window of a longer recording")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)

    d = fh.load(a.data).filter(pl.col("site") == 1)
    net = FingerHR().eval()
    rows, raw = [], {}
    with torch.no_grad():
        for rid in d["id"].to_list():
            red = -fh.read_ppg(a.data, rid)  # back to the camera's red mean, as the app records it
            raw[rid] = red
            beat, feats, hr = net.parts(torch.tensor(red, dtype=torch.float32)[None, None, :])
            rows.append({"id": rid, "hr_spectrum": float(hr[0]), "hr_app": app_bpm(beat[0].numpy()),
                         "share": float(feats[0, 0]), "entropy": float(feats[0, 1]), "spread": float(feats[0, 2])})
    d = d.join(pl.DataFrame(rows), on="id")

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    X = d.select("share", "entropy", "spread").to_numpy()
    y = d["quality"].to_numpy()
    fold = fh.folds(d["person"].to_numpy(), a.folds, a.seed)
    qcv = np.zeros(len(d))
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        lr = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
        qcv[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
    d = d.with_columns(pl.Series("quality_cv", qcv), pl.Series("fold", fold),
                       pl.col("hr_app").fill_nan(None))
    d.write_csv(a.out / "recordings.csv")

    def block(sub: pl.DataFrame) -> dict:
        got = sub.filter(pl.col("hr_app").is_not_null())
        err = (got["hr_app"] - got["hr"]).abs().to_numpy()
        return {"n": sub.height, "with_a_rate": got.height, "people": got["person"].n_unique(),
                "mae": fh.mae_ci(err, got["person"].to_numpy()) if got.height else None,
                "within_5_bpm": round(float((err <= 5).mean()), 3) if got.height else None}

    scores = {"records": d.height, "people": d["person"].n_unique(),
              "quality_auroc_cv": round(float(roc_auc_score(y, qcv)), 3),
              "all": block(d), "good_by_experts": block(d.filter(pl.col("quality") == 1)),
              "guess_mean_mae": round(float((d["hr"] - d["hr"].mean()).abs().mean()), 2)}
    for t in (QUALITY_MIN, 0.5):
        acc = d.filter(pl.col("quality_cv") >= t)
        scores[f"accepted_at_{t}"] = {"share": round(acc.height / d.height, 3), **block(acc)}

    mu, sd = X.mean(0), X.std(0) + 1e-9
    lr = LogisticRegression(max_iter=1000).fit((X - mu) / sd, y)
    net.w.copy_(torch.tensor(lr.coef_[0], dtype=torch.float32))
    net.b.copy_(torch.tensor(float(lr.intercept_[0])))
    net.mu.copy_(torch.tensor(mu, dtype=torch.float32))
    net.sd.copy_(torch.tensor(sd, dtype=torch.float32))

    onnx_path = a.out / "finger_hr.onnx"
    exported = Steadiest(net).eval() if a.steadiest else net
    from onnx_export import export as export_onnx
    export_report = export_onnx(exported, torch.tensor(example_signal(), dtype=torch.float32)[None, None, :],
                                onnx_path, input_names=["ppg"], output_names=["beat", "quality"],
                                dynamic={"ppg": {2: "T"}})

    # the reference: the good recording whose quality is highest, as the app would record it (all three channels)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    good = d.filter((pl.col("quality") == 1) & (pl.col("id") >= 110000)).sort("quality_cv", descending=True)
    rid = int(good["id"][0])
    import wfdb
    rec = wfdb.read_record(str(a.data / str(rid) / f"{rid}_PPG"), layout="uniform")
    names = [c.logical.name for c in rec.metadata.channels]
    rgb = np.asarray(rec.signals.values, dtype=float)
    cols = {n: rgb[:, names.index(f"PPG_{n[0].upper()}")] for n in ("red_mean", "green_mean", "blue_mean")}
    t_ns = (np.arange(len(rgb)) * 1e9 / FS).astype(np.int64)
    pl.DataFrame({"t_ns": t_ns, **cols}).write_csv(a.out / "reference.csv")
    ppg = cols["red_mean"].astype(np.float32)[None, None, :]
    beat_o, q_o = sess.run(None, {"ppg": ppg})
    with torch.no_grad():
        beat_t, q_t = exported(torch.tensor(ppg))
    gap = float(np.abs(beat_o - beat_t.numpy()).max())
    if gap > 1e-3 or abs(float(q_o[0]) - float(q_t[0])) > 1e-4:
        raise SystemExit(f"ONNX and torch disagree on the reference: beat {gap}, quality {q_o} vs {q_t}")
    ev = app_events(beat_o[0])
    (a.out / "reference.json").write_text(json.dumps({
        "record": rid, "ecg_bpm": int(good["hr"][0]), "beats": int(len(ev)),
        "bpm": round(float(60 * FS / np.mean(np.diff(ev))), 1), "quality": round(float(q_o[0]), 3),
        "beat_samples": ev.tolist()}, indent=1) + "\n")

    # a check on longer input: the reference tiled to 30 s must still run and give the same rate
    long = np.tile(ppg, (1, 1, 3))
    b3, _ = sess.run(None, {"ppg": long})
    scores["reference_30s_bpm"] = round(app_bpm(b3[0]), 1)
    scores["graph"] = "steadiest 10 s window (v2)" if a.steadiest else "whole recording (v1)"
    scores["onnx_torch_max_gap"] = gap

    (a.out / "anymodel.json").write_text(json.dumps({
        "file": "finger_hr.onnx", "task": "heart-rate-finger", "licence": "CC-BY-4.0",
        "input": {"kind": "camera", "camera": "rear", "torch": True, "tensor": "ppg", "channels": ["red_mean"],
                  "rate_hz": int(FS), "min_seconds": 10, "max_seconds": 60},
        "output": {"kind": "events", "tensor": "beat", "threshold": THRESHOLD, "min_gap_samples": MIN_GAP,
                   "event": "beat"},
        "quality": {"tensor": "quality", "min": QUALITY_MIN, "show_from": QUALITY_SHOW_FROM}}, indent=2) + "\n")
    scores["export"] = export_report
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
