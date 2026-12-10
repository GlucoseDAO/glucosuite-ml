# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch>=2.4,<2.9", "torchaudio>=2.4,<2.9", "speechbrain==1.0.3", "numpy>=1.26", "wfdb>=4.1", "scikit-learn>=1.5"]
# ///
"""Voice strain from a phone recording: ECAPA-TDNN-VHE scored on VOICED, a dataset it never trained on.

    uv run --script scripts/score_voice_strain_voiced.py --model VHE_DIR --voiced VOICED_DIR --out OUT_DIR

ECAPA-TDNN-VHE v2 (Ahmad and Xiangyu 2026, Apache-2.0, https://huggingface.co/Inferencelab/ECAPA-TDNN-VHE at
0913a4d; trained on the Saarbruecken Voice Database) turns 5 s of voice at 16 kHz into 192 numbers. Its repository
gives, per task, the centre of healthy voices and of two disorders (`task_conditioned_centroids_v2.npz`); VOICED's
recordings are a sustained /a/ at normal pitch, the task `a_n`. The encoder is built and fed as its authors'
`auralis-vfs` 1.1.0 does (SpeechBrain ECAPA_TDNN, 80 mel bands, n_fft 400, hop 256, decibels; 5 s, cut or
zero-padded); weights are read with `weights_only=True`. Nothing is fitted on VOICED. Two scores, higher meaning
less healthy:
- `distance`: 1 minus the cosine of the embedding with the healthy centre;
- `contrast`: its cosine with the hyperfunctional centre minus its cosine with the healthy centre.

VOICED (Cesari et al. 2018, PhysioNet, ODC-By 1.0): 208 voices recorded with a smartphone at 8 kHz, 58 healthy and
150 with a clinically verified disorder; each is resampled to 16 kHz (which adds no content above 4 kHz). Reported:
AUROC of each score for disordered against healthy with a 95 % interval over people (2,000 draws), and per
diagnosis. Written to OUT_DIR (new): `scores.json`, `per_voice.csv`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SR, SECONDS, N_MELS = 16000, 5, 80


def info(path: Path) -> dict:
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def encoder(model_dir: Path):
    import torch
    import torchaudio
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    net = ECAPA_TDNN(input_size=N_MELS, lin_neurons=192, channels=[512, 512, 512], dilations=[1, 2, 3], kernel_sizes=[5, 3, 3])
    ck = torch.load(model_dir / "ECAPA_TDNN_VHE.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(ck["ecapa_state_dict"])
    net.eval()
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_mels=N_MELS, n_fft=400, hop_length=256)
    db = torchaudio.transforms.AmplitudeToDB()

    def encode(wave: np.ndarray, sr: int) -> np.ndarray:
        x = torch.from_numpy(wave.astype(np.float32))
        if sr != SR:
            x = torchaudio.transforms.Resample(sr, SR)(x)
        n = SR * SECONDS
        x = x[:n] if len(x) >= n else torch.nn.functional.pad(x, (0, n - len(x)))
        with torch.no_grad():
            return net(db(mel(x[None])).transpose(1, 2)).squeeze().numpy()
    return encode


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def auroc_ci(y: np.ndarray, s: np.ndarray, seed: int = 7) -> dict:
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boot.append(roc_auc_score(y[i], s[i]))
    return {"auroc": float(roc_auc_score(y, s)), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
            "n_disordered": int(y.sum()), "n_healthy": int(len(y) - y.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--voiced", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    import wfdb
    centres = np.load(args.model / "task_conditioned_centroids_v2.npz")
    healthy, hyper = centres["Healthy_a_n"], centres["Hyperfunctional_a_n"]
    encode = encoder(args.model)
    records = sorted(p.stem for p in args.voiced.glob("voice*.hea"))
    if not records:
        raise SystemExit(f"no voiceNNN.hea under {args.voiced}")
    rows = []
    for r in records:
        rec = wfdb.rdrecord(str(args.voiced / r))
        d = info(args.voiced / f"{r}-info.txt")
        e = encode(rec.p_signal[:, 0], int(rec.fs))
        diagnosis = d.get("Diagnosis", "").lower()
        if not diagnosis:
            raise SystemExit(f"{r}: no diagnosis in {r}-info.txt; a voice of unknown label is never counted either way")
        rows.append({"record": r, "diagnosis": diagnosis, "disordered": int(diagnosis != "healthy"),
                     "seconds": round(len(rec.p_signal) / rec.fs, 2), "distance": 1 - cos(e, healthy),
                     "contrast": cos(e, hyper) - cos(e, healthy)})
    y = np.array([r["disordered"] for r in rows])
    scores = {"model": "ECAPA-TDNN-VHE v2 at 0913a4d", "dataset": "VOICED 1.0.0 (smartphone, 8 kHz)", "task_centre": "a_n"}
    for s in ("distance", "contrast"):
        v = np.array([r[s] for r in rows])
        scores[s] = auroc_ci(y, v)
        scores[s]["by_diagnosis"] = {}
        for dx in sorted({r["diagnosis"] for r in rows} - {"healthy"}):
            m = np.array([r["diagnosis"] in (dx, "healthy") for r in rows])
            if (y[m] == 1).sum() >= 5:
                scores[s]["by_diagnosis"][dx] = auroc_ci(y[m], v[m])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "per_voice.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps({s: {k: scores[s][k] for k in ("auroc", "lo", "hi")} for s in ("distance", "contrast")}))


if __name__ == "__main__":
    main()
