# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy>=1.11", "scikit-learn>=1.4", "torch==2.2.2", "onnx>=1.16", "onnxruntime>=1.18"]
# ///
"""The selfie heart-rate quality gate as one small ONNX file: 30 s of pulse in, heart rate and a quality score out.

    uv run --script scripts/rppg_gate_onnx.py --quality QUALITY_DIR --run RUN_DIR --out OUT_DIR

QUALITY_DIR is an `rppg_quality.py` output (its `quality.json` holds the gate fitted on everyone); RUN_DIR the
`score_rppg_mcd.py --save-pulse` run it was fitted on. The graph recomputes `rppg_quality.features` inside: Welch's
spectrum (Hann, 256-sample segments, half overlap, each segment's mean removed, 3,333-point transform, as
`scipy.signal.welch` with `nfft=int(1e5 / 30)`), restricted to 42-180 bpm (or weighted as the `readout` kept in
`quality.json` says, see `rppg_ensemble.weighted`) and done as a matrix product, so any ONNX
runtime runs it. The face-lost share is not known to the graph and is taken as 0 (it was 0.02 % of frames in
training).

- **In:** `pulse`, float32 `[1, 900]`: ME-rPPG's pulse on a 30 Hz grid, 30 seconds.
- **Out:** `heart_rate`, float32 `[1]`, bpm; `quality`, float32 `[1]`, the gate's probability that the heart rate is
  within 5 bpm of the truth.

Checked on every window of RUN_DIR: the graph's heart rate and quality against `rppg_quality.features` and the fitted
gate in numpy, both written to `OUT_DIR/check.json`; the run refuses when a heart rate differs by more than 0.01 bpm
or a quality by more than 1e-4. A window where a half's two highest bins differ by less than 1e-5 of their power may
break the tie either way in float32; it is listed in `half_peak_ties` and checked against the numpy gate's quality for
that other way, never skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rppg_ensemble import HIGH_BPM  # noqa: E402
from rppg_quality import features, scored  # noqa: E402

FS, N, SEG, HOP, NFFT = 30.0, 900, 256, 128, int(1e5 / 30)


def band_bins(readout: dict | None = None) -> np.ndarray:
    """The transform bins the heart rate may be: 42-180 bpm as rppg_quality.spectrum keeps them, or the readout's."""
    bpm = np.fft.rfftfreq(NFFT, 1 / FS) * 60
    if readout is not None:
        return np.flatnonzero((bpm > readout["low"]) & (bpm < HIGH_BPM))
    return np.flatnonzero((bpm >= 42) & (bpm <= 180))


def build(quality: dict):
    """The gate as a torch module (exported by the caller)."""
    import torch
    from scipy.signal import get_window

    readout = quality.get("readout")
    bins = band_bins(readout)
    count = len(bins)
    bpm = torch.tensor(np.fft.rfftfreq(NFFT, 1 / FS)[bins] * 60, dtype=torch.float32)
    if readout is not None:  # the bins at twice each rate follow, for the harmonic
        tilt = torch.tensor((np.fft.rfftfreq(NFFT, 1 / FS)[bins] * 60) ** readout["tilt"], dtype=torch.float32)
        tilt2 = torch.tensor((np.fft.rfftfreq(NFFT, 1 / FS)[2 * bins] * 60) ** readout["tilt"], dtype=torch.float32)
        bins = np.concatenate([bins, 2 * bins])
    n = np.arange(SEG)[:, None]
    win = get_window("hann", SEG)[:, None]
    cos = torch.tensor(win * np.cos(2 * np.pi * n * bins[None] / NFFT), dtype=torch.float32)
    sin = torch.tensor(win * np.sin(2 * np.pi * n * bins[None] / NFFT), dtype=torch.float32)
    g = quality["fitted_on_everyone"]
    mean, scale = torch.tensor(g["mean"]), torch.tensor(g["scale"])
    coef, icpt = torch.tensor(g["coef"]), float(g["intercept"])

    class Gate(torch.nn.Module):
        def power(self, x):  # x [L] -> mean periodogram over segments, [bins]
            starts = range(0, x.shape[0] - SEG + 1, HOP)
            segs = torch.stack([x[s:s + SEG] for s in starts])
            segs = segs - segs.mean(dim=1, keepdim=True)
            q = ((segs @ cos) ** 2 + (segs @ sin) ** 2).mean(dim=0)
            if readout is None:
                return q
            s, over = q[:count] * tilt, q[count:] * tilt2
            top = torch.cat([torch.zeros(1), ((s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:])).to(s.dtype), torch.zeros(1)])
            return s + readout["harmonic"] * top * torch.minimum(over, s)

        def forward(self, pulse):
            x = pulse[0] - pulse[0].mean()
            q = self.power(x)
            k = torch.argmax(q)
            hr = bpm[k]
            near = ((bpm - hr).abs() <= 6) | ((bpm - 2 * hr).abs() <= 6)
            snr = (q * near).sum() / q.sum()
            far = (bpm - hr).abs() > 12
            second = (q * far).max()
            ratio = torch.clamp(q[k] / torch.clamp(second, min=1e-30), 1e-3, 1e3)
            h1 = bpm[torch.argmax(self.power(x[:N // 2]))]
            h2 = bpm[torch.argmax(self.power(x[N // 2:]))]
            f = torch.stack([snr, torch.log(ratio), (h1 - h2).abs(), torch.zeros(())])
            p = torch.sigmoid(((f - mean) / scale * coef).sum() + icpt)
            return hr.reshape(1), p.reshape(1)

    return Gate().eval()


def numpy_gate(x: np.ndarray, quality: dict) -> tuple[float, float]:
    """The same answer from rppg_quality.features and the fitted coefficients, for the check."""
    f = features(x, FS, quality.get("readout"))
    g = quality["fitted_on_everyone"]
    v = np.array([f["snr"], np.log(np.clip(f["peak_ratio"], 1e-3, 1e3)), f["half_gap"], 0.0])
    z = ((v - g["mean"]) / g["scale"] * g["coef"]).sum() + g["intercept"]
    return f["hr"], float(1 / (1 + np.exp(-z)))


TIE = 1e-5  # two bins whose powers differ by less than this share are a tie float32 may break either way


def could_win(strict: np.ndarray, loose: np.ndarray) -> np.ndarray:
    """The bins float32 may call the highest: those within TIE of the top score, and those that only miss being a peak,
    and so the harmonic, by a tie with a neighbour (`loose` scores them with it), when they would then beat every bin but
    that neighbour, whose harmonic they would have taken."""
    out = strict >= strict.max() * (1 - TIE)
    for j in np.flatnonzero(loose > strict):
        rest = strict.copy()
        rest[max(j - 1, 0):j + 2] = -np.inf
        out[j] |= loose[j] >= rest.max() * (1 - TIE)
    return np.flatnonzero(out)


def tied_qualities(x: np.ndarray, quality: dict) -> list[float]:
    """The gate's quality for every way a near-tie of the two halves' peaks could break, from numpy alone: each half's
    heart rate may be any bin within TIE of that half's highest power, or any that could win when two
    neighbours tie for being a peak (`could_win`). One value when neither half has a tie."""
    from itertools import product
    readout = quality.get("readout")
    f = features(x, FS, readout)
    g = quality["fitted_on_everyone"]
    halves = []
    for s in (slice(0, N // 2), slice(N // 2, None)):
        bpm, q = scored(x[s], FS, readout)
        halves.append(bpm[could_win(q, q if readout is None else scored(x[s], FS, readout, slack=TIE)[1])])
    out = []
    for h1, h2 in product(*halves):
        v = np.array([f["snr"], np.log(np.clip(f["peak_ratio"], 1e-3, 1e3)), abs(h1 - h2), 0.0])
        out.append(float(1 / (1 + np.exp(-(((v - g["mean"]) / g["scale"] * g["coef"]).sum() + g["intercept"])))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quality", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: write a new version")
    import onnxruntime as ort
    import torch
    quality = json.loads((a.quality / "quality.json").read_text())
    a.out.mkdir(parents=True)
    path = a.out / "rppg_gate.onnx"
    torch.onnx.export(build(quality), torch.zeros(1, N), str(path), input_names=["pulse"],
                      output_names=["heart_rate", "quality"], opset_version=17)
    sess = ort.InferenceSession(str(path))
    worst_hr = worst_q = 0.0
    count, ties = 0, []
    for npz in sorted((a.run / "pulse").glob("*.npz")):
        with np.load(npz) as z:
            for i, x in enumerate(z["model"]):
                hr, q = sess.run(None, {"pulse": x[None].astype(np.float32)})
                hr_np, q_np = numpy_gate(x.astype(np.float64), quality)
                diff = abs(float(q[0]) - q_np)
                if diff > 1e-4:  # a near-tie in a half's peak, broken the other way in float32, is not a mismatch
                    alt = tied_qualities(x.astype(np.float64), quality)
                    if len(alt) > 1 and min(abs(float(q[0]) - v) for v in alt) <= 1e-4:
                        ties.append(f"{npz.stem}[{i}]")
                        diff = min(abs(float(q[0]) - v) for v in alt)
                worst_hr, worst_q = max(worst_hr, abs(float(hr[0]) - hr_np)), max(worst_q, diff)
                count += 1
    check = {"windows": count, "max_heart_rate_diff_bpm": worst_hr, "max_quality_diff": worst_q,
             "half_peak_ties": ties,
             "bytes": path.stat().st_size}
    (a.out / "check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check, indent=1))
    if worst_hr > 0.01 or worst_q > 1e-4:
        raise SystemExit("the graph does not match rppg_quality.features")


if __name__ == "__main__":
    main()
