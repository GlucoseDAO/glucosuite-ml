# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["open-rppg==0.1.1", "jax[cpu]>=0.4.30,<0.5", "keras>=3.5,<3.12", "setuptools<81", "numpy>=1.26,<2",
#                 "scipy", "h5py", "torch==2.2.2", "onnx>=1.16", "onnxruntime>=1.18", "opencv-python-headless",
#                 "mediapipe==0.10.18"]
# ///
"""ME-flow, the face-video pulse model of open-rppg, as one ONNX file a phone can run frame by frame.

    uv run --script scripts/me_flow_onnx.py --video VIDEO --boxes BOXES.npz --out OUT_DIR [--weights rlap] [--frames 900]

open-rppg 0.1.1 (Kegang Wang, MIT) ships ME-flow as a keras model that runs on jax. It is a close relative of the
ME-rPPG in our app package: the same layers, but each block looks back over 12 frames where ME-rPPG's looks over 4. This
script writes the model's own frame-by-frame step (`InfinitePulse.step`) in torch, loads the package's weights and start
state into it, and exports it with the same contract as ME-rPPG's file, so the app's `face_video` input fits both:

- **In:** `crop` [1, 1, 36, 36, 3], RGB in 0..1; `state_0`..`state_35`, the memory; `time_step` [1], seconds since the
  last frame.
- **Out:** `pulse` [1, 1]; `next_0`..`next_35`, fed back to `state_0`.. in order.

The package itself puts frames on a 30 Hz clock and always steps by 1/30 s; here each frame gives its own time step, as
ME-rPPG's file takes it. The two agree at 1/30 s, which is what is checked.

**Check.** The crops of the first `--frames` frames of a real face video (`--boxes` is a `score_rppg_zoo_mcd.py boxes`
file) go through the package's model, in float32, and through the ONNX file, both from the start state at 1/30 s. The
run refuses when the two pulses differ anywhere by more than 1e-3 of the pulse's standard deviation. The package runs in
half precision by default; how far that alone moves the pulse is reported beside it.

Writes OUT_DIR (new): `model.onnx`, `state.json`, `check.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

BLOCKS, CONVS, CROP = 4, 2, 36
TOLERANCE = 1e-3


def build(w: dict[str, np.ndarray]):
    """ME-flow's step as a torch module, from the weights of the package's .h5 file by their path."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    def par(name: str, turn: tuple | None = None):
        a = w[name].astype(np.float32)
        return nn.Parameter(torch.from_numpy(np.ascontiguousarray(a if turn is None else a.transpose(turn))), requires_grad=False)

    class Conv(nn.Module):
        """A (1, k, k) convolution on [b, h, w, c], keras 'same' padding: the odd pixel goes right and below."""
        def __init__(self, name: str, stride: int = 1):
            super().__init__()
            self.w, self.b, self.stride = par(f"{name}/vars/0", (4, 3, 0, 1, 2)), par(f"{name}/vars/1"), stride
            self.k = self.w.shape[-1]

        def forward(self, x):
            h, width = int(x.shape[1]), int(x.shape[2])  # plain numbers: traced ones round a negative division the other way
            pad = []
            for n in (width, h):
                p = max((-(-n // self.stride) - 1) * self.stride + self.k - n, 0)
                pad += [p // 2, p - p // 2]
            x = F.pad(x.permute(0, 3, 1, 2), pad)
            return F.conv2d(x, self.w[:, :, 0], self.b, self.stride).permute(0, 2, 3, 1)

    class Mamba(nn.Module):
        def __init__(self, name: str, head: int):
            super().__init__()
            self.inp, self.out, self.norm = par(f"{name}/in_proj/vars/0"), par(f"{name}/out_proj/vars/0"), par(f"{name}/norm/vars/0")
            self.conv, self.conv_b = par(f"{name}/conv1d/vars/0", (1, 0, 2)), par(f"{name}/conv1d/vars/1")
            self.dt_bias, self.a_log, self.d = (par(f"{name}/vars/{k}") for k in range(3))
            self.inner, self.head = self.out.shape[0], head
            self.states = (self.conv.shape[-1] - self.inner) // 2

        def forward(self, x, ssd, past):  # x [b, c]; ssd [b, 1, heads, p, n]; past [b, k, inner + 2n]
            z, xbc, dt = torch.split(x @ self.inp, [self.inner, self.inner + 2 * self.states, self.d.shape[0]], dim=-1)
            past = torch.cat([past[:, 1:], xbc[:, None]], dim=1)
            xbc = F.silu((past * self.conv).sum(1) + self.conv_b)
            x, b, c = torch.split(xbc, [self.inner, self.states, self.states], dim=-1)
            dt = F.softplus(dt + self.dt_bias)
            keep = torch.exp(-dt * torch.exp(self.a_log))
            x = x.reshape(1, self.d.shape[0], self.head)
            new = ssd[:, 0] * keep[..., None, None] + dt[..., None, None] * b[:, None, None] * x[..., None]
            y = (new @ c[:, None, :, None])[..., 0] + self.d * x
            y = y.reshape(1, self.inner) * F.silu(z)
            y = y * torch.rsqrt((y ** 2).mean(-1, keepdim=True) + 1e-5) * self.norm
            return y @ self.out, new[:, None], past

    class SSConv(nn.Module):
        def __init__(self, name: str):
            super().__init__()
            self.conv1, self.conv2 = Conv(f"{name}/conv1/layers/conv3d"), Conv(f"{name}/conv2")
            self.dense, self.dense_b = par(f"{name}/conv1/layers/dense/vars/0"), par(f"{name}/conv1/layers/dense/vars/1")
            self.proj, self.mamba = par(f"{name}/proj/vars/0"), Mamba(f"{name}/mamba", 32)

        def forward(self, x, mean, var, ssd, past, dt):  # mean, var [b, 1, h, w, c]
            keep = torch.exp(-np.log(2) / (160 / 30 / 2) * dt).reshape(1, 1, 1, 1)
            m, v = mean[:, 0], var[:, 0]
            new_m = (1 - keep) * x + keep * m
            new_v = (1 - keep) * (x - m) ** 2 + keep * v
            x = torch.tanh((x - new_m) / torch.sqrt(new_v + 2e-6) / 3) * 3
            seen = F.relu(self.conv1(x) @ self.dense + self.dense_b).mean((1, 2))
            y, ssd, past = self.mamba(seen, ssd, past)
            return F.relu(self.conv2(x + (y @ self.proj)[:, None, None])), new_m[:, None], new_v[:, None], ssd, past

    class Block(nn.Module):
        def __init__(self, name: str):
            super().__init__()
            self.inp, self.down = par(f"{name}/in_proj/vars/0"), Conv(f"{name}/ds", 2)
            self.convs = nn.ModuleList(SSConv(f"{name}/ssc/layers/ss_conv{'' if k == 0 else f'_{k}'}") for k in range(CONVS))

        def forward(self, x, state, dt):
            x = first = x @ self.inp
            new = []
            for k, conv in enumerate(self.convs):
                x, *s = conv(x, *state[4 * k:4 * k + 4], dt)
                new += s
            return self.down(x + first), new

    class MeFlow(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(Block(f"layers/sequential/layers/ssc_block{'' if k == 0 else f'_{k}'}") for k in range(BLOCKS))
            self.out = par("layers/sequential_1/layers/dense/vars/0")
            self.heads = nn.ModuleList(Mamba(f"head/layers/mamba2{'' if k == 0 else f'_{k}'}", 32) for k in range(2))
            self.last, self.last_b = par("head/layers/dense/vars/0"), par("head/layers/dense/vars/1")

        def forward(self, crop, *rest):
            state, dt = rest[:-1], rest[-1]
            x, new = crop[:, 0], []
            for k, block in enumerate(self.blocks):
                x, s = block(x, state[8 * k:8 * k + 8], dt)
                new += s
            x = x.mean((1, 2)) @ self.out
            for k, head in enumerate(self.heads):
                x, *s = head(x, *state[8 * BLOCKS + 2 * k:8 * BLOCKS + 2 * k + 2])
                new += s
            return (x @ self.last + self.last_b, *new)

    return MeFlow().eval()


def read_weights(path: Path) -> dict[str, np.ndarray]:
    import h5py
    out: dict[str, np.ndarray] = {}
    with h5py.File(path) as f:
        f.visititems(lambda n, o: out.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
    return out


def flat_state(state: list) -> list[np.ndarray]:
    """The package's nested state in this file's order: per convolution mean, variance, ssd, past; then the heads'."""
    out = []
    for block in state[:BLOCKS]:
        for s in block:
            out += [s["tn"]["xmean"], s["tn"]["x2mean"], *s["mamba"]]
    for head in state[BLOCKS:]:
        out += list(head)
    return [np.asarray(x, np.float32) for x in out]


def export(module, state: list[np.ndarray], path: Path) -> None:
    import torch
    n = len(state)
    args = (torch.zeros(1, 1, CROP, CROP, 3), *map(torch.from_numpy, state), torch.tensor([1 / 30]))
    torch.onnx.export(module, args, str(path), opset_version=17,
                      input_names=["crop", *(f"state_{k}" for k in range(n)), "time_step"],
                      output_names=["pulse", *(f"next_{k}" for k in range(n))])


def onnx_pulse(path: Path, state: list[np.ndarray], crops: np.ndarray, step: float = 1 / 30) -> np.ndarray:
    import onnxruntime as ort
    s = ort.InferenceSession(str(path))
    out = []
    for c in crops:
        got = s.run(None, {"crop": c[None, None], **{f"state_{k}": x for k, x in enumerate(state)},
                           "time_step": np.array([step], np.float32)})
        out.append(float(got[0].ravel()[0]))
        state = got[1:]
    return np.array(out)


def package_pulse(weights: Path, crops: np.ndarray, precision: str) -> tuple[np.ndarray, list]:
    """The package's own model stepped over the crops, in `float32` or its default `mixed_float16`; and its start state."""
    from rppg import models
    import jax
    import keras
    keras.mixed_precision.set_global_policy(precision)
    model, start = models.load_ME(str(weights))
    step = jax.jit(lambda x, s: model.step(x, s))
    state, out = start, []
    for c in crops:
        y, state = step(c[None, None], state)
        out.append(float(np.asarray(y).ravel()[0]))
    return np.array(out), start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--weights", choices=["rlap", "pure"], default="rlap")
    ap.add_argument("--frames", type=int, default=900)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: write a new version")
    import importlib.util
    import cv2
    from score_rppg_zoo_mcd import crops_from_boxes
    folder = Path(importlib.util.find_spec("rppg").origin).parent / "weights"
    weights = folder / f"ME.{a.weights}.weights.h5"
    box = np.load(a.boxes)["box"][:a.frames]
    crops = np.array([cv2.resize(c.astype("float32") / 255, (CROP, CROP), interpolation=cv2.INTER_AREA)
                      for _, c in crops_from_boxes(a.video, box)], np.float32)
    if len(crops) < 300:
        raise SystemExit(f"only {len(crops)} frames with a face in {a.video.name}: take another video")
    want, start = package_pulse(weights, crops, "float32")
    half, _ = package_pulse(weights, crops, "mixed_float16")
    state = flat_state(start)
    a.out.mkdir(parents=True, exist_ok=True)
    export(build(read_weights(weights)), state, a.out / "model.onnx")
    (a.out / "state.json").write_text(json.dumps({f"state_{k}": x.tolist() for k, x in enumerate(state)}))
    got = onnx_pulse(a.out / "model.onnx", state, crops)
    sd = float(want.std())
    check = {"model": f"ME-flow.{a.weights}, open-rppg 0.1.1", "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
             "frames": len(crops), "pulse_sd": sd, "max_difference_in_sd": float(np.abs(got - want).max() / sd),
             "half_precision_max_difference_in_sd": float(np.abs(half - want).max() / sd),
             "half_precision_correlation": float(np.corrcoef(half, want)[0, 1]),
             "bytes": (a.out / "model.onnx").stat().st_size, "state_bytes": (a.out / "state.json").stat().st_size}
    (a.out / "check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check, indent=1))
    if not check["max_difference_in_sd"] <= TOLERANCE:
        raise SystemExit("the ONNX file does not give the package's pulse")


if __name__ == "__main__":
    main()
