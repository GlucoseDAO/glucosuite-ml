# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "torch>=2.5", "onnx>=1.17", "onnxruntime>=1.20", "onnxscript",
#                 "scikit-learn>=1.5"]
# ///
"""A small watch activity model on raw sensor windows, scored on people it never saw, exported to ONNX (RM12).

    uv run --script scripts/rm12_activity_model.py --wisdm WISDM_DIR --out OUT_DIR [--folds 5] [--epochs 25]

Input, as an Android watch gives it: 10 s at 20 Hz of the accelerometer (m/s^2, gravity included) and the gyroscope
(rad/s), the six numbers `ax, ay, az, gx, gy, gz` per sample, so one window is 200 x 6. WISDM's smartwatch (an LG G Watch
on Android Wear, the same sensor frame and units as Wear OS today) gives exactly that for 51 people and 18 activities.

Classes: eating (soup, chips, pasta, sandwich), drinking, sitting, standing, walking, other (the 11 remaining
activities). Model: three 1-D convolutions (32, 64, 64 channels, kernel 5, the last two with stride 2), each with
batch norm and ReLU, global average pooling and one linear layer; about 40 thousand weights. The scaling of the input
(acceleration divided by 9.81, gyroscope as given) is inside the model, so an app feeds raw sensor values. Training,
fixed before scoring: AdamW, learning rate 2e-3, weight decay 1e-4, batch 128, EPOCHS epochs, class-balanced loss,
random flips of the sign of each window's x and y axes (a watch on either wrist), seed 0.

Scored by person-grouped folds (GroupKFold): out of fold, per-class AUROC (one against the rest) and eating's AUROC
with a 95 % bootstrap over people, balanced accuracy, and the confusion table. Then one model is trained on all 51
people and exported: `activity.onnx` (input `window`, float32 [N, 200, 6]; output `probs`, float32 [N, 6] in the
order of `classes.json`), checked against the PyTorch model on real windows.
Written to OUT_DIR: `scores.csv`, `confusion.csv`, `activity.onnx`, `classes.json`, `run.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from rm11_af_score import auroc  # noqa: E402
from rm12_eating import RATE, WINDOW, read  # noqa: E402

CLASSES = ["eating", "drinking", "sitting", "standing", "walking", "other"]
CODE_TO_CLASS = {"H": "eating", "I": "eating", "J": "eating", "L": "eating", "K": "drinking", "D": "sitting",
                 "E": "standing", "A": "walking"}
EPOCHS = 25


def raw_windows(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows (n, 200, 6), class index per window, person per window; accel and gyro paired by window order."""
    per_sensor = {}
    for sensor in ("accel", "gyro"):
        files = sorted((root / "raw" / "watch" / sensor).glob("data_*_watch.txt"))
        if not files:
            sys.exit(f"no watch {sensor} files under {root}; refusing")
        out = {}
        for f in files:
            frame = read(f)
            for (subject, activity), part in frame.sort("t").group_by("subject", "activity", maintain_order=True):
                xyz = part.select("x", "y", "z").to_numpy()
                out[(subject, activity)] = [xyz[k * WINDOW:(k + 1) * WINDOW] for k in range(len(xyz) // WINDOW)]
        per_sensor[sensor] = out
    xs, ys, ps = [], [], []
    for key in sorted(set(per_sensor["accel"]) & set(per_sensor["gyro"])):
        subject, activity = key
        for a, g in zip(per_sensor["accel"][key], per_sensor["gyro"][key]):
            xs.append(np.concatenate([a, g], axis=1))
            ys.append(CLASSES.index(CODE_TO_CLASS.get(activity, "other")))
            ps.append(subject)
    return np.stack(xs).astype(np.float32), np.array(ys), np.array(ps)


def build_model(channels: int = 6):
    """channels 6: accelerometer and gyroscope; 3: the accelerometer alone (for watches and datasets without a gyro)."""
    import torch
    from torch import nn

    class Activity(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.tensor([9.81, 9.81, 9.81, 1.0, 1.0, 1.0][:channels]))
            block = lambda a, b, s: nn.Sequential(nn.Conv1d(a, b, 5, stride=s, padding=2), nn.BatchNorm1d(b), nn.ReLU())  # noqa: E731
            self.net = nn.Sequential(block(channels, 32, 1), block(32, 64, 2), block(64, 64, 2))
            self.head = nn.Linear(64, len(CLASSES))

        def forward(self, window):  # window: [N, 200, 6], raw units
            z = (window / self.scale).transpose(1, 2)
            return torch.softmax(self.head(self.net(z).mean(-1)), dim=-1)

    return Activity()


def train(x: np.ndarray, y: np.ndarray, seed: int = 0, epochs: int = EPOCHS):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(x.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    weight = torch.tensor(len(y) / (len(CLASSES) * np.bincount(y, minlength=len(CLASSES)).clip(1)), dtype=torch.float32)
    xt, yt = torch.tensor(x), torch.tensor(y)
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // 128)):
            xb = xt[idx].clone()
            flip = torch.tensor(rng.choice([-1.0, 1.0], size=(len(idx), 1, 2)), dtype=torch.float32)
            xb[:, :, 0:2] *= flip  # accel x, y
            if xb.shape[2] == 6:
                xb[:, :, 3:5] *= flip  # gyro x, y
            probs = model(xb)
            loss = torch.nn.functional.nll_loss(torch.log(probs.clamp_min(1e-8)), yt[idx], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict(model, x: np.ndarray) -> np.ndarray:
    import torch
    with torch.inference_mode():
        return np.concatenate([model(torch.tensor(c)).numpy() for c in np.array_split(x, max(1, len(x) // 1024))])


def scores(probs: np.ndarray, y: np.ndarray, people: np.ndarray, draws: int = 1000, seed: int = 7) -> list[dict]:
    rows = []
    names = np.unique(people)
    index = {p: np.flatnonzero(people == p) for p in names}
    rng = np.random.default_rng(seed)
    for k, name in enumerate(CLASSES):
        truth = y == k
        boots = []
        for _ in range(draws):
            idx = np.concatenate([index[p] for p in rng.choice(names, len(names))])
            boots.append(auroc(truth[idx], probs[idx, k]))
        rows.append(dict(cls=name, windows=int(truth.sum()), auroc=auroc(truth, probs[:, k]),
                         auroc_lo=float(np.nanpercentile(boots, 2.5)), auroc_hi=float(np.nanpercentile(boots, 97.5))))
    guess = probs.argmax(1)
    recall = [float(np.mean(guess[y == k] == k)) for k in range(len(CLASSES)) if (y == k).any()]
    rows.append(dict(cls="balanced accuracy", windows=len(y), auroc=float(np.mean(recall))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wisdm", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    import torch
    from sklearn.model_selection import GroupKFold

    torch.set_num_threads(max(1, len(__import__("os").sched_getaffinity(0))))
    x, y, people = raw_windows(args.wisdm)
    probs = np.zeros((len(y), len(CLASSES)), np.float32)
    for train_idx, test_idx in GroupKFold(n_splits=args.folds).split(x, y, people):
        probs[test_idx] = predict(train(x[train_idx], y[train_idx], epochs=args.epochs), x[test_idx])
    args.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(scores(probs, y, people)).write_csv(args.out / "scores.csv")
    guess = probs.argmax(1)
    conf = pl.DataFrame([{"true": CLASSES[t], **{c: int(((y == t) & (guess == k)).sum()) for k, c in enumerate(CLASSES)}}
                         for t in range(len(CLASSES))])
    conf.write_csv(args.out / "confusion.csv")
    final = train(x, y, epochs=args.epochs)
    onnx_path = args.out / "activity.onnx"
    from onnx_export import export as export_onnx
    # Two windows, not one: the torch.export exporter reads a size-one axis as a constant even where a dynamic
    # axis asks it to vary, and the file would then take one window at a time only.
    export_report = export_onnx(final, torch.tensor(x[:2]), onnx_path, input_names=["window"],
                                output_names=["probs"], dynamic={"window": {0: "n"}})
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    sample = x[np.random.default_rng(0).choice(len(x), 256, replace=False)]
    gap = float(np.abs(sess.run(["probs"], {"window": sample})[0] - predict(final, sample)).max())
    if gap > 1e-4:
        sys.exit(f"ONNX and PyTorch disagree by {gap}; refusing to keep the export")
    (args.out / "classes.json").write_text(json.dumps(CLASSES) + "\n")
    (args.out / "run.json").write_text(json.dumps(dict(windows=len(y), people=int(len(np.unique(people))),
                                                       rate_hz=RATE, window_samples=WINDOW, epochs=args.epochs,
                                                       folds=args.folds, onnx_max_gap=gap, export=export_report,
                                                       weights=int(sum(p.numel() for p in final.parameters()))), indent=2) + "\n")
    with pl.Config(tbl_rows=20, float_precision=3):
        print(pl.read_csv(args.out / "scores.csv"))
        print(conf)


if __name__ == "__main__":
    main()
