# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "polars>=1.20", "scikit-learn>=1.6", "lightgbm>=4.5", "torch>=2.9.1", "einops>=0.8",
#                 "kron-fm @ git+https://github.com/antonkulaga/kron-fm@ddac099c497f0c12f489d96a74bc6d36a2a5beee"]
# ///
"""The wrist activity model on Capture-24: KronLSTM, a small CNN and features with LightGBM, on people held out.

    uv run --script scripts/train_wrist_activity.py --windows CAPTURE24_WINDOWS_DIR --out OUT_DIR --model kronlstm

Input: `build_capture24_windows.py`'s 10 s windows of wrist x, y, z at 25 Hz (250 x 3, in g) with one label each.
People, not windows, are split: a fixed fifth of them (`--seed`) is held out and scored, the rest train, so a score
is on people the model never saw. Training takes at most `--cap` windows per person and label (sleep alone would
otherwise be most of the data); scoring takes every window of the held-out people.

Models:
- `lgbm`: 40 features per window (per axis and of the magnitude: mean, sd, 10th/90th percentile, range; the
  magnitude's mean minus 1 g floored at 0, and its spectrum's power in 0.3-1, 1-3, 3-6 and 6-12 Hz), LightGBM with
  classes weighted equally;
- `cnn`: four 1-D convolutions (32 to 128 channels, stride 2) and global average pooling;
- `kronlstm`: a linear embedding of each 25 Hz sample, `--layers` of kron-fm's `KronLSTMBlock` (NX-AI's KronLSTM
  layer, vendored by kron-fm at commit ddac099) read in time order, and the mean of the last layer; its CUDA kernels
  need a GPU.
Both neural models: AdamW, cross-entropy with classes weighted equally, `--epochs`, float32.

Scored on the held-out people: one-versus-rest AUROC per label (the eating one is the point), balanced accuracy,
and the confusion matrix. Written to OUT_DIR (new): `scores.json`, `predictions.npz` (held-out probabilities),
`model.pt` or `model.txt`, `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl


def load(windows: Path):
    labels = json.loads((windows / "labels.json").read_text())
    xs, ys, ps = [], [], []
    for f in sorted((windows / "windows").glob("P*.npz")):
        d = np.load(f)
        if len(d["label"]) == 0:
            continue
        xs.append(d["x"])
        ys.append(d["label"].astype(np.int64))
        ps.append(np.full(len(d["label"]), f.stem))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), labels


def split_people(people: np.ndarray, seed: int, test_frac: float) -> set:
    ids = np.array(sorted(set(people)))
    rng = np.random.default_rng(seed)
    return set(rng.permutation(ids)[: int(round(len(ids) * test_frac))])


def cap_per_person(y: np.ndarray, p: np.ndarray, cap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = []
    for person in np.unique(p):
        for label in np.unique(y[p == person]):
            idx = np.flatnonzero((p == person) & (y == label))
            keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return np.sort(np.concatenate(keep))


def features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mag = np.linalg.norm(x, axis=2, keepdims=True)
    s = np.concatenate([x, mag], axis=2)  # [n, 250, 4]
    p10, p90 = np.percentile(s, 10, axis=1), np.percentile(s, 90, axis=1)
    f = [s.mean(1), s.std(1), p10, p90, s.max(1) - s.min(1)]
    enmo = np.maximum(mag[..., 0] - 1, 0).mean(1, keepdims=True)
    spec = np.abs(np.fft.rfft(mag[..., 0] - mag[..., 0].mean(1, keepdims=True), axis=1)) ** 2
    freq = np.fft.rfftfreq(250, 1 / 25)
    bands = [spec[:, (freq >= a) & (freq < b)].sum(1, keepdims=True) for a, b in ((0.3, 1), (1, 3), (3, 6), (6, 12))]
    return np.concatenate(f + [enmo] + [np.log1p(b) for b in bands], axis=1)


def net(kind: str, n_classes: int, d_model: int, layers: int):
    import torch
    from torch import nn
    if kind == "cnn":
        def conv(a, b):
            return nn.Sequential(nn.Conv1d(a, b, 5, stride=2, padding=2), nn.BatchNorm1d(b), nn.ReLU())

        class CNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(conv(3, 32), conv(32, 64), conv(64, 128), conv(128, 128))
                self.head = nn.Linear(128, n_classes)

            def forward(self, x):  # x [n, 250, 3]
                return self.head(self.body(x.transpose(1, 2)).mean(2))
        return CNN()
    from kron_core.blocks import KronLSTMBlock

    class Kron(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(3, d_model)
            self.blocks = nn.ModuleList([KronLSTMBlock(d_model, d_model // 32, 2 * d_model, 0.1, i) for i in range(layers)])
            self.norm = nn.RMSNorm(d_model)
            self.head = nn.Linear(d_model, n_classes)

        def forward(self, x):
            h = self.embed(x)
            for b in self.blocks:
                h = b(h, None)
            return self.head(self.norm(h).mean(1))
    return Kron()


def train_net(kind, xtr, ytr, xte, n_classes, args):
    import torch
    torch.manual_seed(args.seed)
    model = net(kind, n_classes, args.d_model, args.layers).cuda()
    weight = torch.tensor(len(ytr) / (n_classes * np.maximum(np.bincount(ytr, minlength=n_classes), 1)), dtype=torch.float32).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(ytr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(ytr))
        total = 0.0
        for s in range(0, len(order), args.batch):
            i = order[s:s + args.batch]
            xb = torch.from_numpy(xtr[i].astype(np.float32)).cuda()
            yb = torch.from_numpy(ytr[i]).cuda()
            loss = torch.nn.functional.cross_entropy(model(xb), yb, weight=weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss) * len(i)
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / len(ytr):.4f}", flush=True)
    model.eval()
    out = []
    with torch.inference_mode():
        for s in range(0, len(xte), 2048):
            out.append(torch.softmax(model(torch.from_numpy(xte[s:s + 2048].astype(np.float32)).cuda()), 1).cpu().numpy())
    return model, np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=["kronlstm", "cnn", "lgbm"], required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--cap", type=int, default=300, help="training windows at most per person and label")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
    x, y, p, labels = load(args.windows)
    test = split_people(p, args.seed, args.test_frac)
    te = np.isin(p, list(test))
    tr = np.flatnonzero(~te)
    tr = tr[cap_per_person(y[tr], p[tr], args.cap, args.seed)]
    te = np.flatnonzero(te)
    print(f"train {len(tr)} windows of {len(set(p[tr]))} people; test {len(te)} windows of {len(test)} people", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    k = len(labels)
    if args.model == "lgbm":
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, class_weight="balanced",
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=args.seed, verbose=-1)
        clf.fit(features(x[tr]), y[tr])
        prob = np.zeros((len(te), k))
        prob[:, clf.classes_] = clf.predict_proba(features(x[te]))
        clf.booster_.save_model(str(args.out / "model.txt"))
    else:
        import torch
        model, prob = train_net(args.model, x[tr], y[tr], x[te], k, args)
        torch.save(model.state_dict(), args.out / "model.pt")
    yt = y[te]
    auroc = {}
    for c, name in enumerate(labels):
        pos = yt == c
        auroc[name] = {"auroc": float(roc_auc_score(pos, prob[:, c])) if 0 < pos.sum() < len(pos) else None,
                       "test_windows": int(pos.sum()), "test_people_with_it": int(len(set(p[te][pos])))}
    scores = {"model": args.model, "labels": labels, "per_label": auroc,
              "balanced_accuracy": float(balanced_accuracy_score(yt, prob.argmax(1))),
              "confusion": confusion_matrix(yt, prob.argmax(1), labels=list(range(k))).tolist(),
              "test_people": sorted(test), "train_windows": int(len(tr)), "test_windows": int(len(te))}
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    np.savez_compressed(args.out / "predictions.npz", prob=prob.astype(np.float32), label=yt, person=p[te])
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({**{a: (str(v) if isinstance(v, Path) else v) for a, v in vars(args).items()},
                                                        "code": f"scripts/train_wrist_activity.py at {commit}"}, indent=1) + "\n")
    print(json.dumps({n: (None if v["auroc"] is None else round(v["auroc"], 3)) for n, v in auroc.items()}),
          "balanced accuracy", round(scores["balanced_accuracy"], 3))


if __name__ == "__main__":
    main()
