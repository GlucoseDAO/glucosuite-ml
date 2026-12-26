# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy", "torch>=2.6", "onnx", "onnxruntime", "onnxscript"]
# ///
# torch 2.6 or newer, not the 2.5.1 this script first pinned: the torch.export ONNX exporter in 2.5.1
# cannot translate batch normalisation and stops with "'tuple' object has no attribute 'dtype'"
# (job 7036427). Nothing else here needed the old pin.
"""Which gym exercise, and how many repetitions, from one Wear OS watch, scored on people it never saw (MM-Fit).

    uv run --script scripts/mmfit_watch_exercise.py --mmfit MMFIT_DIR --out OUT_DIR [--wrist l] [--epochs 30]

MM-Fit (Strömbäck, Huang and Radu, IMWUT 2020, https://mmfit.github.io/; code MIT, data names no licence): 21 home
workouts by 10 people, each wearing a Mobvoi TicWatch Pro (Wear OS) on each wrist, accelerometer and gyroscope at
100 Hz. Ten exercises (squats, push-ups, sit-ups, lunges, jumping jacks, and five with dumbbells), about three sets of
ten each, labelled by start and end video frame and repetitions in `wNN/wNN_labels.csv`; the watch files carry the
same frame number in their first column and the time in milliseconds in their second.

The paper's cross-subject test set, workouts 00, 05, 12, 13 and 20, is five people who did one workout each and appear
in no other workout: they are the test here. The other 16 workouts (5 people) are training. One wrist only, since a
person wears one watch.

Exercise: accelerometer and gyroscope put on a 50 Hz grid by their own times (Wear OS gives about 50 Hz or more), cut
into 5 s windows (1 s step for training, 2.5 s for the test), each labelled by the set its centre falls in, or `rest`.
A small 1D CNN learns the 11 classes. Reported on the five unseen people: accuracy and macro F1, per person, beside
always answering the commonest class.

Repetitions: for each labelled set (the true start and end, so this measures counting, not finding the set), the
period is the first strong peak of the autocorrelation of the band-passed acceleration (0.2 to 3 Hz) along its main
axis; reps = duration / period. Reported: mean absolute error in reps and the share exactly right or within one, beside
always guessing 10 (the participants were asked for 10 per set, so this guess is hard to beat).

Written to OUT_DIR (new): `windows_test.csv`, `sets_test.csv`, `scores.json`, `exercise_watch.onnx` (input `imu`
[N, 6, 250]: accelerometer x, y, z in m/s^2 then gyroscope x, y, z in rad/s, 5 s at 50 Hz, raw; the graph normalises;
output `probs` [N, 11] in the order of `classes` in scores.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))

HZ, WIN_S = 50.0, 5.0
WIN = int(HZ * WIN_S)
TEST_W = ("00", "05", "12", "13", "20")
TRAIN_W = tuple(f"{i:02d}" for i in range(21) if f"{i:02d}" not in TEST_W)
EXERCISES = ("squats", "pushups", "situps", "lunges", "jumping_jacks", "bicep_curls", "tricep_extensions",
             "dumbbell_rows", "dumbbell_shoulder_press", "lateral_shoulder_raises")
CLASSES = ("rest",) + EXERCISES


def read_labels(path: Path) -> list[tuple[int, int, int, str]]:
    """(start frame, end frame, repetitions, exercise) per set."""
    sets = []
    for row in csv.reader(path.read_text().splitlines()):
        if len(row) >= 4:
            sets.append((int(row[0]), int(row[1]), int(row[2]), row[3].strip()))
    unknown = {s[3] for s in sets} - set(EXERCISES)
    if unknown:
        raise ValueError(f"{path}: exercises not in the known ten: {sorted(unknown)}")
    return sets


def on_grid(acc: np.ndarray, gyr: np.ndarray, hz: float = HZ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows `frame, ms, x, y, z` of accelerometer and gyroscope -> (seconds, frame, [6, T]) on one uniform grid.

    The grid spans only the time both sensors cover; repeated timestamps are dropped, keeping the first."""
    def clean(a):
        t = a[:, 1] / 1000.0
        keep = np.concatenate([[True], np.diff(t) > 0])
        return t[keep], a[keep]
    ta, a = clean(acc)
    tg, g = clean(gyr)
    start, end = max(ta[0], tg[0]), min(ta[-1], tg[-1])
    if end - start < WIN_S:
        raise ValueError(f"accelerometer and gyroscope overlap only {end - start:.1f} s")
    t = np.arange(start, end, 1.0 / hz)
    x = np.stack([np.interp(t, ta, a[:, c]) for c in (2, 3, 4)] + [np.interp(t, tg, g[:, c]) for c in (2, 3, 4)])
    frame = np.interp(t, ta, a[:, 0])
    return t, frame, x.astype(np.float32)


def window_labels(frame: np.ndarray, sets, starts: np.ndarray) -> np.ndarray:
    """Class index of each window by the set its centre frame falls in; 0 (rest) outside every set."""
    centre = frame[starts + WIN // 2]
    lab = np.zeros(len(starts), dtype=np.int64)
    for s, e, _, ex in sets:
        lab[(centre >= s) & (centre <= e)] = CLASSES.index(ex)
    return lab


def windows(x: np.ndarray, step_s: float) -> np.ndarray:
    return np.arange(0, x.shape[1] - WIN + 1, int(step_s * HZ))


def count_reps(acc: np.ndarray, hz: float = HZ) -> tuple[float, float]:
    """(repetitions, period in s) in one set of accelerometer [3, T]: duration over the autocorrelation's period.

    The main axis is the first principal component of the band-passed (0.2 to 3 Hz) signal; the period is the highest
    autocorrelation peak between 0.5 and 8 s (not the first: a movement with two bumps per repetition has a lower peak
    at half its period). NaN when the set is too short to show two periods of 0.5 s or more, or does not move."""
    n = acc.shape[1]
    lo, hi = int(0.5 * hz), min(int(8 * hz), n // 2)
    if hi <= lo + 2:
        return float("nan"), float("nan")
    sos = butter(2, [0.2, 3.0], btype="band", fs=hz, output="sos")
    f = sosfiltfilt(sos, acc - acc.mean(axis=1, keepdims=True), axis=1)
    _, _, vt = np.linalg.svd(f.T - f.T.mean(axis=0), full_matrices=False)
    s = f.T @ vt[0]
    ac = np.correlate(s, s, mode="full")[n - 1:]
    if ac[0] <= 1e-12:
        return float("nan"), float("nan")
    ac = ac / ac[0]
    seg = ac[lo:hi]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]]
    if not peaks:
        return float("nan"), float("nan")
    best = max(peaks, key=lambda i: seg[i])
    period = (lo + best) / hz
    return n / hz / period, period


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    f1 = []
    for c in range(k):
        tp = np.sum((y == c) & (p == c))
        fp, fn = np.sum((y != c) & (p == c)), np.sum((y == c) & (p != c))
        if tp + fp + fn:
            f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def load(mmfit: Path, w: str, wrist: str):
    d = mmfit / f"w{w}"
    acc = np.load(d / f"w{w}_sw_{wrist}_acc.npy")
    gyr = np.load(d / f"w{w}_sw_{wrist}_gyr.npy")
    t, frame, x = on_grid(acc, gyr)
    return t, frame, x, read_labels(d / f"w{w}_labels.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mmfit", type=Path, required=True, help="folder holding w00 .. w20")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wrist", choices=("l", "r"), default="l")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    missing = [w for w in TRAIN_W + TEST_W if not (args.mmfit / f"w{w}").is_dir()]
    if missing:
        raise SystemExit(f"workouts missing in {args.mmfit}: {missing}")
    args.out.mkdir(parents=True, exist_ok=False)

    import torch
    from torch import nn

    from onnx_export import export as export_onnx
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    def cut(ws, step):
        X, Y, who = [], [], []
        for w in ws:
            _, frame, x, sets = load(args.mmfit, w, args.wrist)
            st = windows(x, step)
            X.append(np.stack([x[:, s:s + WIN] for s in st]))
            Y.append(window_labels(frame, sets, st))
            who += [w] * len(st)
        return np.concatenate(X), np.concatenate(Y), np.array(who)

    Xtr, Ytr, _ = cut(TRAIN_W, 1.0)
    Xte, Yte, Wte = cut(TEST_W, 2.5)
    mean = Xtr.mean(axis=(0, 2)).astype(np.float32)
    std = Xtr.std(axis=(0, 2)).astype(np.float32) + 1e-6

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(mean).view(1, 6, 1))
            self.register_buffer("std", torch.tensor(std).view(1, 6, 1))
            def block(i, o):
                return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
            self.f = nn.Sequential(block(6, 32), block(32, 64), block(64, 64), block(64, 128))
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, len(CLASSES)))

        def forward(self, imu):
            z = self.f((imu - self.mean) / self.std)
            return torch.softmax(self.head(z.mean(dim=2)), dim=1)

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    counts = np.bincount(Ytr, minlength=len(CLASSES)).astype(np.float32)
    weight = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)))
    xt, yt = torch.tensor(Xtr), torch.tensor(Ytr)
    for ep in range(args.epochs):
        net.train()
        order = torch.tensor(rng.permutation(len(xt)))
        total = 0.0
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            xb = xt[b] * torch.empty(len(b), 1, 1).uniform_(0.9, 1.1)  # a little gain jitter between watches
            loss = nn.functional.nll_loss(torch.log(net(xb) + 1e-8), yt[b], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(f"epoch {ep + 1}: train loss {total / len(xt):.3f}", flush=True)

    net.eval()
    with torch.no_grad():
        P = np.concatenate([net(torch.tensor(Xte[i:i + 512])).numpy() for i in range(0, len(Xte), 512)])
    pred = P.argmax(axis=1)
    common = int(np.bincount(Ytr).argmax())
    with open(args.out / "windows_test.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["workout", "truth", "predicted", "p_predicted"])
        for w, y, p, pr in zip(Wte, Yte, pred, P):
            wr.writerow([w, CLASSES[y], CLASSES[p], f"{pr[p]:.3f}"])
    per_person = {w: {"windows": int(np.sum(Wte == w)),
                      "accuracy": float(np.mean(pred[Wte == w] == Yte[Wte == w])),
                      "macro_f1": macro_f1(Yte[Wte == w], pred[Wte == w], len(CLASSES))} for w in TEST_W}

    rows, err, guess = [], [], []
    for w in TEST_W:
        t, frame, x, sets = load(args.mmfit, w, args.wrist)
        for s, e, reps, ex in sets:
            m = (frame >= s) & (frame <= e)
            got, period = count_reps(x[:3, m])
            rows.append([w, ex, reps, "" if np.isnan(got) else f"{got:.2f}", "" if np.isnan(period) else f"{period:.2f}"])
            if not np.isnan(got):
                err.append(round(got) - reps)
                guess.append(10 - reps)
    with open(args.out / "sets_test.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["workout", "exercise", "reps_true", "reps_counted", "period_s"])
        wr.writerows(rows)
    err, guess = np.array(err), np.array(guess)

    onnx_path = args.out / "exercise_watch.onnx"
    # Two windows, not one: the torch.export exporter reads a size-one axis as a constant even where a dynamic
    # axis asks it to vary, and the file would then take one window at a time only.
    export_report = export_onnx(net, torch.tensor(Xte[:2]), onnx_path, input_names=["imu"],
                                output_names=["probs"], dynamic={"imu": {0: "n"}})
    import onnxruntime as ort
    o = ort.InferenceSession(str(onnx_path)).run(None, {"imu": Xte[:64]})[0]
    onnx_gap = float(np.abs(o - P[:64]).max())

    scores = {
        "data": "MM-Fit, one TicWatch Pro (Wear OS)", "wrist": args.wrist, "classes": list(CLASSES),
        "train_workouts": list(TRAIN_W), "test_workouts_unseen_people": list(TEST_W),
        "train_windows": int(len(Ytr)), "test_windows": int(len(Yte)),
        "exercise": {"accuracy": float(np.mean(pred == Yte)), "macro_f1": macro_f1(Yte, pred, len(CLASSES)),
                     "guess_commonest": {"class": CLASSES[common], "accuracy": float(np.mean(Yte == common)),
                                         "macro_f1": macro_f1(Yte, np.full_like(Yte, common), len(CLASSES))},
                     "per_person": per_person},
        "reps": {"sets": len(rows), "sets_counted": int(len(err)),
                 "mae": float(np.mean(np.abs(err))) if len(err) else None,
                 "exact": float(np.mean(err == 0)) if len(err) else None,
                 "within_1": float(np.mean(np.abs(err) <= 1)) if len(err) else None,
                 "guess_10": {"mae": float(np.mean(np.abs(guess))) if len(guess) else None,
                              "exact": float(np.mean(guess == 0)) if len(guess) else None,
                              "within_1": float(np.mean(np.abs(guess) <= 1)) if len(guess) else None},
                 "note": "counted inside the true set boundaries"},
        "onnx_max_abs_gap": onnx_gap,
        "export": export_report,
    }
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps({k: scores[k] for k in ("exercise", "reps")}, indent=2))


if __name__ == "__main__":
    main()
