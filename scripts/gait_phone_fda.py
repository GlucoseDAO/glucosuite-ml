# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "scipy>=1.13", "polars>=1.20", "torch>=2.5", "onnx", "onnxruntime", "onnxscript"]
# ///
"""Steps and step timing from an Android phone in a trouser pocket or on the lower back, checked against a walkway.

    uv run --script scripts/gait_phone_fda.py --data ALIGNED_DIR --out OUT_DIR [--epochs 30]

Data: the FDA phone-gait set (https://www.synapse.org/#!Synapse:syn51664250; research and education use, not to be
redistributed): 20 healthy adults, each walking 4 passes over a 16-foot pressure walkway, straight and curved, with a
Samsung Galaxy S22 on the right thigh (a trouser pocket) or the lower back, turned to 5 angles. Phone accelerometer
and gyroscope at 100 Hz; the walkway gives left and right foot contact (0/1) at 100 Hz. A heel strike is a 0 -> 1
change of either foot. Only the walkway sees the feet, so a trial is scored only inside its passes (from the first to
the last heel strike of a run of strikes less than 1.5 s apart); steps off the walkway are neither truth nor errors.

Two step finders, both from the Android phone alone:
- `peaks`: band-pass the acceleration magnitude (0.5 to 4 Hz) and take its peaks, shifted by the median lag to the
  true strike learned on the training people. No training beyond that one number.
- `cnn`: a small 1-D convolutional network gives each frame a heel-strike score; trained with the loss counted only
  inside passes, on random 3-D rotations of the phone's axes, so the angle in the pocket does not matter.
Both are scored by leaving people out (5 folds of 4 people, seed 7): every number comes from people the finder never
saw. A found strike matches a true one within 50 ms (5 frames), each used once.

Written to OUT_DIR (new): `scores.json` (per finder and phone place: strike precision, recall, F1, timing error of
matched strikes in ms; per trial, step time and its variability, the found against the walkway's: mean absolute
error and Spearman correlation across trials), `trials.csv` (per trial and finder: the walkway's and the phone's
mean step time, step-time SD and step count), `manifest.json`. With `--export thigh` (or `back`) it instead trains the CNN on every trial at that place and writes
`gait_steps_<place>.onnx` (raw sensors in, a score per frame out, checked against the trained network) and
`model.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

FS = 100
TOL = 5  # frames: 50 ms
PASS_GAP = 150  # frames: strikes further apart start a new pass
NAME = re.compile(r"^(S\d+)_iOS(back|thigh)_ANDROID(back|thigh)_(\d+)deg_(straight|curve)\.csv$")


def strikes(contact: np.ndarray) -> np.ndarray:
    """Frames where a foot comes down: 0 -> 1."""
    c = np.asarray(contact, dtype=np.int8)
    return np.flatnonzero(np.diff(c) == 1) + 1


def passes(events: np.ndarray, gap: int = PASS_GAP) -> list[tuple[int, int]]:
    """(first, last) strike frame of each run of strikes less than `gap` frames apart; a run of one is no pass."""
    ev = np.sort(np.asarray(events))
    if ev.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(ev) >= gap)
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts, ev.size - 1]
    return [(int(ev[a]), int(ev[b])) for a, b in zip(starts, ends) if b > a]


def inside(frames: np.ndarray, windows: list[tuple[int, int]], pad: int = TOL) -> np.ndarray:
    frames = np.asarray(frames)
    keep = np.zeros(frames.size, bool)
    for a, b in windows:
        keep |= (frames >= a - pad) & (frames <= b + pad)
    return frames[keep]


def match(found: np.ndarray, truth: np.ndarray, tol: int = TOL) -> list[tuple[int, int]]:
    """Greedy one-to-one pairs (found, true) within tol frames, closest first."""
    pairs = sorted((abs(int(f) - int(t)), int(f), int(t)) for f in found for t in truth if abs(int(f) - int(t)) <= tol)
    used_f, used_t, out = set(), set(), []
    for _, f, t in pairs:
        if f not in used_f and t not in used_t:
            used_f.add(f)
            used_t.add(t)
            out.append((f, t))
    return out


def step_times(events: np.ndarray, windows: list[tuple[int, int]]) -> np.ndarray:
    """Seconds between consecutive strikes within the same pass."""
    out = []
    for a, b in windows:
        ev = np.sort(events[(events >= a - TOL) & (events <= b + TOL)])
        d = np.diff(ev) / FS
        out += d[(d > 0.2) & (d < 1.5)].tolist()
    return np.array(out)


def load(path: Path) -> dict:
    import polars as pl
    m = NAME.match(path.name)
    if not m:
        raise ValueError(f"unexpected file name {path.name}")
    t = pl.read_csv(path)
    acc = t.select("and_acc_x", "and_acc_y", "and_acc_z").to_numpy().astype(np.float32)
    gyr = t.select("and_gyro_x", "and_gyro_y", "and_gyro_z").to_numpy().astype(np.float32)
    ev = np.sort(np.r_[strikes(t["leftfootcontact"].to_numpy()), strikes(t["rightfootcontact"].to_numpy())])
    return {"file": path.name, "person": m.group(1), "place": m.group(3), "angle": int(m.group(4)),
            "path": m.group(5), "acc": acc, "gyr": gyr, "truth": ev, "windows": passes(ev)}


def bandpass_peaks(acc: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, find_peaks, sosfiltfilt
    mag = np.linalg.norm(acc, axis=1)
    sos = butter(2, [0.5, 4.0], btype="band", fs=FS, output="sos")
    x = sosfiltfilt(sos, mag - mag.mean())
    peaks, _ = find_peaks(x, distance=30, prominence=0.5 * np.std(x))
    return peaks


def spearman(a, b) -> float | None:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 5:
        return None
    return float(spearmanr(a[ok], b[ok]).statistic)


def train_cnn(trials: list[dict], epochs: int, seed: int):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = torch.nn.Sequential(
        torch.nn.Conv1d(8, 32, 9, padding=4), torch.nn.GELU(),
        torch.nn.Conv1d(32, 32, 9, padding=8, dilation=2), torch.nn.GELU(),
        torch.nn.Conv1d(32, 32, 9, padding=16, dilation=4), torch.nn.GELU(),
        torch.nn.Conv1d(32, 32, 9, padding=32, dilation=8), torch.nn.GELU(),
        torch.nn.Conv1d(32, 1, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    data = []
    for tr in trials:
        n = len(tr["acc"])
        target = np.zeros(n, np.float32)
        for e in tr["truth"]:
            lo, hi = max(0, e - 6), min(n, e + 7)
            target[lo:hi] = np.maximum(target[lo:hi], np.exp(-0.5 * ((np.arange(lo, hi) - e) / 2.0) ** 2))
        mask = np.zeros(n, np.float32)
        for a, b in tr["windows"]:
            mask[max(0, a - 20): min(n, b + 21)] = 1
        data.append((tr["acc"], tr["gyr"], target, mask))
    win = 400
    for _ in range(epochs):
        net.train()
        for _ in range(60):
            xs, ys, ms = [], [], []
            for _ in range(32):
                acc, gyr, target, mask = data[rng.integers(len(data))]
                live = np.flatnonzero(mask)
                c = int(rng.choice(live)) if live.size else len(acc) // 2
                s = int(np.clip(c - rng.integers(win), 0, max(0, len(acc) - win)))
                r = random_rotation(rng)
                xs.append(features(acc[s:s + win] @ r.T, gyr[s:s + win] @ r.T))
                ys.append(target[s:s + win])
                ms.append(mask[s:s + win])
            x = torch.tensor(np.stack(xs))
            y, m = torch.tensor(np.stack(ys)), torch.tensor(np.stack(ms))
            logit = net(x)[:, 0]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def random_rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float32)


def features(acc: np.ndarray, gyr: np.ndarray) -> np.ndarray:
    """8 channels: the rotated axes (scaled) and the two magnitudes, which no rotation changes."""
    a, g = acc / 9.81, gyr
    return np.concatenate([a.T, g.T, np.linalg.norm(a, axis=1)[None] - 1.0, np.linalg.norm(g, axis=1)[None]]).astype(np.float32)


def cnn_scores(net, tr: dict) -> np.ndarray:
    import torch
    with torch.inference_mode():
        return torch.sigmoid(net(torch.tensor(features(tr["acc"], tr["gyr"])[None]))[0, 0]).numpy()


def cnn_peaks(net, tr: dict) -> np.ndarray:
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(cnn_scores(net, tr), height=0.3, distance=25)
    return peaks


class Steps:
    """Raw phone sensors -> heel-strike probability per frame, the feature step inside so the app sends raw values."""

    def __new__(cls, net):
        import torch

        class _Steps(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net

            def forward(self, sensors):  # [N, 6, T]: acc x, y, z in m/s^2, gyro x, y, z in rad/s, 100 Hz
                a, g = sensors[:, :3] / 9.81, sensors[:, 3:]
                x = torch.cat([a, g, torch.sqrt((a * a).sum(1, keepdim=True)) - 1.0, torch.sqrt((g * g).sum(1, keepdim=True))], 1)
                return torch.sigmoid(self.net(x))[:, 0]
        return _Steps().eval()


def export(net, args, trials) -> None:
    import torch

    from onnx_export import export as export_onnx
    args.out.mkdir(parents=True, exist_ok=True)
    model = Steps(net)
    onnx_path = args.out / f"gait_steps_{args.export}.onnx"
    ref = next(t for t in trials if t["place"] == args.export)
    x = np.concatenate([ref["acc"], ref["gyr"]], 1).T[None].astype(np.float32)
    # A real walk, twice over, rather than a block of zeros. Two reasons. The torch.export exporter reads a
    # size-one axis as a constant even where a dynamic axis asks it to vary, so a single walk would write a
    # file that takes one walk at a time. And the exporter checks the written file against the network on
    # whatever example it is given: on zeros the network answers the same almost everywhere, so the check
    # would pass on a graph that is wrong on real motion. The checked exporter then runs the file again at
    # another number of walks and another number of frames.
    export_report = export_onnx(model, torch.tensor(np.repeat(x, 2, axis=0)), onnx_path,
                                input_names=["sensors"], output_names=["strike"],
                                dynamic={"sensors": {0: "n", 2: "t"}})
    import onnxruntime as ort
    p_onnx = ort.InferenceSession(str(onnx_path)).run(None, {"sensors": x})[0][0]
    p_torch = cnn_scores(net, ref)
    if not np.allclose(p_onnx, p_torch, atol=1e-4):
        raise SystemExit(f"exported file differs from the trained network: max {np.abs(p_onnx - p_torch).max():.2e}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "model.json").write_text(json.dumps({
        "input": "sensors [N, 6, T] float32: Android accelerometer x, y, z (m/s^2, gravity included) then gyroscope x, y, z (rad/s), 100 Hz",
        "output": "strike [N, T]: heel-strike score per frame, 0 to 1; a step is a local peak above 0.3, at least 25 frames apart",
        "place": args.export, "trained_on": f"every FDA phone-gait trial with the Galaxy S22 at the {args.export}, 20 people",
        "epochs": args.epochs, "seed": args.seed, "reference_file": ref["file"],
        "code": f"scripts/gait_phone_fda.py at {commit}", "export": export_report}, indent=1) + "\n")
    print(f"wrote {onnx_path}, matches the trained network on {ref['file']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="the aligned folder: S001_iOSback_ANDROIDthigh_0deg_straight.csv ...")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--export", choices=["thigh", "back"],
                        help="instead of scoring: train the CNN on every trial with the phone at this place and write it as ONNX")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version")
    files = sorted(p for p in args.data.glob("*.csv") if NAME.match(p.name))
    if not files:
        raise SystemExit(f"no trial files in {args.data}")
    trials = [load(p) for p in files]
    skipped = [t["file"] for t in trials if not t["windows"]]
    trials = [t for t in trials if t["windows"]]
    people = sorted({t["person"] for t in trials})
    if args.export:
        export(train_cnn([t for t in trials if t["place"] == args.export], args.epochs, args.seed), args, trials)
        return
    order = np.random.default_rng(args.seed).permutation(people)
    folds = [set(order[k::5]) for k in range(5)]
    found: dict[str, dict[str, np.ndarray]] = {"peaks": {}, "cnn": {}}
    for k, test in enumerate(folds):
        train = [t for t in trials if t["person"] not in test]
        lags = []
        for t in train:
            pk = inside(bandpass_peaks(t["acc"]), t["windows"], 30)
            for p in pk:
                d = t["truth"] - p
                d = d[np.abs(d) <= 30]
                if d.size:
                    lags.append(int(d[np.argmin(np.abs(d))]))
        lag = int(np.median(lags)) if lags else 0
        net = train_cnn(train, args.epochs, args.seed + k)
        for t in trials:
            if t["person"] in test:
                found["peaks"][t["file"]] = bandpass_peaks(t["acc"]) + lag
                found["cnn"][t["file"]] = cnn_peaks(net, t)
        print(f"fold {k + 1}/5: lag {lag} frames, {sum(t['person'] in test for t in trials)} test trials", flush=True)

    rows, scores = [], {}
    for method, by_file in found.items():
        for place in ("thigh", "back"):
            tp = fp = fn = 0
            errs, truth_sd, phone_sd, truth_mean, phone_mean = [], [], [], [], []
            for t in trials:
                if t["place"] != place:
                    continue
                f = inside(by_file[t["file"]], t["windows"])
                pairs = match(f, t["truth"])
                tp, fp, fn = tp + len(pairs), fp + len(f) - len(pairs), fn + len(t["truth"]) - len(pairs)
                errs += [abs(a - b) * 1000 / FS for a, b in pairs]
                st_t, st_p = step_times(t["truth"], t["windows"]), step_times(f, t["windows"])
                row = {"file": t["file"], "person": t["person"], "place": place, "angle": t["angle"], "path": t["path"],
                       "method": method, "truth_steps": int(st_t.size), "phone_steps": int(st_p.size),
                       "truth_mean_s": float(st_t.mean()) if st_t.size else None,
                       "phone_mean_s": float(st_p.mean()) if st_p.size else None,
                       "truth_sd_s": float(st_t.std(ddof=1)) if st_t.size > 2 else None,
                       "phone_sd_s": float(st_p.std(ddof=1)) if st_p.size > 2 else None}
                rows.append(row)
                truth_mean.append(np.nan if row["truth_mean_s"] is None else row["truth_mean_s"])
                phone_mean.append(np.nan if row["phone_mean_s"] is None else row["phone_mean_s"])
                truth_sd.append(np.nan if row["truth_sd_s"] is None else row["truth_sd_s"])
                phone_sd.append(np.nan if row["phone_sd_s"] is None else row["phone_sd_s"])
            prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            tm, pm, ts, ps = map(np.array, (truth_mean, phone_mean, truth_sd, phone_sd))
            scores[f"{method}/{place}"] = {
                "trials": int(len(tm)), "true_strikes": tp + fn, "precision": prec, "recall": rec,
                "f1": 2 * prec * rec / max(prec + rec, 1e-9), "timing_error_ms_median": float(np.median(errs)) if errs else None,
                "step_time_mae_ms": float(np.nanmean(np.abs(tm - pm)) * 1000),
                "step_time_spearman": spearman(tm, pm),
                "step_sd_mae_ms": float(np.nanmean(np.abs(ts - ps)) * 1000),
                "step_sd_spearman": spearman(ts, ps),
                "truth_step_sd_ms_median": float(np.nanmedian(ts) * 1000)}
    args.out.mkdir(parents=True, exist_ok=True)
    import polars as pl
    pl.DataFrame(rows).write_csv(args.out / "trials.csv")
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({
        "data": str(args.data), "trials": len(trials), "skipped_no_pass": skipped, "people": len(people),
        "folds": [sorted(f) for f in folds], "epochs": args.epochs, "seed": args.seed,
        "code": f"scripts/gait_phone_fda.py at {commit}"}, indent=1) + "\n")
    print(json.dumps({k: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()} for k, v in scores.items()}, indent=1))


if __name__ == "__main__":
    main()
