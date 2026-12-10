# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "polars>=1.20", "scikit-learn>=1.6", "lightgbm>=4.5", "torch>=2.9.1", "einops>=0.8",
#                 "kron-fm @ git+https://github.com/antonkulaga/kron-fm@ddac099c497f0c12f489d96a74bc6d36a2a5beee"]
# ///
"""The builder's Capture-24 wrist models on ExtraSensory's daily life, a dataset none of them saw (RM12).

    uv run --script scripts/rm12_c24_on_extrasensory.py --c24 CAPTURE24_WINDOWS_DIR --models BENCH/wrist-activity-c24-lgbm-v1 \
        BENCH/wrist-activity-c24-cnn-v1 --extrasensory ES_DIR --out OUT_DIR [--align]

Each model is read as `train_wrist_activity.py` saved it (`model.txt` for LightGBM on its 40 features, `model.pt` for
the CNN or KronLSTM, `manifest.json` for its settings; KronLSTM's kernels need a GPU). ExtraSensory's minutes are
chosen and labelled as in `rm12_activity_unseen.py` (eating, else walking, else standing, else sitting, by the
person's own report), but prepared the way Capture-24's windows are: x, y, z in g (milli-g / 1000), resampled to
25 Hz, whole 10 s windows of 250 samples; a minute's probabilities are the mean over its windows. With --align the
watch's axes are first renamed to Capture-24's by mean gravity (`rm12_activity_unseen.align_axes`, no labels; the
Capture-24 side is the mean over 20 people's windows).

Scored for eating, sitting, standing and walking, each against the other scored minutes: AUROC with a 95 % bootstrap
over people. Written to OUT_DIR: `scores.csv`, `run.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import rm12_activity_unseen as au  # noqa: E402
from rm11_af_score import auroc  # noqa: E402

RATE, WINDOW = 25, 250
CLASSES = ("eating", "sitting", "standing", "walking")


def minute_windows_g(path: Path) -> np.ndarray | None:
    """One ExtraSensory minute as Capture-24-shaped windows: [n, 250, 3] in g at 25 Hz."""
    raw = np.loadtxt(path, ndmin=2)
    if raw.shape[0] < 20 or raw.shape[1] < 4:
        return None
    xyz = au.resample(raw[:, 0], raw[:, 1:4] / 1000.0, rate=RATE)
    n = len(xyz) // WINDOW
    return xyz[: n * WINDOW].reshape(n, WINDOW, 3).astype(np.float32) if n else None


def c24_gravity(windows: Path, people: int = 20) -> np.ndarray:
    files = sorted((windows / "windows").glob("P*.npz"))[:people]
    return np.mean([np.load(f)["x"].astype(np.float32).mean((0, 1)) for f in files], axis=0)


def predictor(model_dir: Path):
    import train_wrist_activity as tw
    manifest = json.loads((model_dir / "manifest.json").read_text())
    labels = json.loads((Path(manifest["windows"]) / "labels.json").read_text())
    if manifest["model"] == "lgbm":
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        return labels, lambda x: booster.predict(tw.features(x))
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if manifest["model"] == "kronlstm" and device == "cpu":
        raise SystemExit(f"{model_dir}: KronLSTM's kernels need a GPU; none is visible")
    net = tw.net(manifest["model"], len(labels), manifest["d_model"], manifest["layers"])
    net.load_state_dict(torch.load(model_dir / "model.pt", map_location=device))
    net = net.to(device).eval()

    def run(x):
        with torch.inference_mode():
            return np.concatenate([torch.softmax(net(torch.from_numpy(x[s:s + 2048]).to(device)), 1).cpu().numpy()
                                   for s in range(0, len(x), 2048)])
    return labels, run


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--c24", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--extrasensory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--align", action="store_true")
    args = parser.parse_args()
    rows, wins, skipped = [], [], {"no_label": 0, "no_recording": 0, "too_short": 0}
    for uuid, ts, name, path in au.extrasensory(args.extrasensory):
        if name is None or path is None:
            skipped["no_label" if name is None else "no_recording"] += 1
            continue
        w = minute_windows_g(path)
        if w is None:
            skipped["too_short"] += 1
            continue
        rows.append({"person": uuid, "label": name})
        wins.append(w)
    axes = np.eye(3)
    if args.align:
        axes = au.align_axes(c24_gravity(args.c24), np.mean([w.mean((0, 1)) for w in wins], axis=0))
    flat = np.ascontiguousarray((np.concatenate(wins) @ axes.T).astype(np.float32))
    owner = np.repeat(np.arange(len(wins)), [len(w) for w in wins])
    label = np.array([r["label"] for r in rows])
    person = np.array([r["person"] for r in rows])
    out = []
    for model_dir in args.models:
        labels, run = predictor(model_dir)
        prob = run(flat)
        minute = np.zeros((len(wins), prob.shape[1]))
        np.add.at(minute, owner, prob)
        minute /= np.bincount(owner)[:, None]
        for cls in CLASSES:
            truth, score = label == cls, minute[:, labels.index(cls)]
            lo, hi = au.bootstrap_auroc(truth, score, person)
            out.append(dict(model=model_dir.name, cls=cls, minutes=int(truth.sum()), auroc=auroc(truth, score), lo=lo, hi=hi))
    args.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(out).write_csv(args.out / "scores.csv")
    (args.out / "run.json").write_text(json.dumps(dict(people=len(set(person)), minutes=len(rows), windows=len(flat),
                                                       skipped=skipped, axes=axes.tolist(), align=args.align), indent=2) + "\n")
    with pl.Config(float_precision=3, tbl_rows=40):
        print(pl.DataFrame(out))


if __name__ == "__main__":
    main()
