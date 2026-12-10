# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "torch>=2.5", "scikit-learn>=1.5", "onnx>=1.17", "onnxruntime>=1.20"]
# ///
"""The watch activity model on a dataset it never saw: trained on WISDM, scored on ExtraSensory's daily life (RM12).

    uv run --script scripts/rm12_activity_unseen.py --wisdm WISDM_DIR --extrasensory ES_DIR --out OUT_DIR

ExtraSensory's watch is a Pebble with an accelerometer only, so the model here is `rm12_activity_model.py`'s with the
three accelerometer channels (same recipe, trained on all 51 WISDM people). ExtraSensory (ES_DIR as unpacked: per
person `<uuid>.features_labels.csv.gz` and `watch_acc/<uuid>/<timestamp>.m_watch_acc.dat`, rows of time in ms and x, y,
z in milli-g at about 25 Hz, about 20 s a minute) gives, for each labelled minute, the person's own report. A minute is
scored when its report says eating, or else walking (FIX_walking), or else standing (OR_standing), or else sitting, in
that order (people eat sitting down); other minutes are left out and counted. Each minute's recording is converted to
m/s² (x 9.81 / 1000), resampled to 20 Hz by linear interpolation, cut into whole 10 s windows, and its probabilities
are the mean over its windows.

Scored per class, one against the rest among the scored minutes: AUROC with a 95 % bootstrap over people, against the
same model's WISDM score by person-grouped folds (accelerometer only), so the drop from one dataset to the other shows.
With --align, ExtraSensory's axes are first renamed to WISDM's: of the 48 signed permutations, the one that turns
its mean gravity closest to WISDM's (the two watches name their axes differently; no labels are used). Labels are
self-reports in daily life: a wrong report counts against the model. Written to OUT_DIR: `scores.csv`,
`minutes.csv`, `run.json`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import rm12_activity_model as am  # noqa: E402
from rm11_af_score import auroc  # noqa: E402

ES_ORDER = [("eating", "label:EATING"), ("walking", "label:FIX_walking"), ("standing", "label:OR_standing"),
            ("sitting", "label:SITTING")]


def resample(t_ms: np.ndarray, xyz: np.ndarray, rate: int = am.RATE) -> np.ndarray:
    """Linear interpolation of (n, 3) samples at times t_ms onto a regular grid at `rate` Hz from the first sample."""
    order = np.argsort(t_ms, kind="stable")
    t, v = t_ms[order], xyz[order]
    grid = np.arange(t[0], t[-1], 1000.0 / rate)
    return np.stack([np.interp(grid, t, v[:, k]) for k in range(3)], axis=1)


def minute_windows(path: Path) -> np.ndarray | None:
    raw = np.loadtxt(path, ndmin=2)
    if raw.shape[0] < 20 or raw.shape[1] < 4:
        return None
    xyz = resample(raw[:, 0], raw[:, 1:4] * 9.81 / 1000.0)
    n = len(xyz) // am.WINDOW
    return xyz[: n * am.WINDOW].reshape(n, am.WINDOW, 3).astype(np.float32) if n else None


def label_of(row: dict) -> str | None:
    for name, col in ES_ORDER:
        if row.get(col) == 1:
            return name
    return None


def extrasensory(root: Path):
    for f in sorted(root.glob("*.features_labels.csv.gz")):
        uuid = f.name.split(".")[0]
        acc_dir = root / "watch_acc" / uuid
        if not acc_dir.is_dir():
            continue
        with gzip.open(f) as handle:
            labels = pl.read_csv(handle, columns=["timestamp"] + [c for _, c in ES_ORDER], infer_schema_length=0)
        for row in labels.with_columns(pl.all().cast(pl.Float64, strict=False)).iter_rows(named=True):
            name = label_of(row)
            path = acc_dir / f"{int(row['timestamp'])}.m_watch_acc.dat"
            yield uuid, int(row["timestamp"]), name, path if path.exists() else None


def signed_permutations() -> list[np.ndarray]:
    """The 48 ways a watch can name its axes: every order of x, y, z with every sign."""
    from itertools import permutations, product
    out = []
    for order in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), order] = signs
            out.append(m)
    return out


def align_axes(source_gravity: np.ndarray, target_gravity: np.ndarray) -> np.ndarray:
    """The signed permutation that turns the target watch's mean gravity closest in direction to the source's.

    Uses no labels: only where each watch sees gravity on average, so it can be fitted on the test data.
    """
    s = source_gravity / np.linalg.norm(source_gravity)
    return max(signed_permutations(), key=lambda m: float(s @ (m @ target_gravity) / np.linalg.norm(target_gravity)))


def bootstrap_auroc(truth, score, people, draws=1000, seed=7):
    names = np.unique(people)
    index = {p: np.flatnonzero(people == p) for p in names}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(draws):
        idx = np.concatenate([index[p] for p in rng.choice(names, len(names))])
        boots.append(auroc(truth[idx], score[idx]))
    return float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wisdm", type=Path, required=True)
    parser.add_argument("--extrasensory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=am.EPOCHS)
    parser.add_argument("--align", action="store_true",
                        help="rename ExtraSensory's axes to WISDM's by mean gravity (no labels used)")
    args = parser.parse_args()
    import os
    import torch
    from sklearn.model_selection import GroupKFold

    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    x, y, people = am.raw_windows(args.wisdm)
    x = np.ascontiguousarray(x[:, :, :3])
    # the WISDM reference: accelerometer only, person-grouped folds
    oof = np.zeros((len(y), len(am.CLASSES)), np.float32)
    for tr, te in GroupKFold(n_splits=5).split(x, y, people):
        oof[te] = am.predict(am.train(x[tr], y[tr], epochs=args.epochs), x[te])
    model = am.train(x, y, epochs=args.epochs)
    rows, wins, skipped = [], [], {"no_label": 0, "no_recording": 0, "too_short": 0}
    for uuid, ts, name, path in extrasensory(args.extrasensory):
        if name is None:
            skipped["no_label"] += 1
            continue
        if path is None:
            skipped["no_recording"] += 1
            continue
        w = minute_windows(path)
        if w is None:
            skipped["too_short"] += 1
            continue
        rows.append({"person": uuid, "timestamp": ts, "label": name})
        wins.append(w)
    axes = np.eye(3)
    if args.align:
        target = np.mean([w.mean((0, 1)) for w in wins], axis=0)
        axes = align_axes(x.mean((0, 1)), target)
    for row, w in zip(rows, wins):
        p = am.predict(model, np.ascontiguousarray((w @ axes.T).astype(np.float32))).mean(0)
        row.update({c: float(v) for c, v in zip(am.CLASSES, p)})
    minutes = pl.DataFrame(rows)
    out = []
    for cls in ("eating", "sitting", "standing", "walking"):
        k = am.CLASSES.index(cls)
        es_truth = (minutes["label"] == cls).to_numpy()
        es_score = minutes[cls].to_numpy()
        lo, hi = bootstrap_auroc(es_truth, es_score, minutes["person"].to_numpy())
        w_lo, w_hi = bootstrap_auroc(y == k, oof[:, k], people)
        out.append(dict(cls=cls, es_minutes=int(es_truth.sum()), es_auroc=auroc(es_truth, es_score), es_lo=lo, es_hi=hi,
                        wisdm_auroc=auroc(y == k, oof[:, k]), wisdm_lo=w_lo, wisdm_hi=w_hi))
    args.out.mkdir(parents=True, exist_ok=True)
    minutes.write_csv(args.out / "minutes.csv")
    pl.DataFrame(out).write_csv(args.out / "scores.csv")
    (args.out / "run.json").write_text(json.dumps(dict(es_people=minutes["person"].n_unique(), es_minutes=minutes.height,
                                                       skipped=skipped, epochs=args.epochs,
                                                       axes=axes.tolist()), indent=2) + "\n")
    with pl.Config(float_precision=3, tbl_width_chars=200):
        print(pl.DataFrame(out))
        print(skipped)


if __name__ == "__main__":
    main()
