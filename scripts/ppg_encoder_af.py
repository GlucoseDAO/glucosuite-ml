# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch>=2.5", "numpy>=1.26,<2", "scipy>=1.11", "polars>=1.20", "scikit-learn>=1.10", "lightgbm>=4.5",
#                 "matplotlib", "tqdm"]
# ///
"""Published PPG foundation models as frozen encoders for atrial fibrillation from a watch's PPG (PulseWatch, RM11).

    uv run --script scripts/ppg_encoder_af.py embed --segments SEGMENTS.parquet --encoder papagei-s \
        --code PAPAGEI_REPO --weights papagei_s.pt --out EMB.parquet [--batch 512] [--device cuda]
    uv run --script scripts/ppg_encoder_af.py score --features FEATURES.parquet --embeddings EMB.parquet [EMB2 ...] \
        --out OUT_DIR [--folds 5] [--seed 0] [--draws 1000]

SEGMENTS is `build_pulsewatch_segments.py`'s table (subject, key, label, 1,500 samples of 50 Hz watch PPG per 30 s
segment); FEATURES is the builder's beat features of the same segments, the input of `rm11_af_score.py`.

`embed` runs one encoder, frozen, on every segment. Each encoder gets its authors' own preparation, done here in
numpy and scipy as read from their code (the commit it was read at is pinned and refused when it differs, and so is the
weight file's digest):

- `papagei-s`: PaPaGei-S (Pillai et al., ICLR 2025; code https://github.com/Nokia-Bell-Labs/papagei-foundation-model,
  BSD-3-Clause-Clear; weights https://zenodo.org/records/13983110, no licence stated, so open, D4). pyPPG's filter on
  the whole segment at its own rate (Chebyshev II, order 4, 20 dB, 0.5 to 12 Hz, forward and backward; pyPPG smooths
  only from 75 Hz, so not here), cut into three 10 s windows, each z-scored, then resampled to 125 Hz (1,250 samples),
  in the order of their `feature_extraction_papagei.py`. The embedding is the first of the model's three outputs.
- `anyppg`: AnyPPG (Nie et al., KDD 2026; code and weights https://github.com/Ngk03/AnyPPG, MIT). Resampled to 125 Hz,
  band-passed as their preprocessing does (Butterworth, order 3, 0.5 to 8 Hz, zero phase), cut into three 10 s
  windows, each z-scored.

A segment's embedding is the mean of its three windows' (512 numbers). A flat window (no variation) is fed as zeros
and counted. Neither model trained on PulseWatch: PaPaGei on VitalDB, MIMIC-III and MESA (its Zenodo record), AnyPPG on
CFS, HSP, MC-MED, MESA and PulseDB (its preprocessing folders). Written: EMB.parquet (key, embedding) and
EMB.json (encoder, code commit, weight digest, counts).

`score` fits a logistic-regression probe on each encoder's embeddings (standardised; alpha = 1, that is C = 1, fixed before scoring), AF
against everything else, with `rm11_af_score.py`'s folds (StratifiedGroupKFold by subject, same seed), threshold
(Youden's J on the training subjects) and bootstrap over subjects. Two readings:

- `answered`: the segments where the beat finder found usable beats, the same table and order as RM11, so the folds
  are identical and RM11's controls are recomputed beside the probes (they must give RM11's numbers); a paired
  bootstrap gives each probe's AUROC minus Shannon entropy's on the same subject draws;
- `all`: every labelled segment, which an encoder can answer and the beat features cannot.

Checks, since AF sits almost all in the AF trial's subjects (4xx): the out-of-fold AUROC within each trial that has
both classes; and how well the same probe, fitted to tell trial 4xx from the others on normal-rhythm segments only,
does it (if an encoder can tell the trials apart, only the within-trial numbers say it reads rhythm). Written to
OUT_DIR: `summary.csv`, `paired.csv`, `within_trial.csv`, `trial_probe.csv`, `run.json`. Only aggregates: PulseWatch
was shared on request with no data licence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rm11_af_score as rm11  # noqa: E402

RATE = 50
TARGET = 125
WINDOW_S = 10
FLAT = 1e-6  # a window whose spread after filtering is below this is flat (a constant input gives about 1e-15)

# The authors' code and weights these preparations were read from; anything else is refused.
ENCODERS = {
    "papagei-s": dict(commit="0c537dad4d2850e15b724260de820dd68d77f0b0", digest=("md5", "a4cdb32392e2a7b25999128af92813b5")),
    "anyppg": dict(commit="c8ebb1207cf31dfa4599814eb798f6db3f1fde28",
                   digest=("git-blob", "b6665bffa4dfd8de7d11819f85654928166f84f1")),
}


def zscore(windows: np.ndarray) -> tuple[np.ndarray, int]:
    """Each row to mean 0 and standard deviation 1 (population); a flat row becomes zeros. Returns the count of flat rows."""
    mean = windows.mean(axis=1, keepdims=True)
    std = windows.std(axis=1, keepdims=True)
    flat = (std[:, 0] < FLAT) | ~np.isfinite(std[:, 0])
    out = np.where(flat[:, None], 0.0, (windows - mean) / np.where(flat[:, None], 1.0, std))
    return out.astype(np.float32), int(flat.sum())


def split(x: np.ndarray, length: int) -> np.ndarray:
    """(n, k * length) to (n * k, length), the windows of one segment consecutive."""
    k = x.shape[1] // length
    return x[:, : k * length].reshape(x.shape[0] * k, length)


def ratio(rate: int) -> tuple[int, int]:
    """Up and down factors from `rate` to 125 Hz."""
    g = math.gcd(TARGET, rate)
    return TARGET // g, rate // g


def centred(ppg: np.ndarray) -> np.ndarray:
    """Each segment minus its mean, in float64. Both filters remove the mean anyway; taking it out first keeps a
    large offset (raw watch PPG sits far from zero) from ringing at the segment's edges in the zero-phase filter."""
    x = ppg.astype(np.float64)
    return x - x.mean(axis=1, keepdims=True)


def papagei_windows(ppg: np.ndarray, rate: int = RATE) -> tuple[np.ndarray, int]:
    """PaPaGei's preparation of (n, samples) PPG at `rate`: (n * windows, 1250) at 125 Hz, and the flat-window count."""
    b, a = signal.cheby2(4, 20, [0.5, 12], "bandpass", fs=rate)
    filtered = signal.filtfilt(b, a, centred(ppg), axis=1)
    windows, flat = zscore(split(filtered, rate * WINDOW_S))
    return signal.resample_poly(windows, *ratio(rate), axis=1).astype(np.float32), flat


def anyppg_windows(ppg: np.ndarray, rate: int = RATE) -> tuple[np.ndarray, int]:
    """AnyPPG's preparation of (n, samples) PPG at `rate`: (n * windows, 1250) at 125 Hz, and the flat-window count."""
    up = signal.resample_poly(centred(ppg), *ratio(rate), axis=1)
    b, a = signal.butter(3, [0.5, 8], "bandpass", fs=TARGET)
    filtered = signal.filtfilt(b, a, up, axis=1)
    return zscore(split(filtered, TARGET * WINDOW_S))


PREPARE = {"papagei-s": papagei_windows, "anyppg": anyppg_windows}


def weight_digest(path: Path, kind: str) -> str:
    data = path.read_bytes()
    if kind == "md5":
        return hashlib.md5(data).hexdigest()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def code_commit(code: Path) -> str:
    return subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def load_encoder(name: str, code: Path, weights: Path, device: str):
    """The encoder from its authors' code at the pinned commit, on `device`, in evaluation mode; a function
    windows (batch, 1, 1250) -> embeddings (batch, 512)."""
    pinned = ENCODERS[name]
    commit = code_commit(code)
    if commit != pinned["commit"]:
        raise SystemExit(f"{name}: code at {commit}, expected {pinned['commit']}")
    kind, expected = pinned["digest"]
    if (found := weight_digest(weights, kind)) != expected:
        raise SystemExit(f"{name}: weights {kind} {found}, expected {expected}")
    import torch

    sys.path.insert(0, str(code))
    if name == "papagei-s":
        from models.resnet import ResNet1DMoE

        model = ResNet1DMoE(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1, n_block=18,
                            n_classes=512, n_experts=3)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        model = model.to(device).eval()
        return lambda batch: model(batch)[0]
    from load_anyppg.encoder import load_anyppg_encoder

    model = load_anyppg_encoder(weights, device=device)
    return model


def embed_segments(ppg: np.ndarray, name: str, encoder, device: str, batch: int) -> tuple[np.ndarray, int]:
    """(n, 1500) PPG -> (n, 512) mean window embeddings, and the flat-window count."""
    import torch

    out, flat_total = [], 0
    with torch.inference_mode():
        for start in range(0, len(ppg), batch):
            windows, flat = PREPARE[name](ppg[start:start + batch])
            flat_total += flat
            emb = encoder(torch.from_numpy(windows).unsqueeze(1).to(device)).float().cpu().numpy()
            per = windows.shape[0] // len(ppg[start:start + batch])
            out.append(emb.reshape(-1, per, emb.shape[1]).mean(axis=1))
    return np.concatenate(out).astype(np.float32), flat_total


def cmd_embed(args):
    import torch

    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else None
    if device is None:
        raise SystemExit("cuda asked for and not available")
    if device == "cuda":
        torch.cuda.init()
    table = pl.read_parquet(args.segments, columns=["key", "ppg"])
    ppg = np.stack(table["ppg"].to_numpy()).astype(np.float32)
    encoder = load_encoder(args.encoder, args.code, args.weights, device)
    emb, flat = embed_segments(ppg, args.encoder, encoder, device, args.batch)
    if not np.isfinite(emb).all():
        raise SystemExit(f"{int((~np.isfinite(emb)).any(axis=1).sum())} segments gave non-finite embeddings")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"key": table["key"], "embedding": list(emb)}).write_parquet(args.out)
    kind, digest = ENCODERS[args.encoder]["digest"]
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        encoder=args.encoder, code=str(args.code), commit=code_commit(args.code), weights=args.weights.name,
        digest=f"{kind}:{digest}", segments=len(emb), dims=int(emb.shape[1]), flat_windows=flat,
        windows_per_segment=3, rate_in=RATE, rate_model=TARGET), indent=2) + "\n")
    print(f"{args.encoder}: {len(emb)} segments, {emb.shape[1]} dims, {flat} flat windows -> {args.out}")


def probe_out_of_fold(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, seed: int):
    """Each row's out-of-fold probability and AF call from a standardised logistic regression (alpha = 1, the C = 1 of older scikit-learn)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    score, flag = np.full(len(y), np.nan), np.zeros(len(y), dtype=bool)
    for train, test in StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(x, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=3000))
        model.fit(x[train], y[train])
        cut = rm11.youden_threshold(y[train], model.predict_proba(x[train])[:, 1])
        score[test] = model.predict_proba(x[test])[:, 1]
        flag[test] = score[test] >= cut
    return score, flag


def trial(subjects) -> np.ndarray:
    """The trial of each subject, its first digit (0xx, 1xx, 3xx, 4xx)."""
    return np.array([str(s)[0] + "xx" for s in subjects])


def paired(table: pl.DataFrame, calls: dict, reference: str, draws: int, seed: int) -> pl.DataFrame:
    """Each method's AUROC minus the reference's, on the same bootstrap draws of subjects."""
    rng = np.random.default_rng(seed)
    y = (table["label"] == 1).to_numpy().astype(int)
    subjects = table["subject"].to_numpy()
    names = np.unique(subjects)
    index = {name: np.flatnonzero(subjects == name) for name in names}
    picks = rng.integers(0, len(names), (draws, len(names)))
    rows = []
    for method, (score, _) in calls.items():
        if method == reference:
            continue
        diff = lambda where: rm11.auroc(y[where], score[where]) - rm11.auroc(y[where], calls[reference][0][where])
        boot = np.array([diff(np.concatenate([index[names[i]] for i in draw])) for draw in picks])
        rows.append(dict(method=method, reference=reference, auroc_minus_reference=float(diff(np.arange(len(y)))),
                         lo=float(np.nanpercentile(boot, 2.5)), hi=float(np.nanpercentile(boot, 97.5))))
    return pl.DataFrame(rows)


def within_trial(table: pl.DataFrame, calls: dict, reading: str) -> list[dict]:
    y = (table["label"] == 1).to_numpy().astype(int)
    trials = trial(table["subject"].to_numpy())
    rows = []
    for t in sorted(set(trials)):
        where = trials == t
        if y[where].min() == y[where].max():
            continue
        for method, (score, _) in calls.items():
            rows.append(dict(reading=reading, trial=t, method=method, segments=int(where.sum()),
                             af_segments=int(y[where].sum()), auroc=rm11.auroc(y[where], score[where])))
    return rows


def matrix(table: pl.DataFrame, column: str) -> np.ndarray:
    return np.stack(table[column].to_numpy()).astype(np.float32)


def cmd_score(args):
    features = pl.read_parquet(args.features)
    names = []
    for path in args.embeddings:
        name = json.loads(path.with_suffix(".json").read_text())["encoder"]
        emb = pl.read_parquet(path).rename({"embedding": f"emb_{name}"})
        features = features.join(emb, on="key", how="left", maintain_order="left")
        names.append(name)
    missing = {n: int(features[f"emb_{n}"].is_null().sum()) for n in names}
    if any(missing.values()):
        raise SystemExit(f"segments without an embedding: {missing}")

    answered = features.drop_nulls(list(rm11.FEATURES))
    calls = rm11.out_of_fold(answered, args.folds, args.seed)
    y = (answered["label"] == 1).to_numpy().astype(int)
    groups = answered["subject"].to_numpy()
    for n in names:
        calls[f"probe_{n}"] = probe_out_of_fold(matrix(answered, f"emb_{n}"), y, groups, args.folds, args.seed)
    summary = rm11.summarise(answered, calls, args.draws, args.seed).with_columns(pl.lit("answered").alias("reading"))
    pairs = paired(answered, calls, "shannon", args.draws, args.seed)
    within = within_trial(answered, calls, "answered")

    y_all = (features["label"] == 1).to_numpy().astype(int)
    groups_all = features["subject"].to_numpy()
    calls_all = {"majority": (np.zeros(len(y_all)), np.zeros(len(y_all), dtype=bool))}
    for n in names:
        calls_all[f"probe_{n}"] = probe_out_of_fold(matrix(features, f"emb_{n}"), y_all, groups_all, args.folds,
                                                    args.seed)
    summary = pl.concat([summary, rm11.summarise(features, calls_all, args.draws, args.seed)
                        .with_columns(pl.lit("all").alias("reading"))], how="vertical_relaxed")
    within += within_trial(features, calls_all, "all")

    # Can the encoder tell the AF trial's subjects from the others when the rhythm is the same (normal only)?
    normal = features.filter(pl.col("label") == 0)
    is_4xx = (trial(normal["subject"].to_numpy()) == "4xx").astype(int)
    trial_rows = []
    for n in names:
        score, _ = probe_out_of_fold(matrix(normal, f"emb_{n}"), is_4xx, normal["subject"].to_numpy(), args.folds,
                                     args.seed)
        trial_rows.append(dict(method=f"probe_{n}", task="trial 4xx against the rest, normal rhythm only",
                               segments=normal.height, auroc=rm11.auroc(is_4xx, score)))

    args.out.mkdir(parents=True, exist_ok=True)
    summary.write_csv(args.out / "summary.csv")
    pairs.write_csv(args.out / "paired.csv")
    pl.DataFrame(within).write_csv(args.out / "within_trial.csv")
    pl.DataFrame(trial_rows).write_csv(args.out / "trial_probe.csv")
    (args.out / "run.json").write_text(json.dumps(dict(
        features=args.features.name, embeddings=[str(p) for p in args.embeddings], folds=args.folds, seed=args.seed,
        draws=args.draws, answered=answered.height, all=features.height, probe="StandardScaler + LogisticRegression alpha=1",
        cpus=len(os.sched_getaffinity(0))), indent=2) + "\n")
    with pl.Config(tbl_rows=40, tbl_cols=30, tbl_width_chars=250, float_precision=3):
        print(summary.select("reading", "method", "segments", "auroc", "auroc_lo", "auroc_hi", "sensitivity",
                             "specificity", "pac_called_af"))
        print(pairs)
        print(pl.DataFrame(within))
        print(pl.DataFrame(trial_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--segments", type=Path, required=True)
    e.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    e.add_argument("--code", type=Path, required=True)
    e.add_argument("--weights", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--batch", type=int, default=512)
    e.add_argument("--device", default="cuda")
    s = sub.add_parser("score")
    s.add_argument("--features", type=Path, required=True)
    s.add_argument("--embeddings", type=Path, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    {"embed": cmd_embed, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
