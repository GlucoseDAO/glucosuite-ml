# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "kron-fm @ git+https://github.com/antonkulaga/kron-fm@2a72a358dd525bdbe70eb3f9127b7e773f312d69",
#   "torch>=2.5", "torchvision", "pillow", "polars>=1.0", "numpy>=1.26",
#   "onnx==1.23.2", "onnxruntime==1.31.1", "onnxscript", "opencv-python-headless",
# ]
# [tool.uv]
# # torch resolves to a CUDA 12.8 build; PyPI's torchvision 0.26 is built for CUDA 13 and refuses to load beside it
# sources = { torch = { index = "pytorch-cu128" }, torchvision = { index = "pytorch-cu128" } }
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Train the KronLSTM face-age student (a visual KronLSTM, Vision-LSTM style) from the DINOv3 ViT-L teacher, and score it on APPA-REAL.

    uv run --script scripts/kronvit_distill.py --teacher-outputs OUTPUTS_CSV --appa APPA_DIR --out OUT_DIR
        [--scan axial] [--patch 32] [--layers 4] [--epochs 16] [--teacher-weight 0.5] [--feature-weight 1.0]

The student is ``kronvit_latency.KronViT``: a small CNN front end to a 7 x 7 patch grid (``--patch 32``), ``--layers``
kron-fm KronLSTM layers that read the grid's rows and columns side by side (``--scan axial``), a mean pool and an age
head, trained from nothing. It learns from ``faceage_teacher_outputs.py``'s rows (each face from its own
``train_dir``) two things at once: the age, an L1 loss towards the real age moved ``--teacher-weight`` of the way to
the teacher's, as ``faceage_finetune.py`` does; and the teacher's pooled feature (``features.npz`` beside
OUTPUTS_CSV), a cosine loss through a linear projection that is dropped for the phone, weighted ``--feature-weight``
(0 turns it off). The teacher's features were read from the uncropped face; the student sees augmented crops of it.

Training as in ``faceage_finetune.py`` (the same crops, flips, colour jitter and beauty filter), in bfloat16 autocast,
since kron-fm's fp32 backward kernel needs more shared memory than an RTX 2080 Ti has (job 6840459); AdamW at
``--lr`` with ``--warmup`` linear steps, then cosine decay. A checkpoint after every epoch is picked up by a rerun with
the same OUT_DIR. Held MAE is scored on the real age after each epoch (fp32), APPA-REAL's test split once at the end
at the crop chosen on its valid split, as ``faceage_finetune.py`` scores it, with the beauty filter's shift.

The exported graph is the CPU step-by-step scan of ``kronvit_latency.Graph`` (no Triton): ``pixels`` [N, 3, 224, 224]
RGB in [0, 1] -> ``age_years`` [N, 1]. The export is refused when it differs from the trained model's GPU path by more
than ``ONNX_TOL_YEARS`` on 16 APPA-REAL test faces.

Written to OUT_DIR: ``ckpt.pt``, ``history.json``, ``kronvit_faceage.onnx``, ``scores.json``, ``appa_test.csv`` (id,
age, prediction; no pixels).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
ONNX_TOL_YEARS = 0.05
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def aligned_features(npz_ids: np.ndarray, feats: np.ndarray, ids: list[str]) -> np.ndarray:
    """The teacher feature of each id in ``ids``, in that order; refuses a duplicate or missing id."""
    npz_ids = np.asarray(npz_ids).astype(str)
    if len(npz_ids) != len(feats):
        raise ValueError(f"{len(npz_ids)} ids and {len(feats)} feature rows")
    pos = {}
    for i, k in enumerate(npz_ids):
        if k in pos:
            raise ValueError(f"id {k} twice in the features")
        pos[k] = i
    missing = [k for k in ids if k not in pos]
    if missing:
        raise ValueError(f"{len(missing)} ids have no teacher feature, e.g. {missing[:3]}")
    return feats[[pos[k] for k in ids]]


def feature_loss(pred, teacher):
    """1 - cosine similarity, averaged over the batch: 0 when every projected feature points where the teacher's does."""
    import torch
    return (1 - torch.nn.functional.cosine_similarity(pred.float(), teacher.float(), dim=1)).mean()


def build(args, teacher_dim: int):
    import torch
    import torch.nn as nn

    import kronvit_latency as kl

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = kl.KronViT(args.layers, args.width, args.heads, args.ff, args.patch, args.stem, args.scan)
            self.proj = nn.Linear(args.width, teacher_dim)      # for the feature loss only; not exported
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
            self.register_buffer("age_mu", torch.tensor(40.0))
            self.register_buffer("age_sd", torch.tensor(20.0))

        def both(self, pixels):
            f = self.core.features((pixels - self.mean) / self.std)
            return self.core.head(f) * self.age_sd + self.age_mu, self.proj(f)

        def forward(self, pixels):
            return self.both(pixels)[0]

    class Export(nn.Module):
        """The phone's graph: kron-fm's CPU scan, every layer from zero memory, no projection."""

        def __init__(self, s: Student):
            super().__init__()
            self.s, self.g = s, kl.Graph(s.core, 0)

        def forward(self, pixels):
            return self.g((pixels - self.s.mean) / self.s.std) * self.s.age_sd + self.s.age_mu

    return Student(), Export


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-outputs", type=Path, required=True, help="faceage_teacher_outputs.py's outputs.csv; "
                    "features.npz is read from beside it")
    ap.add_argument("--appa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher-weight", type=float, default=0.5, help="how far the age target moves from the real age "
                    "to the teacher's (0 to 1)")
    ap.add_argument("--feature-weight", type=float, default=1.0, help="weight of the cosine loss to the teacher's "
                    "feature; 0 turns it off")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=704)
    ap.add_argument("--patch", type=int, default=32, help="32 gives a 7 x 7 grid, 16 a 14 x 14 one")
    ap.add_argument("--stem", default="conv", choices=("linear", "conv"))
    ap.add_argument("--scan", default="axial", choices=("raster", "axial", "axial-rev"))
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000, help="linear warm-up steps before the cosine decay")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-train", type=int, default=0, help="train on the first N training rows only (a smoke test); "
                    "0 for all")
    a = ap.parse_args()
    if not 0.0 <= a.teacher_weight <= 1.0:
        raise SystemExit("--teacher-weight must be between 0 and 1")
    if a.feature_weight < 0:
        raise SystemExit("--feature-weight must be 0 or more")
    import torch

    import faceage_finetune as ff
    import faceage_score as fs
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: kron-fm's training kernels run on a GPU only")
    torch.cuda.init()
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)

    lab = pl.read_csv(a.teacher_outputs)
    if lab["teacher_age"].is_null().any() or not np.isfinite(lab["teacher_age"].to_numpy()).all():
        raise SystemExit(f"{a.teacher_outputs} has missing or non-finite teacher ages; nothing trained")
    tr, he = lab.filter(pl.col("split") == "train"), lab.filter(pl.col("split") == "held")
    if a.max_train:
        tr = tr.head(a.max_train)
        he = he.head(max(a.max_train // 10, 64))
        print(f"smoke test: {tr.height} training and {he.height} held faces only", flush=True)
    tr_paths = [Path(d) / "img" / f"{i}.jpg" for d, i in zip(tr["train_dir"], tr["id"])]
    he_paths = [Path(d) / "img" / f"{i}.jpg" for d, i in zip(he["train_dir"], he["id"])]
    tr_age, he_age = tr["age"].to_numpy().astype(np.float32), he["age"].to_numpy().astype(np.float32)
    target = ff.blend_target(tr_age, tr["teacher_age"].to_numpy(), a.teacher_weight)
    npz = np.load(a.teacher_outputs.parent / "features.npz")
    feats = aligned_features(npz["id"], npz["feat"], tr["id"].to_list()).astype(np.float32)
    if not np.isfinite(feats).all():
        raise SystemExit("non-finite teacher features; nothing trained")
    # the loader hands each face its row: column 0 the age target, the rest the teacher's feature
    rows = np.concatenate([target[:, None], feats], axis=1)
    del feats, npz

    net, Export = build(a, rows.shape[1] - 1)
    net = net.cuda()
    net.age_mu.fill_(float(tr_age.mean()))
    net.age_sd.fill_(float(tr_age.std()))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
    dl = ff.loader(tr_paths, rows, True, a.batch, a.workers, a.seed)
    total = a.epochs * len(dl)
    warm = min(a.warmup, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(s - warm, total - warm) / (total - warm))))
    history, start = [], 0
    ck = a.out / "ckpt.pt"
    if ck.exists():
        state = torch.load(ck, map_location="cuda", weights_only=False)
        net.load_state_dict(state["net"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        history, start = state["history"], state["epoch"]
        print(f"resumed after epoch {start}", flush=True)

    for epoch in range(start, a.epochs):
        net.train()
        la, lf = [], []
        t0 = time.time()
        for step, (x, y) in enumerate(dl, 1):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                age, proj = net.both(x)
            l_age = torch.nn.functional.l1_loss(age[:, 0].float(), y[:, 0])
            l_feat = feature_loss(proj, y[:, 1:])
            loss = l_age + a.feature_weight * l_feat
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is not finite at epoch {epoch + 1} step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            la.append(float(l_age.detach())); lf.append(float(l_feat.detach()))
            if step % 500 == 0:
                rate = step * a.batch / (time.time() - t0)
                print(f"epoch {epoch + 1} step {step}/{len(dl)}: {rate:.0f} faces/s, l1 {np.mean(la[-500:]):.3f}, "
                      f"feature {np.mean(lf[-500:]):.3f}, epoch ends in ~{(len(dl) - step) * a.batch / rate / 60:.0f} min",
                      flush=True)
        hp = ff.predict(net, he_paths, a.batch, a.workers, half=False)
        row = {"epoch": epoch + 1, "train_l1": round(float(np.mean(la)), 3), "train_feature": round(float(np.mean(lf)), 4),
               "held_mae": round(float(np.abs(hp - he_age).mean()), 3)}
        for s in he["source"].unique().sort().to_list():
            m = (he["source"] == s).to_numpy()
            row[f"held_mae_{s}"] = round(float(np.abs(hp[m] - he_age[m]).mean()), 3)
        history.append(row)
        print(json.dumps(row), flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": history, "epoch": epoch + 1}, ck)
    (a.out / "history.json").write_text(json.dumps(history, indent=1) + "\n")

    vfaces, vd, _ = fs.load_appa(a.appa, 0, a.seed, split="valid")
    v_err = {f: float(np.abs(ff.predict(net, fs.centre_crops(vfaces, f), a.batch, 0, half=False) - vd["age"].to_numpy()).mean())
             for f in ff.CROPS}
    frac = min(v_err, key=v_err.get)
    tfaces, td, _ = fs.load_appa(a.appa, 0, a.seed, split="test")
    crops = fs.centre_crops(tfaces, frac)
    tp = ff.predict(net, crops, a.batch, 0, half=False)
    truth = td["age"].to_numpy()
    tb = ff.predict(net, [fs.beautify(f, 0.8, seed=i) for i, f in enumerate(crops)], a.batch, 0, half=False)
    td.with_columns(pl.Series("pred", tp), pl.Series("pred_beautified", tb)).select(
        "id", "age", "pred", "pred_beautified").write_csv(a.out / "appa_test.csv")
    scores = {"student": {k: getattr(a, k) for k in ("layers", "width", "heads", "ff", "patch", "stem", "scan")},
              "params_exported": sum(p.numel() for p in net.core.parameters()),
              "epochs": a.epochs, "teacher_outputs": str(a.teacher_outputs), "teacher_weight": a.teacher_weight,
              "feature_weight": a.feature_weight, "train_faces": tr.height,
              "crop": {"chosen": frac, "valid_mae": {str(k): round(v, 2) for k, v in v_err.items()}},
              "appa_test": ff.score(tp, truth), "guess_train_mean": ff.score(np.full(len(truth), float(tr_age.mean())), truth),
              "appa_test_by_age": {f"{lo}-{hi - 1}": ff.score(tp[(truth >= lo) & (truth < hi)], truth[(truth >= lo) & (truth < hi)])
                                   for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 120))},
              "appa_test_beautified_0.8": ff.score(tb, truth),
              "beauty_shift_years": {"mean": round(float((tb - tp).mean()), 2),
                                     "mean_abs": round(float(np.abs(tb - tp).mean()), 2)},
              "held": history[-1]}

    from torchvision import transforms as T
    import onnxruntime as ort

    from onnx_export import export as export_onnx
    graph = Export(net.eval().float().cpu()).eval()
    onnx_path = a.out / "kronvit_faceage.onnx"
    # Two faces, not one: the torch.export exporter reads a size-one axis as a constant even where a dynamic
    # axis asks it to vary, and the file would then take one face at a time only (job 7033893).
    scores["export"] = export_onnx(graph, torch.rand(2, 3, 224, 224), onnx_path, input_names=["pixels"],
                                   output_names=["age_years"], dynamic={"pixels": {0: "N"}},
                                   atol=ONNX_TOL_YEARS)
    x = torch.stack([T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor()])(f) for f in crops[:16]])
    got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"pixels": x.numpy()})[0][:, 0]
    gap = float(np.abs(got - tp[:16]).max())
    scores["onnx_vs_gpu_max_gap_years"] = gap
    scores["onnx_mb"] = round(onnx_path.stat().st_size / 2**20, 2)
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    if gap > ONNX_TOL_YEARS:
        raise SystemExit(f"the ONNX scan and the trained GPU path disagree by {gap:.3f} years > {ONNX_TOL_YEARS}")
    print(json.dumps({k: scores[k] for k in ("crop", "appa_test", "guess_train_mean", "onnx_vs_gpu_max_gap_years")}, indent=1))


if __name__ == "__main__":
    main()
