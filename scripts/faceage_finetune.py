# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.56", "pillow", "polars>=1.0", "numpy>=1.26,<2",
#                 "onnx", "onnxruntime", "onnxscript", "opencv-python-headless", "einops"]
# ///
"""Fine-tune DINOv3 to say how old a face looks, on several open face sets, and score it on APPA-REAL, never seen.

    uv run --script scripts/faceage_finetune.py --train TRAIN_DIR --appa APPA_DIR --out OUT_DIR
        [--model facebook/dinov3-vits16-pretrain-lvd1689m] [--epochs 8]

TRAIN_DIR is `faceage_prepare.py`'s output (`img/<id>.jpg`, `labels.csv` with a train/held split by person or
photo). The encoder and a linear head on its pooled output learn age in years with an L1 loss. Training: AdamW,
encoder at `--lr`, head at 20 times that, cosine decay, float16 autocast (the 2080 Ti has no bfloat16; `--precision fp32` for encoders that overflow in it), random resized
crops of 224 px (scale 0.3 to 1 of the face crop, so tight and loose framings both train), flips, and a phone
beauty filter (`faceage_score.beautify`) on 30 % of the faces. A checkpoint is
written after every epoch and picked up again by a rerun with the same OUT_DIR, so a preempted job resumes.

Distillation: `--teacher-outputs OUTPUTS_CSV` (from `faceage_teacher_outputs.py`) in place of `--train` trains on its
rows, each face read from its own `train_dir`, towards a blend of the real age and the teacher's age
(`--teacher-weight`, 0.5 by default); held and APPA-REAL scores stay on the real age.

Scored after each epoch on the held tenth; at the end, once, on APPA-REAL's test split (1,978 faces, real age), at the
crop share (1.0, 0.8, 0.65 or 0.5 of each side, centre) chosen on APPA-REAL's valid split, beside guessing the
training mean, and again with every test face through the beauty filter at strength 0.8, with the mean shift in
years it causes. The exported graph takes `pixels` [N, 3, 224, 224] RGB in [0, 1] (normalisation inside) and gives
`age_years` [N, 1].

Written to OUT_DIR: `ckpt.pt`, `history.json`, `faceage_dinov3.onnx`, `scores.json`, `appa_test.csv` (id, age,
prediction; no pixels).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
# transformers swaps DINOv3's GELU for a Hub kernel that runs on CUDA only; the ONNX export runs on the CPU and
# fails on it (job 6823922), and an exported graph must hold standard operators only
os.environ.setdefault("USE_HUB_KERNELS", "NO")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# NX-AI's Vision-LSTM (https://github.com/NX-AI/vision-lstm, MIT), ImageNet-1K weights through torch.hub, pinned
VIL_REPO = "nx-ai/vision-lstm:857be8766a8867d8a5a56ea25cb47871cffda326"
CROPS = (1.0, 0.8, 0.65, 0.5)


def centre(img: Image.Image, frac: float) -> Image.Image:
    if frac >= 1.0:
        return img
    w, h = img.size
    cw, ch = w * frac, h * frac
    return img.crop((int((w - cw) / 2), int((h - ch) / 2), int((w + cw) / 2), int((h + ch) / 2)))


class Net:
    @staticmethod
    def build(model_id: str):
        import torch
        from transformers import AutoModel

        class AgeNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if model_id.startswith("vil"):     # e.g. vil2-tiny: torch.hub's name for an ImageNet Vision-LSTM
                    self.enc = torch.hub.load(VIL_REPO, model_id, pretrained=True, trust_repo=True)
                    dim = self.enc.head.in_features
                    self.enc.head = torch.nn.Identity()     # the pooled feature, not ImageNet's classes
                    self.hub = True
                else:
                    self.enc = AutoModel.from_pretrained(model_id)
                    cfg = self.enc.config  # ViT configs carry hidden_size; ConvNeXt configs hidden_sizes, one per stage
                    dim = cfg.hidden_size if hasattr(cfg, "hidden_size") else cfg.hidden_sizes[-1]
                    self.hub = False
                self.head = torch.nn.Linear(dim, 1)
                self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
                self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
                self.register_buffer("age_mu", torch.tensor(40.0))
                self.register_buffer("age_sd", torch.tensor(20.0))

            def forward(self, pixels):
                if self.hub:
                    return self.head(self.enc((pixels - self.mean) / self.std)) * self.age_sd + self.age_mu
                out = self.enc(pixel_values=(pixels - self.mean) / self.std)
                feat = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
                return self.head(feat) * self.age_sd + self.age_mu

        return AgeNet()


def vil_onnx_ready(net) -> int:
    """Vision-LSTM's MultiHeadLayerNorm reads its head count from the input's shape, which the ONNX tracer turns into
    a tensor that `group_norm` refuses (num_groups must be a constant). Give each one its cell's head count as a
    Python number; the arithmetic is the same. Returns how many were changed."""
    import torch.nn.functional as F
    n = 0
    for cell in net.modules():
        if type(cell).__name__ != "MatrixLSTMCell":
            continue
        norm, nh = cell.outnorm, int(cell.num_heads)
        dh = cell.dim // nh

        def forward(x, norm=norm, nh=nh, dh=dh):
            b, _, s, _ = x.shape
            out = F.group_norm(x.transpose(1, 2).reshape(-1, nh * dh), num_groups=nh, weight=norm.weight_proxy,
                               bias=norm.bias, eps=norm.eps)
            return out.view(b, s, nh, dh).transpose(1, 2)
        norm.forward = forward
        n += 1
    return n


def loader(paths: list, ages: np.ndarray, train: bool, batch: int, workers: int, seed: int):
    import torch
    from torchvision import transforms as T
    import random

    import faceage_score as fs

    def maybe_beautify(img):
        # a phone beauty filter on 30 % of the training faces, at a random strength (the owner's idea, 2026-12-12)
        return fs.beautify(img, random.uniform(0.3, 1.0)) if random.random() < 0.3 else img

    tf = (T.Compose([T.Lambda(maybe_beautify), T.RandomResizedCrop(224, scale=(0.3, 1.0), ratio=(0.85, 1.18)),
                     T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.1), T.ToTensor()]) if train
          else T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor()]))

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            p = paths[i]
            img = p if isinstance(p, Image.Image) else Image.open(p).convert("RGB")
            return tf(img), torch.tensor(ages[i], dtype=torch.float32)

    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(DS(), batch_size=batch, shuffle=train, num_workers=workers, generator=g,
                                       drop_last=train, pin_memory=True, persistent_workers=workers > 0)


def predict(net, imgs: list, batch: int, workers: int, half: bool = True) -> np.ndarray:
    import torch
    net.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
        for x, _ in loader(imgs, np.zeros(len(imgs)), False, batch, workers, 0):
            out.append(net(x.cuda(non_blocking=True)).float().cpu().numpy()[:, 0])
    return np.concatenate(out)


def blend_target(age: np.ndarray, teacher: np.ndarray, weight: float) -> np.ndarray:
    """The age a student learns towards: the real age, moved by `weight` towards the teacher's (distillation)."""
    age, teacher = np.asarray(age, np.float32), np.asarray(teacher, np.float32)
    if age.shape != teacher.shape:
        raise ValueError(f"{age.shape} ages and {teacher.shape} teacher ages")
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight {weight} is not between 0 and 1")
    if not (np.isfinite(age).all() and np.isfinite(teacher).all()):
        raise ValueError("non-finite ages")
    return ((1 - weight) * age + weight * teacher).astype(np.float32)


def score(pred: np.ndarray, truth: np.ndarray, n: int = 2000) -> dict:
    a = np.abs(pred - truth)
    rng = np.random.default_rng(0)
    boot = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]
    return {"n": int(len(a)), "mae": [round(float(a.mean()), 2), round(float(np.percentile(boot, 2.5)), 2),
                                      round(float(np.percentile(boot, 97.5)), 2)],
            "within_5_years": round(float((a <= 5).mean()), 3), "mean_signed": round(float((pred - truth).mean()), 2),
            "pearson": round(float(np.corrcoef(pred, truth)[0, 1]), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, help="a prepared face set (img/, labels.csv); or give --teacher-outputs")
    ap.add_argument("--teacher-outputs", type=Path, help="faceage_teacher_outputs.py's outputs.csv: train on its rows "
                    "(each face from its own train_dir) towards a blend of the real age and the teacher's")
    ap.add_argument("--teacher-weight", type=float, default=0.5, help="how far the training target moves from the real age to the teacher's (0 to 1)")
    ap.add_argument("--appa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="facebook/dinov3-vits16-pretrain-lvd1689m", help="a Hugging Face id, or a "
                    "Vision-LSTM torch.hub name (vil2-tiny, vil2-small, ...) loaded from VIL_REPO")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16",
                    help="fp32 for DINOv3 ViT-L and larger: their activations overflow in float16 (NaN; job 6837058)")
    ap.add_argument("--grad-checkpoint", action="store_true", help="recompute activations in the backward pass, so a "
                    "large encoder fits in an 11 GB card")
    ap.add_argument("--drop", type=Path, help="a file of training ids to leave out (one per line), e.g. faces that "
                    "match APPA-REAL's valid or test faces; an id not in labels.csv refuses the run")
    a = ap.parse_args()
    import torch
    torch.manual_seed(a.seed)
    torch.cuda.init()
    a.out.mkdir(parents=True, exist_ok=True)

    if (a.train is None) == (a.teacher_outputs is None):
        raise SystemExit("give exactly one of --train and --teacher-outputs")
    if not 0.0 <= a.teacher_weight <= 1.0:
        raise SystemExit("--teacher-weight must be between 0 and 1")
    if a.teacher_outputs:
        lab = pl.read_csv(a.teacher_outputs)
        if lab["teacher_age"].is_null().any() or not np.isfinite(lab["teacher_age"].to_numpy()).all():
            raise SystemExit(f"{a.teacher_outputs} has missing or non-finite teacher ages; nothing trained")
    else:
        lab = pl.read_csv(a.train / "labels.csv").with_columns(pl.lit(str(a.train)).alias("train_dir"))
    if a.drop:
        drop = {l.strip() for l in a.drop.read_text().splitlines() if l.strip() and not l.startswith("#")}
        unknown = sorted(drop - set(lab["id"].to_list()))
        if unknown:
            raise SystemExit(f"--drop names {len(unknown)} ids not in labels.csv, e.g. {unknown[:3]}; nothing trained")
        lab = lab.filter(~pl.col("id").is_in(drop))
        print(f"left out {len(drop)} faces named in {a.drop}", flush=True)
    tr, he = lab.filter(pl.col("split") == "train"), lab.filter(pl.col("split") == "held")
    tr_paths = [Path(d) / "img" / f"{i}.jpg" for d, i in zip(tr["train_dir"], tr["id"])]
    he_paths = [Path(d) / "img" / f"{i}.jpg" for d, i in zip(he["train_dir"], he["id"])]
    tr_age, he_age = tr["age"].to_numpy().astype(np.float32), he["age"].to_numpy().astype(np.float32)
    # the training target: the real age, or with a teacher a blend of it and the teacher's age (held scores stay on
    # the real age)
    tr_target = tr_age if not a.teacher_outputs else blend_target(tr_age, tr["teacher_age"].to_numpy(), a.teacher_weight)

    net = Net.build(a.model).cuda()
    if a.grad_checkpoint:
        # transformers renamed it (gradient_checkpointing_enable is deprecated, gone in v6)
        (getattr(net.enc, "activation_checkpointing_enable", None) or net.enc.gradient_checkpointing_enable)()
    half = a.precision == "fp16"
    net.age_mu.fill_(float(tr_age.mean()))
    net.age_sd.fill_(float(tr_age.std()))
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": a.lr},
                             {"params": net.head.parameters(), "lr": a.lr * 20}], weight_decay=0.05)
    dl = loader(tr_paths, tr_target, True, a.batch, a.workers, a.seed)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    history, start = [], 0
    ck = a.out / "ckpt.pt"
    if ck.exists():
        state = torch.load(ck, map_location="cuda", weights_only=False)
        net.load_state_dict(state["net"]); opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"]); scaler.load_state_dict(state["scaler"])
        history, start = state["history"], state["epoch"]
        print(f"resumed after epoch {start}", flush=True)

    for epoch in range(start, a.epochs):
        net.train()
        losses = []
        t0 = time.time()
        for step, (x, y) in enumerate(dl, 1):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                loss = torch.nn.functional.l1_loss(net(x)[:, 0].float(), y)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is not finite at epoch {epoch + 1}; try --precision fp32")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(float(loss.detach()))
            if step % 500 == 0:
                rate = step * a.batch / (time.time() - t0)
                print(f"epoch {epoch + 1} step {step}/{len(dl)}: {rate:.0f} faces/s, l1 {np.mean(losses[-500:]):.3f}, "
                      f"epoch ends in ~{(len(dl) - step) * a.batch / rate / 60:.0f} min", flush=True)
        hp = predict(net, he_paths, a.batch * 2, a.workers, half)
        row = {"epoch": epoch + 1, "train_l1": round(float(np.mean(losses)), 3),
               "held_mae": round(float(np.abs(hp - he_age).mean()), 3)}
        for s in he["source"].unique().sort().to_list():
            m = (he["source"] == s).to_numpy()
            row[f"held_mae_{s}"] = round(float(np.abs(hp[m] - he_age[m]).mean()), 3)
        history.append(row)
        print(json.dumps(row), flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "history": history, "epoch": epoch + 1}, ck)
    (a.out / "history.json").write_text(json.dumps(history, indent=1) + "\n")

    import faceage_score as fs
    vfaces, vd, _ = fs.load_appa(a.appa, 0, a.seed, split="valid")
    v_err = {f: float(np.abs(predict(net, fs.centre_crops(vfaces, f), a.batch * 2, 0, half) - vd["age"].to_numpy()).mean())
             for f in CROPS}
    frac = min(v_err, key=v_err.get)
    tfaces, td, guess = fs.load_appa(a.appa, 0, a.seed, split="test")
    tp = predict(net, fs.centre_crops(tfaces, frac), a.batch * 2, 0, half)
    truth = td["age"].to_numpy()
    beauty = [fs.beautify(f, 0.8, seed=i) for i, f in enumerate(fs.centre_crops(tfaces, frac))]
    tb = predict(net, beauty, a.batch * 2, 0, half)
    td.with_columns(pl.Series("pred", tp), pl.Series("pred_beautified", tb)).select(
        "id", "age", "pred", "pred_beautified").write_csv(a.out / "appa_test.csv")
    scores = {"model": a.model, "epochs": a.epochs, "precision": a.precision, "train_faces": tr.height, "dropped_file": str(a.drop or ""),
              "teacher_outputs": str(a.teacher_outputs or ""), "teacher_weight": a.teacher_weight if a.teacher_outputs else 0.0,
              "train_by_source": dict(tr.group_by("source").len().iter_rows()),
              "crop": {"chosen": frac, "valid_mae": {str(k): round(v, 2) for k, v in v_err.items()}},
              "appa_test": score(tp, truth), "guess_train_mean": score(np.full(len(truth), float(tr_age.mean())), truth),
              "appa_test_by_age": {f"{lo}-{hi - 1}": score(tp[(truth >= lo) & (truth < hi)], truth[(truth >= lo) & (truth < hi)])
                                   for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 120))},
              "appa_test_beautified_0.8": score(tb, truth),
              "beauty_shift_years": {"mean": round(float((tb - tp).mean()), 2),
                                     "mean_abs": round(float(np.abs(tb - tp).mean()), 2)},
              "held": history[-1]}

    net.eval().float().cpu()
    if net.hub:
        print(f"ONNX: {vil_onnx_ready(net)} Vision-LSTM head norms given constant head counts", flush=True)
    onnx_path = a.out / "faceage_dinov3.onnx"
    from onnx_export import export as export_onnx
    # Two faces, not one: the torch.export exporter reads a size-one axis as a constant even where a dynamic
    # axis asks it to vary, and the file would then take one face at a time only (job 7033893).
    scores["export"] = export_onnx(net, torch.rand(2, 3, 224, 224), onnx_path, input_names=["pixels"],
                                   output_names=["age_years"], dynamic={"pixels": {0: "N"}}, atol=0.01)
    import onnxruntime as ort
    from torchvision import transforms as T
    sess = ort.InferenceSession(str(onnx_path))
    x = torch.stack([T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor()])(f)
                     for f in fs.centre_crops(tfaces[:16], frac)])
    with torch.no_grad():
        gap = float(np.abs(sess.run(None, {"pixels": x.numpy()})[0] - net(x).numpy()).max())
    scores["onnx_torch_max_gap_years"] = gap
    if gap > 0.05:
        raise SystemExit(f"ONNX and torch disagree by {gap} years")
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps({k: scores[k] for k in ("crop", "appa_test", "guess_train_mean")}, indent=1))


if __name__ == "__main__":
    main()
