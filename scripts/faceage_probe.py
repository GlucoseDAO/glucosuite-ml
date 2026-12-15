# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.56", "pillow", "polars>=1.0", "numpy>=1.26,<2",
#                 "opencv-python-headless"]
# ///
"""How much does a frozen DINOv3 (or V-JEPA 2) encoder already know about age? A linear probe, to pick the distillation teacher.

    uv run --script scripts/faceage_probe.py --train TRAIN_DIR --appa APPA_DIR --out OUT_DIR
        --model facebook/dinov3-vitl16-pretrain-lvd1689m [--model ...] [--sample 30000] [--drop FILE]

For each encoder, frozen: the pooled feature of every face (224 px centre, no augmentation) for a random sample of
TRAIN_DIR's train split, its held split, and APPA-REAL's valid and test splits at crop 0.8. A ridge regression on the
standardised features learns age; its strength is chosen on the held split, never on APPA. Scored on APPA valid and
test (mean absolute error in years with a 95 % bootstrap). A probe trains no encoder weights, so it ranks what each
encoder knows before fine-tuning: the candidate teachers (ViT-L, ViT-H+) beside the small students (ConvNeXt-tiny,
ViT-S) as the yardstick.

A V-JEPA 2 model (`facebook/vjepa2-...`, a video encoder) gets each photo as a still clip of two frames and gives
the mean of its patch tokens.

Written to OUT_DIR: `probe.json`, one entry per model, written after each model, so a preempted job keeps the finished
ones and skips them on a rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("USE_HUB_KERNELS", "NO")
LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)


def ridge_fit(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, lambdas=LAMBDAS) -> dict:
    """Ridge on features standardised with x's statistics; the strength with the lowest MAE on (xv, yv) wins.
    Returns mean, scale, weights, bias, the chosen strength and every strength's validation MAE."""
    if len(x) == 0 or len(xv) == 0:
        raise ValueError("ridge_fit needs training and validation rows")
    for name, arr in (("x", x), ("y", y), ("xv", xv), ("yv", yv)):
        if not np.isfinite(arr).all():
            raise ValueError(f"ridge_fit: {name} holds {int((~np.isfinite(arr)).sum())} values that are not finite")
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z, zv = (x - mu) / sd, (xv - mu) / sd
    ym = float(y.mean())
    gram, rhs = z.T @ z, z.T @ (y - ym)
    errs, best = {}, None
    for lam in lambdas:
        w = np.linalg.solve(gram + lam * np.eye(z.shape[1]), rhs)
        errs[lam] = float(np.abs(zv @ w + ym - yv).mean())
        if best is None or errs[lam] < errs[best[0]]:
            best = (lam, w)
    return {"mu": mu, "sd": sd, "w": best[1], "b": ym, "lambda": best[0], "valid_mae": errs}


def ridge_predict(fit: dict, x: np.ndarray) -> np.ndarray:
    return ((x - fit["mu"]) / fit["sd"]) @ fit["w"] + fit["b"]


def features(model_id: str, imgs: list, batch: int, workers: int) -> np.ndarray:
    import torch
    from transformers import AutoModel

    import faceage_finetune as ft
    # float32 throughout: DINOv3 ViT-L and ViT-H+ overflow in float16 and give NaN features (job 6837058); the
    # 2080 Ti has no bfloat16
    enc = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32).cuda().eval()
    video = "vjepa" in model_id.lower()
    mean = torch.tensor(ft.MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(ft.STD, device="cuda").view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for x, _ in ft.loader(imgs, np.zeros(len(imgs)), False, batch, workers, 0):
            px = (x.cuda(non_blocking=True) - mean) / std
            if video:   # V-JEPA 2 reads clips in tubelets of 2 frames: the photo as a still 2-frame clip
                o = enc(pixel_values_videos=px.unsqueeze(1).repeat(1, 2, 1, 1, 1))
                f = o.last_hidden_state.mean(1)          # no class token: the mean of the patch tokens
            else:
                o = enc(pixel_values=px)
                f = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
            out.append(f.float().cpu().numpy())
    del enc
    torch.cuda.empty_cache()
    f = np.concatenate(out)
    if not np.isfinite(f).all():
        raise SystemExit(f"{model_id}: {int((~np.isfinite(f).all(1)).sum())} of {len(f)} faces gave features that are "
                         "not finite; nothing fitted")
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--appa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--sample", type=int, default=30000, help="training faces to fit on (held: a fifth of this)")
    ap.add_argument("--drop", type=Path)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    import torch
    torch.cuda.init()
    a.out.mkdir(parents=True, exist_ok=True)

    import faceage_finetune as ft
    import faceage_score as fs
    lab = pl.read_csv(a.train / "labels.csv")
    if a.drop:
        drop = {l.strip() for l in a.drop.read_text().splitlines() if l.strip() and not l.startswith("#")}
        unknown = drop - set(lab["id"].to_list())
        if unknown:
            raise SystemExit(f"--drop names {len(unknown)} ids not in labels.csv; nothing run")
        lab = lab.filter(~pl.col("id").is_in(drop))
    tr = lab.filter(pl.col("split") == "train").sample(n=a.sample, seed=a.seed)
    he = lab.filter(pl.col("split") == "held")
    he = he.sample(n=min(a.sample // 5, he.height), seed=a.seed)
    path = lambda d: [a.train / "img" / f"{i}.jpg" for i in d["id"]]
    vfaces, vd, _ = fs.load_appa(a.appa, 0, a.seed, split="valid")
    tfaces, td, _ = fs.load_appa(a.appa, 0, a.seed, split="test")
    vfaces, tfaces = fs.centre_crops(vfaces, 0.8), fs.centre_crops(tfaces, 0.8)
    y_tr, y_he = tr["age"].to_numpy(), he["age"].to_numpy()
    y_v, y_t = vd["age"].to_numpy(), td["age"].to_numpy()

    res_path = a.out / "probe.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    res["_data"] = {"train": str(a.train), "fit_faces": tr.height, "held_faces": he.height,
                    "fit_by_source": dict(sorted(tr.group_by("source").len().iter_rows())), "appa_crop": 0.8}
    for m in a.model:
        if m in res:
            print(f"{m}: done before, skipped", flush=True)
            continue
        t0 = time.time()
        f_tr, f_he = features(m, path(tr), a.batch, a.workers), features(m, path(he), a.batch, a.workers)
        f_v, f_t = features(m, vfaces, a.batch, 0), features(m, tfaces, a.batch, 0)
        fit = ridge_fit(f_tr, y_tr, f_he, y_he)
        res[m] = {"dim": int(f_tr.shape[1]), "lambda": fit["lambda"],
                  "held_mae_by_lambda": {str(k): round(v, 3) for k, v in fit["valid_mae"].items()},
                  "appa_valid": ft.score(ridge_predict(fit, f_v), y_v),
                  "appa_test": ft.score(ridge_predict(fit, f_t), y_t),
                  "minutes": round((time.time() - t0) / 60, 1)}
        print(m, json.dumps(res[m]), flush=True)
        res_path.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
