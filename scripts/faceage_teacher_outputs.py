# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.56", "pillow", "polars>=1.0", "numpy>=1.26,<2",
#                 "opencv-python-headless"]
# ///
"""Run a fine-tuned face-age teacher over every training face, for students to learn from (distillation).

    uv run --script scripts/faceage_teacher_outputs.py --ckpt RUN/ckpt.pt --model MODEL_ID --out OUT_DIR \
        --train DIR [--train DIR ...] [--drop FILE ...]

Each `--train DIR` is `faceage_prepare.py`'s output (`img/<id>.jpg`, `labels.csv`). A face listed in several
directories is taken once, from the first that lists it, and must carry the same age and split in each; faces named
in any `--drop` file are left out. The teacher sees each face once, as `faceage_finetune.py` scores it (resize to
224, centre crop), in float32 or float16 as `--precision` says.

Written to OUT_DIR:
- `outputs.csv`: id, source, age, split, train_dir, in_teacher_train, teacher_age, one row per face in a stable order
  (by id);
- `features.npz`: `feat` [N, D] float16, the pooled encoder output the teacher's head reads, rows in the same order,
  and `id` to check that order;
- `summary.json`: faces by source, the teacher's MAE against the labels on the rows it trained on and on the rest.

`in_teacher_train` is true for faces the teacher trained on (named by `--teacher-train`, its `labels.csv` rows with
split train minus its `--teacher-drop`), so a student's held score can be read on faces the teacher never saw.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("USE_HUB_KERNELS", "NO")


def read_ids(paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths:
        out |= {l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")}
    return out


def merge_labels(dirs: list[Path], drop: set[str]) -> pl.DataFrame:
    """One row per face id over several prepared directories, first directory wins; refuses a conflicting label."""
    frames = [pl.read_csv(d / "labels.csv").select("id", "source", "age", "split").with_columns(
        pl.lit(str(d)).alias("train_dir"), pl.lit(k).alias("_order")) for k, d in enumerate(dirs)]
    allrows = pl.concat(frames)
    clash = (allrows.group_by("id").agg(pl.col("age").n_unique().alias("na"), pl.col("split").n_unique().alias("ns"))
             .filter((pl.col("na") > 1) | (pl.col("ns") > 1)))
    if clash.height:
        raise SystemExit(f"{clash.height} faces carry different ages or splits across --train dirs, "
                         f"e.g. {clash['id'].head(3).to_list()}; nothing written")
    unknown = drop - set(allrows["id"].to_list())
    if unknown:
        raise SystemExit(f"--drop names {len(unknown)} ids in no --train dir, e.g. {sorted(unknown)[:3]}; nothing written")
    return (allrows.sort("_order").unique("id", keep="first").filter(~pl.col("id").is_in(drop))
            .drop("_order").sort("id"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--model", required=True, help="the encoder id the checkpoint was trained from")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=Path, action="append", required=True)
    ap.add_argument("--drop", type=Path, action="append", default=[])
    ap.add_argument("--teacher-train", type=Path, required=True, help="the --train dir the teacher was trained on")
    ap.add_argument("--teacher-drop", type=Path, help="the --drop file the teacher was trained with")
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    lab = merge_labels(a.train, read_ids(a.drop))
    tt = pl.read_csv(a.teacher_train / "labels.csv").filter(pl.col("split") == "train")
    tt_ids = set(tt["id"].to_list()) - (read_ids([a.teacher_drop]) if a.teacher_drop else set())
    lab = lab.with_columns(pl.col("id").is_in(tt_ids).alias("in_teacher_train"))
    print(f"{lab.height} faces from {len(a.train)} dirs; {int(lab['in_teacher_train'].sum())} the teacher trained on",
          flush=True)

    import torch
    from faceage_finetune import Net, loader
    torch.cuda.init()
    net = Net.build(a.model).cuda()
    state = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    net.load_state_dict(state["net"])
    net.eval()
    feats: list[np.ndarray] = []
    net.head.register_forward_hook(lambda m, inp, out: feats.append(inp[0].float().cpu().numpy().astype(np.float16)))
    paths = [Path(d) / "img" / f"{i}.jpg" for d, i in zip(lab["train_dir"], lab["id"])]
    preds = []
    half = a.precision == "fp16"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
        for k, (x, _) in enumerate(loader(paths, np.zeros(len(paths)), False, a.batch, a.workers, 0), 1):
            preds.append(net(x.cuda(non_blocking=True)).float().cpu().numpy()[:, 0])
            if k % 500 == 0:
                print(f"batch {k}/{-(-len(paths) // a.batch)}", flush=True)
    pred, feat = np.concatenate(preds), np.concatenate(feats)
    if len(pred) != lab.height or len(feat) != lab.height:
        raise SystemExit(f"{len(pred)} predictions and {len(feat)} features for {lab.height} faces; nothing written")
    if not (np.isfinite(pred).all() and np.isfinite(feat).all()):
        raise SystemExit("non-finite teacher outputs; try --precision fp32; nothing written")

    a.out.mkdir(parents=True, exist_ok=True)
    lab = lab.with_columns(pl.Series("teacher_age", pred.round(3)))
    lab.write_csv(a.out / "outputs.csv")
    np.savez(a.out / "features.npz", feat=feat, id=np.array(lab["id"].to_list()))
    err = (lab["teacher_age"] - lab["age"]).abs()
    m = lab["in_teacher_train"].to_numpy()
    summary = {"ckpt": str(a.ckpt), "model": a.model, "precision": a.precision, "faces": lab.height,
               "feature_dim": int(feat.shape[1]), "by_source": dict(lab.group_by("source").len().sort("source").iter_rows()),
               "mae_teacher_trained_on": round(float(err.filter(m).mean()), 3),
               "mae_not_trained_on": round(float(err.filter(~m).mean()), 3),
               "mae_not_trained_on_by_source": {s: round(float(err.filter((~m) & (lab["source"] == s).to_numpy()).mean()), 3)
                                                for s in sorted(lab.filter(~pl.col("in_teacher_train"))["source"].unique())}}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
