# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "pillow", "polars>=1.20", "fastexcel", "numpy>=2.0",
#                 "scikit-learn>=1.10", "onnx", "onnxruntime", "onnxscript", "timm>=1.0.20"]
# ///
"""One ONNX file that turns a food photo into grams and macros: DINOv2-base plus ridge heads (RM13, for the Hub).

    uv run --script scripts/export_food_onnx.py --food FOOD_DIR --emb EMB_DIR/embeddings.parquet --out OUT_DIR

The heads are `food_encoder_heads.py`'s ridge heads, on the cached DINOv2-base embeddings, trained with `--pool n5k` on
Nutrition5k's training photos only (its licence, CC BY 4.0, allows sharing: v1), or with `--pool all` on every labelled
training photo of every dataset the embeddings hold (non-commercial sets included, so CC BY-NC: v2; each head where
its target is known, FPB giving mass only), each penalty chosen
by 5-fold cross-validation grouped by dish. Their standardisation is folded into the weights, and the whole chain
(normalise, DINOv2-base, class token and mean patch, the five heads, clip at 0) is exported as one graph.

Input `pixels`: float32 [N, 3, 224, 224], RGB in [0, 1], the photo resized so its short side is 256 and centre-cropped
to 224 (DINOv2's own preprocessing). Output `nutrition`: float32 [N, 5], mass g, kcal, carbs g, protein g, fat g.

The file is checked, not trusted: it is run with onnxruntime on Nutrition5k's 60 test dishes, prepared the same way,
and its mean absolute errors (with the mean guess beside them) are what the card reports. Written to OUT_DIR (new):
`food_nutrition_dinov2.onnx`, `heads.json` (weights, penalties), `scores.json`, `example.py`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_heads import TARGETS, fit_ridge, labels  # noqa: E402
from onnx_export import export as export_onnx  # noqa: E402

MODELS = ("facebook/dinov2-small", "facebook/dinov2-base", "timm/vit_pe_core_large_patch14_336.fb")  # read from the embeddings
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DINO_PREP = {"resize": 256, "crop": 224, "interpolation": "bicubic", "mean": MEAN, "std": STD}  # DINOv2's processor
EXAMPLE = '''# Food photo -> grams and macros, with onnxruntime (pip install onnxruntime pillow numpy)
import glob, json, numpy as np, onnxruntime as ort
from PIL import Image

P = json.load(open("preprocess.json"))  # resize, crop, interpolation: how this model wants a photo

def prepare(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = P["resize"] / min(w, h)
    im = im.resize((round(w * s), round(h * s)), {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR}[P["interpolation"]])
    w, h = im.size; c = P["crop"]; l, t = (w - c) // 2, (h - c) // 2
    im = im.crop((l, t, l + c, t + c))
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]

session = ort.InferenceSession(glob.glob("food_nutrition*.onnx")[0])
mass, kcal, carbs, protein, fat = session.run(None, {"pixels": prepare("meal.jpg")})[0][0]
print(f"{mass:.0f} g, {kcal:.0f} kcal, carbs {carbs:.0f} g, protein {protein:.0f} g, fat {fat:.0f} g")
'''


def prepare(path: Path, prep: dict = DINO_PREP) -> np.ndarray:
    """Short side to prep["resize"], centre crop prep["crop"], RGB in [0, 1], CHW (normalisation is in the graph)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = prep["resize"] / min(w, h)
    im = im.resize((round(w * s), round(h * s)), {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR}[prep["interpolation"]])
    w, h = im.size
    c = prep["crop"]
    left, top = (w - c) // 2, (h - c) // 2
    im = im.crop((left, top, left + c, top + c))
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True, help="a food_encoder_embed.py build of facebook/dinov2-base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool", choices=["n5k", "all"], default="n5k",
                        help="n5k: Nutrition5k training photos only (CC BY 4.0, v1); all: every labelled training photo of "
                             "every dataset in the embeddings (non-commercial sets included, v2)")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    manifest = json.loads((args.emb.parent / "manifest.json").read_text())
    if manifest["model"] not in MODELS or manifest["pooling"] not in ("cls+mean", "timm cls+mean after 1 prefix tokens"):
        raise SystemExit(f"{args.emb} is {manifest['model']} / {manifest['pooling']}, not one of {MODELS} with cls+mean")
    MODEL = manifest["model"]
    import torch
    from transformers import AutoModel
    use_timm = MODEL.startswith("timm/")
    if use_timm:
        import math
        import timm
        encoder = timm.create_model("hf-hub:" + MODEL, pretrained=True).eval()
        cfg = timm.data.resolve_data_config({}, model=encoder)
        side = cfg["input_size"][1]
        prep = {"resize": math.floor(side / cfg["crop_pct"]), "crop": side, "interpolation": cfg["interpolation"],
                "mean": list(cfg["mean"]), "std": list(cfg["std"])}  # what timm's eval transform does
        prefix = encoder.num_prefix_tokens
    else:
        encoder = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()
        prep, prefix = DINO_PREP, 1
    emb = pl.read_parquet(args.emb)
    lab = labels(args.food, emb)
    tr = (lab["set"] == "n5k_train").to_numpy() if args.pool == "n5k" else lab["set"].str.ends_with("_train").to_numpy()
    x = emb.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)[tr]
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1.0
    xs = (x - mu) / sd
    weights, biases, alphas = [], [], {}
    counts = {}
    for t in TARGETS:
        known = lab[t].is_not_null().to_numpy()[tr]  # FPB has mass only: each head trains where its target is known
        y = lab[t].to_numpy()[tr][known].astype(float)
        model, alphas[t] = fit_ridge(xs[known], y, lab["group"].to_numpy()[tr][known])
        counts[t] = int(known.sum())
        w = model.coef_ / sd  # fold the standardisation into the weights
        weights.append(w)
        biases.append(model.intercept_ - float((model.coef_ * mu / sd).sum()))
    w_mat, b_vec = np.stack(weights), np.array(biases)

    class Chain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = encoder
            self.head = torch.nn.Linear(w_mat.shape[1], len(TARGETS))
            self.head.weight.data = torch.tensor(w_mat, dtype=torch.float32)
            self.head.bias.data = torch.tensor(b_vec, dtype=torch.float32)
            self.register_buffer("mean", torch.tensor(prep["mean"]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(prep["std"]).view(1, 3, 1, 1))

        def forward(self, pixels):
            x = (pixels - self.mean) / self.std
            h = self.enc.forward_features(x) if use_timm else self.enc(pixel_values=x).last_hidden_state
            return torch.clamp(self.head(torch.cat([h[:, 0], h[:, prefix:].mean(1)], dim=1)), min=0.0)

    chain = Chain().eval()
    args.out.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out / ("food_nutrition_dinov2.onnx" if not use_timm else "food_nutrition.onnx")
    (args.out / "preprocess.json").write_text(json.dumps({**prep, "range": "RGB in [0, 1], NCHW; normalisation is in the graph"}, indent=1) + "\n")
    # Two photos in the example, not one: the torch.export exporter treats a size-one axis as a constant, and
    # the written graph then takes one photo and refuses a second (seen on the face-age export, job 7033893).
    export_report = export_onnx(chain, torch.rand(2, 3, prep["crop"], prep["crop"]), onnx_path,
                                input_names=["pixels"], output_names=["nutrition"], dynamic={"pixels": {0: "n"}})
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path))
    test = sorted({r["dish"]: r for r in csv.DictReader((args.food / "nutrition5k/estimates.csv").open())}.values(),
                  key=lambda r: r["dish"])
    names = {"mass": "true_mass_g", "kcal": "true_kcal", "carbs": "true_carbs_g", "protein": "true_protein_g", "fat": "true_fat_g"}
    pred = np.concatenate([session.run(None, {"pixels": prepare(args.food / "nutrition5k/img" / r["dish"] / "rgb.png", prep)[None]})[0]
                           for r in test])
    truth = np.array([[float(r[names[t]]) for t in TARGETS] for r in test])
    train_mean = np.array([np.nanmean(lab[t].to_numpy()[tr].astype(float)) for t in TARGETS])
    scores = {t: {"mae": float(np.abs(pred[:, k] - truth[:, k]).mean()), "mean_guess_mae": float(np.abs(train_mean[k] - truth[:, k]).mean())}
              for k, t in enumerate(TARGETS)}
    scores["test"] = "Nutrition5k, 60 held-out dishes (overhead photo), prepared as example.py prepares a photo"
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    (args.out / "heads.json").write_text(json.dumps({"targets": TARGETS, "alphas": alphas, "pool": args.pool, "trained_on": counts,
                                                     "sets": sorted(set(lab["set"].to_numpy()[tr].tolist())),
                                                     "encoder": MODEL, "pooling": "class token and mean patch token"}, indent=1) + "\n")
    (args.out / "example.py").write_text(EXAMPLE)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({"code": f"scripts/export_food_onnx.py at {commit}", "emb": str(args.emb),
                                                        "onnx_bytes": onnx_path.stat().st_size,
                                                        "export": export_report}, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
