# /// script
# requires-python = ">=3.11"
# dependencies = ["onnxruntime", "numpy>=2.0", "pillow", "pandas>=2.2", "xlrd"]
# ///
"""Score an exported food model on a whole dataset it never trained on (the owner's major rule, CLAUDE.md §8).

    uv run --script scripts/score_food_onnx_unseen.py --model DIR/food_nutrition_dinov2.onnx --dfood DFOODTJ_F_NUTR_DIR \
        --out OUT_DIR

DFood-TJ (DFoodTJ-F-Nutr, V3 on Science Data Bank): 3,280 photos of Chinese dishes, `img/NNNNNN.png`, with
`truth/truth.xls` giving per photo carbohydrate, fat, protein (g) and calories (kcal); no weight. Every photo with a
truth row is prepared as the model card's example prepares one (short side 256, centre crop 224, RGB in [0, 1]) and
run through the ONNX file as it is; nothing is fitted on this data. Per output: the mean absolute error with a 95 %
interval over photos (2,000 draws), the error of guessing this dataset's own mean (a guess that knows the test set,
so a model beating it has learned something), the bias, and the median ratio of prediction to truth.

Written to OUT_DIR (new): `scores.json`, `predictions.csv`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ORDER = ["mass", "kcal", "carbs", "protein", "fat"]  # the model's output order
DFOOD = {"carbs": "Carbohydrate (g)", "fat": "Fat (g)", "protein": "Protein (g)", "kcal": "Calorie (kcal)"}


DINO_PREP = {"resize": 256, "crop": 224, "interpolation": "bicubic"}  # v1's, which has no preprocess.json


def prepare(path: Path, prep: dict = DINO_PREP) -> np.ndarray:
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


def summarise(pred: np.ndarray, truth: np.ndarray, seed: int = 7) -> dict:
    err = pred - truth
    rng = np.random.default_rng(seed)
    boot = [np.abs(err[rng.integers(0, len(err), len(err))]).mean() for _ in range(2000)]
    ok = truth > 0
    return {"n": int(len(err)), "mae": float(np.abs(err).mean()), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "own_mean_guess_mae": float(np.abs(truth - truth.mean()).mean()),
            "bias": float(err.mean()), "median_ratio": float(np.median(pred[ok] / truth[ok])) if ok.any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dfood", type=Path, required=True, help="the unzipped DFoodTJ-F-Nutr folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    import onnxruntime as ort
    import pandas as pd
    truth = pd.read_excel(args.dfood / "truth/truth.xls").dropna(subset=["Image ID"])
    truth["path"] = truth["Image ID"].astype(int).map(lambda i: args.dfood / "img" / f"{i:06d}.png")
    missing = int((~truth["path"].map(Path.is_file)).sum())
    truth = truth[truth["path"].map(Path.is_file)].reset_index(drop=True)
    session = ort.InferenceSession(str(args.model))
    sidecar = args.model.parent / "preprocess.json"
    prep = json.loads(sidecar.read_text()) if sidecar.is_file() else DINO_PREP
    print(f"preparation: {prep['resize']} px short side, {prep['crop']} px crop, {prep['interpolation']}"
          f"{'' if sidecar.is_file() else ' (no preprocess.json: DINOv2 v1 default)'}", flush=True)
    preds = []
    for k, p in enumerate(truth["path"]):
        preds.append(session.run(None, {"pixels": prepare(p, prep)[None]})[0][0])
        if k % 500 == 0:
            print(f"{k}/{len(truth)}", flush=True)
    pred = np.array(preds)
    scores = {"model": str(args.model), "dataset": "DFood-TJ F-Nutr (V3)", "photos": len(truth), "truth_rows_without_photo": missing}
    for t, col in DFOOD.items():
        scores[t] = summarise(pred[:, ORDER.index(t)], truth[col].to_numpy(dtype=float))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    out = truth[["Image ID"] + list(DFOOD.values())].copy()
    for k, t in enumerate(ORDER):
        out[f"pred_{t}"] = pred[:, k]
    out.to_csv(args.out / "predictions.csv", index=False)
    print(json.dumps({t: (round(scores[t]["mae"], 1), round(scores[t]["own_mean_guess_mae"], 1)) for t in DFOOD}))


if __name__ == "__main__":
    main()
