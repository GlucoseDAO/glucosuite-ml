# /// script
# requires-python = ">=3.11"
# dependencies = ["onnxruntime", "numpy>=2.0", "pillow", "torch>=2.5"]
# ///
"""How an exported food model scores when a photo is prepared the way glucowatch's phone app prepares it.

    uv run --script scripts/food_onnx_app_check.py --food FOOD_DIR --model DIR/food_nutrition*.onnx --out DIR

The app (glucowatch `docs/any-model.md`, "An ONNX model on the phone") resizes the short side with bilinear
interpolation and no antialiasing, then centre-crops; the model's own numbers come from PIL's resize (bicubic,
antialiased). Both are run on Nutrition5k's 60 test dishes and their mean absolute errors set side by side
(`app_check.json`), so the card can say what the app's resize costs. The reference pair the app checks itself
against is written from the app's preparation: `reference.png` (the first test dish, as stored) and
`reference.json` (the five values, in the model's output order, with a tolerance of 2 % of each value plus 0.5).

The app's resize is emulated with torch's `interpolate(mode="bilinear", antialias=False, align_corners=False)` on
the decoded photo, which is what a plain bilinear resampler computes; the app's decoder may also subsample very
large photos first, which this does not reproduce (Nutrition5k's photos are 640 x 480).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

ORDER = ["mass", "kcal", "carbs", "protein", "fat"]
TRUTH = {"mass": "true_mass_g", "kcal": "true_kcal", "carbs": "true_carbs_g", "protein": "true_protein_g", "fat": "true_fat_g"}
DINO_PREP = {"resize": 256, "crop": 224, "interpolation": "bicubic"}


def model_prepare(path: Path, prep: dict) -> np.ndarray:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = prep["resize"] / min(w, h)
    im = im.resize((round(w * s), round(h * s)), {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR}[prep["interpolation"]])
    w, h = im.size
    c = prep["crop"]
    left, top = (w - c) // 2, (h - c) // 2
    return (np.asarray(im.crop((left, top, left + c, top + c)), dtype=np.float32) / 255.0).transpose(2, 0, 1)


def app_prepare(path: Path, resize: int, crop: int) -> np.ndarray:
    import torch
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    h, w = x.shape[2:]
    s = resize / min(w, h)
    x = torch.nn.functional.interpolate(x, size=(round(h * s), round(w * s)), mode="bilinear", antialias=False, align_corners=False)
    h, w = x.shape[2:]
    top, left = (h - crop) // 2, (w - crop) // 2
    return x[0, :, top:top + crop, left:left + crop].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="where app_check.json and the reference pair go (new files)")
    args = parser.parse_args()
    for name in ("app_check.json", "reference.json", "reference.png"):
        if (args.out / name).exists():
            raise SystemExit(f"{args.out / name} exists: never over one a run reads")
    import onnxruntime as ort
    sidecar = args.model.parent / "preprocess.json"
    prep = json.loads(sidecar.read_text()) if sidecar.is_file() else DINO_PREP
    session = ort.InferenceSession(str(args.model))
    test = sorted({r["dish"]: r for r in csv.DictReader((args.food / "nutrition5k/estimates.csv").open())}.values(), key=lambda r: r["dish"])
    paths = [args.food / "nutrition5k/img" / r["dish"] / "rgb.png" for r in test]
    truth = np.array([[float(r[TRUTH[t]]) for t in ORDER] for r in test])
    run = lambda x: session.run(None, {"pixels": x[None]})[0][0]
    card = np.array([run(model_prepare(p, prep)) for p in paths])
    app = np.array([run(app_prepare(p, prep["resize"], prep["crop"])) for p in paths])
    out = {"model": str(args.model), "test": "Nutrition5k, 60 held-out dishes", "card_preparation": prep,
           "app_preparation": {"resize_short": prep["resize"], "crop": prep["crop"], "interpolation": "bilinear, no antialiasing"}}
    for k, t in enumerate(ORDER):
        out[t] = {"mae_card": float(np.abs(card[:, k] - truth[:, k]).mean()), "mae_app": float(np.abs(app[:, k] - truth[:, k]).mean()),
                  "mean_abs_shift": float(np.abs(app[:, k] - card[:, k]).mean())}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "app_check.json").write_text(json.dumps(out, indent=1) + "\n")
    shutil.copyfile(paths[0], args.out / "reference.png")
    ref = app[0]
    (args.out / "reference.json").write_text(json.dumps({
        "photo": "reference.png", "preparation": out["app_preparation"], "order": ORDER,
        "expected": [round(float(v), 3) for v in ref], "tolerance": [round(0.02 * abs(float(v)) + 0.5, 3) for v in ref],
        "truth": [float(v) for v in truth[0]]}, indent=1) + "\n")
    print(json.dumps({t: (round(out[t]["mae_card"], 1), round(out[t]["mae_app"], 1)) for t in ORDER}))


if __name__ == "__main__":
    main()
