# /// script
# requires-python = ">=3.11"
# dependencies = ["onnx", "onnxruntime", "numpy>=2.0", "pillow"]
# ///
"""An int8 copy of an exported food model, for the phone's 128 MiB bundle limit, re-scored as the original was.

    uv run --script scripts/quantize_food_onnx.py --food FOOD_DIR --model DIR/food_nutrition_dinov2.onnx

Dynamic int8 quantisation of the encoder's weights (onnxruntime's `quantize_dynamic`, MatMul only); the heads (Gemm)
and activations stay float. The copy is written beside the original as `food_nutrition_dinov2_int8.onnx` and run on the same 60
Nutrition5k test dishes, prepared as `export_food_onnx.py` prepares them; its errors and their difference from the
original's go into `scores_int8.json`. A copy whose errors grow by more than 10 % on any output is still written, and
the file says so: the card decides.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np



def prepare(path: Path) -> np.ndarray:
    """As export_food_onnx.py and the card's example: short side 256, centre crop 224, RGB in [0, 1], CHW."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    im = im.crop((left, top, left + 224, top + 224))
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)

TARGETS = ["mass", "kcal", "carbs", "protein", "fat"]
TRUTH = {"mass": "true_mass_g", "kcal": "true_kcal", "carbs": "true_carbs_g", "protein": "true_protein_g", "fat": "true_fat_g"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    out = args.model.with_name(args.model.stem + "_int8.onnx")
    if out.exists():
        raise SystemExit(f"{out} exists: never over one a run reads")
    import onnx
    graph = onnx.load(str(args.model), load_external_data=False).graph
    # the heads (Gemm) stay float. Per-tensor int8 of the encoder alone was 167 % to 768 % worse (two runs, the head
    # quantised or not, identical): the ridge heads magnify small shifts of the embedding. One scale per output
    # channel is the usual cure for ViT weights.
    head = [n.name for n in graph.node if n.op_type == "Gemm"]
    quantize_dynamic(str(args.model), str(out), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                     nodes_to_exclude=head, per_channel=True)
    test = sorted({r["dish"]: r for r in csv.DictReader((args.food / "nutrition5k/estimates.csv").open())}.values(), key=lambda r: r["dish"])
    x = np.stack([prepare(args.food / "nutrition5k/img" / r["dish"] / "rgb.png") for r in test])
    truth = np.array([[float(r[TRUTH[t]]) for t in TARGETS] for r in test])
    got = {}
    for name, path in (("float32", args.model), ("int8", out)):
        session = ort.InferenceSession(str(path))
        pred = np.concatenate([session.run(None, {"pixels": x[i:i + 1]})[0] for i in range(len(x))])
        got[name] = np.abs(pred - truth).mean(0)
    scores = {t: {"mae_int8": float(got["int8"][k]), "mae_float32": float(got["float32"][k]),
                  "change_pct": float(100 * (got["int8"][k] / got["float32"][k] - 1))} for k, t in enumerate(TARGETS)}
    scores["bytes"] = {"float32": args.model.stat().st_size, "int8": out.stat().st_size}
    scores["worse_than_10pct"] = [t for t in TARGETS if scores[t]["change_pct"] > 10]
    (args.model.parent / "scores_int8.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
