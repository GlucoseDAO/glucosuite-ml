# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "polars>=1.0", "pillow", "onnxruntime"]
# ///
"""Our face-age fine-tune (`faceage_finetune.py`'s ONNX) as a GlucoPhone `image` model, scored the way the app feeds it.

    uv run --script scripts/faceage_package_dinov3.py --run RUN_DIR --appa APPA_DIR --out OUT_DIR

RUN_DIR is a fine-tune's output (`faceage_dinov3.onnx`, `scores.json` with the centre crop chosen on APPA-REAL's
valid split). The app resizes a photo's short side and cuts the centre square; with `resize_short` = 224 / crop and
`crop` = 224 that square is the chosen centre share, so the manifest carries the crop and no code is needed in the app.

The exported file is scored on APPA-REAL's test split exactly as the app prepares a photo (bilinear resize, centre
crop, RGB in [0, 1]), beside the fine-tune's own score. The emulator's reference is a synthetic picture with no person
in it (`faceage_export_mivolo.synthetic_reference`). Written to OUT_DIR (new): the ONNX file, `anymodel.json`,
`reference.png`, `reference.json`, `scores.json`, `appa_test.csv` (id, age, prediction; no pixels).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import anymodel_error as ae  # noqa: E402
import faceage_score as fs  # noqa: E402

SIZE = 224


def app_pixels(img: Image.Image, resize_short: int, crop: int = SIZE) -> np.ndarray:
    """What GlucoPhone feeds an `image` model: short side to resize_short (bilinear), centre crop x crop, [0, 1]."""
    w, h = img.size
    s = resize_short / min(w, h)
    img = img.convert("RGB").resize((max(resize_short, round(w * s)), max(resize_short, round(h * s))),
                                    Image.Resampling.BILINEAR)
    w, h = img.size
    left, top = (w - crop) // 2, (h - crop) // 2
    img = img.crop((left, top, left + crop, top + crop))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def resize_for(share: float) -> int:
    """The short side that makes the app's centre 224 x 224 the chosen centre share of the photo."""
    if not 0.3 <= share <= 1.0:
        raise ValueError(f"crop share {share} outside 0.3..1")
    return round(SIZE / share)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--appa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="faceage_dinov3.onnx", help="the ONNX file's name in OUT_DIR")
    a = ap.parse_args()
    import onnxruntime as ort
    from faceage_export_mivolo import synthetic_reference

    run = json.loads((a.run / "scores.json").read_text())
    share = float(run["crop"]["chosen"])
    short = resize_for(share)
    a.out.mkdir(parents=True, exist_ok=False)
    onnx_path = a.out / a.name
    shutil.copyfile(a.run / "faceage_dinov3.onnx", onnx_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    run_one = lambda xs: sess.run(None, {"pixels": np.stack(xs)})[0].reshape(-1)

    faces, d, _ = fs.load_appa(a.appa, 0, 0)
    truth = d["age"].to_numpy()
    pred = np.concatenate([run_one([app_pixels(f, short) for f in chunk]) for chunk in fs.batches(faces, 64)])
    d.select("id", "age").with_columns(fs.pl.Series("onnx_app", pred)).write_csv(a.out / "appa_test.csv")

    ref = synthetic_reference()
    ref.save(a.out / "reference.png")
    ref_age = float(run_one([app_pixels(ref, short)])[0])
    (a.out / "reference.json").write_text(json.dumps({
        "file": "reference.png", "note": "a synthetic picture with no person in it; checks the pipeline, not age",
        "order": ["age_years"], "expected": [round(ref_age, 3)], "tolerance": [0.5]}, indent=1) + "\n")
    (a.out / "anymodel.json").write_text(json.dumps({
        "file": a.name, "task": "face-age", "licence": "other",
        "input": {"kind": "image", "tensor": "pixels", "resize_short": short, "crop": SIZE,
                  "interpolation": "bilinear", "range": "0..1", "camera": "front"},
        "output": {"kind": "values", "tensor": "age_years",
                   "values": ae.attach([{"name": "face_age", "unit": "years", "low": 0, "high": 100}],
                                       {"face_age": fs.measured_error(
                                           pred, truth, "APPA-REAL test faces, run as the app runs it")})}},
        indent=2) + "\n")
    scores = {"run": run.get("model"), "crop_share": share, "resize_short": short, "faces": int(len(truth)),
              "onnx_as_app": fs.score(pred, truth),
              "onnx_as_app_by_age": {f"{lo}-{hi - 1}": fs.score(pred[(truth >= lo) & (truth < hi)],
                                                                 truth[(truth >= lo) & (truth < hi)])
                                     for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 120))},
              "fine_tune_appa_test": run.get("appa_test"), "reference_age": round(ref_age, 3),
              "onnx_bytes": onnx_path.stat().st_size}
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps({k: scores[k] for k in ("onnx_as_app", "fine_tune_appa_test", "resize_short", "reference_age")},
                     indent=1))


if __name__ == "__main__":
    main()
