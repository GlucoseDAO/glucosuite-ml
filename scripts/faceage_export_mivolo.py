# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "polars>=1.0", "pillow", "torch", "transformers>=4.45,<5", "timm>=0.9,<1.0",
#                 "huggingface_hub", "opencv-python-headless", "scipy", "onnx", "onnxruntime", "onnxscript"]
# ///
"""MiVOLO v2's face-only age as one ONNX file for GlucoPhone's photo input, scored on APPA-REAL as the app feeds it.

    uv run --script scripts/faceage_export_mivolo.py --appa APPA_DIR --out OUT_DIR

MiVOLO v2 (iitolstykh/mivolo_v2 at a pinned revision, CC BY-NC 4.0) is loaded as `faceage_score.py` loads it (its
source on the path, timm 0.9 shims). The graph takes `pixels` [N, 3, 384, 384] RGB in [0, 1], the app's `image` input
after its own resize (short side 384) and centre crop; inside it normalises as MiVOLO's processor does and feeds the
blank body image MiVOLO uses when only a face is given. It returns `age_years` [N, 1].

The app centre-crops where MiVOLO's processor letterboxes, so the exported file is scored the app's way: each APPA-REAL
test face cut to the centre share chosen for MiVOLO on the valid split (0.65), short side to 384, centre 384. Beside it,
the torch model through MiVOLO's own processor on the same crops, to show what the app's preparation costs.

The reference for the emulator is a synthetic picture, never a person's face: `reference.png` and `reference.json`
(the expected age with a tolerance). Written to OUT_DIR (new): `faceage_mivolo.onnx`, `anymodel.json`,
`reference.png`, `reference.json`, `scores.json`, `appa_test.csv` (id, age, predictions; no pixels).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import anymodel_error as ae  # noqa: E402
import faceage_score as fs  # noqa: E402
from onnx_export import export as export_onnx  # noqa: E402

SIZE, CROP = 384, 0.65
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def app_pixels(img: Image.Image) -> np.ndarray:
    """What GlucoPhone feeds an `image` model: short side to SIZE (bilinear), centre SIZE x SIZE, RGB in [0, 1]."""
    w, h = img.size
    s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.Resampling.BILINEAR)
    w, h = img.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def fold_as_conv_transpose(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """torch.nn.functional.fold written as a grouped transposed convolution with one-hot weights. The same sums,
    but standard ONNX operators: the exporter's Col2Im translation fails on VOLO's outlook attention (job 6825040)."""
    import torch
    pair = lambda v: (v, v) if isinstance(v, int) else tuple(v)
    (kh, kw), (ph, pw), (sh, sw), (dh, dw) = pair(kernel_size), pair(padding), pair(stride), pair(dilation)
    if (dh, dw) != (1, 1):
        raise ValueError("fold_as_conv_transpose: dilation other than 1 is not written")
    H, W = pair(output_size)
    ckk = int(input.shape[1])  # fixed per layer: a plain number, so the weights below export as a constant
    kk = kh * kw
    c = ckk // kk
    ho, wo = (int(H) + 2 * ph - kh) // sh + 1, (int(W) + 2 * pw - kw) // sw + 1
    x = input.reshape(-1, ckk, ho, wo)
    weight = torch.eye(kk, dtype=input.dtype, device=input.device).reshape(kk, 1, kh, kw).repeat(c, 1, 1, 1)
    oh = int(H) - ((ho - 1) * sh - 2 * ph + kh)
    ow = int(W) - ((wo - 1) * sw - 2 * pw + kw)
    return torch.nn.functional.conv_transpose2d(x, weight, stride=(sh, sw), padding=(ph, pw), groups=c,
                                                output_padding=(oh, ow))


def check_fold() -> float:
    """The largest difference between the real fold and the rewrite, on VOLO-shaped random input."""
    import torch
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for c, H, k, p, s in ((192, 48, 3, 1, 2), (192, 48, 3, 1, 1), (4, 7, 3, 1, 2)):
        L = ((H + 2 * p - k) // s + 1) ** 2
        x = torch.randn(2, c * k * k, L, generator=g)
        a = torch.nn.functional.fold(x, (H, H), k, padding=p, stride=s)
        b = fold_as_conv_transpose(x, (H, H), k, padding=p, stride=s)
        worst = max(worst, float((a - b).abs().max()))
    return worst


def synthetic_reference() -> Image.Image:
    """A fixed picture with no person in it: smooth colour gradients and two discs, the same on every run."""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE
    r = 0.55 + 0.35 * np.sin(3 * x + 1.0)
    g = 0.45 + 0.30 * np.cos(2 * y + 0.5)
    b = 0.40 + 0.25 * np.sin(2 * (x + y))
    for cx, cy in ((0.35, 0.40), (0.65, 0.40)):
        m = (x - cx) ** 2 + (y - cy) ** 2 < 0.004
        r[m], g[m], b[m] = 0.15, 0.12, 0.10
    arr = (np.clip(np.stack([r, g, b], -1), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--appa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    fs.mivolo_on_path(a.out)
    rev = fs.REV["iitolstykh/mivolo_v2"]
    model = AutoModelForImageClassification.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True,
                                                            revision=rev, torch_dtype=torch.float32).eval()
    proc = AutoImageProcessor.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True, revision=rev)
    blank = proc(images=[None])["pixel_values"].to(torch.float32)  # MiVOLO's own "no body" input

    class FaceAge(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
            self.register_buffer("body", blank)

        def forward(self, pixels):
            x = (pixels - self.mean) / self.std
            body = self.body.expand(x.shape[0], -1, -1, -1)
            return self.m(faces_input=x, body_input=body).age_output.reshape(-1, 1)

    net = FaceAge().eval()
    gap = check_fold()
    if gap > 1e-4:
        raise SystemExit(f"fold rewrite differs from torch's fold by {gap}")
    with torch.no_grad():
        probe = torch.rand(2, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(1))
        before = net(probe)
        torch.nn.functional.fold = fold_as_conv_transpose
        after = net(probe)
    if float((before - after).abs().max()) > 1e-3:
        raise SystemExit(f"MiVOLO with the fold rewrite differs by {float((before - after).abs().max())} years")
    onnx_path = a.out / "faceage_mivolo.onnx"
    # Opset 18 either way: VOLO's outlook attention needs Col2Im (Fold), which arrives at 18, and 18 is also what
    # the torch.export exporter emits without down-converting. `export_onnx` checks the written file against the
    # module before it returns, so a silent mismatch cannot reach the app. The answer is an age in years, so a
    # hundredth of a year is the tolerance: far below the model's own error of about 4.6 years, and below the
    # 0.05 the reference picture is already checked to.
    # Two faces in the example, not one: with a single face the written graph came out with its batch axis
    # pinned to 1 (job 7033893), which the app would meet as a model that takes one picture and refuses two.
    report = export_onnx(net, torch.rand(2, 3, SIZE, SIZE), onnx_path, input_names=["pixels"],
                         output_names=["age_years"], dynamic={"pixels": {0: "N"}}, opset=18, atol=0.01)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))

    faces, d, guess = fs.load_appa(a.appa, 0, 7, split="test")
    crops = fs.centre_crops(faces, CROP)
    onnx_pred, torch_proc = [], []
    for i in range(0, len(crops), 32):
        b = crops[i:i + 32]
        x = np.stack([app_pixels(f) for f in b])
        onnx_pred += sess.run(None, {"pixels": x})[0].reshape(-1).tolist()
        bgr = [np.array(f)[:, :, ::-1].copy() for f in b]
        with torch.inference_mode():
            fx = proc(images=bgr)["pixel_values"].to(torch.float32)
            torch_proc += model(faces_input=fx, body_input=blank.expand(len(b), -1, -1, -1)).age_output.reshape(-1).tolist()
    onnx_pred, torch_proc = np.array(onnx_pred), np.array(torch_proc)
    truth = d["age"].to_numpy()
    d.with_columns(pl.Series("onnx_app", onnx_pred), pl.Series("torch_processor", torch_proc)).select(
        "id", "age", "onnx_app", "torch_processor").write_csv(a.out / "appa_test.csv")

    ref = synthetic_reference()
    ref.save(a.out / "reference.png")
    ref_age = float(sess.run(None, {"pixels": app_pixels(ref)[None]})[0].reshape(-1)[0])
    with torch.no_grad():
        t_age = float(net(torch.tensor(app_pixels(ref)[None])).reshape(-1)[0])
    if abs(ref_age - t_age) > 0.05:
        raise SystemExit(f"ONNX and torch disagree on the reference: {ref_age} against {t_age}")
    (a.out / "reference.json").write_text(json.dumps({
        "file": "reference.png", "note": "a synthetic picture with no person in it; checks the pipeline, not age",
        "order": ["age_years"], "expected": [round(ref_age, 3)], "tolerance": [0.5]}, indent=1) + "\n")
    (a.out / "anymodel.json").write_text(json.dumps({
        "file": "faceage_mivolo.onnx", "task": "face-age", "licence": "CC-BY-NC-4.0",
        "input": {"kind": "image", "tensor": "pixels", "resize_short": SIZE, "crop": SIZE,
                  "interpolation": "bilinear", "range": "0..1", "camera": "front"},
        "output": {"kind": "values", "tensor": "age_years",
                   "values": ae.attach([{"name": "face_age", "unit": "years", "low": 0, "high": 100}],
                                       {"face_age": fs.measured_error(
                                           onnx_pred, truth, "APPA-REAL test faces, run as the app runs it")})}},
        indent=2) + "\n")
    scores = {"revision": rev, "crop": CROP, "faces": int(len(truth)),
              "onnx_as_app": fs.score(onnx_pred, truth), "torch_with_processor": fs.score(torch_proc, truth),
              "onnx_as_app_by_age": {f"{lo}-{hi - 1}": fs.score(onnx_pred[(truth >= lo) & (truth < hi)],
                                                                 truth[(truth >= lo) & (truth < hi)])
                                     for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 120))},
              "reference_age": round(ref_age, 3), "fold_rewrite_max_gap": gap, "onnx_bytes": onnx_path.stat().st_size,
              "export": report}
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps({k: scores[k] for k in ("onnx_as_app", "torch_with_processor", "onnx_bytes")}, indent=1))


if __name__ == "__main__":
    main()
