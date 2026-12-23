# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "polars>=1.0", "pillow", "torch", "transformers>=4.45,<5", "timm>=0.9,<1.0", "huggingface_hub", "opencv-python-headless", "pyarrow", "scipy", "onnxruntime", "tensorflow-cpu>=2.16,<2.18", "tf-keras>=2.16,<2.18"]
# ///
"""How old does a face look: four Hub age models scored against real age on face photos.

    uv run --script scripts/faceage_score.py --set appa --data APPA_DIR --out OUT_DIR [--models ...] [--limit N]
    uv run --script scripts/faceage_score.py --set utk --data UTK_DIR --out OUT_DIR --limit 3000

Sets:
- appa: APPA-REAL (Agustsson et al. 2017, https://chalearnlap.cvc.uab.cat/dataset/26/description/), the test split,
  using the dataset's own face crops (`*.jpg_face.jpg`); truth is the real age, and the apparent age (the mean of
  many people's guesses) is reported beside it. None of the four models lists APPA-REAL in its training data.
- utk: UTKFace (the Hub copy nu-delta/utkface, aligned 200 x 200 faces), a seeded random sample of --limit faces.
  FAHR-FaceAge trained on UTK; its UTK number is flagged as seen.
- agedb: AgeDB's faces as `faceage_prepare.py` wrote them (DATA is its output: `labels.csv` rows of source agedb,
  `img/<id>.jpg`), the fresh confirmation set our fine-tunes leave out from round 2 on. MiVOLO's training data
  (IMDB-clean, LAGENDA) does not list AgeDB; the guess is the mean age of the other sources in `labels.csv`.

Models, each pinned to a Hub revision (remote code runs only pinned):
- fahr: FAHR-FaceAge (fridolin22/FAHR-Face, CC BY-NC-SA 4.0), ViT on 112 x 112 crops; its age head's code comes from
  AIM-Harvard/FAHR-Face at a pinned commit;
- mivolo: MiVOLO v2 (iitolstykh/mivolo_v2, CC BY-NC 4.0), face crop only, no body;
- clientscan: FaceAge ClientScan (TrungTran/faceage_ClientScan, Apache-2.0), DINOv3-L with CORAL;
- vitage: nateraw/vit-age-classifier, nine age bands; the age is the probability-weighted band middle;
- faceage: the original FaceAge (Bizzo et al., Lancet Digital Health 2025; AIM-Harvard/FaceAge, release v1
  `faceage_model.h5`, no licence stated, open by the owner's rule), Keras on 160 x 160 crops standardised per image
  as its `predict_folder_demo.py` does. Its own examples are UTKFace faces, so its UTK number is flagged as seen.
- ours: our exported fine-tunes, `--ours NAME=PATH.onnx` (repeatable): `pixels` [N, 3, 224, 224] RGB in [0, 1], the
  face resized to 224 on its short side and centre-cropped, as `faceage_finetune.py` scores it.
`--crop MODEL=SHARE` (repeatable) fixes a model's centre crop, e.g. the share chosen earlier on APPA-REAL's valid split.
And guess: the mean real age of the set's training split (appa) or of the faces not sampled (utk).

Reported per model: mean absolute error against real age with a 95 % bootstrap interval, the share within 5 years,
the mean signed error (positive: the face is judged older), Pearson r, the same by age group, and for appa the error
against apparent age. Written to OUT_DIR (new): `faces.csv` (one row per face: id, real age, every prediction; no
pixels), `scores.json`.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

REV = {
    "fridolin22/FAHR-Face": "a247b26e2dc5d7e08f935dad453b8abf1b34ab74",
    "iitolstykh/mivolo_v2": "e8bdd8aec21ae468cbfe73b41f52550105ad8fbf",
    "TrungTran/faceage_ClientScan": "c4ddbc4a71c25ba75d6d31766723f2c843bec197",
    "nateraw/vit-age-classifier": "4b5acc345d9692c3ff4f45d250531afd3a3da0ef",
}
FACEAGE_H5 = "https://github.com/AIM-Harvard/FaceAge/releases/download/v1/faceage_model.h5"
FAHR_CODE = ("https://raw.githubusercontent.com/AIM-Harvard/FAHR-Face/"
             "a49cb07f3e15858eab5024b00e1796a8b3cfef9e/ViTForAgeEstimation.py")
VIT_BANDS = np.array([1.0, 6.0, 14.5, 24.5, 34.5, 44.5, 54.5, 64.5, 77.0])
GROUPS = [(0, 20), (20, 40), (40, 60), (60, 120)]


def load_appa(root: Path, limit: int, seed: int, split: str = "test") -> tuple[list, pl.DataFrame, float]:
    base = next(p for p in [root / "appa-real-release", root] if (p / "gt_avg_test.csv").exists())
    test = pl.read_csv(base / f"gt_avg_{split}.csv")
    train = pl.read_csv(base / "gt_avg_train.csv")
    if limit:
        test = test.sample(n=min(limit, test.height), seed=seed)
    faces, keep = [], []
    for name in test["file_name"].to_list():
        p = base / split / f"{name}_face.jpg"
        if p.exists():
            faces.append(Image.open(p).convert("RGB"))
            keep.append(name)
    if len(keep) < test.height:
        print(f"appa: {test.height - len(keep)} face crops missing, left out", file=sys.stderr)
    test = test.filter(pl.col("file_name").is_in(keep))
    d = test.select(pl.col("file_name").alias("id"), pl.col("real_age").cast(pl.Float64).alias("age"),
                    pl.col("apparent_age_avg").cast(pl.Float64).alias("apparent"))
    return faces, d, float(train["real_age"].mean())


def load_utk(root: Path, limit: int, seed: int) -> tuple[list, pl.DataFrame, float]:
    parts = sorted((root / "data").glob("*.parquet")) or sorted(root.glob("*.parquet"))
    t = pl.concat([pl.read_parquet(p, columns=["image", "file_name", "age"]) for p in parts])
    rng = np.random.default_rng(seed)
    idx = rng.choice(t.height, size=min(limit or t.height, t.height), replace=False)
    pick = np.zeros(t.height, bool)
    pick[idx] = True
    rest_mean = float(t.filter(~pl.Series(pick))["age"].mean()) if (~pick).any() else float(t["age"].mean())
    s = t.filter(pl.Series(pick))
    faces = [Image.open(io.BytesIO(r["bytes"])).convert("RGB") for r in s["image"].to_list()]
    d = s.select(pl.col("file_name").alias("id"), pl.col("age").cast(pl.Float64))
    return faces, d, rest_mean


def load_agedb(root: Path, limit: int, seed: int) -> tuple[list, pl.DataFrame, float]:
    lab = pl.read_csv(root / "labels.csv")
    t = lab.filter(pl.col("source") == "agedb")
    if t.is_empty():
        raise SystemExit(f"no agedb rows in {root / 'labels.csv'}")
    if limit:
        t = t.sample(n=min(limit, t.height), seed=seed)
    faces = [Image.open(root / "img" / f"{i}.jpg").convert("RGB") for i in t["id"]]
    d = t.select("id", pl.col("age").cast(pl.Float64))
    return faces, d, float(lab.filter(pl.col("source") != "agedb")["age"].mean())


CROPS = (1.0, 0.8, 0.65, 0.5)


def beautify(img: Image.Image, strength: float = 1.0, seed: int | None = None) -> Image.Image:
    """A typical phone beauty filter, at strength 0 (none) to 1 (strong): edge-keeping skin smoothing (a bilateral
    filter blended over the photo), brighter and slightly lifted contrast, a warmer tone, a soft glow, then JPEG.
    Faces through such filters tend to look younger; training on them, and testing with them, keeps the age honest.
    With a seed the filter's small random choices repeat."""
    import cv2
    rng = np.random.default_rng(seed)
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    k = 5 + 2 * int(round(2 * strength))
    smooth = cv2.bilateralFilter(a, k, 30 + 50 * strength, 7)
    a = a + (0.35 + 0.5 * strength) * (smooth - a)
    a = a * (1.0 + 0.12 * strength) + 6 * strength  # brighter
    m = a.mean()
    a = (a - m) * (1.0 + 0.06 * strength) + m  # a touch more contrast
    a[..., 0] *= 1.0 + 0.05 * strength  # warmer: more red, less blue
    a[..., 2] *= 1.0 - 0.04 * strength
    glow = cv2.GaussianBlur(a, (0, 0), 3 + 4 * strength)
    a = a + 0.15 * strength * (np.maximum(glow, a) - a)
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=int(85 - 20 * strength + rng.integers(-3, 4)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def centre_crops(faces: list, frac: float) -> list:
    """The central share frac of each side. APPA-REAL's face crops carry a wide margin; models trained on detector
    boxes (FAHR, FaceAge) want tighter faces, so each model's share is chosen on the valid split, never the test."""
    if frac >= 1.0:
        return faces
    out = []
    for f in faces:
        w, h = f.size
        cw, ch = w * frac, h * frac
        out.append(f.crop((int((w - cw) / 2), int((h - ch) / 2), int((w + cw) / 2), int((h + ch) / 2))))
    return out


def batches(xs: list, n: int):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def run_fahr(faces: list, cache: Path) -> np.ndarray:
    import torch
    import urllib.request
    from huggingface_hub import hf_hub_download
    from transformers import ViTConfig
    code = cache / "fahr_ViTForAgeEstimation.py"
    if not code.exists():
        urllib.request.urlretrieve(FAHR_CODE, code)
    spec = importlib.util.spec_from_file_location("ViTForAgeEstimation", code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.ViTForAgeRegression(ViTConfig(image_size=112))
    ck = torch.load(hf_hub_download("fridolin22/FAHR-Face", "fahr_faceage.pth", revision=REV["fridolin22/FAHR-Face"]),
                    map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for b in batches(faces, 64):
            x = torch.stack([torch.from_numpy(np.array(f.resize((112, 112), Image.Resampling.BILINEAR)))
                             .permute(2, 0, 1).float() / 255.0 for f in b])
            out += model((x - mean) / std).age_output.reshape(-1).tolist()
    return np.array(out)


MIVOLO_SRC = "https://codeload.github.com/WildChlamydia/MiVOLO/tar.gz/37475e3f8818b5f22448003feec3e64b01bfb188"


def mivolo_on_path(cache: Path) -> None:
    """The Hub model's remote code imports the `mivolo` package; its own install pins an old timm and ultralytics,
    so the source at a pinned commit goes on the import path instead (its modules need only torch and timm)."""
    import tarfile
    import urllib.request
    root = cache / "mivolo-src"
    if not root.exists():
        tgz = cache / "mivolo.tar.gz"
        urllib.request.urlretrieve(MIVOLO_SRC, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root, filter="data")
    src = next(root.iterdir())
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import timm.models._helpers as th
    if not hasattr(th, "remap_checkpoint"):
        def remap_checkpoint(model, state_dict, allow_reshape=True):
            """timm 0.8's helper, gone from later timm; MiVOLO imports it but only calls it when loading a local
            checkpoint file, which the Hub model does not do. Kept as timm 0.8 had it: weights by position."""
            out = {}
            for (ka, va), (_, vb) in zip(model.state_dict().items(), state_dict.items()):
                if va.numel() != vb.numel():
                    raise ValueError(f"remap_checkpoint: {ka} has {va.numel()} values, checkpoint {vb.numel()}")
                out[ka] = vb.reshape(va.shape) if (allow_reshape and va.shape != vb.shape) else vb
            return out
        th.remap_checkpoint = remap_checkpoint
    import inspect
    from timm.models.volo import VOLO
    if "pos_drop_rate" in inspect.signature(VOLO.__init__).parameters:
        # MiVOLO calls VOLO.__init__ with positional arguments in timm 0.8's order; timm 0.9 put pos_drop_rate after
        # drop_rate, shifting every later argument by one (drop_path_rate got norm_layer). Insert its default.
        f = next(src.glob("mivolo/model/mivolo_model.py"))
        text = f.read_text()
        call = "            drop_rate,\n            attn_drop_rate,\n"
        if call in text:
            f.write_text(text.replace(call, "            drop_rate,\n            0.0,\n            attn_drop_rate,\n", 1))
        elif "            drop_rate,\n            0.0,\n" not in text:
            raise RuntimeError("MiVOLO's call to VOLO.__init__ is not the one expected; not patched")
    import timm.models._pretrained as tp
    import timm.models._registry as tr
    if not hasattr(tp, "split_model_name_tag"):
        tp.split_model_name_tag = tr.split_model_name_tag  # moved from _pretrained to _registry after timm 0.8


def run_mivolo(faces: list, cache: Path) -> np.ndarray:
    import torch
    mivolo_on_path(cache)
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    r = REV["iitolstykh/mivolo_v2"]
    model = AutoModelForImageClassification.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True,
                                                            revision=r, torch_dtype=torch.float32).eval()
    proc = AutoImageProcessor.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True, revision=r)
    out = []
    with torch.inference_mode():
        for b in batches(faces, 32):
            bgr = [np.array(f)[:, :, ::-1].copy() for f in b]
            fx = proc(images=bgr)["pixel_values"].to(torch.float32)
            bx = proc(images=[None] * len(b))["pixel_values"].to(torch.float32)
            out += model(faces_input=fx, body_input=bx).age_output.reshape(-1).tolist()
    return np.array(out)


def run_clientscan(faces: list) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, AutoModel
    r = REV["TrungTran/faceage_ClientScan"]
    proc = AutoImageProcessor.from_pretrained("TrungTran/faceage_ClientScan", revision=r)
    model = AutoModel.from_pretrained("TrungTran/faceage_ClientScan", trust_remote_code=True, revision=r).eval()
    out = []
    with torch.inference_mode():
        for b in batches(faces, 16):
            out += model(pixel_values=proc(images=b, return_tensors="pt")["pixel_values"]).age_output.reshape(-1).tolist()
    return np.array(out)


def run_vitage(faces: list) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, ViTForImageClassification
    r = REV["nateraw/vit-age-classifier"]
    model = ViTForImageClassification.from_pretrained("nateraw/vit-age-classifier", revision=r).eval()
    proc = AutoImageProcessor.from_pretrained("nateraw/vit-age-classifier", revision=r)
    out = []
    with torch.inference_mode():
        for b in batches(faces, 64):
            p = model(**proc(images=b, return_tensors="pt")).logits.softmax(-1).numpy()
            out += (p @ VIT_BANDS).tolist()
    return np.array(out)


def run_faceage(faces: list, cache: Path) -> np.ndarray:
    import urllib.request
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    import tf_keras
    h5 = cache / "faceage_model.h5"
    if not h5.exists():
        urllib.request.urlretrieve(FACEAGE_H5, h5)
    class ScaleSum(tf_keras.layers.Layer):
        """FaceAge's 21 Lambda layers, saved as Python 3.6 bytecode that 3.11 cannot read, each compute
        inputs[0] + inputs[1] * scale (the Inception-ResNet residual); the same sum, written out."""

        def __init__(self, scale=1.0, **kw):
            super().__init__(**kw)
            self.scale = float(scale)

        def call(self, inputs):
            return inputs[0] + inputs[1] * self.scale

        @classmethod
        def from_config(cls, config):
            return cls(scale=(config.get("arguments") or {}).get("scale", 1.0), name=config["name"],
                       trainable=config.get("trainable", True))

    model = tf_keras.models.load_model(str(h5), compile=False, custom_objects={"Lambda": ScaleSum})
    out = []
    for b in batches(faces, 64):
        x = np.stack([np.asarray(f.resize((160, 160)), dtype=np.float64) for f in b])
        m, s = x.mean(axis=(1, 2, 3), keepdims=True), x.std(axis=(1, 2, 3), keepdims=True)
        out += np.asarray(model.predict(((x - m) / s).astype(np.float32), verbose=0)).reshape(-1).tolist()
    return np.array(out)


def run_onnx(faces: list, path: Path, batch: int = 64) -> np.ndarray:
    """Our exported fine-tune: resize the short side to 224 (bilinear), centre 224 x 224, [0, 1]; the graph normalises."""
    import onnxruntime as ort
    n = len(os.sched_getaffinity(0))
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = n, 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = []
    for chunk in batches(faces, batch):
        xs = []
        for f in chunk:
            w, h = f.size
            k = 224 / min(w, h)
            g = f.resize((max(224, round(w * k)), max(224, round(h * k))), Image.BILINEAR)
            l, t = (g.width - 224) // 2, (g.height - 224) // 2
            xs.append(np.asarray(g.crop((l, t, l + 224, t + 224)), np.float32).transpose(2, 0, 1) / 255.0)
        out += sess.run(None, {name: np.stack(xs)})[0].reshape(-1).tolist()
    return np.array(out)


def score(pred: np.ndarray, truth: np.ndarray, seed: int = 0, n: int = 2000) -> dict:
    err = pred - truth
    a = np.abs(err)
    rng = np.random.default_rng(seed)
    boot = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]
    return {"n": int(len(a)), "mae": [round(float(a.mean()), 2), round(float(np.percentile(boot, 2.5)), 2),
                                      round(float(np.percentile(boot, 97.5)), 2)],
            "within_5_years": round(float((a <= 5).mean()), 3), "mean_signed": round(float(err.mean()), 2),
            "pearson": round(float(np.corrcoef(pred, truth)[0, 1]), 3) if np.std(pred) > 0 else None}


def measured_error(pred: np.ndarray, truth: np.ndarray, on: str) -> dict:
    """The `anymodel.json` error object for an age reader, so a page can say how far out its answer usually is:
    this run's own miss with its interval, and what guessing these faces' mean age would miss by."""
    import anymodel_error as ae

    s = score(pred, truth)
    mae, lo, hi = s["mae"]
    return ae.measured(mae, f"{on}: {s['n']:,} faces", lo, hi,
                       guess=float(np.abs(truth - np.asarray(truth).mean()).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["appa", "utk", "agedb"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default="fahr,mivolo,clientscan,vitage,faceage")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beautify", type=float, default=0.0,
                    help="pass every test face through the beauty filter at this strength (0 to 1) after the crop")
    ap.add_argument("--choose-crop", type=int, default=0,
                    help="appa: pick each model's centre crop on this many faces of the valid split (0: no crop)")
    ap.add_argument("--ours", action="append", default=[], metavar="NAME=PATH",
                    help="an exported fine-tune (ONNX) to score beside the Hub models; repeatable")
    ap.add_argument("--crop", action="append", default=[], metavar="MODEL=SHARE",
                    help="fix a model's centre crop share (e.g. chosen earlier on APPA-REAL valid); repeatable")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    ours = dict(x.split("=", 1) for x in a.ours)
    fixed = {k: float(v) for k, v in (x.split("=", 1) for x in a.crop)}
    for k, p in ours.items():
        if not Path(p).is_file():
            raise SystemExit(f"--ours {k}: no file {p}")
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(len(os.sched_getaffinity(0)))

    faces, d, guess = {"appa": load_appa, "utk": load_utk, "agedb": load_agedb}[a.set](a.data, a.limit, a.seed)
    if a.set == "appa" and a.choose_crop:
        vfaces, vd, _ = load_appa(a.data, a.choose_crop, a.seed, split="valid")
    print(f"{a.set}: {len(faces)} faces", file=sys.stderr)
    runners = {"fahr": lambda f: run_fahr(f, a.out), "mivolo": lambda f: run_mivolo(f, a.out), "clientscan": run_clientscan,
               "vitage": run_vitage, "faceage": lambda f: run_faceage(f, a.out)}
    runners.update({k: (lambda f, p=Path(p): run_onnx(f, p)) for k, p in ours.items()})
    names = [m for m in a.models.split(",") if m] + list(ours)
    unknown = [m for m in names if m not in runners] + [m for m in fixed if m not in names]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; known: {sorted(runners)}")
    failed = {}
    crops = {}
    for m in names:
        try:
            frac = fixed.get(m, 1.0)
            if m in fixed:
                crops[m] = {"chosen": frac, "fixed": True}
            elif a.set == "appa" and a.choose_crop:
                v_err = {f: float(np.abs(runners[m](centre_crops(vfaces, f)) - vd["age"].to_numpy()).mean())
                         for f in CROPS}
                frac = min(v_err, key=v_err.get)
                crops[m] = {"chosen": frac, "valid_mae": {str(k): round(v, 2) for k, v in v_err.items()}}
            test_faces = centre_crops(faces, frac)
            if a.beautify > 0:
                test_faces = [beautify(f, a.beautify, seed=i) for i, f in enumerate(test_faces)]
            d = d.with_columns(pl.Series(f"pred_{m}", runners[m](test_faces)))
        except Exception as e:  # one model's failure is reported, not hidden, and the others still run
            failed[m] = f"{type(e).__name__}: {e}"[:300]
            print(f"{m} failed: {failed[m]}", file=sys.stderr)
    d = d.with_columns(pl.lit(guess).alias("pred_guess"))
    d.write_csv(a.out / "faces.csv")

    truth = d["age"].to_numpy()
    models = [c[5:] for c in d.columns if c.startswith("pred_")]
    scores = {"set": a.set, "faces": d.height, "seed": a.seed, "revisions": REV, "fahr_code": FAHR_CODE,
              "failed": failed, "crops": crops, "beautify": a.beautify, "seen_in_training": {"fahr": a.set == "utk", "faceage": a.set == "utk"}, "ours": ours, "real_age": {}, "by_age": {}}
    for m in models:
        p = d[f"pred_{m}"].to_numpy()
        scores["real_age"][m] = score(p, truth)
        scores["by_age"][m] = {f"{lo}-{hi - 1}": score(p[(truth >= lo) & (truth < hi)], truth[(truth >= lo) & (truth < hi)])
                               for lo, hi in GROUPS if ((truth >= lo) & (truth < hi)).sum() >= 20}
    if "apparent" in d.columns:
        ap_ = d["apparent"].to_numpy()
        scores["apparent_age"] = {m: score(d[f"pred_{m}"].to_numpy(), ap_) for m in models}
        scores["apparent_vs_real"] = score(ap_, truth)
    (a.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps({m: scores["real_age"][m]["mae"] for m in models}, indent=1))


if __name__ == "__main__":
    main()
