# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pillow>=11", "onnxruntime>=1.20", "huggingface_hub>=0.30", "polars>=1.20"]
# ///
"""EmotiEffLib's face-expression models on FER2013's test split, a face set they never trained on (RM12, photo input).

    uv run --script scripts/rm12_face_expression.py --models DIR/enet_b0_8_va_mtl.onnx DIR/mbf_va_mtl.onnx \
        --fer CACHE_DIR --out OUT_DIR

The models (sb-ai-lab/EmotiEffLib, Apache-2.0; trained on AffectNet) take one face photo and give 8 expressions
(anger, contempt, disgust, fear, happiness, neutral, sadness, surprise; the `_mtl` ones add valence and arousal).
Each photo is prepared as the authors' `hsemotion_onnx` prepares it: RGB, resized to the model's square (224 for
EfficientNet-B0, 112 for MobileFaceNet `mbf_`), scaled to [0, 1], normalised by the model's mean and sd.

FER2013's test faces (7,178 grey 48x48 web faces, public and private test together, 7 labels; read from the CLIP benchmark's copy on the Hub,
`clip-benchmark/wds_fer2013`, `test/*.tar`) has no contempt, so contempt is dropped and the other seven compared.
Scored: accuracy and balanced accuracy with a 95 % bootstrap over photos (2,000 draws), against always answering the
commonest label; per label the recall, and the confusion matrix. FER2013's faces are small, grey and from the web,
not phone selfies: a pass here says the model reads expressions it never trained on, not that it works on a phone
camera. Written to OUT_DIR: `scores.json`, `confusion_<model>.csv`.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np

AFFECTNET = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
FER = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]  # the CLIP benchmark's order
FER_TO_AFFECTNET = {"angry": "anger", "disgusted": "disgust", "fearful": "fear", "happy": "happiness",
                    "neutral": "neutral", "sad": "sadness", "surprised": "surprise"}


def prep_settings(name: str) -> tuple[int, list[float], list[float]]:
    if name.startswith("mbf_"):
        return 112, [0.5] * 3, [0.5] * 3
    return (260 if "_b2_" in name else 224), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def prepare(image, size: int, mean, sd) -> np.ndarray:
    from PIL import Image
    x = np.asarray(image.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(sd, np.float32)
    return x.transpose(2, 0, 1)


def read_fer(tars: list[Path]):
    """(image, label index in FER) from the CLIP benchmark's webdataset tars, in a stable order."""
    from PIL import Image
    for tar in sorted(tars, key=lambda p: int(p.stem)):
        items: dict[str, dict] = {}
        with tarfile.open(tar) as t:
            for m in t.getmembers():
                if m.isfile():
                    key, _, ext = m.name.partition(".")
                    items.setdefault(key, {})[ext] = t.extractfile(m).read()
        for key in sorted(items):
            d = items[key]
            img = next((d[e] for e in ("webp", "png", "jpg", "jpeg") if e in d), None)
            if img is not None and "cls" in d:
                yield Image.open(io.BytesIO(img)), int(d["cls"])


def seven_way(probs8: np.ndarray) -> np.ndarray:
    """The 8 AffectNet scores reordered to FER's 7 labels (contempt dropped)."""
    return probs8[:, [AFFECTNET.index(FER_TO_AFFECTNET[f]) for f in FER]]


def bootstrap(correct_fn, n: int, draws: int = 2000, seed: int = 7):
    rng = np.random.default_rng(seed)
    vals = [correct_fn(rng.integers(0, n, n)) for _ in range(draws)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def balanced(truth, pred, k=len(FER)):
    return float(np.mean([np.mean(pred[truth == c] == c) for c in range(k) if (truth == c).any()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--fer", type=Path, required=True, help="a folder for the FER2013 test tars (downloaded if absent)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import onnxruntime as ort
    import os
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("clip-benchmark/wds_fer2013", repo_type="dataset", allow_patterns=["test/*.tar"],
                                  local_dir=args.fer))
    data = list(read_fer(list((root / "test").glob("*.tar"))))
    if not data:
        raise SystemExit(f"no FER2013 test images under {root / 'test'}")
    truth = np.array([y for _, y in data])
    majority = float(np.max(np.bincount(truth)) / len(truth))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, len(os.sched_getaffinity(0)))
    scores = {"photos": len(truth), "per_label_photos": dict(zip(FER, np.bincount(truth, minlength=7).tolist())),
              "always_commonest_accuracy": majority, "models": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.models:
        size, mean, sd = prep_settings(path.stem)
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        name_in = sess.get_inputs()[0].name
        outs = []
        for s in range(0, len(data), 256):
            batch = np.stack([prepare(im, size, mean, sd) for im, _ in data[s:s + 256]])
            outs.append(sess.run(None, {name_in: batch})[0][:, :8])
        pred = seven_way(np.concatenate(outs)).argmax(1)
        acc = float(np.mean(pred == truth))
        bal = balanced(truth, pred)
        conf = np.zeros((7, 7), int)
        np.add.at(conf, (truth, pred), 1)
        scores["models"][path.stem] = {
            "accuracy": acc, "accuracy_ci": bootstrap(lambda i: np.mean(pred[i] == truth[i]), len(truth)),
            "balanced_accuracy": bal, "balanced_ci": bootstrap(lambda i: balanced(truth[i], pred[i]), len(truth)),
            "recall": {f: float(conf[c, c] / max(conf[c].sum(), 1)) for c, f in enumerate(FER)}}
        np.savetxt(args.out / f"confusion_{path.stem}.csv", conf, fmt="%d", delimiter=",", header=",".join(FER), comments="")
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
