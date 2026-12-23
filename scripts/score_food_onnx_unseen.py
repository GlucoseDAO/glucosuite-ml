# /// script
# requires-python = ">=3.11"
# dependencies = ["onnxruntime", "numpy>=2.0", "pillow", "pandas>=2.2", "xlrd"]
# ///
"""Score an exported food model on a whole dataset it never trained on (the owner's major rule, CLAUDE.md §8).

    uv run --script scripts/score_food_onnx_unseen.py --model DIR/food_nutrition_dinov2.onnx \
        --dataset dfood-tj --data DFOODTJ_F_NUTR_DIR --out OUT_DIR
    (--dfood DIR is the older spelling of --dataset dfood-tj --data DIR)

Datasets (`--dataset`), each read by a loader into one row per photo with the truths it has:

- dfood-tj: DFood-TJ (DFoodTJ-F-Nutr, V3 on Science Data Bank), 3,280 photos of Chinese dishes, `img/NNNNNN.png`,
  with `truth/truth.xls` giving per photo carbohydrate, fat, protein (g) and calories (kcal); no weight.
- acetada: ACETADA (the unpacked release folder holding `ACETADA-HF-dataset.csv`), 806 meals photographed on a
  phone before eating, every item weighed. Its nutrients are those of the grams eaten (checked: per food, kcal per
  eaten gram varies by 0.0003 %, per served gram by 18 %), so the served plate's nutrients are each item's scaled by
  served over eaten grams. An item with nothing eaten has no density and its meal is dropped, counted. Mass is the
  served grams of items carrying energy (water and other zero-energy drinks left out: a photo model does not weigh
  them).
- danish-carbs, danish-carbs-ref: the Danish meals shot plain and with a reference object (the folder holding the
  `pairs.csv` that `food_reference_pairs.py build` writes); carbs counted by hand for every dish, mass for the
  weighed ones only. `-ref` reads the photo with the reference object.

Every photo with a truth row is prepared as the model card's example prepares one (short side 256, centre crop 224, RGB in [0, 1]) and
run through the ONNX file as it is; nothing is fitted on this data. Per output: the mean absolute error with a 95 %
interval over photos (2,000 draws), the error of guessing this dataset's own mean (a guess that knows the test set,
so a model beating it has learned something), the bias, and the median ratio of prediction to truth.

Written to OUT_DIR (new): `scores.json`, `predictions.csv`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ORDER = ["mass", "kcal", "carbs", "protein", "fat"]  # the model's output order
DFOOD = {"carbs": "Carbohydrate (g)", "fat": "Fat (g)", "protein": "Protein (g)", "kcal": "Calorie (kcal)"}
ACETADA_ITEMS = 15
ACETADA_NUTRIENTS = {"carbs": "carbs_g", "fat": "fat_g", "protein": "protein_g", "kcal": "energy_kcal"}


def load_dfood(folder: Path):
    """DFood-TJ F-Nutr: one row per photo (id, path, carbs, fat, protein, kcal) and the count of truth rows with no
    photo."""
    import pandas as pd
    truth = pd.read_excel(folder / "truth/truth.xls").dropna(subset=["Image ID"])
    rows, missing = [], 0
    for _, r in truth.iterrows():
        path = folder / "img" / f"{int(r['Image ID']):06d}.png"
        if not path.is_file():
            missing += 1
            continue
        rows.append({"id": int(r["Image ID"]), "path": path, **{t: float(r[c]) for t, c in DFOOD.items()}})
    return rows, {"truth_rows_without_photo": missing}


def number(text: str) -> float:
    """A cell of the ACETADA table: empty is NaN."""
    return float(text) if text not in ("", None) else math.nan


def load_acetada(folder: Path):
    """ACETADA: one row per meal's before photo with the served plate's carbs, fat, protein, kcal and mass."""
    with open(folder / "ACETADA-HF-dataset.csv", newline="") as f:
        table = list(csv.DictReader(f))
    rows, dropped = [], Counter()
    for r in table:
        path = folder / str(r["before_filepath"])
        if not path.is_file():
            dropped["before photo missing"] += 1
            continue
        tot = {t: 0.0 for t in ACETADA_NUTRIENTS} | {"mass": 0.0}
        ok = True
        for i in range(1, ACETADA_ITEMS + 1):
            served = number(r.get(f"food_item_{i}_before_portion_g", ""))
            if math.isnan(served):
                continue
            eaten = number(r[f"food_item_{i}_consumed_g"])
            vals = {t: number(r[f"food_item_{i}_{c}"]) for t, c in ACETADA_NUTRIENTS.items()}
            if eaten <= 0:
                if any(v > 0 for v in vals.values()) or served > 0:
                    ok = False
                    break
                continue
            for t, v in vals.items():
                tot[t] += v * served / eaten
            if vals["kcal"] > 0:
                tot["mass"] += served
        if not ok:
            dropped["an item with nothing eaten, so no density"] += 1
            continue
        rows.append({"id": f"{r['participant_id']}/{Path(str(r['before_filepath'])).stem}", "path": path, **tot})
    # Two meals of the release point at one before photo, with different plates (480 g and 670 g, say). One photo
    # cannot be both, and nothing says which row is the right one, so both go, counted.
    shared = {p for p, n in Counter(str(x["path"]) for x in rows).items() if n > 1}
    if shared:
        dropped["two meals share one before photo, so one of them is wrong"] += sum(
            1 for x in rows if str(x["path"]) in shared)
        rows = [x for x in rows if str(x["path"]) not in shared]
    return rows, {f"meals dropped: {k}": v for k, v in sorted(dropped.items())}


def load_danish(folder: Path, view: str = "plain"):
    """The Danish carbs set as `food_reference_pairs.py build` writes it (FOLDER holds its `pairs.csv`): one row per
    dish, the plain photo or (VIEW `ref`) the one with the reference object, with its hand-counted carbs and, for the
    dishes that were weighed, its mass (NaN for the rest, so mass is scored on the weighed dishes only)."""
    with open(folder / "pairs.csv", newline="") as f:
        table = list(csv.DictReader(f))
    rows, dropped = [], Counter()
    for r in table:
        path = Path(r[view])
        if not path.is_file():
            dropped[f"{view} photo missing"] += 1
            continue
        if r["carbs_g"] in ("", None):
            dropped["no carbs"] += 1
            continue
        rows.append({"id": r["id"], "path": path, "carbs": float(r["carbs_g"]), "mass": number(r["mass_g"])})
    return rows, {f"dishes dropped: {k}": v for k, v in sorted(dropped.items())}


LOADERS = {"dfood-tj": (load_dfood, "DFood-TJ F-Nutr (V3)"), "acetada": (load_acetada, "ACETADA (before photos)"),
           "danish-carbs": (load_danish, "Danish carbs set, plain photos"),
           "danish-carbs-ref": (lambda f: load_danish(f, "ref"), "Danish carbs set, photos with a reference object")}


DINO_PREP = {"resize": 256, "crop": 224, "interpolation": "bicubic"}  # v1's, which has no preprocess.json


def prepare(path: Path, prep: dict = DINO_PREP) -> np.ndarray:
    from PIL import Image

    from photo_read import open_upright

    im = open_upright(path)  # a phone writes the sensor's pixels and a tag saying how to turn them; every viewer turns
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


def export_list(truth: list[dict], set_name: str, out: Path) -> list[Path]:
    """One of these datasets as the two files the frozen-head path reads: the photos, and their truths.

    `photos.csv` is `set,id,path` and `truths.csv` is `set,id` with a column per target the loader gives, so a
    dataset this scorer knows can also be read by heads trained on frozen embeddings, with no step in between.
    A set name ending `_train` is refused: these rows are scored, never trained on.
    """
    if set_name.endswith("_train"):
        raise SystemExit(f"set {set_name!r} ends in _train, which would make it training data")
    targets = [t for t in ("mass", "carbs", "kcal", "protein", "fat") if any(t in r for r in truth)]
    with (out / "photos.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "id", "path"])
        w.writeheader()
        for r in truth:
            w.writerow({"set": set_name, "id": r["id"], "path": str(r["path"])})
    with (out / "truths.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "id", *targets])
        w.writeheader()
        for r in truth:
            w.writerow({"set": set_name, "id": r["id"],
                        **{t: ("" if r.get(t) is None or (isinstance(r.get(t), float) and math.isnan(r[t]))
                               else r[t]) for t in targets}})
    return [out / "photos.csv", out / "truths.csv"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, help="the ONNX model to score; not needed with --export-list")
    parser.add_argument("--export-list", metavar="SET_NAME",
                        help="write the dataset as photos.csv and truths.csv under --out for "
                             "food_encoder_embed.py --photos and food_encoder_heads.py --extra, under this set "
                             "name, and score nothing")
    parser.add_argument("--dataset", choices=sorted(LOADERS), default=None)
    parser.add_argument("--data", type=Path, default=None, help="the dataset's folder (see the list above)")
    parser.add_argument("--dfood", type=Path, default=None, help="older spelling of --dataset dfood-tj --data DIR")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.dfood is not None:
        if args.dataset not in (None, "dfood-tj") or args.data is not None:
            parser.error("--dfood cannot be combined with another --dataset or --data")
        args.dataset, args.data = "dfood-tj", args.dfood
    if args.dataset is None or args.data is None:
        parser.error("give --dataset and --data (or --dfood)")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    import onnxruntime as ort
    loader, label = LOADERS[args.dataset]
    truth, counts = loader(args.data)
    if args.export_list:
        args.out.mkdir(parents=True, exist_ok=True)
        written = export_list(truth, args.export_list, args.out)
        print(json.dumps({"dataset": label, "set": args.export_list, "photos": len(truth),
                          "files": [str(w) for w in written], **counts}, indent=1))
        return
    if args.model is None:
        raise SystemExit("--model is required unless --export-list is given")
    if not truth:
        raise SystemExit(f"no photo with a truth row in {args.data}: {counts}")
    session = ort.InferenceSession(str(args.model))
    sidecar = args.model.parent / "preprocess.json"
    prep = json.loads(sidecar.read_text()) if sidecar.is_file() else DINO_PREP
    print(f"preparation: {prep['resize']} px short side, {prep['crop']} px crop, {prep['interpolation']}"
          f"{'' if sidecar.is_file() else ' (no preprocess.json: DINOv2 v1 default)'}", flush=True)
    preds = []
    for k, p in enumerate(r["path"] for r in truth):
        preds.append(session.run(None, {"pixels": prepare(p, prep)[None]})[0][0])
        if k % 500 == 0:
            print(f"{k}/{len(truth)}", flush=True)
    pred = np.array(preds)
    scores = {"model": str(args.model), "dataset": label, "photos": len(truth), **counts}
    targets = [t for t in ORDER if t in truth[0]]
    for t in targets:  # a truth the set lacks for some photos (NaN) leaves those photos out of that target
        tr = np.array([r[t] for r in truth], dtype=float)
        ok = np.isfinite(tr)
        scores[t] = summarise(pred[ok, ORDER.index(t)], tr[ok]) | {"no_truth": int((~ok).sum())}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    with open(args.out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"] + targets + [f"pred_{t}" for t in ORDER])
        for r, p in zip(truth, pred):
            w.writerow([r["id"]] + [r[t] for t in targets] + [float(v) for v in p])
    print(json.dumps({t: (round(scores[t]["mae"], 1), round(scores[t]["own_mean_guess_mae"], 1)) for t in targets}))


if __name__ == "__main__":
    main()
