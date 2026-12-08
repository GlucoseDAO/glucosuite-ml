# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "torch>=2.5", "transformers>=4.57"]
# ///
"""Does depth fix the portion? Food mass from an overhead depth image, times a vision model's carb share.

    uv run --script scripts/food_portion_depth.py --out DIR [--train 400] [--seed 7]

DIR is the folder `food_photo_eval.py` filled: its 60 test dishes in `estimates.csv`, their photos in `img/`,
the models' answers in `answers/`. This adds, for those dishes and for --train dishes of Nutrition5k's train
split, the dataset's overhead depth image (a RealSense camera, 1/10,000 m a unit) and a depth estimated from
the photo alone by Depth Anything V2 (metric, indoor, small: what a phone without a depth sensor could run).

From each depth map: the table's plane is fitted on the image's border, every pixel's height above it is
taken, and the volume and area of what stands above 5 and 15 mm become a dish's features. A least-squares fit
on the train dishes turns features into grams. A model's carbs for a dish are then that mass times its own
share of carbs (its carbs divided by its mass), so the model says what the food is and the depth says how much.

The rig is fixed (one camera height), so even the photo-only depth has a known scale here; a phone held at
any height needs metric depth (a depth sensor, ARCore's depth from motion) or a known object for scale.
Writes `depth/summary.json` and prints it.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from food_photo_eval import BUCKET, FIELDS, answer, dishes, overhead  # noqa: E402

MONOCULAR = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
SENSOR_UNIT_M = 1e-4


def fetch(url: str, path: Path) -> bool:
    if path.exists():
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
        return True
    except Exception as error:  # a dish without a depth file is left out
        print(f"skip {url}: {error}", flush=True)
        return False


def heights(depth_m: np.ndarray) -> np.ndarray:
    """Height above the table, in metres: a plane fitted to the border's valid pixels, twice, the worst fifth dropped."""
    h, w = depth_m.shape
    ys, xs = np.mgrid[0:h, 0:w]
    border = np.zeros_like(depth_m, dtype=bool)
    b = max(4, int(0.08 * min(h, w)))
    border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = True
    use = border & (depth_m > 0)
    a = np.c_[xs[use], ys[use], np.ones(use.sum())]
    z = depth_m[use]
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(a, z, rcond=None)
        resid = np.abs(a @ coef - z)
        keep = resid <= np.quantile(resid, 0.8)
        a, z = a[keep], z[keep]
    plane = coef[0] * xs + coef[1] * ys + coef[2]
    out = plane - depth_m
    out[depth_m <= 0] = 0
    return out


def features(height_m: np.ndarray) -> list[float]:
    """Volume (summed height, mm) and area (pixels, thousands) above 5 and 15 mm."""
    mm = np.clip(height_m * 1000, 0, 200)
    out = []
    for t in (5, 15):
        above = mm > t
        out += [float(mm[above].sum() / 1e5), float(above.sum() / 1e3)]
    return out


def fit(train: list[tuple[list[float], float]]):
    x = np.array([f + [1.0] for f, _ in train])
    y = np.array([m for _, m in train])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return lambda f: float(max(0.0, np.dot(f + [1.0], coef)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    meta, images, depth = args.out / "meta", args.out / "img", args.out / "depth"
    truth = dishes(meta)
    test = sorted({row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())})
    split = meta / "rgb_train_ids.txt"
    fetch(f"{BUCKET}/dish_ids/splits/rgb_train_ids.txt", split)
    pool = sorted(set(split.read_text().split()) & overhead(meta) & {d for d, t in truth.items() if t["mass_g"] > 0} - set(test))
    train = random.Random(args.seed).sample(pool, min(args.train, len(pool)))
    print(f"{len(test)} test dishes, {len(train)} train dishes of {len(pool)}", flush=True)

    have = []
    for dish in test + train:
        ok = fetch(f"{BUCKET}/imagery/realsense_overhead/{dish}/rgb.png", images / dish / "rgb.png")
        ok = ok and fetch(f"{BUCKET}/imagery/realsense_overhead/{dish}/depth_raw.png", images / dish / "depth_raw.png")
        if ok:
            have.append(dish)

    import torch
    from transformers import pipeline
    estimator = pipeline("depth-estimation", model=MONOCULAR, device=0 if torch.cuda.is_available() else -1)

    feats: dict[str, dict[str, list[float]]] = {}
    cache = depth / "features.json"
    if cache.exists():
        feats = json.loads(cache.read_text())
    for i, dish in enumerate(have):
        if dish in feats:
            continue
        try:
            sensor = np.asarray(Image.open(images / dish / "depth_raw.png"), dtype=np.float64) * SENSOR_UNIT_M
            rgb = Image.open(images / dish / "rgb.png").convert("RGB")
        except OSError as error:  # a file the bucket served broken: the dish is left out
            print(f"skip {dish}: {error}", flush=True)
            continue
        with torch.inference_mode():
            predicted = estimator(rgb)["predicted_depth"]
        mono = torch.nn.functional.interpolate(predicted.reshape(1, 1, *predicted.shape[-2:]).float(), size=rgb.size[::-1],
                                               mode="bilinear", align_corners=False)[0, 0].cpu().numpy().astype(np.float64)
        feats[dish] = {"sensor": features(heights(sensor)), "photo": features(heights(mono)),
                       "table_m": [float(np.median(sensor[sensor > 0])), float(np.median(mono))]}
        if i % 25 == 0:
            depth.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(feats))
            print(f"{i}/{len(have)} {dish} table {feats[dish]['table_m'][0]:.3f} m by sensor, {feats[dish]['table_m'][1]:.3f} m from the photo", flush=True)
    depth.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(feats))

    tested = [d for d in test if d in feats]
    mass = {"true mass": {d: truth[d]["mass_g"] for d in tested}}
    for kind in ("sensor", "photo"):
        predict = fit([(feats[d][kind], truth[d]["mass_g"]) for d in train if d in feats])
        mass[f"{kind} depth"] = {d: predict(feats[d][kind]) for d in tested}
    train_mean = statistics.mean(truth[d]["mass_g"] for d in train if d in feats)
    mass["train mean mass"] = {d: train_mean for d in tested}

    summary = []
    for name, by_dish in mass.items():
        if name == "true mass":
            continue
        summary.append({"what": f"mass from {name}", "dishes": len(tested),
                        "mass_mae_g": round(statistics.mean(abs(by_dish[d] - truth[d]["mass_g"]) for d in tested), 1)})
    for model in ("qwen3-vl-4b", "qwen3-vl-2b", "claude", "codex"):
        said = {}
        for d in tested:
            path = args.out / "answers" / f"{d}.{model}.txt"
            got = answer(path.read_text()) if path.exists() else None
            try:
                carbs, grams = float(got["carbs_g"]), float(got["mass_g"])
            except (TypeError, KeyError, ValueError):
                continue
            if grams > 0:
                said[d] = (carbs, carbs / grams, grams)
        if not said:
            continue
        model_mass = {d: said[d][2] for d in said}
        for portion, by_dish in [("its own mass", model_mass)] + list(mass.items()):
            errors = [by_dish[d] * said[d][1] - truth[d]["carbs_g"] for d in said]
            summary.append({"what": f"{model} carb share x {portion}", "dishes": len(said),
                            "carbs_mae_g": round(statistics.mean(map(abs, errors)), 1),
                            "carbs_bias_g": round(statistics.mean(errors), 1),
                            "carbs_within_10g": round(sum(abs(e) <= 10 for e in errors) / len(errors), 3)})
    (depth / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
