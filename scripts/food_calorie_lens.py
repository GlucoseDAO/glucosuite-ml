# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.8", "torchvision>=0.23", "numpy>=1.26", "pillow>=10.1", "huggingface_hub>=1.0",
#                 "safetensors>=0.4", "tokenizers>=0.21", "transformers>=5"]
# ///
"""Score calorie-lens (shalev396/calorie-lens, 95M parameters) on a food test folder, as it is.

    uv run --script scripts/food_calorie_lens.py --out DIR [--device cpu]

DIR is a folder `food_photo_eval.py` or `food_nutritionverse_prep.py` laid out. calorie-lens is a DINOv2-B
image model with one query per Nutrition5k ingredient: it gives the grams of each of 253 ingredients and
the plate's totals, carbs from Nutrition5k's own per-gram table. It was trained on Nutrition5k's official
train split (overhead and side-camera frames) and FlavoriaFoodWeight1700; our 60 Nutrition5k dishes are from
the official test split.

It runs code downloaded from that model repository (its `model.py`, imported to build and load the network),
pinned to the revision in REVISION, the one read before it was first run (2026-12-08); a newer revision is
read before REVISION moves.

Two answers per dish: `answers/<dish>.calorie-lens.txt`, its own totals as {"carbs_g", "mass_g"}, scored
as the direct answer; and `answers/<dish>.calorie-lens-free.txt`, its ingredients and grams, which
`food_ingredients_table.py --score calorie-lens` turns into carbs through our table (or USDA's).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


REVISION = "f0d34a638b6b572e2df601067881b56fe6848c79"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="calorie-lens")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    path = snapshot_download("shalev396/calorie-lens", revision=REVISION)
    sys.path.insert(0, path)
    import model  # the repository's own loader

    predictor = model.load(path, device=args.device)
    test = sorted({row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())})
    for dish in test:
        direct = args.out / "answers" / f"{dish}.{args.name}.txt"
        items = args.out / "answers" / f"{dish}.{args.name}-free.txt"
        if direct.exists() and items.exists():
            continue
        result = predictor.predict(str(args.out / "img" / dish / "rgb.png"))
        totals = result["totals"]
        direct.write_text(json.dumps({"carbs_g": round(totals["carb_g"], 1), "mass_g": round(totals["mass_g"], 1)}) + "\n")
        items.write_text(json.dumps({"ingredients": [{"name": r["name"], "grams": round(r["grams"], 1)}
                                                     for r in result["ingredients"] if r["grams"] >= 1]}) + "\n")
        print(dish, round(totals["carb_g"], 1), round(totals["mass_g"], 1), len(result["ingredients"]), flush=True)


if __name__ == "__main__":
    main()
