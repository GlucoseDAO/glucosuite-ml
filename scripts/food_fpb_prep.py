# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=1.0", "pillow"]
# ///
"""Lay out 60 plates of the Food Portion Benchmark's test split as a third food test (foods no model here trained on).

    uv run --script scripts/food_fpb_prep.py --labels FPB/FPB_Dataset/RGB --out OUT --list
    uv run --script scripts/food_fpb_prep.py --labels FPB/FPB_Dataset/RGB --out OUT --usda SR_DIR --fndds FNDDS_DIR \
        --classes docs/food/fpb_classes.csv --n5k-ingredients NUTRITION5K/meta/ingredients_metadata.csv

The Food Portion Benchmark (issai/Food_Portion_Benchmark, Kazakhstan, CC BY-NC 4.0) photographs mostly Central Asian
dishes and weighs each item; its labels are YOLO boxes with the grams as a sixth column (-1 when not weighed). It
holds no nutrition. 60 plates are drawn with seed 7 from the test split's photos with two or more items, all
weighed. A set (one meal) is shot at three portion sizes, several times, so a few meals recur among the 60.
--list prints the classes they hold.

The measured truth is the grams of each item and of the plate, and the item's class. Carbs are derived, and only
for a plate whose every class is a plain food USDA covers (rice, buckwheat, mashed potato, ketchup...): those
classes are in `docs/food/fpb_classes.csv` with the USDA food (FNDDS survey food or SR Legacy, by its exact
description) chosen by hand, kept there for review. A mixed dish (plov, lagman, stroganoff) gets no carbs, so its
plate gets none: its carbs column is empty.

OUT gets what the other test folders hold: `img/<plate>/rgb.png` (shrunk to 640 px), `meta/dish_metadata_cafe1.csv`
in Nutrition5k's column order, a copy of Nutrition5k's ingredient table, `estimates.csv` naming the plates, and
`truth_items.csv` (plate, class, grams, carbs per gram, food chosen).
"""
from __future__ import annotations

import argparse
import collections
import csv
import random
import re
import shutil
from pathlib import Path

REPO = "issai/Food_Portion_Benchmark"


def classes(labels: Path) -> list[str]:
    return re.search(r"names: \[(.*)\]", (labels / "data.yaml").read_text()).group(1).replace("'", "").split(", ")


def plates(labels: Path) -> list[tuple[str, list[tuple[int, float]]]]:
    eligible = []
    for f in sorted((labels / "test" / "labels").iterdir()):
        rows = [line.split() for line in f.read_text().splitlines() if line.strip()]
        if len(rows) >= 2 and all(len(r) > 5 and float(r[5]) > 0 for r in rows):
            eligible.append((f.stem, [(int(r[0]), float(r[5])) for r in rows]))
    return random.Random(7).sample(eligible, 60)


def carbs_per_gram(folder: Path) -> dict[str, float]:
    """USDA description -> carbs per gram: carbohydrate by difference per 100 g, nutrient id 1005 in SR Legacy, number 205 in FNDDS."""
    by_id = {}
    with (folder / "food_nutrient.csv").open() as handle:
        for r in csv.DictReader(handle):
            if r["nutrient_id"] in ("1005", "205"):
                by_id[r["fdc_id"]] = float(r["amount"]) / 100
    return {r["description"]: by_id[r["fdc_id"]] for r in csv.DictReader((folder / "food.csv").open()) if r["fdc_id"] in by_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--usda", type=Path)
    parser.add_argument("--fndds", type=Path)
    parser.add_argument("--classes", type=Path)
    parser.add_argument("--n5k-ingredients", type=Path)
    args = parser.parse_args()
    names = classes(args.labels)
    chosen = plates(args.labels)
    if args.list:
        count = collections.Counter(names[c] for _, rows in chosen for c, _ in rows)
        print(f"{len(chosen)} plates, {sum(count.values())} items, {len(count)} classes")
        for name, n in sorted(count.items()):
            print(f"{name}\t{n}")
        return

    from huggingface_hub import hf_hub_download
    from PIL import Image
    usda = {**carbs_per_gram(args.usda), **carbs_per_gram(args.fndds)}
    plain = {r["class"]: r["usda_food"] for r in csv.DictReader(args.classes.open()) if r["usda_food"]}
    (args.out / "meta").mkdir(parents=True, exist_ok=True)
    (args.out / "answers").mkdir(exist_ok=True)
    shutil.copy(args.n5k_ingredients, args.out / "meta" / "ingredients_metadata.csv")
    (args.out / "meta" / "dish_metadata_cafe2.csv").write_text("")
    with (args.out / "meta" / "dish_metadata_cafe1.csv").open("w", newline="") as meta, \
            (args.out / "truth_items.csv").open("w", newline="") as items, (args.out / "estimates.csv").open("w", newline="") as est:
        meta_w, items_w, est_w = csv.writer(meta), csv.writer(items), csv.writer(est)
        items_w.writerow(["plate", "class", "grams", "carbs_per_g", "usda_food"])
        est_w.writerow(["dish"])
        for i, (stem, rows) in enumerate(chosen):
            plate = f"fpb_{i:02d}"
            carbs, grams = 0.0, 0.0
            for c, g in rows:
                food = plain.get(names[c])
                per_g = usda[food] if food else None
                carbs = carbs + g * per_g if per_g is not None and carbs is not None else None
                grams += g
                items_w.writerow([plate, names[c], g, "" if per_g is None else round(per_g, 4), food or ""])
            # Nutrition5k's columns: dish, kcal, mass, fat, carbs, protein. Only mass is measured; carbs are derived,
            # and empty (nan) where a class is not a plain USDA food.
            meta_w.writerow([plate, "nan", round(grams, 1), "nan", "nan" if carbs is None else round(carbs, 1), "nan"])
            est_w.writerow([plate])
            photo = args.out / "img" / plate / "rgb.png"
            if not photo.exists():
                photo.parent.mkdir(parents=True, exist_ok=True)
                image_name = stem + ".jpg"
                src = hf_hub_download(REPO, f"FPB_Dataset/RGB/test/images/{image_name}", repo_type="dataset")
                image = Image.open(src).convert("RGB")
                image.thumbnail((640, 640))
                image.save(photo)
    print(f"{len(chosen)} plates in {args.out}")


if __name__ == "__main__":
    main()
