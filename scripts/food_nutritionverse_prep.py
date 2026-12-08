# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Lay out 60 NutritionVerse-Real dishes as the food scripts expect, for a test off the Nutrition5k cafeteria.

    uv run --script scripts/food_nutritionverse_prep.py SRC OUT NUTRITION5K_INGREDIENTS_CSV

SRC is the unpacked Kaggle dataset nutritionverse/nutritionverse-real (251 dishes, every ingredient weighed,
photographed on an iPhone from random angles; the Kaggle download needs no login). OUT gets, for 60 dishes drawn
with seed 7: `img/<dish>/rgb.png` (the dish's first photo, shrunk to 640 px, the size of Nutrition5k's; the full
photos run a 2080 Ti out of memory), `meta/dish_metadata_cafe1.csv` in Nutrition5k's column order, a copy of
Nutrition5k's ingredient table, and `estimates.csv` naming the dishes. Then `food_photo_vlm.py` and
`food_ingredients_table.py` run on OUT unchanged.
"""
import csv, random, re, shutil, sys
from pathlib import Path
from PIL import Image
src = Path(sys.argv[1]); out = Path(sys.argv[2])
rows = list(csv.DictReader((src / "nutritionverse_dish_metadata3.csv").open(encoding="utf-8")))
images = sorted((src / "nutritionverse-manual/nutritionverse-manual/images").glob("*.jpg"))
by_dish = {}
for p in images:
    m = re.match(r"dish_(\d+)_", p.name)
    if m: by_dish.setdefault("dish_" + m.group(1), []).append(p)
rows = [r for r in rows if ("dish_" + r["dish_id"].removeprefix("dish_")) in by_dish and float(r["total_food_weight"]) > 0]
sample = random.Random(7).sample(rows, 60)
(out / "meta").mkdir(parents=True, exist_ok=True); (out / "answers").mkdir(exist_ok=True)
with (out / "meta/dish_metadata_cafe1.csv").open("w", newline="") as h:
    w = csv.writer(h)
    for r in sample:
        d = "dish_" + r["dish_id"].removeprefix("dish_")
        w.writerow([d, r["total_calories"], r["total_food_weight"], r["total_fats"], r["total_carbohydrates"], r["total_protein"]])
(out / "meta/dish_metadata_cafe2.csv").write_text("")
shutil.copy(Path(sys.argv[3]), out / "meta/ingredients_metadata.csv")
with (out / "estimates.csv").open("w", newline="") as h:
    w = csv.writer(h); w.writerow(["dish"])
    for r in sample:
        d = "dish_" + r["dish_id"].removeprefix("dish_"); w.writerow([d])
        (out / "img" / d).mkdir(parents=True, exist_ok=True)
        image = Image.open(by_dish[d][0]).convert("RGB")
        image.thumbnail((640, 640))
        image.save(out / "img" / d / "rgb.png")
print(len(rows), "dishes with photos;", len(sample), "sampled; carbs mean", round(sum(float(r["total_carbohydrates"]) for r in sample)/60, 1), "g")
