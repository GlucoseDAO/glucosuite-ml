# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11", "requests>=2.32", "polars>=1.0"]
# ///
"""Download recipe photos with nutrition per serving, shrunk to a short side of 512 px, in MM-Food's shape.

    uv run --script scripts/fetch_recipe_photos.py --source foodcom --table recipes.parquet --out DIR [--n 50000]
    uv run --script scripts/fetch_recipe_photos.py --source datahive --table recipes-with-nutrition.csv --out DIR

Two sources, each a recipe with a photo and the nutrition of one serving:

- foodcom: Food.com recipes and reviews (https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews,
  `recipes.parquet`; Food.com's own terms, research use). Calories, CarbohydrateContent, ProteinContent, FatContent
  are per serving as the site lists them; RecipeServings says how many. No mass.
- datahive: https://huggingface.co/datasets/datahiveai/recipes-with-nutrition (CC BY-NC 4.0), recipes from Food
  Network, Allrecipes, Food.com and others, with nutrients of the whole recipe computed from its ingredients
  (ENERC_KCAL, CHOCDF, PROCNT, FAT) and its total weight. Divided here by `servings`, mass included.

These labels are a recipe's arithmetic, not a weighed plate: the photo may show the whole dish, a serving or a
styled close-up. They teach what a dish is and how rich it is per serving, not the portion in a photo.

A recipe is kept only when it has a photo URL, 1 to 20 servings, every nutrient a number at or above zero, and
20 to 2,500 kcal per serving; the rest is counted by reason, never dropped silently. The sample is fixed by
`--seed`. Written to DIR: `img/<id>.jpg` (JPEG quality 90; id = the source's recipe id, prefixed `fc` or `dh`),
`labels.csv` (id, mass, kcal, carbs, protein, fat, dish, source, url; mass empty where unknown) and `failed.csv`
(id, reason). A photo already on disk is not fetched again, so a stopped run resumes.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_mm_food_photos import shrink  # noqa: E402

MAX_SERVINGS = 20
KCAL = (20.0, 2500.0)


def check(lab: dict) -> str | None:
    """Why one recipe's per-serving labels are unusable, or None when they are usable."""
    for k in ("kcal", "carbs", "protein", "fat"):
        v = lab.get(k)
        if v is None or v != v:
            return f"no {k}"
        if v < 0:
            return f"negative {k}"
    if not KCAL[0] <= lab["kcal"] <= KCAL[1]:
        return "kcal per serving out of range"
    return None


def servings_of(v) -> float | None:
    try:
        s = float(v)
    except (TypeError, ValueError):
        return None
    return s if 1 <= s <= MAX_SERVINGS else None


def foodcom_rows(table: Path) -> tuple[list[dict], Counter]:
    import polars as pl
    cols = ["RecipeId", "Name", "Images", "RecipeServings", "Calories", "CarbohydrateContent", "ProteinContent",
            "FatContent"]
    t = pl.read_parquet(table, columns=cols).to_dicts()
    out, why = [], Counter()
    for r in t:
        imgs = r["Images"]
        if not imgs or not str(imgs[0]).startswith("http"):
            why["no photo"] += 1
            continue
        if servings_of(r["RecipeServings"]) is None:
            why["servings missing or over 20"] += 1
            continue
        lab = {"mass": None, "kcal": r["Calories"], "carbs": r["CarbohydrateContent"],
               "protein": r["ProteinContent"], "fat": r["FatContent"]}
        if (bad := check(lab)) is not None:
            why[bad] += 1
            continue
        out.append({"id": f"fc{int(r['RecipeId'])}", "dish": r["Name"], "source": "food.com", "url": str(imgs[0]),
                    **lab})
    return out, why


def datahive_labels(row: dict) -> tuple[dict | None, str | None]:
    """Per-serving labels of one datahive row, or None with the reason."""
    s = servings_of(row.get("servings"))
    if s is None:
        return None, "servings missing or over 20"
    try:
        tn = json.loads(row["total_nutrients"])
        total = {"kcal": tn["ENERC_KCAL"]["quantity"], "carbs": tn["CHOCDF"]["quantity"],
                 "protein": tn["PROCNT"]["quantity"], "fat": tn["FAT"]["quantity"]}
    except (KeyError, TypeError, ValueError):
        return None, "nutrients unreadable"
    lab = {k: float(v) / s for k, v in total.items()}
    try:
        lab["mass"] = float(row["total_weight_g"]) / s
    except (TypeError, ValueError):
        lab["mass"] = None
    bad = check(lab)
    return (None, bad) if bad else (lab, None)


def datahive_rows(table: Path) -> tuple[list[dict], Counter]:
    csv.field_size_limit(10**9)
    out, why, seen = [], Counter(), set()
    with table.open(newline="", encoding="utf-8") as h:
        for k, r in enumerate(csv.DictReader(h)):
            url = r.get("image_url") or ""
            if not url.startswith("http"):
                why["no photo"] += 1
                continue
            if url in seen:
                why["photo repeated"] += 1
                continue
            lab, bad = datahive_labels(r)
            if bad:
                why[bad] += 1
                continue
            seen.add(url)
            out.append({"id": f"dh{k}", "dish": r["recipe_name"], "source": r.get("source", ""), "url": url, **lab})
    return out, why


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", choices=["foodcom", "datahive"], required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=0, help="recipes to sample; 0 takes every usable one")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    import requests
    rows, why = (foodcom_rows if args.source == "foodcom" else datahive_rows)(args.table)
    print(f"{len(rows)} usable recipes; left out: {dict(sorted(why.items()))}", flush=True)
    if args.n and args.n < len(rows):
        keep = sorted(random.Random(args.seed).sample(range(len(rows)), args.n))
        rows = [rows[k] for k in keep]
    img = args.out / "img"
    img.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    def fetch(row):
        dest = img / f"{row['id']}.jpg"
        if dest.is_file():
            return row["id"], None
        try:
            r = session.get(row["url"], timeout=60)
            if r.status_code != 200:
                return row["id"], f"http {r.status_code}"
            data = shrink(r.content)
        except requests.RequestException as e:
            return row["id"], f"network {type(e).__name__}"
        except Exception as e:  # noqa: BLE001 - an unreadable image is a reason, counted below
            return row["id"], f"image {type(e).__name__}"
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dest)
        return row["id"], None

    failed: dict[str, str] = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for k, (i, bad) in enumerate(pool.map(fetch, rows), 1):
            if bad:
                failed[i] = bad
            if k % 5000 == 0:
                print(f"{k}/{len(rows)} done, {len(failed)} failed", flush=True)
    with (args.out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "mass", "kcal", "carbs", "protein", "fat", "dish", "source", "url"])
        for r in rows:
            if r["id"] not in failed:
                w.writerow([r["id"], "" if r["mass"] is None else round(r["mass"], 1), round(r["kcal"], 1),
                            round(r["carbs"], 1), round(r["protein"], 1), round(r["fat"], 1), r["dish"], r["source"],
                            r["url"]])
    with (args.out / "failed.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reason"])
        w.writerows(sorted(failed.items()))
    print(f"{len(rows) - len(failed)} photos with labels; failed {len(failed)}: "
          f"{dict(sorted(Counter(failed.values()).items()))}")
    if len(failed) > 0.2 * len(rows):
        sys.exit(f"more than a fifth of the photos failed ({len(failed)}): look at failed.csv before training")


if __name__ == "__main__":
    main()
