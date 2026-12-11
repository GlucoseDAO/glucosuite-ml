# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11", "requests>=2.32"]
# ///
"""Download a fixed sample of MM-Food-100K photos, shrunk to a short side of 512 px, with their nutrition labels.

    uv run --script scripts/fetch_mm_food_photos.py --table MM-Food-100K.csv --out DIR [--n 20000] [--workers 8]

MM-Food-100K (https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K, OpenRAIL-M) is a table of 100,000 food
photos, mostly taken with phones, each with a URL and labels written by GPT-4o or Qwen-max and checked by the people
who sent the photo. The labels are a big model's estimates, not weighed food: training on them teaches a small model
what the big one sees. Only home and restaurant food is sampled (packaged food and raw produce are photos of
packets and heaps, which say little about a plate). The sample is fixed by `--seed`.

Written to DIR: `img/<id>.jpg` (JPEG quality 90; id = the row's number in the table) and `labels.csv` (id, kcal,
carbs, protein, fat in grams and kcal; mass in grams only when every portion of the row is written in grams, else
empty; dish, food type, URL). A photo already on disk is not fetched again, so a stopped run resumes. A photo that
cannot be fetched or read is left out of `labels.csv` and counted in `failed.csv` by reason.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEEP_TYPES = ("Homemade food", "Restaurant food")
NUTR = {"kcal": "calories_kcal", "carbs": "carbohydrate_g", "protein": "protein_g", "fat": "fat_g"}
GRAMS = re.compile(r"^[^:]+:\s*(\d+(?:\.\d+)?)\s*g\s*$", re.I)


def parse_labels(row: dict) -> dict | None:
    """kcal, carbs, protein, fat (and mass when every portion is in grams) of one table row; None when any of the
    four nutrients is missing, not a number, or below zero."""
    try:
        prof = json.loads(row["nutritional_profile"])
        out = {k: float(prof[v]) for k, v in NUTR.items()}
    except (ValueError, KeyError, TypeError):
        return None
    if any(v < 0 for v in out.values()):
        return None
    try:
        parts = json.loads(row["portion_size"])
    except ValueError:
        parts = []
    grams = [GRAMS.match(str(p)) for p in parts]
    out["mass"] = sum(float(m.group(1)) for m in grams) if parts and all(grams) else None
    return out


def sample(rows: list[dict], n: int, seed: int) -> list[tuple[int, dict, dict]]:
    """(row number, row, labels) of n rows of the kept food types with usable labels, in row order."""
    ok = [(i, r, lab) for i, r in enumerate(rows)
          if r["food_type"] in KEEP_TYPES and (lab := parse_labels(r)) is not None]
    pick = sorted(random.Random(seed).sample(range(len(ok)), min(n, len(ok))))
    return [ok[k] for k in pick]


def shrink(data: bytes, short: int = 512) -> bytes:
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    s = short / min(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    import requests
    rows = list(csv.DictReader(args.table.open(newline="")))
    picked = sample(rows, args.n, args.seed)
    img = args.out / "img"
    img.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    def fetch(item):
        i, row, _ = item
        dest = img / f"{i}.jpg"
        if dest.is_file():
            return i, None
        try:
            r = session.get(row["image_url"], timeout=60)
            if r.status_code != 200:
                return i, f"http {r.status_code}"
            data = shrink(r.content)
        except requests.RequestException as e:
            return i, f"network {type(e).__name__}"
        except Exception as e:  # noqa: BLE001 - an unreadable image is a reason, counted below
            return i, f"image {type(e).__name__}"
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dest)
        return i, None

    failed: dict[int, str] = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for k, (i, why) in enumerate(pool.map(fetch, picked), 1):
            if why:
                failed[i] = why
            if k % 1000 == 0:
                print(f"{k}/{len(picked)} done, {len(failed)} failed", flush=True)
    with (args.out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "mass", "kcal", "carbs", "protein", "fat", "dish", "food_type", "url"])
        for i, row, lab in picked:
            if i not in failed:
                w.writerow([i, "" if lab["mass"] is None else lab["mass"], lab["kcal"], lab["carbs"], lab["protein"],
                            lab["fat"], row["dish_name"], row["food_type"], row["image_url"]])
    with (args.out / "failed.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reason"])
        w.writerows(sorted(failed.items()))
    reasons = Counter(failed.values())
    print(f"{len(picked) - len(failed)} photos with labels; failed {len(failed)}: {dict(sorted(reasons.items()))}")
    if len(failed) > 0.2 * len(picked):
        sys.exit(f"more than a fifth of the photos failed ({len(failed)}): look at failed.csv before training")


if __name__ == "__main__":
    main()
