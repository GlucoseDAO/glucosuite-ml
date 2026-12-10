# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""A nutrition caption for every food photo the encoder heads use, for pairing photos with text (RM13).

    uv run --script scripts/build_food_captions.py --food FOOD_DIR --out OUT_DIR

The photos are `food_encoder_embed.py`'s list (training sets and the three tests); the labels are the ones
`food_encoder_heads.py` reads, so a caption never says more than the targets do. A caption gives the total mass,
then the items with their grams as the dataset has them, then the macros where known:

- Nutrition5k: "430 g: white rice 150 g, chicken thigh 120 g; 62 g carbs, 38 g protein, 14 g fat, 560 kcal";
- NutritionVerse: its item names and grams (`food_item_type_k`, `food_weight_g_k`), then the totals;
- FPB: the item names and grams of its answer; no macros (FPB has none).

Items are listed heaviest first, grams rounded to whole grams, macros to whole grams and kcal. Written to OUT_DIR
(new): `captions.csv` (set, id, caption) and `manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_embed import photos  # noqa: E402
from food_encoder_heads import TESTS, labels, n5k_meta  # noqa: E402


def caption(mass: float | None, items: dict[str, float], macros: dict[str, float | None]) -> str:
    parts = ", ".join(f"{name} {round(g)} g" for name, g in sorted(items.items(), key=lambda kv: (-kv[1], kv[0])) if g >= 0.5)
    head = f"{round(mass)} g" if mass is not None else "unknown weight"
    text = f"{head}: {parts}" if parts else head
    known = [f"{round(macros[k])} g {k}" for k in ("carbs", "protein", "fat") if macros.get(k) is not None]
    if macros.get("kcal") is not None:
        known.append(f"{round(macros['kcal'])} kcal")
    return text + ("; " + ", ".join(known) if known else "")


def nv_items(food: Path) -> dict[int, dict[str, float]]:
    out = {}
    for r in csv.DictReader((food / "nutritionverse-real/data/nutritionverse_dish_metadata3.csv").open()):
        items: dict[str, float] = {}
        k = 1
        while f"food_item_type_{k}" in r:
            name, grams = (r[f"food_item_type_{k}"] or "").strip(), r.get(f"food_weight_g_{k}") or ""
            if name and grams.strip():
                key = name.replace("_", " ").replace("-", " ")
                items[key] = items.get(key, 0.0) + float(grams)
            k += 1
        out[int(r["dish_id"])] = items
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    sets = pl.DataFrame([{"set": s, "id": i} for s, i, _ in photos(args.food)])
    lab = labels(args.food, sets)
    n5k, nv = n5k_meta(args.food), nv_items(args.food)
    fpb = {}
    for line in (args.food / "nutrition5k/finetune/train_fpb.jsonl").open():
        r = json.loads(line)
        fpb[r["dish"]] = {i["name"]: float(i["grams"]) for i in json.loads(r["answer"])["ingredients"]}
    for r in csv.DictReader((args.food / "fpb/test60/truth_items.csv").open()):
        fpb.setdefault(r["plate"], {})[r["class"]] = fpb.get(r["plate"], {}).get(r["class"], 0.0) + float(r["grams"])
    rows = []
    for r in lab.iter_rows(named=True):
        s, i = r["set"], r["id"]
        if s.startswith("n5k"):
            items = n5k[i]["parts"]
        elif s.startswith("nv"):
            items = nv.get(int((r["group"] if s == "nv_train" else i).split("_")[1]), {})
        else:
            items = fpb.get(i, {})
        rows.append({"set": s, "id": i, "caption": caption(r["mass"], items, r)})
    table = pl.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / "captions.csv")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({"food": str(args.food), "code": f"scripts/build_food_captions.py at {commit}",
        "counts": table.group_by("set").len().sort("set").to_dicts(), "tests": list(TESTS)}, indent=1) + "\n")
    print(table.group_by("set").len().sort("set"))


if __name__ == "__main__":
    main()
