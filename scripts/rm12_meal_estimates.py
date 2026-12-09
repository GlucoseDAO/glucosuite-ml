# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""A food model's ingredient lists for the CGMacros meal photos, priced into macros for `rm12_meal_rise.py --estimates`.

    uv run --script scripts/rm12_meal_estimates.py --food DIR --name NAME [--extra-table CSV] --out EST.csv

DIR is the food folder laid out for `food_ingredients_table.py` (its `estimates.csv` lists dish, subject, meal;
the answers are `answers/<dish>.<NAME>-free.txt`). Each listed item is priced with Nutrition5k's table (and the
extra table, if given) as `food_ingredients_table.py --score` does: carbs in grams, kcal (not known for an extra
table's foods, so NaN there), and the grams listed. A name the table lacks adds nothing and is counted. A meal whose answer is missing or has no list
gets no row, and the count says how many; `rm12_meal_rise.py` then leaves it out and says so.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_ingredients_table import ingredients, table  # noqa: E402

FIELDS = ("carbs", "kcal")  # what the food table holds per gram


def price(items: list[tuple[str, float]], foods: dict[str, dict[str, float]], names: list[str]) -> tuple[dict, int]:
    out = {f"est_{k}": 0.0 for k in FIELDS} | {"est_grams": 0.0}
    missed = 0
    for name, grams in items:
        out["est_grams"] += grams
        hit = name if name in foods else (difflib.get_close_matches(name, names, n=1, cutoff=0.6) or [None])[0]
        if hit is None:
            missed += 1
            continue
        for key in FIELDS:
            out[f"est_{key}"] += grams * foods[hit][key]
    return out, missed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--extra-table", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    foods = table(args.food / "meta", args.extra_table)
    names = list(foods)
    rows, missing, items_total, items_missed = [], 0, 0, 0
    for r in csv.DictReader((args.food / "estimates.csv").open()):
        path = args.food / "answers" / f"{r['dish']}.{args.name}-free.txt"
        items = ingredients(path.read_text()) if path.exists() else None
        if not items:
            missing += 1
            continue
        priced, missed = price(items, foods, names)
        items_total += len(items)
        items_missed += missed
        rows.append({"subject": int(r["subject"]), "meal": int(r["meal"]), **{k: round(v, 2) for k, v in priced.items()}})
    if not rows:
        sys.exit(f"no answers named {args.name} in {args.food / 'answers'}; refusing to write an empty file")
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} meals priced, {missing} without a list; {items_missed} of {items_total} names matched no table food")


if __name__ == "__main__":
    main()
