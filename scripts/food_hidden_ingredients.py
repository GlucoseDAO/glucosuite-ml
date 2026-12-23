# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""How much of a dish's energy, carbs and fat comes from ingredients a photo usually cannot show.

Nutrition5k weighs every ingredient of a dish (oil, sauce and sugar included). This marks an ingredient as
"usually hidden" when it is a cooking fat, a sauce or dressing, a sweetener, or a seasoning or thickener that is
mixed in, from the fixed list HIDDEN below (the list is the judgement; the arithmetic is here). For each dish it
sums what those ingredients carry and writes one row per dish, then prints the shares over all dishes.

The labels it writes (`hidden_labels.csv`: dish, ingredient, grams, hidden) are what an ingredient model trains on
to flag "this dish likely has oil you cannot see; please check".

    uv run --script scripts/food_hidden_ingredients.py --meta DIR --out DIR
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

# Ingredients a photo usually cannot show, by kind. Names exactly as in Nutrition5k's ingredients_metadata.csv.
HIDDEN = {
    "fat": {"olive oil", "vegetable oil", "oil", "butter", "margarine", "fish oil"},
    "sauce or dressing": {
        "soy sauce", "teriyaki sauce", "barbecue sauce", "pasta sauce", "pizza sauce", "gravy", "pesto",
        "mayonnaise", "mustard", "ketchup", "vinaigrette", "caesar dressing", "french dressing", "italian dressing",
        "ranch dressing", "salad dressing", "tahini", "coconut milk", "cream", "sour cream", "half and half",
        "horseradish", "relish", "chutney",
    },
    "sweetener": {"sugar", "brown sugar", "honey", "syrup", "maple syrup", "agave nectar", "jams"},
    "mixed in": {"salt", "vinegar", "balsamic vinegar", "lemon juice", "corn starch", "flour", "bread crumbs", "broth"},
}
KIND = {name: kind for kind, names in HIDDEN.items() for name in names}
FIELDS = 7  # per ingredient: id, name, grams, kcal, fat, carbs, protein


@dataclass(frozen=True)
class Part:
    name: str
    grams: float
    kcal: float
    fat: float
    carbs: float


@dataclass(frozen=True)
class Dish:
    dish: str
    kcal: float
    grams: float
    fat: float
    carbs: float
    parts: tuple[Part, ...]


def parse_dish(row: list[str]) -> Dish:
    """One line of dish_metadata_cafe*.csv. Refuses a line whose ingredient fields do not come in sevens."""
    head, rest = row[:6], [c for c in row[6:]]
    while rest and rest[-1] == "":
        rest.pop()
    if len(head) < 6 or len(rest) % FIELDS:
        raise ValueError(f"{row[0] if row else '?'}: {len(rest)} ingredient fields, not a multiple of {FIELDS}")
    parts = tuple(
        Part(name=rest[i + 1], grams=float(rest[i + 2]), kcal=float(rest[i + 3]), fat=float(rest[i + 4]),
             carbs=float(rest[i + 5]))
        for i in range(0, len(rest), FIELDS)
    )
    return Dish(head[0], float(head[1]), float(head[2]), float(head[3]), float(head[4]), parts)


def hidden_totals(d: Dish) -> dict[str, float]:
    """What the dish's usually hidden ingredients carry, summed from its parts."""
    hid = [p for p in d.parts if p.name in KIND]
    return {
        "kcal": sum(p.kcal for p in hid), "fat": sum(p.fat for p in hid), "carbs": sum(p.carbs for p in hid),
        "grams": sum(p.grams for p in hid), "n_hidden": float(len(hid)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", type=Path, required=True, help="Nutrition5k's metadata folder")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    known = {r["ingr"] for r in csv.DictReader(open(a.meta / "ingredients_metadata.csv"))}
    missing = sorted(set(KIND) - known)
    if missing:
        print(f"refused: names in HIDDEN that Nutrition5k does not have: {missing}", file=sys.stderr)
        return 2
    dishes = []
    for f in sorted(a.meta.glob("dish_metadata_cafe*.csv")):
        dishes += [parse_dish(r) for r in csv.reader(open(f)) if r]
    a.out.mkdir(parents=True, exist_ok=True)
    tot = {"kcal": 0.0, "fat": 0.0, "carbs": 0.0}
    hid = {"kcal": 0.0, "fat": 0.0, "carbs": 0.0}
    with_hidden = 0
    by_kind: dict[str, float] = {k: 0.0 for k in HIDDEN}
    with open(a.out / "hidden_labels.csv", "w", newline="") as fl, open(a.out / "dish_hidden.csv", "w", newline="") as fd:
        wl, wd = csv.writer(fl), csv.writer(fd)
        wl.writerow(["dish", "ingredient", "grams", "hidden", "kind"])
        wd.writerow(["dish", "kcal", "hidden_kcal", "carbs", "hidden_carbs", "fat", "hidden_fat", "n_hidden"])
        for d in dishes:
            h = hidden_totals(d)
            for p in d.parts:
                wl.writerow([d.dish, p.name, f"{p.grams:.3f}", int(p.name in KIND), KIND.get(p.name, "")])
                if p.name in KIND:
                    by_kind[KIND[p.name]] += p.kcal
            # Totals from the weighed parts: the second cafe's dish lines carry 0 in their header totals.
            whole = {k: sum(getattr(p, k) for p in d.parts) for k in tot}
            wd.writerow([d.dish, f"{whole['kcal']:.2f}", f"{h['kcal']:.2f}", f"{whole['carbs']:.2f}",
                         f"{h['carbs']:.2f}", f"{whole['fat']:.2f}", f"{h['fat']:.2f}", int(h["n_hidden"])])
            with_hidden += h["n_hidden"] > 0
            for k in tot:
                tot[k] += whole[k]
                hid[k] += h[k]
    print(f"dishes {len(dishes)}; with at least one usually hidden ingredient {with_hidden}")
    for k in tot:
        print(f"share of all {k} from hidden ingredients: {100 * hid[k] / tot[k]:.1f} %")
    for k, v in sorted(by_kind.items(), key=lambda x: -x[1]):
        print(f"  hidden kcal by kind, {k}: {100 * v / tot['kcal']:.1f} % of all kcal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
