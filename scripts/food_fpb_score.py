# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Score models on the Food Portion Benchmark test folder: grams per plate and per item, carbs only where derived.

    uv run --script scripts/food_fpb_score.py --out DIR --classes docs/food/fpb_classes.csv --score NAME,NAME

DIR is what `food_fpb_prep.py` wrote. The measured truth is each item's class and grams (`truth_items.csv`).

- Plate grams: from the model's direct answer (`<dish>.<NAME>.txt`, its "mass_g") and from its ingredient
  list (`<dish>.<NAME>-free.txt`, the grams summed), each where it exists.
- Per item: each true item is matched to one listed item of the model by name: the class name and its aliases
  in the class file (written before any answer was read), against the model's name, by shared words (stems)
  or spelling (difflib ratio), best pairs first, a pair kept at 0.5 or more. Reported: the share of true items
  matched, the grams error over matched items, and the grams error with an unmatched item counted as 0 g.
  An ingredient-level list (rice, beef, sour cream) matches a dish class (beef stroganoff) only in part; that
  is a real difference between the two ways of answering, and the match share shows it.
- Carbs: derived, only for plates whose every class is a plain USDA food; the count of such plates is given.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_ingredients_table import ingredients, table, words  # noqa: E402
from food_photo_eval import answer  # noqa: E402


def similarity(name: str, candidates: list[str]) -> float:
    best = 0.0
    a = set(words(name))
    for c in candidates:
        b = set(words(c))
        overlap = len(a & b) / len(b) if b else 0.0
        best = max(best, overlap, difflib.SequenceMatcher(None, name.lower(), c.lower()).ratio())
    return best


def match(truth: list[tuple[str, float]], listed: list[tuple[str, float]], aliases: dict[str, list[str]]):
    """[(true class, true grams, matched grams or None)], best pairs first, each listed item used once."""
    pairs = sorted(((similarity(n, aliases[c]), i, j) for i, (c, _) in enumerate(truth) for j, (n, _) in enumerate(listed)), reverse=True)
    used_t, used_l, got = set(), set(), {}
    for s, i, j in pairs:
        if s < 0.5:
            break
        if i in used_t or j in used_l:
            continue
        used_t.add(i)
        used_l.add(j)
        got[i] = listed[j][1]
    return [(c, g, got.get(i)) for i, (c, g) in enumerate(truth)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--score", required=True)
    args = parser.parse_args()
    aliases = {r["class"]: [r["class"].replace("_", " ")] + [a for a in r["aliases"].split(";") if a]
               for r in csv.DictReader(args.classes.open())}
    truth: dict[str, list[tuple[str, float]]] = {}
    for r in csv.DictReader((args.out / "truth_items.csv").open()):
        truth.setdefault(r["plate"], []).append((r["class"], float(r["grams"])))
    carbs = {row[0]: float(row[4]) for row in csv.reader((args.out / "meta" / "dish_metadata_cafe1.csv").open())}
    foods = table(args.out / "meta")
    names = list(foods)
    summary = []
    for model in args.score.split(","):
        row = {"model": model}
        direct = {}
        for plate in truth:
            path = args.out / "answers" / f"{plate}.{model}.txt"
            got = answer(path.read_text()) if path.exists() else None
            try:
                direct[plate] = (float(got["mass_g"]), float(got["carbs_g"]))
            except (TypeError, KeyError, ValueError):
                pass
        if direct:
            row["direct_plates"] = len(direct)
            row["direct_plate_grams_mae"] = round(statistics.mean(abs(direct[p][0] - sum(g for _, g in truth[p])) for p in direct), 1)
            derived = [p for p in direct if not math.isnan(carbs[p])]
            if derived:
                row["direct_carbs_mae_g_derived"] = f"{statistics.mean(abs(direct[p][1] - carbs[p]) for p in derived):.1f} on {len(derived)} plates"
        listed = {}
        for plate in truth:
            path = args.out / "answers" / f"{plate}.{model}-free.txt"
            items = ingredients(path.read_text()) if path.exists() else None
            if items:
                listed[plate] = items
        if listed:
            matched = [m for p in listed for m in match(truth[p], listed[p], aliases)]
            hits = [(g, h) for _, g, h in matched if h is not None]
            row["list_plates"] = len(listed)
            row["list_plate_grams_mae"] = round(statistics.mean(abs(sum(g for _, g in listed[p]) - sum(g for _, g in truth[p])) for p in listed), 1)
            row["items_matched"] = f"{len(hits)} of {len(matched)}"
            row["item_grams_mae_matched"] = round(statistics.mean(abs(h - g) for g, h in hits), 1) if hits else None
            row["item_grams_mae_all"] = round(statistics.mean(abs((h or 0.0) - g) for _, g, h in matched), 1)
            derived = [p for p in listed if not math.isnan(carbs[p])]
            if derived:
                est = []
                for p in derived:
                    c = 0.0
                    for n, g in listed[p]:
                        hit = n if n in foods else (difflib.get_close_matches(n, names, n=1, cutoff=0.6) or [None])[0]
                        c += g * foods[hit]["carbs"] if hit else 0.0
                    est.append(abs(c - carbs[p]))
                row["list_carbs_mae_g_derived"] = f"{statistics.mean(est):.1f} on {len(derived)} plates"
        summary.append(row)
    mean_mass = statistics.mean(sum(g for _, g in t) for t in truth.values())
    summary.append({"model": "always the mean plate", "direct_plate_grams_mae": round(statistics.mean(abs(sum(g for _, g in t) - mean_mass) for t in truth.values()), 1)})
    (args.out / "fpb_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
