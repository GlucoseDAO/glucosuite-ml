# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "accelerate", "bitsandbytes", "pillow", "num2words"]
# ///
"""Carbs from ingredients and a food table, with no training (RM14 on the photo test).

    uv run --script scripts/food_ingredients_table.py --out DIR --model Qwen/Qwen3-VL-4B-Instruct --name qwen3-vl-4b
    uv run --script scripts/food_ingredients_table.py --out DIR --score qwen3-vl-4b,qwen3-vl-2b

DIR is the folder `food_photo_eval.py` filled. A small vision model is asked for the ingredients on the plate and
the grams of each, in two ways: `free`, in its own words, each name then matched to the nearest table name by
spelling; and `pick`, choosing names from the table, which is put in the question. The table is Nutrition5k's own
ingredient table (`meta/ingredients_metadata.csv`, per gram, from USDA), the one the dishes' true values were
computed from: so this measures the naming and the grams, with the table step at its best. Carbs are then the
sum of grams times carbs per gram. With --usda, the table is USDA FoodData Central's SR Legacy instead (about
7,700 generic foods), and each name is matched by shared words, the name's last word required, cooked or raw
chosen by category: what an app shipping that table could do. Answers go to `answers/<dish>.<name>-free.txt` and `-pick.txt`; --score
writes `ingredients/summary.json`, carbs and mass errors beside the model's own direct answer.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_photo_eval import answer, dishes  # noqa: E402

FREE = ("Look at the food photo. List every ingredient on the plate and estimate the grams of each. "
        'Answer with one line of JSON only: {"ingredients": [{"name": string, "grams": number}]}')
PICK = ("Look at the food photo. List every ingredient on the plate and estimate the grams of each. Name each "
        "ingredient with exactly one name from this list: {names}. "
        'Answer with one line of JSON only: {{"ingredients": [{{"name": string, "grams": number}}]}}')


def table(meta: Path, extra: Path | None = None) -> dict[str, dict[str, float]]:
    rows = csv.DictReader((meta / "ingredients_metadata.csv").open())
    foods = {r["ingr"].strip().lower(): {"carbs": float(r["carb(g)"]), "kcal": float(r["cal/g"])} for r in rows}
    if extra:  # name, carbs per gram: more foods beside Nutrition5k's (a name already there keeps its value)
        for r in csv.DictReader(extra.open()):
            foods.setdefault(r["name"].strip().lower(), {"carbs": float(r["carbs_per_g"]), "kcal": float("nan")})
    return foods


# USDA SR Legacy categories left out: baby foods, American Indian foods, branded products, test materials.
USDA_SKIP = {"3", "24", "26", "27"}
# Categories whose plain form is raw; elsewhere a dish's ingredient is usually cooked.
USDA_RAW = {"9", "11", "12", "1", "2", "4"}
STATE = {"raw", "cooked", "boiled", "roasted", "baked", "fried", "grilled", "steamed", "prepared", "broiled", "braised", "stewed"}


# Forms a plain name does not mean: penalised unless the name says them.
PROCESSED = {"flour", "leaf", "leave", "juice", "dried", "dry", "mix", "canned", "frozen", "meatles", "feet", "loaf",
             "dressing", "powder", "sauce", "soup", "baby", "imitation", "dehydrated", "concentrate", "substitute"}


def words(text: str) -> list[str]:
    import unicodedata
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    out = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("oes") or w.endswith("ches") or w.endswith("shes"):
            w = w[:-2]
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        out.append(w)
    return out


class Usda:
    """USDA FoodData Central, SR Legacy (generic foods, carbs per 100 g), and a matcher of plain rules an app could ship."""

    def __init__(self, folder: Path):
        carbs = {}
        with (folder / "food_nutrient.csv").open() as handle:
            for r in csv.DictReader(handle):
                if r["nutrient_id"] == "1005":  # carbohydrate, by difference
                    carbs[r["fdc_id"]] = float(r["amount"]) / 100
        self.foods = []
        for r in csv.DictReader((folder / "food.csv").open()):
            if r["food_category_id"] in USDA_SKIP or r["fdc_id"] not in carbs:
                continue
            segments = [words(s) for s in r["description"].split(",")]
            self.foods.append((r["description"], r["food_category_id"], segments, set(w for s in segments for w in s), carbs[r["fdc_id"]]))
        self.cache: dict[str, tuple[str, float] | None] = {}

    def match(self, name: str) -> tuple[str, float] | None:
        if name in self.cache:
            return self.cache[name]
        want = words(name)
        if not want:
            return None
        head = want[-1]
        stated = STATE & set(want)
        best, best_score = None, 0.0
        for description, category, segments, bag, carbs in self.foods:
            shared = len(set(want) & bag)
            if shared == 0 or head not in bag:
                continue
            first = segments[0]
            score = shared / len(set(want)) - 0.02 * len(bag)
            if set(first) <= set(want):
                score += 2.0
            elif head in first:
                score += 1.0 - 0.4 * (len(first) - 1)
            score -= 0.6 * len((PROCESSED & bag) - set(want))
            if stated:
                score += 0.5 if stated & bag else -0.3
            elif "raw" in bag:
                score += 0.3 if category in USDA_RAW else -0.3
            elif STATE & bag and category not in USDA_RAW:
                score += 0.2
            if score > best_score:
                best, best_score = (description, carbs), score
        self.cache[name] = best
        return best


def ingredients(text: str) -> list[tuple[str, float]] | None:
    """The last JSON object in the answer that carries an `ingredients` list, as (name, grams); None when none does.

    Each `{` is decoded on its own (raw_decode), so text or a stray brace after the object does not lose it: a greedy
    `\\{.*\\}` read Food-R1's answers, which end `]} }`, as one unparseable span."""
    decoder = json.JSONDecoder()
    found = None
    for start in (i for i, c in enumerate(text) if c == "{"):
        try:
            got, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(got, dict) and isinstance(got.get("ingredients"), list):
            found = got
    if found is None:
        return None
    out = []
    for item in found["ingredients"]:
        try:
            # "portion_g": boba-0.8b's own name for the grams, kept as it answers
            out.append((str(item["name"]).strip().lower(), float(item["grams"] if "grams" in item else item["portion_g"])))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def ask(args, names: list[str]):
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from food_photo_vlm import load_model

    test = sorted({row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())})
    processor = AutoProcessor.from_pretrained(args.model)
    model, dtype = load_model(args.model, args.bits)
    questions = {"free": FREE, "pick": PICK.format(names="; ".join(names))}
    for dish in test:
        image = Image.open(args.out / "img" / dish / "rgb.png").convert("RGB")
        for way, question in questions.items():
            path = args.out / "answers" / f"{dish}.{args.name}-{way}.txt"
            if path.exists():
                continue
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
            inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            start = time.time()
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            path.write_text(text + "\n")
            print(f"{dish} {way} {time.time() - start:.1f}s {text.strip()[:100]!r}", flush=True)


def score(args, foods: dict[str, dict[str, float]], usda: Usda | None = None):
    truth = dishes(args.out / "meta")
    test = sorted({row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())})
    names = list(foods)
    summary = []
    for model in args.score.split(","):
        direct = {}
        for d in test:
            direct_path = args.out / "answers" / f"{d}.{model}.txt"
            # A tuned model has no direct answer of its own: only its ingredient answers are scored.
            got = answer(direct_path.read_text()) if direct_path.exists() else None
            try:
                direct[d] = (float(got["carbs_g"]), float(got["mass_g"]))
            except (TypeError, KeyError, ValueError):
                pass
        ways = {"direct answer": direct}
        unmatched = {}
        for way in ("free", "pick"):
            got, missed, total = {}, 0, 0
            for d in test:
                path = args.out / "answers" / f"{d}.{model}-{way}.txt"
                items = ingredients(path.read_text()) if path.exists() else None
                if not items:
                    continue
                carbs = grams = 0.0
                for name, g in items:
                    total += 1
                    if usda is not None:
                        found = usda.match(name)
                        if found is None:
                            missed += 1
                            continue
                        carbs += g * found[1]
                        grams += g
                        continue
                    hit = name if name in foods else (difflib.get_close_matches(name, names, n=1, cutoff=0.6) or [None])[0]
                    if hit is None:
                        missed += 1
                        continue
                    carbs += g * foods[hit]["carbs"]
                    grams += g
                got[d] = (carbs, grams)
            ways[f"ingredients, {way}"] = got
            unmatched[way] = f"{missed} of {total} names matched no table name"
        for way, got in ways.items():
            if not got:
                continue
            errors = [got[d][0] - truth[d]["carbs_g"] for d in got]
            shares = [got[d][0] / got[d][1] - truth[d]["carbs_g"] / truth[d]["mass_g"] for d in got if got[d][1] > 0]
            row = {"model": model, "way": way, "dishes": len(got),
                   "carbs_mae_g": round(statistics.mean(map(abs, errors)), 1),
                   "carbs_bias_g": round(statistics.mean(errors), 1),
                   "carbs_within_10g": round(sum(abs(e) <= 10 for e in errors) / len(errors), 3),
                   "carb_share_mae_pts": round(100 * statistics.mean(map(abs, shares)), 1),
                   "mass_mae_g": round(statistics.mean(abs(got[d][1] - truth[d]["mass_g"]) for d in got), 1)}
            if way.startswith("ingredients"):
                row["unmatched"] = unmatched[way.split(", ")[1]]
            summary.append(row)
    folder = args.out / "ingredients"
    folder.mkdir(exist_ok=True)
    if usda is not None:
        (folder / "usda_matches.tsv").write_text("".join(f"{k}\t{v[0] if v else ''}\t{v[1] if v else ''}\n" for k, v in sorted(usda.cache.items())))
    (folder / ("summary_usda.json" if usda is not None else "summary_extra.json" if args.extra_table else "summary.json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--name")
    parser.add_argument("--score")
    parser.add_argument("--bits", type=int, choices=[16, 8, 4], default=16, help="weights in 8 or 4 bits for a model too big for the card")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--extra-table", type=Path, help="CSV name,carbs_per_g of foods to add to Nutrition5k's table")
    parser.add_argument("--usda", type=Path, help="SR Legacy CSV folder: score against the USDA table instead of Nutrition5k's")
    args = parser.parse_args()
    foods = table(args.out / "meta", args.extra_table)
    if args.model:
        ask(args, list(foods))
    if args.score:
        score(args, foods, Usda(args.usda) if args.usda else None)


if __name__ == "__main__":
    main()
