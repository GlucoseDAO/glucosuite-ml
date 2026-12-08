# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "accelerate", "pillow", "num2words"]
# ///
"""Carbs from ingredients and a food table, with no training (RM14 on the photo test).

    uv run --script scripts/food_ingredients_table.py --out DIR --model Qwen/Qwen3-VL-4B-Instruct --name qwen3-vl-4b
    uv run --script scripts/food_ingredients_table.py --out DIR --score qwen3-vl-4b,qwen3-vl-2b

DIR is the folder `food_photo_eval.py` filled. A small vision model is asked for the ingredients on the plate and
the grams of each, in two ways: `free`, in its own words, each name then matched to the nearest table name by
spelling; and `pick`, choosing names from the table, which is put in the question. The table is Nutrition5k's own
ingredient table (`meta/ingredients_metadata.csv`, per gram, from USDA), the one the dishes' true values were
computed from: so this measures the naming and the grams, with the table step at its best. Carbs are then the
sum of grams times carbs per gram. Answers go to `answers/<dish>.<name>-free.txt` and `-pick.txt`; --score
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


def table(meta: Path) -> dict[str, dict[str, float]]:
    rows = csv.DictReader((meta / "ingredients_metadata.csv").open())
    return {r["ingr"].strip().lower(): {"carbs": float(r["carb(g)"]), "kcal": float(r["cal/g"])} for r in rows}


def ingredients(text: str) -> list[tuple[str, float]] | None:
    for match in reversed(re.findall(r"\{.*\}", text, flags=re.S)):
        try:
            got = json.loads(match)
        except json.JSONDecodeError:
            continue
        out = []
        for item in got.get("ingredients", []):
            try:
                out.append((str(item["name"]).strip().lower(), float(item["grams"])))
            except (KeyError, TypeError, ValueError):
                continue
        return out
    return None


def ask(args, names: list[str]):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    test = sorted({row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())})
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype, device_map="cuda").eval()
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
                out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
            text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            path.write_text(text + "\n")
            print(f"{dish} {way} {time.time() - start:.1f}s {text.strip()[:100]!r}", flush=True)


def score(args, foods: dict[str, dict[str, float]]):
    truth = dishes(args.out / "meta")
    test = sorted({row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())})
    names = list(foods)
    summary = []
    for model in args.score.split(","):
        direct = {}
        for d in test:
            got = answer((args.out / "answers" / f"{d}.{model}.txt").read_text())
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
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--name")
    parser.add_argument("--score")
    args = parser.parse_args()
    foods = table(args.out / "meta")
    if args.model:
        ask(args, list(foods))
    if args.score:
        score(args, foods)


if __name__ == "__main__":
    main()
