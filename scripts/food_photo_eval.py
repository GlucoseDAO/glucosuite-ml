#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["python-dotenv>=1.0"]
# ///
"""Score carbohydrate estimates from food photos against measured dishes (Nutrition5k).

    uv run scripts/food_photo_eval.py --out DIR [--dishes 60] [--seed 7] [--estimators claude,codex] [--parallel 4]
    uv run scripts/food_photo_eval.py --out DIR --keep-dishes --estimators claude-sonnet,claude-haiku

--keep-dishes scores the dishes DIR's `estimates.csv` already names, photos and truth from DIR (a folder
`food_nutritionverse_prep.py` laid out), instead of drawing from Nutrition5k. `claude` is Opus.
`or:<model id>` asks a model on OpenRouter (its API, the photo inline; `orc:` also asks an 80 % range and a confidence), the key from OPENROUTER_API_KEY or
the clone's git-ignored `.env`: `--estimators or:qwen/qwen3.8-27b,or:z-ai/glm-5.4`.

Nutrition5k (Google, CC BY 4.0) weighed every ingredient of about 5,000 cafeteria dishes and photographed
them from above. This takes a seeded sample of its test split that has an overhead photo, asks each
estimator for carbohydrates, mass, fat, protein and calories from the photo alone, and scores the answers.

Estimators are command-line models run once per photo; each answer is cached in DIR, so a run that stops
goes on where it stopped. Only this public dataset's photos are sent to them: never a person's own photo.
"""
from __future__ import annotations

import argparse
import base64
import csv
import os
import json
import random
import re
import statistics
import subprocess
import urllib.request
from pathlib import Path

BUCKET = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
LISTING = "https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o"
FIELDS = ("kcal", "mass_g", "fat_g", "carbs_g", "protein_g")
PROMPT = ("Look at the food photo{where}. Estimate the total carbohydrates in grams of everything on the plate, "
          "and also its total mass in grams, fat, protein and calories. Answer with one line of JSON only: "
          '{{"carbs_g": number, "mass_g": number, "fat_g": number, "protein_g": number, "kcal": number, '
          '"items": [short strings]}}')
# The same question, also asking how sure the model is: an 80 % range for carbs and mass, and a confidence 0 to 1.
PROMPT_CONF = PROMPT.replace('"items": [short strings]}}', '"items": [short strings], "carbs_low": number, '
                             '"carbs_high": number, "mass_low": number, "mass_high": number, "confidence": number}}') + (
    " carbs_low..carbs_high and mass_low..mass_high are ranges you are 80 % sure hold the true value; confidence is "
    "0 to 1, how sure you are of carbs_g.")
ESTIMATORS = {
    "claude": lambda image: ["claude", "-p", PROMPT.format(where=f" at {image}"), "--allowedTools", "Read",
                             "--add-dir", str(image.parent), "--model", "claude-opus-5-5", "--output-format", "text"],
    **{f"claude-{size}": (lambda size: lambda image: [
        "claude", "-p", PROMPT.format(where=f" at {image}"), "--allowedTools", "Read", "--add-dir", str(image.parent),
        "--model", f"claude-{size}-5-5", "--output-format", "text"])(size) for size in ("sonnet", "haiku")},
    "codex": lambda image: ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-m", "gpt-6.2-astra",
                            PROMPT.format(where=" attached"), "-i", str(image)],
}


def mean_present(group: list[dict], field: str):
    """The mean of one field over the answers of a group that carry it; None when none of them does.

    An estimator may answer carbohydrates and leave mass or calories out. Averaging such a group with
    `float(None)` ended the whole scoring run (30 December), and filling the gap with a zero would have been
    worse: a missing value is unknown, not nought.
    """
    values = [float(r[f"est_{field}"]) for r in group if r.get(f"est_{field}") is not None]
    return statistics.mean(values) if values else None


def summary_row(name: str, scored: list[dict]) -> dict:
    """One estimator's line of the summary, scored over the dishes it answered.

    Carbohydrates are scored over every row here, which the caller has already filtered to answers that carry
    them. Mass and calories are scored over the rows that carry those, with the count beside each: an estimator
    that never gives them reads `None` and `0`, never a number that looks measured.
    """
    errors = [float(r["est_carbs_g"]) - r["true_carbs_g"] for r in scored]
    row = {
        "estimator": name, "dishes": len(scored),
        "carbs_mae_g": round(statistics.mean(map(abs, errors)), 2),
        "carbs_bias_g": round(statistics.mean(errors), 2),
        "carbs_within_10g": round(sum(abs(e) <= 10 for e in errors) / len(errors), 3),
        "carbs_within_20pct_or_5g": round(sum(abs(e) <= max(5, 0.2 * r["true_carbs_g"]) for e, r in zip(errors, scored)) / len(errors), 3),
    }
    for field in ("mass_g", "kcal"):
        have = [r for r in scored if r.get(f"est_{field}") is not None]
        row[f"{field}_mae"] = round(statistics.mean(abs(float(r[f"est_{field}"]) - r[f"true_{field}"]) for r in have), 2) if have else None
        row[f"{field}_dishes"] = len(have)
    return row


def openrouter_key() -> str:
    """OPENROUTER_API_KEY from the environment, else from the clone's git-ignored .env (python-dotenv); never printed."""
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is neither set nor in .env")
    return os.environ["OPENROUTER_API_KEY"]


def openrouter(model: str, image: Path, key: str, prompt: str = PROMPT) -> str:
    """One answer from an OpenRouter model for the photo: its text, then a line with the call's tokens and cost."""
    body = {"model": model, "max_tokens": 16000, "usage": {"include": True},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt.format(where="")},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()}}]}]}
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.loads(response.read())
    usage = reply.get("usage", {})
    return (reply["choices"][0]["message"].get("content") or "") + \
        f"\nUSAGE {json.dumps({k: usage.get(k) for k in ('prompt_tokens', 'completion_tokens', 'cost')})}\n"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def dishes(meta: Path) -> dict[str, dict[str, float]]:
    """Measured totals per dish, from the two metadata tables (their first six columns)."""
    truth = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        path = meta / name
        if not path.exists():
            path.write_bytes(fetch(f"{BUCKET}/metadata/{name}"))
        for row in csv.reader(path.open()):
            truth[row[0]] = dict(zip(FIELDS, map(float, row[1:6])))
    return truth


def overhead(meta: Path) -> set[str]:
    """Dishes that have an overhead photo: the bucket's listing, cached."""
    cache = meta / "overhead_ids.txt"
    if cache.exists():
        return set(cache.read_text().split())
    found, token = set(), ""
    prefix = "nutrition5k_dataset/imagery/realsense_overhead/"
    while True:
        query = f"?prefix={prefix}&fields=nextPageToken,items(name)&maxResults=1000" + (f"&pageToken={token}" if token else "")
        page = json.loads(fetch(LISTING + query))
        for item in page.get("items", []):
            if item["name"].endswith("/rgb.png"):
                found.add(item["name"][len(prefix):].split("/")[0])
        token = page.get("nextPageToken", "")
        if not token:
            break
    cache.write_text("\n".join(sorted(found)) + "\n")
    return found


def safe(name: str) -> str:
    """An estimator's name as a file name: an OpenRouter model id's slashes and colons replaced."""
    return name.replace("/", "_").replace(":", "_")


def answer(text: str) -> dict | None:
    """The last JSON object in a model's output that names carbs."""
    for match in reversed(re.findall(r"\{[^{}]*\"carbs_g\"[^{}]*(?:\[[^\]]*\][^{}]*)?\}", text)):
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dishes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--estimators", default="claude,codex")
    parser.add_argument("--keep-dishes", action="store_true", help="score the dishes DIR/estimates.csv names")
    parser.add_argument("--parallel", type=int, default=1, help="estimator calls at once")
    parser.add_argument("--answers-only", action="store_true",
                        help="cache the answers and stop: for photos whose truth is not Nutrition5k's tables (CGMacros)")
    args = parser.parse_args()
    meta, images, answers = args.out / "meta", args.out / "img", args.out / "answers"
    for folder in (meta, images, answers):
        folder.mkdir(parents=True, exist_ok=True)

    truth = dishes(meta)
    if args.keep_dishes:
        sample = list(dict.fromkeys(row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())))
        print(f"scoring the {len(sample)} dishes {args.out / 'estimates.csv'} names")
    else:
        split = meta / "rgb_test_ids.txt"
        if not split.exists():
            split.write_bytes(fetch(f"{BUCKET}/dish_ids/splits/rgb_test_ids.txt"))
        pool = sorted(set(split.read_text().split()) & overhead(meta) & {d for d, t in truth.items() if t["mass_g"] > 0})
        sample = random.Random(args.seed).sample(pool, min(args.dishes, len(pool)))
        print(f"{len(pool)} test dishes with an overhead photo; scoring {len(sample)}")

    names = args.estimators.split(",")
    calls = []
    for dish in sample:
        image = images / dish / "rgb.png"
        if not image.exists():
            image.parent.mkdir(exist_ok=True)
            image.write_bytes(fetch(f"{BUCKET}/imagery/realsense_overhead/{dish}/rgb.png"))
        calls += [(name, image, answers / f"{dish}.{safe(name)}.txt") for name in names if not (answers / f"{dish}.{safe(name)}.txt").exists()]

    key = openrouter_key() if any(n.startswith(("or:", "orc:")) for n in names) else ""

    def call(job):
        name, image, cached = job
        if name.startswith(("or:", "orc:")):
            conf = name.startswith("orc:")
            try:
                cached.write_text(openrouter(name.split(":", 1)[1], image, key, PROMPT_CONF if conf else PROMPT))
                print(f"{cached.name} 0", flush=True)
            except Exception as error:  # left uncached, so a rerun asks again
                print(f"{cached.name} failed: {type(error).__name__}: {str(error)[:200]}", flush=True)
            return
        run = subprocess.run(ESTIMATORS[name](image), capture_output=True, text=True, timeout=600, cwd=args.out)
        cached.write_text(run.stdout + ("\n" + run.stderr[-2000:] if run.returncode else ""))
        print(f"{cached.name} {run.returncode}", flush=True)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(args.parallel) as pool_:
        list(pool_.map(call, calls))
    if args.answers_only:
        print(f"answers cached in {answers}; not scored (--answers-only)")
        return

    rows = []
    for dish in sample:
        for name in names:
            cached = answers / f"{dish}.{safe(name)}.txt"
            got = answer(cached.read_text()) if cached.exists() else None
            rows.append({"dish": dish, "estimator": name, **{f"true_{f}": truth[dish][f] for f in FIELDS},
                         **{f"est_{f}": (got or {}).get(f) for f in FIELDS}, "items": json.dumps((got or {}).get("items"))})
    with (args.out / "estimates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for name in names + ["mean of all"]:
        if name == "mean of all":
            by_dish = {}
            for row in rows:
                if row["est_carbs_g"] is not None:
                    by_dish.setdefault(row["dish"], []).append(row)
            scored = [{**group[0], **{f"est_{f}": mean_present(group, f) for f in FIELDS}}
                      for group in by_dish.values() if len(group) == len(names)]
        else:
            scored = [r for r in rows if r["estimator"] == name and r["est_carbs_g"] is not None]
        if not scored:
            continue
        summary.append(summary_row(name, scored))
    summary.append({"estimator": "always the test mean", "dishes": len(sample),
                    "carbs_mae_g": round(statistics.mean(abs(truth[d]["carbs_g"] - statistics.mean(truth[s]["carbs_g"] for s in sample)) for d in sample), 2)})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
