#!/usr/bin/env python3
"""Score carbohydrate estimates from food photos against measured dishes (Nutrition5k).

    python3 scripts/food_photo_eval.py --out DIR [--dishes 60] [--seed 7] [--estimators claude,codex]

Nutrition5k (Google, CC BY 4.0) weighed every ingredient of about 5,000 cafeteria dishes and photographed
them from above. This takes a seeded sample of its test split that has an overhead photo, asks each
estimator for carbohydrates, mass, fat, protein and calories from the photo alone, and scores the answers.

Estimators are command-line models run once per photo; each answer is cached in DIR, so a run that stops
goes on where it stopped. Only this public dataset's photos are sent to them: never a person's own photo.
"""
from __future__ import annotations

import argparse
import csv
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
ESTIMATORS = {
    "claude": lambda image: ["claude", "-p", PROMPT.format(where=f" at {image}"), "--allowedTools", "Read",
                             "--add-dir", str(image.parent), "--model", "claude-opus-5-5", "--output-format", "text"],
    "codex": lambda image: ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-m", "gpt-6.2-astra",
                            PROMPT.format(where=" attached"), "-i", str(image)],
}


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
    args = parser.parse_args()
    meta, images, answers = args.out / "meta", args.out / "img", args.out / "answers"
    for folder in (meta, images, answers):
        folder.mkdir(parents=True, exist_ok=True)

    truth = dishes(meta)
    split = meta / "rgb_test_ids.txt"
    if not split.exists():
        split.write_bytes(fetch(f"{BUCKET}/dish_ids/splits/rgb_test_ids.txt"))
    pool = sorted(set(split.read_text().split()) & overhead(meta) & {d for d, t in truth.items() if t["mass_g"] > 0})
    sample = random.Random(args.seed).sample(pool, min(args.dishes, len(pool)))
    print(f"{len(pool)} test dishes with an overhead photo; scoring {len(sample)}")

    names = args.estimators.split(",")
    for dish in sample:
        image = images / dish / "rgb.png"
        if not image.exists():
            image.parent.mkdir(exist_ok=True)
            image.write_bytes(fetch(f"{BUCKET}/imagery/realsense_overhead/{dish}/rgb.png"))
        for name in names:
            cached = answers / f"{dish}.{name}.txt"
            if cached.exists():
                continue
            run = subprocess.run(ESTIMATORS[name](image), capture_output=True, text=True, timeout=600, cwd=args.out)
            cached.write_text(run.stdout + ("\n" + run.stderr[-2000:] if run.returncode else ""))

    rows = []
    for dish in sample:
        for name in names:
            got = answer((answers / f"{dish}.{name}.txt").read_text())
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
            scored = [{**group[0], **{f"est_{f}": statistics.mean(float(r[f"est_{f}"]) for r in group) for f in FIELDS}}
                      for group in by_dish.values() if len(group) == len(names)]
        else:
            scored = [r for r in rows if r["estimator"] == name and r["est_carbs_g"] is not None]
        if not scored:
            continue
        errors = [float(r["est_carbs_g"]) - r["true_carbs_g"] for r in scored]
        summary.append({
            "estimator": name, "dishes": len(scored),
            "carbs_mae_g": round(statistics.mean(map(abs, errors)), 2),
            "carbs_bias_g": round(statistics.mean(errors), 2),
            "carbs_within_10g": round(sum(abs(e) <= 10 for e in errors) / len(errors), 3),
            "carbs_within_20pct_or_5g": round(sum(abs(e) <= max(5, 0.2 * r["true_carbs_g"]) for e, r in zip(errors, scored)) / len(errors), 3),
            **{f"{f}_mae": round(statistics.mean(abs(float(r[f"est_{f}"]) - r[f"true_{f}"]) for r in scored), 2) for f in ("mass_g", "kcal")},
        })
    summary.append({"estimator": "always the test mean", "dishes": len(sample),
                    "carbs_mae_g": round(statistics.mean(abs(truth[d]["carbs_g"] - statistics.mean(truth[s]["carbs_g"] for s in sample)) for d in sample), 2)})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
