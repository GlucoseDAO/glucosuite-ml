# /// script
# requires-python = ">=3.11"
# dependencies = ["python-dotenv>=1.0"]
# ///
"""Carbs and calories from a dish's name alone, scored on MenuStat, a nutrition table no food model of ours trained on.

    uv run --script scripts/food_menustat.py --menustat CSV --out DIR [--per-category 167] [--seed 7]
        [--model qwen/qwen4-35b-a3b --model deepseek/deepseek-v4.1-flash] [--parallel 8] [--draws 2000]

MenuStat (New York City Department of Health, https://catalog.data.gov/dataset/dohmh-menustat-historical; no licence
stated, so open source, DECISIONS D4) lists what 96 large US restaurant chains published for their menu items in 2017
and 2018: carbohydrates and calories per serving among other things. It is text, so it scores a model that reads a
dish's name, never one that reads a plate.

Items: those with both carbohydrates and calories; an item listed in both years keeps its latest year, so one dish is
counted once. A sample of `--per-category` items from each of the 12 food categories is drawn by `--seed` (a
category with fewer items gives them all), so beverages and toppings, which are most of the table, do not swamp it.

Each model gets the chain's name and the item's name, which is what a person logging a meal would type, and nothing
else: no description, no serving size. The prompt asks the same JSON as the photo runs (`food_photo_eval.py`).
Answers are cached in DIR/answers/, so a stopped run goes on where it stopped. A model may know a chain's published
figures from its training text; that is the use as it would be, and is said with the scores.

Controls, both fitted with the item's own chain left out, so neither knows the answer:

- `median_all`: the median of every other chain's items;
- `median_category`: the median of every other chain's items in the item's own food category (a model is told no
  category, so this control knows one thing the models are not told).

Scores: mean absolute error in grams of carbohydrate and in kcal (and the median absolute error, since a few items
whose serving the name leaves open, a whole pizza against a slice, carry the mean), with 95 % intervals from resampling whole chains
(items of one chain are not independent), and each estimator's error minus `median_category`'s, item by item, with the
same resampling; below 0 means the estimator did better. An item a model gave no number for is scored as missing for
that model and counted; the paired difference uses the items both have.

Written to DIR: `sample.csv` (the items and both controls), `answers/<item>.<model>.txt`, `predictions.csv`,
`scores.csv` and `scores.json` (counts, cost in USD as OpenRouter reported it, the code's commit).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import re
import statistics
import subprocess
import sys
import urllib.request
from pathlib import Path

TARGETS = {"carbs": "Carbohydrates", "kcal": "Calories"}
PROMPT = ('A menu item from the US restaurant chain "{chain}": "{item}". Estimate the total carbohydrates in grams of '
          "one serving as the chain sells it, and also its total mass in grams, fat, protein and calories. Answer with "
          'one line of JSON only: {{"carbs_g": number, "mass_g": number, "fat_g": number, "protein_g": number, '
          '"kcal": number, "items": [short strings]}}')
ANSWER_KEYS = {"carbs": "carbs_g", "kcal": "kcal"}


def number(text: str | None) -> float | None:
    """A cell as a float, or None when it is empty or not a number."""
    try:
        value = float(text) if text not in (None, "") else None
    except ValueError:
        return None
    return value


def load(path: Path) -> list[dict]:
    """Items with both carbs and calories and a name, one per chain and item name, the latest year kept."""
    best: dict[tuple[str, str], dict] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            carbs, kcal = number(row["Carbohydrates"]), number(row["Calories"])
            name, chain = (row["Item_Name"] or "").strip(), (row["restaurant"] or "").strip()
            if carbs is None or kcal is None or not name or not chain or not row["Food_Category"]:
                continue
            item = {"id": row["Menu_Item_ID"], "year": row["Year"], "chain": chain, "item": name,
                    "category": row["Food_Category"], "carbs": carbs, "kcal": kcal}
            key = (chain, name.lower())
            if key not in best or (item["year"], item["id"]) > (best[key]["year"], best[key]["id"]):
                best[key] = item
    return sorted(best.values(), key=lambda r: (r["chain"], r["item"].lower(), r["id"]))


def sample(items: list[dict], per_category: int, seed: int) -> list[dict]:
    """Up to per_category items of each category, drawn by seed, in a stable order."""
    by_category: dict[str, list[dict]] = {}
    for item in items:
        by_category.setdefault(item["category"], []).append(item)
    rng = random.Random(seed)
    chosen = []
    for category in sorted(by_category):
        pool = by_category[category]
        chosen += pool if len(pool) <= per_category else rng.sample(pool, per_category)
    return sorted(chosen, key=lambda r: (r["category"], r["chain"], r["id"]))


def controls(items: list[dict], chosen: list[dict]) -> None:
    """Add median_all_<t> and median_category_<t> to each chosen item, fitted on the other chains' items."""
    cache: dict[tuple, float] = {}
    for item in chosen:
        for target in TARGETS:
            for kind, keep in (("all", lambda r: True), ("category", lambda r, c=item["category"]: r["category"] == c)):
                key = (target, kind, item["chain"], item["category"] if kind == "category" else "")
                if key not in cache:
                    values = [r[target] for r in items if r["chain"] != item["chain"] and keep(r)]
                    cache[key] = statistics.median(values) if values else float("nan")
                item[f"median_{kind}_{target}"] = cache[key]


def parse(text: str) -> dict[str, float] | None:
    """The last JSON object in a model's output that names carbs, as numbers per target; None when there is none."""
    for match in reversed(list(re.finditer(r"\{[^{}]*\}", text))):
        try:
            found = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(found, dict) and "carbs_g" in found:
            out = {}
            for target, key in ANSWER_KEYS.items():
                value = found.get(key)
                out[target] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
            return out
    return None


def cost(text: str) -> float:
    """The USD cost on an answer's USAGE line, 0 when absent."""
    match = re.search(r"^USAGE (\{.*\})$", text, re.M)
    if not match:
        return 0.0
    return float(json.loads(match.group(1)).get("cost") or 0.0)


def openrouter_key() -> str:
    """OPENROUTER_API_KEY from the environment, else from the clone's git-ignored .env; never printed."""
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is neither set nor in .env")
    return os.environ["OPENROUTER_API_KEY"]


def ask(model: str, prompt: str, key: str) -> str:
    """One text-only answer from an OpenRouter model, then a line with the call's tokens and cost."""
    body = {"model": model, "max_tokens": 16000, "usage": {"include": True},
            "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.loads(response.read())
    usage = reply.get("usage", {})
    return (reply["choices"][0]["message"].get("content") or "") + \
        f"\nUSAGE {json.dumps({k: usage.get(k) for k in ('prompt_tokens', 'completion_tokens', 'cost')})}\n"


def safe(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def answer_all(chosen: list[dict], models: list[str], answers: Path, parallel: int) -> dict[str, int]:
    """Ask every model about every item not answered yet; return failures per model (kept as reasons, not answers)."""
    answers.mkdir(parents=True, exist_ok=True)
    jobs = [(item, model) for model in models for item in chosen
            if not (answers / f"{item['id']}.{safe(model)}.txt").exists()]
    if not jobs:
        return {}
    key = openrouter_key()
    failures: dict[str, int] = {}

    def one(job):
        item, model = job
        path = answers / f"{item['id']}.{safe(model)}.txt"
        for attempt in range(3):
            try:
                path.write_text(ask(model, PROMPT.format(chain=item["chain"], item=item["item"]), key))
                return None
            except Exception as error:  # noqa: BLE001 - a network error is retried, then counted by kind
                reason = type(error).__name__
        return model, reason

    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        for result in pool.map(one, jobs):
            if result:
                failures[f"{result[0]}: {result[1]}"] = failures.get(f"{result[0]}: {result[1]}", 0) + 1
    return failures


def chain_bootstrap(rows: list[dict], error, draws: int, seed: int) -> tuple[float, float, float, int]:
    """Mean of error(row) over rows where it is defined, and a 95 % interval resampling whole chains."""
    by_chain: dict[str, list[float]] = {}
    for row in rows:
        value = error(row)
        if value is not None:
            by_chain.setdefault(row["chain"], []).append(value)
    chains = sorted(by_chain)
    values = [v for c in chains for v in by_chain[c]]
    if not values:
        return float("nan"), float("nan"), float("nan"), 0
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        picked = [rng.choice(chains) for _ in chains]
        total = sum(sum(by_chain[c]) for c in picked)
        count = sum(len(by_chain[c]) for c in picked)
        means.append(total / count)
    means.sort()
    return statistics.fmean(values), means[int(0.025 * draws)], means[int(0.975 * draws) - 1], len(values)


def score(chosen: list[dict], estimators: list[str], draws: int, seed: int) -> list[dict]:
    """MAE per estimator and target, and the paired difference from median_category, both resampled over chains."""
    out = []
    for target in TARGETS:
        ref = f"median_category_{target}"
        for name in estimators:
            column = f"{name}_{target}" if name.startswith("median_") else f"pred_{name}_{target}"

            def err(row, c=column):
                return None if row.get(c) is None else abs(row[c] - row[target])

            def diff(row, c=column):
                return None if row.get(c) is None else abs(row[c] - row[target]) - abs(row[ref] - row[target])

            mae, lo, hi, n = chain_bootstrap(chosen, err, draws, seed)
            errors = [e for e in map(err, chosen) if e is not None]
            d, dlo, dhi, _ = chain_bootstrap(chosen, diff, draws, seed)
            out.append({"target": target, "estimator": name, "n": n, "mae": mae, "mae_lo": lo, "mae_hi": hi,
                        "median_ae": statistics.median(errors) if errors else float("nan"),
                        "diff_vs_median_category": d, "diff_lo": dlo, "diff_hi": dhi})
    return out


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--menustat", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-category", type=int, default=167)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if not args.menustat.exists():
        raise SystemExit(f"no MenuStat table at {args.menustat}")

    items = load(args.menustat)
    chosen = sample(items, args.per_category, args.seed)
    controls(items, chosen)
    args.out.mkdir(parents=True, exist_ok=True)
    answers = args.out / "answers"
    failures = answer_all(chosen, args.model, answers, args.parallel)

    spent, missing = {}, {}
    for model in args.model:
        spent[model] = 0.0
        for item in chosen:
            path = answers / f"{item['id']}.{safe(model)}.txt"
            got = parse(path.read_text()) if path.exists() else None
            spent[model] += cost(path.read_text()) if path.exists() else 0.0
            for target in TARGETS:
                value = got.get(target) if got else None
                item[f"pred_{model}_{target}"] = value
                if value is None:
                    missing[f"{model} {target}"] = missing.get(f"{model} {target}", 0) + 1

    with (args.out / "sample.csv").open("w", newline="") as handle:
        fields = ["id", "year", "chain", "item", "category", "carbs", "kcal"] + \
            [f"median_{k}_{t}" for k in ("all", "category") for t in TARGETS]
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(chosen)
    with (args.out / "predictions.csv").open("w", newline="") as handle:
        fields = list(chosen[0])
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(chosen)

    estimators = ["median_all", "median_category"] + args.model
    rows = score(chosen, estimators, args.draws, args.seed)
    with (args.out / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"menustat": str(args.menustat), "code": f"scripts/food_menustat.py at {commit()}",
               "items_usable": len(items), "items_scored": len(chosen),
               "chains": len({r["chain"] for r in chosen}), "per_category": args.per_category, "seed": args.seed,
               "categories": {c: sum(r["category"] == c for r in chosen) for c in sorted({r["category"] for r in chosen})},
               "cost_usd": spent, "missing_answers": missing, "request_failures": failures, "scores": rows,
               "note": "models get the chain and the item name only; a model may know published chain figures"}
    (args.out / "scores.json").write_text(json.dumps(summary, indent=1))
    for row in rows:
        print(f"{row['target']:5} {row['estimator']:32} n={row['n']:5} MAE {row['mae']:.1f} "
              f"[{row['mae_lo']:.1f}, {row['mae_hi']:.1f}] median {row['median_ae']:.1f}  vs median_category {row['diff_vs_median_category']:+.1f} "
              f"[{row['diff_lo']:+.1f}, {row['diff_hi']:+.1f}]")
    if missing or failures:
        print(f"missing answers: {missing}; request failures: {failures}", file=sys.stderr)


if __name__ == "__main__":
    main()
