# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""One table of every food model on the three 60-dish tests, each error with a 95 % bootstrap interval over dishes.

    uv run --script scripts/food_summary_table.py --food DIR [--out FILE.csv] [--draws 2000] [--predictions DIR]

DIR is the food folder of the data area: `nutrition5k`, `nutritionverse-real/test60` and `fpb/test60` under it,
as the prep scripts laid them out, with the models' answers cached in each `answers/`.

- N5k and NV: carbs in grams, mean absolute error over the dishes. A direct answer is the model's "carbs_g"; a
  table answer is its ingredient list (`<dish>.<NAME>-free.txt`) priced by Nutrition5k's table plus the
  NutritionVerse table `food_finetune.py nutritionverse` wrote (`nutrition5k/finetune/nv_table.csv`), as
  `food_ingredients_table.py --score --extra-table` does; a name the table lacks adds 0 g.
- FPB: plate grams, from "mass_g" or the list's grams summed, as `food_fpb_score.py` does.
- Mean guess: every dish given the test's mean truth.

A dish whose answer is missing or does not parse is left out and the count says so; the interval is over the
dishes scored. Intervals are percentile bootstraps (seed 7), not a comparison between rows: two rows whose
intervals overlap may still differ on paired dishes.

`--predictions DIR` also writes each row's answers on each test as `DIR/<test>/<row>/predictions.csv` (`id`, the
truth, `pred_<target>`), the shape `food_paired_compare.py` reads, so two rows are compared dish by dish: carbs on
N5k and NV (with mass and kcal for a direct answer), plate grams as `mass` on FPB. A dish with no answer is an empty
cell. The mean guess is not written: the comparison computes it.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_ingredients_table import ingredients, table  # noqa: E402
from food_photo_eval import answer, dishes  # noqa: E402

TESTS = {"N5k": "nutrition5k", "NV": "nutritionverse-real/test60", "FPB": "fpb/test60"}
MEAN = ("mean", "mean")
# Label, then for each test (answer name, way) or None where the model was not run on it.
ROWS = [
    ("mean guess", MEAN, MEAN, MEAN),
    ("Opus", ("claude", "direct"), ("claude", "direct"), None),
    ("Sonnet", ("claude-sonnet", "direct"), ("claude-sonnet", "direct"), None),
    ("Haiku", ("claude-haiku", "direct"), ("claude-haiku", "direct"), None),
    ("Codex", ("codex", "direct"), ("codex", "direct"), ("codex", "direct")),
    ("Food-R1 8B, 8 bits, direct", ("food-r1", "direct"), ("food-r1", "direct"), ("food-r1", "direct")),
    ("Qwen3-VL 4B, direct", ("qwen3-vl-4b", "direct"), ("qwen3-vl-4b", "direct"), ("qwen3-vl-4b", "direct")),
    ("Qwen3-VL 4B, table", ("qwen3-vl-4b", "free"), ("qwen3-vl-4b", "free"), ("qwen3-vl-4b", "free")),
    ("2B LoRA on N5k", ("qwen3-vl-2b-ft-rp1.1", "free"), ("qwen3-vl-2b-ft-rp1.1", "free"), ("qwen3-vl-2b-ft-rp1.1", "free")),
    ("2B LoRA on N5k + NV", ("qwen3-vl-2b-ftmix-rp1.1", "free"), ("qwen3-vl-2b-ftmix-rp1.1", "free"),
     ("qwen3-vl-2b-ftmix-rp1.1", "free")),
    ("2B LoRA on N5k + FPB", ("qwen3-vl-2b-ftfpb-rp1.1", "free"), ("qwen3-vl-2b-ftfpb-rp1.1", "free"),
     ("qwen3-vl-2b-ftfpb-rp1.1", "free")),
    ("calorie-lens", ("calorie-lens", "direct"), ("calorie-lens", "direct"), ("calorie-lens", "direct")),
    ("boba-0.8b, table", ("boba-0.8b", "free"), ("boba-0.8b", "free"), None),
    ("Food-R1 8B, 4 bits, table", ("food-r1-4bit", "free"), ("food-r1-4bit", "free"), ("food-r1-4bit", "free")),
    ("Qwen3-VL 8B, 4 bits, one card", ("qwen3-vl-8b", "direct"), None, None),
    ("Qwen3-VL 32B, 4 bits, three cards", ("qwen3-vl-32b", "direct"), ("qwen3-vl-32b", "direct"),
     ("qwen3-vl-32b", "direct")),
    ("Kimi K3.1 Pro (OpenRouter)", ("or_moonshotai_kimi-k3.1-pro", "direct"), ("or_moonshotai_kimi-k3.1-pro", "direct"), ("or_moonshotai_kimi-k3.1-pro", "direct")),
    ("DeepSeek V4.1 Flash (OpenRouter)", ("or_deepseek_deepseek-v4.1-flash", "direct"), ("or_deepseek_deepseek-v4.1-flash", "direct"), ("or_deepseek_deepseek-v4.1-flash", "direct")),
    ("GLM-5.3 Flash (OpenRouter)", ("or_z-ai_glm-5.3-flash", "direct"), ("or_z-ai_glm-5.3-flash", "direct"), ("or_z-ai_glm-5.3-flash", "direct")),
    ("Qwen4-35B-A3B (OpenRouter)", ("or_qwen_qwen4-35b-a3b", "direct"), ("or_qwen_qwen4-35b-a3b", "direct"), ("or_qwen_qwen4-35b-a3b", "direct")),
    ("Muse Glimmer 1.5 (OpenRouter)", ("or_meta_muse-glimmer-1.5", "direct"), ("or_meta_muse-glimmer-1.5", "direct"), ("or_meta_muse-glimmer-1.5", "direct")),
    ("Mistral 5 Nano (OpenRouter)", ("or_mistralai_mistral-5-nano", "direct"), ("or_mistralai_mistral-5-nano", "direct"), ("or_mistralai_mistral-5-nano", "direct")),
]


def interval(errors: list[float], draws: int, seed: int = 7) -> tuple[float, float, float]:
    """Mean absolute error and its 95 % percentile bootstrap interval."""
    absolute = [abs(e) for e in errors]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(absolute, k=len(absolute))) for _ in range(draws))
    return statistics.fmean(absolute), means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]


def priced(items: list[tuple[str, float]], foods: dict[str, dict[str, float]], names: list[str]) -> float:
    carbs = 0.0
    for name, grams in items:
        hit = name if name in foods else (difflib.get_close_matches(name, names, n=1, cutoff=0.6) or [None])[0]
        carbs += grams * foods[hit]["carbs"] if hit else 0.0
    return carbs


def number(got: dict | None, key: str) -> float | None:
    try:
        return float(got[key])
    except (TypeError, KeyError, ValueError):
        return None


def carb_answers(folder: Path, extra: Path, name: str, way: str) -> tuple[dict[str, dict], dict[str, dict], int]:
    """Per test dish: the truths (`carbs`, `mass`, `kcal`) and the answer (`carbs`, and for a direct answer `mass`
    and `kcal`; a dish with no usable carbs is absent), and the number of test dishes."""
    meta = dishes(folder / "meta")
    test = sorted({r["dish"] for r in csv.DictReader((folder / "estimates.csv").open())})
    truth = {d: {"carbs": meta[d]["carbs_g"], "mass": meta[d]["mass_g"], "kcal": meta[d]["kcal"]} for d in test}
    if way == "mean":
        mean = statistics.fmean(t["carbs"] for t in truth.values())
        return truth, {d: {"carbs": mean} for d in test}, len(test)
    foods = table(folder / "meta", extra)
    names = list(foods)
    got: dict[str, dict] = {}
    for d in test:
        path = folder / "answers" / (f"{d}.{name}.txt" if way == "direct" else f"{d}.{name}-{way}.txt")
        if not path.exists():
            continue
        if way == "direct":
            parsed = answer(path.read_text())
            if number(parsed, "carbs_g") is not None:
                got[d] = {"carbs": number(parsed, "carbs_g"), "mass": number(parsed, "mass_g"),
                          "kcal": number(parsed, "kcal")}
        else:
            items = ingredients(path.read_text())
            if items:
                got[d] = {"carbs": priced(items, foods, names)}
    return truth, got, len(test)


def carb_errors(folder: Path, extra: Path, name: str, way: str) -> tuple[list[float], int]:
    """Per-dish carb errors (estimate minus truth) on a carbs test, and the number of test dishes."""
    truth, got, total = carb_answers(folder, extra, name, way)
    return [got[d]["carbs"] - truth[d]["carbs"] for d in sorted(got)], total


def gram_answers(folder: Path, name: str, way: str) -> tuple[dict[str, dict], dict[str, dict], int]:
    """Per plate of the Food Portion Benchmark test: the weighed grams as `mass` and the answer's, and the count."""
    grams: dict[str, float] = {}
    for r in csv.DictReader((folder / "truth_items.csv").open()):
        grams[r["plate"]] = grams.get(r["plate"], 0.0) + float(r["grams"])
    truth = {p: {"mass": g} for p, g in grams.items()}
    if way == "mean":
        mean = statistics.fmean(grams.values())
        return truth, {p: {"mass": mean} for p in grams}, len(grams)
    got: dict[str, dict] = {}
    for plate in grams:
        path = folder / "answers" / (f"{plate}.{name}.txt" if way == "direct" else f"{plate}.{name}-{way}.txt")
        if not path.exists():
            continue
        if way == "direct":
            value = number(answer(path.read_text()), "mass_g")
            if value is not None:
                got[plate] = {"mass": value}
        else:
            items = ingredients(path.read_text())
            if items:
                got[plate] = {"mass": sum(g for _, g in items)}
    return truth, got, len(grams)


def gram_errors(folder: Path, name: str, way: str) -> tuple[list[float], int]:
    """Per-plate gram errors on the Food Portion Benchmark test, and the number of plates."""
    truth, got, total = gram_answers(folder, name, way)
    return [got[p]["mass"] - truth[p]["mass"] for p in truth if p in got], total


def slug(label: str) -> str:
    return "".join(c if c.isalnum() or c in "-." else "_" for c in label).strip("_")


def write_predictions(food: Path, out: Path) -> list[Path]:
    """Each row's answers on each test as a `predictions.csv` for `food_paired_compare.py` (the mean guess left out)."""
    extra = food / "nutrition5k" / "finetune" / "nv_table.csv"
    written = []
    for label, *specs in ROWS:
        for (test, sub), spec in zip(TESTS.items(), specs):
            if spec is None or spec == MEAN:
                continue
            folder = food / sub
            truth, got, _ = gram_answers(folder, *spec) if test == "FPB" else carb_answers(folder, extra, *spec)
            if not got:
                continue
            targets = [t for t in ("carbs", "mass", "kcal")
                       if all(t in v for v in truth.values()) and any(g.get(t) is not None for g in got.values())]
            path = out / test / slug(label) / "predictions.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", *targets, *(f"pred_{t}" for t in targets)])
                for d in sorted(truth):
                    pred = got.get(d, {})
                    writer.writerow([d, *(truth[d][t] for t in targets),
                                     *("" if pred.get(t) is None else pred[t] for t in targets)])
            written.append(path)
    return written


def build(food: Path, draws: int) -> list[dict]:
    extra = food / "nutrition5k" / "finetune" / "nv_table.csv"
    if not extra.exists():
        sys.exit(f"no NutritionVerse table at {extra}: the table rows would price NV foods at 0 g; refusing")
    rows = []
    for label, *specs in ROWS:
        row = {"model": label}
        for (test, sub), spec in zip(TESTS.items(), specs):
            if spec is None:
                row[test] = "not run"
                continue
            folder = food / sub
            errors, total = gram_errors(folder, *spec) if test == "FPB" else carb_errors(folder, extra, *spec)
            if not errors:
                row[test] = "no answers"
                continue
            mae, low, high = interval(errors, draws)
            row[test] = f"{mae:.1f} [{low:.1f}, {high:.1f}]" + ("" if len(errors) == total else f" ({len(errors)} of {total})")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--predictions", type=Path, help="also write each row's answers per test for food_paired_compare.py")
    args = parser.parse_args()
    if args.predictions is not None:
        print(f"{len(write_predictions(args.food, args.predictions))} predictions files under {args.predictions}")
    rows = build(args.food, args.draws)
    header = ["model", *TESTS]
    print("| Model | N5k carbs g | NV carbs g | FPB plate g |\n|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(r[h] for h in header) + " |")
    if args.out:
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
