# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Frozen-encoder heads on the three food tests, on the same dishes as the food table, against its best models (RM13).

    uv run --script scripts/rm13_heads_score.py --food FOOD_DIR --heads DIR [DIR ...] [--draws 5000] [--out FILE.csv]

Each DIR is a heads build (`predictions.csv`: pool, test, dish, target, pred, truth). Scored: carbs on Nutrition5k
and NutritionVerse, plate mass on the Food Portion Benchmark (the food table's measures), and mass, kcal, protein,
fat where the heads give them. For each head: MAE with a 95 % bootstrap over dishes, and for the table's measures
the paired difference against each control on the dishes both answered (head minus control; below zero, the head
is better). Controls are read the way `food_summary_table.py` reads them. A head's dish missing from the food test,
or a truth that differs from the test's by more than 0.5 g, stops the run: the dishes would not be the same.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import food_summary_table as fst  # noqa: E402

TESTS = {"n5k_test": ("N5k", "nutrition5k", "carbs"), "nv_test": ("NV", "nutritionverse-real/test60", "carbs"),
         "fpb_test": ("FPB", "fpb/test60", "mass")}
CONTROLS = [("Codex", ("codex", "direct")), ("Qwen3-VL 4B, table", ("qwen3-vl-4b", "free")),
            ("Kimi K3.1 Pro", ("or_moonshotai_kimi-k3.1-pro", "direct"))]


def interval(values: list[float], draws: int, seed: int = 7) -> tuple[float, float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return statistics.fmean(values), means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]


def control_errors(food: Path, test: str, spec: tuple[str, str]) -> dict[str, float]:
    """Per-dish signed error of a control on a test, keyed by dish."""
    label, sub, _ = TESTS[test]
    folder = food / sub
    extra = food / "nutrition5k" / "finetune" / "nv_table.csv"
    name, way = spec
    out = {}
    if label == "FPB":
        truth: dict[str, float] = {}
        for r in csv.DictReader((folder / "truth_items.csv").open()):
            truth[r["plate"]] = truth.get(r["plate"], 0.0) + float(r["grams"])
        for plate, grams in truth.items():
            path = folder / "answers" / (f"{plate}.{name}.txt" if way == "direct" else f"{plate}.{name}-{way}.txt")
            if not path.exists():
                continue
            if way == "direct":
                got = fst.answer(path.read_text())
                try:
                    out[plate] = float(got["mass_g"]) - grams
                except (TypeError, KeyError, ValueError):
                    pass
            else:
                items = fst.ingredients(path.read_text())
                if items:
                    out[plate] = sum(g for _, g in items) - grams
        return out
    truth = fst.dishes(folder / "meta")
    foods = fst.table(folder / "meta", extra)
    names = list(foods)
    for dish in sorted({r["dish"] for r in csv.DictReader((folder / "estimates.csv").open())}):
        path = folder / "answers" / (f"{dish}.{name}.txt" if way == "direct" else f"{dish}.{name}-{way}.txt")
        if not path.exists():
            continue
        if way == "direct":
            got = fst.answer(path.read_text())
            try:
                out[dish] = float(got["carbs_g"]) - truth[dish]["carbs_g"]
            except (TypeError, KeyError, ValueError):
                pass
        else:
            items = fst.ingredients(path.read_text())
            if items:
                out[dish] = fst.priced(items, foods, names) - truth[dish]["carbs_g"]
    return out


def test_truth(food: Path, test: str) -> dict[str, float]:
    """The food test's own truth for its measure, keyed by dish."""
    label, sub, _ = TESTS[test]
    folder = food / sub
    if label == "FPB":
        truth: dict[str, float] = {}
        for r in csv.DictReader((folder / "truth_items.csv").open()):
            truth[r["plate"]] = truth.get(r["plate"], 0.0) + float(r["grams"])
        return truth
    meta = fst.dishes(folder / "meta")
    return {d: meta[d]["carbs_g"] for d in {r["dish"] for r in csv.DictReader((folder / "estimates.csv").open())}}


def check(head: Path, preds: dict, truths: dict) -> None:
    """Stop when a head's dishes or truths are not the food test's."""
    for (pool, test, target), dishes in preds.items():
        if target != TESTS[test][2]:
            continue
        mine = truths[test]
        stray = sorted(set(dishes) - set(mine))
        if stray:
            sys.exit(f"{head.name}: {pool}/{test} has dishes the food test lacks ({stray[:3]}...); refusing")
        off = [d for d, (_, t) in dishes.items() if abs(t - mine[d]) > 0.5]
        if off:
            sys.exit(f"{head.name}: {pool}/{test} truth differs from the food test's for {len(off)} dishes ({off[:3]}); refusing")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--heads", type=Path, nargs="+", required=True)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    controls = {(test, label): control_errors(args.food, test, spec) for test in TESTS for label, spec in CONTROLS}
    truths = {test: test_truth(args.food, test) for test in TESTS}
    rows = []
    for head in args.heads:
        encoder = head.name.removeprefix("food-heads-").removesuffix("-v1")
        preds: dict[tuple[str, str, str], dict[str, tuple[float, float]]] = {}
        for r in csv.DictReader((head / "predictions.csv").open()):
            preds.setdefault((r["pool"], r["test"], r["target"]), {})[r["dish"]] = (float(r["pred"]), float(r["truth"]))
        check(head, preds, truths)
        for (pool, test, target), dishes in sorted(preds.items()):
            errors = [p - t for p, t in dishes.values()]
            mae, lo, hi = interval([abs(e) for e in errors], args.draws)
            row = dict(encoder=encoder, pool=pool, test=TESTS[test][0], target=target, dishes=len(dishes),
                       mae=round(mae, 1), lo=round(lo, 1), hi=round(hi, 1))
            if target == TESTS[test][2]:
                for label, _ in CONTROLS:
                    ctl = controls[(test, label)]
                    common = sorted(set(ctl) & set(dishes))
                    if not common:
                        continue
                    diff = [abs(dishes[d][0] - dishes[d][1]) - abs(ctl[d]) for d in common]
                    m, dlo, dhi = interval(diff, args.draws)
                    row[f"vs {label}"] = f"{m:+.1f} [{dlo:+.1f}, {dhi:+.1f}] on {len(common)}"
            rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    if args.out:
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
