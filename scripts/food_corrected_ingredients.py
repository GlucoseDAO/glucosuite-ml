# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "polars", "scikit-learn"]
# ///
"""How much better a food model gets when the person fixes its ingredient list (RM13).

The owner asked on 2026-12-23 whether the model should detect ingredients and let people correct them. This
measures the ceiling of that feature before any screen is built for it, on the Nutrition5k test, where every
ingredient of every dish is weighed.

Four ways to reach a dish's carbs, each scored against the same weighed truth:

  direct            the carbs head on the frozen embedding, what we ship today;
  model list        the model picks the ingredients and their grams, then the per-gram table adds them up;
  fixed list        the person corrects which ingredients are there, the model still guesses each one's grams;
  fixed list+hidden only the ingredients a photo cannot show are corrected, the rest stay as the model had them.

"Fixed list" is the feature as asked. "Fixed list+hidden" asks how much of the gain comes from the sauce and the
oil alone, which is the part a person can least see and most easily be prompted about. An ingredient the model
never learned (fewer than MIN_DISHES training dishes) has no gram head, so a corrected list prices it at its
training mean grams; `fallbacks` in the summary counts how often that happened.

    uv run --script scripts/food_corrected_ingredients.py --emb DIR --food FOOD_DIR --out DIR

Writes `ladder.csv` (one row per way: mae, a 95 % bootstrap interval over dishes, n), `per_dish.csv` and
`manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

MIN_DISHES = 20  # as food_encoder_heads.py: an ingredient needs this many training dishes to get a head
ALPHAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5]

# Ingredients a photo usually cannot show: cooking fats, sauces and dressings, sweeteners, and what is mixed in.
# The list is the judgement; the arithmetic below is not. Names as in Nutrition5k's ingredients_metadata.csv.
HIDDEN = {
    "olive oil", "vegetable oil", "oil", "butter", "margarine", "fish oil",
    "soy sauce", "teriyaki sauce", "barbecue sauce", "pasta sauce", "pizza sauce", "gravy", "pesto",
    "mayonnaise", "mustard", "ketchup", "vinaigrette", "caesar dressing", "french dressing", "italian dressing",
    "ranch dressing", "salad dressing", "tahini", "coconut milk", "cream", "sour cream", "half and half",
    "horseradish", "relish", "chutney",
    "sugar", "brown sugar", "honey", "syrup", "maple syrup", "agave nectar", "jams",
    "salt", "vinegar", "balsamic vinegar", "lemon juice", "corn starch", "flour", "bread crumbs", "broth",
}


def n5k_meta(food: Path) -> dict[str, dict]:
    """Nutrition5k dish id -> {'carbs': g, 'parts': {ingredient name: grams}}."""
    out: dict[str, dict] = {}
    for path in sorted((food / "nutrition5k" / "meta").glob("dish_metadata_cafe*.csv")):
        for row in csv.reader(path.open()):
            if len(row) < 7:
                continue
            parts: dict[str, float] = {}
            for k in range(6, len(row) - 6, 7):
                parts[row[k + 1]] = parts.get(row[k + 1], 0.0) + float(row[k + 2])
            out[row[0]] = {"carbs": float(row[4]), "parts": parts}
    return out


def interval(errors: np.ndarray, draws: int, seed: int = 7) -> tuple[float, float]:
    """95 % bootstrap interval over dishes of the mean absolute error."""
    rng = random.Random(seed)
    vals = np.abs(errors).tolist()
    means = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(draws))
    return means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]


def pick_alpha(x: np.ndarray, y: np.ndarray, seed: int = 7) -> float:
    """Ridge alpha by a five-fold split of the training dishes, lowest mean absolute error."""
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    folds = np.array_split(order, 5)
    best, best_err = ALPHAS[0], float("inf")
    for a in ALPHAS:
        errs = []
        for f in folds:
            keep = np.setdiff1d(order, f)
            pred = Ridge(alpha=a).fit(x[keep], y[keep]).predict(x[f])
            errs.append(float(np.abs(pred - y[f]).mean()))
        if statistics.fmean(errs) < best_err:
            best, best_err = a, statistics.fmean(errs)
    return best


def main() -> int:
    from sklearn.linear_model import LogisticRegression, Ridge

    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=Path, required=True, help="a food-emb-* folder holding embeddings.parquet")
    ap.add_argument("--food", type=Path, required=True, help="the food data folder (holds nutrition5k/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()

    df = pl.read_parquet(args.emb / "embeddings.parquet")
    x_all = df.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)
    sets = df["set"].to_numpy()
    ids = df["id"].to_numpy()
    tr, te = sets == "n5k_train", sets == "n5k_test"
    if not tr.any() or not te.any():
        print("these embeddings hold no Nutrition5k train/test split", file=sys.stderr)
        return 3
    x_tr, x_te = x_all[tr], x_all[te]
    tr_ids, te_ids = list(ids[tr]), list(ids[te])

    meta = n5k_meta(args.food)
    missing = [d for d in tr_ids + te_ids if d not in meta]
    if missing:
        print(f"{len(missing)} dishes of the embeddings are not in Nutrition5k's metadata, first {missing[:3]}",
              file=sys.stderr)
        return 3
    per_g = {r["ingr"]: float(r["carb(g)"]) for r in
             csv.DictReader((args.food / "nutrition5k/meta/ingredients_metadata.csv").open())}
    truth = np.array([meta[d]["carbs"] for d in te_ids])

    # the carbs head we ship: carbs straight off the embedding
    y_tr = np.array([meta[d]["carbs"] for d in tr_ids])
    direct = Ridge(alpha=pick_alpha(x_tr, y_tr)).fit(x_tr, y_tr).predict(x_te)

    # one presence head and one grams head per ingredient the training dishes show often enough
    counts: dict[str, int] = {}
    for d in tr_ids:
        for name in meta[d]["parts"]:
            counts[name] = counts.get(name, 0) + 1
    kept = sorted(n for n, c in counts.items() if c >= MIN_DISHES)
    if not kept:
        print("no ingredient appears in enough training dishes to model", file=sys.stderr)
        return 3
    train_mean_g = {n: statistics.fmean([meta[d]["parts"][n] for d in tr_ids if n in meta[d]["parts"]])
                    for n in counts}
    present = np.zeros((len(te_ids), len(kept)), bool)
    grams = np.zeros((len(te_ids), len(kept)))
    for j, name in enumerate(kept):
        y = np.array([name in meta[d]["parts"] for d in tr_ids])
        if y.all():
            # in every training dish, so there is nothing to tell apart: the model always says it is there
            present[:, j] = True
        else:
            present[:, j] = LogisticRegression(alpha=10.0, max_iter=2000).fit(x_tr, y).predict_proba(x_te)[:, 1] >= 0.5
        g = np.array([meta[d]["parts"].get(name, 0.0) for d in tr_ids])
        grams[:, j] = np.clip(Ridge(alpha=1e3).fit(x_tr[y], g[y]).predict(x_te), 0, None)

    def price(parts: dict[str, float]) -> float:
        return sum(g * per_g.get(n, 0.0) for n, g in parts.items())

    def model_grams(name: str, k: int) -> tuple[float, bool]:
        """The model's grams for one ingredient of test dish k, and whether it fell back to the training mean."""
        if name in kept:
            return float(grams[k, kept.index(name)]), False
        return train_mean_g.get(name, 0.0), True

    rows, fallbacks = [], 0
    for k, d in enumerate(te_ids):
        true_parts = meta[d]["parts"]
        guessed = {kept[j]: float(grams[k, j]) for j in range(len(kept)) if present[k, j]}

        fixed = {}
        for name in true_parts:
            g, fell = model_grams(name, k)
            fixed[name] = g
            fallbacks += fell

        # only the ingredients a photo cannot show are corrected; the visible ones stay as the model had them
        hidden_only = {n: g for n, g in guessed.items() if n not in HIDDEN}
        for name in true_parts:
            if name in HIDDEN:
                hidden_only[name] = model_grams(name, k)[0]

        rows.append({"dish": d, "truth": meta[d]["carbs"], "direct": float(direct[k]),
                     "model_list": price(guessed), "fixed_list": price(fixed),
                     "fixed_list_hidden": price(hidden_only),
                     "true_parts": len(true_parts), "guessed_parts": len(guessed)})

    args.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(args.out / "per_dish.csv")

    ways = [("direct", "the carbs head, what we ship"),
            ("model_list", "the model picks the ingredients and their grams"),
            ("fixed_list", "the person corrects which ingredients are there"),
            ("fixed_list_hidden", "only the ingredients a photo cannot show are corrected")]
    ladder = []
    for key, what in ways:
        err = np.array([r[key] for r in rows]) - truth
        lo, hi = interval(err, args.draws)
        ladder.append({"way": key, "what": what, "n": len(rows), "mae": float(np.abs(err).mean()),
                       "lo": lo, "hi": hi, "bias": float(err.mean())})
    guess = np.full_like(truth, y_tr.mean())
    lo, hi = interval(guess - truth, args.draws)
    ladder.append({"way": "mean_guess", "what": "guess the training mean, no photo read at all", "n": len(rows),
                   "mae": float(np.abs(guess - truth).mean()), "lo": lo, "hi": hi,
                   "bias": float((guess - truth).mean())})
    pl.DataFrame(ladder).write_csv(args.out / "ladder.csv")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps(
        {"emb": str(args.emb), "food": str(args.food), "ingredients_modelled": len(kept),
         "test_dishes": len(te_ids), "training_dishes": len(tr_ids),
         "gram_fallbacks_to_training_mean": fallbacks,
         "hidden_ingredients_listed": len(HIDDEN),
         "code": f"scripts/food_corrected_ingredients.py at {commit}"}, indent=1) + "\n")
    print(pl.DataFrame(ladder))
    print(f"gram fallbacks to the training mean: {fallbacks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
