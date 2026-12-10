# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "fastexcel", "numpy>=2.0", "scikit-learn>=1.10"]
# ///
"""Heads on frozen encoder embeddings that score a food photo's mass, macros and ingredients (RM13).

    uv run --script scripts/food_encoder_heads.py --food FOOD_DIR --emb EMB_DIR/embeddings.parquet --out OUT_DIR

The embeddings are a `food_encoder_embed.py` build. Labels, from the datasets' own tables:

- Nutrition5k training dishes (`nutrition5k/meta/dish_metadata_cafe*.csv`): mass, kcal, carbs, protein, fat and each
  ingredient with its grams;
- NutritionVerse training photos (`nutritionverse-real/data/nutritionverse_dish_metadata3.csv`, by dish id): the
  totals, no ingredients in Nutrition5k's names;
- FPB training photos: mass only, the sum of the grams in their `train_fpb.jsonl` answer;
- OmniFood8K, when the embeddings hold it (`--omnifood`): its weighed totals, kJ turned to kcal, for training views
  and its 60 test dishes;
- the tests: the truth `food_photo_eval.py` scores against (`estimates.csv`'s `true_*`; FPB's plate grams from
  `truth_items.csv`), so these numbers sit beside the food table's.

Totals: one ridge per target on standardised embeddings, its penalty chosen by 5-fold cross-validation grouped by
dish (a NutritionVerse dish has several photos), in two pools: `n5k` (Nutrition5k only) and `all` (every training
row carrying that label). Composition, on Nutrition5k: each ingredient seen in at least 20 training dishes gets a
logistic presence head (present at p >= 0.5) and a ridge for its grams on the dishes that hold it; `carbs_from_parts`
prices the predicted ingredients with Nutrition5k's per-gram table. A mean guess (the training mean) sits beside each.

Written to OUT_DIR (new): `predictions.csv` (pool, test, dish, target, pred, truth), `summary.csv` (MAE with a
95 % interval over dishes, n, and the mean guess), `composition.csv` (precision, recall, grams error of matched
ingredients on the Nutrition5k test) and `manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import sys

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

TARGETS = ["mass", "kcal", "carbs", "protein", "fat"]
TESTS = {"n5k_test": "nutrition5k", "nv_test": "nutritionverse-real/test60", "fpb_test": "fpb/test60"}
SCORED = list(TESTS) + ["omni_test"]  # omni_test only where the embeddings hold it
ALPHAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
MIN_DISHES = 20


def n5k_meta(food: Path) -> dict[str, dict]:
    """Nutrition5k dish id -> totals and {ingredient name: grams}."""
    out = {}
    for path in sorted((food / "nutrition5k" / "meta").glob("dish_metadata_cafe*.csv")):
        for row in csv.reader(path.open()):
            parts = {}
            for k in range(6, len(row) - 6, 7):
                parts[row[k + 1]] = parts.get(row[k + 1], 0.0) + float(row[k + 2])
            out[row[0]] = {"kcal": float(row[1]), "mass": float(row[2]), "fat": float(row[3]), "carbs": float(row[4]),
                           "protein": float(row[5]), "parts": parts}
    return out


def labels(food: Path, sets: pl.DataFrame) -> pl.DataFrame:
    """One row per embedded photo with its group and whatever labels its dataset gives (null where none)."""
    n5k = n5k_meta(food)
    nv = {int(r["dish_id"]): {"mass": float(r["total_food_weight"]), "kcal": float(r["total_calories"]),
                              "fat": float(r["total_fats"]), "carbs": float(r["total_carbohydrates"]),
                              "protein": float(r["total_protein"])}
          for r in csv.DictReader((food / "nutritionverse-real/data/nutritionverse_dish_metadata3.csv").open())}
    fpb = {}
    for line in (food / "nutrition5k/finetune/train_fpb.jsonl").open():
        r = json.loads(line)
        fpb[r["dish"]] = {"mass": sum(float(i["grams"]) for i in json.loads(r["answer"])["ingredients"])}
    truth = {}
    for name, folder in TESTS.items():
        for r in csv.DictReader((food / folder / "estimates.csv").open()):
            truth[(name, r["dish"])] = {t: _num(r[f"true_{'mass_g' if t == 'mass' else t if t == 'kcal' else t + '_g'}"]) for t in TARGETS}
    plates: dict[str, float] = {}
    for r in csv.DictReader((food / "fpb/test60/truth_items.csv").open()):
        plates[r["plate"]] = plates.get(r["plate"], 0.0) + float(r["grams"])
    omni = None
    if sets["set"].str.starts_with("omni").any():
        from food_encoder_embed import omni_labels
        omni = omni_labels(food)
    rows = []
    for s, i in sets.select("set", "id").iter_rows():
        if s.startswith("omni"):
            group = i.split("/")[0]
            lab = omni[int(group)]
        elif s == "n5k_train":
            lab, group = n5k[i], i
        elif s == "nv_train":
            group = i.rsplit("-", 1)[0]
            lab = nv[int(group.split("_")[1])]
        elif s == "fpb_train":
            lab, group = fpb[i], i
        else:
            lab, group = dict(truth[(s, i)]), i
            if s == "fpb_test":
                lab = {"mass": plates[i]}
        rows.append({"set": s, "id": i, "group": group, **{t: lab.get(t) for t in TARGETS}})
    return pl.DataFrame(rows, schema_overrides={t: pl.Float64 for t in TARGETS})


def _num(x: str) -> float | None:
    v = float(x) if x not in ("", None) else float("nan")
    return None if np.isnan(v) else v


def fit_ridge(x: np.ndarray, y: np.ndarray, groups: np.ndarray):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    best, best_err = None, None
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    for a in ALPHAS:
        err = np.mean([np.abs(Ridge(alpha=a).fit(x[tr], y[tr]).predict(x[te]) - y[te]).mean() for tr, te in folds])
        if best_err is None or err < best_err:
            best, best_err = a, err
    return Ridge(alpha=best).fit(x, y), best


def interval(errors: np.ndarray, draws: int = 2000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [np.abs(errors[rng.integers(0, len(errors), len(errors))]).mean() for _ in range(draws)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    emb = pl.read_parquet(args.emb)
    lab = labels(args.food, emb)
    x_all = emb.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)
    train_mask = lab["set"].str.ends_with("_train").to_numpy()
    scaler = StandardScaler().fit(x_all[train_mask])
    x_all = scaler.transform(x_all)
    preds, summary, alphas = [], [], {}
    for pool in ("n5k", "all"):
        for t in TARGETS:
            ok = train_mask & lab[t].is_not_null().to_numpy() & ((lab["set"] == "n5k_train").to_numpy() if pool == "n5k" else True)
            y = lab[t].to_numpy()[ok].astype(float)
            model, alphas[f"{pool}/{t}"] = fit_ridge(x_all[ok], y, lab["group"].to_numpy()[ok])
            for test in SCORED:
                te = (lab["set"] == test).to_numpy() & lab[t].is_not_null().to_numpy()
                if not te.any():
                    continue
                truth = lab[t].to_numpy()[te].astype(float)
                pred = np.clip(model.predict(x_all[te]), 0, None)
                guess = np.full(len(truth), y.mean())
                for d, p, tr in zip(lab["id"].to_numpy()[te], pred, truth):
                    preds.append({"pool": pool, "test": test, "dish": d, "target": t, "pred": float(p), "truth": float(tr)})
                lo, hi = interval(pred - truth)
                summary.append({"pool": pool, "test": test, "target": t, "n": len(truth), "mae": float(np.abs(pred - truth).mean()),
                                "lo": lo, "hi": hi, "mean_guess_mae": float(np.abs(guess - truth).mean()), "alpha": alphas[f"{pool}/{t}"]})
    # composition on Nutrition5k
    meta = n5k_meta(args.food)
    tr_ids = lab.filter(pl.col("set") == "n5k_train")["id"].to_list()
    te_ids = lab.filter(pl.col("set") == "n5k_test")["id"].to_list()
    x_tr, x_te = x_all[(lab["set"] == "n5k_train").to_numpy()], x_all[(lab["set"] == "n5k_test").to_numpy()]
    counts: dict[str, int] = {}
    for d in tr_ids:
        for name in meta[d]["parts"]:
            counts[name] = counts.get(name, 0) + 1
    kept = sorted(n for n, c in counts.items() if c >= MIN_DISHES)
    per_g = {r["ingr"]: float(r["carb(g)"]) for r in csv.DictReader((args.food / "nutrition5k/meta/ingredients_metadata.csv").open())}
    present = np.zeros((len(te_ids), len(kept)), bool)
    grams = np.zeros((len(te_ids), len(kept)))
    for j, name in enumerate(kept):
        y = np.array([name in meta[d]["parts"] for d in tr_ids])
        # alpha is 1/C since scikit-learn 1.10 (C is deprecated): alpha 10 is the C 0.1 of the first run
        present[:, j] = LogisticRegression(alpha=10.0, max_iter=2000).fit(x_tr, y).predict_proba(x_te)[:, 1] >= 0.5
        g = np.array([meta[d]["parts"].get(name, 0.0) for d in tr_ids])
        grams[:, j] = np.clip(Ridge(alpha=1e3).fit(x_tr[y], g[y]).predict(x_te), 0, None)
    tp = fp = fn = 0
    gram_err = []
    carbs_parts = []
    for k, d in enumerate(te_ids):
        true_parts = {n: g for n, g in meta[d]["parts"].items()}
        guessed = {kept[j]: grams[k, j] for j in range(len(kept)) if present[k, j]}
        tp += len(set(guessed) & set(true_parts))
        fp += len(set(guessed) - set(true_parts))
        fn += len(set(true_parts) - set(guessed))
        gram_err += [abs(guessed[n] - true_parts[n]) for n in set(guessed) & set(true_parts)]
        carb = sum(g * per_g.get(n, 0.0) for n, g in guessed.items())
        carbs_parts.append(carb)
        preds.append({"pool": "n5k", "test": "n5k_test", "dish": d, "target": "carbs_from_parts", "pred": carb, "truth": meta[d]["carbs"]})
    truth_c = np.array([meta[d]["carbs"] for d in te_ids])
    lo, hi = interval(np.array(carbs_parts) - truth_c)
    summary.append({"pool": "n5k", "test": "n5k_test", "target": "carbs_from_parts", "n": len(te_ids),
                    "mae": float(np.abs(np.array(carbs_parts) - truth_c).mean()), "lo": lo, "hi": hi,
                    "mean_guess_mae": None, "alpha": None})
    composition = {"ingredients_modelled": len(kept), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                   "matched": tp, "grams_mae_matched": float(np.mean(gram_err)) if gram_err else None,
                   "true_ingredients_outside_the_modelled": sum(1 for d in te_ids for n in meta[d]["parts"] if n not in kept)}
    args.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(preds).write_csv(args.out / "predictions.csv")
    pl.DataFrame(summary).write_csv(args.out / "summary.csv")
    pl.DataFrame([composition]).write_csv(args.out / "composition.csv")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({"emb": str(args.emb), "food": str(args.food), "alphas": alphas,
        "composition": composition, "code": f"scripts/food_encoder_heads.py at {commit}"}, indent=1) + "\n")
    print(pl.DataFrame(summary).filter(pl.col("target").is_in(["carbs", "mass", "carbs_from_parts"])))
    print(composition)


if __name__ == "__main__":
    main()
