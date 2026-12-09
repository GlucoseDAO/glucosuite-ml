# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "lightgbm>=4.5", "scikit-learn>=1.5"]
# ///
"""Which of two meals will raise my glucose more: CGMacros meals scored by person (RM12).

    uv run --script scripts/rm12_meal_rise.py --meals MEALS.parquet --out OUT_DIR [--target dexcom_rise]
        [--embeddings EMB.parquet] [--estimates EST.csv] [--folds 5] [--seed 0]

MEALS is what `build_cgmacros_meals.py` wrote. A case is a meal with its 2 h rise known, a photo, and no other meal
within 2 h. The target is the Dexcom rise by default: the release's Libre column is interpolated from 15-minute
readings.

Two settings, since an app knows nothing of a new user and something of one it has followed:
- `new user`: folds grouped by person (GroupKFold); no meal of the person is in training.
- `known user`: each person's meals in order, the first half to training (with everyone else's first half), the
  second half scored; the person's own median rise over their first half is a feature and a control.

Inputs a prediction may use at photo time: time of day, the watch before the meal (hr_pre30, mets_pre30,
mets_pre120, intensity_pre120, act_kcal_pre120, steps_pre120), and the profile a user knows (age, bmi, hba1c,
group). The meal's true macros are labels: used only by `macros (oracle)`, the ceiling a perfect photo reader would
reach, never as a method a user has.

Methods (LightGBM, fixed before scoring: 200 trees, 15 leaves, learning rate 0.05, 20 meals per leaf at least):
`median` (training meals' median, or in `known user` the person's own), `watch + profile`, `macros (oracle)` (that
plus carbs, protein, fat, fiber, kcal), `photo` (watch + profile + the image embedding, if `--embeddings`),
`estimate` (watch + profile + estimated macros, if `--estimates`: columns subject, meal, and est_* ).

Set meals: most of CGMacros' meals are the study's fixed breakfasts and lunches, eaten by every participant; a
photo model can recognise them, as the food fine-tunes learned Nutrition5k's menu. A meal whose exact macros are
shared by 3 or more people is marked `standard`. Every method is scored twice: on all meals, and on the free meals
only (`meals_scored` = free), the ones people chose themselves. Training uses all meals either way.

Per person: pairwise concordance over the person's scored meals (the share of pairs with different rises put in
the right order; a tie in the guess counts one half) which is the question a user asks, the MAE in mg/dL, and the
number of meals. Means over people, 95 % bootstrap over people; each method minus `median`, paired by person.
Written to OUT_DIR: `scores.csv`, `summary.csv`, `run.json`. Aggregates only: CC BY-NC-SA data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

WATCH = ["time_of_day_h", "hr_pre30", "mets_pre30", "mets_pre120", "intensity_pre120", "act_kcal_pre120", "steps_pre120"]
PROFILE = ["age", "bmi", "hba1c", "group_code"]
MACROS = ["carbs", "protein", "fat", "fiber", "kcal"]
GROUPS = {"healthy": 0, "prediabetes": 1, "T2D": 2}


def concordance(truth: np.ndarray, guess: np.ndarray) -> float | None:
    """Share of pairs with different true values put in the right order by the guess; a guessed tie counts 1/2."""
    i, j = np.triu_indices(len(truth), k=1)
    differ = truth[i] != truth[j]
    if not differ.any():
        return None
    t = np.sign(truth[i] - truth[j])[differ]
    g = np.sign(guess[i] - guess[j])[differ]
    return float(np.mean(np.where(g == 0, 0.5, (t == g).astype(float))))


STANDARD_PEOPLE = 3  # a macro profile eaten by this many people or more is one of the study's set meals


def cases(meals: pl.DataFrame, target: str) -> pl.DataFrame:
    """Clean meals, each marked `standard` when its exact macros (carbs, protein, fat, fiber) are shared by
    STANDARD_PEOPLE or more people: the study's set breakfasts and lunches, which a photo model can recognise."""
    profile = pl.concat_str([pl.col(c).cast(pl.String).fill_null("") for c in ("carbs", "protein", "fat", "fiber")], separator="|")
    return (meals.filter(pl.col(target).is_not_null() & pl.col("photo_exists")
                         & (pl.col("next_meal_min").is_null() | (pl.col("next_meal_min") >= 120)))
            .with_columns(group_code=pl.col("group").replace_strict(GROUPS, default=None), profile=profile)
            .with_columns(standard=pl.col("subject").n_unique().over("profile") >= STANDARD_PEOPLE)
            .drop("profile")
            .sort("subject", "meal"))


def model(seed: int):
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=20,
                             random_state=seed, verbose=-1, n_jobs=len(os.sched_getaffinity(0)))


def methods(frame: pl.DataFrame) -> dict[str, list[str]]:
    out = {"watch + profile": WATCH + PROFILE, "macros (oracle)": WATCH + PROFILE + MACROS}
    emb = [c for c in frame.columns if c.startswith("emb_")]
    est = [c for c in frame.columns if c.startswith("est_")]
    if emb:
        out["photo"] = WATCH + PROFILE + emb
    if est:
        out["estimate"] = WATCH + PROFILE + est
    return out


def predict(frame: pl.DataFrame, target: str, folds: int, seed: int) -> dict[tuple[str, str], np.ndarray]:
    from sklearn.model_selection import GroupKFold

    y = frame[target].to_numpy().astype(float)
    people = frame["subject"].to_numpy()
    out: dict[tuple[str, str], np.ndarray] = {}
    sets = methods(frame)
    # new user
    for name in ["median", *sets]:
        out[("new user", name)] = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=folds).split(y, y, people):
        out[("new user", "median")][test] = np.median(y[train])
        for name, cols in sets.items():
            x = frame.select(cols).to_numpy().astype(np.float32)
            out[("new user", name)][test] = model(seed).fit(x[train], y[train]).predict(x[test])
    # known user: first half of each person's meals trains, second half is scored
    rank = frame.with_columns(k=pl.int_range(pl.len()).over("subject"), n=pl.len().over("subject"))
    first = (rank["k"] < rank["n"] // 2).to_numpy()
    own = frame.with_columns(pl.Series("first", first)).group_by("subject").agg(
        own_median=pl.col(target).filter(pl.col("first")).median())
    framed = frame.join(own, on="subject", how="left")
    personal = framed["own_median"].to_numpy().astype(float)
    second = ~first
    for name in ["median", *sets]:
        out[("known user", name)] = np.full(len(y), np.nan)
    out[("known user", "median")][second] = personal[second]
    for name, cols in sets.items():
        x = framed.select(cols + ["own_median"]).to_numpy().astype(np.float32)
        out[("known user", name)][second] = model(seed).fit(x[first], y[first]).predict(x[second])
    return out


def score(frame: pl.DataFrame, target: str, guesses: dict, meals: str = "all") -> list[dict]:
    """Per person and method; `meals` "free" scores only the meals that are not set meals (training is unchanged)."""
    y = frame[target].to_numpy().astype(float)
    people = frame["subject"].to_numpy()
    keep = ~frame["standard"].to_numpy() if meals == "free" else np.ones(len(y), bool)
    rows = []
    for (setting, name), guess in guesses.items():
        for person in np.unique(people):
            mine = (people == person) & ~np.isnan(guess) & keep
            if mine.sum() < 3:
                continue
            rows.append(dict(meals_scored=meals, setting=setting, method=name, person=int(person), meals=int(mine.sum()),
                             concordance=concordance(y[mine], guess[mine]),
                             mae=float(np.mean(np.abs(y[mine] - guess[mine])))))
    return rows


def summarise(scores: pl.DataFrame, draws: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (scored, setting, name), part in sorted(scores.group_by("meals_scored", "setting", "method"), key=lambda g: g[0]):
        base = scores.filter((pl.col("meals_scored") == scored) & (pl.col("setting") == setting) & (pl.col("method") == "median"))
        paired = part.join(base.select("person", c0="concordance", m0="mae"), on="person")
        row = dict(meals_scored=scored, setting=setting, method=name, people=part.height, meals=int(part["meals"].sum()))
        for metric, col0 in (("concordance", "c0"), ("mae", "m0")):
            values = paired[metric].to_numpy().astype(float)
            diff = values - paired[col0].to_numpy().astype(float)
            ok = ~np.isnan(values) & ~np.isnan(diff)
            values, diff = values[ok], diff[ok]
            picks = rng.integers(0, values.size, (draws, values.size))
            row.update({metric: float(values.mean()), f"{metric}_lo": float(np.percentile(values[picks].mean(1), 2.5)),
                        f"{metric}_hi": float(np.percentile(values[picks].mean(1), 97.5)),
                        f"{metric}_vs_median": float(diff.mean()),
                        f"{metric}_vs_median_lo": float(np.percentile(diff[picks].mean(1), 2.5)),
                        f"{metric}_vs_median_hi": float(np.percentile(diff[picks].mean(1), 97.5))})
        rows.append(row)
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--meals", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", default="dexcom_rise", choices=["dexcom_rise", "libre_rise", "dexcom_iauc", "libre_iauc"])
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--estimates", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    frame = cases(pl.read_parquet(args.meals), args.target)
    for extra, reader in ((args.embeddings, pl.read_parquet), (args.estimates, pl.read_csv)):
        if extra is None:
            continue
        table = reader(extra)
        before = frame.height
        frame = frame.join(table, on=["subject", "meal"], how="inner")
        if frame.height < before:
            print(f"{extra.name}: {before - frame.height} of {before} cases have no row there and are left out", file=sys.stderr)
    guesses = predict(frame, args.target, args.folds, args.seed)
    scores = pl.DataFrame(score(frame, args.target, guesses, "all") + score(frame, args.target, guesses, "free"))
    args.out.mkdir(parents=True, exist_ok=True)
    scores.write_csv(args.out / "scores.csv")
    summary = summarise(scores, args.draws, args.seed)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(meals=args.meals.name, target=args.target, cases=frame.height, standard=int(frame["standard"].sum()),
                                                       people=frame["subject"].n_unique(), folds=args.folds, seed=args.seed,
                                                       embeddings=args.embeddings and args.embeddings.name,
                                                       estimates=args.estimates and args.estimates.name), indent=2) + "\n")
    with pl.Config(tbl_rows=50, tbl_cols=30, tbl_width_chars=300, float_precision=3):
        print(summary.select("meals_scored", "setting", "method", "people", "meals", "concordance", "concordance_lo", "concordance_hi",
                             "concordance_vs_median", "concordance_vs_median_lo", "concordance_vs_median_hi", "mae",
                             "mae_vs_median", "mae_vs_median_lo", "mae_vs_median_hi"))


if __name__ == "__main__":
    main()
