# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Compare food models meal by meal on one test set: each model's error, the guess, and a paired bootstrap.

    uv run --script scripts/food_paired_compare.py --ref DIR --model NAME=DIR [--model NAME=DIR ...]
        [--targets carbs,mass,kcal,protein,fat] [--draws 2000] [--seed 0] [--out FILE.csv]

Each DIR holds a `predictions.csv` as `score_food_onnx_unseen.py` writes it: an `id` column, one truth column per
target and one `pred_<target>` column. Older DFood-TJ files name the truths as the dataset does ("Carbohydrate (g)"
and so on); those names are read too.

For each target and each model, over the meals every model and the reference share:

- `mae`: the model's mean absolute error;
- `guess_mae`: the error of guessing the test set's own mean for every meal (a guess no model could make, since it
  knows the answer's average; a model that does not beat it has learned nothing that carries to this set);
- `diff_vs_ref` with its 95 % interval: the model's error minus the reference model's, meal by meal, resampled over
  meals; below 0 means the model did better. An interval that crosses 0 means we could not tell which did better;
- `diff_vs_guess` the same against the guess.

A model may be given several folders joined by `+`: the views are read as several photos of one meal and their
predictions averaged, which is what an app does with a second photo when no model was built to take two.

`--group REGEX` resamples whole groups rather than single meals: the first group of the expression, matched in the
id, names the group (ECUSTFD's `apple001(2)` belongs to `apple001` with `^([a-z_]+\\d{3})`). Several photos of one
portion are not independent, and resampling them one by one gives an interval that is too narrow.

`--only TEXT` keeps just the meals whose id holds TEXT, for a set whose parts differ enough to be read apart.

A meal missing from one file, listed twice in one, or with an empty or non-numeric value, is left out of that target for every model, and
the count of meals kept is printed and written.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

TARGETS = ("carbs", "mass", "kcal", "protein", "fat")
# Truth columns of files written before the loader named them by target (DFood-TJ's own headers).
ALIASES = {
    "carbs": ("Carbohydrate (g)",),
    "kcal": ("Calorie (kcal)",),
    "protein": ("Protein (g)",),
    "fat": ("Fat (g)",),
    "mass": ("Mass (g)",),
    "id": ("Image ID",),
}


def _num(text: str | None) -> float | None:
    if text is None or text.strip() == "":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _column(header: list[str], name: str) -> str | None:
    for candidate in (name, *ALIASES.get(name, ())):
        if candidate in header:
            return candidate
    return None


def load(path: Path, targets: tuple[str, ...]) -> dict[str, dict[str, tuple[float | None, float | None]]]:
    """{target: {meal id: (truth, prediction)}} from one predictions.csv; a target the file lacks is absent."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        id_col = _column(header, "id")
        if id_col is None:
            raise SystemExit(f"{path}: no id column (looked for id, Image ID)")
        cols = {t: (_column(header, t), f"pred_{t}") for t in targets}
        cols = {t: c for t, c in cols.items() if c[0] is not None and c[1] in header}
        out: dict[str, dict[str, tuple[float | None, float | None]]] = {t: {} for t in cols}
        seen: Counter = Counter()
        for row in reader:
            seen[row[id_col]] += 1
            for target, (truth_col, pred_col) in cols.items():
                out[target][row[id_col]] = (_num(row[truth_col]), _num(row[pred_col]))
    # An id listed twice (two ACETADA meals sharing one photo) has no single truth: it is left out.
    for target in out:
        for meal, n in seen.items():
            if n > 1:
                out[target][meal] = (None, None)
    return out


def load_views(folders: list[Path], targets: tuple[str, ...]) -> dict:
    """Several photos of one meal read as one answer: the mean of the views' predictions, meal by meal.

    This is how an app would use a second photo with no model built for it. A meal missing from one view, or whose
    views disagree about the truth, is left out, as a meal with no prediction is. One folder reads as itself.
    """
    loaded = [load(f / "predictions.csv", targets) for f in folders]
    if len(loaded) == 1:
        return loaded[0]
    out: dict[str, dict[str, tuple[float | None, float | None]]] = {}
    for target in {t for d in loaded for t in d}:
        if any(target not in d for d in loaded):
            continue
        meals = set(loaded[0][target])
        for d in loaded[1:]:
            meals &= set(d[target])
        rows = {}
        for meal in meals:
            pairs = [d[target][meal] for d in loaded]
            truths = [t for t, _ in pairs]
            preds = [p for _, p in pairs]
            if any(t is None for t in truths) or any(p is None for p in preds):
                rows[meal] = (None, None)
            elif max(truths) - min(truths) > 1e-6 * max(1.0, abs(truths[0])):
                rows[meal] = (None, None)  # the views disagree about the answer: one of them is of another meal
            else:
                rows[meal] = (truths[0], sum(preds) / len(preds))
        out[target] = rows
    return out


def paired_interval(diffs: list[float], draws: int, seed: int,
                    groups: list[str] | None = None) -> tuple[float, float]:
    """95 % percentile interval of the mean of `diffs`, resampled with replacement.

    With `groups` (one label per diff), whole groups are resampled: photos of one portion are not independent, and
    resampling them one by one gives an interval too narrow."""
    rng = random.Random(seed)
    if groups is None:
        groups = [str(k) for k in range(len(diffs))]
    by_group: dict[str, list[float]] = {}
    for g, d in zip(groups, diffs):
        by_group.setdefault(g, []).append(d)
    blocks = [(sum(v), len(v)) for _, v in sorted(by_group.items())]
    k = len(blocks)
    means = []
    for _ in range(draws):
        total = count = 0
        for _ in range(k):
            s, c = blocks[rng.randrange(k)]
            total += s
            count += c
        means.append(total / count)
    means.sort()
    return means[int(0.025 * (draws - 1))], means[int(0.975 * (draws - 1))]


def group_of(meal: str, pattern: re.Pattern | None) -> str:
    """The resampling group a meal id belongs to: the pattern's first group, or the id itself."""
    if pattern is None:
        return meal
    found = pattern.search(meal)
    if not found:
        raise SystemExit(f"--group: id {meal!r} does not match {pattern.pattern!r}")
    return found.group(1) if pattern.groups else found.group(0)


def compare(ref: Path, models: dict[str, Path], targets: tuple[str, ...], draws: int, seed: int,
            only: str = "", group: str = "") -> list[dict]:
    pattern = re.compile(group) if group else None
    loaded = {"<ref>": load_views(list(ref), targets) if isinstance(ref, list) else load(ref / "predictions.csv",
                                                                                         targets)}
    for name, folders in models.items():
        loaded[name] = load_views(folders if isinstance(folders, list) else [folders], targets)
    if only:
        loaded = {name: {t: {i: v for i, v in meals.items() if only in i} for t, meals in data.items()}
                  for name, data in loaded.items()}
    rows = []
    for target in targets:
        if any(target not in data for data in loaded.values()):
            print(f"{target}: not in every file, skipped", file=sys.stderr)
            continue
        ref_data = loaded["<ref>"][target]
        ids = sorted(
            i for i, (truth, pred) in ref_data.items()
            if truth is not None and pred is not None
            and all(i in d[target] and d[target][i][0] is not None and d[target][i][1] is not None
                    for d in loaded.values())
            and all(abs(d[target][i][0] - truth) < 1e-6 * max(1.0, abs(truth)) for d in loaded.values())
        )
        dropped = len(ref_data) - len(ids)
        if not ids:
            print(f"{target}: no meal shared by every file, skipped", file=sys.stderr)
            continue
        truth = [ref_data[i][0] for i in ids]
        mean_truth = sum(truth) / len(truth)
        guess_err = [abs(t - mean_truth) for t in truth]
        ref_err = [abs(ref_data[i][1] - ref_data[i][0]) for i in ids]
        guess_mae = sum(guess_err) / len(ids)
        labels = [group_of(i, pattern) for i in ids]
        for name in ("<ref>", *models):
            data = loaded[name][target]
            err = [abs(data[i][1] - data[i][0]) for i in ids]
            vs_ref = [e - r for e, r in zip(err, ref_err)]
            vs_guess = [e - g for e, g in zip(err, guess_err)]
            lo_r, hi_r = paired_interval(vs_ref, draws, seed, labels)
            lo_g, hi_g = paired_interval(vs_guess, draws, seed, labels)
            rows.append({
                "target": target, "model": name, "n": len(ids), "groups": len(set(labels)), "dropped": dropped,
                "mae": sum(err) / len(ids), "guess_mae": guess_mae,
                "diff_vs_ref": sum(vs_ref) / len(ids), "ref_lo": lo_r, "ref_hi": hi_r,
                "diff_vs_guess": sum(vs_guess) / len(ids), "guess_lo": lo_g, "guess_hi": hi_g,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", required=True, help="folder of the reference model's predictions.csv; DIR+DIR "
                                                     "averages several views as one answer")
    parser.add_argument("--ref-name", default="reference", help="name of the reference in the output")
    parser.add_argument("--model", action="append", default=[],
                        help="NAME=DIR, repeatable; DIR+DIR reads several photos of one meal as one answer, "
                             "the mean of their predictions")
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", default="", help="keep only the meals whose id holds this text, to compare one "
                                                   "part of a set on its own")
    parser.add_argument("--group", default="", help="regular expression whose first group names the portion a meal "
                                                    "id belongs to; the interval then resamples whole portions "
                                                    "(ECUSTFD: '^([a-z_]+\\d{3})')")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    models = {}
    for spec in args.model:
        name, sep, folder = spec.partition("=")
        if not sep:
            raise SystemExit(f"--model {spec!r}: give NAME=DIR")
        models[name] = [Path(f) for f in folder.split("+")]
    rows = compare([Path(f) for f in str(args.ref).split("+")], models, tuple(args.targets.split(",")), args.draws, args.seed, args.only, args.group)
    for row in rows:
        if row["model"] == "<ref>":
            row["model"] = args.ref_name
    fields = list(rows[0]) if rows else []
    if args.out:
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
