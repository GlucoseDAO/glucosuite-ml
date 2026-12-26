# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8"]
# ///
"""One figure: how far each published model beats the cheap answer, on data it never trained on.

    uv run --script scripts/published_models_figure.py OUT.png [--models scripts/published_models.toml]
        [--title TEXT] [--width 10] [--dpi 200]

The models and their numbers are read from `scripts/published_models.toml`, never written into this script, so
the figure and any report say the same thing. Each bar is the model's result as a share of the cheap answer a
person could give for free on the same dataset: its average for a number, its commonest class for a label. A
bar under one means the model beats that answer; the bar's label gives both numbers in their own unit, because
a share alone hides what is being measured.

A model with no result on a dataset it never trained on is not drawn. It is named under the figure as unproven,
so that a reader is never left to assume the figure is the whole collection.
"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

BAR = "#2f6f4f"
CHEAP = "#b3382c"


def share(model: dict) -> float:
    """The model's result over the cheap answer, turned so that under one is always better."""
    error, cheap = float(model["error"]), float(model["cheap"])
    if cheap == 0:
        raise SystemExit(f"{model['id']}: the cheap answer cannot be zero")
    return error / cheap if model.get("lower_is_better", True) else cheap / error


def read(path: Path) -> tuple[list[dict], list[dict]]:
    """(the models with a result on data they never trained on, the unproven ones), in the file's order."""
    models = tomllib.loads(path.read_text())["model"]
    drawn, unproven = [], []
    for model in models:
        if model.get("untested_elsewhere"):
            unproven.append(model)
        elif "error" not in model or "cheap" not in model:
            raise SystemExit(f"{model['id']}: neither a result nor untested_elsewhere")
        else:
            drawn.append(model)
    return drawn, unproven


def label(model: dict) -> str:
    """Both numbers in their own unit, so the share never stands alone."""
    unit = model["unit"]
    if model.get("lower_is_better", True):
        return f"{model['error']:g} against {model['cheap']:g} {unit}"
    return f"{model['error']:g} against {model['cheap']:g}, {unit}"


def draw(models: list[dict], unproven: list[dict], out: Path, *, title: str, width: float, dpi: int) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = sorted(models, key=share)
    names = [f"{m['id']}\n{m['says']}\ntested on {m['tested_on']}" for m in order]
    shares = [share(m) for m in order]
    height = 1.2 + 0.85 * len(order)
    figure, axes = plt.subplots(figsize=(width, height), dpi=dpi)
    bars = axes.barh(names, shares, color=BAR, height=0.55)
    axes.axvline(1.0, color=CHEAP, linewidth=1.5)
    axes.text(1.02, -0.42, "the cheap answer", color=CHEAP, va="top", fontsize=9)
    # room to the right of the longest bar for its two numbers, and for the cheap-answer line at 1.
    axes.set_xlim(0, max(1.75, max(shares) * 1.45 if shares else 1.75))
    axes.invert_yaxis()
    axes.set_xlabel("the model's error as a share of the cheap answer (lower is better)")
    axes.set_title(title, loc="left", fontsize=12)
    for bar, model in zip(bars, order):
        axes.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2,
                  label(model), va="center", fontsize=9)
    if unproven:
        names = ", ".join(m["id"] for m in unproven)
        figure.text(0.01, 0.01, f"Not drawn, no result yet on a dataset it never trained on: {names}.", fontsize=8)
    figure.tight_layout(rect=(0, 0.04 if unproven else 0, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("published_models.toml"))
    parser.add_argument("--title", default="Every published model against the answer a person could give for free")
    parser.add_argument("--width", type=float, default=10.0)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    drawn, unproven = read(args.models)
    out = draw(drawn, unproven, args.out, title=args.title, width=args.width, dpi=args.dpi)
    print(f"{out} {out.stat().st_size} bytes, {len(drawn)} models drawn, {len(unproven)} unproven")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
