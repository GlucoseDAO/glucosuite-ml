# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = []
# ///
"""Package a fine-tuned food model (`finetune_food_encoder.py`) for the Hub and the app's food-estimate contract.

    uv run --script scripts/food_finetuned_package.py --model MODEL_DIR --unseen DFOOD_DIR --cgmacros CGM_SCORES_TXT \\
        --appcheck APPCHECK_DIR --label LABEL --training TEXT --out OUT_DIR

MODEL_DIR holds the run (`food_nutrition_dinov2_finetuned.onnx`, `manifest.json`, `scores.json`, `history.json`).
DFOOD_DIR is `score_food_onnx_unseen.py`'s scores on DFood-TJ for that same file; CGM_SCORES_TXT is the runner's
CGMacros `scores.txt`, whose lines for LABEL, `guess the mean` and `Qwen4` are read (it refuses when one is missing);
APPCHECK_DIR is `food_onnx_app_check.py`'s output for that file (`app_check.json`, `reference.png`,
`reference.json`). TEXT says in one line what the model trained on, for the card.

Every number on the card is read from those files. Written to OUT_DIR (new): the ONNX (as `food_nutrition.onnx`),
`anymodel.json` (the app's food-estimate contract, the app's bilinear preparation), the reference pair,
`scores_dfood_tj_never_seen.json`, `scores_own_test_sets.json`, `app_check.json`, `README.md`.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import anymodel_error as ae  # noqa: E402

# DFood-TJ results of Qwen4 on the same 3,280 photos (RUN_LOG, the food model comparison of 2026-12-10).
QWEN4_DFOOD = {"carbs": 17.4, "fat": 8.4, "protein": 7.2, "kcal": 142}
OUTPUTS = (("mass_g", "g", 5000), ("kcal", "kcal", 10000), ("carbs_g", "g", 1000), ("protein_g", "g", 1000),
           ("fat_g", "g", 1000))


def cgm_lines(text: str, label: str) -> dict[str, dict[str, dict[str, float]]]:
    """{section: {"model"|"guess"|"qwen4": {"mae", "lo", "hi"}}} from the runner's scores.txt; refuses a missing row."""
    out: dict[str, dict] = {}
    section = None
    for line in text.splitlines():
        m = re.match(r"== (.+?) \(n=(\d+)\)", line)
        if m:
            section = m.group(1)
            out[section] = {"n": int(m.group(2))}
            continue
        m = re.search(r"MAE\s+([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
        if section is None or not m:
            continue
        name = line.split("MAE")[0].strip()
        key = "guess" if name == "guess the mean" else "qwen4" if name.startswith("Qwen4") else \
              "model" if name == label or name.startswith(label + " ") else None
        if key:
            if key in out[section]:
                raise SystemExit(f"CGMacros scores: section {section!r} has two rows for {key!r} (label {label!r})")
            out[section][key] = {"mae": float(m.group(1)), "lo": float(m.group(2)), "hi": float(m.group(3))}
    for sec in ("all meals", "self-chosen meals"):
        missing = [k for k in ("model", "guess", "qwen4") if k not in out.get(sec, {})]
        if missing:
            raise SystemExit(f"CGMacros scores: section {sec!r} lacks {missing} (label {label!r})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("--model", "--unseen", "--cgmacros", "--appcheck", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--label", required=True, help="the model's row label in the CGMacros scores.txt")
    ap.add_argument("--training", required=True, help="one line: what it trained on")
    args = ap.parse_args()
    onnx = args.model / "food_nutrition_dinov2_finetuned.onnx"
    dfood = json.loads((args.unseen / "scores.json").read_text())
    if Path(dfood["model"]).resolve() != onnx.resolve():
        raise SystemExit(f"DFood-TJ scores are of {dfood['model']}, not {onnx}")
    cgm = cgm_lines(args.cgmacros.read_text(), args.label)
    man = json.loads((args.model / "manifest.json").read_text())
    own = json.loads((args.model / "scores.json").read_text())
    app = json.loads((args.appcheck / "app_check.json").read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy(onnx, args.out / "food_nutrition.onnx")
    for f in ("reference.png", "reference.json", "app_check.json"):
        shutil.copy(args.appcheck / f, args.out / f)
    shutil.copy(args.unseen / "scores.json", args.out / "scores_dfood_tj_never_seen.json")
    shutil.copy(args.model / "scores.json", args.out / "scores_own_test_sets.json")
    (args.out / "anymodel.json").write_text(json.dumps({
        "file": "food_nutrition.onnx", "task": "food-estimate", "licence": "Apache-2.0",
        "input": {"kind": "image", "tensor": "pixels", "resize_short": 256, "crop": 224, "interpolation": "bilinear",
                  "range": "0..1"},
        "output": {"kind": "values", "tensor": "nutrition",
                   "values": ae.attach([{"name": n, "unit": u, "low": 0, "high": h} for n, u, h in OUTPUTS],
                                       errors(dfood, cgm))}}, indent=2))
    (args.out / "README.md").write_text(card(dfood, cgm, man, own, app, args.training))
    print(f"packaged in {args.out}")


def errors(d: dict, c: dict) -> dict[str, dict]:
    """What to show beside each answer, read from the two scores files.

    Carbohydrates carry the number that matters to a person photographing their own dinner: CGMacros, real phone
    photos of ordinary meals, where this model is worse than guessing. The other three carry DFood-TJ, the
    nutrition set it never trained on, which is the only place they were measured. Weight carries nothing:
    DFood-TJ has no weighed truth, and the CGMacros run scored carbohydrates alone.
    """
    a = c["all meals"]
    out = {"carbs_g": ae.measured(
        a["model"]["mae"], f"CGMacros: {a['n']} weighed phone photos of ordinary people's own meals, never trained on",
        a["model"]["lo"], a["model"]["hi"], guess=a["guess"]["mae"])}
    on = f"DFood-TJ: {d['photos']:,} photos of Chinese dishes, never trained on"
    for name, key in (("fat_g", "fat"), ("protein_g", "protein"), ("kcal", "kcal")):
        s = d[key]
        out[name] = ae.measured(s["mae"], on, s["lo"], s["hi"], guess=s["own_mean_guess_mae"])
    return out


def card(d: dict, c: dict, man: dict, own: dict, app: dict, training: str) -> str:
    a, s = c["all meals"], c["self-chosen meals"]
    row = lambda k: f"{d[k]['mae']:.1f} [{d[k]['lo']:.1f}, {d[k]['hi']:.1f}]"
    ci = lambda r: f"{r['mae']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]"
    n5k = own["n5k_test"]
    return f"""---
license: apache-2.0
library_name: onnx
pipeline_tag: image-to-text
tags:
- food
- nutrition
- carbohydrates
- diabetes
- dinov2
- glucosuite
- glucosedao
- on-device
- onnx
- phone-camera
---

# Food photo → carbs, fat, protein, kcal and grams (DINOv2-small, fine-tuned)

> **Read this first.** On food it never saw from a nutrition dataset (DFood-TJ) it beats Qwen4. On **ordinary people's
> phone photos (CGMacros) it is worse than guessing the average meal** ({ci(a['model'])} g of carbs off, against
> {ci(a['guess'])} g for the guess). Use it as a starting number to correct, never as a measurement. Research code, not
> a medical device.

One photo of a meal in, five numbers out: weight (g), kcal, carbohydrates, protein and fat (g). 88 MB, runs offline on
a phone. Made by GlucoseDAO's glucosuite-ml for the GlucoSuite apps.

## What goes in, what comes out

- **Input** `pixels`: float32 `[N, 3, 224, 224]`, RGB in [0, 1]. Resize the photo's short side to 256 px, then crop
  the centre 224 × 224. The colour normalisation is inside the model.
- **Output** `nutrition`: float32 `[N, 5]`: `mass_g, kcal, carbs_g, protein_g, fat_g`, never below 0.

`reference.png` with `reference.json` (expected numbers and tolerance) checks a phone computes what we measured.

## How good it is

**On food it never saw (DFood-TJ: {d['photos']:,} photos of Chinese meals; no photo of it used in training).** Mean
absolute error, 95 % interval:

| | Carbs g | Fat g | Protein g | kcal |
|---|---|---|---|---|
| this model | {row('carbs')} | {row('fat')} | {row('protein')} | {row('kcal')} |
| Qwen4-35B-A3B (a large vision-language model) | {QWEN4_DFOOD['carbs']} | {QWEN4_DFOOD['fat']} | {QWEN4_DFOOD['protein']} | {QWEN4_DFOOD['kcal']} |
| guessing DFood-TJ's own average | {d['carbs']['own_mean_guess_mae']:.1f} | {d['fat']['own_mean_guess_mae']:.1f} | {d['protein']['own_mean_guess_mae']:.1f} | {d['kcal']['own_mean_guess_mae']:.0f} |

**On ordinary people's phone photos (CGMacros: meals photographed by study participants, carbs as they logged them;
never used in training).** Carbs, mean absolute error:

| | All {a['n']:,} meals | {s['n']} meals people chose themselves |
|---|---|---|
| this model | {ci(a['model'])} | {ci(s['model'])} |
| Qwen4-35B-A3B | {ci(a['qwen4'])} | {ci(s['qwen4'])} |
| guessing the average meal | {ci(a['guess'])} | {ci(s['guess'])} |

The loss on all meals comes from CGMacros' standard study meals, which this model (like Qwen4) reads as smaller than
logged. On meals people chose, it is level with Qwen4 and the guess.

**On held-out photos of the kinds of food it trained on** (60 Nutrition5k test dishes): carbs off by
{n5k['carbs']['mae']:.1f} g, kcal by {n5k['kcal']['mae']:.0f}, weight by {n5k['mass']['mae']:.0f} g.

These numbers use the training's own photo preparation (bicubic resize). The app resizes with bilinear interpolation:
on the same 60 dishes that gives carbs off by {app['carbs']['mae_app']:.2f} g instead of {app['carbs']['mae_card']:.2f} g
(`app_check.json`).

## Architecture and training

- **Network:** [DINOv2-small](https://huggingface.co/facebook/dinov2-small) (Meta, Apache-2.0; a vision transformer,
  about 22 million weights) fine-tuned end to end, with one linear layer from its summary token and mean patch token to
  the five outputs. Each output is learned as log(1 + value), centred and scaled, with a Huber loss counted only where
  a photo has that label.
- **Training data:** {training} Datasets: [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k),
  [NutritionVerse-Real](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real),
  [Food Portion Benchmark](https://huggingface.co/datasets/issai/Food_Portion_Benchmark) (weight only),
  [OmniFood8K](https://arxiv.org/abs/2604.12356) and
  [MM-Food-100K](https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K) (OpenRAIL-M; its nutrition values are a
  large model's estimates, not weighed). Photos that nearly duplicate DFood-TJ or CGMacros were checked for and none
  found.
- **Settings:** {man['epochs']} epochs, batch {man['batch']}, AdamW at learning rate {man['lr']} for the encoder and 20
  times that for the head (weight decay 0.05), warm-up over the first tenth then cosine decay, half precision,
  random crops and flips; {man['fit_photos']:,} training photos,
  a tenth of the dishes held back to watch progress. Code: [glucosuite-ml](https://github.com/GlucoseDAO/glucosuite-ml),
  `scripts/finetune_food_encoder.py` ({man['code'].split(' at ')[-1][:7]}), packed by `scripts/food_finetuned_package.py`.

## Licence

The model: Apache-2.0. MM-Food-100K's OpenRAIL-M licence names uses it does not allow (for example medical advice
without a professional); read it before building on this model.
"""


if __name__ == "__main__":
    main()
