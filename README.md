# glucosuite-ml

The machine-learning and data-processing side of the Gluco suite: evaluation of models, preparation of
test sets, and the survey of models and datasets. The apps live in
[GlucoseDAO/glucowatch](https://github.com/GlucoseDAO/glucowatch) and only use published models; nothing here
is built into an app.

Moved out of the app's repository on 2026-12-08, with its history
([decision D15](https://github.com/GlucoseDAO/glucowatch/blob/main/docs/DECISIONS.md)).

| What | Files |
|---|---|
| Carbs from a food photo: endpoints, small on-phone models, depth, ingredients and a food table | `scripts/food_*.py` |
| Workshop kit: a starter forecaster and the scoring of forecast files | `scripts/workshop_*.py` |
| Held-out glucose benchmark | `scripts/build_benchmark_set.py`, `scripts/benchmark_heldout.py` |
| Survey of models and datasets, checked against the Hub and GitHub | `docs/model-survey.json`, `scripts/validate_model_survey.py`, `scripts/model_survey_page.py` |

Every script is a standalone `uv` script: `uv run scripts/<name>.py --help`. Tests are the `test_*.py` beside
them, run the same way. Data and model weights are never committed; each script says where it reads them.

This is research code, not a medical device. Licence: Apache-2.0. Datasets and models keep their own terms;
the survey records them.
