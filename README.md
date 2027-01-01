# glucosuite-ml

The machine-learning and data-processing side of the Gluco suite: evaluation of models, preparation of
test sets, and the survey of models and datasets. The apps live in
[GlucoseDAO/glucowatch](https://github.com/GlucoseDAO/glucowatch) and only use published models; nothing here
is built into an app.

## Models to try

The models made here are on Hugging Face, in one collection:
[**GlucoSuite: models that run on the phone or watch**](https://huggingface.co/collections/GlucoseDao/glucosuite-models-that-run-on-the-phone-or-watch).
Each card says what goes in and out, how it scored on data it never trained on (beside a simple guess), what it was
trained on, and whether the app runs it yet, with a screenshot from the app where it does. Today: carbs and macros
from a meal photo (three sizes), heart rate from a fingertip on the phone camera, steps from a phone in a pocket,
facial expression from a selfie, watch activity and gym exercise from a Wear OS watch, and a pulse-wave age clock.
To run one in the phone app: [install GlucoWatch](https://github.com/GlucoseDAO/glucowatch/blob/main/docs/install-phone.md),
then **Any model → Add a model → On this phone → Choose one of GlucoseDao's models**. The collection is kept by
`scripts/hf_collection.py`.

Moved out of the app's repository on 2026-12-08, with its history
([decision D15](https://github.com/GlucoseDAO/glucowatch/blob/main/docs/DECISIONS.md)).

| What | Files |
|---|---|
| Carbs from a food photo: endpoints, small on-phone models, depth, ingredients and a food table | `scripts/food_*.py`, `scripts/finetune_food_encoder.py` |
| Heart rate from a phone camera (fingertip, face video) | `scripts/finger_hr_*.py`, `scripts/score_rppg_*.py` |
| Steps and gym exercise from a phone or a Wear OS watch | `scripts/gait_*.py`, `scripts/mmfit_watch_*.py` |
| Facial expression and facial age | `scripts/export_face_onnx.py`, `scripts/faceage_*.py` |
| Face age in a browser from the laptop camera ([live page](https://huggingface.co/spaces/GlucoseDao/face-age-web)) and its check | `web/face-age.html`, `scripts/web_face_age_check.py` |
| The Hugging Face collection and its cards | `scripts/hf_collection.py` |
| The models we trained that worked, one table with data, scores and verdicts | `scripts/trained_models.toml`, `scripts/trained_models_post.py` |
| Workshop kit: a starter forecaster and the scoring of forecast files | `scripts/workshop_*.py` |
| Held-out glucose benchmark | `scripts/build_benchmark_set.py`, `scripts/benchmark_heldout.py` |
| Survey of models and datasets, checked against the Hub and GitHub | `docs/model-survey.json`, `scripts/validate_model_survey.py`, `scripts/model_survey_page.py` |

Every script is a standalone `uv` script: `uv run scripts/<name>.py --help`. Tests are the `test_*.py` beside
them, run the same way. Data and model weights are never committed; each script says where it reads them.

This is research code, not a medical device. Licence: Apache-2.0. Datasets and models keep their own terms;
the survey records them.
