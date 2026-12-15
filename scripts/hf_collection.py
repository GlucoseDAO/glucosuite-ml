# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["huggingface_hub>=0.26"]
# ///
"""The GlucoseDao Hugging Face collection of the models the GlucoSuite apps run, and the tags on their cards.

    uv run --script scripts/hf_collection.py [--shots DIR] [--apply]

Without `--apply` it prints what it would change and changes nothing. With it, it creates the collection when none of
its id exists in GlucoseDao (else reuses it, setting its title and description to the ones below), adds any model missing from it, sets each item's note to the one
below, adds the shared tags to each model card that lacks them, and replaces a pipeline tag the Hub does not know with
`other` (other card metadata is kept as it is). Each card gets a "Use it in GlucoWatch" section from IN_APP, rewritten
when its line changes. With
`--shots`, a picture `<repo>.png` in DIR (the app running that model in the emulator, from the glucowatch builder) is
uploaded to the model as `app-screenshot.png`, and the card gets a short "In the app" section showing it, once. Run
again after a model is added to MODELS. Needs a Hub login with write access to GlucoseDao.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ORG = "GlucoseDao"
TITLE = "GlucoSuite: models that run on the phone or watch"
# The collection was first made by the runner seat; found by its id, which a rename keeps.
COLLECTION_ID = "6b1c64c5caea133f02c683b3"
COLLECTION_SLUG = "glucosuite-models-that-run-on-the-phone-or-watch-" + COLLECTION_ID
DESCRIPTION = "Small ONNX models the GlucoSuite phone and Wear OS apps download and run offline, each with a reference input and output."  # Hub limit: 150
SHARED = ("glucosuite", "glucosedao", "on-device", "onnx")
# (repo, category, input tag, note): the order is the collection's order, grouped by category.
MODELS = (
    ("food-photo-nutrition-dinov2-small", "food", "phone-camera",
     "Food | carbs, fat, protein, kcal and grams from a meal photo. Passed the emulator."),
    ("food-photo-nutrition-dinov2", "food", "phone-camera",
     "Food | the larger food-photo model, same outputs; 166 MiB, weights stored in float16."),
    ("food-photo-nutrition-finetuned", "food", "phone-camera",
     "Food | fine-tuned end to end; beats Qwen4 on a food set it never saw, loses to guessing on ordinary people's photos. Passed the emulator."),
    ("finger-heart-rate-camera", "heart", "phone-camera",
     "Heart | heart rate from a fingertip on the rear camera, with a quality check. Passed the emulator."),
    ("face-heart-rate-selfie", "heart", "phone-camera",
     "Heart | heart rate from a 30-second selfie video, with a quality check. Waits for the app's face_video input."),
    ("kron-ppg-age", "heart", "wear-os",
     "Heart | vascular age from a pulse wave (PPG)."),
    ("watch-activity-wisdm", "movement", "wear-os",
     "Movement | activity (and an eating guess) from a Wear OS watch's motion sensors. Not yet runnable in the app."),
    ("watch-exercise-mmfit", "movement", "wear-os",
     "Movement | which of ten gym exercises, or rest, from a Wear OS watch; 95 % right on people it never saw. Not yet runnable in the app."),
    ("gait-steps-phone-pocket", "movement", "phone-sensors",
     "Movement | steps and how even they are, phone in a trouser pocket. Passed the emulator."),
    ("face-age-mivolo", "face", "phone-camera",
     "Face | how old a face looks, from one selfie; compare it with your real age."),
    ("face-age-dinov3", "face", "phone-camera",
     "Face | how old a face looks; our DINOv3 fine-tune on open face sets, tied with MiVOLO and steadier under beauty filters."),
    ("face-expression-emotiefflib", "face", "phone-camera",
     "Face | facial expression from a selfie (reads expressions, not feelings). Passed the emulator."),
)


# The Hub's official pipeline tags, as its metadata check listed them on 2026-12-12; a card with another one shows a
# "YAML Metadata Warning". Such a tag is replaced by "other".
PIPELINE_TAGS = frozenset((
    "text-classification", "token-classification", "table-question-answering", "question-answering", "zero-shot-classification", "translation",
    "summarization", "feature-extraction", "text-generation", "fill-mask", "sentence-similarity", "text-to-speech",
    "text-to-audio", "automatic-speech-recognition", "audio-to-audio", "audio-classification", "audio-text-to-text", "voice-activity-detection",
    "depth-estimation", "image-classification", "object-detection", "image-segmentation", "text-to-image", "image-to-text",
    "image-to-image", "image-to-video", "unconditional-image-generation", "video-classification", "reinforcement-learning", "robotics",
    "tabular-classification", "tabular-regression", "tabular-to-text", "table-to-text", "multiple-choice", "text-ranking",
    "text-retrieval", "time-series-forecasting", "text-to-video", "image-text-to-text", "image-text-to-image", "image-text-to-video",
    "visual-question-answering", "document-question-answering", "zero-shot-image-classification", "graph-ml", "mask-generation", "zero-shot-object-detection",
    "text-to-3d", "image-to-3d", "image-feature-extraction", "video-text-to-text", "keypoint-detection", "visual-document-retrieval",
    "any-to-any", "video-to-video", "other",
))


# What each model gives, as the one section tag GlucoWatch's model library sorts by (its RM25; the names the runner
# proposed and glucowatch's lead approved on 2026-12-12). One tag from this closed list per model; the runner applies
# them with the `input-*` tags, and this script only checks and repairs. The finer kind is anymodel.json's `task`.
OUTPUT_TAGS = ("glucose-forecasting", "food-from-photo", "age-from-face", "expression-from-face", "heart-rate",
               "activity-recognition", "gait", "age-from-heart")
OUTPUT = {
    "food-photo-nutrition-dinov2-small": "food-from-photo",
    "food-photo-nutrition-dinov2": "food-from-photo",
    "food-photo-nutrition-finetuned": "food-from-photo",
    "finger-heart-rate-camera": "heart-rate",
    "face-heart-rate-selfie": "heart-rate",
    "kron-ppg-age": "age-from-heart",
    "watch-activity-wisdm": "activity-recognition",
    "watch-exercise-mmfit": "activity-recognition",
    "gait-steps-phone-pocket": "gait",
    "face-age-mivolo": "age-from-face",
    "face-age-dinov3": "age-from-face",
    "face-expression-emotiefflib": "expression-from-face",
}
# The library's title of each model: the card's first `# ` heading, at most about 30 characters (the lead's contract).
TITLE_MAX = 30
TITLES = {
    "food-photo-nutrition-dinov2-small": "Food nutrition (small)",
    "food-photo-nutrition-dinov2": "Food nutrition (large)",
    "food-photo-nutrition-finetuned": "Food nutrition (fine-tuned)",
    "finger-heart-rate-camera": "Fingertip heart rate",
    "face-heart-rate-selfie": "Selfie heart rate",
    "kron-ppg-age": "Vascular age from the pulse",
    "watch-activity-wisdm": "Watch activity and eating",
    "watch-exercise-mmfit": "Gym exercise from a watch",
    "gait-steps-phone-pocket": "Steps from a pocket phone",
    "face-age-mivolo": "How old does my face look",
    "face-age-dinov3": "Face age, DINOv3 fine-tune",
    "face-expression-emotiefflib": "Face expression",
}

# The glucose forecasters (the runner's arms, tagged `glucose-forecasting`, and the upper bound, which carries no
# section tag since 2026-12-12; not in the collection, which holds models
# the app downloads by manifest): only their library title and summary are set here. Private ones are skipped by the
# app's listing but carry the same fields, ready for when they go public.
FORECASTERS = {
    "glumind-global-h12": ("GluMind 1-hour forecast",
                           "Forecasts glucose an hour ahead from CGM readings, heart rate and steps."),
    "WHAT_IF_FORECAST-KronLSTM-R.80-10h-planned_bolus-physio_consistency": (
        "KronLSTM what-if, 10 hours", "Forecasts glucose 10 hours ahead; shows how a planned meal or extra insulin changes it."),
    "WHAT_IF_FORECAST-Timestral_28M-R.81-2h-announced_meals-physio_consistency": (
        "Timestral what-if, 2 hours", "Forecasts glucose 2 hours ahead from CGM, insulin and carbs; shows how a meal changes it."),
    "FORECAST-SugarOne-W5.3-10.7h-mard_loss-mv1-s42": (
        "SugarOne 2-hour forecast", "Forecasts glucose 2 hours ahead from 10.7 hours of CGM, insulin and carbs."),
    "NF-TFT-lossmard-ctx576-futurecarbs-fdrop0-refit-mv1-s42": (
        "NF-TFT 2-hour forecast", "Forecasts glucose 2 hours ahead from 48 hours of CGM, insulin and carbs, plus announced carbs."),
    "DUAL_MODE-SugarOne-R.28-72h_past-4h_post-jointmask-carbgrams-threesource-s42": (
        "SugarOne gap-filler, R.28", "Fills a gap in glucose readings, or forecasts past their end, from 72 hours of CGM, insulin, carbs."),
    "DUAL_MODE-CITRAS-FM-W34.2-120h_past-116h_post-jointmask-carbgrams-s42": (
        "CITRAS-FM dual-mode W34.2", "Forecasts glucose or fills a gap in it from 5 days of CGM, insulin and carbs; MetaboNet only."),
    "DUAL_MODE-CITRAS-FM-W38.2-120h_past-116h_post-threemodes-threesource-ilet3-s42": (
        "CITRAS-FM dual-mode W38.2", "Forecasts glucose or fills a gap in it from 5 days of CGM, insulin and carbs; three data sources."),
    "DUAL_MODE-CITRAS-FM-W38.7-120h_past-116h_post-threemodes-hybridrefiner-ilet10-s43": (
        "CITRAS-FM dual-mode W38.7", "Like W38.2, with a refiner head and more iLet pump data in training."),
    "CITRAS-full-1e-4-cov-lossmard-ctx864-futureallchannels-fdrop0-upperbound-mv1-s42": (
        "CITRAS upper bound, test only", "A test model that sees future insulin and carbs: an upper bound, not for real forecasts."),
}



def not_a_forecaster(repo: str) -> bool:
    """A repository that must carry no library section tag: a labelled upper bound (it sees the future it forecasts) or
    an inpaint-only model (it fills gaps, it does not forecast). Read from the name, as the runner's arms are named."""
    name = repo.split("/")[-1].lower()
    return "upperbound" in name or name.startswith("inpaint-")


def with_title(card_text: str, title: str) -> str | None:
    """The card with its first `# ` heading set to TITLE (one added before the body when it has none), or None when it
    already reads so. The YAML front matter is kept as it is."""
    front, body = "", card_text
    if card_text.startswith("---\n"):
        end = card_text.index("\n---\n", 4) + 5
        front, body = card_text[:end], card_text[end:]
    lines = body.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("# "):
            if line == f"# {title}":
                return None
            lines[i] = f"# {title}"
            return front + "\n".join(lines)
    return front + f"\n# {title}\n" + body


# The library's one-line description of each model: the card's `summary:` field, read from the Hub's cardData.
SUMMARY_MAX = 100
SUMMARY = {
    "food-photo-nutrition-dinov2-small": "Carbs, fat, protein, kcal and grams from a photo of a meal.",
    "food-photo-nutrition-dinov2": "The larger food-photo model, same outputs; 166 MiB for the phone.",
    "food-photo-nutrition-finetuned": "Carbs, fat, protein, kcal and grams from a meal photo; our best on photos it never saw.",
    "finger-heart-rate-camera": "Heart rate from a fingertip on the phone's rear camera, with a quality check.",
    "face-heart-rate-selfie": "Heart rate from a 30-second selfie video, with a quality check.",
    "kron-ppg-age": "Vascular age from a watch's pulse wave (PPG).",
    "watch-activity-wisdm": "What you are doing (walking, sitting, eating, ...) from a Wear OS watch's motion sensors.",
    "watch-exercise-mmfit": "Which of ten gym exercises you are doing, or rest, from a Wear OS watch.",
    "gait-steps-phone-pocket": "Steps and how even your walk is, with the phone in a trouser pocket.",
    "face-age-mivolo": "How old a face looks, from one selfie.",
    "face-age-dinov3": "How old a face looks, from one selfie; steady under beauty filters.",
    "face-expression-emotiefflib": "Facial expression from a selfie (it reads expressions, not feelings).",
}


def wrong_output_tags(have: list[str] | None, want: str) -> list[str]:
    """Output tags on a card other than `want`: a model sits in one library section only."""
    return [t for t in (have or []) if t in OUTPUT_TAGS and t != want]


def pipeline_fix(tag: str | None) -> str | None:
    """The pipeline tag to set instead of TAG, or None when TAG is fine (official, or none at all)."""
    return None if tag is None or tag in PIPELINE_TAGS else "other"


def wanted_tags(category: str, input_tag: str, output_tag: str) -> list[str]:
    return [*SHARED, category, input_tag, output_tag]


def missing_tags(have: list[str] | None, want: list[str]) -> list[str]:
    """Tags of `want` not in `have`, in `want`'s order (case as written; the Hub compares tags case-sensitively)."""
    have = set(have or [])
    return [t for t in want if t not in have]


# Where each model stands in the GlucoWatch app, for its card's "Use it in GlucoWatch" section. Change a line when the
# app check of that model changes; the next --apply rewrites the section.
APP = "https://github.com/GlucoseDAO/glucowatch"
IN_APP = {
    "food-photo-nutrition-dinov2-small": "runs in the phone app (checked in the Android emulator)",
    "food-photo-nutrition-finetuned": "runs in the phone app (checked in the Android emulator)",
    "food-photo-nutrition-dinov2": ("made for the phone app since its weights are stored in float16 (166 MiB, under the "
                                    "app's 200 MiB cap); its check in the app is queued"),
    "finger-heart-rate-camera": "runs in the phone app, from the camera or an uploaded video (checked in the emulator)",
    "face-heart-rate-selfie": "not yet runnable in the app: it waits for the app's face_video input (glucowatch RM27)",
    "kron-ppg-age": ("not yet runnable in the app: it needs a PPG input that keeps state between windows "
                     "(see anymodel.draft.json); it reads finger PPG, so on a Galaxy Watch use kron-ppg-wrist-age"),
    "watch-activity-wisdm": "not yet runnable in the app: it has no input for a window of watch motion sensors yet",
    "watch-exercise-mmfit": "not yet runnable in the app: it has no input for a window of watch motion sensors yet",
    "gait-steps-phone-pocket": "runs in the phone app (checked in the emulator)",
    "face-age-mivolo": "made for the phone app; its check in the app is queued",
    "face-age-dinov3": "made for the phone app; its check in the app is queued",
    "face-expression-emotiefflib": "runs in the phone app (checked in the emulator)",
}
APP_SECTION = "## Use it in GlucoWatch"


def app_section(repo: str) -> str:
    return (f"{APP_SECTION}\n\nThis model is made for [GlucoWatch]({APP}), GlucoseDAO's open-source app for Android phones "
            f"and Wear OS watches. In the app: **{IN_APP[repo]}**. Install the phone app from the "
            f"[latest release]({APP}/releases/latest) with [these steps]({APP}/blob/main/docs/install-phone.md); then "
            "**Any model → Add a model → On this phone → Choose one of GlucoseDao's models**. More models for the phone "
            f"and the watch: the [GlucoSuite collection](https://huggingface.co/collections/{ORG}/{COLLECTION_SLUG}). "
            f"Ideas and bugs: [GlucoWatch's issues]({APP}/issues).\n")


def with_app_section(card_text: str, section: str) -> str | None:
    """The card with SECTION before its first "## " heading (after the title and any note under it), or replacing an
    earlier copy of it; None when the card already holds exactly SECTION."""
    lines = card_text.split("\n")
    if APP_SECTION in lines:
        i = lines.index(APP_SECTION)
        j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
        old = "\n".join(lines[i:j]).rstrip("\n") + "\n"
        if old == section:
            return None
        return "\n".join(lines[:i] + section.rstrip("\n").split("\n") + [""] + lines[j:])
    title = next((i for i, l in enumerate(lines) if l.startswith("# ")), None)
    start = 0 if title is None else title + 1
    first = next((k for k in range(start, len(lines)) if lines[k].startswith("## ")), len(lines))
    return "\n".join(lines[:first] + section.rstrip("\n").split("\n") + [""] + lines[first:])


SHOT_NAME = "app-screenshot.png"
SHOT_SECTION = "## In the app"


def shot_differs(api, rid: str, shot: Path) -> bool:
    """True when the model's `app-screenshot.png` on the Hub is missing or not byte-identical to SHOT."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    try:
        have = Path(hf_hub_download(rid, SHOT_NAME, force_download=True)).read_bytes()
    except EntryNotFoundError:
        return True
    return have != shot.read_bytes()


def with_shot_section(card_text: str) -> str | None:
    """The card's text with an "In the app" section after its first heading block, or None when it has one already."""
    if SHOT_SECTION in card_text:
        return None
    section = (f"{SHOT_SECTION}\n\nThe GlucoSuite app running this model in the Android emulator, on the reference "
               f"input:\n\n<img src=\"{SHOT_NAME}\" alt=\"The app showing this model's result\" width=\"300\">\n")
    lines = card_text.split("\n")
    title = next((i for i, l in enumerate(lines) if l.startswith("# ")), None)
    if title is None:
        return section + "\n" + card_text
    nxt = next((i for i in range(title + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[:nxt] + [section] + lines[nxt:])


def library_text(api, rid: str, title: str, summary: str, apply: bool) -> None:
    """Set the card's first heading to TITLE and its `summary:` to SUMMARY, where they differ."""
    from huggingface_hub import ModelCard, metadata_update
    text = with_title(ModelCard.load(rid).content, title)
    if text is not None:
        print(f"{'retitling' if apply else 'would retitle'} {rid}: {title}")
        if apply:
            api.upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=rid,
                            commit_message="Card: a short title for the GlucoWatch model library")
    if ModelCard.load(rid).data.to_dict().get("summary") != summary:
        print(f"{'summarising' if apply else 'would summarise'} {rid}: {summary}")
        if apply:
            metadata_update(rid, {"summary": summary}, overwrite=True,
                            commit_message="Card: one-line summary for the GlucoWatch model library")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true", help="change the Hub; without it, only print")
    ap.add_argument("--shots", type=Path, help="folder of <repo>.png app screenshots")
    args = ap.parse_args()
    from huggingface_hub import HfApi, ModelCard, metadata_update
    api = HfApi()

    found = [c for c in api.list_collections(owner=ORG, limit=100) if c.slug.endswith(COLLECTION_ID)]
    if found:
        coll = api.get_collection(found[0].slug)
        print(f"collection exists: https://huggingface.co/collections/{coll.slug}")
        if (coll.title, coll.description) != (TITLE, DESCRIPTION):
            print(f"{'retitling' if args.apply else 'would retitle'} it: {TITLE!r}")
            if args.apply:
                coll = api.update_collection_metadata(coll.slug, title=TITLE, description=DESCRIPTION)
    elif args.apply:
        coll = api.create_collection(TITLE, namespace=ORG, description=DESCRIPTION, private=False)
        print(f"collection created: https://huggingface.co/collections/{coll.slug}; set COLLECTION_ID to its id")
    else:
        coll = None
        print(f"would create collection {TITLE!r} in {ORG}")
    present = {i.item_id: i for i in coll.items} if coll else {}
    known = {f"{ORG}/{m[0]}" for m in MODELS}
    for extra in sorted(set(present) - known):
        print(f"note: {extra} is in the collection but not in MODELS; left as it is")

    for repo, category, input_tag, note in MODELS:
        rid = f"{ORG}/{repo}"
        if rid not in present:
            print(f"{'adding' if args.apply else 'would add'} {rid}: {note}")
            if args.apply:
                api.add_collection_item(coll.slug, item_id=rid, item_type="model", note=note)
        elif present[rid].note != note:
            print(f"{'noting' if args.apply else 'would note'} {rid}: {note}")
            if args.apply:
                api.update_collection_item(coll.slug, present[rid].item_object_id, note=note)
        have = ModelCard.load(rid).data.tags or []
        add = missing_tags(have, wanted_tags(category, input_tag, OUTPUT[repo]))
        drop = wrong_output_tags(have, OUTPUT[repo])
        if add or drop:
            print(f"{'tagging' if args.apply else 'would tag'} {rid}: + {', '.join(add) or '-'}; - {', '.join(drop) or '-'}")
            if args.apply:
                metadata_update(rid, {"tags": [*(t for t in have if t not in drop), *add]}, overwrite=True,
                                commit_message=f"Card tags: + {', '.join(add) or 'none'}, - {', '.join(drop) or 'none'}")
        library_text(api, rid, TITLES[repo], SUMMARY[repo], args.apply)
        tag = ModelCard.load(rid).data.to_dict().get("pipeline_tag")
        fix = pipeline_fix(tag)
        if fix:
            print(f"{'retagging' if args.apply else 'would retag'} {rid}: pipeline {tag!r} is not one of the Hub's; {fix!r}")
            if args.apply:
                metadata_update(rid, {"pipeline_tag": fix}, overwrite=True,
                                commit_message=f"Card: pipeline tag {fix} (the Hub does not know {tag})")
        text = with_app_section(ModelCard.load(rid).content, app_section(repo))
        if text is not None:
            print(f"{'writing' if args.apply else 'would write'} the GlucoWatch section of {rid}: {IN_APP[repo]}")
            if args.apply:
                api.upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=rid,
                                commit_message="Card: Use it in GlucoWatch")
        shot = args.shots / f"{repo}.png" if args.shots else None
        if shot and shot.is_file():
            text = with_shot_section(ModelCard.load(rid).content)
            if text is None and SHOT_NAME in ModelCard.load(rid).content and shot_differs(api, rid, shot):
                print(f"{'replacing' if args.apply else 'would replace'} the app screenshot of {rid}")
                if args.apply:
                    api.upload_file(path_or_fileobj=str(shot), path_in_repo=SHOT_NAME, repo_id=rid,
                                    commit_message="App screenshot from a newer emulator check")
            if text is not None:
                print(f"{'adding' if args.apply else 'would add'} the app screenshot to {rid}")
                if args.apply:
                    api.upload_file(path_or_fileobj=str(shot), path_in_repo=SHOT_NAME, repo_id=rid,
                                    commit_message="App screenshot from the emulator check")
                    api.upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=rid,
                                    commit_message="Card: In the app, with the emulator screenshot")
    for repo, (title, summary) in FORECASTERS.items():
        library_text(api, f"{ORG}/{repo}", title, summary, args.apply)
    wrong = [m.id for m in api.list_models(author=ORG, full=True)
             if not_a_forecaster(m.id) and set(m.tags or []) & set(OUTPUT_TAGS)]
    if wrong:  # the runner's tags; reported, never fixed here
        raise SystemExit(f"refused: a library section tag on {', '.join(sorted(wrong))}, which is an upper bound or "
                         "inpaint-only; take the tag off (the runner's tags)")
    if coll and args.apply:  # put the items in MODELS' order (a new item lands at the end)
        items = {i.item_id: i for i in api.get_collection(coll.slug).items}
        for pos, m in enumerate(MODELS):
            it = items.get(f"{ORG}/{m[0]}")
            if it is not None and it.position != pos:
                api.update_collection_item(coll.slug, it.item_object_id, position=pos)


if __name__ == "__main__":
    main()
