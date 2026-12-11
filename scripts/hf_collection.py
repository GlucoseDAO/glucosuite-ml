# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["huggingface_hub>=0.26"]
# ///
"""The GlucoseDao Hugging Face collection of the models the GlucoSuite apps run, and the tags on their cards.

    uv run --script scripts/hf_collection.py [--shots DIR] [--apply]

Without `--apply` it prints what it would change and changes nothing. With it, it creates the collection when none of
its id exists in GlucoseDao (else reuses it, setting its title and description to the ones below), adds any model missing from it, sets each item's note to the one
below, and adds the shared tags to each model card that lacks them (other card metadata is kept as it is). With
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
DESCRIPTION = "Small ONNX models the GlucoSuite phone and Wear OS apps download and run offline, each with a reference input and output."  # Hub limit: 150
SHARED = ("glucosuite", "glucosedao", "on-device", "onnx")
# (repo, category, input tag, note): the order is the collection's order, grouped by category.
MODELS = (
    ("food-photo-nutrition-dinov2-small", "food", "phone-camera",
     "Food | carbs, fat, protein, kcal and grams from a meal photo. Passed the emulator."),
    ("food-photo-nutrition-dinov2", "food", "phone-camera",
     "Food | the larger food-photo model, same outputs, a bigger download."),
    ("food-photo-nutrition-finetuned", "food", "phone-camera",
     "Food | fine-tuned end to end; beats Qwen4 on a food set it never saw, but loses to guessing on ordinary people's photos."),
    ("finger-heart-rate-camera", "heart", "phone-camera",
     "Heart | heart rate from a fingertip on the rear camera, with a quality check. Passed the emulator."),
    ("kron-ppg-age", "heart", "wear-os",
     "Heart | vascular age from a pulse wave (PPG)."),
    ("watch-activity-wisdm", "movement", "wear-os",
     "Movement | activity (and an eating guess) from a Wear OS watch's motion sensors. Not yet runnable in the app."),
    ("watch-exercise-mmfit", "movement", "wear-os",
     "Movement | which of ten gym exercises, or rest, from a Wear OS watch; 95 % right on people it never saw. Not yet runnable in the app."),
    ("gait-steps-phone-pocket", "movement", "phone-sensors",
     "Movement | steps and how even they are, phone in a trouser pocket. Passed the emulator."),
    ("face-expression-emotiefflib", "face", "phone-camera",
     "Face | facial expression from a selfie (reads expressions, not feelings). Passed the emulator."),
)


def wanted_tags(category: str, input_tag: str) -> list[str]:
    return [*SHARED, category, input_tag]


def missing_tags(have: list[str] | None, want: list[str]) -> list[str]:
    """Tags of `want` not in `have`, in `want`'s order (case as written; the Hub compares tags case-sensitively)."""
    have = set(have or [])
    return [t for t in want if t not in have]


SHOT_NAME = "app-screenshot.png"
SHOT_SECTION = "## In the app"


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
    if coll and args.apply:  # put the items in MODELS' order (a new item lands at the end)
        items = {i.item_id: i for i in api.get_collection(coll.slug).items}
        for pos, m in enumerate(MODELS):
            it = items.get(f"{ORG}/{m[0]}")
            if it is not None and it.position != pos:
                api.update_collection_item(coll.slug, it.item_object_id, position=pos)
        add = missing_tags(ModelCard.load(rid).data.tags, wanted_tags(category, input_tag))
        if add:
            print(f"{'tagging' if args.apply else 'would tag'} {rid}: + {', '.join(add)}")
            if args.apply:
                have = ModelCard.load(rid).data.tags or []
                metadata_update(rid, {"tags": [*have, *add]}, overwrite=True,
                                commit_message=f"Card tags: + {', '.join(add)}")
        shot = args.shots / f"{repo}.png" if args.shots else None
        if shot and shot.is_file():
            text = with_shot_section(ModelCard.load(rid).content)
            if text is not None:
                print(f"{'adding' if args.apply else 'would add'} the app screenshot to {rid}")
                if args.apply:
                    api.upload_file(path_or_fileobj=str(shot), path_in_repo=SHOT_NAME, repo_id=rid,
                                    commit_message="App screenshot from the emulator check")
                    api.upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=rid,
                                    commit_message="Card: In the app, with the emulator screenshot")


if __name__ == "__main__":
    main()
