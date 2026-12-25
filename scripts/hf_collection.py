# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["huggingface_hub>=0.26"]
# ///
"""The GlucoseDao Hugging Face collection of the models the GlucoSuite apps run, and the tags on their cards.

    uv run --script scripts/hf_collection.py [--shots DIR] [--apply]

Facts about a model live in its own card, never here (the owner, 2026-12-16: "I thought we extract stuff from model
cards"; CLAUDE.md §8). A model is in the collection when its card's YAML front matter carries a `glucosuite:` block:

    summary: one line, at most 100 characters (the app's model library shows it)
    glucosuite:
      collection: true
      position: 3            # its place in the collection, unique; the collection is grouped by category
      category: heart        # one of CATEGORIES
      input: phone-camera    # one of INPUTS, the card tag of what the model reads
      output: heart-rate     # one of OUTPUT_TAGS, the library section
      note: "Heart | ..."    # the collection item's note, opening with the category
      in_app: "runs in ..."  # the "Use it in GlucoWatch" section's status line
      backbone: "..."        # the network in plain words, for the app's model list
      accuracy: "..."        # one plain line: the headline number and the test it was measured on

and its title is the card's first `# ` heading, at most 30 characters. The title, summary, backbone and accuracy are
shown to ordinary people in the app: plain words, no model or dataset names, no metric names; the technical detail
belongs in the card's body (the owner, 2026-12-16: "consider normal users (you can put more technical details for
parts of the card that is not importted to the app)"). The script reads every public card of the
GlucoseDao listing and refuses (exit 1, every problem listed, nothing changed) a collection card missing a field or
holding a value outside its list, and a card with a library section tag but no summary or title within the limits.
Then, without `--apply`, it prints what it would change; with it, it reuses the collection by its id (setting its title
and description), adds each model missing from it, sets each item's note and position from the card, adds the shared
and the card's own tags where missing, drops a stray section tag, replaces a pipeline tag the Hub does not know with
`other`, and writes the card's "Use it in GlucoWatch" section from its `in_app` line. With `--shots`, a picture
`<repo>.png` in DIR (the app running that model in the emulator) is uploaded as `app-screenshot.png`, and the card gets
a short "In the app" section showing it, once. To add a model: give its card the block, then run this. Needs a Hub
login with write access to GlucoseDao.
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
# The closed lists a card's glucosuite block is checked against (the collection's contract, not facts about a model).
CATEGORIES = ("food", "heart", "movement", "face")
INPUTS = ("phone-camera", "phone-sensors", "wear-os")
NOTE_MAX = 500          # the Hub refuses a longer collection item note
FIELDS = ("position", "category", "input", "output", "note", "in_app", "backbone", "accuracy")
LINES = ("backbone", "accuracy")        # GlucoWatch's model list shows them (glucowatch/builder, 2026-12-16)
LINE_MAX = 200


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
# The library's title of each model: the card's first `# ` heading, at most about 30 characters (the lead's contract).
TITLE_MAX = 30


def not_a_forecaster(repo: str) -> bool:
    """A repository that must carry no library section tag: a labelled upper bound (it sees the future it forecasts) or
    an inpaint-only model (it fills gaps, it does not forecast). Read from the name, as the runner's arms are named."""
    name = repo.split("/")[-1].lower()
    return "upperbound" in name or name.startswith("inpaint-")


def card_title(card_text: str) -> str | None:
    """The card's first `# ` heading, without the marker, or None when it has none (the YAML front matter skipped)."""
    body = card_text
    if card_text.startswith("---\n"):
        body = card_text[card_text.index("\n---\n", 4) + 5:]
    return next((line[2:].strip() for line in body.split("\n") if line.startswith("# ")), None)


def library_problems(repo: str, meta: dict, text: str) -> list[str]:
    """What a card shown in GlucoWatch's model library lacks: a one-line summary and a short title."""
    out = []
    summary, title = meta.get("summary"), card_title(text)
    if not isinstance(summary, str) or not summary.strip() or "\n" in summary or len(summary) > SUMMARY_MAX:
        out.append(f"{repo}: summary missing, multi-line or over {SUMMARY_MAX} characters: {summary!r}")
    if not title or len(title) > TITLE_MAX:
        out.append(f"{repo}: first heading missing or over {TITLE_MAX} characters: {title!r}")
    return out


def entry_problems(repo: str, meta: dict, text: str) -> list[str]:
    """What a collection card's glucosuite block lacks or holds outside its list, with library_problems; empty when
    the card is complete."""
    g = meta.get("glucosuite") or {}
    out = [f"{repo}: glucosuite.{f} missing" for f in FIELDS if g.get(f) in (None, "")]
    checks = (("category", CATEGORIES), ("input", INPUTS), ("output", OUTPUT_TAGS))
    out += [f"{repo}: glucosuite.{f} {g[f]!r} is not one of {', '.join(allowed)}" for f, allowed in checks
            if g.get(f) not in (None, "") and g[f] not in allowed]
    if g.get("position") not in (None, "") and (not isinstance(g["position"], int) or isinstance(g["position"], bool)):
        out.append(f"{repo}: glucosuite.position {g['position']!r} is not a whole number")
    note = g.get("note")
    if isinstance(note, str) and note and (len(note) > NOTE_MAX or g.get("category")
                                            and note.split(" | ")[0].lower() != str(g["category"])):
        out.append(f"{repo}: glucosuite.note must open with its category and stay within {NOTE_MAX} characters")
    out += [f"{repo}: glucosuite.{f} must be one line of at most {LINE_MAX} characters" for f in LINES
            if g.get(f) not in (None, "") and (not isinstance(g[f], str) or not g[f].strip() or "\n" in g[f] or len(g[f]) > LINE_MAX)]
    return out + library_problems(repo, meta, text)


def to_retire(present: list[str], retired: list[str], org: str = ORG) -> list[str]:
    """The collection items to take out: those whose card says `collection: false`, in writing.

    A model leaves the collection when its own card retires it, never because a card went missing or a scan came
    back short: a card that carries no glucosuite block at all is something a person added by hand, and it is left
    alone. The owner, 2026-12-25, on models that do no better than guessing: "we should cut down too shitty models
    from hf collection overall not only foodwise". Taking an item out of the collection leaves the model itself on
    the Hub, so this is undone by putting `collection: true` back.
    """
    want = {f"{org}/{r}" for r in retired}
    return sorted(i for i in present if i in want)


def collection_order(entries: list[tuple[str, dict]]) -> list[str]:
    """``(repo, glucosuite block)`` pairs -> the repos in collection order; refuses a shared position or a category
    split in two by another."""
    ordered = sorted(entries, key=lambda e: e[1]["position"])
    pos = [g["position"] for _, g in ordered]
    if len(set(pos)) != len(pos):
        raise SystemExit(f"refused: two cards share a glucosuite.position: {sorted(set(p for p in pos if pos.count(p) > 1))}")
    cats = [g["category"] for _, g in ordered]
    if any(cats.index(c) != i and cats[i - 1] != c for i, c in enumerate(cats)):
        raise SystemExit(f"refused: the collection's categories are not grouped by position: {cats}")
    return [r for r, _ in ordered]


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


# The library's one-line description of each model: the card's `summary:` field.
SUMMARY_MAX = 100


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


# Where a model stands in the GlucoWatch app is its card's glucosuite.in_app line; change it there when its app check
# changes, and the next --apply rewrites the section.
APP = "https://github.com/GlucoseDAO/glucowatch"
APP_SECTION = "## Use it in GlucoWatch"


def app_section(in_app: str) -> str:
    return (f"{APP_SECTION}\n\nThis model is made for [GlucoWatch]({APP}), GlucoseDAO's open-source app for Android phones "
            f"and Wear OS watches. In the app: **{in_app}**. Install the phone app from the "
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

    cards, problems, retired = {}, [], []
    for m in api.list_models(author=ORG, full=True):
        if m.private:
            continue
        repo = m.id.split("/")[-1]
        try:
            card = ModelCard.load(m.id)
        except Exception as err:  # a repo with no README: nothing of ours to read
            print(f"note: {m.id} has no card ({type(err).__name__}); skipped")
            continue
        meta = card.data.to_dict()
        block = meta.get("glucosuite") or {}
        if block.get("collection"):
            problems += entry_problems(repo, meta, card.content)
            cards[repo] = (meta, card.content)
        else:
            if "collection" in block:
                retired.append(repo)
            if set(meta.get("tags") or []) & set(OUTPUT_TAGS):
                problems += library_problems(repo, meta, card.content)
    if problems:
        raise SystemExit("refused, nothing changed: fix these cards first\n  " + "\n  ".join(problems))
    order = collection_order([(r, meta["glucosuite"]) for r, (meta, _) in cards.items()])
    out = to_retire(list(present), retired)
    for rid in out:
        print(f"{'taking out of the collection' if args.apply else 'would take out of the collection'} {rid}: "
              "its card says collection: false; the model itself stays on the Hub")
        if args.apply:
            api.delete_collection_item(coll.slug, present[rid].item_object_id)
    for extra in sorted(set(present) - {f"{ORG}/{r}" for r in order} - set(out)):
        print(f"note: {extra} is in the collection but its card has no glucosuite block; left as it is")

    for repo in order:
        meta, content = cards[repo]
        g = meta["glucosuite"]
        rid, note = f"{ORG}/{repo}", g["note"]
        if rid not in present:
            print(f"{'adding' if args.apply else 'would add'} {rid}: {note}")
            if args.apply:
                api.add_collection_item(coll.slug, item_id=rid, item_type="model", note=note)
        elif present[rid].note != note:
            print(f"{'noting' if args.apply else 'would note'} {rid}: {note}")
            if args.apply:
                api.update_collection_item(coll.slug, present[rid].item_object_id, note=note)
        have = meta.get("tags") or []
        add = missing_tags(have, wanted_tags(g["category"], g["input"], g["output"]))
        drop = wrong_output_tags(have, g["output"])
        if add or drop:
            print(f"{'tagging' if args.apply else 'would tag'} {rid}: + {', '.join(add) or '-'}; - {', '.join(drop) or '-'}")
            if args.apply:
                metadata_update(rid, {"tags": [*(t for t in have if t not in drop), *add]}, overwrite=True,
                                commit_message=f"Card tags: + {', '.join(add) or 'none'}, - {', '.join(drop) or 'none'}")
        tag = meta.get("pipeline_tag")
        fix = pipeline_fix(tag)
        if fix:
            print(f"{'retagging' if args.apply else 'would retag'} {rid}: pipeline {tag!r} is not one of the Hub's; {fix!r}")
            if args.apply:
                metadata_update(rid, {"pipeline_tag": fix}, overwrite=True,
                                commit_message=f"Card: pipeline tag {fix} (the Hub does not know {tag})")
        text = with_app_section(ModelCard.load(rid).content, app_section(g["in_app"]))
        if text is not None:
            print(f"{'writing' if args.apply else 'would write'} the GlucoWatch section of {rid}: {g['in_app']}")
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
    wrong = [m.id for m in api.list_models(author=ORG, full=True)
             if not_a_forecaster(m.id) and set(m.tags or []) & set(OUTPUT_TAGS)]
    if wrong:  # the runner's tags; reported, never fixed here
        raise SystemExit(f"refused: a library section tag on {', '.join(sorted(wrong))}, which is an upper bound or "
                         "inpaint-only; take the tag off (the runner's tags)")
    if coll and args.apply:  # put the items in the cards' order (a new item lands at the end)
        items = {i.item_id: i for i in api.get_collection(coll.slug).items}
        for pos, repo in enumerate(order):
            it = items.get(f"{ORG}/{repo}")
            if it is not None and it.position != pos:
                api.update_collection_item(coll.slug, it.item_object_id, position=pos)


if __name__ == "__main__":
    main()
