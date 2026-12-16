# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["huggingface_hub>=0.26"]
# ///
"""Keep each GlucoseDao model card's origin metadata in line with the Origin line written in the card itself.

    uv run --script scripts/hf_origin.py [--apply]

The card is the source: whoever publishes a model writes, right under its title, one line

    **Origin:** trained by GlucoseDAO ...
    **Origin:** fine-tuned by GlucoseDAO from [Base](https://huggingface.co/org/base) ...
    **Origin:** converted by GlucoseDAO from [Original](link) ...: no weights changed.

This script reads that line from every card in GlucoseDao and derives the rest from it, so nothing about any model is
written here: one tag, `origin-trained`, `origin-finetuned` or `origin-converted` (any other origin-* tag removed), and
for a fine-tune the Hub's own `base_model` (the first Hugging Face model the line links: the one after "from"; a
teacher or other model named later is not its base) with `base_model_relation: finetune`, which puts it in the base model's model tree. A card with no Origin line, or one that names no kind, is
listed and the run exits 1: its origin is looked up and written into the card, never guessed. Without `--apply` it
prints what it would change.
"""
from __future__ import annotations

import argparse
import re

ORG = "GlucoseDao"
PREFIX = "**Origin:** "
# The verb in the line -> the kind, the tag's suffix.
VERBS = {"trained": "trained", "fine-tuned": "finetuned", "converted": "converted"}
KINDS = tuple(VERBS.values())
LINE = re.compile(r"^\*\*Origin:\*\* (trained|fine-tuned|converted) by GlucoseDAO\b")
HF_MODEL = re.compile(r"https://huggingface\.co/([A-Za-z0-9][\w.-]*/[\w.-]*[\w])(?=[)/\s#?]|$)")
NOT_MODELS = {"datasets", "spaces", "docs", "blog", "papers", "collections"}


def read_origin(card_text: str) -> tuple[str, list[str]] | None:
    """(kind, the Hugging Face models the line links, in order) from the card's Origin line; None when the card has no
    such line, or its line names no kind (both are for a person to fix in the card)."""
    for l in card_text.split("\n"):
        if l.startswith(PREFIX):
            m = LINE.match(l)
            if m is None:
                return None
            bases = []
            for rid in HF_MODEL.findall(l):
                if rid.split("/", 1)[0] not in NOT_MODELS and rid not in bases:
                    bases.append(rid)
            return VERBS[m.group(1)], bases
    return None


def origin_tags(have: list[str] | None, kind: str) -> list[str]:
    """HAVE with exactly one origin tag, `origin-<kind>`, in place of any other."""
    keep = [t for t in (have or []) if not t.startswith("origin-")]
    return keep + [f"origin-{kind}"]


def wanted_metadata(data: dict, kind: str, bases: list[str]) -> dict:
    """The card metadata keys to change so they agree with the Origin line; empty when they already do. Only a fine-tune
    with a linked Hub model gets `base_model`, the first one; for the others an existing `base_model` is left alone (a person set it)."""
    out = {}
    tags = data.get("tags") or []
    want = origin_tags(tags, kind)
    if sorted(want) != sorted(tags):
        out["tags"] = want
    if kind == "finetuned" and bases:
        have = data.get("base_model")
        have = [have] if isinstance(have, str) else (have or [])
        if have != bases[:1]:
            out["base_model"] = bases[0]
        if data.get("base_model_relation") != "finetune":
            out["base_model_relation"] = "finetune"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true", help="change the Hub; without it, only print")
    args = ap.parse_args()
    from huggingface_hub import HfApi, ModelCard, metadata_update
    api = HfApi()
    missing = []
    for repo in sorted(m.id for m in api.list_models(author=ORG)):
        card = ModelCard.load(repo)
        found = read_origin(card.content)
        if found is None:
            missing.append(repo)
            continue
        kind, bases = found
        change = wanted_metadata(card.data.to_dict(), kind, bases)
        if change:
            print(f"{'updating' if args.apply else 'would update'} {repo}: {change}")
            if args.apply:
                metadata_update(repo, change, overwrite=True,
                                commit_message="Card: origin metadata from the card's own Origin line")
    if missing:
        raise SystemExit("no Origin line (or one naming no kind) in: " + ", ".join(missing)
                         + f"\nwrite one under the card's title, starting {PREFIX!r}; never guessed here")


if __name__ == "__main__":
    main()
