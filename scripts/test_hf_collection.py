"""Tests for hf_collection: which tags a card lacks, and where the app screenshot section goes in a card."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hf_collection import DESCRIPTION, MODELS, TITLE, SHOT_SECTION, missing_tags, wanted_tags, with_shot_section  # noqa: E402


def test_missing_tags_keeps_order_and_skips_present_ones():
    want = wanted_tags("food", "phone-camera")
    assert missing_tags(None, want) == want
    assert missing_tags(["onnx", "food", "other"], want) == [t for t in want if t not in ("onnx", "food")]
    assert missing_tags(want, want) == []


def test_shot_section_goes_before_the_first_subsection_and_only_once():
    card = "# Steps from a pocket\n\nIntro line.\n\n## How to use\n\nDo this.\n"
    out = with_shot_section(card)
    assert out.index("# Steps from a pocket") < out.index(SHOT_SECTION) < out.index("## How to use")
    assert out.replace(out[out.index(SHOT_SECTION):out.index("## How to use")], "") == card
    assert with_shot_section(out) is None


def test_shot_section_without_subsections_or_title():
    assert with_shot_section("# Title\n\nOnly text.").endswith("width=\"300\">\n")
    assert with_shot_section("No title here.").startswith(SHOT_SECTION)


def test_models_are_unique_and_grouped_by_category():
    repos = [m[0] for m in MODELS]
    cats = [m[1] for m in MODELS]
    assert len(set(repos)) == len(repos)
    assert all(cats.index(c) == i or cats[i - 1] == c for i, c in enumerate(cats))
    assert all(m[3].split(" | ")[0].lower() == m[1] for m in MODELS)


def test_title_description_and_notes_fit_the_hubs_limits():
    """The Hub refuses a collection description over 150 characters, a title over 60, an item note over 500."""
    assert len(DESCRIPTION) <= 150 and len(TITLE) <= 60
    assert all(len(m[3]) <= 500 for m in MODELS)
