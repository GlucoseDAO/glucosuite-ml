"""Tests for hf_collection: which tags a card lacks, the pipeline tag, and where the app sections go in a card."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pytest  # noqa: E402

from hf_collection import (  # noqa: E402
    APP_SECTION, LINE_MAX, CATEGORIES, DESCRIPTION, INPUTS, NOTE_MAX, OUTPUT_TAGS, PIPELINE_TAGS, SUMMARY_MAX, TITLE_MAX,
    SHOT_SECTION, TITLE, app_section, card_title, collection_order, entry_problems, library_problems, missing_tags,
    pipeline_fix, wanted_tags, with_app_section, with_shot_section, with_title, wrong_output_tags, not_a_forecaster,
)

CARD = "---\nsummary: Steps and how even your walk is.\n---\n\n# Steps from a pocket phone\n\nText.\n"


def meta(**block):
    g = {"collection": True, "position": 8, "category": "movement", "input": "phone-sensors", "output": "gait",
         "note": "Movement | steps from a pocket phone.", "in_app": "runs in the phone app",
         "backbone": "a small 1-D CNN", "accuracy": "finds steps with F1 0.89"}
    g.update(block)
    return {"summary": "Steps and how even your walk is.", "glucosuite": {k: v for k, v in g.items() if v is not None}}


def test_missing_tags_keeps_order_and_skips_present_ones():
    want = wanted_tags("food", "phone-camera", "food-from-photo")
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


def test_a_complete_card_has_no_problems_and_its_title_is_read_from_the_first_heading():
    assert card_title(CARD) == "Steps from a pocket phone"
    assert card_title("---\na: 1\n---\nNo heading.\n") is None
    assert entry_problems("gait", meta(), CARD) == []


@pytest.mark.parametrize("field", ["position", "category", "input", "output", "note", "in_app", "backbone", "accuracy"])
def test_a_missing_field_is_named(field):
    assert entry_problems("gait", meta(**{field: None}), CARD) == [f"gait: glucosuite.{field} missing"]


def test_values_outside_their_lists_and_a_note_off_its_category_are_refused():
    bad = entry_problems("gait", meta(category="sleep", input="ring", output="steps", position=True,
                                      note="Heart | wrong section"), CARD)
    assert [p.split(" ")[1] for p in bad] == ["glucosuite.category", "glucosuite.input", "glucosuite.output",
                                               "glucosuite.position", "glucosuite.note"]
    assert entry_problems("gait", meta(note="Movement | " + "x" * NOTE_MAX), CARD)[0].endswith(f"within {NOTE_MAX} characters")


def test_backbone_and_accuracy_are_one_short_line():
    assert entry_problems("gait", meta(backbone="a small CNN", accuracy="4.5 years off"), CARD) == []
    bad = entry_problems("gait", meta(backbone="two\nlines", accuracy="x" * (LINE_MAX + 1)), CARD)
    assert [p.split(" ")[1] for p in bad] == ["glucosuite.backbone", "glucosuite.accuracy"]


def test_library_cards_need_a_one_line_summary_and_a_short_title():
    assert library_problems("m", {"summary": "ok"}, "# Short\n") == []
    assert len(library_problems("m", {}, "no heading")) == 2
    assert len(library_problems("m", {"summary": "x" * (SUMMARY_MAX + 1)}, "# " + "t" * (TITLE_MAX + 1))) == 2
    assert len(library_problems("m", {"summary": "two\nlines"}, "# T\n")) == 1


def test_collection_order_follows_position_and_refuses_a_tie_or_a_split_category():
    e = [("b", {"position": 2, "category": "heart"}), ("a", {"position": 0, "category": "food"}),
         ("c", {"position": 1, "category": "food"})]
    assert collection_order(e) == ["a", "c", "b"]
    with pytest.raises(SystemExit, match="share a glucosuite.position"):
        collection_order(e + [("d", {"position": 2, "category": "heart"})])
    with pytest.raises(SystemExit, match="not grouped"):
        collection_order(e + [("d", {"position": 3, "category": "food"})])


def test_title_description_and_notes_fit_the_hubs_limits():
    """The Hub refuses a collection description over 150 characters, a title over 60, an item note over 500."""
    assert len(DESCRIPTION) <= 150 and len(TITLE) <= 60 and NOTE_MAX == 500
    assert set(CATEGORIES) and set(INPUTS) and len(set(OUTPUT_TAGS)) == len(OUTPUT_TAGS)


def test_pipeline_fix_replaces_only_tags_the_hub_does_not_know():
    assert pipeline_fix("time-series-classification") == "other"
    assert pipeline_fix("image-classification") is None and pipeline_fix("other") is None
    assert pipeline_fix(None) is None
    assert "time-series-forecasting" in PIPELINE_TAGS and len(PIPELINE_TAGS) == 57


def test_the_app_section_carries_its_line():
    sec = app_section("not yet runnable in the app")
    assert sec.startswith(APP_SECTION) and "**not yet runnable in the app**" in sec and "github.com/GlucoseDAO/glucowatch" in sec


def test_app_section_goes_after_the_title_note_and_before_the_first_subsection():
    card = "---\nlicense: mit\n---\n\n# Title\n\n> A note.\n\nIntro.\n\n## How good\n\nNumbers.\n"
    out = with_app_section(card, app_section("runs in the phone app"))
    assert out.index("> A note.") < out.index("Intro.") < out.index(APP_SECTION) < out.index("## How good")
    assert with_app_section(out, app_section("runs in the phone app")) is None


def test_app_section_is_replaced_not_repeated_when_its_line_changes():
    card = "# Title\n\n## How good\n\nNumbers.\n"
    first = with_app_section(card, app_section("runs in the phone app"))
    second = with_app_section(first, app_section("its check in the app is queued"))
    assert second.count(APP_SECTION) == 1 and "its check in the app is queued" in second
    assert "runs in the phone app" not in second and second.endswith("## How good\n\nNumbers.\n")


def test_a_stray_output_tag_is_dropped_and_the_right_one_kept():
    have = ["onnx", "food-from-photo", "glucose-forecasting", "age-from-face", "food"]
    assert wrong_output_tags(have, "food-from-photo") == ["glucose-forecasting", "age-from-face"]
    assert wrong_output_tags(None, "gait") == [] and wrong_output_tags(["gait"], "gait") == []


def test_title_replaces_only_the_first_heading_and_keeps_the_front_matter():
    card = "---\ntags:\n- onnx\n---\n\n# Old long title here\n\nText.\n\n# Second\n"
    new = with_title(card, "Short")
    assert new == "---\ntags:\n- onnx\n---\n\n# Short\n\nText.\n\n# Second\n"
    assert with_title(new, "Short") is None
    assert with_title("---\na: 1\n---\nNo heading.\n", "T") == "---\na: 1\n---\n\n# T\nNo heading.\n"


def test_upper_bounds_and_inpainters_are_never_given_a_section():
    assert not_a_forecaster("GlucoseDao/CITRAS-full-1e-4-cov-lossmard-ctx864-futureallchannels-fdrop0-upperbound-mv1-s42")
    assert not_a_forecaster("GlucoseDao/INPAINT-CITRAS-120h_past-116h_post-one_sensor_wear-bidirectional_attention-full_finetune-s42")
    assert not not_a_forecaster("GlucoseDao/DUAL_MODE-CITRAS-FM-W34.2-120h_past-116h_post-jointmask-carbgrams-s42")
    assert not not_a_forecaster("GlucoseDao/gait-steps-phone-pocket")


def test_a_card_that_retires_itself_is_taken_out_and_a_hand_added_item_is_not():
    """A model leaves the collection only when its own card says `collection: false`. An item someone added by
    hand, whose card has no glucosuite block at all, must survive a run: removing it would quietly undo their
    work, and the collection is what the app's model library shows."""
    from hf_collection import to_retire
    present = ["GlucoseDao/watch-activity-wisdm", "GlucoseDao/face-age-dinov3", "GlucoseDao/some-hand-added"]
    assert to_retire(present, ["watch-activity-wisdm"]) == ["GlucoseDao/watch-activity-wisdm"]
    assert to_retire(present, []) == []


def test_retiring_a_model_that_is_not_in_the_collection_asks_for_nothing():
    """Running twice must not try to remove what is already gone."""
    from hf_collection import to_retire
    assert to_retire(["GlucoseDao/face-age-dinov3"], ["watch-activity-wisdm"]) == []
