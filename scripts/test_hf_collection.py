"""Tests for hf_collection: which tags a card lacks, the pipeline tag, and where the app sections go in a card."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hf_collection import (  # noqa: E402
    APP_SECTION, DESCRIPTION, FORECASTERS, IN_APP, MODELS, OUTPUT, OUTPUT_TAGS, PIPELINE_TAGS, SUMMARY, SUMMARY_MAX, TITLE_MAX, TITLES, SHOT_SECTION, TITLE, app_section, missing_tags,
    pipeline_fix, wanted_tags, with_app_section, with_shot_section, with_title, wrong_output_tags, not_a_forecaster,
)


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


def test_pipeline_fix_replaces_only_tags_the_hub_does_not_know():
    assert pipeline_fix("time-series-classification") == "other"
    assert pipeline_fix("image-classification") is None and pipeline_fix("other") is None
    assert pipeline_fix(None) is None
    assert "time-series-forecasting" in PIPELINE_TAGS and len(PIPELINE_TAGS) == 57


def test_every_model_has_an_app_line_and_the_section_names_it():
    assert set(IN_APP) == {m[0] for m in MODELS}
    assert IN_APP["food-photo-nutrition-finetuned"] != IN_APP["food-photo-nutrition-dinov2"]  # the replace test uses both
    sec = app_section("watch-exercise-mmfit")
    assert sec.startswith(APP_SECTION) and IN_APP["watch-exercise-mmfit"] in sec and "github.com/GlucoseDAO/glucowatch" in sec


def test_app_section_goes_after_the_title_note_and_before_the_first_subsection():
    card = "---\nlicense: mit\n---\n\n# Title\n\n> A note.\n\nIntro.\n\n## How good\n\nNumbers.\n"
    out = with_app_section(card, app_section("gait-steps-phone-pocket"))
    assert out.index("> A note.") < out.index("Intro.") < out.index(APP_SECTION) < out.index("## How good")
    assert with_app_section(out, app_section("gait-steps-phone-pocket")) is None


def test_app_section_is_replaced_not_repeated_when_its_line_changes():
    card = "# Title\n\n## How good\n\nNumbers.\n"
    first = with_app_section(card, app_section("food-photo-nutrition-finetuned"))
    second = with_app_section(first, app_section("food-photo-nutrition-dinov2"))
    assert second.count(APP_SECTION) == 1 and IN_APP["food-photo-nutrition-dinov2"] in second
    assert IN_APP["food-photo-nutrition-finetuned"] not in second and second.endswith("## How good\n\nNumbers.\n")


def test_every_model_has_one_library_output_and_a_one_line_summary():
    """GlucoWatch's model library sorts by one output tag from a closed list and shows a one-line summary."""
    repos = {m[0] for m in MODELS}
    assert set(OUTPUT) == repos and set(SUMMARY) == repos and set(TITLES) == repos
    assert all(0 < len(s) <= TITLE_MAX for s in TITLES.values()) and len(set(TITLES.values())) == len(TITLES)
    assert set(OUTPUT.values()) <= set(OUTPUT_TAGS)
    assert all(0 < len(s) <= SUMMARY_MAX and "\n" not in s and s == s.strip() for s in SUMMARY.values())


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


def test_forecasters_have_titles_and_summaries_within_the_limits_and_no_overlap():
    assert not set(FORECASTERS) & {m[0] for m in MODELS}
    titles = [ti for ti, _ in FORECASTERS.values()] + list(TITLES.values())
    assert all(0 < len(ti) <= TITLE_MAX for ti in titles) and len(set(titles)) == len(titles)
    assert all(0 < len(s) <= SUMMARY_MAX and "\n" not in s for _, s in FORECASTERS.values())


def test_upper_bounds_and_inpainters_are_never_given_a_section():
    assert not_a_forecaster("GlucoseDao/CITRAS-full-1e-4-cov-lossmard-ctx864-futureallchannels-fdrop0-upperbound-mv1-s42")
    assert not_a_forecaster("GlucoseDao/INPAINT-CITRAS-120h_past-116h_post-one_sensor_wear-bidirectional_attention-full_finetune-s42")
    assert not not_a_forecaster("GlucoseDao/DUAL_MODE-CITRAS-FM-W34.2-120h_past-116h_post-jointmask-carbgrams-s42")
    assert not any(not_a_forecaster(r) for r in OUTPUT)
