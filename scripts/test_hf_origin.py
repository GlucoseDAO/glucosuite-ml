import pytest

from hf_origin import KINDS, ORIGIN, PREFIX, origin_line, origin_tags, with_origin

CARD = "---\ntags:\n- onnx\n---\n\n# Face age\n\nIt reads a face.\n\n## Files\n"


def test_origin_goes_right_under_the_title_once():
    line = origin_line("converted", "X at abc")
    out = with_origin(CARD, line)
    lines = out.split("\n")
    t = lines.index("# Face age")
    assert lines[t + 1:t + 4] == ["", line, ""]
    assert lines[t + 4] == "It reads a face."
    assert with_origin(out, line) is None  # already there: nothing to write
    assert out.replace(line + "\n\n", "") == CARD  # nothing else moved


def test_a_changed_origin_replaces_the_old_line():
    first = with_origin(CARD, origin_line("trained", "from scratch"))
    second = with_origin(first, origin_line("finetuned", "Y"))
    assert second.count(PREFIX) == 1 and "fine-tuned by GlucoseDAO from Y." in second
    assert second == with_origin(CARD, origin_line("finetuned", "Y"))


def test_a_card_without_title_refuses():
    with pytest.raises(ValueError):
        with_origin("no title here\n", origin_line("trained", "x"))


def test_one_origin_tag_only():
    assert origin_tags(["onnx", "origin-trained"], "converted") == ["onnx", "origin-converted"]
    assert origin_tags(None, "trained") == ["origin-trained"]


def test_every_recorded_origin_has_a_known_kind_and_a_link_or_reason():
    for repo, (kind, text) in ORIGIN.items():
        assert kind in KINDS, repo
        line = origin_line(kind, text)
        assert line.startswith(PREFIX)
        if kind != "trained":
            assert "](" in text, f"{repo}: a converted or fine-tuned model names its base with a link"
    with pytest.raises(ValueError):
        origin_line("borrowed", "x")
