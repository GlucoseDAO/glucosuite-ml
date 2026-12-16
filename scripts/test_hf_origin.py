from hf_origin import KINDS, origin_tags, read_origin, wanted_metadata

# Origin lines as the live GlucoseDao cards carry them (2026-12-16).
MIVOLO = ("**Origin:** converted by GlucoseDAO from [MiVOLO v2](https://huggingface.co/iitolstykh/mivolo_v2) at revision "
          "e8bdd8a, with [MiVOLO's code](https://github.com/WildChlamydia/MiVOLO/tree/37475e3f8818b5f22448003feec3e64b01bfb188):"
          " no weights changed.")
DINOV3 = ("**Origin:** fine-tuned by GlucoseDAO from [DINOv3 ConvNeXt-tiny]"
          "(https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m).")
HEADS = ("**Origin:** trained by GlucoseDAO (the five output heads) on a frozen "
         "[DINOv2-small](https://huggingface.co/facebook/dinov2-small).")


def card(line: str | None) -> str:
    body = "---\ntags:\n- onnx\n---\n\n# A model\n\n"
    return body + (line + "\n\n" if line else "") + "It reads something. See https://huggingface.co/datasets/x/y.\n"


def test_kind_and_linked_models_come_from_the_line():
    assert read_origin(card(MIVOLO)) == ("converted", ["iitolstykh/mivolo_v2"])
    assert read_origin(card(DINOV3)) == ("finetuned", ["facebook/dinov3-convnext-tiny-pretrain-lvd1689m"])
    assert read_origin(card(HEADS)) == ("trained", ["facebook/dinov2-small"])
    assert {read_origin(card(l))[0] for l in (MIVOLO, DINOV3, HEADS)} == set(KINDS)


def test_links_outside_the_line_and_non_model_links_are_not_bases():
    line = ("**Origin:** fine-tuned by GlucoseDAO from [A](https://huggingface.co/a/b), data "
            "[D](https://huggingface.co/datasets/c/d), again [A](https://huggingface.co/a/b).")
    assert read_origin(card(line)) == ("finetuned", ["a/b"])


def test_no_line_or_no_kind_is_unknown_not_a_default():
    assert read_origin(card(None)) is None
    assert read_origin(card("**Origin:** borrowed from somewhere.")) is None


def test_one_origin_tag_only():
    assert origin_tags(["onnx", "origin-trained"], "converted") == ["onnx", "origin-converted"]
    assert origin_tags(None, "trained") == ["origin-trained"]


def test_metadata_follows_the_line_and_is_idempotent():
    kind, bases = read_origin(card(DINOV3))
    change = wanted_metadata({"tags": ["onnx", "origin-trained"]}, kind, bases)
    assert change == {"tags": ["onnx", "origin-finetuned"], "base_model": bases[0], "base_model_relation": "finetune"}
    assert wanted_metadata({"tags": ["onnx"], **change}, kind, bases) == {}
    # converted or trained: only the tag; a base_model a person set is left alone
    kind, bases = read_origin(card(HEADS))
    assert wanted_metadata({"tags": ["origin-trained"], "base_model": "x/y"}, kind, bases) == {}


def test_only_the_model_after_from_is_the_base_not_a_teacher():
    line = ("**Origin:** fine-tuned by GlucoseDAO from [S](https://huggingface.co/f/small), distilled from a fine-tune "
            "of [T](https://huggingface.co/f/large).")
    kind, bases = read_origin(card(line))
    assert bases == ["f/small", "f/large"]
    change = wanted_metadata({"tags": [], "base_model": ["f/small", "f/large"]}, kind, bases)
    assert change["base_model"] == "f/small"
