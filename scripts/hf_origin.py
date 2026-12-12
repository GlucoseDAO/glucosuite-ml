# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["huggingface_hub>=0.26"]
# ///
"""Say on every GlucoseDao model card whether GlucoseDAO trained, fine-tuned or only converted the model.

    uv run --script scripts/hf_origin.py [--apply]

Each card gets one `**Origin:** ...` line right under its title (replacing an earlier one) and one tag, `origin-trained`,
`origin-finetuned` or `origin-converted` (any other origin-* tag is removed), so the app and the Hub can filter. A model
in GlucoseDao that ORIGIN does not name stops the run: its origin is looked up, never guessed. Without `--apply` it
prints what it would change.
"""
from __future__ import annotations

import argparse

ORG = "GlucoseDao"
KINDS = ("trained", "finetuned", "converted")
HF = "https://huggingface.co"
GML = "https://github.com/GlucoseDAO/glucosuite-ml"
CITRAS = f"[CITRAS-FM]({HF}/hitachi-nlp/citras-fm)"

# repo -> (kind, what follows "trained by GlucoseDAO" / "fine-tuned by GlucoseDAO from" / "converted by GlucoseDAO from").
ORIGIN = {
    "face-age-mivolo": ("converted", f"[MiVOLO v2]({HF}/iitolstykh/mivolo_v2) at revision e8bdd8a, with "
                        "[MiVOLO's code](https://github.com/WildChlamydia/MiVOLO/tree/37475e3f8818b5f22448003feec3e64b01bfb188)"),
    "face-expression-emotiefflib": ("converted", "[EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib/tree/8de2d590c5d6) "
                                    "at commit 8de2d590c5d6"),
    "face-heart-rate-selfie": ("converted", "[ME-rPPG](https://github.com/KegangWangCCNU/ME-rPPG/tree/bec0855) at commit "
                               "bec0855 (the face finder: [UltraFace RFB-320](https://github.com/Linzaer/Ultra-Light-Fast-"
                               "Generic-Face-Detector-1MB/tree/dffdddda9794a50607cba8f318507a28c1c27cab); the quality gate "
                               "beside them is GlucoseDAO's own)"),
    "face-age-dinov3": ("finetuned", f"[DINOv3 ConvNeXt-tiny]({HF}/facebook/dinov3-convnext-tiny-pretrain-lvd1689m)"),
    "food-photo-nutrition-finetuned": ("finetuned", f"[DINOv2-small]({HF}/facebook/dinov2-small), end to end"),
    "food-photo-nutrition-dinov2": ("trained", f"(the five output heads) on a frozen [DINOv2-base]({HF}/facebook/dinov2-base)"),
    "food-photo-nutrition-dinov2-small": ("trained", f"(the five output heads) on a frozen [DINOv2-small]({HF}/facebook/dinov2-small)"),
    "finger-heart-rate-camera": ("trained", f"(the quality model; the beat rule is fixed code) in [glucosuite-ml]({GML})"),
    "gait-steps-phone-pocket": ("trained", f"from scratch in [glucosuite-ml]({GML})"),
    "watch-activity-wisdm": ("trained", f"from scratch in [glucosuite-ml]({GML})"),
    "watch-exercise-mmfit": ("trained", f"from scratch in [glucosuite-ml]({GML})"),
    "kron-ppg-age": ("trained", "from scratch (self-supervised encoder, then the age head) in "
                     "[kron-fm](https://github.com/antonkulaga/kron-fm)"),
    "glumind-global-h12": ("trained", "from scratch in [glucose-forecasting](https://github.com/GlucoseDAO/glucose-forecasting) "
                           "(run glumind_global_h12_20260226_032703)"),
    "WHAT_IF_FORECAST-KronLSTM-R.80-10h-planned_bolus-physio_consistency": (
        "trained", "from scratch (KronLSTM R.66, then the what-if training of R.80)"),
    "WHAT_IF_FORECAST-Timestral_28M-R.81-2h-announced_meals-physio_consistency": (
        "finetuned", f"[Timestral-28M]({HF}/mistralai/Timestral-28M)"),
    "DUAL_MODE-CITRAS-FM-W34.2-120h_past-116h_post-jointmask-carbgrams-s42": (
        "finetuned", f"{CITRAS}, through GlucoseDAO's own carbohydrate-trained R.8a"),
    "DUAL_MODE-CITRAS-FM-W38.2-120h_past-116h_post-threemodes-threesource-ilet3-s42": (
        "finetuned", f"{CITRAS}, through GlucoseDAO's own earlier fine-tune W37.2"),
    "DUAL_MODE-CITRAS-FM-W38.7-120h_past-116h_post-threemodes-hybridrefiner-ilet10-s43": (
        "finetuned", f"{CITRAS}, through GlucoseDAO's own earlier fine-tune W37.3b"),
    "CITRAS-full-1e-4-cov-lossmard-ctx864-futureallchannels-fdrop0-upperbound-mv1-s42": ("finetuned", CITRAS),
    "INPAINT-CITRAS-120h_past-116h_post-one_sensor_wear-bidirectional_attention-full_finetune-s42": ("finetuned", CITRAS),
    "FORECAST-SugarOne-W5.3-10.7h-mard_loss-mv1-s42": ("trained", "from scratch (SugarOne, GlucoseDAO's own network)"),
    "DUAL_MODE-SugarOne-R.28-72h_past-4h_post-jointmask-carbgrams-threesource-s42": (
        "trained", "from scratch (SugarOne, GlucoseDAO's own network)"),
    "NF-TFT-lossmard-ctx576-futurecarbs-fdrop0-refit-mv1-s42": (
        "trained", "from scratch (a NeuralForecast Temporal Fusion Transformer)"),
}
PREFIX = "**Origin:** "


def origin_line(kind: str, text: str) -> str:
    if kind == "converted":
        return f"{PREFIX}converted by GlucoseDAO from {text}: no weights changed."
    if kind == "finetuned":
        return f"{PREFIX}fine-tuned by GlucoseDAO from {text}."
    if kind == "trained":
        return f"{PREFIX}trained by GlucoseDAO {text}."
    raise ValueError(f"unknown origin kind {kind!r}; one of {KINDS}")


def with_origin(card_text: str, line: str) -> str | None:
    """The card with LINE as the first paragraph under its first `# ` title, replacing an earlier origin line;
    None when it is already there. A card with no title refuses: the line's place is under the title."""
    lines = card_text.split("\n")
    title = next((i for i, l in enumerate(lines) if l.startswith("# ")), None)
    if title is None:
        raise ValueError("the card has no '# ' title to put the origin line under")
    old = [i for i, l in enumerate(lines) if l.startswith(PREFIX)]
    if old == [title + 2] and lines[title + 1] == "" and lines[title + 2] == line:
        return None
    for i in reversed(old):  # drop earlier copies with the blank line after them
        del lines[i:i + (2 if i + 1 < len(lines) and lines[i + 1] == "" else 1)]
    lines[title + 1:title + 1] = ["", line] + ([] if title + 1 < len(lines) and lines[title + 1] == "" else [""])
    return "\n".join(lines)


def origin_tags(have: list[str] | None, kind: str) -> list[str]:
    """HAVE with exactly one origin tag, `origin-<kind>`, in place of any other."""
    keep = [t for t in (have or []) if not t.startswith("origin-")]
    return keep + [f"origin-{kind}"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true", help="change the Hub; without it, only print")
    args = ap.parse_args()
    from huggingface_hub import HfApi, ModelCard, metadata_update
    api = HfApi()
    repos = sorted(m.id.split("/", 1)[1] for m in api.list_models(author=ORG))
    unknown = [r for r in repos if r not in ORIGIN]
    if unknown:
        raise SystemExit(f"no origin recorded for {', '.join(unknown)}: look it up and add it to ORIGIN, never guess")
    for repo in sorted(set(ORIGIN) - set(repos)):
        print(f"note: {repo} is in ORIGIN but not on the Hub")
    for repo in repos:
        rid = f"{ORG}/{repo}"
        kind, text = ORIGIN[repo]
        card = ModelCard.load(rid)
        tags = card.data.tags or []
        want = origin_tags(tags, kind)
        if sorted(want) != sorted(tags):
            print(f"{'tagging' if args.apply else 'would tag'} {rid}: origin-{kind}")
            if args.apply:
                metadata_update(rid, {"tags": want}, overwrite=True,
                                commit_message="Card: origin tag (trained, fine-tuned or converted by GlucoseDAO)")
        new = with_origin(ModelCard.load(rid).content if args.apply else card.content, origin_line(kind, text))
        if new is not None:
            print(f"{'writing' if args.apply else 'would write'} {rid}: {origin_line(kind, text)}")
            if args.apply:
                api.upload_file(path_or_fileobj=new.encode(), path_in_repo="README.md", repo_id=rid,
                                commit_message="Card: an Origin line under the title (trained, fine-tuned or converted)")


if __name__ == "__main__":
    main()
