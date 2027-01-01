# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The kept post of #glucosuite-ml > models: every model we trained that worked, made from scripts/trained_models.toml.

    uv run --script scripts/trained_models_post.py [OUT.md] [--check-hub]

Prints the post, or writes it to OUT.md. The seat that keeps the post then runs the kit's
`watchdog.sh keep builder models '#glucosuite-ml>models' OUT.md`, which edits the same message in place.

`--check-hub` asks the Hub for GlucoseDao's public models first and refuses (exit 1) when one is in none of the
file's lists, so a new model cannot be forgotten, or when the file names one that is not there. Glucose forecasters
are skipped by their Hub task, since they have a repository of their own. A Hub that cannot be read is an error, never
a pass.
"""
from __future__ import annotations

import argparse
import json
import tomllib
import urllib.request
from pathlib import Path

ORG = "GlucoseDao"
HUB = f"https://huggingface.co/api/models?author={ORG}&limit=1000"
RUN_LOG = "https://github.com/GlucoseDAO/glucosuite-ml/blob/main/docs/RUN_LOG.md"
FORECASTERS = "time-series-forecasting"
LIMIT = 10_000  # Zulip's longest message, in characters
FIELDS = ("name", "how", "trained_on", "tested_on", "result", "baseline", "mark", "verdict")
HEADER = ("Model", "Trained on", "Tested on", "Result", "Baseline", "Verdict")


def repos(entry: dict) -> list[str]:
    repo = entry.get("repo", [])
    return [repo] if isinstance(repo, str) else list(repo)


def read(path: Path) -> dict:
    """The file, refused when a model lacks a field, has an unknown mark, or says neither or both of repo and source."""
    data = tomllib.loads(path.read_text())
    for model in data["model"]:
        missing = [f for f in FIELDS if not model.get(f)]
        if missing:
            raise SystemExit(f"{model.get('name', '?')}: no {', '.join(missing)}")
        if model["mark"] not in data["marks"]:
            raise SystemExit(f"{model['name']}: unknown mark {model['mark']!r}")
        if ("repo" in model) == ("source" in model):
            raise SystemExit(f"{model['name']}: needs a repo (published) or a source (run log heading), one of them")
    return data


def table(data: dict, models: list[dict]) -> list[str]:
    rows = [HEADER, ("---",) * len(HEADER)]
    for m in models:
        name = f"[{m['name']}](https://huggingface.co/{ORG}/{m['repo']})" if "repo" in m else m["name"]
        rows.append((f"**{name}**: {m['how']}", m["trained_on"], m["tested_on"], f"**{m['result']}**", m["baseline"],
                     f"{data['marks'][m['mark']]} {m['verdict']}"))
    for row in rows:
        for cell in row:
            if "|" in cell or "\n" in cell:
                raise SystemExit(f"a cell would break the table: {cell!r}")
    return ["| " + " | ".join(row) + " |" for row in rows]


def linked(entry: dict) -> str:
    links = [f"https://huggingface.co/{ORG}/{r}" for r in repos(entry)]
    if len(links) == 1:
        return f"[{entry['name']}]({links[0]})"
    return f"{entry['name']} (" + ", ".join(f"[{u.rsplit('/', 1)[1]}]({u})" for u in links) + ")"


def post(data: dict) -> str:
    published = [m for m in data["model"] if "repo" in m]
    unpublished = [m for m in data["model"] if "repo" not in m]
    lines = [
        f"**Models we trained that worked: {len(published)} on Hugging Face, {len(unpublished)} not published yet.** "
        f"Updated {data['updated']}. Genomic, RNA and glucose forecasting models are in their own repositories.",
        "",
        " ".join(f"{data['marks'][k]} {v}." for k, v in data["mark_meaning"].items()),
        "",
        "**On Hugging Face**", "", *table(data, published), "",
        "**Trained, not published**", "", *table(data, unpublished), "",
        "**Left out because they did not work well enough**", "",
        *(f"- {linked(e)}: {e['why']}." for e in data["left_out"]), "",
        "**Packaged by us, trained by others:** " + ", ".join(linked(e) for e in data["packaged"]) + ".",
        "",
        f"Full results are in the [run log]({RUN_LOG}) and on each model's page. F1, kappa, AUROC and average "
        "precision are scores where 1 is perfect; \"off\" is the average miss, so lower is better.",
    ]
    text = "\n".join(lines) + "\n"
    if len(text) > LIMIT:
        raise SystemExit(f"the post is {len(text)} characters, over Zulip's {LIMIT}")
    return text


def against_hub(data: dict, hub: list[dict]) -> list[str]:
    """What differs between the file and the Hub's list, one line each; empty when nothing does."""
    listed = {r for part in ("model", "packaged", "left_out") for e in data[part] for r in repos(e)}
    everything = {m["id"].split("/", 1)[1] for m in hub}
    ours = {m["id"].split("/", 1)[1] for m in hub if m.get("pipeline_tag") != FORECASTERS}
    return ([f"{r}: on the Hub, in none of the file's lists" for r in sorted(ours - listed)]
            + [f"{r}: in the file, not on the Hub" for r in sorted(listed - everything)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("trained_models.toml"))
    parser.add_argument("--check-hub", action="store_true")
    args = parser.parse_args()
    data = read(args.models)
    if args.check_hub:
        with urllib.request.urlopen(HUB, timeout=60) as answer:
            differs = against_hub(data, json.load(answer))
        if differs:
            raise SystemExit("\n".join(differs))
    text = post(data)
    if args.out is None:
        print(text, end="")
    else:
        args.out.write_text(text)
        print(f"{args.out}: {len(data['model'])} models, {len(text)} characters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
