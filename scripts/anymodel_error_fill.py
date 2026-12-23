# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Write the measured error into a packaged model's `anymodel.json`, read from the scores files beside it.

    uv run --script scripts/anymodel_error_fill.py --dir PACKAGE_DIR [--source NAME=PATH] [--label ROW] [--write]

A model published before `anymodel.json` carried an error keeps its scores files in its own folder (and on the Hub),
so its answers can be given their error without running anything again. What feeds what is in
`anymodel_error_fill.toml` beside this script, never here: for each kind of scores file, which key belongs to which
output value and how to say what it was measured on. A scores file that lives with its scoring run rather than with
the model is passed as `--source NAME=PATH`; the CGMacros one also needs `--label`, the model's row in it.

Without `--write` nothing is written: it prints what each answer would carry and where the number came from. With
`--write` the manifest is rewritten, keeping everything else in it, and refusing a value that already has an error
unless `--replace` says to take the new one.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import anymodel_error as ae  # noqa: E402
from food_finetuned_package import cgm_lines  # noqa: E402

LAYOUT = Path(__file__).with_suffix(".toml")


def at(block: dict | list, path: str):
    """The number a dotted path names; a list is addressed by index (`mae.1`). Refuses a path that is not there."""
    cur = block
    for step in path.split("."):
        if isinstance(cur, list):
            if not step.lstrip("-").isdigit() or int(step) >= len(cur):
                raise KeyError(f"{path}: no item {step} in a list of {len(cur)}")
            cur = cur[int(step)]
        elif isinstance(cur, dict):
            if step not in cur:
                raise KeyError(f"{path}: no {step!r} (there is {sorted(cur)})")
            cur = cur[step]
        else:
            raise KeyError(f"{path}: {step!r} asked of {type(cur).__name__}")
    if not isinstance(cur, (int, float)) or isinstance(cur, bool):
        raise KeyError(f"{path} is {cur!r}, not a number")
    return float(cur)


def text_at(block: dict, path: str):
    """The same path, where the file holds words rather than a number (a scores file naming its own test set)."""
    cur = block
    for step in path.split("."):
        if not isinstance(cur, dict) or step not in cur:
            raise KeyError(f"{path}: no {step!r}")
        cur = cur[step]
    return cur


def words(template: str, block: dict) -> str:
    """The `on` line with each {dotted.path} filled from the scores file; a count reads with its thousands."""
    out, rest = "", template
    while "{" in rest:
        head, _, rest = rest.partition("{")
        path, _, rest = rest.partition("}")
        value = text_at(block, path)
        out += head + (value if isinstance(value, str) else
                       f"{int(value):,}" if float(value).is_integer() else f"{value:g}")
    return out + rest


def guess_from_csv(folder: Path, spec: str) -> float:
    """What guessing a column's own mean would miss by, from a table the packaging run left beside the model."""
    name, _, column = spec.partition(":")
    path = folder / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is not there, so the guess cannot be computed")
    with path.open(newline="") as fh:
        values = [float(r[column]) for r in csv.DictReader(fh) if r.get(column) not in (None, "")]
    if not values:
        raise ValueError(f"{path} has no {column!r} to guess from")
    mean = sum(values) / len(values)
    return sum(abs(v - mean) for v in values) / len(values)


def read_source(src: dict, folder: Path, extra: dict[str, Path], label: str | None) -> dict[str, dict]:
    """The errors one scores file gives, by output value name. An absent file gives nothing, said by the caller."""
    kind = src.get("format", "json")
    path = extra.get(src["name"]) or (folder / src["file"] if src.get("file") else None)
    if path is None:
        raise SystemExit(f"source {src['name']!r} has no file here: give it with --source {src['name']}=PATH")
    if not path.exists():
        return {}
    if kind == "json":
        whole = json.loads(path.read_text())
        if src.get("has"):  # two kinds of run write a file called scores.json; this says which one this is
            try:
                text_at(whole, src["has"])
            except KeyError:
                return {}
    elif kind == "cgmacros-scores-txt":
        if not label:
            raise SystemExit(f"source {src['name']!r} needs --label, the model's row in {path}")
        section = cgm_lines(path.read_text(), label)[src["section"]]
        # that run scored carbohydrates alone, so the row it read becomes the one block the values point into
        whole = {"n": section["n"], "carbs": {**section["model"], "guess": section["guess"]["mae"]}}
        src = {**src, "value": [{**v, "at": "carbs", "mae": "mae", "low": "lo", "high": "hi", "guess": "guess"}
                                for v in src["value"]]}
    else:
        raise SystemExit(f"source {src['name']!r} asks for a format this tool does not read: {kind}")
    on = words(src["on"], whole)
    out = {}
    for v in src.get("value", []):
        block = at_block(whole, v.get("at"))
        guess = at(block, v["guess"]) if v.get("guess") else (
            guess_from_csv(folder, v["guess_mean_of"]) if v.get("guess_mean_of") else None)
        low = at(block, v["low"]) if v.get("low") else None
        high = at(block, v["high"]) if v.get("high") else None
        out[v["name"]] = ae.measured(at(block, v["mae"]), on, low, high, guess=guess)
    return out


def at_block(whole: dict, path: str | None):
    if not path:
        return whole
    cur = whole
    for step in path.split("."):
        if step not in cur:
            raise KeyError(f"{path}: no {step!r} (there is {sorted(cur)})")
        cur = cur[step]
    return cur


def errors_for(folder: Path, layout: dict, extra: dict[str, Path], label: str | None) -> tuple[dict, dict]:
    """Every error this folder's files give, and which source each came from; a later source replaces an earlier."""
    found, where = {}, {}
    for src in layout["source"]:
        got = read_source(src, folder, extra, label) if (src.get("file") or src["name"] in extra) else {}
        for name, err in got.items():
            found[name], where[name] = err, src["name"]
    return found, where


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True, help="the packaged model folder, holding anymodel.json")
    ap.add_argument("--source", action="append", default=[], metavar="NAME=PATH",
                    help="a scores file that lives with its scoring run, not with the model")
    ap.add_argument("--label", help="the model's row in a CGMacros scores.txt")
    ap.add_argument("--layout", type=Path, default=LAYOUT)
    ap.add_argument("--write", action="store_true", help="rewrite anymodel.json (without this, nothing is written)")
    ap.add_argument("--replace", action="store_true", help="take the new error where one is already there")
    a = ap.parse_args()
    extra = {}
    for item in a.source:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--source wants NAME=PATH, not {item!r}")
        extra[name] = Path(path)
    layout = tomllib.loads(a.layout.read_text())
    manifest_path = a.dir / "anymodel.json"
    manifest = json.loads(manifest_path.read_text())
    values = (manifest.get("output") or {}).get("values")
    if not values:
        raise SystemExit(f"{manifest_path} has no output values to put an error on")
    found, where = errors_for(a.dir, layout, extra, a.label)
    found = {k: v for k, v in found.items() if k in {v["name"] for v in values}}
    if a.replace:
        for v in values:
            if v["name"] in found:
                v.pop("error", None)
    manifest["output"]["values"] = ae.attach(values, found)
    for v in manifest["output"]["values"]:
        e = v.get("error")
        print(f"{v['name']}: " + (f"{e['mae']} {v.get('unit', '')} from {where[v['name']]} — {e['on']}"
                                  if v["name"] in found else
                                  ("kept the error it already had" if e else "no measurement here")))
    if a.write:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"written: {manifest_path}")
    else:
        print("nothing written (give --write)")


if __name__ == "__main__":
    main()
