#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build the model survey page from the checked survey file.

    uv run scripts/validate_model_survey.py docs/model-survey.json     # first: ask the Hub
    uv run scripts/model_survey_page.py [docs/model-survey.json] [--out data/output/model-survey/index.html]

Fills scripts/model_survey_page.html, a single self-contained page with a filterable table. A row's
availability comes only from its `checked` entry, never from what an agent reported.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

FIELDS = [("all", "Everything"), ("ppg", "Pulse signal"), ("phone-watch", "Phone and watch signals"), ("sound", "Sound"),
          ("camera", "Camera and video"), ("food", "Food photos"), ("glucose", "Glucose"), ("emotion", "Emotion from voice and face")]


def availability(row: dict) -> tuple[str, str, dict]:
    """(class y/m/n, label, the check it rests on)."""
    checked = row.get("checked", {})
    weights, url = checked.get("weights_url"), checked.get("url")
    hub = next((c for c in (weights, url) if c and "hub" in c), None)
    if hub:
        state = hub["state"]
        if row["kind"] == "dataset":
            label = {"public": "on the Hub, public", "gated": "on the Hub, gated", "private": "private"}.get(state, state)
            return ("y" if state == "public" else "m" if state in ("gated", "private") else "n"), label, hub
        if state == "public":
            if hub.get("weights") == "yes":
                return "y", "weights on the Hub" + (", ONNX" if hub.get("onnx") else ""), hub
            return "n", "Hub page, no weight files", hub
        return ("m", "gated: needs approval", hub) if state == "gated" else ("n", state, hub)
    other = next((c for c in (weights, url) if c and c.get("weights") == "yes"), None) or weights or url
    if not other:
        return "n", "no link", {}
    if other.get("state") == "reachable":
        if row["kind"] == "model" and other.get("weights") == "yes":
            return "y", "weights on GitHub" + (", ONNX" if other.get("onnx") else ""), other
        if row["kind"] == "model" and other.get("weights") == "none found":
            return "m", "GitHub repository, no weight files in it", other
        return "m", "link reachable, weights not checked", other
    return "n", f"link broken (HTTP {other.get('http')})", other


def as_text(value) -> str:
    return value if isinstance(value, str) else (json.dumps(value, ensure_ascii=False) if value else "")


def page_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        cls, label, check = availability(row)
        size = check.get("weights_bytes")
        out.append({"field": row["field"], "kind": row["kind"], "name": row["name"], "url": row.get("url"), "weights_url": row.get("weights_url"),
                    "predicts": row.get("predicts", ""), "input": row.get("input", ""), "evidence": as_text(row.get("evidence")),
                    "licence": row.get("licence_reported", ""), "hub_licence": check.get("licence_on_hub"),
                    "differs": "licence_differs" in row.get("checked", {}), "avail": label, "cls": cls,
                    "mb": round(size / 1e6) if size else None, "size": row.get("size", ""), "verdict": row.get("verdict", ""),
                    "year": row.get("year", ""), "source": row.get("source", ""), "ours": as_text(row.get("measured_by_us")),
                    "suggest": as_text(row.get("may_suggest"))})
    return out


def build(rows: list[dict], template: str, day: str) -> str:
    out = page_rows(rows)
    models = [r for r in out if r["kind"] == "model"]
    counts = {key: sum(1 for r in out if key == "all" or r["field"] == key) for key, _ in FIELDS}
    fill = {"__ROWS__": json.dumps(out, ensure_ascii=False).replace("</", "<\\/"),
            "__FIELDS__": json.dumps([[key, label, counts[key]] for key, label in FIELDS if counts[key]]),
            "__DATE__": day, "__N__": str(len(out)), "__NM__": str(len(models)),
            "__HUBW__": str(sum(1 for r in models if r["cls"] == "y")), "__ONNX__": str(sum(1 for r in models if "ONNX" in r["avail"])),
            "__GATED__": str(sum(1 for r in out if "gated" in r["avail"])), "__USE__": str(sum(1 for r in out if r["verdict"].startswith("use")))}
    for key, value in fill.items():
        template = template.replace(key, value)
    return template


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("survey", nargs="?", default="docs/model-survey.json")
    parser.add_argument("--out", default="data/output/model-survey/index.html")
    args = parser.parse_args()
    data = json.loads(Path(args.survey).read_text())
    rows = data["rows"] if isinstance(data, dict) else data
    unchecked = [r["name"] for r in rows if "checked" not in r]
    if unchecked:
        raise SystemExit(f"{len(unchecked)} rows have no check yet (first: {unchecked[0]}): run scripts/validate_model_survey.py first")
    day = max(r["checked"]["date"] for r in rows)
    html = build(rows, Path(__file__).with_name("model_survey_page.html").read_text(), date.fromisoformat(day).strftime("%-d %B %Y"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(html)
    print(f"{args.out}: {len(rows)} rows, checked {day}")


if __name__ == "__main__":
    main()
