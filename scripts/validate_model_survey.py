#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check what docs/model-survey.json says is available: ask the Hugging Face Hub and each link directly.

    uv run scripts/validate_model_survey.py [docs/model-survey.json] [--out FILE] [--only FIELD]

For each row it looks at `url` and `weights_url`. A Hugging Face repository is asked through the Hub's public
API: does it exist, is it private or gated, which licence does the Hub record, which weight files it holds
(ONNX apart from the rest) and their size. Any other link gets one request and its HTTP status. The answer is
written back into the row under `checked`, with the date, so a reader can tell what was verified by a machine
from what an agent read in a paper. Nothing is downloaded but metadata; no token is sent, so a gated or private
repository reads as such. Uses the proxy from the environment (https_proxy).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

WEIGHTS = (".onnx", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".tflite", ".gguf", ".h5", ".pb", ".mlmodel")
HUB = re.compile(r"https?://huggingface\.co/(datasets/|spaces/)?([\w.\-]+/[\w.\-]+)")


def fetch(url: str, method: str = "GET", timeout: int = 40) -> tuple[int, bytes]:
    """HTTP status and body; 0 when the host could not be reached."""
    request = urllib.request.Request(url, method=method, headers={"User-Agent": "glucowatch-model-survey"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(4_000_000) if method == "GET" else b""
    except urllib.error.HTTPError as error:
        return error.code, b""
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, b""


def hub_id(url: str) -> tuple[str, str] | None:
    """('models' | 'datasets' | 'spaces', 'owner/name') for a Hub link, else None."""
    match = HUB.match(url or "")
    if not match:
        return None
    kind = {"datasets/": "datasets", "spaces/": "spaces", None: "models"}[match.group(1)]
    return kind, match.group(2)


def check_hub(kind: str, repo: str, get=fetch) -> dict:
    status, body = get(f"https://huggingface.co/api/{kind}/{repo}?blobs=true")
    if status in (401, 403):
        return {"hub": f"{kind}/{repo}", "state": "not found, gated or private", "http": status}
    if status == 404:
        return {"hub": f"{kind}/{repo}", "state": "not found", "http": status}
    if status != 200:
        return {"hub": f"{kind}/{repo}", "state": "unreachable", "http": status}
    info = json.loads(body)
    files = info.get("siblings") or []
    weights = [f for f in files if f.get("rfilename", "").lower().endswith(WEIGHTS)]
    card = info.get("cardData") or {}
    licence = card.get("license") or next((t.split(":", 1)[1] for t in info.get("tags", []) if t.startswith("license:")), None)
    if isinstance(licence, list):  # a card may name several
        licence = ", ".join(str(item) for item in licence)
    gated = info.get("gated")
    result = {
        "hub": f"{kind}/{repo}",
        "state": "private" if info.get("private") else ("gated" if gated not in (False, None) else "public"),
        "http": 200,
        "licence_on_hub": licence,
        "last_modified": (info.get("lastModified") or "")[:10] or None,
        "files": len(files),
    }
    if kind == "models":
        result["weight_files"] = sorted({Path(f["rfilename"]).suffix.lower() for f in weights})
        result["onnx"] = any(f["rfilename"].lower().endswith(".onnx") for f in weights)
        sizes = [f.get("size") for f in weights if isinstance(f.get("size"), int)]
        result["weights_bytes"] = sum(sizes) if sizes else None
        result["weights"] = "none found" if not weights else ("gated" if result["state"] != "public" else "yes")
    else:
        result["data_files"] = sum(1 for f in files if f.get("rfilename", "").lower().endswith((".parquet", ".csv", ".json", ".jsonl", ".arrow", ".zip", ".tar", ".gz", ".npz")))
    return result


def check_url(url: str, get=fetch) -> dict:
    hub = hub_id(url)
    if hub:
        return check_hub(*hub, get=get)
    status, _ = get(url, method="HEAD")
    if status in (0, 403, 405):  # some hosts refuse HEAD
        status, _ = get(url)
    return {"url": url, "state": "reachable" if 200 <= status < 400 else ("unreachable" if status == 0 else "error"), "http": status}


def check_row(row: dict, get=fetch) -> dict:
    checked = {"date": date.today().isoformat()}
    for key in ("url", "weights_url"):
        if row.get(key):
            checked[key] = check_url(row[key], get=get)
    reported, on_hub = row.get("licence_reported"), (checked.get("weights_url") or checked.get("url") or {}).get("licence_on_hub")
    squash = lambda text: text.lower().replace("-", "").replace(" ", "")
    if reported and on_hub and not any(squash(one) in squash(reported) for one in on_hub.split(", ")):
        checked["licence_differs"] = f"reported {reported!r}, the Hub records {on_hub!r}"
    return checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("survey", nargs="?", default="docs/model-survey.json")
    parser.add_argument("--out", help="Write here instead of back into the survey file")
    parser.add_argument("--only", help="Check only rows of this field")
    args = parser.parse_args()
    path = Path(args.survey)
    data = json.loads(path.read_text())
    rows = data["rows"] if isinstance(data, dict) else data
    for row in rows:
        if args.only and row.get("field") != args.only:
            continue
        row["checked"] = check_row(row)
        main_check = row["checked"].get("weights_url") or row["checked"].get("url") or {}
        print(f"{row.get('field', '?'):12} {row.get('name', '?')[:44]:44} {main_check.get('state', 'no link'):16} "
              f"{main_check.get('weights', ''):10} {'onnx' if main_check.get('onnx') else '':4} {row['checked'].get('licence_differs', '')}", flush=True)
    Path(args.out or path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
