#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check what docs/model-survey.json says is available: ask the Hugging Face Hub and each link directly.

    uv run scripts/validate_model_survey.py [docs/model-survey.json] [--out FILE] [--only FIELD]

For each row it looks at `url` and `weights_url`. A Hugging Face repository is asked through the Hub's public
API: does it exist, is it private or gated, which licence does the Hub record, which weight files it holds
(ONNX apart from the rest) and their size. A GitHub repository is asked through GitHub's public API for weight
files in its tree and in its last releases. Any other link gets one request and its HTTP status. The answer is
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
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

WEIGHTS = (".onnx", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".tflite", ".gguf", ".h5", ".pb", ".mlmodel")
HUB = re.compile(r"https?://huggingface\.co/(datasets/|spaces/)?([\w.\-]+/[\w.\-]+)")
GITHUB = re.compile(r"https?://github\.com/([\w.\-]+/[\w.\-]+?)(?:\.git)?(?:/tree/([^/]+)/(.+?))?/?$")


def fetch(url: str, method: str = "GET", timeout: int = 40) -> tuple[int, bytes]:
    """HTTP status and body; 0 when the host could not be reached.

    A page is read to 4 MB; a Hub API answer to 256 MB, since a dataset with many files lists them all (the Food
    Portion Benchmark's passed 4 MB, and the cut answer was not JSON)."""
    limit = 256_000_000 if url.startswith("https://huggingface.co/api/") else 4_000_000
    request = urllib.request.Request(url, method=method, headers={"User-Agent": "glucowatch-model-survey"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(limit) if method == "GET" else b""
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
    try:
        info = json.loads(body)
    except json.JSONDecodeError:  # a cut or garbled answer: unknown, never "no weights"
        return {"hub": f"{kind}/{repo}", "state": "unknown: the Hub's answer could not be read", "http": status}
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


def check_github(url: str, get=fetch) -> dict:
    """Weight files in a GitHub repository's tree (under the linked folder, if one) and in its last ten releases.

    {} when GitHub did not answer both questions (its limit for callers without a token is 60 an hour), so a
    repository is never reported as holding no weights on half an answer. A file kept in Git LFS reads as a
    few hundred bytes in the tree, so sizes under 10 kB are not counted.
    """
    match = GITHUB.match(url or "")
    if not match:
        return {}
    repo, branch, folder = match.groups()
    tree_ish = urllib.parse.quote(f"{branch}:{folder}", safe="") if folder else "HEAD"
    found = []  # (name, size, where)
    for where, api in (("tree", f"git/trees/{tree_ish}?recursive=1"), ("release", "releases?per_page=10")):
        status, body = get(f"https://api.github.com/repos/{repo}/{api}")
        try:
            answer = json.loads(body) if status == 200 else None
        except ValueError:
            answer = None
        if answer is None:
            return {}
        if where == "tree":
            if answer.get("truncated"):
                return {}
            found += [(e["path"], e.get("size"), where) for e in answer.get("tree", []) if e.get("type") == "blob"]
        else:
            found += [(a["name"], a.get("size"), where) for release in answer for a in release.get("assets", [])]
    weights = [f for f in found if f[0].lower().endswith(WEIGHTS)]
    sizes = [size for _, size, _ in weights if isinstance(size, int) and size > 10_000]
    return {"github": repo, "weights": "yes" if weights else "none found", "weights_in": sorted({w for _, _, w in weights}),
            "weight_files": sorted({Path(name).suffix.lower() for name, _, _ in weights}),
            "onnx": any(name.lower().endswith(".onnx") for name, _, _ in weights), "weights_bytes": sum(sizes) if sizes else None}


def check_url(url: str, get=fetch) -> dict:
    hub = hub_id(url)
    if hub:
        return check_hub(*hub, get=get)
    status, _ = get(url, method="HEAD")
    if status in (0, 403, 405):  # some hosts refuse HEAD
        status, _ = get(url)
    result = {"url": url, "state": "reachable" if 200 <= status < 400 else ("unreachable" if status == 0 else "error"), "http": status}
    if result["state"] == "reachable":
        result.update(check_github(url, get=get))
    return result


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
