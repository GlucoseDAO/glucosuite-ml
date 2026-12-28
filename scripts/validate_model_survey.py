#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check what docs/model-survey.json says is available: ask the Hugging Face Hub and each link directly.

    uv run scripts/validate_model_survey.py [docs/model-survey.json] [--out FILE] [--only FIELD]
                                            [--changes REPORT.md] [--name TEXT] [--licence-rule]

For each row it looks at `url` and `weights_url`. A Hugging Face repository is asked through the Hub's public
API: does it exist, is it private or gated, which licence does the Hub record, which weight files it holds
(ONNX apart from the rest) and their size. A GitHub repository is asked through GitHub's public API for weight
files in its tree and in its last releases. Any other link gets one request and its HTTP status. The answer is
written back into the row under `checked`, with the date, so a reader can tell what was verified by a machine
from what an agent read in a paper. Nothing is downloaded but metadata; no token is sent, so a gated or private
repository reads as such. Uses the proxy from the environment (https_proxy).

Keeping the survey means noticing what moved, so each row's previous `checked` is compared with the new one
before it is overwritten, and the differences are said in plain words: a model gone gated, a licence the Hub
now records differently, weights added or taken away. A link the run could not reach says only that; an
unreachable host is not read as a model that lost its weights.

Every run also checks one rule of the owner's, and `--licence-rule` checks only that one, without touching the
network: no row may be withheld because its source names no licence. A source that names none is used as open
source (D4), so the reason for withholding has to be something else, such as weights nobody released. A licence
nobody has read yet is a different case, left alone: unread is not absent.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

# What a saved model looks like on a page. The pickled kinds (.joblib, .pkl, .sav) are how a scikit-learn
# pipeline ships, and a page holding one does hold a model, whatever we then decide about running it.
WEIGHTS = (".onnx", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".tflite", ".gguf", ".h5", ".pb", ".mlmodel",
           ".joblib", ".pkl", ".pickle", ".sav")
HUB = re.compile(r"https?://huggingface\.co/(datasets/|spaces/)?([\w.\-]+/[\w.\-]+)")
GITHUB = re.compile(r"https?://github\.com/([\w.\-]+/[\w.\-]+?)(?:\.git)?(?:/tree/([^/]+)/(.+?))?/?$")
ZENODO = re.compile(r"https?://(?:www\.)?zenodo\.org/(?:records?|doi/10\.5281/zenodo\.)/?(\d+)")


def headers_for(url: str) -> dict:
    """The request headers, with a GitHub token from the environment when one is there.

    GitHub answers sixty callers an hour without a token and five thousand with one, and this survey asks it
    about ninety repositories, so one pass cannot finish unauthenticated. The token is read from GITHUB_TOKEN or
    GH_TOKEN and never written anywhere: not to the survey file, not to the report, not to the screen. Run it as
    `GITHUB_TOKEN=$(gh auth token) uv run scripts/validate_model_survey.py` to use the machine's own login.
    """
    headers = {"User-Agent": "glucowatch-model-survey"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch(url: str, method: str = "GET", timeout: int = 40) -> tuple[int, bytes]:
    """HTTP status and body; 0 when the host could not be reached.

    A page is read to 4 MB; a Hub API answer to 256 MB, since a dataset with many files lists them all (the Food
    Portion Benchmark's passed 4 MB, and the cut answer was not JSON)."""
    limit = 256_000_000 if url.startswith("https://huggingface.co/api/") else 4_000_000
    request = urllib.request.Request(url, method=method, headers=headers_for(url))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(limit) if method == "GET" else b""
    except urllib.error.HTTPError as error:
        return error.code, b""
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, b""


ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".7z")
ARCHIVE_SAYS = ("weight", "model", "ckpt", "checkpoint", "pretrain")


def is_weights(name: str) -> bool:
    """True when a file on a page is a saved model, archives included.

    A paper often ships its checkpoints as one zip, and reading only the suffix calls such a page empty: Pulse-PPG
    keeps a 315 MB `pulseppg_model_weights.zip` on Zenodo, which this survey read as "none found" until 28 December.
    An archive counts only when its own name says what is inside, so a zip of figures is not read as a model.
    """
    low = name.lower()
    if low.endswith(WEIGHTS):
        return True
    return low.endswith(ARCHIVES) and any(word in low for word in ARCHIVE_SAYS)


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
    weights = [f for f in files if is_weights(f.get("rfilename", ""))]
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
    weights = [f for f in found if is_weights(f[0])]
    sizes = [size for _, size, _ in weights if isinstance(size, int) and size > 10_000]
    return {"github": repo, "weights": "yes" if weights else "none found", "weights_in": sorted({w for _, _, w in weights}),
            "weight_files": sorted({Path(name).suffix.lower() for name, _, _ in weights}),
            "onnx": any(name.lower().endswith(".onnx") for name, _, _ in weights), "weights_bytes": sum(sizes) if sizes else None}


def check_zenodo(url: str, get=fetch) -> dict:
    """Files in a Zenodo record, through its public API.

    A Zenodo page is where a paper's weights often sit, and pinging the page says nothing about them, so a
    record is asked what it holds. {} when Zenodo did not answer, so a record is never reported as empty on a
    failed call. The licence is as Zenodo records it, and a record that names none says so.
    """
    match = ZENODO.match(url or "")
    if not match:
        return {}
    record = match.group(1)
    status, body = get(f"https://zenodo.org/api/records/{record}")
    try:
        answer = json.loads(body) if status == 200 else None
    except ValueError:
        answer = None
    if answer is None:
        return {}
    files = [(f.get("key", ""), f.get("size")) for f in answer.get("files", [])]
    weights = [f for f in files if is_weights(f[0])]
    sizes = [size for _, size in weights if isinstance(size, int)]
    licence = ((answer.get("metadata") or {}).get("license") or {})
    return {"zenodo": record, "files": len(files),
            "weights": "yes" if weights else "none found", "weights_in": ["zenodo"] if weights else [],
            "weight_files": sorted({Path(name).suffix.lower() for name, _ in weights}),
            "onnx": any(name.lower().endswith(".onnx") for name, _ in files),
            "weights_bytes": sum(sizes) if sizes else None,
            "licence_on_zenodo": (licence.get("id") if isinstance(licence, dict) else str(licence)) or "none named"}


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
        result.update(check_zenodo(url, get=get))
    return result


CARRIED = ("weights", "weight_files", "weights_in", "weights_bytes", "onnx", "github", "zenodo", "files",
           "licence_on_hub", "licence_on_zenodo", "last_modified")


def keep_what_was_known(before: dict | None, after: dict) -> tuple[dict, int]:
    """Carry a link's last known facts into a check whose forge would not answer, and say they were carried.

    GitHub answers sixty callers an hour without a token, and a run that meets the limit learns nothing about
    those repositories. Writing that back would erase real knowledge and read, next month, as weights that
    vanished. So the earlier facts are kept, with `carried_from` naming the day they were read.
    """
    carried = 0
    for key in ("url", "weights_url"):
        was, now = (before or {}).get(key), after.get(key)
        if not isinstance(was, dict) or not isinstance(now, dict):
            continue
        if "weights" in now or "weights" not in was:
            continue
        for fact in CARRIED:
            if fact in was:
                now[fact] = was[fact]
        now["carried_from"] = (before or {}).get("date", "an earlier check")
        carried += 1
    return after, carried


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


WATCHED = ("state", "http", "licence_on_hub", "licence_on_zenodo", "weights", "onnx", "weight_files", "last_modified")

SAID = {
    "state": "the repository is {now}, and was {before}",
    "http": "the link answers {now}, and answered {before}",
    "licence_on_hub": "the Hub records the licence as {now}, and recorded {before}",
    "licence_on_zenodo": "Zenodo records the licence as {now}, and recorded {before}",
    "weights": "its weights read {now}, and read {before}",
    "onnx": "an ONNX file is {now}, and was {before}",
    "weight_files": "the weight files are {now}, and were {before}",
    "last_modified": "the repository was last changed on {now}, and on {before}",
}


def words(key: str, value) -> str:
    """One value of a check, in plain words; a missing one is said as missing, never as no."""
    if value is None:
        return "not said"
    if key == "onnx":
        return "there" if value else "not there"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "none"
    return str(value)


def link_changes(before: dict, after: dict) -> list[str]:
    """What moved for one link between two checks, in the order of WATCHED.

    A link the new run could not reach says only that: an unreachable host tells us nothing about the
    licence or the weights, and reading it as a change would invent one.
    """
    if after.get("http") == 0 or after.get("state") in ("unreachable", "unknown: the Hub's answer could not be read"):
        return [f"could not be reached this time; at the last check it was {words('state', before.get('state'))}"]
    lines = []
    for key in WATCHED:
        if key not in before and key not in after:
            continue
        if before.get(key) == after.get(key):
            continue
        if key in before and key not in after:  # GitHub's hourly limit, a cut answer: unknown, not a change
            lines.append(f"{key} could not be told this time; at the last check it read {words(key, before[key])}")
        else:
            lines.append(SAID[key].format(now=words(key, after.get(key)), before=words(key, before.get(key))))
    return lines


def row_changes(before: dict | None, after: dict) -> list[str]:
    """One row's previous `checked` against the new one. Empty when nothing watched moved."""
    if not before:
        return ["checked here for the first time"]
    lines = []
    for key in ("url", "weights_url"):
        old, new = before.get(key), after.get(key)
        if not old and not new:
            continue
        if not old:
            lines.append(f"{key}: this link is new in the survey")
            continue
        if not new:
            lines.append(f"{key}: this link is gone from the survey")
            continue
        lines += [f"{key}: {line}" for line in link_changes(old, new)]
    old_gap, new_gap = before.get("licence_differs"), after.get("licence_differs")
    if old_gap != new_gap:
        if not new_gap:
            lines.append("the licence the survey reports and the Hub's agree again")
        elif not old_gap:
            lines.append(f"the licence the survey reports and the Hub's now differ: {new_gap}")
        else:
            lines.append(f"the licence gap now reads {new_gap}, and read {old_gap}")
    return lines


# Anton's standing decision (D4; his words on 2026-12-11 and again on 2026-12-27, "if something states no licence
# treat it as opensource"): a source that names no licence is used as open source, so no row may be held back for
# the licence it does not have. A licence nobody has read yet is unread, not absent, and is left alone.
WITHHOLDING = ("do not suggest", "do not list", "ask first")
NO_LICENCE_SAID = ("no licence", "no license", "none stated", "none found", "carry no licence", "carries no licence")
LICENCE_IS_FINE = "open source"


def held_back_for_missing_licence(row: dict) -> bool:
    """True when a row's may_suggest withholds the model and gives the absent licence as the reason."""
    said = str(row.get("may_suggest") or "").lower()
    if LICENCE_IS_FINE in said:
        return False
    return any(w in said for w in WITHHOLDING) and any(n in said for n in NO_LICENCE_SAID)


def licence_rule_breaches(rows: list[dict]) -> list[str]:
    """One line per row held back for a licence it does not state, in the survey's own order."""
    return [f"{row.get('name', '?')}: {row.get('may_suggest')}" for row in rows if held_back_for_missing_licence(row)]


def report_text(moved: list[tuple[str, str, str, list[str]]], rows: int) -> str:
    """The change report as markdown, in the order the rows were checked."""
    head = f"# The model survey's links, checked {date.today().isoformat()}\n\n"
    head += f"{len(moved)} of {rows} rows checked this run moved since their last check.\n"
    for field, name, when, lines in moved:
        head += f"\n## {name} ({field}, last checked {when})\n\n" + "".join(f"- {line}\n" for line in lines)
    return head


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("survey", nargs="?", default="docs/model-survey.json")
    parser.add_argument("--out", help="Write here instead of back into the survey file")
    parser.add_argument("--only", help="Check only rows of this field")
    parser.add_argument("--name", action="append", default=[],
                        help="Check only rows whose name holds this text, case ignored; may be given more than once")
    parser.add_argument("--changes", help="Write the markdown report of what moved here as well as printing it")
    parser.add_argument("--licence-rule", action="store_true",
                        help="Only check that no row is held back for a licence it does not state; no network")
    args = parser.parse_args()
    path = Path(args.survey)
    data = json.loads(path.read_text())
    rows = data["rows"] if isinstance(data, dict) else data
    breaches = licence_rule_breaches(rows)
    for line in breaches:
        print(f"held back for a licence it does not state, which D4 forbids: {line}", flush=True)
    if args.licence_rule:
        if not breaches:
            print(f"all {len(rows)} rows: none is held back for a licence it does not state", flush=True)
        return 1 if breaches else 0
    moved, checked_now, carried = [], 0, 0
    for row in rows:
        if args.only and row.get("field") != args.only:
            continue
        if args.name and not any(want.lower() in str(row.get("name", "")).lower() for want in args.name):
            continue
        before = row.get("checked")
        row["checked"], carried_here = keep_what_was_known(before, check_row(row))
        carried += carried_here
        checked_now += 1
        lines = row_changes(before, row["checked"])
        if lines:
            moved.append((row.get("field", "?"), row.get("name", "?"), (before or {}).get("date", "never"), lines))
        main_check = row["checked"].get("weights_url") or row["checked"].get("url") or {}
        print(f"{row.get('field', '?'):12} {row.get('name', '?')[:44]:44} {main_check.get('state', 'no link'):16} "
              f"{main_check.get('weights', ''):10} {'onnx' if main_check.get('onnx') else '':4} {row['checked'].get('licence_differs', '')}", flush=True)
    Path(args.out or path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if carried:
        print(f"{carried} link(s) could not be asked this run, most likely the forge's limit for callers without a "
              f"token; what the last check knew about them was kept and marked carried_from", flush=True)
    text = report_text(moved, checked_now)
    print("\n" + text, flush=True)
    if args.changes:
        Path(args.changes).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
