#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""uv run scripts/test_model_survey_page.py"""
import importlib.util
import json
import re
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("model_survey_page", Path(__file__).with_name("model_survey_page.py"))
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)


def row(kind="model", **checked):
    return {"field": "ppg", "kind": kind, "name": "x", "checked": checked}


class Availability(unittest.TestCase):
    def test_only_public_hub_weights_count_as_available(self):
        hub = {"hub": "models/a/b", "state": "public", "weights": "yes", "onnx": True}
        self.assertEqual(page.availability(row(url=hub))[:2], ("y", "weights on the Hub, ONNX"))
        self.assertEqual(page.availability(row(url={**hub, "weights": "none found"}))[:2], ("n", "Hub page, no weight files"))
        self.assertEqual(page.availability(row(url={**hub, "state": "gated", "weights": "gated"}))[0], "m")
        self.assertEqual(page.availability(row(url={**hub, "state": "not found"}))[0], "n")

    def test_a_reachable_link_is_never_called_available(self):
        cls, label, _ = page.availability(row(url={"url": "https://example.org", "state": "reachable", "http": 200}))
        self.assertEqual((cls, label), ("m", "link reachable, weights not checked"))
        self.assertEqual(page.availability(row(url={"url": "https://example.org", "state": "error", "http": 404}))[:2], ("n", "link broken (HTTP 404)"))
        self.assertEqual(page.availability(row())[:2], ("n", "no link"))

    def test_github_weights(self):
        link = {"url": "https://github.com/a/b", "state": "reachable", "http": 200, "github": "a/b", "weights": "yes", "onnx": True}
        self.assertEqual(page.availability(row(url=link))[:2], ("y", "weights on GitHub, ONNX"))
        self.assertEqual(page.availability(row(url={**link, "weights": "none found"}))[:2], ("m", "GitHub repository, no weight files in it"))
        self.assertEqual(page.availability(row(weights_url={**link, "weights": "none found"}, url=link))[0], "y")
        self.assertEqual(page.availability(row("dataset", url=link))[:2], ("m", "link reachable, weights not checked"))

    def test_weights_link_is_read_before_the_paper_link(self):
        paper = {"url": "https://example.org", "state": "reachable", "http": 200}
        hub = {"hub": "models/a/b", "state": "public", "weights": "yes", "onnx": False, "weights_bytes": 24_400_000}
        cls, label, check = page.availability(row(url=paper, weights_url=hub))
        self.assertEqual((cls, label, check), ("y", "weights on the Hub", hub))

    def test_dataset(self):
        self.assertEqual(page.availability(row("dataset", url={"hub": "datasets/a/b", "state": "public"}))[:2], ("y", "on the Hub, public"))
        self.assertEqual(page.availability(row("dataset", url={"hub": "datasets/a/b", "state": "gated"}))[0], "m")


class Page(unittest.TestCase):
    ROWS = [
        {"field": "ppg", "kind": "model", "name": "A </script> name", "verdict": "use now", "licence_reported": "MIT", "may_suggest": "yes",
         "checked": {"date": "2026-12-08", "licence_differs": "x", "url": {"hub": "models/a/b", "state": "public", "weights": "yes", "onnx": True, "weights_bytes": 24_400_000, "licence_on_hub": "apache-2.0"}}},
        {"field": "sound", "kind": "model", "name": "B", "evidence": {"auc": 0.8}, "checked": {"date": "2026-12-08", "url": {"hub": "models/c/d", "state": "gated", "weights": "gated"}}},
        {"field": "sound", "kind": "dataset", "name": "C", "checked": {"date": "2026-12-08", "url": {"url": "https://example.org", "state": "reachable", "http": 200}}},
    ]

    def test_rows(self):
        a, b, c = page.page_rows(self.ROWS)
        self.assertEqual((a["mb"], a["hub_licence"], a["differs"], a["suggest"]), (24, "apache-2.0", True, "yes"))
        self.assertEqual((b["cls"], b["evidence"], b["differs"], b["mb"]), ("m", '{"auc": 0.8}', False, None))
        self.assertEqual(c["avail"], "link reachable, weights not checked")

    def test_the_shipped_template_is_filled_whole(self):
        html = page.build(self.ROWS, Path(__file__).with_name("model_survey_page.html").read_text(), "8 December 2026")
        self.assertEqual(re.findall(r"__[A-Z]+__", html), [])
        self.assertNotIn("A </script> name", html)  # a name cannot close the page's script
        self.assertIn("8 December 2026", html)
        self.assertIn(json.dumps([["all", "Everything", 3], ["ppg", "Pulse signal", 1], ["sound", "Sound", 2]]), html)

    def test_counts(self):
        html = page.build(self.ROWS, "__N__ __NM__ __HUBW__ __ONNX__ __GATED__ __USE__", "d")
        self.assertEqual(html, "3 2 1 1 1 1")


if __name__ == "__main__":
    unittest.main()
