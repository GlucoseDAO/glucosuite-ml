#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""uv run scripts/test_page_shot.py

The browser itself is not tested here: a fake browser would prove nothing about a real one, and the tool's
own check is a run against one of our pages (run log, "Pictures of our pages"). What is tested is the part
that decides what the browser is pointed at.
"""
import importlib.util
import tempfile
import unittest
import urllib.request
from pathlib import Path

spec = importlib.util.spec_from_file_location("page_shot", Path(__file__).with_name("page_shot.py"))
shot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shot)


class WhereTheBrowserIsPointed(unittest.TestCase):
    def test_a_local_file_is_served_over_http_and_reads_back(self):
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "page.html"
            page.write_text("<!doctype html><title>hello</title><p>a page</p>")
            url, server = shot.address(str(page))
            try:
                self.assertTrue(url.startswith("http://127.0.0.1:"))
                self.assertTrue(url.endswith("/page.html"))
                with urllib.request.urlopen(url, timeout=10) as answer:
                    self.assertIn("a page", answer.read().decode())
            finally:
                server.shutdown()

    def test_a_file_is_not_opened_as_file_url(self):
        """A page that fetches anything of its own behaves differently under file://."""
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "page.html"
            page.write_text("<!doctype html>")
            url, server = shot.address(str(page))
            try:
                self.assertNotIn("file://", url)
            finally:
                server.shutdown()

    def test_an_http_address_starts_no_server(self):
        url, server = shot.address("https://huggingface.co/GlucoseDao")
        self.assertEqual((url, server), ("https://huggingface.co/GlucoseDao", None))

    def test_a_page_that_is_not_there_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit) as refused:
                shot.address(str(Path(folder) / "missing.html"))
            self.assertIn("no such page", str(refused.exception))

    def test_a_folder_is_refused_rather_than_served(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit):
                shot.address(folder)


if __name__ == "__main__":
    unittest.main()
