#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""uv run scripts/test_trained_models_post.py"""
import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("trained_models_post", HERE / "trained_models_post.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

REAL = tool.read(HERE / "trained_models.toml")


class TheRealFile(unittest.TestCase):
    def test_every_model_is_one_table_row_with_every_cell(self):
        text = tool.post(REAL)
        rows = [l for l in text.splitlines() if l.startswith("| **")]
        self.assertEqual(len(rows), len(REAL["model"]))
        for row in rows:
            self.assertEqual(row.count("|"), len(tool.HEADER) + 1, row)

    def test_an_empty_line_stands_before_each_table(self):
        """Zulip draws a table as plain text when a line of text sits right above it."""
        lines = tool.post(REAL).splitlines()
        heads = [i for i, l in enumerate(lines) if l.startswith("| Model")]
        self.assertEqual(len(heads), 2)
        for i in heads:
            self.assertEqual(lines[i - 1], "")

    def test_an_unpublished_model_names_a_real_run_log_heading(self):
        headings = [l.lstrip("# ") for l in (HERE.parent / "docs/RUN_LOG.md").read_text().splitlines()
                    if l.startswith("#")]
        for m in REAL["model"]:
            if "source" in m:
                self.assertTrue(any(h.startswith(m["source"]) for h in headings), m["source"])


class Refusals(unittest.TestCase):
    def changed(self, old: str, new: str) -> Path:
        text = (HERE / "trained_models.toml").read_text()
        self.assertIn(old, text)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "models.toml"
        path.write_text(text.replace(old, new, 1))
        return path

    def test_a_model_without_a_baseline_is_refused(self):
        first = REAL["model"][0]["baseline"]
        with self.assertRaisesRegex(SystemExit, "no baseline"):
            tool.read(self.changed(f'baseline = "{first}"\n', ""))

    def test_a_model_with_neither_repo_nor_source_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "needs a repo"):
            tool.read(self.changed(f'repo = "{REAL["model"][0]["repo"]}"\n', ""))

    def test_a_bar_inside_a_cell_is_refused(self):
        first = REAL["model"][0]["result"]
        with self.assertRaisesRegex(SystemExit, "break the table"):
            tool.post(tool.read(self.changed(first, first + " | more")))


class AgainstTheHub(unittest.TestCase):
    def hub(self):
        names = [r for part in ("model", "packaged", "left_out") for e in REAL[part] for r in tool.repos(e)]
        return [{"id": f"{tool.ORG}/{n}", "pipeline_tag": "other"} for n in names]

    def test_the_same_models_differ_in_nothing(self):
        self.assertEqual(tool.against_hub(REAL, self.hub()), [])

    def test_a_new_model_is_named_and_a_forecaster_is_not(self):
        hub = self.hub() + [{"id": "GlucoseDao/new-one", "pipeline_tag": "other"},
                            {"id": "GlucoseDao/glucose-one", "pipeline_tag": tool.FORECASTERS}]
        self.assertEqual(tool.against_hub(REAL, hub), ["new-one: on the Hub, in none of the file's lists"])

    def test_a_model_gone_from_the_hub_is_named(self):
        gone = self.hub()[0]["id"].split("/")[1]
        self.assertEqual(tool.against_hub(REAL, self.hub()[1:]), [f"{gone}: in the file, not on the Hub"])


if __name__ == "__main__":
    unittest.main()
