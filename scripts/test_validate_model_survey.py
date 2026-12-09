#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""uv run scripts/test_validate_model_survey.py"""
import importlib.util
import json
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("validate_model_survey", Path(__file__).with_name("validate_model_survey.py"))
survey = importlib.util.module_from_spec(spec)
spec.loader.exec_module(survey)


def hub(answer: dict, status: int = 200):
    return lambda url, method="GET", timeout=40: (status, json.dumps(answer).encode())


class HubIds(unittest.TestCase):
    def test_model_dataset_and_other_links(self):
        self.assertEqual(survey.hub_id("https://huggingface.co/GlucoseDao/kron-ppg-age"), ("models", "GlucoseDao/kron-ppg-age"))
        self.assertEqual(survey.hub_id("https://huggingface.co/datasets/GlucoseDao/ppg-windows/tree/main"), ("datasets", "GlucoseDao/ppg-windows"))
        self.assertIsNone(survey.hub_id("https://arxiv.org/abs/2601.00001"))
        self.assertIsNone(survey.hub_id(""))


class HubChecks(unittest.TestCase):
    def test_public_model_with_onnx(self):
        result = survey.check_hub("models", "a/b", get=hub({"private": False, "gated": False, "cardData": {"license": "apache-2.0"},
            "lastModified": "2026-11-19T20:19:13.000Z", "siblings": [{"rfilename": "README.md", "size": 10},
            {"rfilename": "onnx/stream.onnx", "size": 24_000_000}, {"rfilename": "model.pt", "size": 30_000_000}]}))
        self.assertEqual((result["state"], result["weights"], result["onnx"]), ("public", "yes", True))
        self.assertEqual(result["weights_bytes"], 54_000_000)
        self.assertEqual(result["weight_files"], [".onnx", ".pt"])
        self.assertEqual(result["licence_on_hub"], "apache-2.0")
        self.assertEqual(result["last_modified"], "2026-11-19")

    def test_an_unreadable_answer_is_unknown(self):
        cut = json.dumps({"private": False, "siblings": [{"rfilename": "a.onnx", "size": 1}]})[:30].encode()
        result = survey.check_hub("datasets", "a/b", get=lambda url, method="GET", timeout=40: (200, cut))
        self.assertTrue(result["state"].startswith("unknown"), result)
        self.assertNotIn("weights", result)

    def test_card_without_weights_is_none_found(self):
        result = survey.check_hub("models", "a/b", get=hub({"siblings": [{"rfilename": "README.md"}], "tags": ["license:mit"]}))
        self.assertEqual((result["weights"], result["onnx"], result["licence_on_hub"]), ("none found", False, "mit"))

    def test_gated_model_is_not_reported_as_available(self):
        result = survey.check_hub("models", "a/b", get=hub({"gated": "manual", "siblings": [{"rfilename": "model.safetensors", "size": 5}]}))
        self.assertEqual((result["state"], result["weights"]), ("gated", "gated"))

    def test_refused_and_missing(self):
        self.assertEqual(survey.check_hub("models", "a/b", get=hub({}, 401))["state"], "not found, gated or private")
        self.assertEqual(survey.check_hub("models", "a/b", get=hub({}, 404))["state"], "not found")
        self.assertEqual(survey.check_hub("models", "a/b", get=hub({}, 0))["state"], "unreachable")

    def test_dataset_counts_data_files(self):
        result = survey.check_hub("datasets", "a/b", get=hub({"siblings": [{"rfilename": "train.parquet"}, {"rfilename": "README.md"}]}))
        self.assertEqual((result["state"], result["data_files"]), ("public", 1))
        self.assertNotIn("weights", result)


class Licences(unittest.TestCase):
    def test_a_card_naming_several_licences(self):
        result = survey.check_hub("datasets", "a/b", get=hub({"cardData": {"license": ["cc-by-4.0", "odc-by"]}, "siblings": []}))
        self.assertEqual(result["licence_on_hub"], "cc-by-4.0, odc-by")
        row = {"url": "https://huggingface.co/datasets/a/b", "licence_reported": "CC BY 4.0"}
        self.assertNotIn("licence_differs", survey.check_row(row, get=hub({"cardData": {"license": ["cc-by-4.0", "odc-by"]}, "siblings": []})))


class Rows(unittest.TestCase):
    def test_other_link_falls_back_to_get_when_head_is_refused(self):
        calls = []

        def get(url, method="GET", timeout=40):
            calls.append(method)
            return (405, b"") if method == "HEAD" else (200, b"ok")

        self.assertEqual(survey.check_url("https://example.org/paper", get=get)["state"], "reachable")
        self.assertEqual(calls, ["HEAD", "GET"])

    def test_github_repository_is_searched_for_weights(self):
        def get(url, method="GET", timeout=40):
            if "git/trees/HEAD" in url:
                return 200, json.dumps({"tree": [{"path": "README.md", "type": "blob", "size": 900},
                                                 {"path": "weights/lfs.pth", "type": "blob", "size": 134}]}).encode()
            if "/releases" in url:
                return 200, json.dumps([{"assets": [{"name": "model.onnx", "size": 3_000_000}]}]).encode()
            return 200, b""

        result = survey.check_url("https://github.com/a/b", get=get)
        self.assertEqual((result["state"], result["github"], result["weights"], result["onnx"]), ("reachable", "a/b", "yes", True))
        self.assertEqual((result["weights_in"], result["weight_files"], result["weights_bytes"]), (["release", "tree"], [".onnx", ".pth"], 3_000_000))

    def test_github_folder_link_asks_for_that_folder(self):
        asked = []

        def get(url, method="GET", timeout=40):
            asked.append(url)
            return 200, (b'{"tree": []}' if "git/trees" in url else b"[]")

        result = survey.check_url("https://github.com/onnx/models/tree/main/validated/emotion_ferplus", get=get)
        self.assertIn("https://api.github.com/repos/onnx/models/git/trees/main%3Avalidated%2Femotion_ferplus?recursive=1", asked)
        self.assertEqual(result["weights"], "none found")

    def test_github_half_an_answer_claims_nothing(self):
        def get(url, method="GET", timeout=40):
            return (403, b"") if "/releases" in url else (200, b'{"tree": []}')

        result = survey.check_url("https://github.com/a/b", get=get)
        self.assertEqual(result["state"], "reachable")
        self.assertNotIn("weights", result)

    def test_licence_difference_is_flagged(self):
        row = {"url": "https://huggingface.co/a/b", "licence_reported": "CC BY 4.0"}
        checked = survey.check_row(row, get=hub({"cardData": {"license": "agpl-3.0"}, "siblings": []}))
        self.assertIn("agpl-3.0", checked["licence_differs"])
        same = survey.check_row({"url": "https://huggingface.co/a/b", "licence_reported": "Apache-2.0"},
                                get=hub({"cardData": {"license": "apache-2.0"}, "siblings": []}))
        self.assertNotIn("licence_differs", same)


if __name__ == "__main__":
    unittest.main()
