#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""uv run scripts/test_validate_model_survey.py"""
import importlib.util
import json
import unittest
import unittest.mock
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

    def test_a_pickled_pipeline_is_a_model_the_page_holds(self):
        result = survey.check_hub("models", "a/b", get=hub({"siblings": [{"rfilename": "stress_pipeline.joblib", "size": 900_000},
                                                                         {"rfilename": "README.md", "size": 10}]}))
        self.assertEqual((result["weights"], result["weight_files"]), ("yes", [".joblib"]))

    def test_dataset_counts_data_files(self):
        result = survey.check_hub("datasets", "a/b", get=hub({"siblings": [{"rfilename": "train.parquet"}, {"rfilename": "README.md"}]}))
        self.assertEqual((result["state"], result["data_files"]), ("public", 1))
        self.assertNotIn("weights", result)


class TheGithubToken(unittest.TestCase):
    """Sixty calls an hour without a token is not enough for ninety repositories; the token never leaks."""

    def test_a_token_in_the_environment_is_sent_to_github_only(self):
        with unittest.mock.patch.dict(survey.os.environ, {"GITHUB_TOKEN": "secret-value"}, clear=False):
            github = survey.headers_for("https://api.github.com/repos/a/b")
            hub = survey.headers_for("https://huggingface.co/api/models/a/b")
            page = survey.headers_for("https://zenodo.org/api/records/1")
        self.assertEqual(github["Authorization"], "Bearer secret-value")
        self.assertNotIn("Authorization", hub)
        self.assertNotIn("Authorization", page)

    def test_gh_token_is_read_too_and_no_token_sends_none(self):
        with unittest.mock.patch.dict(survey.os.environ, {"GH_TOKEN": "other-value"}, clear=True):
            self.assertEqual(survey.headers_for("https://api.github.com/repos/a/b")["Authorization"], "Bearer other-value")
        with unittest.mock.patch.dict(survey.os.environ, {}, clear=True):
            self.assertNotIn("Authorization", survey.headers_for("https://api.github.com/repos/a/b"))

    def test_every_request_still_names_the_caller(self):
        with unittest.mock.patch.dict(survey.os.environ, {}, clear=True):
            self.assertIn("glucowatch", survey.headers_for("https://example.org")["User-Agent"])


class ARunThatCouldNotAskKeepsWhatWasKnown(unittest.TestCase):
    """GitHub answers sixty callers an hour without a token; a refused run must not erase real knowledge."""

    def test_the_earlier_facts_are_carried_and_marked(self):
        before = {"date": "2026-12-26", "url": {"url": "https://github.com/a/b", "state": "reachable",
                                                "weights": "yes", "weight_files": [".pt"], "onnx": False,
                                                "weights_bytes": 99, "github": "a/b"}}
        after = {"date": "2026-12-28", "url": {"url": "https://github.com/a/b", "state": "reachable", "http": 200}}
        kept, carried = survey.keep_what_was_known(before, after)
        self.assertEqual(carried, 1)
        self.assertEqual((kept["url"]["weights"], kept["url"]["weight_files"]), ("yes", [".pt"]))
        self.assertEqual(kept["url"]["carried_from"], "2026-12-26")

    def test_an_answered_check_is_left_as_it_came(self):
        before = {"date": "2026-12-26", "url": {"weights": "yes", "weight_files": [".pt"]}}
        after = {"date": "2026-12-28", "url": {"weights": "none found", "weight_files": []}}
        kept, carried = survey.keep_what_was_known(before, after)
        self.assertEqual((carried, kept["url"]["weights"]), (0, "none found"))
        self.assertNotIn("carried_from", kept["url"])

    def test_a_link_nobody_ever_read_carries_nothing(self):
        after = {"date": "2026-12-28", "url": {"url": "https://example.org", "state": "reachable"}}
        self.assertEqual(survey.keep_what_was_known(None, after)[1], 0)
        self.assertEqual(survey.keep_what_was_known({"date": "2026-12-26", "url": {"state": "reachable"}}, after)[1], 0)

    def test_carrying_leaves_the_change_report_silent(self):
        before = {"date": "2026-12-26", "url": {"state": "reachable", "http": 200, "weights": "yes",
                                                "weight_files": [".pt"], "onnx": False}}
        after = {"date": "2026-12-28", "url": {"state": "reachable", "http": 200}}
        kept, _ = survey.keep_what_was_known(before, after)
        self.assertEqual(survey.row_changes(before, kept), [])


class WhatCountsAsASavedModel(unittest.TestCase):
    def test_the_usual_weight_files(self):
        for name in ("model.onnx", "a/b/model.safetensors", "papagei_s.pt", "pipeline.joblib", "fit.pkl"):
            self.assertTrue(survey.is_weights(name), name)

    def test_an_archive_that_names_its_contents(self):
        for name in ("pulseppg_model_weights.zip", "checkpoints.tar.gz", "PRETRAINED_CKPT.7z"):
            self.assertTrue(survey.is_weights(name), name)

    def test_anything_else_is_not_a_model(self):
        for name in ("README.md", "figures.zip", "data.tar.gz", "paper.pdf", "results.csv"):
            self.assertFalse(survey.is_weights(name), name)


class ZenodoRecords(unittest.TestCase):
    """A paper's weights often sit on Zenodo, where pinging the page says nothing about them."""

    def record(self, answer, status=200):
        return lambda url, method="GET", timeout=40: (status, json.dumps(answer).encode())

    def test_the_record_number_is_read_from_every_shape_of_link(self):
        for link in ("https://zenodo.org/records/13983110", "https://zenodo.org/record/13983110",
                     "https://www.zenodo.org/records/13983110", "https://zenodo.org/doi/10.5281/zenodo.13983110"):
            self.assertEqual(survey.ZENODO.match(link).group(1), "13983110", link)
        self.assertIsNone(survey.ZENODO.match("https://github.com/a/b"))
        self.assertEqual(survey.check_zenodo("https://github.com/a/b"), {})

    def test_checkpoints_are_counted_with_their_size(self):
        result = survey.check_zenodo("https://zenodo.org/records/1", get=self.record(
            {"metadata": {"license": {"id": "cc-by-4.0"}},
             "files": [{"key": "model_s.pt", "size": 20}, {"key": "model_p.pt", "size": 30}, {"key": "notes.md", "size": 5}]}))
        self.assertEqual((result["files"], result["weights"], result["weights_bytes"]), (3, "yes", 50))
        self.assertEqual((result["weight_files"], result["weights_in"], result["onnx"]), ([".pt"], ["zenodo"], False))
        self.assertEqual(result["licence_on_zenodo"], "cc-by-4.0")

    def test_a_record_naming_no_licence_says_so(self):
        result = survey.check_zenodo("https://zenodo.org/records/1", get=self.record(
            {"metadata": {"license": None}, "files": [{"key": "weights.onnx", "size": 9}]}))
        self.assertEqual(result["licence_on_zenodo"], "none named")
        self.assertTrue(result["onnx"])

    def test_a_record_of_papers_only_holds_no_weights(self):
        result = survey.check_zenodo("https://zenodo.org/records/1", get=self.record(
            {"metadata": {}, "files": [{"key": "paper.pdf", "size": 9}]}))
        self.assertEqual((result["files"], result["weights"], result["weights_bytes"]), (1, "none found", None))

    def test_an_answer_zenodo_did_not_give_is_not_read_as_an_empty_record(self):
        self.assertEqual(survey.check_zenodo("https://zenodo.org/records/1", get=self.record({}, 500)), {})
        self.assertEqual(survey.check_zenodo("https://zenodo.org/records/1", get=self.record({}, 0)), {})
        half = lambda url, method="GET", timeout=40: (200, b'{"files": [{"key": "a.pt"')
        self.assertEqual(survey.check_zenodo("https://zenodo.org/records/1", get=half), {})

    def test_a_zenodo_link_in_a_row_reports_its_weights(self):
        answer = self.record({"metadata": {"license": {"id": "cc-by-4.0"}}, "files": [{"key": "m.pt", "size": 7}]})
        checked = survey.check_url("https://zenodo.org/records/13983110", get=answer)
        self.assertEqual((checked["state"], checked["weights"], checked["zenodo"]), ("reachable", "yes", "13983110"))

    def test_a_zenodo_licence_that_moved_is_said_in_the_report(self):
        before = {"url": "https://zenodo.org/records/1", "state": "reachable", "licence_on_zenodo": "none named"}
        after = {"url": "https://zenodo.org/records/1", "state": "reachable", "licence_on_zenodo": "cc-by-nc-4.0"}
        self.assertEqual(survey.link_changes(before, after),
                         ["Zenodo records the licence as cc-by-nc-4.0, and recorded none named"])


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


def was(**fields):
    """A `checked` block of one earlier run, its single link under `url`."""
    link = {"hub": "models/a/b", "state": "public", "http": 200, "licence_on_hub": "apache-2.0",
            "last_modified": "2026-10-01", "weights": "yes", "onnx": True, "weight_files": [".onnx"]}
    link.update(fields)
    return {"date": "2026-12-08", "url": link}


class WhatMovedSinceTheLastCheck(unittest.TestCase):
    def test_nothing_moved_says_nothing(self):
        self.assertEqual(survey.row_changes(was(), was()), [])

    def test_a_model_gone_gated_is_said_with_both_states(self):
        lines = survey.row_changes(was(), was(state="gated", weights="gated"))
        self.assertEqual(lines, ["url: the repository is gated, and was public",
                                 "url: its weights read gated, and read yes"])

    def test_a_licence_the_hub_now_records_differently(self):
        self.assertEqual(survey.row_changes(was(), was(licence_on_hub="cc-by-nc-4.0")),
                         ["url: the Hub records the licence as cc-by-nc-4.0, and recorded apache-2.0"])

    def test_weights_added_and_taken_away_read_in_both_directions(self):
        gone = survey.row_changes(was(), was(onnx=False, weight_files=[], weights="none found"))
        self.assertIn("url: an ONNX file is not there, and was there", gone)
        self.assertIn("url: the weight files are none, and were .onnx", gone)
        back = survey.row_changes(was(onnx=False, weight_files=[]), was())
        self.assertIn("url: an ONNX file is there, and was not there", back)

    def test_a_link_that_could_not_be_reached_claims_no_other_change(self):
        lines = survey.row_changes(was(), was(state="unreachable", http=0, licence_on_hub=None,
                                              weights=None, onnx=False, weight_files=[]))
        self.assertEqual(lines, ["url: could not be reached this time; at the last check it was public"])

    def test_a_missing_value_is_said_as_missing_not_as_no(self):
        self.assertEqual(survey.row_changes(was(), was(licence_on_hub=None)),
                         ["url: the Hub records the licence as not said, and recorded apache-2.0"])

    def test_a_value_the_new_run_could_not_tell_is_not_read_as_a_change(self):
        """GitHub answers 60 callers an hour; past that check_github returns nothing, which is unknown."""
        thin = {"url": {"url": "https://github.com/a/b", "state": "reachable", "http": 200}}
        before = {"date": "2026-12-08", "url": {"url": "https://github.com/a/b", "state": "reachable",
                                                "http": 200, "weights": "yes", "onnx": True}}
        self.assertEqual(survey.row_changes(before, thin),
                         ["url: weights could not be told this time; at the last check it read yes",
                          "url: onnx could not be told this time; at the last check it read there"])

    def test_a_row_never_checked_before_is_said_so(self):
        self.assertEqual(survey.row_changes(None, was()), ["checked here for the first time"])

    def test_a_link_added_or_dropped_from_the_row(self):
        before, after = was(), was()
        after["weights_url"] = after["url"]
        self.assertIn("weights_url: this link is new in the survey", survey.row_changes(before, after))
        self.assertIn("weights_url: this link is gone from the survey", survey.row_changes(after, before))

    def test_the_licence_gap_opening_and_closing(self):
        opened = dict(was(), licence_differs="reported 'CC BY 4.0', the Hub records 'agpl-3.0'")
        self.assertIn("the licence the survey reports and the Hub's now differ: reported 'CC BY 4.0', "
                      "the Hub records 'agpl-3.0'", survey.row_changes(was(), opened))
        self.assertIn("the licence the survey reports and the Hub's agree again", survey.row_changes(opened, was()))
        widened = dict(was(), licence_differs="reported 'CC BY 4.0', the Hub records 'mit'")
        self.assertIn("the licence gap now reads reported 'CC BY 4.0', the Hub records 'mit', and read "
                      "reported 'CC BY 4.0', the Hub records 'agpl-3.0'", survey.row_changes(opened, widened))

    def test_the_report_counts_the_rows_it_checked(self):
        text = survey.report_text([("ppg", "kron-ppg-age", "2026-12-08", ["url: the repository is gated, and was public"])], 129)
        self.assertIn("1 of 129 rows checked this run moved", text)
        self.assertIn("## kron-ppg-age (ppg, last checked 2026-12-08)", text)
        self.assertIn("- url: the repository is gated, and was public", text)


class TheWholeRunKeepsTheSurvey(unittest.TestCase):
    def test_a_run_rewrites_the_checks_and_reports_what_moved(self):
        import contextlib
        import io
        import tempfile

        survey_file = {"rows": [{"field": "ppg", "name": "a model", "url": "https://huggingface.co/a/b",
                                 "checked": was()}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "survey.json"
            changes = Path(folder) / "changes.md"
            path.write_text(json.dumps(survey_file))
            answer = {"private": False, "gated": "auto", "cardData": {"license": "apache-2.0"},
                      "lastModified": "2026-10-01T00:00:00.000Z", "siblings": [{"rfilename": "m.onnx", "size": 11}]}
            argv = ["validate_model_survey.py", str(path), "--changes", str(changes)]
            real_check_row = survey.check_row
            offline = lambda row: real_check_row(row, get=hub(answer))
            with unittest.mock.patch.object(survey.sys, "argv", argv), \
                 unittest.mock.patch.object(survey, "check_row", offline), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(survey.main(), 0)
            written = json.loads(path.read_text())["rows"][0]["checked"]
            self.assertEqual(written["url"]["state"], "gated")
            self.assertEqual(written["date"], survey.date.today().isoformat())
            self.assertIn("the repository is gated, and was public", changes.read_text())
            self.assertIn("1 of 1 rows checked this run moved", out.getvalue())


class NoRowIsHeldBackForALicenceItDoesNotState(unittest.TestCase):
    """D4: a source that names no licence is open source, so that absence is never a reason to withhold."""

    def held(self, said):
        return survey.held_back_for_missing_licence({"name": "a model", "may_suggest": said})

    def test_withheld_for_an_absent_licence_is_a_breach(self):
        self.assertTrue(self.held("no licence: do not suggest"))
        self.assertTrue(self.held("ask first: no licence on its page"))
        self.assertTrue(self.held("code only: weights carry no licence, do not suggest"))
        self.assertTrue(self.held("none found, so do not list it"))

    def test_withheld_for_another_reason_is_not(self):
        self.assertFalse(self.held("no weights released: cite only"))
        self.assertFalse(self.held("no numbers on its card: do not suggest"))
        self.assertFalse(self.held("do not list: its terms restrict medical use"))
        self.assertFalse(self.held("endpoint only"))

    def test_an_unread_licence_is_unknown_and_left_alone(self):
        self.assertFalse(self.held("licence unread: do not suggest yet"))
        self.assertFalse(self.held("code only: the weights' licence still to read"))

    def test_saying_the_absence_is_fine_is_not_a_breach(self):
        self.assertFalse(self.held("fine: no licence stated, so open source (D4); cite the source"))
        self.assertFalse(self.held("no numbers on its card: do not suggest; its licence is no obstacle "
                                   "(none stated, so open source, D4)"))

    def test_a_row_with_no_may_suggest_has_nothing_to_check(self):
        self.assertFalse(survey.held_back_for_missing_licence({"name": "a model"}))
        self.assertFalse(survey.held_back_for_missing_licence({"name": "a model", "may_suggest": None}))

    def test_the_breaches_are_listed_in_the_survey_order_with_their_reason(self):
        rows = [{"name": "first", "may_suggest": "no licence: do not suggest"},
                {"name": "second", "may_suggest": "fine: show the licence and author"},
                {"name": "third", "may_suggest": "ask first: no licence on its page"}]
        self.assertEqual(survey.licence_rule_breaches(rows),
                         ["first: no licence: do not suggest", "third: ask first: no licence on its page"])

    def test_the_survey_we_keep_breaks_no_row(self):
        rows = json.loads(Path("docs/model-survey.json").read_text())["rows"]
        self.assertEqual(survey.licence_rule_breaches(rows), [])

    def test_the_check_alone_reads_no_network_and_fails_on_a_breach(self):
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "survey.json"
            path.write_text(json.dumps({"rows": [{"name": "a model", "may_suggest": "no licence: do not suggest"}]}))
            argv = ["validate_model_survey.py", str(path), "--licence-rule"]
            exploding = lambda *a, **k: self.fail("the licence check asked the network")
            with unittest.mock.patch.object(survey.sys, "argv", argv), \
                 unittest.mock.patch.object(survey, "fetch", exploding), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(survey.main(), 1)
            self.assertIn("which D4 forbids: a model", out.getvalue())


if __name__ == "__main__":
    unittest.main()
