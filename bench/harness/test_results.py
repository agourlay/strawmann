#!/usr/bin/env python3
"""Unit tests: the sweeps, the noise floor, the §8 sink and what they record."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import _reload, fullrun_patch, workloads_patch


class RecallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_stamp_adds_dataset_and_refuses_mismatch(self):
        rc = self.m["recall"]
        p = rc.recall_path("lbl", "sift1m", "bench2")
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"collection": "bench2", "points": []}))
        self.assertTrue(rc.stamp(p, "sift1m", "bench2", "euclid"))
        d = json.loads(p.read_text())
        self.assertEqual((d["dataset"], d["metric"]), ("sift1m", "euclid"))
        p.write_text(json.dumps({"collection": "relevance", "points": []}))
        self.assertFalse(rc.stamp(p, "sift1m", "bench2", "euclid"))
        self.assertFalse(p.exists())
        self.assertTrue(p.with_suffix(".mismatch.json").exists())

    def test_the_filtered_truth_asks_for_no_cache(self):
        """bfb's payloads are unseeded, so the matching ids change on every
        upload: laion 1003 wrote twelve cached truths and reused none."""
        rc = self.m["recall"]
        seen = []
        with mock.patch.object(rc.subprocess, "run",
                               lambda cmd, **k: seen.append(cmd) or mock.Mock(returncode=0)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNotNone(rc.build_filtered_truth(
                "http://x", "lbl", "bench12", "sel1", ["keyword_0"], 200_000))
        self.assertNotIn("--cache-dir", seen[0])

    def test_stamp_refuses_a_sweep_that_scored_a_different_corpus(self):
        """The names lining up does not mean the contents do.

        `relevance --skip-upload` scores whatever is in the collection against
        whatever the ground-truth file holds, and nothing outside the binary
        checked that those were the same corpus. `impossible_scores` counts
        returned points the fp64 rescorer puts *better* than the k-th truth
        while the truth does not hold them, which an exhaustive scan cannot
        produce: stale ground truth, or a collection rebuilt from other data.
        It was printed to the console and then joined onto throughput rows
        anyway.
        """
        rc = self.m["recall"]
        p = rc.recall_path("lbl", "sift1m", "bench2")
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"collection": "bench2", "points": [
            {"ef": 128, "recall_at_10": 0.99, "impossible_scores": 0},
            {"ef": 256, "recall_at_10": 0.99, "impossible_scores": 4},
        ]}))
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self.assertFalse(rc.stamp(p, "sift1m", "bench2", "euclid"))
        self.assertFalse(p.exists())
        self.assertTrue(p.with_suffix(".mismatch.json").exists())
        self.assertIn("impossible_scores=4", buf.getvalue())

    def test_ids_that_are_not_base_rows_are_not_joined(self):
        """The same refusal on the counter the JSON did not used to carry.

        `unknown_ids` reaches the file only from 2026-09-01, so the reader has
        to enforce this too: `stamp` never saw the legacy names, and a file
        written before the check existed is still on disk.
        """
        rc = self.m["recall"]
        p = rc.recall_path("lbl", "sift1m", "bench2")
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"collection": "bench2", "dataset": "sift1m",
                                 "oversampling": None, "rescore": None,
                                 "points": [{"ef": 128, "recall_at_10": 0.99,
                                             "unknown_ids": 1}]}))
        self.assertEqual(rc.load_recall_json("lbl", "sift1m", "bench2"), {})
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench2"), {})

    def test_malformed_answers_are_not_joined(self):
        """An answer naming a point twice reached the sweep file uncounted, so
        a recall T3 would refuse was joined onto the throughput rows."""
        rc = self.m["recall"]
        p = rc.recall_path("lbl", "sift1m", "bench2")
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"collection": "bench2", "points": [
            {"ef": 128, "recall_at_10": 0.99, "malformed_lists": 2}]}))
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self.assertFalse(rc.stamp(p, "sift1m", "bench2", "euclid"))
        self.assertIn("malformed_lists=2", buf.getvalue())
        self.assertFalse(p.exists())

    def test_points_a_condition_excludes_are_not_joined(self):
        """A filter violation past a truth shorter than the page left recall at
        1.0. Files from before the counter exist and keep joining."""
        rc = self.m["recall"]
        got = rc.corpus_disagreement(
            {"points": [{"ef": 128, "recall_at_10": 1.0, "excess": 8}]})
        self.assertIn("excess=8", got or "")

    def test_a_clean_sweep_still_joins(self):
        """Zero counters, and counters a older binary never wrote, are clean."""
        rc = self.m["recall"]
        self.assertIsNone(rc.corpus_disagreement(
            {"points": [{"ef": 128, "impossible_scores": 0, "unknown_ids": 0}]}))
        self.assertIsNone(rc.corpus_disagreement({"points": [{"ef": 128}]}))
        p = rc.recall_path("lbl", "sift1m", "bench2")
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"collection": "bench2", "points": [
            {"ef": 128, "recall_at_10": 0.99, "impossible_scores": 0,
             "unknown_ids": 0}]}))
        self.assertTrue(rc.stamp(p, "sift1m", "bench2", "euclid"))
        self.assertEqual(
            rc.load_recall("lbl", "sift1m", "bench2")[128]["recall_at_10"], 0.99)

    def test_the_k100_sweep_is_held_to_the_same_checks(self):
        """The report read `recall.<ds>.bench2.k100.json` with a plain JSON
        read, so a k100 sweep of another corpus, or one whose ground truth
        disagreed with the collection, was published as recall@100."""
        rc = self.m["recall"]
        p = rc.recall_path("lbl", "sift1m", "bench2", 100)
        p.parent.mkdir(parents=True)
        good = {"collection": "bench2", "dataset": "sift1m", "limit": 100,
                "oversampling": None, "rescore": None,
                "points": [{"ef": 128, "recall_at_100": 0.95}]}
        p.write_text(json.dumps(good))
        self.assertEqual(rc.load_recall_json("lbl", "sift1m", "bench2", limit=100), good)
        # Not a limit-10 sweep, under either name.
        self.assertEqual(rc.load_recall_json("lbl", "sift1m", "bench2"), {})
        for bad in ({"dataset": "laion"}, {"limit": 10},
                    {"points": [{"ef": 128, "unknown_ids": 3}]}):
            p.write_text(json.dumps({**good, **bad}))
            self.assertEqual(rc.load_recall_json("lbl", "sift1m", "bench2", limit=100),
                             {}, bad)
        # A limit-100 sweep under the limit-10 name does not answer for it.
        rc.recall_path("lbl", "sift1m", "bench2").write_text(json.dumps(good))
        self.assertEqual(rc.load_recall_json("lbl", "sift1m", "bench2"), {})

    def test_two_grades_of_one_collection_do_not_collide(self):
        """docs/workloads.md W12 point 2 puts two selectivity grades on one
        collection, so `bench12` has two sweeps and a row must join its own.

        The writer's key is the reader's key, the same argument the
        oversampling case makes: any key left out of the name lets the second
        sweep overwrite the first and then be joined onto the rows of both.
        """
        rc = self.m["recall"]
        self.assertNotEqual(rc.recall_path("l", "sift1m", "bench12", grade="sel1"),
                            rc.recall_path("l", "sift1m", "bench12", grade="sel10"))
        for grade, recall in (("sel1", 0.91), ("sel10", 0.82)):
            q = rc.recall_path("lbl", "sift1m", "bench12", grade=grade)
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(json.dumps({"collection": "bench12", "points": [
                {"ef": 128, "recall_at_10": recall, "n_matching": 2000}]}))
            self.assertTrue(rc.stamp(q, "sift1m", "bench12", "euclid", grade=grade))
        self.assertEqual(
            rc.load_recall("lbl", "sift1m", "bench12", grade="sel1")[128]["recall_at_10"],
            0.91)
        self.assertEqual(
            rc.load_recall("lbl", "sift1m", "bench12", grade="sel10")[128]["recall_at_10"],
            0.82)
        # And neither answers for an unfiltered row: an unfiltered search of
        # `bench12` is a different question from either grade.
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench12"), {})

    def _acorn_fixture(self, engine="qdrant", stamp=None):
        rc = self.m["recall"]
        q = rc.recall_path("lbl", "laion-small-clip", "bench12", grade="sel10")
        q.parent.mkdir(parents=True, exist_ok=True)
        meta = {"engine_comm": engine}
        if stamp is not None:
            meta["harness"] = {"collection": stamp}
        (q.parent / "run.json").write_text(json.dumps(meta))

        def sweep_with(acorn, row_acorn=None):
            body = {"collection": "bench12", "points": [{"ef": 32, "recall_at_10": 0.5}]}
            if acorn is not None:
                body["acorn"] = acorn
            q.write_text(json.dumps(body))
            self.assertTrue(rc.stamp(q, "laion-small-clip", "bench12", "cosine",
                                     grade="sel10"))
            return rc.load_recall("lbl", "laion-small-clip", "bench12", grade="sel10",
                                  acorn=row_acorn)
        return rc, sweep_with

    def test_a_filtered_sweep_joins_only_rows_with_its_acorn(self):
        """laion 1007's W12 rows searched with ACORN and the sweep without, and
        the page published Qdrant's sel10 recall of the search the rows did not
        run: 0.09 at `ef` 32, where the rows' own search reads 0.96."""
        _rc, sweep_with = self._acorn_fixture(stamp={"w12_acorn": "off"})
        # The row's own flag decides, whatever the label's stamp says.
        self.assertIn(32, sweep_with(True, row_acorn=True))
        self.assertEqual(sweep_with(False, row_acorn=True), {})
        self.assertEqual(sweep_with(None, row_acorn=True), {})
        self.assertIn(32, sweep_with(None, row_acorn=False))
        self.assertEqual(sweep_with(True, row_acorn=False), {})

    def test_a_row_recorded_before_it_carried_acorn_falls_back_to_the_stamp(self):
        _rc, sweep_with = self._acorn_fixture(
            stamp={"w12_acorn": "on, Qdrant's default max_selectivity"})
        self.assertEqual(sweep_with(None), {})
        self.assertIn(32, sweep_with(True))
        # A label stamped before `w12_acorn` existed ran without ACORN.
        _rc, sweep_with = self._acorn_fixture(stamp={})
        self.assertEqual(sweep_with(True), {})
        self.assertIn(32, sweep_with(None))

    def test_strawmann_sweeps_join_whatever_acorn_they_sent(self):
        """strawmANN's decoder skips `params.acorn`, so its sweep measured the
        rows' search either way: laion and sift 1007 lost its recall for nothing."""
        _rc, sweep_with = self._acorn_fixture(
            engine="strawmann", stamp={"w12_acorn": "on, Qdrant's default max_selectivity"})
        for acorn in (None, False, True):
            for row in (None, True, False):
                self.assertIn(32, sweep_with(acorn, row_acorn=row), (acorn, row))

    def test_the_filtered_sweep_sends_what_the_label_ran(self):
        """From the label's stamp, not the shell it is re-swept from: a sweep
        sent from the current W12_ACORN against an older label was refused by
        the join that reads the label.

        This is also why ACORN is not in `recall_path`: a stamped label is only
        ever swept one way, so a sweep with and one without cannot meet at its
        file name. Only an unstamped label takes the harness setting, and it
        has no rows a second setting could be swept for."""
        rc = self.m["recall"]
        seen = []
        run = lambda cmd, **k: seen.append(cmd) or mock.Mock(returncode=0)
        d = rc.ROOT / "bench/results/lbl"
        d.mkdir(parents=True)
        with mock.patch.object(rc.subprocess, "run", run), \
                mock.patch.object(rc, "build_filtered_truth", lambda *a: Path("gt")), \
                mock.patch.object(rc, "stamp", lambda *a, **k: True), \
                contextlib.redirect_stdout(io.StringIO()):
            for setting, harness in (("on, default", "0"), ("off", "1")):
                (d / "run.json").write_text(json.dumps(
                    {"harness": {"collection": {"w12_acorn": setting}}}))
                with mock.patch.dict(os.environ, {"W12_ACORN": harness}):
                    rc.sweep("http://x", "lbl", "bench12", 10, grade="sel10", base_n=100)
            rc.sweep("http://x", "lbl", "bench2", 10)
        on, off, plain = seen
        self.assertIn("--acorn", on)
        self.assertNotIn("--acorn", off)
        # ACORN is a filtered path, and `relevance` refuses it without a filter.
        self.assertNotIn("--acorn", plain)
        # A label not stamped yet takes the harness's own setting.
        (d / "run.json").unlink()
        seen.clear()
        with mock.patch.object(rc.subprocess, "run", run), \
                mock.patch.object(rc, "build_filtered_truth", lambda *a: Path("gt")), \
                mock.patch.object(rc, "stamp", lambda *a, **k: True), \
                workloads_patch(W12_ACORN=True), \
                contextlib.redirect_stdout(io.StringIO()):
            rc.sweep("http://x", "lbl", "bench12", 10, grade="sel10", base_n=100)
        self.assertIn("--acorn", seen[0])

    def test_a_failed_restricted_truth_leaves_no_earlier_curve(self):
        """On a relaunch the old curve stayed and joined the new W12 rows."""
        rc = self.m["recall"]
        out = rc.recall_path("lbl", rc.DATASET, "bench12", rc.DEFAULT_LIMIT, grade="sel10")
        out.parent.mkdir(parents=True)
        out.write_text("{}")
        with mock.patch.object(rc, "build_filtered_truth", lambda *a: None), \
                contextlib.redirect_stderr(io.StringIO()):
            # Not asked for properly, so nothing was going to replace it.
            self.assertEqual(rc.sweep("http://x", "lbl", "bench12", 10, grade="sel10"), 1)
            self.assertTrue(out.exists())
            self.assertEqual(rc.sweep("http://x", "lbl", "bench12", 10, grade="sel10",
                                      base_n=100), 1)
        self.assertFalse(out.exists())

    def test_the_grade_a_row_joins_comes_off_its_id(self):
        rc = self.m["recall"]
        self.assertEqual(rc.grade_of("W12-sel1"), "sel1")
        self.assertEqual(rc.grade_of("W12-sel10"), "sel10")
        # Every other row is unfiltered, including ones with a suffix that is
        # not a grade.
        for wid in ("W3", "W10-ef128", "W11-steady", "W6-ef32", "W12-upload", "W16-upload"):
            self.assertIsNone(rc.grade_of(wid), wid)
        # W16's ladder is one grade, the dataset's own tests, at every `ef`.
        for wid in ("W16-ef32", "W16-ef128", "W16-ef512"):
            self.assertEqual(rc.grade_of(wid), rc.TESTS_GRADE, wid)

    def test_the_tests_sweep_calls_relevance_on_the_dataset_tests(self):
        """W16's recall: the conformance binary reads the queries, conditions
        and neighbours from `tests.jsonl`, so none of ours are passed."""
        rc = self.m["recall"]
        import workloads
        self.assertEqual(rc.TESTS_COLLECTION, workloads.W16_COLLECTION)
        argv = rc.tests_relevance_argv("http://x", "lbl", Path("/d/tests.jsonl"), "cosine",
                                       10, 5000, [32, 64], Path("/o.json"), acorn=True)
        self.assertEqual(argv, [
            "cargo", "run", "--release", "--quiet", "--", "relevance",
            "--engine", "http://x", "--label", "lbl", "--collection", "bench16",
            "--skip-upload", "--dataset-tests", "/d/tests.jsonl", "--metric", "cosine",
            "--limit", "10", "--limit-queries", "5000", "--json", "/o.json",
            "--ef", "32", "64", "--acorn"])
        off = rc.tests_relevance_argv("http://x", "lbl", Path("/d/tests.jsonl"), "cosine",
                                      10, 5000, [32], Path("/o.json"), acorn=False)
        self.assertNotIn("--acorn", off)
        for flag in ("--queries", "--ground-truth", "--base", "--filter-field",
                     "--filter-values"):
            self.assertNotIn(flag, argv)

    def test_the_tests_sweep_is_stamped_and_joins_the_w16_rows(self):
        rc = self.m["recall"]
        tdir = Path(self.tmp.name) / "bundle"
        tdir.mkdir()
        lines = [{"query": [0.1], "conditions": {"and": [
                     {"similarity": {"range": {"gt": 0.3}}}]}, "closest_ids": [1]},
                 {"query": [0.2], "conditions": None, "closest_ids": [2]},
                 {"query": [0.3], "closest_ids": [3]}]
        (tdir / "tests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        self.assertEqual(rc.tests_counts(tdir / "tests.jsonl"), (1, 2))
        self.assertEqual(rc.tests_counts(tdir / "tests.jsonl", 1), (1, 0))
        seen = []

        def run(cmd, **_):
            seen.append(cmd)
            out = Path(cmd[cmd.index("--json") + 1])
            out.write_text(json.dumps({"collection": "bench16", "acorn": False, "points": [
                {"ef": 64, "recall_at_10": 0.93}]}))
            return mock.Mock(returncode=0)

        d = rc.ROOT / "bench/results/lbl"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"engine_comm": "qdrant", "harness": {
            "collection": {"w12_acorn": "on, Qdrant's default max_selectivity"}}}))
        with mock.patch.object(rc, "DATASET", "laion-small-clip"), \
                mock.patch.object(rc, "METRIC", "cosine"), \
                mock.patch.object(rc.paths, "tests_dir", lambda _: tdir), \
                mock.patch.object(rc.subprocess, "run", run), \
                workloads_patch(DATASET="laion-small-clip"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rc.sweep_tests("http://x", "lbl", 10_000), 0)
        self.assertEqual(seen[0][seen[0].index("--limit-queries") + 1], "5000",
                         "capped at the tests the corpus ships")
        # W16's own ACORN, off (`workloads.W16_ACORN`), not W12's stamp.
        self.assertNotIn("--acorn", seen[0])
        out = rc.recall_path("lbl", "laion-small-clip", "bench16", grade="tests")
        self.assertEqual(out.name, "recall.laion-small-clip.bench16.tests.json")
        doc = json.loads(out.read_text())
        self.assertEqual((doc["dataset"], doc["grade"], doc["limit"]),
                         ("laion-small-clip", "tests", 10))
        self.assertEqual(doc["dataset_tests"], str(tdir / "tests.jsonl"))
        self.assertEqual((doc["conditioned"], doc["unconditioned"]), (1, 2))
        # Joined as W12's grades are: by the row's grade and its ACORN, and
        # not to an unfiltered row of the same collection.
        import compare
        row = {"collection": "bench16", "ef": 64, "acorn": False}
        self.assertEqual(compare.recall_at("lbl", "laion-small-clip", row, "W16-ef64"), 0.93)
        compare._RECALL_CACHE.clear()
        self.assertIsNone(compare.recall_at("lbl", "laion-small-clip",
                                            {**row, "acorn": True}, "W16-ef64"))
        self.assertIsNone(compare.recall_at("lbl", "sift1m", row, "W16-ef64"))
        self.assertEqual(rc.load_recall("lbl", "laion-small-clip", "bench16"), {})

    def test_headline_and_sift_paths_differ(self):
        rc = self.m["recall"]
        self.assertNotEqual(rc.recall_path("l", "sift1m", "bench2"),
                            rc.recall_path("l", "dbpedia-openai-1m", "dbpedia"))


    def test_two_oversampling_sweeps_of_one_collection_do_not_collide(self):
        """The writer's key must be the reader's key.

        `load_recall_json` has always skipped a sweep whose quantization
        parameters differ from the row's, so it keys on five things; the path
        keyed on three, and a second sweep of one collection at another
        oversampling silently replaced the first. Every row then failed its
        recall join against whichever file survived.

        Found sweeping `bench6` at oversampling none/2/4/8 to
        settle findings 42: each run overwrote the last and the results had to
        be copied aside by hand between sweeps. A standard `fullrun` never hits
        it -- §4 gives each collection one parameter set -- so it bites exactly
        the repeated-sweep experiment findings 42 called for.
        """
        rc = self.m["recall"]
        base = rc.recall_path("lbl", "dbpedia-openai-1m", "bench6")
        ov2 = rc.recall_path("lbl", "dbpedia-openai-1m", "bench6",
                             oversampling=2.0, rescore=True)
        ov4 = rc.recall_path("lbl", "dbpedia-openai-1m", "bench6",
                             oversampling=4.0, rescore=True)
        self.assertNotEqual(base, ov2)
        self.assertNotEqual(ov2, ov4)
        # `%g`, so 4.0 and 4 name one file rather than two.
        self.assertEqual(ov4, rc.recall_path("lbl", "dbpedia-openai-1m", "bench6",
                                             oversampling=4, rescore=True))

        base.parent.mkdir(parents=True)
        for path, ov, r10 in ((base, None, 0.88), (ov2, 2.0, 0.97), (ov4, 4.0, 0.99)):
            path.write_text(json.dumps({"collection": "bench6", "points": [
                {"ef": 128, "exact": False, "recall_at_10": r10}]}))
            self.assertTrue(rc.stamp(path, "dbpedia-openai-1m", "bench6", "cosine",
                                     ov, None if ov is None else True))

        # All three survive, and each answers only for its own parameters.
        self.assertEqual(rc.load_recall("lbl", "dbpedia-openai-1m", "bench6")[128]
                         ["recall_at_10"], 0.88)
        self.assertEqual(rc.load_recall("lbl", "dbpedia-openai-1m", "bench6", 2.0, True)[128]
                         ["recall_at_10"], 0.97)
        self.assertEqual(rc.load_recall("lbl", "dbpedia-openai-1m", "bench6", 4.0, True)[128]
                         ["recall_at_10"], 0.99)

    def test_a_sweep_written_before_the_params_were_in_the_name_is_still_read(self):
        """Files on disk from before this change keep working.

        The unsuffixed name stays a candidate, and every candidate is still
        checked against its own recorded fields -- so a legacy file answers for
        the parameters it recorded and for no others.
        """
        rc = self.m["recall"]
        legacy = rc.recall_path("lbl", "sift1m", "bench7")
        legacy.parent.mkdir(parents=True)
        legacy.write_text(json.dumps({"collection": "bench7", "points": [
            {"ef": 128, "exact": False, "recall_at_10": 0.91}]}))
        self.assertTrue(rc.stamp(legacy, "sift1m", "bench7", "euclid", 4.0, True))
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 4.0, True)[128]
                         ["recall_at_10"], 0.91)
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 2.0, True), {})

    def test_stamp_records_quantization_params_and_reader_keys_on_them(self):
        rc = self.m["recall"]
        p = rc.recall_path("lbl", "sift1m", "bench7")
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"collection": "bench7", "points": [
            {"ef": 128, "exact": False, "recall_at_10": 0.9}]}))
        self.assertTrue(rc.stamp(p, "sift1m", "bench7", "euclid", 4.0, True))
        d = json.loads(p.read_text())
        self.assertEqual((d["oversampling"], d["rescore"]), (4.0, True))
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 4.0, True)[128]["recall_at_10"], 0.9)
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7"), {})
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 1.0, True), {})
        # A sweep that sent nothing (or predates the field) serves rows that sent nothing.
        p.write_text(json.dumps({"collection": "bench7", "dataset": "sift1m", "points": [
            {"ef": 128, "exact": False, "recall_at_10": 0.5}]}))
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7")[128]["recall_at_10"], 0.5)
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 4.0, True), {})

    def test_reader_prefers_the_binarys_own_quantization_fields(self):
        rc = self.m["recall"]
        p = rc.recall_path("lbl", "sift1m", "bench7")
        p.parent.mkdir(parents=True)
        pts = [{"ef": 128, "exact": False, "recall_at_10": 0.9}]
        # The binary's own record, no harness stamp: joins at what it sent.
        p.write_text(json.dumps({"collection": "bench7", "dataset": "sift1m", "points": pts,
                                 "quantization_oversampling": 4.0,
                                 "quantization_rescore": True}))
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 4.0, True)[128]["recall_at_10"], 0.9)
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7"), {})
        # Stamp and binary disagree: the file speaks for no row, under either key.
        p.write_text(json.dumps({"collection": "bench7", "dataset": "sift1m", "points": pts,
                                 "quantization_oversampling": 4.0, "quantization_rescore": True,
                                 "oversampling": 1.0, "rescore": True}))
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 4.0, True), {})
        self.assertEqual(rc.load_recall("lbl", "sift1m", "bench7", 1.0, True), {})
        self.assertIsNone(rc.sweep_quant_params(json.loads(p.read_text())))
        # Stamp only (a file from before the binary recorded them): the stamp.
        self.assertEqual(rc.sweep_quant_params({"oversampling": 2.0, "rescore": False}),
                         (2.0, False))

    def test_sweep_sends_each_collections_own_params(self):
        rc = self.m["recall"]
        self.assertEqual(rc.quant_params_of("bench7"), (4.0, True))
        self.assertEqual(rc.quant_params_of("bench6"), (None, True))
        self.assertEqual(rc.quant_params_of("bench2"), (None, None))
        # The relevance command line carries them, spelled as bfb spells them.
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            out = Path(cmd[cmd.index("--json") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"collection": cmd[cmd.index("--collection") + 1],
                                       "points": []}))
            return type("R", (), {"returncode": 0})()

        with mock.patch("subprocess.run", fake_run):
            self.assertEqual(rc.sweep("http://e", "lbl", "bench7", 10, 4.0, True), 0)
            cmd = seen["cmd"]
            self.assertEqual(cmd[cmd.index("--quantization-oversampling") + 1], "4.0")
            self.assertEqual(cmd[cmd.index("--quantization-rescore") + 1], "true")
            # The parameterised name: the sweep sent 4.0/true, so that is where
            # it belongs and where a reader asking for 4.0/true will look.
            d = json.loads(rc.recall_path("lbl", "sift1m", "bench7",
                                          oversampling=4.0, rescore=True).read_text())
            self.assertEqual((d["oversampling"], d["rescore"]), (4.0, True))
            self.assertEqual(rc.sweep("http://e", "lbl", "bench2", 10), 0)
            self.assertNotIn("--quantization-oversampling", seen["cmd"])
            self.assertNotIn("--quantization-rescore", seen["cmd"])
            # `main` with only `--rescore` keeps bench7's default oversampling.
            with mock.patch.object(rc, "sweep", wraps=rc.sweep) as sw, \
                    mock.patch.object(rc.Path, "exists", return_value=True):
                self.assertEqual(rc.main(["recall.py", "lbl", "--collections", "bench7",
                                          "--rescore", "false"]), 0)
            self.assertEqual(sw.call_args.args[4:6], (4.0, False))
            cmd = seen["cmd"]
            self.assertEqual(cmd[cmd.index("--quantization-oversampling") + 1], "4.0")
            self.assertEqual(cmd[cmd.index("--quantization-rescore") + 1], "false")


class PoolSweepTests(unittest.TestCase):
    """Under `pool` each row sends its own oversampling, so the sweep splits
    by parameter set and the join stays exact on the parameters."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))
        self.w = self.m["workloads"]
        self.addCleanup(os.environ.pop, "OVERSAMPLING_POLICY", None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_each_parameter_set_is_swept_at_its_rows_ef(self):
        rc = self.m["recall"]
        self.w.use_oversampling_policy("pool")
        got = {ov: efs for (ov, _rs), efs in rc.quant_sweeps_of("bench6")}
        self.assertEqual(got, {3.2: [32], 6.4: [64], 12.8: [128], 25.6: [256], 51.2: [512]})
        # One row, still only its own ef: ef 32 at 12.8 would rescore 128.
        self.assertEqual(rc.quant_sweeps_of("bench7"), [((12.8, True), [128])])
        # The fp32 collection keeps its ordinary sweep.
        self.assertEqual(rc.quant_sweeps_of("bench2"), [((None, None), None)])
        # And `main` runs one sweep per set, each at its own ef.
        calls = []
        with mock.patch.object(rc, "sweep", lambda *a, **k: calls.append(a) or 0), \
                mock.patch.object(rc.Path, "exists", return_value=True):
            self.assertEqual(rc.main(["recall.py", "lbl", "--collections", "bench6"]), 0)
        self.assertEqual(sorted((c[4], tuple(c[6])) for c in calls),
                         [(3.2, (32,)), (6.4, (64,)), (12.8, (128,)), (25.6, (256,)),
                          (51.2, (512,))])

    def test_a_flag_a_named_sweep_ignores_is_refused(self):
        rc = self.m["recall"]
        for argv in (["--collections", "bench12", "--rescore", "false"],
                     ["--collections", "bench2,bench16", "--oversampling", "2"],
                     ["--collections", "bench16", "--limit", "100"]):
            with contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit, msg=argv):
                rc.main(["recall.py", "lbl", *argv])
            self.assertIn("do", err.getvalue())
            self.assertIn("not apply to", err.getvalue())

    def test_a_failed_sweep_leaves_no_earlier_curve(self):
        """The rows of a re-measured label joined the previous run's curve
        when its own sweep failed, under a message saying they carry none."""
        rc = self.m["recall"]
        tdir = Path(self.tmp.name) / "bundle"
        tdir.mkdir()
        (tdir / "tests.jsonl").write_text("{}\n")
        plain = rc.recall_path("lbl", rc.DATASET, "bench2")
        tests = rc.recall_path("lbl", rc.DATASET, rc.TESTS_COLLECTION, grade=rc.TESTS_GRADE)
        plain.parent.mkdir(parents=True)
        for f in (plain, tests):
            f.write_text("{}")
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=101)), \
                mock.patch.object(rc.paths, "filtered_tests", return_value=mock.Mock(k=10)), \
                mock.patch.object(rc.paths, "tests_dir", return_value=tdir), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(rc.sweep("http://e", "lbl", "bench2", 10), 1)
            self.assertEqual(rc.sweep_tests("http://e", "lbl", 10), 1)
        self.assertFalse(plain.exists())
        self.assertFalse(tests.exists())

    def test_the_other_policies_sweep_as_before(self):
        rc = self.m["recall"]
        for policy, ov in (("matched", 2.0), ("defaults", None)):
            self.w.use_oversampling_policy(policy)
            self.assertEqual(rc.quant_sweeps_of("bench6"), [((ov, True), None)], policy)
        self.w.use_oversampling_policy("matched")
        self.assertEqual(rc.quant_sweeps_of("bench7"), [((4.0, True), None)])

    def test_a_collections_curve_is_merged_from_every_set(self):
        rc = self.m["recall"]
        self.w.use_oversampling_policy("pool")
        for (ov, rs), efs in rc.quant_sweeps_of("bench6"):
            p = rc.recall_path("lbl", "sift1m", "bench6", oversampling=ov, rescore=rs)
            p.parent.mkdir(parents=True, exist_ok=True)
            # A stray point at another ef must not leak into the curve.
            pts = [{"ef": efs[0], "exact": False, "recall_at_10": efs[0] / 1000},
                   {"ef": 999, "exact": False, "recall_at_10": 0.0}]
            p.write_text(json.dumps({"collection": "bench6", "dataset": "sift1m",
                                     "points": pts, "oversampling": ov, "rescore": rs}))
        doc = rc.load_recall_points("lbl", "sift1m", "bench6")
        self.assertEqual([(p["ef"], p["recall_at_10"]) for p in doc["points"]],
                         [(32, 0.032), (64, 0.064), (128, 0.128), (256, 0.256), (512, 0.512)])
        # A row still joins its own file only.
        one = rc.load_recall_json("lbl", "sift1m", "bench6", 3.2, True)
        self.assertEqual([p["ef"] for p in one["points"]], [32, 999])
        self.assertEqual(rc.load_recall_points("lbl", "sift1m", "bench8"), {})


class BandwidthTests(unittest.TestCase):
    """The machine's bandwidth is recorded from the engine and shown once."""

    def test_banner_and_probe_parse(self):
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        b = prov.parse_bandwidth_banner(
            "  memory bandwidth       : 47.3 GB/s aggregate (24 threads) · "
            "25.1 GB/s single core (53% of bus)\n")
        self.assertEqual(b, {"aggregate_gbps": 47.3, "threads": 24,
                             "single_core_gbps": 25.1, "single_core_pct_of_bus": 53})
        p = prov.parse_bandwidth_probe(
            "cores                  : 24\nbandwidth aggregate    : 70.9 GB/s (24 threads)\n"
            "bandwidth single core  : 39.3 GB/s (55% of bus)\n")
        self.assertEqual(p["aggregate_gbps"], 70.9)
        self.assertEqual(p["single_core_pct_of_bus"], 55)
        self.assertIsNone(prov.parse_bandwidth_banner("no such line"))

    def test_startup_banner_preferred_over_probe(self):
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "server.log"
            log.write_text("strawmann 0.1\n  memory bandwidth       : 47.3 GB/s aggregate "
                           "(24 threads) · 25.1 GB/s single core (53% of bus)\n")
            b = prov.memory_bandwidth(server_log=log, binary=Path(d) / "absent")
        self.assertEqual(b["source"], "strawmann startup banner")
        self.assertEqual(b["aggregate_gbps"], 47.3)
        # No log and no binary: honestly nothing, not a guess.
        self.assertIsNone(prov.memory_bandwidth(server_log=None,
                                                binary=Path(d) / "absent"))


    def test_probe_runs_with_the_whole_machine_and_says_so(self):
        # Under `fullrun` the harness sits under `taskset -c <client cpus>`;
        # the probe must not inherit that, or the "machine" bandwidth is the
        # client cpuset's.
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"], seen["kw"] = cmd, kw
            return type("R", (), {"stdout": "cores                  : 24\n"
                                            "bandwidth aggregate    : 70.9 GB/s (24 threads)\n"
                                            "bandwidth single core  : 39.3 GB/s (55% of bus)\n",
                                  "stderr": ""})()

        # The affinity calls are faked: the test process is never re-pinned,
        # and the outcome does not depend on the machine (or container) it
        # runs in. `aff` is the pretend kernel state.
        ncpu = os.cpu_count()
        aff = {"cpus": {2, 3}, "fail": False, "sets": []}

        def fake_set(pid, cpus):
            aff["sets"].append(set(cpus))
            if aff["fail"]:
                raise OSError(22, "Invalid argument")
            aff["cpus"] = set(cpus)

        with tempfile.TemporaryDirectory() as d, mock.patch("subprocess.run", fake_run), \
                mock.patch("os.sched_getaffinity", lambda pid: set(aff["cpus"])), \
                mock.patch("os.sched_setaffinity", fake_set):
            binary = Path(d) / "strawmann"
            binary.write_text("")
            bw = prov.memory_bandwidth(server_log=None, binary=binary)
            self.assertEqual(seen["cmd"], [str(binary), "--probe"])
            # Widened to every CPU for the probe, restored to {2,3} after.
            self.assertEqual(aff["sets"], [set(range(ncpu)), {2, 3}])
            self.assertEqual(aff["cpus"], {2, 3})
            self.assertEqual(bw["cpuset"], f"0-{ncpu - 1}")
            self.assertNotIn("affinity_error", bw)
            self.assertEqual(bw["threads"], 24)
            self.assertEqual(bw["source"], "strawmann --probe at the label's first invocation")
            # A cpuset-limited container refuses the widening: the record
            # holds the affinity actually in effect and says why.
            aff["fail"] = True
            bw = prov.memory_bandwidth(server_log=None, binary=binary)
            self.assertEqual(bw["cpuset"], "2-3")
            self.assertIn("Invalid argument", bw["affinity_error"])
        # And the spelling of a real affinity, without touching it.
        self.assertRegex(prov.probe_cpuset(), r"^\d+(-\d+)?(,\d+(-\d+)?)*$")

    def test_a_later_invocation_keeps_the_labels_first_probe(self):
        """0927's record, labelled "at run start", was pass 1's W11 invocation:
        every invocation probed again and overwrote the one before."""
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        first = {"aggregate_gbps": 70.9, "measured_at": "2026-09-26T21:00:13Z",
                 "source": "strawmann --probe at the label's first invocation"}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(prov, "memory_bandwidth",
                                  side_effect=AssertionError("probed again")), \
                mock.patch.object(prov, "qdrant_build", return_value={}):
            (Path(d) / "run.json").write_text(json.dumps({"host": {"memory_bandwidth": first}}))
            out = prov.collect("qd-x", "http://localhost:1", None, "qdrant", results=Path(d))
        self.assertEqual(out["host"]["memory_bandwidth"], first)
        # With no earlier record, the probe is what fills it.
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"BENCH_CLIENT_CPUS": "0-1"}), \
                mock.patch.object(prov, "memory_bandwidth", return_value={"aggregate_gbps": 1.0}), \
                mock.patch.object(prov, "qdrant_build", return_value={}):
            out = prov.collect("qd-x", "http://localhost:1", None, "qdrant", results=Path(d))
        self.assertEqual(out["host"]["memory_bandwidth"], {"aggregate_gbps": 1.0})
        self.assertEqual(out["client_cpus_requested"], "0-1")

    def test_isa_build_from_banner_then_probe(self):
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        self.assertEqual(prov.parse_isa_build("  isa build              : avx512\n"), "avx512")
        self.assertIsNone(prov.parse_isa_build("no such line"))

    def test_the_banner_patterns_match_what_main_zig_prints(self):
        """A `dispatch tier` pattern outlived the line by months: each side was
        tested against its own copy of the text."""
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        src = (Path(__file__).resolve().parents[2] / "src/main.zig").read_text()
        printed = "\n".join(re.findall(r'w\.print\("(.*?)\\n"', src))
        printed += "\n" + "\n".join(re.findall(r'printBuildFacts\(w, "[^"]*", "([^"]*)"\)', src))
        # A `{d:.1}` or `{s}` stands for the value; the label is what is checked.
        printed = re.sub(r"\{[^}]*\}", "1", printed)
        printed = printed.replace("(u8xi8)", "(u8xi8) : true")
        names = [n for n in vars(prov) if n.endswith("_RE")]
        self.assertGreater(len(names), 5)
        for name in names:
            self.assertRegex(printed, getattr(prov, name), name)
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "server.log"
            log.write_text("strawmann 0.1\n  isa build              : avx2\n")
            binary = Path(d) / "strawmann"
            binary.write_text("")
            calls = []

            def fake_run(cmd, **kw):
                calls.append(cmd)
                return type("R", (), {"stdout": "isa build              : baseline\n", "stderr": ""})()

            with mock.patch("subprocess.run", fake_run):
                # The banner wins and the probe is not run.
                self.assertEqual(prov.isa_build(server_log=log, binary=binary), "avx2")
                self.assertEqual(calls, [])
                # No banner: ask the binary that served.
                self.assertEqual(prov.isa_build(server_log=Path(d) / "absent", binary=binary),
                                 "baseline")
                self.assertEqual(calls, [[str(binary), "--probe"]])
                # Nothing to ask: unknown, not "native".
                self.assertIsNone(prov.isa_build(server_log=None, binary=Path(d) / "absent"))
                # A binary `memory_bandwidth` already probed is not probed twice.
                prov._PROBE_TEXT[str(binary)] = "isa build              : avx512\n"
                self.assertEqual(prov.isa_build(server_log=None, binary=binary), "avx512")
                self.assertEqual(len(calls), 1)


class ProvenanceTests(unittest.TestCase):
    def test_probe_asks_the_serving_image_not_the_path(self):
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        # With a pid the binary was hashed through /proc; the probe goes there
        # too, so a rebuilt zig-out/bin/strawmann cannot answer for the server.
        build = {"binary": "/x/zig-out/bin/strawmann", "binary_source": "/proc/4242/exe",
                 "binary_sha256": "abcd"}
        self.assertEqual(prov.probe_path_of(build), Path("/proc/4242/exe"))
        # No pid: the default path is all there is, and the record says so.
        build = {"binary": "/x/zig-out/bin/strawmann",
                 "binary_source": "zig-out/bin/strawmann (default build path; no engine pid)"}
        self.assertEqual(prov.probe_path_of(build), Path("/x/zig-out/bin/strawmann"))
        self.assertIsNone(prov.probe_path_of({"binary": None, "binary_source": "x"}))

    def test_collect_reads_the_server_log_from_the_results_dir(self):
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        seen = {}

        def fake_bw(server_log=None, binary=None):
            seen["log"] = server_log
            return

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(prov, "memory_bandwidth", fake_bw), \
                mock.patch.object(prov, "qdrant_build", lambda pid: {}), \
                mock.patch.object(prov, "strawmann_build", lambda pid: {}):
            prov.collect("arm-rep1", "http://l", None, "strawmann", results=Path(d) / "out")
            self.assertEqual(seen["log"], Path(d) / "out/server.log")
            # RESULTS_DIR is how isa_sweep / qdrant_ab redirect a run.
            with mock.patch.dict(os.environ, {"RESULTS_DIR": str(Path(d) / "env")}):
                prov.collect("arm-rep1", "http://l", None, "strawmann")
            self.assertEqual(seen["log"], Path(d) / "env/server.log")


class IsaSweepTests(unittest.TestCase):
    def test_table_survives_a_single_rep_row(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            isa = importlib.reload(importlib.import_module("isa_sweep"))
            for name, rows in (("baseline-rep1", {"W3": 100.0, "W13": 50.0}),
                               ("baseline-rep2", {"W13": 52.0}),
                               ("avx2-rep1", {"W3": 110.0, "W13": 51.0})):
                d = isa.RESULTS / name
                d.mkdir(parents=True)
                (d / "rows.json").write_text(json.dumps(
                    [{"id": k, "qps": v, "status": "ok"} for k, v in rows.items()]))
            args = type("A", (), {"rows": ["W3", "W13"], "vs": "baseline", "arms": None})()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = isa.cmd_table(args)   # W3 has one rep per arm: no spread to report
            self.assertEqual(rc, 0)
            self.assertIn("W3         n/a", buf.getvalue())
            self.assertIn("W13", buf.getvalue())
            # `--arms` limits the table; the base it is read against stays.
            args.arms = ["avx2"]
            with contextlib.redirect_stdout(io.StringIO()) as only:
                self.assertEqual(isa.cmd_table(args), 0)
            head = next(ln for ln in only.getvalue().splitlines() if ln.startswith("row "))
            self.assertEqual(head.split()[-1], "avx2")
            self.assertIn("1.10x", only.getvalue())


class GraphSeedProvenanceTests(unittest.TestCase):
    """The level seed reaches `run.json`, and an older log still parses.

    §8.7 asks for the seed as provenance, and until then no part of a run
    recorded which one was used.
    """

    GRAPH_LINE = ("index: graph checksum=abc123 nodes=1000000 unreachable=0 "
                  "in_degree_zero=0 unreachable_with_out_edges=0 seed=0x57ea3111\n")
    #: What the engine printed before the seed was on the line.
    OLD_LINE = ("index: graph checksum=def456 nodes=1000 unreachable=2 "
                "in_degree_zero=1 unreachable_with_out_edges=0\n")

    def _record(self, log_text):
        import fullrun
        with tempfile.TemporaryDirectory() as d:
            label = "seed-arm"
            arm = Path(d) / label
            arm.mkdir()
            (arm / "server.log").write_text(log_text)
            (arm / "run.json").write_text(json.dumps({"label": label}))
            with fullrun_patch(RESULTS=Path(d)), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                fullrun.record_graph_quality(label, "sift1m")
            return json.loads((arm / "run.json").read_text()), out.getvalue()

    def test_seed_is_carried_into_the_run_record(self):
        doc, printed = self._record(self.GRAPH_LINE)
        self.assertEqual(doc["graph_builds"][0]["seed"], "57ea3111")
        # Hex, not an int: the seed is an identity, and 1475248401 is not the
        # number anyone configured.
        self.assertIsInstance(doc["graph_builds"][0]["seed"], str)
        self.assertIn("seed 0x57ea3111", printed)

    def test_a_log_without_a_seed_still_loads(self):
        # The field is optional so an arm measured before this existed reads as
        # "not recorded" rather than failing to parse and losing the rest.
        doc, printed = self._record(self.OLD_LINE)
        self.assertEqual(doc["graph_builds"][0]["nodes"], 1000)
        self.assertNotIn("seed", doc["graph_builds"][0])
        self.assertIn("seed not recorded", printed)

    def test_two_seeds_in_one_arm_are_called_out(self):
        # No current path builds two collections at different seeds, and if one
        # ever does their recall curves are not comparable.
        doc, printed = self._record(self.GRAPH_LINE + self.GRAPH_LINE.replace(
            "seed=0x57ea3111", "seed=0x1"))
        self.assertEqual(len(doc["graph_builds"]), 2)
        self.assertIn("2 DIFFERENT SEEDS", printed)


class FoldAgreementTests(unittest.TestCase):
    """What `aggregate.fold` must refuse rather than median."""

    @staticmethod
    def _row(qps, **kw):
        return {"id": "W11", "status": "ok", "latency": {}, "qps": qps, **kw}

    def test_a_duplicate_in_one_pass_cannot_stand_in_for_a_missing_pass(self):
        agg = importlib.import_module("aggregate")
        rows, _, notes = agg.fold([[self._row(100), self._row(110)], []])
        self.assertFalse(rows)
        self.assertIn("duplicate", notes[0])

    def test_a_missing_gate_cannot_inherit_another_pass_verdict(self):
        agg = importlib.import_module("aggregate")
        rows, _, _ = agg.fold([[self._row(100, gate="pass")], [self._row(110)]])
        self.assertEqual(rows[0]["gate"], "FAIL")
        self.assertEqual(rows[0]["gate_failures"], [2])

    def test_passes_that_count_different_qps_are_not_folded(self):
        """W11's whole search ("") and its write window are two numbers;
        the fold medianed them under pass 1's basis, past the refusals
        `compare.py` and `regression.py` apply to a pair."""
        agg = importlib.import_module("aggregate")
        rows, rsd, notes = agg.fold([[self._row(112.0, qps_basis="")],
                                     [self._row(60.0, qps_basis="write-window")],
                                     [self._row(108.0, qps_basis="")]])
        self.assertEqual(rows, [])
        self.assertNotIn("W11", rsd)
        self.assertTrue(any("qps_basis disagrees" in n for n in notes), notes)
        # Absent and empty are the same basis, the one rows had before the key.
        rows, _rsd, _notes = agg.fold([[self._row(112.0)], [self._row(110.0, qps_basis="")]])
        self.assertEqual(len(rows), 1)

    def test_passes_from_another_binary_or_harness_are_not_folded(self):
        """A pass re-run on a rebuilt binary was medianed with the others and
        published under pass 1's `engine_binary`."""
        agg = importlib.import_module("aggregate")
        for key, odd in (("engine_binary", "2222"), ("harness_hash", "h2"),
                         ("session", "other"), ("load_mode", "open-loop"),
                         ("isa_build", "avx2")):
            base = {"engine_build": "abc", "engine_binary": "1111",
                    "isa_build": "avx512", "harness_hash": "h1"}
            rows, rsd, notes = agg.fold([[self._row(100.0, **base)],
                                         [self._row(101.0, **{**base, key: odd})],
                                         [self._row(99.0, **base)]])
            self.assertEqual(rows, [], key)
            self.assertNotIn("W11", rsd)
            self.assertTrue(any(f"{key} differs" in n for n in notes), notes)
        # One binary under two commit labels is one build (`commit_label_only`).
        same = {"engine_binary": "1111", "harness_hash": "h1"}
        rows, _rsd, _notes = agg.fold([[self._row(100.0, engine_build="abc", **same)],
                                       [self._row(101.0, engine_build="def", **same)]])
        self.assertEqual(len(rows), 1)

    def test_a_contaminated_fold_writes_no_floor(self):
        """One dirty W6 pass set the floor's W6 spread, and
        `widest_per_configuration` gave clean W6-ef128 the same +-64% band."""
        agg = importlib.import_module("aggregate")
        def row(wid, qps, foreign=""):
            return {"id": wid, "status": "ok", "latency": {}, "qps": qps, "foreign": foreign}
        rows, rsd, _notes = agg.fold([
            [row("W6", 1000.0), row("W6-ef128", 900.0)],
            [row("W6", 600.0, foreign="cargo 2.1 cores"), row("W6-ef128", 905.0)],
            [row("W6", 1010.0), row("W6-ef128", 898.0)]])
        self.assertNotIn("W6", rsd)
        self.assertIn("W6-ef128", rsd)
        # The row itself still carries its passes' spread and the flag.
        w6 = next(r for r in rows if r["id"] == "W6")
        self.assertIsNotNone(w6["rep_rsd"])
        self.assertIn("cargo", w6["foreign"])

    def test_an_even_fold_takes_notes_from_the_pass_nearest_the_median(self):
        """An even number of passes medians to a midpoint no pass read, so the
        exact match found nothing and pass 1's notes stayed beside the qps."""
        agg = importlib.import_module("aggregate")
        rows, _rsd, _notes = agg.fold([
            [self._row(112.0, notes="(112 over the whole search)")],
            [self._row(100.0, notes="(100 over the whole search)")],
            [self._row(108.0, notes="(108 over the whole search)")],
            [self._row(107.0, notes="(107 over the whole search)")]])
        self.assertEqual(rows[0]["qps"], 107.5)
        self.assertIn(rows[0]["notes"], ("(108 over the whole search)",
                                         "(107 over the whole search)"))
