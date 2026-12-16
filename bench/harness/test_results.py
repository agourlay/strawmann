#!/usr/bin/env python3
"""Unit tests: the sweeps, the noise floor, the §8 sink and what they record."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

from harness_fixtures import _reload, _row, _sweep, fullrun_patch, good_stamp, workloads_patch

from workloads import stamp_hash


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


class NoiseTests(unittest.TestCase):
    def test_one_definition(self):
        reg = _reload(Path(tempfile.gettempdir()))["regression"]
        self.assertAlmostEqual(reg.noise_band(0.011), 0.033)
        self.assertAlmostEqual(reg.noise_band(0.001), 0.02)   # floored
        self.assertAlmostEqual(reg.noise_band(0.011, arms=2), 3 * 2 ** 0.5 * 0.011)

    def _rep(self, root: Path, name: str, rows: list[dict], stamp: dict | None = "default"):
        d = root / "bench/results" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "rows.json").write_text(json.dumps(rows))
        if stamp is not None:
            (d / "run.json").write_text(json.dumps(
                {"harness": good_stamp() if stamp == "default" else stamp}))
        return d

    def test_a_folded_floor_carries_the_stamp_its_readers_look_for(self):
        """`aggregate.py` writes the one floor measured on *this* binary.

        It wrote `rsd` and `reps` and nothing else, so a floor folded from a
        run's own repetitions could not say which harness configuration's
        spread it was, and `report.noise_provenance` fell to its "carries no
        harness stamp" branch — the generic caveat instead of the specific one.
        That is the gap the floor had until it was re-derived, in
        the one path that would have put it straight back.
        """
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            rows = lambda q: [_row("W3", q), _row("W4", q * 2)]
            for i, q in enumerate((100.0, 110.0, 105.0), start=1):
                self._rep(root, f"lbl-rep{i}", rows(q))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            floor = json.loads((root / "bench/results/lbl/noise.json").read_text())
            self.assertEqual(floor["harness_hash"], stamp_hash(good_stamp()))
            self.assertEqual(floor["n_dirs"], 3)
            self.assertEqual(floor["measured_on"], "2026-01-01")
            self.assertIn("W3", floor["rsd"])

    def test_a_folded_readback_is_labelled_as_the_fold_and_names_its_pass(self):
        """1102's folded `collections.json` read `"label": "qd-sift-perf-1102-rep1"`
        under the folded label, with nothing saying it was one pass of three."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i in (1, 2, 3):
                self._rep(root, f"lbl-rep{i}", [_row("W3", 1000.0 + i)])
                (root / f"bench/results/lbl-rep{i}/collections.json").write_text(json.dumps(
                    {"label": f"lbl-rep{i}", "engine": "qdrant", "collections": []}))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            doc = json.loads((root / "bench/results/lbl/collections.json").read_text())
            self.assertEqual(doc["label"], "lbl")
            self.assertEqual(doc["readback_of"], "lbl-rep1")
            self.assertEqual(doc["engine"], "qdrant")

    def test_a_monotone_slide_is_folded_as_drift_and_not_as_spread(self):
        """`rep_rsd` describes passes as draws from one distribution; a slide
        in one direction is not that.

        strawmANN's W10-ef128 on dbpedia-openai-1m read 3,662, 3,001, 2,764
        qps in a single run at a constant clock and a constant instruction
        count per query. Folded as `rsd 14.8%` it produced a ±63% parity band
        and the report called a real 1.18x difference "no measured
        difference".
        """
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            # W3 slides one way; W4 wobbles by more in total but not monotonically.
            for i, (slide, wobble) in enumerate(
                    ((3662.0, 3555.0), (3001.0, 3502.0), (2764.0, 3512.0)), start=1):
                self._rep(root, f"lbl-rep{i}", [_row("W3", slide), _row("W4", wobble)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            rows = {r["id"]: r for r in
                    json.loads((root / "bench/results/lbl/rows.json").read_text())}
            self.assertAlmostEqual(rows["W3"]["rep_drift"], -0.2452, places=3)
            # Not every spread is a trend: the wobbling row carries none.
            self.assertIsNone(rows["W4"].get("rep_drift"))
            # Nor is every trend a drift. Three exchangeable draws sort
            # themselves one time in three, so a couple of percent in one
            # direction is ordering luck and must not refuse a ratio.
            agg2 = importlib.reload(importlib.import_module("aggregate"))
            self.assertIsNone(agg2._rep_drift([1000.0, 1010.0, 1020.0]))
            self.assertIsNotNone(agg2._rep_drift([1000.0, 900.0, 800.0]))
            # And the median is still published either way.
            self.assertEqual(rows["W3"]["qps"], 3001.0)

    def test_one_pass_apart_is_an_outlier_and_not_drift_or_spread(self):
        """laion 1003: Qdrant's W6-ef512 (1,858, 1,870, 1,464) was banded at
        +/-40% and called parity, and strawmANN's W12-sel1-ef256 (4,401,
        7,076, 7,305) was called a +66% trend. Each is two passes that agree
        and one that does not."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (low, sel) in enumerate(
                    ((1858.0, 4401.0), (1870.0, 7076.0), (1464.0, 7305.0)), start=1):
                self._rep(root, f"lbl-rep{i}", [_row("W6", low), _row("W12", sel)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            rows = {r["id"]: r for r in
                    json.loads((root / "bench/results/lbl/rows.json").read_text())}
            self.assertEqual(rows["W6"]["rep_outlier"]["pass"], 3)
            self.assertAlmostEqual(rows["W6"]["rep_outlier"]["move"], -0.2146, places=3)
            self.assertEqual(rows["W12"]["rep_outlier"]["pass"], 1)
            # One or the other: the monotone row is not also called drift.
            self.assertIsNone(rows["W12"].get("rep_drift"))
            self.assertIn("W6: pass 3 read -21% against two passes that agree",
                          out.getvalue())
        # A real slide has no two passes within half of DRIFT_MIN, so it stays
        # drift; a steady row and a couple of percent are neither.
        self.assertIsNone(agg._rep_outlier([3662.0, 3001.0, 2764.0]))
        self.assertIsNotNone(agg._rep_drift([3662.0, 3001.0, 2764.0]))
        self.assertIsNone(agg._rep_outlier([10800.0, 10710.0, 10821.0]))
        self.assertIsNone(agg._rep_outlier([314.0, 311.0, 294.0]))
        self.assertIsNone(agg._rep_outlier([1000.0, 1000.0]))

    def test_an_outlier_line_says_whether_the_odd_pass_did_the_same_work(self):
        """laion 1102's Qdrant W12-sel10-ef64 read -34% on pass 2 at 6.73M
        against 6.71M instructions per query and +51% cycles; the line said
        only "-34%"."""
        import importlib
        agg = importlib.import_module("aggregate")

        def row(instr, cycles, dram):
            return {"n_queries": 1000, "perf_instructions": instr * 1000,
                    "perf_cycles": cycles * 1000, "perf_dram_fills": dram * 1000}
        same = [row(6.71e6, 3.27e6, 22800), row(6.73e6, 4.93e6, 35600),
                row(6.71e6, 3.27e6, 22800)]
        note = agg._counter_note(same, 1)
        self.assertIn("instructions/query +0%", note)
        self.assertIn("cycles/query +51%", note)
        self.assertIn("the same work ran at another speed", note)
        more = [row(6.7e6, 3.3e6, 1), row(9.4e6, 4.6e6, 1), row(6.7e6, 3.3e6, 1)]
        self.assertIn("a different amount of work", agg._counter_note(more, 1))
        # No counters, no claim.
        self.assertEqual(agg._counter_note([{"n_queries": 1}] * 3, 1), "")

    def test_the_floored_flag_follows_the_folded_time(self):
        """h-and-m 0929's Qdrant W0-upload kept pass 1's `floored` (3.01 s)
        beside a folded 4.01 s, and the report daggered it."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (wait, floored) in enumerate(((3.01, True), (4.01, False), (4.02, False)),
                                                start=1):
                self._rep(root, f"lbl-rep{i}", [_row("W0-upload", 100.0, index_wait_s=wait,
                                                     time_to_green_floored=floored)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            row = json.loads((root / "bench/results/lbl/rows.json").read_text())[0]
            self.assertEqual(row["index_wait_s"], 4.01)
            self.assertFalse(row["time_to_green_floored"])

    def test_folded_notes_come_from_the_median_pass(self):
        """dbpedia 1110's strawmANN W11 kept pass 1's "(112 over the whole
        search)" beside pass 3's folded 108."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (qps, seen) in enumerate(((127.6, 112), (122.0, 107), (123.3, 108)),
                                            start=1):
                self._rep(root, f"lbl-rep{i}", [_row(
                    "W11", qps, notes=f"concurrent append ({seen} over the whole search)")])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            row = json.loads((root / "bench/results/lbl/rows.json").read_text())[0]
            self.assertEqual(row["qps"], 123.3)
            self.assertIn("108 over the whole search", row["notes"])

    def test_a_folded_sweep_carries_the_matched_count_range(self):
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            reps = []
            for i, n in enumerate((19941, 20193, 20050), start=1):
                d = root / f"bench/results/lbl-rep{i}"
                d.mkdir(parents=True)
                (d / "recall.sift1m.bench12.sel10.json").write_text(json.dumps(
                    {"points": [{"ef": 128, "recall_at_10": 0.99, "n_matching": n}]}))
                reps.append(f"lbl-rep{i}")
            dest = root / "bench/results/lbl"
            dest.mkdir(parents=True)
            agg.fold_recall(dest, reps, [])
            pt = json.loads((dest / "recall.sift1m.bench12.sel10.json").read_text())["points"][0]
            self.assertEqual(pt["n_matching_range"], [19941, 20193])
            doc = json.loads((dest / "recall.sift1m.bench12.sel10.json").read_text())
            # The fold's, not pass 1's (1102 read `-rep1` over medianed points).
            self.assertEqual(doc["label"], "lbl")
            self.assertEqual(doc["folded_from"], reps)

    def test_a_ground_truth_defect_in_one_pass_survives_the_fold(self):
        """`impossible_scores` was medianed and `unknown_ids` was pass 1's, so
        a defect seen in one pass of three folded to 0 and the sweep joined."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            import recall
            reps = []
            for i, (imp, unk) in enumerate(((0, 0), (0, 2), (3, 0)), start=1):
                d = root / f"bench/results/lbl-rep{i}"
                d.mkdir(parents=True)
                (d / "recall.sift1m.bench2.json").write_text(json.dumps(
                    {"collection": "bench2", "dataset": "sift1m",
                     "oversampling": None, "rescore": None,
                     "points": [{"ef": 128, "recall_at_10": 0.99,
                                 "impossible_scores": imp, "unknown_ids": unk}]}))
                reps.append(f"lbl-rep{i}")
            dest = root / "bench/results/lbl"
            dest.mkdir(parents=True)
            agg.fold_recall(dest, reps, [])
            pt = json.loads((dest / "recall.sift1m.bench2.json").read_text())["points"][0]
            self.assertEqual((pt["impossible_scores"], pt["unknown_ids"]), (3, 2))
            self.assertEqual(recall.load_recall_json("lbl", "sift1m", "bench2"), {})

    def test_a_folded_label_carries_w15s_recall(self):
        """`--reps 3` publishes the fold, and the sink refuses a row with a qps
        and no recall: W15's recall has to reach the folded label."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            import recall
            reps = []
            for i, (r, ndcg) in enumerate(((1.0, 0.68), (1.0, 0.70), (0.99, 0.69)), start=1):
                lbl = f"lbl-rep{i}"
                variants = {"k1.2-b0.75": {"k1": 1.2, "b": 0.75, "parity": None, "limit": 10,
                                           "recall": r, "semantic": {"ndcg_at_10": ndcg,
                                                                     "mrr_at_10": 0.6}}}
                if i < 3:
                    variants["k1.2-b0"] = {"k1": 1.2, "b": 0.0, "parity": None, "limit": 10,
                                           "recall": 1.0}
                p = recall.text_recall_path(lbl)
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({"dataset": "scifact", "variants": variants}))
                reps.append(lbl)
            dest = root / "bench/results/lbl"
            dest.mkdir(parents=True)
            notes = []
            agg.fold_text_recall(dest, reps, notes)
            got = recall.load_text_recall("lbl", "scifact", "W15-sat")
            self.assertEqual(got, {"recall_at_10": 1.0, "ndcg_at_10": 0.69, "mrr_at_10": 0.6})
            # Measured in two passes of three: no recall rather than two passes'.
            self.assertIsNone(recall.load_text_recall("lbl", "scifact", "W15-b0"))
            self.assertTrue(any("k1.2-b0: measured in 2 of 3" in n for n in notes), notes)
            self.assertTrue(any("differs across passes" in n for n in notes), notes)

    def test_the_text_recall_fold_medians_exact_order_and_says_its_spread(self):
        """The fold kept pass 1's exact order (291 of 291, 292, 290 on 1014),
        and nDCG@10 moving in the fourth decimal went unsaid."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            import recall
            reps = []
            for i, (order, ndcg) in enumerate(((291, 0.6641), (292, 0.6643), (290, 0.6641)),
                                              start=1):
                lbl = f"lbl-rep{i}"
                variants = {"k1.2-b0": {"k1": 1.2, "b": 0.0, "parity": None, "limit": 10,
                                        "recall": 1.0, "exact_order": order,
                                        "semantic": {"ndcg_at_10": ndcg, "mrr_at_10": 0.6}}}
                p = recall.text_recall_path(lbl)
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({"dataset": "scifact", "variants": variants}))
                reps.append(lbl)
            dest = root / "bench/results/lbl"
            dest.mkdir(parents=True)
            notes = []
            agg.fold_text_recall(dest, reps, notes)
            pt = json.loads((dest / recall.TEXT_RECALL_FILE).read_text())["variants"]["k1.2-b0"]
            self.assertEqual(pt["exact_order"], 291)
            self.assertEqual(pt["rep_exact_order"], [291, 292, 290])
            self.assertTrue(any("exact order differs across passes ([291, 292, 290])" in n
                                for n in notes), notes)
            self.assertTrue(any("nDCG@10 differs across passes" in n for n in notes), notes)

    def test_a_drift_that_moved_with_major_faults_names_paging(self):
        """dbpedia 0929's W11-steady drifted +24% beside major faults 182,555,
        90,262 and 0, and the note named no cause."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (q, mf) in enumerate(((782.0, 182555), (956.0, 90262), (967.0, 0)), start=1):
                self._rep(root, f"lbl-rep{i}", [_row("W11-steady", q, major_faults=mf),
                                               _row("W3", 1000.0 * i, major_faults=0)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            text = out.getvalue()
            self.assertIn("major faults 182,555 to 0 across them: the engine was paging", text)
            # A drift with no faults beside it names none.
            self.assertNotIn("W3: qps moved +200% monotonically across the 3 passes; that "
                             "spread is a trend, not noise, and a band built from it would "
                             "call a real change parity (major", text)

    def test_passes_that_disagree_on_huge_pages_are_named_beside_their_qps(self):
        """findings 62: dbpedia's W10 read 10,625 / 10,752 / 9,934, under
        `DRIFT_MIN` and not monotone, and the fold medians the huge-page
        fields, so a third pass mapped by smaller pages left no trace."""
        import importlib
        gib = 1 << 30
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (q, huge) in enumerate(((10625.0, 4 * gib), (10752.0, 4 * gib),
                                           (9934.0, gib)), start=1):
                self._rep(root, f"lbl-rep{i}", [
                    _row("W10-ef32", q, anon_huge_bytes=huge, file_pmd_bytes=0),
                    # Agreeing passes, all zeros, and a pass from before the
                    # fields were recorded each say nothing.
                    _row("W3", 1000.0, anon_huge_bytes=4 * gib, file_pmd_bytes=0),
                    _row("W4", 900.0, anon_huge_bytes=0, file_pmd_bytes=0),
                    _row("W9", 13.0, **({"anon_huge_bytes": 4 * gib} if i > 1 else {}))])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            text = out.getvalue()
            self.assertIn("W10-ef32: huge pages differ across the 3 passes "
                          "(AnonHugePages 4.0 GiB, 4.0 GiB, 1.0 GiB) beside qps "
                          "10,625, 10,752, 9,934", text)
            for wid in ("W3", "W4", "W9"):
                self.assertNotIn(f"{wid}: huge pages", text)

    def test_an_outlier_note_names_the_pass_state_that_moved_with_it(self):
        """laion 1111's W11 note named no faults, though the slow passes had
        four times the normal one's."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (q, mf, rq) in enumerate(((1000.0, 1000.0, 5.0), (1010.0, 1020.0, 5.1),
                                             (800.0, 4000.0, 5.0)), start=1):
                self._rep(root, f"lbl-rep{i}", [_row("W11", q, major_faults=mf,
                                                     runqueue_wait_s=rq)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            text = out.getvalue()
            self.assertIn("W11: pass 3 read", text)
            self.assertIn("(major faults 1,000, 1,020, 4,000)", text)
            # Run-queue wait within the spread is not named.
            self.assertNotIn("run-queue wait", text)

    def test_passes_that_disagree_on_memory_are_named_beside_their_qps(self):
        """findings 62: dbpedia 1110's fast first pass was the one under
        memory pressure, which a median of the memory fields would hide."""
        import importlib
        gib = 1 << 30
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (q, avail) in enumerate(((10617.0, 20 * gib), (10029.0, 40 * gib),
                                            (10087.0, 41 * gib)), start=1):
                self._rep(root, f"lbl-rep{i}", [
                    _row("W10-ef32", q, mem_available_bytes=avail, swap_used_bytes=gib,
                         engine_swap_bytes=0),
                    # Passes that agree within the spread say nothing.
                    _row("W3", 1000.0, mem_available_bytes=40 * gib + i),
                    # Host swap grows over a night whatever the engine does
                    # (dbpedia 1130: 110 notes), so it names nothing.
                    _row("W4", 3000.0, swap_used_bytes=i * gib),
                    # An upload has no qps for memory to explain (laion 1130).
                    _row("W7-upload", None, rss_file_bytes=i * gib)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            text = out.getvalue()
            self.assertIn("W10-ef32: memory differs across the 3 passes (MemAvailable "
                          "20.0 GiB, 40.0 GiB, 41.0 GiB) beside qps 10,617, 10,029, 10,087",
                          text)
            self.assertNotIn("W3: memory", text)
            self.assertNotIn("W4: memory", text)
            self.assertNotIn("W7-upload: memory", text)

    def test_a_pass_ends_at_the_last_file_it_wrote(self):
        """The recall sweep and text-relevance runs come after the last row
        starts; `ended` is what the estimate prices a pass to."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            rep = root / "bench/results/lbl-rep1"
            rep.mkdir(parents=True)
            (rep / "run.json").write_text(json.dumps({"started": "2026-11-30T17:00:00Z"}))
            late = rep / "text-recall.json"
            late.write_text("{}")
            when = 1_796_058_000   # 2026-11-30T17:00:00Z, plus 10 minutes below
            os.utime(rep / "run.json", (when, when))
            os.utime(late, (when + 600, when + 600))
            spans = agg.pass_spans(["lbl-rep1", "lbl-rep2"], [
                [{"id": "W15", "when": "2026-11-30T17:02:00Z"}], []])
            self.assertEqual(spans[0]["ended"], "2026-11-30T17:10:00Z")
            self.assertEqual(spans[0]["last_row"], "2026-11-30T17:02:00Z")
            # A pass with nothing on disk has no end to read.
            self.assertIsNone(spans[1]["ended"])

    def test_a_pass_whose_file_pages_were_reclaimed_is_named(self):
        """h-and-m 1116: pass 1 ran W4 13% faster with 186 MiB of the engine's
        file pages gone and nothing else in memory moved."""
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, (q, rss) in enumerate(((5202.0, 891_785_216), (4603.0, 1_086_128_128),
                                          (4621.0, 1_086_136_320)), start=1):
                self._rep(root, f"lbl-rep{i}", [
                    _row("W4", q, rss_file_bytes=rss),
                    _row("W3", 1290.0, rss_file_bytes=1_086_128_128 - i)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(agg.main(["aggregate.py", "lbl",
                                           "lbl-rep1", "lbl-rep2", "lbl-rep3"]), 0)
            text = out.getvalue()
            self.assertIn("W4: memory differs across the 3 passes (engine file RSS", text)
            self.assertNotIn("W3: memory", text)

    def test_a_folded_floor_says_mixed_when_the_passes_disagree(self):
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for i, q in enumerate((100.0, 110.0, 105.0), start=1):
                self._rep(root, f"lbl-rep{i}", [_row("W3", q)],
                          stamp=good_stamp(metric="Cosine") if i == 3 else "default")
            with contextlib.redirect_stdout(io.StringIO()):
                agg.main(["aggregate.py", "lbl", "lbl-rep1", "lbl-rep2", "lbl-rep3"])
            floor = json.loads((root / "bench/results/lbl/noise.json").read_text())
            self.assertEqual(floor["harness_hash"], "mixed")

    def test_measure_noise_accepts_label_rep_dirs_and_stamps_the_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = _reload(root)["regression"]
            for i in range(1, 4):
                self._rep(root, f"qd-rep{i}", [_row("W3", 1000 + i)])
            self._rep(root, "other-label", [_row("W3", 5)])
            # `<label>-rep<n>` under a directory, and as the glob qdrant_ab prints.
            found = reg.rep_dirs(root / "bench/results")
            self.assertEqual([d.name for d in found], ["qd-rep1", "qd-rep2", "qd-rep3"])
            found = reg.rep_dirs(root / "bench/results/qd-rep*")
            self.assertEqual(len(found), 3)
            n = reg.measure_noise(found, "x")
            self.assertEqual(n.reps["W3"], 3)
            self.assertEqual(n.harness_hash, stamp_hash(good_stamp()))
            self.assertEqual(n.n_dirs, 3)
            # Reps under two harness stamps: the floor says so instead of picking one.
            self._rep(root, "qd-rep3", [_row("W3", 1003)], good_stamp(metric="Cosine"))
            self.assertEqual(reg.measure_noise(found, "x").harness_hash, "mixed")
            self.assertEqual(reg.floor_stamp_notes(reg.Noise({"W3": 0.01}, {}, "s", [], "mixed"),
                                                   ["qd-rep1"])[0][:34],
                             "noise floor was measured over repe")
            # And a floor stamped differently from the compared rows is noted.
            notes = reg.floor_stamp_notes(
                reg.Noise({"W3": 0.01}, {}, "s", [], stamp_hash(good_stamp(metric="Cosine"))),
                ["qd-rep1"])
            self.assertTrue(any("different harness stamp than qd-rep1" in x for x in notes), notes)
            self.assertEqual(reg.floor_stamp_notes(
                reg.Noise({"W3": 0.01}, {}, "s", [], stamp_hash(good_stamp())), ["qd-rep1"]), [])
            # `cmd_measure` writes the stamp into noise.json.
            import contextlib
            import io
            out = root / "noise.json"
            args = type("A", (), {"measure_noise": str(root / "bench/results/qd-rep*"),
                                  "out": str(out)})()
            with contextlib.redirect_stdout(io.StringIO()):
                reg.cmd_measure(args)
            self.assertIn("harness_hash", json.loads(out.read_text()))

    def test_contaminated_row_is_not_attributable_and_not_tallied(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = _reload(root)["regression"]
            self._rep(root, "old", [_row("A", 1000.0), _row("B", 1000.0)])
            # B halved under a compiler: not a regression of the candidate.
            self._rep(root, "new", [_row("A", 1040.0), _row("B", 500.0, foreign="rustc(100%)")])
            noise = root / "noise.json"
            noise.write_text(json.dumps({"rsd": {"A": 0.05, "B": 0.05}, "reps": {"A": 5, "B": 5},
                                         "source": "synthetic", "discarded": [],
                                         "arms": ["new", "old"]}))
            args = type("A", (), {"baseline": "old", "candidate": "new", "noise": str(noise)})()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = reg.cmd_compare(args)
            out = buf.getvalue()
            self.assertEqual(rc, 0, out)
            self.assertIn("0 regression(s)", out)
            self.assertIn("1 row(s) not attributable", out)
            b_line = next(ln for ln in out.splitlines() if ln.strip().startswith("B "))
            self.assertIn("not attributable: contaminated", b_line)
            self.assertNotIn("REGRESSION", b_line)
            # An unstamped floor against stamped rows is noted, not refused.
            self.assertIn("carries no harness stamp", out)
            self.assertIn("inconclusive", next(ln for ln in out.splitlines()
                                               if ln.strip().startswith("A ")))

    def test_an_open_loop_row_re_offered_at_another_rate_is_not_attributable(self):
        """`--rps-reference` sets an open-loop row's offered rate, and its qps is
        that rate rather than a capacity it reached, so two runs given different
        references differ by exactly the ratio of the references.

        Measured on a sift1m pair re-run against a reference of
        10,364 instead of 9,939 reported W4-sat50, W4-sat70 and W4-sat90 as
        `improvement (4.3%)` for *both* engines. The noise floor on those rows is
        0.00% — bfb delivers the pinned rate to three decimals — which is what
        makes the arithmetic exact and the verdict entirely an artefact of the
        instrument. Six green findings, none of them about either engine.
        """
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = _reload(root)["regression"]
            sat = {"load_mode": "open-loop"}
            self._rep(root, "old", [_row("W4-sat50", 4970.0, rps_target=4970, **sat),
                                    _row("W3", 1000.0)])
            self._rep(root, "new", [_row("W4-sat50", 5182.0, rps_target=5182, **sat),
                                    _row("W3", 1040.0)])
            noise = root / "noise.json"
            noise.write_text(json.dumps({"rsd": {"W4-sat50": 0.0, "W3": 0.05},
                                         "reps": {"W4-sat50": 3, "W3": 3},
                                         "source": "synthetic", "discarded": []}))
            args = type("A", (), {"baseline": "old", "candidate": "new",
                                  "noise": str(noise)})()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = reg.cmd_compare(args)
            out = buf.getvalue()
            self.assertEqual(rc, 0, out)
            self.assertIn("0 improvement(s)", out)
            self.assertIn("1 open-loop row(s) not attributable", out)
            line = next(x for x in out.splitlines() if x.strip().startswith("W4-sat50 "))
            self.assertIn("offered rate changed", line)
            self.assertNotIn("improvement", line)

    def test_compare_bands_a_change_with_both_runs_spread(self):
        """A baseline and a candidate are two noisy measurements, so the band is
        `noise_band(rsd, arms=2)`: at 1% rsd a 3.5% change is inside 4.2%, where
        the one-arm band (3%) called it an improvement."""
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = _reload(root)["regression"]
            self._rep(root, "old", [_row("W3", 1000.0)])
            self._rep(root, "new", [_row("W3", 1035.0)])
            noise = root / "noise.json"
            noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 3},
                                         "source": "synthetic", "discarded": [],
                                         "arms": ["new", "old"]}))
            args = type("A", (), {"baseline": "old", "candidate": "new",
                                  "noise": str(noise)})()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = reg.cmd_compare(args)
            out = buf.getvalue()
            self.assertEqual(rc, 0, out)
            self.assertIn("inconclusive (<4.2%)", out)
            self.assertIn("0 improvement(s)", out)

    def test_an_open_loop_row_at_the_same_rate_still_gets_a_verdict(self):
        """The exemption is the reference *moving*, not the row being open-loop:
        two runs at one offered rate are comparable, and a row that cannot ever
        be called a regression would be worse than the false improvement."""
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = _reload(root)["regression"]
            sat = {"load_mode": "open-loop", "rps_target": 4970}
            self._rep(root, "old", [_row("W4-sat50", 4970.0, **sat)])
            # The rate was offered and not served: bfb asked for 4,970 and the
            # engine returned 3,000, which is the failure this row exists for.
            self._rep(root, "new", [_row("W4-sat50", 3000.0, **sat)])
            noise = root / "noise.json"
            noise.write_text(json.dumps({"rsd": {"W4-sat50": 0.01},
                                         "reps": {"W4-sat50": 3},
                                         "source": "synthetic", "discarded": [],
                                         "arms": ["new", "old"]}))
            args = type("A", (), {"baseline": "old", "candidate": "new",
                                  "noise": str(noise)})()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = reg.cmd_compare(args)
            out = buf.getvalue()
            self.assertEqual(rc, 1, out)
            self.assertIn("1 regression(s)", out)
            self.assertNotIn("not attributable", out)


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
                mock.patch.object(prov, "memory_bandwidth", return_value={"aggregate_gbps": 1.0}), \
                mock.patch.object(prov, "qdrant_build", return_value={}):
            out = prov.collect("qd-x", "http://localhost:1", None, "qdrant", results=Path(d))
        self.assertEqual(out["host"]["memory_bandwidth"], {"aggregate_gbps": 1.0})

    def test_isa_build_from_banner_then_probe(self):
        prov = _reload(Path(tempfile.gettempdir()))["provenance"]
        self.assertEqual(prov.parse_isa_build("  isa build              : avx512\n"), "avx512")
        self.assertIsNone(prov.parse_isa_build("no such line"))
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
            args = type("A", (), {"rows": ["W3", "W13"], "vs": "baseline"})()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = isa.cmd_table(args)   # W3 has one rep per arm: no spread to report
            self.assertEqual(rc, 0)
            self.assertIn("W3         n/a", buf.getvalue())
            self.assertIn("W13", buf.getvalue())


class ResultsSinkTests(unittest.TestCase):
    """§8's gate on build identity: commit and Qdrant version, not only ISA."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        _reload(Path(self.tmp.name))
        self.res = importlib.reload(importlib.import_module("results"))

    def tearDown(self):
        self.tmp.cleanup()

    #: A fixture read by several tests and never mutated; `ClassVar` says so,
    #: since a mutable class attribute one test edits is a test that passes
    #: alone and fails in a suite.
    CONF: ClassVar[dict] = {"hash": "c1", "dataset": "sift1m", "metric": "Euclid", "dim": 128,
            "qdrant_version": "1.19.0", "strawmann_commit": "abcdef123456-dirty",
            "isa_build": "avx512", "tier_reached": "T1", "licenses_perf": True,
            "base_checksum": "7bf7", "query_checksum": "1eb6", "detail": ""}

    def test_migration_failure_closes_the_database(self):
        db = self.res.sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        with mock.patch.object(self.res.sqlite3, "connect", return_value=db), \
                mock.patch.object(self.res, "_migrate", side_effect=RuntimeError("migration")), \
                self.assertRaisesRegex(RuntimeError, "migration"):
            self.res.connect(":memory:")
        with self.assertRaises(self.res.sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_insert_perf_refuses_mismatched_commit_and_version(self):
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, self.CONF)
        good = {"workload": "W0", "engine": "strawmann", "dataset": "sift1m",
                "isa_build": "avx512", "env_hash": "e", "conformance_hash": "c1", "qps": 1.0,
                "strawmann_commit": "abcdef123456-dirty"}
        res.insert_perf(db, good)
        with self.assertRaisesRegex(res.RejectedRow, "strawmann commit 'abcdef123456'"):
            res.insert_perf(db, {**good, "strawmann_commit": "abcdef123456"})
        with self.assertRaisesRegex(res.RejectedRow, "no build identity"):
            res.insert_perf(db, {**good, "strawmann_commit": None})
        with self.assertRaisesRegex(res.RejectedRow, "Qdrant '1.18.0'"):
            res.insert_perf(db, {**good, "strawmann_commit": None, "qdrant_version": "1.18.0"})
        res.insert_perf(db, {**good, "strawmann_commit": None, "qdrant_version": "1.19.0",
                             "engine": "qdrant"})
        self.assertEqual(db.execute("SELECT count(*) FROM perf").fetchone()[0], 2)

    def test_a_row_with_no_tier_reached_ingests_as_unlicensed(self):
        """The differ writes `"tier_reached": null` when T0 fails; the column
        is NOT NULL, so the row crashed ingest instead of recording a refusal."""
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "tier_reached": None, "licenses_perf": False})
        self.assertEqual(db.execute("SELECT tier_reached, licenses_perf FROM conformance").fetchone(),
                         ("none", 0))
        with self.assertRaisesRegex(res.RejectedRow, "c1 reached none"):
            res.insert_perf(db, {"workload": "W0", "engine": "strawmann", "dataset": "sift1m",
                                 "isa_build": "avx512", "env_hash": "e", "conformance_hash": "c1",
                                 "qps": 1.0, "strawmann_commit": "abcdef123456-dirty"})

    def test_two_qdrant_builds_of_one_version_are_not_the_same_build(self):
        """0beaf512a, e5fa1f3ce and b4ebd966f all report `1.20.1-dev`, and a
        conformance row named Qdrant by that string alone, so one build's
        differ could license another build's perf rows. sha256 is the identity
        (§8.9)."""
        res = self.res
        new = res.qdrant_identity({"version": "1.20.1-dev", "binary_sha256": "8550a49c1f46a3ba"})
        old = res.qdrant_identity({"version": "1.20.1-dev", "binary_sha256": "f20f43946a15ed10"})
        self.assertEqual(new, "1.20.1-dev+sha256:8550a49c1f46a3ba")
        # A container names a release, and has no binary of its own here.
        self.assertEqual(res.qdrant_identity({"version": "1.19.0", "binary_sha256": None}), "1.19.0")
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "qdrant_version": new})
        good = {"workload": "W0", "engine": "qdrant", "dataset": "sift1m", "isa_build": "avx512",
                "env_hash": "e", "conformance_hash": "c1", "qps": 1.0, "strawmann_commit": None}
        with self.assertRaisesRegex(res.RejectedRow, "f20f43946a15ed10"):
            res.insert_perf(db, {**good, "qdrant_version": old})
        res.insert_perf(db, {**good, "qdrant_version": new})

    def test_a_conformance_row_from_before_the_sha_still_matches_by_version(self):
        """Every conformance.json recorded before the sha names Qdrant by version
        only; re-ingesting those runs must not refuse them."""
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "qdrant_version": "1.19.0"})
        res.insert_perf(db, {"workload": "W0", "engine": "qdrant", "dataset": "sift1m",
                             "isa_build": "avx512", "env_hash": "e", "conformance_hash": "c1",
                             "qps": 1.0, "strawmann_commit": None,
                             "qdrant_version": "1.19.0+sha256:8550a49c1f46a3ba"})

    def _label(self, name: str, meta: dict, conf: dict) -> Path:
        d = Path(self.tmp.name) / "bench/results" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "rows.json").write_text(json.dumps([_row("W0", 100.0, ef=None, collection="bench0")]))
        (d / "run.json").write_text(json.dumps(meta))
        (d / "conformance.json").write_text(json.dumps(conf))
        return d

    #: A strawmANN arm on sift1m with an ISA build and a commit: what the
    #: sink accepts, so a test can vary the rows alone.
    SIFT_META: ClassVar[dict] = {"dataset": {"name": "sift1m"}, "isa_build": "avx512",
                 "strawmann": {"commit": "abcdef123456", "dirty": True}}

    def _sift_label(self, name: str, rows: list[dict]) -> Path:
        """`_label` under `SIFT_META` and `CONF`, holding `rows`."""
        d = self._label(name, self.SIFT_META, self.CONF)
        (d / "rows.json").write_text(json.dumps(rows))
        return d

    def test_a_filtered_row_is_ingested_against_the_sweep_of_its_own_grade(self):
        """The sink has its own recall lookup, separate from
        `compare.recall_at`, and it keyed on (collection, quantization params)
        alone.

        So a filtered row asked for an *unfiltered* sweep of `bench12`, which
        is never written — only graded ones are — got nothing, and was refused
        for having no recall. Measured on sm-sift-perf-rel-0908: 22 rows
        recorded and 4 refused, of which both W12 grades were the feature
        working everywhere except the last join. The report was unaffected,
        because `compare.py` had the grade; two consumers, one of them wrong,
        is exactly the shape a test has to pin.
        """
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        d = self._sift_label("arm", [
            _row("W12-sel1", 2571.0, ef=128, collection="bench12"),
            _row("W12-sel10", 296.0, ef=128, collection="bench12")])
        # One sweep per grade, as `recall.py` writes them, and nothing under
        # the unfiltered name.
        for grade, recall in (("sel1", 1.0), ("sel10", 0.99)):
            (d / f"recall.sift1m.bench12.{grade}.json").write_text(json.dumps({
                "collection": "bench12", "dataset": "sift1m", "grade": grade,
                "oversampling": None, "rescore": None,
                "points": [{"ef": 128, "recall_at_10": recall, "recall_at_1": 1.0,
                            "n_matching": 2000, "returned": 100, "asked": 100}]}))
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = res.ingest_run(db, "arm", root)
        self.assertEqual(rc, 0, f"both grades should be licensed: {err.getvalue()}")
        got = dict(db.execute(
            "SELECT workload, recall_at_10 FROM perf WHERE workload LIKE 'W12%'"
        ).fetchall())
        self.assertEqual(got, {"W12-sel1": 1.0, "W12-sel10": 0.99},
                         "each grade joins its own sweep, not the other's")

    def test_the_sink_joins_recall_on_the_reports_key(self):
        """`recall_for` read the collection and `recall_joinable` off the row
        alone, while `compare.recall_key_of` falls back to §4's table for the
        collection and ANDs the table's joinability: a row with no
        `collection` was refused by the sink and joined by the report, and a
        row the table marks unjoinable was joined by the sink."""
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        w3 = _row("W3", 4000.0, ef=128)
        del w3["collection"]
        # W11 mutates bench2; the row says joinable, the table says not.
        w11 = _row("W11", 1200.0, ef=128, collection="bench2", recall_joinable=True)
        d = self._sift_label("arm", [w3, w11])
        (d / "recall.sift1m.bench2.json").write_text(json.dumps({
            "collection": "bench2", "dataset": "sift1m", "oversampling": None,
            "rescore": None, "points": [{"ef": 128, "recall_at_10": 0.98,
                                         "recall_at_1": 0.99}]}))
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            res.ingest_run(db, "arm", root)
        got = dict(db.execute("SELECT workload, recall_at_10 FROM perf").fetchall())
        self.assertEqual(got, {"W3": 0.98})
        self.assertIn("refused by design: W11 on bench2", err.getvalue())

    def test_a_w15_row_carries_its_variants_ndcg_into_the_sink(self):
        """`ndcg_at_10` has been a perf column since the schema, and nothing
        filled it: W15 on a judged corpus measures it beside recall@10."""
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        meta = {"dataset": {"name": "scifact"}, "isa_build": "avx512",
                "strawmann": {"commit": "abcdef123456", "dirty": True}}
        d = self._label("arm", meta, {**self.CONF, "dataset": "scifact"})
        (d / "rows.json").write_text(json.dumps([_row("W15-sat", 14280.0, ef=None,
                                                      collection="bench15")]))
        (d / "text_recall.json").write_text(json.dumps({"dataset": "scifact", "variants": {
            "k1.2-b0.75": {"k1": 1.2, "b": 0.75, "parity": None, "limit": 10, "recall": 1.0,
                           "semantic": {"ndcg_at_10": 0.6886, "mrr_at_10": 0.6503}}}}))
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(res.ingest_run(db, "arm", root), 0)
        self.assertEqual(db.execute("SELECT recall_at_10, ndcg_at_10 FROM perf "
                                    "WHERE workload = 'W15-sat'").fetchone(), (1.0, 0.6886))

    def test_ingest_names_every_refused_row_and_why(self):
        """The sink printed the first refusal per label and a hint to sweep the
        collection -- which for W11 is the collection the row had just mutated.
        It refused 2 + 3 rows and named two."""
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        self._sift_label("arm", [
            _row("W11-steady", 3000.0, collection="bench2", recall_joinable=False),
            _row("W11", 1200.0, collection="bench2", recall_joinable=False),
            _row("W12", 26.0, collection="bench12")])
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(res.ingest_run(db, "arm", root), 1)
        out = err.getvalue()
        for wid in ("W11-steady", "W11", "W12"):
            self.assertIn(f"refused {wid}: {wid}: QPS given without recall@10", out)
        self.assertIn("W11 on bench2", out)
        self.assertIn("W12 on bench12", out)
        self.assertIn("refused by design: W11-steady on bench2, W11 on bench2", out)
        # A mutating row is not among the ones whose sweep is "not on disk":
        # three nights named bench2's, which was there all along.
        self.assertIn("none is on disk for W12 on bench12.", out)
        self.assertNotIn("none is on disk for W11", out)
        # The headline names what the gate caught, W12, and neither W11 row,
        # which can never carry recall; and it says which label it is.
        headline = next(ln for ln in out.splitlines() if "REJECTED" in ln)
        self.assertTrue(headline.startswith("arm: REJECTED"))
        self.assertIn("W12", headline)
        self.assertNotIn("W11", headline)
        self.assertIn("mutate the collections they search", out)

    def test_ingest_prints_no_rejected_headline_for_by_design_refusals_alone(self):
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        self._sift_label("arm", [
            _row("W11", 1200.0, collection="bench2", recall_joinable=False)])
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            res.ingest_run(db, "arm", root)
        self.assertNotIn("REJECTED", err.getvalue())
        self.assertIn("refused by design: W11 on bench2 mutates the collection it searches", err.getvalue())

    def test_a_row_with_a_ratio_policy_is_no_caught_refusal(self):
        """The 1211 night headlined 15 feature rows as "the gate working" and
        sent readers after sweeps that cannot exist: they run without one by
        design, and their `ratio_policy` says so."""
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        self._sift_label("arm", [
            _row("W21", 800.0, collection="bench21",
                 ratio_policy="range filter over bfb's random values; no recall join"),
            _row("W12", 26.0, collection="bench12")])
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            res.ingest_run(db, "arm", root)
        out = err.getvalue()
        headline = next(ln for ln in out.splitlines() if "REJECTED" in ln)
        self.assertIn("W12", headline)
        self.assertNotIn("W21", headline)
        self.assertIn("no recall join by design: W21 on bench21 (range filter", out)
        self.assertIn("none is on disk for W12 on bench12.", out)
        self.assertNotIn("W21 on bench21.", out)
        self.assertNotIn("refused by design", out)

    def test_ingest_binds_the_row_to_the_conformance_build(self):
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        meta = self.SIFT_META
        self._label("arm", meta, self.CONF)
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(res.ingest_run(db, "arm", root), 0)
        self.assertEqual(db.execute("SELECT isa_build FROM perf").fetchall(), [("avx512",)])
        # Same rows under a conformance row from another commit: refused.
        self._label("arm2", meta, {**self.CONF, "hash": "c2", "strawmann_commit": "0000"})
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(res.ingest_run(db, "arm2", root), 1)
        self.assertIn("strawmann commit", err.getvalue())
        # A run.json without any build identity: refused, not filed as native.
        self._label("arm3", {"dataset": {"name": "sift1m"}, "isa_build": "avx512"}, self.CONF)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(res.ingest_run(db, "arm3", root), 1)
        self.assertIn("no build identity", err.getvalue())

    def test_migrate_keeps_the_index_and_db_path_is_root_relative(self):
        res = self.res
        # A pre-UNIQUE database: the rebuild renames, recreates and used to
        # leave the new table without `perf_by_workload`.
        db = res.sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        old = res.SCHEMA.split("CREATE TABLE IF NOT EXISTS perf")[0]
        old += """CREATE TABLE IF NOT EXISTS perf (
            id INTEGER PRIMARY KEY AUTOINCREMENT, workload TEXT NOT NULL, engine TEXT NOT NULL,
            dataset TEXT NOT NULL, isa_build TEXT NOT NULL, env_hash TEXT NOT NULL,
            conformance_hash TEXT NOT NULL REFERENCES conformance(hash), qps REAL, p50_us REAL,
            p95_us REAL, p99_us REAL, p999_us REAL, recall_at_1 REAL, recall_at_10 REAL,
            recall_at_100 REAL, mrde REAL, ndcg_at_10 REAL, effective_freq REAL,
            pct_of_roofline REAL, load_mode TEXT NOT NULL, notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE INDEX IF NOT EXISTS perf_by_workload ON perf(workload, engine, isa_build);"""
        db.executescript(old)
        # Sanity: the old table has the index and no UNIQUE.
        self.assertIn("perf_by_workload", {r[1] for r in db.execute("PRAGMA index_list(perf)")})
        res._migrate(db)
        names = {r[1] for r in db.execute("PRAGMA index_list(perf)")}
        self.assertIn("perf_by_workload", names, names)
        self.assertIn("measured_at", {r[1] for r in db.execute("PRAGMA table_info(perf)")})
        root = Path("/repo")
        self.assertEqual(res.db_path("bench/results.sqlite", root), "/repo/bench/results.sqlite")
        self.assertEqual(res.db_path("/abs/x.sqlite", root), "/abs/x.sqlite")
        self.assertEqual(res.db_path(":memory:", root), ":memory:")

    def test_ingest_does_not_default_the_isa_build_and_refuses_mixed_builds(self):
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        # No isa_build anywhere for a strawmann arm: unknown, and refused,
        # rather than filed as `native` (`native` is what the conformance row says).
        meta = {"dataset": {"name": "sift1m"}, "strawmann": {"commit": "abcdef123456", "dirty": True}}
        self._label("noisa", meta, {**self.CONF, "isa_build": "native"})
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(res.ingest_run(db, "noisa", root), 1)
        self.assertIn("ISA build 'None'", err.getvalue())
        # A Qdrant arm has no ISA build of its own; it files under the row that
        # licenses the pair, and is accepted.
        qmeta = {"dataset": {"name": "sift1m"}, "qdrant": {"version": "1.19.0"}}
        self._label("qd", qmeta, {**self.CONF, "isa_build": "native"})
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(res.ingest_run(db, "qd", root), 0)
        self.assertEqual(db.execute("SELECT isa_build FROM perf").fetchall(), [("native",)])
        # The row's own stamp wins over the label's.
        self._sift_label("stamped", [_row("W0", 100.0, ef=None, collection="bench0",
                                          isa_build="avx2")])
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(res.ingest_run(db, "stamped", root), 1)
        self.assertIn("ISA build 'avx2'", err.getvalue())
        # Rows from two builds in one file: refused whole, like STALE.
        self._sift_label("mixed", [
            _row("W0", 100.0, ef=None, collection="bench0", engine_binary="1111", isa_build="avx512"),
            _row("W3", 100.0, engine_binary="2222", isa_build="avx512")])
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(res.ingest_run(db, "mixed", root), 1)
        self.assertIn("2 different builds", err.getvalue())
        self.assertEqual(db.execute("SELECT count(*) FROM perf").fetchone()[0], 0)

    def test_compare_picks_the_latest_pair_by_time_not_by_isa_name(self):
        import contextlib
        import io
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "tier_reached": "T3", "licenses_comparative": True})
        base = {"workload": "W3", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
                "strawmann_commit": "abcdef123456-dirty", "recall_at_10": 0.98}
        # The pair is chosen by measurement time, explicitly, not by which row
        # the SELECT's `ORDER BY engine, isa_build, ...` happens to yield last.
        # The rows are put in with the ordering that used to matter scrambled:
        # a later `measured_at` on a smaller rowid, and the SELECT's ordering
        # keys equal otherwise.
        res.insert_perf(db, {**base, "engine": "strawmann", "isa_build": "avx512", "qps": 3000.0,
                             "measured_at": "2026-02-01T00:00:00Z"})
        res.insert_perf(db, {**base, "engine": "qdrant", "isa_build": "avx512", "qps": 1000.0,
                             "strawmann_commit": None, "qdrant_version": "1.19.0",
                             "measured_at": "2026-02-01T00:00:00Z"})
        res.insert_perf(db, {**base, "engine": "strawmann", "isa_build": "avx512", "qps": 6000.0,
                             "measured_at": "2026-01-01T00:00:00Z"})
        # Bypass the sink's ISA check to plant the alphabetically-last ISA
        # build's row: an old measurement filed under `zzz`.
        db.execute("UPDATE perf SET isa_build='zzz' WHERE qps=6000.0")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res.compare(db, "W3")
        # 3000/1000, the February pair; the January 6000 under `zzz` is older
        # whatever order the rows arrive in.
        self.assertIn("3.00x", buf.getvalue())

    def test_ingest_files_rows_under_the_engine_not_the_label(self):
        """`compare` pairs on "strawmann" and "qdrant", and the sink stored the
        label, so `sm-sift-perf-1109` against `qd-sift-perf-1109` never paired."""
        res = self.res
        root = Path(self.tmp.name)
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        for label, meta in (
                ("sm-sift-perf-1109", {"engine_comm": "strawmann", "isa_build": "avx512",
                                       "strawmann": {"commit": "abcdef123456", "dirty": True}}),
                ("qd-sift-perf-1109", {"engine_comm": "qdrant-dev-bfc0",
                                       "qdrant": {"version": "1.19.0"}})):
            self._label(label, {"dataset": {"name": "sift1m"}, **meta}, self.CONF)
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(res.ingest_run(db, label, root), 0)
        self.assertEqual(sorted(e for (e,) in db.execute("SELECT engine FROM perf")),
                         ["qdrant", "strawmann"])

    def test_compare_refuses_a_pair_below_the_recall_floor(self):
        """`compare.RECALL_FLOOR`: binary quantization at d=128 read 0.0273
        against 0.0265, equal within tolerance and both wrong."""
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "tier_reached": "T3", "licenses_comparative": True})
        base = {"workload": "W7", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
                "strawmann_commit": "abcdef123456-dirty", "measured_at": "2026-02-01T00:00:00Z"}
        res.insert_perf(db, {**base, "engine": "strawmann", "isa_build": "avx512",
                             "qps": 3000.0, "recall_at_10": 0.0273})
        res.insert_perf(db, {**base, "engine": "qdrant", "isa_build": "avx512", "qps": 1000.0,
                             "recall_at_10": 0.0265, "strawmann_commit": None,
                             "qdrant_version": "1.19.0"})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res.compare(db, "W7")
        self.assertIn("NOT COMPARABLE", buf.getvalue())
        self.assertNotIn("x qdrant", buf.getvalue())

    def test_compare_judges_equal_recall_by_compare_recall_tol(self):
        """The sink hard-coded 0.01 where `compare.RECALL_TOL` is the rule."""
        import compare
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "tier_reached": "T3", "licenses_comparative": True})
        base = {"workload": "W3", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
                "strawmann_commit": "abcdef123456-dirty", "measured_at": "2026-02-01T00:00:00Z"}
        res.insert_perf(db, {**base, "engine": "strawmann", "isa_build": "avx512",
                             "qps": 3000.0, "recall_at_10": 0.98})
        res.insert_perf(db, {**base, "engine": "qdrant", "isa_build": "avx512", "qps": 1000.0,
                             "recall_at_10": 0.95, "strawmann_commit": None,
                             "qdrant_version": "1.19.0"})
        for tol, comparable in ((0.01, False), (0.05, True)):
            buf = io.StringIO()
            with mock.patch.object(compare, "RECALL_TOL", tol), contextlib.redirect_stdout(buf):
                res.compare(db, "W3")
            self.assertEqual("3.00x qdrant" in buf.getvalue(), comparable, tol)

    def test_a_zero_qps_arm_is_refused_rather_than_divided_by(self):
        """A row that served nothing is not a measurement, and `qps` is only
        ever filtered for `None` on the way in."""
        import contextlib
        import io
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "tier_reached": "T3", "licenses_comparative": True})
        base = {"workload": "W3", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
                "strawmann_commit": "abcdef123456-dirty", "recall_at_10": 0.98,
                "measured_at": "2026-02-01T00:00:00Z"}
        res.insert_perf(db, {**base, "engine": "strawmann", "isa_build": "avx512", "qps": 3000.0})
        res.insert_perf(db, {**base, "engine": "qdrant", "isa_build": "avx512", "qps": 0.0,
                             "strawmann_commit": None, "qdrant_version": "1.19.0"})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res.compare(db, "W3")
        self.assertIn("NOT COMPARABLE", buf.getvalue())
        self.assertNotIn("x qdrant", buf.getvalue())

    def test_ingest_joins_w7_to_its_own_oversampling_sweep(self):
        """The sink joins a quantized row to a sweep at the row's params, not bench2's."""
        import contextlib
        import io
        res = self.res
        root = Path(self.tmp.name)
        d = self._sift_label("w7", [
            _row("W7", 500.0, ef=128, collection="bench7",
                 quantization_oversampling=4.0, quantization_rescore=True),
            _row("W6", 600.0, ef=128, collection="bench6",
                 quantization_oversampling=1.0, quantization_rescore=True)])
        # bench7 sweep recorded at oversampling 1 → must NOT join W7 (recall NULL);
        # bench6 sweep at 1 → joins W6.
        for coll, ovs, rec in (("bench7", 1.0, 0.5), ("bench6", 1.0, 0.9)):
            sw = _sweep(coll, "sift1m", rec)
            sw.update(oversampling=ovs, rescore=True)
            (d / f"recall.sift1m.{coll}.json").write_text(json.dumps(sw))
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            res.ingest_run(db, "w7", root)
        got = dict(db.execute("SELECT workload, recall_at_10 FROM perf").fetchall())
        self.assertEqual(got.get("W6"), 0.9)
        self.assertIsNone(got.get("W7"))
        # A bench7 sweep at oversampling 4 does join.
        sw = _sweep("bench7", "sift1m", 0.7)
        sw.update(oversampling=4.0, rescore=True)
        (d / "recall.sift1m.bench7.json").write_text(json.dumps(sw))
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            res.ingest_run(db, "w7", root)
        got = dict(db.execute("SELECT workload, recall_at_10 FROM perf").fetchall())
        self.assertEqual(got.get("W7"), 0.7)


if __name__ == "__main__":
    unittest.main()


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
