#!/usr/bin/env python3
"""Tests for features."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    _reload,
    fullrun_patch,
    workloads_patch,
)


class FeatureTableTests(unittest.TestCase):
    """Feature rows (decisions.md, 2026-12-11): Qdrant features beyond §4's
    table, each in its own collection on bfb's config path, and on no table
    or stamp until `FEATURES` names them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = os.environ.get("STRAWMANN_DATASET")
        self.addCleanup(lambda: os.environ.__setitem__("STRAWMANN_DATASET", saved)
                        if saved is not None else os.environ.pop("STRAWMANN_DATASET", None))
        self.m = _reload(Path(self.tmp.name))
        self.w = self.m["workloads"]
        self.w.use_dataset("sift1m")

    def features(self, *names: str):
        return workloads_patch(FEATURES=names)

    def test_feature_identity_tracks_uploaded_points_and_random_queries(self):
        with self.features("multivector"):
            before = self.w.harness_stamp()
            self.assertEqual(before["query_source"]["W20"], "random")
            with mock.patch.object(importlib.import_module("context").CTX, "FEATURE_N", 1234):
                after = self.w.harness_stamp()
            self.assertEqual(after["features"]["points"], 1234)
            self.assertNotEqual(self.w.stamp_hash(before), self.w.stamp_hash(after))

    def test_duplicate_features_refused(self):
        with self.features("sparse", "sparse"), self.assertRaisesRegex(ValueError, "duplicate"):
            self.w.feature_table()

    def test_bad_feature_selection_is_a_cli_usage_error(self):
        for command in [["list"], ["run", "http://localhost", "test"]]:
            err = io.StringIO()
            with self.features("sparse", "sparse"), contextlib.redirect_stderr(err):
                self.assertEqual(self.w.main(["workloads.py", *command]), 2)
            self.assertIn("duplicate", err.getvalue())

    def test_merge_failure_does_not_replace_the_previous_rows(self):
        import cli
        root = Path(self.tmp.name)
        path = root / "rows.json"
        path.write_text('[{"id": "W20"}]')
        with self.assertRaises(TypeError):
            cli.merge_rows(root, [types.SimpleNamespace(id="W17", value=object())])
        self.assertEqual(json.loads(path.read_text()), [{"id": "W20"}])
        self.assertEqual(list(root.glob("tmp*")), [])

    def test_a_second_corrupt_run_preserves_both_originals(self):
        import cli
        root = Path(self.tmp.name)
        path = root / "rows.json"
        for text in ("bad", "worse"):
            path.write_text(text)
            with contextlib.redirect_stderr(io.StringIO()):
                cli.merge_rows(root, [])
        self.assertEqual({p.read_text() for p in root.glob("rows.json.broken*")}, {"bad", "worse"})

    def test_partial_run_keeps_rows_outside_the_selected_table(self):
        import cli
        root = Path(self.tmp.name)
        path = root / "rows.json"
        path.write_text('[{"id": "W20"}, {"id": "W17"}]')
        path.chmod(0o640)
        with self.features("sparse"):
            cli.merge_rows(root, [types.SimpleNamespace(id="W17", qps=12)])
        self.assertEqual(path.stat().st_mode & 0o777, 0o640)
        self.assertEqual(json.loads(path.read_text()), [{"id": "W17", "qps": 12}, {"id": "W20"}])

    def test_stdout_probe_skips_pipes(self):
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"],
                              stdout=subprocess.PIPE) as p:
            try:
                with mock.patch("os.open", side_effect=AssertionError("opened a pipe")):
                    self.assertEqual(self.m["provenance"]._proc_stdout_head(p.pid), "")
            finally:
                p.terminate()

    def test_a_declined_upload_makes_its_searches_n_a_not_failed(self):
        """The 1211 night: W20-upload answered UNIMPLEMENTED, then W20 and
        W20-sat ran against no collection and FAILED, which refused the README."""
        w = self.w
        line = ('Error: Error in the response: Operation is not implemented or not '
                'supported multivector placement: the sub-vectors are always in RAM '
                'MetadataMap { headers: {"content-type": "application/grpc"} }')
        detail = w.unimplemented_detail(line)
        self.assertEqual(detail, "multivector placement: the sub-vectors are always in RAM")
        self.assertEqual(w.unimplemented_detail("nothing named"), "documented non-goal")
        with self.features("multivector", "disk"):
            rows = {r.id: r for r in w.table() if r.feature is not None}
        declined = {w.created_collection_of(rows["W20-upload"]): ("W20-upload", detail)}
        for rid in ("W20", "W20-sat"):
            why = w.declined_upstream(rows[rid], declined)
            self.assertEqual(why, f"W20-upload was declined: {detail}")
        # Other collections run, and an upload row is never skipped by this.
        self.assertIsNone(w.declined_upstream(rows["W22"], declined))
        self.assertIsNone(w.declined_upstream(rows["W20-upload"], declined))

    def test_a_not_run_row_carries_this_run_s_session_stamp_and_gate(self):
        """1214: W20 and W20-sat had no session and no harness hash, so
        `compare` read them as rows of an earlier run and the label went STALE.
        Stamped with those and no gate, the fold called their gate failed and
        `publish_refusals` refused the page over a declined upload."""
        aggregate = importlib.import_module("aggregate")
        cli = importlib.import_module("cli")
        w = self.w
        stamp = w.harness_stamp()
        old, w.CTX.SESSION = w.CTX.SESSION, "night-1214"
        try:
            row = cli.unmeasured_row("W20", w.Status.not_applicable, stamp,
                                     cli.build_identity({"gate": w.Gate.passed}),
                                     detail="W20-upload was declined: x")
        finally:
            w.CTX.SESSION = old
        self.assertEqual(row.status, w.Status.not_applicable)
        self.assertEqual(row.session, "night-1214")
        self.assertEqual(row.harness_hash, w.stamp_hash(stamp))
        self.assertEqual(row.detail, "W20-upload was declined: x")
        folded, _rsd, _notes = aggregate.fold([[dict(row.__dict__)] for _ in range(3)])
        self.assertEqual(folded[0]["gate"], w.Gate.passed)
        self.assertNotIn("gate_failures", folded[0])

    def test_unset_no_row_and_no_stamp_moves(self):
        self.assertEqual(self.w.FEATURES, ())
        self.assertFalse([r.id for r in self.w.table() if r.feature is not None])
        self.assertEqual(self.w.feature_groups(), [])
        before = self.w.stamp_hash(self.w.harness_stamp())
        with self.features():
            self.assertEqual(self.w.stamp_hash(self.w.harness_stamp()), before)

    def test_features_only_runs_the_feature_groups_and_nothing_else(self):
        """1212 was stopped after Qdrant's W18, so W19 to W25 had numbers for
        strawmANN only: the feature tables come last in an arm. A
        `--features-only` arm is those groups alone, each read back and
        dropped, with no §4 row and no sweep."""
        import fullrun
        calls = []

        def rec(kind):
            return lambda *a, only=None, names=None, **k: calls.append(
                (kind, tuple(only or names or ()))) or 0

        with self.features("sparse", "rerank"), \
                fullrun_patch(PHASES=[]), \
                fullrun_patch(run_workloads=rec("rows")), \
                fullrun_patch(run_recall=rec("sweep")), \
                fullrun_patch(capture_collections=rec("capture")), \
                fullrun_patch(drop_collections=lambda uri, cpus, names: calls.append(("drop", tuple(names)))), \
                contextlib.redirect_stdout(io.StringIO()):
            groups = self.w.feature_groups()
            cfg = fullrun.RunConfig(client_cpus="0-3", features_only=True)
            self.assertEqual(fullrun.measure(cfg, "http://x", "lbl", None), 0)
            self.assertEqual(fullrun.invocations_per_arm(True), len(groups))
            self.assertEqual(fullrun.planned_rows(True), [r for g, _ in groups for r in g])
        self.assertEqual(len(groups), 2)
        want = [c for rows, coll in groups
                for c in (("rows", tuple(rows)), ("capture", (coll,)), ("drop", (coll,)))]
        self.assertEqual(calls, want)

    def test_features_only_is_refused_where_it_would_run_nothing(self):
        import fullrun
        self.assertIsNone(fullrun.features_only_refusal(False, "sift1m", ()))
        self.assertIsNone(fullrun.features_only_refusal(True, "sift1m", ("rerank",)))
        self.assertIn("names no table", fullrun.features_only_refusal(True, "sift1m", ()))
        self.assertIn("text corpus", fullrun.features_only_refusal(True, "scifact", ("rerank",)))

    def test_an_unknown_feature_is_refused_not_run_as_nothing(self):
        with self.features("sparse", "nope"), self.assertRaisesRegex(ValueError, "nope"):
            self.w.table()

    def test_sparse_rows_form_one_group_after_w11(self):
        with self.features("sparse"):
            ids = [r.id for r in self.w.table()]
            self.assertEqual(ids[-4:], ["W17-upload", "W17", "W17-sat", "W17-filtered"])
            self.assertEqual(self.w.feature_groups(), [(ids[-4:], "bench17")])
            t = self.w.by_id()
            self.assertEqual(self.w.created_collection_of(t["W17-upload"]), "bench17")
            self.assertEqual(self.w.load_mode_of(t["W17-upload"]), self.w.LoadMode.upload)
            self.assertEqual(self.w.load_mode_of(t["W17-sat"]), self.w.LoadMode.closed_loop)
            self.assertNotIn("bench17", self.m["recall"].default_collections())
            # Exact on both engines: a ratio with no recall join.
            self.assertFalse(self.m["compare"].recall_required_of()["W17-sat"])

    def test_sparse_upload_and_search_configs(self):
        out = Path(self.tmp.name)
        with self.features("sparse"):
            t = self.w.by_id()
            cmd = [str(a) for a in self.w.command_for(t["W17-upload"], "http://h:6334", out, [])]
            self.assertEqual(cmd[cmd.index("upload") + 1], "--file")
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            # §4's collection settings, the placeholder dense vector, the sparse one.
            self.assertTrue(cfg.startswith(self.w.config_collection_header(
                "bench17", self.w.INDEXING_THRESHOLD_KB)))
            self.assertIn("  vectors:\n    - size: 4\n      distance: dot\n      source: random\n", cfg)
            self.assertIn("  sparse_vectors:\n    - name: sparse\n      source: { type: random, "
                          "vocab_size: 30000, length: 100, distribution: zipf }\n", cfg)
            self.assertIn("    - name: k\n      type: keyword\n", cfg)
            self.assertEqual(cmd[cmd.index("-n") + 1], str(self.w.feature_n()))

            cmd = [str(a) for a in self.w.command_for(t["W17"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertEqual(cfg, "collection:\n  name: bench17\nrequests:\n  - kind: sparse\n"
                                  "    using: sparse\n    source: { type: random, vocab_size: "
                                  "30000, length: 10, distribution: zipf }\n")
            self.assertNotIn("--collection-name", cmd)
            cmd = [str(a) for a in self.w.command_for(t["W17-filtered"], "http://h:6334", out, [])]
            self.assertIn("    filters:\n      - name: k\n",
                          Path(cmd[cmd.index("--file") + 1]).read_text())

    def test_a_placement_reaches_the_placeholder_vector(self):
        with self.features("sparse"):
            row = self.w.with_placement(self.w.by_id()["W17-upload"], "cached")
            cmd = [str(a) for a in self.w.command_for(row, "http://h:6334", Path(self.tmp.name), [])]
            self.assertNotIn("--memory-vectors", cmd)
            self.assertIn("      memory: cached\n", Path(cmd[cmd.index("--file") + 1]).read_text())

    def test_the_upload_gets_the_second_half_of_a_two_phase_upload(self):
        with self.features("sparse"), \
                workloads_patch(SEGMENT_POLICY=self.w.SegmentPolicy.equal_work):
            row = self.w.by_id()["W17-upload"]
            if self.w.two_phase_upload():
                self.assertEqual(self.w.final_indexing_threshold_kb(row),
                                 self.w.INDEXING_THRESHOLD_KB)

    def test_tenant_rows_two_collections_and_no_ratio(self):
        with self.features("tenants"):
            t = self.w.by_id()
            groups = self.w.feature_groups()
            self.assertEqual([c for _, c in groups], ["bench18", "bench18g"])
            self.assertEqual(groups[0][0], ["W18-upload", "W18", "W18-sat"])
            for wid in ("W18", "W18-sat", "W18-global", "W18-global-sat"):
                self.assertEqual(t[wid].ratio_policy, self.w.TENANT_RATIO_POLICY)
                self.assertTrue(t[wid].needs_payload_index)

    def test_tenant_upload_is_qdrants_multitenant_setting_over_the_corpus(self):
        out = Path(self.tmp.name)
        with self.features("tenants"):
            t = self.w.by_id()
            cmd = [str(a) for a in self.w.command_for(t["W18-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            # Qdrant's shipped threshold, as W12's: at 10 KB a tenant's
            # filter walked Qdrant's graph, which is not how it ships.
            self.assertIn(f"    full_scan_threshold: {self.w.W12_FULL_SCAN_THRESHOLD_KB}\n"
                          "    m: 0\n    payload_m: 16\n", cfg)
            self.assertIn(f"    - size: {self.w.DIM}\n      distance: {self.w.METRIC.lower()}\n"
                          f"      source: {{ type: file, path: {self.w.corpus()}, "
                          "strategy: from-start }\n", cfg)
            self.assertIn("      is_tenant: true\n", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W18-global-upload"], "http://h:6334", out, [])]
            self.assertIn("    m: 16\n", Path(cmd[cmd.index("--file") + 1]).read_text())
            # PAYLOAD_M does not override the feature's own graph settings.
            with workloads_patch(PAYLOAD_M=0):
                cmd = [str(a) for a in self.w.command_for(t["W18-upload"], "http://h:6334", out, [])]
                cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
                self.assertEqual(cfg.count("payload_m"), 1)
            cmd = [str(a) for a in self.w.command_for(t["W18"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn(f"path: {self.w.corpus_queries()}, strategy: from-start", cfg)
            self.assertIn("      - name: tenant\n        type: keyword\n"
                          "        source: { type: random, cardinality: 100 }\n", cfg)

    def test_multivector_rows_upload_and_query_random_multivectors(self):
        out = Path(self.tmp.name)
        with self.features("multivector"):
            t = self.w.by_id()
            self.assertEqual(self.w.feature_groups(),
                             [(["W20-upload", "W20", "W20-sat"], "bench20")])
            self.assertEqual(t["W20-sat"].ratio_policy, self.w.MULTI_RATIO_POLICY)
            cmd = [str(a) for a in self.w.command_for(t["W20-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("  vectors:\n    - size: 128\n      distance: cosine\n"
                          "      multivector: { count: 8 }\n      source: random\n", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W20-sat"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertEqual(cfg, "collection:\n  name: bench20\nrequests:\n  - kind: dense\n"
                                  "    size: 128\n    source: random\n"
                                  "    multivector: { count: 4 }\n")

    def test_range_rows_filter_the_corpus_by_integer_and_float_ranges(self):
        out = Path(self.tmp.name)
        with self.features("range"):
            t = self.w.by_id()
            self.assertEqual(self.w.feature_groups(),
                             [(["W21-upload", "W21", "W21-sat", "W21-float-sat"], "bench21")])
            for wid in ("W21", "W21-sat", "W21-float-sat"):
                self.assertEqual(t[wid].ratio_policy, self.w.RANGE_RATIO_POLICY)
                self.assertTrue(t[wid].needs_payload_index)
            cmd = [str(a) for a in self.w.command_for(t["W21-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            # Qdrant's shipped threshold: at 10 KB its filters walked the graph.
            self.assertIn(f"    full_scan_threshold: {self.w.W12_FULL_SCAN_THRESHOLD_KB}\n", cfg)
            self.assertIn(f"source: {{ type: file, path: {self.w.corpus()}, strategy: from-start }}\n", cfg)
            self.assertIn("    - name: num\n      type: integer\n"
                          "      source: { type: random, min: 0, max: 1000 }\n", cfg)
            self.assertIn("    - name: score\n      type: float\n"
                          "      source: { type: random, min: -1, max: 1 }\n", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W21-sat"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn(f"path: {self.w.corpus_queries()}, strategy: from-start", cfg)
            self.assertIn("      - name: num\n        type: integer\n"
                          "        source: { type: random, min: 0, max: 1000 }\n", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W21-float-sat"], "http://h:6334", out, [])]
            self.assertIn("      - name: score\n        type: float\n",
                          Path(cmd[cmd.index("--file") + 1]).read_text())

    def test_disk_rows_upload_a_cold_index_whatever_the_run_placement(self):
        out = Path(self.tmp.name)
        with self.features("disk"):
            t = self.w.by_id()
            self.assertEqual(self.w.feature_groups(), [(["W22-upload", "W22", "W22-sat"], "bench22")])
            for wid in ("W22", "W22-sat"):
                self.assertEqual(t[wid].ratio_policy, self.w.DISK_RATIO_POLICY)
            # The run's placement (`--memory-vectors cached`) does not move
            # the feature's own.
            row = self.w.with_placement(t["W22-upload"], "cached")
            cmd = [str(a) for a in self.w.command_for(row, "http://h:6334", out, [])]
            self.assertNotIn("--memory-vectors", cmd)
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("  hnsw:\n", cfg)
            self.assertIn("    memory: cold\n", cfg.split("  vectors:")[0])
            self.assertIn(f"      distance: {self.w.METRIC.lower()}\n      memory: cold\n", cfg)
            # The codes are left to follow the vectors: no always_ram, no memory.
            self.assertTrue(cfg.endswith("  quantization:\n    type: scalar\n"))
            cmd = [str(a) for a in self.w.command_for(t["W22-sat"], "http://h:6334", out, [])]
            self.assertIn(f"path: {self.w.corpus_queries()}, strategy: from-start",
                          Path(cmd[cmd.index("--file") + 1]).read_text())

    def test_text_rows_filter_the_corpus_by_a_full_text_match(self):
        out = Path(self.tmp.name)
        with self.features("text"):
            t = self.w.by_id()
            self.assertEqual(self.w.feature_groups(),
                             [(["W24-upload", "W24", "W24-sat", "W24-wide-sat"], "bench24")])
            for wid in ("W24", "W24-sat", "W24-wide-sat"):
                self.assertEqual(t[wid].ratio_policy, self.w.TEXT_MATCH_RATIO_POLICY)
                self.assertTrue(t[wid].needs_payload_index)
            cmd = [str(a) for a in self.w.command_for(t["W24-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            # Qdrant's shipped threshold: at 10 KB its filters walked the graph.
            self.assertIn(f"    full_scan_threshold: {self.w.W12_FULL_SCAN_THRESHOLD_KB}\n", cfg)
            self.assertIn(f"source: {{ type: file, path: {self.w.corpus()}, strategy: from-start }}\n", cfg)
            # Qdrant's default text index: no tokenizer options, no scoring.
            self.assertIn("    - name: text_narrow\n      type: text\n      source: { type: random, "
                          "vocab_size: 1024, min_length: 16, max_length: 16 }\n", cfg)
            self.assertIn("    - name: text_wide\n      type: text\n      source: { type: random, "
                          "vocab_size: 16, min_length: 16, max_length: 16 }\n", cfg)
            self.assertNotIn("scoring", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W24-sat"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn(f"path: {self.w.corpus_queries()}, strategy: from-start", cfg)
            self.assertIn("      - name: text_narrow\n        type: text\n        source: { type: random, "
                          "vocab_size: 1024, min_length: 1, max_length: 1 }\n", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W24-wide-sat"], "http://h:6334", out, [])]
            self.assertIn("vocab_size: 16, min_length: 2, max_length: 2 }\n",
                          Path(cmd[cmd.index("--file") + 1]).read_text())

    def test_rerank_rows_send_mmr_and_a_formula_over_the_corpus_nearest(self):
        out = Path(self.tmp.name)
        with self.features("rerank"):
            t = self.w.by_id()
            ids = ["W25-upload", "W25-mmr", "W25-mmr-sat", "W25-formula", "W25-formula-sat"]
            self.assertEqual(self.w.feature_groups(), [(ids, "bench25")])
            for wid in ids[1:]:
                self.assertEqual(t[wid].ratio_policy, self.w.RERANK_RATIO_POLICY)
            cmd = [str(a) for a in self.w.command_for(t["W25-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("    - name: price\n      type: float\n", cfg)
            self.assertIn("    - name: color\n      type: keyword\n      source: { type: random, cardinality: 10 }\n", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W25-mmr-sat"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn(f"path: {self.w.corpus_queries()}, strategy: from-start", cfg)
            self.assertIn("    mmr: { diversity: 0.5, candidates_limit: 100 }\n", cfg)
            cmd = [str(a) for a in self.w.command_for(t["W25-formula"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("    formula:\n      candidates: 100\n      expression:\n        sum:\n", cfg)
            self.assertIn("match: keyword_0", cfg)
            self.assertNotIn("mmr", cfg)

    def test_sample_rows_run_bfbs_scroll_subcommand_in_its_sample_and_sequential_modes(self):
        out = Path(self.tmp.name)
        with self.features("sample"):
            t = self.w.by_id()
            ids = ["W26-upload", "W26", "W26-filtered", "W26-walk"]
            self.assertEqual(self.w.feature_groups(), [(ids, "bench26")])
            for wid in ids[1:]:
                self.assertEqual(t[wid].ratio_policy, self.w.SAMPLE_RATIO_POLICY)
                # A scroll row is a closed loop, not an upload.
                self.assertEqual(self.w.load_mode_of(t[wid]), self.w.LoadMode.closed_loop)
            cmd = [str(a) for a in self.w.command_for(t["W26-upload"], "http://h:6334", out, [])]
            self.assertEqual(cmd[cmd.index("--file") - 1], "upload")
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("    - name: color\n      type: keyword\n      source: { type: random, cardinality: 10 }\n", cfg)
            expected = {
                "W26": "mode: sample\nrequests:\n  - filters: []\n",
                "W26-filtered": "mode: sample\nrequests:\n  - filters:\n      - name: color\n",
                "W26-walk": "mode: sequential\nrequests:\n  - filters:\n      - name: color\n",
            }
            for wid, body in expected.items():
                cmd = [str(a) for a in self.w.command_for(t[wid], "http://h:6334", out, [])]
                self.assertEqual(cmd[cmd.index("--file") - 1], "scroll")
                cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
                self.assertTrue(cfg.startswith("collection:\n  name: bench26\n" + body), cfg)

    def test_group_rows_send_the_corpus_queries_grouped_by_a_key(self):
        out = Path(self.tmp.name)
        with self.features("groups"), workloads_patch(BFB_LACKS={}):
            t = self.w.by_id()
            ids = ["W27-upload", "W27", "W27-sat", "W27-wide"]
            self.assertEqual(self.w.feature_groups(), [(ids, "bench27")])
            for wid in ids[1:]:
                self.assertEqual(t[wid].ratio_policy, self.w.GROUPS_RATIO_POLICY)
                self.assertTrue(t[wid].needs_payload_index)
            cmd = [str(a) for a in self.w.command_for(t["W27-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("    - name: doc\n      type: keyword\n      source: { type: random, cardinality: 1000 }\n", cfg)
            # Qdrant's shipped threshold, as W12's: at 10 KB a fill round's
            # filter (a 1% Any) walked the graph and left groups short.
            self.assertIn(f"    full_scan_threshold: {self.w.W12_FULL_SCAN_THRESHOLD_KB}\n", cfg)
            for wid, groups, line in (("W27-sat", "10", "    group_by: { key: doc, group_size: 3 }\n"),
                                      ("W27-wide", "5", "    group_by: { key: color, group_size: 10 }\n")):
                cmd = [str(a) for a in self.w.command_for(t[wid], "http://h:6334", out, [])]
                self.assertEqual(cmd[cmd.index("--search-limit") + 1], groups)
                self.assertNotIn("--search-batch-size", cmd)
                cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
                self.assertIn(f"path: {self.w.corpus_queries()}, strategy: from-start", cfg)
                self.assertIn(line, cfg)
        # The pinned bfb has no group_by yet: refused by name.
        with self.features("groups"), self.assertRaisesRegex(ValueError, "groups needs .*group_by"):
            self.w.feature_table()

    def test_order_rows_scroll_pages_ordered_by_an_indexed_integer(self):
        out = Path(self.tmp.name)
        with self.features("order"), workloads_patch(BFB_LACKS={}):
            t = self.w.by_id()
            ids = ["W28-upload", "W28", "W28-filtered"]
            self.assertEqual(self.w.feature_groups(), [(ids, "bench28")])
            cmd = [str(a) for a in self.w.command_for(t["W28-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("    - name: price\n      type: integer\n"
                          "      source: { type: random, min: 0, max: 1000000 }\n", cfg)
            for wid, direction, filtered in (("W28", "asc", False), ("W28-filtered", "desc", True)):
                self.assertEqual(t[wid].ratio_policy, self.w.ORDER_RATIO_POLICY)
                self.assertTrue(t[wid].needs_payload_index)
                cmd = [str(a) for a in self.w.command_for(t[wid], "http://h:6334", out, [])]
                self.assertEqual(cmd[cmd.index("--search-limit") + 1], "10")
                cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
                self.assertIn("mode: scroll\n", cfg)
                self.assertIn(f"order_by: {{ key: price, direction: {direction} }}\n", cfg)
                self.assertEqual("name: color" in cfg, filtered)
        # The pinned bfb has no order_by yet: refused by name.
        with self.features("order"), self.assertRaisesRegex(ValueError, "order needs .*order_by"):
            self.w.feature_table()

    def test_a_feature_the_pinned_bfb_lacks_is_refused_by_name(self):
        with self.features("deletes"), \
                workloads_patch(BFB_LACKS={"deletes": "--delete (qdrant/bfb#197)"}), \
                self.assertRaises(ValueError) as cm:
            self.w.table()
        self.assertIn("qdrant/bfb#197", str(cm.exception))

    def test_deletes_rows_delete_a_share_by_id_then_search_the_survivors(self):
        out = Path(self.tmp.name)
        with self.features("deletes"):
            t = self.w.by_id()
            ids = ["W23-upload", "W23-delete", "W23", "W23-sat"]
            self.assertEqual(self.w.feature_groups(), [(ids, "bench23")])
            n = self.w.feature_n()
            self.assertEqual(self.w.deletes_n(), int(n * 0.3))
            # The upload sends Qdrant's vacuum thresholds rather than relying
            # on either engine's default.
            cmd = [str(a) for a in self.w.command_for(t["W23-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("  optimizers:\n", cfg)
            self.assertIn("    deleted_threshold: 0.2\n    vacuum_min_vector_number: 1000\n", cfg)
            # The deletes: bfb's flag path on the existing collection, applied
            # before acknowledged, then bfb's wait for green.
            row = self.w.with_placement(t["W23-delete"], "cached")
            cmd = [str(a) for a in self.w.command_for(row, "http://h:6334", out, [])]
            self.assertNotIn("--file", cmd)
            self.assertNotIn("--memory-vectors", cmd)
            for flag in ("--skip-create", "--skip-upload", "--wait-on-upsert"):
                self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index("--collection-name") + 1], "bench23")
            self.assertEqual(cmd[cmd.index("--delete") + 1], str(self.w.deletes_n()))
            self.assertNotIn("--skip-wait-index", cmd)
            self.assertEqual(self.w.load_mode_of(t["W23-delete"]), self.w.LoadMode.upload)
            for wid in ("W23", "W23-sat"):
                self.assertEqual(t[wid].ratio_policy, self.w.DELETES_RATIO_POLICY)
        # bfb's `results.delete` is the row's delete time.
        (out / "W23-delete.json").write_text(json.dumps({"results": {
            "delete": {"duration_secs": 1.23456, "num_points": 30000},
            "index": {"wait_secs": 7.5}}}))
        got = self.w.phases_of(out, "W23-delete")
        self.assertEqual(got["delete_s"], 1.2346)
        self.assertEqual(got["index_wait_s"], 7.5)

    def test_hybrid_rows_fuse_a_named_dense_stage_and_a_sparse_one(self):
        out = Path(self.tmp.name)
        with self.features("hybrid"):
            t = self.w.by_id()
            self.assertEqual(self.w.feature_groups(),
                             [(["W19-upload", "W19-rrf", "W19-rrf-sat", "W19-dbsf-sat"], "bench19")])
            self.assertEqual(t["W19-rrf-sat"].ratio_policy, self.w.HYBRID_RATIO_POLICY)
            cmd = [str(a) for a in self.w.command_for(t["W19-upload"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn(f"  vectors:\n    - name: dense\n      size: {self.w.DIM}\n", cfg)
            self.assertIn(self.w.sparse_vectors_config(), cfg)
            cmd = [str(a) for a in self.w.command_for(t["W19-dbsf-sat"], "http://h:6334", out, [])]
            cfg = Path(cmd[cmd.index("--file") + 1]).read_text()
            self.assertIn("    fusion: dbsf\n    prefetch:\n      - using: dense\n", cfg)
            self.assertIn("      - using: sparse\n        kind: sparse\n        limit: 100\n", cfg)
