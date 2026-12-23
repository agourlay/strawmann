#!/usr/bin/env python3
"""Tests for corpus tables."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    FullrunCase,
    _reload,
    workloads_patch,
)


class TextTableTests(unittest.TestCase):
    """W15: a text corpus runs BM25 over a text index and nothing else."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))
        self.w = self.m["workloads"]
        saved = os.environ.get("STRAWMANN_DATASET")
        self.addCleanup(lambda: os.environ.__setitem__("STRAWMANN_DATASET", saved)
                        if saved is not None else os.environ.pop("STRAWMANN_DATASET", None))
        self.addCleanup(self.tmp.cleanup)
        self.w.use_dataset("scifact")

    def test_a_text_corpus_runs_the_w15_rows_only(self):
        ids = [r.id for r in self.w.table()]
        self.assertEqual(ids, ["W15-upload", "W15", "W15-sat", "W15-filtered",
                               "W15-k0.9-b0.4", "W15-b0"])
        t = {r.id: r for r in self.w.table()}
        self.assertTrue(t["W15-upload"].upload_only)
        self.assertEqual(t["W15-filtered"].needs_payload_index, True)
        self.assertIn("-p 1", " ".join(map(str, t["W15"].args)))
        self.assertEqual(self.w.corpus_rows(), 5183)
        # Every search row is a closed loop; it was filed as an upload.
        self.assertEqual({r.id: self.w.load_mode_of(r) for r in self.w.table()},
                         {r: (self.w.LoadMode.upload if r == "W15-upload"
                              else self.w.LoadMode.closed_loop) for r in ids})
        # No W12 here, so its grades stay out of a BEIR pair's stamp.
        self.assertNotIn("w12", self.w.harness_stamp())

    def test_the_upload_config_indexes_the_corpus_tokenizer_with_bm25(self):
        cfg = self.w.text_upload_config("bench15")
        self.assertIn("type: text, tokenizer: word, lowercase: true, stopwords: english, "
                      "stemmer: english, scoring: bm25", cfg)
        self.assertIn("name: parity, type: keyword", cfg)
        self.assertIn("size: 4", cfg)
        self.assertIn("format: tar", cfg)

    def test_the_upload_config_asks_for_what_the_stamp_says(self):
        """bench15 ran on bfb's on_disk_payload true and Qdrant's 10,000 KB
        full-scan threshold under a stamp saying false and 10."""
        cfg = self.w.text_upload_config("bench15")
        s = self.w.collection_settings()
        self.assertIn(f"  on_disk_payload: {s['on_disk_payload']}\n", cfg)
        self.assertIn(f"  hnsw:\n    full_scan_threshold: {s['full_scan_threshold_kb']}\n", cfg)
        self.assertIn(f"    max_segment_size: {s['max_segment_size_kb']}\n", cfg)
        with workloads_patch(SEGMENT_POLICY=self.w.SegmentPolicy.as_deployed):
            self.assertNotIn("max_segment_size", self.w.text_upload_config("bench15"))

    def test_w15_takes_the_harness_indexing_threshold_unless_told_otherwise(self):
        """Every collection here asks Qdrant for INDEXING_THRESHOLD_KB under
        either segment policy; W15 did not, and Qdrant served all four BEIR
        corpora from its write path."""
        cfg = self.w.text_upload_config("bench15")
        self.assertIn("  optimizers:\n", cfg)
        # Under equal-work the upload runs above the corpus and the row's
        # second half lowers it to the harness's (two-phase upload).
        self.assertIn(f"    indexing_threshold: {self.w.upload_indexing_threshold_kb()}\n", cfg)
        self.assertEqual(self.w.collection_settings()["w15_indexing_threshold_kb"],
                         self.w.INDEXING_THRESHOLD_KB)
        with workloads_patch(SEGMENT_POLICY=self.w.SegmentPolicy.as_deployed):
            self.assertIn(f"    indexing_threshold: {self.w.INDEXING_THRESHOLD_KB}\n",
                          self.w.text_upload_config("bench15"))
        with mock.patch.dict(os.environ, {"W15_INDEXING_THRESHOLD_KB": "default"}):
            self.assertNotIn("indexing_threshold", self.w.text_upload_config("bench15"))
            self.assertIsNone(self.w.collection_settings()["w15_indexing_threshold_kb"])
        with mock.patch.dict(os.environ, {"W15_INDEXING_THRESHOLD_KB": "500"}), \
                workloads_patch(SEGMENT_POLICY=self.w.SegmentPolicy.as_deployed):
            self.assertIn("    indexing_threshold: 500\n", self.w.text_upload_config("bench15"))
        self.w.use_dataset("sift1m")
        self.assertNotIn("w15_indexing_threshold_kb", self.w.collection_settings())

    def test_a_corpus_without_text_index_options_indexes_lowercase_only(self):
        with mock.patch.object(self.w.paths, "text_index", lambda _: {"lowercase": True}):
            cfg = self.w.text_upload_config("bench15")
        self.assertIn("lowercase: true, scoring: bm25", cfg)
        self.assertNotIn("stemmer", cfg)

    def test_the_search_configs_carry_the_ladder_and_the_parity_filter(self):
        t = {r.id: r for r in self.w.table()}
        base = self.w.text_search_config("bench15", t["W15"].text)
        self.assertIn("kind: text", base)
        self.assertIn("strategy: from-start", base)
        self.assertNotIn("k:", base)
        self.assertNotIn("filters", base)
        b0 = self.w.text_search_config("bench15", t["W15-b0"].text)
        self.assertIn("k: 1.2\n", b0)
        self.assertIn("b: 0.0\n", b0)
        f = self.w.text_search_config("bench15", t["W15-filtered"].text)
        self.assertIn("name: parity", f)
        self.assertIn("cardinality: 2", f)

    def test_the_command_names_bfbs_text_subcommand_and_writes_its_config(self):
        t = {r.id: r for r in self.w.table()}
        out = Path(self.tmp.name)
        cmd = [str(a) for a in self.w.command_for(t["W15-sat"], "http://localhost:6334", out, [])]
        i = cmd.index("search")
        self.assertEqual(cmd[i + 1:i + 3], ["--file", str(out / "W15-sat.search.yaml")])
        self.assertTrue((out / "W15-sat.search.yaml").exists())
        cmd = [str(a) for a in self.w.command_for(t["W15-upload"], "http://localhost:6334", out, [])]
        self.assertIn("upload", cmd)
        # The run's placement reaches the upload config, never bfb's flags.
        for rid in ("W15-upload", "W15-sat"):
            row = self.w.with_placement(t[rid], "cached")
            cmd = [str(a) for a in self.w.command_for(row, "http://localhost:6334", out, [])]
            self.assertNotIn("--memory-vectors", cmd)
        self.assertIn("      memory: cached\n", (out / "W15-upload.upload.yaml").read_text())
        self.assertNotIn("memory", (out / "W15-sat.search.yaml").read_text())

    def test_text_settings_enter_the_stamp_only_for_a_text_corpus(self):
        s = self.w.collection_settings()
        self.assertEqual(s["text_index"], {"lowercase": True, "stopwords": "english",
                                           "stemmer": "english"})
        self.assertEqual(s["w15_ladder"], [["k0.9-b0.4", 0.9, 0.4], ["b0", 1.2, 0.0]])
        self.w.use_dataset("sift1m")
        s = self.w.collection_settings()
        self.assertNotIn("text_index", s)
        self.assertNotIn("w15_ladder", s)
        self.assertNotIn("W15", [r.id for r in self.w.table()])


class TextArmTests(FullrunCase):
    """What a text arm runs beside W15's rows: one recall per variant, the
    text differ, and the joins that bring both back to the rows."""

    def setUp(self):
        super().setUp()
        saved = os.environ.get("STRAWMANN_DATASET")
        self.addCleanup(lambda: os.environ.__setitem__("STRAWMANN_DATASET", saved)
                        if saved is not None else os.environ.pop("STRAWMANN_DATASET", None))
        self.dataset = self.w.use_dataset("scifact")

    def test_each_variant_is_measured_once(self):
        keys = [v.key for v in self.w.text_variants()]
        self.assertEqual(keys, ["k1.2-b0.75", "k1.2-b0.75-keyword_0", "k0.9-b0.4", "k1.2-b0"])
        t = {r.id: r for r in self.w.text_table()}
        self.assertEqual(self.w.text_variant(t["W15"]), self.w.text_variant(t["W15-sat"]))
        self.assertIsNone(self.w.text_variant(t["W15-upload"]))
        self.assertEqual(self.w.required_capacity(), 5183)

    def test_the_recall_and_differ_argv_carry_the_tokenizer_and_the_variant(self):
        v = next(x for x in self.w.text_variants() if x.parity)
        argv = self.f.text_relevance_argv(self.dataset, "http://localhost:6334", "lab", v,
                                          Path("/x.json"))
        self.assertIn("text-relevance", argv)
        self.assertIn("--skip-upload", argv)
        for flag in ("--english-stopwords", "--english-stemmer"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--parity") + 1], "keyword_0")
        self.assertEqual(argv[argv.index("--collection") + 1], "bench15")
        d = self.f.text_differ_argv(self.dataset, "http://a", "http://b", Path("/c.json"))
        self.assertIn("text-differ", d)
        self.assertEqual(d[d.index("--dataset") + 1], "scifact")
        tc = self.w.paths.text_dataset("scifact")
        with mock.patch.object(self.w.paths, "text_index", lambda _: {"lowercase": True}), \
                mock.patch.object(self.w.paths, "text_dataset", lambda _: tc._replace(qrels=None)):
            d = self.f.text_differ_argv(self.dataset, "http://a", "http://b", Path("/c.json"))
        self.assertNotIn("--english-stemmer", d)
        self.assertNotIn("--qrels", d)

    def _write(self, label, dataset, variants):
        import recall
        p = recall.text_recall_path(label)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"dataset": dataset, "variants": variants}))
        return recall

    def test_a_w15_row_joins_only_its_own_variant_on_its_own_corpus(self):
        pt = {"k1": 1.2, "b": 0.75, "parity": None, "limit": 10, "recall": 0.98,
              "semantic": {"ndcg_at_10": 0.69, "mrr_at_10": 0.65}}
        recall = self._write("lab", "scifact", {"k1.2-b0.75": pt})
        got = recall.load_text_recall("lab", "scifact", "W15-sat")
        self.assertEqual(got, {"recall_at_10": 0.98, "ndcg_at_10": 0.69, "mrr_at_10": 0.65})
        self.assertIsNone(recall.load_text_recall("lab", "fiqa", "W15-sat"))
        self.assertIsNone(recall.load_text_recall("lab", "scifact", "W15-b0"))
        self.assertIsNone(recall.load_text_recall("lab", "scifact", "W15-upload"))
        # A variant file whose own fields disagree with its key is not joined.
        recall = self._write("lab", "scifact", {"k1.2-b0.75": {**pt, "b": 0.4}})
        self.assertIsNone(recall.load_text_recall("lab", "scifact", "W15"))
        import compare
        recall = self._write("lab", "scifact", {"k1.2-b0.75": pt})
        self.assertEqual(compare.recall_at("lab", "scifact", {}, "W15"), 0.98)
        # Answers outside the truth leave the recall of a short list at 1.0.
        for field in ("non_matching", "excess"):
            with self.subTest(field=field), contextlib.redirect_stderr(io.StringIO()) as err:
                recall = self._write("lab", "scifact", {"k1.2-b0.75": {**pt, "recall": 1.0, field: 7}})
                self.assertIsNone(recall.load_text_recall("lab", "scifact", "W15"))
                self.assertIn(f"{field} 7", err.getvalue())
        recall = self._write("lab", "scifact", {"k1.2-b0.75": {**pt, "non_matching": 0, "excess": 0}})
        self.assertIsNotNone(recall.load_text_recall("lab", "scifact", "W15"))

    def test_the_text_collection_is_not_an_unindexed_remainder(self):
        d = self.f.RESULTS / "lab"
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({"upload_n": 5183}))
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": "bench15", "points_count": 5183, "indexed_vectors_count": 0}]}))
        rows = [{"id": "W15-sat", "collection": "bench15", "n_queries": 50000}]
        self.assertEqual(self.f.unindexed_remainders("lab", rows), [])


class DatasetTestsTableTests(unittest.TestCase):
    """W16: the dataset's own filtered queries, on the corpora that ship them
    (findings 55), and on no other corpus's table or stamp."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = os.environ.get("STRAWMANN_DATASET")
        self.addCleanup(lambda: os.environ.__setitem__("STRAWMANN_DATASET", saved)
                        if saved is not None else os.environ.pop("STRAWMANN_DATASET", None))
        self.m = _reload(Path(self.tmp.name))
        self.w = self.m["workloads"]
        self.w.use_dataset("laion-small-clip")

    def ids(self) -> list[str]:
        return [r.id for r in self.w.table()]

    def test_the_descriptor_names_each_bundle_its_fields_and_k(self):
        p = self.w.paths
        laion = p.FILTERED_TESTS["laion-small-clip"]
        self.assertEqual((laion.tar_dir, laion.fields, laion.k),
                         ("laion-small-clip/laion-small-clip", (("similarity", "float"),), 10))
        hnm = p.FILTERED_TESTS["h-and-m-2048-angular-filters"]
        self.assertEqual(hnm.tar_dir, "h-and-m-2048-angular/hnm")
        self.assertEqual(hnm.k, 25)
        self.assertEqual(len(hnm.fields), 10)
        self.assertEqual({t for _, t in hnm.fields}, {"keyword"})
        self.assertTrue(hnm.needs_keyword_match)
        self.assertEqual(p.tests_dir("laion-small-clip"),
                         p.DATA / "laion-small-clip/laion-small-clip")
        self.assertEqual([f.name for f in p.tests_files("laion-small-clip")],
                         ["vectors.npy", "payloads.jsonl", "tests.jsonl"])
        self.assertEqual(p.tests_files("sift1m"), [])
        self.assertEqual(p.tests_n("laion-small-clip"), 100_000)
        self.assertEqual(p.tests_n("h-and-m-2048-angular-filters"), 105_100)

    def test_the_hnm_fields_are_keyword_fields_of_its_payload_schema(self):
        """The ten fields W16 indexes are keyword fields of h-and-m's payload,
        by the committed `datasets.json` rather than the bundle's
        `filters.json`, which is not on a CI runner: a skip there failed the
        harness step on every push from cf8fed4 on (check.py counts a skip as
        a failure)."""
        p = self.w.paths
        reg = json.loads((Path(__file__).resolve().parents[2]
                          / "conformance/datasets/datasets.json").read_text())
        schema = next(d for d in reg if d["name"] == "h-and-m-2048-angular-filters")["payload_schema"]
        for name, kind in p.FILTERED_TESTS["h-and-m-2048-angular-filters"].fields:
            self.assertEqual(kind, "keyword")
            self.assertEqual(schema.get(name), "keyword", name)

    def test_w16_sends_no_acorn_and_says_so(self):
        """bfb refuses `--acorn` on a dataset source, which failed all 30 of
        laion 1111's W16 rows; W16 runs without it on both engines."""
        t = {r.id: r for r in self.w.table()}
        for ef in self.w.W16_EF:
            self.assertNotIn("--acorn", t[f"W16-ef{ef}"].args)
        self.assertIs(self.w.collection_settings()["w16_acorn"], False)
        # W12 keeps its own ACORN.
        self.assertEqual("--acorn" in t["W12-sel10"].args, bool(self.w.W12_ACORN))

    def test_w16_rows_are_held_to_equal_recall(self):
        """W16 searches through bfb's config file, so its args spell no
        `--search`, and `compare` read that as "not a search": laion 1112
        printed W16-ef32 1.17x at recall 0.9551 against 0.9710."""
        required = self.m["compare"].recall_required_of()
        for ef in self.w.W16_EF:
            self.assertTrue(required[f"W16-ef{ef}"], ef)
        self.assertNotIn("W16-upload", required)
        # The exemptions that are meant stay: exact rows and scrolls.
        t = {r.id: r for r in self.w.table()}
        exact = [i for i, r in t.items() if "--search-exact" in r.args]
        self.assertTrue(exact)
        for i in exact:
            self.assertFalse(required[i], i)
        self.assertTrue(required["W3"])

    def test_a_corpus_without_w16_neither_reads_back_nor_drops_bench16(self):
        """h-and-m, before it ran W16, printed `bench16: absent` twelve times a
        night, read back and dropped. sift1m has no filtered tests at all."""
        self.w.use_dataset("sift1m")
        self.assertFalse([r.id for r in self.w.table() if r.id.startswith("W16")])
        self.assertNotIn("bench16", self.w.collections_droppable_after_sweeps())
        self.w.use_dataset("laion-small-clip")
        # On laion it is still handled, by its own isolated phase.
        self.assertIn("bench16", self.w.isolated_collections())

    def test_laion_gains_the_w16_rows_and_runs_them_on_their_own(self):
        ids = self.ids()
        w16 = ["W16-upload", "W16-ef32", "W16-ef64", "W16-ef128", "W16-ef256", "W16-ef512"]
        self.assertEqual([i for i in ids if i.startswith("W16")], w16)
        self.assertEqual(ids[-2:], ["W11-steady", "W11"], "W11 still runs last")
        self.assertIn((w16, "bench16"), self.w.isolated_groups())
        self.assertIn("bench16", self.w.isolated_collections())
        t = {r.id: r for r in self.w.table()}
        self.assertTrue(t["W16-upload"].upload_only)
        for rid in w16[1:]:
            r = t[rid]
            self.assertTrue(r.needs_payload_index)
            self.assertEqual(self.w.collection_of(r), "bench16")
            self.assertEqual(self.w.load_mode_of(r), self.w.LoadMode.closed_loop)
            self.assertEqual(self.w.client_concurrency(r)["client_parallel"], 64)
        self.assertEqual(self.w.ef_of(t["W16-ef128"]), 128)
        self.assertEqual(self.w.w16_limit(), 10)
        # The whole bundle, whatever `UPLOAD_N` asks of the fbin rows.
        with workloads_patch(UPLOAD_N=1000):
            up = {r.id: r for r in self.w.table()}["W16-upload"]
            self.assertEqual(self.w.n_of(up), 100_000)
            self.assertGreaterEqual(self.w.required_capacity(), 100_000)
            # And the capacity's reason names W16 where W16 binds; it named
            # bench2's or bench12's arithmetic beside W16's figure.
            with workloads_patch(W12_N=1000), \
                    workloads_patch(W11_N=200):
                self.assertEqual(self.w.required_capacity(), 100_000)
                cap = self.w.strawmann_start_requirements("strawmann", {"W16-upload"})
                self.assertIn("W16 loads 100,000 into bench16, so", cap[0])
                self.assertIn("--capacity 100000", cap[0])

    def test_hnm_runs_w16_only_on_a_bfb_pin_that_sends_keyword_matches(self):
        self.w.use_dataset("h-and-m-2048-angular-filters")
        # The pin is past qdrant/bfb#193 (1498125), so the rows are in.
        self.assertTrue(self.w.paths.BFB_SENDS_KEYWORD_MATCH)
        self.assertIn("W16-ef128", self.ids())
        with mock.patch.object(self.w.paths, "BFB_SENDS_KEYWORD_MATCH", False):
            self.assertIsNone(self.w.paths.filtered_tests("h-and-m-2048-angular-filters"))
            self.assertFalse([i for i in self.ids() if i.startswith("W16")])
            self.assertEqual(self.w.paths.tests_files("h-and-m-2048-angular-filters"), [])
            self.assertNotIn("w16_fields", self.w.collection_settings())
        # k=25 capped at the harness's recall@10.
        self.assertEqual(self.w.w16_limit(), 10)
        cfg = self.w.tests_upload_config("bench16")
        self.assertIn("    - { name: colour_group_name, type: keyword }\n", cfg)
        self.assertEqual(cfg.count("type: keyword"), 10)
        self.assertIn("      distance: cosine\n", cfg)

    def test_the_upload_config_loads_the_bundle_and_indexes_the_tested_fields(self):
        cfg = self.w.tests_upload_config("bench16", "cached")
        tar = self.w.paths.tests_dir("laion-small-clip")
        src = f"name: laion-small-clip, format: tar, path: {tar}"
        self.assertTrue(str(tar).startswith("/"), "absolute, so no BFB_DATASETS_DIR is needed")
        self.assertIn("  name: bench16\n", cfg)
        self.assertIn(f"      source: {{ type: dataset, {src} }}\n", cfg)
        self.assertIn(f"    source: {{ type: dataset, dataset: {{ {src} }} }}\n", cfg)
        self.assertIn("  fields:\n    - { name: similarity, type: float }\n", cfg)
        self.assertIn("    - size: 512\n      distance: cosine\n      memory: cached\n", cfg)
        self.assertIn(f"    full_scan_threshold: {self.w.W12_FULL_SCAN_THRESHOLD_KB}\n", cfg)
        self.assertIn(f"    indexing_threshold: {self.w.upload_indexing_threshold_kb()}\n", cfg)
        self.assertIn("    default_segment_number: 1\n", cfg)
        self.assertIn(f"  on_disk_payload: {self.w.ON_DISK_PAYLOAD}\n", cfg)
        # Qdrant's own segment count under as-deployed, as `collection_flags`.
        with workloads_patch(SEGMENT_POLICY=self.w.SegmentPolicy.as_deployed):
            cfg = self.w.tests_upload_config("bench16")
        self.assertNotIn("default_segment_number", cfg)
        self.assertNotIn("max_segment_size", cfg)
        self.assertNotIn("memory:", cfg)

    def test_payload_m_reaches_both_upload_paths_and_the_stamp_only_when_set(self):
        """Qdrant's payload blocks: unset, both engines take `m` and no row's
        stamp moves; set, the flag path and the config path both send it."""
        self.assertIsNone(self.w.PAYLOAD_M)
        self.assertNotIn("--hnsw-payload-m", self.w.collection_flags())
        self.assertNotIn("payload_m", self.w.tests_upload_config("bench16"))
        self.assertNotIn("hnsw_payload_m", self.w.collection_settings())
        before = self.w.stamp_hash(self.w.harness_stamp())
        with workloads_patch(PAYLOAD_M=0):
            flags = self.w.collection_flags()
            self.assertEqual(flags[flags.index("--hnsw-payload-m") + 1], "0")
            cfg = self.w.tests_upload_config("bench16")
            self.assertIn("  hnsw:\n    full_scan_threshold: ", cfg)
            self.assertIn("    payload_m: 0\n  optimizers:\n", cfg)
            self.assertEqual(self.w.collection_settings()["hnsw_payload_m"], 0)
            self.assertNotEqual(self.w.stamp_hash(self.w.harness_stamp()), before)

    def test_the_search_config_reads_the_tests_and_nothing_else(self):
        cfg = self.w.tests_search_config("bench16")
        tar = self.w.paths.tests_dir("laion-small-clip")
        self.assertEqual(cfg, "collection:\n  name: bench16\nrequests:\n  - kind: dense\n"
                              f"    source: {{ type: dataset, name: laion-small-clip, "
                              f"format: tar, path: {tar} }}\n")
        self.assertNotIn("filters", cfg, "the dataset's conditions, not ours")

    def test_the_rows_run_bfbs_config_subcommands(self):
        t = {r.id: r for r in self.w.table()}
        out = Path(self.tmp.name)
        row = self.w.with_placement(t["W16-ef128"], "cached")
        cmd = [str(a) for a in self.w.command_for(row, "http://localhost:6334", out, [])]
        i = cmd.index("search")
        self.assertEqual(cmd[i + 1:], ["--file", str(out / "W16-ef128.search.yaml"),
                                       "-n", str(self.w.FILTERED_QUERIES),
                                       "--search-limit", "10", "--search-hnsw-ef", "128",
                                       "-p", "64", "-t", "16", "-c", str(self.w.W4_CONNS),
                                       *(("--acorn",) if self.w.W16_ACORN else ())])
        self.assertEqual((out / "W16-ef128.search.yaml").read_text(),
                         self.w.tests_search_config("bench16"))
        row = self.w.with_placement(t["W16-upload"], "cached")
        cmd = [str(a) for a in self.w.command_for(row, "http://localhost:6334", out, [])]
        i = cmd.index("upload")
        self.assertEqual(cmd[i + 1:], ["--file", str(out / "W16-upload.upload.yaml"),
                                       "-n", "100000", "-b", "100", "-t", "8", "-p", "8"])
        self.assertIn("      memory: cached\n", (out / "W16-upload.upload.yaml").read_text())
        self.assertEqual(self.w.static_notes(t["W16-ef64"]),
                         ["queries and their conditions: the dataset's own tests.jsonl"])

    def test_bfbs_precision_is_recorded_as_a_sanity_field(self):
        out = Path(self.tmp.name)
        (out / "W16-ef64.json").write_text(json.dumps(
            {"results": {"search": {"precision": {"avg": 0.912345, "p50": 1.0}}}}))
        self.assertEqual(self.w.precision_of(out, "W16-ef64"), {"bfb_precision": 0.9123})
        (out / "W3.json").write_text(json.dumps({"results": {"search": {}}}))
        self.assertEqual(self.w.precision_of(out, "W3"), {})
        self.assertEqual(self.w.precision_of(out, "missing"), {})
        self.assertIsNone(self.w.Result("W3", self.w.Status.ok, 1, 0, 0, "", 1.0, 1.0,
                                        "").bfb_precision)

    def test_no_other_corpus_s_table_or_stamp_moves(self):
        """W16 enters a stamp only where it runs: with `FILTERED_TESTS` emptied
        every other corpus hashes as it did, and laion does not."""
        def stamp(name):
            self.w.use_dataset(name)
            return self.w.stamp_hash(self.w.harness_stamp())

        for name in ("sift1m", "dbpedia-openai-100K-1536-angular"):
            with_w16 = stamp(name)
            self.assertFalse([i for i in self.ids() if i.startswith("W16")], name)
            with mock.patch.object(self.w.paths, "FILTERED_TESTS", {}):
                self.assertEqual(stamp(name), with_w16, name)
        # h-and-m since the bfb pin moved past qdrant/bfb#193.
        for name in ("h-and-m-2048-angular-filters", "laion-small-clip"):
            with_w16 = stamp(name)
            with mock.patch.object(self.w.paths, "FILTERED_TESTS", {}):
                self.assertNotEqual(stamp(name), with_w16, name)
        s = self.w.collection_settings()
        self.assertEqual(s["w16_fields"], [["similarity", "float"]])
        self.assertEqual((s["w16_limit"], s["w16_n"]), (10, 100_000))
