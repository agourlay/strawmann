#!/usr/bin/env python3
"""Unit tests: the sweeps, the noise floor, the §8 sink and what they record."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

from harness_fixtures import _reload, _row, _sweep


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

    def test_the_sink_records_the_frequency_the_row_ran_at(self):
        """`effective_freq` was a column nothing ever filled."""
        root = Path(self.tmp.name)
        self._sift_label("arm", [
            _row("W0", 100.0, ef=None, collection="bench0", perf_cycles=2.2e9,
                 perf_ref_cycles=1.0e9, perf_ref_hz=2.0e9)])
        db = self.res.connect(":memory:")
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.res.ingest_run(db, "arm", root), 0)
        self.assertAlmostEqual(db.execute("SELECT effective_freq FROM perf").fetchone()[0], 4.4)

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
        db.execute("""INSERT INTO perf
                      (id, workload, engine, dataset, isa_build, env_hash, conformance_hash, qps, load_mode)
                      VALUES (42, 'W3', 'strawmann', 'sift1m', 'native', 'host', 'h', 1234, 'closed-loop')""")
        # Sanity: the old table has the index and no UNIQUE.
        self.assertIn("perf_by_workload", {r[1] for r in db.execute("PRAGMA index_list(perf)")})
        res._migrate(db)
        res._migrate(db)  # Opening it a second time must be idempotent.
        self.assertEqual(db.execute("SELECT id, qps, refusal FROM perf").fetchall(),
                         [(42, 1234, "legacy measurement")])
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

    def test_unrelated_or_ineligible_rows_do_not_produce_a_ratio(self):
        for mismatch in ({"env_hash": "other"}, {"session": "other"}, {"harness_hash": "other"},
                         {"load_mode": "open-loop"}, {"load_mode": None}, {"gate": "FAIL"}, {"foreign": "busy"},
                         {"status": "failed"}, {"session": ""}):
            with self.subTest(mismatch=mismatch), contextlib.closing(self.res.connect(":memory:")) as db:
                self.res.insert_conformance(db, {**self.CONF, "tier_reached": "T3",
                                                 "licenses_comparative": True})
                base = {"workload": "W3", "dataset": "sift1m", "isa_build": "avx512",
                        "env_hash": "e", "conformance_hash": "c1", "recall_at_10": 0.98,
                        "status": "ok", "gate": "pass", "session": "a", "harness_hash": "h",
                        "load_mode": "closed-loop"}
                self.res.insert_perf(db, {**base, "engine": "strawmann", "qps": 2000,
                                          "strawmann_commit": "abcdef123456-dirty"})
                self.res.insert_perf(db, {**base, "engine": "qdrant", "qps": 1000,
                                          "qdrant_version": "1.19.0", **mismatch})
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.res.compare(db, "W3")
                self.assertIn("NOT COMPARABLE", out.getvalue())
                self.assertNotIn("x qdrant", out.getvalue())

    def test_compare_picks_the_latest_pair_by_time_not_by_isa_name(self):
        import contextlib
        import io
        res = self.res
        db = res.connect(":memory:")
        self.addCleanup(db.close)
        res.insert_conformance(db, {**self.CONF, "tier_reached": "T3", "licenses_comparative": True})
        base = {"status": "ok", "gate": "pass", "session": "a", "harness_hash": "h",
                "load_mode": "closed-loop", "workload": "W3", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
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
        base = {"status": "ok", "gate": "pass", "session": "a", "harness_hash": "h",
                "load_mode": "closed-loop", "workload": "W7", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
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
        base = {"status": "ok", "gate": "pass", "session": "a", "harness_hash": "h",
                "load_mode": "closed-loop", "workload": "W3", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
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
        base = {"status": "ok", "gate": "pass", "session": "a", "harness_hash": "h",
                "load_mode": "closed-loop", "workload": "W3", "dataset": "sift1m", "env_hash": "e", "conformance_hash": "c1",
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
