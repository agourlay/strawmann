#!/usr/bin/env python3
"""Unit tests: §8's gate, exercised in both directions on a throwaway database.

A gate is only worth having if it refuses, and a refusal is only worth having
if it also *accepts* the good case: a check that rejects everything passes a
test suite that only ever feeds it bad rows, and then silently blocks the
pipeline it was meant to guard.
"""

from __future__ import annotations

import contextlib
import io
import unittest
from contextlib import closing

import results
from results import compare, connect, insert_conformance, insert_perf


class SinkGateTests(unittest.TestCase):
    def test_the_gate_accepts_a_licensed_row_and_refuses_the_rest(self):
        """Nine refusals, a re-ingest that replaces, and `compare` gating on T3
        with the latest matched pair."""
        with closing(connect(":memory:")) as db:
            self._check_sink(db)

    def _check_sink(self, db):
        conf = {
            "hash": "abc123", "dataset": "sift1m", "metric": "Euclid", "dim": 128,
            "qdrant_version": "1.19.0", "strawmann_commit": "deadbeef",
            "isa_build": "native", "tier_reached": "T1", "licenses_perf": True,
            "base_checksum": "7bf7", "query_checksum": "1eb6", "detail": "",
        }
        insert_conformance(db, conf)

        good = {
            "workload": "W3", "engine": "strawmann", "dataset": "sift1m",
            "isa_build": "native", "env_hash": "e0", "conformance_hash": "abc123",
            "strawmann_commit": "deadbeef",
            "session": "run", "harness_hash": "h", "gate": "pass", "status": "ok",
            "qps": 4095.0, "p50_us": 95.0, "p99_us": 154.0,
            "recall_at_10": 0.9817, "load_mode": "closed-loop",
        }
        insert_perf(db, good)
        n = db.execute("SELECT count(*) FROM perf").fetchone()[0]
        assert n == 1, n

        def refuses(row, because: str):
            try:
                insert_perf(db, row)
            except results.RejectedRow as e:  # by module: other suites reload it
                assert because in str(e), f"wrong reason for {because}: {e}"
                return
            raise AssertionError(f"accepted a row it should refuse: {because}")

        refuses({**good, "conformance_hash": None}, "no conformance hash")
        refuses({**good, "conformance_hash": "nosuch"}, "matches no recorded run")
        refuses({**good, "isa_build": "avx2"}, "never share a chart")
        refuses({**good, "dataset": "gist1m"}, "same build *on the same data*")
        # The other two thirds of "the same build".
        refuses({**good, "strawmann_commit": "cafebabe"}, "strawmann commit")
        refuses({**good, "strawmann_commit": None}, "no build identity")
        refuses({**good, "strawmann_commit": None, "qdrant_version": "1.18.0"}, "Qdrant '1.18.0'")
        insert_perf(db, {**good, "strawmann_commit": None, "qdrant_version": "1.19.0",
                         "engine": "qdrant-ok", "measured_at": "x"})
        # §7.4, the rule this project argues for most often.
        refuses({k: v for k, v in good.items() if k != "recall_at_10"},
                "QPS given without recall")
        # W0-W2 are plumbing: recall is not defined for them, so their exemption is
        # by name and has to keep working.
        insert_perf(db, {k: v for k, v in {**good, "workload": "W0"}.items()
                         if k != "recall_at_10"})

        insert_conformance(db, {**conf, "hash": "t0only", "tier_reached": "T0",
                                "licenses_perf": False})
        refuses({**good, "conformance_hash": "t0only"}, "does not license")

        assert db.execute("SELECT count(*) FROM perf").fetchone()[0] == 3

        # Re-ingesting the same measurement is a replace, not a second row.
        insert_perf(db, {**good, "measured_at": "2026-01-01T00:00:00Z", "qps": 4000.0})
        insert_perf(db, {**good, "measured_at": "2026-01-01T00:00:00Z", "qps": 4001.0})
        n = db.execute("SELECT count(*) FROM perf WHERE workload='W3' AND engine='strawmann' "
                       "AND measured_at='2026-01-01T00:00:00Z'").fetchone()[0]
        assert n == 1, f"duplicate ingest produced {n} rows"
        assert db.execute("SELECT qps FROM perf WHERE measured_at='2026-01-01T00:00:00Z'"
                          ).fetchone()[0] == 4001.0

        # `compare` picks the latest matched pair and gates on T3.
        def compare_text(wl: str) -> str:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                compare(db, wl)
            return buf.getvalue()

        insert_perf(db, {**good, "engine": "qdrant", "qps": 2000.0, "recall_at_10": 0.9820,
                         "measured_at": "2026-01-01T00:00:00Z"})
        out = compare_text("W3")
        assert "NOT COMPARABLE" in out and "T3" in out, out
        insert_conformance(db, {**conf, "hash": "t3ok", "tier_reached": "T3",
                                "licenses_comparative": True})
        insert_perf(db, {**good, "conformance_hash": "t3ok", "qps": 3000.0,
                         "measured_at": "2026-02-01T00:00:00Z"})
        insert_perf(db, {**good, "conformance_hash": "t3ok", "engine": "qdrant", "qps": 1000.0,
                         "recall_at_10": 0.9820, "measured_at": "2026-02-01T00:00:00Z"})
        out = compare_text("W3")
        assert "3.00x" in out and "t3ok" in out, out
        # Every row above is closed-loop, so §7.4's note must be there; it bound
        # the last SELECT column instead of `load_mode` and never printed.
        assert "closed-loop rows present" in out, out
        insert_perf(db, {**good, "conformance_hash": "t3ok", "engine": "qdrant", "qps": 1000.0,
                         "recall_at_10": 0.90, "measured_at": "2026-03-01T00:00:00Z"})
        out = compare_text("W3")
        assert "recall@10 differs" in out, out


if __name__ == "__main__":
    unittest.main()
