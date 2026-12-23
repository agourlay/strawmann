#!/usr/bin/env python3
"""Unit tests: the sweeps, the noise floor, the §8 sink and what they record."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from harness_fixtures import _reload, _row, good_stamp

from workloads import stamp_hash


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

    def test_reused_passes_and_mismatched_host_stamps_are_refused_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for rep in ("a", "b"):
                d = self._rep(root, rep, [_row("W3", 1)])
                (d / "run.json").write_text(json.dumps({"env_hash": rep}))
            for reps in (["a", "a"], ["a", "b"]):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(agg.main(["aggregate.py", "lbl", *reps]), 1)
            self.assertFalse((root / "bench/results/lbl").exists())

    def test_a_folded_floor_carries_the_stamp_its_readers_look_for(self):
        """`aggregate.py` writes the one floor measured on *this* binary.

        It wrote `rsd` and `reps` and nothing else, so a floor folded from a
        run's own repetitions could not say which harness configuration's
        spread it was, and `report.noise_provenance` fell to its "carries no
        harness stamp" branch, the generic caveat instead of the specific one.
        That is the gap the floor had until it was re-derived, in
        the one path that would have put it straight back.
        """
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
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            import recall
            reps = []
            for i, (imp, unk, mal, exc) in enumerate(
                    ((0, 0, 0, 0), (0, 2, 1, 0), (3, 0, 0, 4)), start=1):
                d = root / f"bench/results/lbl-rep{i}"
                d.mkdir(parents=True)
                (d / "recall.sift1m.bench2.json").write_text(json.dumps(
                    {"collection": "bench2", "dataset": "sift1m",
                     "oversampling": None, "rescore": None,
                     "points": [{"ef": 128, "recall_at_10": 0.99,
                                 "impossible_scores": imp, "unknown_ids": unk,
                                 "malformed_lists": mal, "excess": exc}]}))
                reps.append(f"lbl-rep{i}")
            dest = root / "bench/results/lbl"
            dest.mkdir(parents=True)
            agg.fold_recall(dest, reps, [])
            pt = json.loads((dest / "recall.sift1m.bench2.json").read_text())["points"][0]
            self.assertEqual((pt["impossible_scores"], pt["unknown_ids"],
                              pt["malformed_lists"], pt["excess"]), (3, 2, 1, 4))
            self.assertEqual(recall.load_recall_json("lbl", "sift1m", "bench2"), {})

    def test_a_second_fold_keeps_nothing_of_the_first(self):
        """A curve, a text recall or a floor this fold does not rewrite
        described other passes, and the report joined it to the new rows."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _reload(root)
            agg = importlib.reload(importlib.import_module("aggregate"))
            for rep in ("lbl-rep1", "lbl-rep2"):  # two passes measure no floor
                d = root / "bench/results" / rep
                d.mkdir(parents=True)
                (d / "rows.json").write_text(json.dumps([_row("W3", 100.0)]))
                (d / "run.json").write_text("{}")
                # `recall.stamp` set this one aside so that nothing joins it.
                (d / "recall.sift1m.bench2.mismatch.json").write_text('{"points": []}')
            dest = root / "bench/results/lbl"
            dest.mkdir()
            stale = ("recall.sift1m.bench2.json", "noise.json", agg.recall_mod.TEXT_RECALL_FILE)
            for name in stale:
                (dest / name).write_text("{}")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(agg.main(["aggregate.py", "lbl", "lbl-rep1", "lbl-rep2"]), 0)
            self.assertEqual(sorted(f.name for f in dest.iterdir()), ["rows.json", "run.json"])

    def test_a_folded_label_carries_w15s_recall(self):
        """`--reps 3` publishes the fold, and the sink refuses a row with a qps
        and no recall: W15's recall has to reach the folded label."""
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
        0.00% (bfb delivers the pinned rate to three decimals), which is what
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

    def test_a_row_the_candidate_did_not_measure_fails_the_comparison(self):
        """A candidate with W4 failed and W3 gone printed neither and exited 0,
        which `qdrant_ab.py` returns as its verdict."""
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = _reload(root)["regression"]
            noise = root / "noise.json"
            noise.write_text(json.dumps({"rsd": dict.fromkeys(("W3", "W4", "W5"), 0.01),
                                         "arms": ["new", "old"]}))
            # W20 was never measured in the baseline, so losing it is no news.
            old = [_row("W2", None), _row("W3", 1000.0), _row("W4", 1000.0), _row("W5", 1000.0),
                   _row("W20", None, status="n/a")]

            def compare(new: list[dict]) -> tuple[int, str]:
                self._rep(root, "old", old)
                self._rep(root, "new", new)
                args = type("A", (), {"baseline": "old", "candidate": "new",
                                      "noise": str(noise)})()
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    return reg.cmd_compare(args), buf.getvalue()
            self.assertEqual(compare(old[:4])[0], 0)
            rc, out = compare([_row("W2", None, status="FAILED"),
                               _row("W4", None, status="FAILED"), _row("W5", 1000.0)])
            self.assertEqual(rc, 1, out)
            self.assertIn("3 row(s) not measured in the candidate: W2 (FAILED), W3 (no row), "
                          "W4 (FAILED)", out)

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
