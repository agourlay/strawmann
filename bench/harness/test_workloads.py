#!/usr/bin/env python3
"""Unit tests: the workload table, its rows and what they record."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    FAKE_BFB,
    FullrunCase,
    Started,
    _reload,
    engine_start_stubbed,
    fullrun_patch,
    repoint_fullrun,
    repoint_workloads,
    workloads_patch,
)

import workloads


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))
        self.w = self.m["workloads"]
        # No engine, whatever the machine happens to be running.
        #
        # `run_one` samples the *real* host through `procstat.snapshot()`, so
        # these tests were a function of the operator's process list. Any
        # process whose `comm` starts with `qdrant` or `strawmann` — including
        # this developer's own `qdrant` debug build, which comes and goes as
        # their tests run — made `storage_path_for` shell out to `docker ps`
        # (breaking the subprocess-call count two tests assert) and made
        # `provenance.collect` record *that* engine, so `run.json` grew a
        # `qdrant` key and never the `strawmann` one the ISA test looks for.
        #
        # The failures were intermittent, looked exactly like a regression in
        # whatever had just been touched, and twice cost a bisect. A unit test
        # that consults the live machine is not a unit test.
        patch = mock.patch.object(self.m["procstat"], "engine_processes",
                                  return_value=[])
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_w11_is_last_concurrent_and_synthetic(self):
        t = self.w.table()
        # W11 is last: W11-steady runs before it, on a bench2 with nothing
        # pending, so that it stays below `rebuild_ratio` and W11 crosses it.
        w11 = t[-1]
        self.assertEqual(w11.id, "W11")
        self.assertEqual(t[-2].id, "W11-steady")
        self.assertIsNotNone(w11.background)
        self.assertNotIn("--fbin", w11.background, "fbin has exactly UPLOAD_N rows; "
                         "offset+i past it panics in bfb's fbin_reader")
        self.assertIn("--offset", w11.background)
        self.assertEqual(w11.background[w11.background.index("--offset") + 1],
                         str(self.w.UPLOAD_N + self.w.w11_steady_n()),
                         "W11 appends past W11-steady, which appends past the corpus")
        self.assertIn("--skip-wait-index", w11.background)
        self.assertIn("--search", w11.args)
        self.assertFalse(w11.recall_joinable)

    def test_the_two_write_rows_sit_on_opposite_sides_of_rebuild_ratio(self):
        """That is the whole point of having two of them.

        `collection.rebuild_ratio` is 0.10. W11-steady must stay under it and
        W11 must cross it, and the order is what decides: run after W11,
        W11-steady inherits ~9% pending and crosses with 11,100 of its own
        writes, so it measured a second rebuild and read *worse* than W11.
        """
        w = self.w
        t = w.table()
        rebuild_ratio = 0.10          # src/core/collection.zig
        covered = w.upload_n()

        steady, w11 = t[-2], t[-1]
        self.assertEqual((steady.id, w11.id), ("W11-steady", "W11"))

        # Contiguous appends, no gap and no overlap: ids run from the end of
        # the corpus to exactly `required_capacity`.
        s_off = int(steady.background[steady.background.index("--offset") + 1])
        w_off = int(w11.background[w11.background.index("--offset") + 1])
        self.assertEqual(s_off, covered)
        self.assertEqual(w_off, covered + w.w11_steady_n())
        self.assertEqual(w_off + w.w11_n(), w.required_capacity())

        # W11-steady runs on a collection W2 built, so nothing is pending and
        # its own writes are all that count.
        self.assertLess(w.w11_steady_n() / covered, rebuild_ratio,
                        "W11-steady must not provoke a rebuild")

        # W11 appends on top of it and crosses, as it always did.
        self.assertGreaterEqual((w.w11_steady_n() + w.w11_n()) / covered,
                                rebuild_ratio,
                                "W11 must still measure the rebuild path")

    def test_every_concurrent_writer_is_deferred_past_the_recall_sweeps(self):
        """A row with a background writer mutates a collection the sweeps read.

        `fullrun.MUTATING_ROWS` was the literal `["W11"]`, so adding
        `W11-steady` — a second appender to `bench2`, added for the same reason
        — ran it with the ordinary rows. `bench2` reached 1,050,000 points and
        the sweep refused against a ground truth describing 1,000,000.
        """
        import fullrun
        writers = {w.id for w in self.w.table() if w.background}
        self.assertIn("W11", writers)
        self.assertIn("W11-steady", writers)
        self.assertEqual(set(fullrun.mutating_rows()), writers)

    def test_collections_are_dropped_once_nothing_reads_them(self):
        """Derived from what reads them, not from a list kept in step by hand.

        strawmANN is resident: a collection costs its full arena from create to
        process exit. `bench1` is written by W1 and read by nothing afterwards
        — no row, no sweep, no later phase — so it held 7.08 GiB at the 1M tier
        for a measurement that had already finished.
        """
        w = self.w
        created = set(w.upload_collections())
        live = w.collections_read_after_rows()
        after_rows = set(w.collections_droppable_after_rows())
        after_sweeps = set(w.collections_droppable_after_sweeps())

        # bench1 is written by W1 and never read again.
        self.assertIn("bench1", after_rows)
        self.assertNotIn("bench1", live)

        # bench2 carries the mutating rows, which run last, so it is never
        # droppable at either point.
        self.assertNotIn("bench2", after_rows)
        self.assertNotIn("bench2", after_sweeps)

        # The swept quantized collections survive the rows and go after their
        # sweep, before the rebuild that W11 provokes.
        for c in ("bench6", "bench7", "bench8"):
            self.assertIn(c, live)
            self.assertNotIn(c, after_rows)
            self.assertIn(c, after_sweeps)

        # Every created collection is accounted for exactly once: dropped at
        # one of the two points or in its own phase, or still live at the end.
        isolated = w.isolated_collections()
        self.assertTrue(after_rows.isdisjoint(after_sweeps))
        self.assertTrue(isolated.isdisjoint(after_rows | after_sweeps))
        survivors = created - after_rows - after_sweeps - isolated
        self.assertEqual(survivors, {"bench2"})

    def test_w1s_collection_is_dropped_before_w2_rather_than_waited_on(self):
        """Qdrant indexes `bench1` in the background after W1's
        `--skip-wait-index` upload. The settle waited 180 s, gave up on 7.0
        cores, and W2's Time-to-Green shared the engine with that build. Nothing
        reads `bench1` again, so it is dropped between W1 and W2 instead.
        """
        import fullrun
        w = self.w
        self.assertEqual(w.rows_writing_dead_collections(), ["W1"])
        # Part of the settle discipline, so part of every row's stamp.
        self.assertEqual(w.harness_stamp()["engine_settle"]["dropped_not_settled"], ["W1"])

        stable = [x.id for x in w.table() if x.id not in fullrun.mutating_rows()]
        first, rest, early = fullrun.split_after_dead_writers(stable)
        self.assertEqual(first[-1], "W1")
        self.assertEqual(rest[0], "W2")
        self.assertEqual(first + rest, stable)
        self.assertEqual(early, ["bench1"])
        # A run that does not include W1 drops nothing early.
        self.assertEqual(fullrun.split_after_dead_writers(["W2", "W3"]), (["W2", "W3"], [], []))

    def test_the_sq8_sweep_runs_before_anything_can_evict_bench6(self):
        """Qdrant's `bench6` is file-backed, and W7-upload, W8-upload and W9's
        exact scan pushed it out of the page cache before the W6-ef sweep ran:
        150k to 250k major faults on the first passes and two ratios refused
        as drift. Nothing that uploads another collection or scans one whole
        may run between `bench6`'s upload and the end of its sweep.
        """
        rows = self.w.table()
        ids = [x.id for x in rows]
        start = ids.index("W6-upload")
        end = max(i for i, x in enumerate(ids) if x.startswith("W6-ef"))
        for x in rows[start + 1:end]:
            self.assertFalse(x.upload_only, f"{x.id} uploads between W6-upload and the sweep")
            self.assertNotIn("--search-exact", x.args, f"{x.id} scans between them")
            self.assertEqual(self.w.collection_of(x), "bench6", x.id)

    def test_w5_uses_distinct_dataset_queries(self):
        w5 = {x.id: x for x in self.w.table()}["W5"]
        self.assertEqual(w5.query_strategy, "random-sample")
        cfg = self.w.search_config(w5.query_collection, w5.query_strategy)
        self.assertIn("strategy: random-sample", cfg)
        self.assertIn("per-batch latency", "; ".join(self.w.static_notes(w5)))

    def test_every_creating_row_carries_collection_flags(self):
        # Under the default `equal-work` policy. `--segments` is deliberately
        # absent under `as-deployed`, which SegmentPolicyTests covers; the
        # thresholds are in both because they are a different axis.
        self.assertIs(self.w.SEGMENT_POLICY, self.w.SegmentPolicy.equal_work)
        for w in self.w.table():
            if w.upload_only:
                for f in ("--segments", "--indexing-threshold", "--full-scan-threshold",
                          "--on-disk-payload", "--distance"):
                    self.assertIn(f, w.args, f"{w.id} lacks {f}")
        stamp = self.w.harness_stamp()
        for k in ("metric", "query_source", "upload_n", "w11_n", "bfb_pin", "collection", "ef"):
            self.assertIn(k, stamp)
        self.assertEqual(stamp["collection"]["segments"], self.w.segments())
        # The name travels with the numbers, so a reader never has to infer
        # which experiment a stamp describes.
        self.assertEqual(stamp["collection"]["segment_policy"], "equal-work")

    def test_placement_flag_only_reaches_creating_rows_and_not_the_stamp(self):
        """§5.5: the engines' defaults differ, so an unconfigured run compares
        two residencies. Asking Qdrant for `cached` -- what it does anyway --
        makes it say so. It must stay out of the stamp: strawmANN cannot take
        `cached` without a `--data-dir`, so an arm-specific value there would
        give the two arms different hashes and refuse every ratio as STALE."""
        w = self.w
        t = {x.id: x for x in w.table()}
        # A creating row gains the flag.
        up = w.with_placement(t["W1"], "cached")
        self.assertEqual(up.args[-2:], ["--memory-vectors", "cached"])
        # A search row runs with --skip-setup and creates nothing.
        self.assertIn("--skip-setup", t["W4"].args)
        self.assertEqual(w.with_placement(t["W4"], "cached").args, t["W4"].args)
        # No placement asked for is the row untouched, not a flag with an
        # empty value.
        self.assertEqual(w.with_placement(t["W1"], None).args, t["W1"].args)
        # And the stamp must not mention a specific placement, or the two arms
        # diverge: this is the assertion that keeps the ratios alive.
        stamp = w.harness_stamp()
        self.assertIn("collection", w.STAMP_KEYS)
        self.assertNotIn("cached", json.dumps(stamp["collection"]))
        self.assertNotIn("pinned", json.dumps(stamp["collection"]))

    def test_load_mode_scroll_is_closed_loop(self):
        t = {x.id: x for x in self.w.table()}
        self.assertEqual(self.w.load_mode_of(t["W13"]), self.w.LoadMode.closed_loop)
        self.assertEqual(self.w.load_mode_of(t["W1"]), self.w.LoadMode.upload)
        # Open loop from the *fraction*, before the runner has resolved it into
        # a `--rps` flag: the table carries §4's intent and the flag arrives
        # only once W4 has been measured.
        self.assertEqual(self.w.load_mode_of(t["W4-sat50"]), self.w.LoadMode.open_loop)
        self.assertNotIn("--rps", t["W4-sat50"].args)
        # The reference is capped at the measured generator ceiling and the
        # fraction taken of that, so an engine faster than the generator does
        # not get an arm nobody offered (findings 32/33). Below the ceiling the
        # engine's own saturation is used, which is now the ordinary case:
        # 50% of 22,840 is 11,420, well under the 30,000 the fixed generator
        # delivers at 99%.
        resolved, rate = self.w.resolve_rps(t["W4-sat50"], 22840)
        self.assertEqual(rate, 11420)
        capped, capped_rate = self.w.resolve_rps(
            t["W4-sat50"], self.w.GENERATOR_CEILING_QPS * 4)
        self.assertEqual(capped_rate, int(self.w.GENERATOR_CEILING_QPS * 0.5))
        self.assertEqual(capped.args[-2:], ["--rps", str(capped_rate)])
        self.assertEqual(resolved.args[-2:], ["--rps", str(rate)])
        self.assertEqual(self.w.load_mode_of(resolved), self.w.LoadMode.open_loop)

    def test_open_loop_arms_are_a_fraction_of_measured_saturation(self):
        """§4: `--rps R` at R in {0.5, 0.7, 0.9} x measured saturation.

        These were the constants 500/1000/2000. strawmANN saturates above
        22,000 qps, so `--rps 500` offered 2% of capacity: no queue can form
        there, and the row measured the load generator rather than the engine.
        """
        t = {x.id: x for x in self.w.table()}
        self.assertEqual(sorted(x for x in t if x.startswith("W4-sat")),
                         ["W4-sat50", "W4-sat70", "W4-sat90"])
        self.assertEqual([t[f"W4-sat{p}"].rps_fraction for p in (50, 70, 90)],
                         [0.5, 0.7, 0.9])
        # No saturation is no rate, and no rate is no row: the harness must not
        # fall back to a constant, which is the thing being removed.
        self.assertEqual(self.w.resolve_rps(t["W4-sat90"], None)[1], None)
        self.assertEqual(self.w.resolve_rps(t["W4-sat90"], 0)[1], None)
        # The cap applies to the reference, not the rate. Capping the rate put
        # all three arms on the ceiling — one arm wearing three names.
        fast = [self.w.resolve_rps(t[f"W4-sat{p}"],
                                   self.w.GENERATOR_CEILING_QPS * 4)[1]
                for p in (50, 70, 90)]
        self.assertEqual(len(set(fast)), 3, f"arms collapsed onto the cap: {fast}")
        self.assertTrue(all(r <= self.w.GENERATOR_CEILING_QPS for r in fast), fast)
        # An engine slower than the ceiling still uses its own saturation.
        slow = [self.w.resolve_rps(t[f"W4-sat{p}"], 3000)[1] for p in (50, 70, 90)]
        self.assertEqual(slow, [1500, 2100, 2700])
        # A row with no fraction passes through untouched.
        self.assertEqual(self.w.resolve_rps(t["W4"], 22840), (t["W4"], None))

    def test_saturation_comes_from_this_run_then_the_last(self):
        import dataclasses
        d = Path(self.tmp.name) / "sat"
        d.mkdir(parents=True, exist_ok=True)
        R = self.w.Result
        ok = R(id="W4", status=self.w.Status.ok, seconds=1,
               load_start=0, load_end=0, foreign="", qps=9000.0)
        # This session wins over rows.json.
        (d / "rows.json").write_text(json.dumps(
            [{"id": "W4", "status": "ok", "qps": 1234.0}]))
        self.assertEqual(self.w.saturation_qps([ok], d), 9000.0)
        # Falling back to the previous run's rows.json.
        self.assertEqual(self.w.saturation_qps([], d), 1234.0)
        # A failed W4 is not a saturation, in either place.
        bad = dataclasses.replace(ok, status=self.w.Status.failed)
        (d / "rows.json").write_text(json.dumps(
            [{"id": "W4", "status": "FAILED", "qps": 1234.0}]))
        self.assertIsNone(self.w.saturation_qps([bad], d))
        self.assertIsNone(self.w.saturation_qps([], Path(self.tmp.name) / "nope"))

    def test_wall_qps_from_bfb_json(self):
        d = Path(self.tmp.name) / "r"
        d.mkdir()
        (d / "W4.json").write_text(json.dumps({
            "config": {"collection_name": "bench2"},
            "results": {"search": {"duration_secs": 1.61, "full_timings": [0.001] * 50000}}}))
        got = self.w.wall_qps_of(d, "W4")
        self.assertAlmostEqual(got["qps_wall"], 50000 / 1.61, places=2)
        self.assertLess(got["duration_s"], self.w.MIN_ROW_S)
        # Batched: requests x batch = queries.
        (d / "W5.json").write_text(json.dumps({
            "results": {"search": {"duration_secs": 5.0, "full_timings": [0.001] * 3125}}}))
        self.assertEqual(self.w.wall_qps_of(d, "W5", 16)["n_queries"], 50000)

    def test_scale_n(self):
        self.assertEqual(self.w.scale_n(["-n", "100", "-p", "1"], 4), ["-n", "400", "-p", "1"])
        self.assertEqual(self.w.scale_n(["-p", "1"], 4), ["-p", "1"])

    def test_backfill_does_not_invent_ef(self):
        w = self.w
        d = Path(self.tmp.name) / "bench/results/old"
        d.mkdir(parents=True)
        os.environ.pop("RESULTS_DIR", None)
        rows = [{"id": "W6", "status": "ok", "seconds": 1, "load_start": 0, "load_end": 0,
                 "foreign": "", "qps": 7872.0, "rps": 7872.0, "detail": ""}]
        (d / "rows.json").write_text(json.dumps(rows))
        (d / "W6.json").write_text(json.dumps({
            "config": {"collection_name": "bench6"},
            "results": {"search": {"duration_secs": 5.0, "full_timings": [0.001] * 50000}}}))
        self.assertEqual(w.backfill("old"), 0)
        got = json.loads((d / "rows.json").read_text())[0]
        self.assertIsNone(got["ef"], "backfill stamped today's ef onto a row that never stated one")
        self.assertEqual(got["collection"], "bench6")
        self.assertEqual(got["qps_bfb_median"], 7872.0)
        self.assertAlmostEqual(got["qps"], 10000.0)


    def test_on_disk_payload_is_false_as_spec_s2_says(self):
        w = self.w
        i = w.CREATE.index("--on-disk-payload")
        self.assertEqual(w.CREATE[i + 1], "false")
        self.assertEqual(w.collection_settings()["on_disk_payload"], "false")
        self.assertEqual(w.harness_stamp()["collection"]["on_disk_payload"], "false")

    def test_only_the_filtered_row_declares_a_payload_index_precondition(self):
        """Every filtered-search row, and no other, is checked for an index.

        The flag on the row is what makes `compare.py` read the index state
        back; a row that filters without declaring it would publish a full
        scan under the words "filtered search" and nothing would object.
        """
        w = self.w
        t = {x.id: x for x in w.table()}
        need = {x.id for x in w.table() if x.needs_payload_index}
        # Two selectivity grades since 2026-09-08, both filtered rows and both
        # therefore preconditioned on the index (docs/workloads.md W12 point 2)
        # — and the wide grade's `ef` ladder, which is the same filtered search
        # at five widths and needs the index for the same reason.
        self.assertEqual(need, {"W12-sel1", "W12-sel10"}
                         | {f"W12-{g}-ef{e}"
                            for g in ("sel1", "sel10")
                            for e in (32, 64, 128, 256, 512)})
        # Since 2026-09-03 the row asks for the index it depends on: neither
        # half carries the flag that used to deny it, on either engine.
        self.assertNotIn("--skip-field-indices", t["W12-sel1"].args)
        self.assertNotIn("--skip-field-indices", t["W12-sel10"].args)
        self.assertNotIn("--skip-field-indices", t["W12-upload"].args)
        self.assertFalse(w.payload_index_suppressed(t["W12-sel1"]))
        self.assertFalse(w.payload_index_suppressed(t["W12-sel10"]))
        # As its docstring says: no row in the table is suppressed.
        self.assertEqual([r for r in t if w.payload_index_suppressed(t[r])], [])

    def test_the_filtered_row_is_two_selectivity_grades_on_the_config_path(self):
        """docs/workloads.md W12 point 2: two grades, not one -- "an engine
        that picks well at one selectivity and badly at the other reports a
        single figure that is true of neither", and Qdrant's dispatch turns on
        exactly that threshold.

        Both on the config path, because only it sends a dataset query and a
        filter in the same request. The flag path's queries are
        `random_dense_vector`, which sit where no SIFT data lives, so no recall
        measured on the real query set describes them -- a filtered row there
        could never have its recall joined, which is why W12 had none.
        """
        w = self.w
        t = {x.id: x for x in w.table()}
        self.assertNotIn("W12", t, "the single ungraded row is gone")
        narrow, wide = t["W12-sel1"], t["W12-sel10"]
        for r in (narrow, wide):
            self.assertEqual(r.query_collection, "bench12")
            self.assertNotIn("-d", [str(x) for x in r.args],
                             f"{r.id}: the query file defines the width here")
        self.assertEqual(narrow.keyword_filter, ("a", w.W12_KEYWORDS, None))
        self.assertEqual(wide.keyword_filter, ("a", w.W12_KEYWORDS, w.W12_MATCH_ANY))
        # The upload generates the values the conditions select from, and at
        # the same cardinality: a filter drawing from a different one matches
        # no point, which reads as an engine returning nothing rather than as a
        # config that asked the wrong question.
        up = [str(x) for x in t["W12-upload"].args]
        self.assertEqual(int(up[up.index("-k") + 1]), w.W12_KEYWORDS)

    def test_both_grades_have_an_ef_ladder_for_a_matched_recall_read(self):
        """§7.4 compares at equal recall, and `report_data.frontier_points`
        gets there by joining `<prefix>-ef<ef>` rows to the sweep's recall at
        the same `ef`.

        W12-sel10 measured throughput at one `ef` only, so the comparison had
        nothing to interpolate: the engines landed 0.0100 apart in recall — the
        exact width of §7.4's band — and the row published a dash where the
        widest gap on the corpus is. The ladder is the missing half, and it must
        carry the same condition as the row it explains or it describes a
        different search.
        """
        w = self.w
        t = {x.id: x for x in w.table()}
        for grade in ("sel1", "sel10"):
            row = t[f"W12-{grade}"]
            for ef in (32, 64, 128, 256, 512):
                r = t[f"W12-{grade}-ef{ef}"]
                self.assertEqual(r.keyword_filter, row.keyword_filter,
                                 f"{r.id} must filter as W12-{grade} does")
                self.assertEqual(r.query_collection, row.query_collection)
                # Every flag the row sends, with only the width changed —
                # asserted as the whole argv rather than field by field,
                # because checking `-n` and `ef` individually is what let
                # `-p 8` diverge: the rung then measured a different
                # concurrency and came in 3.49x above the row it reproduces.
                want = [str(x) for x in row.args]
                want[want.index("--search-hnsw-ef") + 1] = str(ef)
                self.assertEqual([str(x) for x in r.args], want,
                                 f"{r.id} must be W12-{grade}'s search at "
                                 f"another width")

    def test_the_narrow_grade_s_ladder_comes_first(self):
        """Rows run in *table* order, so the order is part of what a run
        measures — which is why `W11-steady` before `W11` is asserted rather
        than trusted to a comment.

        This order is not load-bearing, only legible: narrow before wide,
        matching `FILTER_GRADES`, the row pair and the report's labels. It is
        asserted because the block was first inserted at an anchor that
        happened to be the *end* of the wide grade's ladder, nothing objected,
        and the table read wide-then-narrow for a whole measurement run.
        """
        ids = [x.id for x in self.w.table()]
        first_sel1 = ids.index("W12-sel1-ef32")
        first_sel10 = ids.index("W12-sel10-ef32")
        self.assertLess(first_sel1, first_sel10,
                        "the narrow grade's ladder comes first")
        # Each ladder is contiguous and in ascending width, so the table reads
        # as two ladders rather than ten interleaved rows.
        for grade in ("sel1", "sel10"):
            got = [i for i in ids if i.startswith(f"W12-{grade}-ef")]
            self.assertEqual(got, [f"W12-{grade}-ef{e}"
                                   for e in (32, 64, 128, 256, 512)])
            at = [ids.index(i) for i in got]
            self.assertEqual(at, list(range(at[0], at[0] + len(at))),
                             f"{grade}'s ladder is contiguous")

    def test_the_generated_search_config_carries_the_condition(self):
        w = self.w
        wide = w.search_config("bench12", "from-start", ("a", 100, 10))
        for want in ("name: a", "type: keyword", "cardinality: 100", "match_any: 10"):
            self.assertIn(want, wide)
        # No `match_any` on the narrow grade: that absence is what makes it one
        # value rather than ten, so it is asserted rather than assumed.
        narrow = w.search_config("bench12", "from-start", ("a", 100, None))
        self.assertIn("cardinality: 100", narrow)
        self.assertNotIn("match_any", narrow)
        # And an unfiltered row's config is untouched.
        self.assertNotIn("filters", w.search_config("bench2"))

    def test_the_filtered_row_is_no_longer_cut_to_a_short_count(self):
        """`FILTERED_QUERIES` was 5,000 because a suppressed payload index made
        the row a full scan per query, and it outlived that reason.

        The cost was a row too short to be a measurement: at 5,000 it came in
        under `MIN_ROW_S`, so `--min-duration` scaled it, and the factor
        straddled the threshold -- 4x on strawmANN for 2.10 s against 2x on
        Qdrant for 1.96 s, short and published saying so. `--n-pin` freezes
        whichever side of 2 s the first pass landed on; a row long enough not to
        be scaled cannot land on either.
        """
        w = self.w
        t = {x.id: x for x in w.table()}
        args = t["W12-sel1"].args
        self.assertEqual(int(args[args.index("-n") + 1]), w.QUERIES,
                         "the filtered row searches the full query set")
        short = w.Result("W12-sel1", w.Status.ok, 3, 0, 0, "", qps=1.0, duration_s=1.96)
        self.assertEqual(w.min_duration_action(t["W12-sel1"], short, 0), "rerun",
                         "and if it ever is short again, it is still re-run")

    def test_the_mixed_rows_spread_their_append_across_the_search(self):
        """Unthrottled, bfb landed the whole append in the first 1-5% of the
        search, so both rows carried "the writer covered under 90% of either
        search" and measured the rebuild the append provoked rather than the
        concurrent write their own description promises.

        The volumes are the experiment -- W11 above `rebuild_ratio`,
        W11-steady deliberately below it -- so the throttle may move *when* the
        writes land and never how many of them there are.
        """
        w = self.w
        t = {x.id: x for x in w.table()}
        for wid, volume, span in (("W11-steady", w.w11_steady_n(), w.W11_STEADY_SPAN_S),
                                  ("W11", w.w11_n(), w.W11_SPAN_S)):
            bg = list(t[wid].background)
            self.assertIn("-T", bg, f"{wid} throttles its appender")
            rate = int(bg[bg.index("-T") + 1])
            batches = volume / int(bg[bg.index("-b") + 1])
            self.assertGreaterEqual(batches / rate, span,
                                    msg=f"{wid} should append over at least {span:.0f} s")
            self.assertLess(batches / rate, 2 * span,
                            msg=f"{wid} should append over about {span:.0f} s")
            self.assertEqual(int(bg[bg.index("-n") + 1]), volume,
                             f"{wid}'s write volume is untouched")

    def test_the_mixed_rows_search_a_count_only_the_clock_ends(self):
        """sift1m 1006: a count sized from 0930's rate covered 52% of the
        append once strawmANN ran 2.25x faster (findings 3)."""
        w = self.w
        t = {x.id: x for x in w.table()}
        for wid in ("W11-steady", "W11"):
            fg = list(t[wid].args)
            self.assertEqual(int(fg[fg.index("-n") + 1]), w.W11_SEARCH_N)
            # Even at 50,000 q/s the bound ends it first.
            self.assertGreater(w.W11_SEARCH_N, 50_000 * w.W11_MAX_SEARCH_S)
        fg = list(t["W3"].args)
        self.assertEqual(int(fg[fg.index("-n") + 1]), w.QUERIES)

    def test_the_search_stops_a_margin_after_the_append_or_at_the_bound(self):
        w = self.w
        # Writer still running: the bound.
        self.assertEqual(w.w11_stop_at(100.0, 101.0, None), 100.0 + w.W11_MAX_SEARCH_S)
        # A 60 s append ending at 161: a quarter of it more.
        self.assertAlmostEqual(w.w11_stop_at(100.0, 101.0, 161.0),
                               161.0 + w.W11_SEARCH_MARGIN * 60.0)
        # Not inside bfb's first second, even when the writer died at once.
        self.assertEqual(w.w11_stop_at(100.0, 100.0, 100.1), 101.0)
        # An append that outlasts the bound does not stretch the search.
        self.assertEqual(w.w11_stop_at(100.0, 101.0, 400.0), 100.0 + w.W11_MAX_SEARCH_S)

    def test_a_search_past_its_stop_is_interrupted_and_still_reports(self):
        """bfb exits 0 and writes its files on SIGINT; this stands in for it."""
        w = self.w
        prog = ("import signal, sys, time\n"
                "signal.signal(signal.SIGINT, lambda *a: (print('stopped'), sys.exit(0)))\n"
                "time.sleep(30)\n")
        t0 = time.monotonic()
        got = w.run_search_until([sys.executable, "-c", prog], lambda: t0 + 0.5, poll_s=0.05)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertEqual(got.returncode, 0)
        self.assertIn("stopped", got.stdout)
        self.assertTrue(got.clock_stopped)
        # A search that ends first is left alone, and the row is not told it
        # ended on the clock: its `-n` did.
        got = w.run_search_until([sys.executable, "-c", "print('done')"], lambda: t0 + 60)
        self.assertEqual((got.returncode, got.stdout.strip()), (0, "done"))
        self.assertFalse(got.clock_stopped)

    def test_a_search_that_exits_as_its_stop_arrives_did_not_end_on_the_clock(self):
        """`send_signal` does nothing to a process `poll` has reaped, so the
        flag was set for a search its own `-n` ended."""
        w = self.w
        sent = []

        class Exits:
            returncode = None
            polls = iter([None, 0])

            def poll(self):
                self.returncode = next(self.polls, 0)
                return self.returncode

            def send_signal(self, sig):
                sent.append(sig)

            def communicate(self):
                # Bounded, so a watcher that stops polling fails the test
                # instead of hanging it.
                deadline = time.monotonic() + 5
                while self.returncode is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                return "done", ""

        with mock.patch.object(w.subprocess, "Popen", lambda *a, **k: Exits()):
            got = w.run_search_until(["bfb"], lambda: 0.0, poll_s=0.01)
        self.assertEqual(sent, [])
        self.assertFalse(got.clock_stopped)

    def test_a_text_run_explains_its_capacity_by_its_corpus(self):
        """1014's BEIR runs read "covers 5,183 (W11-steady and W11 append 259 +
        1,037 on top of W2's 5,183 in bench2)" and "covers W4's sockets"."""
        w = self.w
        with workloads_patch(DATASET="scifact"), \
                mock.patch.object(w.paths, "is_text", lambda d: d == "scifact"):
            got = w.strawmann_start_requirements("strawmann", {"W15-upload", "W15-sat"})
            corpus = w.upload_n()
        self.assertEqual(len(got), 2, got)
        self.assertIn("the saturating client", got[0])
        self.assertIn(f"W15 loads {corpus:,} into {w.W15_COLLECTION}", got[1])
        self.assertNotIn("W11", got[1])

    def test_start_requirements_are_strawmanns_and_only_for_rows_that_need_them(self):
        """0925 printed both lines on all 18 invocations, Qdrant's included,
        and "appends 198,000 on top of W2's 990,000 ... reaches 1,237,500",
        a sum that left out W11-steady's 49,500."""
        w = self.w
        self.assertEqual(w.strawmann_start_requirements("qdrant", set()), [])
        self.assertEqual(w.strawmann_start_requirements("qdrant", {"W4", "W11"}), [])
        full = w.strawmann_start_requirements("strawmann", set())
        self.assertEqual(len(full), 2)
        self.assertIn("--connections", full[0])
        cap = full[1]
        self.assertIn(f"--capacity {w.required_capacity()}", cap)
        # The sum it states is the total it names.
        self.assertIn(f"{w.w11_steady_n():,} + {w.w11_n():,} on top of W2's {w.upload_n():,}", cap)
        self.assertEqual(w.w11_steady_n() + w.w11_n() + w.upload_n(), w.required_capacity())
        self.assertEqual(w.strawmann_start_requirements("strawmann-avx5", {"W3", "W10-ef64"}), [])
        only_w4 = w.strawmann_start_requirements("strawmann", {"W4-sat50"})
        self.assertEqual(len(only_w4), 1)
        self.assertIn("sockets", only_w4[0])
        only_w11 = w.strawmann_start_requirements("strawmann", {"W11-steady"})
        self.assertEqual(len(only_w11), 1)
        self.assertIn("--capacity", only_w11[0])
        # Given the engine's command line it checks instead of advising.
        need = w.required_capacity()
        met = w.strawmann_start_requirements(
            "strawmann", {"W4", "W11"},
            f"strawmann --port 6334 --capacity {need} --connections 64 --io-threads 1")
        self.assertTrue(all(line.startswith("  ok  ") for line in met), met)
        short = w.strawmann_start_requirements(
            "strawmann", {"W4", "W11"},
            f"strawmann --capacity {need - 1} --connections 4 --io-threads 1")
        self.assertTrue(all(line.startswith("  !! ") for line in short), short)

    def test_the_throttle_never_ends_the_append_before_its_span(self):
        """0925 resolved W11 at 431 s and ran it at 396 s: `-T` was rounded
        up from 4.59 to 5, and strawmANN's 490 s search outlived the writer
        (82% overlap)."""
        w = self.w
        self.assertEqual(w.w11_throttle(198_000, 431.0), math.floor(198_000 / w.W11_BATCH / 431.0))
        for points in (1, 49_500, 50_000, 198_000, 200_000):
            for span in (1.0, 19.0, 25.0, 60.0, 247.0, 256.0, 431.0, 612.0, 5_000.0):
                rate = w.w11_throttle(points, span)
                self.assertGreaterEqual(rate, 1)
                if points / w.W11_BATCH / span >= 1:
                    self.assertGreaterEqual(points / w.W11_BATCH / rate, span,
                                            f"{points} points over {span} s")

    def test_w11_policy_and_min_duration_exclusion(self):
        w = self.w
        t = {x.id: x for x in w.table()}
        self.assertEqual(t["W11"].ratio_policy, "search-during-write; no recall join")
        self.assertEqual(t["W3"].ratio_policy, "")
        short = w.Result("x", w.Status.ok, 1, 0, 0, "", qps=1.0, duration_s=0.5)
        self.assertEqual(w.min_duration_action(t["W3"], short, 0), "rerun")
        self.assertIsNone(w.min_duration_action(t["W3"], short, 2))
        self.assertIsNone(w.min_duration_action(t["W3"], w.Result("x", w.Status.ok, 3, 0, 0, "",
                                                                     qps=1.0, duration_s=3.0), 0))
        why = w.min_duration_action(t["W11"], short, 0)
        self.assertIsNotNone(why)
        self.assertNotEqual(why, "rerun")
        self.assertIn("re-append", why)

    def test_n_of_and_quant_of(self):
        w = self.w
        t = {x.id: x for x in w.table()}
        self.assertEqual(w.n_of(t["W3"]), w.QUERIES)
        self.assertEqual(w.n_of(t["W9"]), w.EXACT_QUERIES)
        import dataclasses
        self.assertEqual(w.n_of(dataclasses.replace(t["W3"], args=w.scale_n(t["W3"].args, 4))),
                         4 * w.QUERIES)
        self.assertEqual(w.quant_of(t["W7"]),
                         {"quantization_oversampling": 4.0, "quantization_rescore": True})
        self.assertEqual(w.quant_of(t["W6"]),
                         {"quantization_oversampling": None, "quantization_rescore": True})
        self.assertEqual(w.quant_of(t["W3"]),
                         {"quantization_oversampling": None, "quantization_rescore": None})

    def test_foreign_load_sees_a_foreign_python_and_not_the_harness(self):
        ours = ("python3 /home/x/strawmann/bench/harness/workloads.py run http://l qdrant",
                "uv run --project bench /home/x/strawmann/bench/harness/report.py lbl",
                "/usr/bin/python3 /home/x/strawmann/bench/setup.py check",
                "/home/x/strawmann/zig-out/isa/avx512/strawmann-avx512 --port 6334",
                "./qdrant --uri x")
        for cmd in ours:
            self.assertTrue(self.w._is_ours(cmd), cmd)
        for cmd in ("/usr/bin/python3 train.py --epochs 3", "rustc --crate-name foo"):
            self.assertFalse(self.w._is_ours(cmd), cmd)
        # bench/setup.py applies the same rule.
        setup = importlib.import_module("setup")
        self.assertFalse(setup.is_ours("/usr/bin/python3 train.py"))
        self.assertTrue(setup.is_ours("python3 /x/bench/harness/workloads.py run"))
        self.assertTrue(setup.is_ours("/x/zig-out/isa/base/strawmann-baseline --port 1"))
        self.assertFalse(setup.is_ours("uv run something-else"))
        # `ps` used to be exempt by prefix, which made every process whose
        # name starts with it -- psql, pserve, psi-notify -- invisible to the
        # gate. The sampler reads /proc and never runs ps.
        for f in (self.w._is_ours, setup.is_ours):
            self.assertFalse(f("psql -h db -c 'select 1'"))
            self.assertFalse(f("/usr/bin/psi-notify"))
            self.assertFalse(f("pserve app.ini"))
        # The row's own `perf stat` sidecar is ours to both; an operator's
        # `perf record` is not. One function, so the two cannot disagree.
        for f in (self.w._is_ours, setup.is_ours):
            self.assertTrue(f("perf stat -x, -e cycles -p 123"))
            self.assertFalse(f("perf record -g -p 123"))
        self.assertIs(self.w._OUR_SCRIPT_NAMES, setup.OUR_SCRIPT_NAMES)
        self.assertEqual(self.w._OUR_SCRIPTS[:-1], setup.OUR_SCRIPTS)
        # And the two samplers share one list rather than two copies of it.
        self.assertIs(self.w._OURS, setup.OURS)
        self.assertIs(self.w.FOREIGN_BUDGET_CORES, setup.FOREIGN_BUDGET_CORES)
        # The harness's own scripts, run from their directory: no path prefix.
        for f in (self.w._is_ours, setup.is_ours):
            self.assertTrue(f("./workloads.py run http://l qdrant"))
            self.assertTrue(f("python3 setup.py check"))
            self.assertTrue(f("/usr/bin/python3 ./workloads.py list"))
            self.assertFalse(f("./train.py"))

    def test_every_harness_driver_is_ours_by_basename(self):
        """The hand-kept list missed `nightrun.py`, `commit_ab.py` and
        `w9_ab.py` among others; it is now the directory."""
        setup = importlib.import_module("setup")
        here = Path(__file__).resolve().parent
        for py in here.glob("*.py"):
            if not py.name.startswith("test_"):
                self.assertIn(py.name, setup.OUR_SCRIPT_NAMES)
        for name in ("nightrun.py", "commit_ab.py", "w9_ab.py", "setup.py", "check.py"):
            self.assertTrue(setup.is_ours(f"python3 {name} x"), name)

    def _fake_bfb(self) -> Path:
        fake = Path(self.tmp.name) / "bfb"
        fake.write_text(FAKE_BFB)
        fake.chmod(0o755)
        repoint_workloads(self, BFB=fake)
        return fake

    def test_run_one_records_stamp_n_quant_and_overlap(self):
        # A stand-in bfb, so `run_one` runs end to end and the row carries what
        # the comparison needs, without an engine.
        w = self.w
        self._fake_bfb()
        t = {x.id: x for x in w.table()}
        results = Path(self.tmp.name) / "r"
        results.mkdir()
        stamp = w.harness_stamp()
        r = w.run_one(w.RowRequest(t["W7"], "http://localhost:1", results, [], stamp=stamp))
        self.assertEqual(r.status, w.Status.ok, r.detail)
        self.assertEqual(r.n_requested, w.QUERIES)
        self.assertEqual(r.harness_hash, w.stamp_hash(stamp))
        self.assertNotIn("-n ", r.notes)
        self.assertEqual((r.quantization_oversampling, r.quantization_rescore), (4.0, True))
        # W7 carries a policy since findings 24: binary quantization is unusable
        # at d=128, so the row is a characterisation and gets no ratio.
        # W7's refusal moved to `compare.RECALL_FLOOR`, which reads the measured
        # recall instead of asserting a claim about d=128 onto every dataset.
        self.assertEqual(r.ratio_policy, "")
        self.assertIsNone(r.write_overlap_pct)
        # --n-factor changes the effective -n, recorded and noted; not the hash.
        r4 = w.run_one(w.RowRequest(t["W3"], "http://localhost:1", results, [],
                                     n_factor=4, stamp=stamp))
        self.assertEqual(r4.n_requested, 4 * w.QUERIES)
        self.assertEqual(r4.harness_hash, w.stamp_hash(stamp))
        self.assertIn(f"-n {4 * w.QUERIES} (4x the table's {w.QUERIES})", r4.notes)
        # W11: the append finishes at a fifth of the search, and the row is
        # measured over the append alone: the qps is the searches stamped
        # while it ran, and the whole search's stays beside it.
        r11 = w.run_one(w.RowRequest(t["W11"], "http://localhost:1", results, [],
                                      stamp=stamp))
        self.assertEqual(r11.status, w.Status.ok, r11.detail)
        self.assertEqual(r11.ratio_policy, "search-during-write; no recall join")
        self.assertIsNotNone(r11.write_window_s)
        self.assertLess(r11.write_window_s, 0.5)
        self.assertIsNotNone(r11.qps_search)
        self.assertIn("qps over the", r11.notes)
        self.assertEqual(r11.qps_basis, "write-window")
        self.assertEqual(r.qps_basis, "")
        self.assertIn("append finished", r11.notes)
        self.assertIsNotNone(r11.write_overlap_pct)
        # A row with no writer is not windowed.
        self.assertIsNone(r.write_window_s)
        # ...and no stamp given, no hash invented.
        self.assertIsNone(
            w.run_one(w.RowRequest(t["W3"], "http://localhost:1", results, [])).harness_hash)

    def test_a_rerun_does_not_inherit_the_previous_passs_json(self):
        """A re-run that wrote no JSON read the last pass's as its own: exit 0
        was filed ok on the old qps, and a failure kept the old latency and
        the old writer's figures."""
        w = self.w
        self._fake_bfb()
        t = {x.id: x for x in w.table()}
        results = Path(self.tmp.name) / "r"
        results.mkdir()
        for rid in ("W3", "W11"):
            self.assertEqual(w.run_one(w.RowRequest(t[rid], "http://l", results, [])).status,
                             w.Status.ok)
        self.assertTrue((results / "W11-write.json").exists())
        for rc, want in ((0, w.Status.no_output), (1, w.Status.failed)):
            silent = Path(self.tmp.name) / "bfb"
            silent.write_text(f"#!/bin/sh\nexit {rc}\n")
            r3 = w.run_one(w.RowRequest(t["W3"], "http://l", results, []))
            self.assertEqual(r3.status, want)
            self.assertIsNone(r3.qps)
            self.assertEqual(r3.latency, {})
            r11 = w.run_one(w.RowRequest(t["W11"], "http://l", results, []))
            self.assertIsNone(r11.background_pps)
            self._fake_bfb()
            w.run_one(w.RowRequest(t["W3"], "http://l", results, []))
            w.run_one(w.RowRequest(t["W11"], "http://l", results, []))

    def test_the_isolated_encodings_have_rows_on_every_corpus(self):
        """Binary's 2- and 1.5-bit encodings and TurboQuant's four widths,
        each in its own phase (`isolated_groups`), so dbpedia-openai-1m's arm
        never holds them beside the table's."""
        w = self.w
        ids = [x.id for x in w.table()]
        for rid, _, _, _ in w.ISOLATED_ENCODINGS:
            self.assertIn(f"{rid}-upload", ids)
            self.assertIn(rid, ids)
        t = {x.id: x for x in w.table()}
        self.assertEqual(w.collection_of(t["W7-2bit"]), "bench7b2")
        self.assertEqual(w.collection_of(t["W14-4bit"]), "bench14t4")
        self.assertIn("binary1p5bit", [str(a) for a in t["W7-1p5bit-upload"].args])
        self.assertIn("turbo1p5bit", [str(a) for a in t["W14-1p5bit-upload"].args])
        # Searched as W7 is: same ef, limit, oversampling and rescore.
        colls = {"bench7", *(c for *_, c in w.ISOLATED_ENCODINGS)}
        strip = lambda x: [str(a) for a in x.args if str(a) not in colls]
        for rid, *_ in w.ISOLATED_ENCODINGS:
            self.assertEqual(strip(t["W7"]), strip(t[rid]), rid)
        with workloads_patch(upload_n=lambda: 990_000), \
                workloads_patch(DIM=1536):
            self.assertEqual(len(w.isolated_encoding_rows("W14-")), 8)
        self.assertEqual(w.isolated_collections(), {c for *_, c in w.ISOLATED_ENCODINGS})
        # Every oversampling policy treats them as it treats W7.
        self.assertIn("bench14t15", w.quantized_collections())
        pool = w._pool_oversampling(t["W14-2bit"])
        self.assertEqual(w.quant_of(pool)["quantization_oversampling"],
                         w.quant_of(w._pool_oversampling(t["W7"]))["quantization_oversampling"])

    def test_the_main_recall_sweep_leaves_the_isolated_collections_to_their_phase(self):
        import recall
        got = recall.default_collections()
        self.assertIn("bench7", got)
        self.assertFalse(set(got) & self.w.isolated_collections())

    def test_the_write_window_counts_only_searches_inside_the_append(self):
        w = self.w
        # 10 q/s for 20 s from t=100 s, the writer from 104 to 110: six
        # seconds, 60 searches, 10 q/s, whatever the search did either side.
        stamps = [1000 * (100 + 0.1 * (i + 1)) for i in range(200)]
        qps, span = w.write_window_qps(stamps, 1, 104.0, 110.0)
        self.assertAlmostEqual(span, 6.0)
        self.assertAlmostEqual(qps, 10.0, places=1)
        # Batched requests count their queries.
        self.assertAlmostEqual(w.write_window_qps(stamps, 8, 104.0, 110.0)[0], 80.0, places=0)
        # A search that ended first: clipped to its own last completion.
        qps, span = w.write_window_qps(stamps, 1, 104.0, 150.0)
        self.assertAlmostEqual(span, 16.0)
        # One that started after the writer: clipped to its first.
        self.assertAlmostEqual(w.write_window_qps(stamps, 1, 50.0, 110.0)[1], 9.9)
        # No search inside the append is no measurement, not zero.
        self.assertIsNone(w.write_window_qps(stamps, 1, 130.0, 140.0))
        self.assertIsNone(w.write_window_qps([], 1, 104.0, 110.0))

    def test_a_row_that_did_not_measure_carries_no_counters(self):
        """laion 1111's FAILED W16 rows rendered counters from a 0 s window."""
        import perfstat

        import procstat
        perf = dict.fromkeys(perfstat.PERF_FIELDS, 1.0)
        blanked = (procstat.SCHED_FIELDS + procstat.IO_FIELDS + procstat.PSI_FIELDS
                   + procstat.RSS_FIELDS)
        io = dict.fromkeys(blanked, 2.0) | {"rss_peak_bytes": 7}
        for st in (workloads.Status.failed, workloads.Status.no_output):
            p2, io2 = workloads.unmeasured_blanked(st, perf, io, "default")
            # `blank` keeps the event set's name; no counter is a number.
            self.assertFalse([k for k, v in p2.items() if isinstance(v, (int, float))])
            self.assertEqual([k for k in blanked if io2[k] is not None], [])
            self.assertEqual(io2["rss_peak_bytes"], 7)
        same = workloads.unmeasured_blanked(workloads.Status.ok, perf, io, "default")
        self.assertEqual(same, (perf, io))

    def test_huge_pages_reads_the_rollup_and_is_blank_without_one(self):
        import procstat
        roll = ("Rss:  100 kB\nAnonHugePages:  4096 kB\nFilePmdMapped:  2048 kB\n")
        with mock.patch.object(procstat, "_read", lambda p: roll if p.endswith("smaps_rollup") else None):
            self.assertEqual(procstat.huge_pages(1),
                             {"anon_huge_bytes": 4096 * 1024, "file_pmd_bytes": 2048 * 1024})
        self.assertEqual(procstat.huge_pages(None), dict.fromkeys(procstat.HUGE_FIELDS))

    def test_memory_state_reads_meminfo_and_the_engines_swap(self):
        """findings 62: the fast first pass was the one under memory pressure,
        and no row said what the host's memory was."""
        import procstat
        files = {"/proc/meminfo": "MemTotal: 64000000 kB\nMemAvailable: 1000 kB\n"
                                  "SwapTotal: 8000 kB\nSwapFree: 3000 kB\n",
                 "/proc/7/status": "Name: strawmann\nVmSwap:     12 kB\n"}
        none = dict.fromkeys(procstat.MEMORY_FIELDS)
        with mock.patch.object(procstat, "_read", files.get), \
                mock.patch.object(procstat, "cgroup_dir", lambda pid: None):
            self.assertEqual(procstat.memory_state(7), {**none,
                                                        "mem_available_bytes": 1000 * 1024,
                                                        "swap_used_bytes": 5000 * 1024,
                                                        "engine_swap_bytes": 12 * 1024})
            self.assertEqual(procstat.memory_state(None)["engine_swap_bytes"], None)
        with mock.patch.object(procstat, "_read", lambda p: None):
            self.assertEqual(procstat.memory_state(7), dict.fromkeys(procstat.MEMORY_FIELDS))

    def test_memory_state_reads_the_reclaim_counters_host_wide_and_the_engines(self):
        """h-and-m 1116: 186 MiB of the engine's file pages went between two
        rows, and nothing said who took them."""
        import procstat
        files = {"/proc/vmstat": "nr_free_pages 9\npswpout 3175\npgsteal_kswapd 47616\n"
                                 "pgsteal_direct 0\nworkingset_refault_file 12\nbad x\n",
                 "/cg/memory.stat": "anon 1\npgsteal 47616\nworkingset_refault_file 0\n"}
        with mock.patch.object(procstat, "_read", files.get), \
                mock.patch.object(procstat, "cgroup_dir", lambda pid: Path("/cg")):
            got = procstat.memory_state(7)
        self.assertEqual({k: got[k] for k in (*procstat.VMSTAT_KEYS.values(),
                                              *procstat.CGROUP_MEMORY_KEYS.values())},
                         {"vm_pswpout": 3175, "vm_pgsteal_kswapd": 47616,
                          "vm_pgsteal_direct": 0, "vm_refault_file": 12,
                          "engine_cg_pgsteal": 47616, "engine_cg_refault_file": 0})
        with mock.patch.object(procstat, "_read", files.get):
            got = procstat.memory_state(None)
        self.assertEqual(got["vm_pswpout"], 3175)
        self.assertIsNone(got["engine_cg_pgsteal"])
        # Every field lands on the row's schema, so the sink keeps it.
        import row_schema
        names = {f.name for c in vars(row_schema).values() if isinstance(c, type)
                 and hasattr(c, "__dataclass_fields__") for f in c.__dataclass_fields__.values()}
        self.assertLessEqual(set(procstat.MEMORY_FIELDS), names)

    def test_search_completions_reads_bfbs_timestamps_and_skips_the_rest(self):
        p = Path(self.tmp.name) / "s.jsonl"
        p.write_text('{"timestamp": 1.5, "request_latency": 0.1}\n'
                     'not json\n{"delay": 3.0}\n{"timestamp": 2.5}\n')
        self.assertEqual(self.w.search_completions(p), [1.5, 2.5])
        self.assertEqual(self.w.search_completions(p.with_name("missing")), [])
        self.assertEqual(self.w.search_completions(None), [])

    def test_w11_writer_failure_and_reaper_exception_are_on_the_row(self):
        # A writer that exits non-zero fails the row and still times its exit;
        # a reaper that raises is recorded on the row rather than lost (the
        # row used to die on a KeyError for the missing end time).
        w = self.w
        fake = self._fake_bfb()
        fake.write_text(FAKE_BFB.replace("    time.sleep(0.1)\n", "    time.sleep(0.1)\n    sys.exit(3)\n", 1))
        t = {x.id: x for x in w.table()}
        results = Path(self.tmp.name) / "r"
        results.mkdir()
        r = w.run_one(w.RowRequest(t["W11"], "http://localhost:1", results, []))
        self.assertEqual(r.status, w.Status.failed)
        self.assertIn("concurrent append failed", r.detail)
        self.assertIsNotNone(r.overlap_s)
        self.assertLess(r.overlap_s, 0.4)

        class Boom(w.subprocess.Popen):
            def communicate(self, *a, **k):
                if "--skip-create" in self.args:  # the writer only
                    raise RuntimeError("boom")
                return super().communicate(*a, **k)

        with mock.patch.object(w.subprocess, "Popen", Boom):
            r = w.run_one(w.RowRequest(t["W11"], "http://localhost:1", results, []))
        self.assertEqual(r.status, w.Status.failed)
        self.assertIn("RuntimeError: boom", r.detail)
        self.assertIn("append reaper failed: RuntimeError: boom", r.notes)
        self.assertIsNotNone(r.write_overlap_pct)

    def test_percentiles_are_ceil_nearest_rank(self):
        w = self.w
        xs = [1e-6 * (i + 1) for i in range(5)]           # 1..5 µs
        got = w.percentiles_us(xs)
        # rank ceil(0.5 * 5) = 3 -> the third value; round() gave the second.
        self.assertAlmostEqual(got["p50"], 3.0)
        self.assertAlmostEqual(got["p99"], 5.0)
        xs = [1e-6 * (i + 1) for i in range(3125)]        # W5's batch count
        got = w.percentiles_us(xs)
        self.assertAlmostEqual(got["p50"], 1563.0)        # ceil(1562.5)
        self.assertAlmostEqual(got["p95"], 2969.0)        # ceil(2968.75)
        self.assertAlmostEqual(got["p99"], 3094.0)        # ceil(3093.75)
        self.assertAlmostEqual(got["p999"], 3122.0)       # ceil(3121.875)
        # Exactly 99.9% of n is the rank; in floats it came out a hair above
        # and ceil took the next sample.
        for n in (2_000, 50_000, 200_000):
            got = w.percentiles_us([1e-6 * (i + 1) for i in range(n)])
            self.assertAlmostEqual(got["p999"], 0.999 * n, msg=n)
            self.assertAlmostEqual(got["p99"], 0.99 * n, msg=n)

    def test_foreign_between_sees_only_what_ran_during_the_row(self):
        w = self.w
        S = w.CpuSample
        # pid 1: a long-idle process with a busy history (ps would say 95%);
        # pid 2: the engine; pid 3: a compiler that started inside the row;
        # pid 4: a kernel thread doing writeback; pid 5: our own harness.
        before = S(100.0, {1: (5000.0, "python3 train.py"), 2: (10.0, "./strawmann --port 1"),
                           4: (1.0, "kworker/0:1"), 5: (2.0, "python3 bench/harness/workloads.py run")},
                   busy_s=6000.0, kernel=frozenset({4}))
        after = S(110.0, {1: (5000.5, "python3 train.py"), 2: (30.0, "./strawmann --port 1"),
                          3: (7.0, "rustc --crate-name foo"), 4: (4.0, "kworker/0:1"),
                          5: (2.5, "python3 bench/harness/workloads.py run")},
                  busy_s=6000.0 + 0.5 + 20.0 + 7.0 + 3.0 + 0.5, kernel=frozenset({4}))
        # rustc alone is 0.70 cores, under the budget: `docs/decisions.md`
        # measures 1 core as inside run-to-run noise, so this is named in the
        # sample but is not a verdict.
        self.assertEqual(w.foreign_between(before, after), "")
        # 0.75, not 0.70: the long-idle `train.py` still burned 0.05 of a core
        # during the row, and the total is what the budget is compared against.
        self.assertEqual(w.foreign_between(before, after, budget_cores=0.5),
                         "0.75 cores: rustc(70%)")
        # A process that started and exited inside the row leaves no pid to
        # read; its time is on the system-wide line and counts toward the
        # total like any other. 0.70 + 0.40 crosses one core.
        gone = w.CpuSample(after.t, after.procs, after.busy_s + 4.0, after.kernel)
        self.assertEqual(w.foreign_between(before, gone),
                         "1.15 cores: rustc(70%) exited-processes(40%)")
        # ...unless it was our own reaped child: bfb starts and exits inside
        # every row, so its time is on the system-wide line at `after` and
        # nowhere else. The first gated row after the per-pid rewrite came
        # back as `exited-processes(124%)`, i.e. bfb's own 16 threads.
        ours_gone = w.CpuSample(after.t, after.procs, after.busy_s + 4.0, after.kernel,
                                children_s=before.children_s + 4.0)
        self.assertEqual(w.foreign_between(before, ours_gone), "")
        # A reused pid does not inherit its predecessor's time: cc1 is 0.30,
        # so with rustc the total is 1.00 and still not *over* the budget.
        reused = w.CpuSample(after.t, {**after.procs, 1: (3.0, "cc1 x.c")}, after.busy_s,
                             after.kernel)
        self.assertEqual(w.foreign_between(before, reused), "")
        self.assertIn("cc1(30%)", w.foreign_between(before, reused, budget_cores=0.5))
        self.assertEqual(w.foreign_between(before, before), "")

    def test_a_process_that_re_executes_in_place_is_not_a_reused_pid(self):
        """An unattended upgrade re-executed systemd during h-and-m 1112: pid
        1's command line gained `--deserialize=198`, the change was read as
        pid reuse, and its lifetime CPU was charged to one 48 s row as
        `24.13 cores: systemd(2399%)`. The start time tells the two apart."""
        w = self.w
        setup = importlib.import_module("setup")
        before = w.CpuSample(0.0, {1: (1100.0, "/sbin/init splash", 12)}, 0.0, frozenset())
        reexec = "/usr/lib/systemd/systemd --system --deserialize=198"
        after = w.CpuSample(48.0, {1: (1150.0, reexec, 12)}, 50.0, frozenset())
        self.assertEqual(w.foreign_between(before, after), "1.04 cores: systemd(104%)")
        quiet = w.CpuSample(48.0, {1: (1100.5, after.procs[1][1], 12)}, 0.5, frozenset())
        self.assertEqual(w.foreign_between(before, quiet), "")
        # Another start time is another process, whatever it is called.
        reused = w.CpuSample(48.0, {1: (60.0, "/sbin/init splash", 99)}, 60.0, frozenset())
        self.assertEqual(w.foreign_between(before, reused), "1.25 cores: init(125%)")
        # The gate's two readers go by the same rule.
        b, a = before.procs, after.procs
        self.assertAlmostEqual(setup.foreign_cores(b, a, 48.0), 50.0 / 48.0)
        self.assertEqual(setup.busy_processes(b, a, 48.0), ["systemd(104%)"])
        self.assertAlmostEqual(setup.foreign_cores(b, reused.procs, 48.0), 60.0 / 48.0)
        # Without a start time on either side, the command line still decides.
        self.assertEqual(setup.cpu_before((5.0, "a"), (9.0, "a")), 5.0)
        self.assertEqual(setup.cpu_before((5.0, "a"), (9.0, "b", 3)), 0.0)
        self.assertEqual(setup.start_ticks("1 (a b) S " + " ".join(map(str, range(40)))), 18)
        self.assertIsNone(setup.start_ticks("1 (short) S 1 2"))
        self.assertEqual(len(setup.cpu_seconds()[os.getpid()]), 3)
        self.assertEqual(len(w.cpu_sample().procs[os.getpid()]), 3)

    def test_foreign_load_is_judged_as_a_total_not_per_process(self):
        """The verdict was each process against 20% of *one* core. It condemned
        0.2 cores, which `docs/decisions.md` measures as inside run-to-run
        noise, and it passed load made of many small processes, which the same
        calibration measures as costing real throughput."""
        w = self.w
        S = w.CpuSample
        # Ten processes at 15% of a core each: 1.5 cores, past the 3-cores-is-
        # +11% calibration's lower end, and not one of them would have crossed
        # a 20%-of-one-core test.
        before = S(0.0, {i: (0.0, f"worker{i}") for i in range(10)},
                   busy_s=0.0, kernel=frozenset())
        after = S(10.0, {i: (1.5, f"worker{i}") for i in range(10)},
                  busy_s=15.0, kernel=frozenset())
        got = w.foreign_between(before, after)
        self.assertTrue(got.startswith("1.50 cores"), got)
        self.assertIn("worker", got)
        # And a single process at a fifth of a core is no longer a verdict.
        one = S(10.0, {1: (2.0, "editor")}, busy_s=2.0, kernel=frozenset())
        self.assertEqual(w.foreign_between(S(0.0, {1: (0.0, "editor")}, 0.0, frozenset()),
                                           one), "")

    def test_foreign_load_under_the_budget_still_gets_a_verdict(self):
        """laion 1003's gate printed `busy: Xorg(7%)` and no verdict line."""
        setup = importlib.import_module("setup")
        b = {1: (0.0, "/usr/bin/Xorg")}
        busy = {1: (0.7, "/usr/bin/Xorg")}
        idle = {1: (0.0, "/usr/bin/Xorg")}
        real_read, real_sleep, real_cpu = setup.read, setup.time.sleep, setup.cpu_seconds
        setup.read = lambda p: "0.10 0.2 0.3 1/100 1" if "loadavg" in str(p) else real_read(p)
        hashes, outs = [], []
        try:
            for a in (busy, idle):
                env, err, state = setup.Env(lax=False), io.StringIO(), []
                setup.cpu_seconds = lambda a=a, state=state: a if state else b
                setup.time.sleep = lambda _, state=state: state.append(1)
                with contextlib.redirect_stderr(err):
                    setup.check_quiescent(env)
                self.assertEqual(env.failures, 0)
                hashes.append(env.hash())
                outs.append(err.getvalue())
        finally:
            setup.read, setup.time.sleep, setup.cpu_seconds = real_read, real_sleep, real_cpu
        self.assertIn("busy: Xorg(70%)", outs[0])
        self.assertRegex(outs[0], r"ok.*machine is quiescent: 0\.70 cores of foreign load")
        # A transient process list must not move the hash, verdict or not.
        self.assertEqual(hashes[0], hashes[1])

    def test_the_gate_names_the_cpu_count_in_its_verdict(self):
        """`cores` was rebound to the foreign-core sum before the verdict was
        printed, so env.txt archived "quiescent (load 0.4 over 0.03 cores)"."""
        setup = importlib.import_module("setup")
        b = {1: (0.0, "/usr/bin/Xorg")}
        a = {1: (0.05, "/usr/bin/Xorg")}
        env = setup.Env(lax=False)
        real_read, real_sleep, real_cpu = setup.read, setup.time.sleep, setup.cpu_seconds
        setup.cpu_seconds = lambda: b if not hasattr(setup, "_sampled2") else a
        setup.read = lambda p: "0.10 0.2 0.3 1/100 1" if "loadavg" in str(p) else real_read(p)
        setup.time.sleep = lambda _: setattr(setup, "_sampled2", True)
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                setup.check_quiescent(env)
        finally:
            setup.read, setup.time.sleep, setup.cpu_seconds = real_read, real_sleep, real_cpu
            delattr(setup, "_sampled2")
        self.assertEqual(env.failures, 0)
        verdict = next(x for x in err.getvalue().splitlines() if "quiescent" in x)
        self.assertIn(f"over {os.cpu_count() or 1} cores", verdict)
        self.assertNotIn("over 0.0", verdict)

    def test_a_load_only_gate_failure_waits_on_the_load_average(self):
        """"load X over N cores" with nobody named is the one-minute average
        still carrying the previous phase; the process sampler returns in one
        tick for it, so the retries used to burn out in fifteen seconds."""
        w = self.w
        readings = iter([80.0, 40.0, 8.0])
        slept = []
        with workloads_patch(load_per_core_pct=lambda: next(readings)), \
                mock.patch.object(w.time, "sleep", slept.append), \
                contextlib.redirect_stdout(io.StringIO()):
            w.settle_load_for_retry()
        self.assertEqual(len(slept), 2)

    def test_the_gate_sums_foreign_cores_too(self):
        """`bench/setup.py` and `workloads` must agree: a process the gate is
        willing to start a run alongside must not condemn every row it touches."""
        setup = importlib.import_module("setup")
        before = {1: (0.0, "rustc a.rs"), 2: (0.0, "./strawmann --port 1")}
        after = {1: (7.0, "rustc a.rs"), 2: (20.0, "./strawmann --port 1")}
        # 0.70 cores foreign; the engine's 2.0 cores are ours and excluded.
        self.assertAlmostEqual(setup.foreign_cores(before, after, 10.0), 0.7)
        self.assertLessEqual(setup.foreign_cores(before, after, 10.0),
                             setup.FOREIGN_BUDGET_CORES)
        # Still named, so the operator sees it.
        self.assertEqual(setup.busy_processes(before, after, 10.0), ["rustc(70%)"])

    def test_the_gate_reads_the_sampler_and_not_the_load_average(self):
        setup = importlib.import_module("setup")
        # Two cores of foreign load, over the budget by construction, so the
        # verdict below is about *which instrument* decided and not about the
        # threshold.
        b = {1: (0.0, "rustc a.rs")}
        a = {1: (20.0, "rustc a.rs")}
        # ...and the gate's verdict is that measurement, not the load average.
        # load1 is a one-minute decaying average: it read 1.15 on 12 cores,
        # inside the threshold, sixty seconds after this sampler had seen a
        # rustc at 102%, and the run that passed measured ten rows against it.
        env = setup.Env(lax=False)
        setup.cpu_seconds = lambda: b if not hasattr(setup, "_sampled") else a
        real_read, real_sleep = setup.read, setup.time.sleep
        setup.read = lambda p: "0.10 0.2 0.3 1/100 1" if "loadavg" in str(p) else real_read(p)
        setup.time.sleep = lambda _: setattr(setup, "_sampled", True)
        try:
            setup.check_quiescent(env)
        finally:
            setup.read, setup.time.sleep = real_read, real_sleep
            delattr(setup, "_sampled")
        self.assertEqual(env.failures, 1)
        self.assertTrue(any("NOT quiescent" in x and "rustc" in x for x in [*env.lines, ""])
                        or env.failures == 1)
        # And which processes are busy is transient, so it must not reach the
        # hash: a run passed at hash 1cdcf393fa18f478 while every row
        # it recorded carried 473591cd7728f349.
        self.assertFalse([x for x in env.lines if "busy_processes" in x], env.lines)
        self.assertTrue([x for x in env.observed if "busy_processes" in x], env.observed)

    def test_smt_is_declared_and_not_a_verdict(self):
        """SMT on passes the gate, stays in the hash, and says which cpus pair.

        It stopped being a failure because §7.1 asks for SMT "explicitly on or
        off, declared per run"; it stays *hashed* because that declaration is
        what keeps an SMT-on row off the same chart as an SMT-off one.
        """
        setup = importlib.import_module("setup")
        env = setup.Env(lax=False)
        real_read = setup.read
        setup.read = lambda p: "on" if "smt/control" in str(p) else real_read(p)
        try:
            setup.check_smt(env)
        finally:
            setup.read = real_read
        self.assertEqual(env.failures, 0)
        self.assertIn("smt=on", env.lines)

    def test_smt_topology_names_the_pairing(self):
        """`--server-cpus` is raw cpu numbers, so which of them share a core
        decides whether `4-11` is eight cores or four cores twice over."""
        setup = importlib.import_module("setup")
        # This host: siblings N and N+12, each pair listed twice, once per cpu.
        pairs = [f"{n},{n + 12}" for n in range(12)] * 2
        self.assertEqual(setup.smt_topology(pairs),
                         "cpu N and cpu N+12 share a core (12 pairs)")
        # The range spelling is the same fact: /sys writes `0-1` where the
        # pair is contiguous, and reading it as one cpu named "0-1" would
        # have found no pairs at all.
        self.assertEqual(setup.smt_topology(["0-1", "2-3"]),
                         "cpu N and cpu N+1 share a core (2 pairs)")
        # No uniform stride, so the groups are named rather than summarised.
        self.assertEqual(setup.smt_topology(["0,1", "2,5"]),
                         "cpus sharing a core: 0,1 2,5")
        # SMT off: `thread_siblings_list` is one cpu per core, no pairs, and
        # the hint is omitted rather than printed empty.
        self.assertEqual(setup.smt_topology(["0", "1", "2"]), "")

    def test_build_identity_from_run_meta(self):
        w = self.w
        sm = {"strawmann": {"commit": "abc", "dirty": True, "binary_sha256": "1111",
                            "optimize": "ReleaseFast"},
              "isa_build": "avx512", "gate": "pass", "profile": "isolated"}
        self.assertEqual(w.build_identity(sm), {
            "gate": "pass", "profile": "isolated", "engine_build": "abc-dirty",
            "engine_binary": "1111", "isa_build": "avx512", "optimize": "ReleaseFast",
            # A binary built before `-Dvisited` existed says nothing about it,
            # which is the honest value rather than the default's name.
            "visited_set": None})
        qd = {"qdrant": {"version": "1.19.0", "digest": "sha256:ff"}, "gate": "FAIL",
              "profile": "as-deployed"}
        self.assertEqual(w.build_identity(qd)["engine_build"], "1.19.0")
        self.assertEqual(w.build_identity(qd)["engine_binary"], "sha256:ff")
        self.assertIsNone(w.build_identity(qd)["isa_build"])
        self.assertIsNone(w.build_identity(qd)["optimize"])
        self.assertTrue(set(w.BUILD_KEYS) <= set(w.build_identity(sm)))

    def test_the_stamp_changes_when_the_settle_discipline_does(self):
        """A row measured settled is not comparable with one measured unsettled.

        The settle changes what the row *after* an upload measures — Qdrant's
        W3 moved 1,180/2,013/1,402 to 1,951/1,965/1,977 when it landed — and
        that row carries no local signal, since its own `engine_settle_s` is
        None. Without the discipline in the stamp, `compare.py` ratios a
        pre-settle label against a post-settle one and prints nothing, and
        `regression.py` keeps serving the pre-settle floor.
        """
        w = self.w
        base = w.harness_stamp()
        self.assertIn("engine_settle", base)
        self.assertIn("engine_settle", w.STAMP_KEYS)

        # Every knob that decides how quiet is quiet enough moves the hash.
        for key, value in (("cores", 0.5), ("window_s", 5.0),
                           ("stable", 1), ("timeout_s", 30.0)):
            other = dict(base)
            other["engine_settle"] = {**base["engine_settle"], key: value}
            self.assertNotEqual(w.stamp_hash(base), w.stamp_hash(other),
                                f"{key} does not reach the stamp")

        # And a stamp from before the field existed is a disagreement, not a
        # match — which is what makes every published row stale rather than
        # silently comparable.
        legacy = {k: v for k, v in base.items() if k != "engine_settle"}
        self.assertNotEqual(w.stamp_hash(base), w.stamp_hash(legacy))

    def test_settle_engine_gives_up_rather_than_waiting_for_ever(self):
        """The three ways the wait ends, and what each records on the row.

        It is on by default now, so every upload row runs it. A wait that never
        returned would hang a nine-hour run at row three, and one that reported
        nothing would leave a reader unable to tell "settled at once" from
        "gave up after three minutes" -- which is the difference between a
        quiet engine and an engine that never stopped working.
        """
        w = self.w
        repoint_workloads(self, ENGINE_IDLE_WINDOW_S=0.01, ENGINE_IDLE_TIMEOUT_S=0.2,
                          ENGINE_IDLE_STABLE=2)
        real_cpu = w.procstat.cpu_seconds
        try:
            # No engine to watch: nulls, and no waiting at all.
            self.assertEqual(w.settle_engine(None, "W0-upload"),
                             {"engine_settle_s": None, "engine_settle_cores": None})

            # Quiet from the first window: returns as soon as it is sure, and
            # the bound is the *patched* timeout. Bounding against `real[1]`
            # (180 s, captured before the patch) passed for every outcome the
            # patched function can produce, including one that never exits
            # early at all.
            w.procstat.cpu_seconds = lambda _pid: 5.0          # never moves
            quiet = w.settle_engine(1, "W0-upload")
            self.assertLess(quiet["engine_settle_s"], w.ENGINE_IDLE_TIMEOUT_S)
            self.assertEqual(quiet["engine_settle_cores"], 0.0)

            # Busy for ever: bounded by the timeout, and the row says how much
            # of a core it was still using when the harness stopped waiting.
            # The ticker adds one core-second per 0.01 s window, so `cores` is
            # 100 — comfortably over the threshold, which is all this needs.
            ticking = itertools.count(0.0, 1.0)
            w.procstat.cpu_seconds = lambda _pid: next(ticking)
            with contextlib.redirect_stdout(io.StringIO()):
                busy = w.settle_engine(1, "W2")
            self.assertGreaterEqual(busy["engine_settle_s"], w.ENGINE_IDLE_TIMEOUT_S)
            self.assertGreater(busy["engine_settle_cores"], w.ENGINE_IDLE_CORES)

            # A wait that never returns is the regression this test exists for,
            # so the ticker is finite: a loop that ignored the timeout runs off
            # the end and fails here instead of hanging the suite — and
            # `scripts/check.py` runs unittest with no `timeout=`, so a hang is
            # a silent CI stall rather than a red assertion.
            budget = itertools.chain(
                (float(i) for i in range(int(w.ENGINE_IDLE_TIMEOUT_S /
                                            w.ENGINE_IDLE_WINDOW_S) + 20)),
                iter(lambda: (_ for _ in ()).throw(
                    AssertionError("settle_engine ran past its own timeout")), None))
            w.procstat.cpu_seconds = lambda _pid: next(budget)
            with contextlib.redirect_stdout(io.StringIO()):
                w.settle_engine(1, "W2")

            # The engine exits mid-watch — busy, then gone — which is the
            # realistic death. No `cores` for a process that is not there, and
            # no exception: the row after this one fails on its own.
            seq = iter([10.0, 12.0, None])
            w.procstat.cpu_seconds = lambda _pid: next(seq, None)
            with contextlib.redirect_stdout(io.StringIO()):
                gone = w.settle_engine(1, "W2")
            self.assertIsNotNone(gone["engine_settle_s"])
            self.assertIsNone(gone["engine_settle_cores"])

            # And the same path with the first window already gone, which is
            # where `cores` is None at the print and used to raise TypeError.
            w.procstat.cpu_seconds = lambda _pid: None
            with contextlib.redirect_stdout(io.StringIO()):
                first = w.settle_engine(1, "W2")
            self.assertIsNone(first["engine_settle_cores"])
        finally:
            w.procstat.cpu_seconds = real_cpu

    def test_an_upload_row_waits_for_the_engine_to_go_quiet(self):
        """bfb returns at green, and green is not idle.

        Measured on sift1m: W3 straight after W2 cost 528 us/query
        in the pass whose W2 happened to wait longest, and 5,024 us/query in
        the pass that waited least -- nine times the CPU for the same 50,000
        queries, with `sched_coverage` 0.897 against 0.140. That is Qdrant's
        optimizer still running, measured as if it were search, and it is
        findings 38's 28% spread on that row.

        Only upload rows settle, and only after their own numbers are closed,
        so what it protects is the row that comes next.
        """
        w = self.w
        self._fake_bfb()
        seen = []
        repoint_workloads(self, settle_engine=lambda pid, what: (seen.append(what) or
                                                                 {"engine_settle_s": 4.0,
                                                                  "engine_settle_cores": 0.01}))
        t = {x.id: x for x in w.table()}
        results = Path(self.tmp.name) / "settle"
        results.mkdir(parents=True, exist_ok=True)
        up = w.run_one(w.RowRequest(t["W0-upload"], "http://localhost:1", results, [],
                                    warmup=False))
        self.assertEqual(seen, ["W0-upload"], "an upload row must settle")
        self.assertEqual(up.engine_settle_s, 4.0)
        seen.clear()
        search = w.run_one(w.RowRequest(t["W3"], "http://localhost:1", results, [],
                                        warmup=False))
        self.assertEqual(seen, [], "a search row must not settle")
        self.assertIsNone(search.engine_settle_s)

    def test_run_one_stamps_the_build_and_warms_up_first(self):
        w = self.w
        self._fake_bfb()
        t = {x.id: x for x in w.table()}
        results = Path(self.tmp.name) / "r"
        results.mkdir()
        build = w.build_identity({"strawmann": {"commit": "abc", "binary_sha256": "11"},
                                  "isa_build": "avx2", "gate": "pass", "profile": "isolated"})
        seen = []
        real_run = w.subprocess.run

        def spy(cmd, **kw):
            seen.append(list(cmd))
            return real_run(cmd, **kw)

        with mock.patch.object(w.subprocess, "run", spy):
            r = w.run_one(w.RowRequest(t["W3"], "http://localhost:1", results, [], build=build))
        self.assertEqual(r.status, w.Status.ok, r.detail)
        self.assertEqual((r.engine_build, r.engine_binary, r.isa_build, r.gate, r.profile),
                         ("abc", "11", "avx2", "pass", "isolated"))
        # Warm-up first, discarded, at WARMUP_N and to its own JSON; then the
        # measured pass at the table's -n.
        self.assertEqual(len(seen), 2, seen)
        warm, measured = seen
        self.assertEqual(warm[warm.index("-n") + 1], str(w.WARMUP_N))
        self.assertTrue(warm[warm.index("--json") + 1].endswith("W3.warmup.json"))
        self.assertEqual(measured[measured.index("-n") + 1], str(w.QUERIES))
        self.assertTrue(measured[measured.index("--json") + 1].endswith("W3.json"))
        self.assertIsNotNone(r.warmup_s)
        # `--no-warmup`: one pass, and the row says there was no warm-up.
        seen.clear()
        with mock.patch.object(w.subprocess, "run", spy):
            r = w.run_one(w.RowRequest(t["W3"], "http://localhost:1", results, [], warmup=False))
        self.assertEqual(len(seen), 1)
        self.assertIsNone(r.warmup_s)
        # An upload row is never run twice: no `-n` scaling, no second create.
        self.assertIsNone(w.warmup_command(["bfb", "--json", "x"], results, "W1"))
        with mock.patch.object(w.subprocess, "run", spy):
            w.run_one(w.RowRequest(t["W1"], "http://localhost:1", results, []))
        self.assertEqual(len(seen), 2)   # the previous one plus this single pass

    def test_a_row_that_did_not_measure_is_a_non_zero_exit(self):
        """`main` returned 0 unconditionally, and three callers test the code.

        `isa_sweep.py` says why it started to: "a failed arm used to leave an
        empty result directory while the sweep printed 'sweep complete'". A run
        against an engine that was never up wrote 26 FAILED rows and exited 0.
        """
        w = self.w
        ok = w.Result(id="W3", status=w.Status.ok, seconds=1, load_start=0,
                      load_end=0, foreign="", qps=1.0, rps=1.0, detail="", notes="")
        declined = w.Result(id="W12", status=w.Status.not_applicable, seconds=0,
                            load_start=0, load_end=0, foreign="", qps=None,
                            rps=None, detail="", notes="")
        failed = w.Result(id="W4", status=w.Status.failed, seconds=0, load_start=0,
                          load_end=0, foreign="", qps=None, rps=None, detail="",
                          notes="")
        no_out = w.Result(id="W5", status=w.Status.no_output, seconds=0,
                          load_start=0, load_end=0, foreign="", qps=None,
                          rps=None, detail="", notes="")

        def unmeasured(rows):
            return [r.id for r in rows
                    if r.status in (w.Status.failed, w.Status.no_output)]

        # `n/a` is the engine declining a construct §2 has not built, which W12
        # does on every run. It is not a failure and must not fail the run.
        self.assertEqual(unmeasured([ok, declined]), [])
        self.assertEqual(unmeasured([ok, failed, declined]), ["W4"])
        self.assertEqual(unmeasured([failed, no_out]), ["W4", "W5"])

    def test_the_closed_sets_keep_the_values_rows_json_already_holds(self):
        """These are `StrEnum`s so the artifact is byte-identical.

        Every one of them is compared against a literal somewhere, or read back
        out of a file measured before it existed. A renamed *value* would be a
        silent format change; a renamed member would only be a compile error.
        """
        w = self.w
        self.assertEqual([m.value for m in w.Gate], ["pass", "FAIL", "mixed"])
        self.assertEqual([m.value for m in w.Placement], ["cold", "cached", "pinned"])
        self.assertEqual([m.value for m in w.RpsSource], ["pinned", "own"])
        self.assertEqual([m.value for m in w.Direction], ["same", "opposite", "mixed"])
        self.assertEqual(sorted(m.value for m in w.Status),
                         ["FAILED", "n/a", "no-output", "ok"])
        # `unset` is "" so a row written before `load_mode` existed reads back.
        self.assertEqual(w.LoadMode.unset.value, "")
        self.assertEqual(w.LoadMode(""), w.LoadMode.unset)
        # `pinned` is two words: a memory placement, and an offered rate that
        # came from --rps-reference rather than this engine's own saturation.
        self.assertEqual(w.Placement.pinned.value, w.RpsSource.pinned.value)
        self.assertIsNot(w.Placement.pinned, w.RpsSource.pinned)

    def test_no_output_is_a_failure_and_unknown_args_are_errors(self):
        w = self.w
        fake = self._fake_bfb()
        # bfb exits 0, writes nothing, prints nothing.
        fake.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
        t = {x.id: x for x in w.table()}
        results = Path(self.tmp.name) / "r"
        results.mkdir()
        r = w.run_one(w.RowRequest(t["W3"], "http://localhost:1", results, [], warmup=False))
        self.assertEqual(r.status, w.Status.no_output)
        self.assertNotEqual(r.status, w.Status.ok)
        self.assertIsNone(r.qps)
        self.assertIn("no `Median qps`", r.detail)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(w.main(["workloads.py", "run", "http://l", "lbl", "W3x"]), 2)
        self.assertIn("unknown workload id(s): W3x", err.getvalue())
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(w.main(["workloads.py", "run", "http://l", "lbl", "--min-durations"]), 2)
        # argparse's wording, not the hand-rolled parser's. What matters is
        # that a misspelt flag is named and refused: it used to be dropped on
        # the floor, so `--min-durations` ran the table without re-running
        # short rows and exited 0.
        self.assertIn("--min-durations", err.getvalue())
        self.assertIn("error:", err.getvalue())

    def test_a_re_measured_open_loop_row_keeps_its_offered_rate(self):
        """The offer fields were attached to the first measurement only; the
        `--min-duration` and contamination retries rebind the row from a fresh
        `run_one`, so a re-measured W4-sat row published with no target and the
        served-fraction check and the cross-engine latency caveat stopped
        seeing it. The stand-in bfb answers in 0.5 s, under MIN_ROW_S, so the
        first measurement is re-run."""
        w = self.w
        self._fake_bfb()
        os.environ.pop("RESULTS_DIR", None)
        d = Path(self.tmp.name) / "bench/results/ol"
        d.mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                workloads_patch(settle_for_retry=lambda: None):
            rc = w.main(["workloads.py", "run", "http://localhost:1", "ol", "W4-sat50",
                         "--rps-reference", "1000", "--min-duration"])
        self.assertEqual(rc, 0)
        rows = {r["id"]: r for r in json.loads((d / "rows.json").read_text())}
        row = rows["W4-sat50"]
        self.assertIn("short (<2 s)", row.get("notes", ""), row)  # it was re-measured
        self.assertEqual(row["rps_target"], 500)
        self.assertEqual(row["rps_fraction"], 0.5)
        self.assertEqual(row["saturation_qps"], 1000.0)
        self.assertEqual(row["rps_reference_source"], "pinned")

    def test_the_min_duration_verdict_is_pinned_across_an_arms_passes(self):
        """§7.4 folds three passes into a median, and a median of two
        configurations is not one.

        `--min-duration` doubles a short row's `-n` until it clears
        `MIN_ROW_S`, which a row's duration can straddle: W12
        settled at 2x in one pass of qd-dbp1m-perf-rel-0903 and 4x in another,
        and `aggregate.fold` published the median of three rates measured under
        two configurations, keeping pass 1's `n_queries` with only a note. The
        first pass decides; the passes after it read the verdict and do not
        escalate again.
        """
        w = self.w
        self._fake_bfb()
        os.environ.pop("RESULTS_DIR", None)
        pin = Path(self.tmp.name) / "pins/n_factors.json"
        out1, out2 = io.StringIO(), io.StringIO()
        for lbl, cap in (("p1", out1), ("p2", out2)):
            (Path(self.tmp.name) / f"bench/results/{lbl}").mkdir(parents=True)
            with contextlib.redirect_stdout(cap), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    workloads_patch(settle_for_retry=lambda: None):
                rc = w.main(["workloads.py", "run", "http://localhost:1", lbl, "W3",
                             "--min-duration", "--n-pin", str(pin)])
            self.assertEqual(rc, 0)

        # The stand-in bfb always answers short, so the first pass escalates to
        # the 4x ceiling and writes it down.
        self.assertEqual(json.loads(pin.read_text())["W3"], 4)
        self.assertIn("re-running with -n", out1.getvalue())

        # The second pass measures that configuration directly: no escalation,
        # and the same `-n` on the row rather than a differently-sized one.
        self.assertNotIn("re-running with -n", out2.getvalue())
        def n_req(lbl):
            rows = json.loads((Path(self.tmp.name) / f"bench/results/{lbl}/rows.json").read_text())
            return {r["id"]: r for r in rows}["W3"]["n_requested"]
        self.assertEqual(n_req("p1"), n_req("p2"))

    def test_a_failed_row_does_not_write_a_pin(self):
        """A row that failed measured nothing, so it has no verdict to pin: a
        pinned 1x would stop the next pass into the label from re-running it
        when it comes in short."""
        w = self.w
        fake = Path(self.tmp.name) / "bfb"
        fake.write_text("#!/bin/sh\necho 'Usage: bfb search' >&2\nexit 2\n")
        fake.chmod(0o755)
        repoint_workloads(self, BFB=fake)
        os.environ.pop("RESULTS_DIR", None)
        pin = Path(self.tmp.name) / "pins/failed.json"
        (Path(self.tmp.name) / "bench/results/fl").mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                workloads_patch(settle_for_retry=lambda: None):
            w.main(["workloads.py", "run", "http://localhost:1", "fl", "W3",
                    "--min-duration", "--n-pin", str(pin)])
        pins = json.loads(pin.read_text()) if pin.exists() else {}
        self.assertNotIn("W3", pins)

    def test_a_run_without_min_duration_does_not_write_a_pin(self):
        """The pin records `--min-duration`'s verdict, so a run that has no
        verdict must not write one.

        Otherwise a hand invocation that passed `--n-pin` and omitted
        `--min-duration` writes 1 for every row, and the next pass reads it,
        skips the escalation and publishes short rows as the ramp measurements
        the flag exists to prevent — silently, because a pinned row prints no
        re-run line.
        """
        w = self.w
        self._fake_bfb()
        os.environ.pop("RESULTS_DIR", None)
        pin = Path(self.tmp.name) / "pins/no_verdict.json"
        (Path(self.tmp.name) / "bench/results/nv").mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                workloads_patch(settle_for_retry=lambda: None):
            self.assertEqual(w.main(["workloads.py", "run", "http://localhost:1", "nv",
                                     "W3", "--n-pin", str(pin)]), 0)
        self.assertFalse(pin.exists(), "a run with no --min-duration wrote a pin")

    def test_an_explicit_n_factor_is_not_overridden_by_a_stale_pin(self):
        # A flag that is silently discarded is worse than one that is refused.
        w = self.w
        self._fake_bfb()
        os.environ.pop("RESULTS_DIR", None)
        pin = Path(self.tmp.name) / "pins/stale.json"
        pin.parent.mkdir(parents=True, exist_ok=True)
        pin.write_text(json.dumps({"W3": 1}))
        (Path(self.tmp.name) / "bench/results/xf").mkdir(parents=True)
        cap = io.StringIO()
        with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(io.StringIO()), \
                workloads_patch(settle_for_retry=lambda: None):
            self.assertEqual(w.main(["workloads.py", "run", "http://localhost:1", "xf",
                                     "W3", "--min-duration", "--n-pin", str(pin),
                                     "--n-factor", "4"]), 0)
        self.assertIn("ignoring the -n pin", cap.getvalue())
        rows = {r["id"]: r for r in
                json.loads((Path(self.tmp.name) / "bench/results/xf/rows.json").read_text())}
        # The explicit factor was honoured, and the stale pin left alone.
        self.assertGreaterEqual(rows["W3"]["n_requested"], 4)
        self.assertEqual(json.loads(pin.read_text())["W3"], 1)

    def test_an_absent_pin_file_leaves_the_escalation_alone(self):
        # The pin is an optimisation of consistency, not a precondition: a hand
        # invocation without `--n-pin` must still re-run a short row.
        w = self.w
        self._fake_bfb()
        os.environ.pop("RESULTS_DIR", None)
        (Path(self.tmp.name) / "bench/results/nopin").mkdir(parents=True)
        cap = io.StringIO()
        with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(io.StringIO()), \
                workloads_patch(settle_for_retry=lambda: None):
            rc = w.main(["workloads.py", "run", "http://localhost:1", "nopin", "W3",
                         "--min-duration"])
        self.assertEqual(rc, 0)
        self.assertIn("re-running with -n", cap.getvalue())

    def test_run_records_isa_build_from_the_server_banner(self):
        # `main` end to end against the stand-in bfb: an ISA-sweep arm's
        # run.json names the build the banner names, not `native`.
        w = self.w
        self._fake_bfb()
        os.environ.pop("RESULTS_DIR", None)
        d = Path(self.tmp.name) / "bench/results/avx512-rep0"
        d.mkdir(parents=True)
        (d / "server.log").write_text(
            "strawmann 0.1\n  isa build              : avx512\n"
            "  memory bandwidth       : 47.3 GB/s aggregate (24 threads) · "
            "25.1 GB/s single core (53% of bus)\n")
        # `settle_for_retry` neutered, because this is the one test that drives
        # the real `main` and therefore the real contamination path. A row
        # measured on a busy host comes back contaminated, `contaminated_action`
        # says "rerun", and each of the CONTAMINATED_RETRIES attempts first
        # waits out RETRY_SETTLE_TIMEOUT_S -- up to nine minutes of real
        # sleeping in a unit test, for a property (does run.json name the ISA
        # the banner named) that has nothing to do with quiescence. On an idle
        # box it never fires, which is why this sat here unnoticed until a
        # report render happened to run alongside the suite and turned a
        # 44-second gate into a ten-minute one that looked hung.
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                workloads_patch(settle_for_retry=lambda: None):
            rc = w.main(["workloads.py", "run", "http://localhost:1", "avx512-rep0", "W3"])
        self.assertEqual(rc, 0)
        meta = json.loads((d / "run.json").read_text())
        self.assertEqual(meta.get("isa_build"), "avx512")
        self.assertEqual(meta["host"]["memory_bandwidth"]["source"], "strawmann startup banner")
        rows = {r["id"]: r for r in json.loads((d / "rows.json").read_text())}
        self.assertEqual(rows["W3"]["harness_hash"], w.stamp_hash(meta["harness"]))

class BfbPinTests(unittest.TestCase):
    """§9 pins the toolchain because "a benchmark that silently changes its load
    generator is not a benchmark", and nothing enforced it for the one tool that
    generates every number."""

    def _repo(self, td, head):
        repo = Path(td) / "bfb"
        (repo / "target/release").mkdir(parents=True)
        (repo / "target/release/bfb").write_text("")
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
        (repo / "x").write_text(head)
        subprocess.run(["git", "-C", str(repo), "add", "x"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-qm", head], check=True)
        # Touched *after* the commit, because that is what "built from this
        # checkout" means and `stale_bfb_binary` now says so. Created before
        # it, these fixtures would have been stale or not depending on which
        # side of a second boundary the two landed.
        os.utime(repo / "target/release/bfb", None)
        return repo

    def test_a_checkout_that_is_not_the_pin_refuses_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._repo(td, "whatever")
            head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
            with workloads_patch(BFB=repo / "target/release/bfb"):
                with workloads_patch(BFB_COMMIT="deadbeef"):
                    why = workloads.check_bfb_pin()
                    self.assertIsNotNone(why)
                    self.assertIn(head[:8], why)
                    # A mismatch is a refusal, not a caveat -- unless asked.
                    with mock.patch.dict(os.environ, {"BFB_PIN_LAX": "1"}):
                        self.assertIsNone(workloads.check_bfb_pin())
                # The pinned commit passes.
                with workloads_patch(BFB_COMMIT=head[:8]):
                    self.assertIsNone(workloads.check_bfb_pin())

    def test_a_checkout_that_is_not_a_git_tree_is_not_a_mismatch(self):
        """A released tarball or a CI cache has no HEAD to compare. That is the
        absence of a check, not a failed one."""
        with tempfile.TemporaryDirectory() as td:
            b = Path(td) / "target/release/bfb"
            b.parent.mkdir(parents=True)
            b.write_text("")
            with workloads_patch(BFB=b):
                self.assertIsNone(workloads.check_bfb_pin())



    def test_a_binary_older_than_the_pinned_commit_is_refused(self):
        """The checkout being right is not the binary being right.

        Moving the pin is when the two come apart: it moved from
        the fork `6f216634` to upstream `0c1aafee`, `git checkout` was instant
        and `cargo build` was not, and in between `check_bfb_pin` passed
        against a binary five days older than the commit it vouched for. Every
        row measured then would have been stamped with code that did not
        produce it -- §9's exact failure, through the front door.

        One-way on purpose: older than the commit means definitely not built
        from it, newer only means possibly.
        """
        with tempfile.TemporaryDirectory() as td:
            repo = self._repo(td, "whatever")
            binary = repo / "target/release/bfb"
            head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
            at = int(subprocess.run(
                ["git", "-C", str(repo), "show", "-s", "--format=%ct", "HEAD"],
                capture_output=True, text=True).stdout.strip())
            with workloads_patch(BFB=binary), \
                    workloads_patch(BFB_COMMIT=head[:8]):
                # Built an hour before the commit: impossible, and refused by
                # `check_bfb_pin` even though the checkout is the pin.
                os.utime(binary, (at - 3600, at - 3600))
                why = workloads.check_bfb_pin()
                self.assertIsNotNone(why)
                self.assertIn("cargo build", why)
                # Built after it: nothing to say.
                os.utime(binary, (at + 1, at + 1))
                self.assertIsNone(workloads.check_bfb_pin())
                # The same escape hatch as the commit mismatch.
                os.utime(binary, (at - 3600, at - 3600))
                with mock.patch.dict(os.environ, {"BFB_PIN_LAX": "1"}):
                    self.assertIsNone(workloads.check_bfb_pin())
                # No binary is the absence of a check, not a verdict.
                binary.unlink()
                self.assertIsNone(workloads.stale_bfb_binary(repo))

class PlacementInvariantTests(FullrunCase):
    """§7.4 compares at one residency or not at all.

    The run used to leave each engine at its own default — strawmANN holding
    anonymous RAM, Qdrant mapping a file — refuse the storage rows, note that
    "residency can move throughput too", and print the throughput ratios
    anyway. The confound was named on the page and bounded nowhere.
    """

    def test_qdrant_segments_are_read_one_by_one_from_telemetry(self):
        """gRPC gives `segments_count` only, so "2 segments" could not say
        whether the second was a graph. The shape is Qdrant 1.19's
        `/telemetry?details_level=10`, trimmed to the fields read."""
        f = self.f
        seg = lambda n, kind, app: {"info": {"num_points": n, "num_indexed_vectors": n,
                                             "segment_type": kind, "is_appendable": app}}
        doc = {"result": {"collections": {"collections": [
            {"id": "bench2", "shards": [{"local": {"segments": [
                seg(1_000_000, "indexed", False), seg(0, "plain", True)]}}]},
            {"id": "bench6", "shards": [{"local": None}]}]}}}
        got = f.parse_segment_telemetry(doc)
        self.assertEqual([s["points"] for s in got["bench2"]], [1_000_000, 0])
        self.assertEqual(got["bench2"][1]["appendable"], True)
        self.assertEqual(got["bench6"], [])    # a remote shard lists nothing here
        self.assertEqual(f.parse_segment_telemetry({}), {})
        # By engine, not by port: strawmANN's arm serves on Qdrant's 6334 too,
        # so the port asked telemetry of whatever answered on 6333.
        self.assertEqual(f.STRAWMANN_PORT, f.QDRANT_GRPC)
        def info(argv, *a, **k):
            out = Path(argv[argv.index("--json") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"collections": [{"collection": "bench2"}]}))
            return 0, ""

        for qdrant in (False, True):
            asked = []
            with fullrun_patch(sh=info), \
                    fullrun_patch(qdrant_segments=lambda uri, asked=asked: asked.append(uri) or {}), \
                    fullrun_patch(say=lambda *a: None), \
                    contextlib.redirect_stdout(io.StringIO()):
                f.capture_collections(f"http://localhost:{f.QDRANT_GRPC}", "lbl", "0-3",
                                      names=["bench2"], qdrant=qdrant)
            self.assertEqual(bool(asked), qdrant)
        seen = []
        with fullrun_patch(run_workloads=lambda *a, **k: 0), \
                fullrun_patch(run_recall=lambda *a, **k: 0), \
                fullrun_patch(drop_collections=lambda *a: None), \
                fullrun_patch(capture_collections=lambda *a, qdrant=False, **k: seen.append(qdrant)), \
                fullrun_patch(say=lambda *a: None):
            f.measure(f.RunConfig(client_cpus="0-3"), "http://x", "lbl", None, qdrant=True)
        self.assertTrue(seen)
        self.assertTrue(all(seen))

    def test_a_residency_one_engine_cannot_serve_is_refused_before_the_run(self):
        f, P = self.f, self.w.Placement
        # Qdrant v1.19.0: "`pinned` memory placement is not supported for dense
        # vector storage" -- measured, not assumed.
        why = f.preflight_placement(P.pinned, ["strawmann", "qdrant"])
        self.assertIsNotNone(why)
        self.assertIn("qdrant cannot serve", why)
        self.assertIn("cached", why)          # names what *is* servable
        # The only residencies both can serve.
        self.assertIsNone(f.preflight_placement(P.cached, ["strawmann", "qdrant"]))
        self.assertIsNone(f.preflight_placement(P.cold, ["strawmann", "qdrant"]))
        # A single-engine run may use the engine's own default.
        self.assertIsNone(f.preflight_placement(P.pinned, ["strawmann"]))

    def _label(self, name, placements):
        d = Path(self.tmp.name) / "bench/results" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": f"bench{i}", "placement": p}
            for i, p in enumerate(placements)]}))

    def test_the_arms_must_have_served_from_one_residency(self):
        f = self.f
        repoint_fullrun(self, RESULTS=Path(self.tmp.name) / "bench/results")
        # Agreeing: no complaint.
        self._label("a", ["cached", "cached"])
        self._label("b", ["cached", "cached"])
        self.assertIsNone(f.placement_mismatch(["a", "b"]))
        # Differing: refused, and both sides named.
        self._label("b", ["pinned", "pinned"])
        why = f.placement_mismatch(["a", "b"])
        self.assertIsNotNone(why)
        self.assertIn("cached", why)
        self.assertIn("pinned", why)
        self.assertIn("measures the residency", why)
        # Read back, not requested: an engine that reported nothing has not
        # shown it served from the shared residency, which is the `--segments 1`
        # lesson -- a request is a target an optimizer may miss.
        self._label("b", [None, None])
        self.assertIsNotNone(f.placement_mismatch(["a", "b"]))
        # One arm drifting mid-run is a mismatch even against itself.
        self._label("b", ["cached", "pinned"])
        self.assertIsNotNone(f.placement_mismatch(["a", "b"]))
        # A row that asks for its own residency on both engines is no
        # mismatch: the 1211 night refused "cached, cold" against "cached, cold".
        self._label("a", ["cached", "cold"])
        self._label("b", ["cached", "cold"])
        self.assertIsNone(f.placement_mismatch(["a", "b"]))
        # The same collection at two residencies is, and it is named.
        self._label("b", ["cached", "cached"])
        why = f.placement_mismatch(["a", "b"])
        self.assertIn("bench1: a cold, b cached", why)
        # A collection only one arm built (an n/a upload) has no ratio.
        self._label("a", ["cached", "cold", "cached"])
        self._label("b", ["cached", "cold"])
        self.assertIsNone(f.placement_mismatch(["a", "b"]))


class FullrunRowInvocationTests(FullrunCase):
    """What `fullrun.py` actually asks `workloads.py` for.

    `workloads.py` has had `--min-duration` — re-run a row that came in under
    `MIN_ROW_S` with more queries — for as long as it has had `MIN_ROW_S`. The
    sequence that produces every published table never passed it, so the flag
    protected only a hand invocation, and the run published W10-ef32
    (1.23 s), W10-ef64 (1.59 s) and W13 (0.97 s) with `short (<2 s): the ramp is
    a visible share of the row` in the notes column instead of measuring them
    again. This asserts the argv, because "the whole benchmark is one command"
    is only true of the flags that command passes.
    """

    def _argv(self, **kw):
        seen = []

        def fake_run(argv, **_):
            seen.append(argv)
            return subprocess.CompletedProcess(argv, 0)

        with fullrun_patch(settle=lambda *_a, **_k: None), \
                mock.patch.object(self.f.subprocess, "run", fake_run), \
                contextlib.redirect_stdout(io.StringIO()):
            self.f.run_workloads(self.f.RunConfig(client_cpus="0-3"), "http://l", "lbl", None,
                                 **kw)
        return seen[0]

    def test_the_rows_are_asked_to_re_run_when_they_come_in_short(self):
        self.assertIn("--min-duration", self._argv())

    def test_the_session_is_the_run_configs(self):
        """It was `phases.SESSION`, fixed when the module was imported."""
        seen = []
        with fullrun_patch(settle=lambda *_a, **_k: None), \
                mock.patch.object(self.f.subprocess, "run",
                                  lambda argv, **_: seen.append(argv) or mock.Mock(returncode=0)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.f.run_workloads(self.f.RunConfig(client_cpus="0-3", session="s1"),
                                 "http://l", "lbl", None)
        self.assertEqual(seen[0][seen[0].index("--session") + 1], "s1")
        self.assertNotEqual(self.f.RunConfig().session, "")

    def _prev_pair(self, perf_set, sm_qps=9000.0, qd_qps=3484.0, **meta):
        """A previous run of two labels on this machine, with a perf setting."""
        for lbl, qps in (("prev-sm", sm_qps), ("prev-qd", qd_qps)):
            d = self.f.ROOT / "bench/results" / lbl
            d.mkdir(parents=True, exist_ok=True)
            (d / "rows.json").write_text(json.dumps(
                [{"id": self.f.workloads.SATURATION_ROW, "qps": qps}]))
            (d / "run.json").write_text(json.dumps(
                {"perf_set": perf_set, "harness": {"collection": {
                    "segment_policy": str(self.f.RunConfig().segment_policy)}},
                 "memory_vectors_requested": str(self.f.RunConfig().placement), **meta}))

    def test_auto_refuses_a_reference_under_other_segments_or_placement(self):
        """W4's saturation moves with the segment policy and the residency as
        it does with perf, and `auto` compared perf alone."""
        prev = ["prev-sm", "prev-qd"]
        for meta in ({"harness": {"collection": {"segment_policy": "other"}}},
                     {"memory_vectors_requested": "other"}):
            self._prev_pair(perf_set="default", **meta)
            with contextlib.redirect_stdout(io.StringIO()) as out, \
                    self.assertRaises(ValueError):
                self.f.resolve_rps_reference("auto", prev, self.f.RunConfig(perf_set="default"))
            self.assertIn("ignoring", out.getvalue())

    def test_a_run_json_as_cli_writes_it_reads_back_as_this_runs_setting(self):
        """`auto` read the segment policy from `profile`, the host measurement
        profile (`as-deployed`, `isolated`), and refused every previous pair.
        The run.json fields here are the ones `cli` writes: `profile`,
        `perf_set`, `memory_vectors_requested` and the `harness_stamp()`."""
        f, w, ref = self.f, self.w, importlib.import_module("reference")
        for policy in w.SegmentPolicy:
            with workloads_patch(SEGMENT_POLICY=policy):
                cfg = f.RunConfig(perf_set="default", segment_policy=str(policy))
                meta = self.f.ROOT / "run.json"
                meta.write_text(json.dumps({
                    "profile": "as-deployed", "perf_set": "default",
                    "memory_vectors_requested": str(cfg.placement),
                    "harness": w.harness_stamp()}))
                self.assertEqual(ref.setting_of(meta), (True, ref.run_setting(cfg)), policy)

    def test_auto_refuses_a_reference_measured_under_a_different_instrument(self):
        """`--perf` costs throughput, so a perf-less run's saturation is high
        for a run that attaches perf.

        The dbpedia-openai-1m reference of 3,484 came from a
        perf-less containerised run; Qdrant's real saturation under perf was
        2,564, and W4-sat90 offered 3,136 to an engine that served 2,542 —
        seven and a half seconds of queue where a p50 should have been.
        """
        self._prev_pair(perf_set="")          # measured with no perf
        prev = ["prev-sm", "prev-qd"]
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(ValueError) as e:
            self.f.resolve_rps_reference("auto", prev, self.f.RunConfig(perf_set="default"))
        self.assertIn("not measured under this run's perf, segment and placement settings",
                      str(e.exception))
        self.assertIn("ignoring", out.getvalue())

        # The same pair, read by a run that attaches nothing: comparable again.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.f.resolve_rps_reference("auto", prev, self.f.RunConfig()),
                             3484.0)

    def test_auto_says_unknown_rather_than_off_when_no_run_json_says(self):
        # This guard exists to be honest about provenance; a missing run.json
        # is no evidence, not evidence of perf being off. Both disqualify the
        # reference, but only one of them may be stated as a measurement fact.
        self._prev_pair(perf_set="")
        for lbl in ("prev-sm", "prev-qd"):
            (self.f.ROOT / "bench/results" / lbl / "run.json").unlink()
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(ValueError):
            self.f.resolve_rps_reference("auto", ["prev-sm", "prev-qd"],
                                         self.f.RunConfig(perf_set="default"))
        said = out.getvalue()
        self.assertIn("no run.json saying which instrument measured it", said)
        self.assertNotIn("measured with perf off", said)

    def test_auto_still_takes_the_slower_engine_when_the_instrument_matches(self):
        # The guard must not change what `auto` means when it does apply.
        self._prev_pair(perf_set="default")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                self.f.resolve_rps_reference("auto", ["prev-sm", "prev-qd"],
                                             self.f.RunConfig(perf_set="default")), 3484.0)

    def test_the_binary_encodings_run_one_collection_at_a_time_after_the_sweeps(self):
        """Two more quantized collections beside the table's would take
        Qdrant's dbpedia-openai-1m arm past the host's 54 GiB: each variant
        is uploaded, searched, swept, read back and dropped in turn, once the
        table's own quantized collections are gone."""
        f, w = self.f, self.f.workloads
        calls = []
        with fullrun_patch(run_workloads=lambda *a, only=None, **k: calls.append(("rows", tuple(only or ()))) or 0), \
                fullrun_patch(run_recall=lambda *a, collections=None, **k: calls.append(("sweep", tuple(collections or ("*",)))) or 0), \
                fullrun_patch(capture_collections=lambda *a, names=None, **k: calls.append(("capture", tuple(names or ())))), \
                fullrun_patch(drop_collections=lambda uri, cpus, names: calls.append(("drop", tuple(names)))), \
                fullrun_patch(say=lambda *a: None):
            f.measure(f.RunConfig(client_cpus="0-3"), "http://x", "lbl", None)
        groups = w.isolated_groups()
        self.assertEqual(len(groups), len(w.ISOLATED_ENCODINGS))
        # The main sweep is the only whole-table one, and the variants' rows are
        # not in the stable invocations.
        main_sweep = calls.index(("sweep", ("*",)))
        for kind, arg in calls[:main_sweep]:
            if kind == "rows":
                self.assertFalse(set(arg) & {r for g, _ in groups for r in g})
        swept_drop = next(i for i, c in enumerate(calls) if i > main_sweep and c[0] == "drop")
        self.assertTrue(set(calls[swept_drop][1]) >= {"bench6", "bench7", "bench8"})
        self.assertFalse(set(calls[swept_drop][1]) & w.isolated_collections())
        # Then each group in turn: rows, its own sweep, read-back, drop.
        at = swept_drop + 1
        for rows, coll in groups:
            while calls[at][0] == "capture" and calls[at][1] != (coll,):
                at += 1
            self.assertEqual(calls[at:at + 4], [("rows", tuple(rows)), ("sweep", (coll,)),
                                                 ("capture", (coll,)), ("drop", (coll,))])
            at += 4
        # And the mutating rows after, with no read-back naming a variant.
        mutating = [i for i, c in enumerate(calls) if c[0] == "rows" and "W11" in c[1]]
        self.assertTrue(mutating and mutating[0] > at - 1)
        for kind, arg in calls[at:]:
            if kind == "capture":
                self.assertFalse(set(arg) & w.isolated_collections())
        self.assertEqual(f.invocations_per_arm(),
                         sum(1 for c in calls if c[0] == "rows"))

    def test_w5_has_w4s_client_and_the_client_is_in_the_hash(self):
        """W5 ran at bfb's 2 requests in flight: 1.96 busy cores on Qdrant
        against W4's 7.61, 3.6x of the published W5 ratio."""
        w = self.f.workloads
        t = {x.id: x for x in w.table()}
        c4, c5 = w.client_concurrency(t["W4"]), w.client_concurrency(t["W5"])
        self.assertEqual(c5, c4)
        self.assertEqual(c5["client_defaults"], "")
        stamp = w.harness_stamp()
        self.assertIn("client", w.STAMP_KEYS)
        self.assertEqual(stamp["client"]["W5"], [64, 16, w.W4_CONNS])
        self.assertNotIn("W0-upload", stamp["client"])
        moved = {**stamp, "client": {**stamp["client"], "W5": [2, 2, 1]}}
        self.assertNotEqual(w.stamp_hash(stamp), w.stamp_hash(moved))
        # A stamp from before the key hashes as its rows were hashed.
        old = {k: v for k, v in stamp.items() if k != "client"}
        key = {k: old.get(k) for k in w.STAMP_KEYS if k != "client"
               and (k in old or k not in w.STAMP_KEYS_SINCE)}
        import hashlib
        self.assertEqual(w.stamp_hash(old), hashlib.sha256(
            json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12])

    def test_the_write_rate_is_in_the_hash_and_old_stamps_keep_theirs(self):
        w = self.f.workloads
        stamp = w.harness_stamp()
        self.assertIn("w11_append_rate", w.STAMP_KEYS)
        moved = {**stamp, "w11_append_rate": {"W11-steady": 100, "W11": 400}}
        self.assertNotEqual(w.stamp_hash(stamp), w.stamp_hash(moved))
        # A stamp from before the key hashes as its rows were hashed.
        old = {k: v for k, v in stamp.items() if k != "w11_append_rate"}
        key = {k: old.get(k) for k in w.STAMP_KEYS if k != "w11_append_rate"
               and (k in old or k not in w.STAMP_KEYS_SINCE)}
        import hashlib
        self.assertEqual(w.stamp_hash(old), hashlib.sha256(
            json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12])

    def test_w12s_grades_are_in_the_hash_and_old_stamps_keep_theirs(self):
        """W12-sel1 at 1% (100 keywords) and at 0.1% (1000) hashed alike."""
        w = self.f.workloads
        stamp = w.harness_stamp()
        self.assertEqual(stamp["w12"], {"n": w.w12_n(), "keywords": w.W12_KEYWORDS,
                                        "match_any": w.W12_MATCH_ANY})
        for name, v in (("W12_KEYWORDS", 1000), ("W12_MATCH_ANY", 5), ("W12_N", 70_000)):
            with workloads_patch(**{name: v}):
                self.assertNotEqual(w.stamp_hash(w.harness_stamp()), w.stamp_hash(stamp), name)
        # A stamp from before the key hashes as its rows were hashed.
        old = {k: v for k, v in stamp.items() if k != "w12"}
        key = {k: old.get(k) for k in w.STAMP_KEYS if k != "w12"
               and (k in old or k not in w.STAMP_KEYS_SINCE)}
        import hashlib
        self.assertEqual(w.stamp_hash(old), hashlib.sha256(
            json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12])

    def _dirs(self, *names):
        for n in names:
            (self.f.ROOT / "bench/results" / n).mkdir(parents=True, exist_ok=True)

    def test_the_previous_pair_is_found_across_both_spellings(self):
        """Every published label carries `rel-` before the date, and `sort` was
        lexicographic, so `rel-0903` beat `0910` on `r` > `0`."""
        f = self.f
        self._dirs("sm-dbp1m-perf-rel-0903", "qd-dbp1m-perf-rel-0903")
        self.assertEqual(f.previous_pair(["sm-dbp1m-perf-0924", "qd-dbp1m-perf-0924"]),
                         ["sm-dbp1m-perf-rel-0903", "qd-dbp1m-perf-rel-0903"])
        self._dirs("sm-dbp1m-perf-0910", "qd-dbp1m-perf-0910")
        self.assertEqual(f.previous_pair(["sm-dbp1m-perf-0924", "qd-dbp1m-perf-0924"])[0],
                         "sm-dbp1m-perf-0910")

    def test_a_pair_is_not_its_own_previous_and_a_rep_is_not_a_pair(self):
        f = self.f
        self._dirs("sm-sift-perf-0923", "sm-sift-perf-rel-0921", "qd-sift-perf-rel-0921",
                   "sm-sift-perf-rel-0921-rep1")
        self.assertEqual(f.previous_pair(["sm-sift-perf-0923", "qd-sift-perf-0923"])[0],
                         "sm-sift-perf-rel-0921")

    def test_a_half_pair_is_not_a_previous_pair(self):
        """The refused dbpedia 1118 night left `sm-dbp1m-perf-1118` alone, and
        it hid 1110, the last pair with rows, from the next night."""
        f = self.f
        self._dirs("sm-dbp1m-perf-1110", "qd-dbp1m-perf-1110", "sm-dbp1m-perf-1118")
        self.assertEqual(f.previous_pair(["sm-dbp1m-perf-1130", "qd-dbp1m-perf-1130"]),
                         ["sm-dbp1m-perf-1110", "qd-dbp1m-perf-1110"])

    def test_labels_off_the_convention_have_no_previous_pair(self):
        f = self.f
        self._dirs("sm-sift-perf-rel-0921")
        for pair in (["strawmann", "qdrant"], ["sm-sift-perf-0924", "qd-dbp1m-perf-0924"],
                     ["sm-sift-perf-0924"], ["sm-dbp100k-perf-0924", "qd-dbp100k-perf-0924"]):
            self.assertIsNone(f.previous_pair(pair), pair)

    def test_a_text_corpus_needs_no_reference(self):
        """Every BM25 night printed `--rps-reference auto ... has nothing to
        read` and a refusal its report never made: W15 has no open-loop arm."""
        f = self.f
        labels = ["sm-scifact-perf-0924", "qd-scifact-perf-0924"]
        with fullrun_patch(previous_pair=lambda labels: None), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            text = f.RunConfig(dataset="scifact")
            self.assertIsNone(f.startup_rps_reference(None, labels, text))
            self.assertEqual(err.getvalue(), "")
            # A vector corpus with nothing to read still says what it costs.
            self.assertIsNone(f.startup_rps_reference(
                None, ["sm-sift-perf-0924", "qd-sift-perf-0924"], f.RunConfig()))
            self.assertIn("!! --rps-reference auto (the default) has nothing to read",
                          err.getvalue())
            # Asked for by name and unsatisfiable is an error, text or not.
            with self.assertRaises(ValueError):
                f.startup_rps_reference("auto", labels, text)
        self.assertEqual(f.startup_rps_reference("3230", labels, text), 3230.0)

    def test_a_features_only_run_needs_no_reference(self):
        """1214: both features nights warned that `auto` had nothing to read,
        though no feature table has an open-loop row to pin."""
        f = self.f
        with fullrun_patch(previous_pair=lambda labels: None), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            cfg = f.RunConfig(features_only=True)
            self.assertIsNone(f.startup_rps_reference(
                None, ["sm-sift-feat-1214", "qd-sift-feat-1214"], cfg))
        self.assertEqual(err.getvalue(), "")
        import nightrun
        line = nightrun.rps_reference_line("sift1m", True, None, None)
        self.assertIn("none needed", line)
        self.assertNotIn("sift-perf", line)
        self.assertIn("no previous sift-perf pair",
                      nightrun.rps_reference_line("sift1m", False, None, None))

    def test_auto_on_a_fresh_pair_reads_the_previous_one(self):
        """A night's labels are new, so `auto` had nothing to read and the
        open-loop arms each used their own engine's saturation."""
        f = self.f
        for lbl, qps in (("sm-sift-perf-rel-0921", 22_000), ("qd-sift-perf-rel-0921", 10_351)):
            d = f.ROOT / "bench/results" / lbl
            d.mkdir(parents=True)
            (d / "rows.json").write_text(json.dumps(
                [{"id": f.workloads.SATURATION_ROW, "qps": qps}]))
            (d / "run.json").write_text(json.dumps(
                {"perf_set": "default", "harness": {"collection": {
                    "segment_policy": str(f.RunConfig().segment_policy)}},
                 "memory_vectors_requested": str(f.RunConfig().placement)}))
        cfg = f.RunConfig(perf_set="default")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = f.resolve_rps_reference("auto", ["sm-sift-perf-0924", "qd-sift-perf-0924"], cfg)
        self.assertEqual(got, 10_351.0)
        self.assertIn("reading the previous pair", out.getvalue())
        # A pair with rows of its own reads them, as before.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(f.resolve_rps_reference(
                "auto", ["sm-sift-perf-rel-0921", "qd-sift-perf-rel-0921"], cfg), 10_351.0)

    def _admit(self, asks, wait_min=30, lax=False):
        """`wait_until_admitted` over canned answers, on a fake clock.

        Each ask is "ports" (a port is held), False (the gate refuses on
        foreign load), "config" (it refuses on something else) or True.
        """
        f, asks, slept, now = self.f, list(asks), [], [0.0]
        state = {}

        def ports():
            state["ask"] = asks.pop(0)
            return ["6334 qdrant"] if state["ask"] == "ports" else []

        def gate(_lax):
            return f.Gate(proceed=state["ask"] is True, failed=state["ask"] is not True,
                          transient=state["ask"] is False)

        def sleep(s):
            slept.append(s)
            now[0] += s

        with fullrun_patch(ports_in_use=ports), \
                fullrun_patch(gate=gate), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            ok = f.wait_until_admitted(lax, wait_min, sleep=sleep, clock=lambda: now[0])
        return bool(ok), len(slept), err.getvalue()

    def test_without_waiting_a_refusal_is_final(self):
        self.assertEqual(self._admit([False], wait_min=0)[:2], (False, 0))
        ok, sleeps, err = self._admit(["ports"], wait_min=0)
        self.assertEqual((ok, sleeps), (False, 0))
        self.assertIn("port(s) already in use", err)
        self.assertNotIn("gave up", err)

    def test_a_busy_host_is_asked_again_until_admitted(self):
        """`nightrun` did this by relaunching the process and grepping its
        output for "refusing to run"; asked before anything is built there is
        nothing to tell apart."""
        self.assertEqual(self._admit([False, "ports", True])[:2], (True, 2))

    def test_a_lax_admission_keeps_the_failed_gate(self):
        """`--lax` proceeds on a failed gate, and the render is told so from
        this verdict: a bare True lost it."""
        f = self.f
        with fullrun_patch(ports_in_use=list), \
                fullrun_patch(gate=lambda lax: f.Gate(proceed=True, failed=True)):
            v = f.wait_until_admitted(True, 0)
        self.assertTrue(v)
        self.assertTrue(v.failed)

    def test_ports_in_use_survives_a_host_without_docker(self):
        """`docker ps` ran bare: no Docker crashed every run with
        FileNotFoundError, and a hung daemon hung it. It goes through `sh`."""
        f = self.f
        seen = []

        def missing(argv, timeout=600, **kw):
            seen.append((argv[0], timeout))
            return 127, f"[Errno 2] No such file or directory: '{argv[0]}'"

        with mock.patch.object(f.engines, "sh", missing), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertIsInstance(f.ports_in_use(), list)
        self.assertEqual(seen[0], ("docker", 30))
        self.assertTrue(all(t is not None and t <= 120 for _, t in seen))

    def test_a_silent_strawmann_is_named_and_its_log_closed(self):
        """Alive but never "listening" in 30 s returned as started with no word;
        the parent also kept the log open for the whole run."""
        f = self.f
        handles = []

        class Silent:
            pid = 4242

            def __init__(self, argv, stdout=None, **kw):
                handles.append(stdout)

            def poll(self):
                return None

        log = Path(self.tmp.name) / "srv" / "server.log"
        with mock.patch.object(f.subprocess, "Popen", Silent), \
                mock.patch.object(f.time, "sleep", lambda s: None), \
                mock.patch.object(f.engines, "maybe_scope", lambda argv, scope: argv), \
                mock.patch.object(f.engines, "stop_scope", lambda scope: True), \
                mock.patch.object(f.engines, "ports_in_use", lambda ports: []), \
                mock.patch.object(f.engines, "wipe_strawmann_storage", lambda: None), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            p = f.strawmann_engine(f.RunConfig(server_cpus="0-3"), 6334, log, 2,
                                   1000).start()
        self.assertIsNotNone(p)
        self.assertIn("has not said it is listening", err.getvalue())
        self.assertTrue(handles[0].closed)

    def test_a_killed_strawmann_is_reaped(self):
        f = self.f
        p = mock.Mock()
        p.wait.side_effect = [f.subprocess.TimeoutExpired("x", 30), 0]
        engine = f.strawmann_engine(f.RunConfig(server_cpus="0-3"), 6334,
                                    Path(self.tmp.name) / "log", 2, 1000)
        engine.proc = p
        with mock.patch.object(f.engines, "stop_scope", lambda scope: None):
            engine.stop()
        p.kill.assert_called_once()
        self.assertEqual(p.wait.call_count, 2)

    def test_a_pid_is_not_a_port(self):
        """The conformance strawmANN on 6344 had pid 156334, which a substring
        test read as Qdrant's 6334, and the differ refused to start Qdrant."""
        held = self.f.engines.held_port
        self.assertEqual(held('6344 users:(("strawmann",pid=156334,fd=3))'), 6344)
        self.assertEqual(held('6334 users:(("qdrant",pid=4242,fd=9))'), 6334)
        self.assertEqual(held("6333"), 6333)
        self.assertIsNone(held("garbage"))
        busy = ['6344 users:(("strawmann",pid=156334,fd=3))']
        self.assertEqual([p for p in busy if held(p) in (6333, 6334)], [])

    def test_a_configuration_failure_is_not_waited_on(self):
        """2026-09-27: 24 asks over 120 minutes on `governor=powersave` and
        `boost=enabled` after a reboot, which no wait can change."""
        ok, sleeps, err = self._admit(["config", True], wait_min=120)
        self.assertEqual((ok, sleeps), (False, 0))
        self.assertIn("waiting cannot fix", err)
        # Load first and a configuration failure after: waited once, then stops.
        self.assertEqual(self._admit([False, "config", True], wait_min=120)[:2], (False, 1))

    def test_only_a_quiescence_failure_is_transient(self):
        t = self.f.workloads.transient_gate_failure
        load = "  FAIL NOT quiescent: rustc(90%)\n  ok governor=performance\n"
        conf = "  FAIL governor=powersave, expected performance\n"
        self.assertTrue(t(load))
        self.assertFalse(t(conf))
        self.assertFalse(t(load + conf))
        self.assertFalse(t("no verdict at all"))

    def test_waiting_gives_up_at_the_deadline(self):
        # 30 min at 5 min per ask: asks at 0, 5, ... 30, and the one at the
        # deadline is the last.
        ok, sleeps, err = self._admit([False] * 10, wait_min=30)
        self.assertEqual((ok, sleeps), (False, 6))
        self.assertIn("gave up after 7 ask(s)", err)

    def test_every_pass_of_an_arm_is_given_the_same_n_pin(self):
        # Keyed on the arm's base label, so rep1/rep2/rep3 share one verdict and
        # the two engines keep their own: the slower engine's rows are already
        # long enough and must not inherit the faster one's escalation.
        argv = self._argv()
        self.assertIn("--n-pin", argv)
        pin = argv[argv.index("--n-pin") + 1]
        self.assertTrue(pin.endswith("/lbl/n_factors.json"), pin)

    def test_the_row_ids_still_arrive_after_the_flags(self):
        # argparse and a `nargs="*"` positional: a boolean flag inserted before
        # `--storage` must not swallow the ids `fullrun` appends last. This is
        # the shape the parser is given, asserted rather than assumed.
        argv = self._argv(only=["W0", "W3"])
        self.assertEqual(argv[-2:], ["W0", "W3"])
        self.assertLess(argv.index("--min-duration"), argv.index("W0"))

    def test_settle_waits_for_what_the_gate_refuses_and_not_the_named_list(self):
        """`settle` and the gate have to agree about "busy".

        `foreign_load` returned `busy_processes`, whose threshold is 5% of one
        core and whose docstring says it is a list for the operator and not a
        verdict. The verdict is a whole core summed. A desktop at `Xorg(6%)`
        therefore held settle for its full 300s timeout before every gate
        re-run, twice per arm, and the gate then passed the machine without
        remark — an hour of a three-rep run spent waiting for a condition
        nothing was going to refuse.
        """
        setup = importlib.import_module("setup")
        # A desktop: two processes the gate names and passes (0.15 cores).
        quiet_before = {1: (0.0, "/usr/bin/Xorg"), 2: (0.0, "claude")}
        quiet_after = {1: (0.6, "/usr/bin/Xorg"), 2: (0.9, "claude")}
        # And one it refuses, on the same instrument (2.0 cores).
        busy_after = {1: (0.6, "/usr/bin/Xorg"), 2: (20.0, "rustc a.rs")}
        busy_before = {1: (0.0, "/usr/bin/Xorg"), 2: (0.0, "rustc a.rs")}

        def sampler(*pair):
            """`_cpu_seconds` returns the before sample, then the after one."""
            it = iter(pair)
            return lambda: next(it)

        # Over budget, the naming threshold applies again and the desktop is
        # listed beside the cause: settle prints what it is waiting for.
        for before, after, expected in ((quiet_before, quiet_after, []),
                                        (busy_before, busy_after,
                                         ["rustc(200%)", "Xorg(6%)"])):
            with mock.patch.object(setup, "cpu_seconds", sampler(before, after)), \
                    mock.patch.object(self.f.time, "sleep", lambda _s: None), \
                    mock.patch.object(setup, "QUIESCENT_SAMPLE_S", 10.0):
                self.assertEqual(self.f.foreign_load(), expected)


    def _settle(self, loads: list[str], busy=()) -> str:
        """`settle` over a scripted `/proc/loadavg`, a clock that advances a
        poll per reading of it, and the gate's instrument saying `busy`."""
        f = self.f
        clock = itertools.count(0.0, f.SETTLE_POLL_S)
        reads = iter(loads)
        out = io.StringIO()
        with mock.patch.object(f.Path, "read_text", lambda _self: next(reads)), \
                mock.patch.object(f.time, "monotonic", lambda: next(clock)), \
                mock.patch.object(f.time, "sleep", lambda _s: None), \
                fullrun_patch(foreign_load=lambda: list(busy)), \
                mock.patch.object(f.os, "cpu_count", lambda: 24), \
                contextlib.redirect_stdout(out):
            f.settle("lbl rows")
        return out.getvalue()

    def test_settle_says_how_long_it_waited(self):
        """0925's strawmANN W1-to-W2 gap went from 3 s to ~6 min, and the log
        could not say how much of it was the settle: it printed the load it
        settled at and nothing about the time."""
        text = self._settle(["8.0 1 1 1/1 1\n", "4.0 1 1 1/1 1\n", "1.2 1 1 1/1 1\n"])
        self.assertRegex(text, r"settled at load 1\.2 \(5% per core\) after [1-9]\d* s")
        # Already quiet: nothing is announced, so nothing is timed either.
        self.assertEqual(self._settle(["0.5 1 1 1/1 1\n"]), "")

    def test_a_plateau_says_how_long_it_waited(self):
        f = self.f
        loads = ["3.0 1 1 1/1 1\n"] * (f.SETTLE_PLATEAU_POLLS + 1)
        text = self._settle(loads)
        self.assertRegex(text, r"load has stopped falling at 3\.0 \(12% per core\) after \d+ s")


class FullrunPreflightTests(FullrunCase):
    """What `fullrun.py` refuses before it spends the hours.

    `check_bfb_pin` is called once per `workloads.py` invocation, of which a
    `--reps 3` run makes twelve, and `fullrun.py` only read the accumulated
    return code at the end. That meant twelve refusals, three empty
    passes, and a `FileNotFoundError` on a log directory no row had created.

    Both halves are asserted: the run stops at the pin, and the log directory
    exists whether or not anything wrote to it first.
    """

    def _main(self, *extra, pin=None):
        """`fullrun.py` up to the point it refuses, with the pin's verdict forced.

        Nothing here is allowed to reach the machine: `use_dataset` would want a
        corpus and `gate` would want a quiescent host, and a preflight that
        stops before both is exactly what is being asserted. Either being
        called at all is a failure of the test's premise, so they raise.
        """
        def unreachable(*_a, **_k):
            raise AssertionError("preflight ran past the load-generator check")

        err = io.StringIO()
        with workloads_patch(check_bfb_pin=mock.Mock(return_value=pin)), \
                workloads_patch(use_dataset=unreachable), \
                fullrun_patch(gate=unreachable), \
                contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = self.f.main(["fullrun.py", "--server-cpus", "4-11",
                              "--client-cpus", "0-3", "--rps-reference", "none",
                              *extra])
        return rc, err.getvalue()

    def test_a_bfb_off_the_pin_stops_the_run_before_anything_expensive(self):
        rc, err = self._main(pin="bfb at /w/bfb is 55cd014d, and this harness is "
                                 "pinned to dev @ 0c1aafee")
        self.assertEqual(rc, 1)
        # The reason, not just a code: this is the message that replaces seven
        # minutes of measuring nothing.
        self.assertIn("55cd014d", err)
        self.assertIn("pinned", err)

    def test_the_refusal_is_not_worded_as_the_gate_refuses(self):
        """"refusing to run" is the §7.1 gate's phrase, and a busy host goes
        quiet, so `--wait-for-gate` asks again. A checkout on the wrong commit
        does not, and a refusal worded like the gate's reads as a busy host to
        whoever, or whatever analysis, counts the gate's refusals."""
        _, err = self._main(pin="bfb is not the pin")
        self.assertNotIn("refusing to run", err)

    def test_a_pinned_bfb_is_not_what_stops_it(self):
        """The check is the run's, not the test's: with the pin satisfied,
        control reaches `use_dataset` — which this test makes raise."""
        with self.assertRaises(AssertionError):
            self._main(pin=None)

    def test_skipping_both_engines_does_not_consult_the_generator(self):
        """`--skip strawmann --skip qdrant` measures no rows, so the load
        generator is not this run's instrument and its commit is not this
        run's business — a render-only invocation should not need a checkout
        on the pin."""
        with self.assertRaises(AssertionError):
            self._main("--skip", "strawmann", "--skip", "qdrant",
                       pin="bfb is not the pin")

    def test_the_server_log_directory_is_made_where_the_log_is_opened(self):
        """The per-pass caller made the directory and the conformance caller
        did not; `StrawmannNative.start` opens the log, so it is what makes the
        directory. Asserted through the real function up to the `Popen`, which
        is where the machine would start."""
        log = self.f.RESULTS / "a-label-no-row-created" / "server-conformance.log"
        self.assertFalse(log.parent.exists())
        with engine_start_stubbed(Started):
            # It gives up after the wait loop without a "listening" line; the
            # subject is the open, which happens before the loop.
            self.f.strawmann_engine(self.f.RunConfig(server_cpus="4-11"), 6344, log, 8,
                                    1_000_000).start()
        self.assertTrue(log.exists())

    def test_the_differ_is_told_which_qdrant_binary_it_tested(self):
        """The differ hashed Qdrant as `1.20.1-dev`, which three pinned builds
        share. A native binary is named by the sha256 run.json records for
        the perf rows, so the two can be matched (`results.qdrant_identity`)."""
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "qdrant-dev-b4ebd966f"
            binary.write_bytes(b"not really qdrant")
            sha = self.f.provenance.file_digest(binary)[:16]
            self.assertEqual(self.f.conformance_qdrant("1.20.1-dev", binary),
                             f"1.20.1-dev+sha256:{sha}")
            self.assertEqual(self.f.conformance_qdrant("1.19.0", None), "1.19.0")

    def test_the_storage_directory_is_made_before_the_engine_maps_into_it(self):
        """Nothing made `--data-dir`: Qdrant's storage is made at its start and
        strawmANN's was assumed. With it gone (2026-11-07), the engine refused
        the first collection, `could not create or map the arena file`, and
        every run on the host failed within seconds of starting."""
        with tempfile.TemporaryDirectory() as td:
            storage = Path(td) / "cache" / "strawmann-storage"
            with mock.patch.object(self.f.paths, "STRAWMANN_STORAGE", storage), \
                    engine_start_stubbed(Started, wipe=False):
                self.f.strawmann_engine(self.f.RunConfig(server_cpus="4-11"), 6344,
                                        Path(td) / "server.log", 8, 1_000_000).start()
            self.assertTrue(storage.is_dir())


class DirtyScopeTests(unittest.TestCase):
    """`dirty` says "this binary may not be what `commit` describes". Computed
    over the whole tree, a *successful* run set it: `render` splices measured
    tables into README.md and docs/comparison-<dataset>.md, so the first
    dataset of a two-dataset session left the tree modified and the second
    stamped its engine `tree dirty` over documentation the engine cannot
    depend on."""

    def _repo(self, td):
        r = Path(td)
        for cmd in (["init", "-q", str(r)], ):
            subprocess.run(["git", *cmd], check=True)
        subprocess.run(["git", "-C", str(r), "config", "user.email", "t@t"], check=True)
        subprocess.run(["git", "-C", str(r), "config", "user.name", "t"], check=True)
        (r / "src").mkdir()
        (r / "src/main.zig").write_text("pub fn main() void {}\n")
        (r / "build.zig").write_text("// build\n")
        (r / "README.md").write_text("docs\n")
        subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(r), "commit", "-qm", "x"], check=True)
        return r

    def test_a_regenerated_table_is_not_a_dirty_binary(self):
        import provenance
        with tempfile.TemporaryDirectory() as td:
            r = self._repo(td)
            old, provenance.ROOT = provenance.ROOT, r
            try:
                self.assertFalse(provenance.strawmann_build()["dirty"])
                # What `render` does at the end of a successful run.
                (r / "README.md").write_text("docs\nregenerated table\n")
                self.assertFalse(provenance.strawmann_build()["dirty"],
                                 "a regenerated doc must not flag the binary")
                # A real source change still flags, which is the point.
                (r / "src/main.zig").write_text("pub fn main() void { @panic(\"x\"); }\n")
                self.assertTrue(provenance.strawmann_build()["dirty"])
            finally:
                provenance.ROOT = old

    def test_a_build_script_change_still_flags(self):
        import provenance
        with tempfile.TemporaryDirectory() as td:
            r = self._repo(td)
            old, provenance.ROOT = provenance.ROOT, r
            try:
                (r / "build.zig").write_text("// changed\n")
                self.assertTrue(provenance.strawmann_build()["dirty"])
            finally:
                provenance.ROOT = old

    def test_the_conformance_stamp_asks_the_same_question_as_the_rows(self):
        """§8 binds a perf row to its conformance run by commit string, and the
        two halves computed `dirty` differently: this module over the build
        inputs, `fullrun.build_identity` over the whole tree. A session's second
        dataset — run after `render` spliced the first one's tables into
        README.md — stamped its rows `abc123` and its conformance run
        `abc123-dirty`, and §8 refused all 24 of them (db100k)."""
        import fullrun

        import provenance
        with tempfile.TemporaryDirectory() as td:
            r = self._repo(td)
            old, provenance.ROOT = provenance.ROOT, r
            try:
                self.assertNotIn("-dirty",
                                 fullrun.build_identity(None)["STRAWMANN_COMMIT"])
                # What `render` leaves behind after a successful run.
                (r / "README.md").write_text("docs\nregenerated table\n")
                self.assertNotIn("-dirty",
                                 fullrun.build_identity(None)["STRAWMANN_COMMIT"],
                                 "a regenerated table must not make the "
                                 "conformance row refuse the perf rows")
                self.assertFalse(provenance.strawmann_build()["dirty"],
                                 "and the two halves must still agree")
                # A real source change still flags on both sides.
                (r / "src/main.zig").write_text("pub fn main() void { @panic(\"x\"); }\n")
                self.assertIn("-dirty",
                              fullrun.build_identity(None)["STRAWMANN_COMMIT"])
                self.assertTrue(provenance.strawmann_build()["dirty"])
            finally:
                provenance.ROOT = old

class ArmStartedTests(unittest.TestCase):
    """`started` must be when the arm started, not when its last phase did.

    `fullrun` defers the mutating rows past the recall sweeps, so they run as a
    second `workloads.py` invocation and rewrite `run.json` wholesale. The
    field recorded the last call: a sift1m Qdrant arm said
    21:29:30Z while its first row was measured at 21:11:46Z, which reads as a
    seven-minute arm.
    """

    def _prev(self, d, **meta):
        (d / "run.json").write_text(json.dumps(meta))

    def test_the_earliest_stamp_in_a_session_wins(self):
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._prev(d, session="s1", started="2026-08-26T21:11:46Z")
            self.assertEqual(w.arm_started(d, "2026-08-26T21:29:30Z", "s1"),
                             "2026-08-26T21:11:46Z")

    def test_a_new_session_does_not_inherit_the_old_start(self):
        """The db100k re-run wrote the directory its failed attempt left."""
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._prev(d, session="s1", started="2026-08-25T21:55:29Z")
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", "s2"),
                             "2026-08-26T02:29:43Z")

    def test_no_session_or_no_previous_file_keeps_now(self):
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", "s1"),
                             "2026-08-26T02:29:43Z")
            self._prev(d, session="s1", started="2026-08-26T01:00:00Z")
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", None),
                             "2026-08-26T02:29:43Z")

    def test_an_unreadable_previous_run_json_is_not_a_start_time(self):
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "run.json").write_text("{not json")
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", "s1"),
                             "2026-08-26T02:29:43Z")


class SchedCoverageTests(unittest.TestCase):
    """The coverage gate's two escapes, closed."""

    def _snap(self, procstat, sched):
        return procstat.Snapshot(pid=1, comm="strawmann", engines_running=1, io=None,
                                 io_source=procstat.IoSource.none, rss_peak_bytes=None,
                                 storage_path=None, storage_bytes=None, sched=sched)

    def test_the_sampler_reads_the_counters_it_is_credited_with(self):
        """`_THREAD_SUMMED` names the two context-switch counters, and the
        banked path trusts whatever the sampler banked -- but the sampler read
        `schedstat` and `sched`, not `status`, where those two live."""
        procstat = importlib.import_module("procstat")
        got = procstat.thread_counters(os.getpid())
        self.assertTrue(got)
        for tid, counters in got.items():
            self.assertIn("ctx_switches_voluntary", counters, tid)
            self.assertIn("ctx_switches_involuntary", counters, tid)
            break

    def test_a_banked_row_still_suppresses_what_the_sampler_did_not_bank(self):
        procstat = importlib.import_module("procstat")
        before = self._snap(procstat, {"cpu_user_s": 0.0, "cpu_system_s": 0.0, "oncpu_s": 0.0,
                                       "ctx_switches_voluntary": 0.0, "threads": 8.0})
        after = self._snap(procstat, {"cpu_user_s": 10.0, "cpu_system_s": 3.0, "oncpu_s": 0.07,
                                      "ctx_switches_voluntary": 50.0, "threads": 2.0})
        banked = {"oncpu_s": 12.9, "runqueue_wait_s": 0.2}
        out = procstat._sched_delta(before, after, banked)
        # Banked counters are the row's; the one the sampler did not read is
        # the survivors' subtraction and coverage (0.005) withholds it.
        self.assertEqual(out["oncpu_s"], 12.9)
        self.assertIsNone(out["ctx_switches_voluntary"])
        self.assertLess(out["sched_coverage"], 0.01)

    def test_a_thread_sum_that_fell_is_the_worst_coverage_not_none(self):
        """A negative delta dropped `oncpu_s`, coverage was never computed, and
        the gate keyed on coverage being *low* rather than absent: every other
        thread-summed counter went out unsuppressed and unbadged."""
        procstat = importlib.import_module("procstat")
        before = self._snap(procstat, {"cpu_user_s": 0.0, "cpu_system_s": 0.0, "oncpu_s": 100.0,
                                       "runqueue_wait_s": 0.0, "ctx_switches_voluntary": 0.0,
                                       "threads": 40.0})
        after = self._snap(procstat, {"cpu_user_s": 13.0, "cpu_system_s": 0.0, "oncpu_s": 5.0,
                                      "runqueue_wait_s": 0.0, "ctx_switches_voluntary": 4000.0,
                                      "threads": 3.0})
        out = procstat._sched_delta(before, after, None)
        self.assertEqual(out["sched_coverage"], 0.0)
        self.assertIsNone(out["ctx_switches_voluntary"])
        self.assertIsNone(out["runqueue_wait_s"])

    def test_cgroup_io_ops_take_the_gate_psi_takes(self):
        procstat = importlib.import_module("procstat")
        with mock.patch.object(procstat, "_proc_io", lambda pid: {"disk_read_bytes": 1, "disk_write_bytes": 2, "disk_read_ops": None, "disk_write_ops": None, "read_bytes": None, "write_bytes": None}), \
                mock.patch.object(procstat, "_cgroup_io", lambda pid: {"disk_read_ops": 9, "disk_write_ops": 9, "disk_read_bytes": 9, "disk_write_bytes": 9}), \
                mock.patch.object(procstat, "cgroup_dir", lambda pid: Path("/sys/fs/cgroup/x")):
            with mock.patch.object(procstat, "cgroup_holds_only", lambda pid, d, **k: False):
                out, src = procstat.io_counters(1)
                self.assertIsNone(out["disk_read_ops"])
                self.assertEqual(str(src), "proc")
            with mock.patch.object(procstat, "cgroup_holds_only", lambda pid, d, **k: True):
                out, src = procstat.io_counters(1)
                self.assertEqual(out["disk_read_ops"], 9)

    def test_an_unreadable_cmdline_is_not_an_empty_store(self):
        procstat = importlib.import_module("procstat")
        with mock.patch.object(procstat, "_read", lambda p: None):
            self.assertIsNone(procstat.store_bytes_for(1, "strawmann", None))


class RunEstimateTests(FullrunCase):
    """The run must say how long it will take before it takes it.

    A `--reps 3 --dataset dbpedia-openai-1m` run held the machine
    for nine and a quarter hours. Nothing stated that number: not the flags,
    not the header, not the first pass. The operator committed a night to a
    cost nobody had said out loud and stopped the run in the morning, short of
    the conformance phase that licenses the report.

    So the estimate is measured from the previous run's own rows on the same
    corpus, and it is printed *before* the §7.1 gate settles rather than after
    it -- an estimate an operator reads once the run is under way is not a
    decision they got to make.
    """

    def setUp(self):
        super().setUp()
        # Priced as each basis ran, except where a test names the table.
        repoint_fullrun(self, RESULTS=Path(self.tmp.name) / "bench/results",
                        planned_rows=lambda *_: None)

    def test_the_basis_is_priced_for_the_rows_this_run_will_make(self):
        """The table grew from 32 rows to 43 between rel-0903 and perf-0924,
        and the estimate, priced on the old arm's rows, came out three hours
        short. A row the basis never ran costs its mean row; one the table has
        dropped costs nothing."""
        f = self.f
        self._label("qd-old", "sift1m", [
            {"id": "W3", "wall_s": 100, "when": "2026-09-01T00:00:00Z"},
            {"id": "W4", "wall_s": 300, "when": "2026-09-01T00:01:40Z"},
            {"id": "W9", "wall_s": 200, "when": "2026-09-01T00:06:40Z"}])
        repoint_fullrun(self, planned_rows=lambda *_: ["W3", "W4", "W12-sel1", "W12-sel10"])
        mins, _ = f.estimated_minutes("sift1m", 1)
        # W3 + W4 as measured, the two W12 rows at the 200 s mean, W9 dropped;
        # a single engine counts twice; the span is exactly the rows (1.0x).
        self.assertAlmostEqual(mins, 2 * (100 + 300 + 200 + 200) / 60, places=2)

    def test_settles_are_counted_from_the_invocations_measure_makes(self):
        # Stable rows in two parts around W1, one per isolated encoding's own
        # phase (two binary, four TurboQuant), then the mutating rows.
        self.assertEqual(self.f.invocations_per_arm(), 9)

    def _label(self, name, dataset, rows, engine="qdrant"):
        d = self.f.RESULTS / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps(
            {"dataset": {"name": dataset}, engine: {"version": "x"}}))
        (d / "rows.json").write_text(json.dumps(rows))

    @staticmethod
    def _rows(n, wall_s, gap_s):
        # `when` walks forward by wall_s + gap_s, so the arm's wall span
        # exceeds its row time by exactly the gaps -- the sweeps, the settles
        # and the engine restarts a pass pays and a row does not.
        t, out = 0, []
        for i in range(n):
            out.append({"id": f"W{i}", "wall_s": wall_s,
                        "when": f"2026-08-26T{t // 3600:02d}:"
                                f"{t // 60 % 60:02d}:{t % 60:02d}Z"})
            t += wall_s + gap_s
        return out

    def test_the_estimate_comes_from_the_last_run_on_the_same_corpus(self):
        f = self.f
        # 10 rows x 60s of row time, 30s of overhead between each: the arm
        # spans 870s and 600s of it is rows.
        self._label("a", "sift1m", self._rows(10, 60, 30))
        got = f.estimated_minutes("sift1m", 1)
        self.assertIsNotNone(got)
        mins, src = got
        self.assertEqual(src, "a")
        # Only one engine has ever been measured here, so the other is
        # assumed to cost the same: two arms of 870s. The conformance differ
        # and the render are deliberately NOT in this figure -- nothing on
        # disk times them, and padding the passes to stand in for them is how
        # the first version came to agree with the night by cancelling two
        # errors.
        self.assertAlmostEqual(mins, (2 * 870) / 60, places=2)
        # Passes scale linearly; there is no once-per-run term to get wrong.
        self.assertAlmostEqual(f.estimated_minutes("sift1m", 3)[0],
                               (3 * 2 * 870) / 60, places=2)

    def test_under_other_stamps_the_newest_arm_is_the_basis(self):
        """dbpedia 1110 had no arm on its own stamp and was priced from 0924,
        the heaviest ever run: 12.2 h against 10 h 37 min."""
        old = self._rows(10, 120, 30)
        new = [dict(r, when=r["when"].replace("2026-08-26", "2026-11-08")) for r in self._rows(10, 60, 30)]
        self._label("qd-old", "sift1m", old)
        self._label("qd-new", "sift1m", new)
        mins, src = self.f.estimated_minutes("sift1m", 1)
        self.assertEqual(src, "qd-new")
        # 600 s of rows at the cheaper engine-wide ratio (870 / 600 and
        # 1,470 / 1,200), doubled for the engine never run.
        self.assertAlmostEqual(mins, 2 * 600 * (1470 / 1200) / 60, places=2)

    def test_a_mixed_row_is_priced_at_its_writer_not_its_search(self):
        """laion 0928's W11 searched 10.9 s beside a 66.7 s append."""
        rows = self._rows(4, 60, 30)
        rows[-1].update(wall_s=10, background_s=60)
        self._label("a", "sift1m", rows)
        # Three gaps of 90 s, then the last row at its writer's 60 s, not 10.
        self.assertAlmostEqual(self.f.estimated_minutes("sift1m", 1)[0], 2 * 330 / 60, places=2)

    def test_another_corpus_is_not_borrowed(self):
        """A dbpedia estimate from a sift run would be off by 4x.

        Silence is the honest answer for a corpus this machine has never run,
        and the header says so rather than printing a borrowed number.
        """
        self._label("a", "sift1m", self._rows(10, 60, 30))
        self.assertIsNone(self.f.estimated_minutes("dbpedia-openai-1m", 3))

    def test_an_arm_whose_run_json_names_no_engine_is_skipped(self):
        d = self.f.RESULTS / "nameless"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"dataset": {"name": "sift1m"}}))
        (d / "rows.json").write_text(json.dumps(self._rows(4, 60, 30)))
        self.assertIsNone(self.f.estimated_minutes("sift1m", 1))

    def test_a_pass_is_one_arm_of_each_engine_not_two_of_the_slower(self):
        """Qdrant's dbpedia arm is 79 min of rows against strawmANN's 52.

        Grouping by label text put `qd-sift-perf` and `qdrant` -- two Qdrant
        arms of one corpus under different names -- in separate groups, and
        priced a sift1m pass as two Qdrant arms and no strawmANN one.
        `run.json` records which engine an arm measured; that is what groups
        them.
        """
        f = self.f
        self._label("qd-a", "sift1m", self._rows(10, 90, 30), engine="qdrant")
        self._label("qdrant", "sift1m", self._rows(10, 80, 30), engine="qdrant")
        self._label("sm-a", "sift1m", self._rows(10, 30, 30), engine="strawmann")
        mins, src = f.estimated_minutes("sift1m", 1)
        self.assertIn("qd-a", src)
        self.assertIn("sm-a", src)
        self.assertNotIn("qdrant", src.replace("qd-a", ""))
        # Qdrant's heaviest arm is 900s of rows and its cheapest ratio 1.30;
        # strawmANN's arm is 300s at 1.90. Label-text grouping instead charged
        # 900s and 800s of rows, both of them Qdrant, and no strawmANN arm.
        self.assertAlmostEqual(mins, (900 * 1.30 + 300 * 1.90) / 60, places=2)
        self.assertLess(mins, (900 * 1.30 + 800 * 1.3375) / 60)

    def test_an_interrupted_arm_does_not_poison_the_ratio(self):
        """`qd-dbp1m-rep3` spans 182 min for 75 min of rows, because the run
        was stopped part-way through it. Its ratio is 41% against its
        siblings' 86%, and a mean would carry that into every later estimate.
        """
        f = self.f
        self._label("a", "sift1m", self._rows(10, 60, 30), engine="qdrant")
        self._label("b", "sift1m", self._rows(10, 60, 30), engine="strawmann")
        clean = f.estimated_minutes("sift1m", 1)[0]
        stalled = self._rows(10, 60, 30)
        stalled[-1]["when"] = "2026-08-26T04:00:00Z"     # four hours of nothing
        self._label("c", "sift1m", stalled, engine="qdrant")
        # Two Qdrant arms now, one of them stalled. A median of two is their
        # mean, so this is exactly the case a median cannot survive -- and
        # per-engine pools are usually this small.
        self.assertAlmostEqual(f.estimated_minutes("sift1m", 1)[0], clean,
                               places=2)
        # A third and fourth stall must not move it either: contamination is
        # one-sided, so one clean arm is enough however many are dirty.
        for i, name in enumerate(("d", "e")):
            more = self._rows(10, 60, 30)
            more[-1]["when"] = f"2026-08-26T0{5 + i}:00:00Z"
            self._label(name, "sift1m", more, engine="qdrant")
        self.assertAlmostEqual(f.estimated_minutes("sift1m", 1)[0], clean,
                               places=2)

    def test_each_engine_is_priced_at_its_own_overhead_ratio(self):
        """Rows are 86% of a Qdrant arm's wall clock here and 79% of a
        strawmANN one. One pooled ratio priced the dbpedia pass 6% high."""
        f = self.f
        # Qdrant: 10x60s of rows in 870s. strawmANN: 10x60s of rows in 1,170s.
        # Qdrant 600s of rows in 870s (1.45); strawmANN 300s in 840s (2.80).
        self._label("q", "sift1m", self._rows(10, 60, 30), engine="qdrant")
        self._label("s", "sift1m", self._rows(10, 30, 60), engine="strawmann")
        mins = f.estimated_minutes("sift1m", 1)[0]
        self.assertAlmostEqual(mins, (870 + 840) / 60, places=2)
        # Pooling the two ratios would charge both arms the midpoint, 2.125,
        # and price the pass at 1,912s instead of 1,710s.
        self.assertNotAlmostEqual(mins, (600 + 300) * 2.125 / 60, places=2)

    def test_the_segment_policy_reaches_qdrant_s_server_default(self):
        """Both start paths exported `DEFAULT_SEGMENT_NUMBER=1` whatever the
        policy, and `as-deployed` sends no `--segments`, so it measured
        equal-work under the other name and the stamp could not tell."""
        f = self.f
        w = importlib.import_module("workloads")
        self.assertEqual(f.qdrant_segment_env(str(w.SegmentPolicy.equal_work)),
                         {"QDRANT__STORAGE__OPTIMIZERS__DEFAULT_SEGMENT_NUMBER": "1"})
        self.assertEqual(f.qdrant_segment_env(str(w.SegmentPolicy.as_deployed)), {})
        engine = f.qdrant_engine("0-3", None, str(w.SegmentPolicy.as_deployed))
        self.assertEqual(engine.env, {})

    def test_a_folded_label_is_not_a_measurement_of_an_arm(self):
        """`sm-dbp1m` holds the medians of three passes under one pass's
        stamps, so its span-over-rows is an artefact of the fold."""
        f = self.f
        self._label("a-rep1", "sift1m", self._rows(10, 60, 30), engine="qdrant")
        alone = f.estimated_minutes("sift1m", 1)[0]
        folded = self.f.RESULTS / "a"
        folded.mkdir(parents=True)
        (folded / "run.json").write_text(json.dumps(
            {"dataset": {"name": "sift1m"}, "qdrant": {}, "reps": 3,
             "rep_labels": ["a-rep1"]}))
        # Same stamps, but the rows are medians: a 10x-inflated span.
        rows = self._rows(10, 60, 30)
        rows[-1]["when"] = "2026-08-26T10:00:00Z"
        (folded / "rows.json").write_text(json.dumps(rows))
        self.assertEqual(f.estimated_minutes("sift1m", 1)[0], alone)
        self.assertEqual(f.estimated_minutes("sift1m", 1)[1], "a-rep1")

    def test_a_label_without_usable_rows_is_skipped_not_fatal(self):
        f = self.f
        (f.RESULTS / "empty").mkdir(parents=True)
        (f.RESULTS / "empty" / "rows.json").write_text("[]")
        self._label("broken", "sift1m", [{"id": "W1"}])          # no wall_s, no when
        self._label("nostamps", "sift1m", [{"id": "W1", "wall_s": 60}])
        self._label("good", "sift1m", self._rows(4, 60, 30))
        self.assertEqual(f.estimated_minutes("sift1m", 1)[1], "good")

    def test_the_longest_arm_wins_so_the_estimate_is_not_optimistic(self):
        """Two labels, and the estimate must not come from the short one.

        A run's cost is set by the arm that takes longest, and an estimate
        taken from the other one under-promises exactly where it matters.
        """
        f = self.f
        self._label("short", "sift1m", self._rows(4, 30, 10))
        self._label("long", "sift1m", self._rows(4, 120, 30))
        self.assertEqual(f.estimated_minutes("sift1m", 3)[1], "long")

    def test_arms_under_todays_stamp_are_the_basis_when_there_are_any(self):
        """dbpedia 0930 was priced from 0924's arms, 2.1 h long: the heaviest
        arm ever run, under a harness that has since changed."""
        f = self.f
        today = f.workloads.stamp_hash(f.workloads.harness_stamp())
        old = self._rows(4, 120, 30)
        new = [dict(r, harness_hash=today) for r in self._rows(4, 30, 10)]
        self._label("old", "sift1m", old)
        self._label("new", "sift1m", new)
        self.assertEqual(f.estimated_minutes("sift1m", 3)[1], "new")
        # With none under today's stamp, the heaviest arm still wins.
        for p in (f.RESULTS / "new").iterdir():
            p.unlink()
        (f.RESULTS / "new").rmdir()
        self.assertEqual(f.estimated_minutes("sift1m", 3)[1], "old")


class SegmentPolicyTests(unittest.TestCase):
    """The two Qdrant experiments, named rather than spelled as a number.

    Segments are Qdrant's intra-query parallelism and moving them moves it in
    *opposite* directions: measured on dbpedia-openai-1m, holding it to one
    populated graph took W3 from 584 to 353 qps and W4 from 1,237 to 2,584.
    The published 2.91x saturating headline reads 1.38x at one segment, and it
    is Qdrant that moved. So the count is not a tuning knob with a better
    setting; it is which question the run is answering, and a report that
    prints `segments: 1` has named the knob and not the question.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))
        self.w = self.m["workloads"]
        self.saved = os.environ.get("SEGMENT_POLICY")

    def tearDown(self):
        self.tmp.cleanup()
        if self.saved is None:
            os.environ.pop("SEGMENT_POLICY", None)
        else:
            os.environ["SEGMENT_POLICY"] = self.saved

    def test_equal_work_pins_one_graph_and_says_so(self):
        w = self.w
        w.use_segment_policy("equal-work")
        flags = w.collection_flags()
        self.assertIn("--segments", flags)
        self.assertEqual(flags[flags.index("--segments") + 1], "1")
        # The ceiling is what actually delivers one segment: `--segments 1`
        # alone leaves five, four of them populated (findings 39).
        self.assertIn("--max-segment-size", flags)
        self.assertGreater(int(flags[flags.index("--max-segment-size") + 1]), 0)
        self.assertEqual(w.collection_settings()["segment_policy"], "equal-work")

    def test_equal_work_uploads_above_the_corpus_and_lowers_the_threshold_after(self):
        """qdrant#11587 refuses a merge whose largest input is over 70% of the
        batch, so a collection indexed while it loads settled at two graphs in
        12 of 36 builds on 1209. Under the threshold nothing is indexed and
        one segment holds every point; lowering it builds one graph."""
        w = self.w
        w.use_segment_policy("equal-work")
        flags = w.collection_flags()
        sent = int(flags[flags.index("--indexing-threshold") + 1])
        self.assertEqual(sent, w.upload_indexing_threshold_kb())
        self.assertGreater(sent, w.required_capacity() * w.DIM * 4 // 1024)
        self.assertEqual(w.collection_settings()["upload_indexing_threshold_kb"], sent)
        self.assertEqual(w.collection_settings()["indexing_threshold_kb"],
                         w.INDEXING_THRESHOLD_KB)
        rows = w.by_id()
        # W2 waits for its index, so it gets the second half. W1 does not wait
        # and nothing reads its collection; a search row creates nothing.
        self.assertEqual(w.final_indexing_threshold_kb(rows["W2"]), w.INDEXING_THRESHOLD_KB)
        self.assertIsNone(w.final_indexing_threshold_kb(rows["W1"]))
        self.assertIsNone(w.final_indexing_threshold_kb(rows["W3"]))

    def test_as_deployed_uploads_under_the_final_threshold(self):
        w = self.w
        w.use_segment_policy("as-deployed")
        flags = w.collection_flags()
        self.assertEqual(int(flags[flags.index("--indexing-threshold") + 1]),
                         w.INDEXING_THRESHOLD_KB)
        self.assertNotIn("upload_indexing_threshold_kb", w.collection_settings())
        self.assertIsNone(w.final_indexing_threshold_kb(w.by_id()["W2"]))

    def _rest(self, replies):
        calls = []

        def rest(uri, path, body=None):
            calls.append((path, body))
            return {"status": "ok"} if body is not None else {"result": replies.pop(0)}
        return rest, calls

    def test_finishing_the_index_lowers_the_threshold_then_waits_for_every_point(self):
        """Green alone is not done: before the optimizer picks the new
        threshold up the collection is green with nothing indexed."""
        w = self.w
        rest, calls = self._rest([
            {"status": "green", "points_count": 100, "indexed_vectors_count": 0},
            {"status": "yellow", "points_count": 100, "indexed_vectors_count": 0},
            {"status": "green", "points_count": 100, "indexed_vectors_count": 100}])
        ticks = iter(range(100))
        took = w.finish_qdrant_index("http://h:6334", "bench2", 1, rest=rest,
                                     sleep=lambda _s: None, clock=lambda: next(ticks))
        self.assertEqual(calls[0], ("/collections/bench2",
                                    {"optimizers_config": {"indexing_threshold": 1}}))
        self.assertEqual(len(calls), 4)
        self.assertGreater(took, 0)

    def test_finishing_the_index_refuses_a_collection_that_never_indexes(self):
        w = self.w
        rest, _ = self._rest([{"status": "green", "points_count": 100,
                               "indexed_vectors_count": 0}] * 5)
        ticks = iter(range(0, 1000, 10))
        with self.assertRaisesRegex(TimeoutError, "bench2: not indexed .* 0 of 100 indexed"):
            w.finish_qdrant_index("http://h:6334", "bench2", 1, rest=rest, timeout_s=15,
                                  sleep=lambda _s: None, clock=lambda: next(ticks))

    def test_the_second_half_is_added_to_the_index_wait(self):
        """bfb's own wait saw a green, unindexed collection, so its figure is
        the polling floor and the build is what the harness timed."""
        w = self.w
        got = w.with_index_finish({"upload_s": 10.0, "index_wait_s": 3.01,
                                   "time_to_green_floored": True}, 116.6)
        self.assertEqual(got["index_wait_s"], 119.61)
        self.assertFalse(got["time_to_green_floored"])
        self.assertEqual(got["upload_s"], 10.0)
        same = {"index_wait_s": 3.01}
        self.assertIs(w.with_index_finish(same, None), same)

    def test_text_and_filtered_uploads_name_the_collection_they_create(self):
        w = self.w
        self.assertEqual(w.created_collection_of(w.by_id()["W2"]), "bench2")
        text = w.Workload("W15-upload", "", [], upload_only=True, text=w.TextSpec("upload"))
        self.assertEqual(w.created_collection_of(text), w.W15_COLLECTION)
        tests = w.Workload("W16-upload", "", [], upload_only=True, dataset_tests="upload")
        self.assertEqual(w.created_collection_of(tests), w.W16_COLLECTION)

    def test_as_deployed_asks_for_nothing_rather_than_naming_the_default(self):
        """"Qdrant's own default" means the one Qdrant picks.

        Passing `default_segment_number: 0` explicitly would pin the harness to
        whatever the default was on the day someone read it, and passing a
        ceiling at all is the mechanism that *defeats* the default count -- so
        the two policies would differ by less than their names claim.
        """
        w = self.w
        w.use_segment_policy("as-deployed")
        flags = w.collection_flags()
        self.assertNotIn("--segments", flags)
        self.assertNotIn("--max-segment-size", flags)
        # The thresholds are a different axis and stay in both: they decide
        # whether an HNSW graph is built at all, which W0 needs settled.
        self.assertIn("--indexing-threshold", flags)
        self.assertIn("--full-scan-threshold", flags)
        settings = w.collection_settings()
        self.assertEqual(settings["segment_policy"], "as-deployed")
        self.assertEqual(settings["segments"], "engine default")
        self.assertEqual(settings["max_segment_size_kb"], "engine default")

    def test_the_two_policies_cannot_share_a_table(self):
        """The refusal is the hash, not a check someone has to remember.

        `collection_settings()` is stamped into every row's `harness_hash`, so
        two arms measured under different policies read STALE in `compare.py`
        and no ratio is printed. That is the mechanism decisions.md relies on
        for "they are two experiments and never one table".
        """
        w = self.w
        w.use_segment_policy("equal-work")
        a = w.stamp_hash({"collection": w.collection_settings()})
        w.use_segment_policy("as-deployed")
        b = w.stamp_hash({"collection": w.collection_settings()})
        self.assertNotEqual(a, b)

    def test_binding_it_covers_this_process_and_the_ones_it_spawns(self):
        """`fullrun.py` runs each arm as a subprocess, so a policy that lived
        only in this process would leave the arms free to disagree."""
        w = self.w
        w.use_segment_policy("as-deployed")
        self.assertEqual(os.environ["SEGMENT_POLICY"], "as-deployed")
        # CREATE is `collection_flags()` frozen at import, and the policy is
        # precisely which flags those are.
        self.assertNotIn("--segments", w.CREATE)
        w.use_segment_policy("equal-work")
        self.assertIn("--segments", w.CREATE)

    def test_an_override_of_the_number_does_not_rename_the_experiment(self):
        """`SEGMENTS=4` is an escape hatch for a one-off, not a third policy.

        The number is stamped beside the name, so a run that overrides it
        cannot silently claim to be the experiment it is no longer running.
        """
        w = self.w
        os.environ["SEGMENTS"] = "4"
        try:
            w.use_segment_policy("equal-work")
            self.assertEqual(w.segments(), 4)
            settings = w.collection_settings()
            self.assertEqual(settings["segment_policy"], "equal-work")
            self.assertEqual(settings["segments"], 4)
        finally:
            os.environ.pop("SEGMENTS", None)

    def test_an_unknown_policy_is_refused_at_the_flag(self):
        with self.assertRaises(ValueError):
            self.w.use_segment_policy("one-segment")


class CgroupIoDelegationTests(unittest.TestCase):
    """`setup.io_levels`: which cgroup levels must pass `io` to their children.

    A cgroup has `io.stat` only where its *parent* enabled `io`, and the engines
    run in a transient `systemd-run --user --scope` whose parent is the user
    manager's `app.slice`. Both the §7.1 check and `delegate_cgroup_io` stopped
    at `user@UID.service`, one level short of it -- so the gate reported the
    controller "delegated to user.slice, so block-layer read/write operations
    are measurable" while `app.slice` passed down `memory pids` and every report
    printed `disk read ops: unknown` beside real byte counts.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.setup = importlib.import_module("setup")

    def tearDown(self):
        self.tmp.cleanup()

    def _tree(self, app_control: str) -> str:
        """A fake user.slice whose deepest level carries `app_control`."""
        root = Path(self.tmp.name) / "user.slice"
        mgr = root / "user-1000.slice" / "user@1000.service"
        (mgr / "app.slice").mkdir(parents=True)
        full = "cpu io memory pids"
        for d, ctl in ((root, full), (root / "user-1000.slice", full),
                       (mgr, full), (mgr / "app.slice", app_control)):
            (d / "cgroup.subtree_control").write_text(ctl)
        return str(root)

    def test_the_scopes_own_parent_counts_as_a_level(self):
        root = self._tree("cpu io memory pids")
        self.assertIn("app.slice", [d.name for d in self.setup.io_levels(root)])
        self.assertEqual(self.setup.io_missing(root), [],
                         "nothing is missing once app.slice passes io down")

    def test_io_reaching_only_the_user_manager_is_not_measurable(self):
        """This host's exact shape before the fix: io enabled every level down
        to `user@1000.service`, and `app.slice` passing down `memory pids`."""
        root = self._tree("memory pids")
        self.assertEqual([d.name for d in self.setup.io_missing(root)], ["app.slice"],
                         "the level the gate used to skip is the one that mattered")


if __name__ == "__main__":
    unittest.main()


class EnvHashStampTests(unittest.TestCase):
    """§7.1's environment hash, from the gate's mouth to the refusal that reads it.

    Three files touch this value and none of them import each other:
    `bench/setup.py` prints it, `workloads.env_hash_of_gate` stamps it into
    `run.json`, and `results.py` parses it out of `env.txt` for the §8 store.
    A stamp that silently stamps nothing is worse than no stamp -- the refusal
    downstream (`compare.env_matches`) is permissive by design where it cannot
    know, so a null hash reads as "no disagreement" and permits everything.
    """

    CHECK_LINE = "environment hash: 373e8531fd3d1bf6"

    def test_reads_the_line_check_actually_prints(self):
        self.assertEqual(
            workloads.env_hash_of_gate(f"some preamble\n{self.CHECK_LINE}\ntail"),
            "373e8531fd3d1bf6")

    def test_the_describe_body_line_is_not_the_check_line(self):
        """`setup.py` writes `env_hash=<h>` into the hash *body* and prints
        `environment hash: <h>` as the verdict. The first cut of the stamp
        matched the body line, which `check` never emits, so every run.json
        carried a null hash while looking like it carried a real one."""
        self.assertIsNone(workloads.env_hash_of_gate("env_hash=373e8531fd3d1bf6"))

    def test_absent_is_none_not_a_guess(self):
        self.assertIsNone(workloads.env_hash_of_gate("no hash here"))

    def test_the_real_gate_output_is_parseable_by_both_readers(self):
        """The integration half, and the one that would have caught the bug.

        `bench/setup.py check` is run for real. Its exit code is ignored: on a
        busy host the gate fails and still prints its hash, and what is under
        test is the *format*, not the verdict. Both consumers' patterns are
        asserted against the same bytes, so a change to what `setup.py` prints
        breaks this rather than silently zeroing a field in two places.
        """
        root = Path(workloads.__file__).resolve().parents[2]
        r = subprocess.run([sys.executable, str(root / "bench/setup.py"), "check"],
                           capture_output=True, text=True, timeout=180)
        out = r.stdout + r.stderr
        stamped = workloads.env_hash_of_gate(out)
        self.assertIsNotNone(stamped, f"no environment hash in gate output:\n{out[-800:]}")

        # `results.py` keeps its own copy of this pattern because it imports no
        # harness module. Same bytes, same answer, or the §8 store records
        # "unknown" for every row and nothing says so.
        import re
        m = re.search(r"environment hash: ([0-9a-f]+)", out)
        self.assertIsNotNone(m, "results.py's pattern no longer matches the gate")
        self.assertEqual(m.group(1), stamped)


class WorkloadsPatchTests(unittest.TestCase):
    """A patch of a `workloads` name reaches the code that reads it.

    The run context moved to `context.CTX` and the code out of `workloads`
    into modules of its own; a `mock.patch.object(workloads, ...)` that
    rebinds a name nothing reads any more would pass while the code under
    test kept the real value, and could run real commands.
    """

    def setUp(self):
        os.environ.pop("SEGMENTS", None)

    def test_a_run_context_patch_reaches_its_reader(self):
        with workloads_patch(SEGMENT_POLICY=workloads.SegmentPolicy.as_deployed):
            self.assertIs(workloads.SEGMENT_POLICY, workloads.SegmentPolicy.as_deployed)
            self.assertIsNone(workloads.segments())
        with workloads_patch(SEGMENT_POLICY=workloads.SegmentPolicy.equal_work):
            self.assertEqual(workloads.segments(), 1)

    def test_a_plain_setattr_of_a_run_context_name_is_refused(self):
        with self.assertRaises(AttributeError), \
                mock.patch.object(workloads, "SEGMENT_POLICY", workloads.SegmentPolicy.as_deployed):
            pass
        with self.assertRaises(AttributeError):
            workloads.DATASET = "scifact"

    def test_a_patch_of_a_moved_function_reaches_its_callers(self):
        """`w11_n` scales by `upload_n`, which `context` defines: a patch of
        `upload_n` reaches `w11_n` wherever either lives."""
        half = workloads.UPLOAD_N // 2
        with workloads_patch(upload_n=lambda: half):
            self.assertEqual(workloads.w11_n(), round(workloads.W11_N / 2))
            for m in ("workloads", *workloads.SPLIT_MODULES):
                if "upload_n" in vars(sys.modules[m]):
                    self.assertEqual(sys.modules[m].upload_n(), half, m)

    def test_a_plain_setattr_of_a_moved_name_is_refused(self):
        with self.assertRaises(AttributeError), \
                mock.patch.object(workloads, "upload_n", lambda: 1):
            pass

    def test_a_plain_setattr_of_a_leaf_modules_name_is_refused(self):
        """Seventeen names re-exported from the leaf modules (`host_load`,
        `identity`, ...) were neither refused nor forwarded."""
        for name in ("foreign_between", "STAMP_KEYS", "Gate", "PERCENTILES"):
            with self.assertRaises(AttributeError, msg=name), \
                    mock.patch.object(workloads, name, None):
                pass

    def test_a_patch_of_a_leaf_modules_name_reaches_its_module(self):
        import host_load
        with workloads_patch(FOREIGN_BUDGET_CORES=99):
            self.assertEqual(host_load.FOREIGN_BUDGET_CORES, 99)
        self.assertNotEqual(host_load.FOREIGN_BUDGET_CORES, 99)

    def test_a_dataset_patch_moves_what_follows_from_it(self):
        """`DATASET` patched on `CTX` alone kept the old corpus's width,
        distance and creation flags."""
        before = (workloads.DIM, workloads.METRIC, list(workloads.CREATE),
                  os.environ.get("STRAWMANN_DATASET"))
        with workloads_patch(DATASET="scifact"):
            self.assertEqual(workloads.DIM, workloads.paths.dim("scifact"))
            self.assertEqual(workloads.CREATE[:2], ["--distance", workloads.METRIC])
            self.assertEqual(os.environ["STRAWMANN_DATASET"], "scifact")
        with workloads_patch(METRIC="Manhattan"):
            self.assertEqual(workloads.CREATE[:2], ["--distance", "Manhattan"])
        self.assertEqual((workloads.DIM, workloads.METRIC, list(workloads.CREATE),
                          os.environ.get("STRAWMANN_DATASET")), before)

    def test_a_fullrun_patch_reaches_the_engines(self):
        import engines
        with fullrun_patch(ports_in_use=lambda *_a, **_k: ["x"]):
            self.assertEqual(engines.ports_in_use([1]), ["x"])

    def test_a_name_no_module_binds_is_an_error(self):
        with self.assertRaises(AttributeError), workloads_patch(NO_SUCH_NAME=1):
            pass

    def test_a_reload_reads_the_environment_again(self):
        os.environ["W9_PARALLEL"] = "3"
        try:
            self.assertEqual(importlib.reload(workloads).W9_PARALLEL, 3)
        finally:
            os.environ.pop("W9_PARALLEL")
            importlib.reload(workloads)
        self.assertEqual(workloads.W9_PARALLEL, 8)


class ConcurrencyKnobTests(unittest.TestCase):
    """`W9_PARALLEL` and `W4_CONNS` change what a row measures.

    Both are read once at import, so a test has to reload the module rather
    than set the variable — which is also the honest shape of the constraint:
    these are per-process knobs, not per-row ones.
    """

    def _reloaded(self, **env):
        for k, v in env.items():
            os.environ[k] = v
        try:
            return importlib.reload(workloads)
        finally:
            for k in env:
                os.environ.pop(k, None)

    def tearDown(self):
        importlib.reload(workloads)

    def test_w9_parallel_reaches_the_row_bfb_runs(self):
        """The knob exists because the bus makes W9 falsifiable at `-p 1`: an
        exhaustive fp32 scan re-read per query cannot beat aggregate bandwidth
        over corpus bytes. A knob that did not reach the flags would have
        produced a `-p 8` row wearing a `-p 1` label, which is worse than not
        asking the question (validation 13)."""
        w = self._reloaded(W9_PARALLEL="1")
        self.assertEqual(w.W9_PARALLEL, 1)
        w9 = next(x for x in w.table() if x.id == "W9")
        flags = [str(f) for f in w9.args]
        self.assertIn("-p", flags)
        self.assertEqual(flags[flags.index("-p") + 1], "1")

    def test_w9_defaults_to_eight(self):
        w = importlib.reload(workloads)
        w9 = next(x for x in w.table() if x.id == "W9")
        flags = [str(f) for f in w9.args]
        self.assertEqual(flags[flags.index("-p") + 1], "8")

    def test_w4_conns_reaches_the_row(self):
        """`-t 16 -c 8` opens ~128 sockets and a server with fewer closes the
        excess before the HTTP/2 preface, which cost an entire W4 run."""
        w = self._reloaded(W4_CONNS="8")
        self.assertEqual(w.W4_CONNS, 8)
        w4 = next(x for x in w.table() if x.id == "W4")
        flags = [str(f) for f in w4.args]
        self.assertEqual(flags[flags.index("-c") + 1], "8")


class ClientConcurrencyTests(unittest.TestCase):
    """`client_concurrency`: what the load generator offered, per row.

    Findings 52. The rows do not agree about concurrency and their throughput
    shares one column, so a qps read across rows without this compares two
    different loads. Both wrong conclusions in that entry were drawn from the
    published columns in one sitting.
    """

    def setUp(self):
        self.w = importlib.reload(workloads)

    def _of(self, wid: str) -> dict:
        w = next(x for x in self.w.table() if x.id == wid)
        return self.w.client_concurrency(w)

    def test_an_unpinned_flag_records_bfbs_default_not_none(self):
        """The row did offer a concurrency; `None` would read as unknown.
        W3 pins `-p 1` and leaves the threads and connections to bfb."""
        c = self._of("W3")
        self.assertEqual(c["client_threads"], self.w.BFB_DEFAULT_THREADS)
        self.assertEqual(c["client_threads"], 2)
        self.assertEqual(c["client_defaults"].split(), ["-t", "-c"])

    def test_a_pinned_flag_is_recorded_and_not_marked_default(self):
        c = self._of("W10-ef128")
        self.assertEqual(c["client_parallel"], 8)
        self.assertNotIn("-p", c["client_defaults"].split())

    def test_the_pair_that_caused_the_misreading_differs(self):
        """W10's ladder ran at four times W6's, and the table prints both.
        W5, the quantized rows and W12 took W4's client on 2026-10-06; W10's
        ladder stays at 8."""
        self.assertEqual(self._of("W10-ef128")["client_parallel"], 8)
        for wid in ("W5", "W6", "W6-ef128", "W7", "W8", "W14-2bit", "W12-sel1",
                    "W12-sel10", "W12-sel10-ef128"):
            self.assertEqual(self._of(wid), self._of("W4"), wid)

    def test_open_loop_records_no_parallel(self):
        """bfb ignores `--parallel` under `--rps`, so a number would be fiction."""
        c = self._of("W4-sat90")
        self.assertIsNone(c["client_parallel"])
        self.assertEqual(c["client_threads"], 16)

    def test_single_query_row_is_one(self):
        self.assertEqual(self._of("W3")["client_parallel"], 1)

    def test_w4_records_all_three(self):
        c = self._of("W4")
        self.assertEqual((c["client_parallel"], c["client_threads"]), (64, 16))
        self.assertEqual(c["client_connections"], self.w.W4_CONNS)
        self.assertEqual(c["client_defaults"], "")

    def test_every_search_row_records_a_concurrency(self):
        """A qps with no recorded load is the state this fix exists to end."""
        for w in self.w.table():
            if w.upload_only:
                continue
            c = self.w.client_concurrency(w)
            with self.subTest(row=w.id):
                self.assertIsNotNone(c["client_threads"])
                self.assertIsNotNone(c["client_connections"])
                if self.w.load_mode_of(w) is not self.w.LoadMode.open_loop:
                    self.assertIsNotNone(c["client_parallel"])

    def test_long_flag_spellings_are_read(self):
        w = self.w.Workload("X", "x", ["--parallel", "9", "--threads", "3",
                                       "--connections", "4", "--search"])
        c = self.w.client_concurrency(w)
        self.assertEqual((c["client_parallel"], c["client_threads"],
                          c["client_connections"]), (9, 3, 4))
        self.assertEqual(c["client_defaults"], "")

    def test_a_row_reaching_rows_json_carries_it(self):
        """The field has to survive `Result`, not merely exist in the helper."""
        from dataclasses import asdict
        r = self.w.Result("W3", self.w.Status.ok, 1, 0, 0, "", 1.0, 1.0, "",
                          **self.w.client_concurrency(
                              next(x for x in self.w.table() if x.id == "W3")))
        d = asdict(r)
        self.assertEqual(d["client_parallel"], 1)
        self.assertIn("-t", d["client_defaults"])


class NightrunTests(unittest.TestCase):
    """`nightrun.py`: what an unattended night adds around `fullrun.py`."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "bench/results").mkdir(parents=True)
        import nightrun
        self.n = importlib.reload(nightrun)

    def tearDown(self):
        self.tmp.cleanup()

    def test_print_ref_resolves_as_the_run_does(self):
        """`--print-ref` asked `auto` directly, so a BM25 night printed a
        refusal for a reference its run never takes."""
        asked = []

        def resolve(arg, labels, cfg):
            asked.append((arg, cfg.dataset, cfg.perf_set, cfg.segment_policy))
            return 1234.0

        with fullrun_patch(resolve_rps_reference=resolve), \
                mock.patch.dict(os.environ, {"RPS_REFERENCE": ""}):
            self.assertIsNone(self.n.run_reference("scifact", ["sm-a-1201", "qd-a-1201"]))
            self.assertEqual(asked, [])
            self.assertEqual(self.n.run_reference("sift1m", ["sm-a-1201", "qd-a-1201"]), 1234.0)
            self.assertEqual(asked, [("auto", "sift1m", "default", "equal-work")])
            os.environ["RPS_REFERENCE"] = "3000"
            self.n.run_reference("scifact", ["sm-a-1201", "qd-a-1201"])
            self.assertEqual(asked[-1][0], "3000")

    def test_dirty_names_code_changes_and_counts_documents_apart(self):
        """1012's sift1m logged `dirty=5`: the chain's own comparison pages,
        indistinguishable from an uncommitted engine change."""
        self.assertEqual(self.n.dirty_summary(""), "dirty=0")
        got = self.n.dirty_summary(" M docs/comparison-quora.md\n M docs/index.html\n")
        self.assertEqual(got, "dirty=0, 2 document(s) modified "
                              "(docs/comparison-quora.md, docs/index.html)")
        got = self.n.dirty_summary(" M src/text/index.zig\n M README.md\n")
        self.assertTrue(got.startswith("dirty=1 (src/text/index.zig)"), got)

    def test_dirty_does_not_count_untracked_output_as_code(self):
        """1102 logged `dirty=1 (conformance/differ-both/)` on every night: a
        directory of text-differ JSON, not a change to anything built."""
        got = self.n.dirty_summary("?? conformance/differ-both/fiqa-k1.2-b0.75.json\n")
        self.assertEqual(got, "dirty=0, 1 untracked non-source file(s) "
                              "(conformance/differ-both/fiqa-k1.2-b0.75.json)")
        # An untracked source file is still code, and so is a tracked change
        # under a code path whatever its suffix.
        self.assertTrue(self.n.dirty_summary("?? src/new.zig\n").startswith("dirty=1"))
        self.assertTrue(self.n.dirty_summary(
            " M conformance/fixtures/a.json\n").startswith("dirty=1"))

    def test_dirty_reads_the_first_status_line_whole(self):
        """`git()` stripped the output, so the first ` M src/...` lost its
        leading column and read as the document `rc/...`."""
        def run(*a):
            subprocess.run(["git", *a], cwd=self.root, check=True, capture_output=True)
        run("init", "-q")
        (self.root / "src").mkdir()
        (self.root / "src/a.zig").write_text("a")
        run("add", ".")
        run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a")
        (self.root / "src/a.zig").write_text("b")
        got = self.n.dirty_summary(self.n.git(["status", "--short"], self.root))
        self.assertEqual(got, "dirty=1 (src/a.zig)")

    def test_labels_are_stamped_with_the_date(self):
        self.assertEqual(self.n.labels("2026-09-23", "sift1m"),
                         ("sm-sift-perf-0923", "qd-sift-perf-0923"))
        self.assertEqual(self.n.labels("2026-10-01", "dbpedia-openai-1m"),
                         ("sm-dbp1m-perf-1001", "qd-dbp1m-perf-1001"))
        self.assertEqual(self.n.family("glove-100"), "glove-100-perf")
        # A features-only night is its own family and directory, so it is
        # never a full night's previous pair nor shares its log.
        self.assertEqual(self.n.labels("2026-12-13", "sift1m", features_only=True),
                         ("sm-sift-feat-1213", "qd-sift-feat-1213"))
        self.assertEqual(self.n.family("glove-100", features_only=True), "glove-100-feat")
        self.assertEqual(self.n.night_dir(Path("/r"), "2026-12-13", "sift1m", True).name,
                         "night-20261213-sift1m-features")

    def test_a_date_that_would_mislabel_the_night_is_refused(self):
        """`labels` slices the string: `2026-12-8` made `sm-sift-perf-128`."""
        for bad in ("2026-12-8", "20261208", "2026-13-01"):
            with self.assertRaises(SystemExit, msg=bad), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.n.main([bad, "sift1m"], root=self.root)
            self.assertIn("YYYY-MM-DD", err.getvalue())

    def _analyse(self, night, stream_lines, rc=0):
        def run(cmd, stdout=None, **_k):
            stdout.write("".join(json.dumps(e) + "\n" for e in stream_lines))
            return mock.Mock(returncode=rc)
        logged = []
        with mock.patch.object(self.n.shutil, "which", return_value="/x/claude"), \
                mock.patch.object(self.n.subprocess, "run", run):
            self.n.analyse(self.root, night, "sift1m", "sm", "qd", None, logged.append)
        return logged

    def test_a_failed_analysis_redo_keeps_the_analysis_there(self):
        night = self.root / "bench/results/night-20261112-sift1m"
        night.mkdir(parents=True)
        (night / "analysis.md").write_text("the first analysis\n")
        logged = self._analyse(night, [{"type": "error"}], rc=1)
        self.assertEqual((night / "analysis.md").read_text(), "the first analysis\n")
        self.assertIn("left as it was", logged[-1])
        self._analyse(night, [{"type": "result", "result": "the redo\n"}])
        self.assertEqual((night / "analysis.md").read_text(), "the redo\n")
        self.assertEqual(sorted(p.name for p in night.glob("*.tmp")), [])

    def test_a_hung_analysis_is_killed_and_logged(self):
        """`claude` ran with no timeout: a hang blocked every chained corpus."""
        night = self.root / "bench/results/night-20261112-sift1m"
        night.mkdir(parents=True)
        seen = {}

        def run(cmd, stdout=None, timeout=None, **_k):
            seen["timeout"] = timeout
            stdout.write(json.dumps({"type": "result", "result": "partial\n"}) + "\n")
            raise subprocess.TimeoutExpired(cmd, timeout)

        logged = []
        with mock.patch.object(self.n.shutil, "which", return_value="/x/claude"), \
                mock.patch.object(self.n.subprocess, "run", run):
            self.n.analyse(self.root, night, "sift1m", "sm", "qd", None, logged.append)
        self.assertEqual(seen["timeout"], self.n.ANALYSIS_TIMEOUT_S)
        self.assertGreaterEqual(self.n.ANALYSIS_TIMEOUT_S, 3600)
        self.assertTrue(any("timed out" in m for m in logged))
        self.assertEqual((night / "analysis.md").read_text(), "partial\n")

    def test_a_second_run_of_one_night_refuses_rather_than_sharing_a_log(self):
        """A failed launch's analysis was still running when its directory was
        removed and a second launch recreated it, so a stray "analysis exited 0"
        from the dead run landed in the middle of the live one's log."""
        night = self.root / "bench/results/night-20260923-sift1m"
        night.mkdir(parents=True)
        (night / "night.log").write_text("2026-09-23 03:51:37 night run starting\n")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = self.n.main(["2026-09-23", "sift1m"], root=self.root)
        self.assertEqual(rc, self.n.EXIT_LOG_EXISTS)
        self.assertIn("exists", err.getvalue())
        self.assertEqual((night / "night.log").read_text().count("\n"), 1)

    def test_analysis_only_redoes_the_analysis_and_measures_nothing(self):
        """1113's h-and-m analysis died on a network error after the night's
        226 minutes; the only way to redo it was by hand."""
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = self.n.main(["--analysis-only", "2026-11-12", "sift1m"], root=self.root)
        self.assertEqual(rc, self.n.EXIT_NO_NIGHT)
        self.assertIn("already ran", err.getvalue())
        night = self.n.night_dir(self.root, "2026-11-12", "sift1m")
        self.assertFalse(night.exists())

        night.mkdir(parents=True)
        (night / "night.log").write_text("2026-11-12 22:00:43 night run starting\n")
        seen = []
        with mock.patch.object(self.n, "analyse",
                               lambda root, night, *rest: seen.append((night, rest[:3]))), \
                mock.patch.object(self.n.subprocess, "run",
                                  side_effect=AssertionError("nothing is run")):
            rc = self.n.main(["--analysis-only", "2026-11-12", "sift1m"], root=self.root)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [(night, ("sift1m", "sm-sift-perf-1112", "qd-sift-perf-1112"))])
        text = (night / "night.log").read_text()
        self.assertTrue(text.startswith("2026-11-12 22:00:43 night run starting\n"))
        self.assertIn("analysis redone", text)

    def test_two_datasets_on_one_night_get_a_directory_each(self):
        """2026-09-27's laion-small-clip run found that morning's dbpedia
        night in `night-20260927` and refused to start."""
        taken = self.n.night_dir(self.root, "2026-09-27", "dbpedia-openai-1m")
        taken.mkdir(parents=True)
        (taken / "night.log").write_text("2026-09-26 23:00:13 night run starting\n")
        other = self.n.night_dir(self.root, "2026-09-27", "laion-small-clip")
        self.assertNotEqual(taken, other)
        self.assertEqual(other.name, "night-20260927-laion-small-clip")
        with mock.patch.dict(os.environ, {"QDRANT_BINARY": str(self.root / "absent")}):
            rc = self.n.main(["2026-09-27", "laion-small-clip"], root=self.root)
        # Past the one-run-per-directory check, to the next refusal.
        self.assertEqual(rc, self.n.EXIT_NO_QDRANT)
        self.assertTrue((other / "night.log").exists())
        self.assertEqual((taken / "night.log").read_text().count("\n"), 1)

    def test_no_qdrant_binary_stops_before_anything_runs(self):
        with mock.patch.dict(os.environ, {"QDRANT_BINARY": str(self.root / "absent")}):
            rc = self.n.main(["2026-09-23", "sift1m"], root=self.root)
        self.assertEqual(rc, self.n.EXIT_NO_QDRANT)
        self.assertIn("EXIT=97", (self.root / "bench/results/night-20260923-sift1m/night.log")
                      .read_text())

    def test_the_run_keeps_a_copy_of_its_report(self):
        """A later re-render of the same pair writes the same file name, and
        on 2026-09-23 one replaced the run's own render."""
        results = self.root / "bench/results"
        page = results / "report-sift1m-sm-a-vs-qd-a-2026-09-23-0230.html"
        page.write_text("the run's render")
        night = results / "night-20260923-sift1m"
        night.mkdir()
        got = self.n.keep_report(self.root, night, "sift1m", "sm-a", "qd-a",
                                 self.n.Log(night / "night.log"))
        self.assertEqual(got, page)
        page.write_text("a later re-render")
        self.assertEqual((night / page.name).read_text(), "the run's render")
        self.assertEqual((night / "report.path").read_text().strip(), str(page))

    def test_no_report_is_recorded_as_none(self):
        night = self.root / "bench/results/night-20260923-sift1m"
        night.mkdir()
        self.assertIsNone(self.n.keep_report(self.root, night, "sift1m", "sm-a", "qd-a",
                                             self.n.Log(night / "night.log")))
        self.assertEqual((night / "report.path").read_text().strip(), "none")

    def test_the_provenance_line_says_when_the_binary_predates_its_commit(self):
        repo = self.root / "qdrant"
        (repo / "target/release").mkdir(parents=True)
        binary = repo / "target/release/qdrant"
        binary.write_bytes(b"\x7fELF")
        os.utime(binary, (1_000_000_000, 1_000_000_000))   # 2001, before any commit
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        for cmd in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
            subprocess.run(["git", *cmd], cwd=repo, env=env, check=True)
        line = self.n.qdrant_provenance(binary)
        self.assertIn("BINARY PREDATES THIS COMMIT", line)
        self.assertIn("sha256=", line)
        os.utime(binary)   # now: built after the commit
        self.assertNotIn("PREDATES", self.n.qdrant_provenance(binary))

    def test_the_analysis_is_the_longest_message_not_the_last(self):
        """0927's last message was a one-line reply to a late notification,
        and `--output-format text` kept only that."""
        import json as js
        report = "# Night run\n\n" + "a finding\n" * 200
        stream = "\n".join(js.dumps(e) for e in [
            {"type": "system", "subtype": "init"},
            {"type": "assistant", "message": {"content": [
                {"type": "text", "text": "Reading the logs."},
                {"type": "tool_use", "name": "Read", "input": {}}]}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": report}]}},
            {"type": "assistant", "message": {"content": [
                {"type": "text", "text": "That notification adds nothing."}]}},
            {"type": "result", "result": "That notification adds nothing."}])
        self.assertEqual(self.n.analysis_text(stream + "\nnot json\n"), report)
        self.assertEqual(self.n.analysis_text(""), "")

    def test_the_provenance_line_says_why_a_copy_has_no_commit(self):
        """0927's binary was a copy under ~/.cache, and the line read `commit=?`."""
        (self.root / "cache").mkdir()
        binary = self.root / "cache/qdrant"
        binary.write_bytes(b"\x7fELF")
        self.assertIn("commit=not in a git tree; fullrun reads it from the server banner",
                      self.n.qdrant_provenance(binary))
        # And after the run, the build the banner named, from run.json.
        meta = self.root / "run.json"
        meta.write_text(json.dumps({"qdrant": {"commit": "878843e6",
                                                "commit_source": "server banner"}}))
        self.assertEqual(self.n.qdrant_build_recorded(meta),
                         "qdrant build 878843e6 (server banner, run.json)")
        meta.write_text(json.dumps({"qdrant": {}}))
        self.assertIsNone(self.n.qdrant_build_recorded(meta))

    def test_the_provenance_line_names_a_sidecar_commit_as_a_sidecar(self):
        """1102's copy had a sidecar, and night.log said both "not in a git
        tree; fullrun reads it from the server banner" and "(checkout,
        run.json)": neither was where the commit came from."""
        (self.root / "cache").mkdir()
        binary = self.root / "cache/qdrant-dev-e5fa1f3ce"
        binary.write_bytes(b"\x7fELF")
        (self.root / "cache/qdrant-dev-e5fa1f3ce.json").write_text(
            '{"cargo_profile": "release", "commit": "e5fa1f3ce"}')
        line = self.n.qdrant_provenance(binary)
        self.assertIn("commit=e5fa1f3ce (sidecar qdrant-dev-e5fa1f3ce.json)", line)
        self.assertNotIn("server banner", line)
        meta = self.root / "run.json"
        meta.write_text(json.dumps({"qdrant": {
            "commit": "e5fa1f3ce", "commit_source": "sidecar qdrant-dev-e5fa1f3ce.json"}}))
        self.assertEqual(self.n.qdrant_build_recorded(meta),
                         "qdrant build e5fa1f3ce (sidecar qdrant-dev-e5fa1f3ce.json, run.json)")
        self.assertIsNone(self.n.qdrant_build_recorded(self.root / "absent.json"))

    def test_a_whole_night_end_to_end_with_a_stub_fullrun(self):
        """Every step once, in order, from a temp tree: provenance, the one
        `fullrun.py` call and its flags, the report copy, the closing line."""
        results = self.root / "bench/results"
        (self.root / "bench/harness").mkdir(parents=True, exist_ok=True)
        (self.root / "bench/harness/fullrun.py").write_text(
            "import sys, pathlib\n"
            "a = sys.argv\n"
            "sm, qd = a[a.index('--strawmann-label') + 1], a[a.index('--qdrant-label') + 1]\n"
            "pathlib.Path('bench/results/report-sift1m-' + sm + '-vs-' + qd + "
            "'-2026-09-24-0230.html').write_text('page')\n"
            "print('args', ' '.join(a[1:]))\n")
        binary = self.root / "qdrant"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        env = {"QDRANT_BINARY": str(binary), "HOME": str(self.root)}   # no claude here
        with mock.patch.dict(os.environ, env), \
                fullrun_patch(previous_pair=lambda labels: None):
            rc = self.n.main(["2026-09-24", "sift1m"], root=self.root)
        self.assertEqual(rc, 0)
        night = results / "night-20260924-sift1m"
        log = (night / "night.log").read_text()
        for line in ("labels sm-sift-perf-0924 / qd-sift-perf-0924", "qdrant binary",
                     "no previous sift-perf pair", "fullrun.py exited 0",
                     "report copied", "no claude on PATH", "ALL_DONE"):
            self.assertIn(line, log)
        out = (night / "fullrun.out").read_text()
        self.assertIn("--segment-policy equal-work --oversampling-policy defaults --perf", out)
        self.assertIn("--wait-for-gate 120", out)
        self.assertIn("oversampling defaults", log)
        # The command as run, so the analysis need not rebuild it from source.
        self.assertRegex(log, r"command: \S+ bench/harness/fullrun\.py .*"
                              r"--oversampling-policy defaults --perf .*"
                              r"--strawmann-label sm-sift-perf-0924 --qdrant-label qd-sift-perf-0924\n")
        # The reference is `fullrun`'s `auto`, not a number decided here.
        self.assertNotIn("--rps-reference", out)
        self.assertTrue((night / "report-sift1m-sm-sift-perf-0924-vs-qd-sift-perf-0924-"
                                  "2026-09-24-0230.html").exists())
        # The quantized experiment is chosen per night, from the environment
        # the timer sets, and forwarded as the flag rather than assumed.
        with mock.patch.dict(os.environ, {**env, "OVERSAMPLING_POLICY": "matched"}), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["2026-09-25", "sift1m"], root=self.root), 0)
        night = results / "night-20260925-sift1m"
        self.assertIn("--oversampling-policy matched", (night / "fullrun.out").read_text())
        self.assertIn("oversampling matched", (night / "night.log").read_text())
        # An explicit reference is forwarded, and logged as one.
        with mock.patch.dict(os.environ, {**env, "RPS_REFERENCE": "3230"}), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["2026-09-26", "sift1m"], root=self.root), 0)
        night = results / "night-20260926-sift1m"
        self.assertIn("--rps-reference 3230", (night / "fullrun.out").read_text())
        self.assertIn("rps reference: 3230 q/s, from $RPS_REFERENCE", (night / "night.log").read_text())
        # `none` is said as what it means, not as a rate.
        with mock.patch.dict(os.environ, {**env, "RPS_REFERENCE": "none"}), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["2026-09-27", "sift1m"], root=self.root), 0)
        log = (self.n.night_dir(self.root, "2026-09-27", "sift1m") / "night.log").read_text()
        self.assertIn("rps reference: none, from $RPS_REFERENCE: each engine", log)
        self.assertNotIn("none q/s", log)
        # A text corpus has no open-loop row, so no reference to find or miss.
        with mock.patch.dict(os.environ, env), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.n.main(["2026-09-28", "scifact"], root=self.root)
        log = (self.n.night_dir(self.root, "2026-09-28", "scifact") / "night.log").read_text()
        self.assertIn("rps reference: none needed, scifact's table has no open-loop row", log)
        self.assertNotIn("each engine uses its own saturation", log)
        # A features-only night forwards the flag, under its own labels.
        with mock.patch.dict(os.environ, env), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["--features-only", "2026-09-29", "sift1m"],
                                         root=self.root), 0)
        night = self.n.night_dir(self.root, "2026-09-29", "sift1m", features_only=True)
        out = (night / "fullrun.out").read_text()
        self.assertIn("--qdrant-label qd-sift-feat-0929 --features-only", out)


class OversamplingPolicyTests(unittest.TestCase):
    """The two quantized experiments, and the refusal that keeps them apart.

    Qdrant's SQ8 rescore pool is `limit`-sized and strawmANN's is
    `max(asked, ef)`, so §7.4 refuses the quantized rows a ratio at defaults.
    Findings 42 measured that the gap is the pool and nothing else, and that
    `oversampling 2` closes it. Tuning the knob is a different experiment from
    the default one, so both exist and neither may be ratioed against the other.
    """

    def setUp(self):
        self.w = importlib.reload(workloads)
        self.addCleanup(os.environ.pop, "OVERSAMPLING_POLICY", None)

    def _over(self, policy: str) -> dict:
        self.w.use_oversampling_policy(policy)
        return {x.id: self.w.quant_of(x)["quantization_oversampling"]
                for x in self.w.table()}

    def test_defaults_leaves_every_engine_on_its_own_pool(self):
        o = self._over("defaults")
        self.assertIsNone(o["W6"])
        self.assertIsNone(o["W8"])
        self.assertIsNone(o["W6-ef128"])

    def test_matched_asks_the_quantized_search_rows_for_two(self):
        o = self._over("matched")
        self.assertEqual(o["W6"], float(self.w.MATCHED_OVERSAMPLING))
        self.assertEqual(o["W8"], float(self.w.MATCHED_OVERSAMPLING))
        self.assertEqual(o["W6-ef128"], float(self.w.MATCHED_OVERSAMPLING))

    def test_a_row_that_names_its_own_is_left_alone(self):
        """W7 sends 4 because binary is inert without it; the policy must not
        overwrite a row's own choice, or it changes two things at once."""
        self.assertEqual(self._over("matched")["W7"], 4.0)
        self.assertEqual(self._over("defaults")["W7"], 4.0)

    def test_the_fp32_rows_are_untouched(self):
        """It is a quantized experiment, so W3, W4 and the W10 ladder must read
        identically under both policies or the run is measuring two changes."""
        d, m = self._over("defaults"), self._over("matched")
        for wid in ("W3", "W4", "W10-ef128", "W10-ef512", "W9", "W13"):
            with self.subTest(row=wid):
                self.assertIsNone(d[wid])
                self.assertIsNone(m[wid])

    def test_upload_rows_never_carry_a_search_flag(self):
        m = self._over("matched")
        for wid in ("W6-upload", "W7-upload", "W8-upload"):
            self.assertIsNone(m[wid], wid)

    def test_the_policy_is_stamped_and_therefore_hashed(self):
        self.w.use_oversampling_policy("matched")
        self.assertEqual(self.w.harness_stamp()["oversampling_policy"], "matched")
        self.assertIn("oversampling_policy", self.w.STAMP_KEYS)

    def test_two_policies_do_not_share_a_stamp_hash(self):
        """The refusal that makes them two experiments rather than one table."""
        self.w.use_oversampling_policy("defaults")
        a = self.w.stamp_hash(self.w.harness_stamp())
        self.w.use_oversampling_policy("matched")
        self.assertNotEqual(a, self.w.stamp_hash(self.w.harness_stamp()))

    def test_a_stamp_from_before_the_policy_hashes_as_its_rows_were(self):
        """19b1761 added the key and every earlier run's rows stopped matching
        their own `run.json`: the 0921 and 0908 sift1m pages lost every ratio."""
        import hashlib
        self.w.use_oversampling_policy("defaults")
        stamp = self.w.harness_stamp()
        legacy = {k: v for k, v in stamp.items() if k != "oversampling_policy"}
        before = [k for k in self.w.STAMP_KEYS if k != "oversampling_policy"]
        as_measured = hashlib.sha256(json.dumps({k: legacy.get(k) for k in before},
                                                sort_keys=True, default=str)
                                     .encode()).hexdigest()[:12]
        self.assertEqual(self.w.stamp_hash(legacy), as_measured)
        # A run that records the policy is still a different harness from one
        # that predates it; only its absence is forgiven, and only for this key.
        self.assertNotEqual(self.w.stamp_hash(stamp), self.w.stamp_hash(legacy))
        no_settle = {k: v for k, v in legacy.items() if k != "engine_settle"}
        self.assertNotEqual(self.w.stamp_hash(no_settle), self.w.stamp_hash(legacy))

    def test_pool_gives_every_quantized_row_an_ef_sized_pool(self):
        """Qdrant rescores `limit x oversampling` candidates, strawmANN
        `max(asked, ef)`. At `ef / limit` the two are the same number, which
        `matched`'s 2 is not for any row, and binary's 4 is not either."""
        o = self._over("pool")
        for wid, ef in (("W6", 128), ("W6-ef32", 32), ("W6-ef64", 64),
                        ("W6-ef256", 256), ("W6-ef512", 512), ("W7", 128), ("W8", 128)):
            with self.subTest(row=wid):
                self.assertEqual(o[wid], ef / 10)
        # W7's own 4 is replaced, not appended beside: one flag, one value.
        w7 = {x.id: x for x in self.w.table()}["W7"]
        self.assertEqual([str(a) for a in w7.args].count("--quantization-oversampling"), 1)
        for wid in ("W3", "W4", "W10-ef128", "W9", "W6-upload", "W7-upload"):
            with self.subTest(row=wid):
                self.assertIsNone(o[wid])
        self.assertEqual(self.w.pool_oversampling(5, 10), 1.0)   # never below 1

    def test_pool_is_its_own_experiment(self):
        self.w.use_oversampling_policy("matched")
        m = self.w.stamp_hash(self.w.harness_stamp())
        self.w.use_oversampling_policy("pool")
        self.assertEqual(self.w.harness_stamp()["oversampling_policy"], "pool")
        self.assertNotEqual(m, self.w.stamp_hash(self.w.harness_stamp()))

    def test_it_survives_the_subprocess_boundary(self):
        """`fullrun.py` binds it once and each arm is a separate process."""
        self.w.use_oversampling_policy("matched")
        self.assertEqual(os.environ["OVERSAMPLING_POLICY"], "matched")
        reloaded = importlib.reload(workloads)
        self.assertIs(reloaded.OVERSAMPLING_POLICY,
                      reloaded.OversamplingPolicy.matched)


class VisitedSetProvenanceTests(unittest.TestCase):
    """Which visited set served a row, recorded rather than inferred.

    `-Dvisited` makes §11's open question 3 measurable, and the measurement is
    worthless if a row does not say which arm produced it: the two binaries
    answer identically, so nothing else in the record distinguishes them.
    """

    def setUp(self):
        self.w = importlib.reload(workloads)

    def test_the_arm_reaches_the_row(self):
        ident = self.w.build_identity(
            {"strawmann": {"commit": "abc123", "binary_sha256": "d00d",
                           "optimize": "ReleaseFast", "visited_set": "bitmap"},
             "isa_build": "native", "gate": "pass", "profile": "as-deployed"})
        self.assertEqual(ident["visited_set"], "bitmap")
        self.assertIn("visited_set", self.w.BUILD_KEYS)

    def test_a_qdrant_row_says_nothing_about_it(self):
        """Qdrant has no such knob, so `None` is the honest value."""
        ident = self.w.build_identity(
            {"qdrant": {"version": "1.19.2-dev", "binary_sha256": "beef"},
             "gate": "pass"})
        self.assertIsNone(ident["visited_set"])

    def test_two_arms_are_a_mixed_build(self):
        """The refusal this exists for: one label, rows from both binaries."""
        import compare
        rows = {"W3": {"engine_build": "abc", "engine_binary": "d0",
                       "isa_build": "native", "optimize": "ReleaseFast",
                       "profile": "as-deployed", "visited_set": "generation"},
                "W4": {"engine_build": "abc", "engine_binary": "d0",
                       "isa_build": "native", "optimize": "ReleaseFast",
                       "profile": "as-deployed", "visited_set": "bitmap"}}
        self.assertEqual(len(compare.build_identities(rows)), 2)


class W9AbTests(unittest.TestCase):
    """The W9 experiment's plan and arithmetic, without an engine."""

    @classmethod
    def setUpClass(cls):
        cls.ab = importlib.import_module("w9_ab")

    def test_arms_that_share_a_worker_count_share_a_session_and_alternate(self):
        self.assertEqual(self.ab.plan(2), [
            (7, [("stream7", 1), ("batch8", 1), ("stream7", 2), ("batch8", 2)]),
            (4, [("stream4", 1), ("stream4", 2)])])

    def test_an_arms_rows_land_under_the_ab_directory(self):
        """They landed beside it, as `bench/results/<tag>-<arm>-r<rep>`."""
        seen = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(self.ab.ab_common, "run_row",
                                  lambda w, uri, results, **k: seen.append(results)
                                  or results.mkdir(parents=True) or {}), \
                contextlib.redirect_stdout(io.StringIO()):
            out = Path(d) / "w9ab-1214"
            self.ab.measure(self.ab.w9_row("stream7", 1, 10), "http://x", out, "stream7", 2)
            self.assertEqual(seen, [out / "stream7-r2"])
            self.assertTrue((out / "stream7-r2" / "row.json").is_file())

    def test_each_arm_is_the_tables_w9_with_one_thing_changed(self):
        w9 = {w.id: w for w in workloads.table()}["W9"]
        for arm, batch in (("stream7", 1), ("batch8", 8)):
            w = self.ab.w9_row(arm, batch, 1000)
            args = list(w.args)
            self.assertEqual(w.id, f"W9-{arm}")
            self.assertEqual(args[args.index("-n") + 1], "1000")
            self.assertEqual(workloads.batch_size_of(w), batch)
            # Everything else is W9's own invocation.
            rest = list(args)
            if "--search-batch-size" in rest:
                i = rest.index("--search-batch-size")
                del rest[i:i + 2]
            self.assertEqual(self.ab.set_n(rest, workloads.n_of(w9)), list(w9.args))
            self.assertIn("--search-exact", args)

    def test_the_summary_says_how_much_of_the_bus_each_arm_implies(self):
        corpus = 990_000 * 1536 * 4
        rows = [
            {"arm": "stream7", "qps": q, "n_queries": 1000, "duration_s": 1000 / q,
             "perf_task_clock_s": 7.0 * 1000 / q, "perf_cycles": 1.43e9 * 1000,
             "ipc": 0.26, "dram_bytes": 1.633e9 * 1000, "foreign": ""}
            for q in (9.7, 9.8, 9.9)] + [
            {"arm": "batch8", "qps": 30.0, "n_queries": 1000, "duration_s": 33.3,
             "foreign": "Xorg(6%)"}]
        got = {s["arm"]: s for s in self.ab.summarise(rows, corpus)}
        s7 = got["stream7"]
        self.assertEqual(s7["reps"], 3)
        self.assertAlmostEqual(s7["qps"], 9.8)
        self.assertAlmostEqual(s7["qps_spread"], 0.2)
        self.assertAlmostEqual(s7["cores"], 7.0)
        self.assertAlmostEqual(s7["cycles_per_q"], 1.43e9)
        self.assertAlmostEqual(s7["dram_mb_per_q"], 1633.0)
        self.assertAlmostEqual(s7["implied_gbs"], 9.8 * corpus / 1e9)   # ~59.6
        # A row without counters still gives its rate, and says what was busy.
        self.assertIsNone(got["batch8"]["ipc"])
        self.assertEqual(got["batch8"]["foreign"], ["Xorg(6%)"])
        self.assertNotIn("stream4", got)
        text = self.ab.table_text(self.ab.summarise(rows, corpus), "65.2 GB/s")
        self.assertIn("stream7", text)
        self.assertIn("59.6", text)

    def test_the_profile_attaches_to_the_engine_not_its_scope(self):
        with mock.patch.object(self.ab.procstat, "engine_processes",
                               lambda: [(10, "systemd-run"), (42, "strawmann")]):
            self.assertEqual(self.ab.strawmann_pid(), 42)
        # Two engines up is not a profile of either.
        with mock.patch.object(self.ab.procstat, "engine_processes",
                               lambda: [(42, "strawmann"), (43, "qdrant"), (44, "strawmann")]):
            self.assertIsNone(self.ab.strawmann_pid())
        argv = self.ab.perf_record_argv(42, Path("/tmp/x.data"))
        self.assertEqual(argv[:2], ["perf", "record"])
        self.assertIn("42", argv)


class BuildersAliveTests(unittest.TestCase):
    """The warning a launcher prints before measuring beside someone's build."""

    def test_builders_are_counted_by_name_and_nothing_else_is(self):
        procstat = importlib.import_module("procstat")
        procs = [(1, "systemd"), (2, "rustc"), (3, "rustc"), (4, "cargo"),
                 (5, "claude"), (6, "strawmann"), (7, "clippy-driver"), (8, "rustc")]
        self.assertEqual(procstat.builders_alive(procs),
                         ["cargo", "clippy-driver", "rustc x3"])
        self.assertEqual(procstat.builders_alive([(1, "bash"), (2, "claude")]), [])
        # And the real table reads without raising.
        self.assertIsInstance(procstat.builders_alive(), list)

    def test_the_night_log_names_a_running_build(self):
        n = importlib.import_module("nightrun")
        procstat = importlib.import_module("procstat")
        src = Path(n.__file__).read_text()
        self.assertIn("procstat.builders_alive()", src)
        with mock.patch.object(procstat, "processes", lambda: [(9, "rustc"), (10, "rustc")]):
            self.assertEqual(procstat.builders_alive(), ["rustc x2"])


class IsaSweepArgvTests(unittest.TestCase):
    """The forced-ISA sweep, pinned and counted as the published engine is."""

    def setUp(self):
        self.isa = importlib.reload(importlib.import_module("isa_sweep"))

    def test_an_arm_is_pinned_only_when_asked(self):
        arm = self.isa.arms(["avx512-256"])[0]
        bare = self.isa.server_argv(arm, 6334)
        self.assertNotIn("--pin", bare)
        pinned = self.isa.server_argv(arm, 6334, "4-11")
        self.assertEqual(pinned[pinned.index("--cpus") + 1], "4-11")
        self.assertEqual(pinned[pinned.index("--workers") + 1], "7")   # one I/O thread
        self.assertTrue(pinned[0].endswith("strawmann-avx512-256"))

    def test_a_pinned_arm_serves_from_the_published_placement(self):
        """Unpinned-and-unplaced, the arm served from the huge-page arena while
        the figures it is compared with were taken on the cached mapping."""
        arm = self.isa.arms(["avx2"])[0]
        argv = self.isa.server_argv(arm, 6334, "4-11")
        self.assertEqual(argv[argv.index("--default-placement") + 1], "cached")
        self.assertIn("--data-dir", argv)
        self.assertNotIn("--data-dir", self.isa.server_argv(arm, 6334))

    def test_the_client_is_placed_and_counted_when_asked(self):
        argv = self.isa.client_argv(6334, "avx2", ["W2", "W3"], "0-3", "default")
        self.assertEqual(argv[:3], ["taskset", "-c", "0-3"])
        self.assertEqual(argv[argv.index("--perf") + 1], "default")
        self.assertEqual(argv[-2:], ["W2", "W3"])
        plain = self.isa.client_argv(6334, "avx2", ["W3"])
        self.assertNotIn("taskset", plain)
        self.assertNotIn("--perf", plain)


class IdenticalInvocationTests(unittest.TestCase):
    """One configuration, one verdict (decision 6.5)."""

    def setUp(self):
        self.w = importlib.reload(workloads)

    def test_the_ladder_points_at_their_base_rows_ef_are_their_base_rows(self):
        groups = {tuple(sorted(g)) for g in self.w.identical_invocations()}
        self.assertIn(("W6", "W6-ef128"), groups)
        self.assertIn(("W12-sel1", "W12-sel1-ef128"), groups)
        self.assertIn(("W12-sel10", "W12-sel10-ef128"), groups)
        # Different offered loads are different configurations.
        self.assertFalse(any("W4-sat50" in g for g in groups))

    def test_the_group_takes_its_widest_spread(self):
        """0925's Qdrant: W12-sel1 at 0.9% and its twin at 7.4%, so the base
        row cleared a band its twin did not."""
        got = self.w.widest_per_configuration(
            {"W12-sel1": 0.0086, "W12-sel1-ef128": 0.0744, "W3": 0.01, "W6": 0.003})
        self.assertEqual(got["W12-sel1"], 0.0744)
        self.assertEqual(got["W12-sel1-ef128"], 0.0744)
        self.assertEqual(got["W3"], 0.01)
        # A member the floor does not cover stays uncovered.
        self.assertEqual(got["W6"], 0.003)
        self.assertNotIn("W6-ef128", got)


class QdrantRunModeTests(unittest.TestCase):
    def test_a_native_qdrant_runs_in_production_mode(self):
        """Unset, Qdrant's RUN_MODE is `development`: 4 search threads, audit
        logging of every request, DEBUG logs, every feature flag."""
        import engines
        src = Path(engines.__file__).read_text()
        body = src[src.index("class QdrantBinary"):src.index("class QdrantDocker")]
        self.assertIn('"RUN_MODE": "production"', body)


class W9CpuSetTests(unittest.TestCase):
    def test_cpu_lists_parse(self):
        ab = importlib.import_module("ab_common")
        self.assertEqual(ab.cpu_set("0-3"), {0, 1, 2, 3})
        self.assertEqual(ab.cpu_set("0-1,8,10-11"), {0, 1, 8, 10, 11})
        # One parser for the drivers, `fullrun` and the report: this one used
        # to raise on a space after a comma and on a trailing comma.
        self.assertEqual(ab.cpu_set("4-5, 8,"), {4, 5, 8})
        fullrun = importlib.import_module("fullrun")
        self.assertEqual(fullrun.cpu_count("4-11, 14,"), 9)


class CommitAbTests(unittest.TestCase):
    """findings 69's driver: several builds of the engine, the same rows."""

    def setUp(self):
        self.ab = importlib.import_module("commit_ab")

    def test_every_rep_runs_every_build_in_a_rotated_order(self):
        self.assertEqual(self.ab.plan(["a", "b", "c"], 3), [
            (1, "a"), (1, "b"), (1, "c"),
            (2, "b"), (2, "c"), (2, "a"),
            (3, "c"), (3, "a"), (3, "b")])

    def test_a_parent_commit_gets_a_plain_directory(self):
        self.assertEqual(self.ab.worktree_dir("b3ca8d2^").name, "b3ca8d2-parent")
        self.assertNotEqual(self.ab.worktree_dir("b3ca8d2^"), self.ab.worktree_dir("b3ca8d2"))

    def test_the_engine_binary_is_the_one_given(self):
        import engines
        with tempfile.TemporaryDirectory() as tmp, engine_start_stubbed() as seen:
            engines.StrawmannNative.published("4-11", 1, Path(tmp) / "server.log", 7, 10,
                                              binary=Path("/x/zig-out/bin/strawmann")).start()
        self.assertIn("/x/zig-out/bin/strawmann", seen[0])

    def test_an_arm_is_a_commit_a_named_commit_or_a_built_engine(self):
        arms = self.ab.parse_arms(
            ["b3ca8d2", "scan=HEAD", "two_hop=HEAD", "zig016=/w/zig-out/bin/strawmann"],
            ["scan=--filtered-plan scan", "two_hop=--filtered-plan two_hop"])
        self.assertEqual([a.name for a in arms], ["b3ca8d2", "scan", "two_hop", "zig016"])
        self.assertEqual(arms[0].source, "b3ca8d2")
        self.assertEqual(arms[1].flags, ("--filtered-plan", "scan"))
        self.assertEqual(arms[0].flags, ())
        self.assertTrue(arms[3].prebuilt)
        self.assertFalse(arms[1].prebuilt)

    def test_a_malformed_arm_or_flag_is_refused(self):
        for specs, flags in ((["=x"], []), (["a="], []), (["a=x", "a=y"], []),
                             (["a=x"], ["b=--x"]), (["a=x"], ["a="]), (["a=x"], ["a"]),
                             # The census knows the engine by name: `base` is load.
                             (["old=/w/bin/base"], [])):
            with self.assertRaises(ValueError, msg=(specs, flags)):
                self.ab.parse_arms(specs, flags)

    def test_one_commit_is_built_once_for_all_its_arms(self):
        built = []
        with tempfile.TemporaryDirectory() as tmp:
            pre = Path(tmp) / "strawmann"
            pre.write_text("")
            arms = self.ab.parse_arms(["scan=HEAD", "auto=HEAD", "old=abc", f"z={pre}"])
            with mock.patch.object(self.ab, "build",
                                   lambda c: built.append(c) or Path(f"/wt/{c}/strawmann")):
                got = self.ab.binaries_for(arms)
            self.assertEqual(built, ["HEAD", "abc"])
            self.assertEqual(got["scan"], got["auto"])
            self.assertEqual(got["z"], pre)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertIsNone(self.ab.binaries_for(
                    self.ab.parse_arms([f"gone={tmp}/missing/strawmann"])))
            self.assertIn("no engine at", err.getvalue())

    def test_an_arms_flags_reach_the_engine(self):
        import engines
        with tempfile.TemporaryDirectory() as tmp, engine_start_stubbed() as seen:
            engines.StrawmannNative.published("4-11", 1, Path(tmp) / "server.log", 7, 10,
                                              extra=["--filtered-plan", "scan"]).start()
        self.assertEqual(seen[0][-2:], ["--filtered-plan", "scan"])

    def test_drain_lines_and_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_text("listening\nindex: drain linked=58000 pending=0\nother\n")
            self.assertEqual(self.ab.drain_lines(log), ["index: drain linked=58000 pending=0"])
            self.assertEqual(self.ab.drain_lines(Path(tmp) / "missing.log"), [])
            rows = [{"id": "W4", "commit": c, "qps": q, "n_queries": 1000,
                     "perf_cycles": 1.3e9, "perf_instructions": 6.8e8, "dram_bytes": 1.8e9}
                    for c, q in (("old", 11400.0), ("old", 11500.0), ("new", 10800.0))]
            self.ab.write_summary(Path(tmp), rows, ["old", "new"])
            text = (Path(tmp) / "summary.txt").read_text()
            self.assertIn("11,450", text)
            self.assertLess(text.index("old"), text.index("new"))
            self.assertIn("1,758", text)

    def test_w16_recall_per_arm_is_swept_read_back_and_summarised(self):
        import recall
        argv = self.ab.recall_argv("t", "scan", "http://localhost:6334")
        self.assertEqual(argv[1:], [str(Path(self.ab.__file__).with_name("recall.py")),
                                    "t-scan-recall", "--engine", "http://localhost:6334",
                                    "--collections", "bench16"])
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "recall.json"
            f.write_text(json.dumps({"points": [
                {"ef": 32, "recall_at_10": 0.9957}, {"ef": 64, "recall_at_10": 0.9982},
                {"ef": 128, "recall_at_10": None}]}))
            seen = []
            with mock.patch.object(recall, "recall_path",
                                   lambda *a, **k: seen.append((a, k)) or f):
                got = self.ab.arm_recall("t", "scan", "h-and-m-2048-angular-filters")
            self.assertEqual(got, {32: 0.9957, 64: 0.9982})
            self.assertEqual(seen[0][0][0], "t-scan-recall")
            self.assertEqual(seen[0][1], {"grade": "tests"})
            with mock.patch.object(recall, "recall_path", lambda *a, **k: Path(tmp) / "no"):
                self.assertEqual(self.ab.arm_recall("t", "walk", "x"), {})
            rows = [{"id": "W16-ef32", "commit": "scan", "qps": 2000.0, "n_queries": 1000}]
            self.ab.write_summary(Path(tmp), rows, ["scan", "walk"], None,
                                  {"scan": got, "walk": {}})
            text = (Path(tmp) / "summary.txt").read_text()
            self.assertIn("scan      ef32 0.9957  ef64 0.9982", text)
            self.assertIn("walk      -", text)
            doc = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(doc["w16_recall"]["scan"], {"32": 0.9957, "64": 0.9982})

    def test_recall_tests_needs_the_w16_upload(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(self.ab.ab_common, "prepare") as prep:
            self.ab.main(["commit_ab.py", "--server-cpus", "4-11", "--client-cpus", "0-3",
                          "--commits", "HEAD", "--upload", "W12-upload", "--recall-tests"])
        prep.assert_not_called()

    def test_commits_are_required(self):
        """The default was findings 69's October range: a bare invocation built
        and measured five commits nobody asked about."""
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err, \
                mock.patch.object(self.ab.ab_common, "prepare") as prep:
            self.ab.main(["commit_ab.py", "--server-cpus", "4-11", "--client-cpus", "0-3"])
        prep.assert_not_called()
        self.assertIn("--commits", err.getvalue())

    def test_a_reset_governor_refuses_and_foreign_load_does_not(self):
        def gate(out, rc=1):
            return mock.patch.object(self.ab.ab_common.subprocess, "run", return_value=
                                     subprocess.CompletedProcess([], rc, out, ""))
        reset = ("  \x1b[31mFAIL\x1b[0m governor=powersave, expected performance\n"
                 "  FAIL boost=enabled\n")
        with gate(reset):
            self.assertEqual(self.ab.ab_common.host_setting_failures(),
                             ["FAIL governor=powersave, expected performance",
                              "FAIL boost=enabled"])
        with gate("  FAIL NOT quiescent: firefox(30%)\n"):
            self.assertEqual(self.ab.ab_common.host_setting_failures(), [])
        with gate("all ok\n", rc=0):
            self.assertEqual(self.ab.ab_common.host_setting_failures(), [])
        with gate("Traceback\n"):
            self.assertEqual(self.ab.ab_common.host_setting_failures(),
                             ["bench/setup.py check failed"])
        hung = subprocess.TimeoutExpired(["setup.py"], 120)
        with mock.patch.object(self.ab.ab_common.subprocess, "run", side_effect=hung) as run:
            self.assertEqual(self.ab.ab_common.host_setting_failures(),
                             ["bench/setup.py check timed out"])
        self.assertEqual(run.call_args.kwargs["timeout"], 120)
        with gate("x"), workloads_patch(
                transient_gate_failure=mock.Mock(return_value=True)):
            self.assertEqual(self.ab.ab_common.host_setting_failures(), [])
        argv = ["commit_ab.py", "--server-cpus", "4-11", "--client-cpus", "0-3",
                "--commits", "HEAD"]
        with gate(reset), contextlib.redirect_stderr(io.StringIO()) as err, \
                mock.patch.object(self.ab.ab_common, "prepare") as prep:
            self.assertEqual(self.ab.main(argv), 1)
        prep.assert_not_called()
        self.assertIn("governor=powersave", err.getvalue())
        with gate(reset), mock.patch.object(self.ab.ab_common, "prepare",
                                            side_effect=RuntimeError("went on")), \
                self.assertRaisesRegex(RuntimeError, "went on"):
            self.ab.main([*argv, "--lax"])


class PlannerAbTests(unittest.TestCase):
    """The filtered planner's refit: both plans forced on one build, per corpus."""

    def setUp(self):
        self.pa = importlib.import_module("planner_ab")

    def test_one_build_runs_as_both_plans_on_the_w12_ladder(self):
        argv = self.pa.argv("laion-small-clip", "abc1234", "planner-ab-1103", "4-11", "0-3", 1)
        ab = importlib.import_module("commit_ab")
        arms = ab.parse_arms(argv[argv.index("--commits") + 1:argv.index("--flags")],
                             [argv[i + 1] for i, a in enumerate(argv) if a == "--flags"])
        self.assertEqual([(a.name, a.source, a.flags) for a in arms], [
            ("scan", "abc1234", ("--filtered-plan", "scan")),
            ("two_hop", "abc1234", ("--filtered-plan", "two_hop"))])
        self.assertEqual(argv[argv.index("--upload") + 1], "W12-upload")
        self.assertIn("W12-sel10-ef512", argv)
        self.assertEqual(argv[argv.index("--tag") + 1], "planner-ab-1103-laion-small-clip")
        self.assertEqual(self.pa.argv("laion-small-clip", "abc1234", "planner-ab-1103", "4-11",
                                      "0-3", 1, "W12"), argv)

    def test_w16_runs_every_plan_and_the_model_on_the_corpus_s_own_tests(self):
        argv = self.pa.argv("h-and-m-2048-angular-filters", "abc1234", "t", "4-11", "0-3", 3,
                            "W16")
        ab = importlib.import_module("commit_ab")
        arms = ab.parse_arms(argv[argv.index("--commits") + 1:argv.index("--flags")],
                             [argv[i + 1] for i, a in enumerate(argv) if a == "--flags"])
        self.assertEqual([(a.name, a.flags) for a in arms], [
            ("scan", ("--filtered-plan", "scan")), ("two_hop", ("--filtered-plan", "two_hop")),
            ("walk", ("--filtered-plan", "walk")), ("auto", ("--filtered-plan", "auto"))])
        self.assertEqual(argv[argv.index("--upload") + 1], "W16-upload")
        rows = argv[argv.index("--rows") + 1:argv.index("--commits")]
        self.assertEqual(rows, [f"W16-ef{ef}" for ef in (32, 64, 128, 256, 512)])
        self.assertIn("--recall-tests", argv)
        self.assertNotIn("--recall-tests", self.pa.argv("laion-small-clip", "abc1234", "t",
                                                         "4-11", "0-3", 1))
        before = workloads.DATASET
        try:
            for ds in self.pa.W16_DATASETS:
                workloads.use_dataset(ds)
                self.assertTrue({"W16-upload", *rows} <= set(workloads.by_id()), ds)
        finally:
            workloads.use_dataset(before)

    def test_plans_narrows_the_arms_and_refuses_one_the_workload_lacks(self):
        argv = self.pa.argv("h-and-m-2048-angular-filters", "abc1234", "t", "4-11", "0-3", 3,
                            "W16", ("scan", "walk", "auto"))
        self.assertEqual(argv[argv.index("--commits") + 1:argv.index("--flags")],
                         ["scan=abc1234", "walk=abc1234", "auto=abc1234"])
        self.assertNotIn("two_hop=--filtered-plan two_hop", argv)
        self.assertEqual(self.pa.argv("laion-small-clip", "a", "t", "4-11", "0-3", 1, "W16", ()),
                         self.pa.argv("laion-small-clip", "a", "t", "4-11", "0-3", 1, "W16"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.pa.main(["planner_ab.py", "--plans", "walk"])

    def test_w16_refuses_a_corpus_without_filtered_tests(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.pa.main(["planner_ab.py", "--workload", "W16", "--datasets", "sift1m"])

    def test_the_model_break_even_is_where_filtered_plan_flips(self):
        # src/api/plan.zig's points at the sizes a query selects, m0=32: laion
        # (10,000 or 9,000 at d=512, ten or nine distinct keywords) walks
        # two-hop at ef 256 and scans at 512; sift1m (20,000 or 18,000 at
        # d=128) between 64 and 128; dbpedia and h-and-m past 512.
        self.assertTrue(256 < self.pa.model_break_even(10_000, 512) < 512)
        self.assertTrue(256 < self.pa.model_break_even(9_000, 512) < 512)
        self.assertTrue(64 < self.pa.model_break_even(20_000, 128) < 128)
        self.assertTrue(64 < self.pa.model_break_even(18_000, 128) < 128)
        self.assertGreater(self.pa.model_break_even(9_000, 1536), 512)
        self.assertGreater(self.pa.model_break_even(9_459, 2048), 512)
        # The exact flips plan.zig's tests assert either side of.
        self.assertEqual(int(self.pa.model_break_even(20_000, 128)), 102)
        self.assertEqual(int(self.pa.model_break_even(9_000, 512)), 334)
        self.assertEqual(int(self.pa.model_break_even(10_000, 512)), 377)

    def test_the_scan_row_cost_mirrors_handlers(self):
        rc = self.pa.scan_row_cycles
        self.assertEqual([rc(d) for d in (64, 128, 512, 1536, 2048, 4096)],
                         [72, 145, 800, 1530, 2250, 4500])
        self.assertEqual(rc(1024), 800 + 730 * 512 // 1024)
        costs = [rc(d) for d in range(4097)]
        self.assertEqual(costs, sorted(costs))

    def test_the_fit_names_a_wrong_pick(self):
        summary = [{"row": f"W12-sel10-ef{ef}", "commit": plan, "qps": q}
                   for plan, qs in (("scan", (1000, 1000, 1000)),
                                    ("two_hop", (3000, 1500, 600)))
                   for ef, q in zip((32, 128, 512), qs, strict=True)]
        got = self.pa.ladder(summary)
        self.assertEqual(got["two_hop"], {32: 3000, 128: 1500, 512: 600})
        # Model break-even ef (9,562 x 800 - 1,000,000) / 18,560 = 358: it
        # walks at 128 (right) and scans at 512 (right); at a measured
        # break-even under 128 it would be wrong at 128.
        line = self.pa.fit_line("laion", 512, got, 9_562)
        self.assertIn("model 358", line)
        self.assertNotIn("(wrong)", line)
        got["two_hop"][128] = 900
        self.assertIn("ef128:two_hop(wrong)", self.pa.fit_line("laion", 512, got, 9_562))
        self.assertIn("measured scan, not both",
                      self.pa.fit_line("laion", 512, {"scan": {32: 1.0}}, 1))


class SharedConstantsTests(unittest.TestCase):
    """One `ef` ladder and one load limit, each written once and imported."""

    def test_the_ef_ladders_are_one_tuple(self):
        import inspect
        pa = importlib.import_module("planner_ab")
        # Equal, not identical: other tests reload `workloads` under it.
        self.assertEqual(pa.EFS, workloads.EF_LADDER)
        self.assertIn("EFS = workloads.EF_LADDER\n", inspect.getsource(pa))
        self.assertIs(workloads.W16_EF, workloads.EF_LADDER)
        ids = {w.id for w in workloads.table()}
        for prefix in ("W6-ef", "W10-ef", "W12-sel1-ef", "W12-sel10-ef"):
            got = tuple(sorted(int(i[len(prefix):]) for i in ids
                               if i.startswith(prefix) and i[len(prefix):].isdigit()))
            self.assertEqual(got, workloads.EF_LADDER, prefix)
        self.assertNotIn("(32, 64, 128, 256, 512)",
                         inspect.getsource(workloads).replace(
                             "EF_LADDER = (32, 64, 128, 256, 512)", ""))

    def test_wait_quiet_waits_for_the_gates_load_limit(self):
        import inspect
        host_load = importlib.import_module("host_load")
        setup = importlib.import_module("setup")
        default = inspect.signature(host_load.wait_quiet).parameters["limit_pct"].default
        self.assertEqual(default, setup.LOAD_PER_CORE_MAX_PCT)
        self.assertIn("limit_pct: float = setup.LOAD_PER_CORE_MAX_PCT",
                      inspect.getsource(host_load))


class ReclaimAbTests(unittest.TestCase):
    """findings 62: a resident collection against one reclaimed and re-read."""

    def test_resident_rounds_then_a_reclaim_a_warm_round_and_reread_rounds(self):
        r = importlib.import_module("reclaim_ab")
        self.assertEqual(r.phases(2), [("resident", 1), ("resident", 2), ("reclaim", 0),
                                       ("warm", 1), ("reread", 1), ("reread", 2)])

    def test_reclaim_writes_the_request_and_reports_memory_current(self):
        r = importlib.import_module("reclaim_ab")
        with tempfile.TemporaryDirectory() as tmp:
            cg = Path(tmp) / "eng.scope"
            cg.mkdir()
            (cg / "memory.current").write_text(str(8 << 30))
            (cg / "memory.reclaim").write_text("")
            self.assertIn("eng.scope: ", r.reclaim(cg, 1 << 50))
            self.assertEqual((cg / "memory.reclaim").read_text(), str(1 << 50))
            # The kernel's EAGAIN for a partial reclaim is said, not raised.
            (cg / "memory.reclaim").unlink()
            (cg / "memory.reclaim").mkdir()
            self.assertIn("(Is a directory)", r.reclaim(cg, 1))
            (cg / "memory.current").unlink()
            self.assertIn("memory.current unreadable", r.reclaim(cg, 1))


class QdrantBuildAbTests(unittest.TestCase):
    """The Qdrant side of `commit_ab.py`: arms are binaries the caller built."""

    def setUp(self):
        self.ab = importlib.import_module("qdrant_build_ab")

    def test_arms_keep_their_order_and_refuse_a_malformed_or_repeated_one(self):
        arms = self.ab.parse_arms(["base=/a/qdrant", "prefetch=~/b/qdrant"])
        self.assertEqual(list(arms), ["base", "prefetch"])
        self.assertEqual(arms["base"], Path("/a/qdrant"))
        self.assertFalse(str(arms["prefetch"]).startswith("~"))
        for bad in (["base"], ["=x"], ["base="], ["a=/x", "a=/y"]):
            with self.assertRaises(ValueError, msg=bad):
                self.ab.parse_arms(bad)

    def test_the_session_uploads_the_row_asked_for(self):
        """Every session uploaded W2, so a W12 calibration measured its
        searches against a collection W12-upload had not built."""
        seen = []

        def session(engine, upload, uri, results, body):
            seen.append(upload.id)
            return 0

        args = types.SimpleNamespace(reps=1, rows=[], upload="W12-upload",
                                     server_cpus="4-11")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(self.ab.ab_common, "session", session), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.ab.run_sessions(args, Path(tmp), {"a": Path("/x/qdrant")},
                                                  []), 0)
        self.assertEqual(seen, ["W12-upload"])

    def test_a_binary_the_harness_cannot_recognise_is_refused(self):
        """`base` ran as process `base` and was counted as foreign load."""
        arms = self.ab.parse_arms(["a=/x/base", "b=/x/qdrant-avx512", "c=/x/qdrant"])
        self.assertEqual(self.ab.unrecognised_engines(arms), ["/x/base"])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = self.ab.main(["qdrant_build_ab.py", "--server-cpus", "4-11",
                               "--client-cpus", "0-3", "--arm", "base=/x/base"])
        self.assertEqual(rc, 2)
        self.assertIn("rename the binary", err.getvalue())

    def test_a_missing_binary_stops_before_anything_starts(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = self.ab.main(["qdrant_build_ab.py", "--server-cpus", "4-11",
                               "--client-cpus", "0-3", "--arm", "base=/nonexistent/qdrant"])
        self.assertEqual(rc, 2)
        self.assertIn("/nonexistent/qdrant", err.getvalue())


class W12FairnessTests(unittest.TestCase):
    """W12 compared strawmANN's own plan against a Qdrant held to the graph
    (10 KB full-scan threshold, 5 points at d=512) and without ACORN, which
    strawmANN's plan takes on its own (2026-10-06)."""

    def setUp(self):
        self.addCleanup(os.environ.pop, "W12_ACORN", None)
        self.w = importlib.reload(workloads)

    def _args(self, wid):
        return [str(a) for a in {x.id: x for x in self.w.table()}[wid].args]

    def test_only_bench12_takes_qdrants_shipped_full_scan_threshold(self):
        def threshold(wid):
            a = self._args(wid)
            return int(a[a.index("--full-scan-threshold") + 1])
        self.assertEqual(threshold("W12-upload"), 10_000)
        # W0 needs the floor to get a graph at all, and every other collection keeps it.
        for wid in ("W0-upload", "W2", "W6-upload", "W7-upload"):
            self.assertEqual(threshold(wid), self.w.FULL_SCAN_THRESHOLD_KB, wid)

    def test_w12_searches_let_qdrant_use_acorn_and_nothing_else_does(self):
        for wid in ("W12-sel1", "W12-sel10", "W12-sel1-ef32", "W12-sel10-ef512"):
            self.assertIn("--acorn", self._args(wid), wid)
        for wid in ("W4", "W5", "W6", "W10-ef128", "W12-upload"):
            self.assertNotIn("--acorn", self._args(wid), wid)
        os.environ["W12_ACORN"] = "0"
        self.w = importlib.reload(workloads)
        self.assertNotIn("--acorn", self._args("W12-sel10"))

    def test_both_are_in_the_hashed_collection_settings(self):
        settings = self.w.collection_settings()
        self.assertEqual(settings["w12_full_scan_threshold_kb"], 10_000)
        self.assertTrue(settings["w12_acorn"].startswith("on"))
        self.assertIn("collection", self.w.STAMP_KEYS)


class PlannerCalibrationTests(unittest.TestCase):
    """The scan-or-walk calibration for Qdrant's filtered search."""

    def setUp(self):
        self.c = importlib.import_module("planner_calibration")

    def test_the_plan_covers_every_width_filter_and_arm_once(self):
        runs = self.c.plan()
        self.assertEqual(len(runs), len(self.c.DATASETS) * len(self.c.FILTERS) * 2)
        self.assertEqual(len({(r["dataset"], r["tag"]) for r in runs}), len(runs))
        walk = next(r for r in runs if r["arm"] == "walk")
        self.assertEqual(walk["env"]["W12_FULL_SCAN_THRESHOLD_KB"], "10")
        self.assertEqual(walk["env"]["W12_ACORN"], "0")
        sels = sorted(v for k, a in self.c.FILTERS for v in self.c.selectivities(k, a).values())
        self.assertAlmostEqual(sels[0], 0.005)
        self.assertLess(sels[-1], 0.11)

    def test_the_fit_recovers_an_exponent(self):
        self.assertAlmostEqual(self.c.fit([(32, 32 ** 0.5), (128, 128 ** 0.5), (512, 512 ** 0.5)]), 0.5)
        self.assertIsNone(self.c.fit([(32, 1.0)]))

    def test_break_even_interpolates_and_says_when_there_is_none(self):
        # laion sel1: walk 1.75x scan at ef 32, 0.99x at 128, 0.53x at 512.
        be = self.c.break_even({32: 1.75, 128: 0.99, 512: 0.53}, 1.0)
        self.assertTrue(120 < be < 128, be)
        self.assertIsNone(self.c.break_even({32: 7.2, 128: 3.4, 512: 1.4}, 1.0))

    def test_w12_upload_is_the_session_upload_not_a_measured_row(self):
        seen = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(self.c, "RESULTS", Path(tmp)), \
                mock.patch.object(self.c.subprocess, "run",
                                  lambda cmd, **k: seen.append(cmd) or mock.Mock(returncode=0)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.c.run(Path("/x/qdrant"), "4-11", "0-3"), 0)
        cmd = seen[0]
        self.assertEqual(cmd[cmd.index("--upload") + 1], "W12-upload")
        self.assertNotIn("W12-upload", cmd[cmd.index("--rows"):])

    def test_qdrant_build_ab_caps_the_settle(self):
        """Passed to each settle, not assigned to `gate` for the process."""
        gate = importlib.import_module("gate")
        ab = importlib.import_module("qdrant_build_ab")
        seen = []
        args = types.SimpleNamespace(rows=["W3"], reps=1, upload="W2", server_cpus="4-11",
                                     settle_timeout=20.0)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ab.fullrun, "settle", lambda _w, t: seen.append(t)), \
                mock.patch.object(ab.fullrun, "qdrant_engine", lambda *_a: None), \
                mock.patch.object(ab.fullrun, "say", lambda *_a: None), \
                mock.patch.object(ab.commit_ab, "measure", lambda *_a: {}), \
                mock.patch.object(ab.ab_common, "session",
                                  lambda _e, _u, _uri, _r, body: body()):
            self.assertEqual(ab.run_sessions(args, Path(tmp), {"a": Path("/x/qdrant")}, []), 0)
        self.assertEqual(seen, [20.0])
        self.assertEqual(gate.SETTLE_TIMEOUT_S, 300)


class RunContextTests(unittest.TestCase):
    """A render binds the run's own dataset and policies."""

    def setUp(self):
        self.w = importlib.reload(workloads)
        self.addCleanup(os.environ.pop, "OVERSAMPLING_POLICY", None)

    def test_a_matched_run_renders_as_matched_whatever_the_shell_says(self):
        os.environ["OVERSAMPLING_POLICY"] = "defaults"
        self.w.use_oversampling_policy("defaults")
        self.w.use_run_context({"dataset": "dbpedia-openai-1m",
                                "oversampling_policy": "matched",
                                "collection": {"segment_policy": "equal-work"}})
        self.assertIs(self.w.OVERSAMPLING_POLICY, self.w.OversamplingPolicy.matched)
        self.assertEqual(self.w.DATASET, "dbpedia-openai-1m")
        w6 = {x.id: x for x in self.w.table()}["W6"]
        self.assertEqual(self.w.quant_of(w6)["quantization_oversampling"], 2.0)

    def test_a_run_before_the_policy_key_measured_the_defaults(self):
        self.w.use_oversampling_policy("pool")
        self.w.use_run_context({"dataset": "sift1m"})
        self.assertIs(self.w.OVERSAMPLING_POLICY, self.w.OversamplingPolicy.defaults)


class DriverRobustnessTests(unittest.TestCase):
    def test_a_perf_that_will_not_stop_is_killed(self):
        ab = importlib.import_module("ab_common")
        rec = subprocess.Popen(["sh", "-c", "trap '' INT; sleep 30"])
        time.sleep(0.2)
        t0 = time.monotonic()
        ab.stop_perf(rec, 1)
        self.assertIsNotNone(rec.returncode)
        self.assertLess(time.monotonic() - t0, 10)

    def test_the_summary_is_written_when_a_session_fails(self):
        ab = importlib.import_module("w9_ab")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [{"arm": "stream7", "qps": 9.8, "n_queries": 1000, "duration_s": 102.0}]
            ab.write_summary(out, rows, "65 GB/s", 990_000 * 1536 * 4, 1000)
            self.assertIn("stream7", (out / "summary.txt").read_text())

    def test_a_second_engine_process_is_named(self):
        ab = importlib.import_module("ab_common")
        out = io.StringIO()
        with mock.patch.object(ab.procstat, "engine_processes",
                               lambda: [(10, "qdrant-3c4f"), (42, "strawmann")]), \
                contextlib.redirect_stdout(out):
            ab.warn_other_engines()
        self.assertIn("2 engine processes alive", out.getvalue())


class PhaseSummaryTests(unittest.TestCase):
    """dbpedia 0930: the rows covered 5.4 of 8.2 hours and nothing said where
    the rest went."""

    def test_each_phase_lasts_until_the_next_one_starts(self):
        import fullrun
        phases = [("pass 1 of 3", 0.0), ("strawmann: §4's rows -> x", 2.0),
                  ("x: recall sweeps", 3600.0), ("§8 conformance", 5400.0)]
        self.assertEqual(fullrun.phase_summary(phases, 6000.0), [
            "=== where the 1:40:00 went ===",
            "   0:59:58  strawmann: §4's rows -> x",
            "   0:30:00  x: recall sweeps",
            "   0:10:00  §8 conformance",
            "   0:00:02  1 phases under 30 s each",
        ])
        self.assertEqual(fullrun.phase_summary([], 1.0), [])

    def test_the_conformance_tool_is_built_before_any_arm(self):
        """laion 1003 built it on first use, inside strawmANN's first pass."""
        import fullrun
        calls = []

        def sh(argv, timeout=600, **kw):
            calls.append((argv[0], kw.get("cwd")))
            return (1 if argv[0] == "cargo" and fail else 0), "boom"

        for fail in (False, True):
            calls.clear()
            with fullrun_patch(sh=sh), fullrun_patch(PHASES=[]), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(fullrun.build_strawmann(), not fail)
            self.assertEqual(calls, [("zig", fullrun.ROOT), ("cargo", fullrun.CONF)])

    def test_every_run_of_rows_has_a_header_of_its_own(self):
        """laion 1003 charged W2 to W13 to `dropping collections ... bench1`."""
        import fullrun
        seen = []

        def run_workloads(cfg, uri, label, storage, only):
            seen.append((fullrun.PHASES[-1][0], list(only)))
            return 0

        quiet = lambda *a, **k: 0
        with fullrun_patch(PHASES=[]), \
                fullrun_patch(run_workloads=run_workloads), \
                fullrun_patch(run_recall=quiet), \
                fullrun_patch(capture_collections=quiet), \
                fullrun_patch(drop_collections=quiet), \
                contextlib.redirect_stdout(io.StringIO()):
            fullrun.measure(fullrun.RunConfig(client_cpus="0-3"), "http://x", "lbl", None)
        _, rest, _ = fullrun.split_after_dead_writers(
            [w.id for w in fullrun.workloads.table()])
        self.assertTrue(rest, "the table no longer splits; this test checks nothing")
        header, rows = next((h, r) for h, r in seen if r[0] == rest[0])
        self.assertIn(rest[0], header)
        # Every header that runs rows names a row it runs, or says it is the
        # whole table.
        for header, rows in seen:
            self.assertTrue(any(r in header for r in rows) or "§4's rows, except" in header,
                            header)

    def test_say_records_the_phase_and_stamps_the_header(self):
        import fullrun
        out = io.StringIO()
        with fullrun_patch(PHASES=[]), contextlib.redirect_stdout(out):
            fullrun.say("W0")
            self.assertEqual([m for m, _ in fullrun.PHASES], ["W0"])
        self.assertRegex(out.getvalue(), r"^\n=== W0 === \[\d\d:\d\d:\d\d\]\n$")


class _Recorder:
    """An engine that records its stop and wipe into `calls`."""

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def stop(self):
        self.calls.append(f"stop {self.name}")

    def wipe_storage(self):
        self.calls.append(f"wipe {self.name}")
        return True


class ArmStorageTests(unittest.TestCase):
    """An arm frees its engine's storage when it ends."""

    def test_each_arm_frees_its_storage_after_its_engine_stops(self):
        import fullrun
        calls = []
        with fullrun_patch(record_graph_quality=lambda _label, _dataset: calls.append("graphs")):
            fullrun.finish_strawmann_arm(_Recorder("sm", calls), "sm-x", "sift1m")
            fullrun.finish_qdrant_arm(_Recorder("qd", calls))
        self.assertEqual(calls, ["stop sm", "graphs", "wipe sm", "stop qd", "wipe qd"])

    def test_the_rows_after_a_paging_sweep_say_whether_they_were_resident(self):
        """dbpedia 1110 warned three times; every later search row took under
        1,000 major faults, and nothing said so."""
        import fullrun
        rows = [{"id": "W0", "major_faults": 0.0}, {"id": "W3", "major_faults": 12.0},
                {"id": "W4", "major_faults": 900.0}, {"id": "W1", "major_faults": 50_000.0}]
        note = fullrun.paging_followup(rows, ["W0", "W3", "W4"])
        self.assertTrue(note.startswith("  note:"), note)
        self.assertIn("at most 900 major faults: they were resident", note)
        warn = fullrun.paging_followup(
            [{"id": "W0", "major_faults": 0}, {"id": "W11", "major_faults": 40_000}],
            ["W0", "W11"])
        self.assertEqual(warn, "  !! W11 took 40,000 major faults after the paging sweep")
        self.assertEqual(fullrun.paging_followup(rows, ["W9"]), "")
        # Only after a sweep that paged, and only once.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "lbl").mkdir()
            (Path(tmp) / "lbl/rows.json").write_text(json.dumps(rows))
            out = io.StringIO()
            with fullrun_patch(RESULTS=Path(tmp)), \
                    contextlib.redirect_stdout(out):
                fullrun.follow_paging("lbl", ["W3"], [])
                paged = ["--filtered-base-n 200000"]
                fullrun.follow_paging("lbl", ["W3"], paged)
                fullrun.follow_paging("lbl", ["W3"], paged)
            self.assertEqual(out.getvalue().count("they were resident"), 1)
            self.assertEqual(paged, [])

    def test_a_recall_sweep_that_paged_says_so(self):
        """dbpedia 0929's k=100 sweep ran at 33.7 q/s with 182,555 major faults."""
        import fullrun
        self.assertEqual(fullrun.paging_warning("x", 10, 10, 5.0), "")
        # A count nobody could read is said, so silence still means zero.
        self.assertIn("major faults unreadable", fullrun.paging_warning("x", None, 10, 5.0))
        self.assertIn("major faults unreadable", fullrun.paging_warning("x", 10, None, 5.0))
        warn = fullrun.paging_warning("--collections bench2 --limit 100", 100, 182_655, 297.4)
        self.assertIn("took 297 s with 182,555 major faults", warn)
        self.assertTrue(warn.startswith("  !! recall sweep (--collections bench2 --limit 100)"))
        # A few thousand faults move no row: a note, not a warning.
        small = fullrun.paging_warning("x", 0, 2_500, 75.0)
        self.assertTrue(small.startswith("  note: recall sweep (x)"), small)
        self.assertNotIn("!!", small)
        # And `run_recall` asks around each sweep.
        faults = iter([0, 0, 5, 90_005])
        out = io.StringIO()
        with fullrun_patch(engine_major_faults=lambda: next(faults)), \
                mock.patch.object(fullrun.subprocess, "run",
                                  lambda *a, **k: mock.Mock(returncode=0)), \
                contextlib.redirect_stdout(out):
            self.assertEqual(fullrun.run_recall("http://x", "lbl", "0-3"), 0)
        self.assertEqual(out.getvalue().count("!! recall sweep"), 1)
        self.assertIn("90,000 major faults", out.getvalue())

    def test_the_differ_frees_both_engines_storage_too(self):
        """sift1m 0929 left its conformance arenas on disk after the differ."""
        import fullrun
        calls = []
        fullrun.finish_conformance(_Recorder("sm", calls), _Recorder("qd", calls))
        self.assertEqual(calls, ["stop sm", "wipe sm", "stop qd", "wipe qd"])

    def test_a_pinned_engine_has_no_arenas_to_free(self):
        import engines
        wiped = []
        with mock.patch.object(engines, "wipe_strawmann_storage", lambda: wiped.append(1)):
            for placement, want in ((engines.workloads.Placement.pinned, []),
                                    (engines.workloads.Placement.cached, [1])):
                wiped.clear()
                engines.StrawmannNative.published("4-11", 1, Path("/x/log"), 7, 10,
                                                  placement).wipe_storage()
                self.assertEqual(wiped, want, placement)


class NativeQdrantLaunchTests(unittest.TestCase):
    """What a native Qdrant was launched as, read from the serving process.

    0927 ran a binary copied outside any checkout: night.log read `commit=?`,
    run.json had no commit, and nothing recorded `RUN_MODE`, the variable whose
    absence cost every native pair to 2026-09-25 Qdrant's production profile.
    """

    def test_the_banner_names_the_build(self):
        import provenance
        log = "2026-09-26T22:02:27Z INFO qdrant: Version: 1.19.2-dev, build: 878843e6\n"
        self.assertEqual(provenance.server_banner_build(log), "878843e6")
        self.assertIsNone(provenance.server_banner_build("no banner here"))
        self.assertIsNone(provenance.server_banner_build(""))

    def test_the_config_files_qdrant_merged_are_named(self):
        """0930 merged a checkout's config/ and 1003 did not, unrecorded."""
        import provenance
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertEqual(provenance.qdrant_config_files(d, "production"),
                             "compiled-in only")
            (d / "config").mkdir()
            for n in ("config.yaml", "production.yaml", "development.yaml"):
                (d / "config" / n).write_text("")
            self.assertEqual(provenance.qdrant_config_files(d, "production"),
                             "config/config.yaml + config/production.yaml")
            self.assertEqual(provenance.qdrant_config_files(
                d, "development (RUN_MODE unset)"),
                "config/config.yaml + config/development.yaml")

    def test_qdrant_starts_in_an_empty_directory_unless_told(self):
        import engines
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(engines.paths, "CACHE", Path(tmp)), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QDRANT_CWD", None)
            d = engines.qdrant_cwd()
            self.assertEqual(d, Path(tmp) / "qdrant-cwd")
            self.assertEqual(list(d.iterdir()), [])
            os.environ["QDRANT_CWD"] = "/somewhere/qdrant"
            self.assertEqual(engines.qdrant_cwd(), Path("/somewhere/qdrant"))

    def test_run_mode_cwd_and_stdout_are_read_from_the_process(self):
        import subprocess
        import tempfile

        import provenance
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            with log.open("wb") as fh:
                fh.write(b"Version: 1.19.2-dev, build: 878843e6\n")
                fh.flush()
                env = {k: v for k, v in os.environ.items() if k != "RUN_MODE"}
                procs = [subprocess.Popen(["sleep", "30"], cwd=tmp, stdout=fh,
                                          env={**env, **extra})
                         for extra in ({"RUN_MODE": "production"}, {})]
            try:
                prod, unset = (provenance._native_launch(p.pid) for p in procs)
                self.assertEqual(prod["run_mode"], "production")
                self.assertEqual(prod["cwd"], str(Path(tmp).resolve()))
                # Qdrant's own default for an unset variable, said as such.
                self.assertEqual(unset["run_mode"], "development (RUN_MODE unset)")
                self.assertEqual(provenance.server_banner_build(
                    provenance._proc_stdout_head(procs[0].pid)), "878843e6")
            finally:
                for p in procs:
                    p.kill()
                    p.wait()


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


class FullrunSessionPublishTests(FullrunCase):
    """`render` may publish only a pair this invocation measured, both arms.

    `--skip qdrant` still spliced README.md, pairing today's strawmANN arm with
    whatever an earlier run left under the Qdrant label on the same stamp;
    `compare.stale_reasons` does not compare `session`, so nothing noticed.
    """

    def setUp(self):
        super().setUp()
        self.labels = ["sm-x-1112", "qd-x-1112"]

    def _run_json(self, label, session):
        d = self.f.RESULTS / label
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({"session": session}))

    def _published(self, refusals):
        calls = []

        def fake_sh(argv, *_a, **_k):
            calls.append(argv)
            return 0, ""

        with fullrun_patch(sh=fake_sh), \
                fullrun_patch(publish_refusals=lambda _l: []), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.f.render(self.labels, "sift1m", refusals=refusals)
        return any("--write-readme" in a for a in calls)

    def test_a_skipped_engine_refuses_publication_by_design(self):
        self._run_json(self.labels[0], "s1")
        self._run_json(self.labels[1], "old")
        why = self.f.session_refusals(self.labels, ["qdrant"], session="s1")
        self.assertTrue(why and not any(self.f.is_defect(r) for r in why), why)
        self.assertFalse(self._published(why))

    def test_a_label_from_another_session_is_a_defect(self):
        self._run_json(self.labels[0], "s1")
        self._run_json(self.labels[1], "old")
        why = self.f.session_refusals(self.labels, [], session="s1")
        self.assertEqual(len(why), 1)
        self.assertIn(self.labels[1], why[0])
        self.assertTrue(self.f.is_defect(why[0]))
        self.assertFalse(self._published(why))

    def test_one_session_for_both_arms_still_publishes(self):
        self._run_json(self.labels[0], "s1")
        self._run_json(self.labels[1], "s1")
        why = self.f.session_refusals(self.labels, ["build"], session="s1")
        self.assertEqual(why, [])
        # A conformance.json that licenses, so only the session decides.
        (self.f.RESULTS / self.labels[0] / "conformance.json").write_text(
            json.dumps({"licenses_comparative": True}))
        self.assertTrue(self._published(why))

    def test_the_differ_alone_on_one_earlier_pair_may_still_publish(self):
        """`compare.conformance_recovery` skips both engines to license rows on
        disk: one earlier session is a pair, two are not."""
        both = ["build", "strawmann", "qdrant"]
        self._run_json(self.labels[0], "old")
        self._run_json(self.labels[1], "old")
        self.assertEqual(self.f.session_refusals(self.labels, both, session="s1"), [])
        self._run_json(self.labels[1], "older")
        why = self.f.session_refusals(self.labels, both, session="s1")
        self.assertEqual(len(why), 1)
        self.assertTrue(self.f.is_defect(why[0]))


def _drive_fullrun_to_first_arm(f, *extra, at_arm=None, events=None):
    """`fullrun.main` with everything before the first arm stubbed, stopping
    there: the engine's `start` calls `at_arm` and returns None, so `main` exits 1
    without touching an engine, a corpus or the gate."""
    def first_arm(*_a, **_k):
        if at_arm:
            at_arm()
        return

    events = [] if events is None else events

    def admitted(*_a):
        events.append("gate")
        return f.Gate(proceed=True, failed=False)

    err = io.StringIO()
    with workloads_patch(check_bfb_pin=mock.Mock(return_value=None)), \
            mock.patch.object(f.engines, "stop_scope", events.append), \
            workloads_patch(use_dataset=lambda name: name), \
            workloads_patch(required_capacity=lambda: 1000), \
            workloads_patch(foreign_dataset=lambda *_a: None), \
            mock.patch.object(f.paths, "dataset", lambda _n: []), \
            mock.patch.object(f.paths, "tests_files", lambda _n: []), \
            mock.patch.object(f.paths, "dim", lambda _n: 128), \
            mock.patch.object(f.paths, "metric", lambda _n: "l2"), \
            fullrun_patch(preflight_placement=lambda *_a: None), \
            fullrun_patch(estimated_minutes=lambda *_a: None), \
            fullrun_patch(wait_until_admitted=admitted), \
            mock.patch.object(f.engines.StrawmannNative, "start", first_arm), \
            contextlib.redirect_stderr(err), \
            contextlib.redirect_stdout(io.StringIO()):
        rc = f.main(["fullrun.py", "--server-cpus", "4-11", "--client-cpus", "0-3",
                     "--rps-reference", "none", "--skip", "build", *extra])
    return rc, err.getvalue()


class FullrunNPinResetTests(FullrunCase):
    """`n_factors.json` outlived the run that wrote it, so a relaunch on a
    reused label read a previous run's pins in pass 1 and skipped the
    `--min-duration` escalation that would have set its own."""

    def test_pass_one_starts_without_an_earlier_run_s_pins(self):
        pins = []
        for label in ("sm-x-1112", "qd-x-1112"):
            p = self.f.RESULTS / label / "n_factors.json"
            p.parent.mkdir(parents=True)
            p.write_text('{"W3": 4}')
            pins.append(p)
        seen = {}
        _drive_fullrun_to_first_arm(
            self.f, "--strawmann-label", "sm-x-1112", "--qdrant-label", "qd-x-1112",
            "--reps", "3",
            at_arm=lambda: seen.update({p: p.exists() for p in pins}))
        self.assertEqual(seen, dict.fromkeys(pins, False))


class FullrunSigtermTests(FullrunCase):
    """`systemctl --user stop` of a night unit sent SIGTERM, Python died where
    it stood, the `finally` blocks that stop the engines never ran, and both
    engines outlived the run in their own scopes. The next night's port check
    then waited out `--wait-for-gate` on them."""

    def test_sigterm_is_an_exit_that_runs_finally_blocks(self):
        installed = {}
        with mock.patch.object(self.f.signal, "signal",
                               installed.__setitem__):
            self.f.install_sigterm_handler()
            handler = installed[signal.SIGTERM]
            cleaned = []
            with self.assertRaises(SystemExit) as cm:
                try:
                    handler(signal.SIGTERM, None)
                finally:
                    cleaned.append("engines stopped")
        self.assertEqual(cm.exception.code, 143)
        self.assertEqual(cleaned, ["engines stopped"])
        # A second SIGTERM must not cut that cleanup short.
        self.assertIs(installed[signal.SIGTERM], signal.SIG_IGN)

    def test_leftover_scopes_are_stopped_by_name_before_the_ports_are_asked(self):
        events = []
        _drive_fullrun_to_first_arm(self.f, events=events)
        self.assertIn("gate", events)
        before = events[:events.index("gate")]
        self.assertIn(self.f.QDRANT_SCOPE, before)
        self.assertIn(self.f.STRAWMANN_SCOPE, before)


class CommitAbRefResolutionTests(unittest.TestCase):
    """`build` reused a worktree keyed by the ref string, so `scan=HEAD` (the
    docstring's own example) or a branch built whatever the ref named the
    first time it was used."""

    def setUp(self):
        self.ab = importlib.import_module("commit_ab")

    def test_a_moved_ref_builds_the_commit_it_names_now(self):
        calls = []

        def fake_sh(argv, *_a, **_k):
            calls.append(argv)
            if argv[:2] == ["git", "rev-parse"]:
                return 0, "abc1234\n"
            return 0, ""

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(self.ab, "WORKTREES", Path(tmp)), \
                fullrun_patch(sh=fake_sh), \
                contextlib.redirect_stdout(io.StringIO()):
            # The worktree an earlier session made for HEAD, at an older commit.
            (Path(tmp) / "HEAD").mkdir()
            got = self.ab.build("HEAD")
            self.assertEqual(got, Path(tmp) / "abc1234/zig-out/bin/strawmann")
        self.assertIn(["git", "worktree", "add", "--detach",
                       str(Path(tmp) / "abc1234"), "abc1234"], calls)

    def test_an_unknown_ref_builds_nothing(self):
        with fullrun_patch(sh=lambda *_a, **_k: (128, "bad ref")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(self.ab.build("no-such-ref"))

    def test_the_summary_records_each_arm_s_build(self):
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stdout(io.StringIO()):
            self.ab.write_summary(Path(tmp), [], ["scan"],
                                  {"scan": "/ab/abc1234/zig-out/bin/strawmann"})
            doc = json.loads((Path(tmp) / "summary.json").read_text())
        self.assertEqual(doc["builds"], {"scan": "/ab/abc1234/zig-out/bin/strawmann"})


class LabelYearTests(FullrunCase):
    """Labels carry MMDD and no year. `previous_pair` compared MMDD, so a
    January night found no December pair, and a run a year later on the same
    date wrote into the label last year's documents cite."""

    def _label(self, name, started=None):
        d = self.f.RESULTS / name
        d.mkdir(parents=True, exist_ok=True)
        if started:
            (d / "run.json").write_text(json.dumps({"started": started}))

    def test_a_january_night_finds_december_s_pair(self):
        import datetime as dt
        now = dt.datetime(2027, 1, 5, 18, tzinfo=dt.UTC)
        self._label("sm-sift-perf-1220")
        self._label("qd-sift-perf-1220")
        self.assertEqual(self.f.previous_pair(["sm-sift-perf-0105", "qd-sift-perf-0105"],
                                              now=now),
                         ["sm-sift-perf-1220", "qd-sift-perf-1220"])

    def test_pairs_are_ordered_by_when_they_started(self):
        import datetime as dt
        now = dt.datetime(2027, 1, 5, 18, tzinfo=dt.UTC)
        self._label("sm-sift-perf-1220", "2026-12-20T17:30:00Z")
        # Same MMDD as tonight's would be later, but it ran a year ago.
        self._label("sm-sift-perf-rel-0104", "2026-01-04T17:30:00Z")
        for pair in ("1220", "rel-0104"):
            self._label(f"qd-sift-perf-{pair}")
        self.assertEqual(self.f.previous_pair(["sm-sift-perf-0105", "qd-sift-perf-0105"],
                                              now=now)[0], "sm-sift-perf-1220")

    def test_a_pair_measured_after_midnight_utc_of_tonight_s_date_is_found(self):
        """laion 1112's night started at 21:00Z with no `run.json` yet, read
        as midnight UTC of 11-12, and passed over 1111, measured at 02:48Z
        that day, for 1109."""
        import datetime as dt
        now = dt.datetime(2026, 11, 12, 21, 0, tzinfo=dt.UTC)
        self._label("sm-laion-perf-1109", "2026-11-09T21:00:00Z")
        self._label("sm-laion-perf-1111", "2026-11-12T02:48:49Z")
        for pair in ("1109", "1111"):
            self._label(f"qd-laion-perf-{pair}")
        self.assertEqual(self.f.previous_pair(["sm-laion-perf-1112", "qd-laion-perf-1112"],
                                              now=now),
                         ["sm-laion-perf-1111", "qd-laion-perf-1111"])

    def test_a_label_from_another_day_is_refused_and_a_relaunch_is_not(self):
        import datetime as dt
        now = dt.datetime(2027, 9, 24, 20, tzinfo=dt.UTC)
        self._label("sm-sift-perf-0924", "2026-09-24T17:30:00Z")
        self.assertIn("more than a day ago", self.f.reused_label("sm-sift-perf-0924", now))
        self._label("qd-sift-perf-0924", "2027-09-24T17:30:00Z")
        self.assertIsNone(self.f.reused_label("qd-sift-perf-0924", now))
        # A pass directory left by last year's run counts as the label.
        self._label("qd-sift-perf-0924-rep1", "2026-09-24T17:30:00Z")
        self.assertIsNotNone(self.f.reused_label("qd-sift-perf-0924", now))
        self.assertIsNone(self.f.reused_label("sm-never-run-0924", now))

    def test_main_refuses_before_any_arm(self):
        self._label("sm-sift-perf-0924", "2020-09-24T17:30:00Z")
        armed = []
        rc, err = _drive_fullrun_to_first_arm(
            self.f, "--strawmann-label", "sm-sift-perf-0924",
            "--qdrant-label", "qd-sift-perf-0924", at_arm=lambda: armed.append(1))
        self.assertEqual((rc, armed), (1, []))
        self.assertIn("refusing to write into", err)


class IsaSweepOwnServersTests(unittest.TestCase):
    """`kill_stale_servers` SIGTERMed every process named `strawmann*`,
    another driver's engine too; and the `--data-dir` it passed was never
    made, so a fresh cache root failed the arm."""

    def setUp(self):
        self.isa = importlib.reload(importlib.import_module("isa_sweep"))
        self.tmp = tempfile.TemporaryDirectory()
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.tmp.cleanup()

    def _named(self, name):
        """A live process whose comm starts with `name`."""
        import shutil
        exe = Path(self.tmp.name) / name
        shutil.copy(shutil.which("sleep"), exe)
        p = subprocess.Popen([str(exe), "30"])
        self.procs.append(p)
        for _ in range(100):
            if Path(f"/proc/{p.pid}/comm").read_text().strip().startswith("strawmann"):
                break
            time.sleep(0.01)
        return p.pid

    def test_only_the_sweep_s_own_servers_are_killed(self):
        foreign = self._named("strawmann-other")
        ours = self._named("strawmann-ours")
        self.isa.STARTED.add(ours)
        sent = []
        with mock.patch.object(self.isa.os, "kill", lambda pid, sig: sent.append(pid)), \
                mock.patch.object(self.isa.time, "sleep", lambda _s: None):
            self.isa.kill_stale_servers()
        self.assertEqual(sent, [ours])
        self.assertNotIn(foreign, sent)
        self.assertEqual(self.isa.STARTED, set())

    def test_the_data_dir_exists_before_the_server_starts(self):
        data = Path(self.tmp.name) / "fresh/cache/storage"
        arm = self.isa.arms(["avx2"])[0]
        seen = {}

        class Exited:
            pid = 999_999_999
            returncode = 1
            def poll(self):
                return 1
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 1

        def popen(argv, **_k):
            seen["data_dir"] = Path(argv[argv.index("--data-dir") + 1]).is_dir()
            return Exited()

        with mock.patch.object(self.isa, "RESULTS", Path(self.tmp.name) / "isa"), \
                mock.patch.object(self.isa, "server_argv",
                                  lambda *_a: ["strawmann", "--data-dir", str(data)]), \
                mock.patch.object(self.isa, "kill_stale_servers", list), \
                mock.patch.object(self.isa, "port_is_free", lambda _p: True), \
                mock.patch.object(self.isa.engines.subprocess, "Popen", popen), \
                mock.patch.object(self.isa.time, "sleep", lambda _s: None), \
                self.assertRaises(SystemExit):
            self.isa.run_arm(arm, ["W3"], 1, 6334, "4-11")
        self.assertEqual(seen, {"data_dir": True})


    def test_a_hung_server_is_killed_and_reaped_and_its_log_closed(self):
        arm = self.isa.arms(["avx2"])[0]
        seen = {}

        class Hung:
            pid = 999_999_999
            returncode = 1

            def __init__(self, argv, stdout=None, **_k):
                seen["log"] = stdout
                self.waits = 0

            def poll(self):
                return 1

            def terminate(self):
                pass

            def kill(self):
                seen["killed"] = True

            def wait(self, timeout=None):
                self.waits += 1
                seen["waits"] = self.waits
                if self.waits == 1:
                    raise subprocess.TimeoutExpired("srv", timeout)
                return 1

        with mock.patch.object(self.isa, "RESULTS", Path(self.tmp.name) / "isa"), \
                mock.patch.object(self.isa, "server_argv", lambda *_a: ["strawmann"]), \
                mock.patch.object(self.isa, "kill_stale_servers", list), \
                mock.patch.object(self.isa, "port_is_free", lambda _p: True), \
                mock.patch.object(self.isa.engines.subprocess, "Popen", Hung), \
                mock.patch.object(self.isa.time, "sleep", lambda _s: None), \
                self.assertRaises(SystemExit):
            self.isa.run_arm(arm, ["W3"], 1, 6334, "4-11")
        self.assertTrue(seen["log"].closed)
        self.assertTrue(seen["killed"])
        self.assertEqual(seen["waits"], 2)


class DumpAsmEncodingTests(unittest.TestCase):
    """`bench/isa/dump_asm.py` refuses an EVEX `vpdpbusd` on the avx2-vnni arm."""

    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "isa" / "dump_asm.py"
        spec = importlib.util.spec_from_file_location("dump_asm", path)
        self.mod = importlib.util.module_from_spec(spec)
        # `@dataclass` looks its module up in `sys.modules`.
        with mock.patch.dict(sys.modules, {"dump_asm": self.mod}):
            spec.loader.exec_module(self.mod)

    def test_a_bare_vpdpbusd_on_the_vex_arm_is_refused(self):
        k = self.mod.Kernel("avx2-vnni", "sm_dot_u8i8", ["vpdpbusd ymm2,ymm4,ymm8"])
        self.assertEqual(len(self.mod.encoding_violations([k])), 1)

    def test_a_tail_called_kernel_is_counted_with_its_wrapper(self):
        """`sm_dot_f32` is a bare `jmp` to the `noinline` `Dot.call`; the
        counts must see the kernel's zmm and fma, not the wrapper's none."""
        text = "\n".join([
            "0000000000001000 <sm_dot_f32>:",
            "    1000:\tpush   rbp",
            "    1001:\tjmp    2000 <dist.dot_f32.Dot(16,8).call>",
            "0000000000002000 <dist.dot_f32.Dot(16,8).call>:",
            "    2000:\tvfmadd231ps zmm0,zmm1,zmm2",
            "    2006:\tjne    2000 <dist.dot_f32.Dot(16,8).call>",
            "    2008:\tret",
        ])
        (k,) = self.mod.split_symbols(text, "avx512")
        self.assertEqual(k.name, "sm_dot_f32")
        self.assertEqual(k.count("zmm"), 1)
        self.assertEqual(k.count("vfmadd"), 1)
        self.assertEqual(k.insns(), 5)

    def test_check_skips_against_a_different_objdump(self):
        """binutils changes its listing format between releases: a byte diff
        against another objdump reports formatting, not vectorisation."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertIsNone(self.mod.version_mismatch(out, "objdump 2.42"))
            (out / self.mod.VERSION_FILE).write_text("objdump 2.47\n")
            self.assertIsNone(self.mod.version_mismatch(out, "objdump 2.47"))
            why = self.mod.version_mismatch(out, "objdump 2.42")
            self.assertIn("2.47", why)
            self.assertIn("2.42", why)

    def test_the_vex_form_and_other_arms_pass(self):
        ok = self.mod.Kernel("avx2-vnni", "sm_dot_u8i8", ["{vex} vpdpbusd ymm2,ymm4,ymm8"])
        evex = self.mod.Kernel("avx512-vnni", "sm_dot_u8i8", ["vpdpbusd zmm2,zmm4,zmm8"])
        self.assertEqual(self.mod.encoding_violations([ok, evex]), [])


class RunIntoTimeoutTests(unittest.TestCase):
    """`results_io.run_into` kills the whole process group on a timeout, so a
    bfb grandchild cannot keep loading the next arm's engine."""

    def test_a_timeout_kills_the_grandchild_too(self):
        import results_io
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pidfile = out / "grandchild.pid"
            # The child starts a sleeping grandchild, records its pid, waits.
            prog = ("import subprocess, sys, time\n"
                    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                    f"open({str(pidfile)!r}, 'w').write(str(g.pid))\n"
                    "time.sleep(60)\n")
            with self.assertRaises(subprocess.TimeoutExpired):
                results_io.run_into([sys.executable, "-c", prog], out, out, "t", 2, "no rows")
            pid = int(pidfile.read_text())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                # A killed grandchild is reparented and reaped by init; until
                # then it is a zombie, which counts as gone.
                # Read once: init can reap it between an `exists` and the
                # read, which failed CI on 177e176 with FileNotFoundError, or
                # mid-read, which raises ProcessLookupError.
                try:
                    state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
                except (FileNotFoundError, ProcessLookupError):
                    break
                if state == "Z":
                    break
                time.sleep(0.05)
            else:
                self.fail(f"grandchild {pid} outlived the timeout")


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

    def test_a_not_run_row_carries_this_run_s_session_and_stamp(self):
        """1214: W20 and W20-sat had no session and no harness hash, so
        `compare` read them as rows of an earlier run and the label went STALE."""
        w = self.w
        stamp = w.harness_stamp()
        old, w.CTX.SESSION = w.CTX.SESSION, "night-1214"
        try:
            row = w.not_run_row("W20", "W20-upload was declined: x", stamp)
        finally:
            w.CTX.SESSION = old
        self.assertEqual(row.status, w.Status.not_applicable)
        self.assertEqual(row.session, "night-1214")
        self.assertEqual(row.harness_hash, w.stamp_hash(stamp))
        self.assertEqual(row.detail, "W20-upload was declined: x")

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


class QdrantRestPortTests(unittest.TestCase):
    """A Qdrant off the default REST port is the one its REST calls reach.

    `qdrant_ab.py` runs Qdrant on 6336, and a two-phase upload's PATCH went
    to 6333: connection refused, or another Qdrant's collection changed."""

    def test_rest_calls_follow_the_exported_port(self):
        seen = []

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def urlopen(req, timeout=None):
            seen.append(req.full_url)
            return Resp(b"{}")

        with mock.patch.dict(os.environ, {"QDRANT_REST_PORT": "6336"}), \
                mock.patch("urllib.request.urlopen", urlopen):
            workloads._qdrant_rest("http://h:6335", "/collections/c")
        self.assertEqual(seen, ["http://h:6336/collections/c"])
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch("urllib.request.urlopen", urlopen):
            os.environ.pop("QDRANT_REST_PORT", None)
            workloads._qdrant_rest("http://h:6334", "/x")
        self.assertEqual(seen[-1], "http://h:6333/x")

    def test_qdrant_ab_exports_its_rest_port_to_the_rows(self):
        ab = importlib.import_module("qdrant_ab")
        got = {}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(ab.results_io, "run_into",
                                  lambda *a: got.update(env=a[-1])):
            ab.run_rows("a", ["W3"], Path(d), {"K": "V"})
        self.assertEqual(got["env"], {"QDRANT_REST_PORT": str(ab.REST_PORT), "K": "V"})

    def test_provenance_asks_the_exported_port(self):
        import provenance
        asked = []

        def root(port, timeout=5):
            asked.append(str(port))
            return {"version": "1.2.3"}

        with mock.patch.dict(os.environ, {"QDRANT_REST_PORT": "6336"}), \
                mock.patch.object(provenance, "qdrant_rest_root", root):
            got = provenance._qdrant_version("c", "img:dev", "", "host")
        self.assertEqual(asked, ["6336"])
        self.assertEqual(got["version"], "1.2.3")


class EngineOwnerTests(FullrunCase):
    """Leftover engines are stopped by name, but not another live driver's:
    a second driver (`commit_ab`, `w9_ab`, an overlapping timer) stopped a
    running night's engines by their shared scope and container names."""

    def setUp(self):
        super().setUp()
        self.rt = tempfile.TemporaryDirectory()
        self.addCleanup(self.rt.cleanup)
        env = mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": self.rt.name})
        env.start()
        self.addCleanup(env.stop)
        self.calls = []
        self.e = self.f.engines
        sh = mock.patch.object(self.e, "sh", lambda argv, *a, **k: self.calls.append(argv) or (0, ""))
        sh.start()
        self.addCleanup(sh.stop)
        which = mock.patch.object(self.e.shutil, "which", lambda _n: "/usr/bin/x")
        which.start()
        self.addCleanup(which.stop)

    def own(self, name, pid, start):
        f = Path(self.rt.name) / "strawmann-owners" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{pid} {start}\n")

    def test_own_claim_is_not_another_driver(self):
        e = self.e
        e.claim(e.QDRANT_SCOPE)
        self.assertIsNone(e.live_owner(e.QDRANT_SCOPE))
        self.assertTrue(e.stop_scope(e.QDRANT_SCOPE))
        self.assertEqual(len(self.calls), 1)

    def test_a_live_drivers_scope_is_left_running(self):
        e, parent = self.e, os.getppid()
        self.own(e.STRAWMANN_SCOPE, parent, e._proc_start(parent))
        self.assertEqual(e.live_owner(e.STRAWMANN_SCOPE), parent)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            e.stop_leftover_scopes()
        self.assertEqual([a[-1] for a in self.calls], [f"{e.QDRANT_SCOPE}.scope"])
        self.assertIn(str(parent), err.getvalue())

    def test_a_dead_or_reused_owner_is_a_leftover(self):
        self.own(self.e.QDRANT_SCOPE, os.getppid(), "0")   # pid reused since
        self.own(self.e.STRAWMANN_SCOPE, 2 ** 22 + 1, "5")  # no such pid
        self.e.stop_leftover_scopes()
        self.assertEqual(len(self.calls), 2)

    def test_qdrant_start_refuses_beside_a_live_drivers_container(self):
        parent = os.getppid()
        self.own(self.f.QDRANT_CONTAINER, parent, self.e._proc_start(parent))
        engine = self.f.qdrant_engine("0-3", None, "equal-work")
        with mock.patch.object(engine, "wipe_storage",
                               lambda: self.fail("wiped a live run's storage")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(engine.start())
        self.assertFalse([a for a in self.calls if a[:2] == ["docker", "rm"]])

    def test_a_scope_another_driver_owns_is_not_claimed(self):
        """An A/B started during a night took the night's owner record, and its
        cleanup could then kill the night's engine."""
        e, parent = self.e, os.getppid()
        self.own(e.STRAWMANN_SCOPE, parent, e._proc_start(parent))
        with contextlib.redirect_stderr(io.StringIO()):
            e.maybe_scope(["x"], e.STRAWMANN_SCOPE)
        self.assertEqual(e.live_owner(e.STRAWMANN_SCOPE), parent)

    def test_strawmann_start_refuses_beside_a_live_drivers_scope(self):
        e, parent = self.e, os.getppid()
        self.own(e.STRAWMANN_SCOPE, parent, e._proc_start(parent))
        engine = self.f.strawmann_engine(self.f.RunConfig(server_cpus="0-3"), 6334,
                                         Path(self.tmp.name) / "log", 2, 1000)
        with mock.patch.object(engine, "wipe_storage",
                               lambda: self.fail("wiped a live run's arenas")), \
                mock.patch.object(e.subprocess, "Popen", lambda *a, **k: self.fail("started")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(engine.start())


class EngineBusyPortTests(FullrunCase):
    """Only `QdrantBinary.start` refused busy ports: the container (host
    network) and strawmANN started against whatever already held them."""

    def test_every_engine_refuses_a_port_something_holds(self):
        f, e = self.f, self.f.engines
        binary = Path(self.tmp.name) / "qdrant"
        binary.write_text("")
        log = Path(self.tmp.name) / "log"
        for engine in (f.strawmann_engine(f.RunConfig(server_cpus="0-3"), 6334, log, 2, 1000),
                       e.QdrantBinary(binary, "0-3", 6334, 6333, Path(self.tmp.name), log),
                       e.QdrantDocker("img", "c", Path(self.tmp.name))):
            with mock.patch.object(e, "stop_scope", lambda _u: True), \
                    mock.patch.object(e, "live_owner", lambda _n: None), \
                    mock.patch.object(e, "sh", lambda *a, **k: self.fail("ran a command")), \
                    mock.patch.object(engine, "wipe_storage", lambda: self.fail("wiped")), \
                    mock.patch.object(e, "ports_in_use", lambda ports: [f"{ports[0]} pid=1"]), \
                    mock.patch.object(e.subprocess, "Popen", lambda *a, **k: self.fail("ran")), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                if isinstance(engine, e.QdrantDocker):
                    engine.remove = lambda: None
                self.assertIsNone(engine.start(), engine.name)
            self.assertIn("refusing rather than measuring", err.getvalue())


class IsaSweepStaleRepsTests(unittest.TestCase):
    """`--reps 1` after `--reps 3` medianed over the old sweep's reps 2 and 3."""

    def test_a_run_clears_its_arms_old_reps_only(self):
        isa = importlib.import_module("isa_sweep")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(isa, "RESULTS", Path(d)):
            for name in ("avx2-rep1", "avx2-rep3", "avx2-256-rep2", "baseline-rep1"):
                (Path(d) / name).mkdir()
                (Path(d) / name / "rows.json").write_text(json.dumps(
                    [{"id": "W3", "qps": 1.0}]))
            isa.clear_reps(["avx2", "baseline"])
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["avx2-256-rep2"])
            self.assertEqual(isa.collect(["W3"]), {"avx2-256": {"W3": [1.0]}})


class StrawmannReadinessTests(unittest.TestCase):
    """Readiness was `"bind" in log`, a word only the usage text prints."""

    def test_only_the_listening_banner_is_ready(self):
        import engines
        self.assertTrue(engines.strawmann_listening(
            "strawmann listening on 127.0.0.1:6334\n  build mode : ReleaseFast\n"))
        usage = ("error: bad --workers\nusage: strawmann [options]\n"
                 "  --host <ip>          bind address           (default 127.0.0.1)\n")
        self.assertFalse(engines.strawmann_listening(usage))
        self.assertFalse(engines.strawmann_listening(""))


class QdrantBinaryLogFdTests(FullrunCase):
    """The native Qdrant's start opened the server log and never closed it."""

    def test_the_log_handle_is_closed_after_the_start(self):
        f, e = self.f, self.f.engines
        handles = []
        binary = Path(self.tmp.name) / "qdrant"
        binary.write_text("")
        engine = f.qdrant_engine("0-3", binary, "equal-work")
        with mock.patch.object(e, "stop_scope", lambda _u: True), \
                mock.patch.object(e, "ports_in_use", lambda _p: []), \
                mock.patch.object(engine, "wipe_storage", lambda: True), \
                mock.patch.object(e, "qdrant_cwd", lambda: Path(self.tmp.name)), \
                mock.patch.object(e, "maybe_scope", lambda argv, _u: argv), \
                mock.patch.object(e, "await_qdrant", lambda *a: "1.0"), \
                mock.patch.object(e.subprocess, "Popen",
                                  lambda argv, stdout=None, **k: handles.append(stdout)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(engine.start(), "1.0")
        self.assertEqual(len(handles), 1)
        self.assertTrue(handles[0].closed)


class PerfSetValidationTests(FullrunCase):
    """An unknown `--perf SET` was refused only by the arm's `workloads.py
    run`, after the gate, the build and the engine start."""

    def test_an_unknown_set_is_refused_at_parse_time(self):
        isa = importlib.import_module("isa_sweep")
        for main in (self.f.main, isa.main):
            with contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as cm:
                main(["x", *(["run"] if main is isa.main else []), "--perf", "nosuch"])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("invalid choice", err.getvalue())


class GateTimeoutTests(unittest.TestCase):
    """`run_gate_with_retry` ran `bench/setup.py check` with no timeout."""

    def test_a_hung_gate_is_a_failure_not_a_wait(self):
        seen = []

        def run(argv, timeout=None, **_k):
            seen.append(timeout)
            raise subprocess.TimeoutExpired(argv, timeout)

        with mock.patch.object(workloads.subprocess, "run", run):
            gate = workloads.run_gate_with_retry()
        self.assertEqual(seen, [workloads.GATE_TIMEOUT_S])
        self.assertNotEqual(gate.returncode, 0)
        self.assertIn("timed out", gate.stdout)
        self.assertFalse(workloads.transient_gate_failure(gate.stdout))


class CommitAbRecallRcTests(unittest.TestCase):
    """`commit_ab` ran the W16 recall sweep with `check=False` and dropped
    its exit code, so an A/B whose sweep failed exited 0."""

    def test_a_failed_recall_sweep_fails_the_ab(self):
        ab = importlib.import_module("commit_ab")
        args = types.SimpleNamespace(
            arms=[ab.Arm("a", "/x/strawmann"), ab.Arm("b", "/y/strawmann")],
            server_cpus="4-11", reps=1, rows=["W4"], recall_tests=True, tag="t",
            upload="W2")
        ran = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ab.ab_common, "session",
                                  lambda engine, up, uri, d, body: body() or 0), \
                mock.patch.object(ab, "measure", lambda *a: {}), \
                mock.patch.object(ab, "drain_lines", lambda log: []), \
                mock.patch.object(ab.fullrun, "settle", lambda *a: None), \
                mock.patch.object(ab.fullrun, "say", lambda *a: None), \
                mock.patch.object(ab.subprocess, "run",
                                  lambda argv, **k: ran.append(argv)
                                  or mock.Mock(returncode=len(ran) % 2)), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = ab.run_sessions(args, Path(tmp), {"a": Path("/x"), "b": Path("/y")}, [])
        self.assertEqual(len(ran), 2)       # both arms swept, after the failure too
        self.assertEqual(rc, 1)
        self.assertIn("recall sweep exited 1", err.getvalue())


class DriverDefaultsTests(unittest.TestCase):
    """Defaults the drivers each wrote out: the CPU split in six places, the
    engine's capacity as a constant, arm order rotated in one driver only."""

    def test_the_cpu_split_has_one_definition(self):
        import planner_ab
        import planner_calibration

        import paths
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SERVER_CPUS", None)
            os.environ.pop("CLIENT_CPUS", None)
            self.assertEqual((paths.server_cpus(), paths.client_cpus()), ("4-11", "0-3"))
            os.environ["SERVER_CPUS"] = "2-9"
            self.assertEqual(paths.server_cpus(), "2-9")
        for mod in (planner_ab, planner_calibration):
            src = Path(mod.__file__).read_text()
            self.assertNotIn('"4-11"', src, mod.__name__)
        self.assertNotIn('"4-11"', (Path(__file__).with_name("nightrun.py")).read_text())

    def test_every_ab_rotates_its_arms(self):
        import ab_common
        self.assertEqual(ab_common.plan(["a", "b"], 2), [(1, "a"), (1, "b"), (2, "b"), (2, "a")])
        for name in ("isa_sweep", "qdrant_ab", "commit_ab"):
            self.assertIn("ab_common.plan", (Path(__file__).with_name(f"{name}.py")).read_text(), name)

    def test_an_isa_arm_has_the_tables_capacity(self):
        isa = importlib.import_module("isa_sweep")
        argv = isa.server_argv(isa.arms(["avx2"])[0], 6334)
        self.assertEqual(int(argv[argv.index("--capacity") + 1]), workloads.required_capacity())


class ConfiguredPathsTests(unittest.TestCase):
    """`commit_ab.WORKTREES` and nightrun's Qdrant binary ignored the
    configured roots for paths under one user's home."""

    def test_the_ab_worktrees_live_under_the_cache_root(self):
        import commit_ab

        import paths
        with mock.patch.object(paths, "CACHE", Path("/elsewhere/cache")):
            self.assertEqual(importlib.reload(commit_ab).WORKTREES,
                             Path("/elsewhere/cache/ab"))
        importlib.reload(commit_ab)

    def test_the_default_qdrant_binary_is_a_sibling_checkout(self):
        import nightrun
        self.assertEqual(nightrun.default_qdrant_binary(Path("/w/strawmann")),
                         Path("/w/qdrant/target/release/qdrant"))


class HarnessCliTests(unittest.TestCase):
    """perfstat and provenance parsed argv by hand: `--events nosuch` was a
    KeyError traceback and neither had `--help`."""

    def test_perfstat_refuses_an_unknown_set_with_usage(self):
        import perfstat
        with contextlib.redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(SystemExit) as cm:
            perfstat.main(["--events", "nosuch"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("invalid choice", err.getvalue())
        with mock.patch.object(perfstat, "resolve", lambda evs: [(e, "x") for e in evs]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(perfstat.main(["--events"]), 0)
        self.assertIn("perf_cycles", out.getvalue())

    def test_provenance_has_a_help(self):
        import provenance
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(SystemExit) as cm:
            provenance.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("dataset", out.getvalue())


class SetupCliTests(unittest.TestCase):
    """`bench/setup.py` as a tool: what it prints into logs and what it exits."""

    def setUp(self):
        self.setup = importlib.import_module("setup")

    def test_apply_exits_1_when_a_setting_could_not_be_written(self):
        st = self.setup
        with mock.patch.object(st.os, "geteuid", lambda: 0), \
                mock.patch.object(st, "delegate_cgroup_io", lambda: 0), \
                mock.patch.object(st.Path, "exists", lambda self: True), \
                mock.patch.object(st.Path, "write_text",
                                  mock.Mock(side_effect=PermissionError(13, "denied"))), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(st.apply(), 1)
        self.assertNotIn("done.", err.getvalue())
        with mock.patch.object(st.os, "geteuid", lambda: 0), \
                mock.patch.object(st, "delegate_cgroup_io", lambda: 1), \
                mock.patch.object(st.Path, "exists", lambda self: True), \
                mock.patch.object(st.Path, "write_text", mock.Mock()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(st.apply(), 1)
        with mock.patch.object(st.os, "geteuid", lambda: 0), \
                mock.patch.object(st, "delegate_cgroup_io", lambda: 0), \
                mock.patch.object(st.Path, "exists", lambda self: True), \
                mock.patch.object(st.Path, "write_text", mock.Mock()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(st.apply(), 0)

    def test_night_risks_are_warned_and_never_fail_or_hash(self):
        st = self.setup
        with tempfile.TemporaryDirectory() as d:
            dropins, linger = Path(d) / "dropins", Path(d) / "linger"
            dropins.mkdir()
            linger.mkdir()
            self.assertFalse(st.permanent_io_delegation(str(dropins)))
            (dropins / "delegate.conf").write_text("[Service]\nDelegate=cpu cpuset io memory pids\n")
            self.assertTrue(st.permanent_io_delegation(str(dropins)))
            self.assertFalse(st.lingering("u", str(linger)))
            (linger / "u").write_text("")
            self.assertTrue(st.lingering("u", str(linger)))
        e = st.Env(lax=False)
        with mock.patch.object(st, "unit_enabled", lambda _u: "enabled"), \
                mock.patch.object(st, "permanent_io_delegation", lambda: False), \
                mock.patch.object(st, "lingering", lambda _u: False), \
                mock.patch.dict(os.environ, {"USER": "u"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            st.check_night_services(e)
        said = err.getvalue()
        self.assertIn("apt-daily-upgrade.timer is enabled", said)
        self.assertIn("loginctl enable-linger u", said)
        self.assertNotIn("FAIL", said)
        self.assertEqual((e.failures, e.lines), (0, []))
        self.assertIn(st.check_night_services, st.CHECKS)

    def test_no_escape_codes_off_a_terminal(self):
        self.assertEqual(self.setup.colours(False), ("", "", "", ""))
        self.assertTrue(all(c.startswith("\033[") for c in self.setup.colours(True)))
        r = subprocess.run([sys.executable, str(Path(self.setup.__file__)), "check", "--lax"],
                           capture_output=True, text=True, timeout=120)
        self.assertNotIn("\033[", r.stderr)


class WorkloadsRunHelpTests(unittest.TestCase):
    """Most of `workloads.py run`'s flags had no help text."""

    def test_every_run_option_says_what_it_does(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(workloads.main(["workloads.py", "run", "--help"]), 0)
        text = out.getvalue()
        for flag in ("--storage", "--rps-reference", "--memory-vectors", "--segment-policy",
                     "--session", "--n-factor", "--n-pin", "--min-duration", "--sink",
                     "--report", "--no-warmup", "--data-dir"):
            line = next(ln for ln in text.splitlines() if ln.strip().startswith(flag))
            rest = line.strip()[len(flag):].split()
            following = text[text.index(line) + len(line):].lstrip("\n")
            self.assertTrue(len(rest) > 1 or (following.startswith(" " * 10)), flag)


class PollTests(unittest.TestCase):
    """`host_load.poll`, the settle loop `wait_quiet` and the per-row
    retries each had a copy of."""

    def test_it_asks_until_ready_and_gives_up_at_the_timeout(self):
        import host_load
        answers, slept, said = iter([False, False, True]), [], []
        with mock.patch.object(host_load.time, "sleep", slept.append):
            ok, _ = host_load.poll(lambda: next(answers), 60, 5, lambda: said.append(1))
        self.assertTrue(ok)
        self.assertEqual((slept, len(said)), ([5, 5], 2))
        clock = iter(range(0, 100, 10))
        with mock.patch.object(host_load.time, "monotonic", lambda: next(clock)), \
                mock.patch.object(host_load.time, "sleep", lambda _s: None):
            ok, took = host_load.poll(lambda: False, 25, 1)
        self.assertFalse(ok)
        self.assertGreaterEqual(took, 25)

    def test_workers_are_the_server_set_less_one_io_thread(self):
        import provenance
        self.assertEqual(provenance.workers_for("4-11"), 7)
        self.assertEqual(provenance.workers_for("3"), 1)
        for name in ("fullrun", "commit_ab", "reclaim_ab", "isa_sweep"):
            self.assertNotIn("cpu_count(server_cpus) - 1",
                             Path(__file__).with_name(f"{name}.py").read_text())
            self.assertNotIn("cpu_count(args.server_cpus) - 1",
                             Path(__file__).with_name(f"{name}.py").read_text())


class SharedQdrantContainerTests(unittest.TestCase):
    """`fullrun` and `qdrant_ab` each carried the root-owned wipe and the
    container's `docker run`; both now come from `engines`."""

    def test_both_drivers_start_the_same_shape_of_container(self):
        import engines
        argv = engines.qdrant_container_argv("c", "img:1", Path("/s"), {"K": "V"}, "4-11")
        self.assertEqual(argv[:5], ["docker", "run", "-d", "--name", "c"])
        self.assertEqual(argv[argv.index("--cpuset-cpus") + 1], "4-11")
        self.assertIn("--network", argv)
        self.assertEqual(argv[argv.index("-e") + 1], "K=V")
        self.assertEqual(argv[-1], "img:1")
        self.assertNotIn("--cpuset-cpus", engines.qdrant_container_argv("c", "i", Path("/s"), {}))
        for name in ("phases", "qdrant_ab"):
            src = Path(__file__).with_name(f"{name}.py").read_text()
            self.assertNotIn("alpine:3", src, name)
            self.assertNotIn('"docker", "run"', src, name)
            self.assertIn("engines.QdrantDocker", src, name)

    def test_a_wipe_that_leaves_files_is_refused(self):
        import engines
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(engines.provenance, "sh", lambda argv, t: (0, "")):
            self.assertIsNone(engines.wipe_as_root(Path(d)))
            (Path(d) / "segments").mkdir()
            self.assertIn("segments", engines.wipe_as_root(Path(d)))
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(engines.provenance, "sh", lambda argv, t: (1, "denied")):
            self.assertIn("denied", engines.wipe_as_root(Path(d)))


class ImportCycleTests(unittest.TestCase):
    """`workloads` -> `recall` -> `regression` -> `workloads` was a cycle
    behind function-local imports; the names all three need are a leaf now."""

    def test_identity_is_a_leaf_and_workloads_no_longer_reaches_recall(self):
        here = Path(__file__).resolve().parent
        ours = {p.stem for p in here.glob("*.py")} | {"setup"}
        r = subprocess.run([sys.executable, "-c",
                            (f"import sys; sys.path.insert(0, {str(here)!r}); import identity; "
                             "print(' '.join(sys.modules))")],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(sorted(set(r.stdout.split()) & ours), ["identity"])
        src = (here / "workloads.py").read_text()
        self.assertNotIn("import recall", src)
        self.assertNotIn("from workloads import", (here / "regression.py").read_text())
        import identity
        import recall
        self.assertIs(workloads.stamp_hash, identity.stamp_hash)
        self.assertIs(recall.COLLECTIONS, identity.COLLECTIONS)


class PinArgsHomeTests(unittest.TestCase):
    """`isa_sweep` imported the 3k-line `fullrun` driver for its pin flags."""

    def test_the_pin_flags_live_outside_the_driver(self):
        import engines
        isa_src = Path(__file__).with_name("isa_sweep.py").read_text()
        self.assertNotIn("import fullrun", isa_src)
        argv = engines.strawmann_pin_args("4-11", 7)
        self.assertEqual(argv[argv.index("--default-placement") + 1], "cached")
        self.assertNotIn("--data-dir",
                         engines.strawmann_pin_args("4-11", 7, workloads.Placement.pinned))
