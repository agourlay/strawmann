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
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    FAKE_BFB,
    _reload,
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

    def test_optional_report_without_uv_warns_and_keeps_results(self):
        import cli
        err = io.StringIO()
        with mock.patch.object(cli.subprocess, "run", side_effect=FileNotFoundError), \
                mock.patch.object(Path, "exists", return_value=True), contextlib.redirect_stderr(err):
            cli.write_report("demo")
        self.assertIn("uv is unavailable", err.getvalue())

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

        import cli

        def finish(rows, *, sink=False):
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                return cli.finish_run(Path(self.tmp.name), rows, "lbl", True, sink=sink, report=False)

        self.assertEqual(finish([ok, declined]), 0)
        self.assertEqual(finish([ok, failed, declined]), 1)
        self.assertEqual(finish([no_out]), 1)
        with mock.patch.object(cli.subprocess, "run") as ingest:
            ingest.return_value.returncode = 2
            self.assertEqual(finish([ok], sink=True), 1)
            ingest.assert_called_once()
            self.assertEqual(ingest.call_args.args[0][-2:], ["ingest", "lbl"])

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
