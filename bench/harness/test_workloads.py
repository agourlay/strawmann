#!/usr/bin/env python3
"""Unit tests: the workload table, its rows and what they record."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    WorkloadCase,
    workloads_patch,
)


class WorkloadTests(WorkloadCase):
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
        `W11-steady` (a second appender to `bench2`, added for the same reason)
        ran it with the ordinary rows. `bench2` reached 1,050,000 points and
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
        (no row, no sweep, no later phase), so it held 7.08 GiB at the 1M tier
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
        # all three arms on the ceiling: one arm wearing three names.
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

    def test_the_load_is_said_and_recorded_as_the_capped_reference(self):
        """A 60,000 reference read "15,000/s = 50% of 60,000 qps", and warned
        of a queue at a rate the engine was never offered."""
        import cli
        ceiling = self.w.GENERATOR_CEILING_QPS
        w = {x.id: x for x in self.w.table()}["W4-sat90"]
        for own, reference, source in ((40000.0, ceiling * 2, "pinned"),
                                       (ceiling * 2, None, "own")):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                _, load = cli.offered_load(w, own, reference)
            self.assertEqual(out.getvalue(), "")
            self.assertEqual((load.rate, load.saturation, load.source.name),
                             (int(ceiling * 0.9), ceiling, source))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cli.offered_load(w, 20000.0, ceiling * 2)
        self.assertIn("offering 27,000/s (90% of the pinned 30,000)", out.getvalue())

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
        # therefore preconditioned on the index (docs/workloads.md W12 point 2),
        # and the wide grade's `ef` ladder, which is the same filtered search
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
        nothing to interpolate: the engines landed 0.0100 apart in recall (the
        exact width of §7.4's band), and the row published a dash where the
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
                # Every flag the row sends, with only the width changed,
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
        measures, which is why `W11-steady` before `W11` is asserted rather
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
        self.assertEqual(w.min_duration_action(t["W12-sel1"], short, 0), w.Rerun(),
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
        self.assertEqual(w.min_duration_action(t["W3"], short, 0), w.Rerun())
        self.assertIsNone(w.min_duration_action(t["W3"], short, 2))
        self.assertIsNone(w.min_duration_action(t["W3"], w.Result("x", w.Status.ok, 3, 0, 0, "",
                                                                     qps=1.0, duration_s=3.0), 0))
        why = w.min_duration_action(t["W11"], short, 0)
        self.assertIsInstance(why, w.KeepRow)
        self.assertIn("re-append", why.why)

    def test_a_row_is_measured_again_until_its_policy_stops(self):
        w = self.w
        short = w.Result("x", w.Status.ok, 1, 0, 0, "", notes="n")
        asked = []

        def judge(_w, _r, tries):
            return w.Rerun() if tries < 2 else w.KeepRow("still short")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            r, tries = w.remeasure(w.by_id()["W3"], short, judge,
                                   lambda r, n: asked.append(n) or r)
        self.assertEqual((asked, tries, r.notes), ([1, 2], 2, "n; still short"))
        self.assertEqual(out.getvalue(), "    still short\n")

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
