#!/usr/bin/env python3
"""Tests for comparison landing."""

from __future__ import annotations

import contextlib
import html
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    CONF_T1_FAILED,
    CONF_T2,
    CONF_T3,
    CONF_T3_FAILED,
    Fixture,
    N,
    _reload,
    _row,
    _sweep,
    good_stamp,
)


class DecompositionTests(unittest.TestCase):
    """A ratio said as the three things that produce it.

    Throughput is `cores_busy * frequency / cycles_per_query`, so a ratio of two
    throughputs factors exactly. W4's 2.20x is 1.57x work per query, 1.35x core
    occupancy and 1.03x clock, and a reader who takes the whole of it for
    per-query efficiency has misread a third.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _perf(cores, ghz, cyc_per_q, n=N, dur=2.0):
        """A row whose counters say exactly these three things."""
        return {"duration_s": dur, "n_queries": n,
                "perf_task_clock_s": cores * dur,
                "perf_cycles": cyc_per_q * n,
                "perf_ref_hz": 2e9}

    def _row_note(self, a_extra, b_extra, qa=22784.0, qb=10351.0):
        # W4 needs recall on both sides or it refuses before reaching any of
        # this; equal recall, so the only thing under test is the arithmetic.
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9873))]
        self.fx.label("a", [_row("W4", qa, **a_extra)], good_stamp(), CONF_T3, sw)
        self.fx.label("b", [_row("W4", qb, **b_extra)], good_stamp(), CONF_T3, sw)
        cmp = self.m["compare"]
        cmp._RECALL_CACHE.clear()
        rows = {r.id: r for r in cmp.joined("a", "b", cmp.load("a"), cmp.load("b"))}
        return rows["W4"].note_text

    def test_the_three_factors_multiply_to_the_ratio(self):
        """`rel-0921`'s W4, to the digits the page prints."""
        a = self._perf(cores=7.50, ghz=1.97e9, cyc_per_q=649_557)
        b = self._perf(cores=5.55, ghz=1.91e9, cyc_per_q=1_022_894)
        # The cycles the counters imply have to agree with the frequency and the
        # occupancy, or the fixture is not a measurement of anything.
        a["perf_cycles"] = 1.97e9 * a["perf_task_clock_s"]
        b["perf_cycles"] = 1.91e9 * b["perf_task_clock_s"]
        a["n_queries"] = a["perf_cycles"] / 649_557
        b["n_queries"] = b["perf_cycles"] / 1_022_894
        note = self._row_note(a, b)
        self.assertIn("1.57x less work per query", note)
        self.assertIn("1.35x cores busy", note)
        self.assertIn("1.03x clock", note)
        self.assertIn("(7.50 against 5.55)", note)

    def test_the_clock_is_the_reference_counters_not_cycles_over_task_clock(self):
        """0925's W0 read "x 1.08x clock" beside a GHz column of 2.01 on both
        engines: `cycles / task_clock` was 1.735 against 1.604 GHz because the
        cycle counter saw a different share of on-CPU time on each."""
        def row(cores, counted_ghz, cyc_per_q):
            r = self._perf(cores, counted_ghz, cyc_per_q)
            r["perf_cycles"] = counted_ghz * r["perf_task_clock_s"]
            r["n_queries"] = r["perf_cycles"] / cyc_per_q
            r["perf_ref_hz"] = 2.0e9
            # Both at 2.006 GHz by the reference counter.
            r["perf_ref_cycles"] = r["perf_cycles"] * 2.0e9 / 2.006e9
            return r
        a, b = row(0.67, 1.735e9, 400_000), row(1.05, 1.604e9, 784_000)
        note = self._row_note(a, b, qa=4572.0, qb=3380.0)
        self.assertIn("1.00x clock", note)
        self.assertIn("1.08x counted on-CPU share", note)
        # The factors still multiply to the throughput ratio the counters imply.
        qps = lambda r: r["n_queries"] / r["duration_s"]
        self.assertIn(f"[{qps(a) / qps(b):.2f}x is", note)
        # Where the two shares agree the fourth term is not printed.
        a, b = row(7.15, 2.0e9, 4_030_000), row(4.46, 2.0e9, 3_410_000)
        note = self._row_note(a, b, qa=3552.0, qb=2580.0)
        self.assertIn("1.00x clock", note)
        self.assertNotIn("counted", note)

    def test_silent_when_the_engines_are_occupancy_matched(self):
        """The ordinary case: the ratio is per-query efficiency and says so by
        carrying no note at all."""
        note = self._row_note(self._perf(6.0, 2e9, 500_000),
                              self._perf(6.1, 2e9, 1_000_000))
        self.assertNotIn("cores busy", note)

    def test_fires_once_the_gap_passes_a_fifth(self):
        note = self._row_note(self._perf(7.5, 2e9, 500_000),
                              self._perf(5.5, 2e9, 1_000_000))
        self.assertIn("cores busy", note)

    def test_silent_without_counters(self):
        """A run measured without `--perf` states nothing about occupancy."""
        self.assertNotIn("cores busy", self._row_note({}, {}))

    def test_silent_when_the_row_has_no_ratio(self):
        """A decomposition of a number the page refuses is furniture."""
        a = self._perf(7.5, 2e9, 500_000)
        b = self._perf(5.5, 2e9, 1_000_000)
        a["foreign"] = "rustc(120%)"
        note = self._row_note(a, b)
        self.assertNotIn("cores busy", note)
        self.assertIn("contaminated", note)

    def test_a_work_factor_below_one_reads_as_more_work(self):
        """h-and-m's W10-ef64 read "0.84x less work per query"."""
        from compare_notes import NoteKind, note
        n = note(NoteKind.decomposition, work=0.84, occupancy=1.20, clock=1.0,
                 counted=1.0, cores_a=7.07, cores_b=5.88)
        self.assertNotIn("less work", n.text)
        self.assertIn("0.84x on work per query (1.19x more work)", n.text)

    def test_a_declined_row_says_what_was_declined(self):
        """1214's W20 read "declined, not implemented"; multivectors are
        implemented, only the cached placement was refused."""
        from compare_notes import NoteKind, note
        why = "W20-upload was declined: multivector placement: the sub-vectors are always in RAM"
        n = note(NoteKind.declined, "strawmANN", detail=why)
        self.assertEqual(n.text, f"strawmANN: declined ({why})")
        self.assertNotIn("not implemented", n.text)
        for detail in ("", "documented non-goal"):
            self.assertEqual(note(NoteKind.declined, "strawmANN", detail=detail).text,
                             "strawmANN: declined, not implemented")
        self.assertEqual(note(NoteKind.declined, "strawmANN").text,
                         "strawmANN: declined, not implemented")


class MatchedLineTests(unittest.TestCase):
    """The front page carries the comparison §7.4 actually asks for.

    Every ratio in the header block is at equal `ef`, which is not equal work.
    The frontier lived only on the report page, so the front page led with 2.20x
    and nothing told a reader the licensed number reads lower and is not flat.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_it_states_the_best_and_the_top_of_the_curve(self):
        cmp = self.m["compare"]
        # A licensed pair on disk: `matched_line` checks the licence before it
        # asks `report_data` for anything, so a mock alone cannot exercise it.
        fx = Fixture(Path(self.tmp.name))
        for lab in ("a", "b"):
            fx.label(lab, [_row("W10-ef128", 1.0)], good_stamp(), CONF_T3)
        anchors = [{"recall": 0.9075, "ratio": 2.04}, {"recall": 0.9626, "ratio": 2.12},
                   {"recall": 0.9980, "ratio": 1.48}]

        class FakeRD:
            @staticmethod
            def load_run(label, detail): return label
            @staticmethod
            def frontier_points(run, bfb_only=False): return run
            @staticmethod
            def matched_ratios(pa, pb): return anchors
            @staticmethod
            def matched_recall_refusal(runs): return ""

        with mock.patch.object(self.m["compare_markdown"], "report_data", FakeRD):
            line = cmp.matched_line("a", "b")
        self.assertIn("2.12x at recall 0.9626", line)
        self.assertIn("falling to 1.48x at 0.9980", line)
        self.assertIn("3 anchors", line)

    def test_an_anchor_whose_interval_holds_one_says_so(self):
        """sm/qd-sift-perf-1112's README ended `falling to 1.28x at 0.9976`
        for an anchor the report gives as 0.97 to 1.70x."""
        cmp = self.m["compare"]
        import report_data
        band = report_data.Band
        best = {"ratio": 2.46, "recall": 0.9624, "band": band(2.30, 2.63)}
        top = {"ratio": 1.28, "recall": 0.9976, "band": band(0.968, 1.699)}
        self.assertEqual(cmp.unsettled(best), "")
        self.assertEqual(cmp.unsettled({"ratio": 1.0, "recall": 0.9}), "")
        self.assertEqual(cmp.anchor_tail(best, top, top),
                         ", falling to 1.28x at 0.9976 (0.97x to 1.70x, not a measured lead)")
        for dash in (chr(0x2013), chr(0x2014)):
            self.assertNotIn(dash, cmp.anchor_tail(best, top, top))

    def _fake_rd(self, anchors, refusal=""):
        fx = Fixture(Path(self.tmp.name))
        for lab in ("a", "b"):
            fx.label(lab, [_row("W10-ef128", 1.0)], good_stamp(), CONF_T3)

        class FakeRD:
            @staticmethod
            def load_run(label, detail): return label
            @staticmethod
            def frontier_points(run, bfb_only=False): return run
            @staticmethod
            def matched_ratios(pa, pb): return anchors
            @staticmethod
            def matched_recall_refusal(runs): return refusal
        return FakeRD

    def test_a_frontier_the_report_refuses_is_not_published(self):
        """sm/qd-sift-perf-1109: the report refused the frontier (`W10-ef64:
        one pass apart from the other two`), and README and the landing panel
        printed `2.49x at recall 0.9619`, the refused point, as the headline."""
        cmp = self.m["compare"]
        rd = self._fake_rd([{"recall": 0.9619, "ratio": 2.49}, {"recall": 0.9970, "ratio": 1.11}],
                           refusal="W10-ef64: one pass apart from the other two")
        with mock.patch.object(self.m["compare_markdown"], "report_data", rd):
            self.assertIsNone(cmp.matched_line("a", "b"))
            panel = cmp.landing_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertNotIn("At equal recall", panel)

    def test_a_best_at_the_top_is_not_said_to_fall(self):
        """sm/qd-hnm-perf-1109's panel read `best at recall 0.9989, falling to
        2.22x at 0.9989` and never named the low point, 1.70x at 0.9985."""
        cmp = self.m["compare"]
        rd = self._fake_rd([{"recall": 0.9948, "ratio": 2.05}, {"recall": 0.9985, "ratio": 1.70},
                            {"recall": 0.9989, "ratio": 2.22}])
        with mock.patch.object(self.m["compare_markdown"], "report_data", rd):
            line = cmp.matched_line("a", "b")
            panel = cmp.landing_block("a", "b", cmp.load("a"), cmp.load("b"))
        for text in (line, panel):
            self.assertNotIn("falling to 2.22x at 0.9989", text)
            self.assertIn("lowest 1.70x at 0.9985", text)
        self.assertIn("2.22x at recall 0.9989, the top of the curve", line)

    def test_a_low_between_the_best_and_the_top_is_named(self):
        """sm/qd-hnm-perf-1201 read `2.23x ... falling to 2.08x at 0.9989` over
        a curve that reaches 1.91x: the low was computed and never printed."""
        cmp = self.m["compare"]
        best, low, top = ({"ratio": 2.23, "recall": 0.9977}, {"ratio": 1.91, "recall": 0.9985},
                          {"ratio": 2.08, "recall": 0.9989})
        self.assertEqual(cmp.anchor_tail(best, top, low),
                         ", falling to 2.08x at 0.9989, lowest 1.91x at 0.9985")
        self.assertNotIn("lowest", cmp.anchor_tail(best, top, top))

    def test_the_landing_best_anchor_carries_its_own_interval(self):
        """The panel's headline showed the best anchor without its interval,
        which held 1.0, while README's line said "not a measured lead"."""
        from types import SimpleNamespace
        cmp = self.m["compare"]
        band = SimpleNamespace(low=0.95, high=2.10)
        rd = self._fake_rd([{"recall": 0.9948, "ratio": 2.05, "band": band},
                            {"recall": 0.9985, "ratio": 1.70},
                            {"recall": 0.9989, "ratio": 1.20}])
        with mock.patch.object(self.m["compare_markdown"], "report_data", rd):
            panel = cmp.landing_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertIn("best at recall 0.9948 (0.95x to 2.10x, not a measured lead)", panel)

    def test_a_pair_with_no_frontier_drops_the_line(self):
        """A T3 refusal or a missing sweep loses the line, never the block."""
        cmp = self.m["compare"]

        class Empty:
            @staticmethod
            def load_run(label, detail): return label
            @staticmethod
            def frontier_points(run, bfb_only=False): return []
            @staticmethod
            def matched_ratios(pa, pb): return []

        with mock.patch.object(self.m["compare_markdown"], "report_data", Empty):
            self.assertIsNone(cmp.matched_line("a", "b"))

    def test_a_label_with_no_rows_is_not_an_error(self):
        """CI's case, and it failed the build once.

        `report_data.load_run` raises `SystemExit` for a label with no
        `rows.json`, which is a CLI saying "run the benchmark first" and is not
        an `Exception` subclass, so `except Exception` let it out. CI has no
        results at all, `--check-readme` runs there against the default labels,
        and an optional line took the build down with it.
        """
        cmp = self.m["compare"]
        # The real loader against the real empty temp root, not a mock: the
        # mock is what would have missed this.
        self.assertIsNone(cmp.matched_line("strawmann", "qdrant"))

    def test_a_licensed_label_with_no_rows_drops_the_line(self):
        """Missing results past the licence check: `load_run`'s SystemExit."""
        cmp = self.m["compare"]
        self._fake_rd([])
        (Path(self.tmp.name) / "bench/results/b/rows.json").unlink()
        self.assertIsNone(cmp.matched_line("a", "b"))

    def test_a_bug_behind_the_line_is_not_swallowed(self):
        """`except (Exception, SystemExit)` turned any bug in the frontier code
        into a silently missing equal-recall line."""
        cmp = self.m["compare"]
        rd = self._fake_rd([])

        def boom(pa, pb):
            raise TypeError("a bug")
        rd.matched_ratios = staticmethod(boom)
        with mock.patch.object(self.m["compare_markdown"], "report_data", rd), \
                self.assertRaises(TypeError):
            cmp.matched_line("a", "b")


class LandingBlockTests(unittest.TestCase):
    """The published landing page's panels, generated from the same rows."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def _pair(self, a_rows, b_rows):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        self.fx.label("a", a_rows, good_stamp(), CONF_T3, sw)
        self.fx.label("b", b_rows, good_stamp(), CONF_T3, sw)
        cmp = self.m["compare"]
        return cmp, cmp.load("a"), cmp.load("b")

    def test_the_landing_page_is_a_target_only_for_its_datasets(self):
        cmp = self.m["compare"]
        for ds in cmp.LANDING_DATASETS:
            self.assertEqual(dict(cmp.blocks_targets(ds))[cmp.LANDING_PAGE], f"landing-{ds}")
        other = dict(cmp.blocks_targets("dbpedia-openai-100K-1536-angular"))
        self.assertNotIn(cmp.LANDING_PAGE, other)

    def test_the_published_page_has_a_marker_pair_for_every_landing_dataset(self):
        """Without one, `--write-readme` fails at the end of that dataset's
        night run, for a page the run was never going to be judged on."""
        cmp = self.m["compare"]
        page = (Path(__file__).resolve().parents[2] / cmp.LANDING_PAGE).read_text()
        for ds in cmp.LANDING_DATASETS:
            begin, end = cmp.markers(cmp.landing_kind(ds))
            self.assertEqual(page.count(begin), 1, ds)
            self.assertEqual(page.count(end), 1, ds)
            self.assertLess(page.index(begin), page.index(end), ds)

    def test_a_ratio_gets_a_bar_and_a_refusal_keeps_its_words(self):
        cell = self.m["compare"].landing_ratio_cell
        self.assertIn('class="ratio win"', cell("1.65x"))
        self.assertIn("width:33.0%", cell("1.65x"))
        self.assertIn('class="ratio lose"', cell("0.84x"))
        self.assertIn("width:100.0%", cell("9.00x"))
        for refused in ("parity", "-", "offered"):
            self.assertIn('class="ratio even"', cell(refused))
            self.assertNotIn("track", cell(refused))

    def test_counts_read_as_captions(self):
        hc = self.m["compare"].caption_count
        self.assertEqual(hc(1_000_000), "1M")
        self.assertEqual(hc(100_000), "100K")
        self.assertEqual(hc(12_345), "12,345")
        self.assertEqual(hc(None), "")

    def test_the_panel_carries_the_rows_and_their_refusals(self):
        cmp, a, b = self._pair(
            [_row("W4", 4000), _row("W9", 150, foreign="rustc(100%)")],
            [_row("W4", 2000), _row("W9", 100)])
        block = cmp.landing_block("a", "b", a, b)
        # The caption, not only the tooltip, says why a ratio is a word.
        with mock.patch.object(self.m["compare_row"], "parity_band", lambda *a: 2.0):
            parity = cmp.landing_block("a", "b", a, b)
        self.assertIn("<small>closed loop, every core busy; within this dataset&#x27;s "
                      "noise band", parity)
        self.assertIn('<div class="panel" id="sift1m">', block)
        self.assertIn("<td class=\"num\">4,000</td><td class=\"num\">2,000</td>", block)
        self.assertIn("<b>2.00x</b>", block)
        # The contaminated W9 is shown, with no ratio and no bar.
        self.assertIn("not compared: the full table says why", block)
        self.assertNotIn("1.50x", block)
        # A row neither arm measured is left out rather than printed empty.
        self.assertNotIn("Batched", block)
        self.assertIn("docs/comparison-sift1m.md", block)

    def test_a_ratio_cell_says_what_it_means(self):
        cell = self.m["compare"].landing_ratio_cell
        # 5.21x filled the bar exactly as 5.00x would.
        self.assertIn('class="track cut"', cell("5.21x"))
        self.assertIn("(bar cut at 5x)", cell("5.21x"))
        self.assertIn('class="track"', cell("5.00x"))
        got = cell("1.64x")
        self.assertIn('title="strawmANN serves 1.64x Qdrant&#x27;s queries per second"', got)
        self.assertIn('class="track" aria-hidden="true"', got)
        # A refusal keeps its word, with no bar, and says why on hover.
        got = cell("parity")
        self.assertIn("noise band", got)
        self.assertNotIn("track", got)
        self.assertIn("full table says why", cell("-"))
        # Every refusal the table can print has its own tooltip, not the
        # fallback, and a ratio with a thousands separator is still a ratio.
        for word, why in self.m["compare"].LANDING_REFUSALS.items():
            self.assertIn(html.escape(why), cell(word))
        self.assertIn('class="track cut"', cell("1,234.50x"))

    def test_a_text_panel_names_the_engine_not_the_run(self):
        """`landing_text_note` rewrites `text_segment_note`'s wording; this pins
        the two together, in both of that note's shapes."""
        rd, cmp = self.m["report_data"], self.m["compare"]
        sm = rd.Run("sm-scifact", [], "", True, "h", meta={"strawmann": {"commit": "c"}})
        segs = {"collections": [{"collection": self.m["workloads"].W15_COLLECTION,
                                 "segments": [{"points": 10, "appendable": False}]}]}
        notes = []
        for collections in (segs, {}):
            qd = rd.Run("qd-scifact", [], "", True, "h", meta={"qdrant": {"version": "1.19"}},
                        collections=collections)
            note = rd.text_segment_note([sm, qd])
            got = cmp.landing_text_note(f"**Which Qdrant text index.** {note}",
                                        ("sm-scifact", "qd-scifact"))
            self.assertTrue(got.startswith("Qdrant"), got)
            self.assertNotIn("qd-scifact", got)
            self.assertNotIn("this page", got)
            notes.append(got)
        self.assertIn("Every ratio in this panel", notes[0])

    def test_the_page_jumps_to_every_panel(self):
        """The nav is hand-written in the page's shell: a dataset added to the
        landing lists without a link there would be unreachable from it."""
        cmp = self.m["compare"]
        page = (Path(__file__).resolve().parents[2] / cmp.LANDING_PAGE).read_text()
        for name in (*cmp.LANDING_DATASETS, *cmp.LANDING_TEXT_DATASETS):
            self.assertIn(f'<a href="#{name}">', page)
            self.assertIn(f'<div class="panel" id="{name}">', page)

    def test_the_panel_links_its_report_once_it_is_published(self):
        cmp, a, b = self._pair([_row("W4", 4000)], [_row("W4", 2000)])
        self.assertNotIn("report-link", cmp.landing_block("a", "b", a, b))
        reports = cmp.ROOT / "docs/reports"
        reports.mkdir(parents=True, exist_ok=True)
        for stamp in ("2026-09-20-1000", "2026-09-21-1000"):
            (reports / f"report-sift1m-a-vs-b-{stamp}.html").write_text("")
        # Another pair's page is not this panel's report.
        (reports / "report-sift1m-a-vs-c-2026-09-22-1000.html").write_text("")
        block = cmp.landing_block("a", "b", a, b)
        self.assertIn('href="reports/report-sift1m-a-vs-b-2026-09-21-1000.html"', block)
        self.assertNotIn("a-vs-c", block)

    def test_write_readme_splices_the_panel_and_the_gate_accepts_it(self):
        cmp, a, b = self._pair([_row("W4", 4000)], [_row("W4", 2000)])
        blocks = cmp.blocks_for("a", "b", a, b)
        self.assertIn("landing-sift1m", blocks)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cmp.splice_readme(blocks, "sift1m"), 0)
            self.assertEqual(cmp.readme_is_current(blocks, True, "a", "b"), 0)
        page = (cmp.ROOT / cmp.LANDING_PAGE).read_text()
        self.assertIn("<b>2.00x</b>", page)
        self.assertNotIn("\nold\n", page)


class MatchedRecallGateTests(unittest.TestCase):
    """What a T3 failure does to the matched-recall table.

    T3 says the two engines' ANN recall differs at a fixed `ef`. That is the
    condition the matched-recall table corrects for: it does not assume equal
    recall, it constructs it at each recall one engine actually reached. Gating
    the table on T3 withheld it exactly when it was the only comparison left,
    and dbpedia-openai-1m published nothing while 2.14x, 2.03x and 1.80x sat
    computable on disk.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def _runs(self, conf):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        rows = [_row("W10-ef128", 20000.0), _row("W4", 22000.0)]
        for lab in ("a", "b"):
            self.fx.label(lab, rows, good_stamp(), conf, sw)
        rd = self.m["report_data"]
        return [rd.load_run("a"), rd.load_run("b")]

    def test_a_licensed_pair_is_shown_with_no_banner(self):
        rd = self.m["report_data"]
        runs = self._runs(CONF_T3)
        self.assertEqual(rd.matched_recall_refusal(runs), "")
        self.assertEqual(rd.matched_recall_caveat(runs), "")

    def test_a_t3_failure_alone_is_shown_under_a_banner(self):
        rd = self.m["report_data"]
        runs = self._runs(CONF_T3_FAILED)
        self.assertEqual(rd.matched_recall_refusal(runs), "")
        caveat = rd.matched_recall_caveat(runs)
        self.assertIn("NOT A LICENSED COMPARATIVE CLAIM", caveat)
        self.assertIn("constructs it", caveat)

    def test_scores_disagreeing_still_withholds(self):
        """T1 failed: no interpolation of either curve means anything."""
        rd = self.m["report_data"]
        runs = self._runs(CONF_T1_FAILED)
        self.assertNotEqual(rd.matched_recall_refusal(runs), "")
        self.assertEqual(rd.matched_recall_caveat(runs), "")

    def test_a_conformance_row_without_tiers_keeps_the_old_refusal(self):
        """Rows measured before the differ recorded per-tier verdicts cannot
        claim T1 and T2 passed, so they keep the conservative behaviour."""
        rd = self.m["report_data"]
        runs = self._runs(CONF_T2)
        self.assertNotEqual(rd.matched_recall_refusal(runs), "")

    def test_the_front_page_line_never_carries_an_unlicensed_frontier(self):
        """The page shows it under a banner; README and the docs do not show it."""
        self._runs(CONF_T3_FAILED)
        self.assertIsNone(self.m["compare"].matched_line("a", "b"))


class LoadUnitTests(unittest.TestCase):
    """`load_start` is the one-minute load average over every core
    (`host_load.load_pct`), so the published sentence says per core: "23% of
    one core" read as a quarter of one core when it meant 5.5 cores busy."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_load_is_stated_per_core(self):
        compare = self.m["compare"]
        rows = {"W15": {"id": "W15", "load_start": 23}}
        # Where `environment_note` reads it: a patch on `compare` patched a
        # re-export nothing calls.
        with mock.patch.object(self.m["compare_markdown"], "gate_of",
                               return_value="pass") as gate:
            note = compare.environment_note("a", "b", rows, rows)
            line = compare.environment_line("a", rows)
        for text in (note, line):
            self.assertIn("23% per core", text)
            self.assertNotIn("of one core", text)
        self.assertTrue(gate.called)


class UnarchivedReportTests(unittest.TestCase):
    """A panel whose page was rendered but not archived says so, rather than
    going out with no link and nothing said."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.m = _reload(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_rendered_page_outside_docs_reports_is_named(self):
        compare = self.m["compare"]
        (self.root / "bench/results").mkdir(parents=True, exist_ok=True)
        page = "report-scifact-sm-x-vs-qd-x-2026-10-14-0000.html"
        (self.root / "bench/results" / page).write_text("<html></html>")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            msg = compare.warn_unarchived("scifact", "sm-x", "qd-x")
        self.assertIn(page, msg)
        self.assertIn("docs/reports", err.getvalue())

    def test_a_published_run_s_page_is_archived_and_its_panel_links_it(self):
        """Every night's panels went out with no report link until the page
        was copied by hand and `--write-readme` run again."""
        compare = self.m["compare"]
        (self.root / "bench/results").mkdir(parents=True, exist_ok=True)
        for hhmm in ("0100", "0200"):
            (self.root / "bench/results" /
             f"report-scifact-sm-x-vs-qd-x-2026-10-14-{hhmm}.html").write_text(hhmm)
        with compare.archive_report("scifact", "sm-x", "qd-x") as name:
            self.assertEqual(name, "report-scifact-sm-x-vs-qd-x-2026-10-14-0200.html")
        self.assertEqual((self.root / "docs/reports" / name).read_text(), "0200")
        self.assertEqual(compare.published_report("scifact", "sm-x", "qd-x"), name)
        with compare.archive_report("scifact", "sm-z", "qd-z") as missing:
            self.assertIsNone(missing)

    def test_nothing_rendered_says_nothing(self):
        compare = self.m["compare"]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertIsNone(compare.warn_unarchived("scifact", "sm-y", "qd-y"))
        self.assertEqual("", err.getvalue())


class DatasetTestsNoteTests(unittest.TestCase):
    """W16's paragraph: what the row is, where its filters come from, and
    why h-and-m has none yet; only on a pair that measured it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.m = _reload(Path(self.tmp.name))

    def test_the_note_is_said_only_beside_w16_rows(self):
        compare = self.m["compare"]
        self.assertEqual(compare.dataset_tests_note({"W12-sel10": {}}, {"W3": {}}), "")
        note = compare.dataset_tests_note({"W16-ef64": {}}, {})
        self.assertIn("tests.jsonl", note)
        self.assertIn("bench16.tests.json", note)
        self.assertIn("bfb_precision", note)
        self.assertIn("qdrant/bfb#193", note)
        for dash in (chr(0x2013), chr(0x2014)):
            self.assertNotIn(dash, note, "no em or en dashes")
        import report
        self.assertIn("own conditions", report.CAVEATS["W16-ef128"])
        self.assertIn("W16-upload", report.UPLOAD_ROWS)


class PublishedPairsTests(unittest.TestCase):
    """The README gate checks the pairs docs/reports/ publishes, not two label
    names no run writes any more."""

    def test_newest_report_per_dataset_names_the_pair(self):
        import compare
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in (
                "report-laion-small-clip-sm-laion-perf-1102-vs-qd-laion-perf-1102-2026-11-02-0100.html",
                "report-laion-small-clip-sm-laion-perf-1130-vs-qd-laion-perf-1130-2026-12-01-0524.html",
                "report-sift1m-sm-sift-perf-1201-vs-qd-sift-perf-1201-2026-12-01-1730.html",
                "README.md",
            ):
                (d / name).write_text("")
            self.assertEqual(compare.published_pairs(d), [
                ("sm-laion-perf-1130", "qd-laion-perf-1130"),
                ("sm-sift-perf-1201", "qd-sift-perf-1201"),
            ])

    def test_no_published_report_fails_the_gate(self):
        import compare
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(compare.check_published(Path(tmp)), 1)

    def test_a_published_pair_that_no_longer_qualifies_fails_the_gate(self):
        """The step printed "cannot be published" and stayed green; CI, which
        has no results, still passes, and so does `--check-readme`."""
        import compare
        with tempfile.TemporaryDirectory() as tmp:
            name = "report-sift1m-sm-x-vs-qd-x-2026-12-01-1730.html"
            (Path(tmp) / name).write_text("")

            def check(rows: dict, refusals: list[str], published: bool = True) -> int:
                with mock.patch.object(compare, "load", lambda *_: rows), \
                        mock.patch.object(compare, "publication_refusals", lambda *_: refusals), \
                        mock.patch.object(compare, "blocks_for", lambda *_: {}), \
                        mock.patch.object(compare, "readme_is_current", lambda *_: 0), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    return (compare.check_published(Path(tmp)) if published
                            else compare.check_pair("sm-x", "qd-x"))
            self.assertEqual(check({"W3": {}}, ["STALE"]), 1)
            self.assertEqual(check({"W3": {}}, ["STALE"], published=False), 0)
            self.assertEqual(check({"W3": {}}, []), 0)
            self.assertEqual(check({}, ["STALE"]), 0)

    def test_check_published_takes_no_labels(self):
        import compare
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(compare.main(["compare.py", "a", "b", "--check-published"]), 0)
