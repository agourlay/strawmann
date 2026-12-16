#!/usr/bin/env python3
"""Unit tests: the rendered report: its tables, charts and file name."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

from harness_fixtures import CONF_T1_FAILED, CONF_T3, Fixture, _reload, _row, good_stamp
from report_fixtures import ReportCase


class ReportMetricsTests(ReportCase):
    def test_the_bm25_upload_has_a_load_time_chart(self):
        """`BUILD_ROWS` was a hand copy of `UPLOAD_ROWS` without `W15-upload`,
        so a BM25 page drew no load-time chart for a row recording both phases."""
        self.assertEqual(list(self.report.BUILD_ROWS), list(self.report.UPLOAD_ROWS))
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W15-upload", None, upload_s=0.55, index_wait_s=3.0)],
                [_row("W15-upload", None, upload_s=0.06, index_wait_s=4.0)])
            self.assertIsNotNone(report.chart_build(runs, df))

    def test_a_folded_label_measures_over_all_its_passes(self):
        """The fold copied pass 1's run.json, so the page's "measured" window
        was a third of the run and the record introduced itself as -rep1."""
        import importlib
        agg = importlib.import_module("aggregate")
        spans = agg.pass_spans(["x-rep1", "x-rep2"], [
            [{"id": "W3", "when": "2026-09-03T02:00:31Z"},
             {"id": "W4", "when": "2026-09-03T02:12:58Z"}],
            [{"id": "W3", "when": "2026-09-03T02:39:33Z"},
             {"id": "W4", "when": "2026-09-03T02:52:50Z"}]])
        # No run.json on disk for these: `started` is None, the rows still span.
        self.assertEqual([s["label"] for s in spans], ["x-rep1", "x-rep2"])
        self.assertEqual([s["last_row"] for s in spans],
                         ["2026-09-03T02:12:58Z", "2026-09-03T02:52:50Z"])
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            runs[0].meta["passes"] = [
                {"label": "a-rep1", "started": "2026-09-03T02:00:31Z",
                 "last_row": "2026-09-03T02:12:58Z"},
                {"label": "a-rep2", "started": "2026-09-03T02:39:33Z",
                 "last_row": "2026-09-03T02:52:50Z"}]
            html = report.build(runs, "t")
            self.assertIn("2026-09-03T02:00:31Z to 2026-09-03T02:52:50Z (2 passes)", html)

    def test_a_folded_label_keeps_pass_ones_w4_timings(self):
        """The fold copies no per-row detail, so `timings("W4")` was [] for
        every folded label and the W4 latency charts left every reps-3 report."""
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            fx = Fixture(tmp)
            _reload(tmp)
            report = importlib.reload(self.report)
            d = fx.label("a", [_row("W4", 4000)], good_stamp())
            meta = json.loads((d / "run.json").read_text())
            meta.update(reps=3, rep_labels=["a-rep1", "a-rep2", "a-rep3"])
            (d / "run.json").write_text(json.dumps(meta))
            p1 = fx.label("a-rep1", [_row("W4", 4100)], good_stamp())
            (p1 / "W4.json").write_text(json.dumps({"results": {"search": {
                "full_timings": [0.001, 0.002], "server_timings": [0.0005, 0.001]}}}))
            run = report.load_run("a")
            self.assertEqual(run.timings("W4"), [0.001, 0.002])
            self.assertEqual(run.detail_of, "a-rep1")
            chart = report.chart_latency_percentiles([run])
            self.assertIn("pass a-rep1's, one pass, not folded", chart["note"])
            # A label that measured its own detail says nothing of the kind.
            self.assertIsNone(report.load_run("a-rep1").detail_of)

    def test_each_engines_tail_is_counted_out_of_its_own_requests(self):
        """The caption quoted both engines' tail counts out of the first
        engine's request total."""
        def run(label, times):
            return self.report.Run(label, [], "", True, "h", detail={
                "W4": {"results": {"search": {"full_timings": times}}}})
        a = run("a", [0.001] * 97 + [0.004, 0.005, 0.100])
        b = run("b", [0.001] * 45 + [0.002] * 5)
        note = self.report.chart_latency_distribution([a, b])["note"]
        self.assertIn("a 1 of 100; b 0 of 50 requests.", note)

    def test_a_text_licence_states_its_delta_against_the_oracle(self):
        """`text-differ`'s row has no vector ε, and the page crashed formatting
        one on every BM25 run; its delta is strawmANN against the oracle, which
        the vector sentence ("the two engines' scores differ") does not say."""
        with tempfile.TemporaryDirectory() as tmp:
            conf = {**CONF_T3, "metric": "BM25", "max_delta": 1.038e-6,
                    "epsilon": 1e-5, "epsilon_relative": True, "epsilon_source": "text-t1"}
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], conf_a=conf, conf_b=conf)
            html = report.build(runs, "t")
            self.assertIn("1.038e-06", html)
            self.assertIn("of the f64 oracle", html)
            self.assertNotIn("two engines' scores differ", html)
            # A row without ε renders rather than raising.
            bare = {**conf, "epsilon": None}
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], conf_a=bare, conf_b=bare)
            self.assertIn("tolerance of ?", report.build(runs, "t"))

    def test_the_throughput_chart_draws_a_text_pairs_rows(self):
        """A text corpus runs W15 alone, and the chart's fixed list of vector
        rows drew an empty frame for every BM25 report."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W15", 105), _row("W15-sat", 775)],
                [_row("W15", 80), _row("W15-sat", 537)])
            c = report.chart_throughput(runs, df)
            self.assertIn("W15-sat", c["html"])
            self.assertIn("775", c["html"])
            report, runs, df = self._pair(Path(tmp), [_row("W2", 1)], [_row("W2", 1)])
            self.assertIsNone(report.chart_throughput(runs, df))

    def test_ndcg_is_reported_per_variant_and_only_where_measured(self):
        """W15 on a judged corpus measures nDCG@10 and MRR@10 beside recall;
        both documents show them per variant, and a pair without any shows no
        section at all."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            compare, recall = sys.modules["compare"], sys.modules["recall"]
            self.assertEqual(compare.relevance_block("a", "b"), [])
            self.assertNotIn('id="relevance"', report.build(runs, "t"))
            ds = compare.dataset_of("a")
            for lbl, ndcg in (("a", 0.6886), ("b", 0.6880)):
                p = recall.text_recall_path(lbl)
                p.write_text(json.dumps({"dataset": ds, "variants": {
                    "k1.2-b0.75": {"k1": 1.2, "b": 0.75, "parity": None, "limit": 10,
                                   "recall": 1.0, "semantic": {"ndcg_at_10": ndcg,
                                                               "mrr_at_10": 0.65}}}}))
            md = "\n".join(compare.relevance_block("a", "b"))
            self.assertIn("| W15, W15-sat | k1 1.2, b 0.75 | 0.6886 | 0.6880 | 0.6500 | 0.6500 |", md)
            self.assertNotIn("keyword_0", md, "a variant nobody measured gets no row")
            html = report.build(runs, "t")
            self.assertIn('id="relevance"', html)
            self.assertIn("0.6880", html)

    def test_a_text_page_reads_as_a_text_comparison(self):
        """The BM25 pages of 2026-10-08 read as vector pages: the summary
        refused a ratio the table printed, the licence said "T3 passed", an
        ef paragraph appeared on rows with no ef, W15-upload's `ok` was styled
        a failure, and nothing said Qdrant served BM25 from its write path."""
        import importlib
        import json as _json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = Fixture(root)
            _reload(root)
            report = importlib.reload(self.report)
            conf = {**CONF_T3, "metric": "BM25", "dataset": "scifact", "tier_reached": "T2 tie-aware rank",
                    "licenses_comparative": True, "max_delta": 2e-7, "epsilon": 1e-5,
                    "epsilon_relative": True, "epsilon_source": "text-t1"}
            rows = lambda q: [_row("W15-upload", None, ef=None, collection="bench15"),
                              _row("W15", q, ef=None, collection="bench15"),
                              _row("W15-sat", 10 * q, ef=None, collection="bench15")]
            seg = [{"collection": "bench15", "points_count": 5183, "segments_count": 1,
                    "segments": [{"points": 5183, "indexed": 0, "type": "plain", "appendable": True}]}]
            fx.label("a", rows(4917), good_stamp(), conf, dataset="scifact")
            d = fx.label("b", rows(820), good_stamp(), conf, dataset="scifact", collections=seg)
            meta = _json.loads((d / "run.json").read_text())
            meta["qdrant"] = {"version": "1.19.3-dev"}
            (d / "run.json").write_text(_json.dumps(meta))
            import sys
            for lbl in ("a", "b"):
                sys.modules["recall"].text_recall_path(lbl).write_text(_json.dumps({
                    "dataset": "scifact", "variants": {"k1.2-b0.75": {
                        "k1": 1.2, "b": 0.75, "parity": None, "limit": 10, "recall": 1.0}}}))
            sys.modules["compare"]._RECALL_CACHE.clear()
            runs = [report.load_run("a"), report.load_run("b")]
            self.assertTrue(report.is_text_pair(runs))
            html = report.build(runs, "t")
            self.assertNotIn("No matched-recall ratio", html)
            # 4,917 against 820 on both rows (W15-sat is ten times each): 6.00x.
            self.assertRegex(html, r"serves\s+6\.00x to 6\.00x")
            self.assertIn("T1 (every BM25 score", html)
            self.assertNotIn("T3 passed", html)
            self.assertNotIn("ef is not the same unit", html)
            self.assertIn("served BM25 from its appendable segment, the write-path text index", html)
            self.assertNotIn('<td class="num bad">ok</td>', html)
            # 1014's header read "5183 × unknown" and "Metric unknown", with
            # the vector glossary and the W4-sat paragraph below it.
            self.assertIn("BM25 over a text index", html)
            self.assertNotIn("× unknown", html)
            self.assertNotIn("<code>W4-sat50/70/90</code>", html)
            self.assertNotIn("<dt>ef</dt>", html)
            self.assertNotIn("Storage datatype", html)
            # 1109's BM25 pages still carried vector and writer prose: the W11
            # tiles, T3 and an fp64 search in the glossary, the kernel-width
            # caveat, and `relevance --ef` / `differ --base` to reproduce it.
            for vector_only in ("(W11)", "concurrent-write", "T3 licenses comparing",
                                "exhaustive fp64 search", "kernel width", "--ef 32", "--base "):
                self.assertNotIn(vector_only, html)
            self.assertIn("text-differ", html)
            self.assertIn("text-relevance", html)
            # 1130's pages read `cd conformancecargo run`: the if tag ate the newline.
            self.assertIn("cd conformance\ncargo run --release -- text-relevance", html)
            self.assertIn("conformance.json\n\nuv run", html)
            self.assertIn("T2 (tie-aware rank)", html)
            self.assertTrue(sys.modules["compare"].text_index_note("a", "b").startswith(
                "**Which Qdrant text index.** b served BM25 from its appendable segment"))
            # A vector pair is untouched: its licence still speaks of T3.
            report, vruns, _df = self._pair(root, [_row("W3", 4000)], [_row("W3", 2000)])
            self.assertFalse(report.is_text_pair(vruns))
            vhtml = report.build(vruns, "t")
            self.assertIn("cd conformance\ncargo run --release -- relevance", vhtml)
            self.assertIn("T3", report.licence_of(vruns)["detail"])

    def test_an_unlicensed_text_pair_states_no_equal_results_ratio(self):
        """A BM25 pair whose T1/T2 failed printed "serves N.NNx ... at equal
        results: every row's top 10 matches the f64 BM25 oracle" under the
        banner saying they did not, because the text branch returned before
        the licence and STALE checks."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for conf, stamp_b in ((CONF_T1_FAILED, None), (CONF_T3, good_stamp(queries=1))):
                d = Path(tempfile.mkdtemp(dir=root))
                fx = Fixture(d)
                _reload(d)
                report = importlib.reload(self.report)
                rows = lambda q: [_row("W15", q, ef=None, collection="bench15")]
                fx.label("a", rows(4917), good_stamp(), conf, dataset="scifact")
                fx.label("b", rows(820), stamp_b or good_stamp(), conf, dataset="scifact")
                runs = [report.load_run("a"), report.load_run("b")]
                self.assertTrue(report.is_text_pair(runs))
                summ = report.summary(runs, report.frame(runs))
                self.assertNotIn("text", summ)
                self.assertTrue(summ["matched_refusal"])
                self.assertNotIn("matches the f64 BM25 oracle", report.build(runs, "t"))

    def test_licence_carries_the_delta_behind_the_tier(self):
        """§8.9 lists max|Δscore| and p99|Δscore| as row fields. They were
        measured and then rendered into T1's prose, so the page carried the
        verdict and not the number behind it."""
        with tempfile.TemporaryDirectory() as tmp:
            conf = {**CONF_T3, "max_delta": 1.5e-6, "p99_delta": 2.0e-7,
                    "epsilon": 9.5e-7, "epsilon_relative": False}
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], conf_a=conf, conf_b=conf)
            lic = report.licence_of(runs)
            self.assertEqual(lic["delta"]["max"], 1.5e-6)
            self.assertEqual(lic["delta"]["p99"], 2.0e-7)
            self.assertFalse(lic["delta_missing"])
            html = report.build(runs, "t")
            self.assertIn("1.500e-06", html)
            # `epsilon_relative` is a bool saying which kind of tolerance ε is,
            # not a second ε. Formatted as a number it printed `True` as
            # `1.000e+00`, so the page claimed a 100% tolerance.
            self.assertEqual(lic["delta"]["kind"], "absolute")
            self.assertRegex(html, r"absolute \u03b5 of\s+9\.500e-07")
            self.assertNotIn("1.000e+00", html)
            rel = {**conf, "epsilon_relative": True}
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], conf_a=rel, conf_b=rel)
            self.assertEqual(report.licence_of(runs)["delta"]["kind"], "relative")
            # A differ run from before the fields existed says so; it does not
            # show a blank, and it does not show a zero.
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)])
            lic = report.licence_of(runs)
            self.assertIsNone(lic["delta"])
            self.assertTrue(lic["delta_missing"])
            self.assertIn("predates its structured fields", report.build(runs, "t"))
            # No conformance row at all is a third state, and not this one.
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], conf_a={}, conf_b={})
            self.assertFalse(report.licence_of(runs)["delta_missing"])

    def test_the_recall_table_says_what_the_builds_disagreed_by(self):
        """Two engines 0.0001 apart at the top of the frontier, one of them
        0.0028 apart from itself across two builds of the same collection. The
        table printed the folded recall alone, which states a draw as a
        property of the engine."""
        report = self.report

        def run(label, spread):
            pts = [{"ef": 512, "recall_at_1": 0.999, "recall_at_10": 0.998,
                    "recall_at_10_ci95_low": 0.9955, "recall_at_10_ci95_high": 0.9998,
                    "mean_relative_distance_error": 1e-5,
                    "rep_spread": spread, "reps": 3}]
            return report.Run(label, [], "", True, "h",
                              recall={"points": pts, "queries": 10000,
                                      "limit": 10, "epsilon": 1e-7})

        html = report.recall_table([run("strawmann", 0.0028), run("qdrant", 0.00007)])
        # On hover, beside the figure it qualifies.
        self.assertIn('title="95% CI [0.9955, 0.9998]; ±0.0014 over 3 builds"', html)
        self.assertIn("at ef=512 spread by: strawmann 0.00280; qdrant 0.00007", html)
        # The asymmetry is the finding, and it is only claimed when it is one.
        self.assertIn("40x as much", html)
        even = report.recall_table([run("a", 0.001), run("b", 0.0009)])
        self.assertIn("independent builds", even)
        self.assertNotIn("as much as", even)
        # A single-pass run has nothing to say here and says nothing.
        one = report.Run("solo", [], "", True, "h", recall={
            "points": [{"ef": 512, "recall_at_10": 0.998}], "queries": 10000})
        self.assertNotIn("independent builds", report.recall_table([one]))
        self.assertNotIn("over 0 builds", report.recall_table([one]))
        self.assertNotIn("title=", report.recall_table([one]))

    def test_the_fold_medians_every_measured_column_not_just_throughput(self):
        """`fold` copies pass 1 wholesale and medians only what `NUMERIC` names.

        That list was hand-kept and had fallen behind every counter added since
        it was written: the scheduler columns (`ctx_switches_voluntary` among
        them), all six PSI figures, the anon/file resident split and every
        hardware counter were absent. A `--reps 3` row would have carried pass
        one's IPC, DRAM traffic and stall time beside a median qps, with
        `reps: 3` on the row saying all of it was folded — the same shape as
        the recall bug in the test below, in the same function, one field set
        over.

        So the list is built from the modules that produce the fields, and this
        asserts the property rather than the list: anything a row carries as a
        measured number is medianed, and the strings that describe the capture
        are not.
        """
        import importlib
        agg = importlib.import_module("aggregate")
        procstat = importlib.import_module("procstat")
        perfstat = importlib.import_module("perfstat")

        measured = {
            "qps": 100.0, "perf_cycles": 1e9, "perf_instructions": 2e9,
            "perf_dram_fills": 1e6, "perf_dtlb_walks": 5e5,
            "psi_io_full_s": 0.01, "psi_mem_some_s": 0.02,
            "rss_anon_bytes": 100, "rss_peak_bytes": 200,
            "ctx_switches_voluntary": 10.0, "blkio_delay_s": 0.5,
            "runqueue_wait_s": 0.25,
        }

        def row(mult):
            r = {"id": "W3", "status": "ok", "latency": {},
                 "perf_set": "default", "psi_scope": "engine", "io_source": "proc"}
            r.update({k: v * mult for k, v in measured.items()})
            return r

        rows, _rsd, _notes = agg.fold([[row(1)], [row(2)], [row(3)]])
        got = rows[0]
        for key, base in measured.items():
            self.assertAlmostEqual(
                got[key], base * 2, places=6,
                msg=f"{key} was not medianed across the passes")
        # What describes the capture rather than the measurement stays put.
        self.assertEqual(got["perf_set"], "default")
        self.assertEqual(got["psi_scope"], "engine")
        self.assertEqual(got["reps"], 3)

        # No module's columns may be sitting on the configuration list, which
        # is the only way one of them now escapes the fold.
        for name, fields in (("procstat.SCHED_FIELDS", procstat.SCHED_FIELDS),
                             ("procstat.PSI_FIELDS", procstat.PSI_FIELDS),
                             ("procstat.RSS_FIELDS", procstat.RSS_FIELDS),
                             ("perfstat.PERF_FIELDS", perfstat.PERF_FIELDS)):
            escaped = [f for f in fields if f in agg.CONFIG_NUMERIC]
            self.assertEqual(escaped, [], f"{name} would not be folded: {escaped}")

    def test_the_fold_keeps_a_row_the_passes_agree_is_not_ok(self):
        """The status rule is agreement, and the statuses are `Status` values.

        W12 is `Status.not_applicable` on strawmANN in every pass and must
        still fold, or the report loses its "declined, not implemented" note.
        The first version of this test spelled the statuses `"declined"` and
        `"failed"` -- neither is a `Status` value ("declined" is note text
        derived from `n/a`), so it pinned strings no row carries and would have
        gone green through a change that dropped `n/a` from the fold.
        """
        import importlib
        agg = importlib.import_module("aggregate")
        workloads = importlib.import_module("workloads")

        def row(status, qps=None, detail=""):
            # A fresh dict per pass: `[row(...)] * 3` shares one object, so a
            # fold that took pass 3 instead of pass 1 would not be caught.
            return {"id": "W12", "status": status, "latency": {},
                    "qps": qps, "seconds": 10.0, "detail": detail}

        # Agreed non-ok: folded, still says what it was, and medians the
        # numeric column it carries.
        rows, _rsd, notes = agg.fold(
            [[row(workloads.Status.not_applicable, 5.0)] for _ in range(3)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], workloads.Status.not_applicable)
        self.assertEqual((rows[0]["reps"], rows[0]["seconds"]), (3, 10.0))
        self.assertEqual(notes, [])

        # Statuses that disagree are refused even when none of them is `ok` --
        # `n/a`, `FAILED`, `FAILED` used to fold into a clean-looking declined
        # row, because the check only fired when some pass was `ok`.
        rows, _rsd, notes = agg.fold([[row(workloads.Status.not_applicable)],
                                      [row(workloads.Status.failed)],
                                      [row(workloads.Status.failed)]])
        self.assertEqual(rows, [])
        self.assertTrue(any("statuses disagree" in n for n in notes), notes)

        # Two ok and one not is not two thirds of a measurement.
        rows, _rsd, notes = agg.fold([[row(workloads.Status.ok, 100.0)],
                                      [row(workloads.Status.ok, 102.0)],
                                      [row(workloads.Status.failed)]])
        self.assertEqual(rows, [])
        self.assertTrue(any("statuses disagree" in n for n in notes), notes)

        # A row missing from a pass gets its own refusal, not a median over
        # the passes that happened to have it.
        rows, _rsd, notes = agg.fold([[row(workloads.Status.ok, 100.0)],
                                      [row(workloads.Status.ok, 101.0)], []])
        self.assertEqual(rows, [])
        self.assertTrue(any("measured in 2 of 3 passes" in n for n in notes), notes)

    def test_a_column_only_one_pass_measured_is_not_published_as_a_median(self):
        """The column-level form of the refusal above.

        `_median` keeps only numbers, so a counter the scheduler sampler
        produced in one pass of three was medianed over that single value and
        published on a row stamped `reps: 3` — `qd-dbp100k-perf`'s W8-upload
        `ctx_switches_voluntary` is a shipped example. A reader had nothing to
        tell it apart from a three-pass median.
        """
        import importlib
        agg = importlib.import_module("aggregate")
        workloads = importlib.import_module("workloads")

        def row(**extra):
            r = {"id": "W2", "status": workloads.Status.ok, "latency": {},
                 "qps": 100.0}
            r.update(extra)
            return r

        rows, _rsd, notes = agg.fold([[row(ctx_switches_voluntary=2729.0)],
                                      [row()], [row()]])
        self.assertIsNone(rows[0]["ctx_switches_voluntary"])
        self.assertTrue(any("ctx_switches_voluntary measured in 1 of 3" in n
                            for n in notes), notes)
        # The column every pass did measure is unaffected.
        self.assertEqual(rows[0]["qps"], 100.0)

    def test_a_latency_percentile_one_pass_measured_is_not_published_either(self):
        """The same refusal, one field set over, where it was missing.

        The column loop refuses a partial column and says so; `latency` is a
        nested dict and went through a bare `_median` that drops non-numbers,
        so a percentile only one pass carried was published as that pass's raw
        value on a row stamped `reps: 3`. The percentiles are what the
        comparison tables print beside the throughput ratio, so an unmarked
        pass-1 p95 there is exactly the shipped `ctx_switches_voluntary` bug
        in the field a reader is most likely to quote.
        """
        import importlib
        agg = importlib.import_module("aggregate")
        workloads = importlib.import_module("workloads")

        def row(mult, **lat):
            base = {"p50": 1.0 * mult}
            base.update(lat)
            return {"id": "W6", "status": workloads.Status.ok,
                    "qps": 100.0 * mult, "latency": base}

        rows, _rsd, notes = agg.fold([[row(1, p95=9.0)], [row(2)], [row(3)]])
        self.assertIsNone(rows[0]["latency"]["p95"])
        self.assertTrue(any("latency p95 measured in 1 of 3" in n
                            for n in notes), notes)
        # The percentile every pass did measure is still medianed.
        self.assertEqual(rows[0]["latency"]["p50"], 2.0)

    def test_the_fold_medians_workloads_own_columns_too(self):
        """The half of the old list that no module could derive, and that drifted.

        `NUMERIC` was built from `procstat` and `perfstat` precisely so their
        columns could not fall out of it. `workloads.py`'s own were hand-typed
        in `_BASE_NUMERIC`, and by a folded row carried pass one's
        `seconds`, `warmup_s`, `load_start`, `load_end`, `qps_bfb_median` and
        every one of W11's write-overlap figures — 87 values in a 32-row label
        — beside a median qps, with `reps: 3` saying otherwise. The published
        W11 note read "write overlap 18.8%, append 21,117 points/s" from one
        pass next to a throughput folded from three.

        Asserted as the property: a column is folded because it was measured.
        """
        import importlib
        agg = importlib.import_module("aggregate")
        measured = {"seconds": 10.0, "warmup_s": 0.5, "load_start": 4.0,
                    "load_end": 6.0, "qps_bfb_median": 900.0,
                    "background_pps": 1000.0, "background_s": 2.0,
                    "overlap_s": 2.5, "write_overlap_pct": 12.0,
                    "engine_settle_s": 3.0, "engine_settle_cores": 0.02}

        def row(mult):
            r = {"id": "W11", "status": "ok", "latency": {},
                 # Configuration: shared by the passes, so pass 1's is right.
                 "ef": 128, "n_requested": 50_000, "rps_target": 5000.0,
                 # A flag is not a number to take the median of.
                 "recall_joinable": mult == 1}
            r.update({k: v * mult for k, v in measured.items()})
            return r

        rows, _rsd, notes = agg.fold([[row(1)], [row(2)], [row(3)]])
        got = rows[0]
        for key, base in measured.items():
            self.assertAlmostEqual(got[key], base * 2, places=6,
                                   msg=f"{key} was not medianed across the passes")
        self.assertEqual((got["ef"], got["n_requested"], got["rps_target"]),
                         (128, 50_000, 5000.0))
        self.assertIs(got["recall_joinable"], True)
        self.assertEqual(notes, [])

        # A "configuration" that moved between passes is reported, not folded
        # away: the passes did not share it, which is the interesting part.
        a, b = row(1), row(1)
        b["ef"] = 256
        _rows, _r, notes = agg.fold([[a], [b], [row(1)]])
        self.assertTrue(any("ef differs between passes" in n for n in notes), notes)

    def test_a_search_that_ends_on_the_clock_medians_its_query_count(self):
        """W11's search stops a quarter of the append past its end (973ade1),
        so how many queries it completed is measured, like its qps: sift1m
        1007's fold warned on 1,418,137 / 1,420,378 / 1,453,827 and kept pass 1's."""
        import importlib
        agg = importlib.import_module("aggregate")

        def row(n, basis="write-window", requested=100_000_000):
            return {"id": "W11", "status": "ok", "latency": {}, "qps": 1.0,
                    "qps_basis": basis, "n_requested": requested, "n_queries": n}

        rows, _rsd, notes = agg.fold([[row(670_395)], [row(679_233)], [row(679_463)]])
        self.assertEqual(rows[0]["n_queries"], 679_233)
        self.assertFalse(any("n_queries differs" in n for n in notes), notes)
        # The request is still a setting.
        _rows, _r, notes = agg.fold([[row(1)], [row(1, requested=5)], [row(1)]])
        self.assertTrue(any("n_requested differs" in n for n in notes), notes)
        # And a row sized by count keeps its count as configuration.
        _rows, _r, notes = agg.fold([[row(50_000, "", 50_000)], [row(100_000, "", 50_000)],
                                     [row(50_000, "", 50_000)]])
        self.assertTrue(any("n_queries differs" in n for n in notes), notes)

    def test_the_clock_stop_is_read_from_the_row_not_its_qps_basis(self):
        """`qps_basis` read `write-window` on count-bounded W11 rows from
        10a274a on, and `""` on a clock-bounded pass whose writer never
        overlapped; neither says how the search ended."""
        import importlib
        agg = importlib.import_module("aggregate")
        clock = {"search_stop": "clock"}
        self.assertTrue(agg.ended_on_the_clock({**clock, "qps_basis": ""}))
        self.assertFalse(agg.ended_on_the_clock(
            {"search_stop": "", "qps_basis": "write-window", "n_requested": 572_856}))
        # Recorded before the field: the clock mode's request is the tell.
        self.assertTrue(agg.ended_on_the_clock({"n_requested": agg.W11_SEARCH_N}))
        # `""` is the row saying its `-n` ended it, not a row without the field.
        self.assertFalse(agg.ended_on_the_clock(
            {"search_stop": "", "n_requested": agg.W11_SEARCH_N}))
        self.assertFalse(agg.ended_on_the_clock(
            {"qps_basis": "write-window", "n_requested": 572_856}))

        def row(n, **k):
            return {"id": "W11", "status": "ok", "latency": {}, "qps": 1.0,
                    "n_requested": agg.W11_SEARCH_N, "n_queries": n, **k}
        # A pass whose writer never overlapped no longer turns the count back
        # into configuration.
        rows, _r, notes = agg.fold([[row(5, **clock)], [row(7, qps_basis="", **clock)],
                                    [row(9, **clock)]])
        self.assertEqual(rows[0]["n_queries"], 7)
        self.assertFalse(any("n_queries differs" in n for n in notes), notes)

    def test_passes_that_disagree_on_acorn_are_said_to(self):
        """`acorn` is the W12 rows' recall join key, and a bool escaped the
        numeric configuration check, so pass 1's was kept without a word."""
        import importlib
        agg = importlib.import_module("aggregate")

        def row(**k):
            return {"id": "W12-sel10", "status": "ok", "latency": {}, "qps": 1.0, **k}
        _rows, _r, notes = agg.fold([[row(acorn=True)], [row(acorn=False)],
                                     [row(acorn=True)]])
        self.assertTrue(any("acorn differs between passes" in n for n in notes), notes)
        _rows, _r, notes = agg.fold([[row(acorn=True, search_stop="")]] * 3)
        self.assertEqual(notes, [])

    def test_a_sweep_folded_across_acorn_settings_is_not_written(self):
        """One pass without ACORN (0.09) and two with it (0.96) medianed to
        0.96 under pass 1's `acorn`, so the join checked the wrong flag."""
        import importlib
        agg = importlib.import_module("aggregate")
        name = "recall.laion-small-clip.bench12.sel10.json"
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(agg, "ROOT", Path(tmp)), \
                mock.patch.object(agg.recall_mod, "ROOT", Path(tmp)):
            res = Path(tmp) / "bench/results"
            for rep, acorn, rec in (("r1", None, 0.09), ("r2", True, 0.96), ("r3", True, 0.96)):
                (res / rep).mkdir(parents=True)
                doc = {"collection": "bench12", "grade": "sel10",
                       "points": [{"ef": 32, "recall_at_10": rec}]}
                if acorn is not None:
                    doc["acorn"] = acorn
                (res / rep / name).write_text(json.dumps(doc))
            dest = res / "folded"
            dest.mkdir()
            (dest / name).write_text("{}")  # an earlier fold's
            notes: list[str] = []
            agg.fold_recall(dest, ["r1", "r2", "r3"], notes)
            self.assertFalse((dest / name).exists())
            self.assertTrue(any("with and without ACORN" in n and "r1 off" in n
                                for n in notes), notes)
            # Passes that agree still fold.
            (res / "r1" / name).write_text((res / "r2" / name).read_text())
            notes = []
            agg.fold_recall(dest, ["r1", "r2", "r3"], notes)
            self.assertTrue(json.loads((dest / name).read_text())["acorn"])
            # strawmANN ignores ACORN, so its passes measured one search either
            # way and fold as the join would read them.
            (res / "r1" / name).write_text(json.dumps(
                {"collection": "bench12", "grade": "sel10",
                 "points": [{"ef": 32, "recall_at_10": 0.97}]}))
            for rep in ("r1", "r2", "r3"):
                (res / rep / "run.json").write_text(json.dumps({"engine_comm": "strawmann"}))
            notes = []
            agg.fold_recall(dest, ["r1", "r2", "r3"], notes)
            self.assertTrue((dest / name).exists())
            self.assertFalse(any("ACORN" in n for n in notes), notes)

    def test_the_fold_medians_recall_too_and_keeps_the_build_spread(self):
        """`rows.json` carried the median qps of three passes while the recall
        sweeps were pass 1's, copied verbatim -- so the matched-recall table
        paired one build's recall with three builds' throughput. On strawmANN
        those are not interchangeable: two builds of the same collection with
        the same parameters measured 0.99957 and 0.99678 at ef 512, and mean
        relative distance errors a factor of 44 apart."""
        import importlib
        agg = importlib.import_module("aggregate")

        def sweep(r10, ci, mrde):
            return {"label": "x", "collection": "bench2", "queries": 10000,
                    "points": [{"ef": 512, "recall_at_1": r10, "recall_at_10": r10,
                                "recall_at_10_ci95_low": ci[0],
                                "recall_at_10_ci95_high": ci[1],
                                "mean_relative_distance_error": mrde}]}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old, agg.ROOT = agg.ROOT, root
            try:
                vals = [(0.99957, (0.99893, 0.99983), 8.61e-06),
                        (0.99678, (0.99546, 0.99772), 3.83e-04),
                        (0.99800, (0.99700, 0.99880), 9.00e-05)]
                for i, v in enumerate(vals, 1):
                    d = root / "bench/results" / f"r{i}"
                    d.mkdir(parents=True)
                    (d / "recall.sift1m.bench2.json").write_text(json.dumps(sweep(*v)))
                dest = root / "folded"
                dest.mkdir()
                notes = []
                agg.fold_recall(dest, ["r1", "r2", "r3"], notes)
                got = json.loads((dest / "recall.sift1m.bench2.json").read_text())
                pt = got["points"][0]
                # Median of the point estimates, not the first pass's.
                self.assertAlmostEqual(pt["recall_at_10"], 0.99800)
                self.assertAlmostEqual(pt["mean_relative_distance_error"], 9.00e-05)
                # The interval is the union of the passes', so it cannot come
                # out narrower than the values it was folded from.
                self.assertAlmostEqual(pt["recall_at_10_ci95_low"], 0.99546)
                self.assertAlmostEqual(pt["recall_at_10_ci95_high"], 0.99983)
                self.assertLessEqual(pt["recall_at_10_ci95_low"], min(v[0] for v in vals))
                self.assertGreaterEqual(pt["recall_at_10_ci95_high"], max(v[0] for v in vals))
                # The build variance is kept rather than folded away.
                self.assertAlmostEqual(pt["rep_spread"], 0.99957 - 0.99678)
                self.assertEqual(pt["reps"], 3)
                self.assertEqual(got["rep_labels"], ["r1", "r2", "r3"])
                self.assertEqual(notes, [])

                # A sweep one pass did not run is medianed over the rest, and
                # said so: a missing sweep is not a zero.
                (root / "bench/results/r3/recall.sift1m.bench6.json").write_text(
                    json.dumps(sweep(0.9, (0.89, 0.91), 1e-3)))
                notes = []
                agg.fold_recall(dest, ["r1", "r2", "r3"], notes)
                self.assertIn("present in 1 of 3 passes", notes[0])
            finally:
                agg.ROOT = old

    def test_aggregate_medians_and_refuses_partial_rows(self):
        """§7.4: "median of medians and the spread". A median so one unlucky
        pass moves nothing, and a refusal where the passes disagree about
        whether the row worked at all."""
        import importlib
        agg = importlib.import_module("aggregate")

        def row(wid, qps, status="ok", **extra):
            lat = {"client_p50_us": 1000.0 / qps} if qps else {}
            return {"id": wid, "status": status, "qps": qps, "latency": lat, **extra}

        # One wild pass must not move the answer: median of 1000/1100/9000.
        # Outlier in the middle pass, not the last: this asserts the median
        # resists it, and an outlier arriving last would also be a monotone
        # sequence, which `_rep_drift` reports separately (and rightly — a
        # spread that large is not a noise band). Kept apart so each test says
        # one thing.
        rows, rsd, notes = agg.fold([[row("W3", 1000.0)], [row("W3", 9000.0)],
                                     [row("W3", 1100.0)]])
        self.assertEqual(rows[0]["qps"], 1100.0)
        self.assertEqual(rows[0]["reps"], 3)
        self.assertGreater(rsd["W3"], 1.0)      # the spread reports the outlier
        self.assertEqual(notes, [])

        # ok twice, failed once: not two thirds of a measurement.
        rows, _, notes = agg.fold([[row("W3", 1000.0)], [row("W3", 1100.0)],
                                   [row("W3", None, status="FAILED")]])
        self.assertEqual(rows, [])
        # The refusal is now stated as disagreement rather than as a count of
        # `ok`s, because the count-based form only fired when some pass was
        # `ok` — three passes that all failed differently slipped through it.
        self.assertIn("statuses disagree", notes[0])
        self.assertIn("FAILED", notes[0])

        # Present in only some passes: also refused, and named.
        rows, _, notes = agg.fold([[row("W3", 1000.0)], [row("W3", 1100.0)], []])
        self.assertEqual(rows, [])
        self.assertIn("measured in 2 of 3 passes", notes[0])

        # Two passes give a difference, not a standard deviation.
        rows, rsd, _ = agg.fold([[row("W3", 1000.0)], [row("W3", 1100.0)]])
        self.assertEqual(rows[0]["qps"], 1050.0)
        self.assertEqual(rsd, {})
        self.assertNotIn("rep_rsd", rows[0])

        # Contamination in any pass is carried, named by pass.
        rows, _, _ = agg.fold([[row("W3", 1000.0)],
                               [row("W3", 1100.0, foreign="zig(99%)")],
                               [row("W3", 1050.0)]])
        self.assertIn("pass 2: zig(99%)", rows[0]["foreign"])
