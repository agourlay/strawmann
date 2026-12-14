#!/usr/bin/env python3
"""Unit tests: the rendered report: its tables, charts and file name."""

from __future__ import annotations

import calendar
import contextlib
import html
import importlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import CONF_T1_FAILED, CONF_T2, CONF_T3, Fixture, _reload, _row, _sweep, good_stamp

from workloads import stamp_hash


class ReportCase(unittest.TestCase):
    """A case that needs `report`: skipped outside the uv project, which alone
    has jinja2, pandas and plotly; `cls.report` is the module."""

    @classmethod
    def setUpClass(cls):
        try:
            # Imported to find out whether they are installed, not to use
            # them: this suite skips rather than fails outside the uv project.
            import jinja2  # noqa: F401
            import pandas  # noqa: F401
            import plotly  # noqa: F401
        except ImportError as e:  # the uv project only
            raise unittest.SkipTest(
                "report.py needs the uv project (jinja2/pandas/plotly)") from e
        cls.report = importlib.import_module("report")


class TemplateLinkTests(unittest.TestCase):
    def test_every_doc_the_template_cites_exists(self):
        """The page cited docs/bugs.md for months after b524324 deleted it."""
        root = Path(__file__).resolve().parents[2]
        text = (root / "bench/harness/templates/report.html.j2").read_text()
        for doc in set(re.findall(r"docs/[\w./-]+\.md", text)):
            self.assertTrue((root / doc).exists(), doc)


class LogAxisTests(unittest.TestCase):
    def test_every_log_axis_says_so_and_ef_is_named_once(self):
        """The appendix promises every log axis says so on its title; the ef
        sweep's two log axes and the quantization chart's did not, and ef was
        "candidate list size" on one chart and "search breadth" on another."""
        src = (Path(__file__).resolve().parent / "report_charts.py").read_text()
        self.assertNotIn("search breadth", src)
        self.assertNotIn('"ef (candidate list size)"', src)
        self.assertNotIn("(log)", src)
        for fn in re.split(r"\ndef ", src)[1:]:
            if 'type="log"' in fn and "_dumbbell" not in fn.split("(", 1)[0]:
                self.assertRegex(fn, r"log scale|EF_AXIS", fn.split("(", 1)[0])


class TableWrapTests(unittest.TestCase):
    def test_every_table_the_report_builds_scrolls_in_a_tablewrap(self):
        """`relevance_table` was the one built bare, so it overflowed the page."""
        here = Path(__file__).resolve().parent
        for mod in ("report.py", "report_charts.py", "report_counters.py"):
            src = (here / mod).read_text()
            for m in re.finditer(r"<table[ >]", src):
                before = src[max(0, m.start() - 40):m.start()]
                self.assertIn("tablewrap", before, f"{mod}: {src[m.start():m.start() + 60]}")


class CodeSpanTests(ReportCase):
    def test_backticks_in_text_become_code_and_nowhere_else(self):
        """18 raw markdown backticks reached the sift1m page."""
        cs = self.report.code_spans
        self.assertEqual(cs("<p>the `pool` policy</p>"), "<p>the <code>pool</code> policy</p>")
        self.assertEqual(cs('<td title="a `b` c">x</td>'), '<td title="a `b` c">x</td>')
        self.assertEqual(cs("<pre>`a` b</pre><p>`c`</p>"), "<pre>`a` b</pre><p><code>c</code></p>")
        self.assertEqual(cs("<style>/* `x` */</style>"), "<style>/* `x` */</style>")


class VerdictKindTests(ReportCase):
    def test_a_verdict_carries_its_kind(self):
        """Callers matched the verdict's wording by prefix."""
        v, K = self.report.ratio_verdict, self.report.VerdictKind
        self.assertEqual(v("W3", None, {}).kind, K.none)
        self.assertEqual(v("W3", 1.5, {}).kind, K.no_floor)
        self.assertEqual(v("W3", 2.0, {"W3": 0.01}, 3).kind, K.clears)
        self.assertEqual(v("W3", 1.01, {"W3": 0.03}, 3).kind, K.inconclusive)
        self.assertTrue(v("W3", 1.01, {"W3": 0.03}, 3).undecided)
        self.assertTrue(v("W3", 1.01, {"W3": 0.03}, 3).startswith("inconclusive"))


class ContrastTests(unittest.TestCase):
    """The page's text colours against its cards, in both themes."""

    @staticmethod
    def _contrast(a: str, b: str) -> float:
        def lum(h: str) -> float:
            h = h.lstrip("#")
            if len(h) == 3:
                h = "".join(c * 2 for c in h)
            def ch(c: float) -> float:
                return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
            r, g, b_ = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
            return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b_)
        x, y = sorted((lum(a), lum(b)), reverse=True)
        return (x + 0.05) / (y + 0.05)

    def test_text_colours_meet_wcag_aa_in_both_themes(self):
        """--ok was 3.2:1 on white on every win, the amber 2.0:1, and dark
        mode never overrode --ok or --bad."""
        css = (Path(__file__).resolve().parent / "templates/report.css").read_text()
        light = dict(re.findall(r"--([a-z]+):(#[0-9A-Fa-f]{3,6})", css.split("@media", 1)[0]))
        dark_block = css.split(":root[data-theme=dark]{", 1)[1].split("}", 1)[0]
        dark = {**light, **dict(re.findall(r"--([a-z]+):(#[0-9A-Fa-f]{3,6})", dark_block))}
        for theme in (light, dark):
            for fg in ("ink", "muted", "ok", "bad", "warn", "link"):
                for bg in ("bg", "card"):
                    self.assertGreaterEqual(self._contrast(theme[fg], theme[bg]), 4.5,
                                            (fg, bg, theme[fg], theme[bg]))
        self.assertIn(".up::before{content:", css)
        self.assertIn(".down::before{content:", css)


class ReportHostTests(ReportCase):
    """report.py: one machine is one Host card; the page opens with its bandwidth."""

    ENV = ("§7.1 host discipline:\n  ok   CPU X (24 logical)\n  FAIL governor=powersave\n"
           "       a scaling governor makes throughput depend on how warm the run is\n"
           "  ok   thp=madvise\n  ok   machine is quiescent (load {load} over 24 cores)\n"
           "{busy}\nenvironment hash: {h}\n(every result row carries this)\n\n"
           "1 check(s) failed. §7.1: this script refuses to run if any check fails.\n"
           "for development. A run made with --lax MUST NOT produce published numbers.\n")

    def _run(self, label, load, busy, h, bw=None):
        env = self.ENV.format(load=load, busy=busy, h=h)
        meta = {"host": {"hostname": "box", "cpu": "CPU X",
                         "memory_bandwidth": bw}}
        return self.report.Run(label, [], env, False, h, meta=meta)

    def test_static_checks_exclude_the_moment_and_the_advice(self):
        r = self._run("a", 1.5, "       busy: rustc(100%)", "aaaa")
        texts = [c.text for c in r.static_checks]
        self.assertIn("CPU X (24 logical)", texts)
        self.assertIn("governor=powersave", texts)
        self.assertNotIn("machine is quiescent (load 1.5 over 24 cores)", texts)
        self.assertFalse(any("MUST NOT" in t or "--lax" in t for t in texts))
        self.assertEqual([c.text for c in r.moment_checks],
                         ["machine is quiescent (load 1.5 over 24 cores)", "busy: rustc(100%)"])

    def test_same_host_despite_differing_hashes_and_load(self):
        a = self._run("a", 1.5, "", "aaaa")
        b = self._run("b", 1.8, "       busy: rustc(100%)", "bbbb")
        self.assertTrue(self.report.same_host([a, b]))
        # A different static check is a different machine (or state).
        c = self._run("c", 1.8, "", "cccc")
        c.env = c.env.replace("thp=madvise", "thp=never")
        self.assertFalse(self.report.same_host([a, c]))

    def test_bandwidth_said_once_and_prefers_startup(self):
        probe = {"aggregate_gbps": 70.0, "threads": 24, "single_core_gbps": 39.0,
                 "single_core_pct_of_bus": 55, "source": "strawmann --probe at run start",
                 "measured_at": "t1"}
        boot = dict(probe, aggregate_gbps=72.0, source="strawmann startup banner",
                    measured_at="t0")
        a = self._run("a", 1.5, "", "aaaa", bw=probe)
        b = self._run("b", 1.8, "", "bbbb", bw=boot)
        out = self.report.bandwidth_of([a, b])
        self.assertEqual(out["aggregate_gbps"], 72.0)
        self.assertIn("startup banner", out["source"])
        self.assertIn("agrees within 10%", out["source"])
        # Disagreement past 10% shows both rather than picking one.
        b.meta["host"]["memory_bandwidth"] = dict(boot, aggregate_gbps=40.0)
        out = self.report.bandwidth_of([a, b])
        self.assertIn("a:", out["text"])
        self.assertIn("b:", out["text"])
        # Nothing recorded is said as such.
        self.assertIsNone(self.report.bandwidth_of([self._run("z", 1, "", "z")])["aggregate_gbps"])


    NOT_QUIESCENT = ("§7.1 host discipline:\n  ok   CPU X (24 logical)\n  FAIL governor=powersave\n"
                     "       a scaling governor makes throughput depend on how warm the run is\n"
                     "  ok   thp=madvise\n  FAIL machine is NOT quiescent: load 30.0 over 24 cores "
                     "(125% per core)\n       numbers taken now are not comparable to numbers taken idle,\n"
                     "       and the difference is invisible in the results.\n"
                     "       busy: llama-server(1008%)\nenvironment hash: dddd\n")

    def test_not_quiescent_is_the_moment_not_the_machine(self):
        meta = {"host": {"hostname": "box", "cpu": "CPU X", "memory_bandwidth": None}}
        busy = self.report.Run("d", [], self.NOT_QUIESCENT, False, "dddd", meta=meta)
        texts = [c.text for c in busy.static_checks]
        self.assertNotIn("machine is NOT quiescent: load 30.0 over 24 cores (125% per core)", texts)
        self.assertFalse(any("busy:" in t or "not comparable" in t for t in texts))
        self.assertEqual(next(c.kind for c in busy.moment_checks), "fail")
        self.assertIn("busy: llama-server(1008%)", [c.text for c in busy.moment_checks])
        # A quiescent run and a NOT-quiescent run of the same box are one host.
        idle = self._run("a", 1.5, "", "aaaa")
        self.assertTrue(self.report.same_host([idle, busy]))

    def _pair(self, tmp: Path, a_rows, b_rows, stamp_a=None, stamp_b=None,
              conf_a=CONF_T3, conf_b=CONF_T3, sw_a=None, sw_b=None,
              colls=None):
        tmp = Path(tempfile.mkdtemp(dir=tmp))   # a fresh root per pair
        fx = Fixture(tmp)
        mods = _reload(tmp)
        report = importlib.reload(self.report)
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        fx.label("a", a_rows, stamp_a or good_stamp(), conf_a,
                 sw if sw_a is None else sw_a, collections=colls)
        fx.label("b", b_rows, stamp_b or good_stamp(), conf_b,
                 sw if sw_b is None else sw_b, collections=colls)
        mods["compare"]._RECALL_CACHE.clear()
        runs = [report.load_run("a"), report.load_run("b")]
        return report, runs, report.frame(runs)

    @staticmethod
    def _section(html: str, wid: str) -> str:
        return html.split(f'id="wl-{wid}"', 1)[1].split("</section>", 1)[0]

    def test_no_ratio_of_totals_over_unequal_queries_or_of_a_floored_wait(self):
        """FiQA's W15-b0 read `cpu 0.78x` with 100,000 queries against 50,000,
        and Quora printed `6.34x` against a time to Green at bfb's floor."""
        def cpu_row(cell: str, sec: str) -> str:
            return sec.split(f">{cell}</td>", 1)[1].split("</tr>", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W3", 4000, n_queries=100000, cpu_user_s=29.1),
                 _row("W5", 800, n_queries=50000, cpu_user_s=20.0),
                 _row("W2", None, index_wait_s=3.0, time_to_green_floored=True)],
                [_row("W3", 2000, n_queries=50000, cpu_user_s=22.5),
                 _row("W5", 400, n_queries=50000, cpu_user_s=10.0),
                 _row("W2", None, index_wait_s=19.0)])
            html = report.workload_sections(runs, df)
            ratio = re.compile(r"\d\.\d\dx")
            self.assertIsNone(ratio.search(cpu_row("cpu", self._section(html, "W3"))))
            self.assertIsNotNone(ratio.search(cpu_row("cpu", self._section(html, "W5"))))
            self.assertIsNone(ratio.search(cpu_row("time to Green", self._section(html, "W2"))))

    def test_a_sections_ratio_column_says_which_way_it_reads(self):
        """The column had an empty header, and its ratio is the first engine's
        advantage: qps over qps but time over time the other way up. A huge
        one is not printed to six digits."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W4", 4000, runqueue_wait_s=0.0041)],
                [_row("W4", 2000, runqueue_wait_s=76.8673)])
            sec = self._section(report.workload_sections(runs, df), "W4")
            self.assertIn("ratio<span class=\"sub\">above 1: a better</span></th>", sec)
            self.assertIn("18,748x", sec)
            self.assertNotIn("18,748.", sec)
            self.assertIn("76.87 s", sec)

    def test_each_engines_contamination_note_is_kept(self):
        """Notes were deduplicated on the text after the label, so the second
        engine's contamination note, worded the same, was dropped."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W3", 4000, foreign="rustc(100%)")],
                [_row("W3", 2000, foreign="rustc(100%)")])
            sec = self._section(report.workload_sections(runs, df), "W3")
            self.assertIn("a contaminated: rustc(100%)", sec)
            self.assertIn("b contaminated: rustc(100%)", sec)

    def test_a_foreign_process_name_is_escaped(self):
        """`foreign` is `ps` output and went into the page unescaped."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W3", 4000, foreign="<b>x</b>(100%)")],
                [_row("W3", 2000)])
            one = report.throughput_table(runs[:1], df[df["engine"] == "a"])
            self.assertIn("&lt;b&gt;x&lt;/b&gt;", one)
            self.assertNotIn("<b>x</b>", one)

    def test_an_inconclusive_ratio_is_grey_in_every_cell_of_its_section(self):
        """The lead cell coloured by its own 0.98-1.02 band and printed a green
        1.05x under a grey "inconclusive" heading."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4200)], [_row("W3", 4000)])
            with mock.patch.object(importlib.import_module("report_workloads"), "load_noise", return_value={"W3": 0.05}):
                sec = self._section(report.workload_sections(runs, df), "W3")
            self.assertIn("1.05x", sec)
            self.assertNotIn('class="up"', sec)

    def test_a_matched_ratio_whose_range_crosses_one_is_grey(self):
        from report_charts import _matched_class
        self.assertEqual(_matched_class({"ratio": 1.1, "band": (0.95, 1.2)}), "muted")
        self.assertEqual(_matched_class({"ratio": 1.1, "band": (1.05, 1.2)}), "up")
        self.assertEqual(_matched_class({"ratio": 0.9, "band": None}), "down")

    def test_an_unrecorded_byte_figure_is_no_row_and_a_bare_row_has_a_cell(self):
        """"peak RSS unknown unknown" printed for a row neither engine
        recorded, and `_duration_cell` raised on a row with no seconds."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            sec = self._section(report.workload_sections(runs, df), "W3")
        self.assertNotIn("unknown", sec)
        text, floored = report._duration_cell({"seconds": None})
        self.assertIn("-", text)
        self.assertFalse(floored)

    def test_the_open_loop_gap_pill_names_each_engine(self):
        """The pill said "N ms not server time" for whichever arm came first."""
        lat_a = {"client_p50_us": 6000.0, "server_p50_us": 100.0}
        lat_b = {"client_p50_us": 9000.0, "server_p50_us": 200.0}
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(
                Path(tmp), [_row("W4-sat50", 100, load_mode="open-loop", latency=lat_a)],
                [_row("W4-sat50", 100, load_mode="open-loop", latency=lat_b)])
            html = report.latency_table(runs)
        self.assertIn("a: 5.9 ms not server time", html)
        self.assertIn("b: 8.8 ms not server time", html)

    def test_every_chart_is_an_image_with_a_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            figs = report.build_figures(runs, df)
            self.assertTrue(figs)
            for c in figs:
                self.assertTrue(c["html"].startswith('<div role="img" aria-label="'), c["title"])
                self.assertIn(html.escape(c["title"]), c["html"].split(">", 1)[0])

    def test_the_summary_table_says_what_parity_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), [_row("W3", 1000)], [_row("W3", 1001)])
            cr = importlib.import_module("compare_row")
            with mock.patch.object(cr, "parity_band", lambda *a: 0.05):
                html = report.compact_throughput_table(runs, df)
            self.assertIn(">parity<", html)
            self.assertIn("measured no difference", html)

    def test_w16s_caveat_is_said_once_per_table(self):
        """The paragraph was printed on all five W16 rows."""
        rows = [_row(f"W16-ef{ef}", 500, ef=ef) for ef in (64, 128, 256)]
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), rows, rows)
            rt = importlib.import_module("report_throughput")
            for html in (report.throughput_table(runs, df), report.workload_sections(runs, df)):
                self.assertEqual(html.count(rt.W16_CAVEAT), 1)
                self.assertIn("caveat as W16-ef64", html)

    def test_only_the_open_loop_rows_carry_a_pill(self):
        """"closed loop" was a pill on forty rows of one table."""
        lat = {"client_p50_us": 600.0, "server_p50_us": 500.0}
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(
                Path(tmp), [_row("W4", 100, load_mode="closed-loop", latency=lat),
                            _row("W4-sat50", 100, load_mode="open-loop", latency=lat)],
                [_row("W4", 100, load_mode="closed-loop", latency=lat),
                 _row("W4-sat50", 100, load_mode="open-loop", latency=lat)])
            html = report.latency_table(runs)
        self.assertNotIn(">closed loop</span>", html)
        self.assertIn(">open loop</span>", html)

    def test_the_borrowed_floor_sentence_names_no_second_engine(self):
        """An A/B of two strawmANN commits read "assumes Qdrant is no noisier"."""
        root = Path(__file__).resolve().parent
        text = (root / "templates/report.html.j2").read_text()
        self.assertNotIn("assumes Qdrant", " ".join(text.split()))

    def test_a_one_run_lede_has_no_dangling_ratio(self):
        """One run's page read "The ratio is a over : green is faster"."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            page = report.build(runs[:1], "t")
        lede = page.split('id="throughput"', 1)[1].split("</p>", 1)[0]
        self.assertNotIn("The ratio is", lede)

    def test_the_rendered_page_has_no_em_or_en_dash(self):
        """House rule: about 44 em dashes reached every rendered report."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(
                Path(tmp), [_row("W3", 4000), _row("W1", None, upload_s=2.0)],
                [_row("W3", 2000), _row("W1", None, upload_s=5.0)])
            page = re.sub(r"<script>.*?</script>", "", report.build(runs, "t"), flags=re.DOTALL)
        for dash in ("\u2013", "\u2014", "&mdash;", "&ndash;"):
            self.assertNotIn(dash, page)

    def test_one_render_builds_the_join_once(self):
        """Seven sites rebuilt `compare.joined` per render."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            cmp = sys.modules["compare"]
            with mock.patch.object(cmp, "joined", wraps=cmp.joined) as spy:
                report.build(runs, "t")
        self.assertLessEqual(spy.call_count, 2, "once per (pair, stale) variant")

    def test_sections_and_headline_refuse_what_compare_refuses(self):
        import re
        w11 = dict(recall_joinable=False, ratio_policy="search-during-write; no recall join")
        with tempfile.TemporaryDirectory() as tmp:
            # W3 clean; W4 contaminated; W5 re-run under another stamp; W11 policy.
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W3", 4000), _row("W4", 8000, foreign="rustc(100%)"), _row("W5", 800),
                 _row("W11", 100, **w11)],
                [_row("W3", 2000), _row("W4", 4000), _row("W5", 400, stamp=good_stamp(queries=1)),
                 _row("W11", 50, **w11)])
            html = report.workload_sections(runs, df)
            self.assertIn("2.00x", self._section(html, "W3"))
            for wid in ("W4", "W5", "W11"):
                sec = self._section(html, wid)
                self.assertIsNone(re.search(r"\d\.\d\dx", sec), f"{wid}: {sec[:400]}")
            # STALE pair (differing stamps): no `x` anywhere in the sections,
            # and the headline states the refusal rather than a range.
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)],
                                          stamp_b=good_stamp(metric="Cosine"))
            html = report.workload_sections(runs, df)
            self.assertIsNone(re.search(r"\d\.\d\dx", html), html[:600])
            summ = report.summary(runs, df)
            self.assertIsNone(summ["matched"])
            # The losses list is built from `compare.Row` like every other
            # ratio, so a STALE pair yields no "where it is slower" line either.
            self.assertEqual(summ["losses"], [])
            self.assertTrue(summ["matched_refusal"].startswith("STALE"), summ)
            self.assertIn("No matched-recall ratio", report.matched_recall_table(runs))
            # Unlicensed (T2): the same, naming the licence.
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)],
                                          conf_a=CONF_T2, conf_b=CONF_T2)
            self.assertIn("NOT A LICENSED", report.summary(runs, df)["matched_refusal"])
            # A contaminated W10 row refuses the matched-recall headline too.
            pts = [{"ef": e, "exact": False, "recall_at_10": r, "smoke_qps": 1.0}
                   for e, r in ((32, 0.90), (64, 0.95))]
            sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98, points=pts))]
            w10 = [_row("W10-ef32", 9000, ef=32), _row("W10-ef64", 6000, ef=64)]
            report, runs, df = self._pair(
                Path(tmp), [*w10, _row("W3", 4000)],
                [_row("W10-ef32", 4500, ef=32, foreign="rustc(100%)"), _row("W10-ef64", 3000, ef=64),
                 _row("W3", 2000)], sw_a=sw, sw_b=sw)
            summ = report.summary(runs, df)
            self.assertIsNone(summ["matched"])
            self.assertIn("contaminated", summ["matched_refusal"])
            self.assertIn("W10-ef32", summ["matched_refusal"])
            # And the clean version of the same fixture states the range.
            report, runs, df = self._pair(
                Path(tmp), [*w10, _row("W3", 4000)],
                [_row("W10-ef32", 4500, ef=32), _row("W10-ef64", 3000, ef=64), _row("W3", 2000)],
                sw_a=sw, sw_b=sw)
            summ = report.summary(runs, df)
            self.assertEqual(summ["matched_refusal"], "")
            self.assertIsNotNone(summ["matched"])
            self.assertAlmostEqual(summ["matched"]["lo"], 2.0)
            self.assertIn("2.00x", report.matched_recall_table(runs))
            self.assertEqual(summ["losses"], [])   # `a` is the faster engine here
            # Both sweeps carry the same smoke rate, so the single-client
            # ordering is "same" (ratio 1.0), and the headline must not claim
            # the opposite ordering the template used to state verbatim.
            self.assertEqual(summ["matched"]["smoke"]["verdict"], "same")
            pts_b = [{"ef": e, "exact": False, "recall_at_10": r, "smoke_qps": 2.0}
                     for e, r in ((32, 0.90), (64, 0.95))]
            sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98, points=pts_b))]
            report, runs, df = self._pair(
                Path(tmp), [*w10, _row("W3", 4000)],
                [_row("W10-ef32", 4500, ef=32), _row("W10-ef64", 3000, ef=64), _row("W3", 2000)],
                sw_a=sw, sw_b=sw_b)
            sm = report.smoke_ordering(runs[0], runs[1])
            self.assertEqual((sm["verdict"], sm["n"]), ("opposite", 2))
            self.assertAlmostEqual(sm["lo"], 0.5)
            pts_b[0]["smoke_qps"] = 0.5
            sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98, points=pts_b))]
            report, runs, df = self._pair(
                Path(tmp), [*w10, _row("W3", 4000)],
                [_row("W10-ef32", 4500, ef=32), _row("W10-ef64", 3000, ef=64), _row("W3", 2000)],
                sw_a=sw, sw_b=sw_b)
            self.assertEqual(report.smoke_ordering(runs[0], runs[1])["verdict"], "mixed")

    def test_no_ratio_across_the_smoke_rate_and_w10(self):
        with tempfile.TemporaryDirectory() as tmp:
            pts = [{"ef": e, "exact": False, "recall_at_10": r, "smoke_qps": 100.0}
                   for e, r in ((32, 0.90), (64, 0.95))]
            sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98, points=pts))]
            # b has the sweep (so a smoke rate per ef) but no W10 rows.
            report, runs, df = self._pair(
                Path(tmp), [_row("W10-ef32", 9000, ef=32), _row("W10-ef64", 6000, ef=64)],
                [_row("W3", 2000)], sw_a=sw, sw_b=sw)
            # The chart may still draw b's smoke curve, labelled as such...
            self.assertEqual({p["source"] for p in report.frontier_points(runs[1])},
                             {"conformance smoke rate"})
            self.assertEqual(report.frontier_points(runs[1], bfb_only=True), [])
            # ...but no ratio is formed across the two instruments.
            summ = report.summary(runs, df)
            self.assertIsNone(summ["matched"])
            self.assertIn("no W10 rows", summ["matched_refusal"])
            self.assertIn("No matched-recall ratio", report.matched_recall_table(runs))
            self.assertNotIn("x</td>", report.matched_recall_table(runs))

    def test_the_filtered_grade_gets_a_matched_recall_table_of_its_own(self):
        """`W12-sel10` is refused a per-row ratio because the engines land just
        outside the recall band at the one `ef` it measures, so the filtered
        comparison exists only at matched recall — and `frontier_points` needs
        the ladder rows and the *graded* sweep to build it (findings 48).

        The ladder was measured for a run and the page still showed a dash,
        because nothing called `frontier_points` with a `W12` prefix: both call
        sites used the W10/bench2 defaults. This is that call site.
        """
        with tempfile.TemporaryDirectory() as tmp:
            efs = ((128, 0.990), (256, 0.999))
            # The filtered table is composed onto the fp32 one, as the SQ8
            # table is, so the fixture is a whole run: bench2's sweep and W10
            # rows beside the filtered ones. A run without them is not one this
            # table has an opinion about.
            fp32 = [{"ef": e, "exact": False, "recall_at_10": r, "smoke_qps": 1.0}
                    for e, r in efs]
            filt = [{"ef": e, "exact": False, "recall_at_10": r, "smoke_qps": 1.0,
                     "n_matching": 19936} for e, r in efs]
            sw = [("recall.sift1m.bench2.json",
                   _sweep("bench2", "sift1m", 0.99, points=fp32)),
                  # Written under the grade, which is where `load_recall_json`
                  # looks for it.
                  ("recall.sift1m.bench12.sel10.json",
                   _sweep("bench12", "sift1m", 0.99, points=filt, grade="sel10"))]
            rows_a = [_row(f"W10-ef{e}", q, ef=e) for e, q in ((128, 9000), (256, 6000))] + \
                     [_row(f"W12-sel10-ef{e}", q, ef=e, collection="bench12")
                      for e, q in ((128, 400), (256, 380))]
            rows_b = [_row(f"W10-ef{e}", q, ef=e) for e, q in ((128, 4500), (256, 3000))] + \
                     [_row(f"W12-sel10-ef{e}", q, ef=e, collection="bench12")
                      for e, q in ((128, 2000), (256, 1400))]
            # A filtered row is refused a ratio unless the engine's payload
            # index was *read back* — flags say what was asked, not what was
            # built (docs/workloads.md W12 point 1). The new table inherits
            # that guard through `matched_recall_refusal`, which is why the
            # fixture has to carry `collections.json`: without it the refusal
            # is `W12-sel10-ef128: payload index state not read back`, and
            # correctly so.
            colls = [{"collection": "bench12", "payload_indexes": ["a"]}]
            report, runs, _df = self._pair(Path(tmp), rows_a, rows_b,
                                          sw_a=sw, sw_b=sw, colls=colls)
            html = report.matched_recall_table(runs)
            self.assertIn("At matched recall, filtered to 10%", html)
            # And it says what the condition selected, so the reader is not
            # asked to take the grade's name for the size of the matching set.
            self.assertIn("19,936", html)
            self.assertIn("bfb's W12-sel10 sweep", html)
            self.assertNotIn("bfb's W10 sweep", html.split("filtered to 10%", 1)[1])
            # Each engine searched its own matching set: one number was one
            # engine's first pass (0925: 19,896 printed, 19,796 to 20,176 run).
            filt_b = [dict(p, n_matching=19796) for p in filt]
            sw_b = [sw[0], ("recall.sift1m.bench12.sel10.json",
                            _sweep("bench12", "sift1m", 0.99, points=filt_b, grade="sel10"))]
            report, runs, _df = self._pair(Path(tmp), rows_a, rows_b,
                                          sw_a=sw, sw_b=sw_b, colls=colls)
            html = report.matched_recall_table(runs)
            self.assertIn("19,936 in a and 19,796 in b", html)
            # The prose states the per-row table's verdict rather than assuming
            # one: sift1m 1007's page said `W12-sel10` was refused a ratio
            # beside a table printing 2.25x for it.
            g = report.matched_recall_table.__globals__
            with mock.patch.dict(g, {"joined_verdicts": lambda runs: {
                    "W12-sel10": None}}):
                html = report.matched_recall_table(runs)
            self.assertIn("per-row table compares <code>W12-sel10</code>", html)
            self.assertNotIn("refuses <code>W12-sel10</code>", html)
            why = "recall unequal: 1.0000 vs 0.9854"
            with mock.patch.dict(g, {"joined_verdicts": lambda runs: {
                    "W12-sel10": why}}):
                html = report.matched_recall_table(runs)
            self.assertIn("refuses <code>W12-sel10</code>", html)
            self.assertIn(why, html)
            # No plain row in the join (this fixture has only the ladder): the
            # note says so rather than claiming the table compared it.
            html = report.matched_recall_table(runs)
            self.assertIn("has no <code>W12-sel10</code> row", html)
            self.assertNotIn("compares <code>W12-sel10</code>", html)
            # Rungs that ran with and without ACORN: no one sweep speaks for
            # both, so no table rather than one setting's recall under both.
            mixed = [dict(r, acorn=r["id"].endswith("128")) for r in rows_a]
            report, runs, _df = self._pair(Path(tmp), mixed, rows_b,
                                          sw_a=sw, sw_b=sw, colls=colls)
            self.assertNotIn("filtered to 10%", report.matched_recall_table(runs))
            # One engine's graded sweep missing: no filtered table at all,
            # rather than that engine's unfiltered bench2 recall under it.
            report, runs, _df = self._pair(Path(tmp), rows_a, rows_b,
                                          sw_a=sw, sw_b=sw[:1], colls=colls)
            self.assertNotIn("filtered to 10%", report.matched_recall_table(runs))

    def test_recall_ci_widens_the_matched_ratio(self):
        """The headline range treats each measured recall as exact; the recall
        CI the Recall section prints is carried through the interpolation.

        The frontier steepens toward recall 1.0, so the same CI half-width buys
        a much wider band at the top than at the bottom. That is the whole
        reason the column exists, and a band that did not widen with the slope
        would be decoration.
        """
        report = self.report
        # Two points an order of magnitude apart in throughput: a shallow
        # segment (0.90 -> 0.95) and a steep one (0.99 -> 0.999).
        other = [{"ef": 32, "recall": 0.90, "qps": 1000.0},
                 {"ef": 64, "recall": 0.95, "qps": 500.0},
                 {"ef": 128, "recall": 0.99, "qps": 250.0},
                 {"ef": 256, "recall": 0.999, "qps": 25.0}]
        shallow = [{"ef": 32, "recall": 0.92, "qps": 1600.0, "ci": (0.915, 0.925)}]
        steep = [{"ef": 256, "recall": 0.995, "qps": 1600.0, "ci": (0.990, 1.0)}]
        a = report.matched_ratios(shallow, other)[0]
        b = report.matched_ratios(steep, other)[0]
        for r in (a, b):
            lo, hi = r["band"]
            self.assertLess(lo, r["ratio"])
            self.assertGreater(hi, r["ratio"])
        wide = lambda r: r["band"][1] / r["band"][0]
        self.assertGreater(wide(b), 3 * wide(a))
        # No CI on the anchor is no band, not a band of zero width.
        self.assertIsNone(report.matched_ratios(
            [{"ef": 32, "recall": 0.92, "qps": 1600.0, "ci": (None, None)}], other)[0]["band"])
        # Outside the other engine's measured range there is no row at all,
        # because nothing is extrapolated.
        self.assertEqual(report.matched_ratios(
            [{"ef": 1, "recall": 0.10, "qps": 9.0, "ci": (0.09, 0.11)}], other), [])

    def test_summary_states_the_losses(self):
        """A summary that reports only the wins is an advertisement."""
        with tempfile.TemporaryDirectory() as tmp:
            # `a` loses W3 by 2x and wins W13; both clear the 2% minimum.
            report, runs, _df = self._pair(
                Path(tmp), [_row("W3", 2000), _row("W13", 4000)],
                [_row("W3", 4000), _row("W13", 2000)])
            # `_pair` reloads the module onto a fresh root, so ROOT must be read
            # *after* it. Read before, this wrote over the real noise floor.
            noise = report.ROOT / "bench/results/noise.json"
            noise.parent.mkdir(parents=True, exist_ok=True)
            # `arms` names the engines the floor was measured on. Without it
            # the floor bands no ratio at all (findings 38), which is a
            # different refusal than the one this test is about.
            noise.write_text(json.dumps({"rsd": {"W3": 0.001, "W13": 0.001},
                                         "reps": {"W3": 6, "W13": 6},
                                         "source": "t", "discarded": [],
                                         "arms": ["a", "b"]}))
            got = {loss["id"]: loss["ratio"] for loss in report.losses(runs)}
            self.assertEqual(list(got), ["W3"])
            self.assertTrue(got["W3"].startswith("0.5"), got)
            # A row inside the floor is not a loss, it is no measured
            # difference; and a row with no floor at all has not been judged,
            # so it is not one either.
            report, runs, _df = self._pair(
                Path(tmp), [_row("W3", 3980)], [_row("W3", 4000)])
            self.assertEqual(report.losses(runs), [])          # no noise.json here
            noise = report.ROOT / "bench/results/noise.json"   # a fresh root per pair
            noise.parent.mkdir(parents=True, exist_ok=True)
            noise.write_text(json.dumps({"rsd": {"W3": 0.001}, "reps": {"W3": 6},
                                         "source": "t", "discarded": []}))
            self.assertEqual(report.losses(runs), [])          # 0.995x, inside the 2%

    def test_verdict_names_the_minimum_effect_apart_from_measured_spread(self):
        """`noise_band` returns `max(3*sqrt(2)*rsd, 2%)`, and calling the second
        of those "the measured noise floor" says 2% was measured here."""
        v = self.report.ratio_verdict
        self.assertIn("minimum reportable effect", v("W3", 1.5, {"W3": 0.001}))
        self.assertIn("measured noise floor", v("W3", 1.5, {"W3": 0.05}))
        self.assertIn("no noise floor measured", v("W3", 1.5, {}))

    def test_verdict_band_is_symmetric_in_log_space_like_the_readme(self):
        """`abs(ratio - 1) > band` greyed 0.81x as inconclusive at band 0.21
        while `compare.band_side` (the README) printed it as a result."""
        v = self.report.ratio_verdict
        rsd = {"W3": 0.21 / (3 * 2 ** 0.5)}                  # band 0.21
        self.assertTrue(v("W3", 0.81, rsd).startswith("clears"))
        self.assertTrue(v("W3", 1.22, rsd).startswith("clears"))
        self.assertTrue(v("W3", 0.83, rsd).startswith("inconclusive"))
        self.assertTrue(v("W3", 1.20, rsd).startswith("inconclusive"))

    def test_charts_refuse_what_compare_refuses(self):
        """The tables honoured `compare.py`'s refusals; the bar chart did not,
        so a skimmer got exactly the comparison every table declines to make."""
        w11 = dict(recall_joinable=False, ratio_policy="search-during-write; no recall join")
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W3", 4000), _row("W11", 100, **w11)],
                [_row("W3", 2000), _row("W11", 50, **w11)])
            self.assertEqual(set(report.refused_ids(runs)), {"W11"})
            c = report.chart_throughput(runs, df)
            self.assertIn("W11", c["note"])
            self.assertIn("search-during-write", c["note"])
            self.assertIn("not compared", c["html"])
            # W3 is comparable and must not be marked.
            self.assertNotIn("W3  search, fp32, single query  \u2014 not compared", c["html"])

    def test_the_throughput_chart_draws_the_summary_tables_rows(self):
        """A fixed list drew W0, not a search, and left out W12, W14 and W16,
        h-and-m's largest loss; a sweep is drawn once."""
        rows = [_row("W0", 9000), _row("W3", 4000), _row("W12-sel1", 900),
                _row("W12-sel1-ef64", 800, ef=64), _row("W12-sel1-ef128", 700, ef=128),
                _row("W14-1bit", 3000),
                *(_row(f"W16-ef{ef}", 500, ef=ef) for ef in (64, 128, 256))]
        with tempfile.TemporaryDirectory() as tmp:
            _report, _runs, df = self._pair(Path(tmp), rows, rows)
            rt = importlib.import_module("report_throughput")
            self.assertEqual(rt.chart_row_ids(df), ["W3", "W12-sel1", "W14-1bit", "W16-ef128"])

    def test_summary_notes_are_read_by_kind_not_by_wording(self):
        """`short_notes` parsed the joined row's sentences back by substring
        and regex, so a harness row note that said "payload index" or "FAILED"
        was drawn as the refusal it merely mentioned. It reads the kind now."""
        from types import SimpleNamespace as NS
        notes = importlib.import_module("compare_notes")
        jr = NS(refusal="", notes=[
            notes.note(notes.NoteKind.row_note, "a", note="no payload index was FAILED here"),
            notes.note(notes.NoteKind.recall_unequal, a=0.95, b=0.90,
                       rescore=notes.RESCORE_DIFFER),
            notes.note(notes.NoteKind.unaccounted, "b", client_us=1000.0, server_us=100.0)])
        out, rescore = importlib.import_module("report_throughput").short_notes(jr)
        self.assertTrue(rescore)
        self.assertEqual(out, [
            '<span class="caveat">recall differs: 0.9500 vs 0.9000<sup>1</sup></span>',
            '<span class="caveat">b: 90% is client and socket, not server</span>'])

    def test_parity_is_a_verdict_not_a_refusal(self):
        """laion 0927 read "2 of 5 points not compared" on a sweep whose two
        points the full table printed as parity, and hatched them as refused."""
        from types import SimpleNamespace as NS
        from unittest import mock

        import pandas as pd
        report = self.report
        members = [f"W10-ef{e}" for e in (32, 64, 128)]
        jr = {"W10-ef32": NS(ratio="parity", refusal="", notes=[]),
              "W10-ef64": NS(ratio="1.20x", refusal="", notes=[]),
              "W10-ef128": NS(ratio="-", refusal="recall unequal", notes=["recall unequal"])}
        df = pd.DataFrame([{"id": w, "engine": e, "qps": 1000.0}
                           for w in members for e in ("a", "b")])
        with mock.patch.object(importlib.import_module("report_throughput"), "short_notes", lambda j: (["recall unequal"], False)):
            html, _ = report._sweep_row("W10", members, "a", "b", df, jr, {}, None)
        self.assertIn("1 of 3 points not compared", html)
        self.assertIn("1 of 3 points at parity", html)
        self.assertIn("ef=32 parity", html)
        # All at parity: the cell says so rather than a bare dash.
        allp = {w: NS(ratio="parity", refusal="", notes=[]) for w in members}
        html, _ = report._sweep_row("W10", members, "a", "b", df, allp, {}, None)
        self.assertIn(">parity</td>", html)
        self.assertNotIn("not compared", html)
        # And the charts do not hatch a parity row.
        charts = importlib.import_module("report_charts")
        runs = [NS(label="a", by_id=dict, _pairs={}), NS(label="b", by_id=dict, _pairs={})]
        rows = [NS(id="W4", ratio="parity", refusal="", notes=[]),
                NS(id="W11", ratio="-", refusal="search-during-write", notes=[])]
        with mock.patch.object(sys.modules["compare_row"], "joined", lambda *a, **k: rows):
            self.assertEqual(set(charts.refused_ids(runs)), {"W11"})

    def test_a_folded_matched_count_reads_as_its_range(self):
        """The folded page quoted pass 1's 19,941 matched points for three
        builds whose counts were 19,941 to 20,193."""
        charts = importlib.import_module("report_charts")
        self.assertEqual(charts.matched_count({"n_matching": 19941,
                                               "n_matching_range": [19941, 20193], "reps": 3}),
                         "19,941 to 20,193 across 3 builds")
        self.assertEqual(charts.matched_count({"n_matching": 19941}), "19,941")
        self.assertIsNone(charts.matched_count({}))

    def test_unreachable_nodes_are_counted_against_their_own_graph(self):
        """sift1m 0929 read "0 of 1,100,472", the W11 graph's size, for builds
        of 1,000,000."""
        from types import SimpleNamespace as NS
        run = NS(label="sm", meta={"graph_builds": [
            {"nodes": 1_000_000, "unreachable": 0, "in_degree_zero": 0},
            {"nodes": 1_000_000, "unreachable": 2, "in_degree_zero": 3},
            {"nodes": 1_100_472, "unreachable": 0, "in_degree_zero": 0}]})
        note = self.report._graph_quality_note([run])
        self.assertIn("sm 0 to 2 of 1,000,000, in-degree zero 3 and 0 of 1,100,472", note)

    def test_the_theme_script_recolours_with_the_python_palette(self):
        """`THEME_JS` carried its own copy of `SERIES` and `SERIES_DARK`, so a
        palette change in Python would have left the charts on the old hues
        after the first theme switch."""
        js = self.report.THEME_JS
        self.assertNotIn("__SERIES", js)
        self.assertIn(f"series:{json.dumps(self.report.SERIES)}}}", js)
        self.assertIn(f"series:{json.dumps(self.report.SERIES_DARK)}}}", js)

    def test_every_series_trace_carries_the_theme_tag(self):
        """`THEME_JS` re-colours by this tag, so a trace whose colour means the
        engine must carry one — and one whose colour means something else must
        not.

        The ambient-load chart used to be the exception: its two colours meant
        clean and contaminated, so tagging it made the theme switch repaint
        Qdrant's clean bars crimson under a caption saying red means another
        process was on the box. It is not an exception any more, because its
        colour is now the engine and contamination is a hatch — which is also
        what let both engines' clean rows stop being the same green.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            self.assertIn('"series":"a"', report.chart_throughput(runs, df)["html"])
            load = report.chart_load(runs, df)["html"]
            self.assertIn("a clean", load)
            # Tagged, and tagged per engine rather than with one shared status
            # colour: the two runs must not come out the same hue.
            self.assertIn('"series":"a"', load)
            self.assertIn('"series":"b"', load)
            hues = set(re.findall(r'"color":"(#[0-9A-Fa-f]{6})"', load))
            self.assertGreaterEqual(len(hues), 2, "both engines drawn in one colour")

    def test_the_distribution_note_quotes_the_unclipped_tail(self):
        """The chart clips at p99.5; the note must not describe the clip.

        Quoting the drawn series' max prints the clip boundary as if it were
        the slowest request — 16.1 ms for a row whose slowest took 36.2 — and
        the clipped region is exactly where these two engines differ, so the
        chart alone reads as a win for whichever is left-shifted in the body.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # A tight body with one far outlier, on one engine only.
            a = [0.010] * 200 + [0.400]
            b = [0.011] * 200 + [0.012]
            report, runs, _ = self._pair(
                Path(tmp), [_row("W4", 4000)], [_row("W4", 2000)])
            # Per-request timings live in `<id>.json`, which the fixture does
            # not write; `Run.detail` is where they land once read.
            for run, vals in zip(runs, (a, b), strict=True):
                run.detail["W4"] = {"results": {"search": {"full_timings": vals}}}
            c = report.chart_latency_distribution(runs)
            self.assertIsNotNone(c)
            self.assertIn("400.0 ms", c["note"], "the note must quote the real max")
            self.assertNotIn("10.0 ms; ", c["note"], "not the clip boundary")

    def test_a_quantized_sweep_is_joined_on_the_params_it_sent(self):
        """The encoding chart must not borrow a sweep of a different search.

        `load_recall_json` refuses a sweep whose quantization parameters differ
        from the ones asked for, which is why the quantized curves were absent
        until the chart passed each collection's own. A chart that defaulted
        them would silently draw whichever sweep happened to be on disk.
        """
        report = importlib.reload(self.report)
        r = importlib.reload(importlib.import_module("recall"))
        # The pairing the chart relies on: each collection has its own params,
        # and they are not all the default.
        params = {c: r.quant_params_of(c) for c, _n, _h in report.ENCODINGS}
        self.assertEqual(params["bench2"], (None, None), "fp32 sends none")
        self.assertNotEqual(params["bench7"], (None, None),
                            "binary sends oversampling and rescore")
        self.assertEqual(len({c for c, _n, _h in report.ENCODINGS}), 4,
                         "four encodings, one per collection")

    def test_the_wait_chart_reads_positions_not_bar_lengths(self):
        """Five orders of magnitude, so a log axis — and therefore not bars.

        A bar encodes magnitude as length from zero; on a log axis a bar three
        quarters as long can be a thousandth of the value. Markers encode
        position, which a log axis leaves honest. This asserts the form, not
        the styling: the chart may be restyled, but it may not become bars.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W4", 4000, runqueue_wait_s=0.0078)],
                [_row("W4", 2000, runqueue_wait_s=60.6433)])
            c = report.chart_runqueue(runs, df)
            self.assertIsNotNone(c)
            self.assertIn('"type":"log"', c["html"])
            self.assertIn('"mode":"markers"', c["html"])
            self.assertNotIn('"type":"bar"', c["html"])
            # Both engines present and distinguishable.
            hues = set(re.findall(r'"color":"(#[0-9A-Fa-f]{6})"', c["html"]))
            self.assertGreaterEqual(len(hues), 2)

    def test_a_row_with_no_measured_wait_is_named_not_dropped(self):
        """A log axis cannot place a zero, and an absent row reads as "no wait"."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W4", 4000, runqueue_wait_s=0.0078), _row("W3", 1)],
                [_row("W4", 2000, runqueue_wait_s=60.6433), _row("W3", 1)])
            c = report.chart_runqueue(runs, df)
            self.assertIn("W3", c["note"], "a dropped row must be named in the note")

    def test_ingest_total_is_the_sum_the_section_asks_for(self):
        """"Compare the sum, not the upload line" was advice the table left as
        arithmetic for the reader."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W1", None, upload_s=2.0), _row("W2", None, index_wait_s=8.0)],
                [_row("W1", None, upload_s=5.0), _row("W2", None, index_wait_s=20.0)])
            html = report.ingest_table(runs, df)
            self.assertIn("W1 + W2", html)
            self.assertIn("10.0 s", html)
            self.assertIn("25.0 s", html)
            self.assertIn("2.50x", html)
            # The column says which way the ratio reads.
            self.assertIn("b / a time</th>", html)
            self.assertIn("above 1, a finished sooner", html)
            # And it says the ratio has nothing to be judged against.
            self.assertIn("no noise floor", html)

    def test_a_floored_ingest_total_has_no_ratio_and_no_kpi(self):
        """The footnote says the ratio does not survive bfb's polling floor,
        and the total row and the KPI tile printed one over a floored W2."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W1", None, upload_s=2.0),
                 _row("W2", None, index_wait_s=3.0, time_to_green_floored=True)],
                [_row("W1", None, upload_s=5.0), _row("W2", None, index_wait_s=20.0)])
            html = report.ingest_table(runs, df)
            self.assertIn("5.0 s", html)
            self.assertNotIn("5.00x", html)
            labels = [k["label"] for k in report.kpis(runs, df, report.summary(runs, df))]
            self.assertNotIn("upload and index build", labels)

    def test_a_tile_with_no_noise_verdict_or_equal_figures_crowns_nobody(self):
        """The ingest tile marked "24 s" better than "24 s", and a build time
        has no noise floor behind it at all."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W1", None, upload_s=2.0), _row("W2", None, index_wait_s=8.0)],
                [_row("W1", None, upload_s=5.0), _row("W2", None, index_wait_s=20.0)])
            tiles = {k["label"]: k for k in report.kpis(runs, df, report.summary(runs, df))}
            self.assertIsNone(tiles["upload and index build"]["better"])
        rs = importlib.import_module("report_summary")
        self.assertIsNone(rs._kpi("x", ["24 s", "24 s"], "", [24.2, 23.9])["better"])
        self.assertEqual(rs._kpi("x", ["25 s", "24 s"], "", [25.0, 24.0])["better"], 1)

    def test_reader_text_names_no_harness_collection(self):
        """"~1% of bench12" and "search bench2 while" in every row title."""
        rd = importlib.import_module("report_data")
        for wid in ("W12-sel1", "W11"):
            self.assertNotRegex(rd.describe(wid), r"\bbench\w+")
        cr = importlib.import_module("compare_row")
        self.assertEqual(cr.reader_purpose("search bench2 while (~1% of bench12)"),
                         "search the collection while (~1% of the collection)")

    def test_an_unjudged_ratio_draws_no_arrow(self):
        """With no floor for the row a 1.00x was green and pointed up."""
        rt = importlib.import_module("report_throughput")
        self.assertEqual(rt.ratio_class("W3", 1.0, {}, None)[0], "plain")
        self.assertEqual(rt.ratio_class("W3", 1.8, {}, None)[0], "plain")
        self.assertEqual(rt.ratio_class("W3", 1.8, {"W3": 0.001}, 3)[0], "up")
        self.assertEqual(rt.ratio_class("W3", 0.5, {"W3": 0.001}, 3)[0], "down")

    def test_w5_does_not_promise_an_exact_16x_between_qps_and_rps(self):
        """The page printed 14.1x and 15.5x under "differ by 16x": qps is the
        wall rate and rps bfb's windowed median."""
        rt = importlib.import_module("report_throughput")
        self.assertNotIn("differ by 16x", rt.CAVEATS["W5"])
        self.assertIn("not exactly", rt.CAVEATS["W5"])
        tpl = (Path(rt.__file__).parent / "templates" / "report.html.j2").read_text()
        self.assertNotIn("differ by 16x", tpl)

    def test_an_epsilon_from_the_floor_is_not_called_calibrated(self):
        """`conformance.json` said `epsilon_source: floor` and the banner said
        "calibrated" over it, on every sift1m report to date."""
        with tempfile.TemporaryDirectory() as tmp:
            conf = {**CONF_T3, "max_delta": 0.0, "p99_delta": 0.0,
                    "epsilon": 4.172e-7, "epsilon_relative": True,
                    "epsilon_source": "floor"}
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], conf_a=conf, conf_b=conf)
            self.assertEqual(report.licence_of(runs)["delta"]["source"], "floor")
            html = report.build(runs, "t")
            self.assertRegex(html, r"floor</b> relative \u03b5 of\s+4\.172e-07")
            self.assertNotRegex(html, r"calibrated relative \u03b5")
            self.assertIn("no calibrated cell", html)
            calibrated = {**conf, "epsilon_source": "calibrated"}
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)],
                                          conf_a=calibrated, conf_b=calibrated)
            self.assertRegex(report.build(runs, "t"), r"calibrated relative \u03b5")

    def test_a_licensed_verdict_is_green_and_a_refused_one_red(self):
        """The passing verdict was drawn in the caveat amber, so the one piece of
        good news on the page looked like the warnings under it."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            # The fixture's env.txt fails §7.1, which is red on its own account.
            self.assertIn('class="banner " id="verdict"', report.build(runs, "t"))
            for r in runs:
                r.gate_pass = True
            self.assertIn('class="banner ok" id="verdict"', report.build(runs, "t"))
            self.assertIn(".banner.ok{", report.CSS)
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)],
                                          conf_a=CONF_T2, conf_b=CONF_T2)
            for r in runs:
                r.gate_pass = True
            self.assertIn('class="banner " id="verdict"', report.build(runs, "t"))

    def test_every_chart_frame_the_template_uses_is_styled(self):
        """Four sections framed their charts in `.card`, which nothing defined."""
        tpl = (Path(self.report.__file__).parent / "templates" / self.report.TEMPLATE).read_text()
        for klass in set(re.findall(r'<(?:div|figure) class="(card|chart)"', tpl)):
            self.assertRegex(self.report.CSS, rf"(^|[,}}\s])(figure)?\.{klass}[,{{]", klass)

    def test_throughput_table_wraps_its_descriptions(self):
        """Held to one line, W11-steady's description pushed the ratio column past
        the card's edge and crushed the notes to one word wide."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            self.assertIn('<table class="throughput">', report.throughput_table(runs, df))
            self.assertIn("table.throughput td.desc{white-space:normal", report.CSS)

    def test_the_ingest_wait_is_hatched_in_the_engine_colour(self):
        """A page-coloured hatch drew near-white lines on a transparent fill:
        the wait-for-Green bars and their legend swatches were invisible."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W1", None, upload_s=1.0, index_wait_s=0.5)],
                [_row("W1", None, upload_s=10.0, index_wait_s=2.0)])
            chart = report.chart_build(runs, df)
            self.assertIsNotNone(chart)
            self.assertIn('"pattern":{"shape"', chart["html"])
            self.assertNotIn('"fgcolor"', chart["html"])

    def test_every_upload_only_row_is_an_upload_row(self):
        """A hand list stopped at W16-upload, so W17 to W28's upload rows
        printed as throughput rows and missed the ingest table."""
        import workloads
        for t in workloads.FEATURE_TABLES.values():
            for w in t():
                self.assertEqual(w.id in self.report.UPLOAD_ROWS, w.upload_only, w.id)

    def test_upload_rows_build_under_a_text_corpus(self):
        """Derived from the tables, it raised under a BM25 corpus, whose feature
        tables have no vector file to name, and `--write-readme` exited."""
        import workloads
        was = workloads.DATASET
        try:
            workloads.use_dataset("arguana")
            ids = sys.modules["report_data"]._upload_rows()
        finally:
            workloads.use_dataset(was)
        self.assertIn("W15-upload", ids)
        self.assertIn("W1", ids)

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
        import sys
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

    def test_folded_run_is_not_reported_as_sequential(self):
        """`--reps N` alternates the arms, but the fold carries pass 1's
        timestamps, so the stamp test would read it as A-then-B and warn about
        a confound the run was built to remove."""
        report = self.report
        folded = [report.Run("a", [{"id": "W3", "when": "2026-01-01T00:00:00Z"}],
                             "", True, "h", meta={"reps": 3}),
                  report.Run("b", [{"id": "W3", "when": "2026-01-01T00:00:00Z"}],
                             "", True, "h", meta={"reps": 3})]
        iv = report.interleaving(folded)
        self.assertFalse(iv["sequential"])
        self.assertIn("folded from 3 alternated passes", iv["spans"][0])
        # A single-pass run still gets the stamp test.
        one = [report.Run("a", [{"id": "W3", "when": "2026-01-01T00:00:00Z"}],
                          "", True, "h", meta={"reps": 1}),
               report.Run("b", [{"id": "W3", "when": "2026-01-01T00:00:01Z"}],
                          "", True, "h", meta={"reps": 1})]
        self.assertTrue(report.interleaving(one)["sequential"])

    def test_interleaving_is_computed_from_the_row_stamps(self):
        """§7.2(5): A/B/A/B, not A-then-B, to control for drift."""
        with tempfile.TemporaryDirectory() as tmp:
            def at(wid, qps, when):
                return {**_row(wid, qps), "when": when}
            # A-then-B: every `a` row before every `b` row.
            report, runs, _df = self._pair(
                Path(tmp), [at("W3", 4000, "2026-08-18T20:41:00Z"),
                            at("W4", 8000, "2026-08-18T20:55:00Z")],
                [at("W3", 2000, "2026-08-18T21:00:00Z"),
                 at("W4", 4000, "2026-08-18T21:21:00Z")])
            iv = report.interleaving(runs)
            self.assertEqual((iv["blocks"], iv["sequential"], iv["first"]), (2, True, "a"))
            self.assertIn("were not interleaved", report.build(runs, "t"))
            # A/B/A/B: four blocks, and no banner.
            report, runs, _df = self._pair(
                Path(tmp), [at("W3", 4000, "2026-08-18T20:00:00Z"),
                            at("W4", 8000, "2026-08-18T20:20:00Z")],
                [at("W3", 2000, "2026-08-18T20:10:00Z"),
                 at("W4", 4000, "2026-08-18T20:30:00Z")])
            iv = report.interleaving(runs)
            self.assertEqual((iv["blocks"], iv["sequential"]), (4, False))
            self.assertNotIn("were not interleaved", report.build(runs, "t"))
            # Stamps that cannot answer it are unknown, not sequential, and
            # get no banner: `_row`'s rows all carry the same instant, so the
            # merge order would be the sort's rather than the run's.
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            self.assertEqual(report.interleaving(runs), {})
            self.assertNotIn("were not interleaved", report.build(runs, "t"))
            # One instant shared across the two engines is the same ambiguity
            # even when the rest of the stamps differ.
            report, runs, _df = self._pair(
                Path(tmp), [at("W3", 4000, "2026-08-18T20:00:00Z"),
                            at("W4", 8000, "2026-08-18T20:20:00Z")],
                [at("W3", 2000, "2026-08-18T20:20:00Z"),
                 at("W4", 4000, "2026-08-18T20:30:00Z")])
            self.assertEqual(report.interleaving(runs), {})

    def test_a_pinned_reference_is_not_described_as_measured(self):
        """`--rps-reference 10313` pins's saturation for both arms;
        the row header called it "measured 10,313 qps" beside a W4 of 9,939."""
        with tempfile.TemporaryDirectory() as tmp:
            def arm(src):
                return {**_row("W4-sat90", 9282), "load_mode": "open-loop",
                        "rps_target": 9282, "rps_fraction": 0.9,
                        "saturation_qps": 10313.0, "rps_reference_source": src}
            report, runs, _df = self._pair(Path(tmp), [arm("pinned")], [arm("pinned")])
            html = report.build(runs, "t")
            self.assertIn("pinned reference 10,313 qps", html)
            self.assertNotIn("measured 10,313 qps", html)
            report, runs, _df = self._pair(Path(tmp), [arm("own")], [arm("own")])
            self.assertIn("measured 10,313 qps", report.build(runs, "t"))

    def test_open_loop_arms_at_different_rates_are_not_compared(self):
        """§4's fractions, taken per engine, are two different offered loads.
        docs/workloads.md: "comparing p99s taken at each engine's own
        saturation point compares two different offered loads"."""
        with tempfile.TemporaryDirectory() as tmp:
            def arm(qps, rate, src):
                return {**_row("W4-sat50", qps), "load_mode": "open-loop",
                        "latency": {"client_p50_us": 900.0, "client_p99_us": 1800.0,
                                    "server_p50_us": 800.0},
                        "rps_target": rate, "rps_fraction": 0.5,
                        "saturation_qps": rate * 2, "rps_reference_source": src}
            # Each engine at half of its own saturation: different rates, so
            # the percentiles are not side by side comparable.
            report, runs, _df = self._pair(Path(tmp), [arm(11420, 11420, "own")],
                                          [arm(7489, 7489, "own")])
            msg = report.open_loop_mismatch(runs)
            self.assertIn("W4-sat50", msg)
            self.assertIn("--rps-reference", report.latency_table(runs))
            # Nor does the summary rank them: its tile marked one `better`.
            self.assertNotIn("p99 latency at", report.build(runs, "t"))
            # One pinned reference: same rate on both, and no refusal.
            report, runs, _df = self._pair(Path(tmp), [arm(7489, 7489, "pinned")],
                                          [arm(7489, 7489, "pinned")])
            self.assertEqual(report.open_loop_mismatch(runs), "")
            self.assertNotIn("Not compared", report.latency_table(runs))
            self.assertIn("p99 latency at 50% load", report.build(runs, "t"))
            # Same rate reached without pinning is still not a refusal: the
            # test is the offered load, not the bookkeeping.
            report, runs, _df = self._pair(Path(tmp), [arm(9000, 9000, "own")],
                                          [arm(9000, 9000, "own")])
            self.assertEqual(report.open_loop_mismatch(runs), "")

    def test_open_loop_row_short_of_its_offer_says_so(self):
        """"offered" reads as "both engines kept up". A row that delivered 93%
        of what it was asked for did not, and `client p50 > 1 s` does not catch
        it: at 7,490/s offered the arms served 6,972 and 6,373 with a p50 of
        700 ms, well under the saturation threshold."""
        with tempfile.TemporaryDirectory() as tmp:
            def arm(qps, target):
                return {**_row("W4-sat50", qps), "load_mode": "open-loop",
                        "rps_target": target, "rps_fraction": 0.5,
                        "latency": {"client_p50_us": 700_000.0,
                                    "server_p50_us": 8_000.0}}
            m = _reload(Path(tmp))["compare"]
            fx = Fixture(Path(tmp))
            fx.label("a", [arm(6972, 7490)], good_stamp(), CONF_T3, [])
            fx.label("b", [arm(6373, 7490)], good_stamp(), CONF_T3, [])
            r = m.joined("a", "b", m.load("a"), m.load("b"))[0]
            self.assertEqual(r.ratio, "short of offer")
            note = r.note_text
            self.assertIn("offered rate not served", note)
            self.assertIn("6,972 of 7,490 (93%)", note)
            self.assertIn("6,373 of 7,490 (85%)", note)
            # A row that did serve its offer keeps the plain word.
            fx.label("c", [arm(7400, 7490)], good_stamp(), CONF_T3, [])
            fx.label("d", [arm(7450, 7490)], good_stamp(), CONF_T3, [])
            r = m.joined("c", "d", m.load("c"), m.load("d"))[0]
            self.assertEqual(r.ratio, "offered")
            self.assertNotIn("not served", r.note_text)

    def test_affinity_cell_distinguishes_per_thread_from_main_only(self):
        """The cores row is the comparison's central fairness fact, and the
        first version read `/proc/<pid>/status` — the main thread — so it
        printed `0-11` for an engine whose workers were pinned to `4-11`."""
        report = self.report
        run = report.Run("a", [], "", True, "h",
                         meta={"engine_affinity": "4-11 x8, 0-11 x2",
                               "server_cpus_requested": "4-11"})
        cell = report._affinity_cell(run)
        self.assertIn("requested by the harness", cell)
        self.assertIn("observed on 8 threads", cell)
        self.assertIn("observed on 2 threads", cell)
        self.assertNotIn("main thread only", cell)
        # Observed without a requested set cannot answer the fairness question,
        # and says so instead of leaving the reader to assume it did.
        bare = report.Run("a", [], "", True, "h",
                          meta={"engine_affinity": "4-11 x8"})
        self.assertIn("cannot be checked", report._affinity_cell(bare))
        # A capture from before per-thread masks were read is labelled, not
        # presented as though it described every thread.
        old = report.Run("a", [], "", True, "h", meta={"engine_affinity": "0-11"})
        self.assertIn("main thread only", report._affinity_cell(old))
        # And no capture at all is a third state.
        self.assertIn("not recorded",
                      report._affinity_cell(report.Run("a", [], "", True, "h")))

    def test_segment_claim_uses_the_read_back_not_the_cap(self):
        """The page said "capped at 8 segments" and "up to 1024 node visits" in
        three places while `collections.json`, displayed in the same report,
        said 5. The cap is what Qdrant might hold; the capture is what it did."""
        report = self.report

        def run(label, n):
            coll = {"collections": [{"collection": "bench2", "segments_count": n}]}
            return report.Run(label, [], "", True, "h", collections=coll)

        runs = [run("strawmann", 1), run("qdrant", 5)]
        self.assertEqual(report.segments_of(runs), {"strawmann": 1, "qdrant": 5})
        note = report.segment_note(runs)
        self.assertIn("qdrant held 5 segments", note)
        self.assertIn("up to 640 node visits", note)   # 128 x 5, not 128 x 8
        self.assertNotIn("1,024", note)
        self.assertNotIn("capped at 8", note)
        # No capture falls back to the cap, and says that is what it is quoting.
        bare = [report.Run("strawmann", [], "", True, "h"),
                report.Run("qdrant", [], "", True, "h")]
        self.assertEqual(report.segments_of(bare), {})
        fallback = report.segment_note(bare)
        self.assertIn("capped at 8", fallback)
        self.assertIn("the cap, not a measurement", fallback)
        # A single-segment Qdrant makes the whole caveat inapplicable, so it
        # must not claim a multiplier of 1 as though it were a confound.
        one = [run("strawmann", 1), run("qdrant", 1)]
        self.assertNotIn("node visits", report.segment_note(one))

    def test_the_page_says_one_thing_about_ef(self):
        """0925's chart note said "ef is the same unit here" (two segments, one
        of them an empty appendable) and the Run conditions paragraph, which
        counted every segment, said it was not and that equal x "overstates
        strawmANN in traversal work"."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            runs[0].meta["strawmann"] = {"commit": "c"}
            runs[1].meta["qdrant"] = {"version": "1.19.2-dev"}
            runs[0].collections = {"collections": [
                {"collection": "bench2", "segments_count": 1}]}
            runs[1].collections = {"collections": [
                {"collection": "bench2", "segments_count": 2, "populated_segments_count": 1}]}
            html = report.build(runs, "t")
            self.assertIn("ef is the same unit here", html)
            self.assertNotIn("not the same unit", html)
            self.assertNotIn("overstates", html)
            runs[1].collections["collections"][0]["populated_segments_count"] = 2
            html = report.build(runs, "t")
            self.assertIn("not the same unit", html)
            self.assertNotIn("the same unit here", html)
            self.assertIn("Read the recall/throughput", html)

    def test_an_empty_appendable_is_a_segment_and_not_a_graph(self):
        """sift1m's Qdrant "held 2 segments": one graph over every point and the
        empty appendable it keeps for writes. The note had to call the count an
        upper bound; read back per segment, it can say which."""
        report = self.report

        def run(label, n, populated=None):
            c = {"collection": "bench2", "segments_count": n}
            if populated is not None:
                c["populated_segments_count"] = populated
            return report.Run(label, [], "", True, "h",
                              collections={"collections": [c]})

        equal = [run("strawmann", 1), run("qdrant", 2, populated=1)]
        self.assertEqual(report.populated_of(equal), {"qdrant": 1})
        note = report.segment_note(equal)
        self.assertIn("ef is the same unit here", note)
        self.assertIn("one populated and 1 empty", note)
        self.assertNotIn("node visits", note)
        # Four graphs and an empty one multiply by four, not five.
        four = report.segment_note([run("strawmann", 1), run("qdrant", 5, populated=4)])
        self.assertIn("5 segments, 4 of them populated", four)
        self.assertIn("up to 512 node visits", four)
        # A run captured before the per-segment read-back reads as it did.
        self.assertIn("up to 256 node visits",
                      report.segment_note([run("strawmann", 1), run("qdrant", 2)]))

    def test_the_state_the_search_rows_saw_is_the_one_the_table_shows(self):
        """The survivor read-back happened once, at the end of the arm, after
        W11 had appended into bench2 -- so the record said 1,250,000 points
        beside recall and throughput taken at 1,000,000, and the page banners
        the mismatch. Captured before the mutating rows as well, the table is
        the state the search rows were measured in and the post-append state is
        a second fact rather than a warning about the first."""
        report = self.report
        coll = {"collections": [{"collection": "bench2", "points_count": 1_000_000,
                                 "segments_count": 1,
                                 "indexed_vectors_count": 1_000_000,
                                 "after_mutating_rows": {
                                     "collection": "bench2",
                                     "points_count": 1_250_000,
                                     "indexed_vectors_count": 1_050_000}}]}
        runs = [report.Run("strawmann", [], "", True, "h", collections=coll,
                           meta={"upload_n": 1_000_000, "harness": {"w11_n": 250_000}})]
        html = report.collection_table(runs)
        self.assertNotIn("Captured after the mutating rows", html)
        self.assertIn("After the mutating rows", html)
        self.assertIn("1,250,000 (+250,000)", html)
        self.assertIn("1,050,000 of them indexed", html)
        # The nested capture is a second look at bench2, not a second
        # collection, and not a metric row.
        self.assertEqual(html.count('<td class="wid">bench2</td>'), 1)
        self.assertNotIn("after_mutating_rows", html)
        # A run measured before the pre-mutation capture existed still gets the
        # banner, because for it the late read-back is all there is.
        old = {"collections": [{"collection": "bench2", "points_count": 1_250_000,
                                "segments_count": 1}]}
        self.assertIn("Captured after the mutating rows", report.collection_table(
            [report.Run("strawmann", [], "", True, "h", collections=old,
                        meta={"upload_n": 1_000_000})]))

    def test_a_band_too_wide_to_discriminate_says_so(self):
        """"within the ±64% band: no measured difference, not a small one" is the
        right sentence at ±5% and a false comfort at ±64%: nothing the row could
        plausibly have measured would have cleared it. The sift1m run
        printed exactly that, off a three-sample rsd where Qdrant's W3 read
        1,368, 2,063 and 1,580."""
        report = self.report
        v = report.ratio_verdict
        self.assertIn("clears", v("W3", 2.00, {"W3": 0.01}, 3))
        self.assertIn("inconclusive", v("W3", 1.01, {"W3": 0.03}, 3))
        wide = v("W3", 1.15, {"W3": 0.15}, 3)
        self.assertIn("too noisy to judge", wide)
        self.assertIn("over 3 passes", wide)
        self.assertNotIn("inconclusive", wide)
        # A ratio that clears even a wide band is still a result.
        self.assertIn("clears", v("W3", 5.0, {"W3": 0.15}, 3))
        # And an unmeasured row is a third thing, unchanged.
        self.assertIn("no noise floor", v("W3", 1.15, {}, 3))

    def test_declines_are_counted_apart_from_failures(self):
        """`25/27 ok` says two rows went wrong. Both were W12, which the engine
        refused by name because filtered search is not built -- and on dbpedia
        that count sat beside a *green* pill saying the gate passed, the number
        and the colour disagreeing about what happened."""
        report = self.report
        S = report.Status
        rows = ([{"id": f"W{i}", "status": S.ok} for i in range(25)]
                + [{"id": "W12", "status": S.not_applicable},
                   {"id": "W12-upload", "status": S.not_applicable}])
        r = report.Run("strawmann", rows, "", True, "h")
        self.assertEqual(r.n_ok, 25)
        self.assertEqual(r.n_declined, 2)
        self.assertEqual(r.n_measured, 25)          # 25/25, not 25/27
        # A genuine failure still counts against the measured total.
        rows[0] = {"id": "W0", "status": S.failed}
        r = report.Run("strawmann", rows, "", True, "h")
        self.assertEqual((r.n_ok, r.n_measured, r.n_declined), (24, 25, 2))
        # And a run with nothing declined reads exactly as before.
        clean = report.Run("qdrant", [{"id": "W0", "status": S.ok}], "", True, "h")
        self.assertEqual((clean.n_ok, clean.n_measured, clean.n_declined), (1, 1, 0))

    def test_an_unnamed_placement_is_reported_not_dropped(self):
        """Qdrant at its dense default reports no `memory` field. The harness
        used to ask it for `cached` so it would say something -- moving it off
        its default to fill in a report sentence -- and once that stopped, the
        banner listed only strawmANN and silently omitted the engine whose
        residency it is contrasting."""
        report = self.report

        def run(label, placement):
            c = {"collection": "bench2"}
            if placement:
                c["placement"] = placement
            return report.Run(label, [], "", True, "h",
                              collections={"collections": [c]})

        got = report.placements_of([run("strawmann", "pinned"), run("qdrant", None)])
        self.assertEqual(got, ["pinned", report.UNREPORTED_PLACEMENT])
        # No capture at all stays None: unknown and "captured, unnamed" are
        # different answers.
        self.assertEqual(
            report.placements_of([report.Run("x", [], "", True, "h")]), [None])
        # Both engines naming the same residency is not a split.
        same = report.placements_of([run("a", "cached"), run("b", "cached")])
        self.assertEqual(len(set(same)), 1)

    def test_a_folded_run_is_judged_against_its_own_measured_spread(self):
        """`aggregate.py --reps N` writes each folded label a `noise.json` --
        that engine's spread, on that corpus, in that session -- and nothing
        read it. Both consumers went to the global file, a sift1m fold measured
        on strawmANN alone, so a repeated dbpedia run measured its own floor and
        was still banded against another corpus's, or against none."""
        import json as _json

        import regression
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench/results").mkdir(parents=True)
            old_results, regression.RESULTS = regression.RESULTS, root / "bench/results"
            old_default, regression.DEFAULT_NOISE = (
                regression.DEFAULT_NOISE, root / "bench/results/noise.json")
            try:
                regression.DEFAULT_NOISE.write_text(_json.dumps(
                    {"rsd": {"W3": 0.10}, "dataset": "sift1m", "source": "borrowed"}))
                # No fold on disk: the global file, exactly as before.
                self.assertEqual(regression.floor_for(["a", "b"])["source"], "borrowed")
                for lab, rsd, n in (("a", 0.03, 3), ("b", 0.04, 3)):
                    d = regression.RESULTS / lab
                    d.mkdir()
                    (d / "noise.json").write_text(_json.dumps({
                        "rsd": {"W3": rsd, "W4": rsd}, "reps": {"W3": n, "W4": n},
                        "source": f"{lab}: median of {n}", "discarded": [],
                        "harness_hash": "h", "n_dirs": n, "dataset": "dbpedia"}))
                got = regression.floor_for(["a", "b"])
                # sqrt(mean(rsd^2)), so noise_band(., arms=2) is
                # 3*sqrt(rsd_a^2 + rsd_b^2) -- two measured spreads, not one
                # engine's used for both.
                self.assertAlmostEqual(got["rsd"]["W3"], ((0.03**2 + 0.04**2) / 2) ** 0.5)
                self.assertAlmostEqual(regression.noise_band(got["rsd"]["W3"], arms=2),
                                       3 * (0.03**2 + 0.04**2) ** 0.5)
                self.assertEqual(got["dataset"], "dbpedia")
                self.assertEqual(got["arms"], ["a", "b"])
                # A row only one arm measured is not the ratio's spread.
                (regression.RESULTS / "b" / "noise.json").write_text(_json.dumps(
                    {"rsd": {"W3": 0.04}, "reps": {"W3": 3}, "dataset": "dbpedia"}))
                self.assertEqual(set(regression.floor_for(["a", "b"])["rsd"]), {"W3"})
            finally:
                regression.RESULTS = old_results
                regression.DEFAULT_NOISE = old_default

    def test_regression_does_not_judge_rows_whose_qps_changed_meaning(self):
        """0929's W11-steady 956 and 0930's 580 carry one harness hash; the
        second counts the append alone (findings 61)."""
        import argparse as _argparse
        import contextlib as _contextlib
        import io as _io
        import json as _json

        import regression
        with tempfile.TemporaryDirectory() as td:
            old = regression.RESULTS
            regression.RESULTS = Path(td)
            try:
                for lab, qps, basis in (("a", 956.0, None), ("b", 580.0, "write-window")):
                    (Path(td) / lab).mkdir()
                    row = {"id": "W11-steady", "qps": qps}
                    if basis:
                        row["qps_basis"] = basis
                    (Path(td) / lab / "rows.json").write_text(_json.dumps([row]))
                noise = Path(td) / "noise.json"
                noise.write_text(_json.dumps({"rsd": {"W11-steady": 0.01}, "source": "t"}))
                buf = _io.StringIO()
                with _contextlib.redirect_stdout(buf):
                    code = regression.cmd_compare(_argparse.Namespace(
                        baseline="a", candidate="b", noise=str(noise)))
            finally:
                regression.RESULTS = old
        self.assertEqual(code, 0)
        self.assertIn("qps measured differently", buf.getvalue())
        self.assertNotIn("REGRESSION", buf.getvalue())

    def test_segment_claim_finds_qdrant_by_engine_not_by_label(self):
        """A `--dataset` run must relabel both arms, and the split was
        `label != "strawmann"` — so on `sm-dbp100k` vs `qd-dbp100k` it read the
        strawmANN arm's segment count as Qdrant's and published "ef is the same
        unit here" on a run where Qdrant held two segments."""
        report = self.report

        def run(label, engine, n):
            coll = {"collections": [{"collection": "bench2", "segments_count": n}]}
            return report.Run(label, [], "", True, "h", collections=coll,
                              meta={engine: {"present": True}})

        runs = [run("sm-dbp100k", "strawmann", 1), run("qd-dbp100k", "qdrant", 2)]
        note = report.segment_note(runs)
        self.assertIn("qd-dbp100k held 2 segments", note)
        self.assertIn("strawmANN held 1", note)
        self.assertNotIn("same unit here", note)
        # Order on the command line must not decide which arm is which.
        self.assertEqual(report.segment_note(list(reversed(runs))), note)
        # One capture missing is not a measurement that both held one segment.
        half = [run("sm-dbp100k", "strawmann", 1),
                report.Run("qd-dbp100k", [], "", True, "h",
                           meta={"qdrant": {"present": True}})]
        self.assertIn("the cap, not a measurement", report.segment_note(half))

    def test_per_core_pins_collapse_to_the_range_they_cover(self):
        """strawmANN pins each worker to one core, so the real capture on this
        host is nine groups — `0-11 x1, 4 x1, 5 x1, ... 11 x1` — true and
        unreadable, and it buries what a reader wants: those eight workers
        cover exactly the `4-11` that was requested."""
        report = self.report
        raw = "0-11 x1, 4 x1, 5 x1, 6 x1, 7 x1, 8 x1, 9 x1, 10 x1, 11 x1"
        self.assertEqual(report._mask_groups(raw), [("4-11", 8, 8), ("0-11", 1, 12)])
        # A cpuset-bound engine has one group already and must survive intact.
        self.assertEqual(report._mask_groups("4-11 x8"), [("4-11", 8, 8)])
        # Non-contiguous pins keep their gap rather than being smoothed over.
        self.assertEqual(report._mask_groups("4 x1, 6 x1")[0][0], "4,6")
        cell = report._affinity_cell(report.Run(
            "strawmann", [], "", True, "h",
            meta={"engine_affinity": raw, "server_cpus_requested": "4-11"}))
        self.assertIn("observed on 8 threads", cell)
        self.assertNotIn("x1", cell)

    def test_collections_share_one_table_and_mark_a_disagreement(self):
        """One table per collection, seven on sift1m, made the one field that
        differs (Qdrant's segment count) something to find seven times."""
        report = self.report

        def run(label, segs):
            return report.Run(label, [], "", True, "h", meta={"upload_n": 1000},
                              collections={"collections": [
                                  {"collection": c, "points_count": 1000,
                                   "segments_count": segs, "hnsw_m": 16}
                                  for c in ("bench2", "bench6")]})

        html = report.collection_table([run("sm", 1), run("qd", 2)])
        self.assertEqual(html.count("<table"), 1)
        self.assertEqual(html.count("<tr>"), 3)             # header and two rows
        self.assertEqual(html.count('<td class="num differs">1 / 2</td>'), 2)
        self.assertEqual(html.count('<td class="num">1,000</td>'), 2)   # agreed
        self.assertIn("cell reads sm / qd", html)
        # A field no collection reports gets no column at all.
        self.assertNotIn("quantization", html)

    def test_a_folded_pair_is_stamped_by_the_newest_arms_first_pass(self):
        """What the docstring now says, pinned: the archived pages are named by
        it, so a change here renames them."""
        report = self.report
        sm = report.Run("sm", [], "", True, "h", meta={
            "started": "2026-09-24T20:30:20Z",
            "passes": [{"started": "2026-09-24T20:30:20Z"}, {"started": "2026-09-25T02:11:42Z"}]})
        qd = report.Run("qd", [], "", True, "h", meta={
            "started": "2026-09-24T21:52:15Z",
            "passes": [{"started": "2026-09-24T21:52:15Z"}, {"started": "2026-09-25T03:33:51Z"}]})
        self.assertEqual(report.run_stamp([sm, qd]), "2026-09-24-2152")

    def test_a_collection_read_mid_ingest_before_its_drop_is_not_a_disagreement(self):
        """0925: Qdrant's bench1 was read back seconds after W1's unwaited
        upload, at 988,196 points and 5 segments, then dropped at 990,000. The
        table marked it as the engines disagreeing."""
        report = self.report

        def run(label, pts, segs, stamp):
            return report.Run(label, [], "", True, "h",
                              meta={"upload_n": 990000, "harness": stamp},
                              collections={"collections": [
                                  {"collection": c, "points_count": pts,
                                   "segments_count": segs} for c in ("bench1", "bench2")]})

        settled = {"engine_settle": {"dropped_not_settled": ["W1"]}}
        html = report.collection_table([run("sm", 990000, 1, settled),
                                        run("qd", 988196, 5, settled)])
        bench1 = html.split('<td class="wid">bench1</td>', 1)[1].split("</tr>", 1)[0]
        bench2 = html.split('<td class="wid">bench2</td>', 1)[1].split("</tr>", 1)[0]
        self.assertIn("990,000 / 988,196", bench1)
        self.assertNotIn("differs", bench1)
        self.assertIn("differs", bench2)          # every other collection as before
        self.assertIn("<b>bench1</b> was read back straight after its row", html)
        # A run from before the drop settled on bench1: its read-back is an end
        # state, and a difference in it is one.
        html = report.collection_table([run("sm", 990000, 1, {}), run("qd", 988196, 5, {})])
        bench1 = html.split('<td class="wid">bench1</td>', 1)[1].split("</tr>", 1)[0]
        self.assertIn("differs", bench1)
        self.assertNotIn("mid-ingest", html)

    def test_capture_after_the_mutating_rows_is_flagged(self):
        """`collections.json` is read back last, so for a collection W11
        appends to it describes a state no search row was measured in: bench2
        read 1,200,000 points beside recall and throughput taken at 1,000,000."""
        report = self.report

        def run(label, points):
            return report.Run(
                label, [], "", True, "h",
                # `w11_n` lives only under `harness` in a real `run.json`,
                # which is where reading the top level alone lost the clause.
                meta={"upload_n": 1_000_000, "harness": {"w11_n": 200_000}},
                collections={"collections": [{"collection": "bench2",
                                              "points_count": points,
                                              "segments_count": 1}]})

        runs = [run("strawmann", 1_200_000), run("qdrant", 1_200_000)]
        html = report.collection_table(runs)
        self.assertIn("Captured after the mutating rows", html)
        self.assertIn("1,200,000 against 1,000,000 uploaded", html)
        self.assertIn("W11's 200,000 appended points", html)
        # A collection nothing appended to carries no banner.
        clean = [run("strawmann", 1_000_000), run("qdrant", 1_000_000)]
        self.assertNotIn("Captured after", report.collection_table(clean))
        # A surplus that is not W11's is still reported, without naming it.
        odd = [run("strawmann", 1_050_000), run("qdrant", 1_000_000)]
        h = report.collection_table(odd)
        self.assertIn("Captured after", h)
        self.assertNotIn("W11's", h)

    def test_apply_skips_offline_cpus(self):
        """`apply` printed twelve "Device or resource busy" lines on a host it
        had just configured correctly: SMT off leaves the sibling threads
        offline, and an offline CPU keeps its cpufreq directory, so
        `Path.exists()` passes and the write is refused."""
        import importlib
        setup = importlib.import_module("setup")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n, online in ((0, None), (1, "1"), (2, "0")):
                d = root / f"cpu{n}" / "cpufreq"
                d.mkdir(parents=True)
                (d / "scaling_governor").write_text("performance\n")
                if online is not None:
                    (root / f"cpu{n}" / "online").write_text(online + "\n")
            gov = lambda n: root / f"cpu{n}" / "cpufreq" / "scaling_governor"
            # cpu0 has no `online` file because it cannot be offlined.
            self.assertTrue(setup.cpu_is_online(gov(0)))
            self.assertTrue(setup.cpu_is_online(gov(1)))
            self.assertFalse(setup.cpu_is_online(gov(2)))

    def test_time_to_green_reads_index_wait(self):
        fmt = next(f for name, f, _, _ in self.report.WORKLOAD_METRICS if name == "time to Green")
        raw = next(r for name, _, r, _ in self.report.WORKLOAD_METRICS if name == "time to Green")
        # A real-shaped W2 row: the flag is a bool, the duration is index_wait_s.
        w2 = {"id": "W2", "status": "ok", "wall_s": 41.2, "upload_s": 38.1, "index_wait_s": 3.01,
              "time_to_green_floored": True}
        self.assertEqual(fmt(w2), "3.0 s (at bfb's polling floor)")
        self.assertEqual(raw(w2), 3.01)
        w2 = {**w2, "index_wait_s": 12.4, "time_to_green_floored": False}
        self.assertEqual(fmt(w2), "12.4 s")
        self.assertEqual(fmt({"id": "W3", "status": "ok"}), "-")

    def test_a_floor_from_another_environment_bands_nothing_on_the_page(self):
        """`compare.parity_band` refuses a floor whose `env_hash` disagrees
        with the rows (findings 46); the page did not, so it printed a bare
        ratio and "clears the noise floor" under it from the refused floor."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], sw_a=[], sw_b=[])
            noise = report.ROOT / "bench/results/noise.json"
            noise.parent.mkdir(parents=True, exist_ok=True)
            floor = {"rsd": {"W3": 0.001}, "reps": {"W3": 6}, "source": "t",
                     "discarded": [], "arms": ["a", "b"]}
            # `compare.env_matches` reads the arms' `run.json`, which the
            # fixture writes without a hash: stamp both arms.
            for r in runs:
                rj = report.ROOT / "bench/results" / r.label / "run.json"
                rj.write_text(json.dumps({**json.loads(rj.read_text()), "env_hash": "e1"}))
            noise.write_text(json.dumps({**floor, "env_hash": "e1"}))
            self.assertEqual(report.load_noise(runs), {"W3": 0.001})
            noise.write_text(json.dumps({**floor, "env_hash": "0000000000000000"}))
            self.assertEqual(report.load_noise(runs), {})
            self.assertIn("environment hash", report.noise_refusal(runs))
            # The provenance says why, and the page neither describes the
            # refused floor as the one the cells used nor hides the reason.
            self.assertIn("environment hash", report.noise_provenance(runs)["stamp_note"])
            html = report.build(runs, "t")
            self.assertNotIn("sits inside the run-to-run noise", html)
            self.assertIn("measured under another environment hash", html)

    def test_the_page_describes_the_folded_floor_the_cells_use(self):
        """`build` passed the global `noise.json` to the method note while the
        cells read each label's folded floor: with no global file the note
        never rendered, though every cell was banded."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], sw_a=[], sw_b=[])
            self.assertFalse((report.ROOT / "bench/results/noise.json").exists())
            for r in runs:
                (report.ROOT / "bench/results" / r.label / "noise.json").write_text(
                    json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 3},
                                "source": f"{r.label}: median of 3", "discarded": [],
                                "harness_hash": stamp_hash(good_stamp()), "n_dirs": 3,
                                "dataset": "sift1m"}))
            self.assertEqual(set(report.load_noise(runs)), {"W3"})
            self.assertIn("sits inside the run-to-run noise", report.build(runs, "t"))

    def test_two_conformance_rows_license_no_comparison_on_the_card(self):
        """`compare.licence` refuses a pair whose arms carry different rows;
        the card took the first arm's and said "licensed" under UNLICENSED."""
        with tempfile.TemporaryDirectory() as tmp:
            other = {**CONF_T3, "hash": "other-hash"}
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], conf_a=CONF_T3, conf_b=other)
            lic = report.licence_of(runs)
            self.assertFalse(lic["comparative"])
            self.assertIn("different conformance rows", lic["headline"])
            html = report.build(runs, "t")
            self.assertNotIn("comparison is licensed", html)
            # One rule: the card and `compare.licence` read the row and the
            # refusal from `compare.conformance_row`, not two copies of it.
            compare = importlib.import_module("compare_licence")
            with mock.patch.object(compare, "conformance_row",
                                   return_value=(CONF_T3, False)):
                self.assertTrue(report.licence_of(runs)["comparative"])
                self.assertEqual(compare.licence("a", "b")["banner"], "")

    def test_a_floor_from_one_engine_bands_nothing(self):
        """A ratio's band is both arms' spread, and one arm's is not it.

        Findings 38: `noise.json` here was six passes of strawmANN, giving W3
        an RSD of 0.46%, and it banded a strawmANN-vs-Qdrant ratio on a row
        where Qdrant's own spread over twelve runs is 13.16% — 934 to 1,806
        qps. Unlike a missing `dataset`, a missing `arms` cannot mean "maybe
        both": a floor is measured over one label's repetitions.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)],
                                          [_row("W3", 2000)], sw_a=[], sw_b=[])
            noise = report.ROOT / "bench/results/noise.json"
            noise.parent.mkdir(parents=True, exist_ok=True)
            floor = {"rsd": {"W3": 0.001}, "reps": {"W3": 6}, "source": "t",
                     "discarded": []}

            # Both arms: the floor applies.
            noise.write_text(json.dumps({**floor, "arms": ["a", "b"]}))
            self.assertEqual(report.load_noise(runs), {"W3": 0.001})
            self.assertIsNone(report.noise_refusal(runs))

            # One arm: refused, and the page says whose spread it was.
            noise.write_text(json.dumps({**floor, "arms": ["a"]}))
            self.assertEqual(report.load_noise(runs), {})
            self.assertIn("measured on a", report.noise_refusal(runs))

            # Unattributed: also refused.
            noise.write_text(json.dumps(floor))
            self.assertEqual(report.load_noise(runs), {})
            self.assertIn("does not say which engine",
                          report.noise_refusal(runs))

            # The page and the README tables ask one gate: what `compare`
            # refuses, the page refuses, and the other way round.
            noise.write_text(json.dumps({**floor, "arms": ["a", "b"]}))
            cmp = sys.modules["compare_licence"]
            with mock.patch.object(cmp, "floor_covers", return_value=False):
                self.assertEqual(report.load_noise(runs), {})
            self.assertEqual(cmp.floor_refused(json.loads(noise.read_text()), "a", "b"), None)

    def test_a_native_qdrant_is_identified_by_commit_not_reported_as_unknown(self):
        """A native binary is the best-identified engine this harness runs.

        `run.json` records its path, sha256, commit and dirty flag. Until
        the provenance table ignored all of it and printed "image
        unknown, digest unknown" -- which reads as "we do not know what ran"
        for the one kind of run where it is known best. `--perf` requires the
        binary, so every perf report said so.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            runs[1].meta["qdrant"] = {
                "image": None, "digest": None, "version": "1.19.1-dev",
                "network": "native", "binary": "/opt/qdrant/target/release/qdrant",
                "binary_sha256": "c64dc861c55772dc", "commit": "ff8f3da842d0",
                "dirty": False}
            html = report.build(runs, "t")
            self.assertIn("c64dc861c55772dc", html)
            self.assertIn("ff8f3da842d0", html)
            self.assertIn("pinned by commit", html)
            self.assertNotIn("image unknown", html)
            self.assertNotIn("userland proxy", html)
            # A dirty tree is a different build, and the commit says so.
            runs[1].meta["qdrant"]["dirty"] = True
            self.assertIn("ff8f3da842d0-dirty", report.build(runs, "t"))
            # The container path is unchanged: image and digest, no commit pill.
            runs[1].meta["qdrant"] = {
                "image": "qdrant/qdrant:v1.19.0", "digest": "sha256:abc",
                "version": "1.19.0", "network": "host"}
            html = report.build(runs, "t")
            self.assertIn("qdrant/qdrant:v1.19.0", html)
            self.assertNotIn("pinned by commit", html)

    def test_a_binary_older_than_its_checkout_is_not_pinned_by_that_commit(self):
        """0925 ran the binary 0924 built at 878843e6e after the checkout had
        moved to 2874d0f1d. run.json said so (`binary_predates_commit`), and
        the page printed `commit 2874d0f1dbfa` beside "pinned by commit"."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            runs[1].meta["qdrant"] = {
                "image": None, "digest": None, "version": "1.19.2-dev",
                "network": "native", "binary": "/opt/qdrant/target/release/qdrant",
                "binary_sha256": "dbeb0f73dea2d371", "commit": "2874d0f1dbfa",
                "dirty": False, "binary_predates_commit": True}
            html = report.build(runs, "t")
            self.assertIn("dbeb0f73dea2d371", html)
            self.assertIn("predates checkout <code>2874d0f1dbfa</code>", html)
            self.assertNotIn("pinned by commit", html)
            self.assertNotIn("commit <code>2874d0f1dbfa</code>", html)

    def test_a_binary_outside_a_checkout_is_not_pinned_by_commit(self):
        """0927 ran a copy under ~/.cache with no .git around it, and the page
        printed "commit unknown" beside "pinned by commit"."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            runs[1].meta["qdrant"] = {
                "image": None, "digest": None, "version": "1.19.2-dev",
                "network": "native", "binary": "/cache/qdrant-dbeb0f73/qdrant",
                "binary_sha256": "dbeb0f73dea2d371"}
            html = report.build(runs, "t")
            self.assertIn("no checkout around the binary", html)
            self.assertIn("sha256 is the identity", html)
            self.assertNotIn("pinned by commit", html)
            # The banner's build, when recorded, is named as the banner's.
            runs[1].meta["qdrant"].update(commit="878843e6", commit_source="server banner")
            html = report.build(runs, "t")
            self.assertIn("build <code>878843e6</code> (from the server's banner", html)
            self.assertNotIn("pinned by commit", html)
            # A sidecar's commit is named as the sidecar's (1102).
            runs[1].meta["qdrant"].update(
                commit="e5fa1f3ce", commit_source="sidecar qdrant-dev-e5fa1f3ce.json")
            html = report.build(runs, "t")
            self.assertIn("(from sidecar qdrant-dev-e5fa1f3ce.json, written beside the copy", html)
            self.assertNotIn("pinned by commit", html)

    def test_a_copied_qdrant_binary_takes_its_profile_from_a_sidecar(self):
        """`qdrant-ab/bin/qdrant-dev-*` is a copy out of `target/release/`, so
        the layout the profile was read from is gone."""
        import importlib
        provenance = importlib.import_module("provenance")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "qdrant-dev-d6d3bd35b"
            exe.write_bytes(b"#!/bin/true\n")
            self.assertEqual(provenance.binary_sidecar(exe), {})
            (Path(tmp) / "qdrant-dev-d6d3bd35b.json").write_text(
                '{"cargo_profile": "release", "commit": "d6d3bd35b", "built_at": "x"}')
            self.assertEqual(provenance.binary_sidecar(exe),
                             {"cargo_profile": "release", "commit": "d6d3bd35b",
                              "commit_source": "sidecar qdrant-dev-d6d3bd35b.json"})

    def test_a_native_qdrant_shows_its_cargo_profile(self):
        """`target/perf/qdrant` is release without LTO; the page showed only
        the path, and the Qdrant arm lost 4-13% against a fat-LTO
        binary with nothing on the page saying which profile ran."""
        import importlib
        from unittest import mock
        provenance = importlib.import_module("provenance")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "qdrant" / "target" / "perf" / "qdrant"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"#!/bin/true\n")
            # No REST probe: a Qdrant of the user's own may be up on :6333.
            with mock.patch.object(provenance.Path, "resolve", return_value=exe), \
                 mock.patch.object(provenance, "file_digest", return_value="ab" * 32), \
                 mock.patch.object(provenance, "_run", return_value=""), \
                 mock.patch.object(provenance.urllib.request, "urlopen",
                                   side_effect=OSError("no probe")):
                got = provenance.qdrant_native_build(1)
            self.assertEqual(got["cargo_profile"], "perf")
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            runs[1].meta["qdrant"] = {
                "image": None, "digest": None, "version": "1.19.1-dev",
                "network": "native", "binary": str(exe), "cargo_profile": "perf",
                "binary_sha256": "c1876e7ee060723c", "commit": "c2bf88e0c34d"}
            self.assertIn("cargo profile <code>perf</code>", report.build(runs, "t"))

    def test_a_qdrant_binary_older_than_its_checkouts_head_is_recorded_as_such(self):
        """`commit` is read from the checkout at run time, not from the binary,
        so it names whatever HEAD happens to be — and that was a
        commit dated a day *after* `target/release/qdrant` was built. `dirty`
        was true and says "this may not be what the commit describes"; it cannot
        say "this certainly is not", and only `binary_sha256` showed the file
        was byte-identical to the previous run's.

        One-way, as `workloads.stale_bfb_binary` is: older than the commit means
        certainly not from it, newer means only possibly from it, and no
        timestamp means no verdict rather than a clean one.
        """
        import importlib
        from unittest import mock
        provenance = importlib.import_module("provenance")
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "qdrant"
            (repo / ".git").mkdir(parents=True)
            exe = repo / "target" / "release" / "qdrant"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"#!/bin/true\n")
            os.utime(exe, (1_757_000_000, 1_757_000_000))

            def at(commit_ts):
                return mock.patch.object(provenance, "_run",
                                         lambda cmd, **kw: str(commit_ts)
                                         if "show" in cmd else "")

            # Committed after the binary was built: impossible provenance.
            with at(1_757_100_000):
                self.assertIs(provenance.qdrant_binary_predates_head(exe), True)
            # Committed before it: the timestamps allow it, which is not proof.
            with at(1_756_900_000):
                self.assertIs(provenance.qdrant_binary_predates_head(exe), False)
            # No timestamp to be had is the absence of a check.
            with mock.patch.object(provenance, "_run", return_value=""):
                self.assertIsNone(provenance.qdrant_binary_predates_head(exe))
            # A binary in no git tree gets no verdict either.
            loose = Path(tmp) / "qdrant-loose"
            loose.write_bytes(b"#!/bin/true\n")
            self.assertIsNone(provenance.qdrant_binary_predates_head(loose))

    def test_the_verdict_tool_refuses_a_floor_from_another_corpus_or_environment(self):
        """`cmd_compare` read the global floor with no dataset or env_hash and
        printed REGRESSION (30%) from a floor measured on another corpus."""
        import json as _json

        import regression
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench/results").mkdir(parents=True)
            old_results, regression.RESULTS = regression.RESULTS, root / "bench/results"
            try:
                for lab in ("base", "cand"):
                    d = regression.RESULTS / lab
                    d.mkdir()
                    (d / "run.json").write_text(_json.dumps(
                        {"dataset": {"name": "dbpedia"}, "env_hash": "e1", "engine_comm": "strawmann"}))
                    (d / "rows.json").write_text(_json.dumps([{"id": "W3", "qps": 100.0, "when": "2026-09-01T00:00:00Z"}]))
                n = regression.Noise.from_dict({"rsd": {"W3": 0.1}, "reps": {"W3": 3}, "source": "s",
                                                "dataset": "sift1m", "env_hash": "e1",
                                                "arms": ["strawmann"]})
                self.assertEqual(n.dataset, "sift1m")
                why = regression.floor_refusals(n, ["base", "cand"])
                self.assertEqual(len(why), 1)
                self.assertIn("sift1m", why[0])
                same = regression.Noise.from_dict({"rsd": {"W3": 0.1}, "reps": {}, "source": "s",
                                                   "dataset": "dbpedia", "env_hash": "e2",
                                                   "arms": ["strawmann"]})
                self.assertIn("environment hash", regression.floor_refusals(same, ["base", "cand"])[0])
                ok = regression.Noise.from_dict({"rsd": {"W3": 0.1}, "reps": {}, "source": "s",
                                                 "dataset": "dbpedia", "env_hash": "e1",
                                                 "arms": ["strawmann"]})
                self.assertEqual(regression.floor_refusals(ok, ["base", "cand"]), [])
                # And a measured floor records both keys, so it can be refused later.
                m = regression.measure_noise([regression.RESULTS / "base", regression.RESULTS / "cand"], "s")
                self.assertEqual((m.dataset, m.env_hash), ("dbpedia", "e1"))
            finally:
                regression.RESULTS = old_results

    def test_noise_text_derives_from_noise_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)],
                                          sw_a=[], sw_b=[])
            self.assertEqual(report.noise_provenance(runs), {})
            noise = report.ROOT / "bench/results/noise.json"
            noise.write_text(json.dumps({
                "rsd": {"W3": 0.02}, "reps": {"W3": 6}, "source": "nf (6 repetitions)",
                "discarded": [], "harness_hash": stamp_hash(good_stamp()), "n_dirs": 6,
                "arms": ["a", "b"]}))
            prov = report.noise_provenance(runs)
            self.assertEqual((prov["passes"], prov["discarded"]), (6, 0))
            self.assertEqual(prov["stamp_note"], "")
            html = report.build(runs, "t")
            # Six passes over two engines is three each, and it says so.
            self.assertIn("3 identical passes per engine", " ".join(html.split()))
            self.assertIn("0 discarded as contaminated", html)
            # A floor's arms are process names; the page names engines.
            noise.write_text(json.dumps({**json.loads(noise.read_text()),
                                         "arms": ["strawmann", "qdrant-dev-e58b"]}))
            self.assertEqual(report.noise_provenance(runs)["arms"], ["strawmANN", "Qdrant"])
            noise.write_text(json.dumps({
                "rsd": {"W3": 0.02}, "reps": {"W3": 6}, "source": "nf (6 repetitions)",
                "discarded": [], "harness_hash": stamp_hash(good_stamp()), "n_dirs": 6,
                "arms": ["a", "b"]}))
            self.assertNotIn("six identical passes, one discarded", html)
            noise.write_text(json.dumps({
                "rsd": {"W3": 0.02}, "reps": {"W3": 5}, "source": "nf",
                "discarded": ["rep3: W3"], "arms": ["a", "b"],
                "harness_hash": stamp_hash(good_stamp(metric="Cosine"))}))
            prov = report.noise_provenance(runs)
            self.assertEqual((prov["passes"], prov["discarded"]), (6, 1))
            self.assertIn("different harness stamp than a and b", prov["stamp_note"])

    def test_chart_labels_use_the_tables_purpose_and_the_note_is_not_doubled(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp), [_row("W5", 800), _row("W10-ef32", 9000, ef=32)],
                [_row("W5", 400), _row("W10-ef32", 4500, ef=32)])
            fig_html = report.chart_throughput(runs, df)["html"]
            self.assertIn("distinct dataset queries per request", fig_html)   # §4's own words
            note = report.chart_ef_sweep(runs, df)["note"]
            self.assertEqual(note.count("visits against strawmANN's 128"), 1)

    def test_throughput_table_prints_what_compare_prints(self):
        # Same fixture, two renderings: the HTML ratio is compare's, and its
        # refusals and banners are compare's too.
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            mods = _reload(Path(tmp))
            report = importlib.reload(self.report)
            sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
            w11 = dict(recall_joinable=False, ratio_policy="search-during-write; no recall join")
            fx.label("a", [_row("W3", 4000), _row("W4", 8000), _row("W5", 800, foreign="rustc(100%)"),
                           _row("W11", 100, **w11)], good_stamp(), CONF_T3, sw)
            fx.label("b", [_row("W3", 2000), _row("W4", 4000, stamp=good_stamp(queries=1)),
                           _row("W5", 400), _row("W11", 50, **w11)], good_stamp(), CONF_T3, sw)
            mods["compare"]._RECALL_CACHE.clear()
            runs = [report.load_run("a"), report.load_run("b")]
            html = report.throughput_table(runs, report.frame(runs))
            cmp = mods["compare"]
            rows = {r.id: r for r in cmp.joined("a", "b", cmp.load("a"), cmp.load("b"))}
            self.assertEqual(rows["W3"].ratio, "2.00x")
            self.assertIn(">2.00x", html)
            self.assertEqual(rows["W4"].ratio, "-")
            self.assertNotIn("2.00x</td>", html.split("W4", 1)[1].split("</tr>", 1)[0])
            self.assertIn("re-run under a different harness", html)
            self.assertEqual(rows["W5"].ratio, "-")
            self.assertIn("a contaminated: rustc(100%)", html)
            self.assertIn("search-during-write; no recall join", html)
            self.assertNotIn("STALE", html)
            # A stale, unlicensed pair: no ratio anywhere, both banners above the table.
            fx.label("a", [_row("W3", 4000)], good_stamp(), CONF_T2, sw)
            fx.label("b", [_row("W3", 2000)], good_stamp(metric="Cosine"), CONF_T2, sw)
            mods["compare"]._RECALL_CACHE.clear()
            runs = [report.load_run("a"), report.load_run("b")]
            html = report.throughput_table(runs, report.frame(runs))
            self.assertIn("STALE", html)
            self.assertIn("NOT A LICENSED COMPARATIVE CLAIM", html)
            self.assertNotIn("2.00x", html)


class LevelSeedNoteTests(ReportCase):
    """The page names the seed its graphs were drawn at.

    §8.7 provenance. The note once claimed the seed was worth 0.00216 of
    recall@10, from a table that did not reproduce; it now says what was
    re-measured, and must not repeat the old figure.
    """

    def _run(self, label, builds):
        return self.report.Run(label, [], "", False, "h",
                               meta={"graph_builds": builds})

    def test_the_seed_is_named(self):
        r = self._run("sm-x", [{"nodes": 10, "unreachable": 0, "seed": "57ea3111"},
                               {"nodes": 10, "unreachable": 1, "seed": "57ea3111"}])
        note = self.report._graph_quality_note([r])
        self.assertIn("Level seed: sm-x 0x57ea3111", note)
        self.assertIn("within 0.00003", note)
        self.assertNotIn("0.00216", note)

    def test_an_engine_that_records_no_seed_is_not_described(self):
        """Qdrant draws levels from a thread-local RNG seeded by the OS, so it
        has no seed to name and the note must not invent one."""
        r = self._run("qd-x", [{"nodes": 10, "unreachable": 0}])
        note = self.report._graph_quality_note([r])
        self.assertIn("unreachable nodes", note)
        self.assertNotIn("Level seed", note)

    def test_two_seeds_in_one_arm_are_called_out(self):
        r = self._run("sm-x", [{"nodes": 10, "unreachable": 0, "seed": "1"},
                               {"nodes": 10, "unreachable": 0, "seed": "2"}])
        note = self.report._graph_quality_note([r])
        self.assertIn("2 DIFFERENT SEEDS", note)


class ReportNamingTests(ReportCase):
    """One page per (dataset, labels), and no page across two datasets.

    `report.html` was one path for every combination of engine, arm and corpus,
    so the second render silently replaced the first. `recall.json` made the
    same mistake one directory down and it cost real time, which is why
    `recall_path` is keyed by (label, dataset, collection, limit).
    """

    def _runs(self, tmp: Path, **labels_to_dataset):
        fx = Fixture(tmp)
        mods = _reload(tmp)
        report = importlib.reload(self.report)
        for label, dataset in labels_to_dataset.items():
            fx.label(label, [_row("W3", 1000)], good_stamp(), CONF_T3,
                     [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))],
                     dataset=dataset)
        mods["compare"]._RECALL_CACHE.clear()
        return report, [report.load_run(x) for x in labels_to_dataset]

    def test_the_name_carries_the_dataset_every_label_and_the_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), a="dbpedia-openai-1m", b="dbpedia-openai-1m")
            self.assertEqual(report.default_out(runs).name,
                             "report-dbpedia-openai-1m-a-vs-b-2026-08-20-0900.html")
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), solo="sift1m")
            self.assertEqual(report.default_out(runs).name,
                             "report-sift1m-solo-2026-08-20-0900.html")

    def test_the_same_labels_on_two_days_are_two_files(self):
        """The reason the day is in the name at all.

        `fullrun.py` defaults to `strawmann`/`qdrant` every night, so without
        the date a week of comparisons rendered to one path and each night
        silently replaced the one before it.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), a="sift1m", b="sift1m")
            monday = report.default_out(runs).name
            for r in runs:
                r.meta["started"] = "2026-08-27T21:40:11Z"
            self.assertNotEqual(report.default_out(runs).name, monday)
            self.assertEqual(report.default_out(runs).name,
                             "report-sift1m-a-vs-b-2026-08-27-2140.html")

    def test_the_same_labels_twice_in_one_day_are_two_files(self):
        """The reason the minute is in the name, not just the day.

        A day holds more than one run of one pair: a settled SIFT
        pair was measured over the labels an unsettled pair had used that
        morning, and the second render would have replaced the first in place.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), a="sift1m", b="sift1m")
            for r in runs:
                r.meta["started"] = "2026-08-29T09:12:00Z"
            morning = report.default_out(runs).name
            for r in runs:
                r.meta["started"] = "2026-08-29T16:03:29Z"
            self.assertNotEqual(report.default_out(runs).name, morning)
            self.assertEqual(morning, "report-sift1m-a-vs-b-2026-08-29-0912.html")
            self.assertEqual(report.default_out(runs).name,
                             "report-sift1m-a-vs-b-2026-08-29-1603.html")

    def test_re_rendering_one_run_keeps_its_path(self):
        """The other half: the minute is the *run's*, so a render is idempotent.

        Keying on the clock would separate two runs too, and would also spray a
        fresh copy of one run on every render -- leaving the reader to guess
        which of five identical pages is current.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), a="sift1m", b="sift1m")
            self.assertEqual(report.default_out(runs), report.default_out(runs))

    def test_arms_straddling_midnight_are_filed_under_the_later_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), a="sift1m", b="sift1m")
            runs[0].meta["started"] = "2026-08-26T23:52:00Z"
            runs[1].meta["started"] = "2026-08-27T00:31:00Z"
            self.assertEqual(report.default_out(runs).name,
                             "report-sift1m-a-vs-b-2026-08-27-0031.html")

    def test_an_unstamped_run_is_dated_by_its_rows_not_by_today(self):
        """`started` postdates some result directories, and re-renders happen.

        Either would put August's numbers under the day someone re-rendered
        them, which is the confusion the date is here to remove.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), a="sift1m")
            del runs[0].meta["started"]
            rows = report.ROOT / "bench/results/a/rows.json"
            when = calendar.timegm(time.strptime("2026-07-04T18:00:00Z",
                                                 "%Y-%m-%dT%H:%M:%SZ"))
            os.utime(rows, (when, when))
            self.assertEqual(report.default_out(runs).name,
                             "report-sift1m-a-2026-07-04-1800.html")

    def test_a_run_predating_the_field_is_sift1m(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs = self._runs(Path(tmp), a="sift1m")
            del runs[0].meta["dataset"]
            self.assertEqual(report.datasets_of(runs), ["sift1m"])

    def test_two_datasets_on_one_page_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, _ = self._runs(Path(tmp), a="sift1m", b="dbpedia-openai-1m")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = report.main(["report.py", "a", "b"])
            self.assertEqual(code, 2)
            self.assertIn("sift1m", err.getvalue())
            self.assertIn("dbpedia-openai-1m", err.getvalue())
            # Refused before writing: a rendered page would be read as a
            # comparison, and its ratios would be about the corpora.
            self.assertEqual(list((Path(tmp) / "bench/results").glob("*.html")), [])

    def test_one_dataset_renders_to_the_keyed_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, _ = self._runs(Path(tmp), a="sift1m", b="sift1m")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(report.main(["report.py", "a", "b"]), 0)
            written = report.ROOT / "bench/results/report-sift1m-a-vs-b-2026-08-20-0900.html"
            self.assertTrue(written.exists(), out.getvalue())
            self.assertIn("<title>strawmANN benchmark on sift1m: a vs b</title>",
                          written.read_text())
            # The path is printed, because `fullrun.py` no longer computes it.
            self.assertIn(str(written), out.getvalue())


class NetworkPathTests(unittest.TestCase):
    """Which engines are told they pay Docker's proxy tax, and which are not.

    Finding 26 measured what publishing a container port costs: a userland
    process relaying every gRPC byte, charged to neither engine. The pill that
    reports it is a claim about the request path, and getting it wrong in the
    permissive direction understates one engine's numbers.
    """

    def setUp(self):
        self.rep = importlib.import_module("report")

    def test_a_native_binary_is_not_behind_a_published_port(self):
        """`--perf` requires the native binary, so this fired on every perf run.

        `engines.QdrantBinary` records `network: native`. Only `host` was
        special-cased, so `native` fell through to the published-port branch
        and the report told the reader a userland proxy relayed every request
        to a process that had no container anywhere near it.
        """
        got = self.rep._network_path("native")
        self.assertIn("pill ok", got)
        self.assertNotIn("userland proxy", got)
        self.assertNotIn("published port", got)

    def test_classify_network_covers_the_open_docker_value_space(self):
        """The raw value is open; the classification is the closed set.

        `run.json` carries `native` or whatever `docker inspect` reports, and
        that is any network name someone created. What every reader needs is
        the four cases that differ, so the mapping happens once here instead of
        as a string compare at each use — which is how `native` came to be
        reported as a published port.
        """
        import importlib
        prov = importlib.import_module("provenance")
        NP = prov.NetworkPath
        for raw, want in (("native", NP.native),
                          ("host", NP.host),
                          ("bridge", NP.published),
                          ("my-custom-net", NP.published),
                          (" host ", NP.host),          # docker pads its output
                          (None, NP.unknown),
                          ("", NP.unknown),
                          ("   ", NP.unknown)):
            self.assertIs(prov.classify_network(raw), want, f"{raw!r}")

        # Anything not `native` or `host` must classify as published rather
        # than as unknown: an unrecognised network is a mapped port, and
        # reporting it as "not recorded" would drop finding 26's caveat.
        self.assertIs(prov.classify_network("weird"), NP.published)

    def test_host_networking_and_a_published_port_still_read_as_before(self):
        host = self.rep._network_path("host")
        self.assertIn("pill ok", host)
        self.assertNotIn("userland proxy", host)
        # Anything else is a published port, which is the case finding 26 is
        # about and must keep saying so.
        for mode in ("bridge", "published"):
            bad = self.rep._network_path(mode)
            self.assertIn("pill bad", bad)
            self.assertIn("userland proxy", bad)
        # Not recorded at all: still bad, because every such run published one.
        unknown = self.rep._network_path(None)
        self.assertIn("pill bad", unknown)


class InstrumentTests(ReportCase):
    """The counters beside the rate: switches, stalls and hardware.

    Every test here is about a *blank*. Each of these columns has more than one
    way of having no number — not collected by this kernel, not this engine's
    cgroup, not implemented by this part, multiplexed and therefore
    extrapolated, or simply measured before the column existed — and each of
    them, printed as a zero, is a specific and wrong claim about a machine.
    """

    def _runs(self, *rowsets):
        return [self.report.Run(f"e{i}", list(rows), "", True, "h")
                for i, rows in enumerate(rowsets)]

    def test_voluntary_switches_are_shown_beside_involuntary(self):
        """Both, because they mean opposite things and only the pair reads.

        The voluntary count has been on every row since `procstat` grew the
        scheduler fields, and the table printed only the involuntary one — so
        the free proxy for lock contention was measured, stored and never
        displayed.
        """
        report = self.report
        rows = [_row("W3", 100.0, ctx_switches_voluntary=196246,
                     ctx_switches_involuntary=51, cpu_user_s=8.0, wall_s=8.0)]
        html = report.scheduler_rows_table(self._runs(rows))
        self.assertIn("196,246 / 51", html)
        self.assertIn("switches vol/invol", html)
        # One measured and one not is not a zero for the missing one.
        half, _ = report._switches_cell({"ctx_switches_voluntary": 7})
        self.assertEqual(half, "7 / ?")
        self.assertEqual(report._switches_cell({}), ("-", False))

    def test_coverage_is_shown_only_where_it_explains_a_dash(self):
        """The cause, printed beside the effect, and nowhere else.

        A coverage badge on every healthy row is a column of noise that hides
        the one row where the thread-summed counters were withheld.
        """
        report = self.report
        text, _ = report._threads_cell({"threads": 10.0, "sched_coverage": 0.0085})
        self.assertIn("1%", text)
        clean, _ = report._threads_cell({"threads": 10.0, "sched_coverage": 1.0})
        self.assertEqual(clean, "10")
        # Banked: the columns are complete, so no warning, and it says why.
        banked, _ = report._threads_cell({"threads": 45.0, "sched_coverage": 0.0,
                                          "sched_sampled": 1.0})
        self.assertIn("0% (exited threads counted)", banked)
        self.assertNotIn("warn", banked)

    def test_pressure_says_which_kind_of_blank_it_is(self):
        """Four answers, and a row measured before the column existed is one.

        Reporting `unrecorded` as "this kernel has no PSI" would make a claim
        about the host out of the absence of a field.
        """
        report = self.report
        runs = self._runs([_row("W3", 1.0, psi_scope="engine")],
                          [_row("W3", 1.0, psi_scope="shared")],
                          [_row("W3", 1.0)])
        self.assertEqual(list(report.psi_scopes(runs).values()),
                         ["engine", "shared", "unrecorded"])

    def test_stall_columns_withhold_what_they_could_not_measure(self):
        report = self.report
        measured = _row("W3", 1.0, psi_scope="engine", psi_io_some_s=0.25,
                        psi_io_full_s=0.0, blkio_delay_s=0.5)
        html = report.stalls_rows_table(self._runs([measured]))
        self.assertIn("250 / 0 ms", html)
        self.assertIn("500 ms", html)
        # `task_delayacct=0` is the common case and reads as a permanent zero
        # in /proc; the harness stores None and the table must not fill it in.
        unmeasured = _row("W3", 1.0, psi_scope="shared", blkio_delay_s=None,
                          runqueue_wait_s=0.01)
        html = report.stalls_rows_table(self._runs([unmeasured]))
        self.assertNotIn("0 ms</td>", html.replace("10.0 ms", ""))
        # A run with nothing to say produces no section at all, rather than a
        # table of dashes.
        self.assertEqual(report.stalls_rows_table(self._runs([_row("W3", 1.0)])), "")

    def test_hardware_table_is_per_query_and_absent_without_counters(self):
        report = self.report
        self.assertEqual(report.hardware_rows_table(self._runs([_row("W3", 1.0)])), "")
        # A real `-p 1` search row, counters and all.
        row = _row("W3", 1.0, n_queries=50_000, perf_set="default",
                   perf_cycles=13_135_706_338.0, perf_instructions=16_849_722_545.0,
                   perf_ref_cycles=13_037_924_580.0, perf_ref_hz=1.9958e9,
                   perf_task_clock_s=7.548, perf_branch_misses=89_997_470.0,
                   perf_dtlb_walks=33_837_357.0)
        html = report.hardware_rows_table(self._runs([row]))
        self.assertIn("1.28", html)          # IPC
        self.assertIn("2.01", html)          # effective GHz
        self.assertIn("1.007x nominal", html)  # the form §7.5's guard rail uses
        # The formula this column used to have. `task-clock` is time on a core
        # and `ref-cycles` counts only while the core is unhalted, so on a row
        # where the engine sleeps between queries the first averages halted
        # time into a frequency: 1.74 GHz against a true 2.01. It agrees on a
        # CPU-bound row, which is why it survived until a latency row was
        # measured with it.
        self.assertNotIn("1.74", html)
        self.assertIn("262,714", html)       # cycles per query
        self.assertIn("676.7", html)         # TLB walks per query
        # A load row has no queries, so a per-query column is a dash rather
        # than an absolute count wearing a per-query heading.
        load = _row("W1", None, n_queries=None, perf_set="default",
                    perf_cycles=1e9, perf_instructions=2e9, perf_task_clock_s=1.0)
        html = report.hardware_rows_table(self._runs([load]))
        self.assertIn("2.00", html)          # IPC still reads
        self.assertNotIn("1,000,000,000", html)
        # No reference counter on this row, so no frequency at all — not one
        # recomputed from the CPU time sitting right there.
        self.assertNotIn("nominal", html)

    def test_a_writer_row_has_no_per_query_counters(self):
        """W11's sidecar brackets the concurrent writer's indexing while its
        n_queries counts searches only, so cycles, DRAM and TLB walks per
        query charged the writer's work to the searches."""
        report = self.report
        perf = dict(n_queries=50_000, perf_set="default", perf_cycles=9.9e12,
                    perf_instructions=2e12, perf_dtlb_walks=7.7e9, perf_dram_fills=3.3e9)
        w11 = _row("W11", 1.0, background_pps=5000.0, background_s=40.0, **perf)
        w3 = _row("W3", 1.0, **{**perf, "perf_cycles": 1.3e10})
        runs = self._runs([w3, w11])
        html = report.hardware_rows_table(runs)
        self.assertNotIn("198,000,000", html)    # W11's cycles per query
        self.assertIn("260,000", html)           # W3's still reads
        self.assertIn("concurrent writer", html)
        df = report.frame(runs)
        for key in ("perf_cycles", "perf_dram_fills", "perf_dtlb_walks"):
            vals = importlib.import_module("report_charts")._per_query(df, runs, key)
            self.assertNotIn("W11", vals, key)
            self.assertIn("W3", vals, key)

    def test_dram_per_query_uses_the_measuring_hosts_line_size(self):
        """DRAM per query multiplied fills by `perfstat.line_bytes()` of the
        host rendering the report, not the one that measured the row."""
        report = self.report
        import perfstat
        perf = dict(n_queries=1000, perf_set="default", perf_dram_fills=16_000.0)
        measured = _row("W3", 1.0, perf_line_bytes=128, **perf)
        with mock.patch.object(perfstat, "line_bytes", return_value=64):
            html = report.hardware_rows_table(self._runs([measured]))
            self.assertIn("2.0 KiB", html)        # 16 fills x 128 bytes per query
            self.assertNotIn("1.0 KiB", html)     # x this host's 64
            self.assertEqual(perfstat.derive(measured)["dram_bytes"], 16_000 * 128)
            # A row from before the field keeps the rendering host's size.
            html = report.hardware_rows_table(self._runs([_row("W3", 1.0, **perf)]))
            self.assertIn("1.0 KiB", html)
            runs = self._runs([measured, _row("W4", 1.0, **perf)])
            seen = {}
            charts = importlib.import_module("report_charts")
            real = charts._per_query
            def spy(df, runs_, key, scale=1.0):
                seen.update(real(df, runs_, key, scale))
                return seen
            with mock.patch.object(charts, "_per_query", spy):
                report.chart_dram_per_query(runs, report.frame(runs))
        label = runs[0].label
        self.assertAlmostEqual(seen["W3"][label], 2.0)
        self.assertAlmostEqual(seen["W4"][label], 1.0)

    def test_per_row_tables_drop_rows_that_did_not_measure(self):
        """A FAILED or no-output row can carry a previous pass's latency and
        counters; the latency, storage and stalls tables printed them as this
        run's, where the workload sections already dropped the row."""
        report = self.report
        lat = {"client_p50_us": 777_001.0, "client_p99_us": 777_002.0,
               "client_p999_us": 777_003.0}
        stale = dict(latency=lat, disk_read_bytes=9.0e9, runqueue_wait_s=4.321,
                     load_mode="open-loop")
        for status in ("FAILED", "no-output"):
            ok = _row("W3", 1.0, latency={"client_p50_us": 1000.0}, disk_read_bytes=1.0e6,
                      runqueue_wait_s=0.01)
            runs = self._runs([ok, _row("W4-p50", 1.0, status=status, **stale)])
            for fn in (report.latency_table, report.compact_latency_table,
                       report.storage_rows_table, report.stalls_rows_table):
                html = fn(runs)
                self.assertTrue(html, fn.__name__)
                self.assertNotIn("W4-p50", html, f"{fn.__name__} {status}")

    def test_per_engine_tables_name_each_engine_once(self):
        """Every column header repeated the label: seven times per engine in the
        scheduler table, five in stalls, six in hardware, two in sharing."""
        report = self.report
        stall = _row("W3", 1.0, runqueue_wait_s=0.01)
        perf = _row("W3", 1.0, n_queries=1000, perf_set="default",
                    perf_cycles=1e9, perf_instructions=2e9, perf_task_clock_s=1.0)
        sched = _row("W3", 1.0, cpu_user_s=1.0, wall_s=2.0)
        share = _row("W3", 1.0, n_queries=1000, perf_fills_local_ccx=10.0,
                     perf_fills_all=100.0)
        for table, rows, cols in (
                (report.scheduler_rows_table, [sched], 7),
                (report.stalls_rows_table, [stall], 5),
                (report.hardware_rows_table, [perf], 6),
                (report.sharing_rows_table, [share], 2)):
            html = table(self._runs(rows, rows))
            head = html.split("</thead>", 1)[0]
            for label in ("e0", "e1"):
                self.assertEqual(head.count(f">{label}<"), 1, label)
                self.assertIn(f'colspan="{cols}">{label}</th>', head)
            self.assertNotIn("e0 ", head)
            # A rule opens each engine's group, in the header and on every row.
            self.assertEqual(head.count('class="num grp"'), 2)
            body = html.split("<tbody>", 1)[1]
            self.assertEqual(body.count('class="num grp"'), 2)

    def test_arms_measured_with_different_instruments_are_named(self):
        report = self.report
        runs = self._runs([_row("W3", 1.0, perf_set="default", perf_cycles=1e9)],
                          [_row("W3", 1.0)])
        self.assertEqual(list(report.perf_arms(runs).values()), ["default", ""])

    def test_an_arm_that_produced_no_counters_is_not_reported_as_measured(self):
        """`perf_set` is the request, and a request that failed leaves it set.

        Attaching to a Qdrant container fails outright — it runs as root, the
        harness does not, and `perf_event_open` on another user's task needs
        ptrace permission that `perf_event_paranoid` does not grant at any
        value. Read from the request, both arms say `default`, the mismatch
        check sees none, and the page shows one engine's cycles beside a column
        of dashes with nothing saying the other could not be counted.
        """
        report = self.report
        runs = self._runs(
            [_row("W3", 1.0, perf_set="default", perf_cycles=1.3e10,
                  perf_instructions=1.6e10)],
            [_row("W3", 1.0, perf_set="default",
                  perf_note="the engine runs as uid 0 and this harness as uid 1000")])
        # Asked for by both; measured by one.
        self.assertEqual(list(report.perf_arms(runs).values()), ["default", ""])
        refusals = report.perf_refusals(runs)
        self.assertEqual(len(refusals), 1, refusals)
        self.assertIn("produced none", refusals[0])
        self.assertIn("uid 0", refusals[0])
        # An arm nobody asked about is not a refusal.
        quiet = self._runs([_row("W3", 1.0)], [_row("W3", 1.0)])
        self.assertEqual(report.perf_refusals(quiet), [])

    def test_cache_to_cache_fills_sum_disjoint_sources(self):
        """The three distances are addable only because their umasks are.

        `ls_dmnd_fills_from_sys` is one event select with a umask per source,
        and `remote_cache` (0x14) is `far_cache | near_cache` rather than a
        third place a line can come from. Summing it with `near_cache` counts
        the near fills twice, by an amount that depends on the topology — and
        on a single-socket part the two counters read *identically*, so the
        error is a clean doubling with nothing on its face to show it.
        """
        report = self.report
        row = _row("W3", 1.0, n_queries=50_000, perf_set="sharing",
                   perf_fills_local_ccx=18_895_479.0,
                   perf_fills_near_cache=1_118_574.0,
                   perf_fills_far_cache=0.0,
                   perf_fills_all=117_748_527.0)
        self.assertEqual(report._c2c_fills(row), 20_014_053.0)
        # A row that also carries the overlapping spelling must not have it
        # added: 400.3 per query, not 422.7.
        html = report.sharing_rows_table(self._runs([dict(row, perf_fills_remote_cache=1_118_574.0)]))
        self.assertIn("400.3", html)
        self.assertIn("17.0%", html)
        # Not asked for, not rendered.
        self.assertEqual(report.sharing_rows_table(self._runs([_row("W3", 1.0)])), "")

    def test_the_new_figures_appear_only_when_they_say_something(self):
        """A chart of one dot, or of a counter nobody measured, is not a chart.

        Every one of these returns `None` rather than an empty figure, because
        `build_figures` filters falsy entries and the template loops over what
        survives — so "no data" has to mean "no card", not a card with an empty
        axis in it.
        """
        report = self.report
        plain = self._runs([_row("W3", 100.0), _row("W10-ef32", 200.0)])
        df = report.frame(plain)
        for fn in (report.chart_query_cost, report.chart_dram_per_query,
                   report.chart_ipc, report.chart_io_pressure,
                   report.chart_memory_pressure):
            self.assertIsNone(fn(plain, df), fn.__name__)

        # Two rows with counters: cycles/query and IPC both have something to
        # say, and the per-query charts exclude the load row that has no
        # queries to divide by.
        rows = [_row("W3", 100.0, n_queries=50_000, perf_cycles=13_135_706_338.0,
                     perf_instructions=16_849_722_545.0),
                _row("W10-ef32", 200.0, n_queries=50_000, perf_cycles=1.2e10,
                     perf_instructions=1.4e10),
                _row("W2", None, n_queries=None, perf_cycles=2.5e11,
                     perf_instructions=3.7e11)]
        runs = self._runs(rows)
        df = report.frame(runs)
        cost = report.chart_query_cost(runs, df)
        self.assertIsNotNone(cost)
        self.assertEqual(cost["section"], "hardware")
        # The load row is in the IPC chart and not in the per-query one.
        self.assertNotIn("W2", cost["html"])
        self.assertIn("W2", report.chart_ipc(runs, df)["html"])

        # One engine, one stalling row: a single marker on a log axis, which
        # the table states exactly two inches below.
        one = self._runs([_row("W2", None, psi_mem_full_s=0.017)])
        self.assertIsNone(report.chart_memory_pressure(one, report.frame(one)))
        # Two rows that stalled is a comparison, so it renders.
        two = self._runs([_row("W2", None, psi_mem_full_s=0.017),
                          _row("W3", 1.0, psi_mem_full_s=0.004)])
        fig = report.chart_memory_pressure(two, report.frame(two))
        self.assertIsNotNone(fig)
        self.assertEqual(fig["section"], "stalls")

    def test_the_page_escapes_prose_and_leaves_markup_alone(self):
        """Autoescaping, which was off for the only template there is.

        `select_autoescape` matches the *suffix* of the template name and the
        template is `report.html.j2`, so `["html"]` matched nothing. The
        symptom was on every unlicensed page: §8 names the file to produce as
        `bench/results/<label>/conformance.json`, the browser parsed `<label>`
        as an element and rendered nothing for it, and the reader was told to
        write a path with the placeholder missing.
        """
        report = self.report
        env = report.template_env()
        self.assertTrue(env.autoescape(report.TEMPLATE),
                        "autoescaping is off for the report template")
        # Prose is escaped...
        self.assertEqual(
            env.from_string("{{ x }}").render(x="bench/results/<label>/x.json"),
            "bench/results/&lt;label&gt;/x.json")
        # ...and the HTML the report builds for itself is not, which is what
        # every `|safe` in the template is for.
        self.assertEqual(env.from_string("{{ x|safe }}").render(x="<b>hi</b>"),
                         "<b>hi</b>")
        # Figure notes carry deliberate markup (`chart_latency_distribution`
        # bolds a sentence), so their four interpolations must be `|safe` too
        # or autoescaping turns that bold into visible tag text.
        tpl = (report.HERE / "templates" / report.TEMPLATE).read_text()
        self.assertNotIn('<figcaption class="note">{{ c.note }}</figcaption>', tpl)

    def test_the_two_instruments_are_checked_against_each_other(self):
        """perf and /proc count the same quantity two ways; a gap is a finding.

        Not about the engines — about whether one of the instruments covered
        the window, which is exactly what an exited thread breaks.
        """
        report = self.report
        agree = _row("W3", 1.0, perf_ctx_switches=168_930.0,
                     ctx_switches_voluntary=168_466.0, ctx_switches_involuntary=464.0)
        self.assertEqual(report.perf_crosscheck(self._runs([agree])), [])
        disagree = _row("W3", 1.0, perf_ctx_switches=168_930.0,
                        ctx_switches_voluntary=1_000.0, ctx_switches_involuntary=0.0)
        self.assertEqual(len(report.perf_crosscheck(self._runs([disagree]))), 1)
        # Small counts differ by rounding and by the bracket's idle ends, which
        # is not worth a paragraph under every table.
        tiny = _row("W3", 1.0, perf_ctx_switches=10.0,
                    ctx_switches_voluntary=4.0, ctx_switches_involuntary=0.0)
        self.assertEqual(report.perf_crosscheck(self._runs([tiny])), [])


class CoordinatedOmissionBannerTests(unittest.TestCase):
    """The banner that discards the open-loop rows must show its evidence.

    findings 32: bfb charges each request the wait between the slot its rate
    limiter planned and the moment it actually sent, so an open-loop row's
    client latency can be the generator's rather than the engine's. The
    signature is a gap that *collapses* as offered rate rises — 1,404 ms at
    2,000/s down to 340 ms at 20,000/s.

    On the dbpedia-openai-1m run the gate was `any fall at all`,
    the measured fall was two microseconds, and the report printed "0 ms
    unaccounted at 619/s against 0 ms at 1,114/s" while telling the reader
    these rows "do not measure the engine at all". They did.
    """

    @classmethod
    def setUpClass(cls):
        cls.report = importlib.import_module("report")

    def _run(self, label, pts):
        rows = [{"id": f"W4-sat{i}", "rps_target": rps,
                 "latency": {"client_p50_us": c, "server_p50_us": srv}}
                for i, (rps, c, srv) in enumerate(pts)]
        return self.report.Run(label, rows, "", True, "h")

    def test_a_two_microsecond_drift_is_not_the_signature(self):
        # The measured dbpedia-openai-1m ladder, verbatim.
        r = self._run("sm-dbp1m", [(619, 1029.9, 923.9), (866, 990.0, 884.9),
                                   (1114, 988.6, 884.3)])
        self.assertEqual(self.report.open_loop_is_instrument_limited([r]), "")

    def test_a_gap_far_under_the_latency_cannot_be_what_the_client_saw(self):
        """Halved, but a tenth of a millisecond under a 0.9 ms p50."""
        r = self._run("a", [(600, 1024.0, 924.0), (1200, 974.0, 924.0)])
        self.assertEqual(self.report.open_loop_is_instrument_limited([r]), "")

    def test_the_real_collapse_is_still_reported_and_quoted_readably(self):
        # findings 32's own numbers, scaled to a p50 they dominate.
        r = self._run("a", [(2000, 1504_000.0, 100_000.0),
                            (20000, 440_000.0, 100_000.0)])
        out = self.report.open_loop_is_instrument_limited([r])
        self.assertIn("not latency measurements", out)
        self.assertIn("1,404 ms unaccounted at 2,000/s", out)
        self.assertIn("340 ms at 20,000/s", out)

    def test_a_gap_that_grows_with_load_is_a_queue_and_is_left_alone(self):
        r = self._run("a", [(600, 1000.0, 900.0), (1200, 9000.0, 900.0)])
        self.assertEqual(self.report.open_loop_is_instrument_limited([r]), "")

    def test_the_evidence_never_rounds_to_zero_in_its_own_sentence(self):
        """Sub-millisecond gaps that *do* collapse still print as numbers."""
        r = self._run("a", [(600, 1200.0, 400.0), (1200, 500.0, 400.0)])
        out = self.report.open_loop_is_instrument_limited([r])
        self.assertIn("0.800 ms unaccounted", out)
        self.assertIn("0.100 ms at 1,200/s", out)
        # A bare zero -- the sentence's own evidence rounded away.
        self.assertNotIn(" 0 ms", out)


class SegmentPolicyReportTests(unittest.TestCase):
    """The report must say which Qdrant experiment it is, and never guess.

    `as-deployed` is the second axis in this project to use that word --
    `setup.Profile.as_deployed` is the scheduler left as it ships, this is
    Qdrant's segment count left as it ships. The banner prints them in one
    sentence so neither has to be read from context.
    """

    @classmethod
    def setUpClass(cls):
        cls.report = importlib.import_module("report")

    def _run(self, label, policy=None, segments=1):
        collection = {"segments": segments}
        if policy:
            collection["segment_policy"] = policy
        return self.report.Run(label, [], "", True, "h",
                               meta={"harness": {"collection": collection}})

    def test_the_policy_is_read_from_the_stamp(self):
        self.assertEqual(self.report.segment_policy_of(
            self._run("a", "as-deployed")), "as-deployed")
        self.assertEqual(self.report.segment_policy_of(
            self._run("a", "equal-work")), "equal-work")

    def test_a_run_predating_the_flag_is_unnamed_not_guessed(self):
        """It asked for `segments: 1` and a ceiling above the corpus, which is
        exactly what `equal-work` now means -- and calling it that would be the
        report deciding what an old run intended. A segment count is not a
        name; that is why the flag exists."""
        r = self._run("a", None, segments=1)
        self.assertEqual(self.report.segment_policy_of(r), "unnamed")
        # The banner prints the number instead, so the reader is not left
        # with nothing.
        self.assertEqual(self.report.segments_requested([r]), "1")

    def test_two_policies_are_reported_as_two_experiments(self):
        runs = [self._run("a", "equal-work"), self._run("b", "as-deployed")]
        self.assertEqual(self.report.segment_policies_of(runs),
                         ["as-deployed", "equal-work"])
        self.assertTrue(len(self.report.segment_policies_of(runs)) > 1)
        # One policy on both arms is the healthy case and raises nothing.
        same = [self._run("a", "equal-work"), self._run("b", "equal-work")]
        self.assertEqual(len(self.report.segment_policies_of(same)), 1)

    def test_a_run_with_no_harness_stamp_at_all_does_not_raise(self):
        bare = self.report.Run("a", [], "", True, "h")
        self.assertEqual(self.report.segment_policy_of(bare), "unnamed")
        self.assertEqual(self.report.segments_requested([bare]), "?")




class RowConfigAndStorageTests(ReportCase):
    """What the page says a row ran at, and where its end state came from."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))
        self.m["report"] = importlib.reload(importlib.import_module("report"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_row_config_line_states_the_client_load(self):
        """Findings 52: two rows at different `-p` share one qps column."""
        rep = self.m["report"]
        line = rep._row_config([_row("W10-ef128", 1.0, client_parallel=8,
                                     client_threads=2, client_connections=1,
                                     client_defaults="-t -c")])
        self.assertIn("client -p 8", line)
        self.assertIn("bfb default", line)

    def test_a_defaulted_parallel_is_marked_as_one(self):
        rep = self.m["report"]
        line = rep._row_config([_row("W6-ef128", 1.0, client_parallel=2,
                                     client_threads=2, client_connections=1,
                                     client_defaults="-p -t -c")])
        self.assertIn("client -p 2", line)
        self.assertIn("-p, -t, -c bfb default", line)

    def test_an_open_loop_row_does_not_claim_a_parallel(self):
        rep = self.m["report"]
        line = rep._row_config([_row("W4-sat90", 1.0, load_mode="open-loop",
                                     client_parallel=None, client_threads=16,
                                     client_connections=2, client_defaults="")])
        self.assertIn("n/a under --rps", line)
        self.assertIn("-t 16", line)

    def test_a_row_without_the_fields_says_nothing_about_the_client(self):
        """Runs measured before this existed must not grow a fabricated line."""
        rep = self.m["report"]
        self.assertNotIn("client", rep._row_config([_row("W3", 1.0)]))

    def test_storage_level_skips_the_mutating_rows_and_says_so(self):
        """Findings 53: the last row is a rewrite in progress, not a footprint."""
        rep = self.m["report"]
        rows = [_row("W13", 2000.0, storage_bytes=3_700_000_000, rss_peak_bytes=10),
                _row("W11", 200.0, storage_bytes=10_900_000_000, rss_peak_bytes=99,
                     background_pps=3300.0)]
        html = rep.storage_table([rep.Run("a", rows, "", True, "h")])
        self.assertIn(importlib.import_module("procstat").human_bytes(3_700_000_000), html)
        self.assertNotIn(importlib.import_module("procstat").human_bytes(10_900_000_000), html)
        self.assertIn("before W11", html)
        # The peak is still the peak, so it keeps the mutating row.
        self.assertIn(importlib.import_module("procstat").human_bytes(99), html)
        # A run with no engine named makes no claim about how it allocates.
        self.assertNotIn("allocated at --capacity", html)

    def test_strawmanns_storage_says_it_is_the_allocation(self):
        """findings 65: its arenas are sized at --capacity when created, so the
        figure is what it allocated (dbpedia 0930: 35.5 GiB against 26.5)."""
        rep = self.m["report"]
        rows = [_row("W13", 2000.0, storage_bytes=3_700_000_000)]
        sm = rep.storage_table([rep.Run("sm", rows, "", True, "h", meta={"strawmann": {"commit": "c"}})])
        qd = rep.storage_table([rep.Run("qd", rows, "", True, "h", meta={"qdrant": {"version": "1"}})])
        self.assertIn("allocated at --capacity", sm)
        self.assertNotIn("allocated at --capacity", qd)


class ReportReadabilityTests(ReportCase):
    """The page a reader meets first: one row per question, engine names
    rather than run labels, and everything else one disclosure down."""

    _pair = ReportHostTests._pair

    def _sweep_pair(self, tmp: Path):
        """W3, a three-point W10 sweep, the W0 floor and an open-loop row."""
        sweep = _sweep("bench2", "sift1m", 0.98, points=[
            {"ef": ef, "exact": False, "recall_at_1": r, "recall_at_10": r, "smoke_qps": 1.0}
            for ef, r in ((32, 0.90), (64, 0.95), (128, 0.98))])
        sw = [("recall.sift1m.bench2.json", sweep)]
        rows = lambda k: [_row("W0", 500 * k), _row("W3", 4000 * k),
                          _row("W4-sat50", 100, load_mode="open-loop"),
                          _row("W10-ef32", 9000 * k, ef=32), _row("W10-ef64", 6000 * k, ef=64),
                          _row("W10-ef128", 3000 * k, ef=128)]
        return self._pair(tmp, rows(1), rows(0.5), sw_a=sw, sw_b=sw)

    def test_a_sweep_is_one_row_and_the_floor_and_offers_are_left_to_the_full_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._sweep_pair(Path(tmp))
            compact = report.compact_throughput_table(runs, df)
            self.assertIn('W10 <span class="muted">ef 32 to 128</span>', compact)
            self.assertIn("3,000 to 9,000", compact)
            self.assertNotIn("W10-ef64", compact)
            self.assertNotIn('<td class="wid">W0</td>', compact)
            self.assertNotIn("W4-sat50", compact)
            # Each point's ratio is on hover, not in the cell.
            self.assertIn("ef=64 2.00x", compact)
            full = report.throughput_table(runs, df)
            for wid in ("W0", "W4-sat50", "W10-ef64"):
                self.assertIn(f'<td class="wid">{wid}</td>', full)

    def test_the_ratio_is_the_number_and_its_verdict_is_on_hover(self):
        report = self.report
        clear = report.ratio_cell("W3", "2.00x", {"W3": 0.01}, 3)
        self.assertIn('class="num up"', clear)
        self.assertIn('title="clears', clear)
        # The band is printed under the number, not only on hover.
        self.assertTrue(clear.endswith('>2.00x<span class="band">±4%</span></td>'), clear)
        within = report.ratio_cell("W3", "1.01x", {"W3": 0.03}, 3)
        self.assertIn('class="num muted"', within)
        self.assertIn("≈1.01x<span", within)
        self.assertIn("inconclusive", within)
        self.assertIn('<span class="band">no floor</span>', report.ratio_cell("W3", "2.00x", {}, 3))
        self.assertEqual(report.ratio_cell("W7", "-", {}, 3), '<td class="num muted">-</td>')

    def test_the_request_rate_is_shown_only_where_it_is_a_different_number(self):
        import pandas as pd
        cell = self.report._num_cell
        self.assertIn("222 requests/s", cell(pd.Series({"qps": 3522.0, "rps": 222.0,
                                                        "status": "ok"})))
        self.assertEqual(cell(pd.Series({"qps": 4562.0, "rps": 4542.0, "status": "ok"})),
                         '<td class="num">4,562</td>')
        # A mixed row's two figures are two spans, not a batch (dbpedia 0930:
        # "580" over "504,237 requests/s").
        self.assertEqual(cell(pd.Series({"qps": 580.0, "rps": 237.0, "status": "ok",
                                         "qps_basis": "write-window"})),
                         '<td class="num">580</td>')

    def test_a_mixed_rows_cpu_is_divided_by_its_writer_when_that_ran_longer(self):
        """dbpedia 0930 W11 read 1,503% of wall on eight cpus: its CPU spans
        the 60 s append, and it was divided by the 31.7 s search."""
        f = self.report.row_bracket_s
        self.assertEqual(f({"wall_s": 31.7, "background_s": 60.0}), 60.0)
        self.assertEqual(f({"wall_s": 31.7}), 31.7)
        self.assertEqual(f({"wall_s": 90.0, "background_s": 60.0}), 90.0)
        self.assertEqual(self.report._pct_of_wall(
            {"cpu_user_s": 470.0, "cpu_system_s": 6.4, "wall_s": 31.7, "background_s": 60.0}), "794%")

    def test_the_reproduction_commands_name_the_runs_own_dataset(self):
        Run = self.report.Run
        got = self.report.repro_paths([Run("sm-laion", [], "", True, "h",
                                           meta={"dataset": {"name": "laion-small-clip"}})])
        self.assertEqual(got["base"], "$DATA/laion-small-clip/base.fbin")
        self.assertEqual(got["metric"], "cosine")
        self.assertNotIn("sift1m", "".join(got.values()))

    def test_engine_names_replace_labels_except_where_the_label_is_the_point(self):
        report = self.report
        Run = report.Run
        sm = Run("sm-x", [], "", True, "h", meta={"strawmann": {"commit": "c"}})
        qd = Run("qd-x", [], "", True, "h", meta={"qdrant": {"version": "1"}})
        names = report.display_names([sm, qd])
        self.assertEqual(names, {"sm-x": "strawmANN", "qd-x": "Qdrant"})
        # Two arms of one engine keep their labels: the name would not tell them apart.
        self.assertEqual(report.display_names([sm, Run("sm-y", [], "", True, "h",
                                                       meta={"strawmann": {}})]),
                         {"sm-x": "sm-x", "sm-y": "sm-y"})
        text = ("sm-x beat qd-x; <code>--strawmann-label sm-x</code> `fullrun.py sm-x` "
                "bench/results/sm-x/rows.json sm-xy "
                f"{report.KEEP_OPEN}sm-x{report.KEEP_CLOSE}")
        got = report.renamed(text, names)
        self.assertTrue(got.startswith("strawmANN beat Qdrant;"), got)
        for kept in ("<code>--strawmann-label sm-x</code>", "`fullrun.py sm-x`",
                     "bench/results/sm-x/", "sm-xy", f"{report.KEEP_OPEN}sm-x"):
            self.assertIn(kept, got)

    def test_losses_are_grouped_by_question(self):
        got = self.report.grouped_losses([
            {"id": "W9", "desc": "exact", "ratio": "0.80x"},
            {"id": "W12-sel1", "desc": "filtered", "ratio": "0.73x"},
            {"id": "W12-sel1-ef64", "desc": "filtered, ef=64", "ratio": "0.51x"}])
        self.assertEqual([(g["id"], g["ratio"], g["points"]) for g in got],
                         [("W9", "0.80x", 1), ("W12-sel1", "0.51 to 0.73x", 2)])

    def test_a_lone_sweep_point_is_not_named_as_its_base_row(self):
        """0925's summary read `(W12-sel1): 0.79x` for W12-sel1-ef64, while the
        table's own W12-sel1 row was a 1.12x win."""
        got = self.report.grouped_losses([
            {"id": "W9", "desc": "exact", "ratio": "0.77x"},
            {"id": "W12-sel1-ef64", "desc": "filtered, ef=64", "ratio": "0.79x"}])
        self.assertEqual([(g["id"], g["ratio"], g["points"]) for g in got],
                         [("W9", "0.77x", 1), ("W12-sel1-ef64", "0.79x", 1)])
        self.assertEqual(got[1]["desc"], "filtered, ef=64")
        # Two points of a sweep, no base row: named, not filed under it.
        two = self.report.grouped_losses([
            {"id": "W12-sel10-ef256", "desc": "f, ef=256", "ratio": "0.34x"},
            {"id": "W12-sel10-ef512", "desc": "f, ef=512", "ratio": "0.58x"}])
        self.assertEqual(two[0]["id"], "W12-sel10-ef256, W12-sel10-ef512")
        self.assertEqual(two[0]["points"], 2)

    def test_a_loss_at_two_recalls_says_so(self):
        """0925's bullet read `(W12-sel1-ef64): 0.79x` as though both engines
        gave one answer: strawmANN's was exact (1.0000), Qdrant's 0.9963."""
        report = self.report
        Row = type("Row", (), {})

        def row(wid, ratio, ra, rb):
            r = Row()
            r.id, r.ratio, r.rec_a, r.rec_b = wid, ratio, ra, rb
            return r

        runs = [report.Run(x, [], "", True, "h") for x in ("sm", "qd")]
        joined = [row("W12-sel1-ef64", "0.79x", 1.0, 0.99634),
                  row("W9", "0.77x", None, None),
                  row("W6", "0.90x", 0.96391, 0.96389)]      # equal at 4 decimals
        with mock.patch.object(importlib.import_module("compare_row"), "joined", lambda *a, **k: joined), \
                mock.patch.object(importlib.import_module("report_summary"), "load_noise", lambda runs: {}), \
                mock.patch.object(importlib.import_module("report_summary"), "ratio_verdict", lambda *a: report.Verdict("clears the band", report.VerdictKind.clears)):
            got = {loss["id"]: loss["recall"] for loss in report.losses(runs)}
        self.assertEqual(got["W12-sel1-ef64"], "sm at recall 1.0000, qd at 0.9963")
        self.assertEqual(got["W9"], "")       # exact search has no recall to state
        self.assertEqual(got["W6"], "")
        # One setting keeps its pair; a family of settings has one per point
        # and states none rather than one of them.
        grouped = {g["id"]: g["recall"] for g in report.grouped_losses([
            {"id": "W12-sel1-ef64", "desc": "f", "ratio": "0.79x",
             "recall": "sm at recall 1.0000, qd at 0.9963"},
            {"id": "W12-sel10-ef32", "desc": "g", "ratio": "0.80x", "recall": "x"},
            {"id": "W12-sel10-ef64", "desc": "g", "ratio": "0.85x", "recall": "y"}])}
        self.assertEqual(grouped["W12-sel1-ef64"], "sm at recall 1.0000, qd at 0.9963")
        self.assertEqual(grouped["W12-sel10-ef32, W12-sel10-ef64"], "")

    def test_the_summary_latency_table_keeps_the_rows_a_latency_claim_rests_on(self):
        report = self.report
        lat = {"client_p50_us": 900.0, "client_p95_us": 1000.0, "client_p99_us": 1200.0,
               "client_p999_us": 1500.0, "client_max_us": 9000.0}
        rows = [_row(w, 100, load_mode=m, latency=lat) for w, m in (
            ("W3", "closed-loop"), ("W4", "closed-loop"), ("W4-sat50", "open-loop"),
            ("W5", "closed-loop"))]
        runs = [report.Run(x, rows, "", True, "h") for x in ("a", "b")]
        html = report.compact_latency_table(runs)
        for wid in ("W3", "W4-sat50", "W5"):
            self.assertIn(f"<td class=\"wid\">{wid} ", html)
        self.assertNotIn('<td class="wid">W4 ', html)
        self.assertNotIn("p95", html)
        self.assertNotIn("9.00 ms", html)            # max is the full table's
        self.assertIn("p95", report.latency_table(runs))

    def test_the_memory_card_is_four_rows_and_the_full_table_keeps_the_rest(self):
        report = self.report
        rows = [_row("W3", 100, rss_peak_bytes=2 << 30, disk_write_bytes=1 << 20,
                     disk_read_bytes=0, syscall_reads=5, io_source="proc")]
        runs = [report.Run(x, rows, "", True, "h") for x in ("a", "b")]
        card = report.storage_table(runs, compact=True)
        self.assertIn("peak memory (RSS)", card)
        self.assertIn("written to disk", card)
        self.assertNotIn("syscall", card)
        self.assertIn("syscall reads", report.storage_table(runs))

    def test_peak_memory_is_read_before_the_writers(self):
        """0925's tile read Qdrant 68.1 GiB on a 54.6 GiB host: `VmHWM` while
        W11 rewrote its segments, mapped files counted once per mapping. The
        search rows ran at 29.4 GiB, 3.4 GiB of it anonymous."""
        report = self.report
        procstat = importlib.import_module("procstat")
        G = 1 << 30

        def rows(search, write, anon):
            return [_row("W10-ef128", 100, rss_peak_bytes=search * G, rss_anon_bytes=anon * G),
                    _row("W11", 100, rss_peak_bytes=write * G, rss_anon_bytes=anon * G,
                         background_s=396.0)]

        runs = [report.Run("sm", rows(37, 37, 4), "", True, "h"),
                report.Run("qd", rows(29, 68, 3), "", True, "h")]
        k = report.memory_kpi(runs)
        self.assertEqual(k["cells"], [procstat.human_bytes(37 * G), procstat.human_bytes(29 * G)])
        self.assertIn("before the concurrent-write rows", k["sub"])
        self.assertIn("anonymous " + procstat.human_bytes(4 * G), k["sub"])
        self.assertEqual(k["better"], 1)          # the lower figure
        # The compact card agrees with the tile; the full table keeps the
        # peak the process reached and names the one before the writers.
        card = report.storage_table(runs, compact=True)
        self.assertNotIn(procstat.human_bytes(68 * G), card)
        full = report.storage_table(runs)
        self.assertIn(procstat.human_bytes(68 * G), full)
        self.assertIn(procstat.human_bytes(29 * G) + " before the writers", full)
        # A run with no rows before the writers still reports what it has.
        only = [report.Run(x, [_row("W11", 1, rss_peak_bytes=G, background_s=1.0)], "", True, "h")
                for x in ("a", "b")]
        self.assertEqual(report.memory_kpi(only)["cells"], [procstat.human_bytes(G)] * 2)

    def test_a_run_with_no_writers_does_not_name_them(self):
        """The 1109 BM25 pages read `largest before the concurrent-write rows
        (W11)` on a pair that has no W11 row."""
        report = self.report
        G = 1 << 30
        runs = [report.Run(x, [_row("W15", 100, rss_peak_bytes=G, disk_write_bytes=G)],
                           "", True, "h") for x in ("a", "b")]
        self.assertEqual(report.memory_kpi(runs)["sub"], "largest over the run")
        self.assertEqual(report.disk_kpi(runs)["sub"], "summed over every row")
        self.assertNotIn("W11", report.storage_table(runs, compact=True))

    def test_bytes_written_are_read_before_the_writers_and_the_rest_is_named(self):
        """0925's tile read Qdrant 259.3 GiB, 125.4 of it W11-steady and W11
        rewriting segments at a write rate the harness chose: 0924's same rows
        wrote 54 GiB at ten times the rate."""
        report = self.report
        procstat = importlib.import_module("procstat")
        G = 1 << 30

        def rows(search, writes):
            return [_row("W2", 100, disk_write_bytes=search * G),
                    _row("W11-steady", 100, disk_write_bytes=writes * G, background_s=26.0)]

        runs = [report.Run("sm", rows(29, 1), "", True, "h"),
                report.Run("qd", rows(134, 125), "", True, "h")]
        k = report.disk_kpi(runs)
        self.assertEqual(k["cells"], [procstat.human_bytes(29 * G), procstat.human_bytes(134 * G)])
        self.assertIn("before the concurrent-write rows", k["sub"])
        self.assertIn("they wrote " + procstat.human_bytes(G) + " / "
                      + procstat.human_bytes(125 * G) + " more", k["sub"])
        card = report.storage_table(runs, compact=True)
        self.assertIn(procstat.human_bytes(134 * G), card)
        self.assertNotIn(procstat.human_bytes(259 * G), card)
        # The full table is still the whole run's total.
        self.assertIn(procstat.human_bytes(259 * G), report.storage_table(runs))
        # No writer rows, nothing more to say.
        quiet = [report.Run(x, [_row("W2", 1, disk_write_bytes=G)], "", True, "h")
                 for x in ("a", "b")]
        self.assertNotIn("more", report.disk_kpi(quiet)["sub"])

    def test_the_page_opens_on_the_summary_and_closes_the_appendix(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _ = self._sweep_pair(Path(tmp))
            html = report.build(runs, "t")
            order = [html.index(f'id="{s}"') for s in ("verdict", "summary", "throughput",
                                                       "appendix", "all-throughput")]
            self.assertEqual(order, sorted(order))
            self.assertIn('<details class="sec" id="all-throughput">', html)
            self.assertIn('<details class="glossary" id="glossary">', html)
            # Said once, in the Host card, not again as a line under the summary.
            self.assertNotIn('id="bandwidth"', html)


if __name__ == "__main__":
    unittest.main()


class PoolWordingTests(unittest.TestCase):
    """What the page says of the quantized rows under the `pool` policy."""

    def test_the_legend_and_the_sq8_lede_follow_the_policy(self):
        import workloads
        charts = importlib.import_module("report_charts")
        self.addCleanup(os.environ.pop, "OVERSAMPLING_POLICY", None)
        workloads.use_oversampling_policy("matched")
        self.assertEqual(charts.encoding_name("bench7", "binary, 4x oversampling"),
                         "binary, 4x oversampling")
        workloads.use_oversampling_policy("pool")
        self.assertEqual(charts.encoding_name("bench7", "binary, 4x oversampling"),
                         "binary, rescore pool matched to ef")
        self.assertEqual(charts.encoding_name("bench2", "fp32 (no quantization)"),
                         "fp32 (no quantization)")
        workloads.use_oversampling_policy("defaults")
