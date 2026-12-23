#!/usr/bin/env python3
"""Unit tests: the rendered report: its tables, charts and file name."""

from __future__ import annotations

import html
import importlib
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import CONF_T2, CONF_T3, _row, _sweep, good_stamp
from report_fixtures import ReportCase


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
        for mod in sorted(p.name for p in here.glob("report*.py")):
            src = (here / mod).read_text()
            for m in re.finditer(r"<table[ >]", src):
                before = src[max(0, m.start() - 40):m.start()]
                self.assertIn("tablewrap", before, f"{mod}: {src[m.start():m.start() + 60]}")


class SpanTests(ReportCase):
    def test_ends_that_print_alike_are_one_figure(self):
        """A flat sweep read "0.93 to 0.93x": the ends differed below the
        printed digits."""
        span = sys.modules["report_throughput"]._span
        self.assertEqual(span([0.9271, 0.9312], ".2f", "x"), "0.93x")
        self.assertEqual(span([1.28, 1.95, 1.5], ".2f", "x"), "1.28 to 1.95x")
        self.assertEqual(span([5565.2, 5576.0], ",.0f"), "5,565 to 5,576")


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

    @staticmethod
    def _mix(a: str, b: str, share: float) -> str:
        """CSS `color-mix(in srgb, a share, b)` as a hex colour."""
        a, b = (c.lstrip("#") if len(c) > 4 else "".join(x * 2 for x in c[1:]) for c in (a, b))
        return "#" + "".join(
            f"{round(share * int(a[i:i + 2], 16) + (1 - share) * int(b[i:i + 2], 16)):02x}"
            for i in (0, 2, 4))

    def test_text_colours_meet_wcag_aa_in_both_themes(self):
        """--ok was 3.2:1 on white on every win, the amber 2.0:1, and dark
        mode never overrode --ok or --bad."""
        css = (Path(__file__).resolve().parent / "templates/report.css").read_text()
        light = dict(re.findall(r"--([a-z]+):(#[0-9A-Fa-f]{3,6})", css.split("@media", 1)[0]))
        dark_block = css.split(":root[data-theme=dark]{", 1)[1].split("}", 1)[0]
        dark = {**light, **dict(re.findall(r"--([a-z]+):(#[0-9A-Fa-f]{3,6})", dark_block))}
        # The banners tint the card, and their text had 4.35:1 on the tint.
        tints = re.findall(r"\.banner[.a-z]*\{background:color-mix\(in srgb,var\(--([a-z]+)\) "
                           r"(\d+)%,var\(--card\)\)", css)
        self.assertEqual(len(tints), 3)
        for theme in (light, dark):
            for name, share in tints:
                tint = self._mix(theme[name], theme["card"], int(share) / 100)
                for fg in ("ink", "ok", "link"):
                    self.assertGreaterEqual(self._contrast(theme[fg], tint), 4.5, (fg, name))
            for fg in ("ink", "muted", "ok", "bad", "warn", "link"):
                for bg in ("bg", "card"):
                    self.assertGreaterEqual(self._contrast(theme[fg], theme[bg]), 4.5,
                                            (fg, bg, theme[fg], theme[bg]))
        self.assertIn(".up::before{content:", css)
        self.assertIn(".down::before{content:", css)


class PageStructureTests(ReportCase):
    """What a keyboard, a screen reader and a phone get of the page."""

    def _page(self, a_rows, b_rows):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _ = self._pair(Path(tmp), a_rows, b_rows)
            return report.build(runs, "t").split("</style>", 1)[1]

    def test_every_table_header_is_scoped_and_says_something(self):
        import report_page
        page = self._page([_row("W1", None), _row("W3", 4000)],
                          [_row("W1", None), _row("W3", 2000)])
        heads = re.findall(r"<th[\s>][^>]*>?(?:.*?)</th>", page)
        self.assertGreater(len(heads), 10)
        for th in heads:
            self.assertRegex(th, r'^<th scope="col(group)?"')
            self.assertTrue(re.sub(r"<[^>]+>", "", th).strip(), th)
        self.assertEqual(report_page.scoped_headers('<thead><th colspan="2">'),
                         '<thead><th scope="colgroup" colspan="2">')

    def test_a_scrolling_table_takes_focus_and_a_shape_its_theme(self):
        js = self.report.THEME_JS
        self.assertIn("el.tabIndex = 0", js)
        self.assertIn("'].line.color'] = c.series[s.name]", js)

    def test_a_phone_stacks_the_tables_that_hid_their_numbers(self):
        """At 390 px the id and description columns filled the screen."""
        page = self._page([_row("W1", None, upload_s=1.0), _row("W3", 4000)],
                          [_row("W1", None, upload_s=2.0), _row("W3", 2000)])
        self.assertEqual(page.count('<table class="throughput stack">'), 2)
        self.assertEqual(page.count('<table class="stack">'), 1)
        self.assertIn("table.stack tr{display:grid", self.report.CSS)

    def test_a_phone_keeps_the_ids_of_a_horizontal_chart(self):
        """Their labels left the bars no width. The script finds a row by the
        two spaces `row_label` puts after the id."""
        import report_charts
        self.assertRegex(report_charts.row_label("W3"), r"^W\d\S*  ")
        self.assertIn(r"/^W\d\S*  /.test(y)", self.report.THEME_JS)

    def test_the_edge_between_marks_follows_the_theme(self):
        """It stayed white on the dark card. The script knows the chart's own
        edge colour, and leaves the red one of a contaminated row alone."""
        import report_charts
        source = Path(report_charts.__file__).read_text()
        edges = re.search(r"var EDGES = \[(.*)\]", self.report.THEME_JS)[1]
        self.assertIn('color="#fbfbfa"', source)
        self.assertIn("'#fbfbfa'", edges)
        self.assertIn('color="#DC244B"', source)
        self.assertNotIn("DC244B", edges)
        self.assertIn("change['marker.line.color'] = c.paper", self.report.THEME_JS)

    def test_a_passing_gate_is_not_drawn_as_a_refusal(self):
        self.assertIn(".banner b.pass{color:var(--ok)}", self.report.CSS)
        tpl = (Path(__file__).resolve().parent / "templates/report.html.j2").read_text()
        self.assertIn('<b class="pass">Host gate passed</b>', tpl)

    def test_the_page_does_not_disown_what_the_engine_serves(self):
        """It said §1 removes sparse vectors and multivectors "permanently"
        and that Qdrant has no AVX-512, true of its fp32 kernels only."""
        page = self._page([_row("W3", 4000)], [_row("W3", 2000)])
        limits = page.split('id="limits"', 1)[1].split("</details>", 1)[0]
        for stale in ("sparse vectors", "multivectors", "permanently", "has no AVX-512"):
            self.assertNotIn(stale, limits)
        self.assertIn("fp32 distance kernels", limits)

    def test_only_a_judged_ratio_is_coloured(self):
        """Latency, CPU and build times have no noise floor and were painted
        green or red past 2%."""
        lat = lambda us: {"client_p50_us": us, "client_p99_us": us * 2}
        page = self._page([_row("W3", 4000, latency=lat(100.0))],
                          [_row("W3", 2000, latency=lat(300.0))])
        row = re.search(r'<td class="desc">client p50</td>.*?</tr>', page)[0]
        self.assertIn("3.00x", row)
        self.assertNotIn('class="up"', row)

    def test_the_index_wait_is_printed_once(self):
        rows = [_row("W2", None, index_wait_s=18.1, wall_s=20.0)]
        page = self._page(rows, rows)
        self.assertEqual(self._section(page, "W2").count("<td class=\"num\">18.1 s</td>"), 2)

    def test_log_ticks_are_whole_numbers(self):
        """Without a format plotly labels 20 and 2 alike, "2"."""
        import report_charts
        src = Path(report_charts.__file__).read_text()
        for line in src.splitlines():
            if 'axes(type="log"' in line:
                self.assertRegex(line, "tickformat=|tickvals=", line)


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

    def test_feature_header_uses_captured_collections(self):
        r = self._run("sm", 1, "", "aaa")
        r.rows = [_row("W17", 5, collection="bench17")]
        r.meta["dataset"] = {"name": "sift1m", "n": 1000000, "dim": 128, "metric": "euclid"}
        r.collections = {"collections": [{"collection": "bench17", "points_count": 1234,
                                           "distance": "dot", "vector_size": 4}]}
        glance = self.report.glance_of([r])
        self.assertNotIn("vectors", glance)
        self.assertEqual(glance["features"][0], {"run": "sm", "name": "bench17",
                                                 "points": "1,234", "metric": "dot", "dim": 4})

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
        from report_matched import _matched_class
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
            rt = importlib.import_module("report_cells")
            for page in (report.throughput_table(runs, df), report.workload_sections(runs, df)):
                self.assertEqual(page.count(rt.W16_CAVEAT), 1)
                self.assertIn("caveat as W16-ef64", page)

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
            sm = report.smoke_ordering(runs[0], runs[1], 1.5, 2.0)
            self.assertEqual((sm["verdict"], sm["n"]), ("opposite", 2))
            self.assertAlmostEqual(sm["lo"], 0.5)
            # Slower at equal recall too: the two instruments agree.
            self.assertEqual(report.smoke_ordering(runs[0], runs[1], 0.5, 0.9)["verdict"], "same")
            self.assertEqual(report.smoke_ordering(runs[1], runs[0], 0.5, 0.9)["verdict"],
                             "opposite")
            self.assertEqual(report.smoke_ordering(runs[0], runs[1], 0.9, 1.1)["verdict"], "mixed")
            pts_b[0]["smoke_qps"] = 0.5
            sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98, points=pts_b))]
            report, runs, df = self._pair(
                Path(tmp), [*w10, _row("W3", 4000)],
                [_row("W10-ef32", 4500, ef=32), _row("W10-ef64", 3000, ef=64), _row("W3", 2000)],
                sw_a=sw, sw_b=sw_b)
            self.assertEqual(report.smoke_ordering(runs[0], runs[1], 1.5, 2.0)["verdict"],
                             "mixed")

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
        comparison exists only at matched recall, and `frontier_points` needs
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
            # index was *read back*: flags say what was asked, not what was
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
        out, rescore = importlib.import_module("report_cells").short_notes(jr)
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
        for palette in (self.report.SERIES, self.report.SERIES_DARK):
            tagged = {f"engine-{e}": hue for e, hue in palette.items()}
            self.assertIn(f"series:{json.dumps(tagged)}}}", js)

    def test_the_theme_tag_survives_the_renaming(self):
        """Under the default labels the figures' `"series":"strawmann"` was
        renamed to `strawmANN`, missed the palette, and dark mode kept the
        light hues."""
        import report_data
        run = self.report.Run("strawmann", [], "", True, "h",
                              meta={"engine_comm": "strawmann"})
        tag = json.dumps(report_data.run_meta_tag(run))
        self.assertEqual(self.report.renamed(tag, {"strawmann": "strawmANN"}), tag)
        self.assertIn(report_data.run_meta_tag(run)["series"], self.report.THEME_JS)

    def test_every_series_trace_carries_the_theme_tag(self):
        """`THEME_JS` re-colours by this tag, so a trace whose colour means the
        engine must carry one, and one whose colour means something else must
        not.

        The ambient-load chart used to be the exception: its two colours meant
        clean and contaminated, so tagging it made the theme switch repaint
        Qdrant's clean bars crimson under a caption saying red means another
        process was on the box. It is not an exception any more, because its
        colour is now the engine and contamination is a hatch, which is also
        what let both engines' clean rows stop being the same green.
        """
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            self.assertIn('"series":"engine-a"', report.chart_throughput(runs, df)["html"])
            load = report.chart_load(runs, df)["html"]
            self.assertIn("a clean", load)
            # Tagged, and tagged per engine rather than with one shared status
            # colour: the two runs must not come out the same hue.
            self.assertIn('"series":"engine-a"', load)
            self.assertIn('"series":"engine-b"', load)
            hues = set(re.findall(r'"color":"(#[0-9A-Fa-f]{6})"', load))
            self.assertGreaterEqual(len(hues), 2, "both engines drawn in one colour")

    def test_the_distribution_note_quotes_the_unclipped_tail(self):
        """The chart clips at p99.5; the note must not describe the clip.

        Quoting the drawn series' max prints the clip boundary as if it were
        the slowest request (16.1 ms for a row whose slowest took 36.2), and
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
        """Five orders of magnitude, so a log axis, and therefore not bars.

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

    def test_a_load_with_two_phases_shows_their_sum(self):
        """quora 1130's page printed 3.01 s and 25.07 s, the waits alone, under
        a chart whose bars were 6.55 s and 34.46 s long."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W6-upload", None, upload_s=3.55, index_wait_s=3.0, time_to_green_floored=True)],
                [_row("W6-upload", None, upload_s=9.39, index_wait_s=25.07)])
            html = report.ingest_table(runs, df)
            self.assertIn('6.55 s †<span class="sub">3.55 upload + 3.00 wait</span>', html)
            self.assertIn('34.46 s<span class="sub">9.39 upload + 25.07 wait</span>', html)
            # One load is two bars tall and the legend has four entries.
            height = re.search(r'"height":(\d+)', report.chart_build(runs, df)["html"])
            self.assertGreaterEqual(int(height.group(1)), 280)

    def test_an_ingest_total_needs_every_part_measured(self):
        """Without Qdrant's W2 the total compared W1 + W2 with W1 alone and the
        ratio changed sides; a W2 that failed early counted as a fast one."""
        w1, w2 = _row("W1", None, upload_s=5.0), _row("W2", None, index_wait_s=20.0)
        failed = _row("W2", None, wall_s=2.1, status="FAILED")
        for other in ([w1], [w1, failed]):
            with tempfile.TemporaryDirectory() as tmp:
                report, runs, df = self._pair(Path(tmp), [w1, w2], other)
                self.assertNotIn("W1 + W2", report.ingest_table(runs, df))
                labels = [k["label"] for k in report.kpis(runs, df, report.summary(runs, df))]
                self.assertNotIn("upload and index build", labels)

    def test_an_upload_that_did_not_measure_shows_its_status(self):
        """The 1214 feature page read "1.0 s wall" for the W20 upload strawmANN
        declined, beside Qdrant's 119.88 s."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(
                Path(tmp),
                [_row("W20-upload", None, wall_s=1.0, status="n/a"),
                 _row("W2", None, wall_s=2.1, status="FAILED")],
                [_row("W20-upload", None, upload_s=119.88), _row("W2", None, index_wait_s=20.0)])
            html = report.ingest_table(runs, df)
            self.assertIn('<span class="na">n/a</span>', html)
            self.assertIn('<span class="bad">FAILED</span>', html)
            self.assertNotIn("wall", html)
            self.assertIn("119.88 s", html)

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
        lookup = importlib.import_module("row_lookup")
        for wid in ("W12-sel1", "W11"):
            self.assertNotRegex(lookup.describe(wid), r"\bbench\w+")
        self.assertEqual(lookup.reader_purpose("search bench2 while (~1% of bench12)"),
                         "search the collection while (~1% of the collection)")

    def test_an_unjudged_ratio_draws_no_arrow(self):
        """With no floor for the row a 1.00x was green and pointed up."""
        rt = importlib.import_module("report_cells")
        self.assertEqual(rt.ratio_class("W3", 1.0, {}, None)[0], "plain")
        self.assertEqual(rt.ratio_class("W3", 1.8, {}, None)[0], "plain")
        self.assertEqual(rt.ratio_class("W3", 1.8, {"W3": 0.001}, 3)[0], "up")
        self.assertEqual(rt.ratio_class("W3", 0.5, {"W3": 0.001}, 3)[0], "down")

    def test_w5_does_not_promise_an_exact_16x_between_qps_and_rps(self):
        """The page printed 14.1x and 15.5x under "differ by 16x": qps is the
        wall rate and rps bfb's windowed median."""
        rt = importlib.import_module("report_cells")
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
            self.assertIn('<table class="throughput stack">', report.throughput_table(runs, df))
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
        import row_lookup
        import workloads
        for t in workloads.FEATURE_TABLES.values():
            for w in t():
                self.assertEqual(w.id in self.report.UPLOAD_ROWS, w.upload_only, w.id)
                # And is described, `FEATURES` or not: the page printed bare ids.
                self.assertTrue(row_lookup.describe(w.id), w.id)

    def test_a_one_engine_page_explains_a_row_with_no_output(self):
        """It kept its own copy of the status notes, without this one."""
        rows = [_row("W3", None, status="no-output"), _row("W4", 10.0)]
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, df = self._pair(Path(tmp), rows, rows)
            one = df[df["engine"] == runs[0].label]
            text = str(importlib.import_module("compare_row").status_notes(
                runs[0].label, rows[0])[0].text)
            self.assertIn(text, report.throughput_table(runs[:1], one))

    def test_an_upload_row_is_described_as_an_upload(self):
        """The ingest table called W6-upload "search, SQ8 scalar quantization"."""
        with tempfile.TemporaryDirectory() as tmp:
            rows = [_row("W6-upload", None, index_wait_s=9.0)]
            report, runs, df = self._pair(Path(tmp), rows, rows)
            self.assertIn("scalar quantization: load", report.ingest_table(runs, df))

    def test_upload_rows_build_under_a_text_corpus(self):
        """Derived from the tables, it raised under a BM25 corpus, whose feature
        tables have no vector file to name, and `--write-readme` exited."""
        import workloads
        was = workloads.DATASET
        try:
            workloads.use_dataset("arguana")
            ids = sys.modules["row_lookup"]._upload_rows()
        finally:
            workloads.use_dataset(was)
        self.assertIn("W15-upload", ids)
        self.assertIn("W1", ids)
