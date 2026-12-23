#!/usr/bin/env python3
"""Unit tests: the rendered report: its tables, charts and file name."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from unittest import mock

from harness_fixtures import CONF_T2, CONF_T3, Fixture, _reload, _row, _sweep, good_stamp
from report_fixtures import ReportCase

from workloads import stamp_hash


class ReportValidationTests(ReportCase):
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
        first version read `/proc/<pid>/status` (the main thread), so it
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

    def test_measurement_badge_is_independent_of_host_gate(self):
        from jinja2 import Template
        source = (Path(__file__).parent / "templates/report.html.j2").read_text()
        template = Template(source[source.index('<div class="meta">'):source.index("</header>")])
        status = self.report.Status

        def badge(*statuses):
            rows = [{"status": s} for s in statuses]
            return template.render(runs=[self.report.Run("example", rows, "", True, "h")])

        failed = badge(status.ok, status.failed, status.not_applicable)
        self.assertIn('class="pill bad"', failed)
        self.assertIn("1/2 ok · 1 failed · 1 declined", failed)
        self.assertIn('class="pill ok"', badge(status.ok, status.not_applicable))
        self.assertIn("no rows attempted · 1 declined", badge(status.not_applicable))
        self.assertNotIn('class="pill ok"', badge())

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
                # Two environments are no floor's environment: `None` read as
                # "predates the stamp" and the floor was used.
                for lab in ("a", "b"):
                    p = regression.RESULTS / lab / "noise.json"
                    p.write_text(_json.dumps({**_json.loads(p.read_text()), "env_hash": lab}))
                mixed = regression.floor_for(["a", "b"])
                with mock.patch.object(regression, "env_hash_of", lambda d: d.name):
                    self.assertEqual(list(regression.floor_refusals(
                        {**mixed, "dataset": None}, ["a", "b"])), ["env"])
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
        `label != "strawmann"`, so on `sm-dbp100k` vs `qd-dbp100k` it read the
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
        host is nine groups (`0-11 x1, 4 x1, 5 x1, ... 11 x1`), true and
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

    def test_a_total_or_a_floored_duration_is_not_always_comparable(self):
        """Quora's `6.34x` was read against bfb's polling floor, and FiQA's
        `cpu 0.78x` against twice the queries."""
        metric = {m.name: m for m in self.report.WORKLOAD_METRICS}
        same = [{"n_queries": 5}, {"n_queries": 5}]
        uneven = [{"n_queries": 5}, {"n_queries": 10}]
        floored = [{"time_to_green_floored": True}, {}]
        for name, on_uneven, on_floored in (("cpu", False, True), ("client p99", True, True),
                                            ("time to Green", True, False)):
            m = metric[name]
            self.assertEqual([m.comparable(r) for r in (same, uneven, floored)],
                             [True, on_uneven, on_floored], name)

    def test_time_to_green_reads_index_wait(self):
        green = next(m for m in self.report.WORKLOAD_METRICS if m.name == "time to Green")
        fmt, raw = green.text, green.raw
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
            # `regression.floor_refusals` reads the arms' `run.json`, which the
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
        where Qdrant's own spread over twelve runs is 13.16%: 934 to 1,806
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

    def test_an_older_strawmann_binary_gets_the_same_pill(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)])
            sm = {"commit": "cebb7c7a41c1", "dirty": False, "binary_sha256": "36ab295b7cec9ba4",
                  "optimize": "ReleaseFast"}
            runs[0].meta["strawmann"] = {**sm, "binary_predates_commit": True}
            html = report.build(runs, "t")
            self.assertIn("binary predates its checkout", html)
            self.assertIn("predates checkout <code>cebb7c7a41c1</code>", html)
            self.assertNotIn("commit <code>cebb7c7a41c1</code>", html)
            # Older runs have no key, and None is timestamps that could not be read.
            for known in ({}, {"binary_predates_commit": None}, {"binary_predates_commit": False}):
                runs[0].meta["strawmann"] = {**sm, **known}
                html = report.build(runs, "t")
                self.assertNotIn("predates its checkout", html)
                self.assertIn("commit <code>cebb7c7a41c1</code>", html)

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
                 mock.patch.object(provenance, "_proc_stdout_head", return_value=""), \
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
        so it names whatever HEAD happens to be, and that was a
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
                floor = {"rsd": {"W3": 0.1}, "dataset": "dbpedia", "env_hash": "e1",
                         "arms": ["strawmann"]}
                for over, want in (({"dataset": "sift1m"}, "sift1m"),
                                   ({"env_hash": "e2"}, "environment hash")):
                    why = regression.floor_refusals({**floor, **over}, ["base", "cand"])
                    self.assertEqual(len(why), 1)
                    self.assertIn(want, next(iter(why.values())).verdict)
                self.assertEqual(regression.floor_refusals(floor, ["base", "cand"]), {})
                # And a measured floor records both keys, so it can be refused later.
                m = regression.measure_noise([regression.RESULTS / "base", regression.RESULTS / "cand"], "s")
                self.assertEqual((m.dataset, m.env_hash), ("dbpedia", "e1"))
            finally:
                regression.RESULTS = old_results

    def test_a_one_engine_floor_names_the_engine_it_was_measured_on(self):
        """A Qdrant-only page said its floor "was measured on strawmANN alone"."""
        with tempfile.TemporaryDirectory() as tmp:
            report, runs, _df = self._pair(Path(tmp), [_row("W3", 4000)], [_row("W3", 2000)],
                                          sw_a=[], sw_b=[])
            for label in ("a", "b"):
                p = report.ROOT / "bench/results" / label / "run.json"
                p.write_text(json.dumps({**json.loads(p.read_text()), "engine_comm": "qdrant"}))
            (report.ROOT / "bench/results/noise.json").write_text(json.dumps({
                "rsd": {"W3": 0.02}, "reps": {"W3": 3}, "arms": ["qdrant"]}))
            html = " ".join(report.build(runs, "t").split())
            self.assertIn("measured on Qdrant alone; using it for both sides", html)
            self.assertNotIn("measured on strawmANN alone", html)
            # One engine's page has no ratio, so no second side to assume for.
            alone = report.build(runs[1:], "t")
            self.assertIn("run-to-run noise", " ".join(alone.split()))
            self.assertNotIn("Two engines means", alone)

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
