#!/usr/bin/env python3
"""Tests for report details."""

from __future__ import annotations

import calendar
import contextlib
import importlib
import importlib.util
import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import CONF_T3, Fixture, _reload, _row, _sweep, good_stamp
from report_fixtures import ReportCase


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
        as a string compare at each use, which is how `native` came to be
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
    way of having no number (not collected by this kernel, not this engine's
    cgroup, not implemented by this part, multiplexed and therefore
    extrapolated, or simply measured before the column existed), and each of
    them, printed as a zero, is a specific and wrong claim about a machine.
    """

    def _runs(self, *rowsets):
        return [self.report.Run(f"e{i}", list(rows), "", True, "h")
                for i, rows in enumerate(rowsets)]

    def test_voluntary_switches_are_shown_beside_involuntary(self):
        """Both, because they mean opposite things and only the pair reads.

        The voluntary count has been on every row since `procstat` grew the
        scheduler fields, and the table printed only the involuntary one, so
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
        # No reference counter on this row, so no frequency at all, not one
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

        Attaching to a Qdrant container fails outright: it runs as root, the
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
        the near fills twice, by an amount that depends on the topology, and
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
        survives, so "no data" has to mean "no card", not a card with an empty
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

        Not about the engines: about whether one of the instruments covered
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
    signature is a gap that *collapses* as offered rate rises: 1,404 ms at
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

    def test_the_reproduction_command_is_the_run_that_made_the_page(self):
        """The section's own steps swept a collection no reader joins, wrote
        `text-recall.json` where `text_recall.json` is read, and never ran
        Qdrant. It now names the driver, whose parser takes the flags."""
        import shlex

        import fullrun

        import workloads
        Run = self.report.Run
        meta = {"dataset": {"name": "laion-small-clip"}, "reps": 3, "perf_set": "default",
                "server_cpus_requested": "2-9", "client_cpus_requested": "0-1",
                "memory_vectors_requested": "cached",
                "harness": {"oversampling_policy": "pool",
                            "collection": {"segment_policy": "equal-work"}}}

        def parsed(rows, *metas):
            got = self.report.repro_command([
                Run(f"r{i}", rows, "", True, "h", meta=m) for i, m in enumerate(metas)])
            words = shlex.split(got.replace("\\\n", " "))
            env = words.pop(0) if "=" in words[0] else ""
            self.assertEqual(words[0], "bench/harness/fullrun.py")
            return env, fullrun.argument_parser().parse_args(words[1:]), got
        env, args, got = parsed([_row("W3", 1)], meta, {**meta, "qdrant": {"binary": "/b/qdrant"}})
        self.assertEqual((env, args.dataset, args.reps, args.server_cpus, args.perf,
                          args.oversampling_policy, args.features_only),
                         ("", "laion-small-clip", 3, "2-9", "default", "pool", False))
        self.assertEqual(args.client_cpus, "0-1")
        self.assertTrue(args.qdrant_binary)
        self.assertNotIn("--segment-policy", got)   # the default is not printed
        env, args, _ = parsed([_row("W20", 1), _row("W24-upload", None)], meta)
        self.assertTrue(args.features_only)
        self.assertEqual(env, "FEATURES=" + ",".join(
            name for name, table in workloads.FEATURE_TABLES.items()
            if {"W20", "W24-upload"} & {w.id for w in table()}))
        self.assertEqual(env.count(","), 1)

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
        # With no count on the writer's row it read "unknown" under a tile that
        # gave the settled figure.
        uncounted = report.storage_table([report.Run(
            "qd", [_row("W2", 100, disk_write_bytes=134 * G, io_source="cgroup"),
                   _row("W11", 100, background_s=26.0, io_source="cgroup")], "", True, "h")])
        self.assertIn(procstat.human_bytes(134 * G) + '<span class="sub">before the writers', uncounted)
        # No writer rows, nothing more to say.
        quiet = [report.Run(x, [_row("W2", 1, disk_write_bytes=G)], "", True, "h")
                 for x in ("a", "b")]
        self.assertNotIn("more", report.disk_kpi(quiet)["sub"])

    def test_bytes_written_by_some_of_the_rows_make_no_tile(self):
        """With the count on two of Qdrant's rows the tile read 5.4 GiB against
        405.1 MiB and called Qdrant better; the storage table refused it."""
        report = self.report

        def rows(second: int | None) -> list[dict]:
            return [_row("W2", 100, io_source="cgroup", disk_write_bytes=5),
                    _row("W3", 100, io_source="cgroup", disk_write_bytes=second)]
        whole = report.Run("sm", rows(7), "", True, "h")
        self.assertIsNotNone(report.disk_kpi([whole, whole]))
        self.assertIsNone(report.disk_kpi([whole, report.Run("qd", rows(None), "", True, "h")]))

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
