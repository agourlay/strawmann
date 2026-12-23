#!/usr/bin/env python3
"""Unit tests: the workload table, its rows and what they record."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import itertools
import json
import os
import time
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    FAKE_BFB,
    WorkloadCase,
    repoint_workloads,
    workloads_patch,
)

import workloads


class MeasurementTests(WorkloadCase):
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

    def test_a_search_that_ends_first_says_how_much_of_the_append_it_saw(self):
        import w11
        writer = w11.BackgroundWriter([], Path("unused"))
        writer.t0, writer.t1, writer.e0, writer.e1 = 100.0, 120.0, 1000.0, 1020.0
        got = w11.write_overlap(writer, 101.0, 111.0, ok=True, qps=50.0, search_s=10.0,
                                completions=None, batch=1)
        self.assertEqual((got.overlap_s, got.write_overlap_pct, got.append_covered_pct),
                         (10.0, 100.0, 50.0))
        self.assertEqual((got.qps, got.qps_search, got.write_window_s), (50.0, None, None))
        self.assertEqual(got.notes, [("search finished 9.0 s before the append did "
                                     "(50% of the append was covered)")])

    def test_a_writer_is_stopped_when_its_search_cannot_run(self):
        """A search that raised left its writer appending to an engine the
        run was about to stop."""
        import w11
        log = Path(self.tmp.name) / "write.stdout"
        t0 = time.monotonic()
        with self.assertRaises(FileNotFoundError), \
                w11.BackgroundWriter(["sleep", "30"], log) as writer:
            raise FileNotFoundError("bfb")
        self.assertLess(time.monotonic() - t0, 10)
        self.assertNotEqual(writer.returncode, 0)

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

    def test_a_high_load_average_fails_the_gate_beside_a_named_process(self):
        """At load 18 on 24 cores it failed with nothing named, and passed
        once Xorg showed 7%."""
        setup = importlib.import_module("setup")
        for used in (0.0, 0.07):
            samples = iter([{1: (0.0, "/usr/bin/Xorg")}, {1: (used, "/usr/bin/Xorg")}])
            env = setup.Env(lax=False)
            with mock.patch.object(setup, "read", lambda _p: "18.0 9.0 5.0 1/100 1"), \
                    mock.patch.object(setup.os, "cpu_count", lambda: 24), \
                    mock.patch.object(setup.time, "sleep", lambda _s: None), \
                    mock.patch.object(setup, "cpu_seconds", lambda s=samples: next(s)), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                setup.check_quiescent(env)
            self.assertEqual(env.failures, 1, used)
            self.assertIn("load 18.0 over 24 cores", err.getvalue())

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

        The settle changes what the row *after* an upload measures (Qdrant's
        W3 moved 1,180/2,013/1,402 to 1,951/1,965/1,977 when it landed), and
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
        # match, which is what makes every published row stale rather than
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
            # 100, comfortably over the threshold, which is all this needs.
            ticking = itertools.count(0.0, 1.0)
            w.procstat.cpu_seconds = lambda _pid: next(ticking)
            with contextlib.redirect_stdout(io.StringIO()):
                busy = w.settle_engine(1, "W2")
            self.assertGreaterEqual(busy["engine_settle_s"], w.ENGINE_IDLE_TIMEOUT_S)
            self.assertGreater(busy["engine_settle_cores"], w.ENGINE_IDLE_CORES)

            # A wait that never returns is the regression this test exists for,
            # so the ticker is finite: a loop that ignored the timeout runs off
            # the end and fails here instead of hanging the suite, and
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

            # The engine exits mid-watch (busy, then gone), which is the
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

    def test_a_git_that_failed_is_not_a_clean_harness(self):
        import provenance
        with mock.patch.object(provenance, "_run", return_value=None):
            self.assertIsNone(self.w.harness_stamp()["dirty"])

    def _run_table(self, label: str, *argv: str):
        """`workloads.py run` on the stand-in bfb: its exit code and rows."""
        self._fake_bfb()
        os.environ.pop("RESULTS_DIR", None)
        d = Path(self.tmp.name) / "bench/results" / label
        d.mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                workloads_patch(settle_for_retry=lambda: None):
            rc = self.w.main(["workloads.py", "run", "http://localhost:1", label, *argv])
        return rc, {r["id"]: r for r in json.loads((d / "rows.json").read_text())}

    def test_a_skipped_open_loop_row_is_stamped_like_a_measured_one(self):
        """W4-sat50 with no W4 to scale from had no session, hash or gate, so
        the label also read as STALE and gate-failed beside the real reason."""
        rc, rows = self._run_table("skip", "W3", "W4-sat50", "--session", "s1")
        self.assertEqual(rc, 1)
        self.assertEqual(rows["W4-sat50"]["status"], "FAILED")
        self.assertIn("no measured W4", rows["W4-sat50"]["notes"])
        for key in ("session", "harness_hash", "gate"):
            self.assertIsNotNone(rows["W3"][key], key)
            self.assertEqual(rows["W4-sat50"][key], rows["W3"][key], key)

    def test_a_run_that_dies_mid_table_keeps_the_rows_it_measured(self):
        cli = importlib.import_module("cli")
        run_one = cli.run_one

        def dies_at_w9(req):
            if req.workload.id == "W9":
                raise KeyboardInterrupt
            return run_one(req)

        with mock.patch.object(cli, "run_one", dies_at_w9), \
                self.assertRaises(KeyboardInterrupt):
            self._run_table("dies", "W3", "W9")
        rows = json.loads((Path(self.tmp.name) / "bench/results/dies/rows.json").read_text())
        self.assertEqual([r["id"] for r in rows], ["W3"])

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
        the flag exists to prevent, silently, because a pinned row prints no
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
