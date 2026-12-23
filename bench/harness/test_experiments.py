#!/usr/bin/env python3
"""Tests for experiments."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    engine_start_stubbed,
    workloads_patch,
)

import workloads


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

    def test_a_row_that_did_not_measure_fails_the_ab_and_is_named(self):
        """It exited 0 with every row FAILED and an empty summary."""
        args = types.SimpleNamespace(reps=1, server_cpus="4-11", queries=10)
        ran = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(self.ab.engines, "wipe_strawmann_storage", lambda: True), \
                mock.patch.object(self.ab.ab_common, "session",
                                  lambda _e, _u, _uri, _r, body: ran.append(1) or body() or 0), \
                mock.patch.object(self.ab.fullrun, "settle", lambda *_a: None), \
                mock.patch.object(self.ab, "profile", lambda *_a: None), \
                mock.patch.object(self.ab, "measure", lambda _w, _uri, _o, arm, _rep:
                                  {"status": "FAILED" if arm == "batch8" else "ok"}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = self.ab.run_sessions(args, Path(tmp), [])
        self.assertEqual((rc, len(ran)), (1, 2))    # the other session still ran
        self.assertIn("batch8 rep 1 W9: FAILED", err.getvalue())
        self.assertNotIn("stream", err.getvalue())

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

    def test_rows_whose_request_is_in_their_spec_are_not_one_configuration(self):
        """W15-sat and W15-b0 send the same flags and differ in the request
        config: scifact 1130's W15-b0 (rsd 0.19) gave W15-sat a +-57% band."""
        old = self.w.CTX.DATASET
        self.addCleanup(self.w.use_dataset, old)
        self.w.use_dataset("scifact")
        self.assertEqual(self.w.identical_invocations(), [])
        self.w.use_dataset(old)
        with mock.patch.object(self.w.CTX, "FEATURES", tuple(
                f for f in self.w.FEATURE_TABLES if f not in self.w.BFB_LACKS)):
            grouped = {i for g in self.w.identical_invocations() for i in g}
            feature = {r.id for r in self.w.table() if r.feature is not None}
        self.assertTrue(feature)
        self.assertEqual(grouped & feature, set())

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

    def _main(self, *extra):
        with mock.patch.object(self.ab.ab_common, "host_setting_failures", list), \
                mock.patch.object(self.ab.ab_common, "warn_foreign", lambda *_a: None), \
                mock.patch.object(self.ab.ab_common, "prepare",
                                  lambda ds, _cpus: workloads.use_dataset(ds)), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = self.ab.main(["commit_ab.py", "--server-cpus", "4-11", "--client-cpus", "0-3",
                               "--commits", "HEAD", *extra])
        return rc, err.getvalue()

    def test_a_mistyped_row_stops_before_the_build(self):
        """A KeyError after the builds, and for `--rows` after the upload."""
        self.addCleanup(workloads.use_dataset, workloads.DATASET)
        with mock.patch.object(self.ab, "build", side_effect=AssertionError("built")):
            for flags in (("--rows", "W4", "W10-ef129"), ("--upload", "W12-uplaod")):
                rc, err = self._main("--dataset", "sift1m", *flags)
                self.assertEqual(rc, 2)
                self.assertIn(flags[-1], err)
                self.assertNotIn("W4", err)
        # The two drivers that index the table the same way.
        for name, args in (("qdrant_build_ab", ["--arm", f"a={sys.executable}"]),
                           ("reclaim_ab", [])):
            ab = importlib.import_module(name)
            with mock.patch.object(ab.ab_common, "prepare", lambda *_a: None), \
                    mock.patch.object(ab.ab_common, "session",
                                      side_effect=AssertionError("started")), \
                    mock.patch.object(importlib.import_module("procstat"),
                                      "ENGINE_PREFIXES", ("python",)), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(ab.main([name, "--server-cpus", "4-11", "--client-cpus", "0-3",
                                          *args, "--rows", "W10-ef129"]), 2)
            self.assertIn("W10-ef129", err.getvalue())

    def test_an_earlier_run_s_recall_is_not_this_one_s(self):
        """The default tag is per day, so a second run whose sweep failed
        printed the first one's W16 recall."""
        self.addCleanup(workloads.use_dataset, workloads.DATASET)
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "recall.json"
            old.write_text(json.dumps({"points": [{"ef": 32, "recall_at_10": 0.9957}]}))
            with mock.patch.object(self.ab.recall, "recall_path", lambda *_a, **_k: old), \
                    mock.patch.object(self.ab.fullrun, "RESULTS", Path(tmp)), \
                    mock.patch.object(self.ab, "build", lambda _c: Path("/x/strawmann")), \
                    mock.patch.object(self.ab, "run_sessions", lambda *_a: 1):
                rc, _ = self._main("--dataset", "laion-small-clip", "--tag", "t",
                                   "--upload", "W16-upload", "--rows", "W16-ef32",
                                   "--recall-tests")
            self.assertEqual(rc, 1)
            self.assertNotIn("0.9957", (Path(tmp) / "t/summary.txt").read_text())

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
        self.assertEqual(run.call_args.kwargs["timeout"], workloads.GATE_TIMEOUT_S)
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

    def test_w12_refuses_a_corpus_its_fit_has_no_width_for(self):
        """The industrial corpus was measured for W12 and never reported."""
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err, \
                mock.patch.object(self.pa.commit_ab, "main",
                                  side_effect=AssertionError("measured")):
            self.pa.main(["planner_ab.py", "--datasets", "industrial-title-granite-768"])
        self.assertIn("--workload W16", err.getvalue())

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
            share, said = r.reclaim(cg, 1 << 50)
            self.assertEqual(share, 0.0)
            self.assertIn("eng.scope: ", said)
            self.assertEqual((cg / "memory.reclaim").read_text(), str(1 << 50))
            # The kernel's EAGAIN for a partial reclaim is said, not raised.
            (cg / "memory.reclaim").unlink()
            (cg / "memory.reclaim").mkdir()
            self.assertIn("(Is a directory)", r.reclaim(cg, 1)[1])
            (cg / "memory.current").unlink()
            share, said = r.reclaim(cg, 1)
            self.assertIsNone(share)
            self.assertIn("memory.current unreadable", said)


    @contextlib.contextmanager
    def _main(self, status):
        """`main` on a fake engine: `status(arm, round)` is each row's; yields
        a function that runs it and returns `(rc, rows measured, stderr)`."""
        r = importlib.import_module("reclaim_ab")
        measured = []

        def measure(w, uri, out, arm, rnd):
            measured.append((arm, rnd))
            return {"id": w.id, "status": status(arm, rnd)}

        def run():
            with contextlib.redirect_stderr(io.StringIO()) as err, \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = r.main(["reclaim_ab.py", "--server-cpus", "4-11", "--client-cpus", "0-3",
                             "--rows", "W10-ef32", "--rounds", "2"])
            return rc, measured, err.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            cg = Path(tmp) / "eng.scope"
            cg.mkdir()
            (cg / "memory.reclaim").write_text("")
            with mock.patch.object(r.fullrun, "RESULTS", Path(tmp)), \
                    mock.patch.object(r.fullrun, "settle", lambda *_a: None), \
                    mock.patch.object(r.ab_common, "prepare", lambda *_a: None), \
                    mock.patch.object(r.ab_common, "session",
                                      lambda _e, _u, _uri, _r, body, after=None: body() or 0), \
                    mock.patch.object(r, "engine_cgroup", lambda: cg), \
                    mock.patch.object(r.commit_ab, "measure", measure):
                yield run

    def test_a_row_that_did_not_measure_fails_the_ab_and_is_named(self):
        r = importlib.import_module("reclaim_ab")
        with self._main(lambda arm, rnd: "FAILED" if (arm, rnd) == ("reread", 2) else "ok") as run, \
                mock.patch.object(r, "memory_current", mock.Mock(side_effect=[8 << 30, 1 << 30])):
            rc, measured, err = run()
        self.assertEqual(rc, 1)
        self.assertEqual(len(measured), 5)
        self.assertIn("reread 2 W10-ef32: FAILED", err)

    def test_a_reclaim_that_did_not_happen_measures_no_reread_round(self):
        """It measured them on resident pages, labelled them `reread` and
        exited 0: "no difference" from a run that varied nothing."""
        r = importlib.import_module("reclaim_ab")
        for readings in ([8 << 30, 8 << 30], [8 << 30, 7 << 30], [None, None], [8 << 30, None]):
            with self.subTest(readings), self._main(lambda *_a: "ok") as run, \
                    mock.patch.object(r, "memory_current", mock.Mock(side_effect=readings)):
                rc, measured, err = run()
                self.assertEqual(rc, 1)
                self.assertEqual(measured, [("resident", 1), ("resident", 2)])
                self.assertIn("reclaimed", err)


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

    def test_a_row_that_did_not_measure_fails_the_ab_and_is_named(self):
        args = types.SimpleNamespace(reps=2, rows=["W4"], upload="W2", server_cpus="4-11",
                                     settle_timeout=1.0)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(self.ab.ab_common, "session",
                                  lambda _e, _u, _uri, _r, body: body() or 0), \
                mock.patch.object(self.ab.fullrun, "settle", lambda *_a: None), \
                mock.patch.object(self.ab.commit_ab, "measure", lambda _w, _uri, _o, _arm, rep:
                                  {"status": "ok" if rep == 1 else "FAILED"}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = self.ab.run_sessions(args, Path(tmp), {"a": Path("/x/qdrant")}, [])
        self.assertEqual(rc, 1)
        self.assertIn("a rep 2 W4: FAILED", err.getvalue())
        self.assertNotIn("rep 1", err.getvalue())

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
                mock.patch.object(self.c.engines, "run_child",
                                  lambda cmd, **k: seen.append(cmd) or 0), \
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
                mock.patch.object(ab.commit_ab, "measure", lambda *_a: {"status": "ok"}), \
                mock.patch.object(ab.ab_common, "session",
                                  lambda _e, _u, _uri, _r, body: body()):
            self.assertEqual(ab.run_sessions(args, Path(tmp), {"a": Path("/x/qdrant")}, []), 0)
        self.assertEqual(seen, [20.0])
        self.assertEqual(gate.SETTLE_TIMEOUT_S, 300)
