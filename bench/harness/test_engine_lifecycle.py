#!/usr/bin/env python3
"""Tests for engine lifecycle."""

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
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    FullrunCase,
)

import workloads


class QdrantRestPortTests(unittest.TestCase):
    """A Qdrant off the default REST port is the one its REST calls reach.

    `qdrant_ab.py` runs Qdrant on 6336, and a two-phase upload's PATCH went
    to 6333: connection refused, or another Qdrant's collection changed."""

    def test_rest_calls_follow_the_exported_port(self):
        seen = []

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def urlopen(req, timeout=None):
            seen.append(req.full_url)
            return Resp(b"{}")

        with mock.patch.dict(os.environ, {"QDRANT_REST_PORT": "6336"}), \
                mock.patch("urllib.request.urlopen", urlopen):
            workloads._qdrant_rest("http://h:6335", "/collections/c")
        self.assertEqual(seen, ["http://h:6336/collections/c"])
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch("urllib.request.urlopen", urlopen):
            os.environ.pop("QDRANT_REST_PORT", None)
            workloads._qdrant_rest("http://h:6334", "/x")
        self.assertEqual(seen[-1], "http://h:6333/x")

    def test_qdrant_ab_exports_its_rest_port_to_the_rows(self):
        ab = importlib.import_module("qdrant_ab")
        got = {}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(ab.results_io, "run_into",
                                  lambda *a: got.update(env=a[-1])):
            ab.run_rows("a", ["W3"], Path(d), {"K": "V"})
        self.assertEqual(got["env"], {"QDRANT_REST_PORT": str(ab.REST_PORT), "K": "V"})

    def test_qdrant_ab_refuses_a_label_that_has_results(self):
        """`rows.json` is merged per row, so a second A/B with fewer rows was
        judged on the first one's too."""
        ab = importlib.import_module("qdrant_ab")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ab, "ROOT", Path(d)), \
                mock.patch.object(ab.shutil, "which", return_value="/usr/bin/docker"), \
                mock.patch.object(ab, "wait_quiet", side_effect=RuntimeError("would measure")):
            (Path(d) / "bench/results/v2-old").mkdir(parents=True)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                ab.main(["qdrant_ab.py", "q:v1", "q:v2"])
            (Path(d) / "bench/results/v2-rep3").mkdir()
            with self.assertRaises(SystemExit) as cm:
                ab.main(["qdrant_ab.py", "q:v1", "q:v2"])
            self.assertIn("already has v2-rep3;", str(cm.exception))

    def test_provenance_asks_the_exported_port(self):
        import provenance
        asked = []

        def root(port, timeout=5):
            asked.append(str(port))
            return {"version": "1.2.3"}

        with mock.patch.dict(os.environ, {"QDRANT_REST_PORT": "6336"}), \
                mock.patch.object(provenance, "qdrant_rest_root", root):
            got = provenance._qdrant_version("c", "img:dev", "", "host")
        self.assertEqual(asked, ["6336"])
        self.assertEqual(got["version"], "1.2.3")


class EngineOwnerTests(FullrunCase):
    """Leftover engines are stopped by name, but not another live driver's:
    a second driver (`commit_ab`, `w9_ab`, an overlapping timer) stopped a
    running night's engines by their shared scope and container names."""

    def setUp(self):
        super().setUp()
        self.rt = tempfile.TemporaryDirectory()
        self.addCleanup(self.rt.cleanup)
        env = mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": self.rt.name})
        env.start()
        self.addCleanup(env.stop)
        self.calls = []
        self.e = self.f.engines
        sh = mock.patch.object(self.e, "sh", lambda argv, *a, **k: self.calls.append(argv) or (0, ""))
        sh.start()
        self.addCleanup(sh.stop)
        which = mock.patch.object(self.e.shutil, "which", lambda _n: "/usr/bin/x")
        which.start()
        self.addCleanup(which.stop)

    def own(self, name, pid, start):
        f = Path(self.rt.name) / "strawmann-owners" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{pid} {start}\n")

    def test_own_claim_is_not_another_driver(self):
        e = self.e
        e.claim(e.QDRANT_SCOPE)
        self.assertIsNone(e.live_owner(e.QDRANT_SCOPE))
        self.assertTrue(e.stop_scope(e.QDRANT_SCOPE))
        self.assertEqual(len(self.calls), 1)

    def test_a_live_drivers_scope_is_left_running(self):
        e, parent = self.e, os.getppid()
        self.own(e.STRAWMANN_SCOPE, parent, e._proc_start(parent))
        self.assertEqual(e.live_owner(e.STRAWMANN_SCOPE), parent)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            e.stop_leftover_scopes()
        self.assertEqual([a[-1] for a in self.calls], [f"{e.QDRANT_SCOPE}.scope"])
        self.assertIn(str(parent), err.getvalue())

    def test_a_dead_or_reused_owner_is_a_leftover(self):
        self.own(self.e.QDRANT_SCOPE, os.getppid(), "0")   # pid reused since
        self.own(self.e.STRAWMANN_SCOPE, 2 ** 22 + 1, "5")  # no such pid
        self.e.stop_leftover_scopes()
        self.assertEqual(len(self.calls), 2)

    def test_qdrant_start_refuses_beside_a_live_drivers_container(self):
        parent = os.getppid()
        self.own(self.f.QDRANT_CONTAINER, parent, self.e._proc_start(parent))
        engine = self.f.qdrant_engine("0-3", None, "equal-work")
        with mock.patch.object(engine, "wipe_storage",
                               lambda: self.fail("wiped a live run's storage")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(engine.start())
        self.assertFalse([a for a in self.calls if a[:2] == ["docker", "rm"]])

    def test_a_failed_stop_only_allows_cleanup_of_an_inactive_scope(self):
        for state, expected in (("inactive", True), ("active", False), ("", False)):
            with mock.patch.object(self.e, "sh", side_effect=[(1, ""), (0, state)]):
                self.assertEqual(self.e.stop_scope(self.e.QDRANT_SCOPE), expected)

    def test_a_slow_shutdown_that_ends_is_a_stop(self):
        """`systemctl stop` gave up at its 60 s with the unit `deactivating`;
        the wait on the process then saw it end, and the stop still read as
        failed, so the storage stayed and `stop_and_wipe` raised."""
        e = self.e
        for engine in (e.StrawmannNative(["x"], 1, Path("log"), wipe=False),
                       e.QdrantBinary(Path("q"), "0", 1, 2, Path("s"), Path("log"))):
            for after, stopped in (("inactive", True), ("active", False)):
                ended = []
                engine.proc = mock.Mock(wait=lambda e=ended, **_k: e.append(1))
                if isinstance(engine, e.QdrantBinary):
                    engine.running = True

                def sh(argv, *_a, ended=ended, after=after, **_k):
                    if argv[2] == "stop":
                        return 1, ""
                    return 0, after if ended else "deactivating"

                with mock.patch.object(e, "sh", sh):
                    if stopped:
                        engine.stop()
                        self.assertFalse(getattr(engine, "running", False))
                    elif isinstance(engine, e.StrawmannNative):
                        self.assertRaises(RuntimeError, engine.stop)
                    else:
                        engine.stop()
                        self.assertTrue(engine.running)

    def test_a_scope_another_driver_owns_is_not_claimed(self):
        """An A/B started during a night took the night's owner record, and its
        cleanup could then kill the night's engine."""
        e, parent = self.e, os.getppid()
        self.own(e.STRAWMANN_SCOPE, parent, e._proc_start(parent))
        with contextlib.redirect_stderr(io.StringIO()):
            e.maybe_scope(["x"], e.STRAWMANN_SCOPE)
        self.assertEqual(e.live_owner(e.STRAWMANN_SCOPE), parent)

    def test_strawmann_start_refuses_beside_a_live_drivers_scope(self):
        e, parent = self.e, os.getppid()
        self.own(e.STRAWMANN_SCOPE, parent, e._proc_start(parent))
        engine = self.f.strawmann_engine(self.f.RunConfig(server_cpus="0-3"), 6334,
                                         Path(self.tmp.name) / "log", 2, 1000)
        with mock.patch.object(engine, "wipe_storage",
                               lambda: self.fail("wiped a live run's arenas")), \
                mock.patch.object(e.subprocess, "Popen", lambda *a, **k: self.fail("started")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(engine.start())


class EngineBusyPortTests(FullrunCase):
    """Only `QdrantBinary.start` refused busy ports: the container (host
    network) and strawmANN started against whatever already held them."""

    def test_every_engine_refuses_a_port_something_holds(self):
        f, e = self.f, self.f.engines
        binary = Path(self.tmp.name) / "qdrant"
        binary.write_text("")
        log = Path(self.tmp.name) / "log"
        for engine in (f.strawmann_engine(f.RunConfig(server_cpus="0-3"), 6334, log, 2, 1000),
                       e.QdrantBinary(binary, "0-3", 6334, 6333, Path(self.tmp.name), log),
                       e.QdrantDocker("img", "c", Path(self.tmp.name))):
            with mock.patch.object(e, "stop_scope", lambda _u: True), \
                    mock.patch.object(e, "live_owner", lambda _n: None), \
                    mock.patch.object(e, "sh", lambda *a, **k: self.fail("ran a command")), \
                    mock.patch.object(e, "wipe_strawmann_storage", lambda: self.fail("wiped")), \
                    mock.patch.object(e, "ports_in_use", lambda ports: [f"{ports[0]} pid=1"]), \
                    mock.patch.object(e.subprocess, "Popen", lambda *a, **k: self.fail("ran")), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                if isinstance(engine, e.QdrantDocker):
                    engine.remove = lambda: None
                self.assertIsNone(engine.start(), engine.name)
            self.assertIn("refusing rather than measuring", err.getvalue())
            self.assertTrue(binary.exists())
            self.assertEqual(list(binary.parent.glob("run-*")), [])
            if isinstance(engine, e.ManagedQdrant):
                self.assertIsNone(engine.lease)


class IsaSweepStaleRepsTests(unittest.TestCase):
    """`--reps 1` after `--reps 3` medianed over the old sweep's reps 2 and 3."""

    def test_a_run_clears_its_arms_old_reps_only(self):
        isa = importlib.import_module("isa_sweep")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(isa, "RESULTS", Path(d)):
            for name in ("avx2-rep1", "avx2-rep3", "avx2-256-rep2", "baseline-rep1"):
                (Path(d) / name).mkdir()
                (Path(d) / name / "rows.json").write_text(json.dumps(
                    [{"id": "W3", "qps": 1.0}]))
            isa.clear_reps(["avx2", "baseline"])
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["avx2-256-rep2"])
            self.assertEqual(isa.collect(["W3"]), {"avx2-256": {"W3": [1.0]}})

    def test_a_ratio_against_an_earlier_sweeps_baseline_is_said(self):
        isa = importlib.import_module("isa_sweep")
        for names, said in ((["avx2"], True), (["avx2", "baseline"], False)):
            args = types.SimpleNamespace(arms=names, rows=["W3"], reps=1, port=1, vs="baseline",
                                         server_cpus="4-11", client_cpus="0-3", perf=None)
            with tempfile.TemporaryDirectory() as d, mock.patch.object(isa, "RESULTS", Path(d)), \
                    mock.patch.object(isa.Arm, "built", True), \
                    mock.patch.object(isa.workloads.provenance, "warn_stale_strawmann"), \
                    mock.patch.object(isa, "wait_quiet", lambda: 0), \
                    mock.patch.object(isa, "run_arm"), \
                    mock.patch.object(isa, "cmd_table", lambda _a: 0), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(isa.cmd_run(args), 0)
            self.assertEqual("baseline was not in this sweep" in out.getvalue(), said, names)

    def test_an_arm_is_not_confirmed_by_a_longer_name(self):
        """`avx512` was found inside `isa build : avx512-vnni`."""
        isa = importlib.import_module("isa_sweep")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "server.log").write_text("  isa build              : avx512-vnni\n")
            isa.confirm_arm(Path(d), isa.arms(["avx512-vnni"])[0])
            with self.assertRaises(SystemExit) as cm:
                isa.confirm_arm(Path(d), isa.arms(["avx512"])[0])
            self.assertIn("avx512-vnni", str(cm.exception))


class StrawmannReadinessTests(unittest.TestCase):
    """Readiness was `"bind" in log`, a word only the usage text prints."""

    def test_only_the_listening_banner_is_ready(self):
        import engines
        self.assertTrue(engines.strawmann_listening(
            "strawmann listening on 127.0.0.1:6334\n  build mode : ReleaseFast\n"))
        usage = ("error: bad --workers\nusage: strawmann [options]\n"
                 "  --host <ip>          bind address           (default 127.0.0.1)\n")
        self.assertFalse(engines.strawmann_listening(usage))
        self.assertFalse(engines.strawmann_listening(""))

    def test_an_interrupted_start_stops_the_engine(self):
        """`running_engine` owns a start that returned, so ^C in the readiness
        wait left strawmANN on its port and its cores."""
        import engines
        with tempfile.TemporaryDirectory() as tmp:
            engine = engines.StrawmannNative(["/x/strawmann"], 6334, Path(tmp) / "server.log",
                                             wipe=False)
            proc = mock.Mock(pid=1, **{"poll.return_value": None})
            ended = []
            with mock.patch.object(engines, "stop_scope", lambda _u: True), \
                    mock.patch.object(engines, "refuse_busy_ports", lambda *_a: False), \
                    mock.patch.object(engines, "maybe_scope", lambda argv, _u: argv), \
                    mock.patch.object(engines.subprocess, "Popen", lambda *a, **k: proc), \
                    mock.patch.object(engines, "_terminate", lambda p, _s: ended.append(p)), \
                    mock.patch.object(engines.time, "sleep", side_effect=KeyboardInterrupt), \
                    self.assertRaises(KeyboardInterrupt), engines.running_engine(engine):
                self.fail("never started")
        self.assertEqual(ended, [proc])


class QdrantBinaryLogFdTests(FullrunCase):
    """The native Qdrant's start opened the server log and never closed it."""

    def test_the_log_handle_is_closed_after_the_start(self):
        f, e = self.f, self.f.engines
        handles = []
        binary = Path(self.tmp.name) / "qdrant"
        binary.write_text("")
        engine = f.qdrant_engine("0-3", binary, "equal-work")
        engine.storage = Path(self.tmp.name)
        with mock.patch.object(e, "stop_scope", lambda _u: True), \
                mock.patch.object(e, "ports_in_use", lambda _p: []), \
                mock.patch.object(engine, "wipe_storage", lambda: True), \
                mock.patch.object(e, "qdrant_cwd", lambda: Path(self.tmp.name)), \
                mock.patch.object(e, "maybe_scope", lambda argv, _u: argv), \
                mock.patch.object(e, "await_qdrant", lambda *a, **k: "1.0"), \
                mock.patch.object(e.subprocess, "Popen",
                                  lambda argv, stdout=None, **k: handles.append(stdout)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(engine.start(), "1.0")
        engine.lease.close()
        self.assertEqual(len(handles), 1)
        self.assertTrue(handles[0].closed)


class QdrantExitedAtStartTests(FullrunCase):
    def test_a_qdrant_that_dies_at_once_is_named_with_its_log(self):
        """It cost the full 180 s, and the message named neither its exit nor
        its log."""
        f, e = self.f, self.f.engines
        binary = Path(self.tmp.name) / "qdrant"
        binary.write_text("#!/bin/sh\necho 'invalid config' >&2\nexit 3\n")
        binary.chmod(0o755)
        log = Path(self.tmp.name) / "qdrant-server.log"
        engine = e.QdrantBinary(binary, "0", 1, 2, Path(self.tmp.name) / "storage", log)
        with mock.patch.object(e, "stop_scope", lambda _u: True), \
                mock.patch.object(e, "refuse_busy_ports", lambda *_a: False), \
                mock.patch.object(e, "qdrant_cwd", lambda: Path(self.tmp.name)), \
                mock.patch.object(e, "maybe_scope", lambda argv, _u: argv), \
                mock.patch.object(f.provenance, "qdrant_rest_root",
                                  side_effect=OSError("connection refused")), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            t0 = time.monotonic()
            self.assertIsNone(engine.start())
        self.assertLess(time.monotonic() - t0, 30)
        for said in ("exited with 3", str(log), "invalid config"):
            self.assertIn(said, err.getvalue())


class PerfSetValidationTests(FullrunCase):
    """An unknown `--perf SET` was refused only by the arm's `workloads.py
    run`, after the gate, the build and the engine start."""

    def test_an_unknown_set_is_refused_at_parse_time(self):
        isa = importlib.import_module("isa_sweep")
        for main in (self.f.main, isa.main):
            with contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as cm:
                main(["x", *(["run"] if main is isa.main else []), "--perf", "nosuch"])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("invalid choice", err.getvalue())


class IsaSweepArmNameTests(unittest.TestCase):
    def test_an_unknown_vs_arm_is_refused_before_the_sweep(self):
        """`--vs avx3` ran the sweep, then printed the table with no ratios."""
        isa = importlib.import_module("isa_sweep")
        with contextlib.redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(SystemExit) as cm:
            isa.main(["x", "table", "--vs", "avx3"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("invalid choice: 'avx3'", err.getvalue())


class GateTimeoutTests(unittest.TestCase):
    """`run_gate_with_retry` ran `bench/setup.py check` with no timeout."""

    def test_a_hung_gate_is_a_failure_not_a_wait(self):
        seen = []

        def run(argv, timeout=None, **_k):
            seen.append(timeout)
            raise subprocess.TimeoutExpired(argv, timeout)

        with mock.patch.object(workloads.subprocess, "run", run):
            gate = workloads.run_gate_with_retry()
        self.assertEqual(seen, [workloads.GATE_TIMEOUT_S])
        self.assertNotEqual(gate.returncode, 0)
        self.assertIn("timed out", gate.stdout)
        self.assertFalse(workloads.transient_gate_failure(gate.stdout))


class CommitAbRecallRcTests(unittest.TestCase):
    """`commit_ab` ran the W16 recall sweep with `check=False` and dropped
    its exit code, so an A/B whose sweep failed exited 0."""

    def test_a_failed_recall_sweep_fails_the_ab(self):
        ab = importlib.import_module("commit_ab")
        args = types.SimpleNamespace(
            arms=[ab.Arm("a", "/x/strawmann"), ab.Arm("b", "/y/strawmann")],
            server_cpus="4-11", reps=1, rows=["W4"], recall_tests=True, tag="t",
            upload="W2")
        ran = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ab.ab_common, "session",
                                  lambda engine, up, uri, d, body: body() or 0), \
                mock.patch.object(ab, "measure", lambda *a: {"status": "ok"}), \
                mock.patch.object(ab, "drain_lines", lambda log: []), \
                mock.patch.object(ab.fullrun, "settle", lambda *a: None), \
                mock.patch.object(ab.fullrun, "say", lambda *a: None), \
                mock.patch.object(ab.subprocess, "run",
                                  lambda argv, **k: ran.append(argv)
                                  or mock.Mock(returncode=len(ran) % 2)), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = ab.run_sessions(args, Path(tmp), {"a": Path("/x"), "b": Path("/y")}, [])
        self.assertEqual(len(ran), 2)       # both arms swept, after the failure too
        self.assertEqual(rc, 1)
        self.assertIn("recall sweep exited 1", err.getvalue())

    def test_a_row_that_did_not_measure_fails_the_ab_and_is_named(self):
        """The summary's medians drop it, so an arm of 2 reps read as one of 3."""
        ab = importlib.import_module("commit_ab")
        args = types.SimpleNamespace(
            arms=[ab.Arm("a", "/x/strawmann")], server_cpus="4-11", reps=2, rows=["W4"],
            recall_tests=False, tag="t", upload="W2")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ab.ab_common, "session",
                                  lambda engine, up, uri, d, body: body() or 0), \
                mock.patch.object(ab, "measure", lambda w, uri, out, commit, rep:
                                  {"status": "ok" if rep == 1 else "FAILED"}), \
                mock.patch.object(ab, "drain_lines", lambda log: []), \
                mock.patch.object(ab.fullrun, "settle", lambda *a: None), \
                mock.patch.object(ab.fullrun, "say", lambda *a: None), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = ab.run_sessions(args, Path(tmp), {"a": Path("/x")}, [])
        self.assertEqual(rc, 1)
        self.assertIn("a rep 2 W4: FAILED", err.getvalue())
        self.assertNotIn("rep 1", err.getvalue())


class DriverDefaultsTests(unittest.TestCase):
    """Defaults the drivers each wrote out: the CPU split in six places, the
    engine's capacity as a constant, arm order rotated in one driver only."""

    def test_the_cpu_split_has_one_definition(self):
        import planner_ab
        import planner_calibration

        import paths
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SERVER_CPUS", None)
            os.environ.pop("CLIENT_CPUS", None)
            self.assertEqual((paths.server_cpus(), paths.client_cpus()), ("4-11", "0-3"))
            os.environ["SERVER_CPUS"] = "2-9"
            self.assertEqual(paths.server_cpus(), "2-9")
        for mod in (planner_ab, planner_calibration):
            src = Path(mod.__file__).read_text()
            self.assertNotIn('"4-11"', src, mod.__name__)
        self.assertNotIn('"4-11"', (Path(__file__).with_name("nightrun.py")).read_text())

    def test_every_ab_rotates_its_arms(self):
        import ab_common
        self.assertEqual(ab_common.plan(["a", "b"], 2), [(1, "a"), (1, "b"), (2, "b"), (2, "a")])
        for name in ("isa_sweep", "qdrant_ab", "commit_ab"):
            self.assertIn("ab_common.plan", (Path(__file__).with_name(f"{name}.py")).read_text(), name)

    def test_an_isa_arm_has_the_tables_capacity(self):
        isa = importlib.import_module("isa_sweep")
        argv = isa.server_argv(isa.arms(["avx2"])[0], 6334)
        self.assertEqual(int(argv[argv.index("--capacity") + 1]), workloads.required_capacity())


class ConfiguredPathsTests(unittest.TestCase):
    """`commit_ab.WORKTREES` and nightrun's Qdrant binary ignored the
    configured roots for paths under one user's home."""

    def test_the_ab_worktrees_live_under_the_cache_root(self):
        import commit_ab

        import paths
        with mock.patch.object(paths, "CACHE", Path("/elsewhere/cache")):
            self.assertEqual(importlib.reload(commit_ab).WORKTREES,
                             Path("/elsewhere/cache/ab"))
        importlib.reload(commit_ab)

    def test_the_default_qdrant_binary_is_a_sibling_checkout(self):
        import nightrun
        self.assertEqual(nightrun.default_qdrant_binary(Path("/w/strawmann")),
                         Path("/w/qdrant/target/release/qdrant"))


class HarnessCliTests(unittest.TestCase):
    """perfstat and provenance parsed argv by hand: `--events nosuch` was a
    KeyError traceback and neither had `--help`."""

    def test_perfstat_refuses_an_unknown_set_with_usage(self):
        import perfstat
        with contextlib.redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(SystemExit) as cm:
            perfstat.main(["--events", "nosuch"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("invalid choice", err.getvalue())
        with mock.patch.object(perfstat, "resolve", lambda evs: [(e, "x") for e in evs]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(perfstat.main(["--events"]), 0)
        self.assertIn("perf_cycles", out.getvalue())

    def test_provenance_has_a_help(self):
        import provenance
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(SystemExit) as cm:
            provenance.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("dataset", out.getvalue())


class SetupCliTests(unittest.TestCase):
    """`bench/setup.py` as a tool: what it prints into logs and what it exits."""

    def setUp(self):
        self.setup = importlib.import_module("setup")

    def test_apply_exits_1_when_a_setting_could_not_be_written(self):
        st = self.setup
        with mock.patch.object(st.os, "geteuid", lambda: 0), \
                mock.patch.object(st, "delegate_cgroup_io", lambda: 0), \
                mock.patch.object(st.Path, "exists", lambda self: True), \
                mock.patch.object(st.Path, "write_text",
                                  mock.Mock(side_effect=PermissionError(13, "denied"))), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(st.apply(), 1)
        self.assertNotIn("done.", err.getvalue())
        with mock.patch.object(st.os, "geteuid", lambda: 0), \
                mock.patch.object(st, "delegate_cgroup_io", lambda: 1), \
                mock.patch.object(st.Path, "exists", lambda self: True), \
                mock.patch.object(st.Path, "write_text", mock.Mock()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(st.apply(), 1)
        with mock.patch.object(st.os, "geteuid", lambda: 0), \
                mock.patch.object(st, "delegate_cgroup_io", lambda: 0), \
                mock.patch.object(st.Path, "exists", lambda self: True), \
                mock.patch.object(st.Path, "write_text", mock.Mock()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(st.apply(), 0)

    def test_night_risks_are_warned_and_never_fail_or_hash(self):
        st = self.setup
        with tempfile.TemporaryDirectory() as d:
            dropins, linger = Path(d) / "dropins", Path(d) / "linger"
            dropins.mkdir()
            linger.mkdir()
            self.assertFalse(st.permanent_io_delegation(str(dropins)))
            (dropins / "delegate.conf").write_text("[Service]\nDelegate=cpu cpuset io memory pids\n")
            self.assertTrue(st.permanent_io_delegation(str(dropins)))
            self.assertFalse(st.lingering("u", str(linger)))
            (linger / "u").write_text("")
            self.assertTrue(st.lingering("u", str(linger)))
        e = st.Env(lax=False)
        with mock.patch.object(st, "unit_enabled", lambda _u: "enabled"), \
                mock.patch.object(st, "permanent_io_delegation", lambda: False), \
                mock.patch.object(st, "lingering", lambda _u: False), \
                mock.patch.dict(os.environ, {"USER": "u"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            st.check_night_services(e)
        said = err.getvalue()
        self.assertIn("apt-daily-upgrade.timer is enabled", said)
        self.assertIn("loginctl enable-linger u", said)
        self.assertNotIn("FAIL", said)
        self.assertEqual((e.failures, e.lines), (0, []))
        self.assertIn(st.check_night_services, st.CHECKS)

    def test_only_the_pinned_zig_passes(self):
        """Any `0.17.x` passed the gate, while the doctor and §9 ask for one."""
        st = self.setup
        for ver, failures in ((st.pinned_zig(), 0), ("0.17.0", 1), ("0.17.10", 1)):
            env = st.Env(lax=False)
            with mock.patch.object(st.subprocess, "run", return_value=
                                   subprocess.CompletedProcess([], 0, ver + "\n", "")), \
                    contextlib.redirect_stderr(io.StringIO()):
                st.check_toolchain(env)
            self.assertEqual(env.failures, failures, ver)
            self.assertIn(f"zig={ver}", env.lines)

    def test_a_lax_check_does_not_vouch_for_a_host_that_failed(self):
        """It printed the failure as a warning, then "this host is fit to
        produce published numbers"."""
        st = self.setup
        for check, fit in ((lambda e: e.fail("governor=powersave"), False),
                           (lambda e: e.ok("governor=performance"), True)):
            with mock.patch.object(st, "CHECKS", [check]), \
                    mock.patch.object(sys, "argv", ["setup.py", "check", "--lax"]), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(st.main(), 0)
            self.assertEqual("is fit to produce" in err.getvalue(), fit)
            self.assertEqual("MUST NOT produce published" in err.getvalue(), not fit)

    def test_no_escape_codes_off_a_terminal(self):
        self.assertEqual(self.setup.colours(False), ("", "", "", ""))
        self.assertTrue(all(c.startswith("\033[") for c in self.setup.colours(True)))
        r = subprocess.run([sys.executable, str(Path(self.setup.__file__)), "check", "--lax"],
                           capture_output=True, text=True, timeout=120)
        self.assertNotIn("\033[", r.stderr)


class WorkloadsRunHelpTests(unittest.TestCase):
    """Most of `workloads.py run`'s flags had no help text."""

    def test_every_run_option_says_what_it_does(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(workloads.main(["workloads.py", "run", "--help"]), 0)
        text = out.getvalue()
        for flag in ("--storage", "--rps-reference", "--memory-vectors", "--segment-policy",
                     "--session", "--n-factor", "--n-pin", "--min-duration", "--sink",
                     "--report", "--no-warmup", "--data-dir"):
            line = next(ln for ln in text.splitlines() if ln.strip().startswith(flag))
            rest = line.strip()[len(flag):].split()
            following = text[text.index(line) + len(line):].lstrip("\n")
            self.assertTrue(len(rest) > 1 or (following.startswith(" " * 10)), flag)


class PollTests(unittest.TestCase):
    """`host_load.poll`, the settle loop `wait_quiet` and the per-row
    retries each had a copy of."""

    def test_it_asks_until_ready_and_gives_up_at_the_timeout(self):
        import host_load
        answers, slept, said = iter([False, False, True]), [], []
        with mock.patch.object(host_load.time, "sleep", slept.append):
            ok, _ = host_load.poll(lambda: next(answers), 60, 5, lambda: said.append(1))
        self.assertTrue(ok)
        self.assertEqual((slept, len(said)), ([5, 5], 2))
        clock = iter(range(0, 100, 10))
        with mock.patch.object(host_load.time, "monotonic", lambda: next(clock)), \
                mock.patch.object(host_load.time, "sleep", lambda _s: None):
            ok, took = host_load.poll(lambda: False, 25, 1)
        self.assertFalse(ok)
        self.assertGreaterEqual(took, 25)

    def test_workers_are_the_server_set_less_one_io_thread(self):
        import provenance
        self.assertEqual(provenance.workers_for("4-11"), 7)
        self.assertEqual(provenance.workers_for("3"), 1)
        for name in ("fullrun", "commit_ab", "reclaim_ab", "isa_sweep"):
            self.assertNotIn("cpu_count(server_cpus) - 1",
                             Path(__file__).with_name(f"{name}.py").read_text())
            self.assertNotIn("cpu_count(args.server_cpus) - 1",
                             Path(__file__).with_name(f"{name}.py").read_text())


class SharedQdrantContainerTests(unittest.TestCase):
    """`fullrun` and `qdrant_ab` each carried the root-owned wipe and the
    container's `docker run`; both now come from `engines`."""

    def test_both_drivers_start_the_same_shape_of_container(self):
        import engines
        argv = engines.qdrant_container_argv("c", "img:1", Path("/s"), {"K": "V"}, "4-11")
        self.assertEqual(argv[:5], ["docker", "run", "-d", "--name", "c"])
        self.assertEqual(argv[argv.index("--cpuset-cpus") + 1], "4-11")
        self.assertIn("--network", argv)
        self.assertEqual(argv[argv.index("-e") + 1], "K=V")
        self.assertEqual(argv[-1], "img:1")
        self.assertNotIn("--cpuset-cpus", engines.qdrant_container_argv("c", "i", Path("/s"), {}))
        for name in ("phases", "qdrant_ab"):
            src = Path(__file__).with_name(f"{name}.py").read_text()
            self.assertNotIn("alpine:3", src, name)
            self.assertNotIn('"docker", "run"', src, name)
            self.assertIn("engines.QdrantDocker", src, name)

    def test_wipe_requires_exclusive_ownership_and_the_original_inode(self):
        import engines
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            keep = root / "keep"
            keep.touch()
            first = engines.QdrantDocker("img", "c", root)
            other = engines.QdrantDocker("img", "d", root)
            self.assertTrue(first.acquire_storage())
            self.assertFalse(other.acquire_storage())
            with mock.patch.object(engines, "live_owner", return_value=None), \
                    mock.patch.object(engines, "sh") as commands:
                self.assertIsNone(other.start())
                commands.assert_not_called()
            self.assertFalse(other.wipe_storage())
            first.running = True
            self.assertFalse(first.wipe_storage())
            first.running = False
            path = first.data_dir
            path.rename(root / "old")
            path.symlink_to(root)
            self.assertFalse(first.wipe_storage())
            self.assertTrue(other.acquire_storage())
            self.assertTrue(other.wipe_storage())
            self.assertTrue(keep.exists())

    def test_recreated_directory_is_not_the_leased_directory(self):
        import engines
        with tempfile.TemporaryDirectory() as d:
            engine = engines.QdrantDocker("img", "c", Path(d))
            self.assertTrue(engine.acquire_storage())
            path = engine.data_dir
            path.rmdir()
            path.mkdir()
            sentinel = path / "unrelated"
            sentinel.touch()
            self.assertFalse(engine.wipe_storage())
            self.assertTrue(sentinel.exists())

    def test_failed_launch_releases_its_own_directory(self):
        import engines
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(engines, "live_owner", return_value=None), \
                mock.patch.object(engines, "refuse_busy_ports", return_value=False), \
                mock.patch.object(engines, "sh", return_value=(1, "launch failed")):
            root = Path(d)
            engine = engines.QdrantDocker("img", "c", root)
            self.assertIsNone(engine.start())
            self.assertIsNone(engine.lease)
            self.assertEqual(list(root.glob("run-*")), [])
            self.assertTrue(engine.acquire_storage())
            self.assertTrue(engine.wipe_storage())

    def test_a_wipe_that_leaves_files_is_refused(self):
        import engines
        with tempfile.TemporaryDirectory() as d:
            lease = engines.StorageLease.acquire(Path(d))
            with contextlib.closing(lease), mock.patch.object(engines.provenance, "sh", return_value=(0, "")) as sh:
                self.assertIsNone(engines.wipe_as_root(lease))
                (lease.path / "segments").mkdir()
                self.assertIn("segments", engines.wipe_as_root(lease))
                sh.return_value = (1, "denied")
                self.assertIn("denied", engines.wipe_as_root(lease))


class ImportCycleTests(unittest.TestCase):
    """`workloads` -> `recall` -> `regression` -> `workloads` was a cycle
    behind function-local imports; the names all three need are a leaf now."""

    def test_identity_is_a_leaf_and_workloads_no_longer_reaches_recall(self):
        here = Path(__file__).resolve().parent
        ours = {p.stem for p in here.glob("*.py")} | {"setup"}
        r = subprocess.run([sys.executable, "-c",
                            (f"import sys; sys.path.insert(0, {str(here)!r}); import identity; "
                             "print(' '.join(sys.modules))")],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(sorted(set(r.stdout.split()) & ours), ["identity"])
        src = (here / "workloads.py").read_text()
        self.assertNotIn("import recall", src)
        self.assertNotIn("from workloads import", (here / "regression.py").read_text())
        import identity
        import recall
        self.assertIs(workloads.stamp_hash, identity.stamp_hash)
        self.assertIs(recall.COLLECTIONS, identity.COLLECTIONS)


class PinArgsHomeTests(unittest.TestCase):
    """`isa_sweep` imported the 3k-line `fullrun` driver for its pin flags."""

    def test_the_pin_flags_live_outside_the_driver(self):
        import engines
        isa_src = Path(__file__).with_name("isa_sweep.py").read_text()
        self.assertNotIn("import fullrun", isa_src)
        argv = engines.strawmann_pin_args("4-11", 7)
        self.assertEqual(argv[argv.index("--default-placement") + 1], "cached")
        self.assertNotIn("--data-dir",
                         engines.strawmann_pin_args("4-11", 7, workloads.Placement.pinned))
