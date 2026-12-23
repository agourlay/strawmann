#!/usr/bin/env python3
"""Tests for sessions."""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    FullrunCase,
    fullrun_patch,
    workloads_patch,
)


class FullrunSessionPublishTests(FullrunCase):
    """`render` may publish only a pair this invocation measured, both arms.

    `--skip qdrant` still spliced README.md, pairing today's strawmANN arm with
    whatever an earlier run left under the Qdrant label on the same stamp;
    `compare.stale_reasons` does not compare `session`, so nothing noticed.
    """

    def setUp(self):
        super().setUp()
        self.labels = ["sm-x-1112", "qd-x-1112"]

    def _run_json(self, label, session):
        d = self.f.RESULTS / label
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({"session": session, "env_hash": "same-host"}))

    def _published(self, refusals):
        calls = []

        def fake_sh(argv, *_a, **_k):
            calls.append(argv)
            return 0, ""

        with fullrun_patch(sh=fake_sh), \
                fullrun_patch(publish_refusals=lambda *_: []), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.f.render(self.labels, "sift1m", refusals=refusals)
        return any("--write-readme" in a for a in calls)

    def test_render_failure_blocks_publication(self):
        self._run_json(self.labels[0], "s1")
        (self.f.RESULTS / self.labels[0] / "conformance.json").write_text(
            json.dumps({"licenses_comparative": True}))
        calls = []

        def run(argv, *_a, **_kw):
            calls.append(argv)
            return int(any(str(a).endswith("/report.py") for a in argv)), ""

        with fullrun_patch(sh=run), fullrun_patch(publish_refusals=lambda *_: []), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.f.render(self.labels, "sift1m"), 1)
        self.assertFalse(any("--write-readme" in a for a in calls))

    def test_a_skipped_engine_refuses_publication_by_design(self):
        self._run_json(self.labels[0], "s1")
        self._run_json(self.labels[1], "old")
        why = self.f.session_refusals(self.labels, ["qdrant"], session="s1")
        self.assertTrue(why and not any(self.f.is_defect(r) for r in why), why)
        self.assertFalse(self._published(why))

    def test_a_label_from_another_session_is_a_defect(self):
        self._run_json(self.labels[0], "s1")
        self._run_json(self.labels[1], "old")
        why = self.f.session_refusals(self.labels, [], session="s1")
        self.assertEqual(len(why), 1)
        self.assertIn(self.labels[1], why[0])
        self.assertTrue(self.f.is_defect(why[0]))
        self.assertFalse(self._published(why))

    def test_one_session_for_both_arms_still_publishes(self):
        self._run_json(self.labels[0], "s1")
        self._run_json(self.labels[1], "s1")
        why = self.f.session_refusals(self.labels, ["build"], session="s1")
        self.assertEqual(why, [])
        # A conformance.json that licenses, so only the session decides.
        (self.f.RESULTS / self.labels[0] / "conformance.json").write_text(
            json.dumps({"licenses_comparative": True}))
        self.assertTrue(self._published(why))

    def test_the_differ_alone_on_one_earlier_pair_may_still_publish(self):
        """`compare.conformance_recovery` skips both engines to license rows on
        disk: one earlier session is a pair, two are not."""
        both = ["build", "strawmann", "qdrant"]
        self._run_json(self.labels[0], "old")
        self._run_json(self.labels[1], "old")
        self.assertEqual(self.f.session_refusals(self.labels, both, session="s1"), [])
        self._run_json(self.labels[1], "older")
        why = self.f.session_refusals(self.labels, both, session="s1")
        self.assertEqual(len(why), 1)
        self.assertTrue(self.f.is_defect(why[0]))


def _drive_fullrun_to_first_arm(f, *extra, at_arm=None, events=None):
    """`fullrun.main` with everything before the first arm stubbed, stopping
    there: the engine's `start` calls `at_arm` and returns None, so `main` exits 1
    without touching an engine, a corpus or the gate."""
    def first_arm(*_a, **_k):
        if at_arm:
            at_arm()
        return

    events = [] if events is None else events

    def admitted(*_a):
        events.append("gate")
        return f.Gate(proceed=True, failed=False)

    err = io.StringIO()
    with workloads_patch(check_bfb_pin=mock.Mock(return_value=None)), \
            mock.patch.object(f.engines, "stop_scope", events.append), \
            workloads_patch(use_dataset=lambda name: name), \
            workloads_patch(required_capacity=lambda: 1000), \
            workloads_patch(foreign_dataset=lambda *_a: None), \
            mock.patch.object(f.paths, "dataset", lambda _n: []), \
            mock.patch.object(f.paths, "tests_files", lambda _n: []), \
            mock.patch.object(f.paths, "dim", lambda _n: 128), \
            mock.patch.object(f.paths, "metric", lambda _n: "l2"), \
            fullrun_patch(preflight_placement=lambda *_a: None), \
            fullrun_patch(estimated_minutes=lambda *_a: None), \
            fullrun_patch(wait_until_admitted=admitted), \
            mock.patch.object(f.engines.StrawmannNative, "start", first_arm), \
            contextlib.redirect_stderr(err), \
            contextlib.redirect_stdout(io.StringIO()):
        rc = f.main(["fullrun.py", "--server-cpus", "4-11", "--client-cpus", "0-3",
                     "--rps-reference", "none", "--skip", "build", *extra])
    return rc, err.getvalue()


class FullrunNPinResetTests(FullrunCase):
    """`n_factors.json` outlived the run that wrote it, so a relaunch on a
    reused label read a previous run's pins in pass 1 and skipped the
    `--min-duration` escalation that would have set its own."""

    def test_pass_one_starts_without_an_earlier_run_s_pins(self):
        pins = []
        for label in ("sm-x-1112", "qd-x-1112"):
            p = self.f.RESULTS / label / "n_factors.json"
            p.parent.mkdir(parents=True)
            p.write_text('{"W3": 4}')
            pins.append(p)
        seen = {}
        _drive_fullrun_to_first_arm(
            self.f, "--strawmann-label", "sm-x-1112", "--qdrant-label", "qd-x-1112",
            "--reps", "3",
            at_arm=lambda: seen.update({p: p.exists() for p in pins}))
        self.assertEqual(seen, dict.fromkeys(pins, False))


class FullrunStaleBinaryTests(FullrunCase):
    def test_a_run_that_skips_the_build_says_when_the_binary_is_older(self):
        for stale in (True, False):
            with mock.patch.object(self.f.provenance, "strawmann_predates_sources",
                                   lambda _b, stale=stale: stale):
                armed = []
                _rc, err = _drive_fullrun_to_first_arm(self.f, at_arm=lambda a=armed: a.append(1))
            self.assertEqual("built before the sources" in err, stale)
            self.assertEqual(armed, [1])        # warned about, not refused


class FullrunSkippedArmTests(FullrunCase):
    def test_the_estimate_is_for_the_arms_that_run(self):
        said = []
        with fullrun_patch(announce_estimate=lambda *a: said.append(a[-1])), \
                fullrun_patch(measure_passes=lambda *_a: None):
            for skip, arms in (([], [["strawmann", "qdrant"]]),
                               (["--skip", "qdrant"], [["strawmann"]]),
                               (["--skip", "qdrant", "--skip", "strawmann"], [])):
                said.clear()
                _drive_fullrun_to_first_arm(self.f, *skip)
                self.assertEqual(said, arms)


class FullrunSigtermTests(FullrunCase):
    """`systemctl --user stop` of a night unit sent SIGTERM, Python died where
    it stood, the `finally` blocks that stop the engines never ran, and both
    engines outlived the run in their own scopes. The next night's port check
    then waited out `--wait-for-gate` on them."""

    def test_sigterm_is_an_exit_that_runs_finally_blocks(self):
        installed = {}
        engines = self.f.engines
        with mock.patch.object(engines.signal, "signal",
                               installed.__setitem__):
            engines.install_sigterm_handler()
            handler = installed[signal.SIGTERM]
            cleaned = []
            with self.assertRaises(SystemExit) as cm:
                try:
                    handler(signal.SIGTERM, None)
                finally:
                    cleaned.append("engines stopped")
        self.assertEqual(cm.exception.code, 143)
        self.assertEqual(cleaned, ["engines stopped"])
        # A second SIGTERM must not cut that cleanup short.
        self.assertIs(installed[signal.SIGTERM], signal.SIG_IGN)

    def test_a_driver_sent_sigterm_stops_its_engine(self):
        prog = ("import sys, time, types\n"
                "import engines\n"
                "engines.install_sigterm_handler()\n"
                "e = types.SimpleNamespace(name='fake', start=lambda: 'v1',\n"
                "                          stop=lambda: print('stopped', flush=True),\n"
                "                          wipe_storage=lambda: True)\n"
                "with engines.running_engine(e):\n"
                "    print('up', flush=True)\n"
                "    time.sleep(60)\n")
        p = subprocess.Popen([sys.executable, "-c", prog], stdout=subprocess.PIPE, text=True,
                             cwd=Path(__file__).parent)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline(), "up\n")
        p.terminate()
        out, _ = p.communicate(timeout=30)
        self.assertEqual((p.returncode, out), (143, "stopped\n"))

    #: Drivers that reach `engines` and start none in their own process.
    #: `nightrun` runs `fullrun.py`, which installs its own handler.
    START_NO_ENGINE = frozenset({"compare", "results", "nightrun"})

    def test_every_driver_that_can_start_an_engine_installs_the_handler(self):
        """Found by import, so a new driver is on the list by existing."""
        here = Path(__file__).parent
        trees = {p.stem: ast.parse(p.read_text()) for p in here.glob("*.py")
                 if not p.stem.startswith("test_")}

        def imports(name):
            nodes = list(ast.walk(trees[name]))
            return trees.keys() & (
                {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names}
                | {n.module for n in nodes if isinstance(n, ast.ImportFrom)})

        def reaches_engines(name):
            seen, todo = set(), [name]
            while todo:
                if (m := todo.pop()) not in seen:
                    seen.add(m)
                    todo += imports(m)
            return "engines" in seen

        mains = {name: node for name, tree in trees.items() for node in tree.body
                 if isinstance(node, ast.If) and "'__main__'" in ast.unparse(node.test)}
        drivers = {n for n in mains if reaches_engines(n)} - self.START_NO_ENGINE
        self.assertLessEqual({"fullrun", "commit_ab", "w9_ab", "planner_ab", "reclaim_ab",
                              "qdrant_build_ab", "qdrant_ab", "isa_sweep"}, drivers)
        self.assertEqual([n for n in sorted(drivers) if ast.unparse(mains[n].body[0])
                          != "engines.install_sigterm_handler()"], [])

    def test_leftover_scopes_are_stopped_by_name_before_the_ports_are_asked(self):
        events = []
        _drive_fullrun_to_first_arm(self.f, events=events)
        self.assertIn("gate", events)
        before = events[:events.index("gate")]
        self.assertIn(self.f.QDRANT_SCOPE, before)
        self.assertIn(self.f.STRAWMANN_SCOPE, before)


class CommitAbRefResolutionTests(unittest.TestCase):
    """`build` reused a worktree keyed by the ref string, so `scan=HEAD` (the
    docstring's own example) or a branch built whatever the ref named the
    first time it was used."""

    def setUp(self):
        self.ab = importlib.import_module("commit_ab")

    def test_a_moved_ref_builds_the_commit_it_names_now(self):
        calls = []

        def fake_sh(argv, *_a, **_k):
            calls.append(argv)
            if argv[:2] == ["git", "rev-parse"]:
                return 0, "abc1234\n"
            return 0, ""

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(self.ab, "WORKTREES", Path(tmp)), \
                fullrun_patch(sh=fake_sh), \
                contextlib.redirect_stdout(io.StringIO()):
            # The worktree an earlier session made for HEAD, at an older commit.
            (Path(tmp) / "HEAD").mkdir()
            got = self.ab.build("HEAD")
            self.assertEqual(got, Path(tmp) / "abc1234/zig-out/bin/strawmann")
        self.assertIn(["git", "worktree", "add", "--detach",
                       str(Path(tmp) / "abc1234"), "abc1234"], calls)

    def test_an_unknown_ref_builds_nothing(self):
        with fullrun_patch(sh=lambda *_a, **_k: (128, "bad ref")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(self.ab.build("no-such-ref"))

    def test_the_summary_records_each_arm_s_build(self):
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stdout(io.StringIO()):
            self.ab.write_summary(Path(tmp), [], ["scan"],
                                  {"scan": "/ab/abc1234/zig-out/bin/strawmann"})
            doc = json.loads((Path(tmp) / "summary.json").read_text())
        self.assertEqual(doc["builds"], {"scan": "/ab/abc1234/zig-out/bin/strawmann"})


class LabelYearTests(FullrunCase):
    """Labels carry MMDD and no year. `previous_pair` compared MMDD, so a
    January night found no December pair, and a run a year later on the same
    date wrote into the label last year's documents cite."""

    def _label(self, name, started=None):
        d = self.f.RESULTS / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "rows.json").write_text("[]")  # a pair without rows is not a reference
        if started:
            (d / "run.json").write_text(json.dumps({"started": started}))

    def test_a_january_night_finds_december_s_pair(self):
        import datetime as dt
        now = dt.datetime(2027, 1, 5, 18, tzinfo=dt.UTC)
        self._label("sm-sift-perf-1220")
        self._label("qd-sift-perf-1220")
        self.assertEqual(self.f.previous_pair(["sm-sift-perf-0105", "qd-sift-perf-0105"],
                                              now=now),
                         ["sm-sift-perf-1220", "qd-sift-perf-1220"])

    def test_pairs_are_ordered_by_when_they_started(self):
        import datetime as dt
        now = dt.datetime(2027, 1, 5, 18, tzinfo=dt.UTC)
        self._label("sm-sift-perf-1220", "2026-12-20T17:30:00Z")
        # Same MMDD as tonight's would be later, but it ran a year ago.
        self._label("sm-sift-perf-rel-0104", "2026-01-04T17:30:00Z")
        for pair in ("1220", "rel-0104"):
            self._label(f"qd-sift-perf-{pair}")
        self.assertEqual(self.f.previous_pair(["sm-sift-perf-0105", "qd-sift-perf-0105"],
                                              now=now)[0], "sm-sift-perf-1220")

    def test_a_pair_measured_after_midnight_utc_of_tonight_s_date_is_found(self):
        """laion 1112's night started at 21:00Z with no `run.json` yet, read
        as midnight UTC of 11-12, and passed over 1111, measured at 02:48Z
        that day, for 1109."""
        import datetime as dt
        now = dt.datetime(2026, 11, 12, 21, 0, tzinfo=dt.UTC)
        self._label("sm-laion-perf-1109", "2026-11-09T21:00:00Z")
        self._label("sm-laion-perf-1111", "2026-11-12T02:48:49Z")
        for pair in ("1109", "1111"):
            self._label(f"qd-laion-perf-{pair}")
        self.assertEqual(self.f.previous_pair(["sm-laion-perf-1112", "qd-laion-perf-1112"],
                                              now=now),
                         ["sm-laion-perf-1111", "qd-laion-perf-1111"])

    def test_a_label_from_another_day_is_refused_and_a_relaunch_is_not(self):
        import datetime as dt
        now = dt.datetime(2027, 9, 24, 20, tzinfo=dt.UTC)
        self._label("sm-sift-perf-0924", "2026-09-24T17:30:00Z")
        self.assertIn("more than a day ago", self.f.reused_label("sm-sift-perf-0924", now))
        self._label("qd-sift-perf-0924", "2027-09-24T17:30:00Z")
        self.assertIsNone(self.f.reused_label("qd-sift-perf-0924", now))
        # A pass directory left by last year's run counts as the label.
        self._label("qd-sift-perf-0924-rep1", "2026-09-24T17:30:00Z")
        self.assertIsNotNone(self.f.reused_label("qd-sift-perf-0924", now))
        self.assertIsNone(self.f.reused_label("sm-never-run-0924", now))

    def test_main_refuses_before_any_arm(self):
        self._label("sm-sift-perf-0924", "2020-09-24T17:30:00Z")
        armed = []
        rc, err = _drive_fullrun_to_first_arm(
            self.f, "--strawmann-label", "sm-sift-perf-0924",
            "--qdrant-label", "qd-sift-perf-0924", at_arm=lambda: armed.append(1))
        self.assertEqual((rc, armed), (1, []))
        self.assertIn("refusing to write into", err)


class IsaSweepOwnServersTests(unittest.TestCase):
    """`kill_stale_servers` SIGTERMed every process named `strawmann*`,
    another driver's engine too; and the `--data-dir` it passed was never
    made, so a fresh cache root failed the arm."""

    def setUp(self):
        self.isa = importlib.reload(importlib.import_module("isa_sweep"))
        self.tmp = tempfile.TemporaryDirectory()
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.tmp.cleanup()

    def _named(self, name):
        """A live process whose comm starts with `name`."""
        import shutil
        exe = Path(self.tmp.name) / name
        shutil.copy(shutil.which("sleep"), exe)
        p = subprocess.Popen([str(exe), "30"])
        self.procs.append(p)
        for _ in range(100):
            if Path(f"/proc/{p.pid}/comm").read_text().strip().startswith("strawmann"):
                break
            time.sleep(0.01)
        return p.pid

    def test_only_the_sweep_s_own_servers_are_killed(self):
        foreign = self._named("strawmann-other")
        ours = self._named("strawmann-ours")
        self.isa.STARTED.add(ours)
        sent = []
        with mock.patch.object(self.isa.os, "kill", lambda pid, sig: sent.append(pid)), \
                mock.patch.object(self.isa.time, "sleep", lambda _s: None):
            self.isa.kill_stale_servers()
        self.assertEqual(sent, [ours])
        self.assertNotIn(foreign, sent)
        self.assertEqual(self.isa.STARTED, set())

    def test_the_data_dir_exists_before_the_server_starts(self):
        data = Path(self.tmp.name) / "fresh/cache/storage"
        arm = self.isa.arms(["avx2"])[0]
        seen = {}

        class Exited:
            pid = 999_999_999
            returncode = 1
            def poll(self):
                return 1
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 1

        def popen(argv, **_k):
            seen["data_dir"] = Path(argv[argv.index("--data-dir") + 1]).is_dir()
            return Exited()

        with mock.patch.object(self.isa, "RESULTS", Path(self.tmp.name) / "isa"), \
                mock.patch.object(self.isa, "server_argv",
                                  lambda *_a: ["strawmann", "--data-dir", str(data)]), \
                mock.patch.object(self.isa, "kill_stale_servers", list), \
                mock.patch.object(self.isa, "port_is_free", lambda _p: True), \
                mock.patch.object(self.isa.engines.subprocess, "Popen", popen), \
                mock.patch.object(self.isa.time, "sleep", lambda _s: None), \
                self.assertRaises(SystemExit):
            self.isa.run_arm(arm, ["W3"], 1, 6334, "4-11")
        self.assertEqual(seen, {"data_dir": True})


    def test_a_hung_server_is_killed_and_reaped_and_its_log_closed(self):
        arm = self.isa.arms(["avx2"])[0]
        seen = {}

        class Hung:
            pid = 999_999_999
            returncode = 1

            def __init__(self, argv, stdout=None, **_k):
                seen["log"] = stdout
                self.waits = 0

            def poll(self):
                return 1

            def terminate(self):
                pass

            def kill(self):
                seen["killed"] = True

            def wait(self, timeout=None):
                self.waits += 1
                seen["waits"] = self.waits
                if self.waits == 1:
                    raise subprocess.TimeoutExpired("srv", timeout)
                return 1

        with mock.patch.object(self.isa, "RESULTS", Path(self.tmp.name) / "isa"), \
                mock.patch.object(self.isa, "server_argv", lambda *_a: ["strawmann"]), \
                mock.patch.object(self.isa, "kill_stale_servers", list), \
                mock.patch.object(self.isa, "port_is_free", lambda _p: True), \
                mock.patch.object(self.isa.engines.subprocess, "Popen", Hung), \
                mock.patch.object(self.isa.time, "sleep", lambda _s: None), \
                self.assertRaises(SystemExit):
            self.isa.run_arm(arm, ["W3"], 1, 6334, "4-11")
        self.assertTrue(seen["log"].closed)
        self.assertTrue(seen["killed"])
        self.assertEqual(seen["waits"], 2)


class DumpAsmEncodingTests(unittest.TestCase):
    """`bench/isa/dump_asm.py` refuses an EVEX `vpdpbusd` on the avx2-vnni arm."""

    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "isa" / "dump_asm.py"
        spec = importlib.util.spec_from_file_location("dump_asm", path)
        self.mod = importlib.util.module_from_spec(spec)
        # `@dataclass` looks its module up in `sys.modules`.
        with mock.patch.dict(sys.modules, {"dump_asm": self.mod}):
            spec.loader.exec_module(self.mod)

    def test_a_bare_vpdpbusd_on_the_vex_arm_is_refused(self):
        k = self.mod.Kernel("avx2-vnni", "sm_dot_u8i8", ["vpdpbusd ymm2,ymm4,ymm8"])
        self.assertEqual(len(self.mod.encoding_violations([k])), 1)

    def test_a_tail_called_kernel_is_counted_with_its_wrapper(self):
        """`sm_dot_f32` is a bare `jmp` to the `noinline` `Dot.call`; the
        counts must see the kernel's zmm and fma, not the wrapper's none."""
        text = "\n".join([
            "0000000000001000 <sm_dot_f32>:",
            "    1000:\tpush   rbp",
            "    1001:\tjmp    2000 <dist.dot_f32.Dot(16,8).call>",
            "0000000000002000 <dist.dot_f32.Dot(16,8).call>:",
            "    2000:\tvfmadd231ps zmm0,zmm1,zmm2",
            "    2006:\tjne    2000 <dist.dot_f32.Dot(16,8).call>",
            "    2008:\tret",
        ])
        (k,) = self.mod.split_symbols(text, "avx512")
        self.assertEqual(k.name, "sm_dot_f32")
        self.assertEqual(k.count("zmm"), 1)
        self.assertEqual(k.count("vfmadd"), 1)
        self.assertEqual(k.insns(), 5)

    def test_check_skips_against_a_different_objdump(self):
        """binutils changes its listing format between releases: a byte diff
        against another objdump reports formatting, not vectorisation."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertIsNone(self.mod.version_mismatch(out, "objdump 2.42"))
            (out / self.mod.VERSION_FILE).write_text("objdump 2.47\n")
            self.assertIsNone(self.mod.version_mismatch(out, "objdump 2.47"))
            why = self.mod.version_mismatch(out, "objdump 2.42")
            self.assertIn("2.47", why)
            self.assertIn("2.42", why)

    def test_the_vex_form_and_other_arms_pass(self):
        ok = self.mod.Kernel("avx2-vnni", "sm_dot_u8i8", ["{vex} vpdpbusd ymm2,ymm4,ymm8"])
        evex = self.mod.Kernel("avx512-vnni", "sm_dot_u8i8", ["vpdpbusd zmm2,zmm4,zmm8"])
        self.assertEqual(self.mod.encoding_violations([ok, evex]), [])


class RunIntoTimeoutTests(unittest.TestCase):
    """`results_io.run_into` kills the whole process group on a timeout, so a
    bfb grandchild cannot keep loading the next arm's engine."""

    def test_a_timeout_kills_the_grandchild_too(self):
        import results_io
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pidfile = out / "grandchild.pid"
            # The child starts a sleeping grandchild, records its pid, waits.
            prog = ("import subprocess, sys, time\n"
                    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                    f"open({str(pidfile)!r}, 'w').write(str(g.pid))\n"
                    "time.sleep(60)\n")
            with self.assertRaises(subprocess.TimeoutExpired):
                results_io.run_into([sys.executable, "-c", prog], out, out, "t", 2, "no rows")
            pid = int(pidfile.read_text())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                # A killed grandchild is reparented and reaped by init; until
                # then it is a zombie, which counts as gone.
                # Read once: init can reap it between an `exists` and the
                # read, which failed CI on 177e176 with FileNotFoundError, or
                # mid-read, which raises ProcessLookupError.
                try:
                    state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
                except (FileNotFoundError, ProcessLookupError):
                    break
                if state == "Z":
                    break
                time.sleep(0.05)
            else:
                self.fail(f"grandchild {pid} outlived the timeout")
