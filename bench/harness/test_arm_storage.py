#!/usr/bin/env python3
"""Tests for arm storage."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    fullrun_patch,
)

import workloads


class RunContextTests(unittest.TestCase):
    """A render binds the run's own dataset and policies."""

    def setUp(self):
        self.w = importlib.reload(workloads)
        self.addCleanup(os.environ.pop, "OVERSAMPLING_POLICY", None)

    def test_a_matched_run_renders_as_matched_whatever_the_shell_says(self):
        os.environ["OVERSAMPLING_POLICY"] = "defaults"
        self.w.use_oversampling_policy("defaults")
        self.w.use_run_context({"dataset": "dbpedia-openai-1m",
                                "oversampling_policy": "matched",
                                "collection": {"segment_policy": "equal-work"}})
        self.assertIs(self.w.OVERSAMPLING_POLICY, self.w.OversamplingPolicy.matched)
        self.assertEqual(self.w.DATASET, "dbpedia-openai-1m")
        w6 = {x.id: x for x in self.w.table()}["W6"]
        self.assertEqual(self.w.quant_of(w6)["quantization_oversampling"], 2.0)

    def test_a_run_before_the_policy_key_measured_the_defaults(self):
        self.w.use_oversampling_policy("pool")
        self.w.use_run_context({"dataset": "sift1m"})
        self.assertIs(self.w.OVERSAMPLING_POLICY, self.w.OversamplingPolicy.defaults)


class DriverRobustnessTests(unittest.TestCase):
    def test_a_perf_that_will_not_stop_is_killed(self):
        ab = importlib.import_module("ab_common")
        rec = subprocess.Popen(["sh", "-c", "trap '' INT; sleep 30"])
        time.sleep(0.2)
        t0 = time.monotonic()
        ab.stop_perf(rec, 1)
        self.assertIsNotNone(rec.returncode)
        self.assertLess(time.monotonic() - t0, 10)

    def test_the_summary_is_written_when_a_session_fails(self):
        ab = importlib.import_module("w9_ab")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [{"arm": "stream7", "qps": 9.8, "n_queries": 1000, "duration_s": 102.0}]
            ab.write_summary(out, rows, "65 GB/s", 990_000 * 1536 * 4, 1000)
            self.assertIn("stream7", (out / "summary.txt").read_text())

    def test_a_second_engine_process_is_named(self):
        ab = importlib.import_module("ab_common")
        out = io.StringIO()
        with mock.patch.object(ab.procstat, "engine_processes",
                               lambda: [(10, "qdrant-3c4f"), (42, "strawmann")]), \
                contextlib.redirect_stdout(out):
            ab.warn_other_engines()
        self.assertIn("2 engine processes alive", out.getvalue())


class PhaseSummaryTests(unittest.TestCase):
    """dbpedia 0930: the rows covered 5.4 of 8.2 hours and nothing said where
    the rest went."""

    def test_each_phase_lasts_until_the_next_one_starts(self):
        import fullrun
        phases = [("pass 1 of 3", 0.0), ("strawmann: §4's rows -> x", 2.0),
                  ("x: recall sweeps", 3600.0), ("§8 conformance", 5400.0)]
        self.assertEqual(fullrun.phase_summary(phases, 6000.0), [
            "=== where the 1:40:00 went ===",
            "   0:59:58  strawmann: §4's rows -> x",
            "   0:30:00  x: recall sweeps",
            "   0:10:00  §8 conformance",
            "   0:00:02  1 phases under 30 s each",
        ])
        self.assertEqual(fullrun.phase_summary([], 1.0), [])

    def test_the_conformance_tool_is_built_before_any_arm(self):
        """laion 1003 built it on first use, inside strawmANN's first pass."""
        import fullrun
        calls = []

        def sh(argv, timeout=600, **kw):
            calls.append((argv[0], kw.get("cwd")))
            return (1 if argv[0] == "cargo" and fail else 0), "boom"

        for fail in (False, True):
            calls.clear()
            with fullrun_patch(sh=sh), fullrun_patch(PHASES=[]), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(fullrun.build_strawmann(), not fail)
            self.assertEqual(calls, [("zig", fullrun.ROOT), ("cargo", fullrun.CONF)])

    def test_every_run_of_rows_has_a_header_of_its_own(self):
        """laion 1003 charged W2 to W13 to `dropping collections ... bench1`."""
        import fullrun
        seen = []

        def run_workloads(cfg, uri, label, storage, only):
            seen.append((fullrun.PHASES[-1][0], list(only)))
            return 0

        quiet = lambda *a, **k: 0
        with fullrun_patch(PHASES=[]), \
                fullrun_patch(run_workloads=run_workloads), \
                fullrun_patch(run_recall=quiet), \
                fullrun_patch(capture_collections=quiet), \
                fullrun_patch(drop_collections=quiet), \
                contextlib.redirect_stdout(io.StringIO()):
            fullrun.measure(fullrun.RunConfig(client_cpus="0-3"), "http://x", "lbl", None)
        _, rest, _ = fullrun.split_after_dead_writers(
            [w.id for w in fullrun.workloads.table()])
        self.assertTrue(rest, "the table no longer splits; this test checks nothing")
        header, rows = next((h, r) for h, r in seen if r[0] == rest[0])
        self.assertIn(rest[0], header)
        # Every header that runs rows names a row it runs, or says it is the
        # whole table.
        for header, rows in seen:
            self.assertTrue(any(r in header for r in rows) or "§4's rows, except" in header,
                            header)

    def test_say_records_the_phase_and_stamps_the_header(self):
        import fullrun
        out = io.StringIO()
        with fullrun_patch(PHASES=[]), contextlib.redirect_stdout(out):
            fullrun.say("W0")
            self.assertEqual([m for m, _ in fullrun.PHASES], ["W0"])
        self.assertRegex(out.getvalue(), r"^\n=== W0 === \[\d\d:\d\d:\d\d\]\n$")


class _Recorder:
    """An engine that records its stop and wipe into `calls`."""

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def stop(self):
        self.calls.append(f"stop {self.name}")

    def wipe_storage(self):
        self.calls.append(f"wipe {self.name}")
        return True


class ArmStorageTests(unittest.TestCase):
    """An arm frees its engine's storage when it ends."""

    def test_ab_sessions_release_storage_on_upload_failure_only_after_start(self):
        import ab_common
        for version in (None, "1.0"):
            calls = []
            engine = _Recorder("qd", calls)
            engine.start = lambda version=version: version
            with mock.patch.object(ab_common, "upload_ok", return_value=False) as upload:
                self.assertEqual(ab_common.session(engine, None, "uri", Path("."), self.fail), 1)
            self.assertEqual(upload.called, bool(version))
            self.assertEqual(calls, ["stop qd", "wipe qd"] if version else [])

    def test_each_arm_frees_its_storage_after_its_engine_stops(self):
        import fullrun
        calls = []
        with fullrun_patch(record_graph_quality=lambda _label, _dataset: calls.append("graphs")):
            fullrun.finish_strawmann_arm(_Recorder("sm", calls), "sm-x", "sift1m")
            fullrun.finish_qdrant_arm(_Recorder("qd", calls))
        self.assertEqual(calls, ["stop sm", "graphs", "wipe sm", "stop qd", "wipe qd"])

    def test_the_rows_after_a_paging_sweep_say_whether_they_were_resident(self):
        """dbpedia 1110 warned three times; every later search row took under
        1,000 major faults, and nothing said so."""
        import fullrun
        rows = [{"id": "W0", "major_faults": 0.0}, {"id": "W3", "major_faults": 12.0},
                {"id": "W4", "major_faults": 900.0}, {"id": "W1", "major_faults": 50_000.0}]
        note = fullrun.paging_followup(rows, ["W0", "W3", "W4"])
        self.assertTrue(note.startswith("  note:"), note)
        self.assertIn("at most 900 major faults: they were resident", note)
        warn = fullrun.paging_followup(
            [{"id": "W0", "major_faults": 0}, {"id": "W11", "major_faults": 40_000}],
            ["W0", "W11"])
        self.assertEqual(warn, "  !! W11 took 40,000 major faults after the paging sweep")
        self.assertEqual(fullrun.paging_followup(rows, ["W9"]), "")
        # A count nobody could read is not zero faults.
        unread = fullrun.paging_followup([{"id": "W3", "major_faults": None}], ["W3"])
        self.assertIn("resident is unknown", unread)
        # Only after a sweep that paged, and only once.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "lbl").mkdir()
            (Path(tmp) / "lbl/rows.json").write_text(json.dumps(rows))
            out = io.StringIO()
            with fullrun_patch(RESULTS=Path(tmp)), \
                    contextlib.redirect_stdout(out):
                fullrun.follow_paging("lbl", ["W3"], [])
                paged = ["--filtered-base-n 200000"]
                fullrun.follow_paging("lbl", ["W3"], paged)
                fullrun.follow_paging("lbl", ["W3"], paged)
            self.assertEqual(out.getvalue().count("they were resident"), 1)
            self.assertEqual(paged, [])

    def test_a_recall_sweep_that_paged_says_so(self):
        """dbpedia 0929's k=100 sweep ran at 33.7 q/s with 182,555 major faults."""
        import fullrun
        self.assertEqual(fullrun.paging_warning("x", 10, 10, 5.0), "")
        # A count nobody could read is said, so silence still means zero.
        self.assertIn("major faults unreadable", fullrun.paging_warning("x", None, 10, 5.0))
        self.assertIn("major faults unreadable", fullrun.paging_warning("x", 10, None, 5.0))
        warn = fullrun.paging_warning("--collections bench2 --limit 100", 100, 182_655, 297.4)
        self.assertIn("took 297 s with 182,555 major faults", warn)
        self.assertTrue(warn.startswith("  !! recall sweep (--collections bench2 --limit 100)"))
        # A few thousand faults move no row: a note, not a warning.
        small = fullrun.paging_warning("x", 0, 2_500, 75.0)
        self.assertTrue(small.startswith("  note: recall sweep (x)"), small)
        self.assertNotIn("!!", small)
        # And `run_recall` asks around each sweep.
        faults = iter([0, 0, 5, 90_005])
        out = io.StringIO()
        with fullrun_patch(engine_major_faults=lambda: next(faults)), \
                mock.patch.object(fullrun.subprocess, "run",
                                  lambda *a, **k: mock.Mock(returncode=0)), \
                contextlib.redirect_stdout(out):
            self.assertEqual(fullrun.run_recall("http://x", "lbl", "0-3"), 0)
        self.assertEqual(out.getvalue().count("!! recall sweep"), 1)
        self.assertIn("90,000 major faults", out.getvalue())

    def test_differ_refusal_only_cleans_up_the_engine_that_started(self):
        import fullrun
        sm, qd = mock.Mock(), mock.Mock()
        sm.start.return_value = "pid 12"
        qd.start.return_value = None
        with fullrun_patch(strawmann_engine=lambda *_: sm, qdrant_engine=lambda *_: qd), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fullrun.check_conformance(["a", "b"], fullrun.RunConfig(), 2, 1000), 1)
        sm.stop.assert_called_once()
        sm.wipe_storage.assert_called_once()
        qd.stop.assert_not_called()
        qd.wipe_storage.assert_not_called()

    def test_the_differ_frees_both_engines_storage_too(self):
        """sift1m 0929 left its conformance arenas on disk after the differ."""
        import fullrun
        calls = []
        fullrun.finish_conformance(_Recorder("sm", calls), _Recorder("qd", calls))
        self.assertEqual(calls, ["stop sm", "wipe sm", "stop qd", "wipe qd"])

    def test_a_pinned_engine_has_no_arenas_to_free(self):
        import engines
        wiped = []
        with mock.patch.object(engines, "wipe_strawmann_storage", lambda: wiped.append(1)):
            for placement, want in ((engines.workloads.Placement.pinned, []),
                                    (engines.workloads.Placement.cached, [1])):
                wiped.clear()
                engines.StrawmannNative.published("4-11", 1, Path("/x/log"), 7, 10,
                                                  placement).wipe_storage()
                self.assertEqual(wiped, want, placement)


class NativeQdrantLaunchTests(unittest.TestCase):
    """What a native Qdrant was launched as, read from the serving process.

    0927 ran a binary copied outside any checkout: night.log read `commit=?`,
    run.json had no commit, and nothing recorded `RUN_MODE`, the variable whose
    absence cost every native pair to 2026-09-25 Qdrant's production profile.
    """

    def test_the_banner_names_the_build(self):
        import provenance
        log = "2026-09-26T22:02:27Z INFO qdrant: Version: 1.19.2-dev, build: 878843e6\n"
        self.assertEqual(provenance.server_banner_build(log), "878843e6")
        self.assertIsNone(provenance.server_banner_build("no banner here"))
        self.assertIsNone(provenance.server_banner_build(""))

    def test_the_config_files_qdrant_merged_are_named(self):
        """0930 merged a checkout's config/ and 1003 did not, unrecorded."""
        import provenance
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertEqual(provenance.qdrant_config_files(d, "production"),
                             "compiled-in only")
            (d / "config").mkdir()
            for n in ("config.yaml", "production.yaml", "development.yaml"):
                (d / "config" / n).write_text("")
            self.assertEqual(provenance.qdrant_config_files(d, "production"),
                             "config/config.yaml + config/production.yaml")
            self.assertEqual(provenance.qdrant_config_files(
                d, "development (RUN_MODE unset)"),
                "config/config.yaml + config/development.yaml")

    def test_qdrant_starts_in_an_empty_directory_unless_told(self):
        import engines
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(engines.paths, "CACHE", Path(tmp)), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QDRANT_CWD", None)
            d = engines.qdrant_cwd()
            self.assertEqual(d, Path(tmp) / "qdrant-cwd")
            self.assertEqual(list(d.iterdir()), [])
            os.environ["QDRANT_CWD"] = "/somewhere/qdrant"
            self.assertEqual(engines.qdrant_cwd(), Path("/somewhere/qdrant"))

    def test_run_mode_cwd_and_stdout_are_read_from_the_process(self):
        import subprocess
        import tempfile

        import provenance
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            with log.open("wb") as fh:
                fh.write(b"Version: 1.19.2-dev, build: 878843e6\n")
                fh.flush()
                env = {k: v for k, v in os.environ.items() if k != "RUN_MODE"}
                procs = [subprocess.Popen(["sleep", "30"], cwd=tmp, stdout=fh,
                                          env={**env, **extra})
                         for extra in ({"RUN_MODE": "production"}, {})]
            try:
                prod, unset = (provenance._native_launch(p.pid) for p in procs)
                self.assertEqual(prod["run_mode"], "production")
                self.assertEqual(prod["cwd"], str(Path(tmp).resolve()))
                # Qdrant's own default for an unset variable, said as such.
                self.assertEqual(unset["run_mode"], "development (RUN_MODE unset)")
                self.assertEqual(provenance.server_banner_build(
                    provenance._proc_stdout_head(procs[0].pid)), "878843e6")
            finally:
                for p in procs:
                    p.kill()
                    p.wait()
