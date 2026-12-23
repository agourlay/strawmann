#!/usr/bin/env python3
"""Tests for fullrun."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import itertools
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    FullrunCase,
    Started,
    engine_start_stubbed,
    fullrun_patch,
    repoint_fullrun,
    workloads_patch,
)

import workloads


class RunPlanTests(FullrunCase):
    def test_invalid_destinations_and_counts_fail_before_preflight(self):
        base = ["fullrun.py", "--server-cpus", "1-3", "--client-cpus", "0"]
        with fullrun_patch(build_strawmann=mock.Mock(side_effect=AssertionError)), \
                contextlib.redirect_stderr(io.StringIO()):
            for args in (["--reps", "0"], ["--reps", "-1"], ["--qdrant-label", "strawmann"],
                         ["--reps", "2", "--qdrant-label", "strawmann-rep1"],
                         ["--qdrant-label", "../escape"], ["--strawmann-label", "."]):
                with self.subTest(args=args):
                    self.assertEqual(self.f.main(base + args), 2)


def init_test_repo(repo):
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True)


class BfbPinTests(unittest.TestCase):
    def test_the_documents_name_the_pinned_bfb(self):
        """docs/workloads.md and docs/spec.md named 1498125 for ten days after
        the pin had moved to 4a5ae54."""
        for doc, says in (("docs/workloads.md", r"^qdrant/bfb\S* @ (\w+)"),
                          ("docs/spec.md", r"refuses a run whose checkout is not on it: currently `(\w+)`"),
                          ("README.md", r"bfb - pinned @ (\w+)")):
            with self.subTest(doc=doc):
                named = re.findall(says, (Path(__file__).resolve().parents[2] / doc).read_text(), re.MULTILINE)
                self.assertEqual(named, [workloads.BFB_COMMIT])

    """§9 pins the toolchain because "a benchmark that silently changes its load
    generator is not a benchmark", and nothing enforced it for the one tool that
    generates every number."""

    def _repo(self, td, head):
        repo = Path(td) / "bfb"
        (repo / "target/release").mkdir(parents=True)
        (repo / "target/release/bfb").write_text("")
        init_test_repo(repo)
        (repo / "x").write_text(head)
        subprocess.run(["git", "-C", str(repo), "add", "x"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-qm", head], check=True)
        # Touched *after* the commit, because that is what "built from this
        # checkout" means and `stale_bfb_binary` now says so. Created before
        # it, these fixtures would have been stale or not depending on which
        # side of a second boundary the two landed.
        os.utime(repo / "target/release/bfb", None)
        return repo

    def test_a_checkout_that_is_not_the_pin_refuses_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._repo(td, "whatever")
            head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
            with workloads_patch(BFB=repo / "target/release/bfb"):
                with workloads_patch(BFB_COMMIT="deadbeef"):
                    why = workloads.check_bfb_pin()
                    self.assertIsNotNone(why)
                    self.assertIn(head[:8], why)
                    # The pin is a draft's head: fetching `dev` does not bring it.
                    self.assertIn(f"fetch origin {workloads.BFB_REF}", why)
                    # A mismatch is a refusal, not a caveat -- unless asked.
                    with mock.patch.dict(os.environ, {"BFB_PIN_LAX": "1"}):
                        self.assertIsNone(workloads.check_bfb_pin())
                # The pinned commit passes.
                with workloads_patch(BFB_COMMIT=head[:8]):
                    self.assertIsNone(workloads.check_bfb_pin())

    def test_a_checkout_that_is_not_a_git_tree_is_not_a_mismatch(self):
        """A released tarball or a CI cache has no HEAD to compare. That is the
        absence of a check, not a failed one."""
        with tempfile.TemporaryDirectory() as td:
            b = Path(td) / "target/release/bfb"
            b.parent.mkdir(parents=True)
            b.write_text("")
            with workloads_patch(BFB=b):
                self.assertIsNone(workloads.check_bfb_pin())



    def test_a_binary_older_than_the_pinned_commit_is_refused(self):
        """The checkout being right is not the binary being right.

        Moving the pin is when the two come apart: it moved from
        the fork `6f216634` to upstream `0c1aafee`, `git checkout` was instant
        and `cargo build` was not, and in between `check_bfb_pin` passed
        against a binary five days older than the commit it vouched for. Every
        row measured then would have been stamped with code that did not
        produce it -- §9's exact failure, through the front door.

        One-way on purpose: older than the commit means definitely not built
        from it, newer only means possibly.
        """
        with tempfile.TemporaryDirectory() as td:
            repo = self._repo(td, "whatever")
            binary = repo / "target/release/bfb"
            head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
            at = int(subprocess.run(
                ["git", "-C", str(repo), "show", "-s", "--format=%ct", "HEAD"],
                capture_output=True, text=True).stdout.strip())
            with workloads_patch(BFB=binary), \
                    workloads_patch(BFB_COMMIT=head[:8]):
                # Built an hour before the commit: impossible, and refused by
                # `check_bfb_pin` even though the checkout is the pin.
                os.utime(binary, (at - 3600, at - 3600))
                why = workloads.check_bfb_pin()
                self.assertIsNotNone(why)
                self.assertIn("cargo build", why)
                # Built after it: nothing to say.
                os.utime(binary, (at + 1, at + 1))
                self.assertIsNone(workloads.check_bfb_pin())
                # The same escape hatch as the commit mismatch.
                os.utime(binary, (at - 3600, at - 3600))
                with mock.patch.dict(os.environ, {"BFB_PIN_LAX": "1"}):
                    self.assertIsNone(workloads.check_bfb_pin())
                # No binary is the absence of a check, not a verdict.
                binary.unlink()
                self.assertIsNone(workloads.stale_bfb_binary(repo))

class PlacementInvariantTests(FullrunCase):
    """§7.4 compares at one residency or not at all.

    The run used to leave each engine at its own default (strawmANN holding
    anonymous RAM, Qdrant mapping a file), refuse the storage rows, note that
    "residency can move throughput too", and print the throughput ratios
    anyway. The confound was named on the page and bounded nowhere.
    """

    def test_qdrant_segments_are_read_one_by_one_from_telemetry(self):
        """gRPC gives `segments_count` only, so "2 segments" could not say
        whether the second was a graph. The shape is Qdrant 1.19's
        `/telemetry?details_level=10`, trimmed to the fields read."""
        f = self.f
        seg = lambda n, kind, app: {"info": {"num_points": n, "num_indexed_vectors": n,
                                             "segment_type": kind, "is_appendable": app}}
        doc = {"result": {"collections": {"collections": [
            {"id": "bench2", "shards": [{"local": {"segments": [
                seg(1_000_000, "indexed", False), seg(0, "plain", True)]}}]},
            {"id": "bench6", "shards": [{"local": None}]}]}}}
        got = f.parse_segment_telemetry(doc)
        self.assertEqual([s["points"] for s in got["bench2"]], [1_000_000, 0])
        self.assertEqual(got["bench2"][1]["appendable"], True)
        self.assertEqual(got["bench6"], [])    # a remote shard lists nothing here
        self.assertEqual(f.parse_segment_telemetry({}), {})
        # By engine, not by port: strawmANN's arm serves on Qdrant's 6334 too,
        # so the port asked telemetry of whatever answered on 6333.
        self.assertEqual(f.STRAWMANN_PORT, f.QDRANT_GRPC)
        def info(argv, *a, **k):
            out = Path(argv[argv.index("--json") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"collections": [{"collection": "bench2"}]}))
            return 0, ""

        for qdrant in (False, True):
            asked = []
            with fullrun_patch(sh=info), \
                    fullrun_patch(qdrant_segments=lambda uri, asked=asked: asked.append(uri) or {}), \
                    fullrun_patch(say=lambda *a: None), \
                    contextlib.redirect_stdout(io.StringIO()):
                f.capture_collections(f"http://localhost:{f.QDRANT_GRPC}", "lbl", "0-3",
                                      names=["bench2"], qdrant=qdrant)
            self.assertEqual(bool(asked), qdrant)
        seen = []
        with fullrun_patch(run_workloads=lambda *a, **k: 0), \
                fullrun_patch(run_recall=lambda *a, **k: 0), \
                fullrun_patch(drop_collections=lambda *a: None), \
                fullrun_patch(capture_collections=lambda *a, qdrant=False, **k: seen.append(qdrant)), \
                fullrun_patch(say=lambda *a: None):
            f.measure(f.RunConfig(client_cpus="0-3"), "http://x", "lbl", None, qdrant=True)
        self.assertTrue(seen)
        self.assertTrue(all(seen))

    def test_a_failed_read_back_does_not_leave_an_earlier_launch_s(self):
        """A relaunched label whose read-back failed passed the publication
        check on the collections the earlier launch had read back."""
        f, publish = self.f, importlib.import_module("publish")
        for name in ("lbl-rep1", "lbl"):
            (f.RESULTS / name).mkdir(parents=True)
            (f.RESULTS / name / "collections.json").write_text(
                json.dumps({"collections": [{"collection": "bench2"}]}))
        rows = [{"id": "W3", "collection": "bench2", "n_queries": 10, "status": "ok", "qps": 1.0}]
        self.assertEqual(publish.missing_readback("lbl-rep1", rows), [])
        with fullrun_patch(run_workloads=lambda *a, **k: 0), \
                fullrun_patch(run_recall=lambda *a, **k: 0), \
                fullrun_patch(drop_collections=lambda *a: None), \
                fullrun_patch(sh=lambda *a, **k: (1, "refused")), \
                contextlib.redirect_stdout(io.StringIO()):
            f.measure(f.RunConfig(client_cpus="0-3"), "http://x", "lbl-rep1", None)
        self.assertEqual(len(publish.missing_readback("lbl-rep1", rows)), 1)
        self.assertFalse((f.RESULTS / "lbl/collections.json").exists())

    def test_a_residency_one_engine_cannot_serve_is_refused_before_the_run(self):
        f, P = self.f, self.w.Placement
        # Qdrant v1.19.0: "`pinned` memory placement is not supported for dense
        # vector storage" -- measured, not assumed.
        why = f.preflight_placement(P.pinned, ["strawmann", "qdrant"])
        self.assertIsNotNone(why)
        self.assertIn("qdrant cannot serve", why)
        self.assertIn("cached", why)          # names what *is* servable
        # The only residencies both can serve.
        self.assertIsNone(f.preflight_placement(P.cached, ["strawmann", "qdrant"]))
        self.assertIsNone(f.preflight_placement(P.cold, ["strawmann", "qdrant"]))
        # A single-engine run may use the engine's own default.
        self.assertIsNone(f.preflight_placement(P.pinned, ["strawmann"]))

    def _label(self, name, placements):
        d = Path(self.tmp.name) / "bench/results" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": f"bench{i}", "placement": p}
            for i, p in enumerate(placements)]}))

    def test_the_arms_must_have_served_from_one_residency(self):
        f = self.f
        repoint_fullrun(self, RESULTS=Path(self.tmp.name) / "bench/results")
        # Agreeing: no complaint.
        self._label("a", ["cached", "cached"])
        self._label("b", ["cached", "cached"])
        self.assertIsNone(f.placement_mismatch(["a", "b"]))
        # Differing: refused, and both sides named.
        self._label("b", ["pinned", "pinned"])
        why = f.placement_mismatch(["a", "b"])
        self.assertIsNotNone(why)
        self.assertIn("cached", why)
        self.assertIn("pinned", why)
        self.assertIn("measures the residency", why)
        # Read back, not requested: an engine that reported nothing has not
        # shown it served from the shared residency, which is the `--segments 1`
        # lesson -- a request is a target an optimizer may miss.
        self._label("b", [None, None])
        self.assertIsNotNone(f.placement_mismatch(["a", "b"]))
        # One arm drifting mid-run is a mismatch even against itself.
        self._label("b", ["cached", "pinned"])
        self.assertIsNotNone(f.placement_mismatch(["a", "b"]))
        # A row that asks for its own residency on both engines is no
        # mismatch: the 1211 night refused "cached, cold" against "cached, cold".
        self._label("a", ["cached", "cold"])
        self._label("b", ["cached", "cold"])
        self.assertIsNone(f.placement_mismatch(["a", "b"]))
        # The same collection at two residencies is, and it is named.
        self._label("b", ["cached", "cached"])
        why = f.placement_mismatch(["a", "b"])
        self.assertIn("bench1: a cold, b cached", why)
        # A collection only one arm built (an n/a upload) has no ratio.
        self._label("a", ["cached", "cold", "cached"])
        self._label("b", ["cached", "cold"])
        self.assertIsNone(f.placement_mismatch(["a", "b"]))


class FullrunRowInvocationTests(FullrunCase):
    """What `fullrun.py` actually asks `workloads.py` for.

    `workloads.py` has had `--min-duration` (re-run a row that came in under
    `MIN_ROW_S` with more queries) for as long as it has had `MIN_ROW_S`. The
    sequence that produces every published table never passed it, so the flag
    protected only a hand invocation, and the run published W10-ef32
    (1.23 s), W10-ef64 (1.59 s) and W13 (0.97 s) with `short (<2 s): the ramp is
    a visible share of the row` in the notes column instead of measuring them
    again. This asserts the argv, because "the whole benchmark is one command"
    is only true of the flags that command passes.
    """

    def _argv(self, **kw):
        seen = []

        def fake_run(argv, **_):
            seen.append(argv)
            return subprocess.CompletedProcess(argv, 0)

        with fullrun_patch(settle=lambda *_a, **_k: None), \
                mock.patch.object(self.f.subprocess, "run", fake_run), \
                contextlib.redirect_stdout(io.StringIO()):
            self.f.run_workloads(self.f.RunConfig(client_cpus="0-3"), "http://l", "lbl", None,
                                 **kw)
        return seen[0]

    def test_the_rows_are_asked_to_re_run_when_they_come_in_short(self):
        self.assertIn("--min-duration", self._argv())

    def test_the_session_is_the_run_configs(self):
        """It was `phases.SESSION`, fixed when the module was imported."""
        seen = []
        with fullrun_patch(settle=lambda *_a, **_k: None), \
                mock.patch.object(self.f.subprocess, "run",
                                  lambda argv, **_: seen.append(argv) or mock.Mock(returncode=0)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.f.run_workloads(self.f.RunConfig(client_cpus="0-3", session="s1"),
                                 "http://l", "lbl", None)
        self.assertEqual(seen[0][seen[0].index("--session") + 1], "s1")
        self.assertNotEqual(self.f.RunConfig().session, "")

    def _prev_pair(self, perf_set, sm_qps=9000.0, qd_qps=3484.0, **meta):
        """A previous run of two labels on this machine, with a perf setting."""
        for lbl, qps in (("prev-sm", sm_qps), ("prev-qd", qd_qps)):
            d = self.f.ROOT / "bench/results" / lbl
            d.mkdir(parents=True, exist_ok=True)
            (d / "rows.json").write_text(json.dumps(
                [{"id": self.f.workloads.SATURATION_ROW, "qps": qps}]))
            (d / "run.json").write_text(json.dumps(
                {"perf_set": perf_set, "harness": {"collection": {
                    "segment_policy": str(self.f.RunConfig().segment_policy)}},
                 "memory_vectors_requested": str(self.f.RunConfig().placement), **meta}))

    def test_auto_refuses_a_reference_under_other_segments_or_placement(self):
        """W4's saturation moves with the segment policy and the residency as
        it does with perf, and `auto` compared perf alone."""
        prev = ["prev-sm", "prev-qd"]
        for meta in ({"harness": {"collection": {"segment_policy": "other"}}},
                     {"memory_vectors_requested": "other"}):
            self._prev_pair(perf_set="default", **meta)
            with contextlib.redirect_stdout(io.StringIO()) as out, \
                    self.assertRaises(ValueError):
                self.f.resolve_rps_reference("auto", prev, self.f.RunConfig(perf_set="default"))
            self.assertIn("ignoring", out.getvalue())

    def test_a_run_json_as_cli_writes_it_reads_back_as_this_runs_setting(self):
        """`auto` read the segment policy from `profile`, the host measurement
        profile (`as-deployed`, `isolated`), and refused every previous pair.
        The run.json fields here are the ones `cli` writes: `profile`,
        `perf_set`, `memory_vectors_requested` and the `harness_stamp()`."""
        f, w, ref = self.f, self.w, importlib.import_module("reference")
        for policy in w.SegmentPolicy:
            with workloads_patch(SEGMENT_POLICY=policy):
                cfg = f.RunConfig(perf_set="default", segment_policy=str(policy))
                meta = self.f.ROOT / "run.json"
                meta.write_text(json.dumps({
                    "profile": "as-deployed", "perf_set": "default",
                    "memory_vectors_requested": str(cfg.placement),
                    "harness": w.harness_stamp()}))
                self.assertEqual(ref.setting_of(meta), (True, ref.run_setting(cfg)), policy)

    def test_auto_refuses_a_reference_measured_under_a_different_instrument(self):
        """`--perf` costs throughput, so a perf-less run's saturation is high
        for a run that attaches perf.

        The dbpedia-openai-1m reference of 3,484 came from a
        perf-less containerised run; Qdrant's real saturation under perf was
        2,564, and W4-sat90 offered 3,136 to an engine that served 2,542,
        seven and a half seconds of queue where a p50 should have been.
        """
        self._prev_pair(perf_set="")          # measured with no perf
        prev = ["prev-sm", "prev-qd"]
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(ValueError) as e:
            self.f.resolve_rps_reference("auto", prev, self.f.RunConfig(perf_set="default"))
        self.assertIn("not measured under this run's perf, segment and placement settings",
                      str(e.exception))
        self.assertIn("ignoring", out.getvalue())

        # The same pair, read by a run that attaches nothing: comparable again.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.f.resolve_rps_reference("auto", prev, self.f.RunConfig()),
                             3484.0)

    def test_auto_says_unknown_rather_than_off_when_no_run_json_says(self):
        # This guard exists to be honest about provenance; a missing run.json
        # is no evidence, not evidence of perf being off. Both disqualify the
        # reference, but only one of them may be stated as a measurement fact.
        self._prev_pair(perf_set="")
        for lbl in ("prev-sm", "prev-qd"):
            (self.f.ROOT / "bench/results" / lbl / "run.json").unlink()
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(ValueError):
            self.f.resolve_rps_reference("auto", ["prev-sm", "prev-qd"],
                                         self.f.RunConfig(perf_set="default"))
        said = out.getvalue()
        self.assertIn("no run.json saying which instrument measured it", said)
        self.assertNotIn("measured with perf off", said)

    def test_auto_still_takes_the_slower_engine_when_the_instrument_matches(self):
        # The guard must not change what `auto` means when it does apply.
        self._prev_pair(perf_set="default")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                self.f.resolve_rps_reference("auto", ["prev-sm", "prev-qd"],
                                             self.f.RunConfig(perf_set="default")), 3484.0)

    def test_the_binary_encodings_run_one_collection_at_a_time_after_the_sweeps(self):
        """Two more quantized collections beside the table's would take
        Qdrant's dbpedia-openai-1m arm past the host's 54 GiB: each variant
        is uploaded, searched, swept, read back and dropped in turn, once the
        table's own quantized collections are gone."""
        f, w = self.f, self.f.workloads
        calls = []
        with fullrun_patch(run_workloads=lambda *a, only=None, **k: calls.append(("rows", tuple(only or ()))) or 0), \
                fullrun_patch(run_recall=lambda *a, collections=None, **k: calls.append(("sweep", tuple(collections or ("*",)))) or 0), \
                fullrun_patch(capture_collections=lambda *a, names=None, **k: calls.append(("capture", tuple(names or ())))), \
                fullrun_patch(drop_collections=lambda uri, cpus, names: calls.append(("drop", tuple(names)))), \
                fullrun_patch(say=lambda *a: None):
            f.measure(f.RunConfig(client_cpus="0-3"), "http://x", "lbl", None)
        groups = w.isolated_groups()
        self.assertEqual(len(groups), len(w.ISOLATED_ENCODINGS))
        # The main sweep is the only whole-table one, and the variants' rows are
        # not in the stable invocations.
        main_sweep = calls.index(("sweep", ("*",)))
        for kind, arg in calls[:main_sweep]:
            if kind == "rows":
                self.assertFalse(set(arg) & {r for g, _ in groups for r in g})
        swept_drop = next(i for i, c in enumerate(calls) if i > main_sweep and c[0] == "drop")
        self.assertTrue(set(calls[swept_drop][1]) >= {"bench6", "bench7", "bench8"})
        self.assertFalse(set(calls[swept_drop][1]) & w.isolated_collections())
        # Then each group in turn: rows, its own sweep, read-back, drop.
        at = swept_drop + 1
        for rows, coll in groups:
            while calls[at][0] == "capture" and calls[at][1] != (coll,):
                at += 1
            self.assertEqual(calls[at:at + 4], [("rows", tuple(rows)), ("sweep", (coll,)),
                                                 ("capture", (coll,)), ("drop", (coll,))])
            at += 4
        # And the mutating rows after, with no read-back naming a variant.
        mutating = [i for i, c in enumerate(calls) if c[0] == "rows" and "W11" in c[1]]
        self.assertTrue(mutating and mutating[0] > at - 1)
        for kind, arg in calls[at:]:
            if kind == "capture":
                self.assertFalse(set(arg) & w.isolated_collections())
        self.assertEqual(f.invocations_per_arm(),
                         sum(1 for c in calls if c[0] == "rows"))

    def test_w5_has_w4s_client_and_the_client_is_in_the_hash(self):
        """W5 ran at bfb's 2 requests in flight: 1.96 busy cores on Qdrant
        against W4's 7.61, 3.6x of the published W5 ratio."""
        w = self.f.workloads
        t = {x.id: x for x in w.table()}
        c4, c5 = w.client_concurrency(t["W4"]), w.client_concurrency(t["W5"])
        self.assertEqual(c5, c4)
        self.assertEqual(c5["client_defaults"], "")
        stamp = w.harness_stamp()
        self.assertIn("client", w.STAMP_KEYS)
        self.assertEqual(stamp["client"]["W5"], [64, 16, w.W4_CONNS])
        self.assertNotIn("W0-upload", stamp["client"])
        moved = {**stamp, "client": {**stamp["client"], "W5": [2, 2, 1]}}
        self.assertNotEqual(w.stamp_hash(stamp), w.stamp_hash(moved))
        # A stamp from before the key hashes as its rows were hashed.
        old = {k: v for k, v in stamp.items() if k != "client"}
        key = {k: old.get(k) for k in w.STAMP_KEYS if k != "client"
               and (k in old or k not in w.STAMP_KEYS_SINCE)}
        import hashlib
        self.assertEqual(w.stamp_hash(old), hashlib.sha256(
            json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12])

    def test_the_write_rate_is_in_the_hash_and_old_stamps_keep_theirs(self):
        w = self.f.workloads
        stamp = w.harness_stamp()
        self.assertIn("w11_append_rate", w.STAMP_KEYS)
        moved = {**stamp, "w11_append_rate": {"W11-steady": 100, "W11": 400}}
        self.assertNotEqual(w.stamp_hash(stamp), w.stamp_hash(moved))
        # A stamp from before the key hashes as its rows were hashed.
        old = {k: v for k, v in stamp.items() if k != "w11_append_rate"}
        key = {k: old.get(k) for k in w.STAMP_KEYS if k != "w11_append_rate"
               and (k in old or k not in w.STAMP_KEYS_SINCE)}
        import hashlib
        self.assertEqual(w.stamp_hash(old), hashlib.sha256(
            json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12])

    def test_w12s_grades_are_in_the_hash_and_old_stamps_keep_theirs(self):
        """W12-sel1 at 1% (100 keywords) and at 0.1% (1000) hashed alike."""
        w = self.f.workloads
        stamp = w.harness_stamp()
        self.assertEqual(stamp["w12"], {"n": w.w12_n(), "keywords": w.W12_KEYWORDS,
                                        "match_any": w.W12_MATCH_ANY})
        for name, v in (("W12_KEYWORDS", 1000), ("W12_MATCH_ANY", 5), ("W12_N", 70_000)):
            with workloads_patch(**{name: v}):
                self.assertNotEqual(w.stamp_hash(w.harness_stamp()), w.stamp_hash(stamp), name)
        # A stamp from before the key hashes as its rows were hashed.
        old = {k: v for k, v in stamp.items() if k != "w12"}
        key = {k: old.get(k) for k in w.STAMP_KEYS if k != "w12"
               and (k in old or k not in w.STAMP_KEYS_SINCE)}
        import hashlib
        self.assertEqual(w.stamp_hash(old), hashlib.sha256(
            json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12])

    def _dirs(self, *names):
        for n in names:
            d = self.f.ROOT / "bench/results" / n
            d.mkdir(parents=True, exist_ok=True)
            (d / "rows.json").write_text("[]")

    def test_the_previous_pair_is_found_across_both_spellings(self):
        """Every published label carries `rel-` before the date, and `sort` was
        lexicographic, so `rel-0903` beat `0910` on `r` > `0`."""
        f = self.f
        self._dirs("sm-dbp1m-perf-rel-0903", "qd-dbp1m-perf-rel-0903")
        self.assertEqual(f.previous_pair(["sm-dbp1m-perf-0924", "qd-dbp1m-perf-0924"]),
                         ["sm-dbp1m-perf-rel-0903", "qd-dbp1m-perf-rel-0903"])
        self._dirs("sm-dbp1m-perf-0910", "qd-dbp1m-perf-0910")
        self.assertEqual(f.previous_pair(["sm-dbp1m-perf-0924", "qd-dbp1m-perf-0924"])[0],
                         "sm-dbp1m-perf-0910")

    def test_a_pair_is_not_its_own_previous_and_a_rep_is_not_a_pair(self):
        f = self.f
        self._dirs("sm-sift-perf-0923", "sm-sift-perf-rel-0921", "qd-sift-perf-rel-0921",
                   "sm-sift-perf-rel-0921-rep1")
        self.assertEqual(f.previous_pair(["sm-sift-perf-0923", "qd-sift-perf-0923"])[0],
                         "sm-sift-perf-rel-0921")

    def test_a_half_pair_is_not_a_previous_pair(self):
        """The refused dbpedia 1118 night left `sm-dbp1m-perf-1118` alone, and
        it hid 1110, the last pair with rows, from the next night."""
        f = self.f
        self._dirs("sm-dbp1m-perf-1110", "qd-dbp1m-perf-1110", "sm-dbp1m-perf-1118")
        self.assertEqual(f.previous_pair(["sm-dbp1m-perf-1130", "qd-dbp1m-perf-1130"]),
                         ["sm-dbp1m-perf-1110", "qd-dbp1m-perf-1110"])
        # Nor is one whose Qdrant arm died before its first row.
        (f.ROOT / "bench/results/qd-dbp1m-perf-1118").mkdir()
        self.assertEqual(f.previous_pair(["sm-dbp1m-perf-1130", "qd-dbp1m-perf-1130"])[0],
                         "sm-dbp1m-perf-1110")

    def test_a_reference_that_is_no_rate_is_refused(self):
        for bad in ("0", "-5", "nan", "inf"):
            with self.assertRaisesRegex(ValueError, "not a rate", msg=bad):
                self.f.resolve_rps_reference(bad, ["a", "b"], self.f.RunConfig())

    def test_labels_off_the_convention_have_no_previous_pair(self):
        f = self.f
        self._dirs("sm-sift-perf-rel-0921")
        for pair in (["strawmann", "qdrant"], ["sm-sift-perf-0924", "qd-dbp1m-perf-0924"],
                     ["sm-sift-perf-0924"], ["sm-dbp100k-perf-0924", "qd-dbp100k-perf-0924"]):
            self.assertIsNone(f.previous_pair(pair), pair)

    def test_a_text_corpus_needs_no_reference(self):
        """Every BM25 night printed `--rps-reference auto ... has nothing to
        read` and a refusal its report never made: W15 has no open-loop arm."""
        f = self.f
        labels = ["sm-scifact-perf-0924", "qd-scifact-perf-0924"]
        with fullrun_patch(previous_pair=lambda labels: None), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            text = f.RunConfig(dataset="scifact")
            self.assertIsNone(f.startup_rps_reference(None, labels, text))
            self.assertEqual(err.getvalue(), "")
            # A vector corpus with nothing to read still says what it costs.
            self.assertIsNone(f.startup_rps_reference(
                None, ["sm-sift-perf-0924", "qd-sift-perf-0924"], f.RunConfig()))
            self.assertIn("!! --rps-reference auto (the default) has nothing to read",
                          err.getvalue())
            # Asked for by name and unsatisfiable is an error, text or not.
            with self.assertRaises(ValueError):
                f.startup_rps_reference("auto", labels, text)
        self.assertEqual(f.startup_rps_reference("3230", labels, text), 3230.0)

    def test_a_features_only_run_needs_no_reference(self):
        """1214: both features nights warned that `auto` had nothing to read,
        though no feature table has an open-loop row to pin."""
        f = self.f
        with fullrun_patch(previous_pair=lambda labels: None), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            cfg = f.RunConfig(features_only=True)
            self.assertIsNone(f.startup_rps_reference(
                None, ["sm-sift-feat-1214", "qd-sift-feat-1214"], cfg))
        self.assertEqual(err.getvalue(), "")
        import nightrun
        line = nightrun.rps_reference_line("sift1m", True, None, None)
        self.assertIn("none needed", line)
        self.assertNotIn("sift-perf", line)
        self.assertIn("no previous sift-perf pair",
                      nightrun.rps_reference_line("sift1m", False, None, None))

    def test_auto_on_a_fresh_pair_reads_the_previous_one(self):
        """A night's labels are new, so `auto` had nothing to read and the
        open-loop arms each used their own engine's saturation."""
        f = self.f
        for lbl, qps in (("sm-sift-perf-rel-0921", 22_000), ("qd-sift-perf-rel-0921", 10_351)):
            d = f.ROOT / "bench/results" / lbl
            d.mkdir(parents=True)
            (d / "rows.json").write_text(json.dumps(
                [{"id": f.workloads.SATURATION_ROW, "qps": qps}]))
            (d / "run.json").write_text(json.dumps(
                {"perf_set": "default", "harness": {"collection": {
                    "segment_policy": str(f.RunConfig().segment_policy)}},
                 "memory_vectors_requested": str(f.RunConfig().placement)}))
        cfg = f.RunConfig(perf_set="default")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = f.resolve_rps_reference("auto", ["sm-sift-perf-0924", "qd-sift-perf-0924"], cfg)
        self.assertEqual(got, 10_351.0)
        self.assertIn("reading the previous pair", out.getvalue())
        # A pair with rows of its own reads them, as before.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(f.resolve_rps_reference(
                "auto", ["sm-sift-perf-rel-0921", "qd-sift-perf-rel-0921"], cfg), 10_351.0)
        # Half a pair, from a run that died before the other engine's rows, is
        # no reference either: it hid the previous pair and `auto` raised.
        half = f.ROOT / "bench/results/sm-sift-perf-0924"
        half.mkdir()
        (half / "rows.json").write_text(json.dumps([{"id": f.workloads.SATURATION_ROW, "qps": 9.0}]))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(f.resolve_rps_reference(
                "auto", ["sm-sift-perf-0924", "qd-sift-perf-0924"], cfg), 10_351.0)

    def _admit(self, asks, wait_min=30, lax=False):
        """`wait_until_admitted` over canned answers, on a fake clock.

        Each ask is "ports" (a port is held), False (the gate refuses on
        foreign load), "config" (it refuses on something else) or True.
        """
        f, asks, slept, now = self.f, list(asks), [], [0.0]
        state = {}

        def ports():
            state["ask"] = asks.pop(0)
            return ["6334 qdrant"] if state["ask"] == "ports" else []

        def gate(_lax):
            return f.Gate(proceed=state["ask"] is True, failed=state["ask"] is not True,
                          transient=state["ask"] is False)

        def sleep(s):
            slept.append(s)
            now[0] += s

        with fullrun_patch(ports_in_use=ports), \
                fullrun_patch(gate=gate), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            ok = f.wait_until_admitted(lax, wait_min, sleep=sleep, clock=lambda: now[0])
        return bool(ok), len(slept), err.getvalue()

    def test_without_waiting_a_refusal_is_final(self):
        self.assertEqual(self._admit([False], wait_min=0)[:2], (False, 0))
        ok, sleeps, err = self._admit(["ports"], wait_min=0)
        self.assertEqual((ok, sleeps), (False, 0))
        self.assertIn("port(s) already in use", err)
        self.assertNotIn("gave up", err)

    def test_a_busy_host_is_asked_again_until_admitted(self):
        """`nightrun` did this by relaunching the process and grepping its
        output for "refusing to run"; asked before anything is built there is
        nothing to tell apart."""
        self.assertEqual(self._admit([False, "ports", True])[:2], (True, 2))

    def test_a_lax_admission_keeps_the_failed_gate(self):
        """`--lax` proceeds on a failed gate, and the render is told so from
        this verdict: a bare True lost it."""
        f = self.f
        with fullrun_patch(ports_in_use=list), \
                fullrun_patch(gate=lambda lax: f.Gate(proceed=True, failed=True)):
            v = f.wait_until_admitted(True, 0)
        self.assertTrue(v)
        self.assertTrue(v.failed)

    def test_ports_in_use_survives_a_host_without_docker(self):
        """`docker ps` ran bare: no Docker crashed every run with
        FileNotFoundError, and a hung daemon hung it. It goes through `sh`."""
        f = self.f
        seen = []

        def missing(argv, timeout=600, **kw):
            seen.append((argv[0], timeout))
            return 127, f"[Errno 2] No such file or directory: '{argv[0]}'"

        with mock.patch.object(f.engines, "sh", missing), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertIsInstance(f.ports_in_use(), list)
        self.assertEqual(seen[0], ("docker", 30))
        self.assertTrue(all(t is not None and t <= 120 for _, t in seen))

    def test_a_silent_strawmann_is_named_and_its_log_closed(self):
        """Alive but never "listening" in 30 s returned as started with no word;
        the parent also kept the log open for the whole run."""
        f = self.f
        handles = []

        class Silent:
            pid = 4242

            def __init__(self, argv, stdout=None, **kw):
                handles.append(stdout)

            def poll(self):
                return None

        log = Path(self.tmp.name) / "srv" / "server.log"
        with mock.patch.object(f.subprocess, "Popen", Silent), \
                mock.patch.object(f.time, "sleep", lambda s: None), \
                mock.patch.object(f.engines, "maybe_scope", lambda argv, scope: argv), \
                mock.patch.object(f.engines, "stop_scope", lambda scope: True), \
                mock.patch.object(f.engines, "ports_in_use", lambda ports: []), \
                mock.patch.object(f.engines, "wipe_strawmann_storage", lambda: True), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            p = f.strawmann_engine(f.RunConfig(server_cpus="0-3"), 6334, log, 2,
                                   1000).start()
        self.assertIsNotNone(p)
        self.assertIn("has not said it is listening", err.getvalue())
        self.assertTrue(handles[0].closed)

    def test_a_killed_strawmann_is_reaped(self):
        f = self.f
        p = mock.Mock()
        p.wait.side_effect = [f.subprocess.TimeoutExpired("x", 30), 0]
        engine = f.strawmann_engine(f.RunConfig(server_cpus="0-3"), 6334,
                                    Path(self.tmp.name) / "log", 2, 1000)
        engine.proc = p
        with mock.patch.object(f.engines, "stop_scope", return_value=True):
            engine.stop()
        p.kill.assert_called_once()
        self.assertEqual(p.wait.call_count, 2)

    def test_failed_scope_shutdown_preserves_the_arenas(self):
        f = self.f
        engine = f.strawmann_engine(f.RunConfig(server_cpus="0-3"), 6334,
                                    Path(self.tmp.name) / "log", 2, 1000)
        engine.proc = mock.Mock()
        with mock.patch.object(f.engines, "stop_scope", return_value=False), \
                mock.patch.object(engine, "wipe_storage") as wipe, \
                self.assertRaisesRegex(RuntimeError, "confirm shutdown"):
            f.engines.stop_and_wipe(engine)
        wipe.assert_not_called()

    def test_a_pid_is_not_a_port(self):
        """The conformance strawmANN on 6344 had pid 156334, which a substring
        test read as Qdrant's 6334, and the differ refused to start Qdrant."""
        held = self.f.engines.held_port
        self.assertEqual(held('6344 users:(("strawmann",pid=156334,fd=3))'), 6344)
        self.assertEqual(held('6334 users:(("qdrant",pid=4242,fd=9))'), 6334)
        self.assertEqual(held("6333"), 6333)
        self.assertIsNone(held("garbage"))
        busy = ['6344 users:(("strawmann",pid=156334,fd=3))']
        self.assertEqual([p for p in busy if held(p) in (6333, 6334)], [])

    def test_a_configuration_failure_is_not_waited_on(self):
        """2026-09-27: 24 asks over 120 minutes on `governor=powersave` and
        `boost=enabled` after a reboot, which no wait can change."""
        ok, sleeps, err = self._admit(["config", True], wait_min=120)
        self.assertEqual((ok, sleeps), (False, 0))
        self.assertIn("waiting cannot fix", err)
        # Load first and a configuration failure after: waited once, then stops.
        self.assertEqual(self._admit([False, "config", True], wait_min=120)[:2], (False, 1))

    def test_only_a_quiescence_failure_is_transient(self):
        t = self.f.workloads.transient_gate_failure
        load = "  FAIL NOT quiescent: rustc(90%)\n  ok governor=performance\n"
        conf = "  FAIL governor=powersave, expected performance\n"
        self.assertTrue(t(load))
        self.assertFalse(t(conf))
        self.assertFalse(t(load + conf))
        self.assertFalse(t("no verdict at all"))

    def test_waiting_gives_up_at_the_deadline(self):
        # 30 min at 5 min per ask: asks at 0, 5, ... 30, and the one at the
        # deadline is the last.
        ok, sleeps, err = self._admit([False] * 10, wait_min=30)
        self.assertEqual((ok, sleeps), (False, 6))
        self.assertIn("gave up after 7 ask(s)", err)

    def test_every_pass_of_an_arm_is_given_the_same_n_pin(self):
        # Keyed on the arm's base label, so rep1/rep2/rep3 share one verdict and
        # the two engines keep their own: the slower engine's rows are already
        # long enough and must not inherit the faster one's escalation.
        argv = self._argv()
        self.assertIn("--n-pin", argv)
        pin = argv[argv.index("--n-pin") + 1]
        self.assertTrue(pin.endswith("/lbl/n_factors.json"), pin)

    def test_the_row_ids_still_arrive_after_the_flags(self):
        # argparse and a `nargs="*"` positional: a boolean flag inserted before
        # `--storage` must not swallow the ids `fullrun` appends last. This is
        # the shape the parser is given, asserted rather than assumed.
        argv = self._argv(only=["W0", "W3"])
        self.assertEqual(argv[-2:], ["W0", "W3"])
        self.assertLess(argv.index("--min-duration"), argv.index("W0"))

    def test_settle_waits_for_what_the_gate_refuses_and_not_the_named_list(self):
        """`settle` and the gate have to agree about "busy".

        `foreign_load` returned `busy_processes`, whose threshold is 5% of one
        core and whose docstring says it is a list for the operator and not a
        verdict. The verdict is a whole core summed. A desktop at `Xorg(6%)`
        therefore held settle for its full 300s timeout before every gate
        re-run, twice per arm, and the gate then passed the machine without
        remark: an hour of a three-rep run spent waiting for a condition
        nothing was going to refuse.
        """
        setup = importlib.import_module("setup")
        # A desktop: two processes the gate names and passes (0.15 cores).
        quiet_before = {1: (0.0, "/usr/bin/Xorg"), 2: (0.0, "claude")}
        quiet_after = {1: (0.6, "/usr/bin/Xorg"), 2: (0.9, "claude")}
        # And one it refuses, on the same instrument (2.0 cores).
        busy_after = {1: (0.6, "/usr/bin/Xorg"), 2: (20.0, "rustc a.rs")}
        busy_before = {1: (0.0, "/usr/bin/Xorg"), 2: (0.0, "rustc a.rs")}

        def sampler(*pair):
            """`_cpu_seconds` returns the before sample, then the after one."""
            it = iter(pair)
            return lambda: next(it)

        # Over budget, the naming threshold applies again and the desktop is
        # listed beside the cause: settle prints what it is waiting for.
        for before, after, expected in ((quiet_before, quiet_after, []),
                                        (busy_before, busy_after,
                                         ["rustc(200%)", "Xorg(6%)"])):
            with mock.patch.object(setup, "cpu_seconds", sampler(before, after)), \
                    mock.patch.object(self.f.time, "sleep", lambda _s: None), \
                    mock.patch.object(setup, "QUIESCENT_SAMPLE_S", 10.0):
                self.assertEqual(self.f.foreign_load(), expected)


    def _settle(self, loads: list[str], busy=()) -> str:
        """`settle` over a scripted `/proc/loadavg`, a clock that advances a
        poll per reading of it, and the gate's instrument saying `busy`."""
        f = self.f
        clock = itertools.count(0.0, f.SETTLE_POLL_S)
        reads = iter(loads)
        out = io.StringIO()
        with mock.patch.object(f.Path, "read_text", lambda _self: next(reads)), \
                mock.patch.object(f.time, "monotonic", lambda: next(clock)), \
                mock.patch.object(f.time, "sleep", lambda _s: None), \
                fullrun_patch(foreign_load=lambda: list(busy)), \
                mock.patch.object(f.os, "cpu_count", lambda: 24), \
                contextlib.redirect_stdout(out):
            f.settle("lbl rows")
        return out.getvalue()

    def test_settle_says_how_long_it_waited(self):
        """0925's strawmANN W1-to-W2 gap went from 3 s to ~6 min, and the log
        could not say how much of it was the settle: it printed the load it
        settled at and nothing about the time."""
        text = self._settle(["8.0 1 1 1/1 1\n", "4.0 1 1 1/1 1\n", "1.2 1 1 1/1 1\n"])
        self.assertRegex(text, r"settled at load 1\.2 \(5% per core\) after [1-9]\d* s")
        # Already quiet: nothing is announced, so nothing is timed either.
        self.assertEqual(self._settle(["0.5 1 1 1/1 1\n"]), "")

    def test_a_plateau_says_how_long_it_waited(self):
        f = self.f
        loads = ["3.0 1 1 1/1 1\n"] * (f.SETTLE_PLATEAU_POLLS + 1)
        text = self._settle(loads)
        self.assertRegex(text, r"load has stopped falling at 3\.0 \(12% per core\) after \d+ s")


class FullrunPreflightTests(FullrunCase):
    """What `fullrun.py` refuses before it spends the hours.

    `check_bfb_pin` is called once per `workloads.py` invocation, of which a
    `--reps 3` run makes twelve, and `fullrun.py` only read the accumulated
    return code at the end. That meant twelve refusals, three empty
    passes, and a `FileNotFoundError` on a log directory no row had created.

    Both halves are asserted: the run stops at the pin, and the log directory
    exists whether or not anything wrote to it first.
    """

    def _main(self, *extra, pin=None):
        """`fullrun.py` up to the point it refuses, with the pin's verdict forced.

        Nothing here is allowed to reach the machine: `use_dataset` would want a
        corpus and `gate` would want a quiescent host, and a preflight that
        stops before both is exactly what is being asserted. Either being
        called at all is a failure of the test's premise, so they raise.
        """
        def unreachable(*_a, **_k):
            raise AssertionError("preflight ran past the load-generator check")

        err = io.StringIO()
        with workloads_patch(check_bfb_pin=mock.Mock(return_value=pin)), \
                workloads_patch(use_dataset=unreachable), \
                fullrun_patch(gate=unreachable), \
                contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = self.f.main(["fullrun.py", "--server-cpus", "4-11",
                              "--client-cpus", "0-3", "--rps-reference", "none",
                              *extra])
        return rc, err.getvalue()

    def test_a_bfb_off_the_pin_stops_the_run_before_anything_expensive(self):
        rc, err = self._main(pin="bfb at /w/bfb is 55cd014d, and this harness is "
                                 "pinned to dev @ 0c1aafee")
        self.assertEqual(rc, 1)
        # The reason, not just a code: this is the message that replaces seven
        # minutes of measuring nothing.
        self.assertIn("55cd014d", err)
        self.assertIn("pinned", err)

    def test_the_refusal_is_not_worded_as_the_gate_refuses(self):
        """"refusing to run" is the §7.1 gate's phrase, and a busy host goes
        quiet, so `--wait-for-gate` asks again. A checkout on the wrong commit
        does not, and a refusal worded like the gate's reads as a busy host to
        whoever, or whatever analysis, counts the gate's refusals."""
        _, err = self._main(pin="bfb is not the pin")
        self.assertNotIn("refusing to run", err)

    def test_a_pinned_bfb_is_not_what_stops_it(self):
        """The check is the run's, not the test's: with the pin satisfied,
        control reaches `use_dataset`, which this test makes raise."""
        with self.assertRaises(AssertionError):
            self._main(pin=None)

    def test_skipping_both_engines_does_not_consult_the_generator(self):
        """`--skip strawmann --skip qdrant` measures no rows, so the load
        generator is not this run's instrument and its commit is not this
        run's business: a render-only invocation should not need a checkout
        on the pin."""
        with self.assertRaises(AssertionError):
            self._main("--skip", "strawmann", "--skip", "qdrant",
                       pin="bfb is not the pin")

    def test_the_server_log_directory_is_made_where_the_log_is_opened(self):
        """The per-pass caller made the directory and the conformance caller
        did not; `StrawmannNative.start` opens the log, so it is what makes the
        directory. Asserted through the real function up to the `Popen`, which
        is where the machine would start."""
        log = self.f.RESULTS / "a-label-no-row-created" / "server-conformance.log"
        self.assertFalse(log.parent.exists())
        with engine_start_stubbed(Started):
            # It gives up after the wait loop without a "listening" line; the
            # subject is the open, which happens before the loop.
            self.f.strawmann_engine(self.f.RunConfig(server_cpus="4-11"), 6344, log, 8,
                                    1_000_000).start()
        self.assertTrue(log.exists())

    def test_a_qdrant_binary_that_cannot_run_is_named(self):
        binary = Path(self.tmp.name) / "qdrant"
        with self.assertRaisesRegex(ValueError, f"^no such file: {binary}$"):
            self.f.native_qdrant(str(binary))
        binary.write_text("")
        with self.assertRaisesRegex(ValueError, f"^not executable: {binary}$"):
            self.f.native_qdrant(str(binary))
        binary.chmod(0o755)
        with mock.patch.object(self.f.provenance, "qdrant_binary_predates_head", return_value=False):
            self.assertEqual(self.f.native_qdrant(str(binary)), binary)

    def test_the_differ_is_told_which_qdrant_binary_it_tested(self):
        """The differ hashed Qdrant as `1.20.1-dev`, which three pinned builds
        share. A native binary is named by the sha256 run.json records for
        the perf rows, so the two can be matched (`results.qdrant_identity`)."""
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "qdrant-dev-b4ebd966f"
            binary.write_bytes(b"not really qdrant")
            sha = self.f.provenance.file_digest(binary)[:16]
            self.assertEqual(self.f.conformance_qdrant("1.20.1-dev", binary),
                             f"1.20.1-dev+sha256:{sha}")
            self.assertEqual(self.f.conformance_qdrant("1.19.0", None), "1.19.0")

    def test_the_storage_directory_is_made_before_the_engine_maps_into_it(self):
        """Nothing made `--data-dir`: Qdrant's storage is made at its start and
        strawmANN's was assumed. With it gone (2026-11-07), the engine refused
        the first collection, `could not create or map the arena file`, and
        every run on the host failed within seconds of starting."""
        with tempfile.TemporaryDirectory() as td:
            storage = Path(td) / "cache" / "strawmann-storage"
            with mock.patch.object(self.f.paths, "STRAWMANN_STORAGE", storage), \
                    engine_start_stubbed(Started, wipe=False):
                self.f.strawmann_engine(self.f.RunConfig(server_cpus="4-11"), 6344,
                                        Path(td) / "server.log", 8, 1_000_000).start()
            self.assertTrue(storage.is_dir())


class DirtyScopeTests(unittest.TestCase):
    """`dirty` says "this binary may not be what `commit` describes". Computed
    over the whole tree, a *successful* run set it: `render` splices measured
    tables into README.md and docs/comparison-<dataset>.md, so the first
    dataset of a two-dataset session left the tree modified and the second
    stamped its engine `tree dirty` over documentation the engine cannot
    depend on."""

    def _repo(self, td):
        r = Path(td)
        init_test_repo(r)
        (r / "src").mkdir()
        (r / "src/main.zig").write_text("pub fn main() void {}\n")
        (r / "build.zig").write_text("// build\n")
        (r / "README.md").write_text("docs\n")
        subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(r), "commit", "-qm", "x"], check=True)
        return r

    def test_a_regenerated_table_is_not_a_dirty_binary(self):
        import provenance
        with tempfile.TemporaryDirectory() as td:
            r = self._repo(td)
            old, provenance.ROOT = provenance.ROOT, r
            try:
                self.assertFalse(provenance.strawmann_build()["dirty"])
                # What `render` does at the end of a successful run.
                (r / "README.md").write_text("docs\nregenerated table\n")
                self.assertFalse(provenance.strawmann_build()["dirty"],
                                 "a regenerated doc must not flag the binary")
                # A real source change still flags, which is the point.
                (r / "src/main.zig").write_text("pub fn main() void { @panic(\"x\"); }\n")
                self.assertTrue(provenance.strawmann_build()["dirty"])
            finally:
                provenance.ROOT = old

    def test_a_binary_older_than_its_sources_is_recorded_and_warned_about(self):
        """`fullrun --skip build` after a commit recorded HEAD, clean, for a
        binary built from an older one."""
        import provenance
        with tempfile.TemporaryDirectory() as td:
            r = self._repo(td)
            exe = r / "zig-out/bin/strawmann"
            exe.parent.mkdir(parents=True)
            exe.write_text("engine")
            now = exe.stat().st_mtime

            def said(built, sources):
                for f in (r / "src/main.zig", r / "build.zig"):
                    os.utime(f, (sources, sources))
                os.utime(exe, (built, built))
                with mock.patch.object(provenance, "ROOT", r), \
                        contextlib.redirect_stderr(io.StringIO()) as err:
                    provenance.warn_stale_strawmann(exe)
                    return provenance.strawmann_build()["binary_predates_commit"], err.getvalue()

            stale, warned = said(now - 500, now - 100)
            self.assertIs(stale, True)
            self.assertIn("built before the sources", warned)
            # Built, then committed; and rebuilt since. Neither is stale.
            self.assertEqual(said(now - 500, now - 900), (False, ""))
            self.assertEqual(said(now + 500, now + 100), (False, ""))
            # No git to ask is no verdict.
            with mock.patch.object(provenance, "_run", lambda *a, **k: None):
                self.assertEqual(said(now - 500, now - 100), (None, ""))

    def test_a_build_script_change_still_flags(self):
        import provenance
        with tempfile.TemporaryDirectory() as td:
            r = self._repo(td)
            old, provenance.ROOT = provenance.ROOT, r
            try:
                (r / "build.zig").write_text("// changed\n")
                self.assertTrue(provenance.strawmann_build()["dirty"])
            finally:
                provenance.ROOT = old

    def test_the_conformance_stamp_asks_the_same_question_as_the_rows(self):
        """§8 binds a perf row to its conformance run by commit string, and the
        two halves computed `dirty` differently: this module over the build
        inputs, `fullrun.build_identity` over the whole tree. A session's second
        dataset (run after `render` spliced the first one's tables into
        README.md) stamped its rows `abc123` and its conformance run
        `abc123-dirty`, and §8 refused all 24 of them (db100k)."""
        import fullrun

        import provenance
        with tempfile.TemporaryDirectory() as td:
            r = self._repo(td)
            old, provenance.ROOT = provenance.ROOT, r
            try:
                self.assertNotIn("-dirty",
                                 fullrun.build_identity(None)["STRAWMANN_COMMIT"])
                # What `render` leaves behind after a successful run.
                (r / "README.md").write_text("docs\nregenerated table\n")
                self.assertNotIn("-dirty",
                                 fullrun.build_identity(None)["STRAWMANN_COMMIT"],
                                 "a regenerated table must not make the "
                                 "conformance row refuse the perf rows")
                self.assertFalse(provenance.strawmann_build()["dirty"],
                                 "and the two halves must still agree")
                # A real source change still flags on both sides.
                (r / "src/main.zig").write_text("pub fn main() void { @panic(\"x\"); }\n")
                self.assertIn("-dirty",
                              fullrun.build_identity(None)["STRAWMANN_COMMIT"])
                self.assertTrue(provenance.strawmann_build()["dirty"])
            finally:
                provenance.ROOT = old

class ConformanceRowTests(unittest.TestCase):
    """Which labels `run_conformance` leaves a row under."""

    def run_with(self, root: Path, rc: int, row: str | None) -> int:
        import conformance

        def differ(argv, **_):
            if row is not None:
                Path(argv[argv.index("--json") + 1]).write_text(row)
            return subprocess.CompletedProcess(argv, rc)

        with mock.patch.object(conformance, "RESULTS", root), \
                mock.patch.object(conformance.subprocess, "run", differ), \
                contextlib.redirect_stdout(io.StringIO()):
            return conformance.run_conformance("scifact", "http://s", "http://q",
                                               ["sm", "qd"], "0", {})

    def test_a_failed_text_licence_still_reaches_both_labels(self):
        """`text-differ` exits 1 with its row written; only a 0 was copied, so
        the Qdrant label kept no row, or an older run's green one."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "qd").mkdir()
            (root / "qd/conformance.json").write_text("older")
            self.assertEqual(self.run_with(root, 1, "refused"), 1)
            self.assertEqual((root / "qd/conformance.json").read_text(), "refused")

    def test_a_differ_that_wrote_nothing_copies_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sm").mkdir()
            (root / "sm/conformance.json").write_text("older")
            self.assertEqual(self.run_with(root, 101, None), 101)
            self.assertFalse((root / "qd").exists())


class ConformanceIsaBuildTests(FullrunCase):
    def test_the_row_names_the_build_the_server_says_it_is(self):
        """It said `native` unless `$STRAWMANN_ISA_BUILD` was set, whatever ran."""
        seen = []
        log = self.f.RESULTS / "strawmann/server-conformance.log"

        def start():
            log.parent.mkdir(parents=True)
            log.write_text("strawmann listening on 127.0.0.1:6344\n"
                           "  isa build              : avx2\n")
            return 1

        sm = mock.Mock(start=start)
        qd = mock.Mock(**{"start.return_value": "1.0"})
        with fullrun_patch(strawmann_engine=lambda *_a: sm, qdrant_engine=lambda *_a: qd,
                           run_conformance=lambda *a: seen.append(a[-1]) or 0,
                           finish_conformance=lambda *_a: None), \
                mock.patch.dict(os.environ), \
                contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop("STRAWMANN_ISA_BUILD", None)
            self.f.check_conformance(["strawmann", "qdrant"], self.f.RunConfig(), 2, 1000)
        self.assertEqual(seen[0]["STRAWMANN_ISA_BUILD"], "avx2")


class ArmStartedTests(unittest.TestCase):
    """`started` must be when the arm started, not when its last phase did.

    `fullrun` defers the mutating rows past the recall sweeps, so they run as a
    second `workloads.py` invocation and rewrite `run.json` wholesale. The
    field recorded the last call: a sift1m Qdrant arm said
    21:29:30Z while its first row was measured at 21:11:46Z, which reads as a
    seven-minute arm.
    """

    def _prev(self, d, **meta):
        (d / "run.json").write_text(json.dumps(meta))

    def test_the_earliest_stamp_in_a_session_wins(self):
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._prev(d, session="s1", started="2026-08-26T21:11:46Z")
            self.assertEqual(w.arm_started(d, "2026-08-26T21:29:30Z", "s1"),
                             "2026-08-26T21:11:46Z")

    def test_a_new_session_does_not_inherit_the_old_start(self):
        """The db100k re-run wrote the directory its failed attempt left."""
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._prev(d, session="s1", started="2026-08-25T21:55:29Z")
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", "s2"),
                             "2026-08-26T02:29:43Z")

    def test_no_session_or_no_previous_file_keeps_now(self):
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", "s1"),
                             "2026-08-26T02:29:43Z")
            self._prev(d, session="s1", started="2026-08-26T01:00:00Z")
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", None),
                             "2026-08-26T02:29:43Z")

    def test_an_unreadable_previous_run_json_is_not_a_start_time(self):
        import workloads as w
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "run.json").write_text("{not json")
            self.assertEqual(w.arm_started(d, "2026-08-26T02:29:43Z", "s1"),
                             "2026-08-26T02:29:43Z")


class SchedCoverageTests(unittest.TestCase):
    """The coverage gate's two escapes, closed."""

    def _snap(self, procstat, sched):
        return procstat.Snapshot(pid=1, comm="strawmann", engines_running=1, io=None,
                                 io_source=procstat.IoSource.none, rss_peak_bytes=None,
                                 storage_path=None, storage_bytes=None, sched=sched)

    def test_the_sampler_reads_the_counters_it_is_credited_with(self):
        """`_THREAD_SUMMED` names the two context-switch counters, and the
        banked path trusts whatever the sampler banked -- but the sampler read
        `schedstat` and `sched`, not `status`, where those two live."""
        procstat = importlib.import_module("procstat")
        got = procstat.thread_counters(os.getpid())
        self.assertTrue(got)
        for tid, counters in got.items():
            self.assertIn("ctx_switches_voluntary", counters, tid)
            self.assertIn("ctx_switches_involuntary", counters, tid)
            break

    def test_the_engine_s_counters_are_its_threads_summed(self):
        import proc_scheduler
        threads = {"1": {"oncpu_s": 1.0, "migrations": 2.0}, "2": {"oncpu_s": 0.5}}
        with mock.patch.object(proc_scheduler, "thread_counters", return_value=threads):
            got = proc_scheduler.sched_counters(os.getpid())
        self.assertEqual((got["oncpu_s"], got["migrations"]), (1.5, 2.0))
        self.assertIsNone(got["runqueue_wait_s"])  # no thread reported it: not zero

    def test_a_banked_row_still_suppresses_what_the_sampler_did_not_bank(self):
        procstat = importlib.import_module("procstat")
        before = self._snap(procstat, {"cpu_user_s": 0.0, "cpu_system_s": 0.0, "oncpu_s": 0.0,
                                       "ctx_switches_voluntary": 0.0, "threads": 8.0})
        after = self._snap(procstat, {"cpu_user_s": 10.0, "cpu_system_s": 3.0, "oncpu_s": 0.07,
                                      "ctx_switches_voluntary": 50.0, "threads": 2.0})
        banked = {"oncpu_s": 12.9, "runqueue_wait_s": 0.2}
        out = procstat._sched_delta(before, after, banked)
        # Banked counters are the row's; the one the sampler did not read is
        # the survivors' subtraction and coverage (0.005) withholds it.
        self.assertEqual(out["oncpu_s"], 12.9)
        self.assertIsNone(out["ctx_switches_voluntary"])
        self.assertLess(out["sched_coverage"], 0.01)

    def test_a_thread_sum_that_fell_is_the_worst_coverage_not_none(self):
        """A negative delta dropped `oncpu_s`, coverage was never computed, and
        the gate keyed on coverage being *low* rather than absent: every other
        thread-summed counter went out unsuppressed and unbadged."""
        procstat = importlib.import_module("procstat")
        before = self._snap(procstat, {"cpu_user_s": 0.0, "cpu_system_s": 0.0, "oncpu_s": 100.0,
                                       "runqueue_wait_s": 0.0, "ctx_switches_voluntary": 0.0,
                                       "threads": 40.0})
        after = self._snap(procstat, {"cpu_user_s": 13.0, "cpu_system_s": 0.0, "oncpu_s": 5.0,
                                      "runqueue_wait_s": 0.0, "ctx_switches_voluntary": 4000.0,
                                      "threads": 3.0})
        out = procstat._sched_delta(before, after, None)
        self.assertEqual(out["sched_coverage"], 0.0)
        self.assertIsNone(out["ctx_switches_voluntary"])
        self.assertIsNone(out["runqueue_wait_s"])

    def test_cgroup_io_ops_take_the_gate_psi_takes(self):
        procstat = importlib.import_module("procstat")
        with mock.patch.object(procstat, "_proc_io", lambda pid: {"disk_read_bytes": 1, "disk_write_bytes": 2, "disk_read_ops": None, "disk_write_ops": None, "read_bytes": None, "write_bytes": None}), \
                mock.patch.object(procstat, "_cgroup_io", lambda pid: {"disk_read_ops": 9, "disk_write_ops": 9, "disk_read_bytes": 9, "disk_write_bytes": 9}), \
                mock.patch.object(procstat, "cgroup_dir", lambda pid: Path("/sys/fs/cgroup/x")):
            with mock.patch.object(procstat, "cgroup_holds_only", lambda pid, d, **k: False):
                out, src = procstat.io_counters(1)
                self.assertIsNone(out["disk_read_ops"])
                self.assertEqual(str(src), "proc")
            with mock.patch.object(procstat, "cgroup_holds_only", lambda pid, d, **k: True):
                out, src = procstat.io_counters(1)
                self.assertEqual(out["disk_read_ops"], 9)

    def test_an_unreadable_cmdline_is_not_an_empty_store(self):
        procstat = importlib.import_module("procstat")
        with mock.patch.object(procstat, "_read", lambda p: None):
            self.assertIsNone(procstat.store_bytes_for(1, "strawmann", None))


class RunEstimateTests(FullrunCase):
    """The run must say how long it will take before it takes it.

    A `--reps 3 --dataset dbpedia-openai-1m` run held the machine
    for nine and a quarter hours. Nothing stated that number: not the flags,
    not the header, not the first pass. The operator committed a night to a
    cost nobody had said out loud and stopped the run in the morning, short of
    the conformance phase that licenses the report.

    So the estimate is measured from the previous run's own rows on the same
    corpus, and it is printed *before* the §7.1 gate settles rather than after
    it -- an estimate an operator reads once the run is under way is not a
    decision they got to make.
    """

    def setUp(self):
        super().setUp()
        # Priced as each basis ran, except where a test names the table.
        repoint_fullrun(self, RESULTS=Path(self.tmp.name) / "bench/results",
                        planned_rows=lambda *_: None)

    def test_the_basis_is_priced_for_the_rows_this_run_will_make(self):
        """The table grew from 32 rows to 43 between rel-0903 and perf-0924,
        and the estimate, priced on the old arm's rows, came out three hours
        short. A row the basis never ran costs its mean row; one the table has
        dropped costs nothing."""
        f = self.f
        self._label("qd-old", "sift1m", [
            {"id": "W3", "wall_s": 100, "when": "2026-09-01T00:00:00Z"},
            {"id": "W4", "wall_s": 300, "when": "2026-09-01T00:01:40Z"},
            {"id": "W9", "wall_s": 200, "when": "2026-09-01T00:06:40Z"}])
        repoint_fullrun(self, planned_rows=lambda *_: ["W3", "W4", "W12-sel1", "W12-sel10"])
        mins, _ = f.estimated_minutes("sift1m", 1)
        # W3 + W4 as measured, the two W12 rows at the 200 s mean, W9 dropped;
        # a single engine counts twice; the span is exactly the rows (1.0x).
        self.assertAlmostEqual(mins, 2 * (100 + 300 + 200 + 200) / 60, places=2)

    def test_settles_are_counted_from_the_invocations_measure_makes(self):
        # Stable rows in two parts around W1, one per isolated encoding's own
        # phase (two binary, four TurboQuant), then the mutating rows.
        self.assertEqual(self.f.invocations_per_arm(), 9)

    def _label(self, name, dataset, rows, engine="qdrant"):
        d = self.f.RESULTS / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps(
            {"dataset": {"name": dataset}, engine: {"version": "x"}}))
        (d / "rows.json").write_text(json.dumps(rows))

    @staticmethod
    def _rows(n, wall_s, gap_s):
        # `when` walks forward by wall_s + gap_s, so the arm's wall span
        # exceeds its row time by exactly the gaps -- the sweeps, the settles
        # and the engine restarts a pass pays and a row does not.
        t, out = 0, []
        for i in range(n):
            out.append({"id": f"W{i}", "wall_s": wall_s,
                        "when": f"2026-08-26T{t // 3600:02d}:"
                                f"{t // 60 % 60:02d}:{t % 60:02d}Z"})
            t += wall_s + gap_s
        return out

    def test_the_estimate_comes_from_the_last_run_on_the_same_corpus(self):
        f = self.f
        # 10 rows x 60s of row time, 30s of overhead between each: the arm
        # spans 870s and 600s of it is rows.
        self._label("a", "sift1m", self._rows(10, 60, 30))
        got = f.estimated_minutes("sift1m", 1)
        self.assertIsNotNone(got)
        mins, src = got
        self.assertEqual(src, "a")
        # Only one engine has ever been measured here, so the other is
        # assumed to cost the same: two arms of 870s. The conformance differ
        # and the render are deliberately NOT in this figure -- nothing on
        # disk times them, and padding the passes to stand in for them is how
        # the first version came to agree with the night by cancelling two
        # errors.
        self.assertAlmostEqual(mins, (2 * 870) / 60, places=2)
        # Passes scale linearly; there is no once-per-run term to get wrong.
        self.assertAlmostEqual(f.estimated_minutes("sift1m", 3)[0],
                               (3 * 2 * 870) / 60, places=2)

    def test_a_run_of_one_engine_is_priced_for_that_engine(self):
        f = self.f
        self._label("a", "sift1m", self._rows(10, 60, 30), engine="strawmann")
        self._label("b", "sift1m", self._rows(10, 120, 30))
        sm, both = 870, 870 + 1470
        self.assertAlmostEqual(f.estimated_minutes("sift1m", 1)[0], both / 60, places=2)
        mins, basis = f.estimated_minutes("sift1m", 1, measured=["strawmann"])
        self.assertAlmostEqual(mins, sm / 60, places=2)
        self.assertEqual(basis, "a")

    def test_the_differ_alone_measures_announces_and_clears_nothing(self):
        """`--skip strawmann --skip qdrant` announced hours of passes, printed
        the `--reps 1` warnings and deleted the measured labels' pins."""
        f = self.f
        args = f.argument_parser().parse_args(
            ["--server-cpus", "4-11", "--client-cpus", "0-3", "--skip", "build",
             "--skip", "strawmann", "--skip", "qdrant"])
        plan = f.RunPlan.create(f.RESULTS, args)
        pin = f.n_pin_path("strawmann")
        pin.parent.mkdir(parents=True)
        pin.write_text("{}")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(f.measure_passes(plan, f.RunConfig(), 7, 1000), 0)
        self.assertEqual(out.getvalue(), "")
        self.assertTrue(pin.exists())

    def test_under_other_stamps_the_newest_arm_is_the_basis(self):
        """dbpedia 1110 had no arm on its own stamp and was priced from 0924,
        the heaviest ever run: 12.2 h against 10 h 37 min."""
        old = self._rows(10, 120, 30)
        new = [dict(r, when=r["when"].replace("2026-08-26", "2026-11-08")) for r in self._rows(10, 60, 30)]
        self._label("qd-old", "sift1m", old)
        self._label("qd-new", "sift1m", new)
        mins, src = self.f.estimated_minutes("sift1m", 1)
        self.assertEqual(src, "qd-new")
        # 600 s of rows at the cheaper engine-wide ratio (870 / 600 and
        # 1,470 / 1,200), doubled for the engine never run.
        self.assertAlmostEqual(mins, 2 * 600 * (1470 / 1200) / 60, places=2)

    def test_a_mixed_row_is_priced_at_its_writer_not_its_search(self):
        """laion 0928's W11 searched 10.9 s beside a 66.7 s append."""
        rows = self._rows(4, 60, 30)
        rows[-1].update(wall_s=10, background_s=60)
        self._label("a", "sift1m", rows)
        # Three gaps of 90 s, then the last row at its writer's 60 s, not 10.
        self.assertAlmostEqual(self.f.estimated_minutes("sift1m", 1)[0], 2 * 330 / 60, places=2)

    def test_another_corpus_is_not_borrowed(self):
        """A dbpedia estimate from a sift run would be off by 4x.

        Silence is the honest answer for a corpus this machine has never run,
        and the header says so rather than printing a borrowed number.
        """
        self._label("a", "sift1m", self._rows(10, 60, 30))
        self.assertIsNone(self.f.estimated_minutes("dbpedia-openai-1m", 3))

    def test_an_arm_whose_run_json_names_no_engine_is_skipped(self):
        d = self.f.RESULTS / "nameless"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"dataset": {"name": "sift1m"}}))
        (d / "rows.json").write_text(json.dumps(self._rows(4, 60, 30)))
        self.assertIsNone(self.f.estimated_minutes("sift1m", 1))

    def test_a_pass_is_one_arm_of_each_engine_not_two_of_the_slower(self):
        """Qdrant's dbpedia arm is 79 min of rows against strawmANN's 52.

        Grouping by label text put `qd-sift-perf` and `qdrant` -- two Qdrant
        arms of one corpus under different names -- in separate groups, and
        priced a sift1m pass as two Qdrant arms and no strawmANN one.
        `run.json` records which engine an arm measured; that is what groups
        them.
        """
        f = self.f
        self._label("qd-a", "sift1m", self._rows(10, 90, 30), engine="qdrant")
        self._label("qdrant", "sift1m", self._rows(10, 80, 30), engine="qdrant")
        self._label("sm-a", "sift1m", self._rows(10, 30, 30), engine="strawmann")
        mins, src = f.estimated_minutes("sift1m", 1)
        self.assertIn("qd-a", src)
        self.assertIn("sm-a", src)
        self.assertNotIn("qdrant", src.replace("qd-a", ""))
        # Qdrant's heaviest arm is 900s of rows and its cheapest ratio 1.30;
        # strawmANN's arm is 300s at 1.90. Label-text grouping instead charged
        # 900s and 800s of rows, both of them Qdrant, and no strawmANN arm.
        self.assertAlmostEqual(mins, (900 * 1.30 + 300 * 1.90) / 60, places=2)
        self.assertLess(mins, (900 * 1.30 + 800 * 1.3375) / 60)

    def test_an_interrupted_arm_does_not_poison_the_ratio(self):
        """`qd-dbp1m-rep3` spans 182 min for 75 min of rows, because the run
        was stopped part-way through it. Its ratio is 41% against its
        siblings' 86%, and a mean would carry that into every later estimate.
        """
        f = self.f
        self._label("a", "sift1m", self._rows(10, 60, 30), engine="qdrant")
        self._label("b", "sift1m", self._rows(10, 60, 30), engine="strawmann")
        clean = f.estimated_minutes("sift1m", 1)[0]
        stalled = self._rows(10, 60, 30)
        stalled[-1]["when"] = "2026-08-26T04:00:00Z"     # four hours of nothing
        self._label("c", "sift1m", stalled, engine="qdrant")
        # Two Qdrant arms now, one of them stalled. A median of two is their
        # mean, so this is exactly the case a median cannot survive -- and
        # per-engine pools are usually this small.
        self.assertAlmostEqual(f.estimated_minutes("sift1m", 1)[0], clean,
                               places=2)
        # A third and fourth stall must not move it either: contamination is
        # one-sided, so one clean arm is enough however many are dirty.
        for i, name in enumerate(("d", "e")):
            more = self._rows(10, 60, 30)
            more[-1]["when"] = f"2026-08-26T0{5 + i}:00:00Z"
            self._label(name, "sift1m", more, engine="qdrant")
        self.assertAlmostEqual(f.estimated_minutes("sift1m", 1)[0], clean,
                               places=2)

    def test_each_engine_is_priced_at_its_own_overhead_ratio(self):
        """Rows are 86% of a Qdrant arm's wall clock here and 79% of a
        strawmANN one. One pooled ratio priced the dbpedia pass 6% high."""
        f = self.f
        # Qdrant: 10x60s of rows in 870s. strawmANN: 10x60s of rows in 1,170s.
        # Qdrant 600s of rows in 870s (1.45); strawmANN 300s in 840s (2.80).
        self._label("q", "sift1m", self._rows(10, 60, 30), engine="qdrant")
        self._label("s", "sift1m", self._rows(10, 30, 60), engine="strawmann")
        mins = f.estimated_minutes("sift1m", 1)[0]
        self.assertAlmostEqual(mins, (870 + 840) / 60, places=2)
        # Pooling the two ratios would charge both arms the midpoint, 2.125,
        # and price the pass at 1,912s instead of 1,710s.
        self.assertNotAlmostEqual(mins, (600 + 300) * 2.125 / 60, places=2)

    def test_the_segment_policy_reaches_qdrant_s_server_default(self):
        """Both start paths exported `DEFAULT_SEGMENT_NUMBER=1` whatever the
        policy, and `as-deployed` sends no `--segments`, so it measured
        equal-work under the other name and the stamp could not tell."""
        f = self.f
        w = importlib.import_module("workloads")
        self.assertEqual(f.qdrant_segment_env(str(w.SegmentPolicy.equal_work)),
                         {"QDRANT__STORAGE__OPTIMIZERS__DEFAULT_SEGMENT_NUMBER": "1"})
        self.assertEqual(f.qdrant_segment_env(str(w.SegmentPolicy.as_deployed)), {})
        engine = f.qdrant_engine("0-3", None, str(w.SegmentPolicy.as_deployed))
        self.assertEqual(engine.env, {})

    def test_a_folded_label_is_not_a_measurement_of_an_arm(self):
        """`sm-dbp1m` holds the medians of three passes under one pass's
        stamps, so its span-over-rows is an artefact of the fold."""
        f = self.f
        self._label("a-rep1", "sift1m", self._rows(10, 60, 30), engine="qdrant")
        alone = f.estimated_minutes("sift1m", 1)[0]
        folded = self.f.RESULTS / "a"
        folded.mkdir(parents=True)
        (folded / "run.json").write_text(json.dumps(
            {"dataset": {"name": "sift1m"}, "qdrant": {}, "reps": 3,
             "rep_labels": ["a-rep1"]}))
        # Same stamps, but the rows are medians: a 10x-inflated span.
        rows = self._rows(10, 60, 30)
        rows[-1]["when"] = "2026-08-26T10:00:00Z"
        (folded / "rows.json").write_text(json.dumps(rows))
        self.assertEqual(f.estimated_minutes("sift1m", 1)[0], alone)
        self.assertEqual(f.estimated_minutes("sift1m", 1)[1], "a-rep1")

    def test_a_label_without_usable_rows_is_skipped_not_fatal(self):
        f = self.f
        (f.RESULTS / "empty").mkdir(parents=True)
        (f.RESULTS / "empty" / "rows.json").write_text("[]")
        self._label("broken", "sift1m", [{"id": "W1"}])          # no wall_s, no when
        self._label("nostamps", "sift1m", [{"id": "W1", "wall_s": 60}])
        self._label("good", "sift1m", self._rows(4, 60, 30))
        self.assertEqual(f.estimated_minutes("sift1m", 1)[1], "good")

    def test_the_longest_arm_wins_so_the_estimate_is_not_optimistic(self):
        """Two labels, and the estimate must not come from the short one.

        A run's cost is set by the arm that takes longest, and an estimate
        taken from the other one under-promises exactly where it matters.
        """
        f = self.f
        self._label("short", "sift1m", self._rows(4, 30, 10))
        self._label("long", "sift1m", self._rows(4, 120, 30))
        self.assertEqual(f.estimated_minutes("sift1m", 3)[1], "long")

    def test_arms_under_todays_stamp_are_the_basis_when_there_are_any(self):
        """dbpedia 0930 was priced from 0924's arms, 2.1 h long: the heaviest
        arm ever run, under a harness that has since changed."""
        f = self.f
        today = f.workloads.stamp_hash(f.workloads.harness_stamp())
        old = self._rows(4, 120, 30)
        new = [dict(r, harness_hash=today) for r in self._rows(4, 30, 10)]
        self._label("old", "sift1m", old)
        self._label("new", "sift1m", new)
        self.assertEqual(f.estimated_minutes("sift1m", 3)[1], "new")
        # With none under today's stamp, the heaviest arm still wins.
        for p in (f.RESULTS / "new").iterdir():
            p.unlink()
        (f.RESULTS / "new").rmdir()
        self.assertEqual(f.estimated_minutes("sift1m", 3)[1], "old")
