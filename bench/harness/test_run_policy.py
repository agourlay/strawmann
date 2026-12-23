#!/usr/bin/env python3
"""Tests for run policy."""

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
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    _reload,
    fullrun_patch,
    workloads_patch,
)

import workloads


class SegmentPolicyTests(unittest.TestCase):
    """The two Qdrant experiments, named rather than spelled as a number.

    Segments are Qdrant's intra-query parallelism and moving them moves it in
    *opposite* directions: measured on dbpedia-openai-1m, holding it to one
    populated graph took W3 from 584 to 353 qps and W4 from 1,237 to 2,584.
    The published 2.91x saturating headline reads 1.38x at one segment, and it
    is Qdrant that moved. So the count is not a tuning knob with a better
    setting; it is which question the run is answering, and a report that
    prints `segments: 1` has named the knob and not the question.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))
        self.w = self.m["workloads"]
        self.saved = os.environ.get("SEGMENT_POLICY")

    def tearDown(self):
        self.tmp.cleanup()
        if self.saved is None:
            os.environ.pop("SEGMENT_POLICY", None)
        else:
            os.environ["SEGMENT_POLICY"] = self.saved

    def test_equal_work_pins_one_graph_and_says_so(self):
        w = self.w
        w.use_segment_policy("equal-work")
        flags = w.collection_flags()
        self.assertIn("--segments", flags)
        self.assertEqual(flags[flags.index("--segments") + 1], "1")
        # The ceiling is what actually delivers one segment: `--segments 1`
        # alone leaves five, four of them populated (findings 39).
        self.assertIn("--max-segment-size", flags)
        self.assertGreater(int(flags[flags.index("--max-segment-size") + 1]), 0)
        self.assertEqual(w.collection_settings()["segment_policy"], "equal-work")

    def test_equal_work_uploads_above_the_corpus_and_lowers_the_threshold_after(self):
        """qdrant#11587 refuses a merge whose largest input is over 70% of the
        batch, so a collection indexed while it loads settled at two graphs in
        12 of 36 builds on 1209. Under the threshold nothing is indexed and
        one segment holds every point; lowering it builds one graph."""
        w = self.w
        w.use_segment_policy("equal-work")
        flags = w.collection_flags()
        sent = int(flags[flags.index("--indexing-threshold") + 1])
        self.assertEqual(sent, w.upload_indexing_threshold_kb())
        self.assertGreater(sent, w.required_capacity() * w.DIM * 4 // 1024)
        self.assertEqual(w.collection_settings()["upload_indexing_threshold_kb"], sent)
        self.assertEqual(w.collection_settings()["indexing_threshold_kb"],
                         w.INDEXING_THRESHOLD_KB)
        rows = w.by_id()
        # W2 waits for its index, so it gets the second half. W1 does not wait
        # and nothing reads its collection; a search row creates nothing.
        self.assertEqual(w.final_indexing_threshold_kb(rows["W2"]), w.INDEXING_THRESHOLD_KB)
        self.assertIsNone(w.final_indexing_threshold_kb(rows["W1"]))
        self.assertIsNone(w.final_indexing_threshold_kb(rows["W3"]))

    def test_as_deployed_uploads_under_the_final_threshold(self):
        w = self.w
        w.use_segment_policy("as-deployed")
        flags = w.collection_flags()
        self.assertEqual(int(flags[flags.index("--indexing-threshold") + 1]),
                         w.INDEXING_THRESHOLD_KB)
        self.assertNotIn("upload_indexing_threshold_kb", w.collection_settings())
        self.assertIsNone(w.final_indexing_threshold_kb(w.by_id()["W2"]))

    def _rest(self, replies):
        calls = []

        def rest(uri, path, body=None):
            calls.append((path, body))
            return {"status": "ok"} if body is not None else {"result": replies.pop(0)}
        return rest, calls

    def test_finishing_the_index_lowers_the_threshold_then_waits_for_every_point(self):
        """Green alone is not done: before the optimizer picks the new
        threshold up the collection is green with nothing indexed."""
        w = self.w
        rest, calls = self._rest([
            {"status": "green", "points_count": 100, "indexed_vectors_count": 0},
            {"status": "yellow", "points_count": 100, "indexed_vectors_count": 0},
            {"status": "green", "points_count": 100, "indexed_vectors_count": 100}])
        ticks = iter(range(100))
        took = w.finish_qdrant_index("http://h:6334", "bench2", 1, rest=rest,
                                     sleep=lambda _s: None, clock=lambda: next(ticks))
        self.assertEqual(calls[0], ("/collections/bench2",
                                    {"optimizers_config": {"indexing_threshold": 1}}))
        self.assertEqual(len(calls), 4)
        self.assertGreater(took, 0)

    def test_finishing_the_index_refuses_a_collection_that_never_indexes(self):
        w = self.w
        rest, _ = self._rest([{"status": "green", "points_count": 100,
                               "indexed_vectors_count": 0}] * 5)
        ticks = iter(range(0, 1000, 10))
        with self.assertRaisesRegex(TimeoutError, "bench2: not indexed .* 0 of 100 indexed"):
            w.finish_qdrant_index("http://h:6334", "bench2", 1, rest=rest, timeout_s=15,
                                  sleep=lambda _s: None, clock=lambda: next(ticks))

    def test_the_second_half_is_added_to_the_index_wait(self):
        """bfb's own wait saw a green, unindexed collection, so its figure is
        the polling floor and the build is what the harness timed."""
        w = self.w
        got = w.with_index_finish({"upload_s": 10.0, "index_wait_s": 3.01,
                                   "time_to_green_floored": True}, 116.6)
        self.assertEqual(got["index_wait_s"], 119.61)
        self.assertFalse(got["time_to_green_floored"])
        self.assertEqual(got["upload_s"], 10.0)
        same = {"index_wait_s": 3.01}
        self.assertIs(w.with_index_finish(same, None), same)

    def test_text_and_filtered_uploads_name_the_collection_they_create(self):
        w = self.w
        self.assertEqual(w.created_collection_of(w.by_id()["W2"]), "bench2")
        text = w.Workload("W15-upload", "", [], upload_only=True, spec=w.TextSpec(w.DatasetOperation.upload))
        self.assertEqual(w.created_collection_of(text), w.W15_COLLECTION)
        tests = w.Workload("W16-upload", "", [], upload_only=True, spec=w.DatasetOperation.upload)
        self.assertEqual(w.created_collection_of(tests), w.W16_COLLECTION)

    def test_as_deployed_asks_for_nothing_rather_than_naming_the_default(self):
        """"Qdrant's own default" means the one Qdrant picks.

        Passing `default_segment_number: 0` explicitly would pin the harness to
        whatever the default was on the day someone read it, and passing a
        ceiling at all is the mechanism that *defeats* the default count -- so
        the two policies would differ by less than their names claim.
        """
        w = self.w
        w.use_segment_policy("as-deployed")
        flags = w.collection_flags()
        self.assertNotIn("--segments", flags)
        self.assertNotIn("--max-segment-size", flags)
        # The thresholds are a different axis and stay in both: they decide
        # whether an HNSW graph is built at all, which W0 needs settled.
        self.assertIn("--indexing-threshold", flags)
        self.assertIn("--full-scan-threshold", flags)
        settings = w.collection_settings()
        self.assertEqual(settings["segment_policy"], "as-deployed")
        self.assertEqual(settings["segments"], "engine default")
        self.assertEqual(settings["max_segment_size_kb"], "engine default")

    def test_the_two_policies_cannot_share_a_table(self):
        """The refusal is the hash, not a check someone has to remember.

        `collection_settings()` is stamped into every row's `harness_hash`, so
        two arms measured under different policies read STALE in `compare.py`
        and no ratio is printed. That is the mechanism decisions.md relies on
        for "they are two experiments and never one table".
        """
        w = self.w
        w.use_segment_policy("equal-work")
        a = w.stamp_hash({"collection": w.collection_settings()})
        w.use_segment_policy("as-deployed")
        b = w.stamp_hash({"collection": w.collection_settings()})
        self.assertNotEqual(a, b)

    def test_binding_it_covers_this_process_and_the_ones_it_spawns(self):
        """`fullrun.py` runs each arm as a subprocess, so a policy that lived
        only in this process would leave the arms free to disagree."""
        w = self.w
        w.use_segment_policy("as-deployed")
        self.assertEqual(os.environ["SEGMENT_POLICY"], "as-deployed")
        # CREATE is `collection_flags()` frozen at import, and the policy is
        # precisely which flags those are.
        self.assertNotIn("--segments", w.CREATE)
        w.use_segment_policy("equal-work")
        self.assertIn("--segments", w.CREATE)

    def test_an_override_of_the_number_does_not_rename_the_experiment(self):
        """`SEGMENTS=4` is an escape hatch for a one-off, not a third policy.

        The number is stamped beside the name, so a run that overrides it
        cannot silently claim to be the experiment it is no longer running.
        """
        w = self.w
        os.environ["SEGMENTS"] = "4"
        try:
            w.use_segment_policy("equal-work")
            self.assertEqual(w.segments(), 4)
            settings = w.collection_settings()
            self.assertEqual(settings["segment_policy"], "equal-work")
            self.assertEqual(settings["segments"], 4)
        finally:
            os.environ.pop("SEGMENTS", None)

    def test_an_unknown_policy_is_refused_at_the_flag(self):
        with self.assertRaises(ValueError):
            self.w.use_segment_policy("one-segment")


class CgroupIoDelegationTests(unittest.TestCase):
    """`setup.io_levels`: which cgroup levels must pass `io` to their children.

    A cgroup has `io.stat` only where its *parent* enabled `io`, and the engines
    run in a transient `systemd-run --user --scope` whose parent is the user
    manager's `app.slice`. Both the §7.1 check and `delegate_cgroup_io` stopped
    at `user@UID.service`, one level short of it -- so the gate reported the
    controller "delegated to user.slice, so block-layer read/write operations
    are measurable" while `app.slice` passed down `memory pids` and every report
    printed `disk read ops: unknown` beside real byte counts.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.setup = importlib.import_module("setup")

    def tearDown(self):
        self.tmp.cleanup()

    def _tree(self, app_control: str) -> str:
        """A fake user.slice whose deepest level carries `app_control`."""
        root = Path(self.tmp.name) / "user.slice"
        mgr = root / "user-1000.slice" / "user@1000.service"
        (mgr / "app.slice").mkdir(parents=True)
        full = "cpu io memory pids"
        for d, ctl in ((root, full), (root / "user-1000.slice", full),
                       (mgr, full), (mgr / "app.slice", app_control)):
            (d / "cgroup.subtree_control").write_text(ctl)
        return str(root)

    def test_the_scopes_own_parent_counts_as_a_level(self):
        root = self._tree("cpu io memory pids")
        self.assertIn("app.slice", [d.name for d in self.setup.io_levels(root)])
        self.assertEqual(self.setup.io_missing(root), [],
                         "nothing is missing once app.slice passes io down")

    def test_io_reaching_only_the_user_manager_is_not_measurable(self):
        """This host's exact shape before the fix: io enabled every level down
        to `user@1000.service`, and `app.slice` passing down `memory pids`."""
        root = self._tree("memory pids")
        self.assertEqual([d.name for d in self.setup.io_missing(root)], ["app.slice"],
                         "the level the gate used to skip is the one that mattered")


if __name__ == "__main__":
    unittest.main()


class EnvHashStampTests(unittest.TestCase):
    """§7.1's environment hash, from the gate's mouth to the refusal that reads it.

    Three files touch this value and none of them import each other:
    `bench/setup.py` prints it, `workloads.env_hash_of_gate` stamps it into
    `run.json`, and `results.py` parses it out of `env.txt` for the §8 store.
    A stamp that silently stamps nothing is worse than no stamp -- the refusal
    downstream (`regression.floor_refusals`) is permissive by design where it cannot
    know, so a null hash reads as "no disagreement" and permits everything.
    """

    CHECK_LINE = "environment hash: 373e8531fd3d1bf6"

    def test_reads_the_line_check_actually_prints(self):
        self.assertEqual(
            workloads.env_hash_of_gate(f"some preamble\n{self.CHECK_LINE}\ntail"),
            "373e8531fd3d1bf6")

    def test_the_describe_body_line_is_not_the_check_line(self):
        """`setup.py` writes `env_hash=<h>` into the hash *body* and prints
        `environment hash: <h>` as the verdict. The first cut of the stamp
        matched the body line, which `check` never emits, so every run.json
        carried a null hash while looking like it carried a real one."""
        self.assertIsNone(workloads.env_hash_of_gate("env_hash=373e8531fd3d1bf6"))

    def test_absent_is_none_not_a_guess(self):
        self.assertIsNone(workloads.env_hash_of_gate("no hash here"))

    def test_the_real_gate_output_is_parseable_by_both_readers(self):
        """The integration half, and the one that would have caught the bug.

        `bench/setup.py check` is run for real. Its exit code is ignored: on a
        busy host the gate fails and still prints its hash, and what is under
        test is the *format*, not the verdict. Both consumers' patterns are
        asserted against the same bytes, so a change to what `setup.py` prints
        breaks this rather than silently zeroing a field in two places.
        """
        root = Path(workloads.__file__).resolve().parents[2]
        r = subprocess.run([sys.executable, str(root / "bench/setup.py"), "check"],
                           capture_output=True, text=True, timeout=180)
        out = r.stdout + r.stderr
        stamped = workloads.env_hash_of_gate(out)
        self.assertIsNotNone(stamped, f"no environment hash in gate output:\n{out[-800:]}")

        # `results.py` keeps its own copy of this pattern because it imports no
        # harness module. Same bytes, same answer, or the §8 store records
        # "unknown" for every row and nothing says so.
        import re
        m = re.search(r"environment hash: ([0-9a-f]+)", out)
        self.assertIsNotNone(m, "results.py's pattern no longer matches the gate")
        self.assertEqual(m.group(1), stamped)


class WorkloadsPatchTests(unittest.TestCase):
    """A patch of a `workloads` name reaches the code that reads it.

    The run context moved to `context.CTX` and the code out of `workloads`
    into modules of its own; a `mock.patch.object(workloads, ...)` that
    rebinds a name nothing reads any more would pass while the code under
    test kept the real value, and could run real commands.
    """

    def setUp(self):
        os.environ.pop("SEGMENTS", None)

    def test_a_run_context_patch_reaches_its_reader(self):
        with workloads_patch(SEGMENT_POLICY=workloads.SegmentPolicy.as_deployed):
            self.assertIs(workloads.SEGMENT_POLICY, workloads.SegmentPolicy.as_deployed)
            self.assertIsNone(workloads.segments())
        with workloads_patch(SEGMENT_POLICY=workloads.SegmentPolicy.equal_work):
            self.assertEqual(workloads.segments(), 1)

    def test_a_plain_setattr_of_a_run_context_name_is_refused(self):
        with self.assertRaises(AttributeError), \
                mock.patch.object(workloads, "SEGMENT_POLICY", workloads.SegmentPolicy.as_deployed):
            pass
        with self.assertRaises(AttributeError):
            workloads.DATASET = "scifact"

    def test_a_patch_of_a_moved_function_reaches_its_callers(self):
        """`w11_n` scales by `upload_n`, which `context` defines: a patch of
        `upload_n` reaches `w11_n` wherever either lives."""
        half = workloads.UPLOAD_N // 2
        with workloads_patch(upload_n=lambda: half):
            self.assertEqual(workloads.w11_n(), round(workloads.W11_N / 2))
            for m in ("workloads", *workloads.SPLIT_MODULES):
                if "upload_n" in vars(sys.modules[m]):
                    self.assertEqual(sys.modules[m].upload_n(), half, m)

    def test_a_plain_setattr_of_a_moved_name_is_refused(self):
        with self.assertRaises(AttributeError), \
                mock.patch.object(workloads, "upload_n", lambda: 1):
            pass

    def test_a_plain_setattr_of_a_leaf_modules_name_is_refused(self):
        """Seventeen names re-exported from the leaf modules (`host_load`,
        `identity`, ...) were neither refused nor forwarded."""
        for name in ("foreign_between", "STAMP_KEYS", "Gate", "PERCENTILES"):
            with self.assertRaises(AttributeError, msg=name), \
                    mock.patch.object(workloads, name, None):
                pass

    def test_a_patch_of_a_leaf_modules_name_reaches_its_module(self):
        import host_load
        with workloads_patch(FOREIGN_BUDGET_CORES=99):
            self.assertEqual(host_load.FOREIGN_BUDGET_CORES, 99)
        self.assertNotEqual(host_load.FOREIGN_BUDGET_CORES, 99)

    def test_a_dataset_patch_moves_what_follows_from_it(self):
        """`DATASET` patched on `CTX` alone kept the old corpus's width,
        distance and creation flags."""
        before = (workloads.DIM, workloads.METRIC, list(workloads.CREATE),
                  os.environ.get("STRAWMANN_DATASET"))
        with workloads_patch(DATASET="scifact"):
            self.assertEqual(workloads.DIM, workloads.paths.dim("scifact"))
            self.assertEqual(workloads.CREATE[:2], ["--distance", workloads.METRIC])
            self.assertEqual(os.environ["STRAWMANN_DATASET"], "scifact")
        with workloads_patch(METRIC="Manhattan"):
            self.assertEqual(workloads.CREATE[:2], ["--distance", "Manhattan"])
        self.assertEqual((workloads.DIM, workloads.METRIC, list(workloads.CREATE),
                          os.environ.get("STRAWMANN_DATASET")), before)

    def test_a_fullrun_patch_reaches_the_engines(self):
        import engines
        with fullrun_patch(ports_in_use=lambda *_a, **_k: ["x"]):
            self.assertEqual(engines.ports_in_use([1]), ["x"])

    def test_a_name_no_module_binds_is_an_error(self):
        with self.assertRaises(AttributeError), workloads_patch(NO_SUCH_NAME=1):
            pass

    def test_a_reload_reads_the_environment_again(self):
        os.environ["W9_PARALLEL"] = "3"
        try:
            self.assertEqual(importlib.reload(workloads).W9_PARALLEL, 3)
        finally:
            os.environ.pop("W9_PARALLEL")
            importlib.reload(workloads)
        self.assertEqual(workloads.W9_PARALLEL, 8)


class ConcurrencyKnobTests(unittest.TestCase):
    """`W9_PARALLEL` and `W4_CONNS` change what a row measures.

    Both are read once at import, so a test has to reload the module rather
    than set the variable, which is also the honest shape of the constraint:
    these are per-process knobs, not per-row ones.
    """

    def _reloaded(self, **env):
        for k, v in env.items():
            os.environ[k] = v
        try:
            return importlib.reload(workloads)
        finally:
            for k in env:
                os.environ.pop(k, None)

    def tearDown(self):
        importlib.reload(workloads)

    def test_w9_parallel_reaches_the_row_bfb_runs(self):
        """The knob exists because the bus makes W9 falsifiable at `-p 1`: an
        exhaustive fp32 scan re-read per query cannot beat aggregate bandwidth
        over corpus bytes. A knob that did not reach the flags would have
        produced a `-p 8` row wearing a `-p 1` label, which is worse than not
        asking the question (validation 13)."""
        w = self._reloaded(W9_PARALLEL="1")
        self.assertEqual(w.W9_PARALLEL, 1)
        w9 = next(x for x in w.table() if x.id == "W9")
        flags = [str(f) for f in w9.args]
        self.assertIn("-p", flags)
        self.assertEqual(flags[flags.index("-p") + 1], "1")

    def test_w9_defaults_to_eight(self):
        w = importlib.reload(workloads)
        w9 = next(x for x in w.table() if x.id == "W9")
        flags = [str(f) for f in w9.args]
        self.assertEqual(flags[flags.index("-p") + 1], "8")

    def test_w4_conns_reaches_the_row(self):
        """`-t 16 -c 8` opens ~128 sockets and a server with fewer closes the
        excess before the HTTP/2 preface, which cost an entire W4 run."""
        w = self._reloaded(W4_CONNS="8")
        self.assertEqual(w.W4_CONNS, 8)
        w4 = next(x for x in w.table() if x.id == "W4")
        flags = [str(f) for f in w4.args]
        self.assertEqual(flags[flags.index("-c") + 1], "8")


class ClientConcurrencyTests(unittest.TestCase):
    """`client_concurrency`: what the load generator offered, per row.

    Findings 52. The rows do not agree about concurrency and their throughput
    shares one column, so a qps read across rows without this compares two
    different loads. Both wrong conclusions in that entry were drawn from the
    published columns in one sitting.
    """

    def setUp(self):
        self.w = importlib.reload(workloads)

    def _of(self, wid: str) -> dict:
        w = next(x for x in self.w.table() if x.id == wid)
        return self.w.client_concurrency(w)

    def test_an_unpinned_flag_records_bfbs_default_not_none(self):
        """The row did offer a concurrency; `None` would read as unknown.
        W3 pins `-p 1` and leaves the threads and connections to bfb."""
        c = self._of("W3")
        self.assertEqual(c["client_threads"], self.w.BFB_DEFAULT_THREADS)
        self.assertEqual(c["client_threads"], 2)
        self.assertEqual(c["client_defaults"].split(), ["-t", "-c"])

    def test_a_pinned_flag_is_recorded_and_not_marked_default(self):
        c = self._of("W10-ef128")
        self.assertEqual(c["client_parallel"], 8)
        self.assertNotIn("-p", c["client_defaults"].split())

    def test_the_pair_that_caused_the_misreading_differs(self):
        """W10's ladder ran at four times W6's, and the table prints both.
        W5, the quantized rows and W12 took W4's client on 2026-10-06; W10's
        ladder stays at 8."""
        self.assertEqual(self._of("W10-ef128")["client_parallel"], 8)
        for wid in ("W5", "W6", "W6-ef128", "W7", "W8", "W14-2bit", "W12-sel1",
                    "W12-sel10", "W12-sel10-ef128"):
            self.assertEqual(self._of(wid), self._of("W4"), wid)

    def test_open_loop_records_no_parallel(self):
        """bfb ignores `--parallel` under `--rps`, so a number would be fiction."""
        c = self._of("W4-sat90")
        self.assertIsNone(c["client_parallel"])
        self.assertEqual(c["client_threads"], 16)

    def test_single_query_row_is_one(self):
        self.assertEqual(self._of("W3")["client_parallel"], 1)

    def test_w4_records_all_three(self):
        c = self._of("W4")
        self.assertEqual((c["client_parallel"], c["client_threads"]), (64, 16))
        self.assertEqual(c["client_connections"], self.w.W4_CONNS)
        self.assertEqual(c["client_defaults"], "")

    def test_every_search_row_records_a_concurrency(self):
        """A qps with no recorded load is the state this fix exists to end."""
        for w in self.w.table():
            if w.upload_only:
                continue
            c = self.w.client_concurrency(w)
            with self.subTest(row=w.id):
                self.assertIsNotNone(c["client_threads"])
                self.assertIsNotNone(c["client_connections"])
                if self.w.load_mode_of(w) is not self.w.LoadMode.open_loop:
                    self.assertIsNotNone(c["client_parallel"])

    def test_long_flag_spellings_are_read(self):
        w = self.w.Workload("X", "x", ["--parallel", "9", "--threads", "3",
                                       "--connections", "4", "--search"])
        c = self.w.client_concurrency(w)
        self.assertEqual((c["client_parallel"], c["client_threads"],
                          c["client_connections"]), (9, 3, 4))
        self.assertEqual(c["client_defaults"], "")

    def test_a_row_reaching_rows_json_carries_it(self):
        """The field has to survive `Result`, not merely exist in the helper."""
        from dataclasses import asdict
        r = self.w.Result("W3", self.w.Status.ok, 1, 0, 0, "", 1.0, 1.0, "",
                          **self.w.client_concurrency(
                              next(x for x in self.w.table() if x.id == "W3")))
        d = asdict(r)
        self.assertEqual(d["client_parallel"], 1)
        self.assertIn("-t", d["client_defaults"])


class NightrunTests(unittest.TestCase):
    """`nightrun.py`: what an unattended night adds around `fullrun.py`."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "bench/results").mkdir(parents=True)
        import nightrun
        self.n = importlib.reload(nightrun)
        # What this host has fetched and built is not what these tests are about.
        cm = fullrun_patch(unwritable_or_unreadable=lambda *_a: None)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        cm = workloads_patch(check_bfb_pin=lambda: None)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_print_ref_resolves_as_the_run_does(self):
        """`--print-ref` asked `auto` directly, so a BM25 night printed a
        refusal for a reference its run never takes."""
        asked = []

        def resolve(arg, labels, cfg):
            asked.append((arg, cfg.dataset, cfg.perf_set, cfg.segment_policy))
            return 1234.0

        with fullrun_patch(resolve_rps_reference=resolve), \
                mock.patch.dict(os.environ, {"RPS_REFERENCE": ""}):
            self.assertIsNone(self.n.run_reference("sift1m", ["sm-a-1201", "qd-a-1201"], True))
            self.assertIsNone(self.n.run_reference("scifact", ["sm-a-1201", "qd-a-1201"]))
            self.assertEqual(asked, [])
            self.assertEqual(self.n.run_reference("sift1m", ["sm-a-1201", "qd-a-1201"]), 1234.0)
            self.assertEqual(asked, [("auto", "sift1m", "default", "equal-work")])
            os.environ["RPS_REFERENCE"] = "3000"
            self.n.run_reference("scifact", ["sm-a-1201", "qd-a-1201"])
            self.assertEqual(asked[-1][0], "3000")

    def test_dirty_names_code_changes_and_counts_documents_apart(self):
        """1012's sift1m logged `dirty=5`: the chain's own comparison pages,
        indistinguishable from an uncommitted engine change."""
        self.assertEqual(self.n.dirty_summary(""), "dirty=0")
        got = self.n.dirty_summary(" M docs/comparison-quora.md\n M docs/index.html\n")
        self.assertEqual(got, "dirty=0, 2 document(s) modified "
                              "(docs/comparison-quora.md, docs/index.html)")
        got = self.n.dirty_summary(" M src/text/index.zig\n M README.md\n")
        self.assertTrue(got.startswith("dirty=1 (src/text/index.zig)"), got)

    def test_dirty_does_not_count_untracked_output_as_code(self):
        """1102 logged `dirty=1 (conformance/differ-both/)` on every night: a
        directory of text-differ JSON, not a change to anything built."""
        got = self.n.dirty_summary("?? conformance/differ-both/fiqa-k1.2-b0.75.json\n")
        self.assertEqual(got, "dirty=0, 1 untracked non-source file(s) "
                              "(conformance/differ-both/fiqa-k1.2-b0.75.json)")
        # An untracked source file is still code, and so is a tracked change
        # under a code path whatever its suffix.
        self.assertTrue(self.n.dirty_summary("?? src/new.zig\n").startswith("dirty=1"))
        self.assertTrue(self.n.dirty_summary(
            " M conformance/fixtures/a.json\n").startswith("dirty=1"))

    def test_dirty_reads_the_first_status_line_whole(self):
        """`git()` stripped the output, so the first ` M src/...` lost its
        leading column and read as the document `rc/...`."""
        def run(*a):
            subprocess.run(["git", *a], cwd=self.root, check=True, capture_output=True)
        run("init", "-q")
        (self.root / "src").mkdir()
        (self.root / "src/a.zig").write_text("a")
        run("add", ".")
        run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a")
        (self.root / "src/a.zig").write_text("b")
        got = self.n.dirty_summary(self.n.git(["status", "--short"], self.root))
        self.assertEqual(got, "dirty=1 (src/a.zig)")

    def test_labels_are_stamped_with_the_date(self):
        self.assertEqual(self.n.labels("2026-09-23", "sift1m"),
                         ("sm-sift-perf-0923", "qd-sift-perf-0923"))
        self.assertEqual(self.n.labels("2026-10-01", "dbpedia-openai-1m"),
                         ("sm-dbp1m-perf-1001", "qd-dbp1m-perf-1001"))
        self.assertEqual(self.n.family("glove-100"), "glove-100-perf")
        # A features-only night is its own family and directory, so it is
        # never a full night's previous pair nor shares its log.
        self.assertEqual(self.n.labels("2026-12-13", "sift1m", features_only=True),
                         ("sm-sift-feat-1213", "qd-sift-feat-1213"))
        self.assertEqual(self.n.family("glove-100", features_only=True), "glove-100-feat")
        self.assertEqual(self.n.night_dir(Path("/r"), "2026-12-13", "sift1m", True).name,
                         "night-20261213-sift1m-features")

    def test_a_date_that_would_mislabel_the_night_is_refused(self):
        """`labels` slices the string: `2026-12-8` made `sm-sift-perf-128`."""
        for bad in ("2026-12-8", "20261208", "2026-13-01"):
            with self.assertRaises(SystemExit, msg=bad), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.n.main([bad, "sift1m"], root=self.root)
            self.assertIn("YYYY-MM-DD", err.getvalue())

    def _analyse(self, night, stream_lines, rc=0):
        def run(cmd, stdout=None, **_k):
            stdout.write("".join(json.dumps(e) + "\n" for e in stream_lines))
            return mock.Mock(returncode=rc)
        logged = []
        with mock.patch.object(self.n.shutil, "which", return_value="/x/claude"), \
                mock.patch.object(self.n.subprocess, "run", run):
            self.n.analyse(self.root, night, "sift1m", "sm", "qd", None, logged.append)
        return logged

    def test_a_failed_analysis_redo_keeps_the_analysis_there(self):
        night = self.root / "bench/results/night-20261112-sift1m"
        night.mkdir(parents=True)
        (night / "analysis.md").write_text("the first analysis\n")
        logged = self._analyse(night, [{"type": "error"}], rc=1)
        self.assertEqual((night / "analysis.md").read_text(), "the first analysis\n")
        self.assertIn("left as it was", logged[-1])
        (night / "night.log").write_text("")
        with mock.patch.object(self.n, "analyse", return_value=False):
            self.assertEqual(self.n.main(["--analysis-only", "2026-11-12", "sift1m"],
                                         root=self.root), 1)
        self._analyse(night, [{"type": "result", "result": "the redo\n"}])
        self.assertEqual((night / "analysis.md").read_text(), "the redo\n")
        self.assertEqual(sorted(p.name for p in night.glob("*.tmp")), [])

    def test_a_hung_analysis_is_killed_and_logged(self):
        """`claude` ran with no timeout: a hang blocked every chained corpus."""
        night = self.root / "bench/results/night-20261112-sift1m"
        night.mkdir(parents=True)
        seen = {}

        def run(cmd, stdout=None, timeout=None, **_k):
            seen["timeout"] = timeout
            stdout.write(json.dumps({"type": "result", "result": "partial\n"}) + "\n")
            raise subprocess.TimeoutExpired(cmd, timeout)

        logged = []
        with mock.patch.object(self.n.shutil, "which", return_value="/x/claude"), \
                mock.patch.object(self.n.subprocess, "run", run):
            self.n.analyse(self.root, night, "sift1m", "sm", "qd", None, logged.append)
        self.assertEqual(seen["timeout"], self.n.ANALYSIS_TIMEOUT_S)
        self.assertGreaterEqual(self.n.ANALYSIS_TIMEOUT_S, 3600)
        self.assertTrue(any("timed out" in m for m in logged))
        self.assertEqual((night / "analysis.md").read_text(), "partial\n")

    def test_a_second_run_of_one_night_refuses_rather_than_sharing_a_log(self):
        """A failed launch's analysis was still running when its directory was
        removed and a second launch recreated it, so a stray "analysis exited 0"
        from the dead run landed in the middle of the live one's log."""
        night = self.root / "bench/results/night-20260923-sift1m"
        night.mkdir(parents=True)
        (night / "night.log").write_text("2026-09-23 03:51:37 night run starting\n")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = self.n.main(["2026-09-23", "sift1m"], root=self.root)
        self.assertEqual(rc, self.n.EXIT_LOG_EXISTS)
        self.assertIn("exists", err.getvalue())
        self.assertEqual((night / "night.log").read_text().count("\n"), 1)

    def test_analysis_only_redoes_the_analysis_and_measures_nothing(self):
        """1113's h-and-m analysis died on a network error after the night's
        226 minutes; the only way to redo it was by hand."""
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = self.n.main(["--analysis-only", "2026-11-12", "sift1m"], root=self.root)
        self.assertEqual(rc, self.n.EXIT_NO_NIGHT)
        self.assertIn("already ran", err.getvalue())
        night = self.n.night_dir(self.root, "2026-11-12", "sift1m")
        self.assertFalse(night.exists())

        night.mkdir(parents=True)
        (night / "night.log").write_text("2026-11-12 22:00:43 night run starting\n")
        seen = []
        with mock.patch.object(self.n, "analyse",
                               lambda root, night, *rest: seen.append((night, rest[:3])) or True), \
                mock.patch.object(self.n.subprocess, "run",
                                  side_effect=AssertionError("nothing is run")):
            rc = self.n.main(["--analysis-only", "2026-11-12", "sift1m"], root=self.root)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [(night, ("sift1m", "sm-sift-perf-1112", "qd-sift-perf-1112"))])
        text = (night / "night.log").read_text()
        self.assertTrue(text.startswith("2026-11-12 22:00:43 night run starting\n"))
        self.assertIn("analysis redone", text)

    def test_two_datasets_on_one_night_get_a_directory_each(self):
        """2026-09-27's laion-small-clip run found that morning's dbpedia
        night in `night-20260927` and refused to start."""
        taken = self.n.night_dir(self.root, "2026-09-27", "dbpedia-openai-1m")
        taken.mkdir(parents=True)
        (taken / "night.log").write_text("2026-09-26 23:00:13 night run starting\n")
        other = self.n.night_dir(self.root, "2026-09-27", "laion-small-clip")
        self.assertNotEqual(taken, other)
        self.assertEqual(other.name, "night-20260927-laion-small-clip")
        with mock.patch.dict(os.environ, {"QDRANT_BINARY": str(self.root / "absent")}), \
                contextlib.redirect_stderr(io.StringIO()):
            rc = self.n.main(["2026-09-27", "laion-small-clip"], root=self.root)
        # Past the one-run-per-directory check, to the next refusal.
        self.assertEqual(rc, self.n.EXIT_NO_QDRANT)
        self.assertEqual((taken / "night.log").read_text().count("\n"), 1)

    def test_no_qdrant_binary_stops_before_anything_runs(self):
        """And before the night's directory is taken: the corrected relaunch
        was refused by the log this one had left."""
        for _ in range(2):
            with mock.patch.dict(os.environ, {"QDRANT_BINARY": str(self.root / "absent")}), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                rc = self.n.main(["2026-09-23", "sift1m"], root=self.root)
            self.assertEqual(rc, self.n.EXIT_NO_QDRANT)
            self.assertIn("set QDRANT_BINARY", err.getvalue())
        self.assertEqual(list((self.root / "bench/results").iterdir()), [])

    def test_the_run_keeps_a_copy_of_its_report(self):
        """A later re-render of the same pair writes the same file name, and
        on 2026-09-23 one replaced the run's own render."""
        results = self.root / "bench/results"
        page = results / "report-sift1m-sm-a-vs-qd-a-2026-09-23-0230.html"
        page.write_text("the run's render")
        night = results / "night-20260923-sift1m"
        night.mkdir()
        got = self.n.keep_report(self.root, night, "sift1m", "sm-a", "qd-a",
                                 self.n.Log(night / "night.log"))
        self.assertEqual(got, page)
        page.write_text("a later re-render")
        self.assertEqual((night / page.name).read_text(), "the run's render")
        self.assertEqual((night / "report.path").read_text().strip(), str(page))

    def test_no_report_is_recorded_as_none(self):
        night = self.root / "bench/results/night-20260923-sift1m"
        night.mkdir()
        self.assertIsNone(self.n.keep_report(self.root, night, "sift1m", "sm-a", "qd-a",
                                             self.n.Log(night / "night.log")))
        self.assertEqual((night / "report.path").read_text().strip(), "none")

    def test_the_provenance_line_says_when_the_binary_predates_its_commit(self):
        repo = self.root / "qdrant"
        (repo / "target/release").mkdir(parents=True)
        binary = repo / "target/release/qdrant"
        binary.write_bytes(b"\x7fELF")
        os.utime(binary, (1_000_000_000, 1_000_000_000))   # 2001, before any commit
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        for cmd in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
            subprocess.run(["git", *cmd], cwd=repo, env=env, check=True)
        line = self.n.qdrant_provenance(binary)
        self.assertIn("BINARY PREDATES THIS COMMIT", line)
        self.assertIn("sha256=", line)
        os.utime(binary)   # now: built after the commit
        self.assertNotIn("PREDATES", self.n.qdrant_provenance(binary))

    def test_the_analysis_is_the_longest_message_not_the_last(self):
        """0927's last message was a one-line reply to a late notification,
        and `--output-format text` kept only that."""
        import json as js
        report = "# Night run\n\n" + "a finding\n" * 200
        stream = "\n".join(js.dumps(e) for e in [
            {"type": "system", "subtype": "init"},
            {"type": "assistant", "message": {"content": [
                {"type": "text", "text": "Reading the logs."},
                {"type": "tool_use", "name": "Read", "input": {}}]}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": report}]}},
            {"type": "assistant", "message": {"content": [
                {"type": "text", "text": "That notification adds nothing."}]}},
            {"type": "result", "result": "That notification adds nothing."}])
        self.assertEqual(self.n.analysis_text(stream + "\nnot json\n"), report)
        self.assertEqual(self.n.analysis_text(""), "")

    def test_the_provenance_line_says_why_a_copy_has_no_commit(self):
        """0927's binary was a copy under ~/.cache, and the line read `commit=?`."""
        (self.root / "cache").mkdir()
        binary = self.root / "cache/qdrant"
        binary.write_bytes(b"\x7fELF")
        self.assertIn("commit=not in a git tree; fullrun reads it from the server banner",
                      self.n.qdrant_provenance(binary))
        # And after the run, the build the banner named, from run.json.
        meta = self.root / "run.json"
        meta.write_text(json.dumps({"qdrant": {"commit": "878843e6",
                                                "commit_source": "server banner"}}))
        self.assertEqual(self.n.qdrant_build_recorded(meta),
                         "qdrant build 878843e6 (server banner, run.json)")
        meta.write_text(json.dumps({"qdrant": {}}))
        self.assertIsNone(self.n.qdrant_build_recorded(meta))

    def test_the_provenance_line_names_a_sidecar_commit_as_a_sidecar(self):
        """1102's copy had a sidecar, and night.log said both "not in a git
        tree; fullrun reads it from the server banner" and "(checkout,
        run.json)": neither was where the commit came from."""
        (self.root / "cache").mkdir()
        binary = self.root / "cache/qdrant-dev-e5fa1f3ce"
        binary.write_bytes(b"\x7fELF")
        (self.root / "cache/qdrant-dev-e5fa1f3ce.json").write_text(
            '{"cargo_profile": "release", "commit": "e5fa1f3ce"}')
        line = self.n.qdrant_provenance(binary)
        self.assertIn("commit=e5fa1f3ce (sidecar qdrant-dev-e5fa1f3ce.json)", line)
        self.assertNotIn("server banner", line)
        meta = self.root / "run.json"
        meta.write_text(json.dumps({"qdrant": {
            "commit": "e5fa1f3ce", "commit_source": "sidecar qdrant-dev-e5fa1f3ce.json"}}))
        self.assertEqual(self.n.qdrant_build_recorded(meta),
                         "qdrant build e5fa1f3ce (sidecar qdrant-dev-e5fa1f3ce.json, run.json)")
        self.assertIsNone(self.n.qdrant_build_recorded(self.root / "absent.json"))

    def test_a_night_fullrun_would_refuse_leaves_no_directory(self):
        """The directory was made first, so the night was analysed with
        nothing measured and the corrected relaunch found its name taken."""
        cases = [({"OVERSAMPLING_POLICY": "matchd"}, [], "matchd"),
                 ({"REPS": "three"}, [], "three"),
                 ({"REPS": "0"}, [], "--reps must be positive"),
                 ({"RPS_REFERENCE": "fast"}, [], "$RPS_REFERENCE"),
                 ({}, ["--features-only"], "$FEATURES names no table")]
        for env, flags, why in cases:
            with self.subTest(env=env, flags=flags), mock.patch.dict(os.environ, env), \
                    workloads_patch(FEATURES=()), \
                    mock.patch.object(self.n.subprocess, "run",
                                      side_effect=AssertionError("nothing is run")), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                rc = self.n.main([*flags, "2026-09-23", "sift1m"], root=self.root)
                self.assertEqual(rc, self.n.EXIT_REFUSED)
                self.assertIn(why, err.getvalue())
            self.assertEqual(list((self.root / "bench/results").iterdir()), [])

    def test_a_night_without_its_corpus_or_its_bfb_leaves_no_directory(self):
        """`fullrun.py` checks both in a second, after the night had taken its
        name: the relaunch with the right `$BFB` was refused."""
        binary = self.root / "qdrant"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        seen = []

        def unreadable(plan, args, dataset, measured):
            seen.append((dataset, measured))
            return "/data/base.fbin is missing"
        for patch, why in ((workloads_patch(check_bfb_pin=lambda: "bfb is off the pin"), "off the pin"),
                           (fullrun_patch(unwritable_or_unreadable=unreadable), "is missing")):
            with self.subTest(why=why), patch, \
                    mock.patch.dict(os.environ, {"QDRANT_BINARY": str(binary)}), \
                    mock.patch.object(self.n.engines, "run_child",
                                      side_effect=AssertionError("nothing is run")), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                rc = self.n.main(["2026-09-23", "sift1m"], root=self.root)
                self.assertEqual(rc, self.n.EXIT_REFUSED)
                self.assertIn(why, err.getvalue())
            self.assertEqual([p.name for p in (self.root / "bench/results").iterdir()], [])
        self.assertEqual(seen, [("sift1m", ["strawmann", "qdrant"])])

    def test_a_mistyped_corpus_is_refused_and_not_answered_with_no_pair(self):
        for flags in ([], ["--print-prev"], ["--print-ref"]):
            with self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.n.main([*flags, "2026-09-23", "sift1n"], root=self.root)
            self.assertIn("sift1n", err.getvalue())

    def test_a_run_that_measured_nothing_is_not_analysed(self):
        (self.root / "bench/harness").mkdir(parents=True)
        (self.root / "bench/harness/fullrun.py").write_text("raise SystemExit(1)\n")
        binary = self.root / "qdrant"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        with mock.patch.dict(os.environ, {"QDRANT_BINARY": str(binary)}), \
                fullrun_patch(previous_pair=lambda labels: None), \
                mock.patch.object(self.n, "analyse",
                                  side_effect=AssertionError("nothing to analyse")):
            self.assertEqual(self.n.main(["2026-09-24", "sift1m"], root=self.root), 1)
        log = (self.n.night_dir(self.root, "2026-09-24", "sift1m") / "night.log").read_text()
        self.assertIn("analysis skipped", log)

    def test_a_whole_night_end_to_end_with_a_stub_fullrun(self):
        """Every step once, in order, from a temp tree: provenance, the one
        `fullrun.py` call and its flags, the report copy, the closing line."""
        results = self.root / "bench/results"
        (self.root / "bench/harness").mkdir(parents=True, exist_ok=True)
        (self.root / "bench/harness/fullrun.py").write_text(
            "import sys, pathlib\n"
            "a = sys.argv\n"
            "sm, qd = a[a.index('--strawmann-label') + 1], a[a.index('--qdrant-label') + 1]\n"
            "pathlib.Path('bench/results/report-sift1m-' + sm + '-vs-' + qd + "
            "'-2026-09-24-0230.html').write_text('page')\n"
            "d = pathlib.Path('bench/results') / (sm + '-rep1')\n"
            "d.mkdir(); (d / 'rows.json').write_text('[]')\n"
            "print('args', ' '.join(a[1:]))\n")
        binary = self.root / "qdrant"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        env = {"QDRANT_BINARY": str(binary), "HOME": str(self.root)}   # no claude here
        with mock.patch.dict(os.environ, env), \
                fullrun_patch(previous_pair=lambda labels: None):
            rc = self.n.main(["2026-09-24", "sift1m"], root=self.root)
        self.assertEqual(rc, 0)
        night = results / "night-20260924-sift1m"
        log = (night / "night.log").read_text()
        for line in ("labels sm-sift-perf-0924 / qd-sift-perf-0924", "qdrant binary",
                     "no previous sift-perf pair", "fullrun.py exited 0",
                     "report copied", "no claude on PATH", "ALL_DONE"):
            self.assertIn(line, log)
        out = (night / "fullrun.out").read_text()
        self.assertIn("--segment-policy equal-work --oversampling-policy defaults --perf", out)
        self.assertIn("--wait-for-gate 120", out)
        self.assertIn("oversampling defaults", log)
        # The command as run, so the analysis need not rebuild it from source.
        self.assertRegex(log, r"command: \S+ bench/harness/fullrun\.py .*"
                              r"--oversampling-policy defaults --perf .*"
                              r"--strawmann-label sm-sift-perf-0924 --qdrant-label qd-sift-perf-0924\n")
        # The reference is `fullrun`'s `auto`, not a number decided here.
        self.assertNotIn("--rps-reference", out)
        self.assertTrue((night / "report-sift1m-sm-sift-perf-0924-vs-qd-sift-perf-0924-"
                                  "2026-09-24-0230.html").exists())
        # The quantized experiment is chosen per night, from the environment
        # the timer sets, and forwarded as the flag rather than assumed.
        with mock.patch.dict(os.environ, {**env, "OVERSAMPLING_POLICY": "matched"}), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["2026-09-25", "sift1m"], root=self.root), 0)
        night = results / "night-20260925-sift1m"
        self.assertIn("--oversampling-policy matched", (night / "fullrun.out").read_text())
        self.assertIn("oversampling matched", (night / "night.log").read_text())
        # An explicit reference is forwarded, and logged as one.
        with mock.patch.dict(os.environ, {**env, "RPS_REFERENCE": "3230"}), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["2026-09-26", "sift1m"], root=self.root), 0)
        night = results / "night-20260926-sift1m"
        self.assertIn("--rps-reference 3230", (night / "fullrun.out").read_text())
        self.assertIn("rps reference: 3230 q/s, from $RPS_REFERENCE", (night / "night.log").read_text())
        # `none` is said as what it means, not as a rate.
        with mock.patch.dict(os.environ, {**env, "RPS_REFERENCE": "none"}), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["2026-09-27", "sift1m"], root=self.root), 0)
        log = (self.n.night_dir(self.root, "2026-09-27", "sift1m") / "night.log").read_text()
        self.assertIn("rps reference: none, from $RPS_REFERENCE: each engine", log)
        self.assertNotIn("none q/s", log)
        # A text corpus has no open-loop row, so no reference to find or miss.
        with mock.patch.dict(os.environ, env), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.n.main(["2026-09-28", "scifact"], root=self.root)
        log = (self.n.night_dir(self.root, "2026-09-28", "scifact") / "night.log").read_text()
        self.assertIn("rps reference: none needed, scifact's table has no open-loop row", log)
        self.assertNotIn("each engine uses its own saturation", log)
        # A features-only night forwards the flag, under its own labels.
        with mock.patch.dict(os.environ, env), workloads_patch(FEATURES=("sparse",)), \
                fullrun_patch(previous_pair=lambda labels: None):
            self.assertEqual(self.n.main(["--features-only", "2026-09-29", "sift1m"],
                                         root=self.root), 0)
        night = self.n.night_dir(self.root, "2026-09-29", "sift1m", features_only=True)
        out = (night / "fullrun.out").read_text()
        self.assertIn("--qdrant-label qd-sift-feat-0929 --features-only", out)


class OversamplingPolicyTests(unittest.TestCase):
    """The two quantized experiments, and the refusal that keeps them apart.

    Qdrant's SQ8 rescore pool is `limit`-sized and strawmANN's is
    `max(asked, ef)`, so §7.4 refuses the quantized rows a ratio at defaults.
    Findings 42 measured that the gap is the pool and nothing else, and that
    `oversampling 2` closes it. Tuning the knob is a different experiment from
    the default one, so both exist and neither may be ratioed against the other.
    """

    def setUp(self):
        self.w = importlib.reload(workloads)
        self.addCleanup(os.environ.pop, "OVERSAMPLING_POLICY", None)

    def _over(self, policy: str) -> dict:
        self.w.use_oversampling_policy(policy)
        return {x.id: self.w.quant_of(x)["quantization_oversampling"]
                for x in self.w.table()}

    def test_defaults_leaves_every_engine_on_its_own_pool(self):
        o = self._over("defaults")
        self.assertIsNone(o["W6"])
        self.assertIsNone(o["W8"])
        self.assertIsNone(o["W6-ef128"])

    def test_matched_asks_the_quantized_search_rows_for_two(self):
        o = self._over("matched")
        self.assertEqual(o["W6"], float(self.w.MATCHED_OVERSAMPLING))
        self.assertEqual(o["W8"], float(self.w.MATCHED_OVERSAMPLING))
        self.assertEqual(o["W6-ef128"], float(self.w.MATCHED_OVERSAMPLING))

    def test_a_row_that_names_its_own_is_left_alone(self):
        """W7 sends 4 because binary is inert without it; the policy must not
        overwrite a row's own choice, or it changes two things at once."""
        self.assertEqual(self._over("matched")["W7"], 4.0)
        self.assertEqual(self._over("defaults")["W7"], 4.0)

    def test_the_fp32_rows_are_untouched(self):
        """It is a quantized experiment, so W3, W4 and the W10 ladder must read
        identically under both policies or the run is measuring two changes."""
        d, m = self._over("defaults"), self._over("matched")
        for wid in ("W3", "W4", "W10-ef128", "W10-ef512", "W9", "W13"):
            with self.subTest(row=wid):
                self.assertIsNone(d[wid])
                self.assertIsNone(m[wid])

    def test_upload_rows_never_carry_a_search_flag(self):
        m = self._over("matched")
        for wid in ("W6-upload", "W7-upload", "W8-upload"):
            self.assertIsNone(m[wid], wid)

    def test_the_policy_is_stamped_and_therefore_hashed(self):
        self.w.use_oversampling_policy("matched")
        self.assertEqual(self.w.harness_stamp()["oversampling_policy"], "matched")
        self.assertIn("oversampling_policy", self.w.STAMP_KEYS)

    def test_two_policies_do_not_share_a_stamp_hash(self):
        """The refusal that makes them two experiments rather than one table."""
        self.w.use_oversampling_policy("defaults")
        a = self.w.stamp_hash(self.w.harness_stamp())
        self.w.use_oversampling_policy("matched")
        self.assertNotEqual(a, self.w.stamp_hash(self.w.harness_stamp()))

    def test_a_stamp_from_before_the_policy_hashes_as_its_rows_were(self):
        """19b1761 added the key and every earlier run's rows stopped matching
        their own `run.json`: the 0921 and 0908 sift1m pages lost every ratio."""
        import hashlib
        self.w.use_oversampling_policy("defaults")
        stamp = self.w.harness_stamp()
        legacy = {k: v for k, v in stamp.items() if k != "oversampling_policy"}
        before = [k for k in self.w.STAMP_KEYS if k not in ("oversampling_policy", "features")]
        as_measured = hashlib.sha256(json.dumps({k: legacy.get(k) for k in before},
                                                sort_keys=True, default=str)
                                     .encode()).hexdigest()[:12]
        self.assertEqual(self.w.stamp_hash(legacy), as_measured)
        # A run that records the policy is still a different harness from one
        # that predates it; only its absence is forgiven, and only for this key.
        self.assertNotEqual(self.w.stamp_hash(stamp), self.w.stamp_hash(legacy))
        no_settle = {k: v for k, v in legacy.items() if k != "engine_settle"}
        self.assertNotEqual(self.w.stamp_hash(no_settle), self.w.stamp_hash(legacy))

    def test_pool_gives_every_quantized_row_an_ef_sized_pool(self):
        """Qdrant rescores `limit x oversampling` candidates, strawmANN
        `max(asked, ef)`. At `ef / limit` the two are the same number, which
        `matched`'s 2 is not for any row, and binary's 4 is not either."""
        o = self._over("pool")
        for wid, ef in (("W6", 128), ("W6-ef32", 32), ("W6-ef64", 64),
                        ("W6-ef256", 256), ("W6-ef512", 512), ("W7", 128), ("W8", 128)):
            with self.subTest(row=wid):
                self.assertEqual(o[wid], ef / 10)
        # W7's own 4 is replaced, not appended beside: one flag, one value.
        w7 = {x.id: x for x in self.w.table()}["W7"]
        self.assertEqual([str(a) for a in w7.args].count("--quantization-oversampling"), 1)
        for wid in ("W3", "W4", "W10-ef128", "W9", "W6-upload", "W7-upload"):
            with self.subTest(row=wid):
                self.assertIsNone(o[wid])
        self.assertEqual(self.w.pool_oversampling(5, 10), 1.0)   # never below 1

    def test_pool_is_its_own_experiment(self):
        self.w.use_oversampling_policy("matched")
        m = self.w.stamp_hash(self.w.harness_stamp())
        self.w.use_oversampling_policy("pool")
        self.assertEqual(self.w.harness_stamp()["oversampling_policy"], "pool")
        self.assertNotEqual(m, self.w.stamp_hash(self.w.harness_stamp()))

    def test_it_survives_the_subprocess_boundary(self):
        """`fullrun.py` binds it once and each arm is a separate process."""
        self.w.use_oversampling_policy("matched")
        self.assertEqual(os.environ["OVERSAMPLING_POLICY"], "matched")
        reloaded = importlib.reload(workloads)
        self.assertIs(reloaded.OVERSAMPLING_POLICY,
                      reloaded.OversamplingPolicy.matched)


class VisitedSetProvenanceTests(unittest.TestCase):
    """Which visited set served a row, recorded rather than inferred.

    `-Dvisited` makes §11's open question 3 measurable, and the measurement is
    worthless if a row does not say which arm produced it: the two binaries
    answer identically, so nothing else in the record distinguishes them.
    """

    def setUp(self):
        self.w = importlib.reload(workloads)

    def test_the_arm_reaches_the_row(self):
        ident = self.w.build_identity(
            {"strawmann": {"commit": "abc123", "binary_sha256": "d00d",
                           "optimize": "ReleaseFast", "visited_set": "bitmap"},
             "isa_build": "native", "gate": "pass", "profile": "as-deployed"})
        self.assertEqual(ident["visited_set"], "bitmap")
        self.assertIn("visited_set", self.w.BUILD_KEYS)

    def test_a_qdrant_row_says_nothing_about_it(self):
        """Qdrant has no such knob, so `None` is the honest value."""
        ident = self.w.build_identity(
            {"qdrant": {"version": "1.19.2-dev", "binary_sha256": "beef"},
             "gate": "pass"})
        self.assertIsNone(ident["visited_set"])

    def test_two_arms_are_a_mixed_build(self):
        """The refusal this exists for: one label, rows from both binaries."""
        import compare
        rows = {"W3": {"engine_build": "abc", "engine_binary": "d0",
                       "isa_build": "native", "optimize": "ReleaseFast",
                       "profile": "as-deployed", "visited_set": "generation"},
                "W4": {"engine_build": "abc", "engine_binary": "d0",
                       "isa_build": "native", "optimize": "ReleaseFast",
                       "profile": "as-deployed", "visited_set": "bitmap"}}
        self.assertEqual(len(compare.build_identities(rows)), 2)
