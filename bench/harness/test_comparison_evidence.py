#!/usr/bin/env python3
"""Tests for comparison evidence."""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib
import io
import json
import os
import re
import tempfile
import typing
import unittest
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    CONF_T3,
    Fixture,
    _reload,
    _row,
    good_stamp,
    repoint_fullrun,
)


class MixedBuildTests(unittest.TestCase):
    """`rows.json` merges in place, so a subset re-run on a rebuilt binary
    leaves a file describing two builds. The check for that keyed on the
    repository commit, and a run long enough to outlast a commit to the tree
    (to the harness, or to the docs) has two commit labels and one binary."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))
        self.c = self.m["compare"]

    def tearDown(self):
        self.tmp.cleanup()

    def _rows(self, *specs):
        return {f"W{i}": {"id": f"W{i}", "engine_build": b, "engine_binary": s,
                          "isa_build": "native", "optimize": "ReleaseFast",
                          "profile": "as-deployed"}
                for i, (b, s) in enumerate(specs)}

    def test_a_commit_label_is_not_a_rebuilt_binary(self):
        rows = self._rows(("aaaa", "sha1"), ("bbbb", "sha1"))
        self.assertEqual(self.c.mixed_build_reasons("l", rows), [])
        drift = self.c.commit_drift("l", rows)
        self.assertIn("2 repository commits", drift)
        self.assertIn("one binary served every row", drift)

    def test_a_different_binary_is_still_refused(self):
        rows = self._rows(("aaaa", "sha1"), ("bbbb", "sha2"))
        why = self.c.mixed_build_reasons("l", rows)
        self.assertTrue(why)
        self.assertIn("2 different builds", why[0])
        self.assertEqual(self.c.commit_drift("l", rows), "")

    def test_an_unknown_binary_is_not_a_match(self):
        """Two rows with no sha256 cannot show they came from one build, and
        unknown must not read as equal."""
        rows = self._rows(("aaaa", None), ("bbbb", None))
        self.assertTrue(self.c.mixed_build_reasons("l", rows))

    def test_a_differing_isa_is_refused_even_on_one_binary(self):
        rows = self._rows(("aaaa", "sha1"), ("bbbb", "sha1"))
        rows["W1"]["isa_build"] = "avx2"
        self.assertTrue(self.c.mixed_build_reasons("l", rows))
        self.assertEqual(self.c.commit_drift("l", rows), "")

    def test_one_build_says_nothing(self):
        rows = self._rows(("aaaa", "sha1"), ("aaaa", "sha1"))
        self.assertEqual(self.c.mixed_build_reasons("l", rows), [])
        self.assertEqual(self.c.commit_drift("l", rows), "")

class RetentionTests(unittest.TestCase):
    """`fullrun.prunable`: what a run is allowed to delete from bench/results.

    The rule exists because nothing pruned that directory. It has four
    protections because a bare age rule already cost this project a document:
    `sm-dbp100k`/`qd-dbp100k` were deleted and
    `docs/comparison-dbpedia-openai-100K-1536-angular.md` can no longer be
    generated from anything.
    """

    OLD = 1_600_000_000.0  # any fixed epoch; `now` is passed explicitly

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "docs/reports").mkdir(parents=True)
        (self.root / "README.md").write_text("front page\n")
        self.results = self.root / "bench/results"
        self.results.mkdir(parents=True)
        self.fr = importlib.import_module("fullrun")
        # Spans and folding, not the row set: each basis priced as it ran.
        repoint_fullrun(self, ROOT=self.root, RESULTS=self.results,
                        planned_rows=lambda *_: None)

    def tearDown(self):
        self.tmp.cleanup()

    def _label(self, name, *, age_days=400, files=("rows.json",)):
        d = self.results / name
        d.mkdir(parents=True, exist_ok=True)
        when = self.OLD - age_days * 86400
        for f in files:
            (d / f).write_text("{}")
            os.utime(d / f, (when, when))
        os.utime(d, (when, when))
        return d

    def _prunable(self, **kw):
        return [p.name for p in self.fr.prunable(now=self.OLD, **kw)]

    def test_fresh_directory_with_old_contents_protects_the_pair(self):
        self._label("qd-restored")
        revived = self._label("sm-restored-rep1")
        os.utime(revived, (self.OLD, self.OLD))
        self.assertEqual(self._prunable(), [])

    def test_an_old_uncited_label_is_disposable(self):
        self._label("exp-w9-cached")
        self.assertEqual(self._prunable(), ["exp-w9-cached"])

    def test_a_label_a_document_names_is_kept(self):
        self._label("sm-sift-perf")
        (self.root / "docs/backlog.md").write_text(
            "the run at `sm-sift-perf` is where this was measured\n")
        self.assertEqual(self._prunable(), [])

    def test_a_glob_citation_keeps_every_label_it_matches(self):
        """The 1130 night deleted the nine `ab-1116-*` directories that
        docs/backlog.md cites by glob, because no member was named in full."""
        self._label("ab-1116-walk-w12-dbpedia")
        self._label("ab-1116-scan-w12-laion")
        self._label("ab-1015-x")
        (self.root / "docs/backlog.md").write_text(
            "The A/Bs (`bench/results/ab-1116-*`): walk kept\n")
        self.assertEqual(self._prunable(), ["ab-1015-x"])

    def test_citing_one_arm_keeps_the_other(self):
        """The dbp100k lesson: compare.py needs both sides or the block it
        backs can never be regenerated."""
        self._label("sm-dbp100k")
        self._label("qd-dbp100k")
        (self.root / "docs/backlog.md").write_text("see `sm-dbp100k`\n")
        self.assertEqual(self._prunable(), [])

    def test_a_committed_report_page_cites_its_labels_by_filename(self):
        self._label("sm-sift-perf-rel-0903")
        self._label("qd-sift-perf-rel-0903")
        (self.root / "docs/reports"
         / "report-sift1m-sm-sift-perf-rel-0903-vs-qd-sift-perf-rel-0903-2026-09-03-1652.html"
         ).write_text("<html>")
        self.assertEqual(self._prunable(), [])

    def test_a_hand_written_note_is_not_regenerable_so_the_label_stays(self):
        self._label("night-20260903", files=("rows.json", "analysis.md"))
        self.assertEqual(self._prunable(), [])

    def test_a_lone_rendering_of_a_run_stays(self):
        self._label("archive-old", files=("report-sift1m-a-vs-b-2026-08-29.html",))
        self.assertEqual(self._prunable(), [])

    def test_a_recent_label_stays_however_uncited(self):
        self._label("run-yesterday", age_days=1)
        self.assertEqual(self._prunable(), [])

    def test_the_running_run_keeps_its_own_labels(self):
        self._label("sm-fresh")
        self.assertEqual(self._prunable(keep={"sm-fresh"}), [])
        self.assertEqual(self._prunable(), ["sm-fresh"])

    def test_a_fold_and_its_passes_go_or_stay_together(self):
        """1014 removed `sm-dbp1m-perf-0930-rep1` and `-rep2` and kept the
        fold and `-rep3`, which were newer by hours."""
        self._label("sm-x-rep1")
        self._label("sm-x-rep2")
        self._label("sm-x", age_days=1)
        self._label("sm-x-rep3", age_days=1)
        self._label("qd-x-rep1")
        self.assertEqual(self._prunable(), [])
        for name in ("sm-x", "sm-x-rep3"):
            self._label(name)
        self.assertEqual(self._prunable(),
                         ["qd-x-rep1", "sm-x", "sm-x-rep1", "sm-x-rep2", "sm-x-rep3"])

    def test_the_qdrant_log_is_kept_with_its_arm(self):
        """`qdrant-server.log` is rewritten at every start: each arm keeps its own."""
        native = self.results / "qdrant-server.log"
        self.assertIsNone(self.fr.keep_qdrant_log("qd-x-rep1", native))
        native.write_text("Version: 1.19.3-dev, build: d6d3bd35\n")
        # A container arm has no log: the file is an earlier native run's.
        self.assertIsNone(self.fr.keep_qdrant_log("qd-x-rep1", None))
        got = self.fr.keep_qdrant_log("qd-x-rep1", native)
        self.assertEqual(got, self.results / "qd-x-rep1/server.log")
        self.assertIn("d6d3bd35", got.read_text())

    def test_the_noise_floor_is_not_a_label(self):
        (self.results / "noise.json").write_text("{}")
        (self.results / "qdrant-server.log").write_text("x")
        os.utime(self.results / "noise.json", (self.OLD - 400 * 86400,) * 2)
        self.assertEqual(self._prunable(), [])
        self.assertTrue((self.results / "noise.json").is_file())

    def test_prune_removes_exactly_what_prunable_named(self):
        """Protected by citation rather than by age, so the assertion does not
        depend on how long the test takes to run."""
        self._label("exp-a")
        self._label("exp-b")
        self._label("sm-cited")
        (self.root / "docs/backlog.md").write_text("measured at `sm-cited`\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.fr.prune(retain_days=0)
        self.assertIn("exp-a", out.getvalue())
        left = sorted(q.name for q in self.results.iterdir())
        self.assertEqual(left, ["sm-cited"])


class EstimateTests(unittest.TestCase):
    """`fullrun.estimated_minutes`: the figure printed before the gate.

    It exists so the cost is on screen before the hours rather than discovered
    in the morning. The bug regression-tested here is the quiet half of that:
    folded labels were skipped outright, and `RetentionTests`' pruning removes
    the unfolded rep labels once they have been folded -- so on the measuring
    host every label of every corpus was folded, and this function answered
    `unknown` for all three, including in front of a nine-hour dbpedia run.
    """

    T0 = dt.datetime(2026, 9, 7, 7, 0, tzinfo=dt.UTC)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.results = self.root / "bench/results"
        self.results.mkdir(parents=True)
        self.fr = importlib.import_module("fullrun")
        # Spans and folding, not the row set: each basis priced as it ran.
        repoint_fullrun(self, ROOT=self.root, RESULTS=self.results,
                        planned_rows=lambda *_: None)

    def tearDown(self):
        self.tmp.cleanup()

    def _at(self, offset_s: float) -> str:
        return (self.T0 + dt.timedelta(seconds=offset_s)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _label(self, name, engine, *, each=10.0, n_rows=4, spans=None, row_gap=None,
               dataset="sift1m", passes_key=True):
        """One result directory, `n_rows` rows of `each` seconds.

        `spans` makes it a folded label of that many passes, each entry being
        seconds from the pass starting to its last row *starting* -- which is
        what `aggregate.pass_spans` records, so the estimator adds the last
        row's own duration back on. `None` leaves the label unfolded.
        """
        d = self.results / name
        d.mkdir(parents=True, exist_ok=True)
        gap = each if row_gap is None else row_gap
        rows = [{"id": f"W{i}", "wall_s": each, "when": self._at(i * gap)}
                for i in range(n_rows)]
        (d / "rows.json").write_text(json.dumps(rows))
        meta = {"label": name, "dataset": {"name": dataset}, engine: {"commit": "abc"},
                "started": self._at(0)}
        if spans is not None:
            meta["reps"] = len(spans)
            meta["rep_labels"] = [f"{name}-rep{i + 1}" for i in range(len(spans))]
            if passes_key:
                meta["passes"] = [{"label": f"{name}-rep{i + 1}", "started": self._at(0),
                                   "last_row": self._at(s)} for i, s in enumerate(spans)]
        (d / "run.json").write_text(json.dumps(meta))
        return d

    def test_a_folded_label_is_a_basis(self):
        """The regression. strawmANN: 40 s of rows per pass, fastest pass 50 s
        to its last row +10 s for that row = 60 s, so 1.5x. Qdrant: 80 s of
        rows, fastest 120+20 = 140 s, so 1.75x. A pass is one arm of each."""
        self._label("sm-x", "strawmann", spans=[50, 70, 90])
        self._label("qd-x", "qdrant", each=20.0, spans=[120, 160])
        got = self.fr.estimated_minutes("sift1m", 1)
        self.assertIsNotNone(got, "a folded label is the only record left")
        mins, basis = got
        self.assertAlmostEqual(mins, (60 + 140) / 60)
        self.assertEqual(basis, "qd-x, sm-x", "heaviest arm first")
        self.assertAlmostEqual(self.fr.estimated_minutes("sift1m", 3)[0], 3 * 200 / 60)

    def test_a_folded_label_ignores_its_own_row_stamps(self):
        """Why `passes` is written at all. A folded row's `when` came from
        whichever pass won that row's median, so the span across them is
        nobody's wall clock -- here every row shares one stamp, making it
        shorter than the rows it supposedly contains."""
        self._label("sm-x", "strawmann", spans=[50, 70, 90], row_gap=0)
        self._label("qd-x", "qdrant", spans=[50, 70, 90], row_gap=0)
        mins, _ = self.fr.estimated_minutes("sift1m", 1)
        self.assertAlmostEqual(mins, (60 + 60) / 60)

    def test_a_fold_that_recorded_no_passes_is_not_a_basis(self):
        """Folded by a version that did not write `passes`: the rows are a
        median with no wall clock beside them, so there is nothing to read."""
        self._label("sm-x", "strawmann", spans=[50, 70], passes_key=False)
        self.assertIsNone(self.fr.estimated_minutes("sift1m", 1))

    def test_one_impossible_pass_does_not_cost_the_others(self):
        """40 s of rows cannot fit a 10 s span, so that pass is not describing
        this run -- but dropping the whole label for it would throw away two
        good passes. One engine, so the other arm is assumed to match."""
        self._label("sm-x", "strawmann", spans=[0, 50, 70])
        mins, _ = self.fr.estimated_minutes("sift1m", 1)
        self.assertAlmostEqual(mins, 2 * 60 / 60)

    def test_an_unfolded_label_still_reads_its_row_stamps(self):
        self._label("sm-x", "strawmann")
        mins, basis = self.fr.estimated_minutes("sift1m", 1)
        self.assertAlmostEqual(mins, 2 * 40 / 60)
        self.assertEqual(basis, "sm-x")

    def test_another_corpus_is_not_a_basis(self):
        self._label("sm-x", "strawmann", spans=[50, 70], dataset="dbpedia-openai-1m")
        self.assertIsNone(self.fr.estimated_minutes("sift1m", 1))

    def test_a_pass_is_priced_to_its_end_not_its_last_row(self):
        """1130's BM25 passes ran their recall sweeps and text-relevance runs
        after the last row started, and the estimate left them out."""
        d = self._label("sm-x", "strawmann", spans=[50, 70, 90])
        meta = json.loads((d / "run.json").read_text())
        for p, end in zip(meta["passes"], (110, 130, 150), strict=True):
            p["ended"] = self._at(end)
        (d / "run.json").write_text(json.dumps(meta))
        mins, _ = self.fr.estimated_minutes("sift1m", 1)
        # 110 s to the end of the fastest pass, against 50 + 10 from its last row.
        self.assertAlmostEqual(mins, 2 * 110 / 60)

    def test_a_partial_arm_is_not_the_basis_while_a_complete_one_exists(self):
        """dbpedia 1130 was priced from the refused 1118 night's strawmANN
        pass, 41 of 55 rows, because it was the newest."""
        repoint_fullrun(self, planned_rows=lambda *_: [f"W{i}" for i in range(10)])
        old = self._label("sm-old", "strawmann", n_rows=10)
        new = self._label("sm-new", "strawmann", n_rows=3)
        for d, when in ((old, "2026-09-01T00:00:00Z"), (new, "2026-09-09T00:00:00Z")):
            rows = json.loads((d / "rows.json").read_text())
            rows[0]["when"] = when
            (d / "rows.json").write_text(json.dumps(rows))
        _, basis = self.fr.estimated_minutes("sift1m", 1)
        self.assertEqual(basis, "sm-old")

    def test_the_settle_clause_does_not_disown_settles_the_figure_holds(self):
        """laion 1130: "not in the figure above", over passes whose spans held
        38 minutes of settles."""
        text = self.fr.settle_clause(6)
        self.assertNotIn("not in the figure", text)
        timeout = importlib.import_module("gate").SETTLE_TIMEOUT_S
        self.assertIn(f"up to {6 * timeout // 60} min more", text)


if __name__ == "__main__":
    unittest.main()


class StorageLevelTests(unittest.TestCase):
    """`storage on disk` is a level, and the last row is a rewrite in progress.

    Findings 53: the cell is sampled after W11's 200,000-point append, during
    which Qdrant's storage moves 4.03 GiB to 10.11 GiB while its optimiser
    rewrites segments. The same row read 3.47 GiB on a single-pass run of the
    same binary three hours earlier, and the published `rel-0908` page says
    10.7 GiB: a 3x spread in a cell read as a property of the format.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    #: A run in measurement order: two settled rows, then the mutating pair.
    def _rows(self, settled_bytes: int, mutating_bytes: int) -> dict[str, dict]:
        rows = [
            _row("W3", 1000.0, storage_bytes=settled_bytes - 10, rss_peak_bytes=100),
            _row("W13", 2000.0, storage_bytes=settled_bytes, rss_peak_bytes=110),
            _row("W11-steady", 300.0, storage_bytes=settled_bytes + 400,
                 rss_peak_bytes=180, background_pps=2000.0, background_s=10.0),
            _row("W11", 200.0, storage_bytes=mutating_bytes,
                 rss_peak_bytes=900, background_pps=3300.0, background_s=20.0),
        ]
        return {r["id"]: r for r in rows}

    def test_level_comes_from_before_the_mutating_rows(self):
        cmp = self.m["compare"]
        a = self._rows(3_900_000_000, 3_900_000_000)     # does not rewrite
        b = self._rows(3_700_000_000, 10_900_000_000)    # rewrites under append
        out = cmp.storage_and_io("a", "b", a, b, markdown=True)
        line = next(ln for ln in out if ln.startswith("| storage on disk"))
        self.assertIn(self.m["procstat"].human_bytes(3_900_000_000), line)
        self.assertIn(self.m["procstat"].human_bytes(3_700_000_000), line)
        self.assertNotIn(self.m["procstat"].human_bytes(10_900_000_000), line)

    def test_peak_rss_is_read_before_the_writers(self):
        """It was every row, "a peak being a peak", until 0925's Qdrant read
        68.1 GiB on a 54.6 GiB host while W11 rewrote its segments: RSS counts
        a file mapped twice during a rewrite twice, so that peak was never
        memory the machine held."""
        cmp = self.m["compare"]
        a = self._rows(1_000, 1_000)
        out = cmp.storage_and_io("a", "b", a, self._rows(1_000, 1_000), markdown=True)
        line = next(ln for ln in out if ln.startswith("| peak RSS"))
        self.assertIn(self.m["procstat"].human_bytes(110), line)
        self.assertNotIn(self.m["procstat"].human_bytes(900), line)
        self.assertIn("peak RSS are read before W11-steady, W11", out[-1])

    def test_the_note_names_the_excluded_rows_in_run_order(self):
        cmp = self.m["compare"]
        a = self._rows(1_000, 9_000)
        out = cmp.storage_and_io("a", "b", a, a, markdown=True)
        note = out[-1]
        self.assertIn("W11-steady, W11", note)
        self.assertNotIn("W11, W11-steady", note)

    def test_a_run_of_only_mutating_rows_still_reports(self):
        """Fallback: a partial run reports something rather than nothing."""
        cmp = self.m["compare"]
        only = {r["id"]: r for r in [
            _row("W11", 200.0, storage_bytes=7_000, rss_peak_bytes=10,
                 background_pps=3300.0)]}
        out = cmp.storage_and_io("a", "b", only, only, markdown=True)
        line = next(ln for ln in out if ln.startswith("| storage on disk"))
        self.assertIn(self.m["procstat"].human_bytes(7_000), line)

    def test_totals_are_unaffected_and_still_sum_every_row(self):
        """Only the level changed: a total over the run is still the run's."""
        cmp = self.m["compare"]
        rows = {r["id"]: r for r in [
            _row("W13", 2000.0, disk_write_ops=5, storage_bytes=1),
            _row("W11", 200.0, disk_write_ops=7, storage_bytes=2,
                 background_pps=3300.0)]}
        out = cmp.storage_and_io("a", "b", rows, rows, markdown=True)
        line = next(ln for ln in out if ln.startswith("| disk write ops"))
        self.assertIn("12", line)

    def test_a_total_over_some_of_the_rows_is_unknown(self):
        """h-and-m 1112 lost its cgroup counts in pass 3, so 8 of 55 folded
        rows kept `disk_write_ops`; the page printed their 950 as the run's
        total, against 69,745 three nights before."""
        cmp = self.m["compare"]
        whole = {r["id"]: r for r in [
            _row("W3", 2000.0, io_source="proc+cgroup", disk_write_ops=5, disk_write_bytes=10),
            _row("W4", 200.0, io_source="proc+cgroup", disk_write_ops=7, disk_write_bytes=20)]}
        part = {r["id"]: r for r in [
            _row("W3", 2000.0, io_source="proc+cgroup", disk_write_ops=950, disk_write_bytes=10),
            _row("W4", 200.0, io_source="proc+cgroup", disk_write_ops=None,
                 disk_write_bytes=20)]}
        out = cmp.storage_and_io("a", "b", whole, part, markdown=True)
        ops = next(ln for ln in out if ln.startswith("| disk write ops"))
        self.assertEqual([c.strip() for c in ops.split("|")[2:4]], ["12", "unknown"])
        # The field every row kept still sums.
        written = next(ln for ln in out if ln.startswith("| disk write bytes"))
        self.assertNotIn("unknown", written)
        procstat = self.m["procstat"]
        self.assertEqual(procstat.io_total(list(part.values()), "disk_write_bytes"), 30)
        self.assertIsNone(procstat.io_total(list(part.values()), "disk_write_ops"))
        self.assertIsNone(procstat.io_total(list(part.values()), "disk_read_ops"))
        self.assertIsNone(procstat.io_total([], "disk_write_ops"))


class EnvironmentFloorTests(unittest.TestCase):
    """A floor measured in another environment bands nothing (findings 46).

    Qdrant's saturating row read 10,313 against a twelve-run aggregate of
    14,716 and was taken for a 30% regression; the aggregate was SMT-off and
    the run SMT-on. strawmANN moved 1.5% across the same change, so the two
    engines are not even affected alike and no correction factor exists.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def _label(self, name: str, env: str | None):
        self.fx.label(name, [_row("W4", 1000.0)], good_stamp())
        p = Path(self.tmp.name) / "bench/results" / name / "run.json"
        meta = json.loads(p.read_text())
        if env is not None:
            meta["env_hash"] = env
        meta["engine_comm"] = name
        p.write_text(json.dumps(meta))

    def _refusals(self, floor: dict, *labels: str) -> list:
        """The gate's reasons, by kind, for a floor both arms' engines measured."""
        floor = {"rsd": {"W4": 0.01}, "arms": ["a", "b", "c"], **floor}
        return list(self.m["regression"].floor_refusals(floor, labels or ["a", "b"]))

    def test_a_floor_from_another_environment_is_refused(self):
        self._label("a", "smt-on")
        self._label("b", "smt-on")
        self.assertEqual(self._refusals({"env_hash": "smt-off"}), ["env"])

    def test_the_same_environment_is_accepted(self):
        self._label("a", "smt-on")
        self._label("b", "smt-on")
        self.assertEqual(self._refusals({"env_hash": "smt-on"}), [])

    def test_one_arm_disagreeing_is_enough_to_refuse(self):
        self._label("a", "smt-on")
        self._label("b", "smt-off")
        self.assertEqual(self._refusals({"env_hash": "smt-on"}), ["env"])

    def test_permissive_where_it_cannot_know(self):
        """A floor predating the stamp, or a run without one, refuses nothing."""
        self._label("a", None)
        self._label("b", None)
        self.assertEqual(self._refusals({}), [])
        self.assertEqual(self._refusals({"env_hash": "smt-off"}), [])

    def test_parity_band_declines_across_environments(self):
        """The guard has to reach the band, not merely exist beside it."""
        self._label("a", "smt-on")
        self._label("b", "smt-on")
        cmp = self.m["compare"]
        floor = {"rsd": {"W4": 0.01}, "arms": ["a", "b"], "env_hash": "smt-off"}
        with mock.patch.object(self.m["compare_row"], "read_noise_meta", return_value=floor):
            self.assertIsNone(cmp.parity_band("W4", "a", "b"))
        floor["env_hash"] = "smt-on"
        with mock.patch.object(self.m["compare_row"], "read_noise_meta", return_value=floor):
            self.assertIsNotNone(cmp.parity_band("W4", "a", "b"))

    def test_either_arm_on_another_corpus_refuses_the_floor(self):
        """The tables read the first arm's dataset alone, the verdict tool both."""
        for lab, ds in (("a", "sift1m"), ("b", "dbpedia"), ("c", "sift1m")):
            self.fx.label(lab, [_row("W4", 100.0)], good_stamp(), dataset=ds)
        self.assertEqual(self._refusals({"dataset": "sift1m"}, "a", "b"), ["dataset"])
        self.assertEqual(self._refusals({"dataset": "sift1m"}, "a", "c"), [])

    def test_a_floor_over_several_corpora_or_hosts_is_refused(self):
        """Repetitions of two corpora on two hosts left both stamps None, which
        the gate reads as "predates the stamp" and lets through."""
        reg = self.m["regression"]
        root = self.fx.root / "bench/results"
        self._label("a", "smt-on")
        self._label("b", "smt-off")
        n = reg.measure_noise([root / "a", root / "b"], "x")
        self.assertEqual((n.dataset, n.env_hash), ("sift1m", "mixed"))
        self.fx.label("b", [_row("W4", 100.0)], good_stamp(), dataset="dbpedia")
        n = reg.measure_noise([root / "a", root / "b"], "x")
        # `b` lost its environment stamp: unknown, which contradicts nothing.
        self.assertEqual((n.dataset, n.env_hash), ("mixed", None))
        for label, ds in (("a", "sift1m"), ("b", "dbpedia")):
            (root / label / "noise.json").write_text(json.dumps(
                {"rsd": {"W4": 0.01}, "dataset": ds}))
        floor = reg.floor_for(["a", "b"])
        self.assertEqual(floor["dataset"], "mixed")
        self.assertIn("dataset", self._refusals(floor, "a"))
        self.assertIn("measured on several corpora",
                      reg.floor_refusal({**floor, "arms": ["a"]}, ["a"]).page)

    def test_a_floor_from_another_engine_is_refused(self):
        """A Qdrant-only floor banded strawmANN rows (findings 38)."""
        self._label("a", None)
        self._label("b", None)
        for arms, want in ((["b"], ["engine"]), (None, ["unattributed"]), (["a", "b"], [])):
            self.assertEqual(self._refusals({"arms": arms}), want, arms)
        # No floor, nothing to refuse.
        self.assertEqual(self._refusals({"rsd": {}, "arms": None}), [])

    def test_every_refusal_is_worded_for_every_reader(self):
        """The page, the tables' banner and the verdict tool print one table's
        text, and a placeholder left in it would be printed as it stands."""
        self._label("a", "smt-on")
        self._label("b", "smt-on")
        reg = self.m["regression"]
        self.assertEqual(set(reg.FLOOR_WORDS), set(reg.FloorRefusal))
        floor = {"rsd": {"W4": 0.01}, "dataset": "dbpedia", "env_hash": "smt-off"}
        for arms in (["b"], None):
            for words in reg.floor_refusals({**floor, "arms": arms}, ["a", "b"]).values():
                for text in words:
                    self.assertNotRegex(text, r"[{}]|None")


class HarnessBoundRowTests(unittest.TestCase):
    """The two rows whose numbers are mostly not the engine.

    Both notes existed and neither reached the row that needed it: the
    unaccounted-time note fired only inside the open-loop branch, and the drift
    note sat below the early returns, so a row with no ratio got no warning.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))
        self.m = _reload(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def _joined(self, a_rows, b_rows):
        self.fx.label("a", a_rows, good_stamp(), CONF_T3)
        self.fx.label("b", b_rows, good_stamp(), CONF_T3)
        cmp = self.m["compare"]
        cmp._RECALL_CACHE.clear()
        return {r.id: r for r in cmp.joined("a", "b", cmp.load("a"), cmp.load("b"))}

    #: W13 as `rel-0921` measured it: 137 µs client against an 11 µs server p50.
    W13_LAT: typing.ClassVar[dict] = {"client_p50_us": 136.5, "server_p50_us": 10.9,
                                      "client_p99_us": 230.0}

    def test_a_closed_loop_row_says_how_little_of_it_is_the_engine(self):
        rows = self._joined(
            [_row("W13", 51106.0, ef=None, latency=self.W13_LAT)],
            [_row("W13", 43241.0, ef=None, latency={"client_p50_us": 168.2,
                                                    "server_p50_us": 33.8})])
        note = rows["W13"].note_text
        self.assertIn("not server time", note)
        self.assertIn("92% of this row is the load generator", note)

    def test_a_row_whose_latencies_are_close_says_nothing(self):
        """The note is for rows the harness dominates, not every row."""
        rows = self._joined(
            [_row("W3", 1673.0, latency={"client_p50_us": 613.0, "server_p50_us": 506.0})],
            [_row("W3", 1977.0, latency={"client_p50_us": 511.0, "server_p50_us": 411.0})])
        self.assertNotIn("not server time", rows["W3"].note_text)

    def test_a_row_with_no_ratio_still_reports_drift(self):
        """W11 cannot have a recall join, and drifted +25% across three passes."""
        rows = self._joined(
            [_row("W11", 1794.0, ef=None, rep_drift=0.252, recall_joinable=False)],
            [_row("W11", 1773.0, ef=None, recall_joinable=False)])
        note = rows["W11"].note_text
        self.assertIn("+25%", note)
        self.assertIn("monotonically", note)
        self.assertIn("median is a trend's midpoint", note)

    def test_drift_still_refuses_a_ratio_it_would_have_banded(self):
        """The refusal survives the note moving above the early returns."""
        rows = self._joined([_row("W4", 1000.0, rep_drift=0.30)], [_row("W4", 900.0)])
        self.assertIn("monotonically", rows["W4"].note_text)
        self.assertIsNone(re.fullmatch(r"[\d.]+x", rows["W4"].ratio or ""),
                          f"drifted row published a ratio: {rows['W4'].ratio!r}")

    def test_one_pass_apart_refuses_the_ratio_and_says_which(self):
        """laion 1003's Qdrant W6-ef512: 1,858, 1,870, 1,464 banded a 1.12x
        row as parity; the row is refused and names the pass instead."""
        rows = self._joined([_row("W4", 2072.0)],
                            [_row("W4", 1858.0, rep_outlier={"pass": 3, "move": -0.214})])
        self.assertIn("b pass 3 -21% against two passes that agree", rows["W4"].note_text)
        self.assertIsNone(re.fullmatch(r"[\d.]+x", rows["W4"].ratio or ""),
                          f"outlying row published a ratio: {rows['W4'].ratio!r}")

    def test_a_markdown_note_keeps_its_notes_apart(self):
        """dbpedia 1110's W7 read "...is not a noise band one pass apart, ..."."""
        md = self.m["compare"].md_note
        from compare_notes import NoteKind, note
        first, second = (note(NoteKind.row_note, note=t) for t in ("first note", "second note"))
        self.assertEqual(md([first, second]), "first note; second note")
        self.assertEqual(md([first]), "first note")
        self.assertEqual(md([]), "")
        # A bracket inside a note's own sentence is the note's, not markup.
        self.assertEqual(md([note(NoteKind.row_note, note="ids [3, 4] skipped")]),
                         "ids [3, 4] skipped")
        # A `|` or a newline would close the table cell early.
        self.assertEqual(md([note(NoteKind.row_note, note="p50=1 |\np99=2")]),
                         "p50=1 \\| p99=2")

    def test_one_pass_apart_keeps_a_ratio_that_clears_the_band_either_way(self):
        """dbpedia 1110's W7: 1.71x on Qdrant's agreeing passes, 2.02x with
        its odd one, refused all the same."""
        b_row = _row("W9", 13618.0, rep_outlier={"pass": 3, "move": -0.152})
        with mock.patch.object(self.m["compare_row"], "parity_band", lambda *a: 0.10):
            rows = self._joined([_row("W9", 23359.0)], [b_row])
        self.assertEqual(rows["W9"].ratio, "1.72x", rows["W9"].note_text)
        self.assertIn("clears the ±10.0% band either way: 1.72x on the agreeing passes, "
                      "2.02x with the odd one", rows["W9"].note_text)
        # Inside the band on one reading: still refused.
        with mock.patch.object(self.m["compare_row"], "parity_band", lambda *a: 0.10):
            rows = self._joined([_row("W9", 2072.0)],
                                [_row("W9", 1858.0, rep_outlier={"pass": 3, "move": +0.214})])
        self.assertEqual(rows["W9"].ratio, "-")
        self.assertIn("one pass apart from the other two", rows["W9"].refusal)

    def test_the_parity_band_is_symmetric_when_the_columns_swap(self):
        """At band 0.21, 0.80x read parity and the same pair swapped, 1.25x,
        a ratio: strawmANN is column a, so a Qdrant lead was the one absorbed."""
        for a, b in ((800.0, 1000.0), (1000.0, 800.0)):
            with mock.patch.object(self.m["compare_row"], "parity_band", lambda *_: 0.21):
                rows = self._joined([_row("W9", a)], [_row("W9", b)])
            self.assertNotEqual(rows["W9"].ratio, "parity", (a, b))
        for a, b in ((1200.0, 1000.0), (1000.0, 1200.0)):
            with mock.patch.object(self.m["compare_row"], "parity_band", lambda *_: 0.21):
                rows = self._joined([_row("W9", a)], [_row("W9", b)])
            self.assertEqual(rows["W9"].ratio, "parity", (a, b))
        # `_clears_either_way` reads the same rule: 0.80x and 1.25x on the
        # agreeing passes, both clearing 0.21 with the odd pass further out.
        for a, b in ((800.0, 1000.0), (1000.0, 800.0)):
            odd = {"pass": 3, "move": +0.30 if a > b else -0.30}
            with mock.patch.object(self.m["compare_row"], "parity_band", lambda *_: 0.21):
                rows = self._joined([_row("W9", a, rep_outlier=odd)], [_row("W9", b)])
            self.assertNotEqual(rows["W9"].ratio, "-", (a, b, rows["W9"].note_text))

    def test_a_steady_row_is_not_called_drifted(self):
        rows = self._joined([_row("W4", 1000.0)], [_row("W4", 900.0)])
        self.assertNotIn("monotonically", rows["W4"].note_text)


class FoldedOverlapTests(unittest.TestCase):
    def test_the_note_carries_the_folded_figure(self):
        compare = importlib.import_module("compare")
        row = {"write_overlap_pct": 81.0,
               "notes": "concurrent append; write overlap 82%; append 500 points/s"}
        self.assertIn("write overlap 81%", compare.with_folded_overlap(row["notes"], row))
        self.assertEqual(compare.with_folded_overlap("x", {"write_overlap_pct": None}), "x")

    def test_the_rate_and_the_coverage_are_the_folded_ones_too(self):
        """0927's Qdrant W11 printed pass 1's 2,440 points/s beside a folded 2,758."""
        compare = importlib.import_module("compare")
        note = ("search finished 3.1 s before the append did (95% of the append was "
                "covered); append 2,440 points/s")
        row = {"background_pps": 2758.2, "append_covered_pct": 88.4}
        out = compare.with_folded_overlap(note, row)
        self.assertIn("append 2,758 points/s", out)
        self.assertIn("(88% of the append was covered)", out)
        # laion 1003's Qdrant W11-steady: pass 1's whole-search figure.
        whole = "qps over the 25.0 s of the append the search saw (7,523 over the whole search)"
        self.assertIn("(7,576 over the whole search)",
                      compare.with_folded_overlap(whole, {"qps_search": 7576.048}))
        # A row from before the coverage field keeps its text, not a blank.
        self.assertIn("(95% of the append", compare.with_folded_overlap(note, {}))


class RescoreCauseTests(unittest.TestCase):
    """What a quantized row's unequal recall is blamed on."""

    def _cause(self, ov_a, ov_b, ef=128):
        compare = importlib.import_module("compare")
        row = object.__new__(compare.Row)
        row.ra = {"quantization_rescore": True, "quantization_oversampling": ov_a, "ef": ef}
        row.rb = {"quantization_rescore": True, "quantization_oversampling": ov_b, "ef": ef}
        notes = importlib.import_module("compare_notes")
        n = notes.note(notes.NoteKind.recall_unequal, a=0.9, b=0.8, rescore=row._rescore_cause())
        return n.text.split("§7.4 compares at equal recall", 1)[1]

    def test_matched_pools_leave_the_encoders_to_blame(self):
        """Under `pool` both engines rescore `ef` candidates; saying the pools
        differ would send the reader after the one cause that was removed."""
        self.assertEqual(self._cause(12.8, 12.8), "; the rescore pools match, so the encoders differ")
        self.assertEqual(self._cause(3.2, 3.2, ef=32), "; the rescore pools match, so the encoders differ")
        self.assertEqual(self._cause(4.0, 4.0), "; rescore pools differ (decisions §5)")
        self.assertEqual(self._cause(2.0, None), "; rescore pools differ (decisions §5)")


class ComparisonDocStubTests(unittest.TestCase):
    def test_a_new_comparison_doc_names_no_qdrant_version(self):
        """The stub said "Qdrant 1.19.0" above 0925's 1.19.2-dev rows."""
        compare = importlib.import_module("compare")
        doc = compare.new_comparison_doc("dbpedia-openai-1m")
        self.assertEqual(doc.splitlines()[0], "# strawmANN vs Qdrant: dbpedia-openai-1m")
        self.assertNotRegex(doc.splitlines()[0], r"\d+\.\d+")
        begin, end = compare.markers("compare-full")
        self.assertIn(f"{begin}\n{end}\n", doc)
