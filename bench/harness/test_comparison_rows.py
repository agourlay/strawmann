#!/usr/bin/env python3
"""Unit tests: compare.py's joins and its refusals."""

from __future__ import annotations

import json
import re
import unittest

from harness_fixtures import (
    CONF_T3,
    ComparisonCase,
    _row,
    _sweep,
    good_stamp,
)


class RowLookupTests(unittest.TestCase):
    """The lookups are kept between calls, and must follow the run context:
    `--check-published` renders eight pairs in one process."""

    def test_the_table_is_built_once_and_again_for_another_context(self):
        from harness_fixtures import workloads_patch

        import row_lookup
        import workloads
        built = []

        def table(real=workloads.table):
            built.append(1)
            return real()
        with workloads_patch(table=table):
            sift = row_lookup.collection_of()
            row_lookup.recall_required_of()
            row_lookup.ratio_policy_of()
            self.assertEqual(len(built), 1)
            self.assertIn("W4", sift)
            with workloads_patch(DATASET="scifact"):
                self.assertIn("W15", row_lookup.collection_of())
                self.assertNotIn("W4", row_lookup.collection_of())
                self.assertEqual(len(built), 2)
            with workloads_patch(FEATURES=("sparse",)):
                self.assertIn("W17", row_lookup.collection_of())
            self.assertEqual(row_lookup.collection_of(), sift)


class ComparisonRowTests(ComparisonCase):
    def _w12(self, qps, **extra):
        """A W12 row measured with filtering implemented: the row says the index
        was *not* suppressed, so the check has to read the engine back."""
        extra.setdefault("payload_index_suppressed", False)
        return _row("W12-sel1", qps, collection="bench12", needs_payload_index=True,
                    **extra)

    @staticmethod
    def _coll(name="bench12", **extra):
        return [{"collection": name, "points_count": 200_000, **extra}]

    def test_a_suppressed_payload_index_needs_no_read_back(self):
        """W12 as measured until 2026-09-03: `--skip-field-indices` denied
        Qdrant its index, so the filtered queries scanned whatever
        `collections.json` goes on to say. The row records the flag itself;
        the live table no longer carries it."""
        rows, _ = self._joined([_row("W12-sel1", None, status="n/a",
                                     collection="bench12")],
                               [_row("W12-sel1", 17, collection="bench12",
                                     payload_index_suppressed=True)],
                               good_stamp(), good_stamp())
        self.assertEqual(rows["W12-sel1"].ratio, "-")
        self.assertIn("--skip-field-indices", rows["W12-sel1"].note_text)
        self.assertEqual(rows["W12-sel1"].refusal,
                         "payload index suppressed: the row measured a full scan")

    def test_an_open_loop_row_with_a_failed_arm_is_not_offered(self):
        """`offered` means both engines kept up; an arm that failed has no
        qps, no latency and no target, so nothing contradicted it."""
        a = {**_row("W4-sat50", 1000), "load_mode": "open-loop", "rps_target": 1000}
        rows, _ = self._joined([a], [_row("W4-sat50", None, status="FAILED")],
                               good_stamp(), good_stamp())
        self.assertEqual(rows["W4-sat50"].ratio, "-")
        self.assertIn("FAILED", rows["W4-sat50"].note_text)

    def test_an_upload_that_failed_on_either_engine_is_shown(self):
        """The skip asked only the first engine, so the second's failure
        dropped the row."""
        ok, bad = _row("W1", None), _row("W1", None, status="FAILED")
        for a, b, shown in ((ok, ok, False), (bad, ok, True), (ok, bad, True)):
            rows, _ = self._joined([a], [b], good_stamp(), good_stamp())
            self.assertEqual("W1" in rows, shown, (a["status"], b["status"]))

    def test_filtered_row_without_a_payload_index_measured_a_full_scan(self):
        """The number is real and the row it is filed under is not.

        Qdrant answers a filtered search with no payload index by checking
        every point per query. It returns the right points and reports a rate,
        so the only symptom is the table calling a full scan "filtered search".
        """
        rows, _ = self._joined([self._w12(None, status="n/a")], [self._w12(17)],
                               good_stamp(), good_stamp(),
                               colls_a=self._coll(payload_indexes=[]),
                               colls_b=self._coll(payload_indexes=[]))
        self.assertEqual(rows["W12-sel1"].ratio, "-")
        self.assertIn("no payload index on bench12", rows["W12-sel1"].note_text)
        self.assertIn("must not be read as a filtered-search result",
                      rows["W12-sel1"].note_text)
        self.assertEqual(rows["W12-sel1"].refusal,
                         "no payload index: the row measured a full scan")

    def test_filtered_row_with_a_payload_index_is_not_refused_for_one(self):
        rows, _ = self._joined([self._w12(300)], [self._w12(17)],
                               good_stamp(), good_stamp(),
                               colls_a=self._coll(payload_indexes=["tag"]),
                               colls_b=self._coll(payload_indexes=["tag"]))
        self.assertNotIn("payload index", rows["W12-sel1"].note_text)
        self.assertNotIn("payload index", rows["W12-sel1"].refusal)

    def test_an_unread_payload_index_state_is_refused_like_a_missing_one(self):
        """No `collections.json` is not evidence that an index existed.

        The check exists because the row's flags cannot vouch for the engine;
        accepting silence would put the meaning of the number back on the
        flags, which is the thing being refused.
        """
        rows, _ = self._joined([self._w12(300)], [self._w12(17)],
                               good_stamp(), good_stamp())
        self.assertEqual(rows["W12-sel1"].ratio, "-")
        self.assertIn("never read back", rows["W12-sel1"].note_text)
        self.assertEqual(rows["W12-sel1"].refusal, "payload index state not read back")
        # Read back, but for another collection: the row's own is still unseen.
        rows, _ = self._joined([self._w12(300)], [self._w12(17)],
                               good_stamp(), good_stamp(),
                               colls_a=self._coll("bench2", payload_indexes=["tag"]),
                               colls_b=self._coll("bench2", payload_indexes=["tag"]))
        self.assertIn("never read back", rows["W12-sel1"].note_text)

    def test_a_declined_filtered_row_is_not_also_called_unindexed(self):
        """strawmANN answers UNIMPLEMENTED for `CreateFieldIndex`: a documented
        phase-3 boundary, and it has no figure for the check to disqualify.
        Naming it here reports the boundary twice, the second time as a defect."""
        rows, _ = self._joined([self._w12(None, status="n/a")], [self._w12(17)],
                               good_stamp(), good_stamp(),
                               colls_a=self._coll(payload_indexes=[]),
                               colls_b=self._coll(payload_indexes=[]))
        self.assertNotIn("a: no payload index", rows["W12-sel1"].note_text)
        self.assertIn("b: no payload index", rows["W12-sel1"].note_text)

    def test_the_check_covers_rows_measured_before_the_field_existed(self):
        """`needs_payload_index` is read off the table when the row lacks it, so
        results already on disk are checked rather than grandfathered, and a
        row that records `False` keeps it, which `or` would not have allowed."""
        old = _row("W12-sel1", 17, collection="bench12")
        self.assertNotIn("needs_payload_index", old)
        rows, _ = self._joined([old], [old], good_stamp(), good_stamp(),
                               colls_a=self._coll(payload_indexes=[]),
                               colls_b=self._coll(payload_indexes=[]))
        # The table stopped suppressing the index, so a row
        # that records nothing is judged by the read-back: none is a scan.
        self.assertNotIn("--skip-field-indices", rows["W12-sel1"].note_text)
        self.assertIn("no payload index on bench12", rows["W12-sel1"].note_text)
        self.assertEqual(rows["W12-sel1"].ratio, "-")
        # And one whose engines both read an index back is not refused for it.
        good, _ = self._joined([self._w12(4000)], [self._w12(2000)],
                               good_stamp(), good_stamp(),
                               colls_a=self._coll(payload_indexes=["a"]),
                               colls_b=self._coll(payload_indexes=["a"]))
        self.assertNotIn("payload index", good["W12-sel1"].note_text)

    def test_only_filtered_rows_are_checked_for_an_index(self):
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp())
        self.assertNotIn("payload index", rows["W3"].note_text)
        self.assertNotIn("payload index", rows["W3"].refusal)

    def test_w11_ratio_policy_replaces_recall_missing(self):
        w11 = dict(recall_joinable=False, ratio_policy="search-during-write; no recall join")
        rows, cmp = self._joined([_row("W11", 4000, **w11)], [_row("W11", 2000, **w11)],
                                 good_stamp(), good_stamp())
        self.assertEqual(rows["W11"].ratio, "-")
        self.assertIn("[search-during-write; no recall join]", rows["W11"].note_text)
        self.assertNotIn("recall missing", rows["W11"].note_text)
        # A W11 row measured before the field existed gets the table's policy.
        rows, cmp = self._joined([_row("W11", 4000, recall_joinable=False)],
                                 [_row("W11", 2000, recall_joinable=False)],
                                 good_stamp(), good_stamp())
        self.assertIn("search-during-write", rows["W11"].note_text)
        self.assertNotIn("recall missing", rows["W11"].note_text)
        hb = cmp.header_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertIn("search-during-write; no recall join", hb)
        self.assertNotIn("recall missing", hb)

    def test_a_monotone_slide_across_passes_is_not_a_noise_band(self):
        """Drift and noise want opposite treatment, and `rep_rsd` cannot tell
        them apart.

        strawmANN's W10-ef128 on dbpedia-openai-1m read 3,662, 3,001 then
        2,764 qps in one run: one direction, at a constant clock, a constant
        instruction count per query, no major faults and no I/O wait. Folded as
        spread that is `rsd 14.8%`, which becomes a ±63% parity band, and the
        1.18x ratio published as "no measured difference". The difference was
        real; the arm was sliding.
        """
        # Equal recall, so the row reaches the ratio rather than being refused
        # earlier: drift is the only thing under test here.
        sw_a = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9815))]
        sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9820))]
        rows, _ = self._joined([_row("W3", 2764, rep_drift=-0.245)],
                               [_row("W3", 2537)],
                               good_stamp(), good_stamp(), sweeps_a=sw_a, sweeps_b=sw_b)
        note = rows["W3"].note_text
        self.assertNotEqual(rows["W3"].ratio, "parity")
        self.assertIn("monotonically", note)
        self.assertIn("drift rather than noise", note)
        self.assertIn("-24%", note)
        # The refusal string reaches the matched-recall frontier as its
        # explanation, so it must name the arm and the move, not just say that
        # something drifted.
        self.assertIn("-24%", rows["W3"].refusal)
        self.assertIn("a", rows["W3"].refusal)

        # Without the mark the row behaves exactly as before: this guard must
        # not start refusing every ratio.
        rows, _ = self._joined([_row("W3", 2764)], [_row("W3", 2537)],
                               good_stamp(), good_stamp(), sweeps_a=sw_a, sweeps_b=sw_b)
        self.assertEqual(rows["W3"].ratio, "1.09x")
        self.assertNotIn("monotonically", rows["W3"].note_text)

    def test_w11_policy_note_carries_a_low_write_overlap(self):
        # The live path: W11 carries its policy, and below the overlap floor
        # the policy note says how much of the row ran after the writer exited
        # -- not that the collection was quiet, which it is not: W11's append
        # trips a rebuild that outlives it.
        w11 = dict(recall_joinable=False, ratio_policy="search-during-write; no recall join")
        rows, _ = self._joined([_row("W11", 4000, write_overlap_pct=40.0, **w11)],
                               [_row("W11", 2000, write_overlap_pct=95.0, **w11)],
                               good_stamp(), good_stamp())
        self.assertEqual(rows["W11"].ratio, "-")
        # Only the arm below the floor is named: the other one's writer covered
        # 95% of its search, and a note saying "both rows" would describe a row
        # it does not apply to.
        self.assertIn("under 90% of a's search", rows["W11"].note_text)
        self.assertNotIn("either search", rows["W11"].note_text)
        self.assertNotIn(" b's search", rows["W11"].note_text)
        # The engine is at its busiest in the remainder, rebuilding what the
        # append forced. Calling that a quiet collection inverts the row.
        self.assertNotIn("quiet collection", rows["W11"].note_text)
        self.assertIn("rebuild the append provoked", rows["W11"].note_text)
        rows, _ = self._joined([_row("W11", 4000, write_overlap_pct=95.0, **w11)],
                               [_row("W11", 2000, write_overlap_pct=95.0, **w11)],
                               good_stamp(), good_stamp())
        self.assertIn("[search-during-write; no recall join]", rows["W11"].note_text)
        self.assertNotIn("write overlap", rows["W11"].note_text)

    def test_rows_whose_qps_counts_different_things_get_no_ratio(self):
        """findings 61: one harness hash covers 0929's W11-steady (its whole
        search) and 0930's (the append alone)."""
        rows, _ = self._joined([_row("W4", 4000, qps_basis="write-window")],
                               [_row("W4", 2000)], good_stamp(), good_stamp())
        self.assertEqual(rows["W4"].ratio, "-")
        self.assertIn("qps measured differently", rows["W4"].note_text)

    def test_a_windowed_w11_says_the_search_ended_before_its_append(self):
        """Measured over the write window, a low overlap is a search that
        ended inside its append, not a writer gone for most of the search."""
        w11 = dict(recall_joinable=False, ratio_policy="search-during-write; no recall join")
        rows, _ = self._joined([_row("W11", 4000, write_overlap_pct=60.0, write_window_s=36.0, **w11)],
                               [_row("W11", 2000, write_overlap_pct=100.0, write_window_s=60.0, **w11)],
                               good_stamp(), good_stamp())
        self.assertIn("the search saw under 90% of a's append", rows["W11"].note_text)
        self.assertNotIn("rebuild the append provoked", rows["W11"].note_text)

    def test_w11_note_says_most_only_when_it_was_most(self):
        """0925's strawmANN W11 ran at 82% overlap and the note said "most of
        that row measured the rebuild": 18% of it did."""
        w11 = dict(recall_joinable=False, ratio_policy="search-during-write; no recall join")
        note = lambda pa, pb: self._joined(
            [_row("W11", 4000, write_overlap_pct=pa, **w11)],
            [_row("W11", 2000, write_overlap_pct=pb, **w11)],
            good_stamp(), good_stamp())[0]["W11"].note_text
        text = note(82.0, 100.0)
        self.assertIn("under 90% of a's search, so the last 18% of that row", text)
        self.assertNotIn("most", text)
        self.assertIn("most of that row", note(40.0, 100.0))
        self.assertIn("most of both rows", note(12.0, 22.0))
        text = note(82.0, 60.0)
        self.assertIn("the last 18% and 40% of the two rows", text)
        self.assertNotIn("most", text)

    def test_system_load_is_not_read_as_foreign_load(self):
        """`load_start` counts the engine under test; `foreign` does not.

        A banner was added on `load_start` and fired on both arms of two clean
        runs: Qdrant at 126-133% against strawmANN's 62-66%, which is Qdrant's
        78 threads against strawmANN's 9 and not contamination at all. Foreign
        load has its own per-row measurement, and it refuses the row.
        """
        cmp = self.m["compare"]
        busy = _row("W3", 1000)
        busy["load_start"] = 900          # nine cores' worth of load average
        rows, _ = self._joined([busy], [_row("W3", 1000)],
                               good_stamp(), good_stamp())
        self.assertEqual([b for b in cmp.banners("a", "b")
                          if "LOAD" in b.upper()], [],
                         "a busy load average is not, by itself, a refusal")
        self.assertNotIn("contaminated", rows["W3"].note_text)

        # A row the /proc sampler actually flagged is a different matter.
        dirty = _row("W3", 1000)
        dirty["foreign"] = "rustc(700%)"
        rows, _ = self._joined([dirty], [_row("W3", 1000)],
                               good_stamp(), good_stamp())
        self.assertIn("contaminated", rows["W3"].note_text)
        self.assertTrue(rows["W3"].refusal)

    def test_a_dead_encoding_is_refused_as_dead_not_as_unequal(self):
        """W7: 0.0485 against 0.0267 is not a tolerance problem.

        Both are under `RECALL_FLOOR`, and they are also further apart than
        `RECALL_TOL`. The tolerance arm used to answer first, so the row read
        "§7.4 compares at equal recall", which reads as repairable.
        """
        self.m["compare"]
        sw_a = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.0485))]
        sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.0267))]
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(),
                               sweeps_a=sw_a, sweeps_b=sw_b)
        note = rows["W3"].note_text
        self.assertIn("characterises the encoding", note)
        self.assertNotIn("compares at equal recall", note)
        self.assertTrue(rows["W3"].refusal)

    def test_rows_from_an_earlier_run_refuse_the_label(self):
        """`qd-dbp100k`,: an arm re-run and killed left the new
        run's `run.json` over the old run's rows, same corpus, so
        `foreign_dataset` saw nothing."""
        cmp = self.m["compare"]
        self.fx.label("a", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        d = cmp.ROOT / "bench/results/a"

        # No session anywhere: legacy result set, nothing to say.
        self.assertEqual(cmp.orphaned_row_reasons("a"), [])

        meta = json.loads((d / "run.json").read_text())
        meta["session"] = "1000-1"
        (d / "run.json").write_text(json.dumps(meta))

        # run.json is stamped, the rows are not: they predate this run.
        self.assertIn("were not measured by the run their run.json describes",
                      cmp.orphaned_row_reasons("a")[0])

        rows = json.loads((d / "rows.json").read_text())
        for r in rows:
            r["session"] = "1000-1"
        (d / "rows.json").write_text(json.dumps(rows))
        self.assertEqual(cmp.orphaned_row_reasons("a"), [])

        # One row left behind by an earlier run is enough to refuse.
        rows[0]["session"] = "999-1"
        (d / "rows.json").write_text(json.dumps(rows))
        reason = cmp.orphaned_row_reasons("a")[0]
        self.assertIn(rows[0]["id"], reason)
        self.assertIn("re-run the arm whole", reason)

    def test_the_column_names_the_engine_not_the_label(self):
        """The block is the README's above-the-fold summary.

        It read `strawmann` / `qdrant` only because those were the label
        names; the same pair measured under `sm-sift-perf` / `qd-sift-perf`
        would have put run bookkeeping above the fold.
        """
        cmp = self.m["compare"]
        self.fx.label("sm-sift-perf", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        f = cmp.ROOT / "bench/results/sm-sift-perf/run.json"
        d = json.loads(f.read_text())
        d["engine_comm"] = "strawmann"
        f.write_text(json.dumps(d))
        self.assertEqual(cmp.column_title("sm-sift-perf"), "strawmANN")

        # Qdrant keeps its version beside the engine name.
        self.fx.label("qd-sift-perf", [_row("W3", 900)], good_stamp(), CONF_T3, ())
        f = cmp.ROOT / "bench/results/qd-sift-perf/run.json"
        d = json.loads(f.read_text())
        d["engine_comm"] = "qdrant"
        d["qdrant"] = {"version": "1.19.1-dev"}
        f.write_text(json.dumps(d))
        self.assertEqual(cmp.column_title("qd-sift-perf"), "Qdrant 1.19")

        # A run predating `engine_comm` still names itself.
        self.fx.label("ancient", [_row("W3", 900)], good_stamp(), CONF_T3, ())
        f = cmp.ROOT / "bench/results/ancient/run.json"
        d = json.loads(f.read_text())
        d.pop("engine_comm", None)
        f.write_text(json.dumps(d))
        self.assertEqual(cmp.column_title("ancient"), "ancient")

    def test_the_block_prose_names_engines_like_its_header(self):
        """A header saying `strawmann` over a note saying `sm-sift-perf`
        makes the reader work out that they are the same run."""
        cmp = self.m["compare"]
        for lab, eng in (("sm-sift-perf", "strawmann"), ("qd-sift-perf", "qdrant")):
            self.fx.label(lab, [_row("W3", 1000)], good_stamp(), CONF_T3, ())
            f = cmp.ROOT / "bench/results" / lab / "run.json"
            d = json.loads(f.read_text())
            d["engine_comm"] = eng
            f.write_text(json.dumps(d))
        block = cmp.header_block("sm-sift-perf", "qd-sift-perf",
                                 cmp.load("sm-sift-perf"), cmp.load("qd-sift-perf"))
        self.assertIn("strawmANN", block)
        self.assertNotIn("sm-sift-perf", block)
        self.assertNotIn("qd-sift-perf", block)

    def test_the_full_table_names_engines_as_the_header_does(self):
        """README said `strawmann` / `qdrant 1.20` and the documents the raw
        labels; both now say strawmANN and Qdrant, as the page does."""
        cmp = self.m["compare"]
        for lab, eng in (("sm-sift-perf", "strawmann"), ("qd-sift-perf", "qdrant-dev-e5fa")):
            self.fx.label(lab, [_row("W3", 1000)], good_stamp(), CONF_T3, ())
            f = cmp.ROOT / "bench/results" / lab / "run.json"
            d = json.loads(f.read_text())
            d["engine_comm"] = eng
            f.write_text(json.dumps(d))
        block = cmp.full_block("sm-sift-perf", "qd-sift-perf",
                               cmp.load("sm-sift-perf"), cmp.load("qd-sift-perf"))
        self.assertIn("| strawmANN qps | Qdrant qps |", block)
        self.assertIn("recall missing: strawmANN, Qdrant |", block)

    def test_the_block_prose_names_a_renamed_qdrant_binary_qdrant(self):
        """1102's README read `[qdrant-dev-e5fa: qps over the 60.6 s ...]`:
        the header called the copy `qdrant`, the prose its process name."""
        cmp = self.m["compare"]
        for lab, eng in (("sm-sift-perf", "strawmann"), ("qd-sift-perf", "qdrant-dev-e5fa")):
            self.fx.label(lab, [_row("W3", 1000)], good_stamp(), CONF_T3, ())
            f = cmp.ROOT / "bench/results" / lab / "run.json"
            d = json.loads(f.read_text())
            d["engine_comm"] = eng
            f.write_text(json.dumps(d))
        self.assertEqual(cmp.engine_name("qd-sift-perf"), "qdrant")
        self.assertEqual(cmp.engine_name("sm-sift-perf"), "strawmann")
        block = cmp.header_block("sm-sift-perf", "qd-sift-perf",
                                 cmp.load("sm-sift-perf"), cmp.load("qd-sift-perf"))
        self.assertNotIn("qdrant-dev", block)
        self.assertNotIn("qd-sift-perf", block)

    def test_parity_band_refuses_a_floor_from_another_dataset(self):
        """A floor stamped with another dataset does not band these rows.

        dbpedia-openai-100K printed `1.00x` on W10-ef256 against a spread
        measured on sift1m at a twelfth the dimension.
        """
        cmp = self.m["compare"]
        noise = cmp.ROOT / "bench/results/noise.json"
        noise.parent.mkdir(parents=True, exist_ok=True)

        # `arms` throughout: this test is about the dataset axis, and an
        # unattributed floor is refused on the engine axis regardless (see
        # `test_parity_band_refuses_a_floor_from_one_engine`).
        both = ["a", "b"]

        # Dataset unstamped: usable, so the band comes back.
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6},
                                     "arms": both}))
        self.fx.label("a", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        self.assertIsNotNone(cmp.parity_band("W3", "a", "b"))

        # Stamped with this run's dataset: still usable.
        ds = cmp.dataset_spec_of("a", "b").get("name")
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6},
                                     "dataset": ds, "arms": both}))
        self.assertIsNotNone(cmp.parity_band("W3", "a", "b"))

        # Stamped with another dataset: refused.
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6},
                                     "dataset": "some-other-corpus", "arms": both}))
        self.assertIsNone(cmp.parity_band("W3", "a", "b"))

        # A row the floor never covered is never banded.
        self.assertIsNone(cmp.parity_band("W99", "a", "b"))

    def test_parity_band_refuses_a_floor_from_another_environment(self):
        """A floor measured on a different machine does not band these rows.

        Qdrant's saturating row read 10,313 against a twelve-run
        aggregate of 14,716 and was taken for a 30% regression. The aggregate
        was measured with SMT off and the run with it on; strawmANN moved 1.5%
        across the same change and Qdrant 30%, so there is not even a
        correction factor. Nothing refused it because nothing carried the hash
        where a tool could see it (findings 46).
        """
        cmp = self.m["compare"]
        noise = cmp.ROOT / "bench/results/noise.json"
        noise.parent.mkdir(parents=True, exist_ok=True)
        both = ["a", "b"]
        base = {"rsd": {"W3": 0.01}, "reps": {"W3": 6}, "arms": both}

        self.fx.label("a", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1000)], good_stamp(), CONF_T3, ())

        def stamp_env(label, value):
            f = cmp.ROOT / "bench/results" / label / "run.json"
            d = json.loads(f.read_text())
            d["env_hash"] = value
            f.write_text(json.dumps(d))

        # Floor unstamped: predates the stamp, stays usable.
        noise.write_text(json.dumps(base))
        stamp_env("a", "smt-on-hash")
        stamp_env("b", "smt-on-hash")
        self.assertIsNotNone(cmp.parity_band("W3", "a", "b"))

        # Floor from this environment: usable.
        noise.write_text(json.dumps({**base, "env_hash": "smt-on-hash"}))
        self.assertIsNotNone(cmp.parity_band("W3", "a", "b"))

        # Floor from another environment: refused.
        noise.write_text(json.dumps({**base, "env_hash": "smt-off-hash"}))
        self.assertIsNone(cmp.parity_band("W3", "a", "b"))

        # A run that does not know its own environment cannot contradict the
        # floor, so the floor is still used -- permissive where it cannot know,
        # like the dataset rule, and refusing only on a disagreement.
        stamp_env("a", None)
        stamp_env("b", None)
        self.assertIsNotNone(cmp.parity_band("W3", "a", "b"))

        # One arm disagreeing is enough: a ratio is both arms' spread.
        stamp_env("a", "smt-on-hash")
        self.assertIsNone(cmp.parity_band("W3", "a", "b"))

    def test_parity_band_refuses_a_floor_from_one_engine(self):
        """A ratio's band is both arms' spread, and one arm's is not it.

        Findings 38: `noise.json` here is six passes of strawmANN and gave W3
        an RSD of 0.46%, while Qdrant's own spread on that row is 13.16% over
        twelve runs. The single-query row read 1.11x and then 1.26x
        with nothing changed but the draw, and the band said neither
        was noise.
        """
        cmp = self.m["compare"]
        noise = cmp.ROOT / "bench/results/noise.json"
        noise.parent.mkdir(parents=True, exist_ok=True)
        self.fx.label("a", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1000)], good_stamp(), CONF_T3, ())

        # Both arms measured: banded.
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6},
                                     "arms": ["a", "b"]}))
        self.assertIsNotNone(cmp.parity_band("W3", "a", "b"))
        self.assertEqual(cmp.unbanded_banner("a", "b"), [])

        # One arm measured: refused, and the page says whose it was.
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6},
                                     "arms": ["a"]}))
        self.assertIsNone(cmp.parity_band("W3", "a", "b"))
        self.assertIn("spread on disk is a's alone", " ".join(cmp.unbanded_banner("a", "b")))

        # Unattributed: also refused. Unlike a missing `dataset`, a missing
        # `arms` cannot mean "maybe both": a floor is one label's repetitions.
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6}}))
        self.assertIsNone(cmp.parity_band("W3", "a", "b"))
        self.assertIn("does not record which engine",
                      " ".join(cmp.unbanded_banner("a", "b")))

        # Another environment: `parity_band` refused it while the banner said
        # nothing, so the table printed bare ratios with no reason given.
        for lbl in ("a", "b"):
            rj = cmp.ROOT / "bench/results" / lbl / "run.json"
            rj.write_text(json.dumps({**json.loads(rj.read_text()), "env_hash": "e1"}))
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6},
                                     "arms": ["a", "b"], "env_hash": "e2"}))
        self.assertIsNone(cmp.parity_band("W3", "a", "b"))
        self.assertIn("another environment hash", " ".join(cmp.unbanded_banner("a", "b")))

    def test_a_ratio_inside_the_band_reads_parity_not_a_number(self):
        cmp = self.m["compare"]
        noise = cmp.ROOT / "bench/results/noise.json"
        noise.parent.mkdir(parents=True, exist_ok=True)
        noise.write_text(json.dumps({"rsd": {"W3": 0.01}, "reps": {"W3": 6},
                                     "arms": ["a", "b"]}))
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9815))]
        rows, _ = self._joined([_row("W3", 2000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(),
                               sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "parity")
        self.assertIn("no measured difference, not a small one",
                      rows["W3"].note_text)

    def test_conformance_block_drops_the_dashes_of_an_old_tier_detail(self):
        """A row written before the differ dropped its em dashes still has them."""
        cmp = self.m["compare"]
        self.fx.label("a", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        conf = cmp.ROOT / "bench/results/a/conformance.json"
        conf.write_text(json.dumps({
            "tiers": [{"tier": "T3", "passed": True,
                       "detail": "recall@10 CIs overlap \u2014 QPS is comparable"}],
            "tier_reached": "T3", "licenses_perf": True, "hash": "abc"}))
        row = next(ln for ln in cmp.conformance_block("a", "b") if ln.startswith("| T3 "))
        self.assertNotIn("\u2014", row)
        self.assertIn("CIs overlap, QPS is comparable", row)

    def test_conformance_block_escapes_the_pipes_in_a_tier_detail(self):
        """The differ writes `|` as a field separator inside `detail`."""
        cmp = self.m["compare"]
        self.fx.label("a", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        conf = cmp.ROOT / "bench/results/a/conformance.json"
        conf.write_text(json.dumps({
            "tiers": [{"tier": "T1", "passed": True,
                       "detail": "max=0 | ids agree | vs oracle 1.5e-5"}],
            "tier_reached": "T1", "licenses_perf": True, "hash": "abc"}))
        block = cmp.conformance_block("a", "b")
        row = next(ln for ln in block if ln.startswith("| T1 "))
        # Split on delimiters the escape did not neutralise: leading empty,
        # three cells, trailing empty.
        self.assertEqual(len(re.split(r"(?<!\\)\|", row)), 5)
        self.assertIn(r"\|", row)
        self.assertIn("licenses performance claims", block[-1])

    def test_scope_line_names_the_dimension_the_ratios_belong_to(self):
        cmp = self.m["compare"]
        self.fx.label("a", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        line = cmp.scope_line("a", "b")
        self.assertIn(cmp.dataset_spec_of("a", "b")["name"], line)
        self.assertIn("These ratios are this dimension's", line)
        # And the dimension itself, whenever the run recorded one.
        self.fx.label("c", [_row("W3", 1000)], good_stamp(), CONF_T3, ())
        meta = json.loads((cmp.ROOT / "bench/results/c/run.json").read_text())
        meta["dataset"]["dim"] = 1536
        (cmp.ROOT / "bench/results/c/run.json").write_text(json.dumps(meta))
        self.assertIn("d=1536", cmp.scope_line("c", "c"))
