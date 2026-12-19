#!/usr/bin/env python3
"""Unit tests: compare.py's joins and its refusals."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    CONF_T2,
    CONF_T3,
    ComparisonCase,
    N,
    _row,
    _sweep,
    good_stamp,
)

from workloads import stamp_hash


class CompareTests(ComparisonCase):
    def test_the_share_of_the_append_the_search_covered_survives_the_trim(self):
        """Stripped whole as the complement of `write overlap`, which it is not:
        the front page read "[append 2,000 points/s]" for a search that was
        there for 11% of the write."""
        trim = self.m["compare"].trim_row_note
        note = ("concurrent append of synthetic vectors; recall not measured; search "
                "finished 22.2 s before the append did (11% of the append was covered); "
                "append 2,000 points/s")
        self.assertEqual(trim(note), "search covered 11% of the append; append 2,000 points/s")
        # A note from before the percentage was recorded loses the seconds as before.
        self.assertEqual(trim("search finished 13.9 s before the append did; "
                              "append 2,000 points/s"), "append 2,000 points/s")

    def test_segment_confound_counts_graphs_where_it_can(self):
        """"Held 2 segments" against 1 was a caveat about nothing when the
        second was the empty appendable; read back per segment, it says so."""
        cmp = self.m["compare"]

        def pair(qd):
            self.fx.label("a", [], good_stamp(),
                          collections=[{"collection": "bench2", "segments_count": 1}])
            self.fx.label("b", [], good_stamp(),
                          collections=[{"collection": "bench2", **qd}])
            return cmp.segment_confound("a", "b")

        self.assertEqual(pair({"segments_count": 2, "populated_segments_count": 1}), "")
        four = pair({"segments_count": 5, "populated_segments_count": 4})
        self.assertIn("b held 5 segments (4 populated)", four)
        self.assertIn("read back per segment", four)
        # Captured before the per-segment read-back: the old upper-bound caveat.
        old = pair({"segments_count": 2})
        self.assertIn("b held 2 segments", old)
        self.assertIn("upper bound", old)

    def test_ratio_only_at_equal_recall(self):
        sw_a = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9815))]
        sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9820))]
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw_a, sweeps_b=sw_b)
        self.assertEqual(rows["W3"].ratio, "2.00x", rows["W3"].note_text)

    def test_a_zero_qps_side_is_no_ratio(self):
        """qa == 0 reached `band_side` and its log(0) where a floor exists."""
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9815))]
        rows, _ = self._joined([_row("W3", 0)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "-")

    def test_no_ratio_when_recall_unequal(self):
        sw_a = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9815))]
        sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9988))]
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw_a, sweeps_b=sw_b)
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertIn("recall unequal", rows["W3"].note_text)

    #: h-and-m 1102's T3 detail, verbatim: passed on a matched pair of widths,
    #: apart at the shared ef 128.
    T3_APART = ("strawmann ef 128 n=10000 recall@1=0.9997 recall@10=0.9988 [0.9979,0.9993] "
                "recall@100=n/a MRDE=1.9452e-4 | qdrant ef 256 n=10000 recall@1=0.9995 "
                "recall@10=0.9984 [0.9975,0.9991] recall@100=n/a MRDE=2.2695e-4 | recall@10 "
                "CIs overlap \u2014 QPS is comparable at matched recall | at the shared ef 128 "
                "they did not overlap: strawmann 0.9988 [0.9979,0.9993] qdrant 0.9969 "
                "[0.9956,0.9978]")

    def test_t3_split_reads_the_shared_ef_and_the_matched_pair(self):
        split = self.m["compare"].t3_split
        conf = {"tiers": [{"tier": "T3 ANN statistical equivalence", "detail": self.T3_APART}]}
        self.assertEqual(split(conf), {"ef": 128, "strawmann": 0.9988, "qdrant": 0.9969,
                                       "matched": (128, 256)})
        overlap = {"tiers": [{"tier": "T3 ANN statistical equivalence",
                              "detail": "strawmann ef 128 ... | recall@10 CIs overlap"}]}
        self.assertIsNone(split(overlap))
        self.assertIsNone(split(CONF_T3))  # no tiers recorded

    def test_a_ratio_t3_found_apart_in_recall_says_so_and_stays(self):
        """h-and-m 1102 printed W4 0.82x with nothing said: within RECALL_TOL,
        and T3 had strawmANN's recall above Qdrant's at that ef."""
        conf = {**CONF_T3, "tiers": [{"tier": "T3 ANN statistical equivalence",
                                      "passed": True, "detail": self.T3_APART}]}
        sw_a = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9988))]
        sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9970))]
        rows, _ = self._joined([_row("W4", 4663), _row("W6", 4000, collection="bench6")],
                               [_row("W4", 5663), _row("W6", 4000, collection="bench6")],
                               good_stamp(), good_stamp(), conf_a=conf, conf_b=conf,
                               sweeps_a=sw_a, sweeps_b=sw_b)
        self.assertEqual(rows["W4"].ratio, "0.82x")
        self.assertIn("[T3: recall apart at ef 128, strawmann higher (0.9988 vs 0.9969); "
                      "equal recall is strawmann ef 128 vs qdrant ef 256]", rows["W4"].note_text)
        # Not on a collection T3 did not measure.
        self.assertNotIn("T3: recall apart", rows["W6"].note_text)

    def test_the_landing_caption_says_t3_put_one_engines_recall_ahead(self):
        """The landing page drew h-and-m W4's 0.82x as a red bar with nothing
        said; the full table's note does not reach it."""
        conf = {**CONF_T3, "tiers": [{"tier": "T3 ANN statistical equivalence",
                                      "passed": True, "detail": self.T3_APART}]}
        sw_a = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9988))]
        sw_b = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9970))]
        _rows, cmp = self._joined([_row("W4", 4663)], [_row("W4", 5663)], good_stamp(),
                                  good_stamp(), conf_a=conf, conf_b=conf,
                                  sweeps_a=sw_a, sweeps_b=sw_b)
        panel = cmp.landing_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertIn("strawmANN&#x27;s recall is higher (T3): compare at equal recall", panel)

    def test_the_t3_note_is_only_at_the_shared_ef(self):
        conf = {**CONF_T3, "tiers": [{"tier": "T3 ANN statistical equivalence",
                                      "passed": True, "detail": self.T3_APART}]}
        sweep = {"points": [{"ef": 256, "exact": False, "recall_at_1": 0.9,
                             "recall_at_10": 0.999, "smoke_qps": 1.0}]}
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.99, **sweep))]
        rows, _ = self._joined([_row("W10-ef256", 3000, ef=256)],
                               [_row("W10-ef256", 3000, ef=256)],
                               good_stamp(), good_stamp(), conf_a=conf, conf_b=conf,
                               sweeps_a=sw, sweeps_b=sw)
        self.assertNotEqual(rows["W10-ef256"].ratio, "-", rows["W10-ef256"].note_text)
        self.assertNotIn("T3: recall apart", rows["W10-ef256"].note_text)

    def test_no_ratio_when_recall_missing(self):
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp())
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertIn("recall missing", rows["W3"].note_text)

    def test_no_ratio_when_both_recalls_are_below_the_floor(self):
        # Binary quantization at d=128: 0.0273 against 0.0265 is *equal* to well
        # inside RECALL_TOL, so the equality rule licenses a ratio comparing how
        # fast two engines return the wrong answer. The floor refuses it.
        w7 = dict(collection="bench7", quantization_oversampling=4.0, quantization_rescore=True)
        q = dict(oversampling=4.0, rescore=True)
        sw_a = [("recall.sift1m.bench7.json", _sweep("bench7", "sift1m", 0.0273, **q))]
        sw_b = [("recall.sift1m.bench7.json", _sweep("bench7", "sift1m", 0.0265, **q))]
        rows, _ = self._joined([_row("W7", 3564, **w7)], [_row("W7", 5050, **w7)],
                               good_stamp(), good_stamp(), sweeps_a=sw_a, sweeps_b=sw_b)
        self.assertEqual(rows["W7"].ratio, "-")
        self.assertIn("recall below the usable floor", rows["W7"].note_text)

    def test_ratio_survives_the_floor_where_the_encoding_works(self):
        # The same row and the same encoding at d=1536, where recall is 0.90 for
        # both. The rule that refuses the row above must not refuse this one:
        # the sentence it replaced was hard-coded to d=128 and fired here too.
        w7 = dict(collection="bench7", quantization_oversampling=4.0, quantization_rescore=True)
        q = dict(oversampling=4.0, rescore=True)
        sw_a = [("recall.sift1m.bench7.json", _sweep("bench7", "sift1m", 0.9076, **q))]
        sw_b = [("recall.sift1m.bench7.json", _sweep("bench7", "sift1m", 0.9086, **q))]
        rows, _ = self._joined([_row("W7", 4423, **w7)], [_row("W7", 4667, **w7)],
                               good_stamp(), good_stamp(), sweeps_a=sw_a, sweeps_b=sw_b)
        self.assertEqual(rows["W7"].ratio, "0.95x", rows["W7"].note_text)

    def test_the_conformance_badge_is_the_pairs_own_tier(self):
        """README's badge was a hand-typed `T0 -> T4` that no run checked."""
        cmp = self.m["compare"]
        self.fx.label("a", [_row("W3", 1)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1)], good_stamp(), CONF_T3, ())
        badge = cmp.conformance_badge("a", "b", "sift1m")
        tier = cmp.conformance_tier("a", "b")
        self.assertTrue(tier and tier.startswith("T"))
        self.assertIn(f"T0 to {tier} pass", badge)
        self.assertIn(f"T0%20%E2%86%92%20{tier}-2ea44f", badge)
        self.fx.label("a", [_row("W3", 1)], good_stamp(), CONF_T2, ())
        self.fx.label("b", [_row("W3", 1)], good_stamp(), CONF_T2, ())
        self.assertIn("not licensed", cmp.conformance_badge("a", "b", "sift1m"))

    def test_the_recall_tolerance_in_prose_is_recall_tol(self):
        """The prose hard-coded 0.01 beside the constant it describes."""
        cmp = self.m["compare"]
        self.fx.label("a", [_row("W3", 1)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1)], good_stamp(), CONF_T3, ())
        with mock.patch.object(self.m["compare_markdown"], "RECALL_TOL", 0.02):
            block = cmp.full_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertIn("within 0.02", block)

    def test_one_latency_format_and_one_throughput_unit(self):
        """`_dur`, `_us` and `latency_cell` differed on the thousands
        separator; the README footer said queries/second, the charts q/s."""
        cmp = self.m["compare"]
        self.assertEqual(cmp.fmt_us(1_234_567.0), "1.23 s")
        self.assertEqual(cmp.fmt_us(414_424_200.0), "414.42 s")
        self.assertEqual(cmp.fmt_us(1_234.0), "1.23 ms")
        self.assertEqual(cmp.fmt_us(999.0), "999 µs")
        self.assertEqual(cmp.latency_cell({"client_p50_us": 1_234_567.0}), "1.23 s / ?")
        self.fx.label("a", [_row("W3", 1)], good_stamp(), CONF_T3, ())
        self.fx.label("b", [_row("W3", 1)], good_stamp(), CONF_T3, ())
        block = cmp.header_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertNotIn("queries/second", block)
        self.assertIn("qps", block)

    def test_a_landing_ratio_of_one_is_even_not_a_loss(self):
        cmp = self.m["compare"]
        self.assertIn('class="ratio even"', cmp.landing_ratio_cell("1.00x"))
        self.assertIn('class="ratio even"', cmp.landing_ratio_cell("0.999x"))
        self.assertEqual(cmp.landing_ratio_cell(cmp.Ratio.measured(1.004)),
                         cmp.landing_ratio_cell("1.00x"))
        self.assertIn('class="ratio lose"', cmp.landing_ratio_cell("0.99x"))
        self.assertIn('class="ratio win"', cmp.landing_ratio_cell("1.01x"))

    def test_a_rows_ratio_carries_its_number(self):
        cmp = self.m["compare"]
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.9815))]
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "2.00x")
        self.assertEqual(rows["W3"].ratio.value, 2.0)
        rows, _ = self._joined([_row("W3", 4001)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "2.00x")
        self.assertEqual(rows["W3"].outcome.value, 4001 / 2000)
        self.assertEqual(cmp.Ratio.of(rows["W3"].ratio).value, 4001 / 2000)
        self.assertIsNone(cmp.Ratio.of("parity").value)
        self.assertEqual(cmp.Ratio.of("1,234.50x").value, 1234.5)

    def test_compare_full_is_per_dataset_and_only_sift1m_owns_the_readme(self):
        cmp = self.m["compare"]
        self.assertIn(("README.md", "compare-table"), cmp.blocks_targets("sift1m"))
        self.assertIn(("README.md", "conformance-badge"), cmp.blocks_targets("sift1m"))
        head = dict(cmp.blocks_targets("sift1m"))
        self.assertIn("docs/comparison-sift1m.md", head)
        # Another dataset writes its own document and leaves the front page be.
        other = dict(cmp.blocks_targets("dbpedia-openai-100K-1536-angular"))
        self.assertNotIn("README.md", other)
        self.assertIn("docs/comparison-dbpedia-openai-100K-1536-angular.md", other)
        # No index target: a generated list of the files in `docs/` was a third
        # block to keep current for no reader it served.
        self.assertNotIn("docs/comparison.md", other)

    def test_recall_join_rejects_wrong_collection_and_dataset(self):
        # A `recall.json` from the differ's own `relevance` collection, and one
        # keyed to another dataset, must not speak for bench2 on SIFT.
        sw = [("recall.json", _sweep("relevance", "sift1m", 0.98)),
              ("recall.sift1m.bench2.json", _sweep("bench2", "dbpedia-openai-1m", 0.98))]
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertIsNone(rows["W3"].rec_a)
        self.assertEqual(rows["W3"].ratio, "-")

    def test_quantized_row_joins_its_own_collection(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98)),
              ("recall.sift1m.bench6.json", _sweep("bench6", "sift1m", 0.95))]
        rows, _ = self._joined([_row("W6", 4000, collection="bench6")],
                               [_row("W6", 2000, collection="bench6")],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertAlmostEqual(rows["W6"].rec_a, 0.95)
        self.assertEqual(rows["W6"].ratio, "2.00x")

    def test_stale_when_the_two_labels_ran_different_datasets(self):
        """`--dataset` makes this reachable, so the refusal has to be real.

        Two corpora at the same dimension and metric — dbpedia-openai-1m and
        dbpedia-openai-100K — would otherwise agree on every stamp key there
        is, and their ratio would be one engine's throughput over another's
        divided by a factor of ten in collection size.
        """
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        self.fx.label("a", [_row("W3", 4000)], good_stamp(), CONF_T3, sw,
                      dataset="dbpedia-openai-1m")
        self.fx.label("b", [_row("W3", 2000)], good_stamp(), CONF_T3, sw,
                      dataset="sift1m")
        cmp = self.m["compare"]
        cmp._RECALL_CACHE.clear()
        reasons = cmp.stale_reasons("a", "b")
        self.assertTrue(any(r.startswith("dataset:") for r in reasons), reasons)
        rows = {r.id: r for r in cmp.joined("a", "b", cmp.load("a"), cmp.load("b"))}
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertTrue(any(b.startswith("STALE") for b in cmp.banners("a", "b")))

    def test_stale_when_stamp_missing_or_differs(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)], None, good_stamp(),
                                 sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertTrue(any("no harness stamp" in r for r in cmp.stale_reasons("a", "b")))
        rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(metric="Cosine"), good_stamp(),
                                 sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertTrue(any("metric" in r for r in cmp.stale_reasons("a", "b")))
        self.assertTrue(any(b.startswith("STALE") for b in cmp.banners("a", "b")))

    def test_a_text_rows_tiers_read_per_engine_and_notes_are_not_failures(self):
        """`text-differ` lists T1 and T2 once per engine and marks Qdrant's
        delete property report-only. The table printed that line **FAIL**, and
        the tier map, keyed on the first word, never saw `passed`."""
        tiers = [
            {"tier": "T0 refusal statuses", "engine": "both", "passed": True, "skipped": False},
            {"tier": "T1 score value", "engine": "strawmann", "passed": True, "skipped": False},
            {"tier": "T2 tie-aware rank", "engine": "strawmann", "passed": True, "skipped": False},
            {"tier": "T1 score value", "engine": "qdrant", "passed": True, "skipped": False},
            # Written before the rename: `pass`, still read.
            {"tier": "T2 tie-aware rank", "engine": "qdrant", "pass": True, "skipped": False},
            {"tier": "M delete then compare", "engine": "qdrant", "passed": False,
             "skipped": True, "detail": "reported only"},
        ]
        conf = {**CONF_T2, "tiers": tiers, "licenses_comparative": True}
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), conf, conf, [], [])
        block = "\n".join(cmp.conformance_block("a", "b"))
        self.assertIn("note (reported only) (qdrant)", block)
        self.assertNotIn("**FAIL**", block)
        self.assertTrue(cmp.licence("a", "b")["scores_agree"])
        failed = {**conf, "tiers": [*tiers[:3], {**tiers[3], "passed": False}, tiers[4]]}
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), failed, failed, [], [])
        self.assertFalse(cmp.licence("a", "b")["scores_agree"])

    def test_an_advisory_tier_reads_advisory_and_does_not_gate(self):
        """The differ marks a tier `advisory`; an unmet one printed **FAIL**.
        A row without the key keeps today's reading."""
        tiers = [
            {"tier": "T1 score value", "passed": True},
            {"tier": "T2 tie-aware rank", "passed": True},
            {"tier": "T2 ordering", "passed": False, "advisory": True, "detail": "x"},
        ]
        conf = {**CONF_T2, "tiers": tiers}
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), conf, conf, [], [])
        block = "\n".join(cmp.conformance_block("a", "b"))
        self.assertIn("advisory, not met (reported only)", block)
        self.assertNotIn("**FAIL**", block)
        self.assertTrue(cmp.licence("a", "b")["scores_agree"])
        old = {**conf, "tiers": [*tiers[:2], {k: v for k, v in tiers[2].items() if k != "advisory"}]}
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), old, old, [], [])
        self.assertIn("**FAIL**", "\n".join(cmp.conformance_block("a", "b")))
        self.assertFalse(cmp.licence("a", "b")["scores_agree"])

    def test_the_text_index_note_needs_no_results_on_a_vector_or_empty_host(self):
        """The readme gate renders the blocks for labels that may not exist on
        the host; the note loaded them strictly and the gate exited."""
        cmp = self.m["compare"]
        self.assertEqual(cmp.text_index_note("nobody", "nowhere"), "")

    def test_a_renamed_qdrant_binary_still_titles_its_column_qdrant(self):
        cmp = self.m["compare"]
        d = Path(self.tmp.name) / "bench/results/qd"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"engine_comm": "qdrant-dev-24f6",
                                                "qdrant": {"version": "1.19.3-dev"}}))
        self.assertEqual(cmp.column_title("qd"), "Qdrant 1.19")

    def test_the_document_names_engines_by_their_run_not_their_label(self):
        """comparison-sift1m.md's storage table and environment line printed
        `sm-sift-perf-1201` where every other table said strawmANN."""
        cmp = self.m["compare"]
        for lbl, comm in (("sm-x", "strawmann"), ("qd-x", "qdrant-dev-24f6")):
            d = Path(self.tmp.name) / "bench/results" / lbl
            d.mkdir(parents=True)
            (d / "run.json").write_text(json.dumps({"engine_comm": comm}))
        rows = {"W3": {"id": "W3", "load_start": 10}}
        with mock.patch.object(self.m["compare_markdown"], "gate_of", return_value="pass"):
            note = cmp.environment_note("sm-x", "qd-x", rows, rows)
        self.assertIn("**strawmANN**", note)
        self.assertIn("**Qdrant**", note)
        self.assertNotIn("sm-x", note)
        # One renaming routine, token-bounded: never inside a path or a longer id.
        names = {"sm": "strawmANN"}
        self.assertEqual(cmp.as_names("sm ran; bench/results/sm; sm-sift", names),
                         "strawmANN ran; bench/results/sm; sm-sift")

    def test_a_text_corpus_gets_a_bm25_panel(self):
        """The landing page's BM25 section: W15's rows, nDCG@10 in the caption,
        and which Qdrant text index served them, in place of the vector
        panel's frontier and dimension."""
        cmp, rec = self.m["compare"], self.m["recall"]
        rows = lambda q: [_row("W15", q, ef=None, collection="bench15"),
                          _row("W15-sat", 10 * q, ef=None, collection="bench15")]
        seg = [{"collection": "bench15", "segments": [
            {"points": 5183, "indexed": 5183, "type": "indexed", "appendable": False}]}]
        conf = {**CONF_T3, "metric": "BM25", "dataset": "scifact", "licenses_comparative": True}
        self.fx.label("a", rows(4917), good_stamp(), conf, dataset="scifact")
        d = self.fx.label("b", rows(2960), good_stamp(), conf, dataset="scifact", collections=seg)
        meta = json.loads((d / "run.json").read_text())
        meta["qdrant"] = {"version": "1.19.3-dev"}
        (d / "run.json").write_text(json.dumps(meta))
        for lbl in ("a", "b"):
            rec.text_recall_path(lbl).write_text(json.dumps({"dataset": "scifact", "variants": {
                "k1.2-b0.75": {"k1": 1.2, "b": 0.75, "parity": None, "limit": 10, "recall": 1.0,
                               "semantic": {"ndcg_at_10": 0.6886, "mrr_at_10": 0.65}}}}))
        cmp._RECALL_CACHE.clear()
        self.assertIn(("docs/index.html", "landing-scifact"), cmp.blocks_targets("scifact"))
        panel = cmp.landing_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertIn("BM25, 5,183 documents, 300 queries", panel)
        self.assertIn("One query at a time<small>single client; nDCG@10 0.6886 / 0.6886", panel)
        self.assertIn("served BM25 from optimized segments only", panel)
        self.assertNotIn("At equal recall", panel)
        self.assertNotIn("dimension", panel)

    def test_licence_banner_when_not_comparative(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), CONF_T2, CONF_T2, sw, sw)
        bl = cmp.blocks_for("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertIn("NOT A LICENSED COMPARATIVE CLAIM", bl["compare-table"])
        self.assertIn("NOT A LICENSED COMPARATIVE CLAIM", bl["compare-full"])
        # No conformance row at all -> UNLICENSED.
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), None, None, sw, sw)
        banner = cmp.licence("a", "b")["banner"]
        self.assertIn("UNLICENSED", banner)
        # And it says how to get the licence without re-measuring. §8's differ
        # runs last, so a run stopped early loses the licence for rows that are
        # otherwise complete -- the dbpedia-openai-1m run lost
        # nine hours of good rows to a phase that takes half an hour on its
        # own. The banner names that half hour.
        self.assertIn("--skip strawmann", banner)
        self.assertIn("--skip qdrant", banner)
        self.assertIn("--strawmann-label a", banner)
        self.assertIn("--qdrant-label b", banner)

    def test_the_recovery_command_carries_the_qdrant_the_rows_ran(self):
        """`--qdrant-binary` defaults to the pinned image.

        Omitting it licenses rows measured against a source-built Qdrant with
        a conformance row taken against `qdrant/qdrant:v1.19.0`, and nothing
        downstream compares `conformance.json`'s `qdrant_version` with the one
        in `run.json`. The dbpedia-openai-1m night ran 1.19.1-dev natively, so
        the first version of this banner would have caused exactly that.
        """
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), None, None, sw, sw)
        native = {"dataset": {"name": "sift1m"},
                  "qdrant": {"binary": "/x/target/release/qdrant",
                             "version": "1.19.1-dev"}}
        (cmp.ROOT / "bench/results" / "b" / "run.json").write_text(json.dumps(native))
        banner = cmp.licence("a", "b")["banner"]
        self.assertIn("--qdrant-binary /x/target/release/qdrant", banner)
        self.assertIn("different Qdrant", banner)

        # A run that used the image needs no flag, and gets no warning.
        (cmp.ROOT / "bench/results" / "b" / "run.json").write_text(json.dumps(
            {"dataset": {"name": "sift1m"},
             "qdrant": {"image": "qdrant/qdrant:v1.19.0", "binary": None}}))
        image = cmp.licence("a", "b")["banner"]
        self.assertNotIn("--qdrant-binary", image)
        self.assertNotIn("different Qdrant", image)

    def test_header_block_keeps_contamination_and_refusals(self):
        # A contaminated arm refuses the ratio (`decisions.md`: the per-row
        # foreign-load flag is a hard gate), and the header block says so.
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        rows, cmp = self._joined([_row("W3", 4000, foreign="rustc(100%)")],
                                 [_row("W3", 2000)], good_stamp(), good_stamp(),
                                 sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertIn("contaminated", rows["W3"].refusal)
        hb = cmp.header_block("a", "b", cmp.load("a"), cmp.load("b"))
        self.assertIn("contaminated: rustc(100%)", hb)
        self.assertNotIn("2.00x", hb)
        # The clean pair still ratios, and carries no refusal.
        rows, _ = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "2.00x")
        self.assertEqual(rows["W3"].refusal, "")

    def test_header_block_names_the_recorded_qdrant_version(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        # No version recorded: the label alone, not a hardcoded `1.19`.
        self.assertEqual(cmp.column_title("b"), "b")
        self.assertNotIn("1.19", cmp.header_block("a", "b", cmp.load("a"), cmp.load("b")))
        d = Path(self.tmp.name) / "bench/results/b/run.json"
        meta = json.loads(d.read_text())
        meta["qdrant"] = {"version": "1.20.3"}
        d.write_text(json.dumps(meta))
        self.assertEqual(cmp.column_title("b"), "Qdrant 1.20")
        self.assertIn("Qdrant 1.20", cmp.header_block("a", "b", cmp.load("a"), cmp.load("b")))

    # --- per-row build identity (env.txt / run.json are rewritten per invocation) ---

    def test_rows_from_two_builds_are_stale(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        b1 = dict(engine_build="abc", engine_binary="1111", isa_build="avx512",
                  optimize="ReleaseFast", profile="isolated", gate="pass")
        b2 = dict(b1, engine_binary="2222")   # W3 re-run on a rebuilt binary
        rows, cmp = self._joined([_row("W3", 4000, **b2), _row("W4", 8000, **b1)],
                                 [_row("W3", 2000, **b1), _row("W4", 4000, **b1)],
                                 good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual({k: r.ratio for k, r in rows.items()}, {"W3": "-", "W4": "-"})
        reasons = cmp.stale_reasons("a", "b")
        self.assertTrue(any("2 different builds" in r and r.startswith("a:") for r in reasons),
                        reasons)
        self.assertTrue(any(b.startswith("STALE") for b in cmp.banners("a", "b")))
        # One build per label: not stale, and rows without the fields (measured
        # before they existed) are unknown rather than a second build.
        rows, cmp = self._joined([_row("W3", 4000, **b1), _row("W4", 8000)],
                                 [_row("W3", 2000, **b1), _row("W4", 4000, **b1)],
                                 good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(cmp.stale_reasons("a", "b"), [])
        self.assertEqual(rows["W3"].ratio, "2.00x", rows["W3"].note_text)

    def test_gate_of_reads_the_rows_before_env_txt(self):
        cmp = self.m["compare"]
        d = self.fx.label("g", [_row("W3", 1, gate="FAIL"), _row("W4", 1, gate="FAIL")],
                          good_stamp())
        (d / "env.txt").write_text("checks passed\n")   # rewritten by a later gated run
        self.assertEqual(cmp.gate_of("g"), "FAIL")
        self.fx.label("g", [_row("W3", 1, gate="pass"), _row("W4", 1, gate="FAIL")], good_stamp())
        self.assertEqual(cmp.gate_of("g"), "mixed")
        self.fx.label("g", [_row("W3", 1), _row("W4", 1)], good_stamp())
        self.assertEqual(cmp.gate_of("g"), "pass")   # legacy rows: env.txt

    def test_no_output_row_is_not_ok(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        rows, _ = self._joined([_row("W3", None, status="no-output")], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertIn("W3", rows, "a no-output row must not vanish from the join")
        self.assertEqual(rows["W3"].sa, "no-output")
        self.assertIn("no output", rows["W3"].note_text)

    def test_open_and_closed_loop_results_are_incomparable_in_either_order(self):
        a, b = _row("W3", 100, load_mode="closed-loop"), _row("W3", 200, load_mode="open-loop")
        for left, right in ((a, b), (b, a)):
            rows, _ = self._joined([left], [right], good_stamp(), good_stamp())
            self.assertIn("load modes differ", rows["W3"].refusal)

    def test_open_loop_saturated_and_queueing(self):
        lat_sat = {"client_p50_us": 1_100_000.0, "server_p50_us": 300.0}
        lat_ok = {"client_p50_us": 500.0, "server_p50_us": 400.0}
        rows, _ = self._joined([_row("W4-rps2000", 1998, load_mode="open-loop", latency=lat_sat)],
                               [_row("W4-rps2000", 1990, load_mode="open-loop", latency=lat_ok)],
                               good_stamp(), good_stamp())
        self.assertEqual(rows["W4-rps2000"].ratio, "saturated")
        # The note leads with the absolute time the server does not account
        # for, because a client/server *ratio* shrinks as the engine slows: it
        # once read 23x for the engine with the lower absolute latency of the
        # two, purely because its server p50 was 6 µs.
        note = rows["W4-rps2000"].note_text
        self.assertIn("not server time", note)
        # Two decimals, because the note now fires on closed-loop rows too and
        # W13's are sub-millisecond: at one decimal it read "0.1 ms of the
        # client's 0.1 ms p50", which says nothing.
        self.assertIn("1,099.70 ms", note)
        rows, _ = self._joined([_row("W4-rps500", 500, load_mode="open-loop", latency=lat_ok)],
                               [_row("W4-rps500", 500, load_mode="open-loop", latency=lat_ok)],
                               good_stamp(), good_stamp())
        self.assertEqual(rows["W4-rps500"].ratio, "offered")

    def test_open_loop_row_still_honours_the_contamination_gate(self):
        # The open-loop branch answers "offered" in place of a ratio, and it
        # used to answer before the contamination gate was asked: the row read
        # as a served rate and left `refusal` empty, which is the flag
        # `report.py` reads for every *other* figure built from these rows. A
        # hard gate that holds for one column only is a soft one.
        lat_ok = {"client_p50_us": 500.0, "server_p50_us": 400.0}
        rows, _ = self._joined(
            [_row("W4-rps500", 500, load_mode="open-loop", latency=lat_ok,
                  foreign="rustc(100%)")],
            [_row("W4-rps500", 500, load_mode="open-loop", latency=lat_ok)],
            good_stamp(), good_stamp())
        self.assertEqual(rows["W4-rps500"].ratio, "-")
        self.assertIn("contaminated", rows["W4-rps500"].refusal)

    def test_env_mismatch_reported(self):
        self.fx.label("a", [_row("W3", 1)], good_stamp())
        d = self.fx.label("b", [_row("W3", 1)], good_stamp())
        meta = json.loads((d / "run.json").read_text())
        meta["upload_n"] = 50_000
        (d / "run.json").write_text(json.dumps(meta))
        notes = self.m["compare"].env_mismatch("a", "b")
        self.assertTrue(any("upload_n" in n for n in notes), notes)

    def test_readme_check_warns_not_fails_on_stale_results(self):
        # Blocks written by --write-readme match, so the check passes even
        # though the results are stale; the warning is printed to stderr.
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)], None, None,
                                 CONF_T2, CONF_T2, sw, sw)
        a, b = cmp.load("a"), cmp.load("b")
        blocks = cmp.blocks_for("a", "b", a, b)
        self.assertEqual(cmp.splice_readme(blocks, "sift1m"), 0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = cmp.readme_is_current(blocks, True, "a", "b")
        self.assertEqual(rc, 0)
        self.assertIn("STALE", err.getvalue())


    def _stale_blocks(self, conf, stamp):
        """Splice the blocks, then hand back ones that no longer match."""
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        _rows, cmp = self._joined([_row("W3", 4000)], [_row("W3", 2000)],
                                 stamp, stamp, conf, conf, sw, sw)
        a, b = cmp.load("a"), cmp.load("b")
        blocks = cmp.blocks_for("a", "b", a, b)
        self.assertEqual(cmp.splice_readme(blocks, "sift1m"), 0)
        drifted = {k: v + "\n\nhand-edited" for k, v in blocks.items()}
        return cmp, drifted

    def test_unpublishable_results_do_not_fail_the_readme_gate(self):
        """A block that may not be written may not be demanded either.

        `fullrun.render` calls `--write-readme` only when nothing refuses the
        results, so a STALE or UNLICENSED set can never have been rendered into
        these blocks. Failing the step for that asks for a file the publish gate
        forbids writing, and prints `compare.py --write-readme` as the remedy --
        which is the one thing §8 forbids for unlicensed rows.

        Found by the dbpedia-openai-1m run: stopped before its
        differ, it left measured rows, no conformance row, no per-dataset
        document, and a permanently red gate. `scripts/check.py` already
        promised this step "still passes, so a host holding old results can
        develop"; only the licence branch honoured it.
        """
        cmp, drifted = self._stale_blocks(CONF_T2, None)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = cmp.readme_is_current(drifted, True, "a", "b")
        self.assertEqual(rc, 0)
        out = err.getvalue()
        self.assertNotIn("--write-readme", out)
        self.assertIn("is stale", out)              # still reported
        self.assertIn("not failing for them", out)  # and says why it did not fail

    def test_a_publishable_stale_block_still_fails_the_readme_gate(self):
        """The gate this keeps: when the results *could* be written, drift is a
        failure, so the fix above cannot be widened into never failing."""
        cmp, drifted = self._stale_blocks(CONF_T3, good_stamp())
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = cmp.readme_is_current(drifted, True, "a", "b")
        self.assertEqual(rc, 1, err.getvalue())
        self.assertNotIn("not failing for them", err.getvalue())

    # --- per-row harness stamps (rows.json merges in place; run.json does not) ---

    def test_subset_rerun_leaves_unstamped_rows_without_ratio(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        old = good_stamp(queries=10_000)   # the harness before a subset re-run
        # Label b re-ran W3 only: run.json carries today's stamp, W3 was
        # measured under it, W4 still holds the row measured under `old`.
        rows, _ = self._joined([_row("W3", 4000), _row("W4", 8000)],
                               [_row("W3", 2000), _row("W4", 4000, stamp=old)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "2.00x", rows["W3"].note_text)
        self.assertEqual(rows["W4"].ratio, "-")
        self.assertIn("re-run under a different harness", rows["W4"].note_text)
        self.assertNotIn("recall", rows["W4"].note_text)

    def test_full_run_ratios_every_row(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        rows, _ = self._joined([_row("W3", 4000), _row("W4", 8000)],
                               [_row("W3", 2000), _row("W4", 4000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual({k: r.ratio for k, r in rows.items()}, {"W3": "2.00x", "W4": "2.00x"})

    def test_duration_rerun_with_larger_n_keeps_the_ratio_and_notes_the_n(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        # `--min-duration` re-ran a's W3 at 4x -n (the faster engine came in
        # short); b ran at the table's -n. qps is a rate: same stamp, ratio.
        rows, _ = self._joined([_row("W3", 4000, n=4 * N, notes=f"-n {4 * N} (4x the table's {N})")],
                               [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "2.00x", rows["W3"].note_text)
        self.assertNotIn("different harness", rows["W3"].note_text)
        self.assertEqual(rows["W3"].ra["n_requested"], 4 * N)
        self.assertIn(f"-n {4 * N}", rows["W3"].ra["notes"])
        # A stamp difference is still refused (a's row measured by an older harness).
        rows, _ = self._joined([_row("W3", 4000, stamp=good_stamp(queries=10_000))],
                               [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertIn("re-run under a different harness", rows["W3"].note_text)

    def test_row_without_stamp_is_refused_even_under_a_stamped_label(self):
        sw = [("recall.sift1m.bench2.json", _sweep("bench2", "sift1m", 0.98))]
        rows, _ = self._joined([_row("W3", 4000, stamp=None)], [_row("W3", 2000)],
                               good_stamp(), good_stamp(), sweeps_a=sw, sweeps_b=sw)
        self.assertEqual(rows["W3"].ratio, "-")
        self.assertIn("a: row has no harness stamp", rows["W3"].note_text)

    def test_stamp_hash_keys(self):
        self.assertEqual(stamp_hash(good_stamp()), stamp_hash(good_stamp(commit="zzz")),
                         "the commit is not a comparable field; STAMP_KEYS are")
        self.assertNotEqual(stamp_hash(good_stamp()), stamp_hash(good_stamp(metric="Cosine")))

    # --- W7: the sweep has to have searched the way the row did ---

    def test_w7_joins_only_a_sweep_at_its_own_quantization_params(self):
        w7 = dict(collection="bench7", quantization_oversampling=4.0, quantization_rescore=True)
        # A bench7 sweep that sent no quantization params (oversampling 1, the
        # engine's default): does not speak for W7 at 4x with rescore.
        sw1 = [("recall.sift1m.bench7.json", _sweep("bench7", "sift1m", 0.90))]
        rows, _ = self._joined([_row("W7", 4000, **w7)], [_row("W7", 2000, **w7)],
                               good_stamp(), good_stamp(), sweeps_a=sw1, sweeps_b=sw1)
        self.assertIsNone(rows["W7"].rec_a)
        self.assertEqual(rows["W7"].ratio, "-")
        # The same sweep taken at oversampling 4 with rescore: joins.
        sw4 = [("recall.sift1m.bench7.json",
                _sweep("bench7", "sift1m", 0.90, oversampling=4.0, rescore=True))]
        rows, _ = self._joined([_row("W7", 4000, **w7)], [_row("W7", 2000, **w7)],
                               good_stamp(), good_stamp(), sweeps_a=sw4, sweeps_b=sw4)
        # The join key is what this test is about. At 0.90 the recall clears
        # `RECALL_FLOOR`, so the row also gets its ratio: the refusal that used
        # to stand here was a hard-coded sentence about d=128, and this sweep
        # says 0.90.
        self.assertAlmostEqual(rows["W7"].rec_a, 0.90)
        self.assertEqual(rows["W7"].ratio, "2.00x")
        # And a row that sent nothing does not borrow the oversampled sweep.
        rows, _ = self._joined([_row("W7", 4000, collection="bench7")],
                               [_row("W7", 2000, collection="bench7")],
                               good_stamp(), good_stamp(), sweeps_a=sw4, sweeps_b=sw4)
        self.assertIsNone(rows["W7"].rec_a)
