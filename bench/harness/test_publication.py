#!/usr/bin/env python3
"""Unit tests: compare.py's joins and its refusals."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
from pathlib import Path
from unittest import mock

from harness_fixtures import (
    CONF_T2,
    CONF_T3,
    ComparisonCase,
    _row,
    fullrun_patch,
    repoint_fullrun,
)


class PublicationTests(ComparisonCase):
    def test_gate_verdict_has_one_definition(self):
        # `report.gate_pass_of` used to carry its own copy of this rule, which
        # is how an arm with 25 FAIL rows was published as `pass`.
        cmp = self.m["compare"]
        rep = importlib.import_module("report")
        rows = [_row("W3", 1, gate="FAIL"), _row("W11", 1, gate="pass")]
        self.assertEqual(cmp.gate_of_rows(rows), "mixed")
        self.assertFalse(rep.gate_pass_of(rows, "all checks passed"))
        # And it takes the mapping `load()` returns as readily as a list.
        self.assertEqual(cmp.gate_of_rows({r["id"]: r for r in rows}), "mixed")

    def test_env_txt_fallback_reads_the_last_verdict_in_the_file(self):
        # env.txt is appended per `workloads.py` invocation, so a file whose
        # first block failed and whose second passed describes rows measured
        # under both. Only rows with no `gate` field reach this path.
        cmp = self.m["compare"]
        legacy = [{"id": "W3", "qps": 1.0}]
        fail_then_pass = "1 check(s) failed\n...\nall checks passed\n"
        pass_then_fail = "all checks passed\n...\n1 check(s) failed\n"
        self.assertEqual(cmp.gate_of_rows(legacy, fail_then_pass), "pass")
        self.assertEqual(cmp.gate_of_rows(legacy, pass_then_fail), "FAIL")
        self.assertEqual(cmp.gate_of_rows(legacy, ""), "FAIL")

    def test_gate_verdict_comes_from_the_rows_not_from_env_txt(self):
        # `workloads.py run` rewrites env.txt and `fullrun` calls it twice per
        # arm, so a passing second invocation used to re-vouch for rows the
        # first had stamped FAIL. 25 of Qdrant's 26 sift1m rows.
        rep = importlib.import_module("report")
        passing_env = "all checks passed; this host is fit to produce published numbers"
        mixed = [_row("W3", 1, gate="FAIL"), _row("W11", 1, gate="pass")]
        self.assertFalse(rep.gate_pass_of(mixed, passing_env))
        self.assertTrue(rep.gate_pass_of([_row("W3", 1, gate="pass")], passing_env))
        self.assertFalse(rep.gate_pass_of([_row("W3", 1, gate="FAIL")], passing_env))
        # Rows from before the field existed still fall back to the file.
        legacy = [{"id": "W3", "qps": 1.0}]
        self.assertTrue(rep.gate_pass_of(legacy, passing_env))
        self.assertFalse(rep.gate_pass_of(legacy, "1 check(s) failed"))

    def test_a_failed_gate_on_any_row_is_a_reason_not_to_publish(self):
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/gated"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "rows.json").write_text(json.dumps(
            [_row("W3", 1, gate="FAIL"), _row("W4", 1, gate="pass")]))
        why = list(fr.publish_refusals("gated"))
        self.assertTrue(any("failed §7.1 gate" in r for r in why), why)
        # `reps=3`, to isolate the gate: a single pass is its own refusal below.
        (d / "rows.json").write_text(json.dumps([_row("W3", 1, gate="pass", reps=3)]))
        self.assertEqual(list(fr.publish_refusals("gated")), [])

    def test_a_failed_row_is_a_reason_not_to_publish(self):
        """laion 1111's five FAILED W16 rows replaced the clean 1109 page."""
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/failed"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "rows.json").write_text(json.dumps(
            [_row("W3", 1, reps=3), _row("W16-ef32", None, reps=3, status="FAILED")]))
        why = list(fr.publish_refusals("failed"))
        self.assertTrue(any("1 row(s) that did not measure (W16-ef32)" in r for r in why), why)
        (d / "rows.json").write_text(json.dumps(
            [_row("W3", 1, reps=3), _row("W4", None, reps=3, status="no-output")]))
        self.assertTrue(any("did not measure (W4)" in r for r in fr.publish_refusals("failed")))
        # A row the engine declined by name is a boundary, not a failure.
        (d / "rows.json").write_text(json.dumps(
            [_row("W3", 1, reps=3), _row("W9", None, reps=3, status="n/a")]))
        self.assertEqual(list(fr.publish_refusals("failed")), [])

    def test_a_row_the_fold_dropped_is_a_reason_not_to_publish(self):
        """W4 failed in one pass of three: the fold leaves it out of
        `rows.json`, and the pair published without the line."""
        import publish

        import aggregate
        root = self.fx.root / "bench/results"
        reps = ["sm-rep1", "sm-rep2", "sm-rep3"]
        with mock.patch.object(aggregate, "ROOT", self.fx.root):
            for bad in ("ok", "FAILED"):
                for rep in reps:
                    self.fx.label(rep, [_row("W3", 1), _row("W4", 1, status=(
                        bad if rep == "sm-rep2" else "ok"))], None)
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(aggregate.main(["aggregate.py", "sm", *reps]), 0)
                why = publish.publish_refusals("sm", root)
                if bad == "ok":
                    self.assertEqual(why, [])
        self.assertTrue(any("lost 1 row(s) in the fold (W4: statuses disagree" in r for r in why), why)

    def test_a_row_only_one_arm_has_is_a_reason_not_to_publish(self):
        """A label folded before `not_folded` existed says nothing of a lost row."""
        import publish
        root = self.fx.root / "bench/results"

        def why(sm: list[dict], qd: list[dict]) -> str:
            self.fx.label("sm", sm, None)
            self.fx.label("qd", qd, None)
            return " ".join(publish.pair_refusals(["sm", "qd"], root))
        w3, w4 = _row("W3", 1, reps=3), _row("W4", 1, reps=3)
        declined = _row("W20", None, reps=3, status="n/a")
        self.assertIn("one engine only (W4 on qd)", why([w3], [w3, w4]))
        self.assertIn("one engine only (W4 on sm)", why([w3, w4], [w3]))
        for sm, qd in (([w3, w4], [w4, w3]), ([w3, declined], [w3]), ([], [w3])):
            self.assertNotIn("one engine only", why(sm, qd))

    def test_a_single_pass_may_not_be_spliced_into_the_front_page(self):
        """Separate labels do not protect README.md, because it is keyed by
        corpus rather than by label.

        `smoke-test.sh` writes to `smoke-sm`/`smoke-qd` so a one-pass run
        cannot touch published results, and that covers `bench/results/` and
        the report HTML but not the generated markdown: `blocks_targets`
        emits README.md for any run whose dataset is sift1m, which is the
        corpus the smoke test fixes. A clean smoke run on a quiet host would
        have replaced the headline table with unbanded, A-then-B numbers and
        exited 0.

        §7.2(5) and §7.4 are the reason it must not: one pass alternates
        nothing and folds no noise floor, so the page cannot say whether any
        ratio is a difference -- which the report already banners twice while
        `render` spliced the numbers anyway.
        """
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/smoke-sm"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "rows.json").write_text(json.dumps(
            [_row("W3", 1, gate="pass"), _row("W4", 2, gate="pass")]))
        why = list(fr.publish_refusals("smoke-sm"))
        self.assertTrue(any("single pass" in r for r in why), why)
        self.assertTrue(any("--reps 3" in r for r in why), why)
        # Folded by `aggregate.py`, which stamps `reps`: publishable again.
        (d / "rows.json").write_text(json.dumps(
            [_row("W3", 1, gate="pass", reps=3), _row("W4", 2, gate="pass", reps=3)]))
        self.assertEqual(list(fr.publish_refusals("smoke-sm")), [])
        # Two passes are not §7.4's three, and fold no noise floor: refused as
        # what was asked for, like one.
        (d / "rows.json").write_text(json.dumps([_row("W3", 1, gate="pass", reps=2)]))
        why = list(fr.publish_refusals("smoke-sm"))
        self.assertTrue(any("2 passes" in r and "--reps 3" in r for r in why), why)
        self.assertFalse(any(fr.is_defect(r) for r in why), why)

    def test_a_folded_row_cannot_license_a_single_pass_beside_it(self):
        import publish
        self.fx.label("mixed", [_row("W3", 1, reps=3), _row("W4", 2)], None)
        reasons = publish.publish_refusals("mixed", self.fx.root / "bench/results")
        self.assertTrue(any("different repetition counts" in reason for reason in reasons))

    def test_publication_requires_matching_repetitions_and_stamped_gates(self):
        import publish
        root = self.fx.root / "bench/results"
        for label, reps in (("a", 3), ("b", 2)):
            d = self.fx.label(label, [_row("W3", 1, reps=reps)], None)
            (d / "run.json").write_text(json.dumps({"session": "s", "reps": reps}))
        reasons = " ".join(publish.pair_refusals(["a", "b"], root))
        self.assertIn("gate", reasons)
        self.assertIn("environment hash", reasons)
        self.assertIn("repetition counts differ", reasons)
        for count in (True, -1, 0, "3", []):
            self.fx.label("bad", [_row("W3", 1, reps=count)], None)
            self.assertIn("invalid repetition count", " ".join(publish.publish_refusals("bad", root)))

    def test_a_single_pass_is_refused_but_is_not_a_failure(self):
        """The two kinds of refusal, and why the exit code must tell them apart.

        `smoke-test.sh` fixes `--reps 1`, so the single-pass refusal fires on
        every smoke run. While `render` failed the run for any refusal at all,
        that made the script incapable of exiting 0: a clean sift1m smoke run
        that passed T4 and wrote its report still ended `some phase reported a
        non-zero status`, so the exit code carried no signal and the phase lines
        were the only way to tell a real fault from the configuration.
        """
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/smoke-sm"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")

        (d / "rows.json").write_text(json.dumps([_row("W3", 1, gate="pass")]))
        why = list(fr.publish_refusals("smoke-sm"))
        self.assertTrue(any("single pass" in r for r in why), why)
        # Refused, and yet not a defect: this run did what it was asked.
        self.assertEqual([r for r in why if fr.is_defect(r)], [])

        # A defect alongside it fails the run, and the single-pass reason is
        # still printed rather than swallowed by the louder one.
        (d / "rows.json").write_text(json.dumps(
            [_row("W3", 1, gate="pass"), _row("W4", 1, gate="FAIL")]))
        why = list(fr.publish_refusals("smoke-sm"))
        self.assertTrue(any("single pass" in r for r in why), why)
        self.assertTrue(any("failed §7.1 gate" in r and fr.is_defect(r) for r in why), why)

        # Reasons `render` raises itself are plain strings and must not read as
        # by-design just because they carry no flag.
        self.assertTrue(fr.is_defect("--lax: the §7.1 gate failed"))

    def _render(self, fr, labels, rows, conf=CONF_T3):
        """Run `render` with every subprocess stubbed out, returning (rc, out)."""
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        for label in labels:
            d = fr.RESULTS / label
            d.mkdir(parents=True, exist_ok=True)
            (d / "rows.json").write_text(json.dumps(rows))
        (fr.RESULTS / labels[0] / "conformance.json").write_text(json.dumps(conf))
        buf = io.StringIO()
        with fullrun_patch(sh=lambda *a, **k: (0, "")), contextlib.redirect_stdout(buf):
            rc = fr.render(list(labels), "sift1m")
        return rc, buf.getvalue()

    def test_render_exits_zero_when_the_only_refusal_is_the_asked_for_one(self):
        """A smoke run must be able to exit 0.

        Everything else about the run passed -- the sink took the rows, the
        differ licensed the comparison, the report rendered -- and the one
        refusal is `--reps 1`, which is what was requested. README.md is still
        withheld, which is the part that protects the front page.
        """
        fr = importlib.import_module("fullrun")
        rc, out = self._render(fr, ["smoke-sm", "smoke-qd"], [_row("W3", 1, gate="pass")])
        self.assertEqual(rc, 0, out)
        self.assertIn("NOT writing README.md", out)
        self.assertIn("not a fault in it", out)

    def test_render_exits_zero_on_a_features_only_run(self):
        """1214: both `--features-only` runs exited 1 because the sink refused
        rows no differ was run to license, which that mode skips by design."""
        fr = importlib.import_module("fullrun")
        calls = []

        def record(argv, *a, **k):
            calls.append(" ".join(str(x) for x in argv))
            return (1, "refused") if "ingest" in calls[-1] else (0, "")
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        labels = ["sm-f", "qd-f"]
        rows = [_row("W17", r, gate="pass") for r in (1, 2, 3)]
        for label in labels:
            d = fr.RESULTS / label
            d.mkdir(parents=True, exist_ok=True)
            (d / "rows.json").write_text(json.dumps(rows))
        buf = io.StringIO()
        with fullrun_patch(sh=record), contextlib.redirect_stdout(buf):
            rc = fr.render(labels, "sift1m", features_only=True)
        out = buf.getvalue()
        self.assertEqual(rc, 0, out)
        self.assertIn("--features-only: no §8 differ ran", out)
        self.assertFalse([c for c in calls if "ingest" in c or "--write-readme" in c], calls)

    def test_render_writes_the_page_before_the_readme(self):
        """`--write-readme` warns when a pair's page is not in `docs/reports/`,
        and it can only find a page that exists. Rendered after, the warning
        never fired: 1102's three landing panels lost their report link with
        nothing in `fullrun.out`."""
        fr = importlib.import_module("fullrun")
        calls = []

        def record(argv, *a, **k):
            calls.append(" ".join(str(x) for x in argv))
            return 0, ""
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        labels = ["sm-x", "qd-x"]
        rows = [_row("W3", r, gate="pass") for r in (1, 2, 3)]
        for label in labels:
            d = fr.RESULTS / label
            d.mkdir(parents=True, exist_ok=True)
            (d / "rows.json").write_text(json.dumps(rows))
        (fr.RESULTS / labels[0] / "conformance.json").write_text(json.dumps(CONF_T3))
        with fullrun_patch(sh=record, publish_refusals=lambda *_: []), \
                contextlib.redirect_stdout(io.StringIO()):
            fr.render(labels, "sift1m")
        page = next(i for i, c in enumerate(calls) if "report.py" in c)
        readme = next(i for i, c in enumerate(calls) if "--write-readme" in c)
        self.assertLess(page, readme, calls)

    def test_render_still_fails_the_run_on_a_refusal_that_names_a_defect(self):
        """The gate this keeps: a defect fails even when a by-design reason is
        printed beside it, so the fix above cannot be widened into silence."""
        fr = importlib.import_module("fullrun")
        rc, out = self._render(fr, ["smoke-sm", "smoke-qd"],
                               [_row("W3", 1, gate="pass", foreign="cargo")])
        self.assertEqual(rc, 1, out)
        self.assertIn("foreign load", out)
        self.assertIn("single pass", out)
        self.assertNotIn("not a fault in it", out)

        # An unlicensed differ is `render`'s own reason rather than a row's,
        # and it fails the run on rows that are otherwise publishable.
        rc, out = self._render(fr, ["gated-sm", "gated-qd"],
                               [_row("W3", 1, gate="pass", reps=3)], conf=CONF_T2)
        self.assertEqual(rc, 1, out)
        self.assertIn("licenses_comparative is false", out)

    def test_the_header_names_the_engine_the_run_will_measure(self):
        """The header line was `QDRANT_IMAGE` whatever the run was doing.

        `--perf` requires `--qdrant-binary`, so every perf run -- every
        `smoke-test.sh` run that finds a binary -- printed
        `qdrant/qdrant:v1.19.0` and then measured a native build reporting
        1.19.1-dev. `run.json` carried the truth (`image: None, digest: None,
        version: 1.19.1-dev`) and so did the report; the console header, which
        is what anyone watches during the run, did not.
        """
        fr = importlib.import_module("fullrun")
        self.assertIn(fr.QDRANT_IMAGE, fr.qdrant_target(None))
        self.assertIn("container", fr.qdrant_target(None))

        target = fr.qdrant_target(Path("/opt/qdrant/target/release/qdrant"))
        self.assertIn("/opt/qdrant/target/release/qdrant", target)
        self.assertIn("native", target)
        # The image must not appear once a binary is pinned: naming both is
        # how the reader is left to guess which one was measured.
        self.assertNotIn(fr.QDRANT_IMAGE, target)

    def test_unindexed_remainder_is_a_reason_not_to_publish(self):
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/lbl"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": "bench0", "points_count": 100_000,
             "indexed_vectors_count": 72_500},
            {"collection": "bench2", "points_count": 120_000,
             "indexed_vectors_count": 120_000},
        ]}))
        why = fr.unindexed_remainders("lbl")
        self.assertEqual(len(why), 1, why)
        self.assertIn("27,500 of 100,000", why[0])
        self.assertIn("bench0", why[0])

    def _folded(self, label, passes, session="s"):
        """A fold of `passes`, one collection list (or None) per pass, whose
        own read-back is pass 1's, as `aggregate.py` writes it."""
        root = self.fx.root / "bench/results"
        repoint_fullrun(self, RESULTS=root)
        reps = [f"{label}-rep{i}" for i in range(1, len(passes) + 1)]
        rows = [{"id": "W3", "status": "ok", "gate": "pass", "reps": len(passes),
                 "collection": "bench2", "n_queries": 50_000}]
        for name, colls in zip([label, *reps], [passes[0], *passes], strict=True):
            d = root / name
            d.mkdir(parents=True)
            (d / "rows.json").write_text(json.dumps(rows))
            meta = {"session": session, "reps": len(passes), "env_hash": "e"}
            if name == label:
                meta["rep_labels"] = reps
            (d / "run.json").write_text(json.dumps(meta))
            if colls is not None:
                (d / "collections.json").write_text(json.dumps({"collections": colls}))
        return root

    @staticmethod
    def _bench2(indexed=1_000_000, placement="cached"):
        return [{"collection": "bench2", "points_count": 1_000_000,
                 "indexed_vectors_count": indexed, "placement": placement}]

    def test_the_read_back_checks_cover_every_pass(self):
        """The fold carries pass 1's read-back, and passes 2 and 3 are in the
        medians too: their remainder or residency was never looked at."""
        import publish
        root = self._folded("sm", [self._bench2(), self._bench2(), self._bench2()])
        self._folded("qd", [self._bench2(), self._bench2(700_000), self._bench2(placement="pinned")])
        self.assertEqual(publish.publish_refusals("sm", root), [])
        why = publish.pair_refusals(["sm", "qd"], root)
        self.assertEqual(len(why), 2, why)
        self.assertIn("qd-rep2: bench2 has 300,000 of 1,000,000", why[0])
        self.assertIn("bench2: sm cached, qd cached/pinned", why[1])

    def test_a_pruned_fold_answers_from_its_own_read_back(self):
        import shutil

        import publish
        root = self._folded("sm", [self._bench2(700_000)] * 3)
        for i in (1, 2, 3):
            shutil.rmtree(root / f"sm-rep{i}")
        why = publish.publish_refusals("sm", root)
        self.assertEqual(len(why), 1, why)
        self.assertIn("sm: bench2 has 300,000", why[0])

    def test_a_missing_read_back_is_a_reason_not_to_publish(self):
        """`capture_collections` never fails a run, and without its record the
        residency and index checks compared nothing and passed."""
        import publish
        root = self._folded("sm", [self._bench2(), None, self._bench2()])
        why = publish.publish_refusals("sm", root)
        self.assertEqual(len(why), 1, why)
        self.assertIn("sm-rep2: no read-back of bench2", why[0])
        (root / "sm-rep2/collections.json").write_text("{broken")
        self.assertEqual(publish.publish_refusals("sm", root), why)
        # Runs from before sessions were stamped keep the old answer.
        old = self._folded("old", [None, None, None], session=None)
        self.assertFalse(any("read-back" in r for r in publish.publish_refusals("old", old)))

    def test_w11s_own_append_is_not_an_unindexed_remainder(self):
        # W11 appends 200k to bench2 and the read-back happens after it, so the
        # rebuild is still catching up. That is the row's subject, not a defect,
        # and every row that searched bench2 ran before the append.
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/lbl2"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": "bench2", "points_count": 1_200_000,
             "indexed_vectors_count": 1_100_255},
        ]}))
        self.assertEqual(fr.unindexed_remainders("lbl2"), [])

    def test_ingest_only_collection_is_not_an_unindexed_remainder(self):
        # bench1 is loaded with `--skip-wait-index` so W1 can measure ingest,
        # and no row, sweep or later phase searches it. Its entire corpus is
        # outside the index by design. This refused every full run's README on
        # 2026-09-03, once strawmANN began reporting an honest 0 there instead
        # of null.
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/lbl3"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": "bench1", "points_count": 1_000_000,
             "indexed_vectors_count": 0},
            {"collection": "bench2", "points_count": 1_000_000,
             "indexed_vectors_count": 1_000_000},
        ]}))
        # W1 names bench1 too, which is the near-miss: scoping by "collections
        # some row names" would still flag it. Only W3 searched.
        rows = [
            {"id": "W1", "collection": "bench1", "n_queries": None},
            {"id": "W3", "collection": "bench2", "n_queries": 50_000},
        ]
        self.assertEqual(fr.unindexed_remainders("lbl3", rows), [])

    def test_a_searched_collection_is_still_a_remainder(self):
        # The scoping must not swallow the defect it was written around: the
        # same shortfall on a collection a query row *did* read still refuses.
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/lbl4"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": "bench0", "points_count": 100_000,
             "indexed_vectors_count": 72_500},
        ]}))
        rows = [{"id": "W0", "collection": "bench0", "n_queries": 50_000}]
        why = fr.unindexed_remainders("lbl4", rows)
        self.assertEqual(len(why), 1, why)
        self.assertIn("27,500 of 100,000", why[0])

    def test_remainder_without_row_evidence_still_refuses(self):
        # No rows to scope by: keep the old behaviour rather than pass a run
        # nothing has vouched for. A refusal is the fail-safe direction.
        fr = importlib.import_module("fullrun")
        d = self.fx.root / "bench/results/lbl5"
        d.mkdir(parents=True, exist_ok=True)
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        (d / "collections.json").write_text(json.dumps({"collections": [
            {"collection": "bench0", "points_count": 100_000,
             "indexed_vectors_count": 72_500},
        ]}))
        self.assertEqual(len(fr.unindexed_remainders("lbl5", [])), 1)
        self.assertEqual(len(fr.unindexed_remainders("lbl5", None)), 1)

    def test_qdrant_ab_carries_a_per_arm_environment(self):
        # A/B of a *configuration* needs the two arms to differ in the
        # environment the workload subprocess reads, not only in the image.
        ab = importlib.import_module("qdrant_ab")
        seen = {}

        class FakePopen:
            returncode = 0
            pid = -1

            def __init__(self, argv, **kw):
                seen.update(kw.get("env") or {})

            def wait(self, timeout=None):
                return 0

        out = self.fx.root / "ab"
        import results_io
        with mock.patch.object(results_io.subprocess, "Popen", FakePopen), \
                self.assertRaises(SystemExit):   # no rows.json from the fake
            ab.run_rows("arm", ["W3"], out, {"INDEXING_THRESHOLD_KB": "1000"})
        self.assertEqual(seen.get("INDEXING_THRESHOLD_KB"), "1000")
        self.assertIn("RESULTS_DIR", seen)

    def test_full_scan_threshold_cannot_go_under_qdrants_minimum(self):
        # 1 KB was rejected at create time by every collection-creating row
        # ("value 1 invalid, must be 10 or larger"), which reads as a 0/26 arm
        # rather than as a bad constant.
        w = self.m["workloads"]
        self.assertGreaterEqual(w.FULL_SCAN_THRESHOLD_KB, w.QDRANT_MIN_FULL_SCAN_KB)

    def test_preview_error_fails_even_a_feature_only_run(self):
        fr = importlib.import_module("fullrun")
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        buf = io.StringIO()

        def run(argv, *args, **kwargs):
            return (2, "preview failed") if "--readme" in argv else (0, "")

        with fullrun_patch(sh=run), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            self.assertEqual(fr.render(["a", "b"], "sift1m", features_only=True), 2)
        self.assertIn("--readme exited 2", buf.getvalue())
        self.assertNotIn("has not failed", buf.getvalue())

    def test_archive_rollback_after_failed_document_generation(self):
        fr = importlib.import_module("fullrun")
        repoint_fullrun(self, RESULTS=self.fx.root / "bench/results")
        archive = self.fx.root / "page.html"
        archive.write_bytes(b"old")
        label = fr.RESULTS / "a"
        label.mkdir(parents=True, exist_ok=True)
        (label / "conformance.json").write_text(json.dumps(CONF_T3))

        def run(argv, *args, **kwargs):
            if "--write-readme" in argv:
                self.assertEqual(archive.read_bytes(), b"new")
                return 1, "bad markers"
            return 0, ""

        with fullrun_patch(sh=run, publish_refusals=lambda *_: []), \
                mock.patch("compare_landing.archive_plan", return_value={archive: b"new"}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fr.render(["a", "b"], "sift1m"), 1)
        self.assertEqual(archive.read_bytes(), b"old")

    def test_validate_all_markers_before_editing_any_document(self):
        splice = self.m["compare_splice"]
        paths = [("a", "one"), ("a", "two"), ("b", "three")]
        blocks = {kind: kind for _, kind in paths}
        a, b = self.fx.root / "a", self.fx.root / "b"

        def pair(kind):
            return "\n".join(splice.markers(kind))

        original = pair("one") + "\n" + pair("two")
        a.write_text(original)
        with mock.patch.object(splice, "blocks_targets", return_value=paths), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            for bad in ["missing", pair("three") * 2, "".join(reversed(splice.markers("three")))]:
                b.write_text(bad)
                self.assertEqual(splice.splice_readme(blocks, "test"), 1)
                self.assertEqual(a.read_text(), original)
            b.write_text(pair("three"))
            begin, end = splice.markers("two")
            nested = begin + pair("one") + end
            a.write_text(nested)
            self.assertEqual(splice.splice_readme(blocks, "test"), 1)
            self.assertEqual(a.read_text(), nested)
            a.write_text(original)
            self.assertEqual(splice.splice_readme(blocks, "test"), 0)
            for name, kind in paths:
                self.assertIn(f"\n{kind}\n", (self.fx.root / name).read_text())

    def test_rollback_new_and_replaced_files_on_late_write_error(self):
        from publication import publish_files
        a, b, c = (self.fx.root / name for name in "abc")
        a.write_bytes(b"original")
        replace = Path.replace

        def fail_last(path, dest):
            if dest == c:
                raise OSError("failed")
            return replace(path, dest)

        with mock.patch.object(Path, "replace", fail_last), self.assertRaises(OSError), \
                publish_files({a: b"new", b: b"new", c: b"new"}):
            self.fail("the last replacement failed")
        self.assertEqual(a.read_bytes(), b"original")
        self.assertFalse(b.exists())
        self.assertFalse(c.exists())

    def test_direct_publish_rejects_the_same_pair_as_the_driver(self):
        import publish
        from harness_fixtures import good_stamp
        cmp = self.m["compare"]
        root = self.fx.root / "bench/results"
        for label, gate, placement in (("a", "FAIL", "cached"), ("b", "pass", "pinned")):
            d = self.fx.label(label, [_row("W3", 1, gate=gate)], good_stamp(), CONF_T3,
                              collections=[{"collection": "bench2", "placement": placement}])
            path = d / "run.json"
            meta = json.loads(path.read_text())
            path.write_text(json.dumps(dict(meta, session=label, env_hash=label, engine_comm="qdrant")))
        reasons = publish.pair_refusals(["a", "b"], root)
        with mock.patch.object(cmp, "splice_readme") as splice, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cmp.main(["compare.py", "a", "b", "--write-readme"]), 1)
            splice.assert_not_called()
        for why in [*reasons, "failed §7.1 gate", "single pass", "residency",
                    "environment hashes", "session", "one strawmANN run"]:
            self.assertIn(why, err.getvalue())

    def test_feature_rows_ignore_unrelated_licence_and_offer_no_recovery_command(self):
        from report_summary import licence_of
        for label in ("a", "b"):
            self.fx.label(label, [_row("W17", 1)], {}, CONF_T3)
        cmp = self.m["compare"]
        with mock.patch.object(cmp, "splice_readme") as splice, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cmp.main(["compare.py", "a", "b", "--write-readme"]), 1)
            splice.assert_not_called()
        runs = [self.m["report_data"].load_run(label) for label in ("a", "b")]
        md = self.m["compare"].licence("a", "b")
        card = licence_of(runs)
        for claim, body in [(md, md["banner"]), (card, card["detail"])]:
            self.assertFalse(claim["comparative"])
            self.assertIn("by design", body)
            self.assertNotIn("fullrun.py", body)

    def test_legacy_rows_are_checked_for_orphans_in_every_shape(self):
        import results_io
        d = self.fx.root / "bench/results/a"
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({"session": "new"}))
        row = {"id": "W3", "session": "old"}
        for data in [[row], {"rows": [row]}, {"W3": {"session": "old"}}]:
            path = d / "rows.json"
            path.write_text(json.dumps(data))
            self.assertEqual(results_io.rows_of(path), [row])
            self.assertTrue(self.m["compare_licence"].orphaned_row_reasons("a"))
