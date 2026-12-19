#!/usr/bin/env python3
"""Join two workload result sets into one table.

Replaces `compare.sh`. The arithmetic is trivial; what is not trivial is
refusing to present numbers that should not be compared, and that is the part
shell made awkward:

  * a row measured under foreign load is not comparable to one measured idle,
    and the difference is invisible in the number itself;
  * a construct the engine declines is not a failure and must not read as one,
    whether it is a permanent §1 non-goal (sharding, sparse vectors) or an
    unbuilt phase of §2's surface (payload, filtering: M7, optional per §10);
  * the open-loop `--rps` rows report the *offered* rate, so "1.00x" there means
    "neither engine saturated", not "they are equally fast", printing a ratio
    at all is misleading;
  * `qps` and `rps` differ wherever `--search-batch-size > 1`;
  * §7.4: QPS is compared at equal recall, never at equal `ef`. A search row
    gets a ratio only when both engines' recall@10 at that row's `ef` is known
    and within `RECALL_TOL`; otherwise the cell says why not;
  * two result sets are only comparable if the same harness produced them.
    `run.json` carries a `harness` stamp (metric, query source, sizes,
    collection settings); labels whose stamps disagree, or lack one, are STALE
    and get no ratios at all;
  * a ratio is a comparative claim, and §8 licenses one only through the
    conformance differ's `licenses_comparative`. Without that the table says
    UNLICENSED above the numbers, in every rendering.

Usage:
    compare.py <label-a> <label-b>              full table
    compare.py <label-a> <label-b> --readme     the compact block README embeds
    compare.py <label-a> <label-b> --write-readme   splice it into README.md
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path

import publish

import workloads
from compare_landing import (  # noqa: F401  re-exported: `compare.X` is the callers' entry point
    LANDING_BAR_MAX,
    LANDING_REFUSALS,
    LANDING_ROWS,
    LANDING_TEXT_ROWS,
    archive_report,
    caption_count,
    landing_block,
    landing_ratio_cell,
    landing_text_note,
    published_report,
    warn_unarchived,
)
from compare_licence import (  # noqa: F401  re-exported: `compare.X` is the callers' entry point
    _T3_MATCHED,
    _T3_SPLIT,
    ROOT,
    T3_COLLECTION,
    build_identities,
    commit_drift,
    commit_label_only,
    conformance_recovery,
    conformance_row,
    conformance_tier,
    dataset_of,
    dataset_spec_of,
    engine_comm_of,
    engine_kind,
    env_hash_of,
    env_matches,
    env_mismatch,
    floor_covers,
    floor_dataset_mismatch,
    floor_refused,
    gate_of,
    gate_of_rows,
    licence,
    load,
    mixed_build_reasons,
    orphaned_row_reasons,
    read_json,
    read_noise_meta,
    segment_confound,
    stale_reasons,
    t3_split,
    tier_passed,
)
from compare_markdown import (  # noqa: F401  re-exported: `compare.X` is the callers' entry point
    DISPLAY,
    HEADER_ROWS,
    HEADLINE_DATASET,
    LANDING_DATASETS,
    LANDING_PAGE,
    LANDING_TEXT_DATASETS,
    Markers,
    anchor_tail,
    as_names,
    banners,
    blocks_targets,
    column_title,
    conformance_badge,
    conformance_block,
    dataset_tests_note,
    detail_rows,
    engine_display,
    engine_name,
    environment_line,
    environment_note,
    fmt_us,
    full_block,
    header_block,
    landing_kind,
    latency_cell,
    markers,
    matched_anchors,
    matched_line,
    md_note,
    new_comparison_doc,
    note_text,
    prose_names,
    readme_is_current,
    recall_cell,
    relevance,
    relevance_block,
    scope_line,
    splice_readme,
    storage_and_io,
    text_index_note,
    unbanded_banner,
    unsettled,
    variant_text,
    wrap,
)
from compare_row import (  # noqa: F401  re-exported: `compare.X` is the callers' entry point
    _COVERAGE,
    _COVERAGE_ANY,
    _RECALL_CACHE,
    _REDUNDANT_CLAUSES,
    RECALL_FLOOR,
    RECALL_TOL,
    RESCORE_CAUSE,
    RETIRED_PURPOSES,
    SATURATED_P50_US,
    SERVED_FRACTION,
    Ratio,
    Row,
    _table,
    band_side,
    collection_of,
    joined,
    needs_payload_index_of,
    parity_band,
    payload_index_suppressed_of,
    payload_indexes,
    purpose_of,
    quant_key_of,
    ratio_policy_of,
    recall_at,
    recall_joinable_of,
    recall_key_of,
    recall_required_of,
    recall_sweep,
    trim_row_note,
    with_folded_overlap,
)


def blocks_for(a_label: str, b_label: str,
               a: dict[str, dict], b: dict[str, dict]) -> dict[str, str]:
    dataset = dataset_of(a_label) or dataset_of(b_label)
    out = {
        "compare-table": header_block(a_label, b_label, a, b),
        "compare-full": full_block(a_label, b_label, a, b),
        "conformance-badge": conformance_badge(a_label, b_label, dataset or HEADLINE_DATASET),
    }
    if dataset in LANDING_DATASETS or dataset in LANDING_TEXT_DATASETS:
        out[landing_kind(dataset)] = landing_block(a_label, b_label, a, b)
    return out


#: A published report's file name, as `fullrun` copies it into docs/reports/:
#: `report-<dataset>-<sm label>-vs-<qd label>-<YYYY-MM-DD-HHMM>.html`.
PUBLISHED_REPORT = re.compile(
    r"^report-(?P<dataset>.+?)-(?P<a>sm-.+)-vs-(?P<b>qd-.+)-(?P<at>\d{4}-\d{2}-\d{2}-\d{4})\.html$")


def published_pairs(reports: Path) -> list[tuple[str, str]]:
    """The label pair behind each dataset's newest published report.

    The gate used to check the labels `strawmann` and `qdrant`, which no run
    has written since labels became per corpus: it printed "no measured
    results" and passed on every host, checking nothing.
    """
    newest: dict[str, tuple[str, str, str]] = {}
    for f in sorted(reports.glob("report-*.html")):
        m = PUBLISHED_REPORT.match(f.name)
        if m and m["at"] >= newest.get(m["dataset"], ("",))[0]:
            newest[m["dataset"]] = (m["at"], m["a"], m["b"])
    return [(a, b) for _at, a, b in (newest[d] for d in sorted(newest))]


def use_context_of(a_label: str) -> None:
    """The context the rows were measured under, not the shell's."""
    with contextlib.suppress(OSError, json.JSONDecodeError):
        workloads.use_run_context(json.loads(
            (ROOT / "bench/results" / a_label / "run.json").read_text()).get("harness"))


def publication_refusals(a_label: str, b_label: str) -> list[str]:
    labels = [a_label, b_label]
    root = ROOT / "bench/results"
    reasons = publish.pair_refusals(labels, root)
    if {engine_kind(read_json(label, "run.json")) for label in labels} != {"strawmann", "qdrant"}:
        reasons.append("publication requires one strawmANN run and one Qdrant run")
    reasons.extend(publish.session_refusals(labels, ["strawmann", "qdrant"], "", root))
    reasons.extend(stale_reasons(a_label, b_label))
    verdict = licence(a_label, b_label)
    if not verdict["comparative"]:
        reasons.append(verdict["banner"])
    return reasons


def check_pair(a_label: str, b_label: str) -> int:
    """`--check-readme` for one pair: its generated blocks against the docs.
    Lenient loading: a stale or unlicensed set is reported, not fatal."""
    use_context_of(a_label)
    a, b = load(a_label, False), load(b_label, False)
    if a and b and (reasons := publication_refusals(a_label, b_label)):
        print(f"!! {a_label} / {b_label} cannot be published. " + " ".join(reasons), file=sys.stderr)
        return 0
    blocks = blocks_for(a_label, b_label, a, b)
    dataset = dataset_of(a_label) or dataset_of(b_label) or "sift1m"
    return readme_is_current(blocks, bool(a) and bool(b), a_label, b_label, dataset)


def check_published(reports: Path) -> int:
    """`--check-published`: `--check-readme` for every published pair."""
    pairs = published_pairs(reports)
    if not pairs:
        print(f"no published report under {reports}", file=sys.stderr)
        return 1
    rc = 0
    for a_label, b_label in pairs:
        print(f"== {a_label} vs {b_label}")
        rc = max(rc, check_pair(a_label, b_label))
    return rc


def main(argv: list[str]) -> int:
    # argparse, like the rest of the harness. Flags used to be collected into a
    # set and anything unrecognised dropped, so a misspelt `--write-readmee`
    # printed the table and exited 0 while the README kept the old numbers.
    ap = argparse.ArgumentParser(
        prog="compare.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a_label", nargs="?")
    ap.add_argument("b_label", nargs="?")
    out = ap.add_mutually_exclusive_group()
    out.add_argument("--readme", action="store_true",
                     help="print the generated blocks instead of the full table")
    out.add_argument("--write-readme", action="store_true",
                     help="splice them into README.md and the per-dataset document")
    out.add_argument("--check-readme", action="store_true",
                     help="fail if a generated block is stale")
    out.add_argument("--check-published", action="store_true",
                     help="gate step: --check-readme for every pair in docs/reports/, "
                          "no labels")
    try:
        args = ap.parse_args(argv[1:])
        if args.check_published:
            if args.a_label or args.b_label:
                ap.error("--check-published takes no labels")
            return check_published(ROOT / "docs/reports")
        if not (args.a_label and args.b_label):
            ap.error("two labels are required")
    except SystemExit as e:
        return int(e.code or 0)

    a_label, b_label = args.a_label, args.b_label
    if args.check_readme:
        return check_pair(a_label, b_label)
    use_context_of(a_label)
    a, b = load(a_label, True), load(b_label, True)

    if args.write_readme:
        reasons = publication_refusals(a_label, b_label)
        if reasons:
            print("Cannot publish this comparison. " + " ".join(reasons), file=sys.stderr)
            return 1

    if args.readme or args.write_readme:
        blocks = blocks_for(a_label, b_label, a, b)
        dataset = dataset_of(a_label) or dataset_of(b_label) or "sift1m"
        if args.write_readme:
            return splice_readme(blocks, dataset)
        print(blocks["compare-table"])
        print()
        print(blocks["compare-full"])
        return 0

    print(f"# {a_label} vs {b_label}, queries per second (higher is better)\n")
    for bnr in banners(a_label, b_label):
        for ln in wrap(bnr):
            print(ln)
        print()
    hdr = (f"{'workload':<14} {a_label + ' qps':>13} {b_label + ' qps':>13} {'ratio':>8}"
           f" {'p50/p99 ' + a_label:>19} {'p50/p99 ' + b_label:>19} {'recall@10':>10}  notes")
    print(hdr)
    print("-" * len(hdr))

    for r in detail_rows(a_label, b_label, a, b):
        recall = r["a_recall"] if r["a_recall"] == r["b_recall"] else \
            f"{r['a_recall']}/{r['b_recall']}"
        print(f"{r['id']:<14} {r['a_qps']:>13} {r['b_qps']:>13} {r['ratio']:>8}"
              f" {r['a_lat']:>19} {r['b_lat']:>19} {recall:>10}  {' '.join(map(str, r['notes']))}")

    print()
    print("units: qps = queries/second. bfb's `rps` counts batch requests and differs")
    print("       from qps wherever --search-batch-size > 1 (W5). Reading rps there")
    print("       turned a 2.2x speedup into an apparent 7x regression.")
    print("W4-sat rows are open loop: the figure is the *offered* rate, so serving it")
    print("       means the engine kept up, not that it was faster.")
    print("latency is the client-side round trip. §7.4: a closed-loop p99 is not a")
    print("       latency result; the W4-sat rows are the open-loop ones.")
    print("recall@10 is joined from the conformance sweep on (dataset, collection, ef),")
    print("       and only for rows it speaks for. `-` means not measured for that")
    print(f"       configuration. A ratio needs both recalls known and within {RECALL_TOL}.")
    print("qps is wall-clock queries / duration from bfb's JSON; bfb's `Median qps` is")
    print("       kept per row as `qps_bfb_median`.")
    print()
    for m in env_mismatch(a_label, b_label):
        print(f"environment mismatch: {m}")

    io = storage_and_io(a_label, b_label, a, b)
    if io:
        print("storage and I/O over the whole run:")
        print()
        for line in io:
            print("  " + line if line else "")
        print()

    for label, rows in ((a_label, a), (b_label, b)):
        print(environment_line(label, rows))

    print()
    print("A failing §7.1 gate makes every number here development-grade. §7.1: results")
    print("from different environments never share a chart, and an ungated host is a")
    print("different environment from a gated one.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
