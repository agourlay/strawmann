#!/usr/bin/env python3
"""The generated markdown: README.md's compact block, each dataset's
`docs/comparison-<dataset>.md`, and the splice that writes them.
"""

from __future__ import annotations

import json
import re
import sys
from typing import NamedTuple

from publication import publish_files

import paths
import procstat
import recall as recall_mod
import report_data
import workloads
from compare_licence import (
    ROOT,
    conformance_tier,
    dataset_of,
    dataset_spec_of,
    engine_kind,
    env_mismatch,
    floor_refused,
    gate_of,
    licence,
    read_json,
    read_noise_meta,
    stale_reasons,
    tier_passed,
)
from compare_notes import Note
from compare_row import RECALL_TOL, fmt_ratio, joined, purpose_of


def scope_line(a_label: str, b_label: str) -> str:
    """What the headline ratios are ratios *of*.

    The README's four rows carried no dimension. Measured on sift1m
    (d=128) put strawmann 1.46x-4.78x ahead on every search row, while
    dbpedia-openai-100K (d=1536) put Qdrant ahead on W4 and flattened the top of
    the recall sweep to 1.00x: at d=1536 a distance is 1,536 multiply-adds, the
    query goes memory-bandwidth bound, and §6's per-request savings stop
    mattering. A front page that states the first set of numbers with no
    dimension on them reads as a general claim and is not one.

    Generated rather than captioned by hand for the reason the table itself is:
    the hand-written caption under this block already named SIFT1M and still
    left the dimension out.
    """
    spec = dataset_spec_of(a_label, b_label)
    name = spec.get("name") or "unknown"
    dim, metric = spec.get("dim"), (spec.get("metric") or "").lower()
    what = f"  {name}"
    if dim:
        what += f", d={dim}"
    if metric:
        what += f", {metric}"
    others = sorted(q.name[len("comparison-"):-len(".md")]
                    for q in (ROOT / "docs").glob("comparison-*.md")
                    if q.name not in (f"comparison-{name}.md", "comparison.md"))
    if others:
        what += (f". These ratios are this dimension's. "
                 f"Also measured: {', '.join(others)}")
    else:
        what += ". These ratios are this dimension's"
    return what


def latency_cell(row: dict, which: str = "client") -> str:
    """p50 / p99 for a row, in the unit that fits the number.

    Both percentiles, never one: p50 alone hides the tail a saturating row
    exists to expose, and p99 alone hides that the median was fine.
    """
    p50, p99 = row.get(f"{which}_p50_us"), row.get(f"{which}_p99_us")
    if p50 is None and p99 is None:
        return "-"

    def fmt(v):
        return "?" if v is None else fmt_us(v)

    return f"{fmt(p50)} / {fmt(p99)}"


def fmt_us(v: float) -> str:
    """A latency in microseconds: s from one second, ms from 1,000 µs, µs
    below. The one format: three copies differed on the thousands separator,
    and without seconds a stalled row read "414,424.2 ms"."""
    if v >= 1_000_000:
        return f"{v / 1_000_000:,.2f} s"
    return f"{v / 1000:,.2f} ms" if v >= 1000 else f"{v:,.0f} µs"


def recall_cell(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def detail_rows(a_label: str, b_label: str, a: dict[str, dict], b: dict[str, dict],
                stale: bool | None = None):
    """The comparison with its latency and recall, one row at a time.

    §8.9 fixes the row shape as QPS *and* p50/p99 *and* recall. The table used
    to print the first of those three, which is the shape of number this
    project exists to argue against.
    """
    for r in joined(a_label, b_label, a, b, stale):
        la = a[r.id].get("latency", {}) or {}
        lb = b[r.id].get("latency", {}) or {}
        yield {
            "id": r.id,
            "a_qps": r.sa, "b_qps": r.sb, "ratio": r.ratio, "notes": r.notes,
            "a_lat": latency_cell(la), "b_lat": latency_cell(lb),
            "a_recall": recall_cell(r.rec_a), "b_recall": recall_cell(r.rec_b),
            "ef": a[r.id].get("ef"),
            "load_mode": a[r.id].get("load_mode") or b[r.id].get("load_mode") or "",
        }


#: How each engine is written in prose. The tables used the raw directory
#: label, so a document that says strawmANN throughout had a column headed
#: `strawmann`.
DISPLAY = {"strawmann": "strawmANN", "qdrant": "Qdrant"}


def prose_names(a_label: str, b_label: str) -> dict[str, str]:
    """`{label: name}` for generated prose: the engine's name (strawmANN,
    Qdrant) where it tells the two arms apart, else the labels, as
    `report.display_names` does for the page. README said `strawmann` and
    `qdrant 1.20`, the documents the raw labels, and the page strawmANN."""
    names = {lab: engine_display(lab) for lab in (a_label, b_label)}
    if len(set(names.values())) < 2 or any(n == lab for lab, n in names.items()):
        return {a_label: a_label, b_label: b_label}
    return names


def as_names(text: str, names: dict[str, str]) -> str:
    """`text` with each label replaced by its prose name.

    The one renaming routine (`report_page.renamed` calls it outside the
    regions it keeps). A label is matched only as a whole token: never inside
    a path (`bench/results/<label>`) or a longer id, where a plain replace
    renamed `sm` inside `sm-sift`.
    """
    for lab, name in names.items():
        if lab != name:
            text = re.sub(rf"(?<![\w/.-]){re.escape(lab)}(?![\w-])", name, text)
    return text


def environment_note(a_label: str, b_label: str,
                     a: dict[str, dict], b: dict[str, dict]) -> str:
    """The environment line as prose rather than as padded columns.

    It was built with fixed-width padding and then rendered inside `<sub>`,
    where the padding collapses: monospace formatting in a proportional
    context. Markdown gets a sentence; the text table keeps the columns.
    """
    parts = []
    names = prose_names(a_label, b_label)
    for lbl, rows in ((a_label, a), (b_label, b)):
        peak = max((r["load_start"] for r in rows.values()), default=0)
        dirty = [r["id"] for r in rows.values() if r.get("foreign")]
        when = sorted(r.get("when", "") for r in rows.values() if r.get("when"))
        span = ""
        if when:
            span = (f", measured {when[0][:10]}" if when[0][:10] == when[-1][:10]
                    else f", measured {when[0][:10]} to {when[-1][:10]}")
        # Not "ambient": `load_start` is `/proc/loadavg` over `os.cpu_count()`,
        # the whole machine's one-minute load average, which counts the engine
        # under test and the client driving it. Reading it as foreign load is a
        # mistake this line invited and one that got made: Qdrant's arm shows
        # 126-133% against strawmANN's 62-66% on the same host, because Qdrant
        # runs 78 threads to strawmANN's 9 — its own threads, not someone
        # else's. Foreign load is measured separately and per row, by the
        # `/proc` sampler that excludes `_OURS`, and lands in `foreign`.
        s = (f"**{names[lbl]}**: §7.1 gate {gate_of(lbl)}, peak system "
             f"load {peak}% per core (the one-minute load average over every "
             f"core; all processes, this engine included)"
             f"{span}")
        if dirty:
            s += f", contaminated rows {', '.join(dirty)}"
        parts.append(s + ".")
    return " ".join(parts)


def environment_line(label: str, rows: dict[str, dict]) -> str:
    """The environment a set of rows was measured in, printed with them.

    Takes the rows it was given rather than re-reading them, so that generating
    a block on a fresh clone (no `bench/results/`) is a no-op rather than an
    error: the gate step has to survive a machine that has never measured
    anything.
    """
    peak = max((r["load_start"] for r in rows.values()), default=0)
    dirty = [r["id"] for r in rows.values() if r.get("foreign")]
    return (f"{label:<10} peak system load {peak}% per core (engine included); "
            f"§7.1 gate: {gate_of(label)}"
            + (f"; contaminated rows: {', '.join(dirty)}" if dirty else ""))


def text_index_note(a_label: str, b_label: str) -> str:
    """On a text pair, which of Qdrant's text indexes served W15
    (`report_data.text_segment_note`), so no ratio reads as Qdrant's BM25 in
    general; "" on a vector pair."""
    # Decided from `run.json` alone, which reads leniently: `load_run` requires
    # rows, and the readme gate runs this on hosts that have none.
    names = [dataset_of(a_label), dataset_of(b_label)]
    if not all(n and paths.is_text(n) for n in names):
        return ""
    runs = [report_data.load_run(a_label), report_data.load_run(b_label)]
    note = report_data.text_segment_note(runs)
    return f"**Which Qdrant text index.** {note}" if note else ""


def dataset_tests_note(a: dict[str, dict], b: dict[str, dict]) -> str:
    """What W16 is, on a pair that measured it; "" otherwise.

    Said in the block rather than left to the row names: W16 and W12 both read
    "filtered search", and only one of them filters on the dataset's own
    question. h-and-m's absence is said too, since a reader comparing the two
    filtered corpora would otherwise look for rows that were never run.
    """
    if not any(k.startswith("W16-") for k in [*a, *b]):
        return ""
    return ("**W16, the dataset's own filters.** Each query of the corpus's "
            "`tests.jsonl` is sent with the condition it ships, and recall@10 is "
            "scored against the neighbours shipped under that condition "
            "(`recall.<dataset>.bench16.tests.json`, which records how many tests "
            "carry one); bfb's own precision is on each row as `bfb_precision`, a "
            "check rather than the recall. W12 filters bfb's synthetic keywords "
            "instead. h-and-m's run on a bfb pin that sends its match strings as "
            "keyword matches (qdrant/bfb#193); before it, a value with whitespace "
            "went out as a full-text match.")


def relevance(a_label: str, b_label: str | None) -> list[dict]:
    """nDCG@10 and MRR@10 of each W15 variant, per engine, against the corpus's
    relevance judgements (`recall.load_text_recall`), or [] where no label has
    any: a corpus without qrels, or a vector corpus.

    One entry per variant rather than per row, since W15 and W15-sat search
    the same variant and score the same.
    """
    dataset = dataset_of(a_label) or (dataset_of(b_label) if b_label else None)
    groups: dict[str, dict] = {}
    for w in workloads.text_table():
        if (v := workloads.text_variant(w)) is not None:
            groups.setdefault(v.key, {"variant": v, "rows": []})["rows"].append(w.id)
    out = []
    for g in groups.values():
        first = g["rows"][0]
        ra = recall_mod.load_text_recall(a_label, dataset, first) or {}
        rb = (recall_mod.load_text_recall(b_label, dataset, first) or {}) if b_label else {}
        if ra.get("ndcg_at_10") is None and rb.get("ndcg_at_10") is None:
            continue
        out.append({**g, "a": ra, "b": rb})
    return out


def variant_text(v) -> str:
    """A W15 variant as a reader names it: `k1 1.2, b 0.75`, plus its filter."""
    return f"k1 {v.k1:g}, b {v.b:g}" + (f", filtered to {v.parity}" if v.parity else "")


def relevance_block(a_label: str, b_label: str) -> list[str]:
    """`relevance` as the comparison document's markdown, or []."""
    rel = relevance(a_label, b_label)
    if not rel:
        return []
    fmt = lambda x: "-" if x is None else f"{x:.4f}"
    names = prose_names(a_label, b_label)
    a_name, b_name = names[a_label], names[b_label]
    lede = ("**Relevance against the corpus's judgements.** nDCG@10 and MRR@10 of each "
            "variant's results against the corpus's qrels: what BM25 itself is worth here. "
            "Reported beside recall@10 and not ratioed or gated, since engines that agree "
            "on every score may still order a tie differently, and that moves them. A "
            "filtered variant is scored against every judgement while its filter keeps "
            "half the corpus, so it reads low by construction.")
    head = (f"| rows | variant | {a_name} nDCG@10 | {b_name} nDCG@10 "
            f"| {a_name} MRR@10 | {b_name} MRR@10 |")
    out = [lede, "", head, "|---|---|--:|--:|--:|--:|"]
    for g in rel:
        out.append(f"| {', '.join(g['rows'])} | {variant_text(g['variant'])} "
                   f"| {fmt(g['a'].get('ndcg_at_10'))} | {fmt(g['b'].get('ndcg_at_10'))} "
                   f"| {fmt(g['a'].get('mrr_at_10'))} | {fmt(g['b'].get('mrr_at_10'))} |")
    return out


def storage_and_io(a_label: str, b_label: str,
                   a: dict[str, dict], b: dict[str, dict],
                   markdown: bool = False) -> list[str]:
    """What each engine stored and how much I/O it did, as lines.

    Separate from the throughput table rather than four more columns on it,
    because it answers a different question: the two engines hold and write
    very different amounts for the same collection, and a table showing only
    queries per second reports what that buys and costs as speed.

    Counts are not ratioed across engines when they come from different
    interfaces. `/proc/<pid>/io` counts syscalls and cgroup `io.stat` counts
    block-layer requests, and a `pwrite` of 4 MiB is one of the first and many
    of the second.
    """
    def totals(rows: dict[str, dict]) -> dict:
        out: dict = dict.fromkeys(procstat.IO_FIELDS)
        out.update(source="", storage=None, rss=None, storage_excludes=[])
        # Totals see every row; the storage level and the peak see only the
        # settled ones, because the last row appends 200,000 points and catches
        # a segment-rewriting engine mid-rewrite (findings 53), and `VmHWM`
        # counts a mapped page once per mapping: Qdrant's read 68.1 GiB on a
        # 54.6 GiB host while W11 rewrote its segments (decisions, 2026-09-25).
        settled = {id(r) for r in procstat.settled_rows(list(rows.values()))}
        out["storage_excludes"] = [r["id"] for r in rows.values()
                                   if procstat.is_mutating(r)]
        # Summed over rows: a field no row could measure stays None, so
        # "nothing happened" and "we could not look" are different cells
        # rather than the same zero. So does one only some rows measured.
        for k in procstat.IO_FIELDS:
            out[k] = procstat.io_total(list(rows.values()), k)
        for r in rows.values():
            if r.get("io_source"):
                out["source"] = r["io_source"]
            # Levels, not sums: the last row that saw one is the end state.
            if r.get("storage_bytes") is not None and id(r) in settled:
                out["storage"] = r["storage_bytes"]
            if r.get("rss_peak_bytes") is not None and id(r) in settled:
                out["rss"] = max(out["rss"] or 0, r["rss_peak_bytes"])
        return out

    ta, tb = totals(a), totals(b)
    if not ta["source"] and not tb["source"] and ta["storage"] is None and tb["storage"] is None:
        return []

    #: `(label, key, formatter)`, in two groups: the block layer, then the
    #: syscall counts that are not a disk figure and must not read as one.
    disk = [("storage on disk", "storage", procstat.human_bytes),
            ("peak RSS", "rss", procstat.human_bytes),
            ("disk read ops", "disk_read_ops", procstat.human_count),
            ("disk write ops", "disk_write_ops", procstat.human_count),
            ("disk read bytes", "disk_read_bytes", procstat.human_bytes),
            ("disk write bytes", "disk_write_bytes", procstat.human_bytes)]
    syscalls = [("syscall reads (all fds)", "syscall_reads", procstat.human_count),
                ("syscall writes (all fds)", "syscall_writes", procstat.human_count)]

    if markdown:
        names = prose_names(a_label, b_label)
        out = [f"| | {names[a_label]} | {names[b_label]} |",
               "|---|--:|--:|"]
        for name, key, fmt in disk:
            out.append(f"| {name} | {fmt(ta[key])} | {fmt(tb[key])} |")
        for name, key, fmt in syscalls:
            out.append(f"| *{name}* | *{fmt(ta[key])}* | *{fmt(tb[key])}* |")
        out.append(f"| measured via | {ta['source'] or 'n/a'} | {tb['source'] or 'n/a'} |")
        out += ["", note_text(ta, tb)]
        return out

    width = 24
    lines = [f"{'':<{width}} {a_label:>16} {b_label:>16}"]
    for name, key, fmt in disk:
        lines.append(f"{name:<{width}} {fmt(ta[key]):>16} {fmt(tb[key]):>16}")
    lines.append("")
    for name, key, fmt in syscalls:
        lines.append(f"{name:<{width}} {fmt(ta[key]):>16} {fmt(tb[key]):>16}")
    lines.append(f"{'measured via':<{width}} {(ta['source'] or 'n/a'):>16} "
                 f"{(tb['source'] or 'n/a'):>16}")
    lines += ["", *wrap(note_text(ta, tb))]
    return lines


def note_text(ta: dict, tb: dict) -> str:
    # Run order, not sorted: "W11, W11-steady" is alphabetical and reverses the
    # order they ran in, which is what the sentence is describing.
    skipped: list[str] = []
    for x in (ta.get("storage_excludes") or []) + (tb.get("storage_excludes") or []):
        if x not in skipped:
            skipped.append(x)
    s = ("Storage and RSS are end states; the rest are totals over every row. "
         "The syscall rows count every descriptor, sockets included, so on a "
         "search row they measure the network rather than the disk, and no "
         "ratio between them and the disk rows means anything.")
    if skipped:
        s += (f" Storage on disk and peak RSS are read before {', '.join(skipped)}, "
              f"the rows with a concurrent writer: an engine that rewrites segments "
              f"is caught mid-rewrite there, the same row has read 3.47 and 10.11 GiB "
              f"of storage on two runs of one binary, and RSS counts a file mapped "
              f"twice during the rewrite twice.")
    if ta["source"] and tb["source"] and ta["source"] != tb["source"]:
        s += (f" The two engines were measured through different interfaces "
              f"({ta['source']} and {tb['source']}): `proc` supplies syscalls and "
              f"block-layer bytes, `cgroup` supplies block-layer operations and "
              f"bytes, so a row unavailable on one side reads `unknown` rather "
              f"than 0.")
    return s


def wrap(text: str, width: int = 76) -> list[str]:
    out, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


#: The rows the README header shows, and the name it shows them under. Four is
#: as many as fits above the fold; the full table is one link away.
HEADER_ROWS = [
    # Not "p=1": `p` is bfb's `--parallel`, which is the load generator's
    # vocabulary and not the reader's. The row below it is the same search with
    # the client pushing as hard as it can, and the pair only reads as a
    # contrast if both ends are named in words.
    ("W3", "search, one at a time"),
    ("W4", "saturating"),
    ("W11", "mixed read/write"),
    ("W9", "exact"),
]

#: Each generated block, and the file it belongs to. One command writes them
#: all and one gate step checks them all, so a run that updates one cannot
#: leave the other behind.
#:
#: `compare-full` is per dataset. It used to be one `docs/comparison.md`, which
#: meant a run of the second dataset overwrote the first dataset's table with a
#: table of different numbers under the same heading — the same overwrite the
#: README headline has, except the README is one deliberate tier's front page
#: and this is the full record. Two datasets are not ratioable (`dataset` is in
#: the harness stamp), so they do not belong in one document either. There was
#: also an index listing those documents; a generated list of two filenames in
#: a directory that already lists them is not worth a third target.
def blocks_targets(dataset: str) -> list[tuple[str, str]]:
    out = []
    if dataset == HEADLINE_DATASET:
        out.append(("README.md", "compare-table"))
        out.append(("README.md", "conformance-badge"))
    out.append((f"docs/comparison-{dataset}.md", "compare-full"))
    if dataset in LANDING_DATASETS or dataset in LANDING_TEXT_DATASETS:
        out.append((LANDING_PAGE, landing_kind(dataset)))
    return out


#: The dataset whose four rows are the README's headline table. Every other
#: dataset writes its own document and leaves the front page alone.
#:
#: Without this, the last run to render owned the front page. Running sift1m and
#: then dbpedia-openai-100K left the README quoting d=1536 numbers
#: under a caption naming SIFT1M, and the restore was a hand-run `compare.py`
#: afterwards — a step nobody would know to take.
HEADLINE_DATASET = "sift1m"


#: The published landing page, and the datasets that have a panel on it.
#:
#: A list rather than every dataset: the page carries a marker pair per panel,
#: and a dataset without one would make `--write-readme` fail at the end of a
#: night's run for a page nobody asked it to appear on. Adding a dataset here
#: means adding its marker pair to the page in the same commit.
LANDING_PAGE = "docs/index.html"
LANDING_DATASETS = ("sift1m", "dbpedia-openai-1m", "laion-small-clip",
                    "h-and-m-2048-angular-filters")

#: Text corpora with a panel in the landing page's BM25 section, below the
#: vector panels: a different query, so a different comparison.
LANDING_TEXT_DATASETS = ("scifact", "fiqa", "arguana", "quora")


def landing_kind(dataset: str) -> str:
    return f"landing-{dataset}"


def new_comparison_doc(dataset: str) -> str:
    """A per-dataset document for a dataset measured here for the first time.

    Created rather than demanded: the alternative is a run that measures a new
    dataset for forty minutes and then refuses to write its table because a file
    nobody could have known to add is missing.
    """
    begin, end = markers("compare-full")
    # No version: the generated block names the labels and the report the
    # build, and a literal here outlived the Qdrant it named.
    return (f"# strawmANN vs Qdrant: {dataset}\n\n"
            f"The table below is generated from the last full run that measured "
            f"this dataset. Anything written under it by hand is not, and is not "
            f"re-derived when the table is.\n\n"
            f"{begin}\n{end}\n")


class Markers(NamedTuple):
    """The comment pair a generated block sits between.

    Named because splicing reads `begin` and `end` positionally at four sites
    and a transposition is silent: `split(end)[0]` against a file whose blocks
    are intact still returns *something*, and what it returns is the file up to
    the wrong marker."""

    begin: str
    end: str


def markers(kind: str) -> Markers:
    return Markers(
        begin=f"<!-- BEGIN {kind} (generated by bench/harness/compare.py --write-readme) -->",
        end=f"<!-- END {kind} -->")


def banners(a_label: str, b_label: str) -> list[str]:
    """What has to be said above the numbers, in every rendering.

    Ordered by severity: STALE first (no ratio in the table means anything),
    then the licence (a ratio is not a comparative claim), then contamination.
    """
    out = []
    stale = stale_reasons(a_label, b_label)
    if stale:
        out.append("STALE: row provenance or run settings prevent a comparison. "
                   "No ratio is printed. " + "; ".join(r.rstrip(".") for r in stale) + ".")
    lic = licence(a_label, b_label)
    if lic["banner"]:
        out.append(lic["banner"])
    out += unbanded_banner(a_label, b_label)
    return out


def unbanded_banner(a_label: str, b_label: str) -> list[str]:
    """Say when no measured spread applies to this dataset's ratios.

    `parity_band` refuses a floor measured on another corpus, which is right —
    run-to-run spread does not carry across a twelvefold change in dimension.
    But refusing it silently leaves `1.00x` and `0.99x` printed bare, and a
    bare ratio reads as a result. On dbpedia-openai-100K three rows sit within
    1% of parity (W9 1.01x, W10-ef256 1.00x, W10-ef512 0.99x) and nothing has
    judged any of them.

    One line for the table, not a verdict per row: the absence is a property of
    the dataset, and `report.py` already says it per row where a reader is
    looking at one row.
    """
    meta = read_noise_meta(a_label, b_label)
    if not meta.get("rsd"):
        return []
    # One gate, `floor_refused`, as `parity_band` and the report page ask it;
    # each reason has its own sentence because the fixes differ: another
    # corpus needs a floor for this corpus, another environment a floor
    # measured under this one, another engine `--reps N` (which folds each
    # arm's own spread) or a floor measured on the engine that is missing.
    match floor_refused(meta, a_label, b_label):
        case "dataset":
            ds = dataset_spec_of(a_label, b_label).get("name")
            return [(f"NO NOISE FLOOR for {ds}: the measured spread on disk is "
                     f"{meta.get('dataset')}'s, and run-to-run spread does not carry "
                     f"between corpora, so no ratio below is banded. A ratio near 1.0 "
                     f"here has not been shown to be a difference, nor shown not to be.")]
        case "env":
            return [("NO NOISE FLOOR for this pair: the measured spread on disk was "
                     "measured under another environment hash (SMT, governor, "
                     "isolation: findings 46), so no ratio below is banded.")]
        case "engine":
            arms = meta.get("arms")
            whose = (f"the measured spread on disk is {', '.join(arms)}'s alone" if arms
                     else "the measured spread on disk does not record which engine it "
                          "was measured on, and a floor is always one engine's: "
                          "`measure_noise` reads one label's repetitions")
            return [(f"NO NOISE FLOOR for this pair: {whose}. Run-to-run spread does "
                     f"not carry between engines, so no ratio below is banded. "
                     f"Findings 38: on W3 this floor reads 0.46% while Qdrant's own "
                     f"spread over twelve runs is 13.16%, 934 to 1,806 qps.")]
    return []


def engine_name(label: str) -> str:
    """The engine a label measured, as the README names it.

    A Qdrant build copied under its own name (`qdrant-dev-bfc0eab31`, the BM25
    pin) is still Qdrant: its process name is that name cut to the kernel's 15
    characters, which titled a column `qdrant-dev-bfc0` and, while only the
    column used this, put `[qdrant-dev-e5fa: ...]` in the README's notes (1102).
    """
    return engine_kind(read_json(label, "run.json")) or label


def engine_display(label: str) -> str:
    """How prose names the engine a label measured: strawmANN, Qdrant, or the
    label when its run says neither."""
    name = engine_name(label)
    return DISPLAY.get(name, name)


def column_title(label: str) -> str:
    """The label with the engine version its `run.json` recorded, if any.

    The header used to hardcode `qdrant 1.19` beside whatever label was
    passed, so a run against another image would have printed the wrong
    version under a column of its numbers. Only Qdrant reports a version
    string; strawmann is identified by commit in the full table's provenance.
    Major.minor: the block is the README's above-the-fold summary, and the
    full version and image digest are one link away in the provenance table.
    """
    meta = read_json(label, "run.json")
    # The engine, not the label. A column of this block identifies which
    # *engine* the numbers came from, and labels are per run and reused: the
    # front page read `strawmann` / `qdrant` only because those happened to be
    # the label names, and pointing it at the same pair measured under
    # `sm-sift-perf` / `qd-sift-perf` would have put run bookkeeping above the
    # fold. The full table underneath still names the labels, and the
    # provenance section names commits and digests.
    name = engine_display(label)
    v = (meta.get("qdrant") or {}).get("version")
    return f"{name} {'.'.join(str(v).split('.')[:2])}" if v else name


def matched_anchors(a_label: str, b_label: str) -> tuple[dict, dict, dict, int] | None:
    """The equal-recall frontier's best anchor, its top-of-curve anchor, its
    lowest anchor, and how many anchors there were; `None` when the pair cannot
    license one, or when the report refuses its frontier (a drifted W10 row:
    sm/qd-sift-perf-1109 published the refused point as its headline).

    Shared by `matched_line` and `landing_block`, whose docstrings say why
    each refusal below is there."""
    if not licence(a_label, b_label).get("comparative"):
        return None
    # What "results missing" raises, and only that: `load_run`'s SystemExit for
    # a label with no rows.json, and an unreadable or truncated file.
    # Anything else is a bug, and catching it silently dropped the
    # equal-recall line from README and the landing panel with nothing said.
    try:
        a, b = report_data.load_run(a_label), report_data.load_run(b_label)
    except (SystemExit, OSError, json.JSONDecodeError):
        return None
    if report_data.matched_recall_refusal([a, b]):
        return None
    rows = report_data.matched_ratios(report_data.frontier_points(a, bfb_only=True),
                                      report_data.frontier_points(b, bfb_only=True))
    if len(rows) < 2:
        return None
    rows = sorted(rows, key=lambda r: r["recall"])
    return (max(rows, key=lambda r: r["ratio"]), rows[-1],
            min(rows, key=lambda r: r["ratio"]), len(rows))


def unsettled(anchor: dict) -> str:
    """The anchor's interval, when it holds 1.0: ` (0.97x to 1.70x, not a
    measured lead)`; else nothing. sm/qd-sift-perf-1112's headline ended
    `falling to 1.28x at 0.9976` for an anchor the report gives as 0.97 to
    1.70x."""
    band = anchor.get("band")
    if band is None or not (band.low <= 1.0 <= band.high):
        return ""
    return f" ({fmt_ratio(band.low)} to {fmt_ratio(band.high)}, not a measured lead)"


def anchor_tail(best: dict, top: dict, low: dict) -> str:
    """What follows the best anchor. "Falling to" the top of the curve is
    false when the best *is* the top: sm/qd-hnm-perf-1109 read `best at recall
    0.9989, falling to 2.22x at 0.9989` and never named its low, 1.70x. A low
    between the two is named as well: sm/qd-hnm-perf-1201 read `falling to
    2.08x` over a curve that reaches 1.91x."""
    lowest = f"lowest {fmt_ratio(low['ratio'])} at {low['recall']:.4f}{unsettled(low)}"
    if best is top:
        return f", the top of the curve; {lowest}"
    tail = f", falling to {fmt_ratio(top['ratio'])} at {top['recall']:.4f}{unsettled(top)}"
    return f"{tail}, {lowest}" if low["ratio"] < top["ratio"] else tail


def matched_line(a_label: str, b_label: str) -> str | None:
    """The equal-recall comparison, for the block that leads with equal-`ef`.

    §7.4 compares at equal recall, and every ratio in the table above it is at
    equal `ef`, which is not equal work. The frontier is the licensed number and
    it lived only on the report page, so the front page led with 2.20x and a
    reader had no way to know that the comparison the spec actually asks for
    reads lower and is not flat.

    The line is dropped rather than raised when the pair cannot produce a
    frontier -- one arm without a sweep, or a T3 refusal.

    `SystemExit` is caught explicitly beside `Exception`, and it is the case
    that matters rather than a defensive flourish: `report_data.load_run` raises
    it for a label with no `rows.json`, which is a CLI's way of saying "run the
    benchmark first" and is *not* an `Exception` subclass. CI has no results at
    all, so `--check-readme` there hits exactly that path, and catching only
    `Exception` let it out and failed the build on a line whose whole contract
    is to be optional.
    """
    # The generated blocks take only licensed numbers. Without this the line
    # would put a frontier from a T3-failed pair on the front page, which is
    # precisely what the report page shows *under a banner* and the documents
    # do not show at all.
    anchors = matched_anchors(a_label, b_label)
    if anchors is None:
        return None
    best, top, low, n = anchors
    # Best and top-of-curve rather than a bare range, because the range's own
    # endpoints hide the shape: on `rel-0921` the minimum *is* the highest-recall
    # anchor, so "1.48x to 2.12x" and "narrowing to 1.48x" said the same thing
    # twice and neither said that the frontier falls where recall is tightest.
    return (f"at equal recall (§7.4's comparison, not equal ef): "
            f"{fmt_ratio(best['ratio'])} at recall {best['recall']:.4f}{unsettled(best)}"
            f"{anchor_tail(best, top, low)}, over {n} anchors")


def header_block(a_label: str, b_label: str,
                 a: dict[str, dict], b: dict[str, dict]) -> str:
    """The compact block README.md embeds.

    Generated rather than hand-written because it was hand-written once and went
    stale immediately: the header carried 4,055 for search p=1 while the full
    table said 3,985, a figure from before the W11 fix. Two copies of a number
    drift, and the copy a reader sees first is the one that drifts unnoticed.

    It carries the same refusals as the full table. It used to keep only
    `(a, b, ratio)` and skip any row without a ratio, so a contaminated row
    printed clean and a row refused for unequal recall simply vanished, which
    is the one rendering where a refusal most needs to be visible.
    """
    rows = {r.id: r for r in joined(a_label, b_label, a, b)}
    width = max(len(name) for _, name in HEADER_ROWS)
    # This block names engines rather than labels (`column_title`), so its prose
    # has to as well: a header reading `strawmann` above a note reading
    # `sm-sift-perf` makes the reader work out that they are the same run. The
    # full table below keeps labels, because there the columns *are* labels.
    engines = prose_names(a_label, b_label)

    def as_engines(text: str) -> str:
        return as_names(text, engines)

    lines = [(f"  {'':<{width}}  {column_title(a_label):>12} "
             f"{column_title(b_label):>16} {'ratio':>10}")]
    notes = []
    for wid, name in HEADER_ROWS:
        r = rows.get(wid)
        if not r:
            continue
        lines.append(f"  {name:<{width}}  {r.sa:>12} {r.sb:>16} {r.ratio:>10}")
        if r.notes:
            notes.append(f"  {name}: {as_engines(r.note_text)}")
    lines.append(f"  {'':<{width}}  {'qps':>12} {'qps':>16}")
    lines += ["", as_engines(scope_line(a_label, b_label))]
    ml = matched_line(a_label, b_label)
    if ml:
        lines += ["", "  " + ml]
    if notes:
        lines += ["", *notes]
    for bnr in banners(a_label, b_label):
        lines += [""] + ["  " + ln for ln in wrap(as_engines(bnr), 74)]
    return "```\n" + "\n".join(lines) + "\n```"


def md_note(notes: list[Note]) -> str:
    """A row's notes as one markdown cell, "; " between two of them.

    Joined from the typed notes, not from their bracketed text: stripping
    every bracket from that string took the brackets a note's own sentence
    carried with them. A `|` or a newline in a declined row's detail would
    close the cell, as in `conformance_block`.
    """
    return " ".join("; ".join(n.text for n in notes).split()).replace("|", "\\|")


def full_block(a_label: str, b_label: str,
               a: dict[str, dict], b: dict[str, dict]) -> str:
    """The full markdown table, every row, that `docs/comparison-<dataset>.md` embeds.

    The prose around it discusses runs that are now history (the W11 fix was
    measured at 7,260 qps, and that number stays in the narrative because it is
    what the fix measured). This block is the current run, always, and says so.
    """
    purpose = purpose_of()
    names = prose_names(a_label, b_label)
    a_name, b_name = names[a_label], names[b_label]
    rows = []
    for bnr in banners(a_label, b_label):
        rows += [f"> **{bnr}**", ""]
    # The id and its purpose are separate columns, as they are in the HTML
    # report: one cell holding "W10-ef32 recall control, ef=32 (latency only)"
    # is a label, not a table.
    rows += [(f"| id | workload | {a_name} qps | {b_name} qps | ratio "
             f"| {a_name} p50/p99 | {b_name} p50/p99 | recall@10 | notes |"),
             "|---|---|--:|--:|--:|--:|--:|--:|---|"]
    for r in detail_rows(a_label, b_label, a, b):
        wid = r["id"]
        name = purpose.get(wid, "")
        note = as_names(md_note(r["notes"]), names)
        # Recall is a property of the configuration, not of the engine, when
        # both engines searched the same ef; two cells that always agree are
        # one cell.
        recall = r["a_recall"] if r["a_recall"] == r["b_recall"] else \
            f"{r['a_recall']} / {r['b_recall']}"
        rows.append(f"| {wid} | {name} | {r['a_qps']} | {r['b_qps']} | {r['ratio']} "
                    f"| {r['a_lat']} | {r['b_lat']} | {recall} | {note} |")

    note = text_index_note(a_label, b_label)
    if note:
        rows += ["", note]
    if note := dataset_tests_note(a, b):
        rows += ["", note]
    rel = relevance_block(a_label, b_label)
    if rel:
        rows += ["", *rel]
    io = storage_and_io(a_label, b_label, a, b, markdown=True)
    if io:
        rows += ["", ("**Storage and I/O.** Queries per second is half the "
                 "comparison: the two engines hold and write very different "
                 "amounts for the same collection, and only this table shows "
                 "what that buys and costs."), "", *io]
    wall = any(r.get("qps_bfb_median") is not None for r in [*a.values(), *b.values()])
    rows += ["", ("qps is wall-clock: queries / bfb's `duration_secs`, not bfb's "
                  "`Median qps` (kept per row as `qps_bfb_median`), which is a median of "
                  "a rate series and understates short rows. " if wall else
                  "qps here is bfb's `Median qps`: these rows predate the harness's "
                  "wall-clock figure (queries / `duration_secs`), which understates "
                  "short rows by up to ~14% (W4). ") +
             "Latency is client-side "
             "round trip. §7.4: a closed-loop p99 is not a latency result, because a "
             "stalled server stops receiving requests and the tail it did not serve "
             "never appears; the `W4-sat` rows are the open-loop ones, and read "
             "`saturated` where a client p50 past one second says the offered rate "
             "was not served. A ratio is printed only where both engines' recall@10 "
             f"at the row's `ef` is known and within {RECALL_TOL}; `-` with `recall unequal` "
             "or `recall missing` says which. A `-` under recall means the sweep "
             "does not speak for that row's configuration rather than that recall "
             "was poor."]
    mism = env_mismatch(a_label, b_label)
    if mism:
        rows += ["", "**Environment mismatch between the two runs:** " + "; ".join(mism) + "."]
    conf = conformance_block(a_label, b_label)
    if conf:
        rows += ["", *conf]
    rows += ["", environment_note(a_label, b_label, a, b)]
    return "\n".join(rows)


def conformance_block(a_label: str, b_label: str) -> list[str]:
    """§8's tiers, generated into the same block as the table.

    Every dataset's document carried a throughput table and no conformance
    result, and the tiers are what license the table: two engines have to be
    shown to answer the same question before their speeds mean anything.
    sift1m's document had them only because §1 was written by hand, so
    dbpedia-openai-100K — measured later, never hand-annotated — asserted
    nothing at all about d=1536 conformance while printing ratios all the same.

    Read from whichever arm ran the differ; it writes one `conformance.json`
    describing the pair, not one per engine.
    """
    for label in (a_label, b_label):
        conf = read_json(label, "conformance.json")
        if conf.get("tiers"):
            break
    else:
        return []
    out = ["**§8 conformance.** The tiers that license the table above.", "",
           "| tier | result | detail |", "|---|---|---|"]
    for t in conf["tiers"]:
        verdict = ("note (reported only)" if t.get("skipped")
                   else "pass" if tier_passed(t)
                   else "advisory, not met (reported only)" if t.get("advisory")
                   else "**FAIL**")
        if t.get("engine"):
            verdict += f" ({t['engine']})"
        # The differ's details carry `|` as a field separator ("... max=1.5e-5 |
        # ids agree up to ε-ties | ..."), which closes the cell early and shears
        # the rest of the row into columns that do not exist.
        detail = " ".join(str(t.get("detail") or "").split()).replace("|", "\\|")
        # Rows written before the differ dropped its em dashes still carry
        # them, and the published docs quote these details verbatim.
        detail = detail.replace(" \u2014 ", ", ").replace("\u2014", ",").replace("\u2013", "-")
        out.append(f"| {t.get('tier','?')} | {verdict} | {detail} |")
    reached = conf.get("tier_reached")
    licenses = []
    if conf.get("licenses_perf"):
        licenses.append("performance")
    if conf.get("licenses_comparative"):
        licenses.append("comparative")
    tail = f"Reached **{reached}**" if reached else "No tier reached"
    tail += (f"; licenses {' and '.join(licenses)} claims."
             if licenses else "; licenses no claims.")
    if conf.get("hash"):
        tail += f" Conformance hash `{conf['hash']}`."
    out += ["", tail]
    return out


def conformance_badge(a_label: str, b_label: str, dataset: str) -> str:
    """README's conformance badge, from the dataset's own conformance row.

    It was a hand-typed `T0 -> T4` that no run had to agree with: a pair
    that stopped at T2 would have kept it.
    """
    tier = conformance_tier(a_label, b_label) or "none"
    ok = licence(a_label, b_label)["comparative"]
    said = f"T0 to {tier}" if tier != "none" else "no row"
    badge = (f"T0 %E2%86%92 {tier}" if tier != "none" else "no row").replace(" ", "%20")
    return (f'  <a href="docs/comparison-{dataset}.md"><img alt="Conformance on {dataset}: '
            f'{said}{" pass" if ok else ", not licensed"}" '
            f'src="https://img.shields.io/badge/conformance-{badge}-'
            f'{"2ea44f" if ok else "lightgrey"}"></a>')


def _block_contents(body: str, kind: str) -> slice | None:
    begin, end = markers(kind)
    if body.count(begin) != 1 or body.count(end) != 1:
        return None
    start, stop = body.index(begin) + len(begin), body.index(end)
    return slice(start, stop) if start <= stop else None


def splice_readme(blocks: dict[str, str], dataset: str) -> int:
    originals = {}
    pending = {}
    try:
        targets = blocks_targets(dataset)
        for name, kind in targets:
            path = ROOT / name
            if path not in pending:
                originals[path] = path.read_text() if path.exists() else None
                if originals[path] is None and kind != "compare-full":
                    raise FileNotFoundError(path)
                pending[path] = (new_comparison_doc(dataset) if originals[path] is None
                                 else originals[path])
            body = pending[path]
            span = _block_contents(body, kind)
            if span is None:
                print(f"{name} needs exactly one ordered {kind} marker pair", file=sys.stderr)
                return 1
            pending[path] = f"{body[:span.start]}\n{blocks[kind]}\n{body[span.stop:]}"
        # A later block in the same file must not erase a nested one.
        for name, kind in targets:
            body = pending[ROOT / name]
            span = _block_contents(body, kind)
            if span is None or body[span] != f"\n{blocks[kind]}\n":
                print(f"{name} has conflicting {kind} markers", file=sys.stderr)
                return 1
        changes = {p: text.encode() for p, text in pending.items() if text != originals[p]}
        with publish_files(changes):
            pass
    except (OSError, UnicodeError, KeyError) as exc:
        print(f"Cannot update comparison documents ({exc})", file=sys.stderr)
        return 1
    for path in pending:
        print(f"{path.relative_to(ROOT)}: {'updated' if path in changes else 'already current'}")
    return 0


def readme_is_current(blocks: dict[str, str], have_results: bool,
                      a_label: str = "", b_label: str = "",
                      dataset: str = "sift1m") -> int:
    """Gate step: fail if a generated block is not what compare.py would emit.

    `bench/results/` is gitignored, so a fresh clone and CI have nothing to check
    against. Reported rather than failed: "no data" is not "wrong data".

    Neither is "data that may not be published". `fullrun.render` calls
    `--write-readme` only when nothing refuses the results, so a STALE or
    UNLICENSED set can never have been rendered into these blocks, and demanding
    freshness of it asks for a file the publish gate forbids writing. Those
    mismatches are printed, because they are real, but do not fail the step —
    which is what its contract in `scripts/check.py` says.

    Found by the dbpedia-openai-1m run: stopped before its differ, it
    left measured rows, no conformance row, and a red gate whose printed remedy was
    the one thing §8 forbids for unlicensed rows.
    """
    if not have_results:
        print("no measured results on this host; generated tables not checked")
        return 0
    rc = 0
    problems = 0
    stale = stale_reasons(a_label, b_label) if a_label and b_label else []
    lic = licence(a_label, b_label) if a_label and b_label else {"comparative": True}
    publishable = not stale and bool(lic.get("comparative"))
    for name, kind in blocks_targets(dataset):
        path = ROOT / name
        if not path.exists():
            print(f"{name} does not exist", file=sys.stderr)
            problems += 1
            continue
        s = path.read_text()
        span = _block_contents(s, kind)
        if span is None:
            print(f"{name} needs exactly one ordered {kind} marker pair", file=sys.stderr)
            problems += 1
            continue
        if s[span].strip() != blocks[kind].strip():
            print(f"{name}'s {kind} table is stale.", file=sys.stderr)
            if publishable:
                print(f"Run: bench/harness/compare.py {a_label} {b_label} --write-readme",
                      file=sys.stderr)
            problems += 1
            continue
        print(f"ok: {name}'s {kind} table matches the measured results")
    # The measured results themselves may be what is stale. That is reported
    # loudly and does not fail the gate: development on this host would
    # otherwise be blocked by result sets that only a full re-run can replace,
    # and the tables already say STALE / UNLICENSED where a reader will see it.
    if stale or not lic.get("comparative"):
        print("\n!! WARNING: the measured results on this host do not support a "
              "comparative claim, and the generated tables say so:", file=sys.stderr)
        for reason in stale:
            print(f"!!   STALE: {reason}", file=sys.stderr)
        if not lic.get("comparative"):
            print(f"!!   {lic.get('banner') or 'licenses_comparative is false'}",
                  file=sys.stderr)
        print("!! Re-run bench/harness/fullrun.py to replace them.", file=sys.stderr)
    if problems:
        if publishable:
            rc = 1
        else:
            print(f"!! {problems} generated block(s) above do not match, and this "
                  f"step is not failing for them: a result set that may not be "
                  f"published cannot be written into those blocks at all.",
                  file=sys.stderr)
    return rc
