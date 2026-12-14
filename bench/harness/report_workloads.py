#!/usr/bin/env python3
"""The per-workload sections: each row's resource metrics side by side, its
configuration, and the collections it ran against.
"""

from __future__ import annotations

import html
from typing import NamedTuple

import pandas as pd

import compare_markdown
import compare_row
import procstat
import workloads
from report_counters import _faults_cell
from report_data import Run, describe, pair_rows, ratio_value, row_bracket_s
from report_noise import load_noise, reps_of
from report_resources import placements_of
from report_throughput import band_label, caveat_span, note_span, ratio_class

# --------------------------------------------------------------------------
# Per-workload sections: one table each, metric down and engine across
# --------------------------------------------------------------------------

def _dur(v) -> str:
    """Microseconds as `compare_markdown.fmt_us` writes them, "-" when missing.
    Not `report_latency._us`, which returns markup for a missing value: the
    two sharing one name once put five empty latency rows in every ingest
    section."""
    return "-" if v is None else compare_markdown.fmt_us(v)


def _lat(r: dict, key: str):
    return (r.get("latency") or {}).get(key)


#: What each per-workload table shows, in the order a reader needs it: the
#: headline, then what it cost in latency, then whether the two engines were
#: answering the same question (recall), then where the time went.
#:
#: One row per metric and one column per engine, which is the whole point of
#: the change: the joined table put twenty workloads down the page and every
#: metric across it, so comparing two engines on one workload meant reading
#: along a wide row and comparing two numbers separated by four columns.
#: `(label, format, raw, direction)`. The comparison column reads `raw`, never
#: the formatted cell: `422 µs` against `6.23 ms` is a real 14.8x that string
#: parsing refused, because the two cells had chosen different units. Comparing
#: what is displayed rather than what was measured is a bug waiting for a unit
#: change. `flat` means no direction — `queries sent` is an input, and a ratio
#: of inputs describes the harness.
def _cpu(r: dict):
    v = (r.get("cpu_user_s") or 0) + (r.get("cpu_system_s") or 0)
    return v or None


#: Rows whose value is decided by §5.5's placement rather than by the engine:
#: an engine mapping a file writes bytes and holds page cache for that reason.
#: Their comparison is suppressed unless both engines are known to have served
#: from the same placement.
PLACEMENT_SENSITIVE = {"peak RSS", "disk written", "disk read"}

#: Totals over the row rather than rates, so their ratio is only the engines'
#: when both sent the same number of queries. Per-arm `-n` pinning can give
#: one twice the other's: FiQA's W15-b0 read `cpu 0.78x` with 100,000 queries
#: against 50,000, where per query strawmANN used 291 µs to Qdrant's 450 µs.
EXTENSIVE = {"wall clock", "cpu", "waiting for a core", "migrations",
             "disk written", "disk read"}

#: Durations that bfb's 3 s polling floor can cut: a floored cell is an upper
#: bound, so a ratio against it is not a measurement (Quora's `6.34x`).
FLOORABLE = {"  of which index wait", "time to Green"}


def _ratio_meaningful(name: str, rows: list) -> bool:
    """Whether `name`'s comparison column means anything for these rows."""
    if name in EXTENSIVE:
        sent = {r.get("n_queries") for r in rows if r}
        if len(sent) > 1:
            return False
    return not (name in FLOORABLE and any(r and r.get("time_to_green_floored") for r in rows))

def _bytes(n) -> str:
    """`procstat.human_bytes`, but "-" for an unrecorded figure, so a row
    neither engine recorded is skipped rather than read "unknown unknown"."""
    return "-" if n is None or pd.isna(n) else procstat.human_bytes(n)


WORKLOAD_METRICS: list[tuple[str, object, object, str]] = [
    ("client p50", lambda r: _dur(_lat(r, "client_p50_us")),
     lambda r: _lat(r, "client_p50_us"), "down"),
    ("client p99", lambda r: _dur(_lat(r, "client_p99_us")),
     lambda r: _lat(r, "client_p99_us"), "down"),
    ("client p99.9", lambda r: _dur(_lat(r, "client_p999_us")),
     lambda r: _lat(r, "client_p999_us"), "down"),
    ("server p50", lambda r: _dur(_lat(r, "server_p50_us")),
     lambda r: _lat(r, "server_p50_us"), "down"),
    ("server p99", lambda r: _dur(_lat(r, "server_p99_us")),
     lambda r: _lat(r, "server_p99_us"), "down"),
    ("wall clock", lambda r: f"{r['wall_s']:,.1f} s" if r.get("wall_s") else "-",
     lambda r: r.get("wall_s"), "down"),
    # What an ingest row is actually about, and what it showed none of: the
    # split between pushing the points and waiting for the index. `wall clock`
    # is their sum plus the harness's own overhead, so a row that is slow to
    # Green and fast to upload read exactly like its opposite.
    ("  of which upload", lambda r: f"{r['upload_s']:,.1f} s" if r.get("upload_s") else "-",
     lambda r: r.get("upload_s"), "down"),
    ("  of which index wait", lambda r: f"{r['index_wait_s']:,.1f} s" if r.get("index_wait_s") else "-",
     lambda r: r.get("index_wait_s"), "down"),
    # `time_to_green_floored` is the *flag* (bfb's 3 s polling floor was hit);
    # the duration is `index_wait_s`. Formatting the flag with `:,.1f` printed
    # `1.0 s` for every floored row and nothing for the rest.
    ("time to Green", lambda r: (f"{r['index_wait_s']:,.1f} s"
                                 + (" (at bfb's polling floor)" if r.get("time_to_green_floored") else "")
                                 if r.get("index_wait_s") else "-"),
     lambda r: r.get("index_wait_s"), "down"),
    ("queries sent", lambda r: f"{r['n_queries']:,.0f}" if r.get("n_queries") else "-",
     lambda r: None, "flat"),
    ("cpu", lambda r: f"{_cpu(r):,.1f} s" if _cpu(r) else "-", _cpu, "down"),
    # A lambda, not the name: the table is built at import and
    # `_pct_of_wall` is defined below it, so the lookup has to wait.
    ("cpu, % of wall", lambda r: _pct_of_wall(r), lambda r: None, "flat"),  # noqa: PLW0108
    ("waiting for a core", lambda r: (compare_markdown.fmt_us(r["runqueue_wait_s"] * 1e6)
                                      if r.get("runqueue_wait_s") is not None else "-"),
     lambda r: r.get("runqueue_wait_s"), "down"),
    ("migrations", lambda r: (f"{r['migrations']:,.0f}"
                              if r.get("migrations") is not None else "-"),
     lambda r: r.get("migrations"), "down"),
    # No comparison column. The cell is two numbers and the ratio was computed
    # from one of them: W6 showed `105,601 / 0` against `426,480 / 295,895`
    # labelled 4.04x, which is the minor-fault ratio sitting under a cell whose
    # larger figure is the major-fault count. The pair is the reading (see
    # `_faults_cell`), and there is no single ratio of a pair. Major faults are
    # also decided by §5.5's placement — an engine mapping a file faults for
    # that reason — so the comparison this row wants is the one
    # `PLACEMENT_SENSITIVE` suppresses anyway.
    ("faults min/maj", lambda r: _faults_cell(r)[0],
     lambda r: None, "flat"),
    ("peak RSS", lambda r: _bytes(r.get("rss_peak_bytes")),
     lambda r: r.get("rss_peak_bytes"), "down"),
    ("disk written", lambda r: _bytes(r.get("disk_write_bytes")),
     lambda r: r.get("disk_write_bytes"), "flat"),
    ("disk read", lambda r: _bytes(r.get("disk_read_bytes")),
     lambda r: r.get("disk_read_bytes"), "flat"),
]


def _pct_of_wall(r: dict) -> str:
    cpu = (r.get("cpu_user_s") or 0) + (r.get("cpu_system_s") or 0)
    wall = row_bracket_s(r)
    return f"{cpu / wall * 100:,.0f}%" if cpu and wall else "-"


#: Numbers hiding inside a formatted cell, so a comparison column can be
#: computed from what the reader is actually looking at rather than from a
#: second, differently-rounded path through the same fields.
def _compare(x, y, direction: str) -> str:
    """`x` against `y`, from the measured values.

    A `flat` metric gets nothing by construction, and so does a comparison
    against zero: strawmANN writes 0 bytes to disk, and "infinitely better" is
    not a number a table should print.
    """
    if direction == "flat" or x is None or y is None:
        return ""
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        return ""
    if x == 0 or y == 0:
        return ""
    ratio = x / y if direction == "up" else y / x
    if 0.98 <= ratio <= 1.02:
        return '<span class="muted">~equal</span>'
    klass = "up" if ratio > 1 else "down"
    return f'<span class="{klass}">{compare_row.fmt_ratio(ratio)}</span>'


def _row_config(rows: list) -> str:
    """What this row actually ran, from the row itself.

    A section that says `search, saturating` without saying `ef=128, -p 8` is
    describing a purpose rather than a measurement, and `ef` is the knob the
    whole comparison turns on.
    """
    r = next((x for x in rows if x), None)
    if not r:
        return ""
    bits = []
    if r.get("ef") is not None:
        bits.append(f"ef={r['ef']}")
    if r.get("exact"):
        bits.append("exact")
    if r.get("load_mode"):
        bits.append(str(r["load_mode"]))
    # An open-loop row's offered rate, and what it is a fraction of. §4 sets
    # the arms at a fraction of *measured* saturation, so the absolute rate
    # differs between the two engines by design and the row has to say both
    # numbers for either to mean anything.
    if r.get("rps_target"):
        bit = f"offered={r['rps_target']:,}/s"
        if r.get("rps_fraction"):
            bit += f" ({r['rps_fraction']:.0%} of saturation"
            if r.get("saturation_qps"):
                # `--rps-reference` pins a previous run's saturation for both
                # arms; the row said "measured" for that too.
                how = "pinned reference" if r.get("rps_reference_source") == "pinned" \
                    else "measured"
                bit += f", {how} {r['saturation_qps']:,.0f} qps"
            bit += ")"
        bits.append(bit)
    if r.get("collection"):
        bits.append(f"collection={r['collection']}")
    # What the client offered. The rows do not agree about it (W10's ladder is
    # `-p 8`, W6's and W12's are bfb's default of 2) and their throughput
    # shares one column, so a qps read across rows without this is a
    # comparison of two different loads (findings 52). A defaulted value is
    # marked, because "pinned at 8" and "bfb's default" are different facts.
    if r.get("client_parallel") is not None or r.get("client_threads") is not None:
        got = [(f"-p {r['client_parallel']}" if r.get("client_parallel") is not None
                else "-p n/a under --rps")]
        for flag, key in (("-t", "client_threads"), ("-c", "client_connections")):
            if r.get(key) is not None:
                got.append(f"{flag} {r[key]}")
        deflt = (r.get("client_defaults") or "").split()
        bits.append("client " + " ".join(got)
                    + (f" ({', '.join(deflt)} bfb default)" if deflt else ""))
    if r.get("n_requested"):
        bits.append(f"n={r['n_requested']:,}")
    ov, rs = r.get("quantization_oversampling"), r.get("quantization_rescore")
    if ov is not None:
        bits.append(f"oversampling={ov:g}")
    if rs is not None:
        bits.append(f"rescore={str(rs).lower()}")
    return " · ".join(bits)


class _SectionContext(NamedTuple):
    """What every workload section asks of the pair, asked once."""
    runs: list[Run]
    noise: dict
    reps: int | None
    same_placement: bool
    #: §4's caveats already printed, for `caveat_span`.
    caveats_shown: dict

    @property
    def two(self) -> bool:
        return len(self.runs) == 2


def _section_verdict(wid: str, jr: compare_row.Row | None,
                     ctx: _SectionContext) -> tuple[str, tuple[str, str, str]]:
    """The headline: the ratio and its verdict, in the heading so the section
    is scannable without opening the table, and its entry in the index."""
    if jr is not None:
        rs = jr.ratio
        if ratio_value(rs) is not None:
            klass, v = ratio_class(wid, ratio_value(rs), ctx.noise, ctx.reps)
            tip = f' title="{html.escape(v)}"' if v else ""
            band = f' <span class="wl-band">{b}</span>' if (b := band_label(v)) else ""
            return (f'<span class="wl-ratio {klass}"{tip}>{rs}</span>{band}',
                    (wid, rs, klass))
        if rs and rs != "-":
            return f'<span class="wl-ratio muted">{rs}</span>', (wid, rs, "muted")
    return "", (wid, "-", "muted")


def _lead_row(wid: str, rows: list, jr: compare_row.Row | None, ctx: _SectionContext,
              comparable: bool) -> tuple[str, str, bool]:
    """The section's first row, its metric name, and whether the rows below
    may still be compared (a refused ratio is refused for them too)."""
    two = ctx.two
    # The open-loop arms offer a fixed rate. Both engines served it, so the lead
    # figure is the *offer*, and "~equal" describes the harness.
    offered = any(r and r.get("load_mode") == "open-loop" for r in rows)
    # qps first and always, even where it is a status word rather than a
    # number: "n/a" on a declined construct is the answer, not a gap.
    # An ingest row has no queries per second, and printing its status word
    # under that heading made `ok` the headline of every upload section.
    # Lead with the figure the row is actually about.
    if any(r and r.get("qps") is not None for r in rows):
        texts = [f'{r["qps"]:,.0f}' if r and r.get("qps") is not None
                 else (r.get("status", "-") if r else "-") for r in rows]
        lead_raw = [r.get("qps") if r else None for r in rows]
        lead, lead_dir = "qps", "up"
    else:
        texts = [(f"{r['wall_s']:,.1f} s" if r and r.get("wall_s") else
                  (r.get("status", "-") if r else "-")) for r in rows]
        lead_raw = [r.get("wall_s") if r else None for r in rows]
        lead, lead_dir = "wall clock", "down"
    cells = "".join(f'<td class="num"><b>{t}</b></td>' for t in texts)
    # A refusal in `compare.Row` (STALE, contaminated, unstamped, unequal
    # recall, W11's policy) is a refusal here too. This cell used to divide
    # the two qps figures itself and printed `2.00x` under a `-` in the
    # throughput table, for the same row of the same run.
    refused = jr is not None and jr.ratio == "-"
    if refused:
        comparable = False
        lead_cmp = '<span class="muted">-</span>'
    elif jr is not None:
        v = ratio_value(jr.ratio)
        lead_cmp = (f'<span class="{ratio_class(wid, v, ctx.noise, ctx.reps)[0]}">'
                    f'{html.escape(jr.ratio)}</span>' if v is not None
                    else f'<span class="muted">{html.escape(jr.ratio)}</span>')
    else:
        lead_cmp = "" if offered or not two else _compare(lead_raw[0], lead_raw[1], lead_dir)
    cmp_ = (f'<td class="num">{lead_cmp}</td>' if comparable or refused
            else ("<td></td>" if two else ""))
    return lead, f'<tr><td class="desc"><b>{lead}</b></td>{cells}{cmp_}</tr>', comparable


def _recall_row(jr: compare_row.Row | None, ctx: _SectionContext, comparable: bool) -> str:
    """recall@10 for both engines, where the join knows either; "" otherwise."""
    if jr is None or (jr.rec_a is None and jr.rec_b is None):
        return ""
    rec = [jr.rec_a, jr.rec_b][:len(ctx.runs)]
    texts = [f"{x:.4f}" if x is not None else "-" for x in rec]
    cells = "".join(f'<td class="num">{t}</td>' for t in texts)
    cmp_ = (f'<td class="num">{_compare(rec[0], rec[1], "up")}</td>' if comparable
            else ("<td></td>" if ctx.two else ""))
    return f'<tr><td class="desc">recall@10</td>{cells}{cmp_}</tr>'


def _metric_rows(rows: list, lead: str, ctx: _SectionContext, comparable: bool) -> list[str]:
    """The `WORKLOAD_METRICS` this row measured, the headline excepted."""
    body = []
    for name, fn_, raw_, direction in WORKLOAD_METRICS:
        vals = [fn_(r) if r else "-" for r in rows]
        raws = [raw_(r) if r else None for r in rows]
        if all(v == "-" for v in vals):
            continue
        if name == lead:          # already the headline
            continue
        cells = "".join(f'<td class="num">{v}</td>' for v in vals)
        ok = (comparable and (ctx.same_placement or name not in PLACEMENT_SENSITIVE)
              and _ratio_meaningful(name, rows))
        cmp_ = (f'<td class="num">{_compare(raws[0], raws[1], direction)}</td>' if ok
                else ("<td></td>" if ctx.two else ""))
        body.append(f'<tr><td class="desc">{name}</td>{cells}{cmp_}</tr>')
    return body


def _section_notes(wid: str, jr: compare_row.Row | None, caveats_shown: dict) -> str:
    """The joined row's notes, each said once, and §4's caveat for the row."""
    notes, seen_notes = [], set()
    if jr is not None:
        for n in jr.notes:
            t = n.text
            # The whole note, label included: keyed on the text after the
            # label, the second engine's "FAILED" or contamination note
            # was dropped as a repeat of the first's. A caveat both
            # engines share already arrives once, unlabelled (`Row`).
            if t in seen_notes:
                continue
            seen_notes.add(t)
            notes.append(note_span(n))
    if caveat := caveat_span(wid, caveats_shown):
        notes.append(caveat)
    return f'<div class="notes">{" ".join(notes)}</div>' if notes else ""


def _workload_section(wid: str, rows: list, jr: compare_row.Row | None,
                      ctx: _SectionContext) -> tuple[str, tuple[str, str, str]]:
    """One workload's section, and its entry in the index."""
    verdict, index_entry = _section_verdict(wid, jr, ctx)
    # A row one engine declined is not a row it won. strawmANN answers
    # W12 with `n/a` — M7 is not built — and its "2.2 s" is the
    # time to refuse, not to ingest 200,000 points; the table printed that
    # as ingesting 6.93x faster. No status of `ok` on both sides, no ratios.
    comparable = ctx.two and all(r and r.get("status") == "ok" for r in rows)
    # The ratio column is always the first engine's advantage: qps over qps,
    # but time over time the other way up (`_compare`). A bare column read
    # 0.83x beside a wall clock the first engine won, so its header says so.
    head = ("<th>metric</th>" + "".join(f'<th class="num">{r.label}</th>' for r in ctx.runs)
            + (f'<th class="num">ratio<span class="sub">above 1: {ctx.runs[0].label} '
               f'better</span></th>' if ctx.two else ""))
    lead, lead_html, comparable = _lead_row(wid, rows, jr, ctx, comparable)
    body = [lead_html]
    if recall := _recall_row(jr, ctx, comparable):
        body.append(recall)
    body += _metric_rows(rows, lead, ctx, comparable)
    cfg = _row_config(rows)
    cfg_html = f'<div class="wl-cfg">{html.escape(cfg)}</div>' if cfg else ""
    return (
        f'<section class="wl" id="wl-{wid}">'
        f'<h3><span class="wl-id">{wid}</span> '
        f'<span class="wl-desc">{describe(wid)}</span> {verdict}</h3>'
        f'{cfg_html}'
        f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>{_section_notes(wid, jr, ctx.caveats_shown)}</section>'
    ), index_entry


def workload_sections(runs: list[Run], df: pd.DataFrame) -> str:
    """One section per workload, with the two engines side by side.

    The joined table above answers "which rows differ"; this answers "what
    happened on this row", which is the question a reader has once they have
    picked one. Rows a workload did not measure are dropped rather than shown
    as dashes, so a search row does not carry eleven empty ingest cells.
    """
    # One question asked once, not per row: did both engines serve from the
    # same residency? If not, the memory and disk rows are about the placement
    # rather than about the engine (§5.5).
    ps = placements_of(runs)
    ctx = _SectionContext(
        runs=runs, noise=load_noise(runs), reps=reps_of(runs),
        same_placement=len(runs) == 2 and len(set(ps)) == 1 and ps[0] is not None,
        caveats_shown={})
    joined: dict[str, compare_row.Row] = {r.id: r for r in pair_rows(runs)}
    by = [r.by_id() for r in runs]

    out: list[str] = []
    index: list[tuple[str, str, str]] = []
    for wid in list(dict.fromkeys(df["id"])):
        rows = [d.get(wid) for d in by]
        if not any(rows):
            continue
        section, entry = _workload_section(wid, rows, joined.get(wid), ctx)
        out.append(section)
        index.append(entry)
    if not out:
        return ""
    # Twenty-six sections is a scroll, not a document. The index carries each
    # row's headline verdict so it is also the summary: a reader who wants only
    # "which rows differ, and by how much" never has to enter the sections.
    links = "".join(
        f'<a href="#wl-{w}">{w}<span class="wl-ix-r {k}">{r}</span></a>'
        for w, r, k in index)
    return f'<nav class="wl-index">{links}</nav>' + "".join(out)


#: What a collection's config table shows, and the label a reader needs. The
#: requested column comes from the harness stamp; the rest is what the engine
#: said when asked, which is the whole point — §4 recorded the request and
#: nothing ever recorded the answer.
COLLECTION_FIELDS = [
    ("segments", "segments_count"),
    # Qdrant only, and only on runs captured since `fullrun.qdrant_segments`:
    # how many of those segments hold points, which is how many graphs a
    # search visits. An empty appendable is the usual difference.
    ("populated segments", "populated_segments_count"),
    ("requested segments", "default_segment_number"),
    ("points", "points_count"),
    ("indexed vectors", "indexed_vectors_count"),
    ("vector size", "vector_size"),
    ("hnsw m", "hnsw_m"),
    ("hnsw ef_construct", "hnsw_ef_construct"),
    ("quantization", "quantization"),
    ("shards", "shard_number"),
    ("vectors on disk", "vector_on_disk"),
    # Residency belongs here more than anywhere: it is the field the storage
    # and memory rows are refused over, and it earned a banner of its own,
    # while the table that lists what each engine says about its collections
    # did not mention it. A reader who went looking for the evidence behind
    # that banner could not find it.
    ("vector residency", "placement"),
]


def collection_table(runs: list[Run]) -> str:
    """What each engine says its collections *are*.

    §4's harness stamp records the settings the run sent and §8.9 pins the
    image; neither reads anything back, so `--segments 1` sat in the record as
    a request. For Qdrant it sets `default_segment_number`, a target the
    optimizer may miss, and the segment count is the largest confound in the
    `ef` comparison (`docs/comparison-sift1m.md` §2: a segment searched at the
    requested `ef` multiplies the traversal by the segment count). A run with no
    capture says so rather than showing the request as though it were checked.

    The survivors are read back twice: once before the mutating rows and once
    after. The table shows the first, which is the state every throughput,
    latency and recall row on the page was measured in; what W11's appends left
    behind is `after_mutating_rows` on the same record, and is W11's own subject
    rather than the search rows'. A run measured before the pre-mutation capture
    existed has only the late one, and `_capture_lag` says so.

    One table, a collection per row and a field per column. It was one table
    per collection, seven on sift1m, each eleven rows of mostly the same two
    numbers, so the one field that differs (Qdrant's segment count) had to be
    found seven times over. A cell holds one value where the engines agree and
    `a / b` where they do not, and a disagreement is marked (`differs`).
    """
    caps = [(r, (r.collections or {}).get("collections") or []) for r in runs]
    if not any(c for _, c in caps):
        return ""
    names = list(dict.fromkeys(c.get("collection") for _, cs in caps for c in cs))

    def fmt(v) -> str:
        return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)

    grid = {name: [next((x for x in cs if x.get("collection") == name), None) or {}
                   for _, cs in caps] for name in names}
    early = _read_before_drop(runs)
    fields = [(label, key) for label, key in COLLECTION_FIELDS
              if any(c.get(key) is not None for cs in grid.values() for c in cs)]
    if not fields:
        return ""
    body = []
    for name in names:
        cells = []
        for _, key in fields:
            vals = [c.get(key) for c in grid[name]]
            present = [v for v in vals if v is not None]
            if not present:
                cells.append('<td class="num muted">-</td>')
            elif len(vals) == len(present) and len(set(map(str, present))) == 1:
                cells.append(f'<td class="num">{fmt(present[0])}</td>')
            else:
                text = " / ".join("-" if v is None else fmt(v) for v in vals)
                differs = len(set(map(str, present))) > 1 and name not in early
                cells.append(f'<td class="num{" differs" if differs else ""}">{text}</td>')
        body.append(f'<tr><td class="wid">{html.escape(str(name))}</td>{"".join(cells)}</tr>')
    head = "<th>collection</th>" + "".join(f'<th class="num">{label}</th>'
                                            for label, _ in fields)
    key = ""
    if len(runs) > 1:
        key = (f'<p class="note">Where the engines disagree a cell reads '
               f'{" / ".join(html.escape(r.label) for r in runs)}, and is marked.</p>')
    notes = "".join(_capture_lag(runs, caps, name) + _after_mutation_note(caps, name)
                    for name in names)
    if seen := [n for n in names if n in early]:
        notes += (f'<p class="note"><b>{", ".join(html.escape(str(n)) for n in seen)}</b> '
                  f'was read back straight after its row and dropped, with no settle '
                  f'between, so an engine still building it reports a snapshot taken '
                  f'mid-ingest. Its cells are not marked as a disagreement.</p>')
    return (f'{key}<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{notes}')


def _read_before_drop(runs: list[Run]) -> set[str]:
    """Collections read back right after their row and then dropped unsettled.

    From each run's own stamp (`harness.engine_settle.dropped_not_settled`),
    not from today's table: a run measured before 9c7b68d settled on bench1
    and its read-back is an end state. 0925's Qdrant bench1 read 988,196
    points and 5 segments seconds before the drop reported 990,000.
    """
    by_id = workloads.by_id()
    out: set[str] = set()
    for r in runs:
        settle = ((r.meta or {}).get("harness") or {}).get("engine_settle") or {}
        for wid in settle.get("dropped_not_settled") or []:
            if wid in by_id and (c := workloads.collection_of(by_id[wid])):
                out.add(c)
    return out


def _after_mutation_note(caps: list, name: str) -> str:
    """What the mutating rows left this collection in, beside what it was.

    Not a banner: the table above it is now the state the search rows were
    measured in, so this is a second fact about the same collection rather than
    a warning about the first. It exists because the post-append state is W11's
    subject — findings 25, the rebuild still catching up — and dropping the late
    capture to fix the early one would have thrown it away.
    """
    cells = []
    for run, cs in caps:
        c = next((x for x in cs if x.get("collection") == name), None)
        after = (c or {}).get("after_mutating_rows") or {}
        pts, idx = after.get("points_count"), after.get("indexed_vectors_count")
        if not pts:
            continue
        was = (c or {}).get("points_count")
        grew = f" (+{pts - was:,})" if was and pts > was else ""
        tail = f", {idx:,} of them indexed" if idx is not None else ""
        cells.append(f"{run.label} {pts:,}{grew}{tail}")
    if not cells:
        return ""
    return (f'<p class="note"><b>After the mutating rows</b> {html.escape(str(name))} held '
            f'{"; ".join(cells)}. The table above is the state the throughput, '
            f'latency and recall rows searched; this is what W11 left, and is '
            f'that row\'s subject rather than theirs.</p>')


def _capture_lag(runs: list[Run], caps: list, name: str) -> str:
    """Whether this capture postdates the rows that searched the collection.

    Data-driven rather than keyed on W11 by name: the run stamp records how
    many points the uploads put in (`upload_n`), and a capture holding more
    than that was taken after something appended. `w11_n` names the culprit
    when the surplus matches it, and the sentence degrades to "more than the
    uploads placed" when it does not.
    """
    def stamped(run: Run, key: str):
        """`run.json` spreads some stamp fields at the top level and keeps the
        rest under `harness`. `upload_n` is in both; `w11_n` only in the
        second, so reading the top level alone found nothing and the sentence
        silently dropped the clause naming what appended."""
        meta = run.meta or {}
        if meta.get(key) is not None:
            return meta[key]
        return (meta.get("harness") or {}).get(key)

    over = []
    for run, cs in caps:
        c = next((x for x in cs if x.get("collection") == name), None)
        got = (c or {}).get("points_count")
        want = stamped(run, "upload_n")
        if got and want and got > want:
            over.append((run.label, got, want, got - want))
    if not over:
        return ""
    w11 = next((v for v in (stamped(r, "w11_n") for r in runs) if v), None)
    who = (f" (W11's {w11:,} appended points)"
           if w11 and all(d == w11 for _, _, _, d in over) else "")
    per = "; ".join(f"{lab} {got:,} against {want:,} uploaded" for lab, got, want, _ in over)
    return (f'<div class="banner soft"><b>Captured after the mutating rows.</b> '
            f'{html.escape(str(name))}: {per}{who}. The read-back happens at the end of the run, so this '
            f'describes a state no search row was measured in: the throughput, '
            f'latency and recall figures for this collection were taken at the '
            f'uploaded size.</div>')
