#!/usr/bin/env python3
"""Where each engine kept its data and what that cost: placement, the storage
table, and the writer rows that decide which disk figures can be compared.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import procstat
from report_data import Run
from workloads import Direction

#: What a run shows when the engine served from a residency it does not name.
#: Qdrant at its dense default reports no `memory` field; saying so is the
#: honest rendering, and is not the same as having captured nothing.
UNREPORTED_PLACEMENT = "unreported (its default)"


def placements_of(runs: list[Run]) -> list[str | None]:
    """The residency each engine actually served from, per run.

    §5.5's placement decides whether vectors live in anonymous memory or a file
    mapping, and therefore whether an I/O or RSS figure is about the engine at all.
    strawmANN defaults to `pinned`; Qdrant reports no placement unless asked and
    cannot serve `pinned` at all ("not supported for dense vector storage").
    So an unconfigured run compares heap against an unnamed
    default, and the disk column mostly reports which engine was asked to use a
    disk.

    The harness used to ask Qdrant for `cached` so it would say *something*, on the
    belief that this was its default. It is not (a collection created without the
    field reads back without it), so that was moving Qdrant off its default to fill
    in a sentence, and it no longer happens.

    `None` where the run has no capture. Unknown and equal are different answers.
    """
    out = []
    for r in runs:
        cs = (r.collections or {}).get("collections") or []
        ps = {c.get("placement") for c in cs if c.get("placement")}
        if len(ps) == 1:
            out.append(ps.pop())
        elif ps:
            out.append(Direction.mixed)
        else:
            # Captured, and the engine named no placement: that is a real
            # answer about an engine at its default, and distinct from having
            # no capture at all. Dropping it left the banner naming one engine
            # and silently omitting the other.
            out.append(UNREPORTED_PLACEMENT if cs else None)
    return out


def placement_refusal(runs: list[Run]) -> str:
    """Why the storage and memory rows may not be compared, when they may not."""
    ps = placements_of(runs)
    if len(runs) < 2:
        return ""
    if any(p is None for p in ps):
        return ("Placement was not captured for {}, so the storage and memory rows "
                "below are shown per engine and not compared: §5.5's residency decides "
                "whether vectors sit in anonymous memory or in a file mapping, and an "
                "engine asked to map a file writes bytes for that reason alone."
                ).format(" and ".join(r.label for r, p in zip(runs, ps, strict=True) if p is None))
    if len(set(ps)) > 1:
        pairs = ", ".join(f"{r.label} {p}" for r, p in zip(runs, ps, strict=True))
        return (f"These engines ran in different placements ({pairs}), so the storage "
                f"and memory rows are not comparable: the disk figures largely report "
                f"which engine was asked to use a disk. <code>cached</code> is the only "
                f"placement both can serve (Qdrant does not implement "
                f"<code>pinned</code> for dense vectors), and equalising there is a "
                f"different experiment rather than a flag: strawmANN refuses "
                f"<code>cached</code> without a file to map, so it would have to run "
                f"with <code>--data-dir</code> and would then be measured mapping a "
                f"file instead of holding anonymous RAM, which is not its default. "
                f"<b>This is not confined to the rows below.</b> Residency decides "
                f"whether a search reads resident memory or faults against the page "
                f"cache, so it can move throughput and latency too: the throughput "
                f"comparison on this page is between two engines at their own "
                f"defaults, which is the honest <code>as-deployed</code> question, and "
                f"not a controlled comparison at one residency. No such comparison is "
                f"available: there is no residency that is both engines' default, and "
                f"Qdrant cannot serve the one strawmANN defaults to.")
    return ""


def has_writers(runs: list[Run]) -> bool:
    """Whether any run has a concurrent-write row, so a tile may name W11:
    the 1109 BM25 pages said "before the concurrent-write rows (W11)" on a
    pair with none."""
    return any(len(procstat.settled_rows(r.rows)) < len(r.rows) for r in runs)


def written_before_writers(run: Run) -> tuple[int | None, int]:
    """Bytes written by the rows before the concurrent writers, and by them.

    The writers' bytes are real, unlike a double-counted peak, but their size
    is the harness's write rate rather than the engine's ingest: Qdrant's
    W11-steady wrote 24.4 GiB at 2,000 points/s on 0924 and 88.8 GiB at 200 on
    0925, rewriting its segment each time the optimizer caught up.

    None when some of the rows lack the count (`procstat.io_total`): a part
    of the run read as an engine that wrote less.
    """
    pre = procstat.settled_rows(run.rows)
    ids = {id(r) for r in pre}
    rest = sum(r.get("disk_write_bytes") or 0 for r in run.rows if id(r) not in ids)
    return procstat.io_total(pre, "disk_write_bytes"), rest


class StorageKind(StrEnum):
    """How a storage row's figure is read off a run's rows."""
    #: The end state: the last row before the writers.
    level = "level"
    #: Resident memory: the largest over the rows, like the peak it sits under.
    resident = "resident"
    #: Summed over the rows.
    total = "total"
    #: A total too, kept visibly apart from the block layer's: it counts every
    #: descriptor, so on a search row it is the network.
    syscall = "syscall"


@dataclass(frozen=True)
class StorageRow:
    label: str
    key: str
    kind: StorageKind
    show: Callable[[int], str] = procstat.human_bytes
    #: What the summary's memory-and-disk card calls it, or "" when only the
    #: full table has it: the anonymous/file split and the counts.
    compact: str = ""


#: The storage and I/O rows, in the order they are shown.
#: Comparable rows first. `procstat`'s docstring: block-layer *bytes* are the
#: only fields both interfaces supply, so they are what a comparison reads
#: before anything that exists on one side only.
STORAGE_ROWS = (
    StorageRow("storage on disk", "storage_bytes", StorageKind.level, compact="storage on disk"),
    StorageRow("peak RSS", "rss_peak_bytes", StorageKind.resident, compact="peak memory (RSS)"),
    # The split under it, because two engines holding the same total are not
    # holding the same thing: anonymous is memory the engine allocated, file is
    # page cache it mapped and the kernel may reclaim. For a RAM-resident
    # engine against a disk-backed one that distinction is the section's whole
    # subject, and peak RSS alone hides it.
    StorageRow("  of which anonymous", "rss_anon_bytes", StorageKind.resident),
    StorageRow("  of which file-backed", "rss_file_bytes", StorageKind.resident),
    StorageRow("disk read bytes", "disk_read_bytes", StorageKind.total, compact="read from disk"),
    StorageRow("disk write bytes", "disk_write_bytes", StorageKind.total, compact="written to disk"),
    StorageRow("disk read ops", "disk_read_ops", StorageKind.total, procstat.human_count),
    StorageRow("disk write ops", "disk_write_ops", StorageKind.total, procstat.human_count),
    StorageRow("syscall reads (all fds)", "syscall_reads", StorageKind.syscall, procstat.human_count),
    StorageRow("syscall writes (all fds)", "syscall_writes", StorageKind.syscall,
               procstat.human_count),
)

#: Which fields an interface simply does not carry. A cell missing for this
#: reason is not a failed measurement, and printing both as "unknown" made the
#: section read as though the two engines shared no numbers at all.
NOT_IN_SOURCE = {
    "proc": ("disk_read_ops", "disk_write_ops"),
    "cgroup": ("syscall_reads", "syscall_writes"),
}


def _measured(rows: list[dict], key: str) -> list[int]:
    return [r[key] for r in rows if r.get(key) is not None]


def _storage_num(shown: str, sub: str = "") -> str:
    return f'<td class="num">{shown}{sub}</td>'


def _unmeasured_cell(run: Run, key: str) -> str:
    # Runs measured before `procstat.store_bytes_for` recorded this can
    # still be answered from provenance they did keep: an engine whose
    # recorded command line has no `--data-dir` had nowhere to write, so
    # its store is 0 rather than unmeasured. Derived, and only from what
    # the run wrote down.
    if key == "storage_bytes":
        argv = (run.meta or {}).get("engine_cmdline") or ""
        if argv and "--data-dir" not in argv and "qdrant" not in argv:
            return _storage_num("0", '<span class="sub">no --data-dir</span>')
    source = next((r["io_source"] for r in run.rows if r.get("io_source")), "")
    for name, missing in NOT_IN_SOURCE.items():
        if name in source and key in missing:
            return f'<td class="num muted">n/a via {name}</td>'
    return '<td class="num muted">unknown</td>'


def _level_cell(run: Run, row: StorageRow, compact: bool) -> str:
    # From the settled rows only: the run's last row is W11, and an end state
    # sampled while Qdrant's optimiser rewrites segments is that rewrite rather
    # than the corpus (findings 53, `procstat.settled_rows`).
    settled = procstat.settled_rows(run.rows)
    vals = _measured(settled, row.key)
    if not vals:
        return _unmeasured_cell(run, row.key)
    # Named rather than silently dropped: the reader is owed the row the
    # level came from when it is not the run's last one. The compact card's
    # note says it once.
    sub = ""
    if len(settled) != len(run.rows) and not compact:
        skipped = ", ".join(str(r.get("id")) for r in run.rows if procstat.is_mutating(r))
        sub = f'<span class="sub">before {skipped}</span>'
    # strawmANN sizes every arena at `--capacity` when it is created, so its
    # figure is what it allocated, not what it holds: a 200,000-point W12
    # upload moved dbpedia 0930's from 28.4 to 35.5 GiB (findings 65).
    if "strawmann" in (run.meta or {}):
        sub += '<span class="sub">allocated at --capacity</span>'
    return _storage_num(row.show(vals[-1]), sub)


def _resident_cell(run: Run, row: StorageRow, compact: bool) -> str:
    # The full table's peak keeps every row and names the one before the
    # writers; the compact card's is the summary tile's, before them, because
    # `VmHWM` counts a mapped page once per mapping and Qdrant's rewrite
    # read 68.1 GiB on a 54.6 GiB host (`memory_kpi`).
    before = _measured(procstat.settled_rows(run.rows), row.key)
    vals = before if compact else _measured(run.rows, row.key)
    if not vals:
        return _unmeasured_cell(run, row.key)
    sub = ""
    if not compact and before and max(before) != max(vals):
        sub = f'<span class="sub">{row.show(max(before))} before the writers</span>'
    return _storage_num(row.show(max(vals)), sub)


def _total_cell(run: Run, row: StorageRow, compact: bool) -> str:
    # The summary tile's figure: the writers' bytes are the harness's write
    # rate, not the engine's ingest.
    before = (written_before_writers(run)[0] if row.key == "disk_write_bytes" else None)
    if compact and before is not None:
        return _storage_num(row.show(before))
    total = procstat.io_total(run.rows, row.key)
    if total is None and before is not None:
        return _storage_num(row.show(before), '<span class="sub">before the writers, '
                                              'whose own count is missing</span>')
    if total is None:
        return _unmeasured_cell(run, row.key)
    return _storage_num(row.show(total))


_STORAGE_CELL = {StorageKind.level: _level_cell, StorageKind.resident: _resident_cell,
                 StorageKind.total: _total_cell, StorageKind.syscall: _total_cell}


def storage_table(runs: list[Run], compact: bool = False) -> str:
    """What each engine stored, and what it did to the disk to serve the run.

    `compact` is the four rows a reader compares, with one sentence under
    them; the full table and its method note are the appendix's.

    Empty, and therefore absent from the report, for runs measured before these
    fields existed. An absent section reads as "not measured"; a section full
    of zeros would read as "measured, and nothing happened", which is a
    different and much stronger claim.
    """
    body = []
    for row in STORAGE_ROWS:
        if compact and not row.compact:
            continue
        cells = "".join(_STORAGE_CELL[row.kind](run, row, compact) for run in runs)
        if 'class="num"' not in cells:
            continue  # nothing measured this row on any engine
        klass = ' class="syscall"' if row.kind is StorageKind.syscall else ""
        label = row.compact if compact else row.label
        body.append(f'<tr{klass}><td class="desc">{label}</td>{cells}</tr>')
    if not body:
        return ('<p class="note">Not measured for these runs. The kernel\'s I/O '
                'counters live with the process and cannot be recovered '
                'afterwards, so this is blank rather than zero: a run taken '
                'before the harness read them has no storage figures, which is '
                'not the same as an engine that did no I/O.</p>')

    refusal = placement_refusal(runs)
    warn = (f'<div class="banner soft"><b>Not compared.</b> {refusal}</div>'
            if refusal else "")
    sources = " / ".join(
        f"{run.label}: " + (next((r.get("io_source") for r in run.rows if r.get("io_source")),
                                 "unmeasured"))
        for run in runs)
    head = "<th>measure</th>" + "".join(f'<th class="num">{r.label}</th>' for r in runs)
    table = (f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
             f'<tbody>{"".join(body)}</tbody></table></div>')
    if compact and not has_writers(runs):
        return warn + table
    if compact:
        return (warn + table + '<p class="note">Peak memory and storage on disk are '
                'read before the concurrent-write rows (W11): an engine rewriting '
                'segments maps old and new files at once, and RSS counts each '
                'mapping. Bytes written are summed over the same rows, since '
                'W11\'s volume is set by the harness\'s write rate; the other '
                'disk figures are totals over every row.</p>')
    return (warn + table +
            f'<p class="note">measured via {sources}. <code>proc</code> supplies '
            f'syscall counts and block-layer bytes, <code>cgroup</code> supplies '
            f'block-layer operations and bytes, so a row one interface does not carry '
            f'reads <em>n/a via …</em>. <em>unknown</em> means it was not measured, '
            f'and <b>0</b> means it was: an engine started with no <code>--data-dir</code> '
            f'has no store, which is the row this section exists for. '
            f'<b>storage on disk</b> is the level before the rows with a concurrent '
            f'writer: during those an engine that rewrites segments is caught '
            f'mid-rewrite, and the same row has read 3.47 and 10.11 GiB on two runs '
            f'of one binary. <b>peak RSS</b> does include them, being a peak.</p>')
