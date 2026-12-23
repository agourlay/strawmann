"""The ingest table: how fast each engine loaded, and what the durations
include."""

from __future__ import annotations

import html

import pandas as pd

import compare_ratio
from report_data import Run, measured_row
from row_lookup import UPLOAD_ROWS, describe
from row_schema import Status

#: bfb's `wait_index` polling floor, restated here because the report is read
#: without the harness. See `workloads.WAIT_INDEX_FLOOR_S`.
WAIT_INDEX_FLOOR_S = 3.0


def _seconds(row, key: str) -> float | None:
    v = row.get(key) if hasattr(row, "get") else None
    return float(v) if isinstance(v, (int, float)) and pd.notna(v) else None


def _floored(row) -> bool:
    """Whether the wait sits on bfb's polling floor. A row without the field
    beside one with it reads NaN from the frame, and `bool(nan)` is True."""
    v = row.get("time_to_green_floored") if hasattr(row, "get") else None
    return bool(pd.notna(v) and v)


def load_phases(row) -> tuple[float | None, float | None]:
    """A load's upload and its wait for Green, in seconds: the table's cell and
    the chart's bar read the same two fields through here."""
    return _seconds(row, "upload_s"), _seconds(row, "index_wait_s")


def _duration_cell(row) -> tuple[str, bool]:
    """The best duration a row can offer, and whether it sits on the floor.

    bfb's two phases and their sum where the row has both, else the one it
    has, else the harness's wall clock around the whole invocation. A BM25
    page printed the 3.01 s wait of a 6.55 s load as the load. The wall clock
    includes process startup and collection creation, so a row reported from it
    is labelled `wall` rather than passed off as a phase timing.

    A row that did not measure shows its status: W20's declined upload read
    "1.0 s wall" beside the 120 s the other engine took to do it.
    """
    status = row.get("status") if hasattr(row, "get") else None
    if status is not None and status != Status.ok:
        klass = "na" if status == Status.not_applicable else "bad"
        return f'<span class="{klass}">{status}</span>', False

    upload, green = load_phases(row)
    floored = _floored(row)
    mark = " †" if floored else ""
    if green is not None and upload is not None:
        parts = f'<span class="sub">{upload:,.2f} upload + {green:,.2f} wait</span>'
        return f"{upload + green:,.2f} s{mark}{parts}", floored
    if green is not None:
        return f"{green:,.2f} s{mark}", floored
    if upload is not None:
        return f"{upload:,.2f} s", False
    wall = _seconds(row, "wall_s")
    if wall is not None:
        return f'{wall:,.1f} s <span class="muted">wall</span>', False
    secs = _seconds(row, "seconds")
    if secs is None:
        return '<span class="muted">-</span>', False
    return f'{secs:,.0f} s <span class="muted">wall</span>', False


#: The pair the section's own advice is about: push the points, then wait for
#: the index. `W1` is the upload with no index wait and `W2` is the wait, and
#: they are the two rows a reader is told to add up.
INGEST_SUM = ("W1", "W2")


def _seconds_of(row) -> float | None:
    """The duration a row contributes to the ingest total, in seconds."""
    for k in ("index_wait_s", "upload_s", "wall_s", "seconds"):
        if (v := _seconds(row, k)) is not None:
            return v
    return None


def _ingest_totals(runs: list[Run]) -> tuple[list[float | None], bool]:
    """Each run's `INGEST_SUM` total, None unless every part of it measured
    (one engine's W1 is not the other's W1 + W2), and whether any part sits on bfb's
    polling floor (an upper bound, so no ratio or verdict survives it)."""
    totals, floored = [], False
    for run in runs:
        rows = [measured_row(run, w) for w in INGEST_SUM]
        parts = [_seconds_of(r) for r in rows]
        floored |= any(_floored(r) for r in rows)
        totals.append(sum(parts) if all(p is not None for p in parts) else None)
    return totals, floored


def _ingest_total_row(runs: list[Run], df: pd.DataFrame) -> str:
    """W1 + W2, because the section tells the reader to compare the sum.

    "Compare the sum, not the upload line" was the lede's advice and the table
    printed neither the sum nor a ratio, so the one comparison the section
    exists to support was left as arithmetic for the reader, over two rows
    that mean different things on the two engines, which is exactly why the
    advice is there.

    No verdict beside it, deliberately: the noise floor is built from search
    passes over an already-built graph and has no spread for any ingest row, so
    there is nothing to judge this difference against. The note says that
    rather than letting a bare ratio imply it was checked.
    """
    totals, floored = _ingest_totals(runs)
    if len(totals) < 2 or any(t is None for t in totals):
        return ""
    cells = "".join(f'<td class="num"><b>{t:,.1f} s</b></td>' for t in totals)
    # A floored Time-to-Green is an upper bound, and the footnote says the
    # ratio does not survive it: so no ratio here either.
    ratio = totals[1] / totals[0] if totals[0] and not floored else None
    # No floor, so no arrow (`ratio_class`): the column header says so.
    tail = (f'<td class="num">{compare_ratio.fmt_ratio(ratio)}</td>'
            if ratio else "<td></td>")
    return (f'<tr><td class="wid">{" + ".join(INGEST_SUM)}</td>'
            f'<td class="desc"><b>upload of W1 and wait of W2, together</b></td>{cells}{tail}</tr>')


def ingest_table(runs: list[Run], df: pd.DataFrame) -> str:
    rows, any_floored = [], False
    for wid in UPLOAD_ROWS:
        sub = df[df["id"] == wid]
        if sub.empty:
            continue
        cells = [f'<td class="wid">{wid}</td>',
                 f'<td class="desc">{describe(wid)}</td>']
        for run in runs:
            r = sub[sub["engine"] == run.label]
            if len(r):
                text, floored = _duration_cell(r.iloc[0])
                any_floored |= floored
                cells.append(f'<td class="num">{text}</td>')
            else:
                cells.append('<td class="num muted">-</td>')
        if len(runs) > 1:
            cells.append("<td></td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    if not rows:
        return ""
    total = _ingest_total_row(runs, df) if len(runs) > 1 else ""
    if total:
        rows.append(total)
    # The ratio's column says which way it reads: a time, so the second
    # engine's over the first's, and above 1 the first finished sooner.
    ratio_head = (f'<th class="num" title="{html.escape(runs[1].label)}\'s time over '
                  f'{html.escape(runs[0].label)}\'s: above 1, {html.escape(runs[0].label)} '
                  f'finished sooner">{html.escape(runs[1].label)} / '
                  f'{html.escape(runs[0].label)} time</th>' if len(runs) > 1 else "")
    head = ("<th>workload</th><th>description</th>"
            + "".join(f'<th class="num">{r.label}</th>' for r in runs)
            + ratio_head)
    # Said under the table, not only in the header's tooltip: a touch screen
    # has no hover.
    note = (f'<p class="note">{html.escape(runs[1].label)} / {html.escape(runs[0].label)} '
            f'time: above 1, {html.escape(runs[0].label)} finished sooner. Build times '
            f'have no noise floor, so no ratio here carries a verdict.</p>'
            if len(runs) > 1 else "")
    if any_floored:
        note += (
            f'<p class="note">† at the load generator\'s polling floor. bfb decides a '
            f"collection is Green by polling once a second and requiring three "
            f"consecutive Green replies, having slept a second before the first poll, "
            f"so no Time-to-Green it can report is below {WAIT_INDEX_FLOOR_S:.0f} s "
            f"regardless of how fast the build was. A marked cell is an upper bound on "
            f"the build and a measurement of the polling loop. The bias is a constant "
            f"added to both engines, so the difference between them survives it and "
            f"the ratio does not, and it is the faster engine the ratio "
            f"understates.</p>")
    return (f'<div class="tablewrap"><table class="stack"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>{note}')
