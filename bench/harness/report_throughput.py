#!/usr/bin/env python3
"""The throughput tables: what each engine served per second, whole and as the
summary's one row per question.
"""

from __future__ import annotations

import html
import re

import pandas as pd

import compare_markdown
import compare_row
from compare_notes import NoteKind, note
from compare_ratio import ComparisonStatus
from report_cells import RESCORE_FOOTNOTE, caveat_span, note_span, ratio_cell, short_notes
from report_data import Run, pair_rows, ratio_value
from report_noise import VerdictKind, load_noise, ratio_verdict, reps_of
from row_lookup import UPLOAD_ROWS, describe
from workloads import Status

#: Below this qps/rps ratio the two are the same number counted twice (bfb's
#: rps is its own clock, a few requests off); above it the row is batched and
#: the difference is the batch size, which is worth showing.
RPS_SHOWN_ABOVE = 1.5


def _num_cell(r: pd.Series | None) -> str:
    if r is None or r.empty:
        return '<td class="num muted">-</td>'
    if pd.isna(r["qps"]):
        # An upload row measured a duration and has no qps: `ok` is not a failure.
        klass = ("na" if r["status"] == Status.not_applicable
                 else "muted" if r["status"] == Status.ok else "bad")
        return f'<td class="num {klass}">{r["status"]}</td>'
    sub = ""
    # `4,562` above `4,542 rps` read as one broken number, `4,5624,542`, and
    # said nothing: the two differ only on a batched row.
    # A mixed row's qps is its write window and its rps the whole search, two
    # spans rather than a batch: dbpedia 0930's W11-steady read "580" over
    # "504,237 requests/s".
    if (pd.notna(r["rps"]) and r["rps"] > 0 and r["qps"] / r["rps"] >= RPS_SHOWN_ABOVE
            and r.get("qps_basis") != "write-window"):
        sub = f'<span class="sub">{r["rps"]:,.0f} requests/s</span>'
    return f'<td class="num">{r["qps"]:,.0f}{sub}</td>'


#: What "parity" in a ratio column means, for a table with no room for the
#: row's own note.
PARITY_FOOTNOTE = ("<b>parity</b>: the ratio is inside the row's noise band, so the "
                   "two engines measured no difference, which is not the same as a "
                   "small one.")

#: `W10-ef128` is one point of the W10 sweep; the family is what the summary
#: table shows as one row.
SWEEP_ID = re.compile(r"^(?P<fam>.+)-ef(?P<ef>\d+)$")

#: Rows the summary table leaves to the full one. W0 is a diagnostic floor
#: (`SUMMARY_EXCLUDES`), and the open-loop rows are latency measurements at an
#: offered rate: their throughput column is the offer.
COMPACT_SKIP = ("W0",)


def _is_open_loop_id(wid: str) -> bool:
    return wid.startswith(("W4-sat", "W4-rps"))


def _qps_range(rows: list) -> str:
    vals = [r["qps"] for r in rows if r is not None and pd.notna(r["qps"])]
    if not vals:
        return '<td class="num muted">-</td>'
    lo, hi = min(vals), max(vals)
    return f'<td class="num">{lo:,.0f} to {hi:,.0f}</td>'


def _sweep_band(got: list) -> str:
    """The widest band the sweep's ratios were judged against, printed as
    `ratio_cell` prints a row's: each point's own is only on hover."""
    if any(vd.kind == VerdictKind.no_floor for _, vd in got):
        return '<span class="band">no floor</span>'
    bands = [vd.band for _, vd in got if vd.band is not None]
    return f'<span class="band">up to ±{max(bands) * 100:.0f}%</span>' if bands else ""


def _sweep_row(fam: str, members: list[str], a: str, b: str | None, df: pd.DataFrame,
               joined_rows: dict, noise: dict, reps: int | None) -> tuple[str, bool]:
    """A whole `ef` sweep as one row: the qps range per engine and the range of
    the ratios that survived, with each point's ratio on hover."""
    efs = [int(SWEEP_ID.match(w)["ef"]) for w in members]
    desc = re.sub(r",? ef=\d+", "", describe(members[0]))

    def rows_of(label: str) -> list:
        return [next((r for _, r in df[(df["id"] == w) & (df["engine"] == label)].iterrows()),
                     None) for w in members]

    cells = [f'<td class="wid">{fam} <span class="muted">ef {min(efs)} to {max(efs)}</span></td>',
             f'<td class="desc">{desc}</td>', _qps_range(rows_of(a))]
    rescore, notes = False, []
    if b:
        cells.append(_qps_range(rows_of(b)))
        got, tips, refused, parity, reasons = [], [], 0, 0, []
        for w, ef in zip(members, efs, strict=True):
            jr = joined_rows.get(w)
            v = ratio_value(jr.ratio) if jr is not None else None
            # Parity is a verdict (measured, and inside the noise band), not a
            # refusal: laion 0927 read "2 of 5 points not compared" beside two
            # sweep rows the full table printed as parity.
            if v is None and jr is not None and jr.ratio == ComparisonStatus.parity:
                parity += 1
                tips.append(f"ef={ef} parity")
                continue
            if v is None:
                refused += 1
                tips.append(f"ef={ef} not compared")
                sn, rs_ = short_notes(jr)
                rescore |= rs_
                # One of each kind: three points refused for unequal recall
                # are one reason, and each point's figures are on hover.
                sn = [re.sub(r": [\d.]+ vs [\d.]+", "", x) for x in sn]
                reasons += [x for x in sn if x not in reasons]
                continue
            verdict = ratio_verdict(w, v, noise, reps)
            got.append((v, verdict))
            tips.append(f"ef={ef} {v:.2f}x" + (f" ({verdict})" if verdict else ""))
        if got:
            lo, hi = min(v for v, _ in got), max(v for v, _ in got)
            text = f"{lo:.2f}x" if lo == hi else f"{lo:.2f} to {hi:.2f}x"
            clear = all(vd.kind == VerdictKind.clears for _, vd in got)
            klass = ("up" if lo >= 1 else "down" if hi < 1 else "muted") if clear else "muted"
            cells.append(f'<td class="num {klass}" title="{html.escape("; ".join(tips))}">'
                         f'{text}{_sweep_band(got)}</td>')
        elif parity:
            cells.append(f'<td class="num muted" title="{html.escape("; ".join(tips))}">'
                         'parity</td>')
        else:
            cells.append('<td class="num muted">-</td>')
        if parity and got:
            notes.append(f'<span class="muted">{parity} of {len(members)} points at '
                         f'parity</span>')
        if refused:
            notes.append(f'<span class="caveat">{refused} of {len(members)} points not '
                         f'compared</span>')
            notes += reasons
    cells.append(f'<td class="notes">{" ".join(notes)}</td>')
    return "<tr>" + "".join(cells) + "</tr>", rescore


def _pair_rows(runs: list[Run]) -> tuple[str, str | None, dict[str, compare_row.Row]]:
    """The two labels the throughput tables compare, and `compare.joined`'s
    rows by id: `b` is None, and the rows empty, for a one-run report."""
    a = runs[0].label
    b = runs[1].label if len(runs) > 1 else None
    joined_rows = {r.id: r for r in pair_rows(runs)}
    return a, b, joined_rows


def _pair_xy(df: pd.DataFrame, wid: str, a: str, b: str | None):
    """Each engine's dataframe row for `wid`, or None where it has none."""
    sub = df[df["id"] == wid]
    ra = sub[sub["engine"] == a]
    rb = sub[sub["engine"] == b] if b else pd.DataFrame()
    return (ra.iloc[0] if len(ra) else None), (rb.iloc[0] if len(rb) else None)


def _pair_lead(wid: str, x) -> list[str]:
    """A throughput row's first three cells: id, description, `a`'s rate."""
    return [f'<td class="wid">{wid}</td>', f'<td class="desc">{describe(wid)}</td>',
            _num_cell(x)]


def _pair_head(a: str, b: str | None) -> str:
    """The throughput tables' header, its figures aligned as their cells are."""
    head = f'<th>workload</th><th>description</th><th class="num">{a}</th>'
    if b:
        head += (f'<th class="num">{b}</th><th class="num" '
                 f'title="{a} throughput divided by {b} throughput">ratio</th>')
    return head + "<th>notes</th>"


def _pair_banners(a: str, b: str | None) -> str:
    """`compare.banners` above a throughput table, as the page draws them."""
    banners = compare_markdown.banners(a, b) if b else []
    return "".join(f'<div class="banner"><b>{html.escape(bnr)}</b></div>' for bnr in banners)


def summary_row_ids(df: pd.DataFrame) -> list[str]:
    """The rows the summary table shows, in table order: no ingest rows, no
    W0 floor, no open-loop rows (their throughput is the offer)."""
    return [w for w in dict.fromkeys(df["id"])
            if w not in UPLOAD_ROWS and w not in COMPACT_SKIP and not _is_open_loop_id(w)]


def chart_row_ids(df: pd.DataFrame) -> list[str]:
    """The throughput chart's bars: the summary table's rows, a sweep drawn
    once. A sweep with a base row (`W6`, `W12-sel1`) is that row; one without
    (`W10`, `W16`) is its point at ef=128, the table's search `ef`, or its
    middle point. A fixed list drew W0, which is not a search, and left out
    W12, W14 and W16, h-and-m's largest loss among them."""
    order = summary_row_ids(df)
    families: dict[str, list[str]] = {}
    for w in order:
        if m := SWEEP_ID.match(w):
            families.setdefault(m["fam"], []).append(w)
    out = []
    for w in order:
        m = SWEEP_ID.match(w)
        if not m or len(families[m["fam"]]) == 1:
            out.append(w)
            continue
        pts = families[m["fam"]]
        if m["fam"] not in order and w == next(
                (p for p in pts if p.endswith("-ef128")), pts[len(pts) // 2]):
            out.append(w)
    return out


def compact_throughput_table(runs: list[Run], df: pd.DataFrame) -> str:
    """The throughput table a reader needs: one row per question.

    The full table (`throughput_table`) has a row per measurement, 36 of them,
    of which 20 are points of four `ef` sweeps and three are open-loop latency
    rows whose throughput is the rate they were offered. Here a sweep is one
    row carrying its range, the open-loop rows and the W0 floor are left to the
    full table, and the notes column keeps only what explains a missing ratio.
    Same `compare.Row` behind every cell, so it cannot state a ratio the full
    table refuses.
    """
    noise = load_noise(runs)
    reps = reps_of(runs)
    a, b, joined_rows = _pair_rows(runs)
    order = summary_row_ids(df)
    families: dict[str, list[str]] = {}
    for w in order:
        if m := SWEEP_ID.match(w):
            families.setdefault(m["fam"], []).append(w)
    body, any_rescore, done = [], False, set()
    for wid in order:
        m = SWEEP_ID.match(wid)
        if m and len(families[m["fam"]]) > 1:
            fam = m["fam"]
            if fam in done:
                continue
            done.add(fam)
            row, rs_ = _sweep_row(fam, families[fam], a, b, df, joined_rows, noise, reps)
            body.append(row)
            any_rescore |= rs_
            continue
        x, y = _pair_xy(df, wid, a, b)
        if x is None and y is None:
            continue
        cells = _pair_lead(wid, x)
        jr = joined_rows.get(wid)
        notes, rs_ = short_notes(jr)
        any_rescore |= rs_
        if b:
            cells.append(_num_cell(y))
            cells.append(ratio_cell(wid, jr.ratio if jr is not None else "-", noise, reps))
        cells.append(f'<td class="notes">{" ".join(notes)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    if not body:
        return ""
    head = _pair_head(a, b)
    top = _pair_banners(a, b)
    foot = (f'<p class="note">{RESCORE_FOOTNOTE}</p>' if any_rescore else "")
    # The word alone, with no note in this table to say what it means.
    if any(jr.ratio == ComparisonStatus.parity for w, jr in joined_rows.items() if w in order):
        foot += f'<p class="note">{PARITY_FOOTNOTE}</p>'
    return (f'{top}<div class="tablewrap"><table class="throughput stack"><thead><tr>{head}</tr>'
            f'</thead><tbody>{"".join(body)}</tbody></table></div>{foot}')


def throughput_table(runs: list[Run], df: pd.DataFrame) -> str:
    """The joined table, with `compare.py`'s arithmetic and refusals.

    The ratio, and whether one is printed at all, come from `compare.Row`:
    this table used to divide the two qps columns itself and so printed
    ratios `compare.py` refused (STALE labels, unequal or missing recall,
    unstamped rows), and the HTML and the README disagreed about the same
    run. The banners `compare.banners` puts above every rendering go above
    this one too.
    """
    noise = load_noise(runs)
    a, b, joined_rows = _pair_rows(runs)
    order = list(dict.fromkeys(df["id"]))
    head = _pair_head(a, b)
    top = _pair_banners(a, b)

    body = []
    caveats_shown: dict[str, str] = {}
    for wid in order:
        if wid in UPLOAD_ROWS:
            continue
        x, y = _pair_xy(df, wid, a, b)
        if x is None and y is None:
            continue

        cells = _pair_lead(wid, x)

        notes = []
        jr = joined_rows.get(wid)
        if jr is not None:
            notes += [note_span(n) for n in jr.notes]
        else:
            for lab, r in ((a, x), (b, y)):
                if r is None:
                    continue
                if r["foreign"]:
                    notes.append(note_span(note(NoteKind.contaminated, lab, foreign=r["foreign"])))
                if r["status"] == Status.not_applicable:
                    notes.append(note_span(note(NoteKind.declined, lab,
                                                detail=r.get("detail") or "")))
                elif r["status"] == Status.failed:
                    notes.append(note_span(note(NoteKind.failed, lab)))
        if caveat := caveat_span(wid, caveats_shown):
            notes.append(caveat)

        if b:
            cells.append(_num_cell(y))
            # `compare.Row.ratio` is "N.NNx", or a word saying why not.
            # A ratio inside the measured floor is not a small win, it is no
            # measured difference, and the cell says which (`ratio_cell`).
            cells.append(ratio_cell(wid, jr.ratio if jr is not None else "-",
                                    noise, reps_of(runs)))
        cells.append(f'<td class="notes">{" ".join(notes)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")

    return (f'{top}<div class="tablewrap"><table class="throughput stack"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')
