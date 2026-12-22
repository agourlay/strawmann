#!/usr/bin/env python3
"""The throughput, ingest, recall and relevance tables: what each engine
served per second, how fast it loaded, and how good the answers were.
"""

from __future__ import annotations

import html
import re

import pandas as pd

import compare_markdown
import compare_ratio
import compare_row
from compare_notes import RESCORE_DIFFER, Note, NoteKind, note
from report_counters import _engine_grouped
from report_data import Run, pair_rows, ratio_value
from report_noise import VerdictKind, load_noise, ratio_verdict, reps_of
from row_lookup import UPLOAD_ROWS, describe
from workloads import Status

#: W16's caveat: its filters are not ours, and its recall is not bfb's.
W16_CAVEAT = ("filtered search under the dataset's own conditions: each query of "
              "tests.jsonl is sent with the condition it ships (laion: a similarity "
              "range on about half of them; h-and-m: a keyword match on one of ten "
              "fields, sent as a keyword since qdrant/bfb#193). Recall "
              "is scored against the neighbours the dataset ships under each "
              "condition; bfb's own precision is on the row as a check only")

#: W5's units, said once for the caveat and the method note.
W5_CAVEAT = ("batched 16: a request carries 16 queries, so qps is about 16 times "
             "rps (not exactly: qps is the wall rate, rps bfb's median over a "
             "moving window); the ratio uses qps")

#: Rows that produce a number which should not be read as a like-for-like
#: comparison, and why. Printing the ratio without this reads as a result.
CAVEATS = {
    "W0": "d=4 floor: this measures graph traversal and heaps with the distance taken out, "
          "not request plumbing (findings 28: 76% of the server's CPU was HNSW search, "
          "24% kernel; the RPC path is a small remainder)",
    # Not "differ by 16x": qps is the wall rate (queries over duration) and
    # rps bfb's median of a moving window, so their quotient read 14.1x and
    # 15.5x beside a sentence that said 16x.
    "W5": W5_CAVEAT,
    "W9": "brute force over the whole collection, no index involved",
    # "stopped, not measured" described one run and was printed on every one.
    # Qdrant's W12 ran 44 minutes without finishing and was
    # stopped; it completed in 288 s at 17 qps, and the sentence
    # then contradicted the number beside it. What is true of every run is the
    # cause and what the figure therefore means, so that is what it says; the
    # row reports its own outcome.
    # One note for both grades: what differs between them is the selectivity,
    # which each row's own purpose states. The clause about recall going
    # unmeasured is gone as of 2026-09-08 — it is measured per condition, over
    # a ground truth restricted to the points the filter keeps, and scored
    # against `min(k, |matching set|)`.
    "W12-sel1": "filtered search over a keyword payload index both engines were "
                "asked to build; whether each did is read back from the engine "
                "and refused beside the row when it did not. Recall is measured "
                "under the filter, against ground truth restricted to the "
                "matching set",
    "W12-sel10": "filtered search over a keyword payload index both engines were "
                 "asked to build; whether each did is read back from the engine "
                 "and refused beside the row when it did not. Recall is measured "
                 "under the filter, against ground truth restricted to the "
                 "matching set",
    # W16 at every rung: what makes it W16 is the same at each `ef`.
    **{f"W16-ef{ef}": W16_CAVEAT for ef in (32, 64, 128, 256, 512)},
}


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


def band_label(verdict) -> str:
    """The band a ratio was judged against, short enough to print under it:
    `±6%`, or `no floor`. Visible, because a tooltip is not there on a touch
    screen or to a keyboard."""
    if verdict.band is not None:
        return f"±{verdict.band * 100:.0f}%"
    return "no floor" if verdict.kind == VerdictKind.no_floor else ""


def ratio_cell(wid: str, rs: str, noise: dict[str, float], reps: int | None) -> str:
    """One ratio, coloured by its verdict, the band under it, the verdict on
    hover.

    The verdict ("clears the ±6% measured noise floor") was printed under every
    ratio, so the column said the same sentence thirty times and the number was
    the smaller text. A ratio the floor cannot tell from 1 is grey and marked
    `≈`; the band is printed small beneath it, the sentence in the tooltip.
    """
    v = ratio_value(rs)
    if v is None:
        return f'<td class="num muted">{html.escape(rs or "-")}</td>'
    klass, verdict = ratio_class(wid, v, noise, reps)
    tip = f' title="{html.escape(verdict)}"' if verdict else ""
    band = f'<span class="band">{b}</span>' if (b := band_label(verdict)) else ""
    if klass == "muted":
        return f'<td class="num muted"{tip}>≈{rs}{band}</td>'
    return f'<td class="num {klass}"{tip}>{rs}{band}</td>'


def caveat_span(wid: str, shown: dict[str, str]) -> str:
    """§4's caveat for a row, in full the first time a renderer prints it and
    as a reference after: W16's paragraph was printed on all five of its rows.
    `shown` maps a caveat's text to the row that printed it."""
    text = CAVEATS.get(wid)
    if not text:
        return ""
    if text in shown:
        return f'<span class="caveat">caveat as {shown[text]}</span>'
    shown[text] = wid
    return f'<span class="caveat">{text}</span>'


def ratio_class(wid: str, v: float, noise: dict[str, float],
                reps: int | None) -> tuple[str, str]:
    """A ratio's colour class and its verdict, decided once: grey where the
    noise floor cannot tell it from 1, else up or down. The section heading
    and the lead cell used their own rules and coloured a ratio green beside
    a grey "inconclusive"."""
    verdict = ratio_verdict(wid, v, noise, reps)
    if verdict.undecided:
        return "muted", verdict
    # No floor, no direction: an unjudged 1.00x drew a green up arrow. The
    # landing page already draws neither for a ratio that prints as 1.00x.
    if verdict.kind == VerdictKind.no_floor or round(v, 2) == 1:
        return "plain", verdict
    return ("up" if v > 1 else "down"), verdict


#: The class a note is drawn in, by kind: a contamination warns, a failure
#: or an unmeasured row is bad, a declined row is not applicable, and every
#: other kind is a caveat.
_NOTE_CLASS = {
    NoteKind.contaminated: "warn",
    NoteKind.failed: "bad",
    NoteKind.no_output: "bad",
    NoteKind.restamped: "bad",
    NoteKind.declined: "na",
}

#: The caveats a summary table keeps, condensed to `Note.short`. Everything
#: else a row carries (the work/occupancy decomposition, §4's caveats, the
#: W11 overlap arithmetic) is in the full table and the row's own section.
_SHORT_CAVEATS = frozenset({
    NoteKind.recall_unequal, NoteKind.recall_floor, NoteKind.recall_missing,
    NoteKind.saturated, NoteKind.offer_not_served, NoteKind.unaccounted,
    NoteKind.drifted, NoteKind.outlying, NoteKind.index_suppressed,
    NoteKind.index_unread, NoteKind.index_missing, NoteKind.unstamped,
    NoteKind.stamps_differ,
})


def note_class(n: Note) -> str:
    """The CSS class of a `compare.Row` note, decided in one place by its kind."""
    return _NOTE_CLASS.get(n.kind, "caveat")


def note_span(n: Note) -> str:
    """One note as escaped markup, classed by `note_class`."""
    return f'<span class="{note_class(n)}">{html.escape(n.text)}</span>'


def short_notes(jr: compare_row.Row | None) -> tuple[list[str], bool]:
    """The notes a summary row needs, as markup, and whether any row was
    refused for the rescore-pool reason (said once, under the table)."""
    if jr is None:
        return [], False
    out, rescore = [], False
    for n in jr.notes:
        if note_class(n) != "caveat":
            out.append(note_span(n))
        elif n.kind in _SHORT_CAVEATS:
            mark = ""
            if n.kind == NoteKind.recall_unequal and n["rescore"] == RESCORE_DIFFER:
                rescore, mark = True, "<sup>1</sup>"
            out.append(f'<span class="caveat">{html.escape(n.short)}{mark}</span>')
    if jr.refusal and not out:
        out.append(f'<span class="caveat">{html.escape(jr.refusal)}</span>')
    return out, rescore


#: One footnote for every rescoring row, in place of the sentence on each.
RESCORE_FOOTNOTE = (f"<sup>1</sup> Expected, not a defect: "
                    f"{compare_row.RESCORE_REASON}.")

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
            if v is None and jr is not None and jr.ratio == "parity":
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
    if any(jr.ratio == "parity" for w, jr in joined_rows.items() if w in order):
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


def relevance_table(runs: list[Run]) -> str:
    """W15's nDCG@10 and MRR@10 per variant and engine (`compare.relevance`),
    or "" where nothing has them."""
    a = runs[0].label
    b = runs[1].label if len(runs) > 1 else None
    rel = compare_markdown.relevance(a, b)
    if not rel:
        return ""
    labels = [r.label for r in runs]
    head = "".join(f'<th class="num">{html.escape(lbl)} nDCG@10</th>' for lbl in labels) + \
        "".join(f'<th class="num">{html.escape(lbl)} MRR@10</th>' for lbl in labels)
    sides = ["a", "b"][:len(runs)]
    def num(v, f):
        return format(v, f) if isinstance(v, (int, float)) else "-"
    body = []
    for g in rel:
        cells = "".join(f'<td class="num">{num(g[s].get("ndcg_at_10"), ".4f")}</td>' for s in sides) + \
            "".join(f'<td class="num">{num(g[s].get("mrr_at_10"), ".4f")}</td>' for s in sides)
        body.append(f'<tr><td class="wid">{html.escape(", ".join(g["rows"]))}</td>'
                    f'<td>{html.escape(compare_markdown.variant_text(g["variant"]))}</td>{cells}</tr>')
    return (f'<div class="tablewrap"><table><thead><tr><th>rows</th><th>variant</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def recall_table(runs: list[Run]) -> str:
    """The conformance side of W10: recall against the fp64 oracle, by `ef`.

    §7.4: "a single QPS number without its recall is meaningless and this
    project should never emit one." The throughput table above is that number;
    this is the rest of it. §4.1 keeps the two in separate tools on purpose,
    bfb measures load and the conformance binary measures relevance, and they
    meet here on `ef`.
    """
    have = [r for r in runs if r.recall.get("points")]
    if not have:
        return ""
    efs: list = []
    for r in have:
        for p in r.recall["points"]:
            key = "exact" if p.get("exact") else p.get("ef")
            if key not in efs:
                efs.append(key)
    body = []
    for ef in efs:
        cells = []
        for r in have:
            p = next((x for x in r.recall["points"]
                      if ("exact" if x.get("exact") else x.get("ef")) == ef), None)
            if p is None:
                cells.append('<td class="num muted">-</td>' * 4)
                continue
            # Every field with `.get`, and a dash where a sweep does not carry
            # one. These were subscripts: a point without the CI pair — an
            # older conformance binary, or a row whose recall was not
            # measurable, where the binary writes null — raised a KeyError
            # inside `build`, so one such point took down the whole report
            # rather than one cell of one table.
            lo, hi = p.get("recall_at_10_ci95_low"), p.get("recall_at_10_ci95_high")
            # On hover rather than as two more lines under every figure: the
            # table is read for the numbers, and the interval is the method.
            ci = (f"95% CI [{lo:.4f}, {hi:.4f}]"
                  if lo is not None and hi is not None else "")
            # The spread across the run's own repeated builds, where it has
            # them. On strawmANN it is the load-bearing number at the top of
            # this table: two builds of one collection, same parameters, same
            # host, differed by 0.0028 at ef=512 while the two *engines*
            # differed by 0.0001. Printing the folded recall alone would state
            # a draw as a property.
            spread = p.get("rep_spread")
            if isinstance(spread, (int, float)) and spread > 0:
                ci += (("; " if ci else "") + f"±{spread / 2:.4f} over "
                       f'{p.get("reps", 0)} builds')
            num = lambda v, f: format(v, f) if isinstance(v, (int, float)) else "-"
            # §8.9's recall@100, from the limit-100 sweep, matched on the same
            # `ef`. Absent below ef=100 by construction, not by omission: that
            # sweep drops the ef values under its own limit because the engines
            # would have searched at `max(ef, limit)` and recorded a width they
            # did not run.
            k = next((x for x in (r.recall_k100.get("points") or [])
                      if not x.get("exact") and x.get("ef") == ef), None)
            r100 = num((k or {}).get("recall_at_100"), ".4f")
            tip = f' title="{ci}"' if ci else ""
            cells.append(f'<td class="num grp">{num(p.get("recall_at_1"), ".4f")}</td>'
                         f'<td class="num"{tip}>'
                         f'{num(p.get("recall_at_10"), ".4f")}</td>'
                         f'<td class="num">{r100}</td>'
                         f'<td class="num">'
                         f'{num(p.get("mean_relative_distance_error"), ".2e")}</td>')
        body.append(f'<tr><td class="wid">{"exact" if ef == "exact" else f"ef={ef}"}</td>'
                    f'{"".join(cells)}</tr>')
    note = ""
    first = have[0].recall
    if first.get("queries"):
        note = (f'<p class="note">{first["queries"]:,} held-out queries, limit '
                f'{first.get("limit", 10)}, ε={first.get("epsilon")}, against the fp64 '
                f'oracle rather than against the other engine. Base checksum '
                f'<code>{first.get("base_checksum", "?")}</code>: the same corpus the '
                f'latency rows were measured on.'
                + _build_spread_note(have) + '</p>')
    # The CI and the build spread are two more lines under every recall@10,
    # and the sentence under the table is the method; both behind one
    # disclosure, so the table reads as five rows of numbers.
    more = (f'<details class="more"><summary>How recall was measured</summary>{note}'
            f'</details>' if note else "")
    return (_engine_grouped(have, ["recall@1", "recall@10", "recall@100", "MRDE"], body,
                            first="ef") + more)


def _build_spread_note(have: list[Run]) -> str:
    """What the repeated builds disagreed by, said once under the table.

    A folded run rebuilds the collection every pass, so `rep_spread` is the
    range of recall@10 across independent graphs of the same corpus at the same
    parameters. It belongs beside the interval because a reader comparing two
    engines at the top of this table is otherwise comparing two draws: the two
    were 0.0028 apart on one engine and 0.0001 on the other in the same run,
    and the engines themselves were 0.0001 apart.

    Silent on a single-pass run, which has nothing to say here.
    """
    # At one `ef`, not at each engine's own widest.
    #
    # Comparing maxima independently is meaningless when they peak in different
    # places. On the sift1m run that reported strawmANN 0.0031 at
    # ef=64 against Qdrant 0.0014 at ef=64 — a factor of two, and the wrong
    # story. Held at ef=512, where the matched-recall ratios are most leveraged,
    # the same builds spread 0.00288 and 0.00009: a factor of thirty-two. The
    # note under the matched-recall table is why the top of the sweep is the
    # place to look — 0.003 of recall spans a factor of 1.8 in throughput there.
    per_ef: dict[object, dict[str, float]] = {}
    reps = 0
    for r in have:
        for pt in r.recall.get("points") or []:
            sp = pt.get("rep_spread")
            if isinstance(sp, (int, float)):
                per_ef.setdefault(pt.get("ef"), {})[r.label] = sp
                reps = max(reps, pt.get("reps") or 0)
    shared = {ef: d for ef, d in per_ef.items()
              if len(d) == len(have) and isinstance(ef, int)}
    if not shared:
        return ""
    top = max(shared)
    at_top = shared[top]
    detail = "; ".join(f"{lab} {sp:.5f}" for lab, sp in at_top.items())
    tail = ""
    if len(at_top) == 2:
        (la, a), (lb, b) = at_top.items()
        (hl, hv), (ll, lv) = ((la, a), (lb, b)) if a > b else ((lb, b), (la, a))
        if lv > 0 and hv / lv >= 4:
            tail = (f" {hl}'s graphs disagree with each other {hv / lv:.0f}x as much "
                    f"as {ll}'s do, so a ratio read at the top of this table reports "
                    f"which graph the build produced as much as which engine built it.")
    return (f" Each pass rebuilds the collection. Across {reps} independent builds of "
            f"it, recall@10 at ef={top} spread by: {detail}.{tail}"
            + _graph_quality_note(have))


def _graph_quality_note(have: list[Run]) -> str:
    """What the engine said about the graphs it built, where it says anything.

    The recall spread above is the *effect*; this is the graph. §8.7 accepts
    that a parallel build depends on its thread interleaving, so the checksums
    differing is expected and not the point — the point is whether the orphan
    count moves with the recall, since a node nothing points at is invisible at
    any `ef`. Qdrant prints no such line, so this speaks for whichever engines
    do and says nothing for the rest.
    """
    out = []
    for r in have:
        builds = (r.meta or {}).get("graph_builds") or []
        # Per graph size. The count read "0 of 1,100,472" on sift1m, the W11
        # graph's size, as the denominator of builds of 1,000,000: each build
        # is counted against its own nodes, and the sizes are named apart.
        by_size: dict[int, list[dict]] = {}
        for b in builds:
            if isinstance(b.get("unreachable"), int) and isinstance(b.get("nodes"), int):
                by_size.setdefault(b["nodes"], []).append(b)
        if not by_size:
            continue
        parts = []
        for size, group in sorted(by_size.items()):
            vals = [b["unreachable"] for b in group]
            span = (f"{min(vals):,}" if min(vals) == max(vals)
                    else f"{min(vals):,} to {max(vals):,}")
            zero = [b["in_degree_zero"] for b in group
                    if isinstance(b.get("in_degree_zero"), int)]
            extra = (f", in-degree zero {max(zero):,}" if zero and max(zero) else "")
            parts.append(f"{span} of {size:,}{extra}")
        out.append(f"{r.label} " + " and ".join(parts))
    if not out:
        return ""
    return (f" Over the same builds the engine reported unreachable nodes: "
            f"{'; '.join(out)}. A node nothing points at is invisible at any "
            f"ef, so that is where a graph-quality difference shows rather than "
            f"being inferred from the recall beside it." + _seed_note(have))


def _seed_note(have: list[Run]) -> str:
    """Which level seed the graphs above were drawn at.

    Provenance, §8.7, and no more than that. The page used to add that four
    seeds span 0.00216 of recall@10 at `ef` 512, from a `decisions.md` table
    that did not reproduce: re-measured with `graph-diff --seeds`, six builds
    at four seeds sit within 0.00003 under the engine's own level draw. The
    0.0023 spread is real only under `assignLevelKey`, which nothing in the
    engine uses.

    Qdrant draws every point's level from a thread-local RNG seeded by the OS
    (`segment_builder.rs`, `rand::rng()`), so it has no seed to name and this
    says nothing for it.
    """
    out = []
    for r in have:
        seeds = sorted({b.get("seed") for b in ((r.meta or {}).get("graph_builds") or [])
                        if b.get("seed")})
        if len(seeds) == 1:
            out.append(f"{r.label} 0x{seeds[0]}")
        elif seeds:
            # Two collections at two seeds is not a thing any path does, and
            # their recall curves would not be comparable if it were.
            out.append(f"{r.label} {len(seeds)} DIFFERENT SEEDS: "
                       + ", ".join(f"0x{x}" for x in seeds))
    if not out:
        return ""
    return (f" Level seed: {'; '.join(out)}. Recorded as provenance: under this "
            f"engine's level draw, six builds at four seeds sit within 0.00003 of "
            f"recall@10 at ef 512, well inside the spread above.")


#: bfb's `wait_index` polling floor, restated here because the report is read
#: without the harness. See `workloads.WAIT_INDEX_FLOOR_S`.
WAIT_INDEX_FLOOR_S = 3.0


def _duration_cell(row) -> tuple[str, bool]:
    """The best duration a row can offer, and whether it sits on the floor.

    Three sources in descending order of what they actually measure: bfb's
    Time-to-Green, bfb's upload phase, and the harness's wall clock around the
    whole invocation. The last includes process startup and collection
    creation, so a row reported from it is labelled `wall` rather than passed
    off as a phase timing.
    """
    def num(k):
        v = row.get(k) if hasattr(row, "get") else None
        return float(v) if isinstance(v, (int, float)) and pd.notna(v) else None

    green, upload = num("index_wait_s"), num("upload_s")
    floored = bool(row.get("time_to_green_floored")) if hasattr(row, "get") else False
    if green is not None:
        return f"{green:,.2f} s{' †' if floored else ''}", floored
    if upload is not None:
        return f"{upload:,.2f} s", False
    wall = num("wall_s")
    if wall is not None:
        return f'{wall:,.1f} s <span class="muted">wall</span>', False
    secs = num("seconds")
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
        v = row.get(k) if hasattr(row, "get") else None
        if isinstance(v, (int, float)) and pd.notna(v):
            return float(v)
    return None


def _ingest_totals(runs: list[Run]) -> tuple[list[float | None], bool]:
    """Each run's `INGEST_SUM` total, and whether any part sits on bfb's
    polling floor (an upper bound, so no ratio or verdict survives it)."""
    totals, floored = [], False
    for run in runs:
        by = run.by_id()
        parts = [_seconds_of(by[w]) for w in INGEST_SUM if w in by]
        floored |= any(bool((by[w] or {}).get("time_to_green_floored"))
                       for w in INGEST_SUM if w in by)
        totals.append(sum(parts) if parts and all(p is not None for p in parts) else None)
    return totals, floored


def _ingest_total_row(runs: list[Run], df: pd.DataFrame) -> str:
    """W1 + W2, because the section tells the reader to compare the sum.

    "Compare the sum, not the upload line" was the lede's advice and the table
    printed neither the sum nor a ratio, so the one comparison the section
    exists to support was left as arithmetic for the reader — over two rows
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
            f'<td class="desc"><b>upload and index, together</b></td>{cells}{tail}</tr>')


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
