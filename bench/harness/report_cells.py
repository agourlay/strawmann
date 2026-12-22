"""The cells every table draws the same way: a ratio with its verdict and
band, a row's notes, and §4's caveats."""

from __future__ import annotations

import html

import compare_row
from compare_notes import RESCORE_DIFFER, Note, NoteKind
from report_data import ratio_value
from report_noise import VerdictKind, ratio_verdict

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


def band_label(verdict) -> str:
    """The band a ratio was judged against, short enough to print under it:
    `±6%`, or `no floor`. Visible, because a tooltip is not there on a touch
    screen or to a keyboard."""
    if verdict.band is not None:
        return f"±{verdict.band * 100:.0f}%"
    return "no floor" if verdict.kind == VerdictKind.no_floor else ""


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
