#!/usr/bin/env python3
"""The notes a joined row carries: what kind each is, and its wording.

`compare_row.Row` used to append sentences, and every reader of them
(`report_throughput.short_notes`, the workload sections, the rescore lede)
parsed the sentences back by substring and regex to learn what they said. A
note is now a kind and the values it states; the sentence is rendered here
and nowhere else, and readers ask the kind.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum


class NoteKind(StrEnum):
    contaminated = "contaminated"
    declined = "declined"
    failed = "failed"
    no_output = "no_output"
    #: The harness row's own note, free text.
    row_note = "row_note"
    unaccounted = "unaccounted"
    drifted = "drifted"
    outlying = "outlying"
    offer_not_served = "offer_not_served"
    saturated = "saturated"
    qps_basis = "qps_basis"
    #: A `ratio_policy`, with W11's overlap note when there is one.
    policy = "policy"
    overlap = "overlap"
    recall_missing = "recall_missing"
    recall_floor = "recall_floor"
    recall_unequal = "recall_unequal"
    t3 = "t3"
    clears_either_way = "clears_either_way"
    decomposition = "decomposition"
    parity = "parity"
    index_suppressed = "index_suppressed"
    index_unread = "index_unread"
    index_missing = "index_missing"
    unstamped = "unstamped"
    restamped = "restamped"
    stamps_differ = "stamps_differ"


#: Why a rescoring row's recall differs, when it does (`Row._rescore_cause`).
RESCORE_DIFFER = "differ"
RESCORE_MATCH = "match"


@dataclass(frozen=True)
class Note:
    """One note: its kind, the arm it is about ("" for the row), and the
    values its sentence states."""

    kind: NoteKind
    label: str = ""
    params: dict = field(default_factory=dict, compare=False)

    def __getitem__(self, key: str):
        return self.params[key]

    @property
    def text(self) -> str:
        """The sentence, without the brackets the markdown wraps it in."""
        return _render(self)

    @property
    def short(self) -> str:
        """The sentence's first clause, for a summary row: what happened,
        without the reasoning after it."""
        return _short(self)

    def __str__(self) -> str:
        return f"[{self.text}]"


def note(kind: NoteKind, label: str = "", **params) -> Note:
    return Note(kind, label, params)


def _arms(n: Note) -> str:
    return ", ".join(n["arms"])


def _render(n: Note) -> str:
    k, lbl = n.kind, n.label
    match k:
        case NoteKind.contaminated:
            return f"{lbl} contaminated: {n['foreign']}"
        case NoteKind.declined:
            # "declined" rather than "non-goal": §1's exclusions are permanent
            # and W12's filtering is not one of them, so the word that covered
            # both said the stronger thing about both.
            # The detail names what was declined when the engine said: W20
            # is implemented, only its `cached` placement was refused, and
            # "not implemented" misstated it on 1214.
            why = n.params.get("detail") or ""
            if why and why != "documented non-goal":
                return f"{lbl}: declined ({why})"
            return f"{lbl}: declined, not implemented"
        case NoteKind.failed:
            return f"{lbl}: FAILED"
        case NoteKind.no_output:
            return f"{lbl}: bfb exited 0 with no output; not measured"
        case NoteKind.row_note:
            return f"{lbl}: {n['note']}" if lbl else n["note"]
        case NoteKind.unaccounted:
            c, srv = n["client_us"], n["server_us"]
            return (f"{lbl}: {(c - srv) / 1000:,.2f} ms of the client's "
                    f"{c / 1000:,.2f} ms p50 is not server time ({c / srv:,.0f}x), "
                    f"so {_unaccounted_pct(n)}% of this row is the load "
                    f"generator and the socket")
        case NoteKind.drifted:
            return (f"{_arms(n)} across its passes, "
                    f"monotonically: the spread on this row is drift rather than "
                    f"noise, so the median is a trend's midpoint and not a "
                    f"repeatable measurement")
        case NoteKind.outlying:
            return (f"{_arms(n)} against two passes that "
                    f"agree: one pass set the spread on this row, so a band built "
                    f"from it is not a noise band")
        case NoteKind.offer_not_served:
            return (f"{_short(n)}. The figure is "
                    f"what was delivered, not what was asked for")
        case NoteKind.saturated:
            return f"saturated: {_arms(n)} p50 > 1 s"
        case NoteKind.qps_basis:
            return n["why"]
        case NoteKind.policy:
            low = n["overlap"]
            return f"{n['policy']}{'; ' + low if low else ''}"
        case NoteKind.overlap:
            return n["note"]
        case NoteKind.recall_missing:
            return f"recall missing: {_arms(n)}"
        case NoteKind.recall_floor:
            return (f"recall below the usable floor: {n['a']:.4f} and "
                    f"{n['b']:.4f}, both under {n['floor']:.2f}: this row "
                    f"characterises the encoding, not the engines")
        case NoteKind.recall_unequal:
            cause = {RESCORE_DIFFER: "; rescore pools differ (decisions §5)",
                     RESCORE_MATCH: "; the rescore pools match, so the encoders differ",
                     }.get(n["rescore"], "")
            return (f"recall unequal: {n['a']:.4f} vs {n['b']:.4f}; "
                    f"§7.4 compares at equal recall{cause}")
        case NoteKind.t3:
            m = n["matched"]
            matched = (f"; equal recall is strawmann ef {m[0]} vs qdrant ef {m[1]}"
                       if m else "")
            return (f"T3: recall apart at ef {n['ef']}, {n['higher']} higher "
                    f"({n['strawmann']:.4f} vs {n['qdrant']:.4f}){matched}")
        case NoteKind.clears_either_way:
            return (f"one pass apart, but the ratio clears the ±{100 * n['band']:.1f}% "
                    f"band either way: {n['pair']:.2f}x on the agreeing passes, "
                    f"{n['with_odd']:.2f}x with the odd one")
        case NoteKind.decomposition:
            work, occ, clock, counted = n["work"], n["occupancy"], n["clock"], n["counted"]
            # Printed whenever it is not 1.00x: at two decimals a hidden term
            # would leave the product visibly unequal to the ratio.
            counted_txt = (f" x {counted:.2f}x counted on-CPU share"
                           if f"{counted:.2f}" != "1.00" else "")
            # "cores busy during the row", not "of its cpuset": on `-p 1` rows
            # the number is how many cores one query used, which is a real
            # result (at W3 Qdrant spends 1.05 cores on a query and strawmANN
            # 0.86) and not a statement about filling a cpuset the row never
            # tried to fill.
            # A factor below 1 is more work, not "0.84x less": the factor
            # stays as printed (the product must read straight) and the
            # direction is said in words.
            work_txt = (f"{work:.2f}x less work per query" if work >= 1 else
                        f"{work:.2f}x on work per query ({1 / work:.2f}x more work)")
            return (f"{work * occ * clock * counted:.2f}x is {work_txt}"
                    f" x {occ:.2f}x cores busy during the row "
                    f"({n['cores_a']:.2f} against {n['cores_b']:.2f}) x {clock:.2f}x "
                    f"clock{counted_txt}: the middle term is occupancy, not search speed")
        case NoteKind.parity:
            return (f"within the ±{100 * n['band']:.1f}% band this dataset's noise floor "
                    f"puts on {n['wid']}: no measured difference, not a small one")
        case NoteKind.index_suppressed:
            return (f"{_short(n)}, so every filtered query scanned {n['coll']} end "
                    f"to end; this row measures a full scan and must not be read as a "
                    f"filtered-search result")
        case NoteKind.index_unread:
            return (f"{_short(n)}, so this row cannot be shown to have searched an "
                    f"index rather than scanning {n['coll']} once per query")
        case NoteKind.index_missing:
            return (f"{_short(n)}, so every filtered query scanned "
                    f"the whole collection; this row measures a full scan and must not be "
                    f"read as a filtered-search result")
        case NoteKind.unstamped:
            return f"{lbl}: row has no harness stamp (measured before rows were stamped)"
        case NoteKind.restamped:
            return (f"{lbl}: re-run under a different harness: this row "
                    f"was not measured by the run its run.json describes")
        case NoteKind.stamps_differ:
            return "re-run under a different harness: harness stamps differ"
    raise ValueError(f"no wording for note kind {k!r}")


def _unaccounted_pct(n: Note) -> str:
    c, srv = n["client_us"], n["server_us"]
    return f"{100 * (c - srv) / c:.0f}"


def _short(n: Note) -> str:
    lbl = n.label
    match n.kind:
        case NoteKind.offer_not_served:
            return f"offered rate not served: {'; '.join(n['short'])}"
        case NoteKind.index_suppressed:
            return (f"{lbl}: the run denied this engine a payload index "
                    f"(--skip-field-indices)")
        case NoteKind.index_unread:
            return f"{lbl}: whether {n['coll']} carried a payload index was never read back"
        case NoteKind.index_missing:
            return f"{lbl}: no payload index on {n['coll']}"
        case NoteKind.unaccounted:
            return f"{lbl}: {_unaccounted_pct(n)}% is client and socket, not server"
        case NoteKind.drifted:
            return f"drifted: {_arms(n)} across passes"
        case NoteKind.outlying:
            return f"one pass apart: {_arms(n)}"
        case NoteKind.recall_unequal:
            return f"recall differs: {n['a']:.4f} vs {n['b']:.4f}"
    return _render(n)


#: Clauses a stored row note no longer needs to carry, because the row-level
#: policy note says each of them once for both engines. The note lives in
#: `rows.json`, so rows measured before `workloads.py` stopped writing them
#: still have them and the front page is generated from those rows.
_REDUNDANT_CLAUSES = (
    # The complement of `write overlap N%`, plus the rebuild explanation the
    # policy note now carries.
    re.compile(r";?\s*append finished [\d.]+ s before the search did"
               r"(\s*\([^)]*\))?"),
    # "no recall join" says this in the policy note.
    re.compile(r";?\s*recall not measured"),
    # The policy note names the workload; the per-engine bracket carries numbers.
    re.compile(r"concurrent append of synthetic vectors;?\s*"),
)

#: The one part of "search finished N s before the append did (P% of the
#: append was covered)" that nothing else says. It was stripped whole as the
#: complement of `write overlap`, which it is not: overlap is the share of the
#: *search* that ran under the writer, 100% on every W11 row, and this is the
#: share of the *write* the search was there for, 11% on strawmANN's
#: W11-steady. The front page read "mixed read/write: [append 2,000 points/s]"
#: with nothing saying most of the append landed after the search ended.
_COVERAGE = re.compile(r"(;?\s*)search finished [\d.]+ s before the append did"
                       r"\s*\((\d+)% of the append was covered\)")

_COVERAGE_ANY = re.compile(r";?\s*search finished [\d.]+ s before the append did"
                           r"(\s*\([^)]*\))?")


def with_folded_overlap(note: str, row: dict) -> str:
    """The note's W11 figures as the row's own folded numbers.

    A folded row keeps pass 1's note text and medians the numbers, so 0925's
    strawmANN W11 printed "write overlap 82%" (pass 1) beside "the last 19%"
    (100 minus the median, 81.0): 101% of one row. 0927's Qdrant W11 printed
    pass 1's "append 2,440 points/s" beside a folded `background_pps` of
    2,758, so the rate and the append's coverage are rewritten as well, and
    laion 1003's Qdrant W11-steady printed pass 1's "(7,523 over the whole
    search)" beside a folded 7,576, so that figure is too.
    """
    if (pct := row.get("write_overlap_pct")) is not None:
        note = re.sub(r"write overlap \d+(?:\.\d+)?%", f"write overlap {pct:.0f}%", note)
    if (pps := row.get("background_pps")) is not None:
        note = re.sub(r"append [\d,]+ points/s", f"append {pps:,.0f} points/s", note)
    if (whole := row.get("qps_search")) is not None:
        note = re.sub(r"\([\d,]+ over the whole search\)",
                      f"({whole:,.0f} over the whole search)", note)
    if (cov := row.get("append_covered_pct")) is not None:
        note = re.sub(r"\(\d+% of the append was covered\)",
                      f"({cov:.0f}% of the append was covered)", note)
    return note


def trim_row_note(note: str) -> str:
    """A stored row note with the clauses the policy note repeats removed."""
    note = _COVERAGE.sub(r"\1search covered \2% of the append", note)
    note = _COVERAGE_ANY.sub("", note)
    for pat in _REDUNDANT_CLAUSES:
        note = pat.sub("", note)
    return note.strip().strip(";").strip()
