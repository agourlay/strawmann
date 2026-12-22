#!/usr/bin/env python3
"""One joined row: the ratio between two engines' measurements of one workload,
and every reason it is refused.

`joined` pairs two result sets row by row; `Row` holds the arithmetic and the
refusals; the thresholds and the parity band are the rules it applies.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum

import recall as recall_mod
import regression
from compare_licence import (
    T3_COLLECTION,
    dataset_of,
    floor_refused,
    read_json,
    read_noise_meta,
    stale_reasons,
    t3_split,
)
from compare_notes import RESCORE_DIFFER, RESCORE_MATCH, Note, NoteKind, note
from workloads import W11_MIN_OVERLAP, Status, stamp_hash

#: Recall@10 within this of each other counts as equal (`results.py compare`
#: uses the same rule).
RECALL_TOL = 0.01

#: Said once per page instead of once per row. Every rescoring row (W6, W7, W8
#: and their `ef` sweeps) is refused for the same reason, and stamping the
#: sentence onto each of nine rows read as nine problems.
#: Why the rescore pools differ, said once: the page's note and the
#: summary table's footnote (`report_throughput.RESCORE_FOOTNOTE`) wrap it.
RESCORE_REASON = ("strawmANN rescores <code>max(asked, ef)</code> candidates and "
                  "Qdrant rescores <code>limit</code> of them, so at equal nominal "
                  "parameters they are not answering the same question (decisions §5)")
RESCORE_CAUSE = ("Rows marked <em>rescore pools differ</em> are refused for one "
                 f"shared reason: {RESCORE_REASON}. Expected, not a defect.")

#: Recall@10 below which a row is not answering the question well enough for its
#: speed to mean anything, whichever engine is better at it.
#:
#: `RECALL_TOL` alone cannot catch this: binary quantization at d=128 measured
#: 0.0273 against 0.0265, which is *equal* to well inside the tolerance, so the
#: rule licensed a ratio comparing how fast two engines return the wrong answer.
#: That was patched with a sentence hard-coded onto W7 saying binary
#: quantization is unusable "at d=128" — which the dbpedia run then printed
#: verbatim under a row whose own recall was 0.9076, and which suppressed a
#: ratio that qualified. A floor is that sentence stated as a rule, so it fires
#: on the geometry that earns it and stays quiet on the one that does not.
RECALL_FLOOR = 0.50

#: Open-loop rows whose client p50 is past this are not serving the offered
#: rate, whatever the qps column says.
SATURATED_P50_US = 1_000_000.0

#: How much of an open-loop row's offered rate has to arrive before the row
#: counts as having served it. 5% short is the load generator or the engine
#: failing to keep up, and either way the row is not "both engines kept up".
SERVED_FRACTION = 0.95


def fmt_ratio(v: float) -> str:
    """A ratio as every table prints it: three significant figures from 10x
    up, two decimals below. "18,908.49x" carried six digits of a figure whose
    first two were the finding."""
    if v >= 100:
        return f"{v:,.0f}x"
    return f"{v:.1f}x" if v >= 10 else f"{v:.2f}x"


class Ratio(str):
    """`Row.ratio`: the cell's text (`1.23x`, `parity`, `saturated`, `-`)
    with the original number retained for calculations."""
    value: float | None

    @classmethod
    def measured(cls, value: float) -> Ratio:
        r = super().__new__(cls, fmt_ratio(value))
        r.value = value
        return r

    @classmethod
    def of(cls, text: str) -> Ratio:
        """Read a preformatted cell, including legacy report input."""
        if isinstance(text, cls):
            return text
        r = super().__new__(cls, text)
        try:
            r.value = float(text[:-1].replace(",", "")) if text.endswith("x") else None
        except ValueError:
            r.value = None
        return r


@dataclass(frozen=True)
class Refused:
    reason: str


@dataclass(frozen=True)
class Measured:
    value: float


class ComparisonStatus(StrEnum):
    parity = "parity"
    saturated = "saturated"
    short = "short of offer"
    offered = "offered"


@dataclass(frozen=True)
class Unavailable:
    """Missing or incomparable ratio. Individual measurements may still be useful."""


Outcome = Measured | Refused | Unavailable | ComparisonStatus


class Row:
    """One joined row, with the arithmetic and the refusals in one place."""

    def __init__(self, wid: str, ra: dict, rb: dict, a_label: str, b_label: str,
                 rec_a: float | None, rec_b: float | None, recall_required: bool,
                 stale: bool, stamps: tuple[dict | None, dict | None] = (None, None),
                 t3: dict | None = None):
        self.id = wid
        #: `t3_split` of the pair's conformance row, for `_t3_note`.
        self.t3 = t3
        self.ra, self.rb = ra, rb
        self.a_label, self.b_label = a_label, b_label
        self.rec_a, self.rec_b = rec_a, rec_b
        self.recall_required = recall_required
        self.stale = stale
        #: Each label's current `run.json` harness stamp, for the per-row check.
        self.stamps = stamps
        self.notes: list[Note] = []
        #: Why the ratio was refused for a reason that is not about recall
        #: (STALE, contamination, an unstamped or re-run row, a `ratio_policy`),
        #: or "". `report.py` reads it wherever it forms a figure from these
        #: rows other than the per-row ratio: a matched-recall table built on
        #: a contaminated W10 row is the same refused claim in another shape.
        self.qa, self.qb = ra.get("qps"), rb.get("qps")
        self.sa = f"{self.qa:,.0f}" if self.qa is not None else ra["status"]
        self.sb = f"{self.qb:,.0f}" if self.qb is not None else rb["status"]
        self.outcome = self._ratio()

    @property
    def refusal(self) -> str:
        return self.outcome.reason if isinstance(self.outcome, Refused) else ""

    @property
    def ratio(self) -> Ratio:
        match self.outcome:
            case Measured(value):
                return Ratio.measured(value)
            case ComparisonStatus() as status:
                return Ratio.of(status.value)
            case Refused() | Unavailable():
                return Ratio.of("-")

    def _ratio(self) -> Outcome:
        """The ratio cell, after every refusal on the row and on the ratio.

        Each step below either adds the notes a reader needs or answers for
        the row; the first that answers wins, in this order.
        """
        dirty = self._status_notes()
        self._row_notes()
        if (refused := self._row_gate(dirty)) is not None:
            return refused
        self._spread_notes()
        # Before the open-loop branch: an arm that failed there is neither
        # saturated nor short, so its cell read "offered", both kept up.
        if self.qa is None or self.qb is None:
            return Unavailable()
        if self.ra.get("load_mode") == "open-loop" or self.id.startswith("W4-sat"):
            return self._open_loop_ratio()
        # A zero on either side is no ratio (and `band_side` would take
        # log(0) of it), not an infinitely large or small one.
        if self.qa <= 0 or self.qb <= 0:
            return Unavailable()
        if (refused := self._policy_gate()) is not None:
            return refused
        if self.recall_required and (refused := self._recall_gate()) is not None:
            return refused
        return self._band_ratio()

    def _status_notes(self) -> list[str]:
        """Contamination and status notes per arm; the contaminated labels."""
        ra, rb = self.ra, self.rb
        dirty = []
        for lbl, r in ((self.a_label, ra), (self.b_label, rb)):
            if r.get("foreign"):
                self.notes.append(note(NoteKind.contaminated, lbl, foreign=r["foreign"]))
                dirty.append(lbl)
            if r["status"] == Status.not_applicable:
                self.notes.append(note(NoteKind.declined, lbl, detail=r.get("detail") or ""))
            elif r["status"] == Status.failed:
                self.notes.append(note(NoteKind.failed, lbl))
            elif r["status"] == Status.no_output:
                self.notes.append(note(NoteKind.no_output, lbl))
        return dirty

    def _row_notes(self) -> None:
        """Each arm's own row note, said once when both carry the same one."""
        ra, rb = self.ra, self.rb
        # Both engines ran one workload, so their row notes are usually the
        # same sentence twice: W5's "per-batch latency (16 queries/request)"
        # was printed under each label in the front-page block. Identical
        # notes are said once, without a label.
        na, nb = (trim_row_note(with_folded_overlap(r.get("notes") or "", r)) for r in (ra, rb))
        if na and na == nb:
            self.notes.append(note(NoteKind.row_note, note=na))
        else:
            for lbl, text in ((self.a_label, na), (self.b_label, nb)):
                if text:
                    self.notes.append(note(NoteKind.row_note, lbl, note=text))

    def _row_gate(self, dirty: list[str]) -> Refused | None:
        """The refusals that are about the row, not the ratio, or None."""
        # Asked before the open-loop branch, because these two are gates on the
        # *row* and not on the ratio: a contaminated or STALE W4-sat row used
        # to answer "offered" and leave `refusal` empty, and `report.py` reads
        # that flag wherever it forms another figure from these rows. The gate
        # held for the ratio column and nowhere else.
        if self.stale:
            return Refused("STALE: row provenance or harness settings prevent comparison")
        # A row measured under foreign load is not comparable to one measured
        # idle, and the difference is invisible in the number: `decisions.md`
        # makes the per-row flag a hard gate, and a `2.00x` with a
        # contamination note beside it was a soft one.
        if dirty:
            return Refused(f"contaminated: {', '.join(dirty)}")
        if (self.qa is not None and self.qb is not None
                and (self.ra.get("load_mode") or "") != (self.rb.get("load_mode") or "")):
            return Refused("load modes differ between engines")
        # A filtered-search row whose engine had no payload index measured a
        # full scan. Asked here, with the other gates on the *row*: it is not
        # about the ratio, and W12 has no ratio to lose — its cells are the
        # problem, and until this fired they read as filtered-search figures.
        no_index = self._unindexed_filter()
        if no_index:
            return Refused(no_index)
        return None

    def _spread_notes(self) -> None:
        """Latency the server did not spend, drift and an outlying pass."""
        ra, rb = self.ra, self.rb
        # How much of the measured latency the engine did not spend, on any row
        # rather than only the open-loop ones. W13 is the case this was missing:
        # 137 µs client against an 11 µs server p50, so 92% of the number a
        # reader takes for scroll throughput is the load generator and the
        # socket, and the row published a bare 1.18x for three runs. The *gap*
        # leads, not the ratio: `c / srv` divides by a number that is small
        # precisely because the engine is fast, so the better an engine gets the
        # more alarming its own flag looks.
        self._unaccounted_notes(ra, rb)
        # Both said before the gates below, not after them. `rep_drift` lived
        # under the recall checks, so a row that gets no ratio got no drift
        # warning either -- and those are the rows most likely to drift. W11
        # mutates its collection, so it can never have a recall join, returns
        # early on that, and moved +25% one way across three passes of
        # `rel-0921` while publishing a median with nothing to say the passes
        # were a warm-up.
        if self._drifted(ra, rb):
            self.notes.append(note(NoteKind.drifted, arms=self._drifted(ra, rb)))
        if self._outlying(ra, rb):
            self.notes.append(note(NoteKind.outlying, arms=self._outlying(ra, rb)))

    def _open_loop_ratio(self) -> ComparisonStatus:
        """An open-loop row's cell: the offer, a shortfall, or saturation."""
        ra, rb = self.ra, self.rb
        # The number is the offered rate; a ratio would read as a speed
        # comparison when it means "both kept up". Unless one did not:
        # a client p50 past a second is a queue, not a served rate.
        sat = []
        for lbl, r in ((self.a_label, ra), (self.b_label, rb)):
            c = (r.get("latency") or {}).get("client_p50_us")
            if c is not None and c > SATURATED_P50_US:
                sat.append(lbl)
        # Whether the offered rate was actually served, measured rather
        # than inferred. `client p50 > 1 s` catches a queue that has run
        # away; it does not catch a row that quietly delivered 93% of what
        # it was asked for, and the word "offered" then reads as "both
        # engines kept up" for a row where neither did. The rows carry
        # `rps_target` since §4's fractions replaced the constant rates, so
        # this is a subtraction rather than a guess.
        short = []
        for lbl, r in ((self.a_label, ra), (self.b_label, rb)):
            target, got = r.get("rps_target"), r.get("qps")
            if target and got and got < target * SERVED_FRACTION:
                short.append(f"{lbl} {got:,.0f} of {target:,.0f} "
                             f"({got / target:.0%})")
        if short:
            self.notes.append(note(NoteKind.offer_not_served, short=short))
        if sat:
            self.notes.append(note(NoteKind.saturated, arms=sat))
            return ComparisonStatus.saturated
        return ComparisonStatus.short if short else ComparisonStatus.offered

    def _overlap_note(self) -> str:
        """W11's note when the writer covered too little of a search, or ""."""
        ra, rb = self.ra, self.rb
        # W11: below the overlap floor the writer was gone for most of the row.
        # That is not the same as the collection being quiet -- W11's append
        # trips a rebuild that outlives it, and the search spends the remainder
        # competing with that -- so the note says what is actually known.
        # Which engines, not how much: the per-engine bracket already carries
        # each one's `write overlap N%`. Naming them matters — one arm can be
        # below the floor while the other is not, and a note that says "each
        # row" then describes a row it does not apply to.
        low = [(lbl, r["write_overlap_pct"]) for lbl, r in ((self.a_label, ra), (self.b_label, rb))
               if r.get("write_overlap_pct") is not None
               and r["write_overlap_pct"] < 100 * W11_MIN_OVERLAP]
        floor = f"{100 * W11_MIN_OVERLAP:.0f}%"
        # "Most" only when it is: at 82% overlap the rebuild had 18% of the row.
        rest = [f"{100 - pct:.0f}%" for _, pct in low]
        tail = "measured the rebuild the append provoked rather than a concurrent write"
        windowed = [lbl for lbl, r in ((self.a_label, ra), (self.b_label, rb))
                    if r.get("write_window_s") is not None]
        if low and all(lbl in windowed for lbl, _ in low):
            # Measured over the write window, a low overlap is a search that
            # ended before its append did: what it measured is the append's
            # start, with the pending tail short of where the append takes it.
            who = "either append" if len(low) == 2 else f"{low[0][0]}'s append"
            low_note = (f"the search saw under {floor} of {who}, so its qps is the "
                        f"append's start and not all of it")
        elif len(low) == 2:
            low_note = (f"the writer covered under {floor} of either search, so "
                        + ("most of both rows " if all(pct < 50 for _, pct in low) else
                           f"the last {rest[0]} and {rest[1]} of the two rows ")
                        + tail)
        elif low:
            low_note = (f"the writer covered under {floor} of {low[0][0]}'s search, so "
                        + ("most of that row " if low[0][1] < 50 else
                           f"the last {rest[0]} of that row ")
                        + tail)
        else:
            low_note = ""
        return low_note

    def _policy_gate(self) -> Refused | None:
        """A qps basis, a ratio policy, a stamp or a write overlap that
        refuses the ratio, or None."""
        ra, rb = self.ra, self.rb
        wid = self.id
        # A row whose author says it gets no ratio (W11: the collection is
        # being written while it is searched) says why, in place of a note
        # that reads as a sweep someone forgot to run.
        policy = ra.get("ratio_policy") or rb.get("ratio_policy") or ratio_policy_of().get(wid)
        low_note = self._overlap_note()
        basis = (ra.get("qps_basis") or "", rb.get("qps_basis") or "")
        if basis[0] != basis[1]:
            why = (f"qps measured differently: {self.a_label} {basis[0] or 'whole search'}, "
                   f"{self.b_label} {basis[1] or 'whole search'}")
            self.notes.append(note(NoteKind.qps_basis, why=why))
            return Refused(why)
        if policy:
            self.notes.append(note(NoteKind.policy, policy=policy, overlap=low_note))
            return Refused(policy)
        if not self._rows_stamped():
            return Refused("row not measured under the harness its run.json describes")
        if low_note:
            self.notes.append(note(NoteKind.overlap, note=low_note))
            return Refused(low_note)
        return None

    def _recall_gate(self) -> Unavailable | Refused | None:
        """A missing, useless or unequal recall that refuses the ratio, or
        None (with T3's note added when it applies)."""
        if self.rec_a is None or self.rec_b is None:
            which = [lbl for lbl, v in ((self.a_label, self.rec_a), (self.b_label, self.rec_b))
                     if v is None]
            self.notes.append(note(NoteKind.recall_missing, arms=which))
            return Unavailable()
        # The floor is asked first, and it used to be asked second.
        #
        # W7 on sift1m returns 0.0485 against 0.0267: both useless, and
        # further apart than `RECALL_TOL`, so the tolerance arm answered
        # first and the row read "recall unequal — §7.4 compares at equal
        # recall". That describes a comparison that could be repaired by
        # matching the parameters. Nothing can be repaired here: one bit
        # per dimension is 128 bits per SIFT vector and the Hamming
        # ordering it induces carries almost no signal at this dimension
        # (findings 24), so the row characterises an encoding and never
        # yields a ratio at any tolerance. Saying which of the two it is
        # matters, because the first sends a reader looking for a bug.
        if max(self.rec_a, self.rec_b) < RECALL_FLOOR:
            self.notes.append(note(NoteKind.recall_floor, a=self.rec_a, b=self.rec_b,
                                   floor=RECALL_FLOOR))
            return Refused(f"recall below {RECALL_FLOOR:.2f} on both engines")
        if abs(self.rec_a - self.rec_b) > RECALL_TOL:
            self.notes.append(note(NoteKind.recall_unequal, a=self.rec_a, b=self.rec_b,
                                   rescore=self._rescore_cause()))
            return Unavailable()
        if t3 := self._t3_note():
            self.notes.append(t3)
        return None

    def _band_ratio(self) -> Measured | ComparisonStatus | Refused:
        """The ratio, or parity inside the noise band, unless the passes
        drifted or one sits apart from the other two."""
        ra, rb = self.ra, self.rb
        # A band is only a noise band if the spread it came from was noise.
        # `aggregate._rep_drift` marks an arm whose passes moved one way only:
        # strawmANN's W10-ef128 on dbpedia-openai-1m slid 3,662 -> 3,001 ->
        # 2,764 qps within one run, which folded to `rsd 14.8%` and a +/-63%
        # band, and the ratio then published as "parity: no measured
        # difference". The difference was real; the arm was drifting. Saying so
        # beats calling it either parity or a clean ratio.
        drifted = self._drifted(ra, rb)
        # This string is also the matched-recall frontier's explanation when a
        # W10-ef row carries it (`report_data.matched_recall_refusal`), so it
        # names the arm and the size of the move rather than saying only that
        # something drifted. A frontier with a drifted point on one axis and a
        # stable one on the other is a smear, not a frontier, which is why the
        # refusal reaches that chart at all.
        band = parity_band(self.id, self.a_label, self.b_label)
        if drifted:
            # The note is already on the row, said above where every row reaches
            # it; what is left here is the refusal, which only a row that got
            # this far could have earned.
            return Refused(f"drifted across passes ({', '.join(drifted)})")
        # The same refusal for one pass apart from two that agree
        # (`aggregate._rep_outlier`): laion 1003's Qdrant W6-ef512 read 1,858,
        # 1,870, 1,464, and its +/-40% band called a 1.12x row parity.
        if outlying := self._outlying(ra, rb):
            # Unless the ratio clears the band whichever reading is right:
            # dbpedia 1110's W7 read 1.71x on Qdrant's two agreeing passes and
            # 2.02x with its odd one, and was refused all the same.
            if (cleared := self._clears_either_way(ra, rb, band)) is None:
                return Refused(f"one pass apart from the other two ({', '.join(outlying)})")
            self.notes.append(cleared)
        # Said only where the ratio survives every refusal above: a decomposition
        # of a number the page is not going to print would be furniture.
        decomp = self._decomposition(ra, rb)
        if decomp:
            self.notes.append(decomp)
        if band is not None and band_side(self.qa / self.qb, band) == 0:
            self.notes.append(note(NoteKind.parity, band=band, wid=self.id))
            return ComparisonStatus.parity
        return Measured(self.qa / self.qb)

    #: How far apart the two engines' core occupancy must be before the ratio
    #: stops being a statement about per-query efficiency. A fifth: below that
    #: the term is smaller than what a reader would misattribute to speed, and
    #: at ten percent this fired on sixteen of thirty rows and became furniture.
    #: W4's is 1.35x, a third of the headline ratio.
    OCCUPANCY_TOL = 0.20

    def _decomposition(self, ra: dict, rb: dict) -> Note | None:
        """The ratio as the three things that actually produce it.

        Throughput is `cores_busy x frequency / cycles_per_query`, an identity
        that closes to within 5 qps on both engines of `rel-0921`'s W4, so a
        ratio of two throughputs factors exactly:

            qps_a/qps_b = cores_a/cores_b * ghz_a/ghz_b * cyc_b/cyc_a

        W4's 2.20x is 1.57x less work per query, 1.35x core occupancy and 1.03x
        clock. The middle term is Qdrant not filling the eight cores it was
        given, reproducibly and under both segment policies, and a reader who
        takes 2.20x for per-query efficiency has read a third of it as something
        it is not. `None` when a row cannot say: no counters, no duration, or
        the two engines occupancy-matched, which is the ordinary case.
        """
        def parts(r: dict):
            cyc, tc = r.get("perf_cycles"), r.get("perf_task_clock_s")
            dur, n = r.get("duration_s"), r.get("n_queries")
            if not (cyc and tc and dur and n):
                return None
            # `cyc / tc` is the clock only if the cycle counter ran for all of
            # task-clock. It does not: on 0925's W0 it read 1.735 against 1.604
            # GHz while both engines ran at 2.006. Where the row has the
            # reference counter, the clock is the GHz column's own figure and
            # the rest is the share of on-CPU time the counter saw.
            ref, ref_hz = r.get("perf_ref_cycles"), r.get("perf_ref_hz")
            ghz = ref_hz * cyc / ref if ref and ref_hz else cyc / tc
            return tc / dur, ghz, cyc / n, (cyc / tc) / ghz  # cores, hz, cycles/query, counted
        pa, pb = parts(ra), parts(rb)
        if not pa or not pb:
            return None
        occupancy = pa[0] / pb[0]
        if abs(occupancy - 1.0) <= self.OCCUPANCY_TOL:
            return None
        work, clock, counted = pb[2] / pa[2], pa[1] / pb[1], pa[3] / pb[3]
        return note(NoteKind.decomposition, work=work, occupancy=occupancy, clock=clock,
                    counted=counted, cores_a=pa[0], cores_b=pb[0])

    #: How far apart the client's and the server's p50 must be before the row
    #: is measuring the harness more than the engine. Five is where W13 sits at
    #: its narrowest (Qdrant 4.97x) and strawmANN's 12.5x is not close to it.
    UNACCOUNTED_RATIO = 5

    def _unaccounted_notes(self, ra: dict, rb: dict) -> None:
        """Say how much of each arm's latency the server did not spend."""
        for lbl, r in ((self.a_label, ra), (self.b_label, rb)):
            lat = r.get("latency") or {}
            c, srv = lat.get("client_p50_us"), lat.get("server_p50_us")
            if c and srv and srv > 0 and c / srv >= self.UNACCOUNTED_RATIO:
                self.notes.append(note(NoteKind.unaccounted, lbl, client_us=c, server_us=srv))

    def _drifted(self, ra: dict, rb: dict) -> list[str]:
        """Arms whose passes moved one way only (`aggregate._rep_drift`)."""
        return [f"{lbl} {r['rep_drift']:+.0%}"
                for lbl, r in ((self.a_label, ra), (self.b_label, rb))
                if r.get("rep_drift") is not None]

    def _clears_either_way(self, ra: dict, rb: dict, band: float | None) -> Note | None:
        """A note when the ratio clears `band` on the same side both with the
        agreeing passes (the median) and with each arm's odd pass, else None.

        No band, no verdict: the odd pass is the one thing a noise floor would
        have to rule on. The odd pass is read back from `rep_outlier`'s move
        off the agreeing pair's midpoint, which the median sits within 2.5% of.
        """
        if band is None or not self.qa or not self.qb:
            return None
        def odd(q: float, r: dict) -> float:
            o = r.get("rep_outlier")
            return q * (1 + o["move"]) if o else q
        pair = self.qa / self.qb
        with_odd = odd(self.qa, ra) / odd(self.qb, rb)
        side = [band_side(x, band) for x in (pair, with_odd)]
        if side[0] == 0 or side[0] != side[1]:
            return None
        return note(NoteKind.clears_either_way, band=band, pair=pair, with_odd=with_odd)

    def _outlying(self, ra: dict, rb: dict) -> list[str]:
        """Arms with one pass apart from two that agree (`aggregate._rep_outlier`)."""
        return [f"{lbl} pass {r['rep_outlier']['pass']} {r['rep_outlier']['move']:+.0%}"
                for lbl, r in ((self.a_label, ra), (self.b_label, rb))
                if r.get("rep_outlier")]

    @staticmethod
    def _row_flag(r: dict, key: str, table_default: bool) -> bool:
        """A boolean the row records, falling back to §4's table when the row
        predates the field. `or`-ing the two, as `ratio_policy` does, would let
        the table override a row that recorded `False` on purpose — which is
        exactly what a row measured *after* filtering is implemented will say.
        """
        v = r.get(key)
        return table_default if v is None else bool(v)

    def _unindexed_filter(self) -> str:
        """Why this filtered-search row is not a filtered-search measurement.

        An engine that quietly abandons its index still answers, still returns the
        right points, and still reports a number: the failure has no symptom but the
        number being wrong about what it measured. Percona's `vector-bench` validates
        the query plan every run for this reason; the equivalent here is two facts, in
        this order:

          1. did the *run* deny the engine an index (`--skip-field-indices`), which no
             read-back can undo, and
          2. does the engine say it built one, read back into `collections.json`.

        Intent settles the first and cannot settle the second: asking for no index
        guarantees there is none, asking for one guarantees nothing.

        Paid for once already. W12 ran 44 minutes without finishing
        because the flag denied Qdrant its index and all 200,000 filtered queries
        became scans; the same row completed in 288 s and its 17 q/s
        went into the published table beside the words "filtered search". The hang was
        caught; the completed run was not.

        Unknown is refused as well as empty: an index state nobody read back is not
        evidence one existed.
        """
        needs = needs_payload_index_of().get(self.id, False)
        if not (self._row_flag(self.ra, "needs_payload_index", needs)
                or self._row_flag(self.rb, "needs_payload_index", needs)):
            return ""
        suppressed = payload_index_suppressed_of().get(self.id, False)
        why = ""
        for lbl, r in ((self.a_label, self.ra), (self.b_label, self.rb)):
            # A row the engine declined has no figure to disqualify: strawmANN
            # answers UNIMPLEMENTED for `CreateFieldIndex` (§2 phase 3, M7), and
            # saying "no payload index" about it would report the boundary
            # twice, the second time as a defect.
            if r.get("status") != Status.ok:
                continue
            coll = r.get("collection") or collection_of().get(self.id) or "?"
            if self._row_flag(r, "payload_index_suppressed", suppressed):
                self.notes.append(note(NoteKind.index_suppressed, lbl, coll=coll))
                why = "payload index suppressed: the row measured a full scan"
                continue
            idx = payload_indexes(lbl, coll)
            if idx is None:
                self.notes.append(note(NoteKind.index_unread, lbl, coll=coll))
                why = why or "payload index state not read back"
            elif not idx:
                self.notes.append(note(NoteKind.index_missing, lbl, coll=coll))
                why = "no payload index: the row measured a full scan"
        return why

    def t3_higher(self) -> str:
        """`strawmann` or `qdrant`, whichever T3 put ahead in recall at this
        row's ef, when this row searched what T3 measured; else empty."""
        coll, ef, _ = recall_key_of(self.ra, self.id)
        if (not self.t3 or coll != T3_COLLECTION or ef is None
                or int(ef) != self.t3["ef"] or recall_mod.grade_of(self.id)):
            return ""
        return "strawmann" if self.t3["strawmann"] > self.t3["qdrant"] else "qdrant"

    def _t3_note(self) -> Note | None:
        """Said on a ratio T3 found unequal in recall, though within `RECALL_TOL`.

        Only on rows that search what T3 measured: the fp32 collection, no
        filter, at the shared ef. The ratio stays: it is still each engine's
        rate at the same width, and the note says which way recall leans and
        where the equal-recall comparison is.
        """
        if not (higher := self.t3_higher()):
            return None
        return note(NoteKind.t3, ef=self.t3["ef"], higher=higher,
                    strawmann=self.t3["strawmann"], qdrant=self.t3["qdrant"],
                    matched=self.t3["matched"])

    def _rescore_cause(self) -> str:
        """Marks a rescoring row, whose unequal recall has one known cause.

        W6, W7 and W8 are all refused for unequal recall and all three have the
        same cause: strawmann rescores `max(asked, ef)` candidates and Qdrant
        rescores `limit` of them, so at equal nominal parameters they are not
        answering the same question (decisions §5). Three rows carrying a
        sentence each read as three problems, and the first response was to go
        looking for three bugs — so the row is marked and the sentence is said
        once, by the reader's own document: `RESCORE_CAUSE`.
        """
        if not (self.ra.get("quantization_rescore")
                or self.rb.get("quantization_rescore")):
            return ""
        # Under the `pool` policy both engines rescore `ef` candidates, so a
        # recall gap left over is the encoders', and blaming the pools would
        # send the reader after the one cause that was removed.
        if all(self._pool_matched(r) for r in (self.ra, self.rb)):
            return RESCORE_MATCH
        return RESCORE_DIFFER

    @staticmethod
    def _pool_matched(r: dict) -> bool:
        """The row sent `ef / limit`, at §4's quantized `limit` of 10."""
        ov, ef = r.get("quantization_oversampling"), r.get("ef")
        return bool(ov and ef) and abs(ov * 10 - ef) < 1e-6

    def _rows_stamped(self) -> bool:
        """Both rows carry the harness stamp their label's `run.json` carries,
        and the same one as each other. The `-n` they ran with is not part of
        it: qps is a rate, and `--min-duration` scales `-n` per engine.

        `rows.json` merges in place, so a subset re-run rewrites `run.json`
        with today's stamp while the rows it did not re-run keep yesterday's
        measurement. The label-level check cannot see that; this can.
        """
        ok = True
        hashes = []
        for lbl, r, stamp in ((self.a_label, self.ra, self.stamps[0]),
                              (self.b_label, self.rb, self.stamps[1])):
            h = r.get("harness_hash")
            if not h:
                self.notes.append(note(NoteKind.unstamped, lbl))
                ok = False
                continue
            if stamp is not None and h != stamp_hash(stamp):
                self.notes.append(note(NoteKind.restamped, lbl))
                ok = False
            hashes.append(h)
        if ok and len(hashes) == 2 and hashes[0] != hashes[1]:
            self.notes.append(note(NoteKind.stamps_differ))
            ok = False
        return ok

    @property
    def note_text(self) -> str:
        return " ".join(str(n) for n in self.notes)


def _table() -> list:
    """§4's rows from `workloads.table`, imported here rather than at the top
    with the rest, or [] where `workloads` cannot be imported at all."""
    try:
        from workloads import table
    except ImportError:  # pragma: no cover - only if run from outside bench/harness
        return []
    return table()


def recall_required_of() -> dict[str, bool]:
    """Which rows §7.4's rule applies to, from §4's table.

    A ratio needs equal recall wherever recall is defined: an approximate
    search of the dataset's queries. Exempt, and saying why: W0 (d=4 random
    plumbing floor, no relevance), exact rows (recall 1.0 by construction on
    both sides), scroll (no ranking). A row not in the table is not exempt.
    """
    out = {}
    for w in _table():
        if w.upload_only:
            continue
        # W16 searches through bfb's config file, which spells no `--search`.
        # Filed as "not a search", it skipped the equal-recall rule, and laion
        # 1112 printed 1.17x at recall 0.9551 against 0.9710.
        searches = "--search" in w.args or w.dataset_tests == "search"
        exempt = (w.id == "W0" or "--search-exact" in w.args or "--scroll" in w.args
                  or not searches)
        out[w.id] = not exempt
    return out


def recall_key_of(row: dict, wid: str) -> tuple[str | None, int | None, bool]:
    """(collection, ef, joinable) for a row: from the row itself when it says,
    from §4's table otherwise. `ef` is the row's own and never the table's:
    the table's `ef` today is not what a row measured before it was stated."""
    coll = row.get("collection") or collection_of().get(wid)
    ef = row.get("ef")
    joinable = row.get("recall_joinable", True) and recall_joinable_of().get(wid, True)
    return coll, ef, joinable


def quant_key_of(row: dict) -> recall_mod.QuantParams:
    """The quantization search parameters the row sent; the sweep must match.

    From the row only, never from today's table: a row that predates the
    field sent whatever it sent, and stamping W7's oversampling onto it would
    join a sweep to a measurement it does not describe.

    `recall.QuantParams`, not a second unnamed pair of the same two values:
    §6.7's join key is one thing, and it was spelled `(float | None, bool |
    None)` in this module and named in that one."""
    return recall_mod.QuantParams(row.get("quantization_oversampling"),
                                  row.get("quantization_rescore"))


def joined(a_label: str, b_label: str,
           a: dict[str, dict], b: dict[str, dict],
           stale: bool | None = None) -> list[Row]:
    """The join, once, for every rendering of it.

    Three renderings of this table existed: the text one below, the compact
    block in README.md and a markdown one per dataset. Two were
    hand-maintained, and they drifted exactly as you would expect: the README
    header said 4,095 for W3 while the full tables in README.md and
    the markdown table both said 3,985, a figure from an earlier run. Nothing was
    wrong with either number; they described different runs, and no reader
    could tell.

    So the arithmetic and the row filtering live here and the renderers only
    format. Returns `Row`s in measurement order: W11 runs last because it
    leaves a pending tail that would otherwise be measured as part of W13.
    """
    if stale is None:
        stale = bool(stale_reasons(a_label, b_label))
    required = recall_required_of()
    dataset = dataset_of(a_label) or dataset_of(b_label) or "sift1m"
    stamps = (read_json(a_label, "run.json").get("harness") or None,
              read_json(b_label, "run.json").get("harness") or None)
    t3 = t3_split(read_json(a_label, "conformance.json")
                  or read_json(b_label, "conformance.json"))
    out = []
    for wid in list(a) + [k for k in b if k not in a]:
        ra, rb = a.get(wid), b.get(wid)
        if not ra or not rb:
            continue
        # Upload rows have no qps; their timing is the W1/W2 measurement and is
        # reported by the runner, not here. One that failed on either engine
        # stays: asking only the first hid the second's failure.
        if (ra.get("qps") is None and rb.get("qps") is None
                and ra["status"] == rb["status"] == Status.ok):
            continue
        rec_a = recall_at(a_label, dataset, ra, wid)
        rec_b = recall_at(b_label, dataset, rb, wid)
        out.append(Row(wid, ra, rb, a_label, b_label, rec_a, rec_b,
                       required.get(wid, True), stale, stamps, t3))
    return out


def band_side(ratio: float, band: float) -> int:
    """+1 above `band`, -1 below it, 0 inside: symmetric in log space.

    `abs(ratio - 1) <= band` was not: at band 0.21 it called 0.80x parity and
    the same pair swapped, 1.25x, a ratio. strawmANN is column a, so Qdrant
    leads were absorbed into parity more easily than strawmANN's. Here 1.21x
    and 1/1.21x sit on the band's two edges alike.
    """
    edge = math.log1p(band)
    x = math.log(ratio)
    return (x > edge) - (x < -edge)


def parity_band(wid: str, a_label: str, b_label: str) -> float | None:
    """Half-width of the band in which a ratio is no measured difference.

    `None` when this dataset has no measured floor for this row, which is the
    common case and is why the ratio still prints: a missing floor is not a
    verdict. `report.py` says so per row; here the table simply keeps the
    number.

    The floor is refused when it names another dataset. dbpedia-openai-100K's
    document printed `1.00x` on W10-ef256 and `1.01x` on W9 against a spread
    measured on sift1m at a twelfth the dimension, and `1.00x` reads as "these
    engines are equally fast" rather than "this run cannot tell them apart".
    """
    meta = read_noise_meta(a_label, b_label)
    rsd = (meta.get("rsd") or {}).get(wid)
    if rsd is None:
        return None
    if floor_refused(meta, a_label, b_label):
        return None
    return regression.noise_band(rsd, arms=2)


_RECALL_CACHE: dict[tuple, dict[int, dict]] = {}


def recall_sweep(label: str, dataset: str, collection: str,
                 oversampling: float | None = None,
                 rescore: bool | None = None,
                 grade: str | None = None,
                 acorn: bool | None = None) -> dict[int, dict]:
    key = (label, dataset, collection, oversampling, rescore, grade, acorn)
    if key not in _RECALL_CACHE:
        _RECALL_CACHE[key] = recall_mod.load_recall(label, dataset, collection,
                                                    oversampling, rescore, grade, acorn)
    return _RECALL_CACHE[key]


def recall_point(label: str, dataset: str, row: dict, wid: str) -> dict | None:
    # W15 has no `ef`: its recall is the text-relevance run of the row's own
    # k1/b/filter variant (`recall.load_text_recall`, the sink's join too).
    if wid.startswith("W15"):
        return recall_mod.load_text_recall(label, dataset, wid)
    coll, ef, joinable = recall_key_of(row, wid)
    if not coll or ef is None or not joinable:
        return None
    # The grade comes off the row id: a filtered row is joined only to the
    # sweep of its own condition (W12 point 3), and an unfiltered row only to
    # an unfiltered sweep.
    return recall_sweep(label, dataset, coll, *quant_key_of(row),
                        grade=recall_mod.grade_of(wid), acorn=row.get("acorn")).get(int(ef))


def recall_at(label: str, dataset: str, row: dict, wid: str) -> float | None:
    point = recall_point(label, dataset, row, wid)
    return None if point is None else point.get("recall_at_10")


#: Rows §4's table no longer carries, and what they were. A result set is an
#: archive: `W4-rps500` was a real row measured at a constant 500/s before the
#: arms became §4's fractions of measured saturation, and a table rendered over
#: that archive must still name it. Without this the regenerated block printed
#: those three rows with an empty description, which reads as a row nobody
#: bothered to describe rather than a row the table has moved on from.
RETIRED_PURPOSES = {
    "W4-rps500": "search, fixed 500/s (open loop, pre-§4 constant rate)",
    "W4-rps1000": "search, fixed 1000/s (open loop, pre-§4 constant rate)",
    "W4-rps2000": "search, fixed 2000/s (open loop, pre-§4 constant rate)",
}


#: A harness collection name (`bench2`, `bench12`, `bench14t1`) in prose.
_COLLECTION_NAME = re.compile(r"\bbench\w+\b")


def reader_purpose(text: str) -> str:
    """§4's purpose as a reader gets it: "~1% of bench12" and "search bench2
    while" named a harness collection the page never introduces. The
    collection table keeps the names, where they are the subject."""
    return _COLLECTION_NAME.sub("the collection", text)


def purpose_of() -> dict[str, str]:
    """§4's own name for each row, read from the one definition of the table,
    plus the retired ids an archived result set may still contain, as a
    reader gets it (`reader_purpose`)."""
    return {k: reader_purpose(v)
            for k, v in {**RETIRED_PURPOSES, **{w.id: w.purpose for w in _table()}}.items()}


def collection_of() -> dict[str, str]:
    """Which collection each row searches, from §4's one definition."""
    rows = _table()
    if not rows:
        return {}
    from workloads import collection_of as _coll
    out = {}
    for w in rows:
        c = _coll(w)
        if c:
            out[w.id] = c
    return out


def recall_joinable_of() -> dict[str, bool]:
    return {w.id: w.recall_joinable for w in _table()}


def payload_indexes(label: str, collection: str) -> list[str] | None:
    """Payload fields the engine said it had indexed on `collection`, as read
    back by `collection-info`, or `None` when this run has no answer for it.

    `None` covers three cases that a caller must not tell apart by guessing:
    the run predates the field, the read-back failed (`fullrun.capture_collections`
    treats that as provenance and does not fail the arm), or the collection was
    never created. All three mean the same thing to a filtered-search row —
    nobody checked — and `Row._unindexed_filter` refuses on all three.
    """
    doc = read_json(label, "collections.json")
    for c in doc.get("collections") or []:
        if isinstance(c, dict) and c.get("collection") == collection:
            idx = c.get("payload_indexes")
            return list(idx) if isinstance(idx, list) else None
    return None


def needs_payload_index_of() -> dict[str, bool]:
    """`Workload.needs_payload_index` per row, for rows measured before it was
    recorded — the same fallback `ratio_policy_of` exists for, and for the same
    reason: the check must cover the results already on disk."""
    return {w.id: w.needs_payload_index for w in _table() if w.needs_payload_index}


def payload_index_suppressed_of() -> dict[str, bool]:
    """`payload_index_suppressed` per row, the same fallback for rows on disk."""
    rows = _table()
    if not rows:
        return {}
    from workloads import payload_index_suppressed
    return {w.id: True for w in rows if payload_index_suppressed(w)}


def ratio_policy_of() -> dict[str, str]:
    """`Workload.ratio_policy` per row, for rows measured before it was recorded."""
    return {w.id: w.ratio_policy for w in _table() if w.ratio_policy}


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
