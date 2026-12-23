#!/usr/bin/env python3
"""§7.4's repetitions, folded into one publishable label.

    aggregate.py <label> <rep-label>...

§7.4 asks for "minimum three interleaved repetitions per cell; report median
of medians and the spread", and §7.2(5) for A/B/A/B rather than A-then-B. The
harness ran one pass per engine, so every published ratio was n=1 against n=1
and the only spread available was `noise.json`, measured on another binary in
another session over an already-built graph.

`fullrun.py --reps N` alternates the arms and writes each pass to its own
label; this folds them into the label the report reads. What it produces is
not an average of everything it was given:

  * the **median** qps per row, not the mean: one contaminated or thermally
    unlucky pass should move the answer by nothing, and with three passes a
    median cannot be moved by one outlier at all.
  * the **spread** beside it, as the relative standard deviation over the
    passes, which is the noise floor for that row measured *in this run* on
    *this binary* rather than borrowed. `regression.noise_band` consumes the
    same shape.
  * a row is aggregated only where all `n` passes report the *same* status --
    all `ok`, or all `n/a` (`W12` is `n/a` on strawmANN in every pass and must
    still fold, or the report loses its "declined, not implemented" note). A
    row that
    succeeded twice and failed once is not two thirds of a measurement, and
    silently taking the median of the survivors is how a flaky row becomes a
    published number.

Latency percentiles are medianed per percentile. That is not the same as the
p99 of the pooled requests (pooling would need every pass's raw timings and
would let a long pass dominate) and it is what §7.4's "median of medians"
names.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import results_io

import bfb_output
import paths
import procstat
import recall as recall_mod
from regression import MIXED_STAMP, stamp_hash_of
from workloads import BUILD_KEYS, W11_SEARCH_N, Gate

ROOT = paths.checkout_root()

#: Numeric fields the fold takes from pass 1 instead of medianing, because they
#: describe the *configuration* the passes share rather than what any one pass
#: measured. Everything else numeric on a row is folded, derived from the rows
#: themselves rather than named anywhere.
#:
#: The fold used to median only a named list, `NUMERIC`, built from `procstat`
#: and `perfstat` so their columns could not drift out of it; the half it could
#: not derive (`workloads.py`'s own) drifted exactly as its comment feared. Found by diffing a folded row
#: against its three passes: 87 values were pass one's, among them `seconds`,
#: `warmup_s`, `load_start`, `load_end`, `qps_bfb_median` and all four of W11's
#: write-overlap figures. The published W11 note read "write overlap 18.8%,
#: append 21,117 points/s" -- pass one's -- beside a throughput folded from
#: three, and `reps: 3` on the row said the whole of it was folded.
#:
#: Inverting the list inverts the failure mode with it: a column is folded by
#: having been measured, and a configuration column has to be named here to
#: escape. Naming one wrongly is visible, because `notes` reports any field on
#: this list that disagrees between passes -- a configuration that changed
#: mid-run is not a configuration, and that is worth a line either way.
CONFIG_NUMERIC = frozenset((
    "ef", "n_requested", "n_queries",
    # What the client offered. A constant of the row, and `notes` reports it if
    # two passes ever disagree, which would mean the row changed mid-run.
    "client_parallel", "client_threads", "client_connections",
    "rps_target", "rps_fraction", "saturation_qps",
    "quantization_oversampling",
    # Written by the fold itself, further down.
    "reps", "rep_rsd", "rep_drift",
))


#: Row settings that are flags or words rather than numbers, checked for
#: agreement across passes as `CONFIG_NUMERIC` is.
CONFIG_FLAGS = ("acorn", "search_stop")


def ended_on_the_clock(r: dict) -> bool:
    """Whether the harness stopped this row's search on the clock (W11 since
    973ade1). `search_stop` says so on rows recorded after it existed; before
    that, the clock mode is the one that asks bfb for `W11_SEARCH_N` queries.

    Not `qps_basis`: it read `write-window` on count-bounded rows from 10a274a
    on, and `""` on a clock-bounded pass whose writer never overlapped.
    """
    if "search_stop" in r:
        return r["search_stop"] == "clock"
    return r.get("n_requested") == W11_SEARCH_N


def config_numeric(got: list[dict]) -> frozenset[str]:
    """`CONFIG_NUMERIC` for one row's passes.

    A search that ends on the clock completes as many queries as the engine
    manages, so its `n_queries` is an outcome like its qps: sift1m 1007's W11
    read 1,418,137 / 1,420,378 / 1,453,827 and the fold warned and kept pass
    1's. `n_requested` stays a setting, so a real change to it still warns.
    """
    if all(ended_on_the_clock(r) for r in got):
        return CONFIG_NUMERIC - {"n_queries"}
    return CONFIG_NUMERIC


def _median(vals: list) -> float | None:
    vals = [v for v in vals if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


#: How far the passes must have moved, one way, before the move is called
#: drift rather than the ordering luck of three samples. See `_rep_drift`.
DRIFT_MIN = float(os.environ.get("DRIFT_MIN", 0.10))


def _paging_note(got: list[dict]) -> str:
    """The cause, when a drifting row's major faults moved with it.

    dbpedia 0929's W11-steady drifted +24% with major faults 182,555, then
    90,262, then 0 beside it, and the drift line named no cause: the engine
    was paging its arenas back in on the first passes, which is residency,
    not the engine getting faster.
    """
    mf = [r.get("major_faults") for r in got]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in mf):
        return ""
    if _rep_drift(mf) is None:
        return ""
    return f" (major faults {mf[0]:,.0f} to {mf[-1]:,.0f} across them: the engine was paging)"


#: The per-pass state an outlier note names when it spread `HUGE_SPREAD_MIN`
#: or more of its largest: `(field, label, format)`.
_PASS_STATE = (("major_faults", "major faults", lambda v: f"{v:,.0f}"),
               ("runqueue_wait_s", "run-queue wait", lambda v: f"{v:,.1f} s"),
               ("rss_peak_bytes", "peak RSS", lambda v: procstat.human_bytes(int(v))))


def _pass_state_note(got: list[dict]) -> str:
    """Each pass's faults, run-queue wait and peak RSS, when they moved.

    laion 1111's W11 outlier note called the normal pass the odd one, while
    the two slow passes carried four times its major faults and up to 21.7 GiB
    of peak RSS, and W12-sel1's slow passes four times its run-queue wait:
    the cause was in the rows, and the note did not say it.
    """
    parts = []
    for key, label, fmt in _PASS_STATE:
        vals = [r.get(key) for r in got]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            continue
        top = max(vals)
        if top <= 0 or (top - min(vals)) / top < HUGE_SPREAD_MIN:
            continue
        parts.append(f"{label} {', '.join(fmt(v) for v in vals)}")
    return f" ({'; '.join(parts)})" if parts else ""


#: Instructions per query within this of the pair's: the odd pass did the
#: same work, so its speed moved for another reason (stalls, placement, load).
SAME_WORK_MAX = 0.05

_PER_QUERY = (("perf_instructions", "instructions"), ("perf_cycles", "cycles"),
              ("perf_dram_fills", "DRAM fills"))


def _counter_note(got: list[dict], odd: int) -> str:
    """Whether the odd pass did more work per query or the same work slower.

    laion 1102's Qdrant W12-sel10-ef64 read -34% on pass 2, and the line said
    only that: its counters, beside it in the rows, showed 6.73M against 6.71M
    instructions per query at +51% cycles. The same work ran slower, which is
    a different question from a different plan. `odd` is 0-based.
    """
    per_q: dict[str, list[float]] = {}
    for key, _name in _PER_QUERY:
        vals = []
        for r in got:
            v, n = r.get(key), r.get("n_queries")
            if not isinstance(v, (int, float)) or not isinstance(n, (int, float)) or n <= 0:
                return ""
            vals.append(v / n)
        per_q[key] = vals

    def move(key: str) -> float | None:
        vals = per_q[key]
        pair = [v for j, v in enumerate(vals) if j != odd]
        mid = sum(pair) / 2
        return (vals[odd] - mid) / mid if mid > 0 else None
    moves = {key: move(key) for key, _ in _PER_QUERY}
    if any(m is None for m in moves.values()):
        return ""
    parts = ", ".join(f"{name}/query {moves[key]:+.0%}" for key, name in _PER_QUERY)
    verdict = ("the same work ran at another speed"
               if abs(moves["perf_instructions"]) <= SAME_WORK_MAX
               else "it did a different amount of work per query")
    return f" ({parts} against the pair: {verdict})"


#: How far the passes' huge-page bytes must disagree, as a share of the
#: largest, before `_huge_page_note` names them. See there.
HUGE_SPREAD_MIN = 0.10

#: `/proc/<pid>/smaps_rollup`'s names for `procstat.HUGE_FIELDS`, which is
#: what a reader greps for.
_HUGE_NAMES = {"anon_huge_bytes": "AnonHugePages", "file_pmd_bytes": "FilePmdMapped"}


def _huge_page_note(wid: str, got: list[dict]) -> str | None:
    """Each pass's huge-page bytes beside its qps, when the passes disagree.

    findings 62: strawmANN's third pass reads 6 to 7% slower on every W10
    point on dbpedia, two nights running. That is below `DRIFT_MIN` and not
    monotone, so no drift note fires, and the fold medians the huge-page
    fields like any measured column, which hides a third pass mapped by
    smaller pages behind the two that were not. Keyed on the pages alone, so
    the note appears whether or not qps moved with them.
    """
    return _spread_note(wid, got, _HUGE_NAMES, "huge pages")


#: `procstat.MEMORY_FIELDS` as the note names them.
#: Host swap is not one of them: it only grows over a night, so the 1130
#: dbpedia fold named it on 110 rows (176.5 MiB, 907.0 MiB, 1.1 GiB) with no
#: qps moving beside it. What reaches the engine is in `engine VmSwap`.
_MEMORY_NAMES = {"mem_available_bytes": "MemAvailable",
                 "engine_swap_bytes": "engine VmSwap",
                 "rss_file_bytes": "engine file RSS"}


def _memory_note(wid: str, got: list[dict]) -> str | None:
    """Each pass's memory state beside its qps, when the passes disagree.

    findings 62: dbpedia 1110's first pass ran W10 7% faster at equal
    instructions, and it was the one pass under memory pressure (10 GB less
    file RSS, the only major faults); the fold medians the memory fields
    like any column, which would hide that pass behind the other two. The
    same rule as `_huge_page_note`.

    A row no pass measured a qps for (an upload) has nothing for memory to
    explain: 11 of laion 1130's 13 Qdrant notes were `W7-upload` and its kind,
    `beside qps n/a, n/a, n/a`.
    """
    if not any(isinstance(r.get("qps"), (int, float)) for r in got):
        return None
    return _spread_note(wid, got, _MEMORY_NAMES, "memory")


def _spread_note(wid: str, got: list[dict], names: dict[str, str], what: str) -> str | None:
    """`names`' fields per pass beside qps, for those that spread
    `HUGE_SPREAD_MIN` or more of their largest across the passes."""
    parts = []
    for k, label in names.items():
        vals = [r.get(k) for r in got]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            continue
        top = max(vals)
        if top == 0 or (top - min(vals)) / top < HUGE_SPREAD_MIN:
            continue
        parts.append(f"{label} {', '.join(procstat.human_bytes(v) for v in vals)}")
    if not parts:
        return None
    qps = [r.get("qps") for r in got]
    qps_text = ", ".join(f"{q:,.0f}" if isinstance(q, (int, float)) else "n/a" for q in qps)
    return (f"{wid}: {what} differ{'s' if what == 'memory' else ''} across the {len(got)} "
            f"passes ({'; '.join(parts)}) beside qps {qps_text}")


def _rep_drift(vals: list) -> float | None:
    """Relative first-to-last change, when the passes moved one way only.

    `rep_rsd` describes a spread as if the passes were draws from one
    distribution. They are not always: on dbpedia-openai-1m,
    strawmANN's W10-ef128 read 3,662 then 3,001 then 2,764 qps, a 25% slide in
    one direction, at a constant clock, a constant instruction count per query,
    no major faults and no I/O wait. Folded as noise that became `rsd 14.8%`,
    which `regression.noise_band` turns into a +/-63% parity band, and the
    report then called a 1.18x ratio "no measured difference". A monotone slide
    is a property of the run rather than of the measurement, and the two want
    opposite treatment: noise is averaged out, drift invalidates the average.

    `None` when the passes are not monotone or the move is small, which is the
    ordinary case; two passes cannot show a trend and are `None` too. Sign is
    kept: which way it went is the first thing a reader asks.

    Monotonicity alone is weak evidence and the threshold carries the claim.
    Three exchangeable draws come out sorted one time in three, so at
    `MIN_EFFECT` this marked `W4 -2%` and `W6-ef64 +2%` on rows whose spread
    was plainly noise, and a mark refuses a ratio, so a threshold that low
    would refuse a third of a clean run. `DRIFT_MIN` is set where the move is
    too large to be the ordering luck of three samples that agree to within a
    couple of percent: on the run that prompted this it keeps W10-ef128 (-25%),
    W10-ef256 (-27%), W9 (-16%), W11 (-15%) and Qdrant's W6-ef32 (+65%), all of
    which carry an `rsd` of 8-25%, and drops the +/-2% rows.
    """
    got = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(got) < 3 or len(got) != len(vals) or got[0] == 0:
        return None
    rising = all(b > a for a, b in itertools.pairwise(got))
    falling = all(b < a for a, b in itertools.pairwise(got))
    if not (rising or falling):
        return None
    move = (got[-1] - got[0]) / abs(got[0])
    return move if abs(move) >= DRIFT_MIN else None


def _rep_outlier(vals: list) -> dict | None:
    """The pass that sits apart from two that agree, and by how much.

    laion 1003's Qdrant W6-ef512 read 1,858, 1,870 and 1,464 qps. Not
    monotone, so `_rep_drift` let it through, and the one slow pass folded to
    `rsd 13.3%` and a +/-40% band that called a 1.12x row parity. strawmANN's
    W12-sel1-ef256 read 4,401, 7,076 and 7,305: monotone, so it was called a
    +66% trend, when two passes agree and one does not, which three samples
    cannot tell from a trend and is the likelier reading.

    The pair must agree to within half of `DRIFT_MIN` and the third must sit
    `DRIFT_MIN` or more from their midpoint, so dbpedia's 3,662, 3,001, 2,764
    (no two within 5%) is still drift. Checked before drift: a row is one or
    the other. `pass` is 1-based, `move` is relative to the pair's midpoint.
    """
    got = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(got) != 3 or len(got) != len(vals):
        return None
    for i in range(3):
        lo, hi = sorted(got[j] for j in range(3) if j != i)
        mid = (lo + hi) / 2
        if mid <= 0:
            return None
        move = (got[i] - mid) / mid
        if (hi - lo) / mid <= DRIFT_MIN / 2 and abs(move) >= DRIFT_MIN:
            return {"pass": i + 1, "move": move}
    return None


def _rsd(vals: list) -> float | None:
    """Relative standard deviation, or None below three passes.

    Two passes give a spread that is really one difference, and calling that a
    standard deviation invites a threshold to be built on it. `regression.py`
    already refuses a floor from fewer than three.
    """
    vals = [v for v in vals if isinstance(v, (int, float))]
    if len(vals) < 3:
        return None
    m = statistics.mean(vals)
    return (statistics.stdev(vals) / m) if m else None


def load_rows(label: str) -> list[dict]:
    return results_io.rows_of(ROOT / "bench/results" / label / "rows.json") or []


def pass_spans(reps: list[str], passes: list[list[dict]]) -> list[dict]:
    """`[{label, started, last_row, ended}]`, one per pass, from what each recorded.

    `ended` is the newest file the pass wrote. A pass goes on after its last
    row starts (the recall sweep, the text-relevance runs, the readback), and
    pricing it from `last_row` put the 1130 BM25 estimates 4 to 10 minutes
    short.
    """
    out = []
    for rep, rows in zip(reps, passes, strict=True):
        d = ROOT / "bench/results" / rep
        started = results_io.read_json(d / "run.json").get("started")
        stamps = sorted(r.get("when") for r in rows if isinstance(r.get("when"), str))
        newest = max((f.stat().st_mtime for f in d.rglob("*") if f.is_file()), default=None)
        out.append({"label": rep, "started": started,
                    "last_row": stamps[-1] if stamps else None,
                    "ended": None if newest is None else
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(newest))})
    return out


def _identity_split(got: list[dict]) -> str | None:
    """The measurement identity key these passes disagree on, or None.

    `engine_build` is the commit label and may differ when every pass names
    the same non-null `engine_binary`: one build served them all."""
    def differs(key: str) -> bool:
        return len({repr(r.get(key)) for r in got}) > 1
    for key in (*BUILD_KEYS, "harness_hash", "session", "load_mode"):
        if not differs(key):
            continue
        if (key == "engine_build" and not differs("engine_binary")
                and got[0].get("engine_binary") is not None):
            continue
        return key
    return None


def _not_foldable(got: list[dict], n: int) -> str | None:
    """Why one row's measurements over `n` passes are not one row."""
    if len(got) != n:
        return f"measured in {len(got)} of {n} passes, not aggregated"
    # Agreement, which is what the docstring has always claimed and what
    # `oks and len(oks) != n` did not check: that form fires only when at
    # least one pass is `ok`, so three passes reading `n/a`, `FAILED`,
    # `FAILED` folded into one row wearing pass 1's `n/a` with `reps: 3`
    # and no note. `compare.py` and `report.py` key on the status value
    # alone, so that row published as a clean "declined, not implemented"
    # and `report_data` counted it into the headline declined tally.
    statuses = {r.get("status") for r in got}
    if len(statuses) != 1:
        seen = ", ".join(sorted(str(x) for x in statuses))
        return f"statuses disagree across the {n} passes ({seen}), not aggregated"
    # The same refusal for what the qps column counts. W11's is the whole
    # search on one pass ("") and the append window on another
    # ("write-window"), and a median of the two is neither; `compare.py`
    # and `regression.py` refuse a pair that differs on it, which a fold
    # carrying pass 1's basis over the others' numbers bypassed.
    bases = {r.get("qps_basis") or "" for r in got}
    if len(bases) != 1:
        seen = ", ".join(repr(x) for x in sorted(bases))
        return f"qps_basis disagrees across the {n} passes ({seen}), not aggregated"
    # And for which binary and which harness served each pass. Both are
    # copied from pass 1 by `fold`, so a pass re-run on a rebuilt binary was
    # medianed with the others under pass 1's identity. A commit label
    # alone may move under one binary (`compare.commit_label_only`).
    if (who := _identity_split(got)) is not None:
        return f"{who} differs across the {n} passes, not aggregated"
    return None


def _fold_numbers(wid: str, got: list[dict], merged: dict, notes: list[str]) -> None:
    """The median of every numeric column, and pass 1's of every setting, said
    in `notes` where the passes did not share it."""
    n = len(got)
    # Every numeric column these passes carry, from the passes rather than
    # from a list. `bool` is an `int` subclass and a median of three flags
    # is not a flag, so they stay with the rest of pass 1's description.
    numeric = {k for r in got for k, v in r.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)}
    config = config_numeric(got)
    for key in sorted(numeric - config):
        vals = [r.get(key) for r in got]
        have = [v for v in vals if isinstance(v, (int, float))
                and not isinstance(v, bool)]
        # The column-level form of `_not_foldable`. `_median`
        # drops non-numbers, so a counter the sampler produced in one pass
        # of three was medianed over that single value and published on a
        # row stamped `reps: 3` with nothing to distinguish it from a
        # three-pass median: `qd-dbp100k-perf`'s W8-upload
        # `ctx_switches_voluntary` is a shipped example.
        if len(have) != n:
            merged[key] = None
            notes.append(f"{wid}: {key} measured in {len(have)} of {n} "
                         f"passes, so no median is published for it")
            continue
        merged[key] = _median(vals)
    for key in sorted(numeric & config):
        seen = {v for v in (r.get(key) for r in got) if v is not None}
        if len(seen) > 1:
            notes.append(f"{wid}: {key} differs between passes "
                         f"({sorted(seen)}); pass 1's kept, but a "
                         f"configuration the passes did not share is not one")
    # The same for the settings that are not numbers. `acorn` is the W12
    # rows' recall join key, so a fold of passes with and without ACORN
    # would join one setting's sweep to the median of both searches.
    for key in CONFIG_FLAGS:
        seen_flags = {repr(r.get(key, "absent")) for r in got}
        if len(seen_flags) > 1:
            notes.append(f"{wid}: {key} differs between passes "
                         f"({', '.join(sorted(seen_flags))}); pass 1's kept, but a "
                         f"configuration the passes did not share is not one")


def _fold_latency(wid: str, got: list[dict], merged: dict, notes: list[str]) -> None:
    n = len(got)
    lat = [r.get("latency") or {} for r in got]
    keys = {k for d in lat for k in d}
    if keys:
        # Same rule as the numeric columns above, and for the same reason:
        # `_median` drops non-numbers, so a percentile one pass of three
        # carried was medianed over that single value and published on a
        # row stamped `reps: 3` with nothing to say so. The percentiles
        # feed the comparison tables, so an unmarked pass-1 value there is
        # the same silently-wrong number `_fold_numbers` refuses.
        folded = {}
        for k in sorted(keys):
            have = [d.get(k) for d in lat
                    if isinstance(d.get(k), (int, float))
                    and not isinstance(d.get(k), bool)]
            if len(have) != n:
                folded[k] = None
                notes.append(f"{wid}: latency {k} measured in {len(have)} "
                             f"of {n} passes, so no median is published "
                             f"for it")
                continue
            folded[k] = _median(have)
        merged["latency"] = folded


def _follow_the_median(got: list[dict], merged: dict) -> None:
    """The columns that are about a folded number, so not pass 1's."""
    # A flag *about* a folded number is re-derived from it, by the rule
    # that set it: h-and-m 0929's Qdrant W0-upload kept pass 1's `floored`
    # (3.01 s) beside a folded 4.01 s, and the report daggered a time that
    # was not at bfb's polling floor.
    if "time_to_green_floored" in merged:
        wait = merged.get("index_wait_s")
        merged["time_to_green_floored"] = bfb_output.time_to_green_floored(wait)
    # `notes` describe one pass's numbers, so they come from the pass
    # whose qps is the median: dbpedia 1110's strawmANN W11 kept pass 1's
    # "(112 over the whole search)" beside pass 3's folded 108.
    # The nearest one: with an even number of passes the median is a
    # midpoint no pass read, and an exact match left pass 1's notes.
    med = merged.get("qps")
    src = min((r for r in got if isinstance(r.get("qps"), (int, float))),
              key=lambda r: abs(r["qps"] - med), default=None) if med is not None else None
    if src is not None and "notes" in src:
        merged["notes"] = src["notes"]


def _fold_gate(got: list[dict], merged: dict) -> None:
    # The gate is the *worst* of the passes, not the first one's.
    #
    # Everything else `fold` keeps comes from `got[0]` because it describes the
    # configuration, which the passes share. The gate does not: it is a
    # verdict on the machine at the moment each pass ran. Taking pass 1's
    # propagated its failure to a folded row two thirds of which was
    # measured on a quiet box, and, in the other direction, would have
    # hidden a failure in passes 2 and 3 behind a clean pass 1, which is
    # the dangerous half. `gate_failures` says how many, so a reader is not
    # left reading one bad pass as three.
    gated = any(r.get("session") or r.get("gate") is not None for r in got)
    failed = [i + 1 for i, r in enumerate(got) if gated and r.get("gate") != Gate.passed]
    if failed:
        merged["gate"] = Gate.failed
        merged["gate_failures"] = failed
    elif gated:
        merged["gate"] = Gate.passed


def _fold_spread(wid: str, got: list[dict], merged: dict, notes: list[str]) -> float | None:
    """The passes' spread on the row, returned, and what it is when it is not
    noise."""
    n = len(got)
    s = _rsd([r.get("qps") for r in got])
    if s is not None:
        merged["rep_rsd"] = s
    if (odd := _rep_outlier([r.get("qps") for r in got])) is not None:
        merged["rep_outlier"] = odd
        notes.append(f"{wid}: pass {odd['pass']} read {odd['move']:+.0%} against "
                     f"two passes that agree; one pass set this row's spread, "
                     f"and a band built from it would call a real difference parity"
                     + _paging_note(got) + _counter_note(got, odd["pass"] - 1)
                     + _pass_state_note(got))
    elif (drift := _rep_drift([r.get("qps") for r in got])) is not None:
        merged["rep_drift"] = drift
        notes.append(f"{wid}: qps moved {drift:+.0%} monotonically across the "
                     f"{n} passes; that spread is a trend, not noise, and a "
                     f"band built from it would call a real change parity"
                     + _paging_note(got))
    if (huge := _huge_page_note(wid, got)) is not None:
        notes.append(huge)
    if (mem := _memory_note(wid, got)) is not None:
        notes.append(mem)
    return s


def _by_id(passes: list[list[dict]]) -> dict[str, list[dict]]:
    """Every pass's rows under their id, in the order first seen."""
    by_id: dict[str, list[dict]] = {}
    for rows in passes:
        for r in rows:
            by_id.setdefault(r["id"], []).append(r)
    return by_id


def not_folded(passes: list[list[dict]]) -> dict[str, str]:
    """The rows `fold` leaves out of the folded file, and why.

    `main` records them in the folded `run.json`: nothing in `rows.json` says
    a row is gone, so the tables lost its line and publication went through.
    """
    duplicates = {wid for rows in passes
                  for wid, count in Counter(r["id"] for r in rows).items() if count > 1}
    out = {}
    for wid, got in _by_id(passes).items():
        if wid in duplicates:
            out[wid] = "duplicate measurements in one pass, not aggregated"
        elif (why := _not_foldable(got, len(passes))) is not None:
            out[wid] = why
    return out


def fold(passes: list[list[dict]]) -> tuple[list[dict], dict, list[str]]:
    """`(rows, rsd_by_row, notes)` from one list of rows per pass."""
    out, rsd, notes = [], {}, []
    n = len(passes)
    dropped = not_folded(passes)
    for wid, got in _by_id(passes).items():
        if wid in dropped:
            notes.append(f"{wid}: {dropped[wid]}")
            continue
        merged = dict(got[0])
        _fold_numbers(wid, got, merged, notes)
        _follow_the_median(got, merged)
        _fold_latency(wid, got, merged, notes)
        merged["reps"] = n
        # Said on the row, because a reader looking at one row should not have
        # to find the run-level record to learn it is a median of three.
        dirty = [r for r in got if r.get("foreign")]
        if dirty:
            merged["foreign"] = "; ".join(
                f"pass {i + 1}: {r['foreign']}" for i, r in enumerate(got) if r.get("foreign"))
        _fold_gate(got, merged)
        s = _fold_spread(wid, got, merged, notes)
        # Not into the floor when a pass was contaminated: that spread is
        # interference (`regression.measure_noise` drops such reps), and
        # `widest_per_configuration` hands it to every row of the same
        # invocation, so one dirty W6 widened clean W6-ef128's band to
        # about +-64%. The row still says what its passes read.
        if not dirty and s is not None:
            rsd[wid] = s
        out.append(merged)
    return out, rsd, notes


#: Recall fields medianed across passes. Point estimates only: the interval
#: beside them is handled separately, because a median of three Wilson
#: intervals is not an interval on the median.
RECALL_NUMERIC = ("recall_at_1", "recall_at_10", "recall_at_100",
                  "mean_relative_distance_error", "smoke_qps",
                  "short_lists")

#: `recall.corpus_disagreement`'s counters: a ground-truth or an answer defect,
#: not a measurement. Folded by max, so one pass of three that saw the defect keeps
#: the folded sweep from joining; a median folded it to 0, and `unknown_ids`
#: was pass 1's.
RECALL_DEFECTS = ("impossible_scores", "unknown_ids", "malformed_lists", "excess")


def acorn_applies_to(reps: list[str]) -> bool:
    """`recall.acorn_applies` for a fold's passes, which all measured one engine.
    Any pass the rule holds is enough to hold the fold to it."""
    return any(recall_mod.acorn_applies(r) for r in reps)


def fold_text_recall(dest: Path, reps: list[str], notes: list[str]) -> None:
    """W15's recall for the folded label: each variant's recall@10, nDCG@10
    and MRR@10 medianed over the passes, as `fold_recall` does for the sweeps.

    Exact BM25 should not move between passes; a spread is said in `notes`
    rather than hidden by the median. A variant some pass did not measure is
    left out, so its rows carry no recall rather than one pass's, and passes
    that disagree on the corpus fold to nothing."""
    (dest / recall_mod.TEXT_RECALL_FILE).unlink(missing_ok=True)
    docs = []
    for r in reps:
        try:
            docs.append(json.loads(recall_mod.text_recall_path(r).read_text()))
        except (OSError, json.JSONDecodeError):
            docs.append(None)
    if not any(docs):
        return
    if any(d is None for d in docs) or len({d.get("dataset") for d in docs}) != 1:
        notes.append(f"text recall: present in {sum(d is not None for d in docs)} of "
                     f"{len(reps)} passes or on different corpora, not folded")
        return
    keys = [set(d.get("variants") or {}) for d in docs]
    variants = {}
    for key in sorted(set.union(*keys)):
        if not all(key in k for k in keys):
            notes.append(f"text recall {key}: measured in {sum(key in k for k in keys)} of "
                         f"{len(reps)} passes, not folded")
            continue
        got = [d["variants"][key] for d in docs]
        pt = dict(got[0])
        recalls = [g.get("recall") for g in got]
        pt["recall"] = _median(recalls)
        pt["rep_recall"] = recalls
        if len(set(recalls)) > 1:
            notes.append(f"text recall {key}: recall@10 differs across passes ({recalls})")
        # Ties may come back in either order, so this one can move; the fold
        # kept pass 1's and the spread went unsaid (291, 292, 290 on 1014).
        orders = [g.get("exact_order") for g in got]
        if all(o is not None for o in orders):
            pt["exact_order"] = _median(orders)
            pt["rep_exact_order"] = orders
            if len(set(orders)) > 1:
                notes.append(f"text recall {key}: exact order differs across passes "
                             f"({orders}): ties came back in another order")
        sems = [g.get("semantic") for g in got]
        if all(sems):
            pt["semantic"] = {**sems[0], **{m: _median([x.get(m) for x in sems])
                                            for m in ("ndcg_at_10", "mrr_at_10")}}
            ndcgs = [x.get("ndcg_at_10") for x in sems]
            if len(set(ndcgs)) > 1:
                notes.append(f"text recall {key}: nDCG@10 differs across passes ({ndcgs})")
        variants[key] = pt
    out = dest / recall_mod.TEXT_RECALL_FILE
    out.write_text(json.dumps({**docs[0], "variants": variants}, indent=2) + "\n")


def fold_recall(dest: Path, reps: list[str], notes: list[str]) -> None:
    """Median the recall sweeps too, and widen their intervals to the spread.

    The fold used to copy pass 1's `recall.*.json` verbatim while `rows.json`
    carried the median qps of three. The matched-recall table joins the two on
    `ef`, so it was pairing one build's recall with three builds' throughput,
    and on strawmANN those are not interchangeable. Two passes of the same
    collection, same parameters, same host, measured: recall@10 at
    `ef` 512 of 0.99957 and 0.99678, and mean relative distance error of
    8.61e-06 and 3.83e-04, a factor of 44. The parallel builder's insertion
    order is not deterministic, and at the top of the frontier the spread
    between two of its graphs is wider than the distance between the two
    engines.

    So: median the point estimates, per `ef`, per sweep file, §7.4's "median
    of medians" applied to the half of the measurement it had not reached. And
    take the interval as the *union* of the passes' own 95% intervals, which is
    conservative and, unlike a median of three intervals, cannot report a band
    narrower than the values it was computed from. `rep_spread` records the
    observed range so a reader can see the build variance rather than infer it.

    A sweep file present in some passes and not others is medianed over the
    passes that have it, and said so in `notes`: a missing sweep is a sweep
    that did not run, not a zero.
    """
    # An earlier fold's: one this fold does not rewrite describes other passes.
    for old in dest.glob("recall.*.json"):
        old.unlink()
    names = sorted({f.name for r in reps
                    for f in (ROOT / "bench/results" / r).glob("recall.*.json")
                    if not f.name.endswith(".mismatch.json")})
    for name in names:
        docs, from_reps = [], []
        for r in reps:
            f = ROOT / "bench/results" / r / name
            if not f.exists():
                continue
            try:
                docs.append(json.loads(f.read_text()))
                from_reps.append(r)
            except (OSError, json.JSONDecodeError):
                continue
        if not docs:
            continue
        if len(docs) < len(reps):
            notes.append(f"{name}: present in {len(docs)} of {len(reps)} passes, "
                         f"medianed over those ({', '.join(from_reps)})")
        # A join key the passes did not share leaves no search for the median
        # to describe: one pass swept without ACORN (0.09 at `ef` 32 on laion)
        # and two with it (0.96) would fold to 0.96 under pass 1's "no ACORN".
        acorns = {bool(d.get("acorn")) for d in docs}
        if len(acorns) > 1 and acorn_applies_to(from_reps):
            which = ", ".join(f"{r} {'on' if d.get('acorn') else 'off'}"
                              for r, d in zip(from_reps, docs, strict=True))
            notes.append(f"{name}: the passes swept with and without ACORN "
                         f"({which}), so no folded sweep is written")
            continue
        merged = dict(docs[0])
        # Not pass 1's: the points below are the passes' medians, and the copy
        # still introduced itself as `-rep1` (1102).
        merged["label"] = dest.name
        merged["folded_from"] = from_reps
        by_ef: dict[object, list[dict]] = {}
        for d in docs:
            for pt in d.get("points") or []:
                by_ef.setdefault(pt.get("ef"), []).append(pt)
        points = []
        for ef in dict.fromkeys(pt.get("ef") for d in docs
                                for pt in d.get("points") or []):
            group = by_ef[ef]
            pt = dict(group[0])
            for key in RECALL_NUMERIC:
                vals = [g.get(key) for g in group]
                if any(isinstance(v, (int, float)) for v in vals):
                    pt[key] = _median(vals)
            for key in RECALL_DEFECTS:
                vals = [v for g in group if isinstance(v := g.get(key), (int, float))]
                if vals:
                    pt[key] = max(vals)
            # The matched-point count differs per build (bfb draws the keyword
            # payloads unseeded), so a folded sweep carries the range, not pass
            # 1's count quoted as if it were the three.
            counts = sorted({g["n_matching"] for g in group
                             if isinstance(g.get("n_matching"), int)})
            if len(counts) > 1:
                pt["n_matching_range"] = [counts[0], counts[-1]]
            los = [g.get("recall_at_10_ci95_low") for g in group]
            his = [g.get("recall_at_10_ci95_high") for g in group]
            los = [v for v in los if isinstance(v, (int, float))]
            his = [v for v in his if isinstance(v, (int, float))]
            if los and his:
                pt["recall_at_10_ci95_low"] = min(los)
                pt["recall_at_10_ci95_high"] = max(his)
            r10 = [g.get("recall_at_10") for g in group
                   if isinstance(g.get("recall_at_10"), (int, float))]
            pt["reps"] = len(group)
            if len(r10) > 1:
                #: The build variance itself, not folded away. This is the
                #: number that says whether a matched-recall ratio at the top
                #: of the frontier is a property of the engine or of the graph
                #: that run happened to build.
                pt["rep_spread"] = max(r10) - min(r10)
                pt["rep_values"] = r10
            points.append(pt)
        merged["points"] = points
        merged["reps"] = len(docs)
        merged["rep_labels"] = from_reps
        (dest / name).write_text(json.dumps(merged, indent=2) + "\n")


def main(argv: list[str]) -> int:
    # argparse, like the rest of the harness. `aggregate.py` and `compare.py`
    # were the last two reading `argv` by index.
    ap = argparse.ArgumentParser(
        prog="aggregate.py", description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", help="the folded label the report reads")
    ap.add_argument("reps", nargs="+", metavar="REP",
                    help="the per-pass labels `fullrun.py --reps N` wrote")
    try:
        args = ap.parse_args(argv[1:])
    except SystemExit as e:
        return int(e.code or 0)
    label, reps = args.label, args.reps
    root = ROOT / "bench/results"
    if len({(root / name).resolve() for name in [label, *reps]}) != len(reps) + 1:
        print("the destination and all repetitions must be distinct", file=sys.stderr)
        return 1
    passes = [load_rows(r) for r in reps]
    missing = [r for r, rows in zip(reps, passes, strict=True) if not rows]
    if missing:
        print(f"no rows.json for {', '.join(missing)}", file=sys.stderr)
        return 1

    # The folded run inherits pass one's metadata. Only copy fields that
    # describe all the passes, including those without a per-row stamp.
    metadata = [results_io.read_json(root / rep / "run.json") for rep in reps]
    for key in ("env_hash", "session", "dataset", "engine_comm"):
        if any(m.get(key) != metadata[0].get(key) for m in metadata[1:]):
            print(f"{key} differs across repetitions", file=sys.stderr)
            return 1

    rows, rsd, notes = fold(passes)
    dest = ROOT / "bench/results" / label
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")

    # The run-level record comes from the first pass, plus what makes this
    # label a fold rather than a pass. Copied rather than regenerated: it
    # describes engines and a host that are no longer running.
    src = ROOT / "bench/results" / reps[0]
    for name in ("run.json", "env.txt", "conformance.json", "collections.json"):
        f = src / name
        if not f.exists():
            continue
        if name == "run.json":
            meta = json.loads(f.read_text())
            meta["reps"] = len(reps)
            meta["rep_labels"] = reps
            # The copy kept pass 1's `label` and `started`, so the folded
            # record introduced itself as `-rep1` and the report's "measured"
            # window covered a third of the run. One entry per pass: when it
            # started and when its last row did.
            meta["label"] = label
            meta["passes"] = pass_spans(reps, passes)
            meta["not_folded"] = not_folded(passes)
            (dest / name).write_text(json.dumps(meta, indent=2) + "\n")
        elif name == "collections.json":
            # One pass's readback, which is what it stays: the engines that
            # answered are gone and the passes' graphs differ. It is labelled
            # as the fold's and says which pass it was, rather than reading
            # `-rep1` under the folded label (1102).
            doc = json.loads(f.read_text())
            if isinstance(doc, dict):
                doc["label"] = label
                doc["readback_of"] = reps[0]
            (dest / name).write_text(json.dumps(doc, indent=2) + "\n")
        else:
            (dest / name).write_text(f.read_text())
    fold_recall(dest, reps, notes)
    fold_text_recall(dest, reps, notes)

    # The spread measured here, in the shape `regression.py` and `report.py`
    # already read, so a run that repeats itself stops borrowing a floor from
    # another binary in another session.
    (dest / "noise.json").unlink(missing_ok=True)
    if rsd:
        # Stamped, like `regression.py --measure-noise` writes it. Without
        # `harness_hash` a floor cannot say which configuration's spread it is,
        # and `report.noise_provenance` falls to its "carries no harness stamp"
        # branch, the generic caveat instead of the specific one, which is the
        # gap the floor had until it was re-derived.
        stamps = {stamp_hash_of(ROOT / "bench/results" / r) for r in reps}
        stamped = stamps - {None}
        # `load_rows` here returns a list, not the id-keyed dict
        # `regression.load_rows` returns. Two functions, one name, two shapes.
        when = [w for r in reps for w in
                (x.get("when", "")[:10] for x in load_rows(r)) if w]
        (dest / "noise.json").write_text(json.dumps({
            "rsd": rsd,
            "reps": {k: len(reps) for k in rsd},
            "source": f"{label}: median of {len(reps)} interleaved passes "
                      f"({', '.join(reps)})",
            "discarded": [],
            "harness_hash": (stamped.pop() if len(stamped) == 1 and not (stamps - stamped)
                             else MIXED_STAMP if len(stamps) > 1 else None),
            "n_dirs": len(reps),
            "measured_on": max(when) if when else None,
            # Which dataset's spread this is. A floor is measured on one corpus
            # at one dimension, and run-to-run spread is not portable across
            # either: the sift1m floor (d=128) was the only one that
            # existed, so dbpedia-openai-100K rows at 0.94x, 1.00x and 1.01x
            # were reported against a band measured on a different dataset, or
            # silently against none. Unstamped floors stay usable and are
            # labelled; a floor stamped with *another* dataset is refused.
            "dataset": (json.loads((src / "run.json").read_text())
                        .get("dataset", {}).get("name")
                        if (src / "run.json").exists() else None),
            # Which machine's spread this is, on the same argument as
            # `dataset` above and for the same kind of mistake. SMT on or off
            # is in this hash, and it moved Qdrant's saturating row by 30%
            # while leaving strawmANN's alone, so a floor measured under one
            # is not a floor under the other (findings 46).
            "env_hash": (json.loads((src / "run.json").read_text())
                         .get("env_hash")
                         if (src / "run.json").exists() else None),
        }, indent=2) + "\n")

    print(f"{label}: {len(rows)} row(s) from {len(reps)} passes; "
          f"{len(rsd)} carry a measured spread")
    for n in notes:
        print(f"  !! {n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
