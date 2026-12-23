"""The wall-clock estimate a full run prints before the gate, priced from
the arms already measured on the same corpus.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence

import gate
from run_common import RESULTS

import workloads


def iso(stamp: str) -> dt.datetime:
    """A `when` stamp as a datetime. They are written `...Z`, which
    `fromisoformat` only learned in 3.11 and which reads clearer named."""
    return dt.datetime.fromisoformat(stamp)


def planned_rows(features_only: bool = False) -> list[str] | None:
    """The rows a pass will make, which `estimated_minutes` prices. None prices
    each basis arm as it ran."""
    if features_only:
        return [r for group, _ in workloads.feature_groups() for r in group]
    return [w.id for w in workloads.table()]


#: The two arms of a pass, as `run.json` and `fullrun --skip` name them.
ENGINES = ("strawmann", "qdrant")


def estimated_minutes(dataset: str, reps: int, features_only: bool = False,
                      measured: Sequence[str] = ENGINES) -> tuple[float, str] | None:
    """Minutes of measurement passes over the `measured` engines, from the arms
    already run on this corpus.

    Printed before the run, not discovered during it:'s
    dbpedia-openai-1m run held the machine all night and nothing said so first.

    **Passes only.** The §8 differ and the render come after and are not in the
    figure, because nothing on disk records how long either took. The caller
    states that tail in words rather than pricing it with a constant nobody
    measured.

    Measured per engine, not pooled: the heaviest arm's row time (a pass is one
    arm of each, and Qdrant's dbpedia arm is 79 minutes of rows against
    strawmANN's 52), times that engine's smallest observed overhead ratio. Arms
    group by the engine `run.json` names, so `qd-sift-perf` and `qdrant` are both
    Qdrant.

    Folded labels count, and on a pruned machine they are all there is. Their
    row times are the per-row medians, which is one pass's worth; their wall
    clocks come from `run.json`'s `passes` rather than from the rows' own `when`
    stamps, for the reason given below.

    An engine's arms measured under today's harness stamp are the basis when
    there are any, and every arm otherwise: the heaviest arm ever run priced
    dbpedia 0930 from 0924 (9.4 h against 7 h 19 min) and sift1m's 46 minutes
    long, long after the harness that made those arms slow had changed. Among
    arms under other stamps the *newest* is the basis, not the heaviest: with
    no arm on today's stamp, dbpedia 1110 was priced from 0924 again (12.2 h
    against 10 h 37 min).
    """
    # engine -> (rank, priced row seconds, label, overhead ratios). The rank
    # is the arm's row time on today's stamp, its first row's start otherwise.
    per_engine: dict[str, tuple[tuple, float, str, list[float]]] = {}
    current: dict[str, tuple[tuple, float, str, list[float]]] = {}
    try:
        today = workloads.stamp_hash(workloads.harness_stamp())
    except Exception:  # noqa: BLE001  (an estimate never fails a run)
        today = None
    table_ids = planned_rows(features_only)
    for d in sorted(RESULTS.glob("*/rows.json")):
        try:
            meta = json.loads((d.parent / "run.json").read_text())
            if (meta.get("dataset") or {}).get("name") != dataset:
                continue
            rows = json.loads(d.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        engine = next((e for e in ENGINES if e in meta), None)
        if engine is None:
            continue

        def secs(r):
            # A mixed row lasts as long as its writer, not its search: laion
            # 0928's W11 searched for 10.9 s beside a 66.7 s append, and the
            # estimate, priced on the search, ended 11 minutes early.
            return max(r.get("wall_s") or r.get("seconds") or 0, r.get("background_s") or 0)

        row_s = sum(secs(r) for r in rows)
        stamped = sorted((r for r in rows if r.get("when")), key=lambda r: r["when"])
        if not row_s or len(stamped) < 2:
            continue
        # `when` is stamped when a row *starts*, so the span between the first
        # and last stamp is short by the last row -- which on this harness is a
        # sat-ladder rung, not a cheap one.
        last = secs(stamped[-1])
        if meta.get("rep_labels"):
            # A folded label is a basis too. `aggregate.py` folds the median per
            # row, so `row_s` is still one pass's row time -- but the `when`
            # stamps beside it are not one pass's, because each came from
            # whichever pass won that row's median, and the span across them is
            # therefore nobody's wall clock. `passes` holds the real ones, one
            # per pass, which is what it is written for.
            #
            # Skipping folded labels cost every estimate on this machine, for
            # every corpus: `prunable` removes the unfolded rep labels once they
            # are folded, so after the first prune the folded label is the only
            # record left that has measured the corpus at all, and this function
            # answered `unknown` in front of a nine-hour run.
            # `ended` where the fold recorded it: the pass's work after its
            # last row starts (recall, text relevance, readback) is in it.
            spans = [(iso(p["ended"]) - iso(p["started"])).total_seconds()
                     if p.get("ended") else
                     (iso(p["last_row"]) - iso(p["started"])).total_seconds() + last
                     for p in meta.get("passes") or []
                     if p.get("started") and (p.get("ended") or p.get("last_row"))]
            if not spans:
                # Folded before `passes` was recorded, or by a pass whose own
                # `started` was missing: no span, so no ratio to contribute.
                continue
        else:
            spans = [(iso(stamped[-1]["when"]) - iso(stamped[0]["when"])).total_seconds()
                     + last]
        # A span shorter than the rows it contains is not describing this pass --
        # rows copied between labels, or a hand-edited stamp. Dropped per span
        # rather than per label, so one bad pass does not cost the other two.
        spans = [s for s in spans if s >= row_s]
        if not spans:
            continue
        same_stamp = today is not None and any(r.get("harness_hash") == today for r in rows)
        pool = current if same_stamp else per_engine
        best, heaviest, label, ratios = pool.get(engine, ((), 0.0, "", []))
        ratios.extend(s / row_s for s in spans)
        # The rows *this* run will make, priced from that arm. The table grew
        # from 32 to 43 rows between rel-0903 and perf-0924 and the estimate,
        # priced on the old arm's rows alone, came out three hours short
        # (findings 10). A row the basis never ran costs its mean row; a row it
        # ran that the table has since dropped costs nothing.
        by_id = {r["id"]: secs(r) for r in rows if r.get("id")}
        mean = row_s / max(len(by_id), 1)
        priced = row_s if table_ids is None else sum(by_id.get(i, mean) for i in table_ids)
        # A complete arm before a partial one, however new: dbpedia 1130 was
        # priced from the refused 1118 night's strawmANN pass, 41 of 55 rows,
        # and its passes ran 2 hours past the estimate.
        complete = table_ids is None or \
            len(by_id.keys() & set(table_ids)) >= 0.9 * len(table_ids)
        rank = (complete, priced) if same_stamp else (complete, stamped[0]["when"], priced)
        if rank > best:
            best, heaviest, label = rank, priced, d.parent.name
        pool[engine] = (best, heaviest, label, ratios)
    per_engine.update(current)
    if not per_engine:
        return None

    cost = {engine: (rows_s * min(ratios), label)
            for engine, (_, rows_s, label, ratios) in per_engine.items()}
    # An engine that has never run here: the best guess is that it costs what
    # the other does.
    arms = [cost.get(engine) or next(iter(cost.values())) for engine in measured]
    basis = ", ".join(label for _, label in sorted(set(arms), reverse=True))
    return reps * sum(a for a, _ in arms) / 60, basis


def settle_clause(settles: int) -> str:
    """The estimate's word on settle waits. They are in the figure: it is
    priced from the basis passes' own spans, settles included. laion 1130 read
    "not in the figure above" over passes that had settled for 38 minutes."""
    return (f"the basis passes' own settle waits are in that figure; a host slower "
            f"to settle can add up to {settles * gate.SETTLE_TIMEOUT_S // 60} min more "
            f"({settles} x <= {gate.SETTLE_TIMEOUT_S}s)")
