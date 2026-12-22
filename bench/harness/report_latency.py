#!/usr/bin/env python3
"""The latency tables, closed and open loop, and the open-loop banners that
say when a percentile measures the load generator rather than the engine.
"""

from __future__ import annotations

import html

import compare_markdown
import workloads
from report_counters import _engine_grouped
from report_data import Run, measured_row
from row_lookup import UPLOAD_ROWS, describe

#: Percentiles the latency table shows, and the field they are stored under.
LAT_COLS = [("p50", "p50_us"), ("p95", "p95_us"), ("p99", "p99_us"),
            ("p99.9", "p999_us"), ("max", "max_us")]


def _us(v: float | None) -> str:
    return '<span class="muted">-</span>' if v is None else compare_markdown.fmt_us(v)


#: The gap must fall to at most this fraction of itself across the ladder.
#: findings 32 measured a fall to 24%; a generator that is merely noisy drifts
#: by a percent or two, which is what fired this banner falsely.
OMISSION_FALL = 0.5
#: ...and must be at least this share of the client-side p50 to be capable of
#: distorting it. 0.1 ms of lag under a 0.9 ms latency is not the story.
OMISSION_SHARE = 0.25


def _ms(v: float) -> str:
    """A millisecond figure that never rounds its own evidence to zero.

    The banner below quotes two of these as proof that one is much smaller
    than the other, so a fixed `.0f` turned "0.106 against 0.104" into "0
    against 0" — a sentence arguing with itself.
    """
    if v >= 10:
        return f"{v:,.0f} ms"
    if v >= 1:
        return f"{v:.1f} ms"
    return f"{v:.3f} ms"


def open_loop_is_instrument_limited(runs: list[Run]) -> str:
    """Evidence, from these rows, that the open-loop latency is not the engine's.

    findings 32: bfb at the pinned commit charges each request the wait between
    the slot its rate limiter planned and the moment it was sent, so an open-loop
    row's client latency is a property of the generator. The signature is an
    unaccounted gap that *falls* as the offered rate rises — 1,404 ms at 2,000/s
    down to 340 ms at 20,000/s — which no queueing model produces.

    Reported from the rows rather than asserted, so it stops printing once the
    generator is fixed. `""` with fewer than two arms, or when the gap grows with
    load like a real queue.

    The gap must collapse, not drift: a fall from 0.106 ms to 0.104 ms across the
    ladder is a flat tenth of a millisecond against a 0.9 ms server latency and
    distorts nothing, but printed as "0 ms against 0 ms" it told the reader good
    rows were worthless. Hence both an absolute floor and a ratio.
    """
    pts = []
    for run in runs:
        for r in run.rows:
            lat = r.get("latency") or {}
            c, srv = lat.get("client_p50_us"), lat.get("server_p50_us")
            if r.get("rps_target") and c is not None and srv is not None:
                pts.append((run.label, r["id"], r["rps_target"], (c - srv) / 1000,
                            c / 1000))
    if len(pts) < 2:
        return ""
    worst = []
    # Sorted, not a bare set: set iteration over strings depends on the hash
    # seed, so two renders of one result set could order the labels in this
    # sentence differently. A report that is not reproducible byte for byte
    # cannot be diffed against the last one.
    for label in sorted({p[0] for p in pts}):
        arms = sorted((p for p in pts if p[0] == label), key=lambda p: p[2])
        if len(arms) < 2:
            continue
        lo, hi = arms[0], arms[-1]
        collapsed = lo[3] > 0 and hi[3] <= lo[3] * OMISSION_FALL
        material = lo[4] > 0 and lo[3] >= lo[4] * OMISSION_SHARE
        if collapsed and material:
            worst.append((label, lo, hi))
    if not worst:
        return ""
    detail = "; ".join(
        f"{label} {_ms(lo[3])} unaccounted at {lo[2]:,}/s against "
        f"{_ms(hi[3])} at {hi[2]:,}/s"
        for label, lo, hi in worst)
    return (f"<b>These are not latency measurements.</b> The time the client saw "
            f"beyond what the server reported gets <em>smaller</em> as the offered "
            f"rate gets larger ({detail}), and no queue behaves that way. It is the "
            f"lag between the slot bfb's rate limiter planned for a request and the "
            f"moment it sent one, charged to the request (findings 32). §7.4 reserves "
            f"<code>--rps</code> for latency claims, so until the generator timestamps "
            f"at send there is no usable latency comparison here: the closed-loop "
            f"rows understate the tail by construction and these do not measure the "
            f"engine at all.")


def open_loop_mismatch(runs: list[Run]) -> str:
    """Why two open-loop rows may not be read side by side, or "".

    §4 sets the fixed-rate arms at a fraction of *measured* saturation. Taken
    per engine that is two different offered loads, and `docs/workloads.md` is
    explicit that "comparing p99s taken at each engine's own saturation point
    compares two different offered loads" — which is the error the old
    constant rates existed to avoid, and which reintroducing the fractions
    naively would bring back. `workloads.py --rps-reference <qps>` pins one
    saturation for both arms; a run that used it says `pinned` and the rows are
    comparable. A run that did not says `own`, and this sentence goes above the
    table.
    """
    if len(runs) != 2:
        return ""
    srcs, rates = set(), set()
    for run in runs:
        for r in run.rows:
            if r.get("rps_target"):
                srcs.add(r.get("rps_reference_source") or "own")
                rates.add((r["id"], r["rps_target"]))
    if not srcs or srcs == {"pinned"}:
        return ""
    by_id: dict[str, set] = {}
    for wid, rate in rates:
        by_id.setdefault(wid, set()).add(rate)
    differing = sorted(w for w, v in by_id.items() if len(v) > 1)
    if not differing:
        return ""
    return ("The open-loop rows were offered different rates on the two engines "
            f"({', '.join(differing)}): each is a fraction of its own engine's measured "
            "saturation, so the two columns are the same fraction of capacity and not "
            "the same load. Read the fraction across, never the percentiles. Pin one "
            "reference with <code>workloads.py run … --rps-reference &lt;qps&gt;</code> "
            "(the slower engine's saturation) to make them comparable.")


def latency_table(runs: list[Run], which: str = "client") -> str:
    """Per-row latency percentiles, which the report previously showed for W4 only.

    Client-side round trip by default; the server's own timing is one column
    away in the same JSON and the difference between them is the transport and
    the queue.

    The `load mode` column is here rather than implied by the row id because
    §7.4's rule depends on it: a closed-loop p99 is not a latency result, since
    a stalled server stops receiving requests and the tail it never served does
    not appear in the sample.
    """
    ids = list(dict.fromkeys(r["id"] for run in runs for r in run.rows))
    body = []
    for wid in ids:
        if wid in UPLOAD_ROWS:
            continue
        cells, any_value = [], False
        mode = ""
        for run in runs:
            row = measured_row(run, wid)
            lat = row.get("latency") or {}
            mode = mode or row.get("load_mode", "")
            for _, key in LAT_COLS:
                v = lat.get(f"{which}_{key}")
                any_value = any_value or v is not None
                cells.append(f'<td class="num">{_us(v)}</td>')
        if not any_value:
            continue
        # Neutral, not `bad`. §7.4's point is that a closed-loop tail is
        # understated and an open-loop one may be quoted, so `open loop` earns
        # the positive colour. But `closed loop` is a standing property of
        # seventeen of nineteen rows, and painting the majority of a table in
        # the error colour spends it on a label rather than on a problem: the
        # sift1m report carried twenty red pills, three of which meant
        # something. The lede above the table says what a closed loop costs.
        # `workloads.LoadMode`, not the strings it spells. The enum has existed
        # since the field did and this was the one consumer still comparing
        # literals, so a rename there would have left these silently matching
        # nothing and every pill blank. Only the exception is marked: a
        # `closed loop` pill on every other row said it forty times, and the
        # lede says it once.
        pill = ('<span class="pill ok">open loop</span>'
                if mode == workloads.LoadMode.open_loop else "")
        # A client p50 far above the server's means the row is measuring the
        # load generator. Only flagged on the *open-loop* rows: a closed loop
        # is supposed to queue, that is what `-p 64` asks for, and W4's 8x gap
        # is the queue working as designed. An open-loop row at a few percent
        # of saturation has no such excuse.
        gap = ""
        if mode == workloads.LoadMode.open_loop:
            for run in runs:
                lat = (run.by_id().get(wid, {}).get("latency") or {})
                c, srv = lat.get("client_p50_us"), lat.get("server_p50_us")
                # The absolute gap, not the ratio: see `compare.py`. A ratio
                # whose denominator is the engine's own speed rewards a slow
                # engine with a calmer-looking flag. Each engine's own pill,
                # named: one unnamed pill said only that some arm had a gap.
                if c and srv and srv > 0 and c / srv >= 5:
                    gap += (f'<span class="pill bad">{html.escape(run.label)}: '
                            f'{(c - srv) / 1000:,.1f} ms not server time</span>')
        body.append(f'<tr><td class="wid">{wid}</td>'
                    f'<td class="desc">{describe(wid)} {pill} {gap}</td>'
                    f'{"".join(cells)}</tr>')
    if not body:
        return ""

    head = "<th>workload</th><th>description</th>"
    for run in runs:
        head += "".join(f'<th class="num">{run.label} {name}</th>' for name, _ in LAT_COLS)
    return (_open_loop_banners(runs)
            + f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _open_loop_banners(runs: list[Run]) -> str:
    """What both latency tables say above themselves about the open-loop rows:
    the instrument limit first, then the offered-rate mismatch."""
    warn = ""
    if mismatch := open_loop_mismatch(runs):
        warn = f'<div class="banner soft"><b>Not compared.</b> {mismatch}</div>'
    if instrument := open_loop_is_instrument_limited(runs):
        warn = f'<div class="banner">{instrument}</div>' + warn
    return warn


#: The summary latency table's percentiles. p95 sits between two columns a
#: reader already has, and `max` is one request.
COMPACT_LAT_COLS = [("p50", "p50_us"), ("p99", "p99_us"), ("p99.9", "p999_us")]

#: Closed-loop rows the summary latency table keeps beside the open-loop ones:
#: one client at a time (W3) has no queue to understate, and W5 is the batched
#: request. The rest of the closed-loop rows are in the full table.
COMPACT_LAT_CLOSED = ("W3", "W5")


def compact_latency_table(runs: list[Run]) -> str:
    """Latency where it can be quoted: the open-loop rows, plus W3 and W5.

    A closed-loop p99 understates the tail (a stalled server stops receiving
    requests), so of the full table's thirty-odd rows only the fixed-rate ones
    carry a latency claim. Three percentiles, each engine's once over its
    columns, and the same banners the full table raises.
    """
    ids = list(dict.fromkeys(r["id"] for run in runs for r in run.rows))
    mode = {r["id"]: r.get("load_mode") for run in runs for r in run.rows}
    keep = ([w for w in ids if w in COMPACT_LAT_CLOSED[:1]]
            + [w for w in ids if mode.get(w) == workloads.LoadMode.open_loop]
            + [w for w in ids if w in COMPACT_LAT_CLOSED[1:]])
    body = []
    for wid in keep:
        cells, any_value = [], False
        for run in runs:
            lat = measured_row(run, wid).get("latency") or {}
            for i, (_, key) in enumerate(COMPACT_LAT_COLS):
                v = lat.get(f"client_{key}")
                any_value = any_value or v is not None
                cells.append(f'<td class="num{" grp" if i == 0 else ""}">{_us(v)}</td>')
        if any_value:
            body.append(f'<tr><td class="wid">{wid} <span class="desc">{describe(wid)}'
                        f'</span></td>{"".join(cells)}</tr>')
    if not body:
        return ""
    return _open_loop_banners(runs) + _engine_grouped(runs, [n for n, _ in COMPACT_LAT_COLS], body)
