"""Matched recall analysis tables and per-row verdicts."""
from __future__ import annotations

import html

import recall as recall_mod
from compare_ratio import ComparisonStatus
from report_data import (
    Run,
    frontier_points,
    matched_ratios,
    matched_recall_caveat,
    matched_recall_refusal,
    pair_rows,
    ratio_value,
)


def matched_count(pt: dict) -> str | None:
    """A sweep point's matched-point count, as the range across its builds when
    a folded point carries one (`aggregate.fold_recall`)."""
    rng = pt.get("n_matching_range")
    if rng and rng[0] != rng[1]:
        return f"{rng[0]:,} to {rng[1]:,} across {pt.get('reps') or 'its'} builds"
    n = pt.get("n_matching")
    return f"{n:,}" if isinstance(n, int) else None


def joined_verdicts(runs: list[Run]) -> dict[str, str | None]:
    """`{row id: refusal, or None where compared}` for every row
    `compare.joined` pairs. A row the join does not pair is absent, which is
    neither: the filtered note says so rather than calling it compared."""
    if len(runs) != 2:
        return {}
    out: dict[str, str | None] = {}
    for jr in pair_rows(runs):
        # Parity is a comparison with a verdict, not a refusal: hatching it
        # drew rows the table compares as rows it declines to.
        refusal = None
        if ratio_value(jr.ratio) is None and jr.ratio != ComparisonStatus.parity:
            refusal = (jr.refusal or "; ".join(n.text for n in jr.notes)
                       or "not comparable")
        out[jr.id] = refusal
    return out


def recall_for(run: Run, collection: str) -> dict:
    """The sweep for one collection of one run.

    `run.recall` is `bench2`'s, loaded eagerly because the frontier needs it;
    the quantized collections are read on demand and are simply absent on a run
    that predates `recall.py`.
    """
    if collection == "bench2":
        return run.recall
    dataset = (run.meta.get("dataset") or {}).get("name") or "sift1m"
    return recall_mod.load_recall_json(run.label, dataset, collection)

def _matched_class(r: dict) -> str:
    """Grey where the ratio's range over the recall CI crosses 1: the
    direction is not established, so it is coloured as neither."""
    if r["band"] and r["band"][0] <= 1 <= r["band"][1]:
        return "muted"
    return "up" if r["ratio"] >= 1 else "down"


def matched_recall_table(runs: list[Run]) -> str:
    """The comparison at equal recall, which is the only fair one.

    `ef` is not comparable between these engines (Qdrant searches it per
    segment, capped at 8; strawmANN searches one graph once), so a row-by-row
    table at equal `ef` cannot settle anything. This can: at each recall one
    engine actually reached, what did the other serve?
    """
    have = [r for r in runs if r.recall.get("points")]
    if len(have) != 2:
        return ""
    refusal = matched_recall_refusal(runs) if len(runs) == 2 else ""
    if refusal:
        return (f'<div class="banner"><b>No matched-recall ratio is available.</b> '
                f'{html.escape(refusal)}</div>')
    a, b = have
    pa, pb = frontier_points(a, bfb_only=True), frontier_points(b, bfb_only=True)
    if not pa or not pb:
        return ""
    # Shown under a banner rather than withheld when only T3 failed; empty on a
    # licensed pair, which is most of them.
    caveat = matched_recall_caveat(runs)
    head = (f'<div class="banner soft">{html.escape(caveat)}</div>' if caveat else "")
    return (head + _matched_table(a, b, pa, pb)
            + sq8_matched_recall_table(runs)
            + filtered_matched_recall_table(runs))


def filtered_matched_recall_table(runs: list[Run]) -> str:
    """The same comparison under a 10% payload filter, which had a dash.

    `W12-sel10` measures throughput at one `ef`, so `matched_ratios` had
    nothing to interpolate and §7.4's refusal read as a near-miss on the recall
    band: strawmANN 1.0000 against Qdrant 0.9900, 0.0100 apart. The comparison
    was not refused for being close, it was never attempted, and the frontier
    it hid runs the other way — strawmANN's filtered throughput is flat across
    `ef` while Qdrant's falls by a factor of five, so the gap narrows as the
    recall bar rises and the published `ef=128` point is near strawmANN's worst
    (findings 48).

    `W12-sel10-ef*` supplies the throughput half, and this is the same table
    over it. Empty until a run carries those rows, which is every run before
    2026-09-09.
    """
    have = [r for r in runs if r.recall.get("points")]
    # The ladder's own refusals, not W10's — the same argument
    # `sq8_matched_recall_table` makes: a contaminated `W12-sel10-ef256` must
    # not reach a published filtered ratio because W10's rows were clean.
    if len(have) != 2 or matched_recall_refusal(runs, "W12-sel10-ef"):
        return ""
    a, b = have
    grade = "sel10"
    pts, docs = [], []
    for run in (a, b):
        ds = (run.meta.get("dataset") or {}).get("name") or "sift1m"
        # The ladder's own ACORN, which every rung sends alike; None on rows
        # recorded before they carried it, and the join falls back to the stamp.
        # Rungs that disagree describe two searches, and no one sweep speaks
        # for both, so there is no table rather than one setting's recall
        # under the other's throughput.
        acorns = {r.get("acorn") for r in run.rows
                  if str(r.get("id", "")).startswith(f"W12-{grade}-ef")}
        if len(acorns) > 1:
            return ""
        acorn = acorns.pop() if acorns else None
        # The graded sweep, by grade: an unfiltered sweep of `bench12` is not
        # written and would answer a different question if it were.
        doc = recall_mod.load_recall_json(run.label, ds, "bench12",
                                          grade=grade, acorn=acorn) or {}
        docs.append(doc)
        # No graded sweep, no table: an empty document made `frontier_points`
        # fall back to the run's unfiltered bench2 recall and pair it with the
        # filtered throughput, with nothing on the page to say so.
        pts.append(frontier_points(run, bfb_only=True, prefix=f"W12-{grade}",
                                   collection="bench12", recall_doc=doc) if doc else [])
    if not pts[0] or not pts[1]:
        return ""
    inner = _matched_table(a, b, pts[0], pts[1], sweep="W12-sel10",
                           caveat=False)
    if not inner:
        return ""
    # Each engine's own count: bfb draws the keyword payloads unseeded at
    # every upload, so the two matching sets differ, and one number was one
    # engine's first pass.
    def n_of(doc: dict, p: list) -> str | None:
        pt = (p[0] or {}) if (p[0] or {}).get("n_matching") else (
            (doc.get("points") or [{}])[0])
        return matched_count(pt)
    na, nb = n_of(docs[0], pts[0]), n_of(docs[1], pts[1])
    if na and nb and na != nb:
        matched = (f" over the points the condition matched, {na} in {a.label} "
                   f"and {nb} in {b.label} (bfb draws the keyword payloads "
                   f"unseeded at each upload)")
    else:
        matched = f" over the {na or nb} points the condition matched" if na or nb else ""
    # What the per-row table did with `W12-sel10`, read from it rather than
    # assumed: sift1m 1007's page said the row was refused a ratio while the
    # table above it printed 2.25x.
    # Absent from the join is neither: a run with the ladder and no plain row,
    # or a row the fold left out, has nothing in that table to describe.
    verdicts = joined_verdicts([a, b])
    refusal = verdicts.get("W12-sel10")
    if "W12-sel10" not in verdicts:
        row = ('. The per-row table has no <code>W12-sel10</code> row for this '
               'pair; held at equal recall, the comparison exists at every '
               'recall both engines reach.')
    elif refusal:
        row = ('. The per-row table refuses <code>W12-sel10</code> a ratio at the '
               'one <code>ef</code> it measures (' + html.escape(refusal) + '); '
               'held at equal recall instead, the comparison exists at every '
               'recall both engines reach.')
    else:
        row = ('. The per-row table compares <code>W12-sel10</code> at the one '
               '<code>ef</code> it measures; held at equal recall, the comparison '
               'extends to every recall both engines reach.')
    return ('<h3 style="margin-top:28px">At matched recall, filtered to 10%</h3>'
            '<p class="note">The same reading under a keyword filter'
            + html.escape(matched) + row + ' Note the '
            'shape rather than any single number: one engine\'s curve is flat '
            'in <code>ef</code> and the other\'s is steep, so where you match '
            'decides the ratio.</p>' + inner)


def sq8_matched_recall_table(runs: list[Run]) -> str:
    """The same comparison on SQ8, which had none at all.

    W6, W7 and W8 are refused a ratio on every dataset because the engines size
    their rescore pool differently (`decisions.md` §5) and so are not doing the
    same work at one `ef`. That refusal is right and its consequence was that
    the only lossy encoding usable on both corpora could not be compared at all.

    W10 already solves this shape for fp32 — sweep `ef` for throughput, join the
    conformance sweep for recall, read it at a recall both engines reach — and
    the recall half has always existed for `bench6`. `W6-ef*` supplies the
    other half, and this is the same table over it.

    Empty until a run carries those rows, which is every run before 2026-08-24.
    """
    have = [r for r in runs if r.recall.get("points")]
    # The SQ8 table is built from the `W6-ef*` rows, so it is *their* refusals
    # that apply; checking W10's let a contaminated W6-ef256 into a published
    # SQ8 ratio while the throughput table printed a dash for it.
    if len(have) != 2 or matched_recall_refusal(runs, "W6-ef"):
        return ""
    a, b = have
    pts = []
    for run in (a, b):
        ds = (run.meta.get("dataset") or {}).get("name") or "sift1m"
        doc = recall_mod.load_recall_points(run.label, ds, "bench6") or {}
        # As for the filtered table: no SQ8 sweep is no SQ8 table, not fp32's.
        pts.append(frontier_points(run, bfb_only=True, prefix="W6",
                                   collection="bench6", recall_doc=doc) if doc else [])
    if not pts[0] or not pts[1]:
        return ""
    inner = _matched_table(a, b, pts[0], pts[1], sweep="W6", caveat=False)
    if not inner:
        return ""
    import workloads
    why = ("Under the `pool` policy both engines rescore `ef` candidates, so W6 "
           "is compared row by row as well; held at equal recall, the reading "
           "does not depend on the rows landing in one recall band"
           if workloads.OVERSAMPLING_POLICY is workloads.OversamplingPolicy.pool else
           "W6 itself is refused a ratio because the engines rescore differently "
           "sized pools (decisions §5); held at equal recall instead, that "
           "divergence becomes an operating point rather than a refusal")
    return ('<h3 style="margin-top:28px">At matched recall, SQ8</h3>'
            '<p class="note">The same reading over the scalar-quantized '
            f'collection. {why}. '
            'Note where each engine\'s curve stops, '
            'because a recall only one of them reaches is the more useful '
            'fact about an encoding than any ratio.</p>' + inner)


def _matched_table(a: Run, b: Run, pa: list, pb: list, sweep: str = "W10",
                   caveat: bool = True) -> str:
    """One matched-recall table, shared by the fp32 and SQ8 readings.

    `caveat` is the paragraph on what the last column means. It is the same
    paragraph for both readings, so the second table points at the first
    instead of repeating it.
    """
    # Whether the throughput behind the interpolation is one pass or a fold.
    # The note asserted "single passes with no repetition behind them", which
    # is false of every `--reps 3` run and is the one claim in it a reader
    # cannot check.
    reps = min((r.meta or {}).get("reps") or 1 for r in (a, b))
    behind = "medians of the run's passes" if reps > 1 else "single passes"
    body = []
    for r in matched_ratios(pa, pb):
        src_run, other_run = (b, a) if r["swapped"] else (a, b)
        meas = f'<td class="num">{r["measured"]:,.0f}</td>'
        interp = f'<td class="num muted">{r["interpolated"]:,.0f}</td>'
        cells = (interp + meas) if r["swapped"] else (meas + interp)
        band = (f'{r["band"][0]:.2f} to {r["band"][1]:.2f}x'
                if r["band"] else '<span class="muted">-</span>')
        body.append(
            f'<tr><td class="num">{r["recall"]:.4f}</td>'
            f'<td class="desc">{src_run.label} at ef={r["ef"]}, '
            f'{other_run.label} interpolated</td>{cells}'
            f'<td class="num {_matched_class(r)}">'
            f'{r["ratio"]:.2f}x</td>'
            f'<td class="num muted">{band}</td></tr>')
    if not body:
        return ""
    rows = "".join(body)
    head = (f"<th>recall@10</th><th>measured at</th>"
            f'<th class="num">{a.label} qps</th><th class="num">{b.label} qps</th>'
            f'<th class="num">{a.label} / {b.label}</th>'
            f'<th class="num" title="the ratio with the anchor recall moved across its '
            f'95% interval">range over recall CI</th>')
    # The method under a disclosure: the table is four columns a reader needs
    # and two paragraphs a reviewer does.
    return (f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{rows}</tbody></table></div>'
            f'<details class="more"><summary>How this is computed</summary>'
            f'<p class="note">Interpolated linear in log(qps) between the two '
            f'bracketing measurements, nothing extrapolated past the measured range. '
            f'Throughput is bfb\'s {sweep} sweep, recall '
            f'the conformance sweep, joined on <code>ef</code>: same <code>m</code> and '
            f'<code>ef_construct</code>, but separate builds, so the pairing assumes two '
            f'builds with identical parameters are equivalent.</p>'
            + (f'<p class="note"><b>The last column is why the ratio is not a result on its '
            f'own.</b> The ratio treats the anchor\'s recall as exact; it is an estimate, '
            f'and moving it across its 95% interval moves the interpolated rate with it: '
            f'near the top of the sweep 0.003 of recall spans a factor of 1.8, so two '
            f'decimals there quote the interpolation. Even that is the narrow reading: it '
            f'moves one recall and not the other, adjacent anchors share bracketing '
            f'segments, and the throughputs behind it are '
            f'{behind}.</p>' if caveat else
               '<p class="note">The last column reads as it does in the fp32 table '
               'above.</p>') + '</details>')
