"""How good the answers were: recall against the fp64 oracle by `ef`, and
BM25 relevance against the corpus's judgements."""

from __future__ import annotations

import html

import compare_markdown
from report_counters import _engine_grouped
from report_data import Run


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
    return (f'<div class="tablewrap"><table class="stack pairs">'
            f'<thead><tr><th>rows</th><th>variant</th>{head}</tr></thead>'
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
            # one. These were subscripts: a point without the CI pair (an
            # older conformance binary, or a row whose recall was not
            # measurable, where the binary writes null) raised a KeyError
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
    # ef=64 against Qdrant 0.0014 at ef=64, a factor of two, and the wrong
    # story. Held at ef=512, where the matched-recall ratios are most leveraged,
    # the same builds spread 0.00288 and 0.00009: a factor of thirty-two. The
    # note under the matched-recall table is why the top of the sweep is the
    # place to look: 0.003 of recall spans a factor of 1.8 in throughput there.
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
    differing is expected and not the point: the point is whether the orphan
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
