#!/usr/bin/env python3
"""One dataset's panel on the published landing page, `docs/index.html`, and
the archived report it links to.
"""

from __future__ import annotations

import html
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from publication import publish_files

import paths
from compare_licence import ROOT, conformance_tier, dataset_spec_of, gate_of, read_json
from compare_markdown import (
    anchor_tail,
    banners,
    column_title,
    matched_anchors,
    relevance,
    text_index_note,
    unsettled,
)
from compare_ratio import Ratio, fmt_ratio
from compare_row import joined

#: A text panel's rows: W15's, with its judged corpus's nDCG@10 as a caption.
LANDING_TEXT_ROWS = [
    ("W15", "One query at a time", "single client"),
    ("W15-sat", "Saturating", "closed loop, every core busy"),
    ("W15-filtered", "Filtered", "a keyword filter keeping half the corpus"),
]

#: The rows each landing panel shows, in order, with a caption for a reader
#: who has not read §4, or `None` for the row's recall pair. The equal-recall
#: row leads and is not a workload row.
LANDING_ROWS = [
    ("W4", "Saturating", "closed loop, every core busy"),
    ("W5", "Batched", "16 queries per request"),
    ("W9", "Exact", "brute force, no index"),
    ("W3", "One query at a time", "single client, latency bound"),
    # No fixed caption: the row's two recalls are the caption, because a
    # quantized ratio means little without them.
    ("W8", "Quantized, PQ", None),
]

#: The ratio a landing bar spans end to end. Parity sits at a fifth of it.
LANDING_BAR_MAX = 5.0

#: Why a ratio cell holds a word, keyed by the word the table prints: the
#: row's caption says it, and the cell's tooltip.
LANDING_REFUSALS = {
    "parity": "within this dataset's noise band: no measured difference, not a small one",
    "-": "not compared: the full table says why",
    "offered": "an open-loop row: both engines kept up with the offered rate, which is not a speed",
    "short of offer": "an open-loop row an engine did not keep up with: the full table says by how much",
    "saturated": "an open-loop row that queued past a second: the full table says which engine",
}


def caption_count(n: int | None) -> str:
    """1,000,000 as `1M`, 100,000 as `100K`: a caption, not a measurement.
    Named apart from `procstat.human_count`, which writes 1,234 and says
    "unknown" for None: two functions of one name meant different things."""
    if not n:
        return ""
    for div, suffix in ((1_000_000, "M"), (1_000, "K")):
        if n >= div and n % div == 0:
            return f"{n // div}{suffix}"
    return f"{n:,}"


def landing_ratio_cell(ratio: str) -> str:
    """A ratio with its bar, or the refusal text alone.

    Only a number gets a bar. The words in `LANDING_REFUSALS` are the table's
    refusals and keep their words: a bar drawn for them would be a number the
    comparison declined to print.
    """
    # The equal-recall row prints `1,234.50x`, which is still a number.
    x = Ratio.of(ratio).value
    if x is None:
        # The word alone left a reader to guess what it declined to say.
        why = LANDING_REFUSALS.get(ratio, "not compared: the full table says why")
        return (f'<td><div class="ratio even" title="{html.escape(why)}">'
                f'<b>{html.escape(ratio)}</b></div></td>')
    # As printed: "1.00x" is neither, and was filed as a loss.
    shown = round(x, 2)
    cls = "win" if shown > 1 else "lose" if shown < 1 else "even"
    width = min(shown / LANDING_BAR_MAX, 1.0) * 100
    cut = shown > LANDING_BAR_MAX
    said = (f"strawmANN serves {ratio} Qdrant's queries per second"
            + (f" (bar cut at {LANDING_BAR_MAX:g}x)" if cut else ""))
    return (f'<td><div class="ratio {cls}" title="{html.escape(said)}">'
            f'<span class="track{" cut" if cut else ""}" aria-hidden="true">'
            f'<i style="width:{width:.1f}%"></i></span>'
            f'<b>{html.escape(ratio)}</b></div></td>')


def landing_text_note(note: str, labels: tuple[str, ...]) -> str:
    """`text_index_note` as a panel says it: the engine rather than the run's
    label, and "this panel" where the report says "this page". Both rewrites
    match `report_data.text_segment_note`'s wording, which a test pins."""
    note = note.removeprefix("**Which Qdrant text index.** ")
    for lab in labels:
        if note.startswith(lab):
            note = "Qdrant" + note[len(lab):]
    return note.replace("Every ratio on this page", "Every ratio in this panel")


def _reports(directory: str, dataset: str, a_label: str, b_label: str) -> list[Path]:
    return sorted((ROOT / directory).glob(f"report-{dataset}-{a_label}-vs-{b_label}-*.html"))


def published_report(dataset: str, a_label: str, b_label: str) -> str | None:
    """The file name of this pair's page in `docs/reports/`, or `None`.

    Found rather than derived: `report.default_out` stamps the name with the
    render time, and a night run writes its panel before anyone has copied its
    page into `docs/reports/`. That panel has no link until the page is
    published and `--write-readme` runs again. The newest wins if a pair was
    published twice.
    """
    pages = _reports("docs/reports", dataset, a_label, b_label)
    return pages[-1].name if pages else None


def archive_plan(dataset: str, a_label: str, b_label: str) -> dict[Path, bytes]:
    """The newest rendered page for this pair and its archive destination."""
    pages = _reports("bench/results", dataset, a_label, b_label)
    if not pages:
        return {}
    dest = ROOT / "docs/reports" / pages[-1].name
    dest.parent.mkdir(parents=True, exist_ok=True)
    return {dest: pages[-1].read_bytes()}


@contextmanager
def archive_report(dataset: str, a_label: str, b_label: str) -> Iterator[str | None]:
    """Make the archive visible to the link generator until publication commits."""
    pages = archive_plan(dataset, a_label, b_label)
    with publish_files(pages):
        yield next((p.name for p in pages), None)


def warn_unarchived(dataset: str, a_label: str, b_label: str) -> str | None:
    """Say so when this pair has a rendered page that is not in `docs/reports/`.

    A night run renders into `bench/results/`, which is gitignored, so its
    panel goes out with no report link and nothing said: three panels lost
    theirs that way on 1012 and four on 1014. The page is the newest render.
    """
    pages = _reports("bench/results", dataset, a_label, b_label)
    if not pages:
        return None
    msg = (f"!! {dataset}: the landing panel has no report link: "
           f"bench/results/{pages[-1].name} is not in docs/reports/. Copy it there "
           f"and run `compare.py {a_label} {b_label} --write-readme` again.")
    print(msg, file=sys.stderr)
    return msg


def landing_block(a_label: str, b_label: str,
                  a: dict[str, dict], b: dict[str, dict]) -> str:
    """One dataset's panel on the published landing page.

    Generated for the reason `header_block` is: the page's table was typed in
    by hand from `comparison-sift1m.md`, and the next published pair would
    have left it quoting the last one. It takes the same joined rows, so a
    refused ratio reads as refused here too, and the equal-recall row comes
    from the same frontier as the README's line.
    """
    rows = {r.id: r for r in joined(a_label, b_label, a, b)}
    spec = dataset_spec_of(a_label, b_label)
    name = spec.get("name") or "unknown"
    text = paths.is_text(name)
    if text:
        # A text corpus: its documents and queries, not a vector width.
        what = ["BM25", f"{caption_count(paths.text_n(name))} documents",
                f"{paths.n_queries(name):,} queries"]
    else:
        what = [f"d={spec['dim']}"] if spec.get("dim") else []
        if spec.get("metric"):
            what.append(str(spec["metric"]).lower())
        if caption_count(spec.get("n")):
            what.append(f"{caption_count(spec.get('n'))} vectors")
    meta = read_json(a_label, "run.json")
    when = []
    if meta.get("started"):
        when.append(f"measured {str(meta['started'])[:10]}")
    passes = len(meta.get("passes") or []) or 1
    when.append(f"{passes} pass{'es' if passes > 1 else ''}")
    if tier := conformance_tier(a_label, b_label):
        when.append(f"conformance T0 to {html.escape(tier)}")
    ga, gb = gate_of(a_label), gate_of(b_label)
    when.append(f"gate <code>{html.escape(str(ga))}</code> both arms" if ga == gb else
                f"gate <code>{html.escape(str(ga))}</code> / <code>{html.escape(str(gb))}</code>")
    # The page's own spelling of the engine, which the column title, being a
    # process name, does not have.
    col_a, col_b = (html.escape(column_title(lab)) for lab in (a_label, b_label))

    out = [f'<div class="panel" id="{html.escape(name)}">',
           '  <div class="panel-head">',
           f"    <strong>{html.escape(name)} <span>· {html.escape(', '.join(what))}</span></strong>",
           f"    <span>{' · '.join(when)}</span>",
           "  </div>",
           '  <div class="scroll">',
           "  <table>",
           "    <thead>",
           (f'      <tr><th scope="col">workload</th><th scope="col">{col_a}</th>'
            f'<th scope="col">{col_b}</th><th scope="col">ratio</th></tr>'),
           "    </thead>",
           "    <tbody>"]
    anchors = None if text else matched_anchors(a_label, b_label)
    if anchors:
        best, top, low, n = anchors
        out += ["      <tr>",
                (f"        <td class=\"what\">At equal recall<small>§7.4's comparison, "
                 f"over {n} anchors</small></td>"),
                (f'        <td class="num span" colspan="2">best at recall {best["recall"]:.4f}'
                 f'{unsettled(best)}{anchor_tail(best, top, low)}</td>'),
                "        " + landing_ratio_cell(fmt_ratio(best['ratio'])),
                "      </tr>"]
    ndcg = {}
    if text:
        for g in relevance(a_label, b_label):
            for wid in g["rows"]:
                ndcg[wid] = (g["a"].get("ndcg_at_10"), g["b"].get("ndcg_at_10"))
    for wid, title, fixed in (LANDING_TEXT_ROWS if text else LANDING_ROWS):
        r = rows.get(wid)
        if not r:
            continue
        caption = fixed or (f"recall {r.rec_a:.4f} against {r.rec_b:.4f}"
                            if r.rec_a is not None and r.rec_b is not None else "")
        if wid in ndcg and None not in ndcg[wid]:
            caption = f"{caption}; nDCG@10 {ndcg[wid][0]:.4f} / {ndcg[wid][1]:.4f}"
        if r.ratio.value is None:
            # Every refusal says why in the caption, which a touch screen
            # shows: the cell's tooltip was the only place it was said.
            why = LANDING_REFUSALS.get(r.ratio, LANDING_REFUSALS["-"])
            caption = "; ".join(filter(None, [caption, why]))
        elif lean := r.t3_higher():
            # 0.82x read as a loss with nothing said (h-and-m 1102): T3 found
            # this width's recalls apart, so the fair figure is the one above.
            who = "strawmANN" if lean == "strawmann" else "Qdrant"
            caption = "; ".join(filter(None, [caption, (f"{who}'s recall is higher (T3): "
                                                         "compare at equal recall")]))
        out += ["      <tr>",
                f'        <td class="what">{html.escape(title)}<small>{html.escape(caption)}</small></td>',
                f'        <td class="num">{html.escape(r.sa)}</td><td class="num">{html.escape(r.sb)}</td>',
                "        " + landing_ratio_cell(r.ratio),
                "      </tr>"]
    doc = f"https://github.com/agourlay/strawmann/blob/main/docs/comparison-{name}.md"
    out += ["    </tbody>",
            "  </table>",
            "  </div>",
            '  <div class="panel-foot">',
            "    Every row, with its latency percentiles, recall and the rows the comparison",
            f'    refuses, is in <a href="{doc}"><code>comparison-{html.escape(name)}.md</code></a>.']
    if text:
        # Which of Qdrant's text indexes served the rows, read back per
        # segment, beside the ratios it qualifies.
        note = landing_text_note(text_index_note(a_label, b_label), (a_label, b_label))
        if note:
            out.append(f"    {html.escape(note)}")
    else:
        out.append("    These ratios are this dimension's and do not carry to another.")
    for bnr in banners(a_label, b_label):
        out.append(f'    <p class="warn">{html.escape(bnr)}</p>')
    report = published_report(name, a_label, b_label)
    if report:
        out.append(f'    <a class="report-link" href="reports/{html.escape(report)}">'
                   f"Full report for this run</a>")
    else:
        warn_unarchived(name, a_label, b_label)
    out += ["  </div>", "</div>"]
    return "\n".join(out)
