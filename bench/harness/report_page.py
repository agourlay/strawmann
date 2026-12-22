#!/usr/bin/env python3
"""The page itself: the frame every table reads, the template, its CSS and
theme script, and `build`, which renders one pair into one HTML file.
"""

from __future__ import annotations

import html
import json
import re
import time
from dataclasses import dataclass

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from plotly.offline import get_plotlyjs

import compare_row
from compare_markdown import as_names
from compare_notes import RESCORE_DIFFER, NoteKind
from report_charts import (
    chart_branch_mpki,
    chart_build,
    chart_dram_per_query,
    chart_ef_sweep,
    chart_frontier,
    chart_io_pressure,
    chart_ipc,
    chart_latency_distribution,
    chart_latency_percentiles,
    chart_load,
    chart_memory,
    chart_memory_pressure,
    chart_quantization_recall,
    chart_query_cost,
    chart_runqueue,
    chart_server_vs_client,
    chart_throughput,
    chart_tlb_per_query,
    matched_recall_table,
)
from report_counters import (
    hardware_rows_table,
    perf_arms,
    perf_crosscheck,
    perf_refusals,
    psi_scopes,
    scheduler_rows_table,
    sharing_rows_table,
    stalls_rows_table,
    storage_rows_table,
)
from report_data import (
    HERE,
    SERIES,
    SERIES_DARK,
    SERIES_TAG,
    Run,
    glance_of,
    is_text_pair,
    pair_rows,
    segment_note,
    segments_of,
)
from report_ingest import ingest_table
from report_latency import compact_latency_table, latency_table
from report_noise import load_noise, noise_provenance, reps_of
from report_provenance import (
    KEEP_CLOSE,
    KEEP_OPEN,
    display_names,
    interleaving,
    profiles_of,
    provenance_table,
    repro_paths,
    same_host,
    segment_policies_of,
    segments_requested,
)
from report_recall import recall_table, relevance_table
from report_resources import placements_of, storage_table
from report_summary import grouped_losses, kpis, licence_of, summary
from report_throughput import compact_throughput_table, throughput_table
from report_workloads import collection_table, workload_sections

# --------------------------------------------------------------------------
# Tables, via pandas so the join across result sets is a join
# --------------------------------------------------------------------------

def frame(runs: list[Run]) -> pd.DataFrame:
    """Every field a row carries, plus the engine it came from.

    Deliberately not a whitelist. It was one, and the four duration fields
    added for the ingest table (`wall_s`, `upload_s`, `index_wait_s`,
    `time_to_green_floored`) were simply absent from it — so `_duration_cell`
    always fell through to its last resort and printed `5 s wall` for a row
    whose `rows.json` said `index_wait_s: 3.01`. Nothing failed; the report
    just quietly showed the worse number.

    Carrying the row through whole means a field added to `workloads.Result`
    reaches the report by existing, which is the only version of this that
    stays true. The defaults below are the columns other sections index
    unconditionally.
    """
    recs = []
    for run in runs:
        for r in run.rows:
            recs.append({
                "foreign": "", "load_start": 0, "load_end": 0,
                "qps": None, "rps": None, "seconds": None,
                **r,
                "engine": run.label,
            })
    return pd.DataFrame.from_records(recs)


_TAG = re.compile(r"(<[^>]*>)")
_TICKS = re.compile(r"`([^`\n]{1,120})`")
_RAW = ("script", "style", "pre", "code", "textarea")


def code_spans(page: str) -> str:
    """Markdown backticks in the page's text as `<code>`.

    The notes `compare.py` writes are shared with the markdown documents and
    carry backticks, as do the host check lines; the page printed them raw
    (18 on the sift1m report). Text only: never inside a tag, where a
    backtick may sit in an attribute, and never inside script, style, pre or
    code, where it is the content.
    """
    out, raw = [], 0
    for part in _TAG.split(page):
        if part.startswith("<"):
            m = re.match(r"<(/?)([a-zA-Z]+)", part)
            if m and m.group(2).lower() in _RAW and not part.endswith("/>"):
                raw += -1 if m.group(1) else 1
                raw = max(raw, 0)
            out.append(part)
        elif raw:
            out.append(part)
        else:
            out.append(_TICKS.sub(r"<code>\1</code>", part))
    return "".join(out)


def renamed(text: str, names: dict[str, str]) -> str:
    """`text` with each run label replaced by its display name, outside
    `KEEP_OPEN`/`KEEP_CLOSE` regions.

    Done once over the rendered page rather than at each of the hundred sites
    that print a label, because the labels also reach the page inside
    `compare.py`'s notes and `report_data`'s sentences, which are shared with
    renderers that have no display name to use. The renaming itself is
    `compare_markdown.as_names`, token-bounded, the one routine.
    """
    if all(lab == name for lab, name in names.items()):
        return text
    # `<code>` and backticked prose too: a label there is part of a command or
    # a path a reader copies (`--strawmann-label sm-dbp1m`), and renaming it
    # breaks the command.
    parts = re.split(f"({re.escape(KEEP_OPEN)}.*?{re.escape(KEEP_CLOSE)}"
                     r"|<code>.*?</code>|`[^`<>]*`)", text, flags=re.DOTALL)
    out = [p if p.startswith((KEEP_OPEN, "<code>", "`")) else as_names(p, names)
           for p in parts]
    return "".join(out)


def build_figures(runs: list[Run], df: pd.DataFrame) -> list[dict]:
    out = [chart_throughput(runs, df), chart_ef_sweep(runs, df),
           chart_frontier(runs),
           chart_latency_percentiles(runs), chart_server_vs_client(runs),
           chart_latency_distribution(runs), chart_build(runs, df),
           chart_runqueue(runs, df), chart_quantization_recall(runs),
           chart_memory(runs, df), chart_load(runs, df),
           chart_io_pressure(runs, df), chart_memory_pressure(runs, df),
           chart_query_cost(runs, df), chart_dram_per_query(runs, df),
           chart_tlb_per_query(runs, df), chart_ipc(runs, df),
           chart_branch_mpki(runs, df)]
    return [accessible(c) for c in out if c]



_TH = re.compile(r"<th(?=[\s>])(?![^>]*\bscope=)([^>]*)>")


def scoped_headers(page: str) -> str:
    """Every `<th>` with the `scope` that ties it to its column. All of them
    sit in a `<thead>`; done once here for the fourteen places that build one."""
    return _TH.sub(lambda m: f'<th scope="{"colgroup" if "colspan" in m[1] else "col"}"{m[1]}>',
                   page)


def accessible(chart: dict) -> dict:
    """The chart wrapped as one image with a label: its title and the first
    sentence of its note. A screen reader otherwise met a Plotly SVG of
    unlabelled paths, or nothing."""
    note = " ".join(html.unescape(_TAG.sub("", chart.get("note") or "")).split())
    first = note.split(". ", 1)[0].rstrip(".")
    label = f'{chart["title"]}. {first}.' if first else chart["title"]
    return {**chart, "html": (f'<div role="img" aria-label="{html.escape(label)}">'
                              f'{chart["html"]}</div>')}


#: The page's stylesheet, a static file beside the template.
CSS = "\n" + (HERE / "templates/report.css").read_text()


def _tagged(series: dict[str, str]) -> str:
    """The palette as the script reads it, keyed as `run_meta_tag` tags."""
    return json.dumps({SERIES_TAG + engine: hue for engine, hue in series.items()})


#: Re-theme every chart to match the page.
#:
#: Plotly cannot read CSS variables, so a chart cannot inherit the theme the way
#: the rest of the page does. Without this the axis text, tick labels and legend
#: keep their light-theme colour on a dark card, which measures about 1.3:1 and
#: is simply unreadable. Runs on load, and again whenever the OS theme flips or
#: something sets data-theme, so a chart never disagrees with the page around it.
THEME_JS = ("\n" + (HERE / "templates/report.js").read_text()).replace(
    "__SERIES_DARK__", _tagged(SERIES_DARK)).replace("__SERIES__", _tagged(SERIES))


@dataclass(frozen=True)
class Tables:
    """The rendered tables, as one value.

    They were eight of the twenty-three keyword arguments `build` passed to the
    template: a view model that existed only as an argument list, where adding
    a section meant touching the call, the signature and the template with
    nothing tying the three together.
    """

    throughput: str
    ingest: str
    storage: str
    storage_rows: str
    scheduler: str
    stalls: str
    hardware: str
    sharing: str
    workloads: str
    collections: str
    provenance: str
    latency: str
    recall: str
    #: W15's nDCG@10 and MRR@10 per variant (`relevance_table`), "" without.
    relevance: str
    matched_recall: str
    #: The summary-level versions, shown by default; the full tables above
    #: are the appendix's.
    throughput_compact: str
    latency_compact: str
    resources: str


TEMPLATE = "report.html.j2"


def template_env() -> Environment:
    """The Jinja environment the page is rendered through.

    A function so the escaping rule below is checkable without rendering a
    whole report: it was wrong for as long as the template has existed, and
    nothing on the page said so.
    """
    # `select_autoescape` matches on the *suffix* of the template name, and the
    # template is `report.html.j2` — which ends in `.j2`, not `.html`. So
    # `["html"]` turned autoescaping off for the only template there is, and
    # every value the page interpolated went in raw.
    #
    # Not theoretical. §8's unlicensed banner names the file to produce as
    # `bench/results/<label>/conformance.json`; the browser parsed `<label>` as
    # an element, rendered nothing for it, and wrapped the rest of the document
    # in an unclosed `<label>`. The page told the reader to write a path that
    # does not contain the placeholder it is supposed to substitute. Row ids,
    # engine labels and the `ps` output behind `foreign` reach the page the
    # same way.
    #
    # Everything the report builds *as* HTML — the tables, the figures, their
    # notes — is marked `|safe` at its interpolation, so this escapes prose and
    # leaves markup alone. Verified by rendering four result pairs both ways
    # and diffing.
    return Environment(loader=FileSystemLoader(HERE / "templates"),
                       autoescape=select_autoescape(["html", "j2"]),
                       trim_blocks=True, lstrip_blocks=True)


@dataclass(frozen=True)
class PageContext:
    """Everything the template reads, as one value built by `page_context`.

    `build` used to hand the template its facts as one long keyword call;
    they are named here once, and the template reads them by the same
    names.
    """

    repro: dict[str, str]
    title: str
    glance: list
    is_text: bool
    placement_split: list[str] | None
    css: str
    runs: list[Run]
    cpu: str
    stamp: str
    ungated: list[str]
    hashes: list[str]
    hash_mismatch: bool
    hash_moment_only: bool
    profiles: list[str]
    profile_mismatch: bool
    segment_policies: list[str]
    segment_policy_mismatch: bool
    segments_requested: str
    rescore_cause: str | None
    segments: object
    ef_note: str
    interleave: dict
    reps: int | None
    shared_host: bool
    n_dirty: int
    tables: Tables
    licence: dict
    summary: dict
    kpis: list[dict]
    slower: list[dict]
    noise: dict
    noise_prov: dict
    figures: list[dict]
    psi_scopes: object
    perf_arms: dict
    perf_mismatch: bool
    perf_refusals: object
    perf_crosscheck: object


def page_context(runs: list[Run], title: str) -> PageContext:
    """Every fact the page states about these runs, computed once."""
    df = frame(runs)
    hashes = sorted({r.env_hash for r in runs})
    cpu = next((c.text for r in runs for c in r.checks if "logical)" in c.text),
               "unknown CPU")
    shared_host = same_host(runs)
    summ = summary(runs, df)

    return PageContext(
        repro=repro_paths(runs),
        title=title,
        glance=glance_of(runs),
        is_text=is_text_pair(runs),
        # Surfaced at the top as well as in Storage. Residency can move
        # throughput, and the throughput ratio is the first thing on the page:
        # a caveat a reader meets after forming their opinion is a footnote,
        # not a caveat.
        placement_split=[f"{r.label} {p}" for r, p in zip(runs, placements_of(runs), strict=True)
                         if p] if len(set(placements_of(runs))) > 1 else None,
        css=CSS,
        runs=runs,
        cpu=cpu,
        stamp=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        ungated=[r.label for r in runs if not r.gate_pass],
        hashes=hashes,
        # One machine whose busy-process list differed at the two run starts
        # is one environment with two moments, not two environments; the
        # per-run lines in the Host card say what differed.
        hash_mismatch=len(hashes) > 1 and not shared_host,
        hash_moment_only=len(hashes) > 1 and shared_host,
        # Which experiment these numbers are, and the one comparison that is
        # never legitimate: an isolated run against an as-deployed one measures
        # the scheduler, not the engines. Named explicitly because "the hashes
        # differ" is true but does not tell a reader *what* differed.
        profiles=profiles_of(runs),
        profile_mismatch=len(profiles_of(runs)) > 1,
        segment_policies=segment_policies_of(runs),
        segment_policy_mismatch=len(segment_policies_of(runs)) > 1,
        segments_requested=segments_requested(runs),
        # The one refusal that repeats: nine rows, one cause. Said in the
        # section lede when any row carries the marker, not on each row. Read
        # off `compare.Row`, because the marker is compare's and not the
        # harness row's own note.
        rescore_cause=(compare_row.RESCORE_CAUSE if len(runs) > 1 and any(
            n.kind == NoteKind.recall_unequal and n["rescore"] == RESCORE_DIFFER
            for r in pair_rows(runs)
            for n in r.notes) else None),
        # The measured segment counts, so the prose can quote what these
        # engines held rather than the cap they might have held.
        segments=segments_of(runs),
        ef_note=segment_note(runs),
        # §7.2(5): A/B/A/B, not A-then-B. Checked from the row stamps rather
        # than assumed, and stated where a reader forms their opinion.
        interleave=interleaving(runs),
        # How many passes each arm folded, when every arm folded the same
        # number. `None` for a single-pass run and for a mismatched pair, which
        # the page then describes as unrepeated rather than guessing a count.
        reps=reps_of(runs),
        shared_host=shared_host,
        n_dirty=int((df["foreign"] != "").sum()),
        tables=Tables(
            throughput=throughput_table(runs, df),
            ingest=ingest_table(runs, df),
            storage=storage_table(runs),
            storage_rows=storage_rows_table(runs),
            scheduler=scheduler_rows_table(runs),
            stalls=stalls_rows_table(runs),
            hardware=hardware_rows_table(runs),
            sharing=sharing_rows_table(runs),
            workloads=workload_sections(runs, df),
            collections=collection_table(runs),
            provenance=provenance_table(runs),
            latency=latency_table(runs),
            recall=recall_table(runs),
            relevance=relevance_table(runs),
            matched_recall=matched_recall_table(runs),
            throughput_compact=compact_throughput_table(runs, df),
            latency_compact=compact_latency_table(runs),
            resources=storage_table(runs, compact=True),
        ),
        licence=licence_of(runs),
        summary=summ,
        kpis=kpis(runs, df, summ),
        slower=grouped_losses(summ["losses"]),
        # The floor the cells were judged against: the folded per-label one,
        # refused when it describes another corpus, engine or environment.
        # The global file here told the method note about a floor no cell used.
        noise=load_noise(runs),
        noise_prov=noise_provenance(runs),
        figures=build_figures(runs, df),
        # Whose stall time the pressure columns are, and which arms carried a
        # hardware sidecar at all. Both are properties of how the run was
        # taken, and both decide whether the columns beside them may be read
        # across the two engines.
        psi_scopes=psi_scopes(runs),
        perf_arms=perf_arms(runs),
        perf_mismatch=len(set(perf_arms(runs).values())) > 1,
        perf_refusals=perf_refusals(runs),
        perf_crosscheck=perf_crosscheck(runs),
    )


def build(runs: list[Run], title: str) -> str:
    # Table and chart HTML are pre-built; the template marks them `|safe`.
    tpl = template_env().get_template(TEMPLATE)
    body = tpl.render(vars(page_context(runs, title)))
    # Engine names in place of run labels, everywhere but the regions that
    # keep them (`renamed`). Before the scripts go in: plotly's source is not
    # the page's text.
    body = scoped_headers(code_spans(renamed(body, display_names(runs))))
    # Plotly's JS is embedded rather than fetched: a report mailed to someone
    # has to render in six months, when a CDN URL has moved.
    return body.replace(
        "</head>",
        f"<script>{get_plotlyjs()}</script></head>", 1
    ).replace("</body>", f"<script>{THEME_JS}</script></body>", 1)
