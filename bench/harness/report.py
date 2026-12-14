#!/usr/bin/env python3
"""Build a self-contained HTML report from one or two workload runs.

    uv run --project bench bench/harness/report.py strawmann
    uv run --project bench bench/harness/report.py strawmann qdrant
    uv run --project bench bench/harness/report.py strawmann qdrant --open

Dependencies live in `bench/pyproject.toml` and are pinned by `bench/uv.lock`.
The engine still has none; this is the analysis path, and the first version of
this script hand-rolled SVG path geometry rather than admit a chart library,
which is a worse trade than the dependency.

The output is one file that opens with no network. Plotly's JS is embedded
rather than pulled from a CDN, so a report mailed to someone renders for them
in six months when the CDN URL has moved.

What it carries beyond the numbers, and why:

  * the §7.1 host gate verbatim, per check. A number without its environment is
    not a measurement, and the environment hash decides which results may share
    a chart at all.
  * per-row ambient load and any foreign process. The gate runs once, at the
    start; contamination arriving mid-table is invisible to it.
  * both `qps` and `rps` wherever they differ, because reading one as the other
    has already produced a wrong published finding once.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import compare_licence
import workloads
from report_charts import (  # noqa: F401  (re-exported: `report.X` is the tests' entry point)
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
    datasets_of,
    matched_recall_table,
    refused_ids,
)
from report_counters import (  # noqa: F401  re-exported
    _c2c_fills,
    _cell,
    _engine_grouped,
    _faults_cell,
    _freq_cell,
    _per_query_cell,
    _perf_cell,
    _psi_pair_cell,
    _switches_cell,
    _threads_cell,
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
from report_data import (  # noqa: F401
    ANSI,
    BUILD_ROWS,
    DESCRIPTIONS,
    ENCODINGS,
    FALLBACK,
    HERE,
    ROOT,
    SERIES,
    SERIES_DARK,
    UPLOAD_ROWS,
    VARIANTS,
    Check,
    Run,
    _interp_segment,
    colour,
    describe,
    engine_of,
    frontier_points,
    gate_pass_of,
    glance_of,
    is_text_pair,
    load_run,
    matched_ratios,
    matched_recall_refusal,
    measured_row,
    pair_rows,
    populated_of,
    purposes,
    ratio_value,
    recall_band,
    row_bracket_s,
    run_colour,
    run_meta_tag,
    segment_note,
    segments_of,
    text_segment_note,
)
from report_latency import (  # noqa: F401  re-exported
    COMPACT_LAT_CLOSED,
    COMPACT_LAT_COLS,
    LAT_COLS,
    OMISSION_FALL,
    OMISSION_SHARE,
    _ms,
    _open_loop_banners,
    _us,
    compact_latency_table,
    latency_table,
    open_loop_is_instrument_limited,
    open_loop_mismatch,
)
from report_noise import (  # noqa: F401  re-exported
    UNDISCRIMINATING_BAND,
    Verdict,
    VerdictKind,
    load_noise,
    noise_dataset_mismatch,
    noise_engine_mismatch,
    noise_env_mismatch,
    noise_meta,
    noise_provenance,
    ratio_verdict,
    reps_of,
)
from report_page import (  # noqa: F401  re-exported
    _RAW,
    _TAG,
    _TICKS,
    CSS,
    TEMPLATE,
    THEME_JS,
    Tables,
    build,
    build_figures,
    code_spans,
    frame,
    renamed,
    template_env,
)
from report_provenance import (  # noqa: F401  re-exported
    ENGINE_NAMES,
    KEEP_CLOSE,
    KEEP_OPEN,
    GateSplit,
    _affinity_cell,
    _as_ranges,
    _cpus_in,
    _fmt,
    _mask_groups,
    _network_path,
    _tilde,
    bandwidth_of,
    display_names,
    gate_split,
    interleaving,
    profile_of,
    profiles_of,
    provenance_table,
    repro_paths,
    same_host,
    segment_policies_of,
    segment_policy_of,
    segments_requested,
)
from report_resources import (  # noqa: F401  re-exported
    COMPACT_STORAGE,
    NOT_IN_SOURCE,
    STORAGE_ROWS,
    UNREPORTED_PLACEMENT,
    has_writers,
    placement_refusal,
    placements_of,
    storage_table,
    written_before_writers,
)
from report_summary import (  # noqa: F401  re-exported
    SUMMARY_EXCLUDES,
    _kpi,
    disk_kpi,
    grouped_losses,
    kpis,
    licence_of,
    losses,
    memory_kpi,
    smoke_ordering,
    summary,
)
from report_throughput import (  # noqa: F401  re-exported
    CAVEATS,
    COMPACT_SKIP,
    INGEST_SUM,
    RESCORE_FOOTNOTE,
    RPS_SHOWN_ABOVE,
    SWEEP_ID,
    W16_CAVEAT,
    WAIT_INDEX_FLOOR_S,
    _build_spread_note,
    _duration_cell,
    _graph_quality_note,
    _ingest_total_row,
    _ingest_totals,
    _is_open_loop_id,
    _num_cell,
    _pair_banners,
    _pair_head,
    _pair_lead,
    _pair_rows,
    _pair_xy,
    _qps_range,
    _seconds_of,
    _seed_note,
    _sweep_row,
    compact_throughput_table,
    ingest_table,
    note_class,
    note_span,
    ratio_cell,
    ratio_class,
    recall_table,
    relevance_table,
    short_notes,
    throughput_table,
)
from report_workloads import (  # noqa: F401  re-exported
    COLLECTION_FIELDS,
    EXTENSIVE,
    FLOORABLE,
    PLACEMENT_SENSITIVE,
    WORKLOAD_METRICS,
    _after_mutation_note,
    _bytes,
    _capture_lag,
    _compare,
    _cpu,
    _dur,
    _lat,
    _pct_of_wall,
    _ratio_meaningful,
    _read_before_drop,
    _row_config,
    collection_table,
    workload_sections,
)
from workloads import Direction, Gate, Status  # noqa: F401  re-exported


def run_stamp(runs: list[Run]) -> str:
    """When these runs were measured, `YYYY-MM-DD-HHMM`, for the file name.

    The newest arm's `started` wins. For a single-pass pair that is the second
    arm's start, so a comparison straddling midnight is filed under the later
    day. For a folded label `started` is its first pass, so a three-pass night
    is filed under the start of the last engine's first pass (0925's page is
    `-2026-09-24-2152`, the Qdrant arm's pass 1, in UTC), not the day it
    finished. Kept that way: the archived pages are named by it.

    The stamp is the *run's*, never today's: keying on render time would file a
    re-render of August's numbers under the moment it was re-rendered, and spray a
    fresh copy on every render. A run predating `started` falls back to
    `rows.json`'s mtime, read as UTC so an unstamped arm and a stamped one are the
    same clock.

    The minute is here because the day was not enough: a settled SIFT
    pair was measured over the same labels as that morning's unsettled pair, and
    the second render would have replaced the first silently.
    """
    stamps = []
    for r in runs:
        started = (r.meta or {}).get("started")
        if isinstance(started, str) and len(started) >= 16:
            stamps.append(f"{started[:10]}-{started[11:13]}{started[14:16]}")
        else:
            mtime = (ROOT / "bench/results" / r.label / "rows.json").stat().st_mtime
            stamps.append(time.strftime("%Y-%m-%d-%H%M", time.gmtime(mtime)))
    return max(stamps)


def default_out(runs: list[Run]) -> Path:
    """Where the page goes when the caller does not name a path.

    Keyed by the dataset, the labels *and* the day the runs were measured.
    `report.html` was keyed by none of them, so every combination of engine,
    arm and corpus resolved to one path and the last render won. That is the
    mistake `recall.json` made one directory down, where a dbpedia sweep
    replaced a SIFT one under a shared name and every reader joined whichever
    had finished last; it cost a real afternoon, and `recall_path` is keyed by
    (label, dataset, collection, limit) because of it.

    The date is the last key added, and for the same reason one directory up:
    the labels are *reused*. `fullrun.py` defaults to `strawmann`/`qdrant`
    every night, so a week of comparisons of the same corpus were a week of
    renders to one path, each silently replacing the last — and a page open in
    a tab, or linked from `docs/backlog.md`, said nothing about which night
    it came from. The stamp goes last so that every render of one comparison
    still sorts together, dated copies adjacent, and it carries the minute
    because one day holds more than one run of one pair -- see `run_stamp`.
    """
    labels = "-vs-".join(r.label for r in runs)
    stem = f"report-{datasets_of(runs)[0]}-{labels}-{run_stamp(runs)}"
    return ROOT / "bench/results" / f"{stem}.html"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Build an HTML benchmark report.")
    ap.add_argument("labels", nargs="+", help="result set names under bench/results/")
    ap.add_argument("-o", "--out",
                    help="output path (default bench/results/report-<dataset>-<labels>-<date>-<hhmm>.html)")
    ap.add_argument("--open", action="store_true", help="open it when done")
    args = ap.parse_args(argv[1:])

    runs = [load_run(x) for x in args.labels]
    # The context the rows were measured under, not the shell's
    # (`workloads.use_run_context`); both arms share it or the page says STALE.
    workloads.use_run_context((runs[0].meta or {}).get("harness"))
    names = datasets_of(runs)
    if len(names) > 1:
        # Not a comparison. Two engines on two corpora share a page and a set
        # of ratio columns, and every one of those ratios would be a statement
        # about the datasets rather than about the engines (§4.1). A stamp that
        # differs is bannered and still worth reading; this is not.
        pairs = ", ".join(f"{r.label} measured {datasets_of([r])[0]}" for r in runs)
        print(f"refusing to put these runs on one page: {pairs}. A ratio across two "
              f"datasets compares the corpora, not the engines (§4.1). Render them "
              f"separately, one call per dataset.", file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else default_out(runs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(runs, f"strawmANN benchmark on {names[0]}: "
                               + " vs ".join(args.labels)))

    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, self-contained)")
    for r in runs:
        dirty = [x["id"] for x in r.rows if x.get("foreign")]
        # The verdict word, not a boolean: `mixed` is what an arm reads when
        # its rows disagree, and collapsing that to FAIL loses the one detail
        # that says where to look.
        # Against `n_measured`, not `len(rows)`. `Run.n_declined` was split out
        # because "25/27 ok" reads as two failures when it is two rows the
        # engine declined by name, and the page was fixed while this line was
        # not: the dbpedia-openai-1m render printed "sm-dbp1m 30/32 ok" for a
        # run in which nothing failed, W12 being filtered search that strawmANN
        # does not implement.
        print(f"  {r.label:<12} {r.n_ok}/{r.n_measured} ok"
              + (f", {r.n_declined} declined" if r.n_declined else "")
              + f"  gate={compare_licence.gate_of_rows(r.rows, r.env)}"
              + (f"  contaminated: {', '.join(dirty)}" if dirty else ""))
    if args.open:
        subprocess.run(["xdg-open", str(out)], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
