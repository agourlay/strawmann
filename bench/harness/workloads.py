#!/usr/bin/env python3
"""§4's workload table, W0-W13, as data rather than as shell.

This replaces `run-w0-w13.sh` and `run-workload.sh`, which both encoded §4's
table independently, two definitions of the same matrix, free to drift, and
they had. The table is now a list of `Workload` objects: one definition, read by
the runner, the comparison and anything else that needs it.

Bash was the wrong tool for this. Every real bug in the runner came from
something bash makes awkward:

  * `-n` sizes both the upload and the query loop, so search rows need a
    separate invocation, expressed here as two workloads with a shared
    collection rather than as duplicated command lines;
  * bfb reports `rps` (batch requests) and `qps` (queries), and reading the
    wrong one turned a 2.2x speedup into an apparent 7x regression. The unit is
    a field here, not a grep;
  * per-row load tracking, foreign-process detection and JSON parsing are all
    things `awk` can do and none it does clearly.

`bench/setup.py` is the §7.1 host gate: it reads `/sys` and `/proc` and stamps
its verdict into every result directory.

Every row also records what the engine cost in storage and I/O, via
`procstat`: bytes on disk, peak RSS, and block-layer operations and bytes per
row. `--storage <path>` (or `$STORAGE_DIR`) says where the engine's data lives
when that cannot be discovered; a qdrant container's bind mount is found
automatically.

Usage:
    workloads.py list
    workloads.py run <uri> <label> [W3 W4 ...]
    workloads.py run <uri> <label> --report     also write the HTML report
    workloads.py run <uri> <label> --storage "$STRAWMANN_CACHE/qdrant-storage"
    workloads.py run <uri> <label> --sink       also record rows in the §8 sink
    workloads.py run <uri> <label> --min-duration   re-run rows shorter than 2 s with more queries
    workloads.py run <uri> <label> --n-factor 4     multiply every search row's -n
    workloads.py run <uri> <label> --no-warmup      skip the discarded warm-up pass (§7.1)
    workloads.py backfill <label>               recover latency from a finished run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
# `bench/`, for `setup.py`: the gate's own constants and process lists, so the
# two samplers cannot disagree about what "ours" or "over budget" means.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contextlib

import perfstat

import paths
import procstat
import provenance
import setup

# Split along its leaf groups: the row schema, bfb's output parsers and the
# host-load sampler moved out and are re-exported here. `run_one` and `main`
# stay, because `fullrun` runs this file as a script: a module that imported
# `workloads` would get a second copy, whose dataset and policy globals were
# read from the environment before `main` parsed its arguments.
from bfb_output import (  # noqa: F401  re-exported
    PERCENTILES,
    WAIT_INDEX_FLOOR_S,
    background_of,
    latency_of,
    percentiles_us,
    phases_of,
    precision_of,
    time_to_green_floored,
    wall_qps_of,
)
from host_load import (  # noqa: F401  re-exported
    _OUR_SCRIPT_NAMES,
    _OUR_SCRIPTS,
    _OURS,
    FOREIGN_BUDGET_CORES,
    FOREIGN_NAME_PCT,
    CpuSample,
    _is_ours,
    _system_busy_s,
    cpu_sample,
    foreign_between,
    foreign_from_ps,
    foreign_load,
    load_pct,
    load_per_core_pct,
    read_load1,
)
from row_schema import Gate, LoadMode, Result, Status

ROOT = Path(os.environ.get("STRAWMANN_ROOT", Path(__file__).resolve().parents[2]))


def _find_bfb() -> Path:
    """Locate the pinned bfb binary.

    A single hardcoded default sent the ISA sweep looking under a path that has
    not existed on this machine for weeks, and every arm failed identically with
    a message naming that path. Searching the obvious places first makes the
    common case work and leaves $BFB as the override.
    """
    if os.environ.get("BFB"):
        return Path(os.environ["BFB"])
    for cand in (ROOT.parent / "bfb/target/release/bfb",
                 Path.home() / "Workspace/bfb/target/release/bfb",
                 Path.home() / "src/bfb/target/release/bfb"):
        if cand.exists():
            return cand
    return ROOT.parent / "bfb/target/release/bfb"


BFB = _find_bfb()

#: The dataset §4's table is written for, from the environment because
#: `fullrun.py --dataset` exports it into this subprocess. Every dataset-decided
#: parameter below (metric, width, corpus paths) derives from this name, so no
#: row can run against one dataset's corpus at another's dimension.
DATASET = os.environ.get("STRAWMANN_DATASET", "sift1m")


def use_dataset(name: str) -> str:
    """Choose the corpus for this process *and* every process it spawns.

    The mirror of `paths.use_data_dir`. `DATASET` is bound at import, before
    `fullrun.py` has parsed `--dataset`, so a process that imports and only then
    chooses holds the default — which `fullrun.py` did: every arm it spawned
    measured the right corpus while its own `required_capacity()` still answered
    for SIFT1M. Survivable only because SIFT1M needs the most of the three.

    Rebinding the globals covers this process and exporting `$STRAWMANN_DATASET`
    covers its children; doing both in one call is what stops them disagreeing.
    `METRIC` and `CREATE` too, or the new corpus's collections are created under
    the old corpus's distance.
    """
    global DATASET, METRIC, DIM, CREATE
    DATASET = name
    METRIC = os.environ.get("METRIC", paths.metric(name).capitalize())
    DIM = paths.dim(name)
    CREATE = ["--distance", METRIC, *collection_flags()]
    os.environ["STRAWMANN_DATASET"] = name
    return name


def use_oversampling_policy(name: str) -> str:
    """Bind the oversampling policy for this process and everything it spawns.

    The same two-part move as `use_segment_policy`, and for the same reason:
    the global covers this process and `$OVERSAMPLING_POLICY` covers the
    `workloads.py` subprocesses `fullrun.py` starts per arm. Two arms that
    disagreed here would be caught as STALE rather than as a wrong answer,
    which is a correct refusal of a run that should never have happened.
    """
    global OVERSAMPLING_POLICY
    OVERSAMPLING_POLICY = OversamplingPolicy(name)
    os.environ["OVERSAMPLING_POLICY"] = str(OVERSAMPLING_POLICY)
    return str(OVERSAMPLING_POLICY)


def use_run_context(harness: dict | None) -> None:
    """Bind the dataset and both policies a run was measured under, from its
    `run.json` harness stamp, so a render describes the run and not the shell.

    Every reader of `table()` sees these globals, and a render took them from
    the rendering process's environment: re-rendering the 0925 dbpedia page
    without `OVERSAMPLING_POLICY=matched` looked `bench6` up as the defaults'
    sweep, found none, and printed bench2's fp32 recalls in the SQ8
    matched-recall table; `compare.py` without the dataset described W11 with
    sift1m's volumes. A run from before the oversampling key measured the
    defaults.
    """
    h = harness or {}
    if h.get("dataset"):
        use_dataset(h["dataset"])
    use_oversampling_policy(h.get("oversampling_policy") or str(OversamplingPolicy.defaults))
    seg = (h.get("collection") or {}).get("segment_policy")
    if seg:
        use_segment_policy(seg)


def use_segment_policy(name: str) -> str:
    """Bind the segment policy for this process and everything it spawns.

    The same two-part move `use_dataset` makes and for the same reason: the
    globals cover this process, `$SEGMENT_POLICY` covers the `workloads.py`
    subprocesses `fullrun.py` starts per arm, and doing both in one call is
    what stops them from disagreeing. A run whose two arms disagreed here
    would not be caught by `compare.py` as a wrong answer — it would be caught
    as STALE, since the policy is hashed into every row, which is a correct
    refusal of a run that should never have happened.

    `CREATE` is rebuilt because it is `collection_flags()` frozen at import,
    and the policy is exactly which flags those are.
    """
    global SEGMENT_POLICY, CREATE
    SEGMENT_POLICY = SegmentPolicy(name)
    os.environ["SEGMENT_POLICY"] = str(SEGMENT_POLICY)
    CREATE = ["--distance", METRIC, *collection_flags()]
    return str(SEGMENT_POLICY)


def corpus() -> Path:
    """The converted base, resolved on call so `--data-dir` reaches it.

    A module constant would be bound at import, which is before the flag is
    parsed, so every row would keep naming the default root.
    """
    return paths.dataset(DATASET)[0]


def corpus_queries() -> Path:
    """§4.2's held-out queries, in the same `fbin` the fp64 oracle read.

    The ground truth is keyed to this file's checksum, so a search row that
    uses it and a recall sweep that uses it are talking about the same queries.
    """
    return paths.dataset(DATASET)[1]


#: Queries a search row issues. Far past where the latency distribution
#: stabilises, and small enough to keep a row to seconds.
QUERIES = int(os.environ.get("QUERIES", 50_000))
#: Exact search scans the whole collection per query, so it gets its own count.
EXACT_QUERIES = int(os.environ.get("EXACT_QUERIES", 2_000))
#: The open-loop arms only. Their length is `-n / offered rate`, so they shorten
#: as the engine speeds up — at `QUERIES` the sift1m 90% arm lasted 2.5 s, barely
#: over `MIN_ROW_S`, and a tail percentile wants tens of seconds. 200,000 puts
#: the arms at ~10-35 s here. Closed-loop rows keep `QUERIES`: they saturate by
#: construction, so no chosen rate sets their length.
OPEN_LOOP_QUERIES = int(os.environ.get("OPEN_LOOP_QUERIES", 200_000))

#: W12 only, and no longer cut. The 5,000 this held was there because an engine
#: with its payload index suppressed scans every point per query, so the full
#: set did not terminate in reasonable time. Nothing suppresses it since
#: 2026-09-03: `--skip-field-indices` is gone from both halves of the row and
#: both engines score the matching set from the index, so the reason for the cut
#: went with it while the cut stayed.
#:
#: What it cost was a row too short to be a measurement. At 5,000 the filtered
#: row came in under `MIN_ROW_S`, so `--min-duration` scaled it -- and the
#: factor it settled on *straddled* the threshold: 4x on strawmANN for 2.10 s
#: against 2x on Qdrant for 1.96 s, which is still short and was published
#: saying so. Measured at 9,512 and 5,105 qps, the full count puts the row at
#: 5.3 s and 9.8 s and needs no scaling at all; a row that never scales cannot
#: straddle, which is a stronger guarantee than `--n-pin` freezing whichever
#: side of 2 s the first pass happened to land on.
FILTERED_QUERIES = int(os.environ.get("FILTERED_QUERIES", QUERIES))
#: Points §4's table asks each loading row to upload. A *request*: the corpus
#: is the ceiling, and `upload_n()` applies it.
UPLOAD_N = int(os.environ.get("UPLOAD_N", 1_000_000))


def corpus_rows() -> int | None:
    """Rows the converted corpus actually holds, from its own fbin header.

    Not the descriptor's `n`, which is the size of the dataset upstream
    publishes: `dbpedia-openai-1m` declares 1,000,000 and its `base.fbin` holds
    990,000, because §4.2's query split is held out of the base. The difference
    is not cosmetic — bfb is *told* how many points to upload and slices the
    mmap unchecked (`fbin_reader.rs`), so asking for more than the file holds
    is a read past the end and a panic on the batch that crosses it.

    Resolved on call, so `--data-dir` reaches it. `None` when the corpus is not
    there: `workloads.py list` and every test that builds the table without a
    dataset on disk must still work, and a missing file is the preflight's
    error to report, not this function's.
    """
    if paths.is_text(DATASET):
        # A text corpus is uploaded whole from its `bfb/` layout, one point per
        # document; the descriptor's `n` is that count (`convert-beir` and
        # `synthesize-text` check it).
        return paths.text_n(DATASET)
    try:
        with open(corpus(), "rb") as f:
            head = f.read(8)
        return int.from_bytes(head[0:4], "little") if len(head) == 8 else None
    except OSError:
        return None


def upload_n() -> int:
    """`UPLOAD_N`, capped at what the corpus holds.

    SIFT1M holds exactly 1,000,000 rows, so this was invisible for as long as
    there was one dataset — the constant and the corpus agreed by coincidence,
    and the comment on W11 below states the coincidence as a fact ("`sift1m.fbin`
    holds exactly UPLOAD_N rows"). Every other corpus is smaller, so `--dataset`
    turned that coincidence into a panic on the first loading row.

    Capping rather than refusing: a row that uploads the whole corpus is the
    row §4 describes, and 100,000 points is what "load the corpus" means for a
    100,000-point dataset. `run.json` records what was actually uploaded.
    """
    rows = corpus_rows()
    return min(UPLOAD_N, rows) if rows else UPLOAD_N


def w12_n() -> int:
    """`W12_N`, capped the same way: W12 loads its 200k from the corpus too."""
    rows = corpus_rows()
    return min(W12_N, rows) if rows else W12_N
#: W11 only. The write volume is a *fraction* of the collection — a fifth
#: arriving during the search is the experiment — so a smoke run at reduced
#: `UPLOAD_N` must scale it. 200k writes into a 50k collection is a far heavier
#: workload, not a smaller W11: the pending tail dwarfs the graph.
W11_N = int(os.environ.get("W11_N", 200_000))


def w11_n() -> int:
    """`W11_N` held at its stated *ratio* to what was actually uploaded.

    The ratio is the experiment, and `--dataset` shrinks the collection without
    anyone touching a knob — so the expectation had to become arithmetic. It was
    already wrong: on dbpedia-openai-100K the unscaled row appended 200,000
    points to a 100,000-point collection and reported `write overlap 4%`, its
    writer absent for almost all of a row calling itself mixed read/write.

    Scaled by `upload_n() / UPLOAD_N`, so a reduced `UPLOAD_N` and a smaller
    corpus take the same rule and SIFT1M is untouched.
    """
    if UPLOAD_N <= 0:
        return W11_N
    return max(1, round(W11_N * upload_n() / UPLOAD_N))


#: W11 and W11-steady: the appender's batch size. Named rather than repeated as
#: a literal because the throttle below is denominated in *batches* per second,
#: so the two cannot be allowed to drift apart.
W11_BATCH = 100

#: How long each mixed row spreads its append over, in seconds.
#:
#: Unthrottled, bfb lands the whole append in the first few percent of the
#: search: measured 0.09 s of writing against a 14.5 s search on strawmANN (1%
#: overlap) and 1.0 s against 19.0 s on Qdrant (5%). Both rows then reported
#: "the writer covered under 90% of either search", and what they measured was
#: the rebuild the append provoked rather than a concurrent write -- which is
#: not what a row called "search bench2 while N synthetic points append" says
#: it is. The volumes are the experiment (W11 above `rebuild_ratio`, W11-steady
#: deliberately below it) so the throttle changes *when* the writes land, never
#: how many.
#:
#: One span per row, taken from the slower engine's measured search on sift1m
#: plus margin: W11-steady ran 19.0 s and W11 51.3 s. Fixed, and so is the
#: write rate they make at a given corpus size (1,900 and 3,300 points/s at
#: 1M): the rate is what the row measures. A corpus whose searches run longer
#: gets a shorter search (`W11_STEADY_QUERIES`, `W11_QUERIES`), not a longer
#: append, and the row is measured over the append alone. Reading the span
#: back off the previous search, as 0a3de76 did, set the rate from a search
#: the rate itself had set: 2,000 points/s on 0924, 200 on 0925, and about
#: 1,100 next (decisions, 2026-09-25).
W11_STEADY_SPAN_S = float(os.environ.get("W11_STEADY_SPAN_S", 25.0))
W11_SPAN_S = float(os.environ.get("W11_SPAN_S", 60.0))


#: Each mixed row's search runs until its append has ended and then
#: `W11_SEARCH_MARGIN` of the append's span more, and never past
#: `W11_MAX_SEARCH_S`; the row counts only the searches inside the append
#: (`write_window_qps`). Until 2026-10-06 it was a query count sized from the
#: previous pair's rate, which cannot follow an engine that speeds up between
#: pairs: strawmANN's sift1m W11 ran at 2.25x 0930's rate on 1006 and its
#: search covered 52% of the append (findings 3). `W11_SEARCH_N` is a count no
#: search reaches inside the bound, so the clock always ends it
#: (`run_search_until`).
W11_SEARCH_MARGIN = float(os.environ.get("W11_SEARCH_MARGIN", 0.25))
W11_MAX_SEARCH_S = float(os.environ.get("W11_MAX_SEARCH_S", 240.0))
W11_SEARCH_N = int(os.environ.get("W11_SEARCH_N", 100_000_000))


def w11_stop_at(t0: float, bg_t0: float | None, bg_t1: float | None) -> float:
    """When a mixed row's search stops, on the monotonic clock: the append's
    end plus `W11_SEARCH_MARGIN` of its span, or `W11_MAX_SEARCH_S` after the
    search started, whichever is first. While the append runs, the bound."""
    cap = t0 + W11_MAX_SEARCH_S
    if bg_t0 is None or bg_t1 is None:
        return cap
    # Never in bfb's first second: a SIGINT before it installs its handler
    # kills it with no output, and a writer that failed at once would then
    # leave a row that says nothing about why.
    return max(t0 + 1.0, min(cap, bg_t1 + W11_SEARCH_MARGIN * (bg_t1 - bg_t0)))


def run_search_until(cmd: list[str], stop_at, poll_s: float = 0.2) -> subprocess.CompletedProcess:
    """Run a bfb search and SIGINT it once the monotonic clock passes
    `stop_at()`, asked again every `poll_s` because the answer moves when the
    writer ends. bfb stops issuing on SIGINT, prints its summary, writes its
    JSON and `--jsonl-searches`, and exits 0.

    `clock_stopped` on the result says whether the SIGINT was sent: a search
    that finished its `-n` first, or failed, did not end on the clock, and
    the row's `search_stop` must not say it did."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    signalled = threading.Event()

    def watch() -> None:
        while p.poll() is None:
            if time.monotonic() >= stop_at():
                # Asked again at the last moment: `send_signal` does nothing to
                # a process `poll` has already reaped, and a search that ended
                # in between ended on its own `-n`, not on the clock.
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
                    signalled.set()
                return
            time.sleep(poll_s)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    out, err = p.communicate()
    watcher.join()
    done = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    done.clock_stopped = signalled.is_set()
    return done


def w11_append_rate(points: int, span_s: float) -> int:
    """Points per second the appender writes: `-T` batches of `W11_BATCH`."""
    return w11_throttle(points, span_s) * W11_BATCH


def w11_throttle(points: int, span_s: float) -> int:
    """bfb's `-T`, in batches per second, so `points` take at least `span_s`
    to append. Rounded down: a rate rounded up ends the append before the
    span, and the search it was sized for outlives the writer."""
    return max(1, math.floor(points / W11_BATCH / span_s))


#: W11-steady's write volume, as a fraction of the corpus, and below
#: `collection.rebuild_ratio` (0.10) on purpose. W11 sits at 0.20 on every
#: corpus, which crosses the ratio only if the tail builds up: since strawmANN
#: links appends in the background (1fb2e43, and from upserts since
#: 2026-09-30) that happens only where the writer outruns the drainer, as at
#: d=1536 (3,300 points/s against about 1,000 linked), and not at d=128 or
#: d=512. So W11 measures the engine's incremental path at the rate it can
#: sustain and its rebuild beyond it, whichever the corpus puts it in; this
#: row is the ordinary case, writes a rebuild would not answer anyway.
W11_STEADY_RATIO = 0.05


def w11_steady_n() -> int:
    return max(1, round(upload_n() * W11_STEADY_RATIO))


#: W12's keyword cardinality, and with it the selectivity of one value.
#:
#: docs/workloads.md W12 point 2 asks for two grades, 10% and 1% of the
#: collection, as separate rows -- "an engine that picks well at one
#: selectivity and badly at the other reports a single figure that is true of
#: neither", and Qdrant's dispatch turns on exactly that threshold.
#:
#: The spec writes the condition as an integer `tag` in 0-99. The load
#: generator cannot express that: its integer filter is
#: `tag >= random(0..range)`, whose selectivity is uniform in [0,1] *per query*
#: rather than fixed, so a row built on it measures a different regime on every
#: request. Its keyword filter can -- with `-k V` each of V values covers about
#: `1/V` of the points -- so the grades are keyword conditions and the spec's
#: substance (two fixed grades, ground truth per condition, a `min(k, |M|)`
#: denominator) is met by a different mechanism.
#:
#: It was 1000, which is a 0.1% grade, and only one of them.
W12_KEYWORDS = int(os.environ.get("W12_KEYWORDS", 100))

#: How many of `W12_KEYWORDS` the wide grade accepts.
#:
#: The row and its sweep arrive at slightly different selectivities here, and
#: both figures are right about different things. bfb draws the values *with
#: replacement* per query, so the row's ten draws over a hundred values cover
#: `100 * (1 - (1 - 1/100)^10)` = 9.56% on average. `recall.py`'s sweep fixes a
#: list of ten *distinct* keywords, which is 10% — measured at 20,023 of
#: 200,000, against 2,010 for the narrow grade.
#:
#: Half a percentage point of selectivity apart, which is inside the
#: distribution-level caveat the rows already carry and does not reach the
#: recall: `min(k, |M|)` is `k` on both sides at 10 against 20,023. What the
#: page reports is the measured `n_matching`, never this arithmetic.
W12_MATCH_ANY = int(os.environ.get("W12_MATCH_ANY", 10))

#: W12's collection, sized independently of `UPLOAD_N` because the filtered
#: row's cost is cardinality against corpus size. Here rather than a literal in
#: `table()` so `required_capacity` can see it — as a literal it did not, and a
#: smoke run advertised 70,000 and hit the engine's own capacity refusal.
W12_N = int(os.environ.get("W12_N", 200_000))


def collections_read_after_rows() -> set[str]:
    """Collections still read once the stable-row phase is over.

    Two things read after it: the recall sweeps (`recall.COLLECTIONS`) and the
    mutating rows, which `fullrun` defers past the sweeps. Everything else a
    row created is finished with, and on a resident engine "finished with" and
    "still costing its full capacity" are the same state until something drops
    it.

    Imported here rather than duplicated: the sweep set is `recall.py`'s to
    define, and a list of collection names kept in step by hand is the bug
    `upload_collections` already exists to prevent.
    """
    import recall
    live = set(recall.COLLECTIONS)
    for w in table():
        if w.background and w.query_collection:
            live.add(w.query_collection)
    return live


def collections_droppable_after_rows() -> list[str]:
    """Collections nothing reads again once the stable rows are done.

    `bench1` is the one that matters: W1 measures ingest into it and no row,
    sweep or later phase touches it again, so it holds a full arena — 7.08 GiB
    at the 1M tier — from the first row to process exit for a measurement that
    finished minutes earlier.
    """
    live = collections_read_after_rows()
    return [c for c in upload_collections() if c not in live]


def rows_writing_dead_collections() -> list[str]:
    """Upload rows whose collection nothing reads once the row is done.

    W1: it uploads `bench1` with `--skip-wait-index` and no later row, sweep
    or phase reads `bench1`. Qdrant indexes it in the background regardless,
    so the settle after W1 waited its full `ENGINE_IDLE_TIMEOUT_S` and gave
    up with the engine still on 7.0 of 8 cores (qd-dbp1m-perf-0924, every
    pass), and W2's Time-to-Green was measured while Qdrant was still building
    `bench1`'s index beside it. Nothing about that background work is W2's.

    So no settle follows these rows (`run_one`): `fullrun` drops the
    collection as soon as the row returns, which ends the work instead of
    waiting it out. A hand run of `workloads.py` that goes on to W2 should
    drop it first.
    """
    rows = table()
    late = collections_read_after_rows()
    out = []
    for i, w in enumerate(rows):
        c = collection_of(w)
        if not w.upload_only or c is None or c in late:
            continue
        if any(collection_of(x) == c for x in rows[i + 1:]):
            continue
        out.append(w.id)
    return out


def collections_droppable_after_sweeps() -> list[str]:
    """Swept collections nothing reads once their sweep is done.

    The mutating rows run after the sweeps and query `bench2` alone, so the
    quantized collections can go before W11 starts — which is exactly when a
    rebuild of the whole of `bench2` wants the memory.
    """
    keep = {w.query_collection for w in table() if w.background and w.query_collection}
    # Not created until their own phase, after this drop.
    keep |= isolated_collections()
    # Only what this corpus's table creates: `recall.COLLECTIONS` names every
    # collection a sweep can read, and h-and-m, which runs no W16, read back
    # and dropped a `bench16` it never had, 12 lines a night.
    made = set(upload_collections())
    return [c for c in collections_read_after_rows() if c not in keep and c in made]


def upload_collections() -> list[str]:
    """Every collection §4's table creates, in table order.

    `fullrun.py` reads back each engine's collection config after its arm, and
    the list it asked for was a literal in the conformance CLI's default. It
    named five of the seven, so `bench1` and `bench12` were missing from the
    report — the second of which is the collection W12's numbers are entirely
    about. Derived here so a row added to the table cannot be left out of the
    read-back by omission.
    """
    seen = []
    for w in table():
        a = [str(x) for x in w.args]
        if "--collection-name" not in a:
            continue
        name = a[a.index("--collection-name") + 1]
        if name not in seen:
            seen.append(name)
    return seen


def required_capacity() -> int:
    """Points the largest single collection will hold.

    The server preallocates one capacity for every collection (§3), so this is
    a max over collections, not a sum over rows. Two of them compete for it:
    `bench2`, which W2 fills and which W11 *and then* W11-steady append to, and
    `bench12`, which W12 fills on its own.

    Both W11 rows count. They append to the same collection in sequence, so
    leaving W11-steady out here left `bench2` 50,000 points short of what the
    last row needs, and the server refuses the row rather than growing.

    W16's `bench16` holds the whole bundle (`w16_n`). At full scale that is
    `upload_n()`, which `bench2` exceeds by its appends, so this figure, and
    the `max_segment_size` stamped from it, is the same with W16 as without;
    at a reduced `UPLOAD_N` it is the term that binds.
    """
    if paths.is_text(DATASET):
        return paths.text_n(DATASET)
    return max(upload_n() + w11_n() + w11_steady_n(), w12_n(), w16_n())


def w16_n() -> int:
    """Points W16 loads: every row of the bundle where the corpus ships
    filtered tests (`paths.tests_n`), else 0. Not capped by `UPLOAD_N`: a
    test's neighbours may be any row, so a prefix would score real hits as
    misses."""
    return paths.tests_n(DATASET) if paths.filtered_tests(DATASET) is not None else 0

def _cmdline_int(cmdline: str | None, flag: str) -> int | None:
    """The integer after `flag` in an engine's command line, or None."""
    words = (cmdline or "").split()
    for i, w in enumerate(words[:-1]):
        if w == flag and words[i + 1].isdigit():
            return int(words[i + 1])
    return None


def strawmann_start_requirements(comm: str, wanted: set[str],
                                 cmdline: str | None = None) -> list[str]:
    """What strawmANN must have been started with for the rows about to run.

    Printed on every invocation until 0925, including Qdrant's nine and the
    ones that ran neither W4 nor W11, and with a sum that left W11-steady out
    of a total that included it. Given the engine's command line it checks
    rather than advises: laion 0928 printed "must be started with --capacity
    125000" six times beside an engine started with exactly that.
    """
    if not comm.startswith("strawmann"):
        return []
    conns = _cmdline_int(cmdline, "--connections")
    io_threads = _cmdline_int(cmdline, "--io-threads") or 1
    capacity = _cmdline_int(cmdline, "--capacity")
    runs = lambda pred: not wanted or any(pred(r) for r in wanted)
    out = []
    # The socket demand, stated before the run rather than discovered as a
    # bare "transport error" on W4. bfb opens roughly `threads x
    # connections`; a server with fewer closes the excess before the HTTP/2
    # preface, and the client cannot tell that from an engine fault.
    text = paths.is_text(DATASET)
    # W15-sat drives the same saturating client as W4, so it is named for the
    # client rather than for W4: a BEIR run's preamble read "covers W4's".
    if runs(lambda r: r == "W4" or r.startswith("W4-") or r == "W15-sat"):
        want_sockets = 16 * W4_CONNS
        client = "the saturating client" if text else "W4"
        if conns is not None:
            have = io_threads * conns
            out.append(f"  ok  io_threads x connections = {have} covers {client}'s "
                       f"~{want_sockets} sockets"
                       if have >= want_sockets else
                       f"  !! io_threads x connections = {have}, under {client}'s ~{want_sockets} "
                       f"sockets: restart strawmann with --connections {want_sockets}")
        else:
            out.append(f"  -> {client} will open ~{want_sockets} sockets (-t 16 -c {W4_CONNS}). "
                       f"strawmann must be started with io_threads x connections >= "
                       f"{want_sockets}, e.g. --connections {want_sockets}")
    # Name the collection that actually binds, not one of the two. The
    # message used to explain the requirement with W11's arithmetic
    # regardless, so at a smoke scale it printed a correct number beside a
    # reason that did not produce it.
    if runs(lambda r: r in ("W2", "W11", "W11-steady", "W12-upload", "W15-upload",
                            "W16-upload")):
        need = required_capacity()
        # A text run loads its corpus and appends nothing: 1014's BEIR runs
        # explained 5,183 with W11's append arithmetic.
        # W16's whole bundle binds at a reduced `UPLOAD_N`, and the reason
        # named W11's arithmetic beside a figure that was W16's.
        bench2 = upload_n() + w11_n() + w11_steady_n()
        why = (f"W15 loads {upload_n():,} into {W15_COLLECTION}" if text
               else f"W16 loads {w16_n():,} into {W16_COLLECTION}"
               if w16_n() > max(bench2, w12_n())
               else f"W11-steady and W11 append {w11_steady_n():,} + {w11_n():,} on top of "
               f"W2's {upload_n():,} in bench2"
               if bench2 >= w12_n()
               else f"W12 loads {w12_n():,} into bench12")
        if capacity is not None:
            out.append(f"  ok  --capacity {capacity} covers {need:,} ({why})"
                       if capacity >= need else
                       f"  !! --capacity {capacity}, under the {need:,} needed ({why}): "
                       f"that row fails with RESOURCE_EXHAUSTED")
        else:
            out.append(f"  -> {why}, so the largest single collection reaches {need:,}. "
                       f"strawmann must be started with --capacity {need} or that row "
                       f"fails with RESOURCE_EXHAUSTED")
    return out


#: bfb opens roughly `threads x connections` sockets. `-t 16 -c 8` wants ~128;
#: a server with fewer closes the excess *before* the HTTP/2 preface, so the
#: client reports only `transport error` with no status. W4 lost an entire run
#: to that.
W4_CONNS = int(os.environ.get("W4_CONNS", 2))

#: W4's client: enough requests in flight to fill every server core on both
#: engines, each of which serves one request on one thread. W5, the quantized
#: rows and W12 ran at bfb's default of two until 2026-10-06, so they measured
#: two cores of either engine; a recall ladder takes its row's client, since
#: the rung is the row's reproduction check. The stamp's `client` holds it.
SATURATING_CLIENT = ("-p", 64, "-t", 16, "-c", W4_CONNS)

#: W9's client concurrency, eight by default. The override exists because at
#: `-p 1` the row is falsifiable: no engine can share a scan between queries, so
#: one above `aggregate_bandwidth / corpus_bytes` (119 qps on dbpedia-100K here)
#: is not scanning the corpus (validation 13).
W9_PARALLEL = int(os.environ.get("W9_PARALLEL", 8))


#: Pinned per §8.9 alongside the Qdrant version, recorded in every run, and
#: enforced: `check_bfb_pin` refuses a run whose checkout is not this commit.
#:
#: The patch that first set this pin is findings 32 — `--rps` reaped at most one
#: completion per rate-limiter tick, so every open-loop row measured the
#: generator's drain backlog. It was the one-commit fork `6f216634` until that
#: merged upstream as qdrant/bfb#172 (`0c1aafee`), and the fix is still in
#: everything since.
#:
#: Moved forward to `fc6632e5` on 2026-09-08, three commits on: #173, #174 and
#: #176, which add a serverless multi-collection benchmark mode. Advanced
#: rather than reverted because the whole of it is *additive* — `src/serverless/`
#: is new files and a new subcommand — and because the six shared files it
#: touches do not change the single-collection path §4's rows measure:
#:
#:   * `processor.rs` gains `request_count` / `request_size`, whose default
#:     implementations are the `total_items.div_ceil(get_batch_size())` and
#:     `get_batch_size()` that `stats.rs` used to inline. Same arithmetic, so
#:     the default processor's batch count and progress accounting are
#:     unchanged.
#:   * `client.rs` makes `retry_with_clients` generic over the client type so
#:     the serverless client can share one retry policy. Same policy.
#:   * `args/mod.rs` adds the `serverless` subcommand and widens
#:     `parse_number`'s visibility.
#:
#: Verified by reading the diff rather than assumed from the titles: "KeywordIndex
#: builder" in #176 is the serverless collections module, not the field index
#: W12 depends on, which bfb still builds the same way.
#:
#: Moved forward to `29240511` on 2026-10-02, seven commits on: #177 to #183,
#: multivector and hybrid (prefetch, fusion) queries, `--acorn`, and a
#: serverless fix. Advanced for the same reason: none of it changes a request
#: §4's rows send, which are dense, file-sourced, unfused and without prefetch:
#:
#:   * `search/from_config.rs`, the path every dataset-sourced row takes
#:     (`search --file`), moves the search params into `search_params()`
#:     unchanged and builds the dense query through `DenseQuery::Single`'s
#:     `into_vector_input`, which is the same `VectorInput::new_dense`.
#:     Prefetch and fusion are taken only when a config asks for them.
#:   * `--acorn` and `--acorn-max-selectivity` default off and are read only
#:     there; with the flag off the request carries no ACORN params.
#:   * `generators/queries.rs` keeps `FromStart` at `req_id % n` and
#:     `RandomSample` per element, so W5's batch reasoning (`search_config`)
#:     still holds; filter generation is untouched.
#:   * `search/from_args.rs` builds the same dense `VectorInput` earlier.
#:   * `Cargo.lock` moves `qdrant-client` 1.16.1-dev from rust-client
#:     `31b5f12` to `18002ab`, whose one commit (#297) is serverless only.
#:
#: A pin move is still a change of instrument. Rows measured under `fc6632e5`
#: and rows measured under this one carry different `bfb_pin` stamps, and
#: `compare.py` reads that stamp — which is the mechanism working, not a
#: problem to route around.
#: Moved forward to `caaeeef` on 2026-10-07, one commit on: #185, the `kind:
#: text` request (BM25 over a text index) and `scoring`/`lowercase`/`stopwords`/
#: `stemmer` on text payload fields, which W15 needs. Read for what it changes
#: in a request §4's other rows send:
#:
#:   * `search/from_config.rs` takes the query as one `MainQuery`, a vector or a
#:     text query, where it took a vector; a dense request still builds
#:     `Query::new_nearest` from the same `VectorInput`, with the same `using`.
#:     `--search-quality` and `--prefetch` are refused only with a text request.
#:   * `collection/from_config.rs` sends the new text index options only when a
#:     field sets them; no field of §4's other rows does.
#:   * `Cargo.lock` moves `qdrant-client` 1.16.1-dev from rust-client `18002ab`
#:     to `71143d8` (qdrant/rust-client#299): the proto regenerated from Qdrant
#:     dev, which adds fields and changes no field a dense request sets.
#: Moved forward to `22e5481` on 2026-10-12, one commit on: #186, which only
#: moves `Cargo.lock`'s `qdrant-client` from rust-client `71143d8` to `637cee6`
#: (qdrant/rust-client#301) and fixes the one test that read `TextQuery.k`.
#: qdrant#11012 nested `TextQuery`'s `k` and `b` in `scoring.bm25` and reserved
#: their old fields 2 and 3, which a current Qdrant drops, so under `caaeeef`
#: every W15 ladder row would have run Qdrant at 1.2 / 0.75. The builder bfb
#: calls kept its signatures, so no request code changed, and the rest of the
#: regenerated proto adds only `Datatype.Turbo16`, which no row sends.
#: Moved forward to `96fd5f0` on 2026-10-12, two commits on: #187 updates the
#: Rust dependencies and #188 adds a Dependabot config. Read in `Cargo.lock`:
#: `qdrant-client` stays at rust-client `637cee6`, and `tonic`, `prost` and
#: `rand_core` are unchanged, so no request a row sends is encoded differently.
#: The client's transport moves (`tokio` 1.52.3 to 1.53.2, `h2` 0.4.13 to
#: 0.4.20, `hyper` 1.9.0 to 1.12.0), which can shift client-side overhead, and
#: `parquet` 59 to 60 reads dataset files only. `self_update.rs` formats a
#: digest for `sha2` 0.11. A different instrument all the same, which the
#: `bfb_pin` stamp records.
#: Moved forward to `d2a6b6c` on 2026-10-13, one commit on: #189 moves
#: `Cargo.lock`'s `qdrant-client` to rust-client `0309260` (#302), whose only
#: change is qdrant#11112 renumbering `TextQuery`'s `scoring` oneof from 4 to
#: 2. A Qdrant before 1cb0f1800 holds field 2 reserved and drops it, so this
#: pin needs a BM25 Qdrant at or after that commit, or the k1/b ladder runs at
#: the defaults with no error, as under qdrant#11012. No other request moves.
#: Moved forward to `1498125` on 2026-11-13, two commits on: #193 sends a
#: dataset condition's `match` string as a keyword match (qdrant-client's
#: `From<String>` made one with whitespace a full-text match), and adds
#: `match_any` and `match_text`; #190 adds an example. `Cargo.lock` is
#: unchanged, so the client, its codec and every request a row sends outside
#: `src/dataset/conditions.rs` (W16's conditions) are the same bytes. It flips
#: `paths.BFB_SENDS_KEYWORD_MATCH`, which puts h-and-m's W16 rows in its table.
#: Moved on 2026-12-12 to `4a5ae54`, the head of qdrant/bfb#198 (`mmr` and
#: `formula` on dense requests) stacked on #197 (`--delete`), both drafts, so
#: W23 and W25 can run before they merge. Their base is dev at 8cbc479, three
#: commits past 1498125: #194's text prefetch stages, #195's dataset text
#: pairing and #196's nDCG. `Cargo.lock` is unchanged and none of the five
#: touches a request an older row sends.
BFB_PIN = ("qdrant/bfb#198 @ 4a5ae54 (mmr and formula, stacked on #197's --delete, "
           "off dev 8cbc479: #194-#196 on top of #193's keyword match strings, "
           "#189's TextQuery oneof at field 2 for qdrant#11112, #187's dependency "
           "update, #185's text requests and #172, findings 32's --rps reaping fix)")

#: The short hash inside `BFB_PIN`, which is what the checkout is checked
#: against. Written once, parsed once, rather than repeated.
BFB_COMMIT = "4a5ae54"
BFB_CLIENT = "qdrant-client 1.16.1-dev (git dev branch)"
HARNESS_CLIENT = "qdrant-client git 0309260 (dev, qdrant/rust-client#302 merged, 1.16.1-dev line)"

#: bfb's per-request `--timeout`, in seconds. docs/workloads.md §2 quotes it.
BFB_TIMEOUT_S = int(os.environ.get("BFB_TIMEOUT_S", 60))


def stale_bfb_binary(repo: Path) -> str | None:
    """Why this binary cannot have been built from the pinned commit, or None.

    The checkout being right is not the binary being right, and moving the pin is
    when the two come apart: `git checkout` was instant and
    `cargo build` was not, so for several minutes `check_bfb_pin` passed against a
    binary five days older than the commit it vouched for.

    One-way and therefore cheap: older than the commit definitely did not come
    from it, newer only might have. Nothing here rebuilds anything. Silent when
    either timestamp is unavailable — the absence of a check is not a verdict.
    """
    if not BFB.exists():
        return None
    r = subprocess.run(["git", "-C", str(repo), "show", "-s", "--format=%ct",
                        BFB_COMMIT], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip().isdigit():
        return None
    committed = int(r.stdout.strip())
    built = BFB.stat().st_mtime
    if built >= committed:
        return None
    why = (f"bfb at {BFB} was built {time.strftime('%Y-%m-%d %H:%M', time.localtime(built))}, "
           f"before {BFB_COMMIT} was committed "
           f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(committed))}.\n"
           f"  The checkout is pinned but the binary is not built from it, so "
           f"every row would be stamped with code that did not produce it.\n"
           f"  `cargo build --release --manifest-path {repo}/Cargo.toml`\n"
           f"  (or BFB_PIN_LAX=1 to measure with this one anyway)")
    if os.environ.get("BFB_PIN_LAX"):
        print(f"!! {why}", file=sys.stderr)
        return None
    return why


def check_bfb_pin() -> str | None:
    """Why this bfb checkout may not produce a published row, or None.

    §9 pins the toolchain because "a benchmark that silently changes its load
    generator is not a benchmark", and nothing enforced that for the one tool
    that generates every number: `BFB_PIN` was a string in this file and the
    binary was whatever had last been built next door. The two disagreeing is
    not a caveat — the stamp in `run.json` would name a commit that did not
    produce the row.

    Skipped when the checkout cannot be found or is not a git tree (a released
    tarball, CI): silence there is the absence of a check, and the run stamps
    what it was told. `BFB_PIN_LAX=1` downgrades a mismatch to a warning, for
    bisecting the generator itself.
    """
    repo = BFB.parent.parent.parent if BFB.parent.name == "release" else BFB.parent
    if not (repo / ".git").exists():
        return None
    head = provenance.git_head(repo)
    if head is None:
        return None
    if head.startswith(BFB_COMMIT):
        return stale_bfb_binary(repo)
    why = (f"bfb at {repo} is {head[:8]}, and this harness is pinned to "
           f"{BFB_PIN}.\n  Every row would be stamped with a commit that did not "
           f"produce it.\n  `git -C {repo} fetch origin dev && git -C {repo} "
           f"checkout {BFB_COMMIT} && cargo build --release` — it is plain "
           f"upstream now.\n  (or BFB_PIN_LAX=1 to measure with this one anyway)")
    if os.environ.get("BFB_PIN_LAX"):
        print(f"!! {why}", file=sys.stderr)
        return None
    return why


def arm_started(results: Path, now: str | None, session: str | None) -> str | None:
    """When this arm started, not when its last phase did.

    `provenance.collect` stamps `started` with the time it runs, and `run.json`
    is rewritten wholesale by every `workloads.py` invocation. `fullrun` calls
    it more than once per arm — the mutating rows are deferred past the recall
    sweeps and run as a second invocation — so `started` recorded the *last*
    call. That made a sift1m Qdrant arm look like it ran in seven
    minutes: the field said 21:29:30Z and the arm's first row was measured at
    21:11:46Z.

    So the earliest stamp within one `--session` wins, and a new session starts
    over. Keying on the session rather than on the file's existence is what
    stops a re-run of the same label inheriting the previous run's start —
    tonight's db100k re-run wrote the directory its failed attempt had left.
    """
    prev = results / "run.json"
    if not session or not prev.exists():
        return now
    try:
        old = json.loads(prev.read_text())
    except (OSError, json.JSONDecodeError):
        return now
    if old.get("session") != session:
        return now
    return min((s for s in (old.get("started"), now) if s), default=now)


def foreign_dataset(results: Path, dataset: str) -> str | None:
    """Why `results` must not be written by a run of `dataset`, or None.

    `rows.json` merges in place and `run.json` is rewritten wholesale, so a label
    reused for a second corpus ends up holding whichever rows the two runs did
    not both measure, stamped with the newer dataset — and nothing downstream can
    separate them again. `compare.stale_reasons` compares two *labels*, and both
    halves of this one agree with themselves.

    The same rule `recall_path` and `report.default_out` apply one and two
    directories down. Refused rather than bannered, and before anything is
    written: there is no correct reading of a merged directory. An unreadable or
    dataset-less `run.json` is not evidence of a conflict and does not refuse.
    """
    meta = results / "run.json"
    if not meta.exists():
        return None
    try:
        prev = (json.loads(meta.read_text()).get("dataset") or {}).get("name")
    except (OSError, json.JSONDecodeError):
        return None
    if prev is None or prev == dataset:
        return None
    return (f"it holds {prev} rows and this run measures {dataset}; rows.json "
            f"merges in place, so the two corpora would be indistinguishable "
            f"afterwards. Use another label (--strawmann-label/--qdrant-label, "
            f"e.g. {results.name}-{dataset}) or delete the directory.")


#: `--session`, for the rows measured by this invocation. Module-level because
#: it is a property of the process, not of any one row, and threading it
#: through `run_one` to `Result` would put it in eight signatures that have no
#: other use for it.
SESSION: str = ""


def harness_stamp() -> dict:
    """What the harness itself was when it measured, written into `run.json`.

    Two result sets are only comparable if the same table produced them, and
    the table changes: the metric default moved from cosine to Euclid, the
    query source moved from random vectors to the dataset's held-out set, and
    the published tables were built from runs taken before both changes with
    nothing in them that said so. `compare.py` refuses to ratio two labels
    whose stamps disagree on any of the fields that change what a row means,
    and treats a missing stamp as a disagreement.
    """
    def git(*args: str) -> str | None:
        return provenance.run_out(["git", *args], cwd=ROOT) or None

    return {
        "commit": git("log", "-1", "--format=%H", "--", "bench/harness/workloads.py"),
        "head": provenance.git_head(ROOT) or None,
        "dirty": bool(git("status", "--porcelain", "--", "bench/harness")),
        "dataset": DATASET,
        "metric": METRIC,
        "query_source": {w.id: ("dataset:" + w.query_strategy if w.query_collection
                                else "random") for w in table() if not w.upload_only},
        "upload_n": upload_n(), "w11_n": w11_n(), "w12_n": w12_n(),
        "queries": QUERIES, "exact_queries": EXACT_QUERIES,
        # The settle discipline, as the numbers that define it rather than a
        # bare flag: changing the threshold or the window changes how much of
        # an engine's background work lands in the next row.
        "engine_settle": {"cores": ENGINE_IDLE_CORES,
                          "window_s": ENGINE_IDLE_WINDOW_S,
                          "stable": ENGINE_IDLE_STABLE,
                          "timeout_s": ENGINE_IDLE_TIMEOUT_S,
                          # Rows followed by a drop rather than a settle. It
                          # moves the row after them (W2 no longer shares the
                          # engine with W1's background index build), so it
                          # is part of what a settle *is*.
                          "dropped_not_settled": rows_writing_dead_collections()},
        "filtered_queries": FILTERED_QUERIES,
        # Hashed: the grades are what a W12 row *is*. `w12_n` alone was
        # recorded and not hashed, and the keyword count and match-any width
        # were not recorded at all, so W12-sel1 at 1% (`W12_KEYWORDS=100`) and
        # at 0.1% (`1000`, its value before) hashed alike and ratioed against
        # each other. Only where W12 runs, so no text corpus's stamp moves.
        **({"w12": {"n": w12_n(), "keywords": W12_KEYWORDS, "match_any": W12_MATCH_ANY}}
           if not paths.is_text(DATASET) else {}),
        # Hashed: the write rate is what the mixed rows measure, and 0925's
        # moved 10x on a harness change with nothing in the stamp to say so.
        "w11_append_rate": {"W11-steady": w11_append_rate(w11_steady_n(), W11_STEADY_SPAN_S),
                            "W11": w11_append_rate(w11_n(), W11_SPAN_S)},
        # Provenance, not hashed: the spans make the rate above, and the
        # search length is a rate's denominator, as `-n` is on every row. Not
        # hashed either for the search's bound: the row is the append's
        # window whatever outlives it, and each row records its coverage.
        "w11_spans_s": {"W11-steady": W11_STEADY_SPAN_S, "W11": W11_SPAN_S},
        "w11_search": {"until": "append end", "margin": W11_SEARCH_MARGIN,
                       "max_s": W11_MAX_SEARCH_S},
        "bfb_pin": BFB_PIN, "bfb_timeout_s": BFB_TIMEOUT_S,
        "collection": collection_settings(),
        # Hashed, so the two quantized experiments can never share a table.
        "oversampling_policy": str(OVERSAMPLING_POLICY),
        "ef": {w.id: ef_of(w) for w in table() if not w.upload_only},
        # Hashed: requests in flight decide how many cores a row can use, and
        # W5 moved 3.6x on them with nothing in the stamp to say so.
        "client": {w.id: [client_concurrency(w)[k] for k in
                          ("client_parallel", "client_threads", "client_connections")]
                   for w in table() if not w.upload_only},
        "qps_definition": ("n_queries / duration_secs from bfb's JSON (qps_bfb_median kept beside it); "
                           "a mixed row's is the searches completed while its writer ran over the "
                           "writer's span (qps_basis write-window, qps_search the whole search)"),
    }


#: The `run.json` fields two labels must agree on before their rows can be
#: ratioed. Each changes what the row *is*: a cosine collection is not a Euclid
#: one, a random query is not a dataset query, a Qdrant collection in eight
#: segments below its indexing threshold is a plain scan.
#: `compare.stale_reasons` checks them per label; `stamp_hash` folds them into
#: every row.
#:
#: **A key here has to earn the invalidation of every published row**, since
#: adding one changes `stamp_hash` for all of them. `perf` and `dataset` do not
#: earn it: both are already guarded elsewhere (`perf_set` on the row,
#: `dataset.name` in `stale_reasons`), so adding them would only make unchanged
#: rows report themselves as re-run. `engine_settle` does: it moves the row
#: after an upload by up to 1.7x — Qdrant's W3 went 1,180/2,013/1,402 to
#: 1,951/1,965/1,977 when it landed (findings 44), inverting the headline — and
#: the affected row carries no local signal, so without it `regression.py`
#: serves a 28.16% floor over rows whose spread is 0.66%.
STAMP_KEYS = ["metric", "query_source", "upload_n", "w11_n", "queries",
              "exact_queries", "collection", "ef", "bfb_pin", "engine_settle",
              "oversampling_policy", "w11_append_rate", "client", "w12"]

#: Keys that did *not* earn the invalidation above, so a stamp from before one
#: of them hashes exactly as its rows were hashed when they were measured.
#: `oversampling_policy` (19b1761) names a knob that did not exist before it:
#: every earlier run measured Qdrant's defaults, and nothing about those rows
#: changed. Hashed as `None`, it turned every pre-19b1761 run's own rows into
#: "re-run under a different harness" against its own `run.json`, and the
#: 0921 and 0908 sift1m pages lost every ratio on re-render. Across eras the
#: label-level check still refuses: `None` against `defaults` is STALE.
#: `w11_append_rate` likewise: every run before it recorded no rate, and its
#: rows are still its rows. `client` too: a run before it is still the run it
#: was, and the label-level check refuses a ratio across the two eras.
#: `w12` as well, and a new key rather than `w12_n` hashed: every stamp
#: already records `w12_n`, so hashing it would re-key every published row.
STAMP_KEYS_SINCE = ("oversampling_policy", "w11_append_rate", "client", "w12")


def stamp_hash(stamp: dict) -> str:
    """One row's identity under the harness: `STAMP_KEYS`, hashed.

    `run.json` carries the stamp of the *last* invocation and `rows.json`
    merges rows in place, so after `workloads.py run <uri> <label> W3` the file
    holds one row measured under today's harness beside twenty measured under
    whatever it was before, and the label-level stamp vouches for all of them.
    Each row therefore carries a hash of the stamp it was measured under, so a
    comparison can refuse the rows the stamp does not describe. The `-n` a row
    actually ran with is *not* part of it: qps is a rate, and `--min-duration`
    doubles `-n` for the faster engine only, by design. It is recorded on the
    row (`n_requested`) and noted when it differs from the table's.
    """
    import hashlib
    key = {k: stamp.get(k) for k in STAMP_KEYS
           if k in stamp or k not in STAMP_KEYS_SINCE}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]






class Placement(StrEnum):
    """Where a collection's vectors live, as `--memory-vectors` asks for it.

    Provenance rather than configuration: the engines do not offer the same
    set, and `cached` is the only one both can serve, so the report shows the
    storage and memory rows per engine instead of comparing them.

    Note `pinned` is one of two unrelated vocabularies using that word: this
    one, and `RpsSource`, where it means the offered rate came from
    `--rps-reference` rather than the engine's own measured saturation.
    """

    cold = "cold"
    cached = "cached"
    pinned = "pinned"


class OversamplingPolicy(StrEnum):
    """Which of the two quantized experiments a run is.

    Qdrant's SQ8 rescore pool is `limit`-sized and strawmANN's is
    `max(asked, ef)` (decisions.md §5), so at `limit` 10 and `ef` 128 Qdrant
    rescores ten nodes of a 128-node walk and strawmANN rescores all of them.
    That is why §7.4 refuses the three quantized rows a ratio: the engines are
    not at equal recall. Measured (findings 42), the gap is the pool and nothing
    else, and `oversampling 2` recovers ~90% of it, at which point Qdrant
    reaches 0.9888 against strawmANN's 0.9891.

    So the refusal at defaults is measuring a *default*, and a run that tunes
    the knob is measuring something else. Both are worth having and they are not
    one table, which is the same answer `SegmentPolicy` gives to the same
    question (findings 39, decisions.md). The policy is stamped into every row,
    so `compare.py` refuses a ratio across the two as STALE.

    `defaults`  each engine's own pool. What a user gets, and the state §7.4's
                equal-recall rule correctly refuses to ratio.
    `matched`   `--quantization-oversampling 2` on the quantized search rows
                that do not already name one.
    `pool`      `--quantization-oversampling ef / limit` on every quantized
                search row, replacing the row's own: Qdrant's pool becomes
                `ef`-sized, which is strawmANN's `max(asked, ef)` already, so
                the two engines rescore the same number of candidates. The
                `matched` 2 recovers ~90% of SQ8's gap and cannot reach
                binary's or PQ's at all (findings 4: Qdrant's binary recall is
                flat at 0.907 from `ef` 128), because a pool of 20 or 40 is not
                a pool of 128 (decisions, 2026-09-25).

    The flag is sent to **both** engines and moves only one, which is the
    finding rather than an asymmetry in the harness: strawmANN's stage 1 is
    already `max(asked, ef)`, so at `ef` 128 an `asked` of 20 changes nothing,
    while Qdrant's pool goes from 10 to 20. A policy that sent it to Qdrant
    alone would be the harness choosing sides; this sends one request to both
    and records what each did with it.
    """

    defaults = "defaults"
    matched = "matched"
    pool = "pool"


class SegmentPolicy(StrEnum):
    """Which of the two Qdrant experiments a run is.

    Segments are Qdrant's intra-query parallelism, and the count is worth most
    of a headline: on dbpedia-openai-1m, forcing one segment moved Qdrant's
    saturating row 1,237 -> 2,584 qps and its single-query row 584 -> 353, while
    strawmANN stayed within 0.8% of itself (decisions.md).

    `equal-work`   one populated graph, so `ef` means the same on both sides,
                   which is what §8's T3 licensing needs. Needs
                   `max_segment_size` above the corpus, not just `--segments 1`
                   (findings 39). Answers: whose code is faster on the same
                   index structure.
    `as-deployed`  Qdrant's `default_segment_number: 0`, resolved to the CPU
                   count. What a user runs, and legitimately not strawmANN's
                   recall at a fixed `ef` — so compare at matched recall there.

    Two experiments, never one table. Stamped into `collection_settings()` and
    hashed into every row, so `compare.py` refuses a ratio across them as STALE.
    Unrelated to `setup.Profile.as_deployed`, which is the scheduler.
    """

    equal_work = "equal-work"
    as_deployed = "as-deployed"


class RpsSource(StrEnum):
    """Where an open-loop row's offered rate came from.

    §4's arms are a fraction of "measured saturation", and taken per engine
    that puts the two arms at two different offered loads — the error the
    fixed rates existed to avoid. `pinned` says one reference was used for
    both; `own` says this engine's own W4.
    """

    pinned = "pinned"
    own = "own"


class Direction(StrEnum):
    """Whether two instruments agree on which engine is ahead."""

    #: Both put the same engine ahead across every pair.
    same = "same"
    #: Both put the *other* engine ahead across every pair.
    opposite = "opposite"
    #: The pairs disagree among themselves — not a verdict about either
    #: engine, and unrelated to `Gate.mixed` despite the shared word.
    mixed = "mixed"




@dataclass(frozen=True)
class TextSpec:
    """What a W15 row does on bfb's config path (decisions.md, 2026-10-07)."""

    #: `upload` (the corpus, and its text index built) or `search`.
    kind: str
    #: BM25's `k1` and `b` the query sends, `None` for the server's 1.2 / 0.75.
    k1: float | None = None
    b: float | None = None
    #: Filter every query to one of the two parity values (`TEXT_PARITY_KEY`):
    #: half the points, the other half's statistics still counted.
    parity_filter: bool = False


@dataclass(frozen=True)
class Workload:
    """One row of §4's table."""

    id: str
    purpose: str
    args: list[str]
    #: Rows that only load data. They produce no qps and are excluded from the
    #: comparison, but their timing is the W1/W2 measurement.
    upload_only: bool = False
    #: The collection whose queries come from the dataset; `None` keeps bfb's
    #: legacy flag path, where every query is `random_dense_vector(rng, dim)`.
    #:
    #: Not a tuning knob. Uniform random vectors sit where no SIFT data lives,
    #: so their traversal is not a real query's and the recall measured on the
    #: real query set does not describe it — which made every joined
    #: recall/throughput pair unsound. `bfb search --file <yaml>` fixes it.
    query_collection: str | None = None
    #: How the config path walks the query file. `from-start` is `req_id % n`
    #: for *every element of a batch* (bfb `generators/queries.rs`
    #: `gen_dense_vector`), so a `--search-batch-size 16` row sends sixteen
    #: copies of one query per request. `random-sample` draws each element
    #: independently, which is the only way the config path yields distinct
    #: dataset queries inside one batch. W5 uses it; see `table()`.
    query_strategy: str = "from-start"
    #: A second bfb invocation run *concurrently* with this row's own. W11 is
    #: the only user: it appends while `args` searches, which is what "mixed
    #: read/write" means and what one sequential bfb process (upload, then
    #: search) never measured.
    background: list[str] | None = None
    #: W12: the payload condition every query carries, as
    #: `(field, cardinality, match_any)`. `match_any` of `None` matches one
    #: value, so the selectivity is `1/cardinality`; an integer matches any of
    #: that many drawn values.
    #:
    #: Only the config path can send a dataset query *and* a filter, which is
    #: what makes a filtered row's recall joinable at all: the flag path's
    #: queries are `random_dense_vector`, and a recall measured on the real
    #: query set does not describe uniform random vectors (see
    #: `query_collection`).
    keyword_filter: tuple[str, int, int | None] | None = None
    #: Whether a recall sweep of `query_collection` describes this row. False
    #: for W11, whose collection is being mutated while it searches: the sweep
    #: measured a different corpus and joining it would borrow a number.
    recall_joinable: bool = True
    #: Why this row gets no ratio, when that is by design rather than by a
    #: missing measurement. `compare.py` prints it in place of "recall
    #: missing", which is what W11 said for as long as it existed and which
    #: reads as a sweep someone forgot to run.
    ratio_policy: str = ""
    #: A payload index is a precondition of a filtered row, not a tuning
    #: choice: Qdrant picks its path by filter cardinality, not by whether an
    #: index exists, so without one a low-cardinality filter checks every point
    #: — a full scan wearing a filtered search's name. `compare.py` reads the
    #: index state back out of `collections.json` and refuses the row unless the
    #: engine says it built one, because the failure is an engine quietly not
    #: doing what it was asked.
    needs_payload_index: bool = False
    #: §4's open-loop arms offer "R x measured saturation", R in {0.5,0.7,0.9}.
    #: Saturation is a property of the engine, so the row carries the fraction
    #: and the runner resolves it against W4's qps in the same session. A row
    #: with a fraction and no `--rps` is unrunnable on purpose: no default rate
    #: means anything.
    rps_fraction: float | None = None
    #: W15: a row on bfb's config path for a text corpus, uploaded from its
    #: `bfb/` layout or searched with `kind: text` (`TextSpec`).
    text: TextSpec | None = None
    #: W16: a row on bfb's config path over the dataset's own vector-db-benchmark
    #: bundle, `upload` (vectors, whole payload, field indexes) or `search` (each
    #: query under its own test's condition). See `tests_table`.
    dataset_tests: str | None = None
    #: A Qdrant feature beyond §4's table (`feature_table`): the row's own
    #: collection, uploaded or searched on bfb's config path.
    feature: FeatureSpec | None = None


def flags(*parts: object) -> list[str]:
    return [str(p) for p in parts]


def payload_index_suppressed(w: Workload) -> bool:
    """The row told bfb not to create field indices, so the engine has none.

    The one direction in which the harness's *intent* is evidence: asking for
    no index guarantees there is none, while asking for one guarantees nothing,
    which is why `Workload.needs_payload_index` reads the engine back instead
    of trusting the flags. No row in the table passes `--skip-field-indices`
    since 2026-09-03, when strawmANN began answering `CreateFieldIndex` and W12
    dropped the flag, so this is False on every current row. It stays because
    rows measured before then were suppressed, and a hand-built row could be.
    """
    return "--skip-field-indices" in w.args


#: Collection settings passed explicitly to every collection-creating row, so
#: both engines are asked for the same thing and the request is on record. bfb
#: forwards them into `optimizers_config`/`hnsw_config` in kilobytes; strawmann
#: accepts the same fields (inert for the thresholds — it always builds the
#: graph). Recorded in `run.json` under `collection`.
#:
#: The thresholds mean "index everything, scan nothing", and they are 10 KB
#: rather than a size chosen per tier because an absolute size stops applying at
#: the next tier up. Qdrant's own 10,000 KB default left W0 — 1M x d=4, 2 MB per
#: segment — with no HNSW graph at all, so the row that exists to isolate
#: traversal cost compared a graph against a scan; 1000 KB fixed the 1M tier and
#: the same bug returned at 100k, unindexing 27,500 of 100,000 points and
#: reading 6.05x. 10 is Qdrant's floor ("value 1 invalid, must be 10 or larger",
#: a create-time error that would fail every row on the arm) and still far under
#: any bench segment at any tier.
QDRANT_MIN_FULL_SCAN_KB = 10

#: Which experiment this run is. `equal-work` is the default because it is
#: what §8's comparative licensing needs; `as-deployed` is the one a reader
#: asks about and the one no ratio at equal `ef` is available for.
#: Read from the environment so a `workloads.py` subprocess inherits what
#: `fullrun.py` bound, exactly as the segment policy does.
OVERSAMPLING_POLICY = OversamplingPolicy(
    os.environ.get("OVERSAMPLING_POLICY", OversamplingPolicy.defaults))

SEGMENT_POLICY = SegmentPolicy(os.environ.get("SEGMENT_POLICY",
                                              SegmentPolicy.equal_work))

#: The segment target asked of Qdrant, or None to ask for nothing and take its
#: own default. `SEGMENTS` remains an escape hatch for a one-off, and setting
#: it does not rename the experiment -- a run that overrides the number is
#: still whichever policy it declared, and the number is stamped beside the
#: name so the two cannot silently disagree.
def segments() -> int | None:
    env = os.environ.get("SEGMENTS")
    if env:
        return int(env)
    return 1 if SEGMENT_POLICY is SegmentPolicy.equal_work else None
INDEXING_THRESHOLD_KB = int(os.environ.get("INDEXING_THRESHOLD_KB", 1))
FULL_SCAN_THRESHOLD_KB = max(QDRANT_MIN_FULL_SCAN_KB,
                             int(os.environ.get("FULL_SCAN_THRESHOLD_KB",
                                                QDRANT_MIN_FULL_SCAN_KB)))
#: W12's collection takes Qdrant's shipped full-scan threshold instead. Qdrant
#: decides between scanning a filter's matches and walking the graph by the
#: filter's cardinality against this threshold (`read_view/dispatch.rs`), and
#: at 10 KB that is 5 points at d=512: every W12 filter walked the graph, which
#: is not how Qdrant ships, while strawmANN's plan ignores the setting. bench12
#: is far above 10,000 KB at every tier, so its graph is built all the same.
W12_FULL_SCAN_THRESHOLD_KB = int(os.environ.get("W12_FULL_SCAN_THRESHOLD_KB", 10_000))
#: And W12's searches let Qdrant use ACORN, which it ships per request and off
#: by default (`acorn.enable`, `max_selectivity` 0.4). strawmANN's plan takes
#: its ACORN-1 two-hop walk on its own, so without the flag sel10 compared one
#: engine with ACORN against the other without it: recall 0.77 to 0.87 against
#: 0.94 to 0.99 at `ef` 32. strawmANN skips the field.
W12_ACORN = os.environ.get("W12_ACORN", "1") != "0"
W12_SEARCH_FLAGS = ("--acorn",) if W12_ACORN else ()
#: bfb's own default for `--on-disk-payload` is `true` (`args/mod.rs`); it is
#: passed rather than defaulted so the row carries it, per docs/workloads.md §2.
#: `false`, because spec §2 lists "no on-disk payload (`--on-disk-payload
#: false`)" as one of the documented semantic gaps: the harness passed `true`
#: for weeks against a spec that said the opposite, and the stamp carried it.
ON_DISK_PAYLOAD = os.environ.get("ON_DISK_PAYLOAD", "false")

#: Qdrant's `hnsw_config.payload_m`, the M of the links each engine adds per
#: indexed payload value held by enough points (Qdrant's payload blocks,
#: strawmANN's `index/payload_links.zig`). None sends nothing, and both
#: engines take `m`, which is how Qdrant ships; 0 builds no block on either,
#: which is the arm that says what the blocks are worth. Stamped only when
#: set, so no run that leaves it alone moves.
PAYLOAD_M = int(v) if (v := os.environ.get("PAYLOAD_M")) else None


def payload_m_config() -> str:
    """The `hnsw:` line a config-path upload sends for `PAYLOAD_M`, or ''."""
    return f"    payload_m: {PAYLOAD_M}\n" if PAYLOAD_M is not None else ""


#: The ceiling above which Qdrant's optimizer splits a segment, in kilobytes.
#:
#: `--segments 1` alone does not produce one segment. Measured on v1.19.0,
#: 990,000 x 1536 cosine: the collection settles at five, four populated
#: (188,200/208,600/251,100/342,100 vectors) plus an empty appendable. Qdrant
#: searches each at the full `ef` and merges, so a nominal `ef` of 128 explores
#: four graphs against strawmANN's one — which T3 reports as unequal recall, and
#: which voided the dbpedia-openai-1m comparative claim (findings 39).
#:
#: `default_segment_number` is a target the optimizer cannot reach while a merged
#: segment would exceed this. Above the whole corpus it can: the same collection
#: merged to one 990,000-vector graph in about three minutes.
#:
#: Sized from the corpus, not a constant, for the reason
#: `FULL_SCAN_THRESHOLD_KB` above learned the hard way. Four bytes per
#: component, times the largest collection any row builds, times four for
#: overhead and headroom.
def max_segment_size_kb() -> int | None:
    env = os.environ.get("MAX_SEGMENT_SIZE_KB")
    if env:
        return int(env)
    if SEGMENT_POLICY is not SegmentPolicy.equal_work:
        # `as-deployed` is Qdrant's own configuration, and a ceiling is not
        # part of it. Raising one is the mechanism that *defeats* the default
        # segment count, so passing it here would make the two policies differ
        # by less than their names claim.
        return None
    corpus_kb = required_capacity() * DIM * 4 // 1024
    return max(1, corpus_kb * 4)


#: Qdrant's REST port, beside the gRPC one every row addresses.
QDRANT_REST_PORT = 6333

#: How long `finish_qdrant_index` waits for the one build, and how often it asks.
INDEX_FINISH_TIMEOUT_S = float(os.environ.get("INDEX_FINISH_TIMEOUT_S", 6 * 3600))
INDEX_FINISH_POLL_S = 0.5


def upload_indexing_threshold_kb(final_kb: int | None = None) -> int:
    """The `indexing_threshold` a creating row uploads under.

    Under `equal-work` it is above the whole corpus, and `finish_qdrant_index`
    lowers it to `final_kb` once bfb returns. Since qdrant#11587 (dev
    dee95af44) a merge is refused when one input is more than 70% of the
    batch, so a collection indexed while it loads settles at two indexed
    segments about one build in three (1209: 12 of 36 on sift1m, 18,200 +
    81,800 on laion), and `--segments 1` with a ceiling above the corpus no
    longer reaches one graph. Below the threshold nothing is indexed and every
    point stays in the one appendable segment, so lowering it builds one graph
    over all of them (1,000,000 x 128: one `plain` segment, then one `indexed`).

    Twice `max_segment_size_kb`, eight times the raw vectors. `as-deployed`
    uploads under the final value, as Qdrant's own configuration would.
    """
    final = INDEXING_THRESHOLD_KB if final_kb is None else final_kb
    ceiling = max_segment_size_kb()
    if SEGMENT_POLICY is not SegmentPolicy.equal_work or ceiling is None:
        return final
    return max(final, 2 * ceiling)


def two_phase_upload() -> bool:
    """Whether creating rows upload above their final `indexing_threshold`."""
    return upload_indexing_threshold_kb() != INDEXING_THRESHOLD_KB


def _qdrant_rest(uri: str, path: str, body: dict | None = None) -> dict:
    """One REST call to the Qdrant behind `uri` (its gRPC address)."""
    import urllib.parse
    import urllib.request
    host = urllib.parse.urlparse(uri).hostname
    req = urllib.request.Request(
        f"http://{host}:{QDRANT_REST_PORT}{path}", method="PATCH" if body is not None else "GET",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def finish_qdrant_index(uri: str, collection: str, final_kb: int, rest=_qdrant_rest,
                        timeout_s: float | None = None, sleep=time.sleep,
                        clock=time.monotonic) -> float:
    """The second half of a two-phase upload: lower `indexing_threshold` to
    `final_kb` and wait for the build. Returns the seconds it took.

    Done when the collection is green with every point indexed. Green alone
    would do for bfb, but a collection whose optimizer has not yet picked the
    new threshold up is green with nothing indexed. Raises on a timeout: a
    search row over an unindexed collection would measure a full scan under
    the name of a graph.
    """
    limit = INDEX_FINISH_TIMEOUT_S if timeout_s is None else timeout_s
    t0 = clock()
    rest(uri, f"/collections/{collection}",
         {"optimizers_config": {"indexing_threshold": final_kb}})
    while True:
        info = rest(uri, f"/collections/{collection}").get("result") or {}
        points, indexed = info.get("points_count") or 0, info.get("indexed_vectors_count") or 0
        if info.get("status") == "green" and indexed >= points:
            return clock() - t0
        if clock() - t0 > limit:
            raise TimeoutError(
                f"{collection}: not indexed {limit:.0f} s after indexing_threshold was "
                f"lowered to {final_kb} KB (status {info.get('status')}, "
                f"{indexed:,} of {points:,} indexed)")
        sleep(INDEX_FINISH_POLL_S)


def with_index_finish(phases: dict, finish_s: float | None) -> dict:
    """bfb's phase timings with the second half of a two-phase upload added to
    the index wait: bfb's own wait saw a green, unindexed collection."""
    if finish_s is None:
        return phases
    wait = round((phases.get("index_wait_s") or 0.0) + finish_s, 3)
    return {**phases, "index_wait_s": wait,
            "time_to_green_floored": time_to_green_floored(wait)}


def final_indexing_threshold_kb(w: Workload) -> int | None:
    """The threshold `finish_qdrant_index` lowers `w`'s collection to, or None
    when the row has no second half: it is not an upload, it does not wait for
    the index (W1 measures ingest alone, and nothing reads its collection), or
    the policy uploads under the final value already."""
    if not w.upload_only or "--skip-wait-index" in [str(a) for a in w.args]:
        return None
    final = w15_indexing_threshold_kb() if w.text is not None else INDEXING_THRESHOLD_KB
    if final is None or upload_indexing_threshold_kb(final) == final:
        return None
    return final


def policy_means() -> str:
    """What the policy did to the collection, in one clause.

    Shared by `pin.txt` and the report banner so the two cannot drift into
    describing the same run differently.
    """
    if SEGMENT_POLICY is SegmentPolicy.equal_work:
        return "Qdrant held to one populated graph, as strawmANN serves"
    return "Qdrant's own default_segment_number, resolved to the CPU count"


def collection_flags(full_scan_threshold_kb: int | None = None) -> list[str]:
    """What every collection-creating row asks for.

    The segment flags are omitted entirely under `as-deployed` rather than
    passed with a default-looking value: "Qdrant's own default" means the one
    Qdrant chooses, and a harness that names the default is a harness that
    pins it to whatever the default was on the day someone wrote the number
    down. The indexing and full-scan thresholds stay in both policies -- they
    decide whether an HNSW graph is built at all, which is not the axis here
    and which W0 needs settled the same way either way.
    """
    seg = segments()
    ceiling = max_segment_size_kb()
    return flags(*(("--segments", seg) if seg is not None else ()),
                 *(("--max-segment-size", ceiling) if ceiling is not None else ()),
                 "--indexing-threshold", upload_indexing_threshold_kb(),
                 "--full-scan-threshold", full_scan_threshold_kb or FULL_SCAN_THRESHOLD_KB,
                 *(("--hnsw-payload-m", PAYLOAD_M) if PAYLOAD_M is not None else ()),
                 "--on-disk-payload", ON_DISK_PAYLOAD)


def collection_settings() -> dict:
    """The collection configuration every creating row asks for, for `run.json`.

    docs/workloads.md §2 says these are "recorded per row even when
    defaulted"; until this existed they were recorded nowhere. Placement and
    HNSW parameters are left at each engine's default and *say so*, which is
    different from being silent about them.
    """
    return {
        # The name first, because the numbers under it are what the name means
        # and a report that prints `segments: 1` has said which knob moved
        # without saying which question is being asked.
        "segment_policy": str(SEGMENT_POLICY),
        "segments": segments() if segments() is not None else "engine default",
        "max_segment_size_kb": max_segment_size_kb() or "engine default",
        "indexing_threshold_kb": INDEXING_THRESHOLD_KB,
        # Only where it differs, so no `as-deployed` stamp moves: the threshold
        # the upload ran under, lowered to the one above before any search.
        **({"upload_indexing_threshold_kb": upload_indexing_threshold_kb()}
           if two_phase_upload() else {}),
        "full_scan_threshold_kb": FULL_SCAN_THRESHOLD_KB,
        # Hashed with the rest: both change what W12 measures.
        "w12_full_scan_threshold_kb": W12_FULL_SCAN_THRESHOLD_KB,
        "w12_acorn": "on, Qdrant's default max_selectivity" if W12_ACORN else "off",
        "on_disk_payload": ON_DISK_PAYLOAD,
        # Not the *requested* placement: that is per engine, and this dict is
        # hashed into every row's identity, so an arm-specific value would make
        # `compare.py` refuse every ratio as STALE. The request is in `run.json`
        # (`memory_vectors_requested`) and the outcome in `collections.json`.
        "memory_placement": "per engine: see run.json memory_vectors_requested "
                            "and collections.json placement",
        "hnsw_m": "engine default", "hnsw_ef_construct": "engine default",
        **({"hnsw_payload_m": PAYLOAD_M} if PAYLOAD_M is not None else {}),
        "datatype": "float32 (bfb default)",
        "hnsw_inline_storage": False,
        # Only for a text corpus, so no vector pair's stamp moves.
        **({"text_index": paths.text_index(DATASET),
            "w15_ladder": [list(x) for x in W15_LADDER],
            "w15_indexing_threshold_kb": w15_indexing_threshold_kb()}
           if paths.is_text(DATASET) else {}),
        # Only for a corpus W16 runs on, so no other corpus's stamp moves: the
        # indexes W16 declares, the `limit` its searches send and the points it
        # loads. The bundle's path is not here: it is where the data sits, not what it is.
        **({"w16_fields": [list(f) for f in spec.fields], "w16_limit": w16_limit(),
            "w16_n": w16_n(), "w16_acorn": W16_ACORN}
           if (spec := paths.filtered_tests(DATASET)) is not None else {}),
    }


def search_config(collection: str, strategy: str = "from-start",
                  keyword_filter: tuple[str, int, int | None] | None = None) -> str:
    """`bfb search --file` config sourcing queries from the dataset.

    `strategy: from-start` walks the query file in order rather than sampling
    it, so two engines measured with the same `-n` see the same queries in the
    same sequence. A random sample would make the two runs comparable only in
    distribution, and §4.1 wants them comparable point for point.

    The exception is a batched row. bfb builds every element of a batch from
    the same `req_id` (`search/from_config.rs`: `(0..batch).map(|_|
    make_query_for(template_idx, req_id))`), and `from-start` maps `req_id` to
    one file index, so a 16-query batch is one query sixteen times: the server
    answers from a hot cache and the row measures batching overhead rather than
    batched search. `random-sample` is the config path's only per-element
    draw, so W5 takes distribution-level comparability (still the dataset's
    queries, still the same distribution on both engines) over point-for-point.
    """
    assert strategy in ("from-start", "random-sample"), strategy
    out = (
        "collection:\n"
        f"  name: {collection}\n"
        "requests:\n"
        "  - kind: dense\n"
        "    source:\n"
        "      type: file\n"
        f"      path: {corpus_queries()}\n"
        f"      strategy: {strategy}\n"
    )
    if keyword_filter is not None:
        field, cardinality, match_any = keyword_filter
        # `cardinality` must be the count the *upload* generated, or the filter
        # draws values no point carries and every query matches nothing --
        # which reads as an engine returning nothing rather than as a config
        # that asked the wrong question.
        out += (
            "    filters:\n"
            f"      - name: {field}\n"
            "        type: keyword\n"
            "        source:\n"
            "          type: random\n"
            f"          cardinality: {cardinality}\n"
        )
        if match_any is not None:
            out += f"        match_any: {match_any}\n"
    return out


#: The metric every collection is created with, derived from `DATASET` because a
#: literal is right for exactly one corpus.
#:
#: bfb defaults to `Cosine` and nothing overrode it, so every collection was
#: cosine while the ground truth, `recall.py` and the differ were all euclid.
#: Recall survived at ~0.99 (on SIFT the neighbour sets largely coincide) so
#: nothing looked wrong; MRDE read 0.996 against a true 0.001, comparing a
#: cosine similarity in [0,1] to a euclid distance around 300.
METRIC = os.environ.get("METRIC", paths.metric(DATASET).capitalize())

#: The vector width every corpus-loading row sends as `-d`. From the descriptor
#: for the same reason: bfb is told the dimension rather than reading it, so a
#: stale one uploads a corpus at the wrong width and still indexes it.
DIM = paths.dim(DATASET)

#: What every collection-creating row starts with: the metric and the
#: collection settings above. One spelling, so no row can drop a flag.
CREATE = ["--distance", METRIC, *collection_flags()]

C = "bench"


#: The quantizations measured one collection at a time (`isolated_groups`),
#: each an upload row and a search row searched exactly as W7 is:
#: `(row id, what, bfb's --quantization, collection)`.
#:
#: Binary's two other storage encodings beside W7's one bit, Qdrant 1.19's
#: TwoBits and OneAndHalfBits (`quant.binary.Encoding` in the engine), and
#: TurboQuant at its four widths (`quant.turbo`, W14). Rescore on, as W7:
#: Qdrant's TurboQuant defaults 4 bits to off, and a row that let each
#: engine's default decide would compare two different searches.
ISOLATED_ENCODINGS = (
    ("W7-2bit", "binary quantization, 2 bits", "binary2bit", "bench7b2"),
    ("W7-1p5bit", "binary quantization, 1.5 bits", "binary1p5bit", "bench7b15"),
    ("W14-1bit", "TurboQuant, 1 bit", "turbo1bit", "bench14t1"),
    ("W14-1p5bit", "TurboQuant, 1.5 bits", "turbo1p5bit", "bench14t15"),
    ("W14-2bit", "TurboQuant, 2 bits", "turbo2bit", "bench14t2"),
    ("W14-4bit", "TurboQuant, 4 bits", "turbo4bit", "bench14t4"),
)


def quantized_collections() -> set[str]:
    """The collections a quantized search row reads: SQ8, binary in each of
    its encodings, PQ and TurboQuant. The oversampling policies rewrite
    exactly these."""
    return {f"{C}6", f"{C}7", f"{C}8", *(coll for *_, coll in ISOLATED_ENCODINGS)}


def isolated_encoding_rows(family: str) -> list[Workload]:
    """The upload and search rows of `ISOLATED_ENCODINGS` whose id starts
    with `family` ("W7-" or "W14-").

    Run in a phase of their own (`isolated_groups`), one collection at a
    time: more quantized collections alive beside the table's would take
    Qdrant's dbpedia-openai-1m arm past this 54 GiB host from its 43.6 GiB
    peak on 0930.
    """
    out = []
    for rid, what, quant_arg, coll in ISOLATED_ENCODINGS:
        if not rid.startswith(family):
            continue
        out.append(Workload(f"{rid}-upload", f"{what}: load",
                            flags(*CREATE, "--collection-name", coll, "--fbin", corpus(), "-n",
                                  upload_n(), "-d", DIM, "--quantization", quant_arg),
                            upload_only=True))
        out.append(Workload(rid, f"quantized: {what} + oversampling",
                            flags("--collection-name", coll, "--skip-setup", "-n", QUERIES, "--search",
                                  "--search-limit", 10, "--search-hnsw-ef", 128,
                                  "--quantization-oversampling", 4,
                                  "--quantization-rescore", "true", *SATURATING_CLIENT),
                            query_collection=coll))
    return out


def isolated_groups() -> list[tuple[list[str], str]]:
    """Rows `fullrun` runs after the sweeps, one collection at a time: each
    group's rows, then that collection's own sweep, read-back and drop, so no
    two of them are ever alive together or beside the table's own quantized
    collections (dropped before this phase). `(row ids, collection)`."""
    rows = table()
    ids = {w.id for w in rows}
    groups = [([f"{rid}-upload", rid], coll) for rid, _, _, coll in ISOLATED_ENCODINGS
              if rid in ids]
    # W16 too: its collection holds the corpus a second time, with a payload,
    # beside `bench2` and the quantized ones, and nothing else reads it.
    tests = [w.id for w in rows if w.dataset_tests]
    if tests:
        groups.append((tests, W16_COLLECTION))
    return groups


def isolated_collections() -> set[str]:
    return {coll for _, coll in isolated_groups()}


# =========================================================================
# W15: BM25 over a text index (decisions.md, 2026-10-07)
# =========================================================================

#: The payload field a text corpus's documents are stored under, and the
#: keyword beside it that halves the corpus for W15-filtered: `keyword_0` on
#: even rows, `keyword_1` on odd, the values bfb's keyword filter draws from
#: at cardinality 2 (`datasets.write_bfb_text`, conformance's `engine.rs`).
TEXT_FIELD = "body"
TEXT_PARITY_KEY = "parity"
W15_COLLECTION = "bench15"

#: The `k1`/`b` ladder beside the defaults: Anserini's BEIR setting, and no
#: length normalization.
W15_LADDER = (("k0.9-b0.4", 0.9, 0.4), ("b0", 1.2, 0.0))


def w15_indexing_threshold_kb() -> int | None:
    """Qdrant's indexing threshold for W15's collection, in KB, or None to
    send none and take Qdrant's own (10,000 KB).

    `INDEXING_THRESHOLD_KB`, as every other collection here takes it under
    either segment policy (`collection_flags`): the placeholder vectors are 16
    bytes a point, so at Qdrant's default a corpus below 640,000 points never
    leaves its appendable plain segment and Qdrant serves BM25 from its
    write-path text index, which the 2026-10-08 BEIR pairs measured on all
    four corpora (decisions.md, 2026-10-09). `W15_INDEXING_THRESHOLD_KB`
    overrides it; `default` sends none, for the write path on purpose. In
    the text-only stamp.
    """
    v = os.environ.get("W15_INDEXING_THRESHOLD_KB")
    if v == "default":
        return None
    return int(v) if v else INDEXING_THRESHOLD_KB

#: The parity value W15-filtered's recall is measured at. bfb draws either
#: value per query; each keeps half the corpus, so one stands for both.
W15_RECALL_PARITY = "keyword_0"

#: BM25's defaults, as both engines and the oracle take them (`text::DEFAULT_K1`).
BM25_K1, BM25_B = 1.2, 0.75


class TextVariant(NamedTuple):
    """What a W15 search row asks of the index: its `k1`, `b` and filter."""

    k1: float
    b: float
    parity: str | None

    @property
    def key(self) -> str:
        """The variant's name in `text_recall.json`."""
        return f"k{self.k1:g}-b{self.b:g}" + (f"-{self.parity}" if self.parity else "")


def text_variant(w: Workload) -> TextVariant | None:
    """The variant a W15 search row runs, which its recall is measured under:
    W15 and W15-sat share one, each ladder rung and the filter have their own."""
    if w.text is None or w.text.kind != "search":
        return None
    return TextVariant(BM25_K1 if w.text.k1 is None else w.text.k1,
                       BM25_B if w.text.b is None else w.text.b,
                       W15_RECALL_PARITY if w.text.parity_filter else None)


def text_variants() -> list[TextVariant]:
    """Every variant the text table searches, once each, in table order."""
    seen: dict[str, TextVariant] = {}
    for w in text_table():
        if (v := text_variant(w)) is not None:
            seen.setdefault(v.key, v)
    return list(seen.values())


def config_collection_header(collection: str, indexing_kb: int | None,
                             hnsw: str | None = None, optimizers: tuple[str, ...] = (),
                             full_scan_kb: int | None = None) -> str:
    """The `collection:` lines of a config-path upload, through its
    `optimizers:` block: the settings `collection_settings()` claims for every
    row. Without them bench15 took bfb's on_disk_payload true and Qdrant's
    10,000 KB full-scan threshold under a stamp saying false and 10.
    `indexing_kb` is the final threshold, None to leave bfb's default.
    `hnsw` replaces `payload_m_config()` under `hnsw:` for a collection that
    sets its own graph (the tenant feature's `m: 0`). `optimizers` adds
    lines under `optimizers:` (the deletes feature's vacuum thresholds).
    `full_scan_kb` replaces `FULL_SCAN_THRESHOLD_KB` (the groups feature's
    shipped value)."""
    seg, ceiling = segments(), max_segment_size_kb()
    out = (
        "collection:\n"
        f"  name: {collection}\n"
        f"  on_disk_payload: {ON_DISK_PAYLOAD}\n"
        "  hnsw:\n"
        f"    full_scan_threshold: {full_scan_kb or FULL_SCAN_THRESHOLD_KB}\n"
        + (payload_m_config() if hnsw is None else hnsw)
    )
    opt = ([f"    default_segment_number: {seg}"] if seg is not None else []) + (
        [f"    max_segment_size: {ceiling}"] if ceiling is not None else []) + (
        [f"    indexing_threshold: {upload_indexing_threshold_kb(indexing_kb)}"]
        if indexing_kb is not None else []) + [f"    {x}" for x in optimizers]
    if opt:
        out += "  optimizers:\n" + "".join(f"{x}\n" for x in opt)
    return out


def text_upload_config(collection: str, memory: str | None = None) -> str:
    """bfb's upload config for a text corpus: the placeholder vectors and the
    payloads from its `bfb/` layout, the text field indexed with the corpus's
    tokenizer (`paths.text_index`) and BM25 scoring, the parity keyword indexed.
    `memory` is the run's placement (`with_placement`), which the config path
    takes on the vector entry rather than as `--memory-vectors`."""
    tc = paths.text_dataset(DATASET)
    opts = paths.text_index(DATASET)
    src = f"{{ name: {DATASET}, format: tar, path: {tc.bfb} }}"
    text_opts = "".join(f", {k}: {v}" for k, v in (("stopwords", opts.get("stopwords")),
                                                    ("stemmer", opts.get("stemmer"))) if v)
    out = config_collection_header(collection, w15_indexing_threshold_kb())
    out += (
        "  vectors:\n"
        f"    - size: {paths.TEXT_PLACEHOLDER_DIM}\n"
        f"      distance: {paths.TEXT_PLACEHOLDER_METRIC}\n"
        + (f"      memory: {memory}\n" if memory else "") +
        f"      source: {{ type: dataset, name: {DATASET}, format: tar, path: {tc.bfb} }}\n"
        "  payload:\n"
        f"    source: {{ type: dataset, dataset: {src} }}\n"
        "  fields:\n"
        f"    - {{ name: {TEXT_FIELD}, type: text, tokenizer: word, "
        f"lowercase: {str(opts['lowercase']).lower()}{text_opts}, scoring: bm25 }}\n"
        f"    - {{ name: {TEXT_PARITY_KEY}, type: keyword }}\n"
    )
    return out


def text_search_config(collection: str, spec: TextSpec) -> str:
    """bfb's `kind: text` search over `TEXT_FIELD`, the corpus's queries walked
    from the start so both engines see the same sequence (`search_config`)."""
    tc = paths.text_dataset(DATASET)
    out = (
        "collection:\n"
        f"  name: {collection}\n"
        "requests:\n"
        "  - kind: text\n"
        f"    using: {TEXT_FIELD}\n"
        f"    source: {{ type: file, path: {tc.queries}, strategy: from-start }}\n"
    )
    if spec.k1 is not None:
        out += f"    k: {spec.k1}\n"
    if spec.b is not None:
        out += f"    b: {spec.b}\n"
    if spec.parity_filter:
        out += (
            "    filters:\n"
            f"      - name: {TEXT_PARITY_KEY}\n"
            "        type: keyword\n"
            "        source: { type: random, cardinality: 2 }\n"
        )
    return out


def text_table() -> list[Workload]:
    """W15, the table a text corpus runs: BM25 over a text index."""
    coll = W15_COLLECTION
    rows = [
        Workload("W15-upload", "text: load the corpus and build its BM25 index",
                 flags("-n", upload_n(), "-b", 100, "-t", 8, "-p", 8), upload_only=True,
                 text=TextSpec("upload")),
        Workload("W15", "text: BM25 query, single client",
                 flags("-n", QUERIES, "--search-limit", 10, "-p", 1),
                 query_collection=coll, text=TextSpec("search")),
        Workload("W15-sat", "text: BM25 query, saturating (closed loop)",
                 flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                 query_collection=coll, text=TextSpec("search")),
        Workload("W15-filtered", "text: BM25 query filtered to half the points",
                 flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                 query_collection=coll, text=TextSpec("search", parity_filter=True),
                 needs_payload_index=True),
    ]
    for suffix, k1, b in W15_LADDER:
        rows.append(Workload(
            f"W15-{suffix}", f"text: BM25 query at k1 {k1}, b {b}, saturating",
            flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
            query_collection=coll, text=TextSpec("search", k1=k1, b=b)))
    return rows


# =========================================================================
# W16: the dataset's own filtered queries (findings 55)
# =========================================================================

#: W16's collection: the corpus with its whole payload, uploaded from the
#: dataset's bundle rather than from the fbin, since the payload rides in it.
W16_COLLECTION = "bench16"

#: Whether W16's searches send `--acorn`. Off, on both engines (operator's
#: call, 2026-11-12): the pinned bfb refuses `--acorn` on a `type: dataset`
#: source ("--acorn needs a config whose requests carry `filters`"), which
#: failed all 30 of laion 1111's W16 rows, and making it accept one is a bfb
#: change still to land. Recorded in the stamp (`w16_acorn`), and the recall
#: sweep follows it, so the rows and their recall are one setting.
W16_ACORN = False

#: The `ef` ladder of W6's, W10's and W12's recall controls, and of
#: `planner_ab.py`'s refit: one tuple, so the rungs cannot drift apart.
EF_LADDER = (32, 64, 128, 256, 512)

#: W16's ladder, W10's and W12's: a filtered recall moves with `ef` as W12-sel10's
#: did (findings 48), so one point would say nothing about either curve.
W16_EF = EF_LADDER

#: The widest `limit` a W16 search sends. Every recall this harness publishes
#: is recall@10 (`recall.DEFAULT_LIMIT`, the sweeps' unsuffixed files, every
#: table's column), and h-and-m's tests ship 25 neighbours: its first ten are
#: the top ten under the condition, which is the same question at k=10.
W16_MAX_LIMIT = 10


def w16_limit() -> int:
    """The `limit` W16 sends on this corpus: its tests' k, capped at ten."""
    spec = paths.filtered_tests(DATASET)
    return min(spec.k, W16_MAX_LIMIT) if spec is not None else W16_MAX_LIMIT


def _tests_source() -> str:
    """bfb's dataset reference for the bundle, inline.

    The absolute path, as W15's `bfb/` source is given: bfb joins `path` onto
    `$BFB_DATASETS_DIR` and an absolute path replaces it, so the directory
    `paths.DATA` resolved (config file, `--data-dir`) is the one bfb reads
    without a variable having to reach its environment. No `link`, so a
    missing bundle is an error rather than a download.
    """
    return f"name: {DATASET}, format: tar, path: {paths.tests_dir(DATASET)}"


def tests_upload_config(collection: str, memory: str | None = None) -> str:
    """bfb's upload config for W16: the bundle's vectors under the corpus's
    metric, its whole `payloads.jsonl`, and an index on every field the tests
    filter (`paths.FilteredTests.fields`).

    The collection settings every other collection is created with
    (`collection_flags`), spelled as the config path takes them, and W12's
    full-scan threshold rather than the 10 KB floor: Qdrant chooses a filtered
    query's path by its cardinality against it, as for W12, and at 10 KB every
    condition would walk the graph, which is not how Qdrant ships. `memory` is
    the run's placement (`with_placement`), as in `text_upload_config`.
    """
    spec = paths.filtered_tests(DATASET)
    if spec is None:
        raise SystemExit(f"{DATASET}: no filtered tests W16 can run "
                         f"(paths.FILTERED_TESTS, BFB_SENDS_KEYWORD_MATCH)")
    src = _tests_source()
    seg, ceiling = segments(), max_segment_size_kb()
    opt = ([f"    default_segment_number: {seg}"] if seg is not None else []) + (
        [f"    max_segment_size: {ceiling}"] if ceiling is not None else []) + [
        f"    indexing_threshold: {upload_indexing_threshold_kb()}"]
    return (
        "collection:\n"
        f"  name: {collection}\n"
        f"  on_disk_payload: {ON_DISK_PAYLOAD}\n"
        "  hnsw:\n"
        f"    full_scan_threshold: {W12_FULL_SCAN_THRESHOLD_KB}\n"
        + payload_m_config() +
        "  optimizers:\n" + "".join(f"{x}\n" for x in opt) +
        "  vectors:\n"
        f"    - size: {DIM}\n"
        f"      distance: {METRIC.lower()}\n"
        + (f"      memory: {memory}\n" if memory else "") +
        f"      source: {{ type: dataset, {src} }}\n"
        "  payload:\n"
        f"    source: {{ type: dataset, dataset: {{ {src} }} }}\n"
        "  fields:\n"
        + "".join(f"    - {{ name: {name}, type: {kind} }}\n" for name, kind in spec.fields)
    )


def tests_search_config(collection: str) -> str:
    """bfb's search config for W16: dense queries from the bundle's
    `tests.jsonl`, each sent under its own `conditions` (bfb applies them when
    a query set carries them, and reports precision@k against `closest_ids`).

    No `strategy`: a dataset source walks its query set in order from one
    shared cursor (`QueryDataset::next`, `% num_queries`), so every query is
    sent equally often when `-n` is a multiple of the set, which
    `FILTERED_QUERIES`' 50,000 is of laion's 5,000 and h-and-m's 10,000.
    """
    return (
        "collection:\n"
        f"  name: {collection}\n"
        "requests:\n"
        "  - kind: dense\n"
        f"    source: {{ type: dataset, {_tests_source()} }}\n"
    )


def tests_table() -> list[Workload]:
    """W16 on a corpus that ships filtered tests, or [] (`paths.filtered_tests`).

    Only on those corpora, so no other corpus's table, stamp or row set moves.
    The search rows take W12's client, the filtered rows' setting; ACORN
    follows `W16_ACORN`, off since bfb refuses it on a dataset source.
    """
    if paths.filtered_tests(DATASET) is None:
        return []
    fields = ", ".join(n for n, _ in paths.filtered_tests(DATASET).fields)
    rows = [Workload("W16-upload", f"real filters: load the corpus with its whole payload, "
                                   f"indexing {fields}",
                     flags("-n", w16_n(), "-b", 100, "-t", 8, "-p", 8),
                     upload_only=True, dataset_tests="upload")]
    for ef in W16_EF:
        rows.append(Workload(
            f"W16-ef{ef}", f"filtered search under each test's own condition, ef={ef}",
            flags("-n", FILTERED_QUERIES, "--search-limit", w16_limit(),
                  "--search-hnsw-ef", ef, *SATURATING_CLIENT,
                  *(("--acorn",) if W16_ACORN else ())),
            query_collection=W16_COLLECTION, query_strategy="tests",
            needs_payload_index=True, dataset_tests="search"))
    return rows


# =========================================================================
# Feature rows: Qdrant features beyond §4's table (decisions.md, 2026-12-11)
# =========================================================================

#: The features whose rows `table()` appends, by name (`FEATURE_TABLES`),
#: comma-separated. Empty by default, so no corpus's table, stamp or night
#: moves until a run asks for one.
FEATURES = tuple(f.strip() for f in os.environ.get("FEATURES", "").split(",") if f.strip())

#: Points a feature collection holds. Generated by bfb, not the corpus's, so
#: no ground truth describes them; capped at the corpus's own upload so the
#: server's preallocated capacity (`required_capacity`) never binds on one.
FEATURE_N = int(os.environ.get("FEATURE_N", 100_000))

#: The dense vector a feature collection carries when the feature is not
#: dense: strawmANN keeps a dense row per point, and bfb sends it unnamed
#: beside the named ones. Four dimensions, so it costs neither engine much.
FEATURE_PLACEHOLDER_DIM = 4


def feature_n() -> int:
    return min(FEATURE_N, upload_n())


@dataclass(frozen=True)
class FeatureSpec:
    """What a feature row does on bfb's config path."""

    #: The `FEATURES` name the row belongs to.
    name: str
    #: `upload` (creates and fills `collection`), `search`, or `scroll` (bfb's
    #: scroll subcommand: `body` is its `mode:` line and requests).
    kind: str
    collection: str
    #: The upload config's lines after the dense vector, indented under
    #: `collection:` (sparse vectors, fields), or a search's one request,
    #: indented under `requests:`.
    body: str
    #: Lines under `hnsw:` in place of `payload_m_config()`, or None.
    hnsw: str | None = None
    #: Whether the dense vector is the corpus's own (from its fbin, so the
    #: queries are the dataset's) rather than the 4-d placeholder.
    corpus_vectors: bool = False
    #: The dense vector's name, None for the unnamed default. A prefetch
    #: stage names the vector it searches, so a fused collection names it.
    dense_name: str | None = None
    #: Sub-vectors per point when the dense vector is a multivector (random,
    #: `MULTI_DIM` each, cosine), or None.
    multivector: int | None = None
    #: The dense vector's placement, in place of the run's, or None for the
    #: run's.
    memory: str | None = None
    #: Lines under the upload's `optimizers:`, as `key: value`.
    optimizers: tuple[str, ...] = ()
    #: The upload's `full_scan_threshold` in KB, None for the run's.
    full_scan_kb: int | None = None


def feature_upload_config(spec: FeatureSpec, memory: str | None = None) -> str:
    """bfb's upload config for a feature collection: §4's collection settings,
    the placeholder dense vector (random, `memory` its placement), then the
    feature's own lines. A feature that names its own placement keeps it."""
    memory = spec.memory or memory
    multi = ""
    if spec.multivector:
        size, distance, source = MULTI_DIM, "cosine", "random"
        multi = f"      multivector: {{ count: {spec.multivector} }}\n"
    elif spec.corpus_vectors:
        size, distance = DIM, METRIC.lower()
        source = f"{{ type: file, path: {corpus()}, strategy: from-start }}"
    else:
        size, distance, source = FEATURE_PLACEHOLDER_DIM, "dot", "random"
    first = f"    - name: {spec.dense_name}\n      size: {size}\n" if spec.dense_name \
        else f"    - size: {size}\n"
    return (config_collection_header(spec.collection, INDEXING_THRESHOLD_KB, spec.hnsw,
                                     spec.optimizers, spec.full_scan_kb)
            + "  vectors:\n"
            + first
            + f"      distance: {distance}\n"
            + (f"      memory: {memory}\n" if memory else "")
            + multi
            + f"      source: {source}\n"
            + spec.body)


def feature_search_config(spec: FeatureSpec) -> str:
    return f"collection:\n  name: {spec.collection}\nrequests:\n{spec.body}"


def feature_scroll_config(spec: FeatureSpec) -> str:
    return f"collection:\n  name: {spec.collection}\n{spec.body}"


#: W17's collection and its sparse vector: bfb's zipf generator over a
#: 30,000-term vocabulary, 100 terms a document and 10 a query, the shape of a
#: learned sparse encoding (SPLADE's vocabulary, BM25's query length). Exact on
#: both engines (an inverted index, scored in full), so recall is 1.0 by
#: construction and the ratio needs no sweep.
W17_COLLECTION = "bench17"
SPARSE_NAME = "sparse"
SPARSE_VOCAB = 30_000
SPARSE_DOC_TERMS = 100
SPARSE_QUERY_TERMS = 10


def sparse_vectors_config() -> str:
    """The upload's `sparse_vectors:` block, W17's and W19's."""
    return ("  sparse_vectors:\n"
            f"    - name: {SPARSE_NAME}\n"
            f"      source: {{ type: random, vocab_size: {SPARSE_VOCAB}, "
            f"length: {SPARSE_DOC_TERMS}, distribution: zipf }}\n")


def sparse_query_source() -> str:
    return (f"{{ type: random, vocab_size: {SPARSE_VOCAB}, length: {SPARSE_QUERY_TERMS}, "
            "distribution: zipf }")


def sparse_table() -> list[Workload]:
    """W17: sparse vectors (decisions.md, 2026-12-11)."""
    coll = W17_COLLECTION
    upload = FeatureSpec("sparse", "upload", coll, (
        sparse_vectors_config() +
        "  fields:\n"
        "    - name: k\n"
        "      type: keyword\n"
        "      source: { type: random, cardinality: 10 }\n"))

    def search(filtered: bool) -> FeatureSpec:
        body = (
            "  - kind: sparse\n"
            f"    using: {SPARSE_NAME}\n"
            f"    source: {sparse_query_source()}\n")
        if filtered:
            body += ("    filters:\n"
                     "      - name: k\n"
                     "        type: keyword\n"
                     "        source: { type: random, cardinality: 10 }\n")
        return FeatureSpec("sparse", "search", coll, body)

    return [
        Workload("W17-upload", f"sparse: {feature_n():,} zipf sparse vectors beside a "
                               f"{FEATURE_PLACEHOLDER_DIM}-d placeholder",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        Workload("W17", "sparse: exact dot product over the inverted index, single client",
                 flags("-n", QUERIES, "--search-limit", 10, "-p", 1),
                 query_collection=coll, feature=search(False)),
        Workload("W17-sat", "sparse: exact dot product, saturating (closed loop)",
                 flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                 query_collection=coll, feature=search(False)),
        Workload("W17-filtered", "sparse: filtered to one keyword in ten, saturating",
                 flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                 query_collection=coll, feature=search(True), needs_payload_index=True),
    ]


#: W18: Qdrant's multitenant setting (decisions.md, 2026-12-11). The corpus's
#: vectors, each point one of `TENANTS` tenants (bfb's random keyword), and
#: every query the dataset's, filtered to one tenant. `bench18` is built as
#: Qdrant documents it, `m: 0` (no global graph) with `payload_m: 16` and the
#: tenant field `is_tenant`, so each tenant is linked as a graph of its own;
#: `bench18g` keeps the global graph (`m: 16`) as the control. No ground truth
#: describes bfb's tenants, so the rows carry no ratio.
W18_COLLECTION = "bench18"
W18_CONTROL_COLLECTION = "bench18g"
TENANT_FIELD = "tenant"
TENANTS = 100
TENANT_PAYLOAD_M = 16
TENANT_RATIO_POLICY = "per-tenant filter over bfb's tenants; no filtered ground truth, no recall join"


def tenants_table() -> list[Workload]:
    """W18: one tenant's search, with and without a global graph."""
    field = (
        "  fields:\n"
        f"    - name: {TENANT_FIELD}\n"
        "      type: keyword\n"
        "      is_tenant: true\n"
        f"      source: {{ type: random, cardinality: {TENANTS} }}\n")
    request = (
        "  - kind: dense\n"
        f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"
        "    filters:\n"
        f"      - name: {TENANT_FIELD}\n"
        "        type: keyword\n"
        f"        source: {{ type: random, cardinality: {TENANTS} }}\n")
    rows = []
    for coll, suffix, hnsw, what in (
            (W18_COLLECTION, "", f"    m: 0\n    payload_m: {TENANT_PAYLOAD_M}\n",
             "per-tenant graphs only (m 0)"),
            (W18_CONTROL_COLLECTION, "-global", f"    m: 16\n    payload_m: {TENANT_PAYLOAD_M}\n",
             "a global graph beside the per-tenant ones (m 16)")):
        rows += [
            Workload(f"W18{suffix}-upload", f"tenants: {feature_n():,} corpus vectors over "
                                            f"{TENANTS} tenants, {what}",
                     flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8), upload_only=True,
                     feature=FeatureSpec("tenants", "upload", coll, field, hnsw=hnsw,
                                         corpus_vectors=True)),
            Workload(f"W18{suffix}", f"tenants: one tenant's search, {what}, single client",
                     flags("-n", QUERIES, "--search-limit", 10, "-p", 1),
                     query_collection=coll, ratio_policy=TENANT_RATIO_POLICY,
                     needs_payload_index=True,
                     feature=FeatureSpec("tenants", "search", coll, request)),
            Workload(f"W18{suffix}-sat", f"tenants: one tenant's search, {what}, saturating",
                     flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                     query_collection=coll, ratio_policy=TENANT_RATIO_POLICY,
                     needs_payload_index=True,
                     feature=FeatureSpec("tenants", "search", coll, request)),
        ]
    return rows


#: W19: hybrid search, a dense and a sparse prefetch stage fused by Qdrant's
#: RRF or DBSF (decisions.md, 2026-12-11). The corpus's vectors as the named
#: dense space beside W17's sparse vectors; bfb generates a stage's dense
#: query at random, so no ground truth describes the dense stage and the rows
#: carry no ratio.
W19_COLLECTION = "bench19"
HYBRID_DENSE_NAME = "dense"
HYBRID_STAGE_LIMIT = 100
HYBRID_RATIO_POLICY = "fused over random dense queries; no ground truth, no recall join"


def hybrid_table() -> list[Workload]:
    """W19: two prefetch stages fused, RRF at one client and saturating, DBSF
    saturating."""
    coll = W19_COLLECTION
    upload = FeatureSpec("hybrid", "upload", coll, sparse_vectors_config(),
                         corpus_vectors=True, dense_name=HYBRID_DENSE_NAME)

    def search(fusion: str) -> FeatureSpec:
        return FeatureSpec("hybrid", "search", coll, (
            "  - kind: dense\n"
            f"    size: {DIM}\n"
            "    source: random\n"
            f"    fusion: {fusion}\n"
            "    prefetch:\n"
            f"      - using: {HYBRID_DENSE_NAME}\n"
            f"        size: {DIM}\n"
            f"        limit: {HYBRID_STAGE_LIMIT}\n"
            f"      - using: {SPARSE_NAME}\n"
            "        kind: sparse\n"
            f"        limit: {HYBRID_STAGE_LIMIT}\n"
            f"        source: {sparse_query_source()}\n"))

    def row(wid: str, what: str, fusion: str, client: tuple) -> Workload:
        return Workload(wid, f"hybrid: dense and sparse stages of {HYBRID_STAGE_LIMIT} "
                             f"fused by {fusion.upper()}, {what}",
                        flags("-n", QUERIES, "--search-limit", 10, *client),
                        query_collection=coll, ratio_policy=HYBRID_RATIO_POLICY,
                        feature=search(fusion))

    return [
        Workload("W19-upload", f"hybrid: {feature_n():,} corpus vectors named "
                               f"{HYBRID_DENSE_NAME} beside zipf sparse vectors",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W19-rrf", "single client", "rrf", ("-p", 1)),
        row("W19-rrf-sat", "saturating", "rrf", SATURATING_CLIENT),
        row("W19-dbsf-sat", "saturating", "dbsf", SATURATING_CLIENT),
    ]


#: W20: multivectors scored by MaxSim (decisions.md, 2026-12-11), the shape
#: of a late-interaction (ColBERT) index cut down to what a 100,000-point
#: build affords: `MULTI_DOC` sub-vectors a point and `MULTI_QUERY` a query,
#: `MULTI_DIM` each. Random on both sides, since bfb reads a multivector from
#: no dense file; no ground truth describes them, so the rows carry no ratio.
W20_COLLECTION = "bench20"
MULTI_DIM = 128
MULTI_DOC = 8
MULTI_QUERY = 4
MULTI_RATIO_POLICY = "MaxSim over random multivectors; no ground truth, no recall join"


def multivector_table() -> list[Workload]:
    """W20: a multivector collection searched by MaxSim, at one client and
    saturating."""
    coll = W20_COLLECTION
    upload = FeatureSpec("multivector", "upload", coll, "", multivector=MULTI_DOC)
    search = FeatureSpec("multivector", "search", coll, (
        "  - kind: dense\n"
        f"    size: {MULTI_DIM}\n"
        "    source: random\n"
        f"    multivector: {{ count: {MULTI_QUERY} }}\n"))
    what = f"{MULTI_QUERY} query sub-vectors against {MULTI_DOC} a point"
    return [
        Workload("W20-upload", f"multivector: {feature_n():,} points of {MULTI_DOC} random "
                               f"{MULTI_DIM}-d sub-vectors, cosine, a graph built by MaxSim",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        Workload("W20", f"multivector: MaxSim, {what}, single client",
                 flags("-n", QUERIES, "--search-limit", 10, "-p", 1),
                 query_collection=coll, ratio_policy=MULTI_RATIO_POLICY, feature=search),
        Workload("W20-sat", f"multivector: MaxSim, {what}, saturating",
                 flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                 query_collection=coll, ratio_policy=MULTI_RATIO_POLICY, feature=search),
    ]


#: W21: range filters over numeric indexes (decisions.md, 2026-12-11). The
#: corpus's vectors and queries, each point an integer in `[0, RANGE_MAX)` and
#: a float in `[-1, 1)`. bfb's integer filter is `gte` a value drawn from the
#: same range, so each query keeps a uniform random share of the points (the
#: planner sees every selectivity); its float filter is always `gte 0`, half.
#: No ground truth is restricted to bfb's values, so the rows carry no ratio.
W21_COLLECTION = "bench21"
RANGE_INT_FIELD = "num"
RANGE_FLOAT_FIELD = "score"
RANGE_MAX = 1000
RANGE_RATIO_POLICY = "range filter over bfb's random values; no filtered ground truth, no recall join"


def range_table() -> list[Workload]:
    """W21: an integer range at one client and saturating, a float range
    saturating."""
    coll = W21_COLLECTION
    int_source = f"{{ type: random, min: 0, max: {RANGE_MAX} }}"
    float_source = "{ type: random, min: -1, max: 1 }"
    upload = FeatureSpec("range", "upload", coll, (
        "  fields:\n"
        f"    - name: {RANGE_INT_FIELD}\n"
        "      type: integer\n"
        f"      source: {int_source}\n"
        f"    - name: {RANGE_FLOAT_FIELD}\n"
        "      type: float\n"
        f"      source: {float_source}\n"), corpus_vectors=True)

    def search(field: str, kind: str, source: str) -> FeatureSpec:
        return FeatureSpec("range", "search", coll, (
            "  - kind: dense\n"
            f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"
            "    filters:\n"
            f"      - name: {field}\n"
            f"        type: {kind}\n"
            f"        source: {source}\n"))

    int_search = search(RANGE_INT_FIELD, "integer", int_source)

    def row(wid: str, what: str, spec: FeatureSpec, client: tuple) -> Workload:
        return Workload(wid, f"range: {what}", flags("-n", QUERIES, "--search-limit", 10, *client),
                        query_collection=coll, ratio_policy=RANGE_RATIO_POLICY,
                        needs_payload_index=True, feature=spec)

    return [
        Workload("W21-upload", f"range: {feature_n():,} corpus vectors with a random integer "
                               f"in [0, {RANGE_MAX}) and float in [-1, 1), both indexed",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W21", "integer gte a random value (uniform selectivity), single client",
            int_search, ("-p", 1)),
        row("W21-sat", "integer gte a random value (uniform selectivity), saturating",
            int_search, SATURATING_CLIENT),
        row("W21-float-sat", "float gte 0 (half the points), saturating",
            search(RANGE_FLOAT_FIELD, "float", float_source), SATURATING_CLIENT),
    ]


#: W22: the whole index off the heap (decisions.md, 2026-12-11). The corpus's
#: vectors cold, the graph cold (`hnsw.memory`) and SQ8 codes left to follow
#: the vectors, which by Qdrant's rule puts them cold too: every byte a query
#: reads is a 4 KiB page of an evictable mapping with readahead off. The pages
#: an upload wrote are still in the page cache, on both engines alike, so this
#: measures the mapped path warm, not a read from disk. A subset of the corpus
#: has no ground truth, so the rows carry no ratio.
W22_COLLECTION = "bench22"
DISK_RATIO_POLICY = "a cold index over a corpus subset; no ground truth for the subset, no recall join"


def disk_table() -> list[Workload]:
    """W22: a cold collection (vectors, graph and SQ8 codes) searched at one
    client and saturating."""
    coll = W22_COLLECTION
    upload = FeatureSpec("disk", "upload", coll, (
        "  quantization:\n"
        "    type: scalar\n"), hnsw="    memory: cold\n" + payload_m_config(),
        corpus_vectors=True, memory=Placement.cold.value)
    search = FeatureSpec("disk", "search", coll, (
        "  - kind: dense\n"
        f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"))
    what = "cold vectors, graph and SQ8 codes"

    def row(wid: str, client: tuple, who: str) -> Workload:
        return Workload(wid, f"disk: {what}, {who}",
                        flags("-n", QUERIES, "--search-limit", 10, *client),
                        query_collection=coll, ratio_policy=DISK_RATIO_POLICY, feature=search)

    return [
        Workload("W22-upload", f"disk: {feature_n():,} corpus vectors, {what}",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W22", ("-p", 1), "single client"),
        row("W22-sat", SATURATING_CLIENT, "saturating"),
    ]


#: W23's collection, and the share of its points deleted: above Qdrant's
#: default `deleted_threshold` (0.2), so both engines vacuum, and the
#: thresholds are sent rather than left to either engine's default.
W23_COLLECTION = "bench23"
DELETE_FRACTION = 0.3
VACUUM_OPTIMIZERS = ("deleted_threshold: 0.2", "vacuum_min_vector_number: 1000")
DELETES_RATIO_POLICY = (f"search after deleting {DELETE_FRACTION:.0%} of the points; "
                        "no ground truth over the survivors, no recall join")


def deletes_n() -> int:
    return int(feature_n() * DELETE_FRACTION)


def deletes_table() -> list[Workload]:
    """W23: delete a share of a corpus collection by id, time the return to
    green (the vacuum), then search what survives."""
    coll = W23_COLLECTION
    upload = FeatureSpec("deletes", "upload", coll, "", corpus_vectors=True,
                         optimizers=VACUUM_OPTIMIZERS)
    delete = FeatureSpec("deletes", "delete", coll, "")
    search = FeatureSpec("deletes", "search", coll, (
        "  - kind: dense\n"
        f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"))

    def row(wid: str, client: tuple, who: str) -> Workload:
        return Workload(wid, f"deletes: search after {DELETE_FRACTION:.0%} deleted, {who}",
                        flags("-n", QUERIES, "--search-limit", 10, *client),
                        query_collection=coll, ratio_policy=DELETES_RATIO_POLICY, feature=search)

    return [
        Workload("W23-upload", f"deletes: {feature_n():,} corpus vectors",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        # bfb's flag path: ids 0 .. deletes_n(), the first of what the upload
        # wrote, acknowledged once applied, then its wait for green.
        Workload("W23-delete", f"deletes: {deletes_n():,} points by id, then the "
                               f"wait for green (the vacuum)",
                 flags("--delete", deletes_n(), "--wait-on-upsert", "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=delete),
        row("W23", ("-p", 1), "single client"),
        row("W23-sat", SATURATING_CLIENT, "saturating"),
    ]


#: Features whose rows the pinned bfb cannot send, and what it lacks.
#: Refused by name rather than run into bfb's usage error.
BFB_LACKS: dict[str, str] = {
    "groups": "a search config's group_by (qdrant/bfb#199)",
    "order": "a scroll config's order_by (qdrant/bfb#201)",
}


#: Each feature's rows, by its `FEATURES` name.
#: W24: full-text match filters (decisions.md, 2026-12-12). Each point holds
#: two text fields of `TEXT_MATCH_WORDS` words drawn uniformly from a vocab,
#: each indexed by Qdrant's default text index (`word`, lowercased, no
#: `scoring`); bfb's filter is `Match.text` (every token) of words from the
#: same vocab. Its words are `word_<n>`, which the word tokenizer splits into
#: `word` (every point has it) and `<n>`, so a query of q words over a vocab
#: of V admits about (1 - (1 - 1/V)^L)^q of the points: the narrow field
#: (one word of 1,024) about 1.6%, the wide (two words of 16) about 41%.
W24_COLLECTION = "bench24"
TEXT_MATCH_WORDS = 16
TEXT_NARROW = ("text_narrow", 1024, 1)
TEXT_WIDE = ("text_wide", 16, 2)
TEXT_MATCH_RATIO_POLICY = "full-text filter over bfb's random words; no filtered ground truth, no recall join"


def text_match_table() -> list[Workload]:
    """W24: a narrow full-text filter at one client and saturating, a wide one
    saturating."""
    coll = W24_COLLECTION

    def source(vocab: int, words: int) -> str:
        return f"{{ type: random, vocab_size: {vocab}, min_length: {words}, max_length: {words} }}"

    upload = FeatureSpec("text", "upload", coll, "  fields:\n" + "".join(
        f"    - name: {name}\n"
        "      type: text\n"
        f"      source: {source(vocab, TEXT_MATCH_WORDS)}\n"
        for name, vocab, _ in (TEXT_NARROW, TEXT_WIDE)), corpus_vectors=True)

    def search(field: tuple[str, int, int]) -> FeatureSpec:
        name, vocab, words = field
        return FeatureSpec("text", "search", coll, (
            "  - kind: dense\n"
            f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"
            "    filters:\n"
            f"      - name: {name}\n"
            "        type: text\n"
            f"        source: {source(vocab, words)}\n"))

    def row(wid: str, what: str, spec: FeatureSpec, client: tuple) -> Workload:
        return Workload(wid, f"text match: {what}", flags("-n", QUERIES, "--search-limit", 10, *client),
                        query_collection=coll, ratio_policy=TEXT_MATCH_RATIO_POLICY,
                        needs_payload_index=True, feature=spec)

    narrow = search(TEXT_NARROW)
    return [
        Workload("W24-upload", f"text match: {feature_n():,} corpus vectors with two "
                               f"{TEXT_MATCH_WORDS}-word text fields, both indexed",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W24", "one word of 1,024 (about 1.6% of points), single client", narrow, ("-p", 1)),
        row("W24-sat", "one word of 1,024 (about 1.6% of points), saturating", narrow, SATURATING_CLIENT),
        row("W24-wide-sat", "two words of 16 (about 41% of points), saturating",
            search(TEXT_WIDE), SATURATING_CLIENT),
    ]


#: W25: re-ranking, MMR and score formulas (decisions.md, 2026-12-12). Each
#: point carries a float `price` in [0, 1) and a keyword `color` of ten;
#: MMR picks 10 of the 100 nearest at diversity 0.5, and the formula rescores
#: the 100 nearest by their score, the price, a decay around 0.5 and one
#: color, so both rows read every candidate's vector or payload.
W25_COLLECTION = "bench25"
RERANK_CANDIDATES = 100
RERANK_RATIO_POLICY = "re-ranked results (MMR or a formula); no ground truth, no recall join"
RERANK_FORMULA = (
    "      expression:\n"
    "        sum:\n"
    "          - \"$score\"\n"
    "          - mult: [0.1, price]\n"
    "          - mult: [0.05, { condition: { key: color, match: keyword_0 } }]\n"
    "          - gauss_decay: { x: price, target: 0.5, scale: 0.25 }\n")


def rerank_table() -> list[Workload]:
    """W25: MMR and a formula over the corpus's nearest, each at one client
    and saturating."""
    coll = W25_COLLECTION
    upload = FeatureSpec("rerank", "upload", coll, (
        "  fields:\n"
        "    - name: price\n"
        "      type: float\n"
        "      source: { type: random, min: 0, max: 1 }\n"
        "    - name: color\n"
        "      type: keyword\n"
        "      source: { type: random, cardinality: 10 }\n"), corpus_vectors=True)

    def search(rerank: str) -> FeatureSpec:
        return FeatureSpec("rerank", "search", coll, (
            "  - kind: dense\n"
            f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"
            + rerank))

    mmr = search(f"    mmr: {{ diversity: 0.5, candidates_limit: {RERANK_CANDIDATES} }}\n")
    formula = search(f"    formula:\n      candidates: {RERANK_CANDIDATES}\n" + RERANK_FORMULA)

    def row(wid: str, what: str, spec: FeatureSpec, client: tuple) -> Workload:
        return Workload(wid, f"rerank: {what}", flags("-n", QUERIES, "--search-limit", 10, *client),
                        query_collection=coll, ratio_policy=RERANK_RATIO_POLICY, feature=spec)

    of = f"10 of the {RERANK_CANDIDATES} nearest"
    return [
        Workload("W25-upload", f"rerank: {feature_n():,} corpus vectors with a float price "
                               "and a keyword of ten",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W25-mmr", f"MMR at diversity 0.5, {of}, single client", mmr, ("-p", 1)),
        row("W25-mmr-sat", f"MMR at diversity 0.5, {of}, saturating", mmr, SATURATING_CLIENT),
        row("W25-formula", f"a score, price, decay and color formula, {of}, single client",
            formula, ("-p", 1)),
        row("W25-formula-sat", f"a score, price, decay and color formula, {of}, saturating",
            formula, SATURATING_CLIENT),
    ]


#: W26: random samples (decisions.md, 2026-12-13). Each point carries a
#: keyword `color` of ten, so a filtered sample keeps about a tenth.
W26_COLLECTION = "bench26"
SAMPLE_RATIO_POLICY = "random points (sample: random); no ground truth, no recall join"


def sample_table() -> list[Workload]:
    """W26: `sample: random` pages unfiltered and filtered, and bfb's
    sequential walk, which opens each walk at a sampled point, all saturating."""
    coll = W26_COLLECTION
    upload = FeatureSpec("sample", "upload", coll, (
        "  fields:\n"
        "    - name: color\n"
        "      type: keyword\n"
        "      source: { type: random, cardinality: 10 }\n"))
    def scroll(mode: str, filtered: bool) -> FeatureSpec:
        filters = ("  - filters:\n"
                   "      - name: color\n"
                   "        type: keyword\n"
                   "        source: { type: random, cardinality: 10 }\n") if filtered else "  - filters: []\n"
        return FeatureSpec("sample", "scroll", coll, f"mode: {mode}\nrequests:\n{filters}")

    def row(wid: str, what: str, spec: FeatureSpec) -> Workload:
        return Workload(wid, f"sample: {what}",
                        flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                        query_collection=coll, ratio_policy=SAMPLE_RATIO_POLICY,
                        needs_payload_index=True, feature=spec)

    return [
        Workload("W26-upload", f"sample: {feature_n():,} points with a keyword of ten, indexed",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W26", "10 random points, saturating", scroll("sample", False)),
        row("W26-filtered", "10 random points of one color (about 10%), saturating", scroll("sample", True)),
        row("W26-walk", "sequential pages of one color from a sampled start, saturating",
            scroll("sequential", True)),
    ]


#: W27: groups (decisions.md, 2026-12-13). Each corpus vector carries a
#: `doc` of a thousand, about a hundred points a document at 100k points as
#: chunks of documents are, and a `color` of ten.
W27_COLLECTION = "bench27"
GROUPS_RATIO_POLICY = "grouped results (QueryGroups); no ground truth, no recall join"


def groups_table() -> list[Workload]:
    """W27: the corpus's queries grouped by a key of a thousand values (10
    groups of 3) at one client and saturating, and by one of ten (5 groups of
    10) saturating. bfb sends one `QueryGroups` per query.

    The collection takes Qdrant's shipped full-scan threshold, as W12's does.
    Each fill round filters to the best groups' keys, 1% of the points by
    `doc`, and at 10 KB Qdrant walked the graph for it: on 20,000 points 121
    of 200 queries came back with a short group and 558 of 1,705 full groups
    with farther hits than their own nearest; at 10,000 KB none did."""
    coll = W27_COLLECTION
    upload = FeatureSpec("groups", "upload", coll, (
        "  fields:\n"
        "    - name: doc\n"
        "      type: keyword\n"
        "      source: { type: random, cardinality: 1000 }\n"
        "    - name: color\n"
        "      type: keyword\n"
        "      source: { type: random, cardinality: 10 }\n"), corpus_vectors=True,
        full_scan_kb=W12_FULL_SCAN_THRESHOLD_KB)

    def search(key: str, size: int) -> FeatureSpec:
        return FeatureSpec("groups", "search", coll, (
            "  - kind: dense\n"
            f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"
            f"    group_by: {{ key: {key}, group_size: {size} }}\n"))

    def row(wid: str, what: str, spec: FeatureSpec, groups: int, client: tuple) -> Workload:
        return Workload(wid, f"groups: {what}", flags("-n", QUERIES, "--search-limit", groups, *client),
                        query_collection=coll, ratio_policy=GROUPS_RATIO_POLICY,
                        needs_payload_index=True, feature=spec)

    by_doc = search("doc", 3)
    return [
        Workload("W27-upload", f"groups: {feature_n():,} corpus vectors with a keyword of a "
                               "thousand and one of ten, indexed",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W27", "10 groups of 3 by a key of 1,000, single client", by_doc, 10, ("-p", 1)),
        row("W27-sat", "10 groups of 3 by a key of 1,000, saturating", by_doc, 10, SATURATING_CLIENT),
        row("W27-wide", "5 groups of 10 by a key of 10, saturating", search("color", 10), 5,
            SATURATING_CLIENT),
    ]


#: W28: pages by a payload field's values (decisions.md, 2026-12-14). Each
#: point carries an integer `price` of a million values, range-indexed as bfb
#: indexes an integer, and a keyword `color` of ten.
W28_COLLECTION = "bench28"
ORDER_RATIO_POLICY = "pages ordered by a payload field (order_by); no ground truth, no recall join"
ORDER_PRICE_MAX = 1_000_000


def order_table() -> list[Workload]:
    """W28: Scroll pages of 10 by `price` ascending over every point, and
    descending over one color (about a tenth), both saturating."""
    coll = W28_COLLECTION
    upload = FeatureSpec("order", "upload", coll, (
        "  fields:\n"
        "    - name: price\n"
        "      type: integer\n"
        f"      source: {{ type: random, min: 0, max: {ORDER_PRICE_MAX} }}\n"
        "    - name: color\n"
        "      type: keyword\n"
        "      source: { type: random, cardinality: 10 }\n"))

    def scroll(direction: str, filtered: bool) -> FeatureSpec:
        filters = ("  - filters:\n"
                   "      - name: color\n"
                   "        type: keyword\n"
                   "        source: { type: random, cardinality: 10 }\n") if filtered else "  - filters: []\n"
        return FeatureSpec("order", "scroll", coll, (
            "mode: scroll\n"
            f"order_by: {{ key: price, direction: {direction} }}\n"
            f"requests:\n{filters}"))

    def row(wid: str, what: str, spec: FeatureSpec) -> Workload:
        return Workload(wid, f"order: {what}",
                        flags("-n", QUERIES, "--search-limit", 10, *SATURATING_CLIENT),
                        query_collection=coll, ratio_policy=ORDER_RATIO_POLICY,
                        needs_payload_index=True, feature=spec)

    return [
        Workload("W28-upload", f"order: {feature_n():,} points with an integer of a million and "
                               "a keyword of ten, indexed",
                 flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, feature=upload),
        row("W28", "the 10 lowest prices, saturating", scroll("asc", False)),
        row("W28-filtered", "the 10 highest prices of one color (about 10%), saturating",
            scroll("desc", True)),
    ]


FEATURE_TABLES = {
    "sparse": sparse_table,
    "tenants": tenants_table,
    "hybrid": hybrid_table,
    "multivector": multivector_table,
    "range": range_table,
    "disk": disk_table,
    "deletes": deletes_table,
    "text": text_match_table,
    "rerank": rerank_table,
    "sample": sample_table,
    "groups": groups_table,
    "order": order_table,
}


def feature_table() -> list[Workload]:
    """The rows of every feature `FEATURES` names, in that order. An unknown
    name is refused rather than run as nothing."""
    unknown = [f for f in FEATURES if f not in FEATURE_TABLES]
    if unknown:
        raise ValueError(f"FEATURES names {', '.join(unknown)}; known: "
                         f"{', '.join(FEATURE_TABLES)}")
    lacking = [f"{f} needs {BFB_LACKS[f]}" for f in FEATURES if f in BFB_LACKS]
    if lacking:
        raise ValueError(f"FEATURES: bfb {BFB_COMMIT} cannot send these rows: "
                         + "; ".join(lacking))
    return [w for f in FEATURES for w in FEATURE_TABLES[f]()]


def feature_groups() -> list[tuple[list[str], str]]:
    """The feature rows as isolated groups, one per collection, in table
    order. No recall sweep follows them: their points are bfb's, not the
    corpus's, and no ground truth describes them."""
    groups: dict[str, list[str]] = {}
    for w in table():
        if w.feature is not None:
            groups.setdefault(w.feature.collection, []).append(w.id)
    return [(ids, coll) for coll, ids in groups.items()]


def by_id() -> dict[str, Workload]:
    """`table()` keyed by row id."""
    return {w.id: w for w in table()}


def bfb_common() -> list[str]:
    """bfb's flags every row passes: no retries, the row timeout, p99.9."""
    return ["--retry", "0", "--timeout", str(BFB_TIMEOUT_S), "--p9", "3"]


def table() -> list[Workload]:
    """§4's table. `docs/workloads.md` carries the per-flag reasoning."""
    if paths.is_text(DATASET):
        return text_table()
    rows: list[Workload] = [
        # W0, transport floor. d=4 makes the vector irrelevant; -p 1 makes the
        # number a per-request latency. The index must exist, or this measures
        # a brute-force scan of a million vectors instead: it read 34.9 qps that
        # way, against 8,230 with an index.
        Workload("W0-upload", "transport floor: load",
                 flags(*CREATE, "--collection-name", f"{C}0", "-n", upload_n(), "-d", 4), upload_only=True),
        # `upload_n()` even though these points are synthetic: W0 is the floor
        # for the rows below it and traversal cost scales with graph size, so a
        # 1M-point W0 is not the floor of a 100k-point W3. It must also fit
        # `required_capacity()`, which budgets the capped rows.
        Workload("W0", "d=4 floor: graph traversal with the distance taken out",
                 flags("--collection-name", f"{C}0", "--skip-setup", "-n", QUERIES, "-d", 4,
                       "--search", "-p", 1)),

        # W1, ingest. fbin so the corpus is the one the fp64 oracle read
        # (§4.1); its checksum matches the ground truth's base checksum.
        Workload("W1", "ingest throughput",
                 flags(*CREATE, "--collection-name", f"{C}1", "--fbin", corpus(), "-n", upload_n(), "-d", DIM,
                       "-b", 100, "-t", 8, "-p", 8, "--skip-wait-index"), upload_only=True),

        # W2, index build. Time-to-Green is the measurement, and the two
        # engines do not mean the same thing by it: Qdrant indexes during
        # ingest, strawmANN bulk-builds after.
        Workload("W2", "index build time",
                 flags(*CREATE, "--collection-name", f"{C}2", "--fbin", corpus(), "-n", upload_n(), "-d", DIM,
                       "-b", 100, "-t", 8, "-p", 8), upload_only=True),

        Workload("W3", "search, fp32, single query",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128, "-p", 1), query_collection="bench2"),

        # W4, saturating, plus the open-loop arms. `--parallel` is a closed
        # loop: a stalled server stops receiving requests, so latencies it did
        # not serve never appear and the tail is understated, more so for the
        # slower engine.
        Workload("W4", "search, saturating (closed loop)",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       *SATURATING_CLIENT), query_collection="bench2"),
    ]

    # §4 asks for "R x measured saturation", R in {0.5, 0.7, 0.9}. These were
    # the constants 500/1000/2000, which at strawmANN's 22,000 qps offered 2% of
    # capacity — no queue forms there, so the rows measured the generator's own
    # scheduling and the report had to disown both loops as latency results.
    # Named for the fraction, not the rate: a row called `W4-rps500` that offers
    # 11,420/s describes itself as the opposite of what it measures.
    for pct in (50, 70, 90):
        rows.append(Workload(
            f"W4-sat{pct}", f"search, fixed rate at {pct}% of saturation (open loop)",
            flags("--collection-name", f"{C}2", "--skip-setup", "-n", OPEN_LOOP_QUERIES,
                  "--search",
                  "--search-limit", 10, "--search-hnsw-ef", 128,
                  "-t", 16, "-c", W4_CONNS),
            query_collection=f"{C}2", rps_fraction=pct / 100))

    rows += [
        # W5's batches must hold sixteen *different* queries. bfb's config path
        # builds every element of a batch from one `req_id`, and `from-start`
        # maps that to one file row, so the row used to send one query sixteen
        # times per request. `random-sample` is the config path's only
        # per-element draw (see `search_config`); the flag path would give
        # distinct queries too, but uniform-random ones far from the data.
        # W4's client, so W5 against W4 is batching and nothing else. It ran on
        # bfb's default of 2 requests in flight, and Qdrant serves a batch on
        # one thread per segment, one segment under `equal-work`: 1.96 busy
        # cores against strawmANN's 7.06, which fans a batch out over its
        # workers. That was 3.6x of every published W5 ratio (sift1m 5.68x).
        Workload("W5", "search batched (16 distinct dataset queries per request)",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128, "--search-batch-size", 16,
                       *SATURATING_CLIENT),
                 query_collection="bench2", query_strategy="random-sample"),

        # W7 carries --quantization-rescore because oversampling without it is
        # inert: recall@10 is flat from 1x to 16x (README finding 6).
        Workload("W6-upload", "scalar quantization: load",
                 flags(*CREATE, "--collection-name", f"{C}6", "--fbin", corpus(), "-n", upload_n(), "-d", DIM,
                       "--quantization", "scalar"), upload_only=True),
        # §6.7's three encodings, all at the same `ef` so the encoding is the
        # only variable between them, and so a recall sweep has a stated key to
        # join on. They previously searched at whatever each engine defaults
        # to, which is not the same number on both sides.
        Workload("W6", "quantized: scalar",
                 flags("--collection-name", f"{C}6", "--skip-setup", "-n", QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       "--quantization-rescore", "true", *SATURATING_CLIENT), query_collection="bench6"),
    ]

    # W6's frontier, for the same reason W10 is bench2's. W6/W7/W8 are refused a
    # ratio because the engines size their rescore pools differently
    # (decisions.md §5), which left SQ8 — the one encoding usable on both
    # corpora — with no comparison at all. Sweeping `ef` and reading the frontier
    # vertically at a recall both engines reach is the same answer W10 gives
    # fp32; only the throughput half was missing.
    #
    # On sift1m Qdrant's SQ8 recall saturates near 0.974 against strawmANN's
    # 0.997, so the top of this frontier is a recall only one engine serves.
    #
    # Straight after W6, while `bench6` is still resident. It ran after W9, and
    # by then W7-upload, W8-upload and W9's 6 GB scan had pushed Qdrant's
    # file-backed `bench6` out of the page cache: on qd-dbp1m-perf-0924 passes
    # 1 and 2 took 152,697 and 254,138 major faults on W6-ef32 and pass 3 took
    # one, so the first rows of the sweep measured a page-in and two ratios
    # were refused as drift. strawmANN pins its arena and took nine. On
    # qd-dbp1m-perf-0925, the first pair with this order, both rows took zero
    # major faults and folded at 0.3% and 0.2% (findings 2, closed).
    for ef in EF_LADDER:
        rows.append(Workload(
            f"W6-ef{ef}", f"SQ8 recall control, ef={ef} (latency only)",
            flags("--collection-name", f"{C}6", "--skip-setup", "-n", QUERIES, "--search",
                  "--search-limit", 10, "--search-hnsw-ef", ef,
                  "--quantization-rescore", "true", *SATURATING_CLIENT), query_collection=f"{C}6"))

    rows += [
        Workload("W7-upload", "binary quantization: load",
                 flags(*CREATE, "--collection-name", f"{C}7", "--fbin", corpus(), "-n", upload_n(), "-d", DIM,
                       "--quantization", "binary"), upload_only=True),
        # Findings 24: binary quantization returns recall@10 ~0.026 on sift1m
        # for *both* engines, and 0.10 at 64x oversampling — one bit per
        # dimension carries almost no signal at d=128. The recall-equality rule
        # cannot catch it (0.0260 vs 0.0270 is inside the 0.01 tolerance), so a
        # ratio would compare how fast two engines return the wrong answer.
        # `compare.RECALL_FLOOR` refuses it at join time, where the recall is
        # known: as a `ratio_policy` sentence naming d=128 it was stamped onto
        # every dataset and refused a legal d=1536 ratio measuring 0.9076.

        Workload("W7", "quantized: binary + oversampling",
                 flags("--collection-name", f"{C}7", "--skip-setup", "-n", QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       "--quantization-oversampling", 4,
                       "--quantization-rescore", "true", *SATURATING_CLIENT), query_collection="bench7"),
        *isolated_encoding_rows("W7-"),
        Workload("W8-upload", "PQ: load",
                 flags(*CREATE, "--collection-name", f"{C}8", "--fbin", corpus(), "-n", upload_n(), "-d", DIM,
                       "--quantization", "product-x16"), upload_only=True),
        Workload("W8", "quantized: PQ",
                 flags("--collection-name", f"{C}8", "--skip-setup", "-n", QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       "--quantization-rescore", "true", *SATURATING_CLIENT), query_collection="bench8"),
        # W14: TurboQuant at 1, 1.5, 2 and 4 bits, each in its own phase.
        *isolated_encoding_rows("W14-"),

        Workload("W9", "exact / brute force",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", EXACT_QUERIES,
                       "--search", "--search-exact", "--search-limit", 10, "-p", W9_PARALLEL),
                 query_collection="bench2"),
    ]

    # W10, recall control: latency only. Recall at matched ef comes from
    # `conformance relevance`, never from bfb (§4.1); the two join on ef.
    for ef in EF_LADDER:
        rows.append(Workload(
            f"W10-ef{ef}", f"recall control, ef={ef} (latency only)",
            flags("--collection-name", f"{C}2", "--skip-setup", "-n", QUERIES, "--search",
                  "--search-limit", 10, "--search-hnsw-ef", ef, "-p", 8), query_collection=f"{C}2"))

    rows += [
        # W12, filtered. bfb builds the keyword index before the upload on both
        # engines — strawmANN answers `CreateFieldIndex` since 2026-09-03
        # (`core/payload.zig`, M7), so the `--skip-field-indices` this row
        # carried, and the full scan it forced on Qdrant, are gone.
        #
        # Both sides now make the same decision on the same threshold: search
        # path by estimated filter cardinality against `full_scan_threshold`
        # (Qdrant's `read_view/dispatch.rs`, our `handlers.searchOne`). `-k 1000`
        # over 200k points is ~200 matches per keyword, so both score the
        # matching set from the index. `compare.py` still reads the index back
        # from `collections.json` before licensing the row: flags say what was
        # asked, not what was built.
        #
        # Split into upload and search because bfb's `-n` sizes both phases, so
        # one row cannot hold the collection at 200k while cutting the query
        # count. `FILTERED_QUERIES` stays cut from the days Qdrant scanned;
        # raising it is a measurement decision.
        Workload("W12-upload", f"filtered search: load {w12_n():,} with payloads",
                 flags("--distance", METRIC,
                       *collection_flags(full_scan_threshold_kb=W12_FULL_SCAN_THRESHOLD_KB),
                       "--collection-name", f"{C}12", "--fbin", corpus(), "-n", w12_n(),
                       "-d", DIM, "-k", W12_KEYWORDS), upload_only=True),
        # `-d` because this row has no query file: it is the only searching row
        # whose queries bfb *generates*, and generation is sized by `-d`, which
        # bfb defaults to 128. That default matched SIFT1M exactly, so the flag
        # was never missed until a corpus at another width created `bench12` at
        # `DIM` and this row asked it for 128-dimensional neighbours —
        # "expected dim: 1536, got 128", from the engine rather than from here.
        # Two grades, and on the *config* path rather than the flag path. The
        # flag path's queries are `random_dense_vector`, which sit where no
        # SIFT data lives, so no recall measured on the real query set
        # describes them -- and a filtered row whose recall cannot be joined is
        # the row §8 has been refusing all along. Only the config path sends a
        # dataset query and a filter in the same request.
        #
        # `-k` is gone from the search side: the cardinality lives in the
        # generated YAML, and the flag path's keyword count has no meaning on
        # the subcommand. It stays on `W12-upload`, which is what generates the
        # payloads the conditions select from.
        #
        # A caveat the join has to state rather than hide: bfb draws the
        # keyword value *per query*, so the row filters on a different value
        # each request while the sweep fixes one. The two therefore agree on
        # the selectivity grade and not on the condition, which is the same
        # distribution-level comparability W5 takes with `random-sample`. At
        # these grades the recall denominator is unaffected -- `min(k, |M|)` is
        # `k` for both, since 1% of 200,000 is 2,000 and k is 10 -- so what the
        # caveat costs is point-for-point identity, not the number.
        Workload("W12-sel1", f"filtered search, one keyword "
                              f"(~{100 / W12_KEYWORDS:.0f}% of bench12)",
                 flags("--collection-name", f"{C}12", "--skip-setup", "-n", FILTERED_QUERIES,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128,
                       *SATURATING_CLIENT, *W12_SEARCH_FLAGS),
                 query_collection=f"{C}12", needs_payload_index=True,
                 keyword_filter=("a", W12_KEYWORDS, None)),
        Workload("W12-sel10", f"filtered search, any of {W12_MATCH_ANY} keywords "
                               f"(~{100 * (1 - (1 - 1 / W12_KEYWORDS) ** W12_MATCH_ANY):.0f}% "
                               f"of bench12)",
                 flags("--collection-name", f"{C}12", "--skip-setup", "-n", FILTERED_QUERIES,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128,
                       *SATURATING_CLIENT, *W12_SEARCH_FLAGS),
                 query_collection=f"{C}12", needs_payload_index=True,
                 keyword_filter=("a", W12_KEYWORDS, W12_MATCH_ANY)),

        # A ladder per grade, narrow first, matching the order the grades are
        # in everywhere else (`FILTER_GRADES`, the row pair, the report's
        # labels). Rows run in *table* order, so this order is part of what a
        # run measures -- `W11-steady` before `W11` is load-bearing for exactly
        # that reason and is asserted below. This one is not load-bearing, and
        # saying so beside one that is costs nothing.
        #
        # The narrow grade's ratio is licensed at `ef=128` — both
        # engines sit at ~1.0 recall there — so this is not fixing a refusal.
        # It is the same question W12-sel10 answered badly with one point: a
        # single-point ratio says nothing about the shape of either curve, and
        # on the wide grade the shapes turned out to be opposite and the
        # published point near strawmANN's worst (findings 48). 1% selectivity
        # is the cheap grade, so knowing rather than assuming costs little.
        *[Workload(
            f"W12-sel1-ef{ef}",
            f"filtered recall control, one keyword, ef={ef} (latency only)",
            flags("--collection-name", f"{C}12", "--skip-setup", "-n", FILTERED_QUERIES,
                  "--search", "--search-limit", 10, "--search-hnsw-ef", ef,
                  *SATURATING_CLIENT, *W12_SEARCH_FLAGS),
            query_collection=f"{C}12", needs_payload_index=True,
            keyword_filter=("a", W12_KEYWORDS, None))
          for ef in EF_LADDER],

        *[Workload(
            f"W12-sel10-ef{ef}",
            f"filtered recall control, any of {W12_MATCH_ANY} keywords, "
            f"ef={ef} (latency only)",
            # Every flag `W12-sel10` sends, with only the width changed. It
            # carried `-p 8` for one measurement, copied from W10's ladder,
            # and the ef=128 rung then came in 3.49x (strawmANN) and 2.31x
            # (Qdrant) above the row it is supposed to reproduce -- a ladder
            # measuring a concurrency its own row does not. The rung *is* the
            # reproduction check, so it has to be the same search.
            flags("--collection-name", f"{C}12", "--skip-setup", "-n", FILTERED_QUERIES,
                  "--search", "--search-limit", 10, "--search-hnsw-ef", ef,
                  *SATURATING_CLIENT, *W12_SEARCH_FLAGS),
            query_collection=f"{C}12", needs_payload_index=True,
            keyword_filter=("a", W12_KEYWORDS, W12_MATCH_ANY))
          for ef in EF_LADDER],

        # W16, the dataset's own filters, on the corpora that ship them; run
        # in a phase of their own (`isolated_groups`).
        *tests_table(),

        Workload("W13", "scroll / pagination",
                 flags("--collection-name", f"{C}2", "--skip-setup", "--scroll",
                       "-n", QUERIES, "-p", 8, "--search-limit", 10)),

        # Both mixed rows: two concurrent bfb processes, `background` appending
        # with `--skip-wait-index` while `args` searches `bench2` at ef=128. The
        # row's qps is the search's; the append rate and overlap are recorded
        # beside it (`background_*`, `overlap_s`). No recall — the collection is
        # mutated while searched, so no sweep describes it.
        #
        # Appends are synthetic and must be: the corpus holds exactly
        # `upload_n()` rows and bfb reads row `offset + i` from the mmap
        # unchecked, so `--fbin` past the corpus panics. `--offset` is also what
        # makes it an append rather than an overwrite of ids W2 filled, and the
        # collection ends at `upload_n() + w11_n()`, which `required_capacity`
        # sizes for.
        #
        # W11-steady runs FIRST and the order is the measurement: run after W11
        # it inherited ~9% pending, its own 5% crossed `rebuild_ratio`, and the
        # row named "below the rebuild threshold" provoked a rebuild and read
        # 0.39x against W11's 0.47x.
        Workload("W11-steady", f"mixed read/write below the rebuild threshold: search "
                               f"bench2 while {w11_steady_n():,} synthetic points append",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", W11_SEARCH_N,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128, "-p", 8),
                 query_collection=f"{C}2", recall_joinable=False,
                 ratio_policy="search-during-write; no recall join",
                 background=flags("--collection-name", f"{C}2", "-n", w11_steady_n(),
                                  "-d", DIM,
                                  "--offset", upload_n(), "-b", W11_BATCH, "-t", 8,
                                  "-T", w11_throttle(w11_steady_n(), W11_STEADY_SPAN_S),
                                  "-p", 8, "--skip-create", "--skip-wait-index")),

        # W11 runs LAST: it is the only row that mutates a collection others
        # read, appending to the `bench2` that W3, W4, W5, W9, W10 and W13
        # search. Ordered earlier it made W13 scroll 1.2M points instead of 1M,
        # so measuring W13 alone differed from measuring the table. Appending to
        # an already-indexed collection is the point, so the fix is ordering
        # rather than a private collection.
        Workload("W11", f"mixed read/write: search bench2 while {w11_n():,} synthetic "
                        f"points append (runs last)",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", W11_SEARCH_N,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128, "-p", 8),
                 query_collection=f"{C}2", recall_joinable=False,
                 ratio_policy="search-during-write; no recall join",
                 background=flags("--collection-name", f"{C}2", "-n", w11_n(), "-d", DIM,
                                  "--offset", upload_n() + w11_steady_n(),
                                  "-b", W11_BATCH, "-t", 8, "-p", 8,
                                  "-T", w11_throttle(w11_n(), W11_SPAN_S),
                                  "--skip-create", "--skip-wait-index")),
    ]

    if OVERSAMPLING_POLICY is OversamplingPolicy.matched:
        rows = [_matched_oversampling(w) for w in rows]
    elif OVERSAMPLING_POLICY is OversamplingPolicy.pool:
        rows = [_pool_oversampling(w) for w in rows]

    # The ordering is load-bearing, so assert it rather than trusting the next
    # reader to notice the comment.
    assert rows[-2].id == "W11-steady", \
        "W11-steady needs a bench2 with nothing pending, so it runs before W11"
    assert rows[-1].id == "W11", "W11 mutates bench2 hardest and runs last"
    # After W11 in the list, but `fullrun` runs them in a phase of their own
    # (`feature_groups`), so the ordering above still holds for the rows
    # that mutate bench2.
    return rows + feature_table()



# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------



#: The share of a concurrent row's search phase the write must cover for the
#: row to count as "search during write" (W11). Since the row is measured
#: over the write window, the share of the *append* its qps saw.
W11_MIN_OVERLAP = 0.9


def search_completions(path: Path | None) -> list[float]:
    """The `timestamp` of every record in bfb's `--jsonl-searches` file."""
    out: list[float] = []
    try:
        lines = path.read_text().splitlines() if path is not None else []
    except OSError:
        return out
    for line in lines:
        try:
            ts = json.loads(line).get("timestamp")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(ts, (int, float)):
            out.append(float(ts))
    return out


def write_window_qps(completions_ms: list[float], batch: int,
                     w0: float, w1: float) -> tuple[float, float] | None:
    """`(qps, window_s)` over the searches that completed while the writer ran.

    `completions_ms` are bfb's `--jsonl-searches --absolute-time` stamps
    (epoch milliseconds, one per request, taken as it completes); `w0` and
    `w1` bound the writer in epoch seconds. The window is the writer's span
    clipped to the searches' own, so neither a search that outlived the
    append nor one that started after it is counted as searching during it.

    This is what lets a mixed row's search be as long as it likes: findings 3
    sized it to *end* inside a fixed-rate append, from the previous pair's
    rate, and the rate moved with the search (0927 covered 10 to 12% of
    W11-steady's append, 0929 51% and 84% of W11's). A search that outlives
    the append now costs time and nothing else. None when fewer than two
    requests completed inside it.
    """
    stamps = sorted(t / 1000.0 for t in completions_ms)
    if len(stamps) < 2:
        return None
    a, b = max(w0, stamps[0]), min(w1, stamps[-1])
    inside = sum(1 for t in stamps if a < t <= b)
    if b <= a or inside < 2:
        return None
    return batch * inside / (b - a), b - a


#: The `Result` fields that together name the build a row was measured on.
#: `compare.stale_reasons` refuses a label whose rows carry more than one
#: value of this tuple; the gate is flagged separately (`compare.gate_of`).
#: `visited_set` sits here for the same reason `isa_build` and `optimize` do:
#: two binaries that differ only in `-Dvisited` answer identically and move
#: different amounts of memory, so a label whose rows came from both is a mixed
#: build and `compare.mixed_build_reasons` says so rather than averaging them.
BUILD_KEYS = ("engine_build", "engine_binary", "isa_build", "optimize", "profile",
              "visited_set")


def build_identity(run_meta: dict) -> dict:
    """What `run.json` says about the build and the gate, in row form.

    Stamped onto every `Result` of the invocation, so the identity travels
    with the measurement rather than with the file it is merged into.
    """
    sm = run_meta.get("strawmann") or {}
    qd = run_meta.get("qdrant") or {}
    if sm:
        build = (sm.get("commit") + ("-dirty" if sm.get("dirty") else "")
                 if sm.get("commit") else None)
        binary = sm.get("binary_sha256")
    else:
        # The image digest where there is one, the binary's sha256 where the
        # run used `--qdrant-binary`. Same role — which image actually ran —
        # and §8's sink refuses a row that carries neither, so a native Qdrant
        # would have been unpublishable for want of a fallback rather than for
        # want of an identity.
        build = qd.get("version")
        binary = qd.get("digest") or qd.get("binary_sha256")
    return {"gate": run_meta.get("gate"), "profile": run_meta.get("profile"),
            "engine_build": build, "engine_binary": binary,
            "isa_build": run_meta.get("isa_build"),
            "optimize": sm.get("optimize") if sm else None,
            # strawmANN's alone: Qdrant has no such build knob, and a `None`
            # beside its rows reads correctly as "not a thing this engine has".
            "visited_set": sm.get("visited_set") if sm else None}


#: A row that finished faster than this measured bfb's startup and the ramp as
#: much as the engine. It is flagged, and `--min-duration` scales `-n` up.
MIN_ROW_S = 2.0



def exact_of(w: Workload) -> bool:
    """Whether the row searched exhaustively (`--search-exact`).

    An exact row's recall@10 is 1.0 by construction, not by measurement, and
    §8.5's T1 is what certifies the construction: it checks exact search
    against the fp64 oracle. Recording the flag is what lets the §8 sink say
    so, instead of refusing the row for a recall it can never join — the sweep
    joins on `ef`, and an exhaustive search has none. W9 was rejected on every
    run this project has made for exactly that reason.
    """
    return "--search-exact" in w.args


def ef_of(w: Workload) -> int | None:
    """The `ef` a row searches at, if it names one.

    Rows that do not name one search at the engine's default, which is not the
    same claim, so they report None rather than 128.
    """
    return _flag_int(w.args, "--search-hnsw-ef")


def n_of(w: Workload) -> int | None:
    """The `-n` a row was invoked with, or None if it names none."""
    return _flag_int(w.args, "-n")


#: What `OversamplingPolicy.matched` asks for. Two, because findings 42 swept
#: none/2/4/8 and measured `oversampling 2` taking ~90% of the total gain with 4
#: and 8 adding almost nothing above `ef` 64: the pool stops binding at roughly
#: twice `limit`. A larger number would buy nothing and cost rescore.
MATCHED_OVERSAMPLING = 2


def _matched_oversampling(w: Workload) -> Workload:
    """`--quantization-oversampling 2` on a quantized search row that names none.

    Upload rows are left alone (the flag is a search parameter), as are rows on
    the fp32 collections, and as is any row that already names an oversampling:
    W7 sends 4 because binary quantization is inert without it, and a policy
    that overwrote a row's own choice would be changing two things at once.
    """
    if w.upload_only or "--search" not in [str(a) for a in w.args]:
        return w
    if collection_of(w) not in quantized_collections():
        return w
    if "--quantization-oversampling" in [str(a) for a in w.args]:
        return w
    return dataclasses.replace(
        w, args=[*w.args, "--quantization-oversampling", str(MATCHED_OVERSAMPLING)])


def identical_invocations() -> list[list[str]]:
    """Search rows that run the same bfb invocation under different ids.

    `W12-sel1` and `W12-sel1-ef128` send identical arguments to one
    collection; the second is the ladder's point at the base row's `ef`. Two
    measurements of one configuration, and on 0925 the verdicts disagreed
    (1.12x against parity), because each row's band came from its own
    spread and one Qdrant pass dipped on only one of them. The open-loop arms
    share their arguments too and are not one configuration: `rps_fraction`
    is in the key.
    """
    groups: dict[tuple, list[str]] = {}
    for w in table():
        if w.upload_only:
            continue
        key = (tuple(str(a) for a in w.args), w.query_collection, w.query_strategy,
               tuple(str(a) for a in (w.background or ())), w.keyword_filter,
               w.rps_fraction)
        groups.setdefault(key, []).append(w.id)
    return [ids for ids in groups.values() if len(ids) > 1]


def widest_per_configuration(rsd: dict[str, float]) -> dict[str, float]:
    """`rsd` with every row of an identical invocation given the group's
    widest spread, so one configuration gets one band and one verdict."""
    out = dict(rsd)
    for ids in identical_invocations():
        got = [rsd[i] for i in ids if i in rsd]
        if got:
            for i in ids:
                if i in rsd:
                    out[i] = max(got)
    return out


def pool_oversampling(ef: int, limit: int) -> float:
    """The oversampling that makes Qdrant's rescore pool `ef` candidates:
    it takes `limit x oversampling` from the quantized walk."""
    return max(1.0, ef / limit)


def _pool_oversampling(w: Workload) -> Workload:
    """`--quantization-oversampling ef / limit` on a quantized search row.

    Replaces a row's own value, unlike `matched`: W7's 4 is binary's default
    remedy for a `limit`-sized pool, and a pool matched to `ef` is the thing it
    approximated. Upload rows and the fp32 collections are left alone.
    """
    if w.upload_only or "--search" not in [str(a) for a in w.args]:
        return w
    if collection_of(w) not in quantized_collections():
        return w
    args = [str(a) for a in w.args]
    ef, limit = ef_of(w), int(args[args.index("--search-limit") + 1])
    ov = f"{pool_oversampling(ef, limit):g}"
    if "--quantization-oversampling" in args:
        i = args.index("--quantization-oversampling")
        new = [*w.args[:i + 1], ov, *w.args[i + 2:]]
    else:
        new = [*w.args, "--quantization-oversampling", ov]
    return dataclasses.replace(w, args=new)


def quant_of(w: Workload) -> dict:
    """`--quantization-oversampling` / `--quantization-rescore`, as the row sent them."""
    out: dict = {"quantization_oversampling": None, "quantization_rescore": None}
    if "--quantization-oversampling" in w.args:
        with contextlib.suppress(IndexError, ValueError):
            out["quantization_oversampling"] = float(
                w.args[w.args.index("--quantization-oversampling") + 1])
    if "--quantization-rescore" in w.args:
        try:
            v = w.args[w.args.index("--quantization-rescore") + 1].lower()
            out["quantization_rescore"] = {"true": True, "false": False}[v]
        except (IndexError, KeyError):
            pass
    return out


#: bfb's own defaults at the pinned commit (`src/args/mod.rs`): `--parallel 2`,
#: `--threads 2`, `--connections 1`. `check_bfb_pin` is what makes recording
#: them a fact rather than a guess.
BFB_DEFAULT_PARALLEL = 2
BFB_DEFAULT_THREADS = 2
BFB_DEFAULT_CONNECTIONS = 1


def _flag_value(args: list[str], *names: str) -> str | None:
    """The value after the first of `names` present in `args` with one, or None."""
    for n in names:
        if n in args:
            i = args.index(n)
            if i + 1 < len(args):
                return args[i + 1]
    return None


def _flag_int(args: list[str], *names: str) -> int | None:
    """`_flag_value` as an integer, or None where it is absent or not one."""
    v = _flag_value(args, *names)
    if v is None:
        return None
    try:
        return int(v)
    except ValueError:
        return None


def client_concurrency(w: Workload) -> dict:
    """What the load generator was asked to offer, per row.

    The rows do not agree about this and the table prints their throughput in
    one column: W3 pins `-p 1`, W4 `-p 64 -t 16 -c`, the W10 ladder `-p 8`, and
    W5, W6, the W6 ladder and both W12 ladders pin nothing and take bfb's
    default of 2. None of it reached `rows.json`, so a reader comparing two qps
    cells could not see that one row offered four times the concurrency of the
    other. Findings 52 has the two wrong conclusions that came of it, both drawn
    in one sitting from the published columns.

    An unpinned flag records bfb's default rather than `None`: the row *did*
    offer a concurrency, and "unset" reads as "unknown" when it is neither.
    `client_defaults` says which values were not the row's own, because "pinned
    at 8" and "bfb's default of 2" are different facts about a measurement.

    `client_parallel` is `None` on an open-loop row, where it would be a
    fiction: bfb's own help says `--parallel` is "ignored when --rps is set",
    and §4's arms omit it deliberately, the rate being what paces them.
    """
    args = [str(a) for a in w.args]
    parallel = _flag_int(args, "-p", "--parallel")
    threads = _flag_int(args, "-t", "--threads")
    conns = _flag_int(args, "-c", "--connections")
    defaulted: list[str] = []
    if "--rps" in args or w.rps_fraction is not None:
        parallel = None
    elif parallel is None:
        parallel = BFB_DEFAULT_PARALLEL
        defaulted.append("-p")
    if threads is None:
        threads = BFB_DEFAULT_THREADS
        defaulted.append("-t")
    if conns is None:
        conns = BFB_DEFAULT_CONNECTIONS
        defaulted.append("-c")
    return {"client_parallel": parallel, "client_threads": threads,
            "client_connections": conns, "client_defaults": " ".join(defaulted)}


def load_mode_of(w: Workload) -> LoadMode:
    """Closed loop, open loop, or neither.

    §7.4: "`--rps` (fixed rate) and `--parallel` (closed loop) measure
    different things. Use `--rps` for latency claims and closed-loop for
    saturation throughput. Never quote a closed-loop p99 as a latency result."
    A reader cannot apply that rule unless the row says which it is, and
    inferring it from the workload id means encoding §4's table a second time.

    `--scroll -p 8` is a closed loop too: W13 was labelled `upload` because
    the test asked only about `--search`, and a scroll row with a five-figure
    qps then carried the load mode of an ingest row.
    """
    # `rps_fraction` as well as the flag: §4's open-loop arms carry the
    # fraction in the table and gain `--rps` only once the runner has resolved
    # it against measured saturation, so a row read straight from `table()`
    # has the intent and not yet the flag. Keying on the flag alone filed
    # every one of them as a closed loop — which is the exact §7.4 confusion
    # this function exists to prevent.
    if "--rps" in w.args or w.rps_fraction is not None:
        return LoadMode.open_loop
    # W16 searches on the config path, which spells no `--search`, and so
    # does W15: every BM25 search row was filed as an upload.
    if ("--search" in w.args or "--scroll" in w.args or w.dataset_tests == "search"
            or (w.text is not None and w.text.kind == "search")
            or (w.feature is not None and w.feature.kind in ("search", "scroll"))):
        return LoadMode.closed_loop
    return LoadMode.upload


def collection_of(w: Workload) -> str | None:
    v = _flag_value(w.args, "--collection-name")
    return v if v is not None else w.query_collection


def created_collection_of(w: Workload) -> str | None:
    """The collection an upload row creates. The text and filtered-tests rows
    name theirs in a config file, where `collection_of` does not look."""
    if w.text is not None:
        return W15_COLLECTION
    if w.dataset_tests is not None:
        return W16_COLLECTION
    if w.feature is not None:
        return w.feature.collection
    return collection_of(w)


def declined_upstream(w: Workload, declined: dict[str, tuple[str, str]]) -> str | None:
    """Why `w` cannot run because the upload that creates its collection was
    declined, or None. `declined` maps a collection to (upload row, detail).

    The 1211 night sent W20 and W20-sat to a collection whose upload had
    answered UNIMPLEMENTED: both came back FAILED on "collection not found",
    and a FAILED row refused the README over a documented non-goal.
    """
    c = None if w.upload_only else collection_of(w)
    if c is None or c not in declined:
        return None
    row, detail = declined[c]
    return f"{row} was declined: {detail}"


def unimplemented_detail(text: str) -> str:
    """What an UNIMPLEMENTED answer named, from bfb's output. The message runs
    to the gRPC metadata or the end of the line; a pattern that stopped at the
    first capital M cut "always in RAM" to "always in RA"."""
    m = re.search(r"not supported (.*?)(?: MetadataMap \{|$)", text, re.MULTILINE)
    return m.group(1).strip() if m and m.group(1).strip() else "documented non-goal"


def batch_size_of(w: Workload) -> int:
    v = _flag_int(w.args, "--search-batch-size")
    return v if v is not None else 1


def static_notes(w: Workload) -> list[str]:
    """What a reader has to know about a row that the number does not say."""
    out = []
    if batch_size_of(w) > 1:
        # bfb times the batch request, so p50/p99 are per 16 queries, not per
        # query; the table would otherwise read them as a 16x slower engine.
        out.append(f"per-batch latency ({batch_size_of(w)} queries/request)")
    if w.dataset_tests == "search":
        out.append("queries and their conditions: the dataset's own tests.jsonl")
    elif w.query_collection and w.query_strategy != "from-start":
        out.append(f"queries: dataset, {w.query_strategy}")
    if w.background:
        out.append("concurrent append of synthetic vectors; recall not measured")
    return out


#: bfb prints both. `rps = per_sec() / search_batch_size`, so on a batched row
#: `rps` counts batch *requests* while `qps` counts the queries inside them.
#: Reading `rps` on W5 made a 2.2x speedup look like a 7x regression, and two
#: independent runs agreed on the wrong number, repetition does not correct a
#: units error.
_QPS = re.compile(r"Median qps: ([0-9.]+)")
_RPS = re.compile(r"Median rps: ([0-9.]+)")

#: §12 requires an unsupported construct answer UNIMPLEMENTED naming itself,
#: whether it is a permanent §1 non-goal (sharding, sparse vectors) or an
#: unbuilt phase of §2's surface (payload, filtering — M7, optional per §10).
#: An engine doing that is behaving as specified; reporting it as FAILED makes
#: a boundary indistinguishable from a bug.
_UNIMPL = "Operation is not implemented or not supported"


def _placement_of(args: list) -> tuple[str | None, list[str]]:
    """`--memory-vectors`'s value and the args without it. bfb's config
    subcommands take no such flag: the placement moves into the upload
    config, and a search creates nothing."""
    out = [str(a) for a in args]
    if "--memory-vectors" not in out:
        return None, out
    i = out.index("--memory-vectors")
    return out[i + 1], out[:i] + out[i + 2:]


def command_for(w: Workload, uri: str, results: Path, common: list[str]) -> list[str]:
    """The bfb invocation for one row.

    A row with `query_collection` goes through `bfb search --file`, whose
    queries come from the dataset; everything else keeps the flag-driven path.
    The generated config is written into the result directory rather than a
    temporary file, so what a run measured is recoverable from what it left
    behind.

    The global flags still apply on the subcommand path: `--search-limit`,
    `--search-hnsw-ef`, `--quantization-*`, `-n`, `-p`, `-t`, `-c`, `--rps` and
    `--json` are all read from `Args` by the config processor.
    """
    base = [str(BFB), *common, "--uri", uri, "--json", str(results / f"{w.id}.json")]
    if w.text is not None:
        memory, args = _placement_of(w.args)
        cfg = results / f"{w.id}.{w.text.kind}.yaml"
        cfg.write_text(text_upload_config(W15_COLLECTION, memory) if w.text.kind == "upload"
                       else text_search_config(W15_COLLECTION, w.text))
        return [*base, w.text.kind, "--file", str(cfg), *args]
    if w.dataset_tests is not None:
        memory, args = _placement_of(w.args)
        cfg = results / f"{w.id}.{w.dataset_tests}.yaml"
        cfg.write_text(tests_upload_config(W16_COLLECTION, memory)
                       if w.dataset_tests == "upload" else tests_search_config(W16_COLLECTION))
        return [*base, w.dataset_tests, "--file", str(cfg), *args]
    if w.feature is not None and w.feature.kind == "delete":
        # The flag path: an existing collection, nothing created or uploaded.
        _memory, args = _placement_of(w.args)
        return [*base, "--collection-name", w.feature.collection,
                "--skip-create", "--skip-upload", *args]
    if w.feature is not None:
        memory, args = _placement_of(w.args)
        cfg = results / f"{w.id}.{w.feature.kind}.yaml"
        cfg.write_text(feature_upload_config(w.feature, memory) if w.feature.kind == "upload"
                       else feature_scroll_config(w.feature) if w.feature.kind == "scroll"
                       else feature_search_config(w.feature))
        return [*base, w.feature.kind, "--file", str(cfg), *args]
    if w.query_collection is None:
        return base + w.args
    cfg = results / f"{w.id}.search.yaml"
    cfg.write_text(search_config(w.query_collection, w.query_strategy,
                                 w.keyword_filter))
    # `--collection-name`, `--search` and `--skip-setup` are the flag path's
    # spelling; the subcommand takes the collection from the config and does
    # not create anything.
    passthrough = []
    skip_next = False
    for _i, a in enumerate(w.args):
        if skip_next:
            skip_next = False
            continue
        if a == "--collection-name":
            skip_next = True
            continue
        if a in ("--search", "--skip-setup"):
            continue
        passthrough.append(a)
    return [*base, "search", "--file", str(cfg), *passthrough]


#: §7.1: a warm-up pass before every measured search row, its output
#: discarded. Connections, page cache and the engine's own caches are cold on
#: the first requests, and `qps = n / duration` charged that ramp to the row.
WARMUP_N = int(os.environ.get("WARMUP_N", 2_000))


def warmup_command(cmd: list[str], results: Path, wid: str) -> list[str] | None:
    """The same bfb invocation at `WARMUP_N` queries, writing beside the row.

    None where there is nothing to warm up: a row without `-n` (an upload) is
    not searched twice, since creating its collection twice is not a warm-up.
    The JSON goes to `<id>.warmup.json`, never to the row's own path: a
    measured pass that then failed to write would otherwise leave the warm-up's
    file to be read as the measurement.
    """
    if "-n" not in cmd:
        return None
    out = list(cmd)
    i = out.index("-n")
    try:
        out[i + 1] = str(min(int(out[i + 1]), WARMUP_N))
    except (IndexError, ValueError):
        return None
    if "--json" in out:
        out[out.index("--json") + 1] = str(results / f"{wid}.warmup.json")
    return out


def scale_n(args: list[str], factor: int) -> list[str]:
    """`-n` multiplied, for `--min-duration`: a row that finishes in under
    `MIN_ROW_S` is measuring bfb's ramp, and the fix is more queries."""
    if factor <= 1 or "-n" not in args:
        return list(args)
    out = list(args)
    i = out.index("-n")
    with contextlib.suppress(IndexError, ValueError):
        out[i + 1] = str(int(out[i + 1]) * factor)
    return out


def min_duration_action(w: Workload, r: Result, tries: int) -> str | None:
    """What `--min-duration` does with a row that came in under `MIN_ROW_S`.

    `"rerun"`, a reason it is *not* re-run, or None when the row is not short
    (or has already been re-run twice: a row still short at 4x is reported
    short). A row with a concurrent writer is never re-run: a second pass of
    W11 appends the same id range again, which overwrites rather than appends,
    and searches a collection the first pass already changed.
    """
    if (r.status != Status.ok or r.duration_s is None or r.duration_s >= MIN_ROW_S
            or w.upload_only):
        return None
    if w.background:
        return (f"short row ({r.duration_s:.2f} s < {MIN_ROW_S:.0f} s) but not re-run: "
                f"{w.id} mutates its collection, so a second pass would re-append the "
                f"same ids and search a different corpus")
    if tries >= 2:
        return None
    return "rerun"


#: Retries before a contaminated row is published contaminated. The load that
#: reaches a row is a burst rather than a standing process (the gate refuses
#: those up front), and a burst can outlast one row — one retry was not enough
#: on. The asymmetry is stark: a retry costs that row's wall clock,
#: and not retrying costs the run, since one contaminated row refuses the whole
#: document.
CONTAMINATED_RETRIES = int(os.environ.get("CONTAMINATED_RETRIES", 3))


#: How long to wait for the box to go quiet before re-measuring a contaminated
#: row, and how often to look. Short: the load these rows catch is a burst, and
#: a re-measurement that waits five minutes for a two-second interruption has
#: cost more than the row it is saving.
RETRY_SETTLE_TIMEOUT_S = 180.0
RETRY_SETTLE_SAMPLE_S = 2.0


#: How many times a §7.1 gate that fails *only* on quiescence is taken again.
#: The static checks — governor, boost, SMT, THP, NUMA — describe the machine
#: and do not change while a run waits; quiescence describes the moment, and a
#: moment is exactly the thing worth sampling twice.
GATE_RETRIES = int(os.environ.get("GATE_RETRIES", 5))


def env_hash_of_gate(out: str) -> str | None:
    """§7.1's environment hash, read out of the gate's own output.

    Read rather than re-derived, for the reason `profile` is: `bench/setup.py`
    decides what goes into the hash — `smt=` among them — and a second
    derivation here would be a second definition that could drift from it.

    The pattern is the one `check` prints (`setup.py`, "environment hash: ..."),
    which is *not* the `env_hash=` line in the describe-mode body. The first cut
    of this matched the latter, so it never fired and every run.json carried a
    null hash while looking like it carried a real one -- a stamp that silently
    stamps nothing is worse than no stamp, because the refusal that reads it
    (`compare.env_matches`) then permits everything.
    """
    m = re.search(r"environment hash: ([0-9a-f]+)", out)
    return m.group(1) if m else None


def transient_gate_failure(out: str) -> bool:
    """Whether a failed `bench/setup.py check` failed on quiescence alone.

    The one failure waiting can fix: foreign load goes away, a governor or a
    boost setting does not. Shared by this module's per-row retry and
    `fullrun.wait_until_admitted`, which disagreed until 2026-09-27, when
    the second waited two hours on `governor=powersave` after a reboot.
    """
    fails = [ln for ln in out.splitlines() if "FAIL" in ln]
    return bool(fails) and all("NOT quiescent" in ln for ln in fails)


def run_gate_with_retry() -> subprocess.CompletedProcess:
    """`bench/setup.py check`, taken again while its only failure is a transient.

    `fullrun.settle` waits for the box to go quiet, then the gate samples /proc
    for a second; a burst landing between the two condemns the whole arm: a
    23%-of-a-core process arrived in that window and all 25 rows of
    pass 1 were stamped `gate=FAIL`.

    A failing governor will fail again in ten seconds; a process that happened to
    be running will not. So a gate failing on anything *other* than quiescence
    returns immediately, and one failing only on quiescence is waited out. The
    last attempt's output lands in `env.txt` either way, and after `GATE_RETRIES`
    the failing verdict stands and stamps every row.
    """
    for attempt in range(GATE_RETRIES + 1):
        gate = subprocess.run([sys.executable, str(ROOT / "bench/setup.py"), "check"],
                              capture_output=True, text=True)
        if gate.returncode == 0:
            return gate
        out = gate.stdout + gate.stderr
        fails = [ln for ln in out.splitlines() if "FAIL" in ln]
        if not transient_gate_failure(out) or attempt == GATE_RETRIES:
            return gate
        who = next((ln.split("NOT quiescent:", 1)[1].strip()
                    for ln in fails if "NOT quiescent:" in ln), "foreign load")
        print(f"  §7.1 gate failed on {who} alone; waiting and taking it again "
              f"({attempt + 1} of {GATE_RETRIES})", flush=True)
        # The gate has two quiescence verdicts and they need two waits: a
        # named process is watched by the sampler that condemned it, but
        # "load X over N cores" with nobody named is the one-minute average
        # still carrying the previous phase, which no process sample can see
        # go away. Waiting on the sampler there returned in one tick, so five
        # retries were spent in fifteen seconds against a sixty-second decay.
        if who.startswith("load "):
            settle_load_for_retry()
        else:
            settle_for_retry()
    return gate  # unreachable; the loop returns


def settle_load_for_retry() -> None:
    """Wait for the load average to fall under the gate's own threshold.

    The same bound as `settle_for_retry`, polled at the same interval, and
    silent about giving up for the same reason.
    """
    deadline = time.monotonic() + RETRY_SETTLE_TIMEOUT_S
    while time.monotonic() < deadline:
        if load_per_core_pct() <= setup.LOAD_PER_CORE_MAX_PCT:
            return
        print("      waiting for the load average to decay", flush=True)
        time.sleep(RETRY_SETTLE_SAMPLE_S)


def settle_for_retry() -> None:
    """Wait for the foreign process to go away before measuring the row again.

    Uses `foreign_between`, the same sampler that condemned the row, so waiting
    and judging are one instrument — the mistake `fullrun.settle` made by
    watching the load average while the gate watched processes.

    Bounded, and silent about giving up: if the box will not go quiet the row
    is measured anyway and comes back contaminated again, which
    `contaminated_action` then reports as contaminated on every attempt. That
    is the honest outcome and it needs no second message here.
    """
    deadline = time.monotonic() + RETRY_SETTLE_TIMEOUT_S
    while time.monotonic() < deadline:
        before = cpu_sample()
        time.sleep(RETRY_SETTLE_SAMPLE_S)
        if not foreign_between(before, cpu_sample()):
            return
        print("      waiting for the box to go quiet", flush=True)


def contaminated_action(w: Workload, r: Result, tries: int) -> str | None:
    """What to do with a row that had another process on the box while it ran.

    `"rerun"`, a reason it is not, or None when the row is clean.

    A contaminated row is not a slightly worse measurement: the calibration in
    `docs/validation.md` puts 18 foreign cores at +41% and 3 at +11%, and the
    report refuses the row a ratio. One such row also refuses the whole
    document — `render` will not splice a table into README.md when either arm
    has one — so a run of 27 rows can be lost to a burst of load during one of
    them. Measuring it again costs that row's wall clock and usually recovers
    it, which is a much better trade than the run.

    Never a row with a concurrent writer, for the same reason `--min-duration`
    will not re-run one: a second pass of W11 re-appends the same id range,
    which overwrites rather than appends, and searches a collection the first
    pass already changed. That guard is the reason this is a sibling of
    `min_duration_action` rather than a flag on it.
    """
    if r.status != Status.ok or not r.foreign or w.upload_only:
        return None
    if w.background:
        return (f"contaminated ({r.foreign}) but not re-run: {w.id} mutates its "
                f"collection, so a second pass would re-append the same ids and "
                f"search a different corpus")
    if tries >= CONTAMINATED_RETRIES:
        return (f"contaminated ({r.foreign}) on every one of "
                f"{CONTAMINATED_RETRIES + 1} attempts")
    return "rerun"


#: The row whose measured throughput the open-loop arms are a fraction of.
SATURATION_ROW = "W4"

#: The highest rate bfb, at the pinned commit on four client cores, will
#: actually send. Measured rather than extrapolated: 29,734 delivered of 30,000
#: offered, against a server saturating at 32,900; above that the generator's
#: ceiling and the server's could not be told apart here.
#:
#: Was 4,000 until findings 33, which was the reaping bug measuring itself
#: (delivery decayed with load: 99% at 2,000/s, 77% at 20,000). §4's fractions
#: are of what the *engine* can serve, so capping here keeps the offered rate a
#: rate that was offered.
GENERATOR_CEILING_QPS = 30000.0


def with_placement(w: Workload, placement: str | None) -> Workload:
    """`w` with `--memory-vectors <placement>` where the row creates a collection.

    The two engines' defaults differ — strawmANN `pinned`, Qdrant `cached` — so an
    unconfigured run compares two residencies. Qdrant does not report a placement
    unless asked, so the refusal read "not captured for qdrant", which looks like
    a harness oversight rather than the real state. Asking it for `cached` changes
    nothing it does and makes it say so.

    Provenance, not configuration, and so deliberately absent from the harness
    stamp. Only the collection-creating rows: `--memory-vectors` is creation-time
    and a search row runs with `--skip-setup`.
    """
    if not placement or "--skip-setup" in w.args:
        return w
    return dataclasses.replace(w, args=[*w.args, "--memory-vectors", placement])


def saturation_qps(done: list, label_dir: Path) -> float | None:
    """The saturating row's measured qps, from this session or the last one.

    This session first: a `--only W4,W4-sat50` run measures W4 and the arm
    against *that* number, which is the point of "measured saturation". A
    previous `rows.json` second, so `--only W4-sat50` on its own resolves
    rather than refusing — but only from a row that actually succeeded, since
    a fraction of a failed row's qps is a fraction of nothing.

    None when neither has it. The caller refuses the row; it does not invent a
    rate, because a rate nobody measured is exactly the constant this change
    removed.
    """
    for r in done:
        if getattr(r, "id", None) == SATURATION_ROW and r.status == Status.ok and r.qps:
            return float(r.qps)
    path = label_dir / "rows.json"
    if path.exists():
        try:
            for r in json.loads(path.read_text()):
                if r.get("id") == SATURATION_ROW and r.get("status") == Status.ok and r.get("qps"):
                    return float(r["qps"])
        except (OSError, json.JSONDecodeError):
            pass
    return None


def resolve_rps(w: Workload, sat: float | None) -> tuple[Workload, int | None]:
    """`w` with its `--rps` filled in from `sat`, and the rate chosen.

    A row with no fraction passes through untouched. A row with one and no
    saturation to scale comes back with `None` for the rate, and the caller
    files it as a failure naming the missing row rather than running it at
    whatever bfb defaults to.
    """
    if w.rps_fraction is None:
        return w, None
    if not sat:
        return w, None
    # The *reference* is capped, not the resulting rate. Capping the rate
    # collapsed all three arms onto the ceiling — 50%, 70% and 90% of 22,995
    # all became 4,000 — which is one arm wearing three names. Capping the
    # reference keeps three distinct rates inside the range the generator has
    # been measured to deliver, which is what the fractions are for: a load
    # ladder, not a single point.
    rate = max(1, round(min(sat, GENERATOR_CEILING_QPS) * w.rps_fraction))
    return dataclasses.replace(w, args=[*w.args, "--rps", str(rate)]), rate


#: How quiet the engine has to get after an upload before the next row starts,
#: as a fraction of one core, and for how long.
ENGINE_IDLE_CORES = 0.05
ENGINE_IDLE_WINDOW_S = 1.0
ENGINE_IDLE_STABLE = 3
ENGINE_IDLE_TIMEOUT_S = 180.0


def settle_engine(pid: int | None, what: str) -> dict[str, float | None]:
    """Wait for the engine's own background work to finish, after an upload.

    bfb's `--wait-index` returns at *green*, and green is not idle: Qdrant's
    optimizer keeps running past it, so the next row measures search plus the
    residue. Measured, W3 straight after W2, three passes: 1,180 /
    2,013 / 1,402 qps at 5,024 / 528 / 3,252 us of CPU per query, inverse across
    every column at once, while strawmANN held 520/524/518. W2's own
    `index_wait_s` says which pass got lucky — 133 s against 96 and 88.

    That is findings 38's 28% spread on W3 and findings 41's runqueue wait, and
    neither is a property of Qdrant's search.

    Engine-agnostic on purpose: it watches the process's own CPU rather than
    asking Qdrant about its optimizer, so strawmANN returns on the first window.
    A timeout, not a loop forever, and what it waited is recorded on the row.
    """
    if pid is None:
        return {"engine_settle_s": None, "engine_settle_cores": None}
    t0 = time.monotonic()
    stable = 0
    last = procstat.cpu_seconds(pid)
    cores = None
    while time.monotonic() - t0 < ENGINE_IDLE_TIMEOUT_S:
        time.sleep(ENGINE_IDLE_WINDOW_S)
        now = procstat.cpu_seconds(pid)
        if last is None or now is None:
            # Engine gone; the row after this will say so. The last rate we
            # saw is not this engine's final rate and publishing it describes
            # a process that is not there, so the row carries no rate at all.
            cores = None
            break
        cores = (now - last) / ENGINE_IDLE_WINDOW_S
        last = now
        if cores <= ENGINE_IDLE_CORES:
            stable += 1
            if stable >= ENGINE_IDLE_STABLE:
                break
        else:
            stable = 0
    waited = round(time.monotonic() - t0, 2)
    # `cores` is still None when the very first window ended with the engine
    # gone, and a slow window can push `waited` past the threshold on that same
    # path — a loaded box where one `sleep` overruns is enough. Formatting None
    # with `{:.2f}` raised out of here instead of returning the row's nulls,
    # on every upload row, unguarded from `run_one`.
    if cores is None:
        if waited >= ENGINE_IDLE_WINDOW_S:
            print(f"    engine vanished while settling after {what} "
                  f"({waited:.1f}s); the row after this will say so", flush=True)
    elif cores > ENGINE_IDLE_CORES:
        # Only worth saying when it gave up *still busy*. Reporting the last
        # window on a normal exit prints a quiet number under a "still busy"
        # heading, which reads as the opposite of what happened.
        print(f"    engine still busy after {what}: waited {waited:.1f}s and it was "
              f"using {cores:.2f} cores when the wait timed out", flush=True)
    return {"engine_settle_s": waited,
            "engine_settle_cores": None if cores is None else round(cores, 3)}


def unmeasured_blanked(status: Status, perf_row: dict, io: dict,
                       perf: str | None) -> tuple[dict, dict]:
    """A row that did not measure carries no measurement.

    laion 1111's W16 rows failed in 0 s, and their counter sidecar and
    scheduler window still produced figures (`W16-ef64 | 0.63 | 2.11 1.058x
    nominal` in the report), which the fold then counted as a pass that had
    measured them. Blank as a row measured without the sidecar is blank. The
    I/O, pressure and RSS-split figures came from the same 0 s bracket, so
    they go as well; `rss_peak_bytes` and `storage_bytes` stay, as levels of
    the engine rather than of the row.
    """
    if status not in (Status.failed, Status.no_output):
        return perf_row, io
    return perfstat.blank(perf or ""), {**io, **dict.fromkeys(
        procstat.SCHED_FIELDS + procstat.IO_FIELDS + procstat.PSI_FIELDS + procstat.RSS_FIELDS)}


def run_one(w: Workload, uri: str, results: Path, common: list[str],
            storage: str | None = None, n_factor: int = 1,
            stamp: dict | None = None, build: dict | None = None,
            warmup: bool = True, perf: str | None = None,
            sched_sampler: bool = False) -> Result:
    stdout_path = results / f"{w.id}.stdout"
    n_table = n_of(w)
    if n_factor > 1 and not w.upload_only:
        w = dataclasses.replace(w, args=scale_n(w.args, n_factor))
    cmd = command_for(w, uri, results, common)

    # The warm-up runs before anything is sampled or bracketed, so nothing it
    # does lands on the row: not its CPU, not its I/O, not its foreign load.
    warmup_s = None
    wcmd = warmup_command(cmd, results, w.id) if warmup and not w.upload_only else None
    if wcmd is not None:
        tw = time.monotonic()
        subprocess.run(wcmd, capture_output=True, text=True)
        warmup_s = round(time.monotonic() - tw, 3)
    # A mixed row is measured over its writer's span (`write_window_qps`), so
    # the reader stamps each search as it completes.
    search_jsonl = results / f"{w.id}-search.jsonl" if w.background else None
    # The previous pass's JSON goes too: a re-run that failed read its
    # latency, upload_s, index_wait_s and bfb_precision as its own, and one
    # that exited 0 without writing was filed ok on the old qps rather than
    # no-output.
    (results / f"{w.id}.json").unlink(missing_ok=True)
    (results / f"{w.id}-write.json").unlink(missing_ok=True)
    if search_jsonl is not None:
        search_jsonl.unlink(missing_ok=True)
        cmd = [*cmd, "--jsonl-searches", str(search_jsonl), "--absolute-time", "true"]

    l0, cpu0 = load_pct(), cpu_sample()
    when = provenance.now_iso()
    # Bracket the row: I/O is the difference, storage and RSS are the level
    # afterwards. Taken around `bfb` rather than around the whole run so an
    # upload row's writes are attributed to it and not smeared over the table.
    io0 = procstat.snapshot(storage)

    # `perf stat` on the same bracket as the /proc snapshots either side, so a
    # disagreement between the two instruments is about the counters and not
    # about what they covered. Off unless asked for.
    # Per-thread scheduler counters banked while the row runs, so a thread that
    # exits mid-row is still counted. Also off by default — it costs `open`s per
    # thread per tick. Without it the end-of-row sum is survivors-only and
    # `sched_coverage` says how much was missed (0.106 on Qdrant's W3,
    # findings 41).
    sampler = None
    if sched_sampler and io0 is not None:
        sampler = procstat.SchedSampler(io0.pid).start()

    car = None
    if perf and io0 is not None:
        car = perfstat.Sidecar(io0.pid, perf)
        if not car.start():
            # Said out loud. A silent failure here produces a full table of
            # blank hardware columns and nothing that says the instrument
            # never attached.
            print(f"    !! perf sidecar did not attach: {car.note}")

    # A concurrent row starts its second bfb first, so the writes are in
    # flight when the first query goes out. Its output goes to its own files
    # (`<id>-write.json`, `<id>-write.stdout`) so neither process's JSON
    # overwrites the other's.
    bg = None
    bg_t0 = bg_t1 = None
    bg_e0 = None
    bg_done: dict = {}
    if w.background:
        bg_cmd = [str(BFB), *common, "--uri", uri,
                  "--json", str(results / f"{w.id}-write.json"), *w.background]
        bg_t0, bg_e0 = time.monotonic(), time.time()
        bg = subprocess.Popen(bg_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)

        # Reaped on its own thread so its finish time is when it finished, not
        # when the search did — `communicate()` after the search returned
        # timestamped every append at the search's end, so `overlap_s` was always
        # the whole row. An exception here is recorded, not lost: `t1` is always
        # set, so the row is still built and says what happened to its writer.
        def _reap() -> None:
            try:
                bg_done["text"] = bg.communicate()[0]
            except Exception as e:  # noqa: BLE001  (recorded, and the row reports it)
                bg_done["error"] = f"{type(e).__name__}: {e}"
            finally:
                bg_done["t1"], bg_done["e1"] = time.monotonic(), time.time()

        reaper = threading.Thread(target=_reap, daemon=True)
        reaper.start()

    t0 = time.monotonic()
    if w.background:
        proc = run_search_until(cmd, lambda: w11_stop_at(t0, bg_t0, bg_done.get("t1")))
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    # The second half of a two-phase upload, inside the bracket: the build is
    # the row's work, as strawmANN's is inside bfb's own wait.
    finish_s, finish_err = None, ""
    final_kb = final_indexing_threshold_kb(w)
    if (final_kb is not None and proc.returncode == 0 and io0 is not None
            and io0.comm.startswith("qdrant")):
        try:
            finish_s = finish_qdrant_index(uri, created_collection_of(w) or "", final_kb)
        except (OSError, ValueError, TimeoutError) as e:
            finish_err = f"two-phase upload, lowering indexing_threshold: {e}"
    t1 = time.monotonic()
    wall = t1 - t0
    secs = int(wall)

    bg_text, bg_rc, bg_err = "", 0, ""
    if bg is not None:
        reaper.join()
        bg_text, bg_t1, bg_err = bg_done.get("text") or "", bg_done.get("t1"), bg_done.get("error", "")
        if bg.poll() is None:  # the reaper died before it reaped
            bg.kill()
            bg.wait()
        bg_rc = 1 if bg_err else bg.returncode
        (results / f"{w.id}-write.stdout").write_text(bg_text or "")

    # Stopped before the closing snapshot, so the hardware window ends where
    # the /proc window does rather than also covering the thread walk.
    perf_row = car.stop() if car is not None else perfstat.blank(perf or "")
    banked = sampler.stop() if sampler is not None else None
    io = procstat.delta(io0, procstat.snapshot(storage), banked)
    huge = procstat.huge_pages(io0.pid if io0 is not None else None)
    huge |= procstat.memory_state(io0.pid if io0 is not None else None)
    stdout_path.write_text(proc.stdout + proc.stderr)
    # Every number bracketing the row is closed here, ambient ones included,
    # because `foreign_between` divides foreign CPU by `after.t - before.t`: a
    # settle inside the bracket lengthens the denominator and dilutes the §7.1
    # verdict on exactly the rows that needed it (1.50 cores over a 90 s upload
    # fails; 0.61 over a wall stretched by a 130 s settle passes). The settle
    # runs after this, not before.
    l1, cpu1 = load_pct(), cpu_sample()
    # What ran beside the row, from CPU time consumed *during* it.
    foreign = foreign_between(cpu0, cpu1)
    # Now that nothing is left to measure, wait for the engine's own
    # background work. This protects the *next* row and cannot touch this one.
    # Not after a row whose collection is never read again: the caller drops
    # it, which ends the background work a settle would only have waited on
    # (`rows_writing_dead_collections`).
    dead_writer = w.id in rows_writing_dead_collections()
    if dead_writer:
        print(f"    no settle: nothing reads {collection_of(w)} again, and fullrun drops "
              f"it now; a hand run should drop it before the next row", flush=True)
    settled = (settle_engine(io0.pid if io0 is not None else None, w.id)
               if w.upload_only and not dead_writer else
               {"engine_settle_s": None, "engine_settle_cores": None})

    text = proc.stdout + proc.stderr
    if finish_err:
        status, detail = Status.failed, finish_err
    elif proc.returncode == 0 and bg_rc == 0:
        status, detail = Status.ok, ""
    elif _UNIMPL in text:
        status, detail = Status.not_applicable, unimplemented_detail(text)
    elif proc.returncode != 0:
        status, detail = Status.failed, "\n".join(text.strip().splitlines()[-4:])
    else:
        status = Status.failed
        detail = "concurrent append failed: " + (
            bg_err or "\n".join((bg_text or "").strip().splitlines()[-4:]))

    qps_med = rps = None
    wallq: dict = {}
    notes = static_notes(w)
    if n_of(w) != n_table:
        notes.append(f"-n {n_of(w)} ({n_factor}x the table's {n_table})")
    if bg_err:
        notes.append(f"append reaper failed: {bg_err}")
    if status == Status.ok:
        mq, mr = _QPS.findall(text), _RPS.findall(text)
        qps_med = float(mq[-1]) if mq else None
        rps = float(mr[-1]) if mr else None
        wallq = wall_qps_of(results, w.id, batch_size_of(w))
        if wallq and wallq["duration_s"] < MIN_ROW_S:
            notes.append(f"short (<{MIN_ROW_S:.0f} s): {wallq['duration_s']:.2f} s of "
                         f"queries; the ramp is a visible share of the row")
    # The tables print the wall figure; bfb's median stays beside it. A row
    # whose JSON was not written (a failed row) keeps the median so nothing
    # that was measured is lost.
    qps = wallq.get("qps_wall", qps_med) if status == Status.ok else None
    if status == Status.ok and qps is None and not w.upload_only:
        # Exit 0 with nothing to read is not a measurement.
        status = Status.no_output
        detail = (f"bfb exited 0 but wrote no {w.id}.json and printed no `Median qps`; "
                  f"see {stdout_path.name}")

    bgd = background_of(results, w.id) if w.background else {}
    overlap = None
    overlap_pct = None
    covered_pct = None
    qps_search = window_s = None
    if bg is not None and bg_t0 is not None and bg_t1 is not None:
        overlap = round(max(0.0, min(t1, bg_t1) - max(t0, bg_t0)), 3)
        bg_wall = bg_t1 - bg_t0
        # Against the reader's search phase (bfb's own `duration_secs`), not
        # its process wall: the ramp and connect are not searching.
        search_s = wallq.get("duration_s") or wall
        overlap_pct = round(min(100.0, 100 * overlap / max(search_s, 1e-9)), 1)
        window = (write_window_qps(search_completions(search_jsonl), batch_size_of(w),
                                   bg_e0, bg_done["e1"])
                  if status == Status.ok and search_jsonl is not None
                  and bg_e0 is not None and bg_done.get("e1") is not None else None)
        if window is not None:
            # The row's qps is the searches that ran while the writer did, and
            # its overlap is how much of the append that saw; the whole
            # search's figure stays beside it.
            qps_search, qps = qps, round(window[0], 1)
            window_s = round(window[1], 3)
            overlap_pct = round(min(100.0, 100 * window_s / max(bg_wall, 1e-9)), 1)
            notes.append(f"qps over the {window_s:.1f} s of the append the search saw"
                         + (f" ({qps_search:,.0f} over the whole search)" if qps_search else ""))
        if status == Status.ok and overlap_pct < 100 * W11_MIN_OVERLAP:
            # The reader's qps spans its whole duration whether or not the
            # writer was still there; below the floor the row is not measuring
            # concurrent *writes*. It is still measuring concurrent engine
            # work, which is why the note below no longer calls it quiet.
            notes.append(f"write overlap {overlap_pct:.0f}%")
        if status == Status.ok:
            if bg_t1 < t1:
                # Not "a quiet collection": the writer exiting is not the
                # engine going quiet. W11's fifth of the corpus trips a
                # from-scratch rebuild that far outlives the append — on
                # dbpedia-openai-1m a 15 s append left the search running 282 s
                # at 175 qps against W10-ef128's 3,001 at the same `ef`. Reading
                # the remainder as quiet inverts the row's meaning.
                notes.append(f"append finished {t1 - bg_t1:.1f} s before the search did")
            elif t1 < bg_t1:
                covered_pct = round(100 * overlap / max(bg_wall, 1e-9), 1)
                notes.append(f"search finished {bg_t1 - t1:.1f} s before the append did "
                             f"({covered_pct:.0f}% of the append was covered)")
            if bgd.get("background_pps") is not None:
                notes.append(f"append {bgd['background_pps']:,.0f} points/s")

    perf_row, io = unmeasured_blanked(status, perf_row, io, perf)

    return Result(
        w.id, status, secs, l0, l1, foreign, qps, rps, detail,
        when=when, session=SESSION,
        load_mode=load_mode_of(w),
        # Not from a row that did not measure, whatever JSON it left behind.
        latency=(latency_of(results, w.id)
                 if status not in (Status.failed, Status.no_output) else {}),
        **client_concurrency(w),
        ef=ef_of(w),
        exact=exact_of(w),
        wall_s=round(wall, 3),
        **with_index_finish(phases_of(results, w.id), finish_s),
        io_source=io.get("io_source", ""),
        rss_peak_bytes=io.get("rss_peak_bytes"),
        storage_bytes=io.get("storage_bytes"),
        **{k: io.get(k) for k in procstat.IO_FIELDS},
        **{k: io.get(k) for k in procstat.SCHED_FIELDS},
        **{k: io.get(k) for k in procstat.PSI_FIELDS},
        **{k: io.get(k) for k in procstat.RSS_FIELDS},
        psi_scope=io.get("psi_scope", ""),
        **huge,
        **perf_row,
        collection=collection_of(w), recall_joinable=w.recall_joinable,
        qps_bfb_median=qps_med,
        duration_s=wallq.get("duration_s"), n_queries=wallq.get("n_queries"),
        overlap_s=overlap, notes="; ".join(notes),
        n_requested=n_of(w),
        harness_hash=stamp_hash(stamp) if stamp is not None else None,
        ratio_policy=w.ratio_policy, write_overlap_pct=overlap_pct,
        append_covered_pct=covered_pct, qps_search=qps_search, write_window_s=window_s,
        qps_basis="write-window" if window_s is not None else "",
        needs_payload_index=w.needs_payload_index,
        payload_index_suppressed=payload_index_suppressed(w),
        warmup_s=warmup_s,
        **quant_of(w),
        acorn="--acorn" in w.args,
        **precision_of(results, w.id),
        search_stop="clock" if getattr(proc, "clock_stopped", False) else "",
        **bgd,
        **settled,
        **(build or {}),
    )


def write_report(label: str) -> None:
    """Render the HTML report for this run, if the uv environment exists.

    Invoked through `uv run` rather than imported: this module is stdlib-only
    by design so a run works on a fresh clone, and importing pandas at the top
    would make an unrelated `workloads.py list` fail on a machine that has not
    synced. A missing environment is reported, not fatal, since the numbers are
    already written by the time this runs and losing them to a reporting
    failure would be the wrong order of priorities.
    """
    report = ROOT / "bench/harness/report.py"
    if not report.exists():
        return
    cmd = ["uv", "run", "--project", str(ROOT / "bench"), str(report), label]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        print("\n" + r.stdout.strip())
    else:
        print("\nreport generation failed (the results themselves are intact):",
              file=sys.stderr)
        print("  " + "\n  ".join((r.stderr or r.stdout).strip().splitlines()[-4:]),
              file=sys.stderr)
        print(f"  retry with: uv run --project bench bench/harness/report.py {label}",
              file=sys.stderr)


def backfill(label: str) -> int:
    """Recompute what a finished run left recoverable, without re-measuring.

    Latency was always measured: bfb writes every request time into
    `<row>.json`, and the harness simply never extracted it. So a run taken
    before that extraction existed is not missing the data, only the summary,
    and re-running the workloads to obtain a number already on disk would be
    both wasteful and dishonest about which run produced it.

    What cannot be recovered is stated as unknown rather than invented: the
    kernel's I/O counters are gone with the process, and no timestamp was
    recorded, so `when` stays empty and the report says "not recorded".
    """
    results = Path(os.environ.get("RESULTS_DIR", ROOT / "bench/results" / label))
    path = results / "rows.json"
    if not path.exists():
        print(f"no rows.json in {results}", file=sys.stderr)
        return 1
    rows = json.loads(path.read_text())
    rows_by_id = by_id()

    changed = 0
    for r in rows:
        w = rows_by_id.get(r["id"])
        lat = latency_of(results, r["id"])
        if lat and not r.get("latency"):
            r["latency"] = lat
            changed += 1
        if w is not None:
            r.setdefault("load_mode", "") or r.update(load_mode=load_mode_of(w))
        # `ef` is NOT backfilled from today's table. A row that ran without a
        # stated `ef` searched at the engine's default, and stamping the value
        # the table carries *now* onto it would join a recall sweep at ef=128
        # to a measurement that was not taken there. Unknown stays None.
        r.setdefault("ef", None)
        # The collection is recoverable, and from the artifact rather than the
        # table: bfb writes `config.collection_name` into its own JSON.
        if r.get("collection") is None:
            bj = results / f"{r['id']}.json"
            try:
                r["collection"] = json.loads(bj.read_text()).get("config", {}).get("collection_name")
            except (OSError, json.JSONDecodeError):
                r["collection"] = None
        r.setdefault("recall_joinable", w.recall_joinable if w is not None else True)
        # The wall-clock qps is in the JSON already; the median that was
        # published stays under its own name.
        if r.get("qps") is not None and r.get("qps_bfb_median") is None:
            wallq = wall_qps_of(results, r["id"], batch_size_of(w) if w is not None else 1)
            if wallq:
                r["qps_bfb_median"] = r["qps"]
                r["qps"] = wallq["qps_wall"]
                r["duration_s"] = wallq["duration_s"]
                r["n_queries"] = wallq["n_queries"]
                changed += 1
        for k in ("when", "notes"):
            r.setdefault(k, "")
    path.write_text(json.dumps(rows, indent=1) + "\n")

    # A minimal run.json for a run that predates it. The dataset is knowable
    # from §4's table, which names it; the engine build is not knowable at all
    # after the fact, so it is written as unrecorded rather than guessed from
    # whatever binary happens to be in zig-out today. That distinction is the
    # whole point of recording provenance.
    meta_path = results / "run.json"
    if not meta_path.exists():
        meta = {
            "label": label,
            "backfilled": provenance.now_iso(),
            "host": provenance.host(),
            "dataset": provenance.dataset_identity(),
            "note": ("reconstructed from a finished run: the dataset is the one §4's "
                     "table names, the engine build was never recorded and cannot be "
                     "recovered, and the I/O counters died with the process"),
        }
        meta_path.write_text(json.dumps(meta, indent=1) + "\n")
        print(f"{label}: wrote a partial {meta_path.name} "
              f"(dataset and host; engine build unrecoverable)")
    # The memory bandwidth is a property of the host, and the host is still
    # here, so a run that predates the record can have it filled in. It is
    # measured *now* rather than when the rows were taken, and the record says
    # so; the report shows the source beside the number.
    meta = json.loads(meta_path.read_text())
    host_meta = meta.setdefault("host", provenance.host())
    if not host_meta.get("memory_bandwidth"):
        bw = provenance.memory_bandwidth(server_log=results / "server.log")
        if bw:
            if bw["source"] != "strawmann startup banner":
                bw["source"] = "strawmann --probe, backfilled after the run"
            host_meta["memory_bandwidth"] = bw
            meta_path.write_text(json.dumps(meta, indent=1) + "\n")
            print(f"{label}: memory bandwidth backfilled into {meta_path.name} "
                  f"({bw['aggregate_gbps']:.1f} GB/s aggregate, {bw['source']})")

    print(f"{label}: latency recovered for {changed} row(s) from the bfb JSON "
          f"already in {results}")
    return 0


#: The boolean flags `run` accepts. Anything else is an error, not a no-op.


def main(argv: list[str]) -> int:
    # Python block-buffers stdout when it is not a tty, so a run redirected to a
    # file shows nothing until it exits. A sweep is 50 minutes; watching it is
    # how a stall gets noticed before it wastes the whole run.
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(line_buffering=True)

    # argparse, like every other driver here. Was ~95 lines of hand-rolled argv
    # scanning plus a separate flag set and usage string — three copies of one
    # list, which is how `--min-durations` came to run the table without
    # re-running short rows and exit 0. The accepted syntax is unchanged,
    # interspersed flags included.
    #: `--data-dir` is accepted before the subcommand *and* on `run`, which is
    #: what the hand-rolled parser did by scanning argv before it dispatched.
    #: A parent parser is how argparse spells that.
    root = argparse.ArgumentParser(add_help=False)
    #: SUPPRESS, because a subparser sharing a parent writes the parent's
    #: default over whatever the top level already parsed: `--data-dir X list`
    #: set the root and then `list` reset it to None.
    root.add_argument("--data-dir", metavar="PATH", default=argparse.SUPPRESS)

    ap = argparse.ArgumentParser(
        prog="workloads.py", description=__doc__, parents=[root],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", parents=[root], help="print §4's table")
    bf = sub.add_parser("backfill", parents=[root], help="recompute derived fields on an existing label")
    bf.add_argument("label")

    run = sub.add_parser("run", parents=[root], help="measure §4's rows against a running engine")
    run.add_argument("uri")
    run.add_argument("label")
    run.add_argument("rows", nargs="*", help="row ids; default is every row")
    #: The dataset root, for a direct invocation. Under `fullrun.py` it arrives
    #: as $STRAWMANN_DATA instead, which is why this sets the root rather than
    #: threading a value through `table()`.
    run.add_argument("--storage", metavar="PATH", default=os.environ.get("STORAGE_DIR"))
    #: Pins the saturation the open-loop arms are a fraction of, instead of each
    #: engine using its own measured W4. Taken per engine, §4's fractions put the
    #: two arms at two different offered loads, which is the comparison
    #: `docs/workloads.md` warns against. One reference — the *slower* engine's
    #: saturation — gives both properties: a fraction of a measured rate, and the
    #: same offered load on both sides.
    run.add_argument("--rps-reference", type=float, metavar="QPS")
    #: Asked of the collection-creating rows. Provenance rather than
    #: configuration: see `with_placement`.
    run.add_argument("--memory-vectors", choices=tuple(Placement))
    #: Which of the two Qdrant experiments this arm is. Both arms of a
    #: comparison must agree; `fullrun.py` passes it through `$SEGMENT_POLICY`
    #: so they cannot be given different ones by accident, and this flag is
    #: for driving `workloads.py` on its own.
    run.add_argument("--segment-policy", choices=tuple(SegmentPolicy),
                     default=None)
    #: `fullrun.py`'s id for one invocation of it, stamped onto `run.json` and
    #: every row this call measures. See `fullrun.SESSION`.
    run.add_argument("--session", metavar="ID", default=None)
    #: Multiplies every search row's `-n`; `--min-duration` re-runs a row that
    #: finished under MIN_ROW_S with a larger `-n`.
    run.add_argument("--n-factor", type=int, default=1, metavar="K")
    #: Where `--min-duration`'s per-row verdict is remembered, so an arm's
    #: passes measure one configuration. The threshold can be straddled: on
    #: W12 settled at 2x in one pass and 4x in another, and the fold
    #: published a median of two configurations. The first pass decides and
    #: writes the factor; later passes read it. Per arm, not per run — the slower
    #: engine's rows are already long enough.
    run.add_argument("--n-pin", metavar="PATH", default=None)
    run.add_argument("--min-duration", action="store_true")
    run.add_argument("--sink", action="store_true")
    run.add_argument("--report", action="store_true")
    run.add_argument("--no-warmup", action="store_true")
    #: Attach `perf stat` to the engine for each row. Opt-in, because it is an
    #: instrument that touches its subject: `perfstat.py --overhead` measures
    #: what it costs, and §7.1's discipline applies to the instrument as much
    #: as to the host. The set name is recorded on every row it measures.
    run.add_argument("--perf", nargs="?", const="default", default=None,
                     choices=tuple(perfstat.EVENT_SETS), metavar="SET",
                     help="hardware counters per row (default set: %(const)s)")
    #: On by default since 2026-08-28. Measured at roughly `threads x 45 us`
    #: per poll, which at the 250 ms interval is 0.2% of one core for
    #: strawmANN's nine threads and 1.4% for Qdrant's seventy — and charged to
    #: the client cpuset, not the engine's. Without it the thread-summed
    #: counters are simply missing on any engine that retires threads mid-row,
    #: which is the whole of findings 41's limitation.
    run.add_argument("--no-sched-sampler", dest="sched_sampler",
                     action="store_false", default=True,
                     help="do not bank per-thread scheduler counters during "
                          "each row. Without the sampler a thread that exits "
                          "mid-row takes its counters with it, "
                          "`sched_coverage` reports how much of the row that "
                          "missed, and every thread-summed counter is withheld "
                          "below 0.95")

    # argparse raises on a bad argument; `main` returns a code. Callers and
    # tests use the latter, and a driver that raises where it used to return
    # turns an argument typo into a traceback in the middle of a sweep.
    try:
        args = ap.parse_args(argv[1:])
    except SystemExit as e:
        return int(e.code or 0)
    if args.cmd is None:
        args = ap.parse_args(["list"])

    data_dir = getattr(args, "data_dir", None)
    if data_dir:
        paths.use_data_dir(data_dir)

    session = getattr(args, "session", None)
    if session:
        global SESSION
        SESSION = session
    if args.cmd == "run":
        if args.segment_policy:
            use_segment_policy(args.segment_policy)
        storage = args.storage
        rps_reference = args.rps_reference
        memory_vectors = args.memory_vectors
        n_factor = max(1, args.n_factor)
        flags = {f"--{name.replace('_', '-')}"
                 for name in ("min_duration", "sink", "report", "no_warmup")
                 if getattr(args, name)}
        perf_set = args.perf
        sched_sampler = args.sched_sampler

    if args.cmd == "list":
        for w in table():
            kind = "load" if w.upload_only else "search"
            print(f"  {w.id:<12} {kind:<7} {w.purpose}")
        return 0

    if args.cmd == "backfill":
        return backfill(args.label)

    uri, label = args.uri, args.label
    wanted = set(args.rows)
    unknown_ids = sorted(wanted - {w.id for w in table()})
    if unknown_ids:
        # `W3x` used to select nothing, run nothing and exit 0.
        print(f"unknown workload id(s): {' '.join(unknown_ids)}; "
              f"`workloads.py list` prints the table", file=sys.stderr)
        return 2
    results = Path(os.environ.get("RESULTS_DIR", ROOT / "bench/results" / label))
    if why := foreign_dataset(results, DATASET):
        print(f"refusing to write into {results}\n  {why}", file=sys.stderr)
        return 2
    results.mkdir(parents=True, exist_ok=True)

    if not BFB.exists():
        print(f"bfb not built at {BFB}", file=sys.stderr)
        print("  git clone -b dev https://github.com/qdrant/bfb && cd bfb", file=sys.stderr)
        print(f"  git checkout {BFB_COMMIT}", file=sys.stderr)
        print("  cargo build --release", file=sys.stderr)
        return 1
    if why := check_bfb_pin():
        print(why, file=sys.stderr)
        return 1

    # §7.1's gate. A failing host does not stop the run, it stamps the result
    # directory so no number from it can be quoted by accident.
    env_txt = results / "env.txt"
    gate = run_gate_with_retry()
    # Appended, not overwritten. `fullrun` runs this twice per arm, and the
    # second invocation used to erase the first's verdict — which is how a run
    # whose search rows were measured under a failed gate came to carry an
    # `env.txt` saying every check passed, and why the evidence of what was busy
    # was gone by the time anyone looked.
    with env_txt.open("a") as f:
        f.write(gate.stdout + gate.stderr)
    gate_ok = gate.returncode == 0
    # Which experiment this is, not how well it went: `isolated` attributes a
    # difference to the engine, `as-deployed` says whether a user would see it.
    # Read from the gate's own output rather than re-deriving it here, so there
    # is one definition of the word and `bench/setup.py` owns it.
    m = re.search(r"measurement profile: (\S+)", gate.stdout + gate.stderr)
    profile = m.group(1) if m else "unknown"
    # The §7.1 hash of the machine, read from the gate's output rather than
    # re-derived here: `bench/setup.py` owns what goes into it.
    #
    # Recorded because a stored spread is only a floor for the environment it
    # was measured in. A Qdrant W4 of 10,313 was read against a
    # 14,716 aggregate and taken for a 30% regression; the aggregate was
    # SMT-off and the host had since booted SMT-on, and nothing carried the
    # hash in a form a tool could check (findings 46).
    env_hash = env_hash_of_gate(gate.stdout + gate.stderr)
    print(f"§7.1 environment gate: {'pass' if gate_ok else 'FAIL'}  "
          f"[{profile}]  (see {env_txt})")
    if not gate_ok:
        print("  -> every number below is development-grade and unpublishable")

    # What can be measured about the engine besides its throughput, reported
    # before the run rather than discovered as nulls in the table afterwards.
    probe = procstat.snapshot(storage)
    if not probe:
        print("engine: no strawmann or qdrant process found; storage and I/O "
              "will be blank in this run")
    else:
        print(f"engine: {probe.comm} pid {probe.pid}, "
              f"I/O via {probe.io_source or 'UNAVAILABLE'}, "
              f"storage {probe.storage_path or 'UNKNOWN'}")
        if probe.engines_running > 1:
            print("  !! more than one engine process is running. §7.1 measures "
                  "one at a time; they share the page cache and the memory bus")
        if not probe.io_source:
            print("  -> /proc/<pid>/io is owner-only and this process has no "
                  "cgroup io.stat; I/O counts will be blank")
        if probe.storage_path is None:
            if probe.storage_bytes == 0:
                # `procstat.store_bytes_for`: no `--data-dir` on the engine's
                # command line means there is no store, and its size is 0 by
                # construction. Saying "unknown" here while the row recorded 0
                # made the log contradict the table.
                print("  -> no storage directory: the engine runs without "
                      "--data-dir, so storage is 0 by construction, not measured")
            else:
                print("  -> storage directory unknown, reported as such rather "
                      "than as zero. Pass --storage <path> or set STORAGE_DIR")
        for line in strawmann_start_requirements(probe.comm, wanted,
                                                 provenance.cmdline(probe.pid)):
            print(line)

    if perf_set:
        # Before the rows, not discovered as a table of blanks after them.
        pairs = perfstat.resolve(perfstat.EVENT_SETS[perf_set])
        got = {e.field for e, _ in pairs}
        print(f"perf: sidecar on, event set {perf_set!r}")
        print("  -> " + ", ".join(name for _, name in pairs))
        # Warmed here, before the first row, because it spins a core for 200 ms
        # and every row counts what ran during it against the quiet-host
        # budget. Called lazily from the sidecar it landed inside the first
        # row's own foreign-load window. See `perfstat.ref_cycles_hz`.
        hz = perfstat.ref_cycles_hz()
        print(f"  -> ref-cycles calibrated at {hz / 1e9:.4f} GHz; effective "
              f"frequency is that times each row's cycles/ref-cycles"
              if hz else
              "  !! could not calibrate the reference rate: rows will carry a "
              "frequency *ratio* and no frequency")
        absent = [e.field for e in perfstat.EVENT_SETS[perf_set] if e.field not in got]
        if absent:
            print("  !! not supported on this host, and reported as unmeasured "
                  "rather than zero: " + " ".join(absent))
        if not probe:
            print("  !! no engine process to attach to; every hardware column "
                  "will be blank")
        elif (blocked := perfstat.attach_blocked(probe.pid)):
            # Said before the rows, because it is not fixable from inside the
            # run and the whole arm's hardware columns depend on it. A
            # containerised Qdrant is this case on every host where the harness
            # is not root.
            print(f"  !! CANNOT ATTACH to {probe.comm} (pid {probe.pid}): {blocked}")
            print("     every hardware column on this arm will be blank, and the "
                  "report will say the engine could not be counted rather than "
                  "that it counted zero")

    # One machine-readable record of what this run was, beside the human one.
    # The HTML report is written for people who did not run it, and a number
    # whose engine, dataset and date are unstated is not checkable by them.
    run_meta = provenance.collect(label, uri,
                                  probe.pid if probe else None,
                                  probe.comm if probe else None,
                                  dataset=DATASET, results=results)
    run_meta.update(
        gate=Gate.passed if gate_ok else Gate.failed,
        profile=profile,
        env_hash=env_hash,
        bfb_pin=BFB_PIN, bfb_client=BFB_CLIENT, harness_client=HARNESS_CLIENT,
        queries=QUERIES, exact_queries=EXACT_QUERIES, upload_n=upload_n(),
        io_source=probe.io_source if probe else "",
        storage_path=probe.storage_path if probe else None,
        engines_running=probe.engines_running if probe else 0,
        # Outside `harness_stamp()` on purpose: this is per engine and the
        # stamp is hashed into every row's identity, so a value here would make
        # the two arms STALE against each other and refuse every ratio. See
        # `with_placement`.
        memory_vectors_requested=memory_vectors,
        # Which instrument was attached, at the run level, so a report can see
        # the mismatch between two arms without reading every row. Outside
        # `harness_stamp()` on purpose: see `STAMP_KEYS`.
        perf_set=perf_set or "",
        harness=harness_stamp(),
    )
    # Which ISA build served, from the server's own banner (or its `--probe`),
    # so an ISA-sweep arm does not ingest into the §8 sink as `native`.
    if "strawmann" in run_meta:
        # Asked of the image that is serving (`/proc/<pid>/exe`), not of the
        # path it was started from: `binary_sha256` is taken through /proc, and
        # probing the on-disk path answered for whatever had been built there
        # since. See `provenance.probe_path_of`.
        binary = provenance.probe_path_of(run_meta["strawmann"])
        server_log = results / "server.log"
        isa = provenance.isa_build(server_log=server_log, binary=binary)
        if isa:
            run_meta["isa_build"] = isa
        # Optimize mode and the tier the kernels actually reached. §9 licenses
        # numbers from ReleaseFast only, and until this was recorded a Debug
        # binary at the default path served a full run indistinguishably: same
        # commit, same `isa build: native`, nothing to contradict it.
        run_meta["strawmann"].update(
            provenance.build_flags(server_log=server_log, binary=binary))
    if session:
        run_meta["session"] = session
    run_meta["started"] = arm_started(results, run_meta.get("started"), session)
    (results / "run.json").write_text(json.dumps(run_meta, indent=1) + "\n")

    stamp = run_meta["harness"]
    build = build_identity(run_meta)
    warmup = "--no-warmup" not in flags
    (results / "pin.txt").write_text(
        f"harness        {stamp.get('commit') or 'unknown'}"
        f"{' (dirty)' if stamp.get('dirty') else ''}\n"
        f"dataset        {DATASET} (d={DIM})\n"
        f"metric         {METRIC}\n"
        f"segments       {SEGMENT_POLICY} ({policy_means()})\n"
        f"collection     segments={segments() or 'engine default'} "
        f"indexing_threshold_kb={INDEXING_THRESHOLD_KB} "
        f"full_scan_threshold_kb={FULL_SCAN_THRESHOLD_KB} on_disk_payload={ON_DISK_PAYLOAD}\n"
        f"bfb            {BFB_PIN}\n"
        f"bfb client     {BFB_CLIENT}\n"
        f"harness client {HARNESS_CLIENT}\n"
        f"engine         {label} @ {uri}\n"
        f"gate           {'pass' if gate_ok else 'FAIL'}\n"
        f"profile        {profile}\n"
        f"env_hash       {env_hash or 'unknown'}\n"
        f"queries        {QUERIES} ({EXACT_QUERIES} for exact)\n"
        f"upload         {upload_n()} of {UPLOAD_N} requested "
        f"({corpus_rows() or 'corpus not read'} in the corpus)\n"
        f"io source      {(probe.io_source if probe else '') or 'unavailable'}"
        f" (proc = syscalls + block bytes, cgroup = block ops + bytes)\n"
        f"storage path   {(probe.storage_path if probe else None) or 'unknown'}\n")

    common = bfb_common()

    rows = [w for w in table() if not wanted or w.id in wanted]
    # `--min-duration`'s verdict from this arm's first pass, if there was one.
    n_pin_path = Path(n_pin) if (n_pin := getattr(args, "n_pin", None)) else None
    n_pins: dict[str, int] = {}
    if n_pin_path is not None and n_pin_path.exists():
        try:
            n_pins = {k: int(v) for k, v in json.loads(n_pin_path.read_text()).items()}
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            n_pins = {}
    # Only `--min-duration` produces the verdict this file records, and only
    # the default `--n-factor` may be overridden by it. Without the first guard
    # a hand run that omitted `--min-duration` would write 1 for every row, and
    # the pass that read it would skip the escalation entirely and publish
    # short rows as the ramp measurements the flag exists to prevent. Without
    # the second an explicit `--n-factor 4` would be silently discarded by a
    # stale pin, and a flag quietly ignored is worse than one refused.
    pinning = "--min-duration" in flags and n_factor == 1
    if n_pins and not pinning:
        why = ("--n-factor was given explicitly" if n_factor != 1
               else "this run has no --min-duration verdict to pin")
        print(f"  ignoring the -n pin in {n_pin_path}: {why}")
    elif n_pins:
        print(f"  -n factors pinned from this arm's first pass: "
              f"{', '.join(f'{k} x{v}' for k, v in sorted(n_pins.items()) if v > 1) or 'all 1x'}")
    out: list[Result] = []
    declined: dict[str, tuple[str, str]] = {}
    for table_row in rows:
        # §4's open-loop arms are a fraction of *measured* saturation, so the
        # rate is only known once W4 has run. Resolved here rather than in
        # `table()`, which cannot see a measurement.
        w = with_placement(table_row, memory_vectors)
        if (why := declined_upstream(w, declined)) is not None:
            print(f"\n=== {w.id} ===\n    n/a, not run: {why}")
            out.append(Result(id=w.id, status=Status.not_applicable, seconds=0,
                              load_start=0, load_end=0, foreign="", detail=why,
                              when=provenance.now_iso()))
            continue
        rate, sat = None, None
        if w.rps_fraction is not None:
            # The pinned reference wins where one was given: it is what makes
            # the two engines' arms the *same* offered load, which is the
            # property the constants had and the per-engine reading loses.
            sat = rps_reference or saturation_qps(out, results)
            # A pinned reference above what this engine just measured turns the
            # high arms into queues: the p50 that comes back is the queue's. On
            # W4-sat90 offered 3,136/s against a 2,564/s saturation
            # and returned 7.5 s. Said when the arm resolves and the run could
            # still be stopped, not only in the row's note afterwards.
            if rps_reference is not None:
                own = saturation_qps(out, results)
                offered_rate = w.rps_fraction * rps_reference
                if own and rps_reference > own and offered_rate > own:
                    print(f"    !! offering {offered_rate:,.0f}/s ({w.rps_fraction:.0%} of the "
                          f"pinned {rps_reference:,.0f}) to an engine that measured "
                          f"{own:,.0f}/s at {SATURATION_ROW}: this arm will queue, and "
                          f"its percentiles will be the queue's rather than the "
                          f"engine's", flush=True)
            w, rate = resolve_rps(w, sat)
            if rate is None:
                print(f"\n=== {w.id} ===\n    skipped: no measured "
                      f"{SATURATION_ROW} to take {w.rps_fraction:.0%} of")
                out.append(Result(
                    id=w.id, status=Status.failed, seconds=0,
                    load_start=0, load_end=0, foreign="",
                    notes=(f"no measured {SATURATION_ROW} in this run or in "
                           f"rows.json and no --rps-reference, so the offered rate "
                           f"is unknown; §4 sets it at {w.rps_fraction:.0%} of "
                           f"saturation and this harness will not substitute a "
                           f"constant"),
                    when=provenance.now_iso()))
                continue
        print(f"\n=== {w.id} ===\n    {' '.join(w.args)}")
        if rate is not None:
            src = ("--rps-reference" if rps_reference
                   else f"this label's measured {SATURATION_ROW}")
            print(f"    offering {rate:,}/s = {w.rps_fraction:.0%} of "
                  f"{sat:,.0f} qps ({src})")
        if w.background:
            print(f"    concurrently: {' '.join(w.background)}")
        def offered(row: Result, rate=rate, w=w, sat=sat) -> Result:
            # What was offered, what it was a fraction of, and whether the
            # reference was pinned or this engine's own — the report can only
            # refuse a cross-arm latency read if the row says which it used.
            # Applied to every measurement, not the first: the retry loops below
            # rebind `r`, and a re-measured open-loop row used to publish with no
            # target at all.
            if rate is None:
                return row
            return dataclasses.replace(
                row, rps_target=rate, rps_fraction=w.rps_fraction,
                saturation_qps=sat,
                rps_reference_source=RpsSource.pinned if rps_reference else RpsSource.own)

        # A pinned row measures what the first pass settled on, so the passes
        # fold one configuration. Both guards matter: without the first, a hand
        # run without `--min-duration` writes 1 for every row and later passes
        # skip the escalation entirely; without the second, an explicit
        # `--n-factor 4` is silently discarded by a stale pin.
        pinned = n_pins.get(w.id) if pinning else None
        base_factor = pinned if pinned is not None else n_factor
        r = offered(run_one(w, uri, results, common, storage, base_factor, stamp, build,
                            warmup, perf_set, sched_sampler))
        # `--min-duration`: a search row that came in under MIN_ROW_S is run
        # again with more queries rather than published as a ramp measurement.
        # Twice at most; a row that is still short at 4x is reported short.
        # Never a row with a concurrent writer: re-running W11 appends the
        # same id range again, which overwrites, and the second search is
        # against a collection the first one already changed.
        tries = 0
        while pinned is None and "--min-duration" in flags:
            action = min_duration_action(w, r, tries)
            if action is None:
                break
            if action != "rerun":
                print(f"    {action}")
                r = dataclasses.replace(r, notes="; ".join(n for n in (r.notes, action) if n))
                break
            tries += 1
            factor = base_factor * (2 ** tries)
            print(f"    short row ({r.duration_s:.2f} s < {MIN_ROW_S:.0f} s); "
                  f"re-running with -n x{factor}")
            r = offered(run_one(w, uri, results, common, storage, factor, stamp, build,
                                warmup, perf_set, sched_sampler))

        # What this row ended up measuring, for the passes that follow. Written
        # per row rather than at the end, so a run that dies mid-table still
        # pins what it finished.
        final_factor = base_factor * (2 ** tries)
        # Only a row that measured: a failed one has no verdict, and pinning its
        # 1x stopped the next pass into the label from ever escalating it (the
        # scifact smoke run, rerun after every W15 row failed on usage).
        if n_pin_path is not None and pinning and not w.upload_only and r.status == Status.ok:
            n_pins[w.id] = final_factor
            try:
                n_pin_path.parent.mkdir(parents=True, exist_ok=True)
                n_pin_path.write_text(json.dumps(n_pins, indent=1, sort_keys=True))
            except OSError as exc:
                print(f"    !! could not write -n pin to {n_pin_path}: {exc}")

        # A row measured under foreign load is refused a ratio, and one of them
        # refuses the whole document. Measuring it again is cheap next to
        # losing the run; `contaminated_action` carries the guards.
        dirty_tries = 0
        while True:
            action = contaminated_action(w, r, dirty_tries)
            if action is None:
                break
            if action != "rerun":
                print(f"    {action}")
                r = dataclasses.replace(r, notes="; ".join(n for n in (r.notes, action) if n))
                break
            dirty_tries += 1
            print(f"    contaminated ({r.foreign}); re-measuring "
                  f"({dirty_tries} of {CONTAMINATED_RETRIES})")
            settle_for_retry()
            r = offered(run_one(w, uri, results, common, storage, final_factor,
                                stamp, build, warmup, perf_set, sched_sampler))
        out.append(r)
        if (w.upload_only and r.status == Status.not_applicable
                and (made := created_collection_of(w)) is not None):
            declined[made] = (w.id, r.detail)
        if r.status == Status.ok:
            unit = ""
            if r.qps is not None:
                unit = f"  {r.qps:.0f} qps"
                # Only worth showing both where batching makes them differ.
                # A mixed row's qps is its write window and its rps bfb's whole
                # search: two spans, not a batch (8,033 qps "3,805 req/s").
                if r.rps is not None and abs(r.rps - r.qps) > 0.5 and batch_size_of(w) > 1:
                    unit += f" ({r.rps:.0f} req/s)"
            wall = f"{r.wall_s:.1f}" if r.wall_s is not None else str(r.seconds)
            print(f"    ok in {wall}s  load {r.load_start}%->{r.load_end}%{unit}")
            if r.upload_s is not None or r.delete_s is not None or r.index_wait_s is not None:
                parts = []
                if r.upload_s is not None:
                    parts.append(f"upload {r.upload_s:.3f}s")
                if r.delete_s is not None:
                    parts.append(f"delete {r.delete_s:.3f}s")
                if r.index_wait_s is not None:
                    parts.append(f"time-to-green {r.index_wait_s:.3f}s")
                print(f"    phase {', '.join(parts)}  [bfb's own timings]")
            if r.time_to_green_floored:
                print(f"    !! at bfb's {WAIT_INDEX_FLOOR_S:.0f}s polling floor: "
                      f"wait_index sleeps 1s before its first poll and wants three")
                print("       consecutive Greens, so this is an upper bound on the "
                      "build, not a measurement of it")
            if r.io_source:
                print(f"    disk  {procstat.human_count(r.disk_read_ops)} reads / "
                      f"{procstat.human_count(r.disk_write_ops)} writes, "
                      f"{procstat.human_bytes(r.disk_read_bytes)} in / "
                      f"{procstat.human_bytes(r.disk_write_bytes)} out"
                      f"  (syscalls {procstat.human_count(r.syscall_reads)}/"
                      f"{procstat.human_count(r.syscall_writes)}, all fds)")
                print(f"    store {procstat.human_bytes(r.storage_bytes)} on disk, "
                      f"peak rss {procstat.human_bytes(r.rss_peak_bytes)}"
                      f"  [via {r.io_source}]")
        elif r.status == Status.no_output:
            print(f"    NO OUTPUT after {r.seconds}s: {r.detail}")
        elif r.status == Status.not_applicable:
            print("    n/a, engine declines this workload, as documented:")
            print(f"      {r.detail}")
            print("      (§12 requires UNIMPLEMENTED naming the construct; see §1 for a "
                  "permanent non-goal, §2/§10 M7 for an unbuilt phase)")
        else:
            print(f"    FAILED after {r.seconds}s:")
            for line in r.detail.splitlines():
                print(f"      {line}")
        if r.notes:
            print(f"    note  {r.notes}")
        if r.foreign:
            print(f"    !! FOREIGN LOAD during this row: {r.foreign}")
            print("       this row is not comparable to one taken on an idle host")

    # One machine-readable record per run, merged with anything already there so
    # a re-measured row updates in place rather than truncating the history.
    path = results / "rows.json"
    prev = {}
    if path.exists():
        try:
            prev = {r["id"]: r for r in json.loads(path.read_text())}
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            # The merge exists so a re-measured row updates in place instead of
            # truncating the history. Silently starting from {} on a parse error
            # truncates exactly that history, which is the thing this code is
            # for. Keep the damaged file and say so.
            broken = path.with_suffix(".json.broken")
            path.rename(broken)
            print(f"  !! {path.name} is unreadable ({exc.__class__.__name__}); "
                  f"moved to {broken.name}. Rows already measured in earlier runs "
                  f"are NOT in this file.", file=sys.stderr)
            prev = {}
    for r in out:
        prev[r.id] = r.__dict__
    order = [w.id for w in table() if w.id in prev]
    path.write_text(json.dumps([prev[i] for i in order], indent=1) + "\n")

    # §8's gate, run rather than described. `results.py` refuses a perf row
    # without a green conformance row, and until this call existed nothing ever
    # asked it to, so the rule held only in the documentation.
    if "--sink" in flags:
        print("\n=== results sink (§8) ===")
        subprocess.run([sys.executable, str(ROOT / "bench/harness/results.py"),
                        "ingest", label])

    if "--report" in flags:
        write_report(label)

    print(f"\nresults in {results}  (gate: {Gate.passed if gate_ok else Gate.failed})")

    # Non-zero when a row did not measure. This returned 0 unconditionally
    # while three callers tested it, so a run against an engine that was never
    # up produced 26 FAILED rows and exited 0 — the sift1m run
    # recorded `qdrant 0/26 ok` for a whole arm. `n/a` is not a failure: it is
    # the engine declining a construct §2 has not built.
    unmeasured = [r.id for r in out if r.status in (Status.failed, Status.no_output)]
    if unmeasured:
        print(f"  {len(unmeasured)} row(s) did not measure: "
              f"{', '.join(unmeasured[:8])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
