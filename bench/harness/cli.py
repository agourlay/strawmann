"""`workloads.py`'s command line (`list`, `run`, `backfill`), the harness
stamp a run records, and the preflight checks `run` makes.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import perfstat
import results_io
from bfb_pin import BFB_CLIENT, BFB_COMMIT, BFB_PIN, BFB_REF, HARNESS_CLIENT, check_bfb_pin
from commands import GENERATOR_CEILING_QPS, SATURATION_ROW, resolve_rps, saturation_qps, with_placement
from context import CTX, corpus_rows, upload_n, w12_n
from qdrant_config import (
    collection_settings,
    policy_means,
    segments,
    strawmann_start_requirements,
    use_segment_policy,
)
from row_args import (
    batch_size_of,
    client_concurrency,
    created_collection_of,
    declined_upstream,
    ef_of,
    load_mode_of,
)
from runner import (
    ENGINE_IDLE_CORES,
    ENGINE_IDLE_STABLE,
    ENGINE_IDLE_TIMEOUT_S,
    ENGINE_IDLE_WINDOW_S,
    MIN_ROW_S,
    RowRequest,
    contaminated_action,
    env_hash_of_gate,
    min_duration_action,
    remeasure,
    run_gate_with_retry,
    run_one,
    settle_for_retry,
)
from tables import bfb_common, by_id, rows_writing_dead_collections, table
from tables_features import feature_identity
from w11 import w11_append_rate, w11_n, w11_steady_n

import paths
import procstat
import provenance
from bfb_output import WAIT_INDEX_FLOOR_S, latency_of, wall_qps_of
from identity import stamp_hash
from row_schema import Gate, Result, Status
from workload_types import Placement, RpsSource, SegmentPolicy, Workload


def arm_started(results: Path, now: str | None, session: str | None) -> str | None:
    """When this arm started, not when its last phase did.

    `provenance.collect` stamps `started` with the time it runs, and `run.json`
    is rewritten wholesale by every `workloads.py` invocation. `fullrun` calls
    it more than once per arm (the mutating rows are deferred past the recall
    sweeps and run as a second invocation), so `started` recorded the *last*
    call. That made a sift1m Qdrant arm look like it ran in seven
    minutes: the field said 21:29:30Z and the arm's first row was measured at
    21:11:46Z.

    So the earliest stamp within one `--session` wins, and a new session starts
    over. Keying on the session rather than on the file's existence is what
    stops a re-run of the same label inheriting the previous run's start:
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
    not both measure, stamped with the newer dataset, and nothing downstream can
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


def unmeasured_row(row_id: str, status: Status, stamp: dict, build: dict, *,
                   detail: str = "", notes: str = "") -> Result:
    """The row left where this run decided not to measure one: its collection's
    upload was declined, or no saturation was there to take a rate from.

    Stamped like a measured row. Without the session and harness hash `compare`
    reads it as left over from an earlier run and refuses the whole label as
    STALE (W20 and W20-sat on 1214, after strawmANN declined the multivector
    upload). Without the gate the fold and `publish_refusals` read it as
    measured under a failed §7.1 gate.
    """
    return Result(id=row_id, status=status, seconds=0,
                  load_start=0, load_end=0, foreign="", detail=detail, notes=notes,
                  when=provenance.now_iso(), session=CTX.SESSION,
                  harness_hash=stamp_hash(stamp), **build)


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
        return provenance.run_out(["git", *args], cwd=CTX.ROOT) or None

    rows = table()
    return {
        "commit": git("log", "-1", "--format=%H", "--", "bench/harness"),
        "head": provenance.git_head(CTX.ROOT) or None,
        "dirty": provenance.repo_dirty(CTX.ROOT, "bench/harness"),
        "dataset": CTX.DATASET,
        "metric": CTX.METRIC,
        "query_source": {w.id: w.query_source for w in rows if not w.upload_only},
        **feature_identity(rows),
        "upload_n": upload_n(), "w11_n": w11_n(), "w12_n": w12_n(),
        "queries": CTX.QUERIES, "exact_queries": CTX.EXACT_QUERIES,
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
        "filtered_queries": CTX.FILTERED_QUERIES,
        # Hashed: the grades are what a W12 row *is*. `w12_n` alone was
        # recorded and not hashed, and the keyword count and match-any width
        # were not recorded at all, so W12-sel1 at 1% (`W12_KEYWORDS=100`) and
        # at 0.1% (`1000`, its value before) hashed alike and ratioed against
        # each other. Only where W12 runs, so no text corpus's stamp moves.
        **({"w12": {"n": w12_n(), "keywords": CTX.W12_KEYWORDS, "match_any": CTX.W12_MATCH_ANY}}
           if not paths.is_text(CTX.DATASET) else {}),
        # Hashed: the write rate is what the mixed rows measure, and 0925's
        # moved 10x on a harness change with nothing in the stamp to say so.
        "w11_append_rate": {"W11-steady": w11_append_rate(w11_steady_n(), CTX.W11_STEADY_SPAN_S),
                            "W11": w11_append_rate(w11_n(), CTX.W11_SPAN_S)},
        # Provenance, not hashed: the spans make the rate above, and the
        # search length is a rate's denominator, as `-n` is on every row. Not
        # hashed either for the search's bound: the row is the append's
        # window whatever outlives it, and each row records its coverage.
        "w11_spans_s": {"W11-steady": CTX.W11_STEADY_SPAN_S, "W11": CTX.W11_SPAN_S},
        "w11_search": {"until": "append end", "margin": CTX.W11_SEARCH_MARGIN,
                       "max_s": CTX.W11_MAX_SEARCH_S},
        "bfb_pin": BFB_PIN, "bfb_timeout_s": CTX.BFB_TIMEOUT_S,
        "collection": collection_settings(),
        # Hashed, so the two quantized experiments can never share a table.
        "oversampling_policy": str(CTX.OVERSAMPLING_POLICY),
        "ef": {w.id: ef_of(w) for w in rows if not w.upload_only},
        # Hashed: requests in flight decide how many cores a row can use, and
        # W5 moved 3.6x on them with nothing in the stamp to say so.
        "client": {w.id: [client_concurrency(w)[k] for k in
                          ("client_parallel", "client_threads", "client_connections")]
                   for w in rows if not w.upload_only},
        "qps_definition": ("n_queries / duration_secs from bfb's JSON (qps_bfb_median kept beside it); "
                           "a mixed row's is the searches completed while its writer ran over the "
                           "writer's span (qps_basis write-window, qps_search the whole search)"),
    }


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
        # run used `--qdrant-binary`. Same role (which image actually ran),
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


def write_report(label: str) -> None:
    """Render the HTML report for this run, if the uv environment exists.

    Invoked through `uv run` rather than imported: this module is stdlib-only
    by design so a run works on a fresh clone, and importing pandas at the top
    would make an unrelated `workloads.py list` fail on a machine that has not
    synced. A missing environment is reported, not fatal, since the numbers are
    already written by the time this runs and losing them to a reporting
    failure would be the wrong order of priorities.
    """
    report = CTX.ROOT / "bench/harness/report.py"
    if not report.exists():
        return
    cmd = ["uv", "run", "--project", str(CTX.ROOT / "bench"), str(report), label]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        print("report generation skipped: uv is unavailable, results saved", file=sys.stderr)
        return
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
    results = Path(os.environ.get("RESULTS_DIR", CTX.ROOT / "bench/results" / label))
    path = results / "rows.json"
    if not path.exists():
        print(f"no rows.json in {results}", file=sys.stderr)
        return 1
    rows = results_io.rows_of(path) or []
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


def merge_rows(results: Path, out: list[Result]) -> None:
    # One machine-readable record per run, merged with anything already there so
    # a re-measured row updates in place rather than truncating the history.
    path = results / "rows.json"
    prev = {}
    if path.exists():
        try:
            prev = {r["id"]: r for r in results_io.rows_of(path) or []}
        except ValueError as exc:
            # The merge exists so a re-measured row updates in place instead of
            # truncating the history. Silently starting from {} on a parse error
            # truncates exactly that history, which is the thing this code is
            # for. Keep the damaged file and say so.
            broken = path.with_suffix(".json.broken")
            suffix = 1
            while broken.exists():
                broken = path.with_suffix(f".json.broken.{suffix}")
                suffix += 1
            path.rename(broken)
            print(f"  !! {path.name} is unreadable ({exc.__class__.__name__}); "
                  f"moved to {broken.name}. Rows already measured in earlier runs "
                  f"are NOT in this file.", file=sys.stderr)
            prev = {}
    for r in out:
        prev[r.id] = r.__dict__
    # A later invocation can enable a different feature table.
    order = dict.fromkeys([*(w.id for w in table() if w.id in prev), *prev])
    with tempfile.TemporaryDirectory(dir=results) as staging:
        pending = Path(staging) / path.name
        with pending.open("w") as tmp:
            json.dump([prev[i] for i in order], tmp, indent=1)
            tmp.write("\n")
        if path.exists():
            pending.chmod(path.stat().st_mode & 0o777)
        pending.replace(path)


def argument_parser() -> argparse.ArgumentParser:
    # argparse, like every other driver here. Was ~95 lines of hand-rolled argv
    # scanning plus a separate flag set and usage string: three copies of one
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
    root.add_argument("--data-dir", metavar="PATH", default=argparse.SUPPRESS,
                      help="the dataset root for this run (exported as $STRAWMANN_DATA)")

    ap = argparse.ArgumentParser(
        prog="workloads.py", description=__doc__, parents=[root],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", parents=[root], help="print §4's table")
    bf = sub.add_parser("backfill", parents=[root], help="recompute derived fields on an existing label")
    bf.add_argument("label")

    run = sub.add_parser("run", parents=[root], help="measure §4's rows against a running engine")
    run.add_argument("uri", help="the engine's gRPC address, e.g. http://localhost:6334")
    run.add_argument("label", help="the result set: bench/results/LABEL, or $RESULTS_DIR")
    run.add_argument("rows", nargs="*", help="row ids; default is every row")
    #: The dataset root, for a direct invocation. Under `fullrun.py` it arrives
    #: as $STRAWMANN_DATA instead, which is why this sets the root rather than
    #: threading a value through `table()`.
    run.add_argument("--storage", metavar="PATH", default=os.environ.get("STORAGE_DIR"),
                     help="the engine's storage directory, for the on-disk size "
                          "column (default: $STORAGE_DIR, else read off the engine)")
    #: Pins the saturation the open-loop arms are a fraction of, instead of each
    #: engine using its own measured W4. Taken per engine, §4's fractions put the
    #: two arms at two different offered loads, which is the comparison
    #: `docs/workloads.md` warns against. One reference (the *slower* engine's
    #: saturation) gives both properties: a fraction of a measured rate, and the
    #: same offered load on both sides.
    run.add_argument("--rps-reference", type=float, metavar="QPS",
                     help="the saturation the open-loop rows are a fraction of "
                          "(default: this engine's own W4)")
    #: Asked of the collection-creating rows. Provenance rather than
    #: configuration: see `with_placement`.
    run.add_argument("--memory-vectors", choices=tuple(Placement),
                     help="the residency the creating rows ask for")
    #: Which of the two Qdrant experiments this arm is. Both arms of a
    #: comparison must agree; `fullrun.py` passes it through `$SEGMENT_POLICY`
    #: so they cannot be given different ones by accident, and this flag is
    #: for driving `workloads.py` on its own.
    run.add_argument("--segment-policy", choices=tuple(SegmentPolicy),
                     default=None, help="how Qdrant's collections are segmented "
                     "(default: $SEGMENT_POLICY)")
    #: `fullrun.py`'s id for one invocation of it, stamped onto `run.json` and
    #: every row this call measures. See `run_config.RunConfig.session`.
    run.add_argument("--session", metavar="ID", default=None,
                     help="the driver's id for this invocation, stamped on every row")
    #: Multiplies every search row's `-n`; `--min-duration` re-runs a row that
    #: finished under MIN_ROW_S with a larger `-n`.
    run.add_argument("--n-factor", type=int, default=1, metavar="K",
                     help="multiply every search row's -n by K")
    #: Where `--min-duration`'s per-row verdict is remembered, so an arm's
    #: passes measure one configuration. The threshold can be straddled: on
    #: W12 settled at 2x in one pass and 4x in another, and the fold
    #: published a median of two configurations. The first pass decides and
    #: writes the factor; later passes read it. Per arm, not per run: the slower
    #: engine's rows are already long enough.
    run.add_argument("--n-pin", metavar="PATH", default=None,
                     help="where --min-duration's per-row factors are kept across passes")
    run.add_argument("--min-duration", action="store_true",
                     help=f"re-run a row that finished under {MIN_ROW_S:g} s with a larger -n")
    run.add_argument("--sink", action="store_true",
                     help="ingest the rows into the results sink (results.py, §8) after")
    run.add_argument("--report", action="store_true",
                     help="write the label's report after the rows")
    run.add_argument("--no-warmup", dest="warmup", action="store_false",
                     help="skip each search row's warm-up pass")
    #: Attach `perf stat` to the engine for each row. Opt-in, because it is an
    #: instrument that touches its subject: `perfstat.py --overhead` measures
    #: what it costs, and §7.1's discipline applies to the instrument as much
    #: as to the host. The set name is recorded on every row it measures.
    run.add_argument("--perf", nargs="?", const="default", default=None,
                     choices=tuple(perfstat.EVENT_SETS), metavar="SET",
                     help="hardware counters per row (default set: %(const)s)")
    #: On by default since 2026-08-28. Measured at roughly `threads x 45 us`
    #: per poll, which at the 250 ms interval is 0.2% of one core for
    #: strawmANN's nine threads and 1.4% for Qdrant's seventy, and charged to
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

    return ap


def main(argv: list[str]) -> int:
    # Python block-buffers stdout when it is not a tty, so a run redirected to a
    # file shows nothing until it exits. A sweep is 50 minutes; watching it is
    # how a stall gets noticed before it wastes the whole run.
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argument_parser()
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

    if args.cmd == "backfill":
        return backfill(args.label)
    if args.cmd == "run" and args.segment_policy:
        use_segment_policy(args.segment_policy)
    try:
        workloads = table()
    except ValueError as exc:
        print(f"invalid workload configuration: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "list":
        for w in workloads:
            kind = "load" if w.upload_only else "search"
            print(f"  {w.id:<12} {kind:<7} {w.purpose}")
        return 0

    return run_rows(args, workloads)


def record_environment(args: argparse.Namespace, results: Path, wanted: set[str]) -> tuple[bool, dict, dict]:
    storage, memory_vectors, perf_set = args.storage, args.memory_vectors, args.perf
    uri, label, session = args.uri, args.label, args.session
    # §7.1's gate. A failing host does not stop the run, it stamps the result
    # directory so no number from it can be quoted by accident.
    env_txt = results / "env.txt"
    gate = run_gate_with_retry()
    # Appended, not overwritten. `fullrun` runs this twice per arm, and the
    # second invocation used to erase the first's verdict, which is how a run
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
                                  dataset=CTX.DATASET, results=results)
    run_meta.update(
        gate=Gate.passed if gate_ok else Gate.failed,
        profile=profile,
        env_hash=env_hash,
        bfb_pin=BFB_PIN, bfb_client=BFB_CLIENT, harness_client=HARNESS_CLIENT,
        queries=CTX.QUERIES, exact_queries=CTX.EXACT_QUERIES, upload_n=upload_n(),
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
    (results / "pin.txt").write_text(
        f"harness        {stamp.get('commit') or 'unknown'}"
        f"{' (dirty)' if stamp.get('dirty') else ''}\n"
        f"dataset        {CTX.DATASET} (d={CTX.DIM})\n"
        f"metric         {CTX.METRIC}\n"
        f"segments       {CTX.SEGMENT_POLICY} ({policy_means()})\n"
        f"collection     segments={segments() or 'engine default'} "
        f"indexing_threshold_kb={CTX.INDEXING_THRESHOLD_KB} "
        f"full_scan_threshold_kb={CTX.FULL_SCAN_THRESHOLD_KB} on_disk_payload={CTX.ON_DISK_PAYLOAD}\n"
        f"bfb            {BFB_PIN}\n"
        f"bfb client     {BFB_CLIENT}\n"
        f"harness client {HARNESS_CLIENT}\n"
        f"engine         {label} @ {uri}\n"
        f"gate           {'pass' if gate_ok else 'FAIL'}\n"
        f"profile        {profile}\n"
        f"env_hash       {env_hash or 'unknown'}\n"
        f"queries        {CTX.QUERIES} ({CTX.EXACT_QUERIES} for exact)\n"
        f"upload         {upload_n()} of {CTX.UPLOAD_N} requested "
        f"({corpus_rows() or 'corpus not read'} in the corpus)\n"
        f"io source      {(probe.io_source if probe else '') or 'unavailable'}"
        f" (proc = syscalls + block bytes, cgroup = block ops + bytes)\n"
        f"storage path   {(probe.storage_path if probe else None) or 'unknown'}\n")

    return gate_ok, stamp, build


def report_row(w: Workload, r: Result) -> None:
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
        print(f"    declined by engine: {r.detail}")
    else:
        print(f"    FAILED after {r.seconds}s:")
        for line in r.detail.splitlines():
            print(f"      {line}")
    if r.notes:
        print(f"    note  {r.notes}")
    if r.foreign:
        print(f"    !! FOREIGN LOAD during this row: {r.foreign}")
        print("       this row is not comparable to one taken on an idle host")


class NPins:
    """`--n-pin`: the `-n` factor each row of an arm settled on, written by its
    first pass and read by the later ones, so the passes fold one configuration.

    Only `--min-duration` produces the verdict the file records, and only the
    default `--n-factor` may be overridden by it. Without the first guard a hand
    run that omitted `--min-duration` would write 1 for every row, and the pass
    that read it would skip the escalation entirely and publish short rows as
    the ramp measurements the flag exists to prevent. Without the second an
    explicit `--n-factor 4` would be silently discarded by a stale pin, and a
    flag quietly ignored is worse than one refused.
    """

    def __init__(self, path: str | None, min_duration: bool, n_factor: int):
        self.path = Path(path) if path else None
        self.active = min_duration and n_factor == 1
        self.factors: dict[str, int] = {}
        if self.path is not None and self.path.exists():
            try:
                self.factors = {k: int(v) for k, v in json.loads(self.path.read_text()).items()}
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                self.factors = {}
        if self.factors and not self.active:
            why = ("--n-factor was given explicitly" if n_factor != 1
                   else "this run has no --min-duration verdict to pin")
            print(f"  ignoring the -n pin in {self.path}: {why}")
        elif self.factors:
            print(f"  -n factors pinned from this arm's first pass: "
                  f"{', '.join(f'{k} x{v}' for k, v in sorted(self.factors.items()) if v > 1) or 'all 1x'}")

    def of(self, wid: str) -> int | None:
        return self.factors.get(wid) if self.active else None

    def settle(self, wid: str, factor: int) -> None:
        """Record what a row ended up measuring. Written per row rather than at
        the end, so a run that dies mid-table still pins what it finished."""
        if self.path is None or not self.active:
            return
        self.factors[wid] = factor
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.factors, indent=1, sort_keys=True))
        except OSError as exc:
            print(f"    !! could not write -n pin to {self.path}: {exc}")


@dataclasses.dataclass(frozen=True)
class OfferedLoad:
    """An open-loop row's load: what was offered, what it was a fraction of,
    and whether that was pinned or this engine's own. The report can only
    refuse a cross-arm latency read if the row says which it used."""

    rate: int
    saturation: float
    source: RpsSource

    def stamp(self, row: Result, w: Workload) -> Result:
        return dataclasses.replace(row, rps_target=self.rate, rps_fraction=w.rps_fraction,
                                   saturation_qps=self.saturation,
                                   rps_reference_source=self.source)


def offered_load(w: Workload, own: float | None,
                 reference: float | None) -> tuple[Workload, OfferedLoad | None]:
    """`w` at its fraction of saturation, or no load when nothing measured one.

    The pinned `reference` wins over `own`, this engine's measured saturation:
    it is what makes the two engines' arms the *same* offered load, which is the
    property the constants had and the per-engine reading loses.
    """
    # A pinned reference above what this engine just measured turns the
    # high arms into queues: the p50 that comes back is the queue's. On
    # W4-sat90 offered 3,136/s against a 2,564/s saturation
    # and returned 7.5 s. Said when the arm resolves and the run could
    # still be stopped, not only in the row's note afterwards.
    # Capped here as `resolve_rps` caps it, so that what is said and recorded
    # is what the rate is a fraction of.
    if reference is not None:
        reference = min(reference, GENERATOR_CEILING_QPS)
        rate = w.rps_fraction * reference
        if own and reference > own and rate > own:
            print(f"    !! offering {rate:,.0f}/s ({w.rps_fraction:.0%} of the "
                  f"pinned {reference:,.0f}) to an engine that measured "
                  f"{own:,.0f}/s at {SATURATION_ROW}: this arm will queue, and "
                  f"its percentiles will be the queue's rather than the "
                  f"engine's", flush=True)
    saturation = reference or (own and min(own, GENERATOR_CEILING_QPS))
    w, rate = resolve_rps(w, saturation)
    if rate is None:
        return w, None
    return w, OfferedLoad(rate, saturation, RpsSource.pinned if reference else RpsSource.own)


def run_rows(args: argparse.Namespace, workloads: list[Workload]) -> int:
    session = args.session
    if session:
        CTX.SESSION = session
    storage = args.storage
    rps_reference = args.rps_reference
    memory_vectors = args.memory_vectors
    n_factor = max(1, args.n_factor)
    perf_set = args.perf
    sched_sampler = args.sched_sampler

    uri, label = args.uri, args.label
    wanted = set(args.rows)
    unknown_ids = sorted(wanted - {w.id for w in workloads})
    if unknown_ids:
        # `W3x` used to select nothing, run nothing and exit 0.
        print(f"unknown workload id(s): {' '.join(unknown_ids)}; "
              f"`workloads.py list` prints the table", file=sys.stderr)
        return 2
    results = Path(os.environ.get("RESULTS_DIR", CTX.ROOT / "bench/results" / label))
    if why := foreign_dataset(results, CTX.DATASET):
        print(f"refusing to write into {results}\n  {why}", file=sys.stderr)
        return 2
    results.mkdir(parents=True, exist_ok=True)

    if not CTX.BFB.exists():
        print(f"bfb not built at {CTX.BFB}", file=sys.stderr)
        print("  git clone -b dev https://github.com/qdrant/bfb && cd bfb", file=sys.stderr)
        print(f"  git fetch origin {BFB_REF} && git checkout {BFB_COMMIT}", file=sys.stderr)
        print("  cargo build --release", file=sys.stderr)
        return 1
    if why := check_bfb_pin():
        print(why, file=sys.stderr)
        return 1

    gate_ok, stamp, build = record_environment(args, results, wanted)
    warmup = args.warmup
    common = bfb_common()

    rows = [w for w in workloads if not wanted or w.id in wanted]
    pins = NPins(getattr(args, "n_pin", None), args.min_duration, n_factor)
    out: list[Result] = []
    declined: dict[str, tuple[str, str]] = {}

    def record(row: Result) -> None:
        # Written per row, not at the end: a run that dies mid-table keeps the
        # hours it measured, as it already kept its `-n` pins.
        out.append(row)
        merge_rows(results, [row])

    for table_row in rows:
        # §4's open-loop arms are a fraction of *measured* saturation, so the
        # rate is only known once W4 has run. Resolved here rather than in
        # `table()`, which cannot see a measurement.
        w = with_placement(table_row, memory_vectors)
        if (why := declined_upstream(w, declined)) is not None:
            print(f"\n=== {w.id} ===\n    n/a, not run: {why}")
            record(unmeasured_row(w.id, Status.not_applicable, stamp, build, detail=why))
            continue
        load = None
        if w.rps_fraction is not None:
            w, load = offered_load(w, saturation_qps(out, results), rps_reference)
            if load is None:
                print(f"\n=== {w.id} ===\n    skipped: no measured "
                      f"{SATURATION_ROW} to take {w.rps_fraction:.0%} of")
                record(unmeasured_row(
                    w.id, Status.failed, stamp, build,
                    notes=(f"no measured {SATURATION_ROW} in this run or in "
                           f"rows.json and no --rps-reference, so the offered rate "
                           f"is unknown; §4 sets it at {w.rps_fraction:.0%} of "
                           f"saturation and this harness will not substitute a "
                           f"constant")))
                continue
        print(f"\n=== {w.id} ===\n    {' '.join(w.args)}")
        if load is not None:
            src = ("--rps-reference" if load.source == RpsSource.pinned
                   else f"this label's measured {SATURATION_ROW}")
            print(f"    offering {load.rate:,}/s = {w.rps_fraction:.0%} of "
                  f"{load.saturation:,.0f} qps ({src})")
        if w.background:
            print(f"    concurrently: {' '.join(w.background)}")
        pinned = pins.of(w.id)
        base_factor = pinned if pinned is not None else n_factor
        req = RowRequest(w, uri, results, common, storage, base_factor, stamp, build,
                         warmup, perf_set, sched_sampler)

        def measure(factor: int, req=req, w=w, load=load) -> Result:
            # Every measurement says what it was offered, not the first alone: a
            # re-measured open-loop row used to publish with no target at all.
            row = run_one(dataclasses.replace(req, n_factor=factor))
            return row if load is None else load.stamp(row, w)

        def with_more_queries(r: Result, tries: int, base=base_factor, measure=measure) -> Result:
            factor = base * (2 ** tries)
            print(f"    short row ({r.duration_s:.2f} s < {MIN_ROW_S:.0f} s); "
                  f"re-running with -n x{factor}")
            return measure(factor)

        r, tries = measure(base_factor), 0
        # `--min-duration`: a search row that came in under MIN_ROW_S is run
        # again with more queries rather than published as a ramp measurement.
        # Twice at most; a row that is still short at 4x is reported short.
        # Never a row with a concurrent writer: re-running W11 appends the
        # same id range again, which overwrites, and the second search is
        # against a collection the first one already changed.
        if pinned is None and args.min_duration:
            r, tries = remeasure(w, r, min_duration_action, with_more_queries)
        final_factor = base_factor * (2 ** tries)
        # Only a row that measured: a failed one has no verdict, and pinning its
        # 1x stopped the next pass into the label from ever escalating it (the
        # scifact smoke run, rerun after every W15 row failed on usage).
        if not w.upload_only and r.status == Status.ok:
            pins.settle(w.id, final_factor)

        def once_quiet(r: Result, tries: int, factor=final_factor, measure=measure) -> Result:
            print(f"    contaminated ({r.foreign}); re-measuring "
                  f"({tries} of {CTX.CONTAMINATED_RETRIES})")
            settle_for_retry()
            return measure(factor)

        # A row measured under foreign load is refused a ratio, and one of them
        # refuses the whole document. Measuring it again is cheap next to
        # losing the run; `contaminated_action` carries the guards.
        r, _ = remeasure(w, r, contaminated_action, once_quiet)
        record(r)
        if (w.upload_only and r.status == Status.not_applicable
                and (made := created_collection_of(w)) is not None):
            declined[made] = (w.id, r.detail)
        report_row(w, r)

    return finish_run(results, out, label, gate_ok, sink=args.sink, report=args.report)


def finish_run(results: Path, out: list[Result], label: str, gate_ok: bool, *,
               sink: bool, report: bool) -> int:
    sink_rc = 0

    # §8's gate, run rather than described. `results.py` refuses a perf row
    # without a green conformance row, and until this call existed nothing ever
    # asked it to, so the rule held only in the documentation.
    if sink:
        print("\n=== results sink (§8) ===")
        sink_rc = subprocess.run([sys.executable, str(CTX.ROOT / "bench/harness/results.py"),
                                  "ingest", label]).returncode

    if report:
        write_report(label)

    print(f"\nresults in {results}  (gate: {Gate.passed if gate_ok else Gate.failed})")

    # Non-zero when a row did not measure. This returned 0 unconditionally
    # while three callers tested it, so a run against an engine that was never
    # up produced 26 FAILED rows and exited 0: the sift1m run
    # recorded `qdrant 0/26 ok` for a whole arm. `n/a` is not a failure: it is
    # the engine declining a construct §2 has not built.
    unmeasured = [r.id for r in out if r.status in (Status.failed, Status.no_output)]
    if unmeasured:
        print(f"  {len(unmeasured)} row(s) did not measure: "
              f"{', '.join(unmeasured[:8])}", file=sys.stderr)
        return 1
    return int(sink_rc != 0)
