#!/usr/bin/env python3
"""The gated run, end to end: both engines, both recall sweeps, one report.

Every piece of this existed and nothing ran them in order, so a "full run" was
a sequence of commands held in someone's head — which is exactly how the two
arms of the published comparison ended up carrying different environment
hashes (§7.1: "results from different environments never share a chart"). This
script is that sequence, written down.

    §7.1 gate            refuse to start unless the host is disciplined
    strawmann perf       all of §4's rows, then the recall sweeps
    qdrant perf          the same rows, on the same cores, same sweeps
    conformance          both engines up, the differ writes the §8 row
    sink + report        results.py records, compare.py and report.py render

## The two things this gets right that a hand-run sequence did not

**Both engines get the same cores.** `--cpuset-cpus` for the container and
`--pin --cpus` for strawmANN, from one `--server-cpus` argument, and the load
generator is pinned to the complement with `taskset`. Without this the
comparison silently includes whatever the scheduler decided, and on a
heterogeneous part (findings 20: 5.16 GHz cores with 16 MiB of L3 beside
3.29 GHz cores with 8 MiB) that decision is worth more than most of what is
being measured.

**One environment for both arms.** The gate runs at the start of the sequence
and again inside each arm, via `workloads.py`, which is what stamps the arm's
own `run.json`. Two arms measured hours apart on a machine whose governor moved
are not a comparison, and §7.1's hash is what catches it — after the fact, when
the numbers are already published.

The per-arm gate has to be *given* a quiet machine rather than assumed one:
running the arms back to back means the second inherits the first's decaying
one-minute load average, which failed Qdrant's gate at load 1.79 against
strawmANN's 1.24 and cost the whole run its comparison. `settle`
waits for the load to fall back under the gate's own threshold before each arm.

Usage:
    fullrun.py --server-cpus 4-11 --client-cpus 0-3
    fullrun.py --server-cpus 4-11 --client-cpus 0-3 --skip qdrant
    fullrun.py --lax ...        # development only; stamps every row unpublishable
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# `bench/`, for `setup.py`: `settle` uses the gate's own quiescence sampler
# rather than a second opinion about the same machine.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from estimate import (  # noqa: F401  (re-exported for the drivers and tests)
    estimated_minutes,
    iso,
    planned_rows,
    settle_clause,
)
from gate import (  # noqa: F401  (re-exported for the drivers and tests)
    GATE_RETRY_S,
    SETTLE_PLATEAU_POLLS,
    SETTLE_PLATEAU_REL,
    SETTLE_POLL_S,
    SETTLE_TARGET_PCT,
    Gate,
    foreign_load,
    gate,
    ports_in_use,
    settle,
    wait_until_admitted,
)
from phases import (  # noqa: F401  (re-exported for the drivers and tests)
    _GRAPH_LINE,
    _SERVES,
    NESTED_CAPTURES,
    PAGING_WARN_FAULTS,
    RECALL_100_COLLECTION,
    _graph_field,
    capture_collections,
    clear_n_pins,
    drop_collections,
    engine_major_faults,
    features_only_refusal,
    finish_conformance,
    finish_qdrant_arm,
    finish_strawmann_arm,
    follow_paging,
    invocations_per_arm,
    keep_qdrant_log,
    measure,
    measure_features,
    measure_text,
    mem_available_gib,
    mutating_rows,
    n_pin_path,
    paging_followup,
    paging_warning,
    parse_segment_telemetry,
    placement_mismatch,
    preflight_placement,
    qdrant_engine,
    qdrant_segments,
    record_graph_quality,
    run_recall,
    run_text_recall,
    run_workloads,
    split_after_dead_writers,
    strawmann_engine,
    text_files,
    text_relevance_argv,
)
from publish import (  # noqa: F401  (re-exported for the drivers and tests)
    Refusal,
    is_defect,
    publish_refusals,
    render,
    session_refusals,
    unindexed_remainders,
)
from reference import (  # noqa: F401  (re-exported for the drivers and tests)
    RELAUNCH_WINDOW,
    label_started,
    label_time,
    previous_pair,
    resolve_rps_reference,
    reused_label,
    startup_rps_reference,
)
from retention import (  # noqa: F401  (re-exported for the drivers and tests)
    RETAIN_DAYS,
    cited_labels,
    label_stem,
    prunable,
    prune,
)

# `main` lives here. The phases it runs live in `gate`, `reference`, `estimate`,
# `phases`, `conformance`, `publish` and `retention`, which share `run_common`;
# they are re-exported for the drivers (`commit_ab`, `nightrun`, ...) that
# call them through `fullrun`. A test patches them with
# `harness_fixtures.fullrun_patch`, which reaches every module that binds one.
from run_common import (  # noqa: F401  (re-exported for the drivers and tests)
    CONF,
    PHASE_LIST_MIN_S,
    PHASES,
    QDRANT_CONTAINER,
    QDRANT_GRPC,
    QDRANT_IMAGE,
    QDRANT_REST,
    QDRANT_STORAGE,
    RESULTS,
    ROOT,
    STRAWMANN_CONF_PORT,
    STRAWMANN_PORT,
    cpu_count,
    phase_summary,
    qdrant_segment_env,
    say,
    sh,
)
from run_config import RunConfig, RunPlan

import engines
import paths
import provenance
import workloads
from conformance import (  # noqa: F401  (re-exported for the drivers and tests)
    build_identity,
    conformance_qdrant,
    qdrant_target,
    run_conformance,
    text_differ_argv,
    vector_differ_argv,
)


def build_strawmann() -> bool:
    say("building strawmann (ReleaseFast)")
    code, out = sh(["zig", "build", "-Doptimize=ReleaseFast"], 900, cwd=ROOT)
    if code != 0:
        print(out.rstrip(), file=sys.stderr)
        return False
    print("  ok", flush=True)
    # Built here, before any arm, because every reader of it is `cargo run`:
    # laion 1003 rebuilt it on first use, 1:52 of cargo inside strawmANN's
    # first pass with the engine up, charged to reading back a config.
    say("building the conformance tool (release)")
    code, out = sh(["cargo", "build", "--release", "--quiet"], 1800, cwd=CONF)
    if code != 0:
        print(out.rstrip(), file=sys.stderr)
        return False
    print("  ok", flush=True)
    return True


#: The engines' scope names, from `engines`, where the owner records live.
QDRANT_SCOPE = engines.QDRANT_SCOPE
STRAWMANN_SCOPE = engines.STRAWMANN_SCOPE


def on_sigterm(_signum, _frame) -> None:
    """SIGTERM as an exit, so the `finally` blocks that stop the engines run.

    Python's default for SIGTERM is to die where it stands, and `systemctl
    --user stop` of a night unit sends exactly that: both engines outlived
    the run. Further SIGTERMs are ignored so they cannot cut the cleanup
    short; systemd's SIGKILL after its stop timeout still ends it.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(143)


def install_sigterm_handler() -> None:
    signal.signal(signal.SIGTERM, on_sigterm)


def argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-cpus", required=True,
                    help="cpus the engine runs on, e.g. 4-11 (both engines get these)")
    ap.add_argument("--client-cpus", required=True,
                    help="cpus bfb and the harness run on, e.g. 0-3")
    #: Off by default, and the default is the measurement rather than caution:
    #: the sidecar costs W3 4.25% against a 2.00% noise band, so it is visible,
    #: and a nightly whose headline is a ratio should not pay it silently. Both
    #: arms carry it when on, so the ratio stays honest; what shifts is the
    #: absolute qps and its comparability with runs taken without it.
    #: Which Qdrant to measure. The image stays the default (§8.9 pins by
    #: digest, a path cannot); the binary is what `--perf` needs. Naming the
    #: image explicitly is allowed so a script can say which it meant.
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--qdrant-binary", metavar="PATH", default=None,
                     help="run this Qdrant binary natively instead of the "
                          "container, so `--perf` can attach to it. Provenance "
                          "becomes a sha256 rather than an image digest")
    src.add_argument("--qdrant-docker", action="store_true",
                     help=f"measure {QDRANT_IMAGE} in a container (the default). "
                          f"Pinned by digest, and cannot be counted by --perf")
    # Choices here, not first in the arm's `workloads.py run`: an unknown set
    # was refused only after the gate, the build and the engine start.
    ap.add_argument("--perf", nargs="?", const="default", default=None,
                    choices=tuple(workloads.perfstat.EVENT_SETS), metavar="SET",
                    help="attach perf stat to both engines for every row, adding "
                         "the Hardware counters section to the report (IPC, "
                         "effective frequency, branch MPKI, DRAM and TLB per "
                         "query). Costs ~4%% of throughput on this host, so the "
                         "absolute numbers are not comparable with runs taken "
                         "without it")
    ap.add_argument("--reps", type=int, default=1,
                    help="passes per engine, alternated A/B/A/B (§7.2(5)) and folded "
                         "by aggregate.py into the published label as the median with "
                         "its spread (§7.4). 1 is the historical single pass; 3 is what "
                         "§7.4 asks for, and roughly triples the wall clock")
    #: Defaults to `auto`, which is a change of policy and not just of value.
    #: Unset, every arm resolves §4's fractions against its *own* saturation, so
    #: "90% of saturation" is two different offered loads and the report refuses
    #: to read the percentiles across — which is what the dbpedia-openai-1m run
    #: did, because the default did it.
    #:
    #: `auto` needs a previous W4 for both labels; with none, a first run
    #: proceeds on per-engine references and says so at the top, since it has
    #: nothing else it could do. An explicit `--rps-reference auto` still fails
    #: loudly — asking by name and silently not getting it is the case.
    ap.add_argument("--rps-reference", default=None, metavar="QPS|auto|none",
                    help="saturation qps the open-loop arms are a fraction of, for "
                         "BOTH engines. Pass the slower engine's, so the arms are a "
                         "load both can serve and their latency percentiles are "
                         "comparable. Default `auto`: the slower of the two labels' "
                         "previous W4 on this machine. `none` gives each engine its "
                         "own measured W4, and the report then refuses the "
                         "cross-engine latency read")
    ap.add_argument("--placement", default=None, choices=tuple(workloads.Placement),
                    help="§5.5 residency, asked of BOTH engines: a ratio across two "
                         "residencies measures the residency. Default `cached`, the "
                         "only one both can serve — Qdrant refuses `pinned` for dense "
                         "vectors. `--placement pinned --skip qdrant` measures "
                         "strawmANN at its own default instead")
    ap.add_argument("--strawmann-label", default="strawmann")
    ap.add_argument("--qdrant-label", default="qdrant")
    ap.add_argument("--features-only", action="store_true",
                    help="each arm runs the tables $FEATURES names and nothing else: "
                         "no §4 rows, no recall sweeps")
    ap.add_argument("--skip", action="append", default=[],
                    choices=["build", "strawmann", "qdrant", "conformance", "render"],
                    help="phases to leave alone (repeatable)")
    ap.add_argument("--oversampling-policy", default="defaults",
                    choices=tuple(workloads.OversamplingPolicy),
                    help="which of the three quantized experiments this run is. "
                         "`defaults` (default) leaves each engine on its own "
                         "rescore pool, which is `limit`-sized for Qdrant and "
                         "`max(asked, ef)` for strawmANN, so §7.4 refuses the "
                         "quantized rows a ratio: the engines are not at equal "
                         "recall. `matched` sends "
                         "`--quantization-oversampling 2` to BOTH engines on the "
                         "quantized search rows that do not already name one, "
                         "which moves only Qdrant (strawmANN's pool is already "
                         "ef-sized) and takes its SQ8 recall@10 from 0.8929 to "
                         "0.9888 against strawmANN's 0.9891 (findings 42). "
                         "`pool` sends ef / limit on every quantized search row, "
                         "so Qdrant rescores ef candidates as strawmANN does, "
                         "binary and PQ included. They are different experiments "
                         "and never one table, so "
                         "the choice is hashed into every row and `compare.py` "
                         "refuses a ratio across them as STALE")
    ap.add_argument("--segment-policy", default="equal-work",
                    choices=tuple(workloads.SegmentPolicy),
                    help="which of the two Qdrant experiments this run is. "
                         "`equal-work` (default) holds Qdrant to one populated "
                         "graph, so `ef` means the same thing on both sides and "
                         "§8 can license a comparative claim. `as-deployed` "
                         "takes Qdrant's own default_segment_number, which it "
                         "resolves to the CPU count: what a user would see, and "
                         "legitimately not at strawmANN's recall for a given "
                         "`ef`, so the honest comparison there is throughput at "
                         "matched recall. Measured on dbpedia-openai-1m the two "
                         "differ by 109%% on the saturating row and -39%% on the "
                         "single-query one, in opposite directions, so they are "
                         "two experiments and never one table. The choice is "
                         "hashed into every row, so `compare.py` refuses a ratio "
                         "across them as STALE")
    ap.add_argument("--dataset", default="sift1m", choices=paths.runnable(),
                    help="the corpus every row, both recall sweeps and the "
                         "conformance differ read (default sift1m). Its metric "
                         "and vector width come from `datasets.json`, so the "
                         "collection a row creates and the ground truth it is "
                         "scored against cannot disagree. Entries fetched but "
                         "not converted to fbin are absent from this list")
    ap.add_argument("--wait-for-gate", type=float, default=0, metavar="MINUTES",
                    help="when the engine ports are held or the §7.1 gate refuses, ask "
                         "again every 5 min for up to this long instead of exiting; "
                         "for unattended runs (default 0: refuse at once)")
    ap.add_argument("--lax", action="store_true",
                    help="run on a host that failed §7.1; unpublishable")
    ap.add_argument("--storage", default=os.environ.get("STORAGE_DIR"),
                    help="strawmann's storage dir, for the on-disk size column")
    paths.add_data_argument(ap)
    return ap


def measure_passes(plan: RunPlan, cfg: RunConfig, workers: int, capacity: int) -> int | None:
    """None aborts the run on startup failure. Row failures still get a report."""
    count = len(plan.passes)
    # Alternating the arms (§7.2(5)) *and* makes `aggregate.py` fold each label its own
    # `noise.json`, which `regression.floor_for` prefers over the global file —
    # so a repeated run measures this corpus's spread on both engines instead of
    # borrowing sift1m's, which the report refuses.
    if count < 2:
        print("\n!! --reps 1: this run will not satisfy §7.2(5) or §7.4, and its "
              "report will say so twice.", flush=True)
        print("   - the arms are measured A-then-B, so anything that drifts on this "
              "machine between them is confounded with the engine, in the same "
              "direction for every row.", flush=True)
        print("   - no per-label noise floor is folded, so ratios fall back to the "
              "global floor and are refused when it names another corpus.", flush=True)
        print("   `--reps 3` is what §7.4 asks for; it removes both banners and "
              "roughly triples the wall clock.", flush=True)

    if "build" not in plan.skip and not build_strawmann():
        return None

    # A/B/A/B at the granularity this host allows. Interleaving *within* a row
    # would need both engines up at once, and they are pinned to the same cores
    # by design, so they would contend for exactly the resource the pinning
    # isolates. The finest available is therefore the table — which is also
    # §7.4's "three interleaved repetitions per cell", so one mechanism serves
    # both. Each pass writes its own label; `aggregate.py` folds them.
    rc = 0
    clear_n_pins(list(plan.labels))
    for rep, (sm_label, qd_label) in enumerate(plan.passes, 1):
        if count > 1:
            say(f"pass {rep} of {count}")

        if "strawmann" not in plan.skip:
            say(f"strawmann: §4's rows -> {sm_label}")
            log = RESULTS / sm_label / "server.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            sm = strawmann_engine(cfg, STRAWMANN_PORT, log, workers, capacity)
            if sm.start() is None:
                return None
            try:
                rc |= measure(cfg, f"http://localhost:{STRAWMANN_PORT}", sm_label,
                              plan.storage)
            finally:
                finish_strawmann_arm(sm, sm_label, cfg.dataset)

        # --- Qdrant, this pass ---
        if "qdrant" not in plan.skip:
            say(f"qdrant: §4's rows -> {qd_label}")
            qd = qdrant_engine(cfg.server_cpus, cfg.qdrant_binary, cfg.segment_policy)
            if qd.start() is None:
                return None
            try:
                rc |= measure(cfg, f"http://localhost:{QDRANT_GRPC}", qd_label,
                              str(qd.data_dir), qdrant=True)
            finally:
                finish_qdrant_arm(qd)
                keep_qdrant_log(qd_label, qd.log)

    if count > 1:
        say(f"folding {count} passes per engine (§7.4: median and spread)")
        for engine, label, reps in zip(("strawmann", "qdrant"), plan.labels,
                                        zip(*plan.passes, strict=True), strict=True):
            if engine in plan.skip:
                continue
            argv = [sys.executable, str(ROOT / "bench/harness/aggregate.py"), label, *reps]
            print(f"  {' '.join(argv)}", flush=True)
            rc |= subprocess.run(argv, cwd=ROOT).returncode

    return rc


def check_conformance(labels: list[str], cfg: RunConfig, workers: int, capacity: int) -> int:
    say("§8 conformance: the row that licenses every number above")
    log = RESULTS / labels[0] / "server-conformance.log"
    sm = strawmann_engine(cfg, STRAWMANN_CONF_PORT, log, workers, capacity)
    qd = qdrant_engine(cfg.server_cpus, cfg.qdrant_binary, cfg.segment_policy)
    if sm.start() is None:
        return 1
    version = None
    try:
        version = qd.start()
        if version is None:
            return 1
        # The differ speaks gRPC to both engines, so this is
        # QDRANT_GRPC and not QDRANT_REST. Pointing it at the REST port
        # fails with `h2 protocol error` after the collection is
        # created, which reads as a transport fault rather than a port.
        return run_conformance(cfg.dataset, f"http://localhost:{STRAWMANN_CONF_PORT}",
                              f"http://localhost:{QDRANT_GRPC}",
                              labels, cfg.client_cpus,
                              build_identity(conformance_qdrant(version,
                                                                cfg.qdrant_binary)))
    finally:
        finish_conformance(sm, qd if version is not None else None)


def native_qdrant(given: str) -> Path:
    """`--qdrant-binary`'s file, or a ValueError saying why it cannot run."""
    binary = Path(given).expanduser().resolve()
    if not binary.exists():
        raise ValueError(f"no such file: {binary}")
    if not os.access(binary, os.X_OK):
        raise ValueError(f"not executable: {binary}")
    # Said, not refused: measuring an unrebuilt binary is legitimate, and
    # knowing it is what makes it so. `run.json` recording a commit dated
    # after the binary it names is not.
    if provenance.qdrant_binary_predates_head(binary):
        print(f"!! --qdrant-binary: {binary} was built before the commit "
              f"its checkout is now on, so `commit` in run.json is not what "
              f"produced it.", file=sys.stderr)
        print("   `binary_sha256` is the identity that holds; rebuild if you "
              "meant to measure the checkout.", file=sys.stderr)
    return binary


def announce_oversampling(policy: str) -> None:
    """What a policy other than `defaults` changes, and what it may not be
    compared with."""
    if str(workloads.OversamplingPolicy.matched) == policy:
        print(f"oversampling {policy}: the quantized search rows carry "
              f"--quantization-oversampling {workloads.MATCHED_OVERSAMPLING} on both "
              f"engines, which moves Qdrant's rescore pool and not strawmANN's. "
              f"These rows may not be ratioed against a `defaults` run (§8, STALE).")
    elif str(workloads.OversamplingPolicy.pool) == policy:
        print(f"oversampling {policy}: every quantized search row carries "
              f"--quantization-oversampling ef / limit on both engines, so Qdrant "
              f"rescores ef candidates as strawmANN does. These rows may not be "
              f"ratioed against a `defaults` or `matched` run (§8, STALE).")


def unwritable_or_unreadable(plan: RunPlan, args: argparse.Namespace, dataset: str,
                             measured: list[str]) -> str | None:
    """Why this run cannot read its corpus or write its labels, found in a
    millisecond rather than after the gate and the build."""
    # W16's bundle too, where the corpus ships filtered tests: its rows would
    # otherwise fail hours in, after every other row had run.
    for f in (text_files(dataset) if paths.is_text(dataset)
              else [*paths.dataset(dataset), *paths.tests_files(dataset)]):
        if not f.exists():
            return paths.missing_file_message(f, dataset)

    # Before the gate and the build, not after: this costs a millisecond and
    # the two phases it precedes cost minutes, so a mistyped label should not
    # be discovered on the far side of them. `workloads.py` re-checks it as
    # the arms start, which is what makes the rule unbypassable — this is only
    # the early, cheap half.
    for label in sorted(plan.destinations()):
        if why := workloads.foreign_dataset(RESULTS / label, dataset):
            return f"refusing to write into {RESULTS / label}\n  {why}"
    # Only the labels this run writes: the differ alone (`--skip strawmann
    # --skip qdrant`) is how rows measured days ago are licensed.
    for engine, label in (("strawmann", args.strawmann_label),
                          ("qdrant", args.qdrant_label)):
        if engine in measured and (why := reused_label(label)):
            return f"refusing to write into {RESULTS / label}\n  {why}"
    return None


def announce_estimate(dataset: str, reps: int, features_only: bool, differ: bool) -> None:
    """What this run costs, from the previous one's own rows."""
    # Said before the gate rather than after it: the gate settles for a minute
    # and then starts the run, and an operator who learns the cost afterwards
    # has already committed. dbpedia-openai-1m at --reps 3 is nine and a half
    # hours, and nothing said so until it was morning.
    est = estimated_minutes(dataset, reps, features_only)
    if est:
        mins, src = est
        done = time.strftime("%H:%M", time.localtime(time.time() + mins * 60))
        tail = ", plus the §8 differ and the render after them (not timed here)" if differ else ""
        # One settle per `workloads.py` invocation, each up to
        # SETTLE_TIMEOUT_S: nine took 1-2 min apiece and were the whole gap
        # between the 05:41 estimate and the 05:56 finish. Counted from what
        # `measure` actually invokes rather than written down, since splitting
        # the stable rows around W1 made it three per arm.
        settles = 2 * invocations_per_arm(features_only) * reps
        print(f"estimate    ~{mins / 60:.1f} h of measurement passes for "
              f"{dataset} x{reps}{tail}"
              f"\n            passes alone would end about {done}; measured from "
              f"{src}'s own rows, not a guess"
              f"\n            {settle_clause(settles)}", flush=True)
        if mins > 240:
            print(f"            that is {mins / 60:.1f}+ hours of this machine, "
                  f"starting now. Ctrl-C during the gate below if that is not "
                  f"the intention.", flush=True)
    else:
        print(f"estimate    unknown -- no previous {dataset} run on this machine "
              f"to measure against", flush=True)


def main(argv: list[str]) -> int:
    args = argument_parser().parse_args(argv[1:])
    try:
        plan = RunPlan.create(RESULTS, args)
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    # Exported as $STRAWMANN_DATA, so `workloads.py` and `recall.py` — which
    # this spawns — read the same root without being passed the flag again.
    paths.use_data_dir(args.data_dir)
    if why := features_only_refusal(args.features_only, args.dataset, workloads.FEATURES):
        print(f"--features-only: {why}", file=sys.stderr)
        return 2
    if args.features_only and "conformance" not in args.skip:
        # The differ licenses the corpus rows, which this run does not make.
        print("--features-only: no §8 differ, it licenses rows this run does not make")
        args.skip.append("conformance")
    try:
        qdrant_binary = native_qdrant(args.qdrant_binary) if args.qdrant_binary else None
    except ValueError as e:
        print(f"--qdrant-binary: {e}", file=sys.stderr)
        return 2
    # `--perf` on the container measures one arm and blanks the other, which is
    # worse than not measuring either: the page would carry a Hardware counters
    # section with strawmANN's numbers and Qdrant's dashes. Refused here, with
    # the flag that fixes it, rather than discovered per row.
    if args.perf and qdrant_binary is None:
        print("--perf needs --qdrant-binary: perf_event_open cannot attach to the "
              "containerised engine.", file=sys.stderr)
        print("  The image runs as root and this harness does not, and "
              "perf_event_paranoid does not grant ptrace permission at any value.",
              file=sys.stderr)
        print("  Either pass --qdrant-binary <path> so both engines run as this "
              "user, or drop --perf.", file=sys.stderr)
        return 2

    measured = [e for e in ("strawmann", "qdrant") if e not in args.skip]

    # `workloads.py` refuses a row whose bfb is off the pin, but per invocation,
    # and only the accumulated return code is read at the end:
    # that cost twelve refused invocations, three empty passes and a traceback
    # 500 lines from the cause. Checked before `wait_until_admitted`, which asks
    # a busy host again for up to two hours: a pin never clears, so waiting on it
    # would turn a one-second failure into a two-hour one. Not worded "refusing
    # to run" either, which is the gate's phrase and reads as a busy host.
    if measured and (why := workloads.check_bfb_pin()):
        print(f"the load generator is not the pinned one:\n  {why}", file=sys.stderr)
        return 1

    labels = list(plan.labels)
    # From the parser, not `sys.argv`: `--rps-reference=auto` was invisible to
    # the substring test, so the loud failure the flag promises became the
    # silent fallback below.
    asked = args.rps_reference is not None
    # Same mechanism as `--data-dir` above, and for the same reason: the phases
    # below are subprocesses, and a choice made here has to survive the spawn.
    # `use_dataset` also rebinds `workloads`' own globals, which matters because
    # this process asks it questions — `required_capacity()` sizes the server —
    # and exporting the variable alone left those answers describing SIFT1M.
    dataset = workloads.use_dataset(args.dataset)
    # Before anything creates a collection, and by the same mechanism: this
    # rebinds `workloads`' globals here and exports `$SEGMENT_POLICY` for the
    # per-arm subprocesses, so both arms cannot be handed different ones.
    segment_policy = workloads.use_segment_policy(args.segment_policy)
    # Same mechanism, same reason: bound here for this process and exported for
    # the per-arm subprocesses, so the two arms cannot be handed different ones.
    oversampling_policy = workloads.use_oversampling_policy(args.oversampling_policy)
    announce_oversampling(oversampling_policy)
    # Both arms are given this set — `--pin --cpus` for strawmANN and
    # `--cpuset-cpus` for the container — and until now it survived only in
    # this script's own output. The engine's observed affinity cannot stand in
    # for it: strawmANN pins its workers and leaves the main thread free, so
    # the observed mask and the requested set legitimately differ.
    os.environ["BENCH_SERVER_CPUS"] = args.server_cpus
    # Vector-table preamble only where the table has those rows: a BEIR run
    # has no W11 to search and no open-loop arm to pin.
    text_run = paths.is_text(dataset)
    if not text_run:
        print(f"mixed rows search until their append ends, then "
              f"{workloads.W11_SEARCH_MARGIN:.0%} of its span more, at most "
              f"{workloads.W11_MAX_SEARCH_S:.0f} s", flush=True)

    if why := unwritable_or_unreadable(plan, args, dataset, measured):
        print(why, file=sys.stderr)
        return 1

    placement = (workloads.Placement(args.placement) if args.placement
                 else engines.PUBLISHED_PLACEMENT)
    if measured and (why := preflight_placement(placement, measured)):
        print(f"--placement {placement}: {why}", file=sys.stderr)
        return 1
    print(f"placement   {placement} (both engines; §7.4 compares at one residency)",
          flush=True)
    cfg = RunConfig(dataset=dataset, placement=placement, perf_set=args.perf,
                    segment_policy=segment_policy,
                    features_only=args.features_only, qdrant_binary=qdrant_binary,
                    server_cpus=args.server_cpus, client_cpus=args.client_cpus)
    # After the segment policy and the placement are bound: a reference read
    # off a run under other settings is not one for this run.
    try:
        cfg = dataclasses.replace(cfg, rps_reference=startup_rps_reference(
            args.rps_reference, labels, cfg))
    except ValueError as e:
        # Named on the command line and unsatisfiable: that is an error.
        print(f"--rps-reference: {e}", file=sys.stderr)
        return 2
    if not text_run and cfg.rps_reference:
        print(f"open-loop arms pinned to {cfg.rps_reference:,.0f} qps for both engines "
              f"(§4's fractions of one reference, so the two arms are the same "
              f"offered load and not merely the same fraction of capacity)")
    elif not text_run and asked:
        # Asked for by name: said once here, as the `auto` fallback says it,
        # rather than left for the report to discover.
        print("open-loop arms at each engine's own saturation (--rps-reference none): "
              "the report will refuse to read their latency percentiles across the "
              "two columns")

    announce_estimate(dataset, args.reps, cfg.features_only, "conformance" not in args.skip)

    engines.stop_leftover_scopes()
    verdict = wait_until_admitted(args.lax, args.wait_for_gate)
    if not verdict:
        return 1

    n_server = cpu_count(args.server_cpus)
    # One I/O thread, the rest workers. Sized from the isolated set rather than
    # left at the default 8: a pool one short makes `--cpus` refuse to start,
    # and silently running 8 workers on 8 cores plus an I/O thread would put
    # two threads on one core.
    workers = provenance.workers_for(args.server_cpus)
    capacity = workloads.required_capacity()
    print(f"\ndataset     {dataset} (d={paths.dim(dataset)}, {paths.metric(dataset)})"
          f"\nserver cpus {args.server_cpus} ({n_server}) -> 1 io + {workers} workers"
          f"\nclient cpus {args.client_cpus} ({cpu_count(args.client_cpus)})"
          f"\ncapacity    {capacity:,}"
          f"\nqdrant      {qdrant_target(qdrant_binary)}"
          f"\nsegments    {segment_policy} ({workloads.policy_means()})"
          f"\nreps        {args.reps}", flush=True)

    rc = measure_passes(plan, cfg, workers, capacity)
    if rc is None:
        return 1
    if "conformance" not in args.skip:
        rc |= check_conformance(labels, cfg, workers, capacity)

    # The invariant, checked against what the engines said rather than what
    # they were asked. A run that drifted off one residency has not produced a
    # comparison, and saying so here is louder than a banner nobody reads.
    both_ran = len(labels) == 2 and not (set(args.skip) & {"strawmann", "qdrant"})
    if both_ran and (why := placement_mismatch(labels)):
        print(f"!! REFUSING the comparison: {why}", file=sys.stderr)
        rc |= 1

    if "render" not in args.skip:
        reasons = session_refusals(labels, args.skip, cfg.session)
        if rc:
            reasons.append("a measurement, aggregation or conformance phase failed")
        rc |= render(labels, cfg.dataset, lax=verdict.failed,
                     refusals=reasons,
                     features_only=cfg.features_only)

    say("done")
    print(f"  rows:   {RESULTS / args.strawmann_label / 'rows.json'}")
    print(f"          {RESULTS / args.qdrant_label / 'rows.json'}")
    prune(keep=plan.destinations())
    if rc != 0:
        print("\n  some phase reported a non-zero status; read the log above before "
              "quoting anything from this run", file=sys.stderr)
    return rc


if __name__ == "__main__":
    install_sigterm_handler()
    try:
        sys.exit(main(sys.argv))
    finally:
        # On the way out whatever the exit, since a run that stopped halfway
        # is the one whose hours most need accounting for.
        print("\n" + "\n".join(phase_summary(PHASES, time.monotonic())), flush=True)
