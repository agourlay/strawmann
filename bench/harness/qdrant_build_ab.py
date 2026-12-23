#!/usr/bin/env python3
"""The same rows on several Qdrant binaries, for a change proposed to Qdrant.

`commit_ab.py` does this for strawmANN's commits; this is its Qdrant side,
for the two changes `docs/decisions.md` (2026-10-06) traced the largest
gaps to: no software prefetch on dense fp32 vectors (sift1m W4, 16x the
demand DRAM fills) and AVX2-only f32 kernels (dbpedia W3, 75% more
instructions). Each arm is a binary built by the caller; each rep starts it
on wiped storage, uploads (W2 unless `--upload`), and measures the rows with perf counters,
rotating the arm order every rep.

Development-grade: no strawmANN, no §7.1 publication gate. Each row still
records its own foreign load. Usage:

    qdrant_build_ab.py --server-cpus 4-11 --client-cpus 0-3 \\
        --arm base=/path/to/qdrant --arm prefetch=/path/to/qdrant \\
        [--dataset sift1m] [--rows W3 W4 W10-ef128] [--reps 3] [--upload W12-upload]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import ab_common
import commit_ab
import fullrun
import gate

import engines
import procstat
import workloads

ROWS = ("W3", "W4", "W10-ef128")


def parse_arms(specs: list[str]) -> dict[str, Path]:
    """`name=path` pairs, in the order given; a name may appear once."""
    arms: dict[str, Path] = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--arm wants name=path, got {spec!r}")
        if name in arms:
            raise ValueError(f"--arm {name} given twice")
        arms[name] = Path(path).expanduser()
    return arms


def unrecognised_engines(arms: dict[str, Path]) -> list[str]:
    """Binaries `procstat` would not take for an engine. A binary named
    `base` ran as process `base`, so every row counted Qdrant itself as
    foreign load (`base(711%)`) and each settle waited on it."""
    return [str(p) for p in arms.values()
            if not any(p.name.startswith(x) for x in procstat.ENGINE_PREFIXES)]


def run_sessions(args, out: Path, arms: dict[str, Path], rows: list[dict]) -> int:
    table = workloads.by_id()
    uri = f"http://localhost:{fullrun.QDRANT_GRPC}"
    failed: list[str] = []
    for rep, arm in commit_ab.plan(list(arms), args.reps):
        fullrun.say(f"{arm} rep {rep}")
        results = out / f"{arm}-r{rep}"
        results.mkdir(parents=True, exist_ok=True)
        engine = fullrun.qdrant_engine(args.server_cpus, arms[arm],
                                       str(workloads.SEGMENT_POLICY))

        def body(arm=arm, rep=rep):
            for wid in args.rows:
                fullrun.settle(f"{arm} rep {rep} {wid}", args.settle_timeout)
                row = commit_ab.measure(table[wid], uri, out, arm, rep)
                rows.append(row)
                failed.extend(ab_common.failure_of(f"{arm} rep {rep} {wid}", row))

        if ab_common.session(engine, table[args.upload], uri, results, body):
            ab_common.exit_code(failed)
            return 1
    return ab_common.exit_code(failed)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-cpus", required=True)
    ap.add_argument("--client-cpus", required=True)
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--rows", nargs="+", default=list(ROWS))
    ap.add_argument("--reps", type=int, default=ab_common.AB_REPS)
    ap.add_argument("--upload", default="W2",
                    help="the upload row each session starts with (W12-upload for W12)")
    ap.add_argument("--tag", default=f"qdrant-ab-{time.strftime('%m%d')}")
    ap.add_argument("--settle-timeout", type=float, default=gate.SETTLE_TIMEOUT_S, metavar="S",
                    help="cap each pre-row settle; search-only rows leave no engine work "
                         "behind, and the load average only lags the CPU")
    args = ap.parse_args(argv[1:])

    arms = parse_arms(args.arm)
    if unnamed := unrecognised_engines(arms):
        print(f"{', '.join(unnamed)}: the harness finds the engine by process name "
              f"({', '.join(procstat.ENGINE_PREFIXES)}*); rename the binary", file=sys.stderr)
        return 2
    if missing := [str(p) for p in arms.values() if not os.access(p, os.X_OK)]:
        print(f"no executable at {', '.join(missing)}", file=sys.stderr)
        return 2
    ab_common.prepare(args.dataset, args.client_cpus)
    if not ab_common.rows_known([args.upload, *args.rows]):
        return 2
    ab_common.warn_foreign()
    out = fullrun.RESULTS / f"{args.tag}-{args.dataset}"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    try:
        return run_sessions(args, out, arms, rows)
    finally:
        commit_ab.write_summary(out, rows, list(arms))


if __name__ == "__main__":
    engines.install_sigterm_handler()
    sys.exit(main(sys.argv))
