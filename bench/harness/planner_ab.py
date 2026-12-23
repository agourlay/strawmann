#!/usr/bin/env python3
"""Refit strawmANN's filtered planner: each plan forced, on the same W12 ladder.

`plan.filteredPlan` picks scanning a counted filter's matches or the
two-hop walk from a cost model fit to the 0929 pairs, whose W12 ran 2 requests
in flight. W12 now runs W4's client, and the 1102 pairs show the model
mispicking under it: laion W12-sel10 0.63x and h-and-m W12-sel10-ef512 0.52x
against Qdrant. This runs the W12-sel10 ef ladder once per plan, through
`commit_ab.py` with `--filtered-plan` forced, on each corpus; `--fit` reads
the summaries back and sets the measured break-even width beside the model's.

`--workload W16` runs the same ladder on a corpus's own filtered tests
(laion, h-and-m), with the plain walk and the model's own pick beside the
two forced plans: h-and-m 1116 read W16 at 0.18x to 0.38x of Qdrant, 12 to
17M instructions a query, and could not say which plan the queries took.
Each arm's W16 recall is swept once (`commit_ab.py --recall-tests`), so the
summary says which plan keeps it. `--fit` reads W12 only.

The W12 ladder is throughput only: its A/B records no recall. The scan is
exact, so a two-hop width that wins on q/s still has to clear the recall the
conformance pass measures before the model may pick it.

    planner_ab.py --server-cpus 4-11 --client-cpus 0-3 [--datasets sift1m ...]
    planner_ab.py --fit [--tag planner-ab-1103]
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time

import commit_ab
import fullrun
import planner_calibration

import engines
import paths
import workloads

DATASETS = {"sift1m": 128, "laion-small-clip": 512, "h-and-m-2048-angular-filters": 2048,
            "dbpedia-openai-100K-1536-angular": 1536}
PLANS = ("scan", "two_hop")
#: Each workload's upload, its ladder's row name and the plans it forces.
WORKLOADS = {"W12": ("W12-upload", "W12-sel10-ef{ef}", PLANS),
             "W16": ("W16-upload", "W16-ef{ef}", ("scan", "two_hop", "walk", "auto"))}
#: The corpora that ship filtered tests, so carry W16.
W16_DATASETS = ("laion-small-clip", "h-and-m-2048-angular-filters",
                "industrial-title-granite-768")
EFS = workloads.EF_LADDER
#: `hnsw_m * 2` at the engine's default m of 16, which W12 does not override.
M0 = 32


def rows(workload: str = "W12") -> list[str]:
    return [WORKLOADS[workload][1].format(ef=ef) for ef in EFS]


def argv(dataset: str, commit: str, tag: str, server_cpus: str, client_cpus: str,
         reps: int, workload: str = "W12", plans: tuple[str, ...] | None = None) -> list[str]:
    """One corpus's `commit_ab.py` run: every plan (or those named) on one build."""
    upload, _, every = WORKLOADS[workload]
    plans = plans or every
    return ["commit_ab.py", "--server-cpus", server_cpus, "--client-cpus", client_cpus,
            "--dataset", dataset, "--reps", str(reps), "--tag", f"{tag}-{dataset}",
            "--upload", upload, "--rows", *rows(workload),
            "--commits", *(f"{p}={commit}" for p in plans),
            *(x for p in plans for x in ("--flags", f"{p}=--filtered-plan {p}")),
            # Which plan keeps the recall, beside which is fastest.
            *(["--recall-tests"] if workload == "W16" else [])]


#: `plan.scanRowCycles`'s table: cycles per matched row at each width.
SCAN_ROW_CYCLES = ((128, 145), (512, 800), (1536, 1530), (2048, 2250))


def scan_row_cycles(dim: int) -> int:
    """`plan.scanRowCycles`: the table, joined by lines, proportional outside."""
    (d0, c0), (d1, c1) = SCAN_ROW_CYCLES[0], SCAN_ROW_CYCLES[-1]
    if dim <= d0:
        return dim * c0 // d0
    if dim >= d1:
        return dim * c1 // d1
    for (lo, clo), (hi, chi) in itertools.pairwise(SCAN_ROW_CYCLES):
        if dim <= hi:
            return clo + (chi - clo) * (dim - lo) // (hi - lo)
    raise AssertionError("unreachable")


def model_break_even(selected: int, dim: int, m0: int = M0) -> float:
    """The ef at which `filteredPlan` flips:
    `selected * scan_row_cycles(d) = 580 ef m0 + 1,000,000`.

    The same constants as src/api/plan.zig, which this cannot import: change both.
    """
    return (selected * scan_row_cycles(dim) - 1_000_000) / (580 * m0)


def selected_rows() -> int:
    """W12-sel10's expected match count over the corpus in use."""
    return round(workloads.w12_n() * (1 - (1 - 1 / workloads.W12_KEYWORDS)
                                      ** workloads.W12_MATCH_ANY))


def ladder(summary: list[dict]) -> dict[str, dict[int, float]]:
    """`{plan: {ef: q/s}}` from a `commit_ab` summary."""
    out: dict[str, dict[int, float]] = {}
    for s in summary:
        if s["commit"] in PLANS and s["row"].startswith("W12-sel10-ef") and s.get("qps"):
            out.setdefault(s["commit"], {})[int(s["row"].rsplit("ef", 1)[1])] = s["qps"]
    return out


def fit_line(dataset: str, dim: int, got: dict[str, dict[int, float]], selected: int) -> str:
    scan, walk = got.get("scan", {}), got.get("two_hop", {})
    if not scan or not walk:
        return f"{dataset}: measured {', '.join(sorted(got)) or 'no plan'}, not both"
    sq = sum(scan.values()) / len(scan)  # the scan does not depend on ef
    ratios = " ".join(f"ef{ef}:{q / sq:.2f}" for ef, q in sorted(walk.items()))
    be = planner_calibration.break_even(walk, sq)
    model = model_break_even(selected, dim)
    measured = f"{be:.0f}" if be else "none in range"
    picks = " ".join(f"ef{ef}:{'two_hop' if ef < model else 'scan'}"
                     f"{'' if (ef < model) == (walk[ef] > sq) else '(wrong)'}"
                     for ef in sorted(walk))
    return (f"{dataset} d={dim} selected~{selected:,}: scan {sq:,.0f} q/s, two_hop/scan "
            f"{ratios}; break-even ef measured {measured}, model {model:.0f}; model picks "
            f"{picks}")


def report(tag: str) -> int:
    for ds, dim in DATASETS.items():
        f = fullrun.RESULTS / f"{tag}-{ds}" / "summary.json"
        if not f.exists():
            print(f"{ds}: no {f}")
            continue
        workloads.use_dataset(ds)
        print(fit_line(ds, dim, ladder(json.loads(f.read_text())["summary"]),
                       selected_rows()))
    print("throughput only: check a two_hop pick against the conformance recall")
    return 0


def head_commit() -> str:
    """The checkout's commit, by hash: `commit_ab` keeps a worktree per name, so
    one called `HEAD` would build whatever HEAD was when it was made."""
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=fullrun.ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


def main(args_in: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-cpus", default=paths.server_cpus())
    ap.add_argument("--client-cpus", default=paths.client_cpus())
    ap.add_argument("--workload", default="W12", choices=list(WORKLOADS))
    ap.add_argument("--datasets", nargs="+", choices=sorted({*DATASETS, *W16_DATASETS}),
                    help="default: every corpus, or those with filtered tests for W16")
    ap.add_argument("--plans", nargs="+",
                    help="force only these (default: every plan the workload has); h-and-m's "
                    "two_hop ran 82 q/s at W16-ef32 on 1117, 11 min a row")
    ap.add_argument("--commit", help="the build to measure (default: this checkout's HEAD)")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--tag", default=f"planner-ab-{time.strftime('%m%d')}")
    ap.add_argument("--fit", action="store_true", help="read the results back and fit")
    args = ap.parse_args(args_in[1:])
    if args.fit:
        return report(args.tag)
    datasets = args.datasets or list(W16_DATASETS if args.workload == "W16" else DATASETS)
    if args.workload == "W16" and (bad := sorted(set(datasets) - set(W16_DATASETS))):
        ap.error(f"no filtered tests, so no W16, on {', '.join(bad)}")
    if args.workload == "W12" and (bad := sorted(set(datasets) - set(DATASETS))):
        ap.error(f"W12's fit has no width for {', '.join(bad)}; run it with --workload W16")
    if args.plans and (bad := sorted(set(args.plans) - set(WORKLOADS[args.workload][2]))):
        ap.error(f"{args.workload} has no plan {', '.join(bad)}")
    commit = args.commit or head_commit()
    rc = 0
    for ds in datasets:
        fullrun.say(f"planner A/B ({args.workload}) on {ds} at {commit}")
        code = commit_ab.main(argv(ds, commit, args.tag, args.server_cpus,
                                   args.client_cpus, args.reps, args.workload,
                                   tuple(args.plans or ())))
        print(f"{ds}: rc={code}", flush=True)
        rc |= code
    if args.workload == "W12":
        report(args.tag)
    return rc


if __name__ == "__main__":
    engines.install_sigterm_handler()
    sys.exit(main(sys.argv))
