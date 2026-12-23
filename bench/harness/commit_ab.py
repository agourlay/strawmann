#!/usr/bin/env python3
"""Which commit moved a row: the same rows on several builds of the engine.

findings 69: strawmANN's fp32 graph search on laion lost 5 to 6% between the
0930 and 1003 pairs (W4 11,442 to 10,800 q/s, cycles per query +6.1% at
+1.6% instructions), with four candidates in the range and a kernel update
beside them. This builds each commit in a detached worktree and measures
each build's W4 and W10-ef128 over a fresh W2 upload, rotating the build
order every rep so a drift over the session lands on every build alike.

Development-grade: no Qdrant, no §7.1 publication gate. Each row still
records its own foreign load, and a host whose governor or boost a reboot
reset is refused (`--lax` to measure on it anyway). Usage:

    commit_ab.py --server-cpus 4-11 --client-cpus 0-3 [--reps 3]
                 --commits A B ... [--dataset laion-small-clip]
                 [--flags NAME='--filtered-plan scan' ...] [--upload W12-upload]

An arm is a commit (`b3ca8d2`), a named commit (`scan=HEAD`, so one commit can
run as several arms), or a named engine already built (`zig016=/path/to/
strawmann`, for a build this checkout's `zig` cannot make). `--flags` adds
server flags to one arm by name.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import ab_common
import fullrun

import engines
import paths
import recall
import workloads

ROWS = ("W4", "W10-ef128")
PORT = 6334
#: The A/B worktrees, under the configured cache root (`paths.CACHE`).
WORKTREES = paths.CACHE / "ab"

_DRAIN = re.compile(r"index: drain .*")


@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    #: A commit to build, or the path of an engine already built.
    source: str
    flags: tuple[str, ...] = ()

    @property
    def prebuilt(self) -> bool:
        return "/" in self.source


def parse_arms(specs: list[str], flags: list[str] = ()) -> list[Arm]:
    """`commit`, `name=commit` or `name=/path/strawmann`, in the order given.

    A prebuilt engine must be called `strawmann`: the foreign-load census
    knows the engine by its process name, so a binary called anything else is
    counted as load on itself.
    """
    arms: dict[str, Arm] = {}
    for spec in specs:
        name, eq, source = spec.partition("=")
        if not eq:
            source = name
        if not name or not source or name in arms:
            raise ValueError(f"arm {spec!r}: want COMMIT, NAME=COMMIT or NAME=PATH, "
                             f"each name once")
        if "/" in source:
            source = str(Path(source).expanduser())
            if Path(source).name != "strawmann":
                raise ValueError(f"arm {spec!r}: name the binary `strawmann`, or the "
                                 f"census counts it as foreign load")
        arms[name] = Arm(name, source)
    for f in flags:
        name, eq, argv = f.partition("=")
        if not eq or name not in arms or not argv.strip():
            raise ValueError(f"--flags {f!r}: want NAME='--flag value' for an arm given")
        arms[name] = dataclasses.replace(arms[name], flags=(*arms[name].flags,
                                                            *shlex.split(argv)))
    return list(arms.values())


#: `(rep, commit)` in run order, rotated each rep (`ab_common.plan`).
plan = ab_common.plan


def worktree_dir(commit: str) -> Path:
    """One directory per commit, `^` spelled out so the path is plain."""
    return WORKTREES / commit.replace("^", "-parent")


def resolve(ref: str) -> str | None:
    """The commit a ref names now, as a short hash."""
    code, out = fullrun.sh(["git", "rev-parse", "--short", "--verify", f"{ref}^{{commit}}"],
                           60, cwd=fullrun.ROOT)
    if code != 0:
        print(out.rstrip(), file=sys.stderr)
        return None
    return out.strip()


def build(commit: str) -> Path | None:
    """The commit's ReleaseFast engine, built in a worktree of its own.

    Keyed by the resolved hash, not the ref: the worktree is reused, so one
    called `HEAD` (the docstring's own `scan=HEAD`) or after a branch built
    whatever that ref named the first time it was used.
    """
    sha = resolve(commit)
    if sha is None:
        return None
    wt = worktree_dir(sha)
    if not wt.exists():
        code, out = fullrun.sh(["git", "worktree", "add", "--detach", str(wt), sha],
                               120, cwd=fullrun.ROOT)
        if code != 0:
            print(out.rstrip(), file=sys.stderr)
            return None
    fullrun.say(f"building {commit} at {sha} (ReleaseFast)")
    code, out = fullrun.sh(["zig", "build", "-Doptimize=ReleaseFast"], 900, cwd=wt)
    if code != 0:
        print(out.rstrip(), file=sys.stderr)
        return None
    return build_path(sha)


def build_path(commit: str) -> Path:
    """Where `build` leaves a commit's engine."""
    return worktree_dir(commit) / "zig-out/bin/strawmann"


def drain_lines(log: Path) -> list[str]:
    """The drainer's progress lines, which say whether it ran during a row."""
    if not log.exists():
        return []
    return [m.group(0) for m in _DRAIN.finditer(log.read_text(errors="replace"))]


def summarise(rows: list[dict]) -> list[dict]:
    """Per row and commit, medians over the reps."""
    by = ab_common.measured_by(rows, lambda r: (r["id"], r["commit"]))
    per_q = ab_common.per_q
    out = []
    for (wid, commit), got in by.items():
        med = functools.partial(ab_common.median_of, got)
        out.append({
            "row": wid, "commit": commit, "reps": len(got),
            "qps": med(lambda r: r["qps"]),
            "qps_all": [r["qps"] for r in got],
            "cycles_per_q": med(lambda r: per_q(r, "perf_cycles")),
            "instructions_per_q": med(lambda r: per_q(r, "perf_instructions")),
            "dram_kib_per_q": med(lambda r: (v / 1024 if (v := per_q(r, "dram_bytes"))
                                             is not None else None)),
            "foreign": ab_common.foreign_of(got),
        })
    return out


def table_text(summary: list[dict], commits: list[str]) -> str:
    f = ab_common.cell
    lines = [(f"{'row':<10} {'commit':<9} {'reps':>4} {'q/s':>9} {'kcyc/q':>8} "
              f"{'kins/q':>8} {'DRAM KiB/q':>11}  passes")]
    order = {c: i for i, c in enumerate(commits)}
    for s in sorted(summary, key=lambda s: (s["row"], order.get(s["commit"], 99))):
        lines.append(
            f"{s['row']:<10} {s['commit']:<9} {s['reps']:>4} {f(s['qps'], '9,.0f')} "
            f"{f(s['cycles_per_q'] and s['cycles_per_q'] / 1e3, '8.0f')} "
            f"{f(s['instructions_per_q'] and s['instructions_per_q'] / 1e3, '8.0f')} "
            f"{f(s['dram_kib_per_q'], '11,.0f')}  "
            f"{' / '.join(f'{q:,.0f}' for q in s['qps_all'])}"
            f"{'  foreign: ' + ', '.join(s['foreign']) if s['foreign'] else ''}")
    return "\n".join(lines) + "\n"


def recall_label(tag: str, arm: str) -> str:
    """Where one arm's W16 recall sweep is written, beside the A/B's own directory."""
    return f"{tag}-{arm}-recall"


def recall_argv(tag: str, arm: str, uri: str) -> list[str]:
    """`recall.py` over the corpus's own filtered tests, against the arm's
    engine with its W16 collection still loaded: recall per arm, which a
    throughput row cannot say (planner_ab's forced plans)."""
    return [sys.executable, str(Path(__file__).with_name("recall.py")),
            recall_label(tag, arm), "--engine", uri, "--collections", recall.TESTS_COLLECTION]


def arm_recall_path(tag: str, arm: str, dataset: str) -> Path:
    return recall.recall_path(recall_label(tag, arm), dataset, recall.TESTS_COLLECTION,
                              workloads.w16_limit(), grade=recall.TESTS_GRADE)


def arm_recall(tag: str, arm: str, dataset: str) -> dict[int, float]:
    """`{ef: recall@10}` from one arm's sweep, empty when it did not run."""
    f = arm_recall_path(tag, arm, dataset)
    if not f.exists():
        return {}
    return {pt["ef"]: pt["recall_at_10"] for pt in json.loads(f.read_text())["points"]
            if pt.get("recall_at_10") is not None}


def recall_text(recalls: dict[str, dict[int, float]]) -> str:
    """One line per arm: W16 recall@10 at each ef."""
    if not any(recalls.values()):
        return ""
    lines = ["", "W16 recall@10 (the corpus's own tests, first rep)"]
    for arm, by_ef in recalls.items():
        cells = "  ".join(f"ef{ef} {r:.4f}" for ef, r in sorted(by_ef.items()))
        lines.append(f"{arm:<9} {cells or '-'}")
    return "\n".join(lines) + "\n"


def measure(w: workloads.Workload, uri: str, out: Path, commit: str, rep: int) -> dict:
    results = out / f"{worktree_dir(commit).name}-r{rep}"
    row = ab_common.run_row(w, uri, results)
    row.update({"commit": commit, "rep": rep})
    ab_common.write_json(results / f"{w.id}.row.json", row)
    print(f"  {commit} rep {rep} {w.id}: {row.get('qps')} q/s, status "
          f"{row.get('status')}, foreign {row.get('foreign') or '-'}", flush=True)
    return row


def binaries_for(arms: list[Arm]) -> dict[str, Path] | None:
    """Each arm's engine, a commit built once however many arms run it."""
    built: dict[str, Path] = {}
    out = {}
    for a in arms:
        if a.prebuilt:
            if not Path(a.source).is_file():
                print(f"arm {a.name}: no engine at {a.source}", file=sys.stderr)
                return None
            out[a.name] = Path(a.source)
            continue
        if a.source not in built:
            if (b := build(a.source)) is None:
                return None
            built[a.source] = b
        out[a.name] = built[a.source]
    return out


def run_sessions(args, out: Path, binaries: dict[str, Path], rows: list[dict]) -> int:
    table = workloads.by_id()
    flags = {a.name: list(a.flags) for a in args.arms}
    uri = f"http://localhost:{PORT}"
    workers = fullrun.provenance.workers_for(args.server_cpus)
    failed: list[str] = []
    for rep, commit in plan([a.name for a in args.arms], args.reps):
        fullrun.say(f"{commit} rep {rep}")
        log = out / f"{worktree_dir(commit).name}-r{rep}" / "server.log"

        engine = engines.StrawmannNative.published(
            args.server_cpus, PORT, log, workers, workloads.required_capacity(),
            binary=binaries[commit], extra=flags[commit])

        def body(commit=commit, rep=rep, log=log):
            for wid in args.rows:
                fullrun.settle(f"{commit} rep {rep} {wid}")
                row = measure(table[wid], uri, out, commit, rep)
                row["drain"] = drain_lines(log)[-3:]
                rows.append(row)
                failed.extend(ab_common.failure_of(f"{commit} rep {rep} {wid}", row))
            # After the rows, so the sweep never sits inside a measurement.
            if args.recall_tests and rep == 1:
                rc = subprocess.run(recall_argv(args.tag, commit, uri), check=False).returncode
                if rc:
                    # Measuring goes on, but the A/B does not exit 0 on it:
                    # the summary's recall line for this arm is missing.
                    print(f"!! {commit}: the W16 recall sweep exited {rc}", file=sys.stderr)
                    failed.append(f"{commit}: W16 recall sweep")

        if ab_common.session(engine, table[args.upload], uri, log.parent, body):
            ab_common.exit_code(failed)
            return 1
    return ab_common.exit_code(failed)


def write_summary(out: Path, rows: list[dict], commits: list[str],
                  builds: dict[str, str] | None = None,
                  recalls: dict[str, dict[int, float]] | None = None) -> None:
    summary = summarise(rows)
    doc = {"commits": commits, "summary": summary, "rows": rows}
    if builds:
        # Each arm's engine, whose worktree is named by the hash its ref
        # resolved to: `scan=HEAD` says nothing once HEAD has moved.
        doc["builds"] = builds
    if recalls:
        doc["w16_recall"] = {a: {str(ef): r for ef, r in v.items()} for a, v in recalls.items()}
    ab_common.write_summary(out, doc, table_text(summary, commits) + recall_text(recalls or {}))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-cpus", required=True)
    ap.add_argument("--client-cpus", required=True)
    ap.add_argument("--dataset", default="laion-small-clip")
    # Required: the default was findings 69's October range, which a bare
    # invocation would have built and measured as if it were the question.
    ap.add_argument("--commits", nargs="+", required=True,
                    help="arms: COMMIT, NAME=COMMIT or NAME=/path/to/strawmann")
    ap.add_argument("--flags", action="append", default=[], metavar="NAME=FLAGS",
                    help="server flags for one arm, e.g. scan='--filtered-plan scan'")
    ap.add_argument("--upload", default="W2",
                    help="the upload row each session starts with (W12-upload for W12)")
    ap.add_argument("--rows", nargs="+", default=list(ROWS))
    ap.add_argument("--reps", type=int, default=ab_common.AB_REPS)
    ap.add_argument("--tag", default=f"commit-ab-{time.strftime('%m%d')}")
    ap.add_argument("--recall-tests", action="store_true",
                    help="after each arm's first rep, sweep W16's recall over the "
                         "corpus's own tests (needs W16-upload)")
    ap.add_argument("--lax", action="store_true",
                    help="measure on a host whose static settings (governor, boost) fail")
    args = ap.parse_args(argv[1:])
    if args.recall_tests and args.upload != "W16-upload":
        ap.error("--recall-tests sweeps the W16 collection: pass --upload W16-upload")
    if (bad := ab_common.host_setting_failures()) and not args.lax:
        print("refusing: the host fails bench/setup.py check on what waiting cannot fix\n  "
              + "\n  ".join(bad) + "\n`sudo bench/setup.py apply`, or --lax", file=sys.stderr)
        return 1

    ab_common.prepare(args.dataset, args.client_cpus)
    if not ab_common.rows_known([args.upload, *args.rows]):
        return 2
    ab_common.warn_foreign()
    try:
        args.arms = parse_arms(args.commits, args.flags)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if (binaries := binaries_for(args.arms)) is None:
        return 1
    out = fullrun.RESULTS / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    names = [a.name for a in args.arms]
    if args.recall_tests:
        # The default tag is one per day: a run whose sweep fails must not
        # report the recall an earlier run of the day left.
        for n in names:
            arm_recall_path(args.tag, n, args.dataset).unlink(missing_ok=True)
    try:
        return run_sessions(args, out, binaries, rows)
    finally:
        recalls = ({n: arm_recall(args.tag, n, args.dataset) for n in names}
                   if args.recall_tests else None)
        write_summary(out, rows, names, {k: str(v) for k, v in binaries.items()}, recalls)


if __name__ == "__main__":
    engines.install_sigterm_handler()
    sys.exit(main(sys.argv))
