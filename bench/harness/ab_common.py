"""What the development A/B drivers share.

`commit_ab`, `w9_ab`, `qdrant_build_ab` and `reclaim_ab` each start an
engine, upload, settle and measure rows with the `perf stat` sidecar, then
summarise. The steps they do alike live here;
what each varies (its arms, its row tags, its summary's columns) stays in
the driver.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import signal
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import perfstat

import engines
import procstat
import provenance
import workloads

#: bfb's flags every row passes, as `workloads.main` builds them.
COMMON = workloads.bfb_common()

#: `0-3,8` as `{0, 1, 2, 3, 8}`.
cpu_set = provenance.cpus_in

#: Repetitions per arm when a driver is not told: three bound the spread, one
#: cannot tell a ratio near 1.00x from noise.
AB_REPS = 3


def plan(arms: list[str], reps: int) -> list[tuple[int, str]]:
    """`(rep, arm)` in run order, the order rotated by one each rep, so no
    arm always runs first (on a host that drifts over an hour) or always
    follows the same neighbour."""
    out = []
    for rep in range(reps):
        k = rep % len(arms)
        out += [(rep + 1, a) for a in arms[k:] + arms[:k]]
    return out


def prepare(dataset: str, client_cpus: str | None) -> None:
    """The dataset, and this process's CPUs.

    The load generator, its warm-ups and the perf sidecars are this process's
    children, so its affinity is theirs; the engine pins itself with
    `--pin --cpus`.
    """
    workloads.use_dataset(dataset)
    if client_cpus is not None:
        os.sched_setaffinity(0, cpu_set(client_cpus))


def rows_known(ids: list[str]) -> bool:
    """Whether every id is a row of the corpus in use (`prepare` first), the
    others named on stderr. Asked before the builds and the upload, which a
    mistyped `--rows` otherwise costs."""
    unknown = sorted(set(ids) - workloads.by_id().keys())
    if unknown:
        print(f"no such row for {workloads.DATASET}: {', '.join(unknown)}; "
              f"`workloads.py list` prints the table", file=sys.stderr)
    return not unknown


def warn_foreign(oom: bool = False, claude: bool = True) -> None:
    """Warned, not refused: the rows record their own foreign load, and the
    sessions are the user's."""
    if busy := procstat.builders_alive():
        tail = (", and memory pressure the engine can be oom-killed under" if oom else "")
        print(f"!! build processes alive ({', '.join(busy)}): foreign load every row "
              f"will record{tail}", flush=True)
    if not claude:
        return
    if found := [c for _, c in procstat.processes() if c == "claude"]:
        print(f"!! {len(found)} claude process(es) alive; their idle CPU is foreign load",
              flush=True)


def host_setting_failures() -> list[str]:
    """`bench/setup.py check`'s failures that waiting cannot clear.

    No §7.1 gate here, but a reboot resets the governor and boost, and on
    2026-11-17 a four-hour planner A/B ran under `powersave` with boost on
    while the night after it refused. Foreign load is left to each row's own
    record, as before.
    """
    try:
        gate = subprocess.run([sys.executable, str(workloads.ROOT / "bench/setup.py"), "check"],
                              capture_output=True, text=True,
                              timeout=workloads.GATE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return ["bench/setup.py check timed out"]
    if gate.returncode == 0:
        return []
    out = re.sub(r"\x1b\[[0-9;]*m", "", gate.stdout + gate.stderr)
    # The rule of what waiting can clear is `workloads`', not a second copy.
    if workloads.transient_gate_failure(out):
        return []
    fails = [ln.strip() for ln in out.splitlines()
             if "FAIL" in ln and "NOT quiescent" not in ln]
    return fails or ["bench/setup.py check failed"]  # a crash, not a verdict


def warn_other_engines() -> None:
    """`run_one` attaches its counters to the lowest-pid engine process, so
    a second one alive at measurement time would be the row's engine."""
    procs = procstat.engine_processes()
    if len(procs) > 1:
        print(f"  !! {len(procs)} engine processes alive "
              f"({', '.join(f'{c}:{p}' for p, c in procs)}); the row's counters "
              f"describe the lowest pid", flush=True)


def stop_perf(rec: subprocess.Popen, timeout_s: int) -> None:
    """SIGINT so perf writes its file, and a kill if it will not stop."""
    rec.send_signal(signal.SIGINT)
    try:
        rec.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        rec.kill()
        rec.wait(timeout=30)


def upload_ok(w: workloads.Workload, uri: str, results: Path) -> bool:
    """The session's upload row, said when it fails."""
    up = workloads.run_one(workloads.RowRequest(w, uri, results, COMMON))
    if up.status != workloads.Status.ok:
        print(f"upload failed: {up.status}", file=sys.stderr)
        return False
    return True


def session(engine: engines.Engine, upload: workloads.Workload, uri: str,
            upload_dir: Path, body: Callable[[], int | None],
            after: Callable[[], None] | None = None) -> int:
    """Start `engine`, upload, run `body`, and stop the engine whatever happens.

    1 when the engine does not start or the upload fails, else what `body`
    returns (None for 0). Neither `engine.stop` nor `after` is called when the
    engine never started; `after` runs once it has been stopped.
    """
    with engines.running_engine(engine, after_stop=after) as version:
        if version is None or not upload_ok(upload, uri, upload_dir):
            return 1
        return body() or 0


def run_row(w: workloads.Workload, uri: str, results: Path, warmup: bool = True,
            during: contextlib.AbstractContextManager | None = None) -> dict:
    """One row with the `perf stat` sidecar, as a dict with the derived counters.

    `during` is entered around the row itself, for a sampler of its own.
    """
    results.mkdir(parents=True, exist_ok=True)
    warn_other_engines()
    with during or contextlib.nullcontext():
        res = workloads.run_one(workloads.RowRequest(w, uri, results, COMMON,
                                                       perf="default", warmup=warmup))
    row = dataclasses.asdict(res)
    row.update(perfstat.derive(row))
    return row


def failure_of(what: str, row: dict) -> list[str]:
    """`["<what>: <status>"]` when the row did not measure, else empty.

    The summary's medians are over the rows that measured, so a failed one is
    missing from it and nothing else names it.
    """
    status = row.get("status")
    return [] if status == workloads.Status.ok else [f"{what}: {status}"]


def exit_code(failed: list[str]) -> int:
    """1 with every failure named on stderr, 0 when there is none."""
    if failed:
        print("!! not measured, so not in the summary:\n  " + "\n  ".join(failed),
              file=sys.stderr)
    return 1 if failed else 0


def write_json(path: Path, doc) -> None:
    path.write_text(json.dumps(doc, indent=2, default=str) + "\n")


def write_summary(out: Path, doc: dict, text: str) -> None:
    """`summary.json`, `summary.txt`, and the text on stdout."""
    write_json(out / "summary.json", doc)
    (out / "summary.txt").write_text(text)
    print("\n" + text, flush=True)


def ratio(r: dict, num: str, den: str) -> float | None:
    return r[num] / r[den] if r.get(num) and r.get(den) else None


def per_q(r: dict, key: str) -> float | None:
    return ratio(r, key, "n_queries")


def median_of(rows: list[dict], f) -> float | None:
    """The median of `f` over the rows it gives a figure for."""
    vals = [v for r in rows if (v := f(r)) is not None]
    return statistics.median(vals) if vals else None


def measured_by(rows: list[dict], key) -> dict:
    """The rows that measured a rate, grouped by `key(row)`, in first-seen order."""
    by: dict = {}
    for r in rows:
        if r.get("qps"):
            by.setdefault(key(r), []).append(r)
    return by


def foreign_of(rows: list[dict]) -> list[str]:
    """Every distinct foreign-load note the rows carry, sorted."""
    return sorted({r["foreign"] for r in rows if r.get("foreign")})


def cell(v, fmt: str) -> str:
    """`v` formatted, or `-` where there is no figure: a summary table's cell."""
    return format(v, fmt) if v is not None else "-"
