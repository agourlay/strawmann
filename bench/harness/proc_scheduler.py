"""Linux thread and process scheduler counters and sampling."""
from __future__ import annotations

import contextlib
import os
import threading
import time

#: What the scheduler and the fault handler did to the engine during a row.
#:
#: Split by how trustworthy the difference is, which is not cosmetic:
#:
#:   * `cpu_user_s`, `cpu_system_s`, `minor_faults`, `major_faults` come from
#:     `/proc/<pid>/stat`, which the kernel reports for the whole thread group
#:     and which keeps an exited thread's totals. Monotonic, so the difference
#:     is exact.
#:   * `oncpu_s`, `runqueue_wait_s`, `timeslices`, the two context-switch
#:     counts and `migrations` have no thread-group form and are summed over
#:     `/proc/<pid>/task/*`. A thread that exits between two snapshots takes
#:     its counters with it, so the sum can fall and the difference is then
#:     unusable rather than merely small — the bulk index build starts and
#:     joins threads inside a single row, so this is the normal case, not an
#:     edge one. `threads` is recorded beside them so a reader can see it.
#:
#: `runqueue_wait_s` is the one worth leading with: it is time the engine was
#: runnable and not running, which is the difference between "slow" and
#: "not given a core", and no throughput number distinguishes those.
#: `blkio_delay_s` joins the exact group: it comes from the same thread-group
#: line and survives a thread exit for the same reason the CPU times do.
SCHED_FIELDS = ("cpu_user_s", "cpu_system_s", "minor_faults", "major_faults",
                "blkio_delay_s",
                "oncpu_s", "runqueue_wait_s", "timeslices",
                "ctx_switches_voluntary", "ctx_switches_involuntary",
                "migrations", "threads", "sched_coverage", "sched_sampled")

_THREAD_SUMMED = ("oncpu_s", "runqueue_wait_s", "timeslices",
                  "ctx_switches_voluntary", "ctx_switches_involuntary",
                  "migrations")

_CLK_TCK = os.sysconf("SC_CLK_TCK")


def parse_proc_stat(text: str) -> dict[str, float] | None:
    """CPU time and fault counts out of `/proc/<pid>/stat`.

    `comm` is an arbitrary string in parentheses and may itself contain spaces
    or brackets, so the fields are taken relative to the *last* `)` rather than
    by splitting the line — the usual way this parser breaks.
    """
    close = text.rfind(")")
    if close < 0:
        return None
    rest = text[close + 2:].split()
    # `rest[0]` is `state`, proc(5)'s field 3, so field N is `rest[N - 3]`:
    # minflt 10 -> 7, majflt 12 -> 9, utime 14 -> 11, stime 15 -> 12. Counting
    # from the wrong end of that arithmetic reads `session` and `tpgid`
    # instead, which is silent for minflt and gives majflt a value of -1.
    if len(rest) < 13:
        return None
    try:
        out = {"minor_faults": float(rest[7]), "major_faults": float(rest[9]),
               "cpu_user_s": int(rest[11]) / _CLK_TCK,
               "cpu_system_s": int(rest[12]) / _CLK_TCK}
    except ValueError:
        return None
    # `delayacct_blkio_ticks`, proc(5)'s field 42, is the one number in this
    # file that answers "was the engine waiting for a *disk*". `runqueue_wait_s`
    # is time runnable and not running; this is time not runnable at all,
    # blocked in the block layer, and a disk-backed engine against a
    # RAM-resident one is the comparison where the difference is the subject.
    #
    # Parsed unconditionally so this stays a pure function of its text; whether
    # the kernel is *collecting* it is a property of the host and is applied by
    # `sched_counters`. A kernel with `task_delayacct=0` reports the field as a
    # permanent zero, which is the shape this module exists to refuse.
    if len(rest) >= 40:
        with contextlib.suppress(ValueError):
            out["blkio_delay_s"] = int(rest[39]) / _CLK_TCK
    return out


def parse_schedstat(text: str) -> dict[str, float] | None:
    """`/proc/<pid>/task/<tid>/schedstat`: on-cpu ns, runqueue-wait ns, slices."""
    parts = text.split()
    if len(parts) < 3:
        return None
    try:
        return {"oncpu_s": int(parts[0]) / 1e9,
                "runqueue_wait_s": int(parts[1]) / 1e9,
                "timeslices": float(parts[2])}
    except ValueError:
        return None


#: Whether the kernel is collecting delay accounting, read once. `None` until
#: the first ask; the sysctl does not change under a run.
_DELAYACCT: bool | None = None


def delayacct_on() -> bool:
    """Whether `delayacct_blkio_ticks` is being maintained at all.

    `kernel.task_delayacct` defaults to 0 on most distributions, and a task
    started while it is off reports the field as a permanent zero. Zero is
    exactly what "this engine never waited for the disk" looks like, so the
    distinction has to be drawn here or the strongest claim in the storage
    section — that the RAM-resident engine never blocks on a device — would be
    manufactured by a sysctl rather than measured.

    `bench/setup.py apply` turns it on; `check_delayacct` reports it.
    """
    global _DELAYACCT
    if _DELAYACCT is None:
        v = _read("/proc/sys/kernel/task_delayacct")
        # Absent on a kernel built without CONFIG_TASK_DELAY_ACCT, where the
        # field is present in /proc/<pid>/stat and always zero.
        _DELAYACCT = (v or "0").strip() == "1"
    return _DELAYACCT


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def thread_counters(pid: int) -> dict[str, dict[str, float]]:
    """Per-thread scheduler counters, keyed by tid, at this instant.

    The per-tid split `sched_counters` immediately sums away. Kept separate
    here because a sum taken once at the end cannot see a thread that has
    already exited, and that is the whole difficulty — see `SchedSampler`.
    """
    out: dict[str, dict[str, float]] = {}
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return out
    for tid in tids:
        t = f"/proc/{pid}/task/{tid}"
        got: dict[str, float] = {}
        if (sc := _read(f"{t}/schedstat")) and (p := parse_schedstat(sc)):
            got.update(p)
        if sd := _read(f"{t}/sched"):
            for row in sd.splitlines():
                if row.startswith("se.nr_migrations"):
                    with contextlib.suppress(IndexError, ValueError):
                        got["migrations"] = float(int(row.split(":")[1]))
                    break
        # The two context-switch counters live in `status`, not `schedstat`.
        # The sampler's whole purpose is to bank the thread-summed counters
        # before a thread exits, and `_THREAD_SUMMED` names these two; a
        # sampler that did not read them left them to the end-of-row
        # subtraction, published unsuppressed on every sampled row.
        if st := _read(f"{t}/status"):
            for line, key in (("voluntary_ctxt_switches:", "ctx_switches_voluntary"),
                              ("nonvoluntary_ctxt_switches:", "ctx_switches_involuntary")):
                for row in st.splitlines():
                    if row.startswith(line):
                        with contextlib.suppress(IndexError, ValueError):
                            got[key] = float(int(row.split()[1]))
                        break
        if got:
            out[tid] = got
    return out


class SchedSampler:
    """Per-thread scheduler counters banked *while* the row runs.

    `sched_counters` sums over the threads alive when it is called, while
    `/proc/<pid>/stat` keeps the time of threads that have exited — so the two
    halves of `sched_coverage` disagree exactly when an engine retires threads
    mid-row. Qdrant's W3 on dbpedia-openai-1m measured 0.106, meaning 89% of its
    CPU belonged to threads gone by the end; strawmANN, whose workers live for the
    process, reads ~1.0 (findings 41).

    This banks each tid's first and last observation as it goes. A tid seen in the
    first poll contributes `last - first`; one appearing later contributes `last`,
    since its counters started at zero. The undercount is bounded by what a new
    thread did before its first poll.

    The cost is `open`s — measured, not argued: ~`threads x 45 us` per poll, so at
    the 250 ms default 0.2% of a core for strawmANN's 9 threads and 1.4% for
    Qdrant's 37-70. Cheap enough to default on, against the perf sidecar's 4.25%.
    Charged to the client side too: `workloads.py` runs under `taskset`, so the
    sampler competes with bfb, not the engine — which puts the open-loop rows
    (findings 15) at 1.4% of one of four client cores. `overhead_s` and `polls`
    are kept per sampler so the figure can be re-taken rather than trusted.
    """

    def __init__(self, pid: int, interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self._first: dict[str, dict[str, float]] = {}
        self._last: dict[str, dict[str, float]] = {}
        self._new: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # `stop` polls once more after joining, and the join has a timeout, so
        # the two can in principle be inside `_poll` at once. The window is
        # tiny -- a poll is `threads x 45 us` against a join budget of four
        # intervals -- and the cost of losing the race is a double-counted or
        # dropped delta on one thread, not a crash. Cheap to close, so closed.
        self._lock = threading.Lock()
        self.polls = 0
        self.overhead_s = 0.0
        self._started = False

    def _poll(self) -> None:
        t0 = time.monotonic()
        counters = thread_counters(self.pid)
        with self._lock:
            self._bank(counters)
        self.polls += 1
        self.overhead_s += time.monotonic() - t0

    def _bank(self, counters: dict[str, dict[str, float]]) -> None:
        for tid, got in counters.items():
            if tid not in self._first:
                self._first[tid] = got
                if self._started:
                    # Created after the row began: its counters started at zero,
                    # so the whole of `last` is this row's.
                    self._new.add(tid)
            self._last[tid] = got

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._poll()

    def start(self) -> SchedSampler:
        self._poll()          # the baseline, before anything is marked new
        self._started = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="sched-sampler")
        self._thread.start()
        return self

    def stop(self) -> dict[str, float]:
        """Summed per-thread deltas over every tid ever seen."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s * 4)
        self._poll()          # catch whatever happened since the last tick
        sums: dict[str, float] = {}
        with self._lock:
            first, last_seen = dict(self._first), dict(self._last)
        for tid, last in last_seen.items():
            base = {} if tid in self._new else first.get(tid, {})
            for k, v in last.items():
                sums[k] = sums.get(k, 0.0) + (v - base.get(k, 0.0))
        return sums


def cpu_seconds(pid: int) -> float | None:
    """The engine's total CPU so far, threads included, or None if it is gone.

    The thread-group line, so it keeps the time of threads that have already
    exited — which is the point: background work that finishes is exactly what
    this is used to wait for.
    """
    stat = _read(f"/proc/{pid}/stat")
    if stat is None:
        return None
    got = parse_proc_stat(stat)
    if not got:
        return None
    return (got.get("cpu_user_s") or 0.0) + (got.get("cpu_system_s") or 0.0)


def sched_counters(pid: int) -> dict[str, float | None] | None:
    """Scheduler and fault counters for the whole engine, threads included.

    Free in the sense that matters here: no root, no eBPF, no probe on a hot
    path — just files the kernel already keeps. Reading them costs a few dozen
    `open`s per snapshot, twice per row, which is not measurable against a row
    that runs for seconds.
    """
    stat = _read(f"/proc/{pid}/stat")
    if stat is None:
        return None
    out: dict[str, float | None] = dict.fromkeys(SCHED_FIELDS)
    base = parse_proc_stat(stat)
    if base:
        out.update(base)
    # Off means "not collected", not "no delay". See `delayacct_on`.
    if not delayacct_on():
        out["blkio_delay_s"] = None

    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return out
    out["threads"] = float(len(tids))

    sums: dict[str, float] = {}
    seen: set[str] = set()
    for tid in tids:
        t = f"/proc/{pid}/task/{tid}"
        if (s := _read(f"{t}/schedstat")) and (p := parse_schedstat(s)):
            for k, v in p.items():
                sums[k] = sums.get(k, 0.0) + v
                seen.add(k)
        if st := _read(f"{t}/status"):
            for line, key in (("voluntary_ctxt_switches:", "ctx_switches_voluntary"),
                              ("nonvoluntary_ctxt_switches:", "ctx_switches_involuntary")):
                for row in st.splitlines():
                    # `nonvoluntary_` ends with the same text as `voluntary_`,
                    # so the prefix has to be anchored or every nonvoluntary
                    # count lands in both fields.
                    if row.startswith(line):
                        try:
                            sums[key] = sums.get(key, 0.0) + int(row.split()[1])
                            seen.add(key)
                        except (IndexError, ValueError):
                            pass
                        break
        if sc := _read(f"{t}/sched"):
            for row in sc.splitlines():
                if row.startswith("se.nr_migrations"):
                    try:
                        sums["migrations"] = sums.get("migrations", 0.0) + int(row.split(":")[1])
                        seen.add("migrations")
                    except (IndexError, ValueError):
                        pass
                    break
    # A counter no thread reported is absent (the kernel lacks CONFIG_SCHEDSTATS
    # or CONFIG_SCHED_DEBUG), which is not the same as measuring zero.
    for k in seen:
        out[k] = sums[k]
    return out
