#!/usr/bin/env python3
"""What an engine costs in storage and I/O, read from /proc and cgroup v2.

§4's table measures throughput and §7.1 measures the environment; neither says
anything about what the engine *stores* or how much I/O it does to serve a row.
For a comparison whose whole subject is a memory-resident engine against a
disk-backed one, that is a strange omission: strawmann's speed is partly bought
by never touching a block device, and a table of queries per second cannot show
the price.

What is measured, and the axes it is deliberately split across:

  * **storage on disk**, bytes under the engine's storage directory.
  * **peak RSS**, because a RAM-resident engine and a disk-backed one trade
    these two against each other, and reporting either alone favours one of
    them by construction.
  * **disk operations and disk bytes** per workload row, at the block layer.
  * **syscall counts**, kept separate from the above and never presented as
    "I/O operations".

## Three counters that look alike and are not

The last point is not pedantry, it is the trap this module exists to avoid.
`/proc/<pid>/io`'s `syscr`/`syscw` count read and write syscalls on *every*
descriptor, sockets included. Measured here, 5,000 queries against strawmann
produced 24,995 `syscr` and **zero** bytes at the block layer: that column is
the network, and putting it next to a disk-backed engine's block-layer count
under a heading like "I/O ops" would compare the two engines' *sockets against
one engine's disk*. §4.1 already caught this shape once, reading bfb's `rps`
where `qps` was meant.

So:

  `syscall_reads` / `syscall_writes`   all descriptors, mostly network
  `disk_read_ops` / `disk_write_ops`   block-layer requests
  `disk_read_bytes` / `disk_write_bytes`   block-layer bytes

Only the last two rows are available from both interfaces, which is why they
are the ones a comparison should lead with.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from proc_scheduler import (  # noqa: F401 (public facade)
    _CLK_TCK,
    _THREAD_SUMMED,
    SCHED_FIELDS,
    SchedSampler,
    _read,
    cpu_seconds,
    delayacct_on,
    parse_proc_stat,
    parse_schedstat,
    sched_counters,
    thread_counters,
)


class IoSource(StrEnum):
    """Which interface a row's I/O counters came from.

    Not decoration: `proc` counts syscalls and block-layer *bytes*, `cgroup`
    counts block-layer *operations* and bytes, and a comparison that mixes them
    is a units error. The value is carried into every result row, so it is a
    closed set rather than a string spelled out in three files.
    """

    #: `/proc/<pid>/io`. Owner-only.
    proc = "proc"
    #: cgroup v2 `io.stat`. World-readable where the io controller is enabled.
    cgroup = "cgroup"
    #: Both, each filling what the other cannot supply.
    both = "proc+cgroup"
    #: Neither could be read.
    none = ""


#: The engine processes a run may legitimately find. Prefixes, because Linux
#: truncates `comm` to 15 characters and the ISA arms are `strawmann-avx5`.
ENGINE_PREFIXES = ("strawmann", "qdrant")


def engine_processes() -> list[tuple[int, str]]:
    """Every running engine process, as `(pid, comm)`.

    More than one means two engines are up at once, which §7.1 forbids for a
    measurement: they share the page cache and the memory bus. The caller
    reports that rather than picking one.
    """
    return [(pid, comm) for pid, comm in processes()
            if any(comm.startswith(p) for p in ENGINE_PREFIXES)]


#: Compilers and linkers: a build started in another session mid-run is
#: foreign load the gate counts and memory pressure `systemd-oomd` acts on.
#: A daytime W9 experiment measured under 5 cores of `rustc`/`clippy-driver`
#: from a parallel session, and its engine was then oom-killed at 7.6 GB.
BUILDER_COMMS = ("cargo", "rustc", "clippy-driver", "cc1", "cc1plus", "ld", "ld.lld",
                 "mold", "zig")


def processes() -> list[tuple[int, str]]:
    """Every process, as `(pid, comm)`."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            found.append((int(entry.name), (entry / "comm").read_text().strip()))
        except OSError:
            continue  # exited between listing and reading
    return sorted(found)


def builders_alive(procs: list[tuple[int, str]] | None = None) -> list[str]:
    """Running compilers and linkers, counted by name: `["rustc x3", "cargo"]`.

    Named for the operator, not acted on: they are the user's.
    """
    counts: dict[str, int] = {}
    for _, comm in (processes() if procs is None else procs):
        if comm in BUILDER_COMMS:
            counts[comm] = counts.get(comm, 0) + 1
    return [f"{c} x{n}" if n > 1 else c for c, n in sorted(counts.items())]


def _proc_io(pid: int) -> dict[str, int] | None:
    """`/proc/<pid>/io`. Owner-only, so this fails for a container as root."""
    try:
        text = Path(f"/proc/{pid}/io").read_text()
    except OSError:
        return None
    f = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        try:
            f[k.strip()] = int(v)
        except ValueError:
            continue
    if "syscr" not in f:
        return None
    return {
        # `syscr`/`syscw` count read and write syscalls on *every* descriptor,
        # sockets included. On a search row they are almost entirely network:
        # 5,000 queries against strawmann measured 24,995 reads and zero bytes
        # at the block layer. Reporting them as "I/O operations" next to a
        # disk-backed engine's block-layer count would be a units error of the
        # same family as reading `rps` for `qps`.
        "syscall_reads": f.get("syscr", 0),
        "syscall_writes": f.get("syscw", 0),
        # These two are the block layer, and they are the ones that compare.
        "disk_read_bytes": f.get("read_bytes", 0),
        "disk_write_bytes": f.get("write_bytes", 0),
    }


def parse_io_stat(text: str) -> dict[str, int] | None:
    """cgroup v2 `io.stat`, summed over devices.

    One line per device, `major:minor key=value ...`. Summing over devices is
    right here: a container's storage volume and its image layers can sit on
    different block devices, and the question is what the engine did in total.

    An *empty* file is zero, not unmeasured, and the difference cost a published
    figure: a scope the harness has just created lists no device until its first
    block I/O completes, so W0-upload's first pass returned `None` for
    `disk_read_ops` and `disk_write_ops` while its byte counters were present,
    and `aggregate` then refused the median with "measured in 2 of 3 passes".
    The very next row in that pass read 0 and 987. A file with content that
    parses to nothing is still unmeasured: that is a format this does not
    understand, and guessing zero there would turn a parser failure into a
    measurement.
    """
    total = {"disk_read_ops": 0, "disk_write_ops": 0,
             "disk_read_bytes": 0, "disk_write_bytes": 0}
    key = {"rios": "disk_read_ops", "wios": "disk_write_ops",
           "rbytes": "disk_read_bytes", "wbytes": "disk_write_bytes"}
    seen = False
    for line in text.splitlines():
        for field in line.split()[1:]:
            k, _, v = field.partition("=")
            if k in key:
                try:
                    total[key[k]] += int(v)
                    seen = True
                except ValueError:
                    pass
    if seen:
        return total
    return total if not text.strip() else None


def _cgroup_io(pid: int) -> dict[str, int] | None:
    """The process's own cgroup `io.stat`.

    The fallback for a process whose `/proc/<pid>/io` we may not read. Counts
    block-layer requests, not syscalls, which is why the caller keeps the
    source alongside the numbers.

    Deliberately does *not* walk up to a parent cgroup when the leaf has no
    `io.stat`, which is the common case for a user session scope: the parent's
    counters include everything else on the machine, so reporting them as the
    engine's would turn "we could not measure this" into a large, specific,
    wrong number. Unmeasured is reported as unmeasured.
    """
    d = cgroup_dir(pid)
    if d is None:
        return None
    try:
        text = (d / "io.stat").read_text()
    except OSError:
        return None
    return parse_io_stat(text)


def cgroup_dir(pid: int) -> Path | None:
    """The unified (v2) cgroup directory `pid` lives in, or None.

    Only the `0::` line, which is v2's. A hybrid host also lists v1 controllers
    with their own paths, and joining a v1 path onto `/sys/fs/cgroup` produces a
    directory that either does not exist or belongs to a different hierarchy.
    """
    try:
        rel = ""
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            parts = line.split(":")
            if len(parts) == 3 and parts[0] == "0":
                rel = parts[2].strip()
    except OSError:
        return None
    if not rel:
        return None
    d = Path("/sys/fs/cgroup") / rel.lstrip("/")
    return d if d.is_dir() else None


def cgroup_holds_only(pid: int, d: Path,
                      ancestors_of: Callable[[int], set[int]] | None = None) -> bool:
    """Whether `d` contains the engine's own process tree and nothing else.

    The gate on every pressure figure. A container gets a scope of its own, so
    its `io.pressure` is the engine's; strawmann started from a shell lands in
    the user session's scope, alongside the harness, bfb and the editor, and
    differencing that measures the desktop.

    Ancestors count as the engine — a container whose entrypoint is a script
    leaves that script alive as the engine's parent, and rejecting it cost the
    containerised arm its pressure columns. A sibling is still foreign, which
    is what keeps the user-session case refused.

    Takes `ancestors_of` so the shapes can be tested without building a fake
    `/proc`.
    """
    up = ancestors_of or ancestors
    try:
        pids = [int(x) for x in (d / "cgroup.procs").read_text().split()]
    except (OSError, ValueError):
        return False
    if not pids:
        return False
    mine = up(pid)                 # the engine and everything above it
    return all(other in mine or pid in up(other) for other in pids)


def parse_pressure(text: str) -> dict[str, float] | None:
    """`some` and `full` totals out of one `*.pressure` file, in seconds.

    `avg10`/`avg60`/`avg300` are dropped rather than recorded. They are
    decaying averages over the last ten seconds to five minutes, and a row is a
    window with two ends: only `total=` (microseconds, monotonic) can be
    differenced across one. A ten-second average sampled at the end of a
    forty-second row describes its last quarter and reads like a property of
    the whole.
    """
    out: dict[str, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] not in ("some", "full"):
            continue
        for field in parts[1:]:
            k, _, v = field.partition("=")
            if k != "total":
                continue
            with contextlib.suppress(ValueError):
                out[parts[0]] = int(v) / 1e6
    return out or None


def pressure_counters(pid: int) -> tuple[dict[str, float | None], str]:
    """Cumulative PSI stall time for the engine's cgroup, and whose it is.

    The second element is the scope: `engine` when the cgroup holds this
    process and nothing else, `shared` when it holds other processes too, and
    empty when the host has no PSI (a kernel without `CONFIG_PSI`, or one
    booted `psi=0`). Only `engine` carries numbers; `shared` is recorded so the
    report can say *why* the column is blank rather than leaving a reader to
    guess that the kernel lacks the feature.
    """
    out: dict[str, float | None] = dict.fromkeys(PSI_FIELDS)
    d = cgroup_dir(pid)
    if d is None:
        return out, ""
    if not cgroup_holds_only(pid, d):
        return out, "shared"
    found = False
    for res, prefix in (("cpu", "psi_cpu"), ("io", "psi_io"), ("memory", "psi_mem")):
        text = _read(str(d / f"{res}.pressure"))
        if not text:
            continue
        parsed = parse_pressure(text)
        if not parsed:
            continue
        for kind in ("some", "full"):
            if kind in parsed:
                out[f"{prefix}_{kind}_s"] = parsed[kind]
                found = True
    return out, ("engine" if found else "")


#: Every field a row can carry, so a missing source leaves an explicit None
#: rather than an absent key that later reads as zero.
IO_FIELDS = ("syscall_reads", "syscall_writes",
             "disk_read_ops", "disk_write_ops",
             "disk_read_bytes", "disk_write_bytes")

def io_total(rows: list[dict], key: str) -> int | None:
    """`key` summed over `rows`, or None when the sum would be a part of the run.

    A row that measured I/O at all and lacks `key` while another row has it
    makes the total unknown. An upgrade re-executed systemd during h-and-m
    1112 and took the cgroup counts away from pass 3 on: 8 of 55 rows kept
    `disk_write_ops`, and their 950 was published as the run's total against
    69,745 three nights before. A field no row has stays None, as before.
    """
    measured = [r for r in rows
                if r.get("io_source") or any(r.get(f) is not None for f in IO_FIELDS)]
    have = [r[key] for r in measured if r.get(key) is not None]
    return sum(have) if have and len(have) == len(measured) else None


#: Fields a row carries only when a concurrent writer ran during it (W11,
#: W11-steady). Their presence is what marks a row as mutating, which no single
#: field does reliably: `background_pps` is absent when bfb's upload stats are.
MUTATING_KEYS = ("background_pps", "background_s", "overlap_s")


def is_mutating(row) -> bool:
    """Did a concurrent writer run during this row?"""
    return any(row.get(k) is not None for k in MUTATING_KEYS)


def settled_rows(rows: list) -> list:
    """The rows an end-state level may be read from: those with no writer.

    `storage on disk` is a level, and a level is the last row that saw one. The
    last row of a run is W11, which appends 200,000 points, and Qdrant's
    optimiser rewrites segments while it does: its storage moves 4.03 GiB to
    10.11 GiB inside that row and the sample lands wherever the rewrite happens
    to be. The same row read 3.47 GiB on a single-pass run of the same binary
    three hours earlier, and the published `rel-0908` page says 10.7 GiB, a 3x
    spread in a cell a reader takes for a property of the format (findings 53).

    Excluding the mutating rows gives the footprint of the settled corpus,
    which is what the cell is read as, and it reproduces: 3.47 GiB on both of
    those runs. A peak is different and is not filtered here, because a peak
    during a rewrite is still a peak the engine reached.

    Falls back to every row when a run is *all* mutating rows, so a caller
    never gets an empty list and a partial run still reports something.
    """
    kept = [r for r in rows if not is_mutating(r)]
    return kept or list(rows)


#: Pressure-stall time for the engine's own cgroup, in seconds, split the way
#: the kernel splits it: `some` is "at least one task was stalled on this
#: resource", `full` is "every runnable task was". `full` is the one that costs
#: throughput; `some` is the one that appears first.
#:
#: This is the only interface here that measures *memory* and *I/O* stalls
#: directly rather than by proxy, and the only one that works identically for a
#: containerised engine and a native one — both have a cgroup, and neither has
#: to be readable by us for it to be counted.
#:
#: `full` means different things at different scopes, and the difference is
#: worth stating because it inverts the obvious reading. At the system root
#: (`/proc/pressure/cpu`) the kernel defines CPU `full` as zero by construction
#: — there is always something runnable somewhere — so a root reading of zero
#: says nothing. Inside a cgroup it is a real measurement: every task *in that
#: cgroup* stalled, which for an engine with the machine to itself is exactly
#: the quantity wanted. These are read from the engine's own cgroup, so `full`
#: is the meaningful one; measured on this host, a single-threaded moment gives
#: `some` and `full` the same total, which is correct rather than a parse bug.
PSI_FIELDS = ("psi_cpu_some_s", "psi_cpu_full_s",
              "psi_io_some_s", "psi_io_full_s",
              "psi_mem_some_s", "psi_mem_full_s")

#: Resident bytes split by what backs them, as levels rather than differences.
#: Peak RSS says how much the engine held; this says whether it was its own
#: allocation (`anon`) or the page cache under an mmap (`file`), which is the
#: whole difference between a RAM-resident engine and a disk-backed one holding
#: the same total.
RSS_FIELDS = ("rss_anon_bytes", "rss_file_bytes", "rss_shmem_bytes")

#: Below this, the thread-summed counters are suppressed rather than reported.
#: A dropped thread does not make its counter negative, it makes it *small*,
#: which is the dangerous shape: an index-build row measured 12.98 s of CPU and
#: 0.076 s of on-cpu time, because the bulk-build threads did the work and then
#: exited, and the surviving thread count was identical either side. Nothing in
#: the counters themselves says so.
_COVERAGE_MIN = 0.95
#: Below this much CPU in a row, `sched_coverage` is not computed at all: CPU
#: time is quantised to 10 ms ticks, so an idle row divides by noise.
_COVERAGE_FLOOR_S = 0.1

def io_counters(pid: int) -> tuple[dict[str, int | None], IoSource]:
    """Cumulative I/O for `pid`, taking each field from whichever source has it.

    Both interfaces are consulted because neither is complete: `/proc/<pid>/io`
    gives syscall counts and block-layer *bytes* but no operation count, and is
    readable only by the owner, so a root container is opaque to it; cgroup v2
    `io.stat` gives operations and bytes and is world-readable, but exists only
    where the io controller is enabled, which a plain user session usually lacks.

    So one run can end up with disk *ops* for the containerised engine and only
    disk *bytes* for the local one. That asymmetry is reported, not smoothed over:
    the alternative quotes syscall counts for one engine beside block-layer counts
    for the other and looks like one measurement.
    """
    out: dict[str, int | None] = dict.fromkeys(IO_FIELDS)
    sources = []

    p = _proc_io(pid)
    if p is not None:
        out.update(p)
        sources.append("proc")

    # The same gate PSI applies: a leaf scope that also holds the harness, bfb
    # and the operator's editor reports their block I/O as the engine's, and
    # `io.stat` used to be read from it without asking.
    d = cgroup_dir(pid)
    c = _cgroup_io(pid) if d is not None and cgroup_holds_only(pid, d) else None
    if c is not None:
        out["disk_read_ops"] = c["disk_read_ops"]
        out["disk_write_ops"] = c["disk_write_ops"]
        # cgroup byte counts only fill in what /proc could not supply, so a run
        # that has both does not report one engine's bytes from two interfaces.
        if out["disk_read_bytes"] is None:
            out["disk_read_bytes"] = c["disk_read_bytes"]
            out["disk_write_bytes"] = c["disk_write_bytes"]
        sources.append("cgroup")

    if not sources:
        return dict.fromkeys(IO_FIELDS), IoSource.none
    return out, IoSource("+".join(sources))


def rss_peak_bytes(pid: int) -> int | None:
    """`VmHWM`, the peak resident set since the process started.

    Peak rather than current, because the interesting number for a memory
    resident engine is the high-water mark: a table quoting RSS sampled between
    two rows would report whatever the allocator happened to be holding.
    """
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def rss_split(pid: int) -> dict[str, int | None]:
    """Resident bytes by what backs them, from `/proc/<pid>/status`.

    Anonymous memory is the engine's own allocation; file-backed is page cache
    it has mapped. The split is the difference between two engines that hold
    the same total: one that read its index into memory it owns, and one that
    mapped a file and let the kernel decide what stays.

    From `status` rather than `smaps_rollup`, which also reports
    `AnonHugePages` and would answer §5.5's hugepage question directly.
    `smaps_rollup` walks the process's page tables under `mmap_lock` to produce
    that answer, and this is read twice per row against an engine holding tens
    of gigabytes. A measurement that perturbs the engine to describe it is the
    wrong trade here; the THP question belongs to a diagnostic run.
    """
    return _kb_fields(_read(f"/proc/{pid}/status"), RSS_FIELDS,
                      {"RssAnon:": "rss_anon_bytes", "RssFile:": "rss_file_bytes",
                       "RssShmem:": "rss_shmem_bytes"})


def _kb_fields(text: str | None, fields: tuple[str, ...],
               keys: dict[str, str]) -> dict[str, int | None]:
    """`/proc`'s "Key:  N kB" lines named in `keys`, as bytes under their field.

    Every field in `fields` is present, None where `text` is None or the line
    is missing or does not parse.
    """
    out: dict[str, int | None] = dict.fromkeys(fields)
    if text is None:
        return out
    for line in text.splitlines():
        head = line.split(":")[0] + ":"
        if head in keys:
            with contextlib.suppress(IndexError, ValueError):
                out[keys[head]] = int(line.split()[1]) * 1024
    return out


#: `huge_pages`' fields: resident memory mapped by 2 MiB pages, anonymous and
#: file-backed.
HUGE_FIELDS = ("anon_huge_bytes", "file_pmd_bytes")


def huge_pages(pid: int | None) -> dict[str, int | None]:
    """`AnonHugePages` and `FilePmdMapped` from `/proc/<pid>/smaps_rollup`.

    The walk `rss_split` avoids, so it is read once per row, *after* the row's
    closing snapshot, when nothing is being measured. findings 62: strawmANN's
    third pass reads 6 to 7% slower on every W10 point on dbpedia, two nights
    running, with W3 and W4 on the same collection flat, and whether that
    pass's arenas are mapped by smaller pages is one reading away.
    """
    return _kb_fields(_read(f"/proc/{pid}/smaps_rollup") if pid else None, HUGE_FIELDS,
                      {"AnonHugePages:": "anon_huge_bytes",
                       "FilePmdMapped:": "file_pmd_bytes"})


#: `memory_state`'s fields: the host's free memory and swap, and the engine's
#: swapped-out bytes, after the row.
#: `/proc/vmstat`'s reclaim counters, host-wide, as page counts.
VMSTAT_KEYS = {"pswpout": "vm_pswpout", "pgsteal_kswapd": "vm_pgsteal_kswapd",
               "pgsteal_direct": "vm_pgsteal_direct",
               "workingset_refault_file": "vm_refault_file"}
#: The engine's own cgroup `memory.stat`: reclaim of its pages alone.
CGROUP_MEMORY_KEYS = {"pgsteal": "engine_cg_pgsteal",
                      "workingset_refault_file": "engine_cg_refault_file"}
MEMORY_FIELDS = ("mem_available_bytes", "swap_used_bytes", "engine_swap_bytes",
                 *VMSTAT_KEYS.values(), *CGROUP_MEMORY_KEYS.values())


def _counters(text: str | None, keys: dict[str, str]) -> dict[str, int | None]:
    """`name value` lines (`/proc/vmstat`, `memory.stat`) named in `keys`."""
    out: dict[str, int | None] = dict.fromkeys(keys.values())
    for line in (text or "").splitlines():
        name, _, value = line.partition(" ")
        if name in keys:
            with contextlib.suppress(ValueError):
                out[keys[name]] = int(value)
    return out


def memory_state(pid: int | None) -> dict[str, int | None]:
    """How much memory the host had and the engine had swapped, after a row.

    findings 62 and 3: strawmANN's first pass of a night ran dbpedia's W10
    and W11-steady 5 to 9% faster at the same instructions per query, the one
    pass that started under memory pressure (about 10 GB less file RSS, the
    only major faults), and nothing in the row said what the host's memory
    was. `/proc/meminfo` and the engine's `VmSwap`, both cheap reads.
    """
    out: dict[str, int | None] = dict.fromkeys(MEMORY_FIELDS)
    info = _read("/proc/meminfo")
    if info is not None:
        kib = {}
        for line in info.splitlines():
            name, _, rest = line.partition(":")
            with contextlib.suppress(IndexError, ValueError):
                kib[name] = int(rest.split()[0])
        if "MemAvailable" in kib:
            out["mem_available_bytes"] = kib["MemAvailable"] * 1024
        if "SwapTotal" in kib and "SwapFree" in kib:
            out["swap_used_bytes"] = (kib["SwapTotal"] - kib["SwapFree"]) * 1024
    out.update(_kb_fields(_read(f"/proc/{pid}/status") if pid else None,
                          ("engine_swap_bytes",), {"VmSwap:": "engine_swap_bytes"}))
    # Cumulative counters, not deltas: h-and-m 1116's pass 1 lost 186 MiB of
    # the engine's file pages between W2 and W3, outside any row. Two rows'
    # counters bracket the gap between them too, and say whether kswapd or a
    # direct reclaim took the pages, host-wide or from the engine's cgroup.
    out.update(_counters(_read("/proc/vmstat"), VMSTAT_KEYS))
    cg = cgroup_dir(pid) if pid else None
    out.update(_counters(_read(str(cg / "memory.stat")) if cg else None, CGROUP_MEMORY_KEYS))
    return out


def dir_bytes(path: str | os.PathLike) -> int | None:
    """Bytes on disk under `path`, following no symlinks out of it.

    `st_blocks`, not `st_size`: qdrant's segments are ordinary files but a
    sparse or preallocated one would make apparent size a fiction, and the
    question here is what the device actually holds.
    """
    root = Path(path)
    if not root.exists():
        return None
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_blocks * 512
            except OSError:
                continue  # compaction can delete a segment mid-walk
    return total


def ancestors(pid: int) -> set[int]:
    """`pid` and every process above it, up to init.

    Docker reports a container's `State.Pid`, which is PID 1 *inside* the
    container. The process that shows up in the host's `/proc` as `qdrant` is
    that process's child, so matching the two directly finds nothing: measured
    on this host, `State.Pid` 349653 against a visible engine at 349761. Every
    storage figure for the containerised engine read "unknown" because of it,
    which is honest and useless.
    """
    out: set[int] = set()
    cur = pid
    for _ in range(64):  # a cycle is impossible, a bound is still cheap
        if cur <= 0 or cur in out:
            break
        out.add(cur)
        try:
            text = Path(f"/proc/{cur}/status").read_text()
        except OSError:
            break
        ppid = None
        for line in text.splitlines():
            if line.startswith("PPid:"):
                ppid = int(line.split()[1])
                break
        if ppid is None:
            break
        cur = ppid
    return out


def docker_storage_for(pid: int) -> str | None:
    """The host path a container's storage volume is bind-mounted from.

    Qdrant's data lives inside the container, which we cannot walk without
    root; the bind mount's host side we can. `docs/comparison-sift1m.md` §4b records
    why this matters: an earlier run put that volume on tmpfs and measured a
    disk-backed engine on a RAM disk.
    """
    try:
        ids = subprocess.run(["docker", "ps", "-q"], capture_output=True,
                             text=True, timeout=10)
        if ids.returncode != 0:
            return None
        for cid in ids.stdout.split():
            out = subprocess.run(
                ["docker", "inspect", "-f",
                 "{{.State.Pid}}|{{range .Mounts}}{{.Source}}>{{.Destination}} {{end}}",
                 cid],
                capture_output=True, text=True, timeout=10)
            if out.returncode != 0 or "|" not in out.stdout:
                continue
            cpid, _, mounts = out.stdout.strip().partition("|")
            if not cpid.strip().isdigit() or int(cpid) not in ancestors(pid):
                continue
            for m in mounts.split():
                src, _, dst = m.partition(">")
                if "storage" in dst or "qdrant" in dst:
                    return src
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def data_dir_of(pid: int) -> str | None:
    """The `--data-dir` the engine was actually started with, from its cmdline.

    strawmANN in `cached` or `cold` maps its arenas from a directory given on the
    command line, and nothing told the harness where — `--storage` and
    `$STORAGE_DIR` exist for it and `fullrun.py` sets neither for that arm, so the
    storage section read `unknown` on one side and `8.0 GiB` on the other. The
    engine knows: it is on its own cmdline, which this module already opens.

    Both spellings, because both work: `--data-dir /path` and `--data-dir=/path`.
    """
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = f.read().decode("utf-8", "replace").split("\0")
    except OSError:
        return None
    for i, a in enumerate(argv):
        if a == "--data-dir" and i + 1 < len(argv) and argv[i + 1]:
            return argv[i + 1]
        if a.startswith("--data-dir="):
            return a.split("=", 1)[1] or None
    return None


def storage_path_for(pid: int, comm: str, override: str | None) -> str | None:
    """Where this engine's bytes live, or None if that is not known.

    None is reported as "unknown" rather than as 0. An engine that stores
    nothing and an engine whose directory we failed to find both write zero
    into a table otherwise, and the difference between them is the entire
    subject of the comparison.
    """
    if override:
        return override
    env = os.environ.get("STORAGE_DIR")
    if env:
        return env
    if comm.startswith("qdrant"):
        return docker_storage_for(pid)
    # strawmANN's own `--data-dir`, which is the answer whenever it has one.
    return data_dir_of(pid)


def store_bytes_for(pid: int, comm: str, path: str | None) -> int | None:
    """Bytes on disk, distinguishing "nothing to measure" from "not measured".

    `storage_bytes` read `unknown` for strawmANN on every run, in the one row whose
    whole point is a RAM-resident engine against a disk-backed one. The gap was
    wrong: started with no `--data-dir` there is no store, and its size is 0.

    Proven from the engine's cmdline rather than assumed — an engine that *was*
    given a `--data-dir` the harness cannot locate is genuinely unmeasured and
    still reports None, because "could not look" and "nothing there" are different
    claims and only one is a result.
    """
    if path is not None:
        return dir_bytes(path)
    if comm.startswith("qdrant"):
        return None                      # containerised; the bind mount is the store
    # No path resolved. `data_dir_of` is the same parse `storage_path_for` just
    # made, so reaching here with a data dir on the command line means the flag
    # is there and its value is not usable — unmeasured, not zero. And a
    # command line that could not be read at all is "could not look", which is
    # not "nothing there" either.
    if _read(f"/proc/{pid}/cmdline") is None:
        return None
    return None if data_dir_of(pid) is not None else 0


@dataclass(frozen=True)
class Snapshot:
    """What is true of the engine at one instant.

    A dataclass rather than a dict because three consumers read these fields by
    name, and a mistyped key in a dict is a silently missing figure rather than
    an error. The JSON that reaches `rows.json` stays flat: it is an artifact
    with four readers and runs already on disk, so its shape is a contract even
    where the code's is not.
    """

    pid: int
    comm: str
    engines_running: int
    io: dict[str, int | None] | None
    io_source: IoSource
    rss_peak_bytes: int | None
    storage_path: str | None
    storage_bytes: int | None
    #: `sched_counters`, or None where /proc could not be read. Optional with a
    #: default so a `Snapshot(...)` built positionally in a test keeps working.
    sched: dict[str, float | None] | None = None
    #: `pressure_counters`, and the scope its numbers describe. Defaulted for
    #: the same reason as `sched`.
    psi: dict[str, float | None] | None = None
    psi_scope: str = ""
    #: `rss_split`: levels, like `rss_peak_bytes` beside them.
    rss: dict[str, int | None] | None = None

    @property
    def measured(self) -> bool:
        return self.io is not None


def snapshot(override: str | None = None) -> Snapshot | None:
    """Everything measurable about the engine right now.

    `None` when no engine is running, which is not an error: `workloads.py run`
    probes before the rows and says so ("engine: no strawmann or qdrant process
    found"), and a row measured against a dead server fails on its own with a
    better message than this could give.

    Said twice wrongly before: it claimed to return `{}`, which no caller would
    have survived — `delta` reads `.io` off it — and it cited a `--dry-run`
    flag that no driver in this repository implements.
    """
    procs = engine_processes()
    if not procs:
        return None
    pid, comm = procs[0]
    io, source = io_counters(pid)
    path = storage_path_for(pid, comm, override)
    psi, psi_scope = pressure_counters(pid)
    return Snapshot(
        pid=pid,
        comm=comm,
        engines_running=len(procs),
        io=io,
        io_source=source,
        rss_peak_bytes=rss_peak_bytes(pid),
        storage_path=path,
        storage_bytes=store_bytes_for(pid, comm, path),
        sched=sched_counters(pid),
        psi=psi,
        psi_scope=psi_scope,
        rss=rss_split(pid),
    )


def _sched_delta(before: Snapshot, after: Snapshot,
                 banked: dict[str, float] | None = None) -> dict:
    """Scheduler and fault counters consumed by the row between two snapshots.

    `threads` is the count at the end, not a difference: it is a level, and it
    is here so that a dropped thread-summed counter has a visible cause.
    """
    out: dict = dict.fromkeys(SCHED_FIELDS)
    a, b = before.sched, after.sched
    if not a or not b or before.pid != after.pid:
        return out
    out["threads"] = b.get("threads")
    # A thread-summed counter that went *backwards* is the coverage gate's
    # worst case -- so many threads exited that the survivors' sum fell -- and
    # it used to be the one case the gate did not fire on: the dropped delta
    # left `oncpu_s` None, coverage was never computed, and every other
    # thread-summed counter was published without a badge.
    fell = False
    for k in SCHED_FIELDS:
        if k in ("threads", "sched_coverage"):
            continue
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            continue
        d = y - x
        # Same rule the I/O fields use, and it fires here for a second reason:
        # a thread that exited during the row took its `/proc/<tid>` counters
        # with it, so a fallen sum is missing data rather than negative work.
        if d < 0:
            if k in _THREAD_SUMMED:
                fell = True
            continue
        out[k] = round(d, 6) if isinstance(d, float) else d

    # How much of the row's CPU the surviving threads can still account for.
    # `cpu_*_s` is the thread group's and survives an exit; `oncpu_s` is summed
    # over the threads still alive at the end. When they disagree, the
    # thread-summed counters describe a fraction of the row and there is no way
    # to tell which fraction, so they are withheld rather than printed small.
    # A sampler that ran through the row has already counted the threads that
    # exited during it, so its sums are the row's and the end-of-row
    # subtraction below would only lose them again, and what it banked is not
    # suppressed.
    # Coverage is computed the same way whether or not a sampler ran, because
    # it describes the *engine* rather than the instrument: what fraction of
    # the row's CPU the threads alive at the end still account for, and so how
    # much thread churn there was. Overwriting it with 1.0 on a sampled row —
    # which this did when the sampler landed — throws away the one signal that
    # says an engine retires threads mid-row, which is what made findings 41
    # visible in the first place.
    out["sched_sampled"] = 1.0 if banked else 0.0
    cpu_total = sum(v for k in ("cpu_user_s", "cpu_system_s")
                    if (v := out.get(k)) is not None)
    oncpu = out.get("oncpu_s")
    if cpu_total >= _COVERAGE_FLOOR_S and oncpu is not None:
        cov = oncpu / cpu_total
        out["sched_coverage"] = round(min(cov, 1.0), 4)

    if fell:
        out["sched_coverage"] = 0.0

    if banked:
        # The banked sums counted the threads that exited, so low coverage no
        # longer means the counters describe an unknown fraction of the row —
        # which was the only reason to withhold them. Only the counters the
        # sampler actually banked, though: one it did not read is still the
        # survivors' subtraction and is judged like an unsampled row.
        for k in _THREAD_SUMMED:
            if k in banked:
                out[k] = banked[k]
        low = fell or (cpu_total >= _COVERAGE_FLOOR_S and oncpu is not None
                       and oncpu / cpu_total < _COVERAGE_MIN)
        if low:
            for k in _THREAD_SUMMED:
                if k not in banked:
                    out[k] = None
        return out

    if fell or (cpu_total >= _COVERAGE_FLOOR_S and oncpu is not None
                and oncpu / cpu_total < _COVERAGE_MIN):
        for k in _THREAD_SUMMED:
            out[k] = None
    return out


def _psi_delta(before: Snapshot, after: Snapshot) -> dict:
    """Stall time the engine's cgroup accumulated between two snapshots.

    Withheld wholesale when the scope is not the engine's alone, and when the
    process changed underneath us: a restarted engine gets a new cgroup whose
    totals start from zero, and the difference against the old one is a large
    negative or a meaningless positive depending on which scope it landed in.
    """
    out: dict = dict.fromkeys(PSI_FIELDS)
    a, b = before.psi, after.psi
    scope = after.psi_scope or before.psi_scope
    if not a or not b or before.pid != after.pid or scope != "engine":
        return out
    for k in PSI_FIELDS:
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            continue
        d = y - x
        if d >= 0:
            out[k] = round(d, 6)
    return out


def delta(before: Snapshot | None, after: Snapshot | None,
          banked: dict[str, float] | None = None) -> dict:
    """I/O performed between two snapshots, plus the end state of the rest.

    A row's I/O is a difference; its storage size and RSS are levels, and the
    level that matters is the one after the row ran.
    """
    # Returns the flat mapping a result row carries, which is the artifact's
    # shape rather than this module's.
    if before is None or after is None:
        return {"io_source": IoSource.none, "rss_peak_bytes": None,
                "storage_bytes": None, "storage_path": None, "psi_scope": "",
                **dict.fromkeys(SCHED_FIELDS), **dict.fromkeys(PSI_FIELDS),
                **dict.fromkeys(RSS_FIELDS)}
    out: dict = {
        "io_source": after.io_source or before.io_source,
        "rss_peak_bytes": after.rss_peak_bytes,
        "storage_bytes": after.storage_bytes,
        "storage_path": after.storage_path,
        # A level, taken after the row like the two above it.
        **(after.rss or dict.fromkeys(RSS_FIELDS)),
        "psi_scope": after.psi_scope or before.psi_scope,
        **_sched_delta(before, after, banked),
        **_psi_delta(before, after),
    }
    a, b = before.io, after.io
    if not a or not b:
        return out
    # A restarted engine resets its counters; a negative delta means the "after"
    # process is not the "before" one, so the row has no meaningful I/O figure.
    if before.pid != after.pid:
        return out
    for k in IO_FIELDS:
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            out[k] = None
            continue
        d = y - x
        out[k] = d if d >= 0 else None
    return out


def human_bytes(n: int | None) -> str:
    if n is None:
        return "unknown"
    if n == 0:
        return "0"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n} B"


def human_count(n: int | None) -> str:
    return "unknown" if n is None else f"{n:,}"


if __name__ == "__main__":
    import json

    snap = snapshot()
    print(json.dumps(dataclasses.asdict(snap) if snap else None, indent=2))
