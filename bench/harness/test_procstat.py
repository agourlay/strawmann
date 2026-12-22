#!/usr/bin/env python3
"""Unit tests: `procstat`'s parsers and delta rules, with no engine running.

The interesting cases are all failure cases: a counter that went backwards
because the engine restarted, a snapshot with no I/O at all, and an `io.stat`
spread over two devices. Each of them, handled wrongly, produces a plausible
number rather than an error.
"""

from __future__ import annotations

import dataclasses
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from procstat import (
    _CLK_TCK,
    _THREAD_SUMMED,
    IO_FIELDS,
    PSI_FIELDS,
    RSS_FIELDS,
    SCHED_FIELDS,
    IoSource,
    SchedSampler,
    Snapshot,
    cgroup_holds_only,
    data_dir_of,
    delta,
    human_bytes,
    human_count,
    parse_io_stat,
    parse_pressure,
    parse_proc_stat,
    parse_schedstat,
)

#: `/proc/<pid>/stat` up to field 22, with `tpgid` -1.
STAT_LINE = ("1234 (straw mann) R 1 1234 999 0 -1 4194560 "  # ... tpgid = -1
             "8888 7 77 9 " + f"{3 * _CLK_TCK} {2 * _CLK_TCK} " + "0 0 20 0 6 0 0")


def io(**kw):
    base = dict.fromkeys(IO_FIELDS)
    base.update(kw)
    return base


def snap(pid, fields, rss=None, storage=None):
    return Snapshot(pid=pid, comm="engine", engines_running=1, io=fields,
                    io_source=IoSource.both, rss_peak_bytes=rss,
                    storage_path=None, storage_bytes=storage)


def sched(cpu, oncpu, threads=6.0):
    return {"cpu_user_s": cpu, "cpu_system_s": 0.0, "minor_faults": 0.0,
            "major_faults": 0.0, "oncpu_s": oncpu, "runqueue_wait_s": 0.0,
            "timeslices": 10.0, "ctx_switches_voluntary": 10.0,
            "ctx_switches_involuntary": 1.0, "migrations": 2.0,
            "threads": threads}


def snap_sched(before_cpu, after_cpu, before_on, after_on):
    b = dataclasses.replace(snap(1, io()), sched=sched(before_cpu, before_on))
    a = dataclasses.replace(snap(1, io()), sched=sched(after_cpu, after_on))
    return delta(b, a)


def psi_snap(pid, io_secs, scope="engine"):
    return dataclasses.replace(
        snap(pid, io()),
        psi={**dict.fromkeys(PSI_FIELDS), "psi_io_some_s": io_secs},
        psi_scope=scope,
        rss={"rss_anon_bytes": 1024, "rss_file_bytes": 512,
             "rss_shmem_bytes": 0})


class ProcstatTests(unittest.TestCase):
    def test_io_stat_sums_devices_and_refuses_what_it_does_not_know(self):
        two_devices = ("252:0 rbytes=1000 wbytes=2000 rios=10 wios=20 dbytes=0 dios=0\n"
                       "259:0 rbytes=500 wbytes=250 rios=5 wios=3 dbytes=0 dios=0\n")
        got = parse_io_stat(two_devices)
        assert got == {"disk_read_ops": 15, "disk_write_ops": 23,
                       "disk_read_bytes": 1500, "disk_write_bytes": 2250}, got
        # Empty is zero: a freshly created scope lists no device until its first
        # block I/O completes, and reading that as "unmeasured" lost W0-upload's
        # ops column to `aggregate`'s "measured in 2 of 3 passes" refusal.
        assert parse_io_stat("") == {"disk_read_ops": 0, "disk_write_ops": 0,
                                     "disk_read_bytes": 0, "disk_write_bytes": 0}
        assert parse_io_stat("   \n\n") == {"disk_read_ops": 0, "disk_write_ops": 0,
                                            "disk_read_bytes": 0, "disk_write_bytes": 0}
        # Content this does not understand stays unmeasured: guessing zero for a
        # format change would turn a parser failure into a measurement.
        assert parse_io_stat("garbage\n") is None
        assert parse_io_stat("252:0 nothing=1\n") is None

        # A real one, when the host has it, so a kernel that changes the format
        # fails here rather than silently in a results table.
        root = Path("/sys/fs/cgroup/io.stat")
        if root.exists():
            live = parse_io_stat(root.read_text())
            assert live is not None and live["disk_read_bytes"] >= 0, live

    def test_a_delta_is_the_same_process_s_and_never_negative(self):
        before = snap(1, io(syscall_reads=5, disk_read_bytes=100, disk_read_ops=1))
        after = snap(1, io(syscall_reads=9, disk_read_bytes=300, disk_read_ops=4),
                     rss=42, storage=7)
        d = delta(before, after)
        assert d["syscall_reads"] == 4 and d["disk_read_bytes"] == 200, d
        assert d["disk_read_ops"] == 3 and d["rss_peak_bytes"] == 42, d
        # A field neither snapshot could measure stays None rather than becoming 0.
        assert d["disk_write_ops"] is None, d

        # A restarted engine: same fields, different process, so the difference
        # between the two is meaningless and must not be reported as zero.
        restarted = delta(before, snap(2, after.io, rss=42, storage=7))
        assert "syscall_reads" not in restarted, restarted

        # A counter that went backwards without the pid changing (wraparound, or a
        # cgroup that was reset) is not a negative amount of work.
        backwards = delta(before, snap(1, io(syscall_reads=1, disk_read_bytes=1,
                                             disk_read_ops=0)))
        assert backwards["syscall_reads"] is None, backwards

        nothing = delta(None, None)
        assert nothing["io_source"] == IoSource.none, nothing
        assert all(nothing[k] is None for k in
                   ("rss_peak_bytes", "storage_bytes", "storage_path")), nothing
        # The scheduler fields are present and null rather than absent: a row that
        # could not measure them must still carry the columns, or `rows.json` grows
        # a second shape and every reader has to handle both.
        assert set(SCHED_FIELDS) <= nothing.keys(), nothing
        assert all(nothing[k] is None for k in SCHED_FIELDS), nothing
        # Same contract for the two families added beside them.
        assert set(PSI_FIELDS) <= nothing.keys(), nothing
        assert set(RSS_FIELDS) <= nothing.keys(), nothing
        assert all(nothing[k] is None for k in (*PSI_FIELDS, *RSS_FIELDS)), nothing
        assert nothing["psi_scope"] == "", nothing

    def test_proc_stat_and_schedstat_offsets(self):
        # `/proc/<pid>/stat` field offsets. `comm` is arbitrary and may hold spaces
        # and brackets, and the fields are counted from the last `)`; getting that
        # arithmetic wrong reads `session` as minflt and `tpgid` as majflt, which
        # is silent for one and yields -1 for the other.
        got = parse_proc_stat(STAT_LINE)
        assert got == {"minor_faults": 8888.0, "major_faults": 77.0,
                       "cpu_user_s": 3.0, "cpu_system_s": 2.0}, got
        assert parse_proc_stat("no parenthesis here") is None
        assert parse_schedstat("1331764 55 3") == {"oncpu_s": 1331764 / 1e9,
                                                   "runqueue_wait_s": 55 / 1e9,
                                                   "timeslices": 3.0}
        assert parse_schedstat("") is None

    def test_the_sampler_banks_threads_that_exit_or_start_mid_row(self):
        # `SchedSampler` against a fake /proc: the case the end-of-row sum cannot
        # see. Two threads run the whole row; a third does 4 s of work and exits
        # before the end. A sum over the survivors misses that 4 s entirely, which
        # is how W3 came to read `sched_coverage` 0.106 on an engine that retires
        # pool threads (findings 41).
        frames = [
            {"1": 1.0, "2": 1.0, "3": 1.0},   # baseline: three threads alive
            {"1": 2.0, "2": 2.0, "3": 5.0},   # thread 3 does its work
            {"1": 3.0, "2": 3.0},             # ...and is gone
        ]
        seq = iter(frames)
        current = {"frame": next(seq)}

        def fake_counters(_pid):
            return {tid: {"oncpu_s": v, "migrations": 0.0}
                    for tid, v in current["frame"].items()}

        with patch("proc_scheduler.thread_counters", fake_counters):
            smp = SchedSampler(1, interval_s=0.0)
            smp._poll()                      # baseline frame
            smp._started = True
            current["frame"] = next(seq)
            smp._poll()
            current["frame"] = next(seq)
            smp._poll()
            banked = smp.stop()

        # 1 and 2 each moved 1.0 -> 3.0; thread 3 moved 1.0 -> 5.0 and exited. The
        # banked total keeps all three: 2 + 2 + 4.
        assert abs(banked["oncpu_s"] - 8.0) < 1e-9, banked
        # What the old end-of-row sum would have said, for contrast: the survivors
        # only, and thread 3's work simply absent.
        assert abs((3.0 - 1.0) * 2 - 4.0) < 1e-9

        # A thread created after the row began contributes all of its counter,
        # because the kernel started it at zero rather than at the baseline.
        seq2 = iter([{"1": 10.0}, {"1": 11.0, "9": 3.0}])
        current2 = {"frame": next(seq2)}
        def growing(_pid):
            return {tid: {"oncpu_s": v} for tid, v in current2["frame"].items()}

        with patch("proc_scheduler.thread_counters", growing):
            smp2 = SchedSampler(1, interval_s=0.0)
            smp2._poll()
            smp2._started = True
            current2["frame"] = next(seq2)
            smp2._poll()
            banked2 = smp2.stop()
        # tid 1: 11 - 10 = 1. tid 9: all 3.0, not 3.0 - 3.0 = 0.
        assert abs(banked2["oncpu_s"] - 4.0) < 1e-9, banked2

        # The sampler reports what it cost, so the interval can be argued about
        # with a number rather than asserted to be free.
        assert smp.polls >= 3 and smp.overhead_s >= 0.0

    def test_thread_sums_are_withheld_below_the_coverage_floor(self):
        # Threads that exit mid-row take their per-thread counters with them, so a
        # sum over the survivors can be a small fraction of the row's real work
        # while the thread *count* is unchanged either side. Suppressed, not
        # printed small: an index build measured 13 s of CPU and 0.07 s on-cpu.
        lost = snap_sched(0.0, 13.0, 0.0, 0.07)
        assert lost["cpu_user_s"] == 13.0, lost           # thread-group total survives
        assert lost["minor_faults"] == 0.0, lost
        assert lost["sched_coverage"] == 0.0054, lost
        assert all(lost[k] is None for k in _THREAD_SUMMED), lost

        kept = snap_sched(0.0, 4.0, 0.0, 4.0)
        assert kept["sched_coverage"] == 1.0, kept
        assert kept["oncpu_s"] == 4.0 and kept["migrations"] == 0.0, kept

        # Below the CPU floor the ratio is noise (CPU time is quantised to ticks),
        # so no coverage is claimed and nothing is suppressed on its say-so.
        idle = snap_sched(0.0, 0.0, 0.0, 0.0009)
        assert idle["sched_coverage"] is None, idle
        assert idle["oncpu_s"] == 0.0009, idle

        # And the banked sums reach the row: with a sampler, the thread-summed
        # fields are the sampler's and are not suppressed, whatever the coverage:
        # a survivors-only sum was the reason to.
        lost_pair = snap_sched(0.0, 13.0, 0.0, 0.07)
        assert lost_pair["sched_coverage"] == 0.0054, lost_pair
        assert lost_pair["runqueue_wait_s"] is None
        b = dataclasses.replace(snap(1, io()), sched=sched(0.0, 0.0))
        a = dataclasses.replace(snap(1, io()), sched=sched(13.0, 0.07))
        banked_row = delta(b, a, {"oncpu_s": 12.9, "runqueue_wait_s": 4.2,
                                  "migrations": 900.0})
        # Coverage still reports the engine's thread churn -- 0.0054 here, the same
        # number the unsampled row gives -- because it describes the engine and not
        # the instrument. Overwriting it with 1.0 would discard the only signal
        # that says threads are exiting mid-row, which is what findings 41 is about.
        assert banked_row["sched_coverage"] == 0.0054, banked_row
        assert banked_row["runqueue_wait_s"] == 4.2, banked_row
        assert banked_row["migrations"] == 900.0, banked_row
        # The thread-group totals are untouched by the sampler: they were never
        # the broken half.
        assert banked_row["cpu_user_s"] == 13.0, banked_row
        # Which of the two ways coverage reached 1.0. A row whose threads all
        # survived also reads 1.0, and the two are different claims: one says
        # nothing exited, the other says what exited was counted anyway.
        assert banked_row["sched_sampled"] == 1.0, banked_row
        assert kept["sched_sampled"] == 0.0, kept
        assert kept["sched_coverage"] == 1.0, kept
        # The pair that matters to a reader: same low coverage, and the counters
        # present in one and withheld in the other. `sched_sampled` is what says
        # which, and without it the two rows look like one engine behaving
        # differently rather than one instrument being present.
        assert lost_pair["sched_coverage"] == banked_row["sched_coverage"]
        assert lost_pair["runqueue_wait_s"] is None
        assert banked_row["runqueue_wait_s"] == 4.2

    def test_the_blkio_delay_is_field_42(self):
        # `delayacct_blkio_ticks` is proc(5)'s field 42, twenty-nine fields past the
        # last one this parser used to want. Counted from the wrong end it reads
        # `rt_priority` or `policy`, both of which are small integers that look
        # exactly like a plausible number of ticks blocked on a disk.
        full = ("1234 (straw mann) R 1 1234 999 0 -1 4194560 "
                "8888 7 77 9 " + f"{3 * _CLK_TCK} {2 * _CLK_TCK} " +
                "0 0 20 0 6 0 0 " +                     # fields 16-22
                " ".join(["0"] * 18) + " " +            # 23-40
                f"0 {5 * _CLK_TCK} " +                  # 41 (policy), 42 (blkio)
                "0 0 0")
        got = parse_proc_stat(full)
        assert got["blkio_delay_s"] == 5.0, got
        assert got["cpu_user_s"] == 3.0 and got["major_faults"] == 77.0, got
        # A short line (a kernel that reports fewer fields) leaves the key absent
        # rather than guessing from whatever the last field happens to be.
        assert "blkio_delay_s" not in parse_proc_stat(STAT_LINE), parse_proc_stat(STAT_LINE)

    def test_pressure_is_the_engine_s_own_or_refused(self):
        # PSI: only `total=` is differenceable. The decaying averages beside it
        # describe the last ten seconds of a forty-second row.
        psi_text = ("some avg10=0.02 avg60=0.10 avg300=0.08 total=887452708\n"
                    "full avg10=0.00 avg60=0.05 avg300=0.06 total=850102709\n")
        assert parse_pressure(psi_text) == {"some": 887.452708, "full": 850.102709}
        # `cpu.pressure` on an older kernel has no `full` line at all.
        assert parse_pressure("some avg10=0.00 total=17\n") == {"some": 1.7e-05}
        assert parse_pressure("") is None
        assert parse_pressure("garbage\n") is None

        stalled = delta(psi_snap(1, 10.0), psi_snap(1, 12.5))
        assert stalled["psi_io_some_s"] == 2.5, stalled
        assert stalled["psi_scope"] == "engine", stalled
        # A level, taken after the row, not a difference.
        assert stalled["rss_anon_bytes"] == 1024, stalled
        assert stalled["psi_cpu_some_s"] is None, stalled

        # The cgroup holds the harness and the editor as well as the engine, so
        # differencing its stall time measures the desktop. Refused, and the row
        # says which kind of blank it is.
        shared = delta(psi_snap(1, 10.0, "shared"), psi_snap(1, 12.5, "shared"))
        assert shared["psi_io_some_s"] is None, shared
        assert shared["psi_scope"] == "shared", shared

        # A restarted engine lands in a new cgroup whose totals start at zero.
        moved = delta(psi_snap(1, 10.0), psi_snap(2, 0.5))
        assert moved["psi_io_some_s"] is None, moved

    def test_the_data_dir_is_read_off_the_command_line(self):
        # `--data-dir` off the engine's own command line, both spellings. The
        # storage section's whole subject is a RAM-resident engine against a
        # disk-backed one, and it read `unknown` on the strawmANN side of every
        # dbpedia-openai-1m row because the harness was never told a path the
        # engine had been started with.
        def parsed(argv):
            blob = "\0".join(argv).encode()
            with patch("builtins.open", lambda *a, **k: BytesIO(blob)):
                return data_dir_of(1)

        assert parsed(["strawmann", "--data-dir", "/srv/x", "--port", "1"]) == "/srv/x"
        assert parsed(["strawmann", "--data-dir=/srv/y"]) == "/srv/y"
        # A flag with nothing after it is not a path, and must not become one.
        assert parsed(["strawmann", "--data-dir"]) is None
        assert parsed(["strawmann", "--data-dir="]) is None
        assert parsed(["strawmann", "--port", "6334"]) is None

    def test_a_cgroup_with_a_foreign_process_is_not_the_engine_s(self):
        # Whose cgroup it is. Four shapes, and the one that matters is the third:
        # a container whose entrypoint is a script leaves that script alive as the
        # engine's parent, and rejecting it refused pressure for the containerised
        # engine — the arm this measurement exists to describe.
        tree = {1: {1}, 2: {2, 1}, 3: {3, 2, 1}, 9: {9, 1}}   # 1 -> 2 -> 3, and 1 -> 9

        class FakeDir:
            def __init__(self, pids): self.pids = pids
            def __truediv__(self, _name): return self
            def read_text(self): return " ".join(str(p) for p in self.pids)

        def holds(engine, pids):
            return cgroup_holds_only(engine, FakeDir(pids), ancestors_of=tree.get)

        assert holds(2, [2]) is True                  # the engine alone
        assert holds(2, [2, 3]) is True               # a worker it forked
        assert holds(2, [1, 2]) is True               # the wrapper that started it
        assert holds(2, [1, 2, 9]) is False           # a sibling: foreign
        assert holds(2, []) is False                  # an empty file says nothing

    def test_human_sizes_and_counts(self):
        assert human_bytes(None) == "unknown"
        assert human_bytes(0) == "0"
        assert human_bytes(2048) == "2.0 KiB"
        assert human_count(None) == "unknown"
        assert human_count(1234) == "1,234"


if __name__ == "__main__":
    unittest.main()
