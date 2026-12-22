#!/usr/bin/env python3
"""Unit tests: `perfstat`'s parser, ratios and row shape, with no engine or PMU.

Every interesting case is a failure case: an event the part does not
implement, an event that was multiplexed and therefore extrapolated, and a
duration that arrives in different units from the counts beside it.
"""

from __future__ import annotations

import os
import time
import unittest
from unittest.mock import patch

from perfstat import (
    PERF_FIELDS,
    Sidecar,
    _live,
    _stop_live,
    attach_blocked,
    blank,
    derive,
    line_bytes,
    parse,
    per_query,
)

#: One real `perf stat -x,` capture, including both ways a count goes missing.
FIXTURE = (
    "1964145726,,cycles,976535914,100.00,,\n"
    "1901000000,,ref-cycles,976535914,100.00,,\n"
    "11682238319,,instructions,976546554,100.00,,\n"
    "116348,,branch-misses,976557104,100.00,,\n"
    "<not supported>,,ls_dmnd_fills_from_sys.dram_io_all,0,0.00,,\n"
    "150396,,ls_l1_d_tlb_miss.all_l2_miss,976557104,74.00,,\n"
    "19899,,page-faults,976561402,100.00,,\n"
    "1145,,context-switches,976563877,100.00,,\n"
    "976.56,msec,task-clock,976563877,100.00,,\n"
)

#: The field each event of `FIXTURE` was asked for as.
CHOSEN = {"cycles": "perf_cycles", "ref-cycles": "perf_ref_cycles",
          "instructions": "perf_instructions",
          "branch-misses": "perf_branch_misses",
          "ls_dmnd_fills_from_sys.dram_io_all": "perf_dram_fills",
          "ls_l1_d_tlb_miss.all_l2_miss": "perf_dtlb_walks",
          "page-faults": "perf_page_faults",
          "context-switches": "perf_ctx_switches",
          "task-clock": "perf_task_clock_s"}


class PerfstatTests(unittest.TestCase):
    def test_what_perf_could_not_measure_is_not_a_number(self):
        got = parse(FIXTURE, CHOSEN)
        assert got["perf_cycles"] == 1964145726.0, got
        assert got["perf_instructions"] == 11682238319.0, got
        # `<not supported>` is not zero: the part does not implement the event.
        assert got["perf_dram_fills"] is None, got
        # Multiplexed at 74%: perf printed a number, and it is an extrapolation.
        assert got["perf_dtlb_walks"] is None, got
        # The unsupported event reports 0.00% beside its `<not supported>` and does
        # not get a vote: the group's floor is the 74% the dtlb counter ran at.
        assert got["perf_enabled_pct"] == 74.0, got
        assert got["_multiplexed"] == ["perf_dtlb_walks"], got
        assert got["_missing"] == ["perf_dram_fills"], got
        # msec, not a count. Read as a raw value this is a 976-second row.
        assert abs(got["perf_task_clock_s"] - 0.97656) < 1e-5, got
        # The window is wall clock measured by the sidecar, not perf's per-event
        # enabled time: that field is summed over the threads the counter was
        # attached to, and on a ten-thread engine it reads five times the row.
        assert "perf_window_s" not in got, got

        # An event nobody asked for (a stray line, a group leader perf added) is
        # ignored rather than landing in whichever field sorts first.
        assert "perf_cycles" not in parse("7,,made-up-event,1,100.00,,\n", {})

    def test_ratios_only_from_counters_that_were_read(self):
        got = parse(FIXTURE, CHOSEN)
        clean = {k: v for k, v in got.items() if not k.startswith("_")}
        d = derive(clean)
        assert abs(d["ipc"] - 5.9477) < 1e-3, d
        assert abs(d["branch_mpki"] - 0.00996) < 1e-4, d
        assert abs(d["freq_ratio"] - 1.0332) < 1e-3, d
        # No calibrated reference rate on this row, so there is a ratio and no
        # frequency. Emphatically not `cycles / task_clock`, which this fixture
        # would make 2.011 GHz: that formula averages halted time into a frequency
        # and is wrong by 14% on a real sleeping row.
        assert "ghz" not in d, d
        with_rate = derive({**clean, "perf_ref_hz": 1.9958e9})
        assert abs(with_rate["ghz"] - 2.0621) < 1e-3, with_rate
        # A row whose ref-cycles went missing has neither, rather than a frequency
        # computed from whatever else is lying around.
        no_ref = derive({**clean, "perf_ref_cycles": None, "perf_ref_hz": 1.9958e9})
        assert "ghz" not in no_ref and "freq_ratio" not in no_ref, no_ref
        # No fills were measured, so there is no DRAM traffic figure. Not zero
        # bytes: an engine that reads nothing from DRAM and one whose counter is
        # missing must not print the same thing.
        assert "dram_bytes" not in d, d

        full = dict(got, perf_dram_fills=1000.0)
        assert derive(full)["dram_bytes"] == 1000 * line_bytes()

        assert per_query(6400.0, 3200) == 2.0
        assert per_query(6400.0, 0) is None
        assert per_query(None, 10) is None

    def test_the_row_shape_and_an_unknown_set(self):
        # The row shape is a contract: a run without the sidecar still writes every
        # key, or `rows.json` grows a second shape.
        row = Sidecar(1, "default").stop()
        assert set(row) == set(PERF_FIELDS), set(PERF_FIELDS) ^ set(row)
        assert row["perf_set"] == "default" and row["perf_cycles"] is None, row
        assert set(blank()) == set(PERF_FIELDS), set(blank())

        # An unknown set is refused with a reason rather than measuring nothing
        # quietly.
        s = Sidecar(1, "nope")
        assert s.start() is False and "unknown event set" in s.note, s.note

    def test_attaching_to_another_user_s_process_is_refused(self):
        # PID 1 may belong to us in a container. Model both owners explicitly.
        with patch.object(os, "geteuid", return_value=1000), patch.object(os, "stat") as stat:
            stat.return_value.st_uid = 2000
            why = attach_blocked(1)
            assert why and "ptrace" in why and "setcap" in why, why
        assert attach_blocked(os.getpid()) is None, "our own process is attachable"

    def test_an_abandoned_sidecar_is_stopped(self):
        # A sidecar that started is tracked until it is stopped, and `_stop_live`
        # is what closes the leak: `perf stat -p` outlives the process that started
        # it, so a row that raises between start and stop leaves one attached to
        # the engine for every row measured afterwards. Reproduced against a live
        # engine before this existed.
        class FakeProc:
            returncode = 0
            stderr = None

            def __init__(self): self.signalled = False
            def send_signal(self, _sig): self.signalled = True
            def communicate(self, timeout=None): return ("", "")

        car = Sidecar(1)
        car.proc, car.t0 = FakeProc(), time.monotonic()
        _live.add(car)
        assert car in _live
        _stop_live()
        assert car not in _live, "a stopped sidecar must leave the live set"
        assert not _live, _live
        # ...and stopping twice is not an error: `atexit` runs after a row that
        # already stopped its own.
        _stop_live()


if __name__ == "__main__":
    unittest.main()
