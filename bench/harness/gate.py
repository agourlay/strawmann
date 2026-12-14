"""§7.1's gate as a full run asks it: the host check, the busy ports, and
`settle`, which waits for the machine to go quiet before each invocation.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

# `bench/`, for `setup.py`: `settle` uses the gate's own quiescence sampler
# rather than a second opinion about the same machine.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_common import (
    QDRANT_CONTAINER,
    QDRANT_GRPC,
    QDRANT_REST,
    ROOT,
    STRAWMANN_CONF_PORT,
    STRAWMANN_PORT,
    say,
    sh,
)

import engines
import setup
import workloads

# -------------------------------------------------------------------------
# The gate
# -------------------------------------------------------------------------

#: What the gate decided: whether to proceed, and whether it had to be carried
#: past a failure to do so. Returned rather than left in a module global that
#: one function set and another read three hundred lines away.
class Gate(NamedTuple):
    proceed: bool
    failed: bool
    #: A refusal on foreign load alone, which asking again can clear. Anything
    #: else (a governor, boost, a missing tool) cannot change while a run waits.
    transient: bool = False

    def __bool__(self) -> bool:
        return self.proceed


def gate(lax: bool) -> Gate:
    """§7.1, once, before anything is measured.

    Refusing here rather than stamping afterwards is the point: a four-hour
    sequence that produces unpublishable numbers has wasted four hours.

    Settles first because this gate can refuse outright, and a run started shortly
    after a previous one refused at the front door on `load 3.43` — the last run's
    own conformance phase decaying out of the one-minute average.
    """
    settle("the §7.1 gate")
    say("§7.1 host gate")
    code, out = sh([sys.executable, str(ROOT / "bench/setup.py"), "check"], 120)
    print(out.rstrip(), flush=True)
    # The return code, not a string. `"check(s) failed" not in out` passed
    # when setup.py was missing, crashed, or timed out, because a traceback
    # does not contain that phrase either.
    ok = code == 0
    if ok:
        return Gate(proceed=True, failed=False)
    if code != 0 and "check(s) failed" not in out:
        print(f"\n!! bench/setup.py check did not run to a verdict (exit {code}); "
              f"treating that as a failed gate", file=sys.stderr)
    if lax:
        print("\n!! --lax: proceeding on a host that failed the gate.\n"
              "!! Every row this produces is development-grade. Do not publish it,\n"
              "!! and do not put it beside a row measured on a disciplined host.",
              flush=True)
        return Gate(proceed=True, failed=True)
    print("\nrefusing to run. Fix what `bench/setup.py apply` can fix (needs root),\n"
          "add isolcpus/nohz_full to the kernel cmdline and reboot for the rest,\n"
          "or pass --lax to take development-grade numbers deliberately.",
          file=sys.stderr)
    return Gate(proceed=False, failed=True,
                transient=workloads.transient_gate_failure(out))


#: Between asks of a busy host, under `--wait-for-gate`.
GATE_RETRY_S = 300


def wait_until_admitted(lax: bool, wait_min: float,
                        sleep=time.sleep, clock=time.monotonic) -> Gate:
    """Ask the ports and the §7.1 gate, and under `--wait-for-gate` ask again.

    An unattended run on a laptop that also builds things meets a busy host
    more often than not, and asking every five minutes is what gets it
    admitted. This was `nightrun`'s loop, which relaunched this whole process
    per ask and grepped its output for "refusing to run" to tell a gate
    refusal from any other failure. Asked here, before anything is built,
    there is nothing to tell apart. Every other failure still stops the run at
    once: a run that died mid-corpus must be read, not repeated.

    Returns the gate's own verdict, since `failed` outlives admission: under
    `--lax` a run proceeds on a failed gate and its render must say so.
    """
    deadline = clock() + wait_min * 60
    ask = 0
    while True:
        ask += 1
        if busy := ports_in_use():
            print(f"port(s) already in use: {', '.join(busy)}\n"
                  f"  the engine would bind, fail and be reported as "
                  f"`exited immediately`, which names neither the port nor the "
                  f"process. Free them and re-run.", file=sys.stderr)
        elif verdict := gate(lax):
            return verdict
        elif wait_min and not verdict.transient:
            # Not load, so not something the next five minutes change. On
            # 2026-09-27 this waited out all 120 minutes on a governor and a
            # boost setting a reboot had reset, and measured nothing.
            print("!! --wait-for-gate: the gate failed on something other than "
                  "foreign load, which waiting cannot fix; not asking again",
                  file=sys.stderr)
            return Gate(proceed=False, failed=True)
        if clock() + GATE_RETRY_S > deadline:
            if wait_min:
                print(f"!! --wait-for-gate {wait_min:g}: gave up after {ask} ask(s)",
                      file=sys.stderr)
            return Gate(proceed=False, failed=True)
        print(f"--wait-for-gate: asking again in {GATE_RETRY_S // 60} min "
              f"(ask {ask})", flush=True)
        sleep(GATE_RETRY_S)


def ports_in_use() -> list[str]:
    """Which of the run's ports something already holds, and what holds them.

    Checked before the gate, so a run refuses in a second rather than after
    building the engine and uploading a corpus. Our own leftover container is
    named and removed rather than reported (`engines.ports_in_use`).
    """
    return engines.ports_in_use((STRAWMANN_PORT, STRAWMANN_CONF_PORT, QDRANT_GRPC, QDRANT_REST),
                                QDRANT_CONTAINER)


#: The §7.1 gate calls the machine quiescent at or under 10% per core. Settling
#: aims *below* that: releasing at the threshold itself leaves no headroom, and
#: the gate then runs a few seconds later on the wrong side of it. Measured:
#: settle released at exactly 10% and `workloads.py` gated at 13%.
SETTLE_TARGET_PCT = 6


#: `load1` is a one-minute decaying average, so straight after a heavy phase it
#: describes work that has already finished. Where it has stopped falling,
#: waiting longer buys nothing — that is the machine's baseline, and this box
#: idles at 5-9% with a desktop on it. Three consecutive readings within this
#: relative distance of each other count as a plateau.
SETTLE_PLATEAU_REL = 0.05


SETTLE_PLATEAU_POLLS = 3


SETTLE_TIMEOUT_S = 300


SETTLE_POLL_S = 10


def foreign_load() -> list[str]:
    """Foreign load the gate would actually refuse, named, or nothing.

    The gate's instrument, not the load average: two `/proc` samples a second
    apart, everything the harness owns excluded. `settle` uses it so waiting and
    being judged use the same measurement.

    They did not, one layer down. This returned `busy_processes`, the operator's
    *list*, thresholded at `FOREIGN_PCT` (5% of one core, deliberately low so load
    made of several small processes gets named); the gate's verdict is
    `foreign_cores` against a whole core summed. So settle waited on things the
    gate passes without comment — `Xorg(6%)` and an editor — burning the full
    timeout before every gate re-run, twice per arm, on a machine about to be
    called quiescent. Verdict first, list second.

    Empty when it cannot look: `settle` only decides how long to wait, and the
    gate fails loudly on the same condition.
    """
    try:
        before = setup.cpu_seconds()
        time.sleep(setup.QUIESCENT_SAMPLE_S)
        after = setup.cpu_seconds()
        if setup.foreign_cores(before, after,
                               setup.QUIESCENT_SAMPLE_S) <= setup.FOREIGN_BUDGET_CORES:
            return []
        return setup.busy_processes(before, after, setup.QUIESCENT_SAMPLE_S)
    except Exception:  # noqa: BLE001  (a warning about other load, not a gate)
        return []


def settle(what: str, timeout_s: float = SETTLE_TIMEOUT_S) -> None:
    """Wait for the load average to describe now, before the gate is asked.

    `workloads.py` re-runs the gate on every invocation and overwrites the arm's
    `env.txt`, and `measure` invokes it twice per arm — the second straight after
    the recall sweeps, the heaviest phase. So the stamp that survives is the one
    taken at the worst moment: that put `FAIL ... load 4.28` into the
    stamp of an arm whose own gate had passed at 1.09.

    Hence both constants above: settle to a target *below* the gate's threshold so
    the gate has headroom, and treat a load that has stopped falling as settled,
    because `load1` decays over a minute and its floor is whatever the machine
    idles at.

    Called from `run_workloads` so every gate re-run gets it. A timeout rather
    than a loop forever: if the box will not go quiet that is the gate's business
    to report. `timeout_s` is a driver's own cap (`qdrant_build_ab
    --settle-timeout`), passed rather than assigned to the module.
    """
    cores = os.cpu_count() or 1
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    recent: list[float] = []
    announced = False
    while True:
        load1 = workloads.read_load1()
        pct = int(load1 / cores * 100)
        if pct <= SETTLE_TARGET_PCT:
            # Low average is not quiet: the gate fails on any single foreign
            # process over 20% of a core, which moves a twelve-core average by
            # 2.4% — under this threshold, so the fast path returned and the
            # gate then refused the run on a process settle never looked for
            # (`NOT quiescent: claude(29%)` at load 0.35). Both conditions, and
            # the same instrument the gate uses for the one that matters.
            if not (busy := foreign_load()):
                if announced:
                    print(f"  settled at load {load1} ({pct}% per core) after "
                          f"{time.monotonic() - t0:.0f} s", flush=True)
                return
            if not announced:
                print(f"  waiting for {' '.join(busy)} before {what}: the load "
                      f"average is quiet ({pct}% per core) and the §7.1 gate "
                      f"would still fail", flush=True)
                announced = True

        recent.append(load1)
        recent = recent[-SETTLE_PLATEAU_POLLS:]
        if len(recent) == SETTLE_PLATEAU_POLLS:
            lo, hi = min(recent), max(recent)
            if hi <= 0 or (hi - lo) / hi <= SETTLE_PLATEAU_REL:
                # A plateau is the machine's floor only if nothing foreign is
                # holding it up: one process steadily burning a fifth of a core
                # plateaus the average exactly like an idle desktop, and the
                # gate samples per process. Settle once released three arms on a
                # "floor" that was an editor at 20%, and the failing verdict
                # went into six rows' stamps. So the plateau test asks the
                # gate's own instrument before believing itself.
                if not (busy := foreign_load()):
                    print(f"  load has stopped falling at {load1} ({pct}% per core) "
                          f"after {time.monotonic() - t0:.0f} s; that is this "
                          f"machine's floor, measuring {what}", flush=True)
                    return
                if not announced:
                    print(f"  waiting for {' '.join(busy)} before {what}: a plateau "
                          f"at {load1} ({pct}% per core) that the §7.1 gate would "
                          f"fail on", flush=True)
                    announced = True

        if time.monotonic() >= deadline:
            why = f"load {load1} ({pct}% per core)"
            if busy := foreign_load():
                why += f", {' '.join(busy)}"
            print(f"!! still {why} after {timeout_s:g}s; measuring {what} "
                  f"anyway — the gate will record it", flush=True)
            return
        if not announced:
            print(f"  waiting for the machine to go quiet before {what}: "
                  f"load {load1} ({pct}% per core, want <= {SETTLE_TARGET_PCT}%)",
                  flush=True)
            announced = True
        time.sleep(SETTLE_POLL_S)
