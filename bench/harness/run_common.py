"""What every phase of a full run shares: the roots, the ports, the
engines' names, `sh` and the phase log `say` keeps for the closing summary.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import datetime as dt
import os
import time
from pathlib import Path

import paths
import provenance
import workloads

ROOT = Path(os.environ.get("STRAWMANN_ROOT", Path(__file__).resolve().parents[2]))


CONF = ROOT / "conformance"


RESULTS = ROOT / "bench/results"


#: §8.9 pins the comparison target. The tag is resolved to a digest by
#: `provenance.qdrant_build` from the running container, so this is the request
#: and that is the record.
QDRANT_IMAGE = os.environ.get("QDRANT_IMAGE", "qdrant/qdrant:v1.20.0")


QDRANT_CONTAINER = "strawmann-fullrun-qdrant"


QDRANT_STORAGE = paths.QDRANT_STORAGE


STRAWMANN_PORT = 6334


QDRANT_GRPC = 6334


QDRANT_REST = workloads.QDRANT_REST_PORT


#: The conformance differ needs both engines at once, so strawmANN moves aside.
STRAWMANN_CONF_PORT = 6344


#: `provenance.sh`, under the name every caller here (and `commit_ab`) uses.
sh = provenance.sh


#: `(phase, monotonic start)` for every `say`. On dbpedia-openai-1m 0930 the
#: rows' own wall time covered 5.4 of the run's 8.2 hours, and nothing said
#: where the other 2.8 went: recall sweeps, setup, drops and the differ print
#: headers and no times.
PHASES: list[tuple[str, float]] = []


#: Phases shorter than this are counted in the summary rather than listed.
PHASE_LIST_MIN_S = 30.0


def say(msg: str) -> None:
    PHASES.append((msg, time.monotonic()))
    print(f"\n=== {msg} === [{dt.datetime.now(dt.UTC).astimezone():%H:%M:%S}]", flush=True)


def phase_summary(phases: list[tuple[str, float]], end: float) -> list[str]:
    """Each phase's duration, in run order, ending at `end`.

    A phase lasts until the next one starts, so a pass header that is
    followed at once by its first arm reads as seconds and is folded into the
    short-phase line with the others.
    """
    if not phases:
        return []
    def hms(s: float) -> str:
        s = round(s)
        return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"
    ends = [t for _, t in phases[1:]] + [end]
    lines = [f"=== where the {hms(end - phases[0][1])} went ==="]
    short, short_s = 0, 0.0
    for (msg, start), stop in zip(phases, ends, strict=True):
        if stop - start < PHASE_LIST_MIN_S:
            short, short_s = short + 1, short_s + stop - start
            continue
        lines.append(f"  {hms(stop - start):>8}  {msg}")
    if short:
        lines.append(f"  {hms(short_s):>8}  {short} phases under {PHASE_LIST_MIN_S:.0f} s each")
    return lines


def qdrant_segment_env(policy: str) -> dict[str, str]:
    """The server-level segment default segment policy `policy` asks Qdrant for.

    `equal-work` pins `default_segment_number` to 1 so the differ's own
    collections -- created without bfb's `--segments` -- are held to one graph
    like the measured ones. `as-deployed` asks for nothing: the whole point of
    that policy is Qdrant's own default, resolved to the CPU count, and until
    both start paths exported the pin unconditionally, so the
    as-deployed run measured equal-work under the other name and no stamp
    could tell, because the stamp records the policy rather than the value.
    """
    if workloads.SegmentPolicy(policy) is workloads.SegmentPolicy.equal_work:
        return {"QDRANT__STORAGE__OPTIMIZERS__DEFAULT_SEGMENT_NUMBER": "1"}
    return {}


#: Re-exported: `report` and the A/B drivers read it from here.
cpu_count = provenance.cpu_count
