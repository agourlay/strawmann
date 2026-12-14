"""What one `fullrun.py` invocation was asked to do, decided once.

`fullrun.main` builds a `RunConfig` from its flags and hands it to every phase
that depends on one of them. It replaces eight module globals that `main`
rebound and functions three hundred lines away read: a driver that set one
(`qdrant_build_ab` set `fullrun.QDRANT_BINARY`, `nightrun` set
`fullrun.PERF_SET`) changed every later caller in the same process, and a test
had to patch the module to say which run it meant.

Frozen: a phase cannot change the run under the next one. A setting resolved
after the others (the `--rps-reference` read under them) is a
`dataclasses.replace`, made once in `main`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import engines
import workloads


@dataclasses.dataclass(frozen=True)
class RunConfig:
    #: The corpus every row, both recall sweeps and the differ read.
    dataset: str = "sift1m"
    #: §5.5's residency, asked of *both* arms, because a ratio across two
    #: residencies measures the residency. `cached` is the only one both can
    #: serve; `--placement pinned --skip qdrant` measures strawmANN at its own
    #: default instead.
    placement: workloads.Placement = engines.PUBLISHED_PLACEMENT
    #: The hardware-counter set every row is measured with (`--perf`), or None.
    perf_set: str | None = None
    #: The saturation both open-loop arms are a fraction of, or None for each
    #: engine's own (`--rps-reference`).
    rps_reference: float | None = None
    #: Which of the two Qdrant experiments this run is (`--segment-policy`).
    segment_policy: str = str(workloads.SegmentPolicy.equal_work)
    #: Which of the quantized experiments (`--oversampling-policy`).
    oversampling_policy: str = str(workloads.OversamplingPolicy.defaults)
    #: `--features-only`: each arm runs the `FEATURES` tables and nothing else.
    features_only: bool = False
    #: A Qdrant binary to run natively instead of the container
    #: (`--qdrant-binary`), which is what `--perf` needs.
    qdrant_binary: Path | None = None
    #: The cores both engines run on, and the load generator's.
    server_cpus: str = ""
    client_cpus: str = ""
