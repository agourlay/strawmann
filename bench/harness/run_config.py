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

The dataset and the segment policy are also bound process-wide by
`workloads.use_dataset` and `use_segment_policy`, because the per-arm
`workloads.py` subprocesses read them from the environment; `main` binds both
from the same flags it builds this from. Inside this process the phases read
them here. The oversampling policy only the subprocesses read, so it is bound
(`use_oversampling_policy`) and not carried.
"""

from __future__ import annotations

import dataclasses
import os
import time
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
    #: Which of the two Qdrant experiments this run is (`--segment-policy`):
    #: what Qdrant's server-level segment default is started with, and what a
    #: previous pair's W4 must have been measured under to be a reference.
    segment_policy: str = str(workloads.SegmentPolicy.equal_work)
    #: `--features-only`: each arm runs the `FEATURES` tables and nothing else.
    features_only: bool = False
    #: A Qdrant binary to run natively instead of the container
    #: (`--qdrant-binary`), which is what `--perf` needs.
    qdrant_binary: Path | None = None
    #: The cores both engines run on, and the load generator's.
    server_cpus: str = ""
    client_cpus: str = ""
    #: One id for this invocation, written into both arms' `run.json` and onto
    #: every row they measure. Both arms must be one session for their ratio
    #: to mean anything, and nothing recorded that: `run.json` is rewritten by
    #: an arm's last invocation while `rows.json` merges in place, so
    #: `qd-dbp100k` held rows measured 05:49Z under a `run.json` claiming
    #: 17:46Z, against an arm measured at 17:30Z. Same corpus, so
    #: `foreign_dataset` cannot see it, which is exactly when the merge is
    #: silent. A resumed arm inside one invocation keeps this id: resume is a
    #: feature, re-running an arm half a day later is not.
    session: str = dataclasses.field(
        default_factory=lambda: f"{int(time.time())}-{os.getpid()}")


@dataclasses.dataclass(frozen=True)
class RunPlan:
    """All destinations of one invocation, validated before the first side effect."""
    labels: tuple[str, str]
    passes: tuple[tuple[str, str], ...]
    skip: frozenset[str]
    storage: str | None

    @classmethod
    def create(cls, results: Path, args) -> RunPlan:
        if args.reps <= 0:
            raise ValueError("--reps must be positive")
        sm, qd = args.strawmann_label, args.qdrant_label
        passes = (tuple((f"{sm}-rep{i}", f"{qd}-rep{i}") for i in range(1, args.reps + 1))
                  if args.reps > 1 else ((sm, qd),))
        root = results.resolve()
        seen: set[Path] = set()
        for pair in (((sm, qd), *passes) if args.reps > 1 else passes):
            for name in pair:
                path = root / name
                if (not name or Path(name).name != name or name in (".", "..")
                        or path.is_symlink() or path.resolve().parent != root):
                    raise ValueError(f"invalid results label {name!r}, use a single directory name")
                if path in seen:
                    raise ValueError(f"conflicting result labels at {path}")
                seen.add(path)
        return cls((sm, qd), passes, frozenset(args.skip), args.storage)

    def destinations(self) -> set[str]:
        return set(self.labels).union(*self.passes)
