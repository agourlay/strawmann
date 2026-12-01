#!/usr/bin/env python3
"""The 12-01 night's A/B, after the sift1m and h-and-m pairs.

dbpedia 1130 read strawmANN's W11 10.1% and W11-steady 9.4% under 1110,
at 8.5% and 6.8% more instructions a query, the same append rates, and no
commit claiming it. Six builds from 1110's (31fe897) to 1130's (9518534) on
those two rows, three reps, so the step that moved them is named:

- `gather` 4eaf464: exact queries share a pass, rescore prefetches whole;
- `walk` 5ae0616: the two-hop walk and the tight-filter scan;
- `parallel` 9c6879c: one runTasks and one spawnWorkers for the fan-outs;
- `layer` fc19759: one layer search and descent for build and query, the
  insertion path W11's writer runs.

Development-grade, like `ab_chain_1116.py`: no Qdrant, no publication.
Scheduled, not run from a session:

    systemd-run --user --on-calendar='YYYY-MM-DD HH:MM:SS' --unit=strawmann-ab-1201 \\
        -p WorkingDirectory=$PWD/bench/harness \\
        $PWD/bench/.venv/bin/python ab_chain_1201.py
"""

from __future__ import annotations

import sys
import time

import phase1_chain
from phase1_chain import CPUS, Step

#: Oldest first: 1110's build, the four suspects in history order, 1130's build.
ARMS = (("base", "31fe897"), ("gather", "4eaf464"), ("walk", "5ae0616"),
        ("parallel", "9c6879c"), ("layer", "fc19759"), ("head", "9518534"))


def steps(tag: str) -> list[Step]:
    return [Step("w11-dbpedia", [
        "commit_ab.py", *CPUS, "--dataset", "dbpedia-openai-1m", "--reps", "3",
        "--tag", f"{tag}-w11-dbpedia", "--upload", "W2", "--rows", "W11-steady", "W11",
        "--commits", *(f"{name}={sha}" for name, sha in ARMS)])]


def main(argv: list[str]) -> int:
    return phase1_chain.main_for(argv, __doc__, f"ab-{time.strftime('%m%d')}",
                                 lambda args: steps(args.tag), phase1_chain.no_bfb)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
