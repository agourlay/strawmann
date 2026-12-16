"""Reading a result directory's JSON files: one reader, one missing-file rule.

And `run_into`, the older drivers' one way of filling a result directory.

`run.json`, `noise.json`, `conformance.json` and the like are optional to
their readers: a label measured before a field existed, or a file a crashed
run never wrote, reads as `{}`. Row files are not optional to most callers,
so `rows_of` says None and the caller decides whether that is an error.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
from pathlib import Path


def read_json(path: Path) -> dict:
    """The JSON object at `path`, or `{}` when it is missing, unreadable, not
    JSON, or not an object."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def rows_of(path: Path) -> list[dict] | None:
    """A `rows.json` list, or None when the file is missing."""
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    if isinstance(rows, dict):
        rows = rows.get("rows", rows)
        if isinstance(rows, dict):
            rows = [dict(row, id=row.get("id", key)) if isinstance(row, dict) else row
                    for key, row in rows.items()]
    if not isinstance(rows, list) or any(
            not isinstance(row, dict) or not isinstance(row.get("id"), str)
            or not row["id"] for row in rows):
        raise ValueError(f"{path} must contain workload rows with string ids")
    return rows


def feature_rows(rows: list[dict]) -> bool:
    """Older feature runs have no explicit mode stamp."""
    return bool(rows) and all(re.match(r"^W(?:1[7-9]|2[0-8])(?:-|$)", row["id"]) for row in rows)


def run_into(argv: list[str], out: Path, root: Path, what: str, timeout: int,
             no_rows: str, extra_env: dict[str, str] | None = None) -> None:
    """Run `workloads.py run` (`argv`) with its results in `out`, or exit saying why.

    For `isa_sweep` and `qdrant_ab`: `RESULTS_DIR` and `STRAWMANN_ROOT` point
    the child at `out` and `root`, its output goes to `out/run.log`, a failure
    raises with the log's last six lines, and a run that wrote no `rows.json`
    raises `no_rows`. A failed arm used to leave an empty result directory
    while the driver carried on, so the only symptom was an empty table two
    steps later.
    """
    env = dict(os.environ, RESULTS_DIR=str(out), STRAWMANN_ROOT=str(root), **(extra_env or {}))
    # A session of its own, so a timeout (or an interrupt) kills the whole
    # group: `subprocess.run` killed `workloads.py` alone and its bfb lived on,
    # still loading the engine the next arm was about to measure.
    with (out / "run.log").open("w") as log:
        r = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    try:
        r.wait(timeout=timeout)
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(r.pid, signal.SIGKILL)
        r.wait()
        raise
    if r.returncode != 0:
        tail = (out / "run.log").read_text().strip().splitlines()[-6:]
        raise SystemExit(f"{what} failed (exit {r.returncode}):\n  " + "\n  ".join(tail))
    if not (out / "rows.json").exists():
        raise SystemExit(no_rows)
