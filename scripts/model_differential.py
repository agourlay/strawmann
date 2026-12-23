"""Run a bounded model campaign against a private, pinned Qdrant process.

The runner starts Qdrant itself (`--qdrant-binary`) so that histories can
kill and restart it; it refuses a build other than the pin.
"""

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import signal
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "conformance"
PIN = (CONF / "qdrant-revision").read_text().strip()


def digest(binary):
    checksum = hashlib.sha256()
    with binary.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


BUDGET = 9 * 60
# The runner is killed this long after seeds stop starting, which leaves time
# for the last seed and the reduction of a mismatch.
GRACE = 5 * 60


def runner_timeout(budget):
    """The first seven seeds run whatever the budget, so a small one, or 0, must
    not cut them short."""
    return max(budget, BUDGET) + GRACE


def plan(args, seed):
    if args.replay:
        return ["--replay", str(args.replay.resolve())]
    if args.simulate is not None:
        return ["--simulate", str(args.simulate)]
    if args.scenario:
        return ["--scenario", args.scenario]
    campaign = ["--seed", str(seed), "--seeds", "7", "--steps", "250"]
    if args.budget:
        campaign += ["--budget", str(args.budget)]
    return campaign


def runner_command(runner, server, qdrant, campaign):
    return [
        str(runner),
        "model",
        "--binary",
        str(server),
        "--qdrant-binary",
        str(qdrant.resolve()),
        "--qdrant-commit",
        PIN,
        *campaign,
    ]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant-binary", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int)
    mode.add_argument("--simulate", type=int, help="Run one simulated schedule seed")
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--scenario", help="One named directed scenario, or all")
    parser.add_argument(
        "--budget",
        type=int,
        default=BUDGET,
        help="Seconds to keep starting seeds after the first seven (0: only those)",
    )
    return parser


def supervise(command, env, timeout):
    # Include the runner's children (Qdrant among them) in timeout cleanup,
    # even during reduction.
    with subprocess.Popen(command, cwd=CONF, start_new_session=True, env=env) as process:
        try:
            return process.wait(timeout=timeout)
        finally:
            if process.poll() is None:
                # The runner stops its servers and removes Qdrant's storage.
                process.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=10)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)


def main():
    args = arguments().parse_args()
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    signal.signal(signal.SIGTERM, interrupted)
    campaign = plan(args, seed)
    print(f"Qdrant {PIN} | {' '.join(campaign)}", flush=True)
    runner = CONF / "target/debug/conformance"
    server = ROOT / "zig-out/model/bin/strawmann"
    # Local changes to either engine or the generator can share a Git revision.
    hashes = {
        "qdrant": digest(args.qdrant_binary),
        "strawmann": digest(server),
        "runner": digest(runner),
    }
    print("Executable SHA-256", json.dumps(hashes), flush=True)
    env = {
        **os.environ,
        "MODEL_QDRANT_REVISION": PIN,
        "MODEL_EXECUTABLES": json.dumps(hashes),
    }
    command = runner_command(runner, server, args.qdrant_binary, campaign)
    return supervise(command, env, runner_timeout(args.budget))


if __name__ == "__main__":
    raise SystemExit(main())
