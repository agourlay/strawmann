"""Run a bounded model campaign against a private, pinned Qdrant process."""

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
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


def ports():
    with socket.socket() as http, socket.socket() as grpc:
        for sock in (http, grpc):
            sock.bind(("127.0.0.1", 0))
        return http.getsockname()[1], grpc.getsockname()[1]


def ready(process, http):
    deadline = time.monotonic() + 30
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Qdrant exited during startup ({process.returncode})")
        try:
            with opener.open(f"http://127.0.0.1:{http}/", timeout=1) as response:
                commit = json.load(response)["commit"]
        except OSError:
            time.sleep(0.1)
            continue
        if commit != PIN:
            raise RuntimeError(f"Expected Qdrant {PIN}, got {commit}")
        return
    raise TimeoutError("Qdrant did not start within 30 seconds")


@contextlib.contextmanager
def reference(binary):
    # No inherited storage, cluster, service or config overrides.
    env = {k: v for k, v in os.environ.items() if not k.startswith("QDRANT_")}
    http, grpc = ports()
    env.update(
        RUN_MODE="production",
        QDRANT__TELEMETRY_DISABLED="true",
        QDRANT__SERVICE__HOST="127.0.0.1",
        QDRANT__SERVICE__HTTP_PORT=str(http),
        QDRANT__SERVICE__GRPC_PORT=str(grpc),
        QDRANT__LOG_LEVEL="WARN",
        QDRANT__STORAGE__STORAGE_PATH="./storage",
        QDRANT__STORAGE__SNAPSHOTS_PATH="./snapshots",
    )
    with (
        tempfile.TemporaryDirectory(prefix="model-qdrant-") as directory,
        subprocess.Popen([binary.resolve()], cwd=directory, env=env) as process,
    ):
        try:
            ready(process, http)
            yield f"http://127.0.0.1:{grpc}"
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


# The runner is killed after RUNNER_TIMEOUT. Seeds stop starting at BUDGET,
# which leaves time for the last seed and the reduction of a mismatch.
RUNNER_TIMEOUT = 14 * 60
BUDGET = 9 * 60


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
    with reference(args.qdrant_binary) as url:
        command = [
            str(runner),
            "model",
            "--binary",
            str(server),
            "--qdrant",
            url,
            *campaign,
        ]
        # Include the runner's children in timeout cleanup, even during reduction.
        with subprocess.Popen(
            command, cwd=CONF, start_new_session=True, env=env
        ) as process:
            try:
                return process.wait(timeout=RUNNER_TIMEOUT)
            finally:
                if process.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main())
