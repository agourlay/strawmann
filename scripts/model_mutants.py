#!/usr/bin/env python3
"""Measure the model tester: put known bugs back, one at a time, and report
which ones its campaigns catch.

Each entry of conformance/model-mutants.json is one replacement in the server's
source that brings a fixed bug back. It is applied to a copy of the working
tree, never to the tree itself, and the copy's server and simulator run the
campaigns `model-test` runs. The unchanged source runs first: a tester that
fails on it says nothing about a mutant.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "conformance"
MUTANTS = CONF / "model-mutants.json"
#: What `zig build server simulator` reads.
SOURCES = ("build.zig", "build.zig.zon", "src", "bench/micro", "bench/graphdiff", "bench/isa")
WORK = Path.home() / ".cache/strawmann/mutants"
TIMEOUT = 300


def load(path=MUTANTS):
    return json.loads(path.read_text())


def mutate(source, mutant):
    """`source` with the bug in it. The text must occur exactly once: zero
    times is a mutant the code has moved away from, and it would pass for one
    the tester missed."""
    n = source.count(mutant["old"])
    if n != 1:
        raise ValueError(f"{mutant['name']}: its text occurs {n} times in {mutant['file']}, not once")
    return source.replace(mutant["old"], mutant["new"])


def stages(runner, prefix, artifacts, seeds, steps):
    base = [str(runner), "model", "--shrink-attempts", "0", "--artifacts"]
    return {
        "simulator": [*base, str(artifacts / "simulator"), "--dss", str(prefix / "bin/strawmann-sim"),
                      "--seed", "0", "--seeds", "32"],
        "live": [*base, str(artifacts / "live"), "--binary", str(prefix / "bin/strawmann"),
                 "--seeds", str(seeds), "--steps", str(steps)],
    }


def reason(log, artifacts):
    """What failed, innermost cause last as the runner saves it; without a
    saved failure (a crash before one, a refused start) the log's last line."""
    saved = sorted(artifacts.glob("*/error.txt"))
    text = saved[0].read_text() if saved else log
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return (lines or ["no output"])[-1][:200]


def prepare(tree, mutant):
    files = subprocess.run(["git", "ls-files", "-z", "--", *SOURCES], cwd=ROOT, check=True,
                           stdout=subprocess.PIPE, text=True).stdout.split("\0")
    for old in (*SOURCES, "failures"):
        path = tree / old
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    for name in filter(None, files):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tree / name)
    if mutant:
        path = tree / mutant["file"]
        path.write_text(mutate(path.read_text(), mutant))


def trial(mutant, runner, args):
    """(name, {stage: reason it failed}, seconds), or an exception when the
    mutant did not build: that is a broken entry, not a caught bug."""
    name = mutant["name"] if mutant else "unchanged"
    tree, start = args.work / name, time.monotonic()
    tree.mkdir(parents=True, exist_ok=True)
    prepare(tree, mutant)
    built = subprocess.run(["zig", "build", "server", "simulator", "-j4", "--prefix", "out"], cwd=tree,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if built.returncode:
        raise RuntimeError(f"{name} does not build:\n{built.stdout[-2000:]}")
    running = {}
    for stage, command in stages(runner, tree / "out", tree / "failures", args.seeds, args.steps).items():
        log = (tree / f"{stage}.log").open("w+")
        running[stage] = (subprocess.Popen(command, cwd=CONF, stdout=log, stderr=subprocess.STDOUT), log)
    caught = {}
    for stage, (process, log) in running.items():
        try:
            code = process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait()
            code = "timeout"
        log.seek(0)
        if code:
            caught[stage] = "timed out" if code == "timeout" else reason(
                log.read(), tree / "failures" / stage)
        log.close()
    return name, caught, time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="names to run, a regular expression")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=7)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    mutants = [m for m in load() if re.search(args.only or "", m["name"])]
    if not mutants:
        parser.error(f"no mutant matches {args.only!r}")
    if subprocess.run(["cargo", "build", "--locked", "--bin", "conformance"], cwd=CONF).returncode:
        return 2
    runner = CONF / "target/debug/conformance"
    _, broken, _ = trial(None, runner, args)
    if broken:
        print(f"the unchanged source fails, so no mutant can be judged: {broken}", file=sys.stderr)
        return 2
    missed = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        for name, caught, seconds in pool.map(lambda m: trial(m, runner, args), mutants):
            missed += not caught
            print(f"{'caught' if caught else 'MISSED'}  {name}  ({seconds:.0f} s)", flush=True)
            for stage, why in caught.items():
                print(f"          {stage}: {why}", flush=True)
    print(f"\n{len(mutants) - missed} of {len(mutants)} caught")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
