#!/usr/bin/env python3
"""Measure the model tester: put known bugs back, one at a time, and report
which ones its campaigns catch.

Each entry of conformance/model-mutants.json is one replacement in the server's
source that brings a fixed bug back. It is applied to a copy of the working
tree, never to the tree itself, and the copy's server and simulator run the
campaigns `model-test` runs. The unchanged source runs first: a tester that
fails on it says nothing about a mutant.

A mutant is caught when a stage saved a failure. A stage that fails without
one (a timeout, a server that did not start) says nothing about the tester.

An entry with `missed` says why the campaigns cannot catch it yet. The run
fails when a mutant's result is not the one its entry expects, either way.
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


def judge(code, log, artifacts):
    """(whether the stage caught the mutant, why it failed), None if it passed.
    The runner saves every failure it finds, innermost cause last. Without a
    saved one the log's last line says what kept the stage from finishing."""
    if code == 0:
        return None
    saved = sorted(artifacts.glob("*/error.txt"))
    if not saved and code is None:
        return False, "timed out"
    return bool(saved), last_line(saved[0].read_text() if saved else log)


def last_line(text):
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return (lines or ["no output"])[-1][:200]


def verdict(mutant, failed):
    """(what to print, whether it is what the entry expects)."""
    known = mutant.get("missed")
    if any(caught for caught, _ in failed.values()):
        return ("CAUGHT, remove its `missed`" if known else "caught"), not known
    if failed:
        return "INCONCLUSIVE, a stage failed without a saved failure", False
    return (f"missed, as expected: {known}" if known else "MISSED"), bool(known)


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
    """({stage: `judge` of it if it failed}, seconds), or None for the first when the
    mutant did not build: that is a broken entry, not a caught bug."""
    name = mutant["name"] if mutant else "unchanged"
    tree, start = args.work / name, time.monotonic()
    tree.mkdir(parents=True, exist_ok=True)
    prepare(tree, mutant)
    built = subprocess.run(["zig", "build", "server", "simulator", "-j4", "--prefix", "out"], cwd=tree,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if built.returncode:
        print(f"{name} does not build:\n{built.stdout[-2000:]}", file=sys.stderr)
        return None, time.monotonic() - start
    running = {}
    for stage, command in stages(runner, tree / "out", tree / "failures", args.seeds, args.steps).items():
        log = (tree / f"{stage}.log").open("w+")
        running[stage] = (subprocess.Popen(command, cwd=CONF, stdout=log, stderr=subprocess.STDOUT), log)
    failed = {}
    for stage, (process, log) in running.items():
        try:
            code = process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait()
            code = None
        log.seek(0)
        if judged := judge(code, log.read(), tree / "failures" / stage):
            failed[stage] = judged
        log.close()
    return failed, time.monotonic() - start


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
    broken, _ = trial(None, runner, args)
    if broken is None:
        return 2
    if broken:
        print(f"the unchanged source fails, so no mutant can be judged: {broken}", file=sys.stderr)
        return 2
    caught = wrong = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        results = pool.map(lambda m: trial(m, runner, args), mutants)
        for mutant, (failed, seconds) in zip(mutants, results, strict=True):
            text, expected = verdict(mutant, failed) if failed is not None else ("BROKEN", False)
            caught += any(hit for hit, _ in (failed or {}).values())
            wrong += not expected
            print(f"{mutant['name']}  ({seconds:.0f} s)  {text}", flush=True)
            for stage, (_, why) in (failed or {}).items():
                print(f"          {stage}: {why}", flush=True)
    print(f"\n{caught} of {len(mutants)} caught, {wrong} not as expected")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
