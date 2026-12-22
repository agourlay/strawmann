#!/usr/bin/env python3
"""The verification gate: one command that checks everything.

    scripts/check.py                 run every step
    scripts/check.py --list          show the steps
    scripts/check.py --only 'zlint'  run steps whose label matches a regex

The shape follows a lesson learned the hard way elsewhere: a hand-maintained
YAML mirror of a local gate *drifts*. Eight of eighteen checks ended up with no
CI counterpart and nothing reported it, because a mirror has no failure mode --
it just covers less.

So CI invokes this file with `--only`, rather than reimplementing the checks in
YAML. One definition, run twice. `check_ci_covers_gate` fails if a step here has
no `# gate: <label>` marker in the workflow.

This is a gate, not an experiment, so it is Python rather than shell for the
same reason the workload runner is: subprocess handling, regex and structured
output are all things shell does grudgingly.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github/workflows/ci.yml"


@dataclass
class Step:
    label: str
    why: str
    argv: list[str]
    cwd: Path = ROOT
    #: A step CI cannot run (needs a dataset, a live engine, a quiet host).
    local_only: bool = False


def steps() -> list[Step]:
    return [
        Step("format", "zig fmt is not advisory; an unformatted tree makes every diff noisy",
             ["zig", "fmt", "--check", "src", "bench", "build.zig"]),

        # zlint.json names every rule. Up to v0.9 naming any rule disabled the
        # rest; v0.10 runs unnamed rules at their defaults. Either way the
        # canary below is what stops this step from passing vacuously.
        Step("zlint", "lint with every rule named in zlint.json",
             ["zlint", "--deny-warnings"]),

        Step("zlint-not-vacuous", "prove zlint would still fail: a config or a version can "
                                  "silence rules nobody turned off",
             [sys.executable, str(Path(__file__).resolve()), "--canary"]),

        # The Python half of the toolchain. `src/` has zlint and `conformance/`
        # has clippy; the harness that produces every number in the reports had
        # nothing, and the rule set is an explicit `select` in ruff.toml for the
        # same reason zlint's names every rule. Run through `uv` so it is the
        # version bench/uv.lock pins, not whatever is on the machine.
        Step("ruff", "lint the harness against the explicit select in ruff.toml",
             ["uv", "run", "--project", str(ROOT / "bench"), "ruff", "check", "."]),

        Step("zig-test", "the Zig suite, unit and end-to-end over a real socket (2 skip off-host)",
             ["zig", "build", "test"]),

        Step("zig-build", "the release binary must build, not merely typecheck",
             ["zig", "build", "-Doptimize=ReleaseFast"]),

        # The Zig test of the same name takes each kernel's address, and that
        # alone keeps an aligned out-of-line copy in the test binary. Under Zig
        # 0.17 the server binary had none: both kernels were inlined into
        # Probe.scoreRow and the test stayed green (findings 69, decision 2115).
        # So this reads the symbols of the binary zig-build just produced.
        Step("kernel-align", "the release binary keeps the fp32 kernels out of line and on "
                             "a cache line, which the test binary cannot show",
             [sys.executable, str(Path(__file__).resolve()), "--check-kernel-align"]),

        # §6.6.3: "Disassembly of each hot loop is checked into docs/asm/ and
        # diffed in CI." Builds only the per-arm probes, so it takes seconds.
        Step("asm-current", "docs/asm/ is the disassembly the per-arm probes compile to now: "
                            "a silent change in vectorisation is a regression",
             [sys.executable, str(Path(__file__).resolve()), "--check-asm"]),

        Step("model-test", "check saved and generated histories and directed scenarios on a debug server",
             [sys.executable, str(Path(__file__).resolve()), "--check-model"]),

        Step("rust-test", "conformance harness: oracle, differ tiers, relevance metrics",
             ["cargo", "test", "--release", "--quiet"], cwd=ROOT / "conformance"),

        # `-D warnings` rather than a bare run, for the reason the zlint canary
        # exists: `cargo clippy` exits 0 while printing warnings, so a step
        # without it passes just as loudly on a clean tree as on one with
        # twenty-nine lints. The lint set lives in `conformance/Cargo.toml`
        # under `[workspace.lints.clippy]`, and several of its members guard
        # things this project cares about specifically -- `cast_lossless`
        # covers the `as f64` widenings inside the fp64 oracle's own distance
        # kernels, which is the code every recall figure is graded against.
        # `--all-targets` so the tests are linted too; most of the casts were
        # in them.
        Step("rust-clippy", "the conformance lint set in Cargo.toml, enforced rather than "
                            "printed: clippy exits 0 while warning, so this denies",
             ["cargo", "clippy", "--all-targets", "--quiet", "--", "-D", "warnings"],
             cwd=ROOT / "conformance"),

        # Checked rather than trusted: two files sat unformatted on main, so
        # every `cargo fmt` of a change reformatted them too and the diff
        # carried someone else's whitespace.
        Step("rust-fmt", "the conformance crate is rustfmt-clean, so a formatted change "
                         "diffs as its own lines",
             ["cargo", "fmt", "--check"], cwd=ROOT / "conformance"),

        Step("python-syntax", "the experiment drivers must at least parse",
             [sys.executable, str(Path(__file__).resolve()), "--check-syntax"]),

        Step("no-scratchpad-paths", "a session-specific /tmp path in a tracked file is "
                                    "meaningless to anyone else and leaks the machine",
             [sys.executable, str(Path(__file__).resolve()), "--check-paths"]),

        # `bench/results/` is gitignored, so a fresh clone has nothing to check
        # against and this passes with a note. It only bites on a machine that
        # has measured results and a README that disagrees with them. When the
        # measured results themselves are stale (no harness stamp, or two
        # labels from different harness configurations) or unlicensed
        # (`licenses_comparative` false), compare.py prints a `!! WARNING`
        # naming the reason and the tables carry STALE / UNLICENSED banners;
        # the step still passes, so a host holding old results can develop.
        Step("readme-table-current", "the generated tables in README.md and "
                                     "docs/comparison-<dataset>.md must match the measured "
                                     "results, not a transcription of them",
             [str(ROOT / "bench/harness/compare.py"), "--check-published"]),

        # The stdlib half of the harness has unit tests that need no engine,
        # dataset or measured results: the recall-equality rule on ratios, the
        # staleness refusal, the licence banner, wall-clock qps, W11's command
        # shape, the recall join key and the backfill that must not invent an
        # `ef`.
        # Under `uv run` when uv is there (it is what CI installs), because the
        # report tests need the uv project's jinja2/pandas/plotly and skip
        # themselves without it: 45 of 50 tests passing under the bare
        # interpreter looked like the whole suite passing.
        Step("harness-unit", "the harness's refusals and joins behave as documented",
             [sys.executable, str(Path(__file__).resolve()), "--check-harness-unit"]),

        # regression.py is the redline function: it decides whether a
        # difference between two runs is real. Its null test must keep passing,
        # since a detector that reports regressions on an unchanged binary is
        # worse than none.
        Step("regression-null", "the detector must find nothing between two identical runs",
             [sys.executable, str(Path(__file__).resolve()), "--check-regression"]),

        # The doctor is the entry point someone runs first on a new machine. If
        # it crashes, the failure lands on whoever is least equipped to debug
        # it, so it has to at least run end to end.
        Step("doctor", "the environment report must run without crashing",
             [str(ROOT / "scripts/doctor.py"), "--quick", "--json", "--exit-zero"]),

        # procstat turns kernel counters into result rows, and every way it can
        # be wrong produces a plausible number: a restarted engine differencing
        # to nonsense, a cgroup format change parsing to zero, a syscall count
        # presented as a disk figure. Its parsers and delta rules are checked
        # against synthetic input, and against the host's real io.stat when
        # there is one.
        Step("procstat", "the storage and I/O counters must parse and difference correctly",
             [sys.executable, "-m", "unittest", "-q", "test_procstat"], cwd=ROOT / "bench/harness"),

        # perfstat turns `perf stat` output into result rows, and its failure
        # modes are quieter than procstat's: an event the part does not
        # implement, a group perf had to multiplex and therefore extrapolated,
        # and a duration that arrives in milliseconds among a dozen raw counts.
        # Each of them, handled wrongly, is a plausible number rather than an
        # error, and two of them are indistinguishable from a measured zero.
        Step("perfstat", "the hardware counters must parse, and refuse what they could not measure",
             [sys.executable, "-m", "unittest", "-q", "test_perfstat"], cwd=ROOT / "bench/harness"),

        # §8's gate: no performance number without a green conformance row. It
        # has to refuse the five ways it claims to *and* accept a licensed row,
        # or the pipeline it guards is blocked rather than gated.
        Step("results-sink", "the §8 gate must accept a licensed row and refuse the rest",
             [sys.executable, "-m", "unittest", "-q", "test_results_gate"], cwd=ROOT / "bench/harness"),

        # datasets.json is now read by three consumers: datasets.py, the Rust
        # conformance binary via include_str!, and anything driving bfb through
        # `bfb-config`. A malformed or self-inconsistent descriptor should fail
        # here, not at the start of a 9 GB download.
        Step("datasets-descriptor", "the §4.2 dataset descriptor parses and is consistent",
             [str(ROOT / "conformance/datasets/datasets.py"), "list", "--fast"]),

        Step("datasets-self-test", "the fetcher's checksum scaffolding reads the final hop only",
             [str(ROOT / "conformance/datasets/datasets.py"), "self-test"]),

        Step("scripts-unit", "check model runner isolation, import cycles and the snowball translator",
             [sys.executable, "-m", "unittest", "discover", "-q", "-s", str(ROOT / "scripts"),
              "-p", "test_*.py"]),

        # The report path has real dependencies (jinja2, plotly, pandas) pinned
        # by bench/uv.lock. Checking it imports is what catches a lock that no
        # longer resolves, which otherwise surfaces only at the end of a
        # 50-minute sweep when the report is generated.
        Step("report-tooling", "the uv-managed report path must import and render",
             [sys.executable, str(Path(__file__).resolve()), "--check-report"]),

        Step("ci-covers-gate", "every step here must be run by a live CI command, and CI "
                               "must have a trigger that fires without being asked",
             [sys.executable, str(Path(__file__).resolve()), "--check-ci"]),
    ]


# --------------------------------------------------------------------------
# Self-checks, invoked as subprocesses so they appear as ordinary steps
# --------------------------------------------------------------------------

#: One violation per rule `zlint.json` holds at error severity. A rule that
#: a config or a version silences unasked shows here.
ZLINT_CANARY = """\
const std = @import("std");
const never_used: u32 = 1;
pub fn debugPrint() void {
    std.debug.print("unexpected output", .{});
}
fn fail() !void {
    return error.Failed;
}
pub fn swallow() void {
    fail() catch {};
}
pub fn uninitialized() u32 {
    return undefined;
}
"""
ZLINT_CANARY_RULES = ("unused-decls", "no-print", "suppressed-errors", "unsafe-undefined")


def missing_canary_rules(diagnostics: str) -> list[str]:
    """The canary rules absent from zlint's `--format json` output (one
    object per line) at error severity, in `ZLINT_CANARY_RULES` order."""
    seen = set()
    for line in diagnostics.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("level") == "error":
            seen.add(d.get("code"))
    return [r for r in ZLINT_CANARY_RULES if r not in seen]


def canary() -> int:
    """Lint one violation of each canary rule and confirm zlint fails on all.

    Up to zlint v0.9, a `zlint.json` listing three rules as `off` and nothing
    else silently disabled every other rule; a tree in that state reports `0
    errors, 0 warnings` vacuously, and can stay that way for weeks. v0.10 changed
    those semantics, which is the other way a rule goes quiet unasked. A clean
    lint run is only evidence if a deliberate violation would break it.
    """
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "canary.zig").write_text(ZLINT_CANARY)
        r = subprocess.run(["zlint", "-c", str(ROOT / "zlint.json"), "--quiet",
                            "--format", "json", "--no-summary", d],
                           cwd=ROOT, capture_output=True, text=True)
    missing = missing_canary_rules(r.stdout)
    if r.returncode == 0 or missing:
        print(f"zlint exited {r.returncode} on the canary; not reported as errors: "
              f"{', '.join(missing) or 'none'}.", file=sys.stderr)
        print("The config is vacuous for those rules: check zlint.json.", file=sys.stderr)
        return 1
    print(f"ok: zlint rejects the canary under {', '.join(ZLINT_CANARY_RULES)}")
    return 0


def check_syntax() -> int:
    """Every driver parses. Skips dot-directories: `bench/.venv` is 3,700 files
    of someone else's Python and was being parsed on every run."""
    n = 0
    for top in ("bench", "scripts"):
        for p in sorted((ROOT / top).rglob("*.py")):
            if any(part.startswith(".") for part in p.relative_to(ROOT).parts):
                continue
            ast.parse(p.read_text(), filename=str(p))
            n += 1
    print(f"ok: {n} files parse")
    return 0


def check_harness_unit() -> int:
    """The harness unit tests, with the report tests actually run.

    `ReportHostTests` skip without the uv project's dependencies. A skipped
    test is not a passed one, so a run that skips fails here and says why,
    rather than the gate reporting green on the stdlib half alone.
    """
    # Discover every test module, including new suites added after this gate.
    discover = ["-m", "unittest", "discover", "-s", str(ROOT / "bench/harness"),
                "-t", str(ROOT / "bench/harness"), "-p", "test_*.py", "-q"]
    if shutil.which("uv"):
        argv = ["uv", "run", "--project", str(ROOT / "bench"), "python", *discover]
    else:
        argv = [sys.executable, *discover]
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    out = r.stdout + r.stderr
    tail = out.strip().splitlines()[-3:]
    for line in tail:
        print(line)
    if r.returncode != 0:
        print(out[-3000:], file=sys.stderr)
        return 1
    if "skipped" in (tail[-1] if tail else ""):
        print("harness tests were SKIPPED, not passed: the report tests need the uv "
              "project (install uv, then `uv sync --project bench`)", file=sys.stderr)
        return 1
    return 0


def check_paths() -> int:
    """No session-specific scratchpad paths in tracked files."""
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
    bad: list[str] = []
    # Assembled from fragments so this checker does not match itself. The
    # previous pattern anchored on `\d+` after the prefix and so missed a path
    # written with literal dots in a comment — which is exactly the shape a
    # human types when quoting a path they are half-anonymising, and is how one
    # survived in `regression.py` through every run of this gate.
    session_tmp = "/tmp/" + "claude-"
    home_ws = "/home/" + "[a-z]+/Workspace"
    pattern = re.compile(f"{re.escape(session_tmp)}|{home_ws}")
    for rel in tracked:
        p = ROOT / rel
        if not p.is_file() or p.suffix in {".png", ".bin"}:
            continue
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                bad.append(f"{rel}:{i}: {line.strip()[:90]}")
    if bad:
        print("machine-specific paths in tracked files:", file=sys.stderr)
        for b in bad[:10]:
            print(f"  {b}", file=sys.stderr)
        return 1
    print(f"ok: {len(tracked)} tracked files, no scratchpad paths")
    return 0


RELEASE_BINARY = ROOT / "zig-out/bin/strawmann"
_LANES = re.compile(r"f32 lanes / accumulators: (\d+) / (\d+)")


def native_kernels(probe_text: str) -> tuple[str, ...] | None:
    """The kernels whose `align(64)` is load-bearing, by the symbol names Zig
    gives them, at the width this build compiled: the fp32 ones (findings 69)
    and PQ's ADC loop, which laion 1111 measured 6.4% slower once a rewrite
    of its caller left it inlined across three cache lines (af8bf2d).

    The width is the build host's (`-Dcpu=native`): `Dot(16,8)` on an AVX-512
    host, `Dot(8,8)` on an AVX2 one. Naming the 16-lane kernels failed CI on
    every runner without AVX-512, so the binary's own `--probe` says which.
    """
    m = _LANES.search(probe_text)
    if m is None:
        return None
    lanes, acc = m.groups()
    return (f"dist.dot_f32.Dot({lanes},{acc}).call", f"dist.l2_f32.Euclid({lanes},{acc}).call",
            "dist.pq_adc.Pq8Adc.score")


def kernel_alignment(nm_text: str, names: tuple[str, ...], align: int = 64) -> list[str]:
    """What is wrong with each kernel in `nm` output, or nothing.

    A missing symbol means the compiler inlined it, which is the 0.17 failure:
    the attribute is silently dropped with the function.
    """
    addr: dict[str, int] = {}
    for line in nm_text.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) == 3 and parts[1] in "tT":
            addr[parts[2]] = int(parts[0], 16)
    bad = []
    for name in names:
        if name not in addr:
            bad.append(f"{name}: no symbol, so it was inlined and its align({align}) is gone")
        elif addr[name] % align:
            bad.append(f"{name}: at {addr[name]:#x}, {addr[name] % align} bytes past a "
                       f"{align}-byte line")
    return bad


def check_kernel_align(binary: Path = RELEASE_BINARY) -> int:
    if not binary.exists():
        print(f"{binary} not built: run the zig-build step first", file=sys.stderr)
        return 1
    probe = subprocess.run([str(binary), "--probe", "--no-bandwidth-probe"],
                           capture_output=True, text=True)
    names = native_kernels(probe.stdout)
    if names is None:
        print("`strawmann --probe` printed no `f32 lanes / accumulators` line, so the "
              "kernels' names are unknown", file=sys.stderr)
        return 1
    r = subprocess.run(["nm", str(binary)], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr.strip(), file=sys.stderr)
        return 1
    bad = kernel_alignment(r.stdout, names)
    for b in bad:
        print(b, file=sys.stderr)
    if not bad:
        print(f"ok: {', '.join(names)} out of line and 64-byte aligned")
    return 1 if bad else 0


def check_asm() -> int:
    """Build the disassembly probes, then diff `docs/asm/` against them."""
    built = subprocess.run(["zig", "build", "asm-probes"], cwd=ROOT)
    if built.returncode != 0:
        return built.returncode
    return subprocess.run([sys.executable, str(ROOT / "bench/isa/dump_asm.py"), "--check"],
                          cwd=ROOT).returncode


def check_report() -> int:
    """The report tooling imports and its template renders.

    `uv run` syncs from the lock first, so this also proves the lock resolves on
    this machine. A missing `uv` is reported rather than failed: the engine and
    every measurement work without it, and only the HTML report does not.
    """
    if not shutil.which("uv"):
        print("!! uv not installed; report tooling not checked "
              "(install uv, then `uv sync --project bench`)")
        return 0
    r = subprocess.run(
        ["uv", "run", "--project", str(ROOT / "bench"), "python", "-c",
         ("import sys; sys.path.insert(0, 'bench/harness'); import report; "
         "from jinja2 import Environment, FileSystemLoader; "
         "e = Environment(loader=FileSystemLoader('bench/harness/templates')); "
         "e.get_template('report.html.j2'); print('ok')")],
        cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print("report tooling failed to load:", file=sys.stderr)
        print((r.stderr or r.stdout).strip()[-700:], file=sys.stderr)
        return 1
    print("ok: report.py imports and report.html.j2 parses")
    return 0


def check_regression() -> int:
    """Synthetic null test: identical rows in, no verdict out.

    Uses fabricated rows rather than measured ones so it runs on any machine,
    including CI, where `bench/results/` is empty. It checks the decision rule,
    not the engine: given a difference inside the noise floor, the answer must
    be "inconclusive", and given one far outside it, "regression".
    """

    reg = ROOT / "bench/harness/regression.py"
    if not reg.exists():
        print("regression.py missing", file=sys.stderr)
        return 1

    def rows(vals):
        return json.dumps([{"id": k, "status": "ok", "seconds": 1, "load_start": 0,
                            "load_end": 0, "foreign": "", "qps": v, "rps": v,
                            "detail": ""} for k, v in vals.items()])

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        noise = base / "noise.json"
        noise.write_text(json.dumps({
            "rsd": {"A": 0.05, "B": 0.05}, "reps": {"A": 5, "B": 5},
            # The engine the floor was measured on: regression.py refuses a
            # floor that does not say (compare.floor_covers' rule).
            "arms": ["strawmann"],
            "source": "synthetic", "discarded": []}))
        results = base / "bench/results"
        for label, vals in (("old", {"A": 1000.0, "B": 1000.0}),
                            # A is +4%, inside 3 sigma (15%). B is -50%, far outside.
                            ("new", {"A": 1040.0, "B": 500.0})):
            d = results / label
            d.mkdir(parents=True)
            (d / "rows.json").write_text(rows(vals))
            (d / "run.json").write_text(json.dumps({"engine_comm": "strawmann"}))

        env = dict(os.environ, STRAWMANN_ROOT=str(base), NO_COLOR="1")
        r = subprocess.run([str(reg), "old", "new", "--noise", str(noise)],
                           capture_output=True, text=True, env=env)
        out = r.stdout
        problems = []
        for line in out.splitlines():
            if line.strip().startswith("A ") and "inconclusive" not in line:
                problems.append(f"A moved 4% inside a 15% threshold but was not "
                                f"inconclusive: {line.strip()}")
            if line.strip().startswith("B ") and "REGRESSION" not in line:
                problems.append(f"B halved but was not called a regression: {line.strip()}")
        if "1 regression(s)" not in out:
            problems.append("expected exactly 1 regression in the summary")
        if problems:
            print("regression detector misbehaved:", file=sys.stderr)
            for p in problems:
                print(f"  {p}", file=sys.stderr)
            print(out, file=sys.stderr)
            return 1
    print("ok: inside-noise reads inconclusive, outside-noise reads regression")
    return 0


def ci_triggers(ci_text: str) -> set[str]:
    """The event names under the workflow's `on:` key.

    Comment lines are skipped, which is the whole point: the events that
    re-enabled per-push CI sat in a comment block for weeks, and a coverage
    check reading the file as text cannot tell those from the live ones.
    """
    lines = ci_text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.rstrip() == "on:")
    except StopIteration:
        return set()
    events = set()
    for ln in lines[start + 1:]:
        bare = ln.strip()
        if not bare or bare.startswith("#"):
            continue
        if not ln[:1].isspace():          # back to column 0: `on:` is over
            break
        if ln[:2] == "  " and ln[2:3] not in (" ", "-"):
            events.add(bare.split(":", 1)[0].strip())
    return events


def ci_only_patterns(ci_text: str) -> list[str]:
    """Every `--only <regex>` a live `run:` line in the workflow passes.

    Read from the commands rather than from the `# gate:` comments beside them.
    A comment outlives the step it describes, so a marker is documentation and
    this is the check: delete a step and its coverage goes with it.
    """
    pats = []
    for ln in ci_text.splitlines():
        bare = ln.strip()
        if not bare or bare.startswith("#"):
            continue
        for m in re.finditer(r"--only\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))", bare):
            pats.append(next(g for g in m.groups() if g is not None))
    return pats


def check_ci() -> int:
    """Every gate step must be run by a CI step, and CI must actually fire.

    Two failures this used to miss, both of them live at the time it was
    rewritten. It matched `# gate: <label>` as a substring of the file, so a
    marker in a comment block counted as coverage; and it never looked at
    `on:`, so it reported "all 21 gate steps are covered by CI" for a workflow
    triggered only by `workflow_dispatch`, which had never run once.
    """
    if not CI.exists():
        print(f"no CI workflow at {CI}", file=sys.stderr)
        return 1
    ci_text = CI.read_text()

    auto = ci_triggers(ci_text) - {"workflow_dispatch"}
    if not auto:
        print("the CI workflow has no automatic trigger: every step below can be "
              "covered on paper and never run.", file=sys.stderr)
        print("Add `push:` (and `pull_request:`) under `on:`.", file=sys.stderr)
        return 1

    pats = ci_only_patterns(ci_text)
    uncovered = [s.label for s in steps()
                 if not s.local_only
                 and not any(re.search(p, s.label) for p in pats)]
    if uncovered:
        print("gate steps no CI command runs:", file=sys.stderr)
        for m in uncovered:
            print(f"  {m}", file=sys.stderr)
        print("\nAdd a CI step running `scripts/check.py --only '<label>'`, with a",
              file=sys.stderr)
        print("`# gate: <label>` comment beside it for the reader. Do not reimplement",
              file=sys.stderr)
        print("the check in YAML: a hand-maintained mirror has no failure mode, it",
              file=sys.stderr)
        print("just covers less.", file=sys.stderr)
        return 1

    unmarked = [s.label for s in steps()
                if not s.local_only and f"# gate: {s.label}" not in ci_text]
    if unmarked:
        print("gate steps run by CI but not marked for the reader:", file=sys.stderr)
        for m in unmarked:
            print(f"  {m}  (add `# gate: {m}` beside the step that runs it)",
                  file=sys.stderr)
        return 1

    stray = [p for p in pats if not any(re.search(p, s.label) for s in steps())]
    if stray:
        print("CI runs `--only` patterns matching no gate step:", file=sys.stderr)
        for p in stray:
            print(f"  {p}", file=sys.stderr)
        print("\nA renamed step leaves CI running nothing under the old name.",
              file=sys.stderr)
        return 1

    print(f"ok: all {len(steps())} gate steps are run by CI, on {sorted(auto)}")
    return 0


def check_model() -> int:
    from model_differential import digest

    # Separate prefix keeps the release binary used for benchmarks intact.
    build = subprocess.run(["zig", "build", "server", "simulator", "--prefix", "zig-out/model"], cwd=ROOT)
    if build.returncode:
        return build.returncode
    conf = ROOT / "conformance"
    build = subprocess.run(
        ["cargo", "build", "--locked", "--bin", "conformance", "--message-format=json-render-diagnostics"],
        cwd=conf, stdout=subprocess.PIPE, text=True,
    )
    if build.returncode:
        return build.returncode
    # Cargo can redirect its target directory. Hash and invoke the artifact
    # from this build even when an older default build is still present.
    runner, = (
        Path(message["executable"])
        for message in map(json.loads, build.stdout.splitlines())
        if message.get("reason") == "compiler-artifact" and message.get("executable")
        and message["target"]["name"] == "conformance"
    )
    simulator = ROOT / "zig-out/model/bin/strawmann-sim"
    server = ROOT / "zig-out/model/bin/strawmann"
    hashes = {name: digest(path) for name, path in (
        ("runner", runner), ("simulator", simulator), ("strawmann", server)
    )}
    env = {**os.environ, "MODEL_EXECUTABLES": json.dumps(hashes)}
    dss = [runner, "model", "--dss", simulator]
    # Replay forces every choice, so it cannot detect accidental entropy
    # in the scheduler. Also generate the same seed in two fresh processes.
    with tempfile.TemporaryDirectory(prefix="model-dss-") as directory:
        paths = [Path(directory) / name for name in ("first.json", "second.json")]
        for path in paths:
            trial = subprocess.run([*dss, "--seed", "0", "--save-dss", path], cwd=conf, env=env, timeout=180)
            if trial.returncode:
                return trial.returncode
        if paths[0].read_bytes() != paths[1].read_bytes():
            failures = conf / "target/model-failures"
            failures.mkdir(parents=True, exist_ok=True)
            saved = Path(tempfile.mkdtemp(prefix="dss-repeat-", dir=failures))
            for path in paths:
                shutil.copyfile(path, saved / path.name)
            print(f"DSS seed 0 generated different schedules. Saved both in {saved}", file=sys.stderr)
            return 1
        for args in (
            ["--replay", paths[0]],
            ["--seed", "0", "--allocation-sweep"],
            ["--seed", "0", "--seeds", "32", "--dss-coverage"],
            ["--workload-seed", "9", "--fault-seed", "27", "--schedule-seed", "4",
             "--seeds", "1", "--explore", "6"],
        ):
            trial = subprocess.run([*dss, *args], cwd=conf, env=env, timeout=180)
            if trial.returncode:
                return trial.returncode
    return subprocess.run([runner, "model", "--binary", server], cwd=conf, env=env).returncode


def internal_checks() -> dict[str, object]:
    """The checks a step runs as `check.py --<name>`, by flag. Hidden from
    `--help`: a person runs them through `--only <step>`."""
    return {"check-model": check_model, "canary": canary, "check-paths": check_paths, "check-ci": check_ci,
            "check-report": check_report, "check-regression": check_regression,
            "check-syntax": check_syntax, "check-harness-unit": check_harness_unit,
            "check-kernel-align": check_kernel_align, "check-asm": check_asm}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="The verification gate: every step, or those --only names.")
    ap.add_argument("--list", action="store_true", help="show the steps and what each checks")
    ap.add_argument("--only", metavar="REGEX",
                    help="run the steps whose label matches REGEX (see --list)")
    checks = internal_checks()
    for flag in checks:
        ap.add_argument(f"--{flag}", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    for flag, check in checks.items():
        if getattr(args, flag.replace("-", "_")):
            return check()

    todo = steps()
    if args.only:
        rx = re.compile(args.only)
        todo = [s for s in todo if rx.search(s.label)]
        if not todo:
            print(f"no step matches {args.only!r}", file=sys.stderr)
            return 2

    if args.list:
        for s in steps():
            print(f"  {s.label:<20} {s.why}")
        return 0

    failed: list[str] = []
    for s in todo:
        print(f"\n=== {s.label} ===\n    {s.why}", flush=True)
        t0 = time.monotonic()
        try:
            r = subprocess.run(s.argv, cwd=s.cwd, capture_output=True, text=True)
        except OSError as exc:
            # A missing tool (zig, zlint, uv, cargo) raised FileNotFoundError
            # here and crashed the gate, so the later steps went unrun and
            # unreported. The step fails with the reason; the gate goes on.
            r = subprocess.CompletedProcess(s.argv, 127, "", f"could not run {s.argv[0]}: {exc}")
        secs = time.monotonic() - t0
        if r.returncode == 0:
            print(f"    ok in {secs:.1f}s")
            # A passing step may still have something to say (`!!` lines):
            # readme-table-current passes on stale or unlicensed results and
            # says why. Swallowing that would make the pass look clean.
            for line in (r.stdout + r.stderr).splitlines():
                if line.startswith("!!"):
                    print(f"      {line}")
        else:
            failed.append(s.label)
            print(f"    FAILED in {secs:.1f}s")
            for line in (r.stdout + r.stderr).strip().splitlines()[-15:]:
                print(f"      {line}")

    print()
    if failed:
        print(f"{len(failed)} of {len(todo)} steps failed: {', '.join(failed)}")
        return 1
    print(f"all {len(todo)} steps passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
