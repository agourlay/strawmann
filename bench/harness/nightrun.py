#!/usr/bin/env python3
"""An unattended publication run, scheduled for a quiet hour.

    python3 bench/harness/nightrun.py 2026-09-10 sift1m
    OVERSAMPLING_POLICY=matched python3 bench/harness/nightrun.py 2026-09-24 dbpedia-openai-1m
    systemd-run --user --on-calendar='2026-09-10 04:00:00' \\
        --unit=strawmann-night-20260910 -p WorkingDirectory=$PWD \\
        /usr/bin/python3 bench/harness/nightrun.py 2026-09-10 sift1m

Why a systemd --user timer and not a Claude session's cron: the §7.1 gate
counts the CLI's idle CPU as foreign load (findings 44), so the run must not
need a session open.

What this adds around `fullrun.py`, which does the measuring:

- labels stamped with the date, so a night never merges into a published set,
  and one run per night directory;
- `night.log`, with the provenance a reader reaches for first;
- `--wait-for-gate`, so a busy host is asked again rather than refused;
- a copy of the report beside the log;
- a headless `claude -p`, given no editor, writing `analysis.md`:
  every warning, refusal and note, with its cause. The prompt is
  `nightrun-analysis.md` next to this file.

Waiting for the gate and finding the latency reference used to live here too,
as a loop that relaunched `fullrun.py` per ask and grepped its output, and a
helper that parsed a resolver's stdout for a number. Both are `fullrun.py`'s
now (`wait_until_admitted`, and `auto` reading the previous pair of the
family), where a hand run gets them as well.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import results_io

import engines
import paths
import provenance

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

#: Exit codes a caller can tell apart, both before anything runs.
EXIT_LOG_EXISTS = 96
EXIT_NO_QDRANT = 97
EXIT_NO_NIGHT = 95
EXIT_REFUSED = 94

#: How long `fullrun.py` asks a busy host again before giving up: two hours.
WAIT_FOR_GATE_MIN = float(os.environ.get("WAIT_FOR_GATE_MIN", 120))

#: What the analysis may run: no editor, and commands that read. Not a sandbox:
#: `python3`, `uv run` and `sed` can write, and only the prompt says not to.
ANALYSIS_TOOLS = ",".join([
    "Read", "Grep", "Glob", "Bash(cat:*)", "Bash(grep:*)", "Bash(head:*)",
    "Bash(tail:*)", "Bash(ls:*)", "Bash(wc:*)", "Bash(sed -n:*)", "Bash(python3:*)",
    "Bash(uv run:*)", "Bash(git status:*)", "Bash(git diff:*)", "Bash(git log:*)",
    "Bash(jq:*)", "Bash(ps:*)", "Bash(pgrep:*)"])

#: A dataset's label family. Anything else is `<dataset>-perf`.
FAMILIES = {"sift1m": "sift-perf",
            "dbpedia-openai-100K-1536-angular": "dbp100k-perf",
            "dbpedia-openai-1m": "dbp1m-perf",
            "laion-small-clip": "laion-perf",
            "h-and-m-2048-angular-filters": "hnm-perf",
            "industrial-title-granite-768": "industrial-perf"}


def child_env() -> dict[str, str]:
    """The environment every child runs in.

    systemd --user starts us with a minimal PATH, so uv, cargo, claude and the
    pyenv interpreter `fullrun.py` has always run under are put back in front.
    """
    home = os.environ["HOME"]
    path = ":".join([f"{home}/.local/bin", f"{home}/.pyenv/shims", f"{home}/.cargo/bin",
                     "/usr/local/bin", "/usr/bin", "/bin"])
    return {**os.environ, "PATH": path}


def family(dataset: str, features_only: bool = False) -> str:
    """A dataset's label family. A `--features-only` night is its own family
    (`-perf` becomes `-feat`), so it never becomes the previous pair a full
    night takes its reference from."""
    fam = FAMILIES.get(dataset, f"{dataset}-perf")
    return fam.removesuffix("-perf") + "-feat" if features_only else fam


def rps_reference_line(dataset: str, features_only: bool, override: str | None,
                       pair: tuple[str, str] | None) -> str:
    """night.log's line on the reference the open-loop arms will use.

    The feature tables have no open-loop row, like a text corpus's: 1214's
    features nights logged "no previous sift-perf pair", a refusal that could
    not happen, in the wrong family.
    """
    if override == "none":
        return ("rps reference: none, from $RPS_REFERENCE: each engine is offered a "
                "fraction of its own saturation, and the report refuses the "
                "cross-engine latency read")
    if override:
        return f"rps reference: {override} q/s, from $RPS_REFERENCE"
    if paths.is_text(dataset):
        return f"rps reference: none needed, {dataset}'s table has no open-loop row"
    if features_only:
        return "rps reference: none needed, the feature tables have no open-loop row"
    if pair:
        return f"rps reference: `auto`, from {' / '.join(pair)}"
    return (f"rps reference: no previous {family(dataset)} pair, so each engine uses "
            f"its own saturation (the report refuses the cross-engine latency read)")


def labels(date: str, dataset: str, features_only: bool = False) -> tuple[str, str]:
    """This night's two labels, `sm-<family>-MMDD` and `qd-<family>-MMDD`."""
    tag = date[5:7] + date[8:10]
    fam = family(dataset, features_only)
    return f"sm-{fam}-{tag}", f"qd-{fam}-{tag}"


class Log:
    """`night.log`, one timestamped line per event, appended."""

    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str) -> None:
        with self.path.open("a") as f:
            f.write(f"{dt.datetime.now().astimezone():%Y-%m-%d %H:%M:%S} {msg}\n")


def git(args: list[str], cwd: Path) -> str | None:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    # Trailing only: `status --short` puts the meaning in leading columns, and a
    # stripped ` M src/...` first line read as the document `rc/...`.
    return r.stdout.rstrip() if r.returncode == 0 else None


def qdrant_provenance(binary: Path) -> str:
    """The log line for the Qdrant binary: path, sha256 and the checkout's commit.

    The checkout's HEAD is not evidence about the binary. On 2026-09-23 this
    line read `commit=63c6a797d` for a binary built at an earlier commit, and
    `run.json` carried the same claim, so the line says when the binary is
    older than the commit. The verdict is `provenance`'s, the one `fullrun.py`
    records.
    """
    side = provenance.binary_sidecar(binary)
    commit = (provenance.git_head(binary.parent, short=True)
              or (f"{side['commit']} ({side['commit_source']})" if side.get("commit") else None)
              or "not in a git tree; fullrun reads it from the server banner into run.json")
    predates = (" (BINARY PREDATES THIS COMMIT; sha256 is the identity that holds)"
                if provenance.qdrant_binary_predates_head(binary) else "")
    digest = (provenance.file_digest(binary) or "?")[:16]
    return f"qdrant binary {binary} sha256={digest} commit={commit}{predates}"


def night_dir(root: Path, date: str, dataset: str, features_only: bool = False) -> Path:
    """A run's own directory, by date *and* dataset.

    By date alone until 2026-09-27, when a laion-small-clip run on the day of
    that morning's dbpedia-openai-1m night found `night-20260927` taken and
    refused, correctly, to share its log. Directories from before keep the
    date-only name.
    """
    tail = "-features" if features_only else ""
    return root / "bench/results" / f"night-{date.replace('-', '')}-{dataset}{tail}"


def qdrant_build_recorded(meta_path: Path) -> str | None:
    """The Qdrant build the run recorded, for the line the pre-run one could not
    finish: before the server runs, a binary outside a git tree has no commit to
    read, and `run.json` then carries the one its banner named."""
    q = results_io.read_json(meta_path).get("qdrant") or {}
    if not q.get("commit"):
        return None
    return f"qdrant build {q['commit']} ({q.get('commit_source') or 'checkout'}, run.json)"


def newest_report(results: Path, dataset: str, sm: str, qd: str) -> Path | None:
    pages = sorted(results.glob(f"report-{dataset}-{sm}-vs-{qd}-*.html"),
                   key=lambda p: p.stat().st_mtime)
    return pages[-1] if pages else None


def keep_report(root: Path, night: Path, dataset: str, sm: str, qd: str,
                log: Log) -> Path | None:
    """Find the run's report, render it if the run did not, and keep a copy.

    A copy, not just the path. The stamped name comes from the newest arm's
    `started` (`report.run_stamp`), so any later re-render of the same pair
    writes the same file: on 2026-09-23 a session re-rendered at 07:04 and the
    07:00 artifact was gone, with only `report.path` pointing at what was now
    a different file. The copy beside the log is what the run produced.
    """
    results = root / "bench/results"
    report = newest_report(results, dataset, sm, qd)
    if report is None and all((results / x / "rows.json").is_file() for x in (sm, qd)):
        log("no report from render; running report.py by hand")
        with (night / "report_by_hand.out").open("w") as f:
            rc = subprocess.run(["uv", "run", "--project", "bench", "bench/harness/report.py",
                                 sm, qd], cwd=root, stdout=f, stderr=subprocess.STDOUT,
                                env=child_env()).returncode
        log(f"report.py exited {rc}")
        report = newest_report(results, dataset, sm, qd)
    log(f"report: {report or 'none'}")
    (night / "report.path").write_text(f"{report or 'none'}\n")
    if report is not None:
        shutil.copy2(report, night / report.name)
        log(f"report copied into {night}")
    return report


#: How long the headless analysis may take. Generous (a long one ran about
#: 40 min), but bounded: a hung `claude` blocked every corpus chained after it.
ANALYSIS_TIMEOUT_S = float(os.environ.get("ANALYSIS_TIMEOUT_S", 2 * 3600))


def analyse(root: Path, night: Path, dataset: str, sm: str, qd: str, prev: str | None,
            log: Log, timeout_s: float | None = None) -> bool:
    """Headless `claude -p` writes `analysis.md`; whether it finished one.

    Killed after `ANALYSIS_TIMEOUT_S`; what it streamed by then is still
    read, and the log says it timed out."""
    limit = ANALYSIS_TIMEOUT_S if timeout_s is None else timeout_s
    claude = shutil.which("claude", path=child_env()["PATH"])
    if claude is None:
        log("no claude on PATH; analysis skipped")
        return False
    log("analysis starting")
    prompt = (HERE / "nightrun-analysis.md").read_text()
    for key, value in (("@SM@", sm), ("@QD@", qd), ("@DATASET@", dataset),
                       ("@DIR@", str(night.relative_to(root))), ("@PREV@", prev or "")):
        prompt = prompt.replace(key, value)
    out, err = night / "analysis.md", night / "analysis.err"
    stream = night / "analysis.jsonl"
    with stream.open("w") as fo, err.open("w") as fe:
        try:
            rc = subprocess.run([claude, "-p", prompt, "--output-format", "stream-json",
                                 "--verbose", "--allowedTools", ANALYSIS_TOOLS],
                                cwd=root, stdout=fo, stderr=fe, env=child_env(),
                                timeout=limit).returncode
        except subprocess.TimeoutExpired:
            log(f"analysis timed out after {limit:.0f} s and was killed")
            rc = "timeout"
    text = analysis_text(stream.read_text(errors="replace"))
    if not text.strip():
        # A redo that fails must not cost the analysis that was already there.
        log(f"analysis exited {rc} with no text; {out.name} left as it was "
            f"(every message in {stream.name})")
        return False
    tmp = out.with_suffix(".md.tmp")
    tmp.write_text(text)
    tmp.replace(out)
    lines = text.count("\n")
    log(f"analysis exited {rc} ({lines} lines in {out}; every message in {stream.name})")
    return rc == 0


def default_qdrant_binary(root: Path) -> Path:
    """A Qdrant checkout beside this one, as `workloads` finds bfb's, rather
    than a path under one user's home."""
    return root.parent / "qdrant/target/release/qdrant"


def analysis_text(stream: str) -> str:
    """The write-up in a `claude -p --output-format stream-json` transcript.

    The longest text the session produced, not its last. `--output-format
    text` keeps only the final message, and 0927's final message was a
    one-line reply to a background task's late notification, sent after the
    42,000-character analysis it had just written; the analysis was
    recovered from the session's transcript by hand. The analysis is one
    document by the prompt's own instruction, so the longest message is it.
    """
    texts = []
    for line in stream.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "result" and isinstance(event.get("result"), str):
            texts.append(event["result"])
        elif event.get("type") == "assistant":
            for block in (event.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(block.get("text") or "")
    return max(texts, key=len, default="")


#: The paths whose changes make the measured build differ from its commit.
#: The rest is what a chained night writes itself (comparison pages, the
#: landing page), which `dirty=5` on 1012's sift1m counted the same way.
CODE_PATHS = ("bench/harness/", "src/", "build.zig", "conformance/", "scripts/")

#: What an *untracked* file under `CODE_PATHS` must be to count as code. A
#: tracked file there is code whatever its suffix; an untracked one is usually
#: output: 1102's three nights each logged `dirty=1 (conformance/differ-both/)`,
#: eight text-differ JSON files and no change to anything built.
SOURCE_SUFFIXES = (".zig", ".zon", ".rs", ".toml", ".lock", ".py", ".sh")


def dirty_summary(status: str) -> str:
    """`dirty=N` for the code the run measures, naming the files, and the
    documents apart: a bare count could not say whether the build moved."""
    lines = [(line[:2], line[3:]) for line in status.splitlines() if len(line) > 3]
    code, data, docs = [], [], []
    for mark, p in lines:
        if not p.startswith(CODE_PATHS):
            docs.append(p)
        elif mark == "??" and not p.endswith(SOURCE_SUFFIXES):
            data.append(p)
        else:
            code.append(p)
    out = f"dirty={len(code)}"
    if code:
        out += f" ({', '.join(code)})"
    if docs:
        out += f", {len(docs)} document(s) modified ({', '.join(docs)})"
    if data:
        out += f", {len(data)} untracked non-source file(s) ({', '.join(data)})"
    return out


def run_reference(dataset: str, pair: list[str], features_only: bool = False) -> float | None:
    """The `--rps-reference` the run below will resolve, asked as it asks it.

    `fullrun.startup_rps_reference` with the flags `main` passes: `--perf`'s
    instrument, `equal-work` segments, `$RPS_REFERENCE` when set and `auto`
    otherwise, and nothing to read on a text corpus. `--print-ref` called the
    resolver with `auto` directly, and printed a reference (or a refusal) for
    a BM25 night that would take none.
    """
    import fullrun
    cfg = fullrun.RunConfig(dataset=dataset, perf_set="default", segment_policy="equal-work",
                            features_only=features_only)
    return fullrun.startup_rps_reference(os.environ.get("RPS_REFERENCE") or None, pair, cfg)


def refused(args: list[str]) -> str | None:
    """Why `fullrun.py` would refuse these arguments before it measures, or
    None: its own parser and checks, so `$REPS` and `$OVERSAMPLING_POLICY` have
    one definition of valid."""
    import fullrun

    import workloads
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            got = fullrun.argument_parser().parse_args(args)
        plan = fullrun.RunPlan.create(fullrun.RESULTS, got)
    except SystemExit:
        return said.getvalue().strip().splitlines()[-1]
    except (ValueError, OSError) as exc:
        return str(exc)
    measured = [e for e in fullrun.ENGINES if e not in got.skip]
    return (fullrun.features_only_refusal(got.features_only, got.dataset, workloads.FEATURES)
            or workloads.check_bfb_pin()
            or fullrun.unwritable_or_unreadable(plan, got, got.dataset, measured))


def measured(results: Path, *labels: str) -> bool:
    """Whether any pass of either label has rows. A night cut short has them
    under its `-rep1` alone, and that is worth an analysis."""
    return any(any(results.glob(f"{label}{tail}/rows.json"))
               for label in labels for tail in ("", "-rep*"))


def main(argv: list[str], root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description="An unattended publication run.")
    ask = ap.add_mutually_exclusive_group()
    # Both answer a question about the run before it is scheduled, and write
    # nothing. A run that silently found no previous pair loses its
    # cross-engine latency read and says so only in the report, hours later.
    ask.add_argument("--print-prev", action="store_true",
                     help="print the pair this run would take its reference from, and exit")
    ask.add_argument("--print-ref", action="store_true",
                     help="print the reference it would take from that pair, and exit")
    # 1113's h-and-m analysis died on a network error twelve minutes in, after
    # 226 minutes of measurement. Redoing it must not need the night again.
    ap.add_argument("--analysis-only", action="store_true",
                    help="redo the analysis of a night that already ran, into its directory")
    # The feature tables come last in an arm, so a night cut short has them on
    # strawmANN only (1212). This measures them alone, both engines, in an hour.
    ap.add_argument("--features-only", action="store_true",
                    help="run only the tables $FEATURES names, under the <family>-feat labels")
    ap.add_argument("date", help="YYYY-MM-DD, which names the labels and the night directory")
    ap.add_argument("dataset", nargs="?", default="sift1m", choices=paths.runnable(),
                    metavar="DATASET", help="the corpus (default sift1m)")
    args = ap.parse_args(argv)
    # `labels` slices the string, so `2026-12-8` made `sm-...-128`. Round-
    # tripped, because `fromisoformat` also takes `20261208`.
    try:
        ok = dt.date.fromisoformat(args.date).isoformat() == args.date
    except ValueError:
        ok = False
    if not ok:
        ap.error(f"date {args.date!r}: want YYYY-MM-DD, zero-padded")

    import fullrun
    sm, qd = labels(args.date, args.dataset, args.features_only)
    pair = fullrun.previous_pair([sm, qd])
    if args.print_prev:
        if pair:
            print(" ".join(pair))
        return 0
    if args.print_ref:
        # The resolver explains itself on stdout; the answer is the only
        # thing this flag prints there.
        with contextlib.redirect_stdout(sys.stderr):
            try:
                ref = run_reference(args.dataset, [sm, qd], args.features_only)
            except ValueError as e:
                print(e)
                ref = None
        if ref:
            print(round(ref))
        return 0

    # One run per night directory. On 2026-09-23 a failed 03:51 launch had its
    # analysis still running when the directory was removed and a second
    # launch recreated it, so a stray "analysis exited 0" from the dead run
    # landed in the middle of the live one's log. A second run of one dataset
    # on one night needs the first moved aside.
    night = night_dir(root, args.date, args.dataset, args.features_only)
    if args.analysis_only:
        if not (night / "night.log").exists():
            print(f"nightrun: no {night / 'night.log'}; --analysis-only reads a night "
                  f"that already ran.", file=sys.stderr)
            return EXIT_NO_NIGHT
        log = Log(night / "night.log")
        log("analysis redone (--analysis-only)")
        return 0 if analyse(root, night, args.dataset, sm, qd,
                            pair[0] if pair else None, log) else 1
    if (night / "night.log").exists():
        print(f"nightrun: {night / 'night.log'} exists; another {args.dataset} run of "
              f"{args.date} has used this directory.\n  move it aside, or pass a "
              f"different date, rather than sharing a log.", file=sys.stderr)
        return EXIT_LOG_EXISTS

    reps = os.environ.get("REPS", "3")
    # `defaults` is `fullrun.py`'s own default. The two quantized experiments
    # hash apart, so a night at `matched` cannot merge into a `defaults` page.
    oversampling = os.environ.get("OVERSAMPLING_POLICY", "defaults")
    binary = Path(os.environ.get("QDRANT_BINARY") or default_qdrant_binary(root))
    # An explicit reference, when the previous pair's is not this pair's
    # regime: 0925's W4 was Qdrant's development profile, 4 search threads,
    # and "90% of saturation" off it is ~72% of a production Qdrant.
    rps_override = os.environ.get("RPS_REFERENCE")
    python = shutil.which("python3", path=child_env()["PATH"]) or sys.executable
    cmd = [python, "bench/harness/fullrun.py",
           "--server-cpus", paths.server_cpus(),
           "--client-cpus", paths.client_cpus(),
           "--dataset", args.dataset, "--reps", reps, "--segment-policy", "equal-work",
           "--oversampling-policy", oversampling,
           "--perf", "--qdrant-binary", str(binary),
           "--wait-for-gate", f"{WAIT_FOR_GATE_MIN:g}",
           "--strawmann-label", sm, "--qdrant-label", qd,
           *(["--rps-reference", rps_override] if rps_override else []),
           *(["--features-only"] if args.features_only else [])]
    # Before the directory exists: `fullrun.py` refuses in a second what it was
    # asked wrongly, and the relaunch then found the night's name taken.
    why = refused(cmd[2:])
    if why is None and rps_override:
        try:
            run_reference(args.dataset, [sm, qd], args.features_only)
        except ValueError as e:
            why = f"$RPS_REFERENCE: {e}"
    if why:
        print(f"nightrun: fullrun.py would refuse this night: {why}", file=sys.stderr)
        return EXIT_REFUSED
    if not os.access(binary, os.X_OK):
        print(f"nightrun: no Qdrant binary at {binary}; set QDRANT_BINARY", file=sys.stderr)
        return EXIT_NO_QDRANT

    night.mkdir(parents=True, exist_ok=True)
    log = Log(night / "night.log")
    log(f"night run starting: {args.dataset}, labels {sm} / {qd}, reps {reps}, "
        f"oversampling {oversampling}")
    log(f"strawmann {provenance.git_head(root, short=True)} "
        f"{dirty_summary(git(['status', '--short', '--untracked-files=all'], root) or '')}")
    log(qdrant_provenance(binary))
    log(rps_reference_line(args.dataset, args.features_only, rps_override, pair))

    # Sessions of the CLI are ambient load the gate sees (findings 44). Named,
    # not killed: they are the user's.
    alive = subprocess.run(["pgrep", "-x", "claude"], capture_output=True, text=True)
    if n := len(alive.stdout.split()):
        log(f"warning: {n} claude process(es) alive; the gate counts their idle CPU "
            f"as foreign load")
    import procstat
    if busy := procstat.builders_alive():
        log(f"warning: build processes alive ({', '.join(busy)}); a build in another "
            f"session is foreign load the gate counts, and memory pressure the engine "
            f"can be oom-killed under")

    # The one line an analysis otherwise has to reconstruct from this file.
    log("command: " + shlex.join(cmd))
    out = night / "fullrun.out"
    start = time.monotonic()
    with out.open("w") as f:
        rc = engines.run_child(cmd, cwd=root, stdout=f, stderr=subprocess.STDOUT,
                               env=child_env())
    log(f"fullrun.py exited {rc} (output in {out})")
    log(f"measurement finished, rc={rc}, {int((time.monotonic() - start) // 60)} min")
    if (built := qdrant_build_recorded(root / "bench/results" / qd / "run.json")):
        log(built)

    keep_report(root, night, args.dataset, sm, qd, log)
    if measured(root / "bench/results", sm, qd):
        analyse(root, night, args.dataset, sm, qd, pair[0] if pair else None, log)
    else:
        log("no row was measured; analysis skipped")
    log("ALL_DONE")
    return rc


if __name__ == "__main__":
    engines.install_sigterm_handler()
    sys.exit(main(sys.argv[1:]))
