#!/usr/bin/env python3
"""What was measured, on what, and when.

A benchmark result read by someone who did not run it is a claim about two
engines, a dataset and a machine. Without the identities of all four it is not
checkable, and an unchecked claim about someone else's engine is worth nothing
to them. This module collects those identities so that
`bench/harness/report.py` can put them on the page rather than in a person's
memory.

The questions an external reader has to be able to answer from the artifact
alone:

  * **which strawmann?** repository commit, whether the tree was dirty, and a
    hash of the binary that actually ran, because the commit describes the
    source and the hash describes the thing that was executed.
  * **which Qdrant?** image reference and digest, taken from the running
    container rather than from a note, plus the version string it reports.
  * **which data?** dataset name, the local file, and the upstream checksums
    the descriptor pins.
  * **when?** an absolute timestamp per row. `rows.json` merges re-measured
    rows in place, so without one a file can hold rows from different days and
    different binaries with nothing to tell them apart.

Everything here degrades to `None` rather than guessing. A field nobody can
determine is reported as unknown, which a reader can act on; a plausible
default is one they cannot.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

import paths

ROOT = paths.checkout_root()


def run_out(cmd: list[str], cwd: Path | None = None, timeout: int = 10) -> str | None:
    """`cmd`'s stdout, stripped, or None where it failed, timed out or could not start."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


#: The name this module's own callers use, and the one tests patch.
_run = run_out


def repo_dirty(repo: Path, *paths: str) -> bool | None:
    """Whether `repo` has uncommitted changes (under `paths`), or None where
    git could not say: a status that failed used to read as a clean tree."""
    status = _run(["git", "status", "--porcelain", "--", *paths], cwd=repo)
    return None if status is None else bool(status)


def git_head(repo: Path | None, short: bool | int = False, timeout: int = 10) -> str | None:
    """HEAD's commit in `repo` (None: the current directory), or None.

    `short` is the length, and callers keep the one they have always used:
    False is the full hash, True git's own `--short`, and a number
    `--short=N`, as §8 matches the 12-character commit.
    """
    flag = ([] if short is False else ["--short"] if short is True
            else [f"--short={short}"])
    # Through `_run` by name, so a test patching it reaches this too.
    return _run(["git", "rev-parse", *flag, "HEAD"], cwd=repo, timeout=timeout)


def sh(argv: list[str], timeout: int = 600, **kw) -> tuple[int, str]:
    """`argv`'s exit code and its stdout and stderr together; 127 and the error
    where it could not start or timed out."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, **kw)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return 127, str(e)


#: Qdrant's default REST port.
QDRANT_REST_DEFAULT = 6333


def qdrant_rest_port() -> int:
    """The REST port of the Qdrant this process measures.

    `$QDRANT_REST_PORT` when a driver runs Qdrant somewhere other than its
    default (`qdrant_ab.py` uses 6336 so it can run beside a night's Qdrant),
    else 6333. Read per call, so a subprocess sees what its driver exported.
    """
    return int(os.environ.get("QDRANT_REST_PORT") or QDRANT_REST_DEFAULT)


def qdrant_rest_root(port: int | str, timeout: float = 5) -> dict:
    """`GET /` on a Qdrant REST port, parsed: the server's own name and
    version. Raises whatever `urlopen` or the JSON parse raises; each caller
    decides what a silent server means."""
    with urllib.request.urlopen(f"http://localhost:{port}/", timeout=timeout) as r:
        return json.loads(r.read())


def wait_qdrant_version(port: int, within_s: float,
                        exited: Callable[[], int | None] = lambda: None) -> tuple[str | None, str]:
    """Poll `qdrant_rest_root` every 2 s until it answers, for at most `within_s`
    and only until `exited` gives the server's exit code.

    Returns the version the server reports (the tag and the path are claims,
    this is the answer), or None and the last error once the time is up.
    """
    deadline = time.time() + within_s
    last = ""
    while time.time() < deadline:
        if (code := exited()) is not None:
            return None, f"exited with {code}"
        try:
            return str(qdrant_rest_root(port).get("version", "unknown")), ""
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as e:
            last = str(e)
            time.sleep(2)
    return None, last


def now_iso() -> str:
    """UTC, ISO 8601, seconds. Local time in an artifact that travels is a trap."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def file_digest(path: Path, limit: int | None = None) -> str | None:
    """sha256 of a file, or of its first `limit` bytes.

    The binary is hashed whole; a multi-gigabyte dataset is identified by its
    descriptor's upstream checksum instead, so nothing here reads 6 GB to
    produce a line of provenance.
    """
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            read = 0
            while chunk := fh.read(1 << 20):
                if limit is not None and read + len(chunk) > limit:
                    h.update(chunk[: limit - read])
                    break
                h.update(chunk)
                read += len(chunk)
        return h.hexdigest()
    except OSError:
        return None


def cmdline(pid: int | None) -> str | None:
    """How the engine was actually launched.

    Provenance, and the practical kind. strawmann's `--connections` decides
    whether W4 can run at all: bfb opens `threads × connections` sockets and a
    server with fewer closes the excess *before* the HTTP/2 preface, so the
    client reports a bare "transport error" with no status. A smoke run hit
    exactly that, and nothing in the result directory said how the server had
    been started, so the row read as an engine failure rather than a
    configuration one.
    """
    if pid is None:
        return None
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    parts = [p for p in raw.split(b"\0") if p]
    return " ".join(p.decode("utf-8", "replace") for p in parts) or None


def affinity(pid: int | None) -> str | None:
    """Which cores the kernel will actually run the engine on.

    Read back from `/proc/<pid>/status`, not taken from the request, and that
    is the whole point. `fullrun.py` gives both engines the same set (`--pin
    --cpus` for strawmANN and `--cpuset-cpus` for the container), but only the
    first of those survives into `engine_cmdline`, so the report showed one
    engine pinned to `4-11` and the other launched as a bare `./qdrant`. A
    reader had no way to tell whether the comparison was tilted, or which way.
    `Cpus_allowed_list` answers it for both, in the same units, because a
    cpuset cgroup constrains the task's allowed mask exactly as `sched_setaffinity`
    does.

    Every thread, grouped by mask and ordered by how many threads share it,
    because a per-thread-pinned engine does not have one answer: `--pin --cpus
    4-11` binds strawmANN's workers and leaves the main thread on every core.
    Reading `/proc/<pid>/status` alone reported that main thread and nothing
    else.

    None when the process is gone or the field is missing, which reads as
    "not recorded" rather than as "every core".
    """
    if pid is None:
        return None
    tasks = Path(f"/proc/{pid}/task")
    masks: dict[str, int] = {}
    try:
        tids = list(tasks.iterdir())
    except OSError:
        return None
    for t in tids:
        try:
            text = (t / "status").read_text()
        except OSError:
            continue          # a thread that exited while we were reading
        for line in text.splitlines():
            if line.startswith("Cpus_allowed_list:"):
                m = line.split(":", 1)[1].strip()
                if m:
                    masks[m] = masks.get(m, 0) + 1
                break
    if not masks:
        return None
    # Most-populated mask first: that is where the work is. Reading only
    # `/proc/<pid>/status` gave the *main* thread's mask, and strawmANN pins
    # its workers individually while leaving the main thread alone, so it
    # reported `0-11` for an engine whose seven workers and io thread were on
    # `4-11`, against Qdrant's container cpuset that really does bind every
    # thread. The comparison's central fairness fact was stated backwards.
    def first_cpu(mask: str) -> int:
        """Lowest CPU in a list like `4-11` or `10`, for ordering."""
        head = mask.split(",", maxsplit=1)[0].split("-", maxsplit=1)[0]
        return int(head) if head.isdigit() else -1

    # Ordered by thread count then by *number*, not by string: strawmANN pins
    # each worker to one core, so the masks are "4", "5", ... "11", and a
    # lexicographic sort put 10 and 11 ahead of 4.
    ordered = sorted(masks.items(), key=lambda kv: (-kv[1], first_cpu(kv[0])))
    return ", ".join(f"{m} x{n}" for m, n in ordered)


def cpus_in(spec: str) -> set[int]:
    """The CPUs a list like `4-11,14` names. Spaces and empty parts are skipped.

    The one parser: `fullrun`, `report` and `w9_ab` each had a copy, and
    `w9_ab`'s raised on `4-11, 14` and on a trailing comma.
    """
    out: set[int] = set()
    for raw in spec.split(","):
        part = raw.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def cpu_count(spec: str) -> int:
    """How many CPUs a list like `4-11` names."""
    return len(cpus_in(spec))


def workers_for(server_cpus: str) -> int:
    """The engine's worker count on `server_cpus`: one I/O thread, the rest
    workers. `--cpus` refuses a pool that does not fit, and running as many
    workers as cores would put two threads on one core."""
    return max(1, cpu_count(server_cpus) - 1)


def running_binary(pid: int | None) -> Path | None:
    """The executable behind `pid`, via `/proc/<pid>/exe`.

    The binary that *ran*, not the one at the default build path: the ISA
    sweep starts `zig-out/isa/<arm>/strawmann-<arm>`, and hashing
    `zig-out/bin/strawmann` while one of those served the rows recorded the
    identity of a binary that was not measured. Falls back to None when the
    pid is unknown or unreadable, so the caller can say "unrecorded" rather
    than guess.
    """
    if pid is None:
        return None
    try:
        target = os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return None
    # A replaced-on-disk binary reads as "<path> (deleted)"; the link still
    # resolves to the mapped image and can be hashed through /proc.
    return Path(target.replace(" (deleted)", ""))


#: The paths `zig build` reads, and so the only ones whose modification means
#: the binary may not be what `commit` describes.
BUILD_INPUTS = ("src", "build.zig", "build.zig.zon")


def tree_dirty() -> bool | None:
    """Is the working tree modified in a way that changes the binary?

    One definition, because there were two and they disagreed. `fullrun.
    build_identity` stamps the conformance row and asked `git status` over the
    whole tree; this module stamps the perf rows and asks it over BUILD_INPUTS.
    §8 binds a perf row to its conformance run by that string, so a session's
    second dataset (measured after `render` spliced the first one's tables
    into README.md) stamped its rows `abc123` and its conformance run
    `abc123-dirty`, and §8 refused all 24 of them. The refusal was correct; the
    disagreement it reported was not real.

    `None` when git could not be asked, which is not the same as clean.
    """
    status = _run(["git", "status", "--porcelain", "--", *BUILD_INPUTS], cwd=ROOT)
    return bool(status) if status is not None else None


def strawmann_predates_sources(binary: Path) -> bool | None:
    """Was this binary certainly not built from the sources checked out here?

    True when it is older than both the last commit to `BUILD_INPUTS` and the
    newest of those files. Either alone is normal: a binary built and then
    committed is older than its commit, and a branch switched away and back
    leaves files newer than a binary that `zig build` then keeps. False means
    only that the timestamps allow it, and None that they could not be read.
    """
    committed = _run(["git", "log", "-1", "--format=%ct", "--", *BUILD_INPUTS], cwd=ROOT)
    if not committed or not committed.strip().isdigit():
        return None
    files = [f for name in BUILD_INPUTS
             for f in (ROOT / name, *(ROOT / name).rglob("*")) if f.is_file()]
    try:
        built = binary.stat().st_mtime
        newest = max(f.stat().st_mtime for f in files)
    except (OSError, ValueError):
        return None
    return built < int(committed.strip()) and built < newest


def warn_stale_strawmann(binary: Path) -> None:
    """Said, not refused, as for a Qdrant binary: measuring an older build is
    legitimate, and knowing it is what makes it so. Silent on a binary from
    another tree, which nobody takes for this one's."""
    if binary.is_relative_to(ROOT) and strawmann_predates_sources(binary):
        print(f"!! {binary} was built before the sources now checked out, so the "
              f"checkout's commit is not what produced it.\n   Its sha256 is the identity "
              f"that holds; rebuild if you meant to measure the checkout.", file=sys.stderr)


def strawmann_build(pid: int | None = None) -> dict:
    """The engine binary that ran, and the source it came from.

    Both, not either. The commit says what the source was; the binary hash says
    what was executed, and the two disagree the moment someone rebuilds with a
    different `-Dcpu` or forgets to rebuild at all. `dirty` is the flag that
    turns "commit abc1234" from an identity into an approximation.

    With a `pid`, the binary is `/proc/<pid>/exe`, i.e. whatever is actually
    serving; without one it is the default build output and says so.
    """
    commit = git_head(ROOT, short=12)
    # Over the sources the binary is built from, not the whole tree.
    #
    # `dirty` exists to say "this binary may not be what `commit` describes".
    # Computed over everything, a *successful* run set it: `render` splices the
    # measured tables into README.md and docs/comparison-<dataset>.md, so the
    # first dataset of a two-dataset session left the tree modified and the
    # second stamped its engine `tree dirty`, over documentation the engine
    # cannot depend on, generated by the run that came before it.
    #
    # Scoped to `src/`, `build.zig` and `build.zig.zon`, which is exactly the
    # set `zig build` reads. A change under any of them still flags, which is
    # the case the flag is for; a regenerated table no longer does.
    status = tree_dirty()
    running = running_binary(pid)
    binary = running if running is not None else ROOT / "zig-out/bin/strawmann"
    # Hash through /proc when the pid is known so a binary deleted or rebuilt
    # since the server started is still the one that is hashed.
    hash_path = Path(f"/proc/{pid}/exe") if running is not None else binary
    exists = binary.exists() or (running is not None and hash_path.exists())
    digest = file_digest(hash_path) if exists else None
    return {
        "commit": commit,
        "dirty": status,
        "binary_predates_commit": strawmann_predates_sources(hash_path),
        "binary": str(binary) if exists else None,
        "binary_source": (f"/proc/{pid}/exe" if running is not None
                          else "zig-out/bin/strawmann (default build path; no engine pid)"),
        "binary_sha256": digest[:16] if digest else None,
        "binary_mtime": (time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                       time.gmtime(binary.stat().st_mtime))
                         if binary.exists() else None),
        "zig": (_run(["zig", "version"]) or None),
    }


def probe_path_of(build: dict) -> Path | None:
    """The file to run `--probe` on, given `strawmann_build`'s record.

    `binary_sha256` is taken through `/proc/<pid>/exe`, which is the image
    that is serving whether or not the path it was started from has been
    rebuilt or deleted since; `isa_build` and `build_flags` used to probe the
    on-disk path and so could record the ISA and optimize mode of a binary
    that never served a row. With a pid the /proc link is used (it resolves
    for a deleted target too); without one, the recorded path is all there is.
    """
    src = build.get("binary_source") or ""
    if src.startswith("/proc/"):
        return Path(src)
    return Path(build["binary"]) if build.get("binary") else None


class NetworkPath(StrEnum):
    """How the load generator reached the engine, as the four cases that differ.

    `run.json` keeps the raw value -- `native`, or whatever `docker inspect`
    reports, which is an open set (`host`, `bridge`, a custom network name).
    What any reader actually needs is closed: is there a userland proxy
    relaying every request, which finding 26 measured as a per-request tax on
    one arm and not the other.

    Introduced after a bug this shape would have refused. `report._network_path`
    special-cased `"host"` and let everything else fall to the published-port
    branch, so a *native* binary -- which `--perf` requires, since perf cannot
    attach into a container -- was labelled "a userland proxy relays every
    request". Every perf report told its reader Qdrant paid a tax it was not
    paying. A string compare has no exhaustive form; classifying once and
    handling each case does.
    """

    #: No container at all. `--qdrant-binary`, which every `--perf` run uses.
    native = "native"
    #: A container on the host's network namespace: no mapping, no proxy.
    host = "host"
    #: A container with a published port, so Docker's proxy is in the path.
    published = "published"
    #: Not recorded. Runs before 2026-08-18 published a port, so this is not
    #: the same as "no proxy" and must not be reported as one.
    unknown = "unknown"


def classify_network(raw: str | None) -> NetworkPath:
    """The raw `run.json` value as one of the four cases above."""
    if raw is None or not str(raw).strip():
        return NetworkPath.unknown
    got = str(raw).strip()
    if got == NetworkPath.native:
        return NetworkPath.native
    if got == NetworkPath.host:
        return NetworkPath.host
    # Any other Docker network -- `bridge`, or one someone named -- means a
    # mapped port, which means the proxy.
    return NetworkPath.published


def _binary_predates_commit(repo: Path, binary: Path) -> bool | None:
    """Was this binary built before the commit the checkout is now on?

    True means `commit` cannot be what produced it. False means only that the
    timestamps allow it: a binary newer than the commit still might have come
    from an older one. `None` when either timestamp is unavailable, which is
    the absence of a check rather than a clean verdict.

    See the call site in `qdrant_build`, and `workloads.stale_bfb_binary`,
    which is the same test on the load generator.
    """
    committed = _run(["git", "show", "-s", "--format=%ct", "HEAD"], cwd=repo)
    if not committed or not committed.strip().isdigit():
        return None
    try:
        built = binary.stat().st_mtime
    except OSError:
        return None
    return built < int(committed.strip())


def qdrant_binary_predates_head(binary: Path) -> bool | None:
    """`_binary_predates_commit` for a path, before any server is running.

    `qdrant_build` can only ask once there is a pid to read `/proc/<pid>/exe`
    from, which is after the arm has started. `fullrun.py` validates
    `--qdrant-binary` before the gate and the build, and that is where an
    operator can still act on the answer.
    """
    repo = Path(binary).parent
    for _ in range(4):
        if (repo / ".git").exists():
            return _binary_predates_commit(repo, Path(binary))
        if repo.parent == repo:
            break
        repo = repo.parent
    return None


#: Qdrant's start-up banner: `Version: 1.19.2-dev, build: 878843e6`.
_BANNER = re.compile(r"Version: \S+, build: ([0-9a-f]{7,40})\b")


def server_banner_build(text: str) -> str | None:
    """The build hash a Qdrant server's banner names, or `None`."""
    m = _BANNER.search(text or "")
    return m.group(1) if m else None


def _proc_stdout_head(pid: int, limit: int = 65536) -> str:
    """The first bytes of what the process writes to stdout, when that is a
    file: the harness points a native Qdrant's stdout at its server log."""
    try:
        path = f"/proc/{pid}/fd/1"
        if not stat.S_ISREG(os.stat(path).st_mode):
            return ""
        # Recheck the opened descriptor in case the process redirected
        # stdout between stat and open. Never wait for a pipe writer.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return ""
            return fh.read(limit).decode(errors="replace")
    except OSError:
        return ""


def _native_launch(pid: int) -> dict:
    """How the serving process was launched: its `RUN_MODE` and its working
    directory, which picks the `config/*.yaml` it merged.

    Read from the process rather than from the harness's intent. Every native
    pair to 2026-09-25 ran Qdrant's development profile because `RUN_MODE` was
    unset, and nothing recorded it; Qdrant's `settings.rs` defaults the unset
    value to `development`, so that is what an absent variable records.
    """
    out: dict = {}
    try:
        environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        environ = None
    if environ is not None:
        env = dict(kv.decode(errors="replace").split("=", 1) for kv in environ if b"=" in kv)
        out["run_mode"] = env.get("RUN_MODE") or "development (RUN_MODE unset)"
    with contextlib.suppress(OSError):
        out["cwd"] = os.readlink(f"/proc/{pid}/cwd")
    if "cwd" in out:
        out["config"] = qdrant_config_files(Path(out["cwd"]), out.get("run_mode", ""))
    return out


def qdrant_config_files(cwd: Path, run_mode: str) -> str:
    """The config files Qdrant merged from `cwd`, or that it merged none.

    `settings.rs` layers `config/config.yaml`, `config/<RUN_MODE>.yaml` and
    `config/local.yaml` over the copy compiled into the binary, each only if
    present.
    """
    mode = run_mode.split(" ", 1)[0] or "development"
    found = [f"config/{n}" for n in ("config.yaml", f"{mode}.yaml", "local.yaml")
             if (cwd / "config" / n).exists()]
    return " + ".join(found) if found else "compiled-in only"


def qdrant_build(pid: int | None) -> dict:
    """The container that is actually serving, by digest.

    §8.9 pins the comparison target by image digest. Reading it from the
    running container closes the gap between the pin and the process: a
    `docker pull` between the note and the run changes one and not the other.
    """
    out: dict = {"image": None, "digest": None, "version": None,
                 "container": None, "version_source": None, "network": None}
    ids = _run(["docker", "ps", "-q"])
    if not ids:
        # No containers at all. Either nothing is running or this run used
        # `--qdrant-binary`; the native path answers both, and returning here
        # left a `--perf` run (which is *always* the native path) with no
        # Qdrant build identity at all, so §8 refused its rows for carrying
        # none.
        return {**out, **qdrant_native_build(pid)}
    for cid in ids.split():
        info = _run(["docker", "inspect", "-f",
                     ("{{.State.Pid}}|{{.Config.Image}}|{{.Image}}|{{.Name}}|"
                     "{{json .NetworkSettings.Ports}}|{{.HostConfig.NetworkMode}}"), cid])
        if not info or "|" not in info:
            continue
        cpid, image, digest, name, ports, netmode = \
            ([*info.split("|"), "", "", "", "", "", ""])[:6]
        # Against the process's ancestry, not the process: `State.Pid` is the
        # container's PID 1 and the engine visible on the host is its child.
        # See `procstat.ancestors`.
        if pid is not None:
            import procstat
            if not cpid.strip().isdigit() or int(cpid) not in procstat.ancestors(pid):
                continue
        if pid is None and "qdrant" not in image.lower():
            continue
        out.update(image=image, digest=digest, container=name.lstrip("/"),
                   network=netmode.strip() or None)
        out.update(_qdrant_version(cid, image, ports, netmode.strip()))
        return out
    # No container claims this process. Either nothing is running, or the run
    # used `--qdrant-binary` and the engine is a native process, which is the
    # only shape `perf stat` can attach to, and therefore the shape any run
    # with hardware counters has. Identify it the way the strawmANN side is
    # identified: the image that is actually serving, hashed through /proc.
    return {**out, **qdrant_native_build(pid)}


def binary_sidecar(binary: Path) -> dict:
    """`cargo_profile` and `commit` from a `<binary>.json` beside a copied
    binary. A pin copied out of `target/release/` (`qdrant-ab/bin/qdrant-dev-*`)
    loses the layout the profile is read from, and the 1014 analyses could
    only infer it from commit messages, beside an 18% to 23% Qdrant move."""
    try:
        doc = json.loads(binary.with_name(binary.name + ".json").read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict):
        return {}
    out = {k: str(doc[k]) for k in ("cargo_profile", "commit") if doc.get(k)}
    # Said where it came from: without it the night log called a sidecar's
    # commit a checkout's (1102), and the report printed "pinned by commit".
    if "commit" in out:
        out["commit_source"] = f"sidecar {binary.name}.json"
    return out


def qdrant_native_build(pid: int | None) -> dict:
    """A Qdrant started from a binary rather than an image.

    §8.9 pins the comparison target by image digest and this cannot: a path is
    not a digest, and nothing here says where the binary came from. So it
    records what it can (the sha256 of the file that is serving, read through
    `/proc/<pid>/exe` so a rebuild since start-up does not change the answer,
    and the version the server reports over REST), and `image` stays null so a
    reader can tell the two provenances apart rather than seeing a weaker one
    wearing the shape of the stronger.
    """
    out: dict = {}
    if pid is None:
        return out
    exe = Path(f"/proc/{pid}/exe")
    try:
        target = exe.resolve()
    except OSError:
        return out
    if "qdrant" not in target.name.lower():
        return out
    digest = file_digest(exe)
    out.update(binary=str(target), binary_sha256=digest[:16] if digest else None,
               container=None, network="native")
    # Where the binary came from, when it can be known. An image digest names
    # a build anyone can pull; a path names a file on one machine, and the
    # sha256 says only that it has not changed since. If the binary sits inside
    # a git tree (`target/release/qdrant` under a checkout is the usual shape),
    # then the commit is the missing half, and `dirty` is what turns it from an
    # identity into an approximation. Same treatment the strawmANN side gets,
    # for the same reason.
    # `target/<profile>/qdrant` is cargo's layout, and the profile is part of
    # the build identity: `perf` here is `release` without LTO and with 256
    # codegen units, which cost 20-30% more instructions per
    # query than the fat-LTO `release` binary it replaced.
    if target.parent.parent.name == "target":
        out["cargo_profile"] = target.parent.name
    out.update(binary_sidecar(target))
    repo = target.parent
    for _ in range(4):
        if (repo / ".git").exists():
            out["commit"] = git_head(repo, short=12)
            out.pop("commit_source", None)  # a checkout outranks a sidecar
            out["dirty"] = repo_dirty(repo)
            out["source"] = str(repo)
            # And whether `commit` can be the binary's source at all. `dirty`
            # says "this may not be what the commit describes"; it cannot say
            # "this is certainly not", and the difference showed up on
            # 2026-09-07: `target/release/qdrant` was built 09-03 18:17 and the
            # checkout had since moved to a commit dated 09-04 16:57, so the
            # run recorded a commit that postdates the binary it names. Only
            # `binary_sha256` revealed the file was in fact the previous run's,
            # byte for byte.
            #
            # The same one-way test `workloads.stale_bfb_binary` applies to the
            # load generator, and cheap for the same reason: a binary older
            # than the commit definitely did not come from it, while a newer one
            # only might have. `None` when either timestamp cannot be had:
            # the absence of a check is not a verdict.
            out["binary_predates_commit"] = _binary_predates_commit(repo, target)
            break
        if repo.parent == repo:
            break
        repo = repo.parent
    out.update(_native_launch(pid))
    # A copy outside any checkout (0927 ran one from ~/.cache) has no commit to
    # read, but the server prints its build in its first log lines, and its
    # stdout is that log.
    if not out.get("commit"):
        banner = server_banner_build(_proc_stdout_head(pid))
        if banner:
            out.update(commit=banner, commit_source="server banner")
    port = qdrant_rest_port()
    try:
        got = qdrant_rest_root(port)
        out.update(version=str(got["version"]) if got.get("version") else None,
                   version_source=f"server REST :{port}")
    except Exception:  # noqa: BLE001  (no server answering is a missing version)
        pass
    return out


def _qdrant_version(cid: str, image: str, ports: str, netmode: str = "") -> dict:
    """The running Qdrant's version, and how it was learnt.

    This used to `docker exec` a `wget`/`curl` inside the container. Neither
    exists in `qdrant/qdrant:v1.19.0` (it ships `sh` and nothing else), so the
    probe returned nothing every time, `version` stayed null, and §8 refused
    every Qdrant row for carrying no build identity. Silently: a null version
    looks the same as a container that was not running.

    So: ask over the published REST port from the host, where the tooling is
    ours, and fall back to the image tag. The tag is weaker evidence than the
    server's own answer, which is why `version_source` records which one this
    was rather than presenting them as the same fact. The digest is pinned
    either way (§8.9), so the fallback loses the server's self-report, not the
    identity of what ran.

    Under `--network host` there is no port mapping to read: the container binds
    the host's REST port (`qdrant_rest_port`) directly, and `NetworkSettings.Ports` is empty. Without the
    branch for it this function would find no published port, fall through to
    the tag, and quietly downgrade every Qdrant row's build identity the moment
    the proxy was removed -- the same silent-null failure this docstring was
    written about, reintroduced by the fix for something else.
    """
    host_port = str(qdrant_rest_port()) if netmode == "host" else None
    try:
        mapping = json.loads(ports) if ports else None
        binds = (mapping or {}).get("6333/tcp") or []
        if binds and not host_port:
            host_port = binds[0].get("HostPort")
    except (json.JSONDecodeError, AttributeError, IndexError):
        pass

    if host_port:
        try:
            v = qdrant_rest_root(host_port).get("version")
            if v:
                where = ("REST / on the host's own port (--network host)"
                         if netmode == "host" else "REST / on the published port")
                return {"version": v, "version_source": where}
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    # `qdrant/qdrant:v1.19.0` -> `1.19.0`. Only a tag that looks like a version
    # is used: `latest` or `dev` identifies nothing and must stay null rather
    # than become a build identity that cannot be checked.
    tag = image.rpartition(":")[2] if ":" in image else ""
    m = re.fullmatch(r"v?(\d+\.\d+\.\d+)", tag.strip())
    if m:
        return {"version": m.group(1), "version_source": f"image tag {tag!r}"}
    return {"version": None, "version_source": None}


def dataset_identity(name: str = "sift1m") -> dict:
    """The corpus, by the descriptor's pinned upstream checksums.

    §4.3: "Checksums of base, query, and GT files are recorded in every result
    row." The descriptor is the one definition of those (`datasets.json`), so
    they are read from it rather than restated here.
    """
    out: dict = {"name": name, "checksums": None}
    desc = ROOT / "conformance/datasets/datasets.json"
    if not desc.exists():
        return out
    try:
        d = json.loads(desc.read_text())
    except json.JSONDecodeError:
        return out
    # The descriptor is a list of datasets; `datasets.py` is its only other
    # reader and this must not become a second, divergent understanding of it.
    entries = d if isinstance(d, list) else d.get("datasets", [])
    entry = next((x for x in entries
                  if isinstance(x, dict) and x.get("name") == name), None)
    if entry is None:
        return out

    out.update(dim=entry.get("vector_size"), metric=entry.get("distance"),
               n=entry.get("n"), n_queries=entry.get("n_queries"),
               gt_shipped=entry.get("gt_shipped"), format=entry.get("format"))
    files = entry.get("files") or entry.get("parts", {}).get("files") or []
    checksums = {f["path"]: f["sha256"] for f in files
                 if isinstance(f, dict) and f.get("sha256")}
    if checksums:
        # A 26-part dataset would put 26 lines of hex on the page; the count and
        # the first are enough to identify the pin, and `datasets.json` holds
        # the rest.
        out["checksums"] = dict(list(checksums.items())[:4])
        out["checksum_count"] = len(checksums)
    return out


# --------------------------------------------------------------------------
# Memory bandwidth: the one number every qps figure is bounded by
# --------------------------------------------------------------------------

#: The server's startup banner (`src/main.zig`), one line:
#:   memory bandwidth       : 47.3 GB/s aggregate (24 threads) · 25.1 GB/s single core (53% of bus)
BANNER_RE = re.compile(
    r"memory bandwidth\s*:\s*([0-9.]+) GB/s aggregate \((\d+) threads\)"
    r"\s*·\s*([0-9.]+) GB/s single core \((\d+)% of bus\)")
#: `strawmann --probe`, two lines:
#:   bandwidth aggregate    : 47.3 GB/s (24 threads)
#:   bandwidth single core  : 25.1 GB/s (53% of bus)
PROBE_AGG_RE = re.compile(r"bandwidth aggregate\s*:\s*([0-9.]+) GB/s \((\d+) threads\)")
PROBE_ONE_RE = re.compile(r"bandwidth single core\s*:\s*([0-9.]+) GB/s \((\d+)% of bus\)")
#: Both the banner and `--probe` print `isa build : <name>`; `isa_sweep.py`
#: checks the same line to confirm which arm is serving.
ISA_BUILD_RE = re.compile(r"isa build\s*:\s*(\S+)")
#: `build mode : ReleaseFast`. §9 quotes results from ReleaseFast only, and a
#: Debug binary is otherwise indistinguishable from a release one in every
#: record a run keeps: same path, same `isa build: native`, same commit.
BUILD_MODE_RE = re.compile(r"build mode\s*:\s*(\S+)")
#: `dispatch tier : avx512`. The arm's *name* is a build label; this is the tier
#: the kernels actually reached, which `dispatch.active` fixes at comptime.
DISPATCH_TIER_RE = re.compile(r"dispatch tier\s*:\s*(\S+)")
#: `vnni (u8xi8) : true` in the banner, `compiled vnni (u8xi8) : true` in
#: `--probe`; one pattern reads both.
VNNI_RE = re.compile(r"vnni \(u8xi8\)\s*:\s*(true|false)")
#: `visited set : generation`. Two binaries that differ only in `-Dvisited`
#: answer identically and move different amounts of memory, so a row measured by
#: one may not be read as a row measured by the other: §11's open question 3 is
#: what the flag exists to answer, and the answer is worthless if the rows do
#: not say which arm produced them. Absent on a binary built before the flag,
#: which reads as "this run does not say" rather than as the default.
VISITED_SET_RE = re.compile(r"visited set\s*:\s*(\S+)")


def parse_isa_build(text: str) -> str | None:
    m = ISA_BUILD_RE.search(text)
    return m.group(1) if m else None


def parse_build_flags(text: str) -> dict:
    """Build mode, dispatch tier and VNNI out of a banner or `--probe`.

    Absent keys rather than nulls: a binary built before these lines existed
    should read as "this run does not say", which the report renders as a
    warning, and not as "it was fine".
    """
    out: dict = {}
    for key, rx in (("optimize", BUILD_MODE_RE),
                    ("dispatch_tier", DISPATCH_TIER_RE),
                    ("visited_set", VISITED_SET_RE)):
        m = rx.search(text)
        if m:
            out[key] = m.group(1)
    m = VNNI_RE.search(text)
    if m:
        out["vnni"] = m.group(1) == "true"
    return out


def _engine_texts(server_log: Path | None, binary: Path | None):
    """What the engine said about itself: the banner first, then `--probe`.

    A generator rather than one string, because "the log exists but predates
    the line I want" has to fall through to the probe exactly as it always did
    for `isa build`.
    """
    if server_log is not None and server_log.exists():
        with contextlib.suppress(OSError):
            yield server_log.read_text()
    if binary is None or not binary.exists():
        return
    if str(binary) in _PROBE_TEXT:  # `memory_bandwidth` already probed this binary
        yield _PROBE_TEXT[str(binary)]
        return
    try:
        p = subprocess.run([str(binary), "--probe"], capture_output=True, text=True,
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return
    yield p.stdout + p.stderr


def isa_build(server_log: Path | None = None, binary: Path | None = None) -> str | None:
    """Which ISA build served: the banner in `server_log`, else `binary --probe`.

    `results.py` files a run under `run.json`'s `isa_build` and defaults it to
    `native`, so an ISA-sweep arm whose run never said otherwise ingested as
    the native build. Read from the server rather than from a label.
    """
    for text in _engine_texts(server_log, binary):
        got = parse_isa_build(text)
        if got:
            return got
    return None


def build_flags(server_log: Path | None = None, binary: Path | None = None) -> dict:
    """Optimize mode, dispatch tier and VNNI, from the same two sources.

    Separate from `isa_build` because the arm name and the build are different
    claims: `isa build: native` was true of a Debug binary that served a whole
    run, and nothing in the run said the mode. §9 only licenses numbers from
    ReleaseFast, so the report needs the mode to be able to refuse them.
    """
    for text in _engine_texts(server_log, binary):
        got = parse_build_flags(text)
        if got:
            return got
    return {}


#: `strawmann --probe` output by binary path: `memory_bandwidth` runs it once
#: per run and `isa_build` reads the same output rather than probing again.
_PROBE_TEXT: dict[str, str] = {}


def _full_affinity() -> tuple[str, str | None]:
    """Widen this process's affinity to every CPU, for the probe to inherit.

    `fullrun.py` runs the harness under `taskset -c <client cpus>`, and a
    child inherits that, so `strawmann --probe` measured the client cpuset's
    bandwidth and recorded it as the machine's. The probe is a host property
    and has to see the host. Returns the cpuset actually in effect afterwards
    (a cpuset-limited container clips it) and the error if the widening
    failed, so the record says what the probe really ran on.
    """
    err = None
    try:
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
    except (OSError, AttributeError) as e:
        err = f"{type(e).__name__}: {e}"
    return probe_cpuset(), err


def probe_cpuset() -> str:
    """The CPUs this process may run on, spelled as `taskset -c` spells them."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:
        return f"0-{(os.cpu_count() or 1) - 1}"
    runs: list[str] = []
    for c in cpus:
        if runs and int(runs[-1].split("-")[-1]) == c - 1:
            runs[-1] = f"{runs[-1].split('-')[0]}-{c}"
        else:
            runs.append(str(c))
    return ",".join(runs)


def parse_bandwidth_banner(text: str) -> dict | None:
    """The bandwidth the *server* measured when it started, from its log."""
    m = BANNER_RE.search(text)
    if not m:
        return None
    return {"aggregate_gbps": float(m.group(1)), "threads": int(m.group(2)),
            "single_core_gbps": float(m.group(3)),
            "single_core_pct_of_bus": int(m.group(4))}


def parse_bandwidth_probe(text: str) -> dict | None:
    a, o = PROBE_AGG_RE.search(text), PROBE_ONE_RE.search(text)
    if not a:
        return None
    out = {"aggregate_gbps": float(a.group(1)), "threads": int(a.group(2))}
    if o:
        out.update(single_core_gbps=float(o.group(1)),
                   single_core_pct_of_bus=int(o.group(2)))
    return out


def _recorded_bandwidth(meta_path: Path) -> dict | None:
    """The bandwidth an earlier invocation of this label recorded, if any."""
    try:
        return (json.loads(meta_path.read_text()).get("host") or {}).get("memory_bandwidth")
    except (OSError, ValueError, AttributeError):
        return None


def memory_bandwidth(server_log: Path | None = None,
                     binary: Path | None = None) -> dict | None:
    """The machine's memory bandwidth, as the engine measured it.

    §7.2's hardware baseline: a qps figure without the bandwidth of the machine
    it ran on is not comparable to anything, so the report opens with it. It is
    a property of the host, not of the engine under test, which is why the
    Qdrant arm records it too: the same `sysinfo.probe` runs either from the
    strawmann server's own startup (`server.log`, when `fullrun.py` launched
    it, which is the measurement "at startup" in the strict sense) or from
    `strawmann --probe` at the start of the run, and the record says which.
    """
    if server_log is not None and server_log.exists():
        try:
            bw = parse_bandwidth_banner(server_log.read_text())
        except OSError:
            bw = None
        if bw:
            bw.update(source="strawmann startup banner", log=str(server_log),
                      measured_at=now_iso())
            return bw
    binary = binary or ROOT / "zig-out/bin/strawmann"
    if not binary.exists():
        return None
    # Widened in the parent and restored after, so the child inherits every
    # CPU and the record holds the affinity actually in effect.
    before = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    cpuset, aff_err = _full_affinity()
    try:
        p = subprocess.run([str(binary), "--probe"], capture_output=True, text=True,
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    finally:
        if before is not None:
            with contextlib.suppress(OSError):
                os.sched_setaffinity(0, before)
    _PROBE_TEXT[str(binary)] = p.stdout + p.stderr
    bw = parse_bandwidth_probe(p.stdout + p.stderr)
    if bw:
        bw.update(source="strawmann --probe at the label's first invocation",
                  measured_at=now_iso(),
                  cpuset=cpuset)
        if aff_err:
            bw["affinity_error"] = aff_err
    return bw


def host() -> dict:
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "memory_bytes": mem,
            "kernel": platform.release(), "hostname": platform.node()}


def collect(label: str, uri: str, engine_pid: int | None,
            engine_comm: str | None, dataset: str = "sift1m",
            results: Path | None = None) -> dict:
    """Everything an outside reader needs to identify this run.

    The engine side is filled in for whichever engine is running: asking Docker
    about strawmann or git about Qdrant would produce confident nonsense.

    `results` is the directory the run writes to. It defaults to
    `bench/results/<label>`, but `isa_sweep.py` and `qdrant_ab.py` point
    `RESULTS_DIR` elsewhere, and the server log looked for under the default
    path was never there for them, so their arms probed instead of reading
    the banner.
    """
    if results is None:
        results = Path(os.environ.get("RESULTS_DIR", ROOT / "bench/results" / label))
    out = {
        "label": label,
        "uri": uri,
        "started": now_iso(),
        "host": host(),
        "dataset": dataset_identity(dataset),
        "engine_comm": engine_comm,
    }
    probe = None
    if engine_comm and engine_comm.startswith("qdrant"):
        out["qdrant"] = qdrant_build(engine_pid)
    else:
        out["strawmann"] = strawmann_build(engine_pid)
        probe = probe_path_of(out["strawmann"])
    # `fullrun.py` writes the strawmann server's log beside its results; a
    # Qdrant arm has no such log and is probed instead. Same machine, same
    # number, said differently. The probe is the serving image where there is
    # one, so `isa_build` reads this run's output rather than probing again.
    # Once per label. `run_meta` runs on every invocation of an arm, and each
    # probed again and overwrote the last: 0927's record, labelled "at run
    # start", was the probe of pass 1's W11 invocation, on a host by then
    # running the arm. The first invocation's is the one taken before any
    # row, so a later one keeps it.
    out["host"]["memory_bandwidth"] = (
        _recorded_bandwidth(results / "run.json")
        or memory_bandwidth(server_log=results / "server.log", binary=probe))
    out["engine_cmdline"] = cmdline(engine_pid)
    out["engine_affinity"] = affinity(engine_pid)
    # What the harness *asked* for, beside what the kernel reports. The two
    # answer different questions and a reader needs both: `engine_affinity` is
    # observed per thread and can be surprising (a per-thread-pinned engine
    # leaves its main thread unbound), while this is the one number
    # `fullrun.py` gave to both arms and therefore the statement that the
    # comparison was set up fairly. Absent for a run driven by something that
    # did not set it, which is not the same as "every core".
    cpus = os.environ.get("BENCH_SERVER_CPUS")
    if cpus:
        out["server_cpus_requested"] = cpus
    return out


def main(argv: list[str]) -> int:
    """Print what `collect` records for a run, as JSON."""
    import argparse
    ap = argparse.ArgumentParser(prog="provenance.py", description=main.__doc__)
    ap.add_argument("label", nargs="?", default="strawmann",
                    help="the run's label; a label starting `qdrant` describes Qdrant "
                         "(default: %(default)s)")
    ap.add_argument("dataset", nargs="?", default="sift1m",
                    help="the corpus whose checksums to record (default: %(default)s)")
    args = ap.parse_args(argv)
    print(json.dumps(collect(args.label, "http://localhost:6334", None, args.label,
                             args.dataset), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
