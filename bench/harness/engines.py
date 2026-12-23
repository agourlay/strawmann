"""What starting an engine takes, for every driver that does it.

An `Engine` is started, stopped by the PID (or container) this driver started,
names its ports and log, and wipes its storage. Three kinds:

    StrawmannNative   the engine as a native process, in a scope of its own
    QdrantBinary      a Qdrant binary run natively, so `perf stat` can count it
    QdrantDocker      the pinned Qdrant image in a container

`fullrun.py`, `isa_sweep.py`, `qdrant_ab.py` and the A/B drivers each carried a
copy of some of this, and the copies drifted: `qdrant_ab` ran without host
networking and without `DEFAULT_SEGMENT_NUMBER` until each was noticed
separately. The owner records (`claim`, `live_owner`) are what keep one
driver from stopping another live driver's engines by their shared names.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import BinaryIO, Protocol

import paths
import provenance
import workloads

ROOT = paths.checkout_root()

#: `provenance.sh`, under the name every caller here uses.
sh = provenance.sh

#: The residency both engines are compared at unless `fullrun --placement`
#: says otherwise (§7.4: the one both can serve).
PUBLISHED_PLACEMENT = workloads.Placement.cached


def strawmann_pin_args(server_cpus: str, workers: int,
                       placement: workloads.Placement = PUBLISHED_PLACEMENT) -> list[str]:
    """The published engine's pinning and residency flags.

    One I/O thread plus `workers` on `server_cpus`, and §7.4's one-residency
    rule: `cached` and `cold` are mappings and need a file; `pinned` is
    anonymous RAM and must not be given one, or the engine is measured mapping
    a store it would not have had. `fullrun` and `isa_sweep` pin with these.
    """
    return ["--workers", str(workers), "--io-threads", "1", "--pin", "--cpus", server_cpus,
            *(["--data-dir", str(paths.STRAWMANN_STORAGE),
               "--default-placement", str(placement)]
              if workloads.Placement.pinned != placement else [])]


@dataclasses.dataclass
class StorageLease:
    """A fresh per-run store. Only this process may dispose of this inode."""
    path: Path
    lock: BinaryIO
    directory_fd: int

    @classmethod
    def acquire(cls, parent: Path) -> StorageLease:
        if not parent.is_absolute() or ":" in str(parent):
            raise ValueError(f"invalid Qdrant storage root: {parent}")
        root = parent.resolve()
        if root in (Path("/"), Path.home(), Path.cwd(), paths.DATA.resolve(),
                    paths.STRAWMANN_STORAGE.resolve()):
            raise ValueError(f"unsafe Qdrant storage root: {root}")
        paths.validate_storage(paths.DATA, root, paths.STRAWMANN_STORAGE)
        root.mkdir(parents=True, exist_ok=True)
        fd = os.open(root / ".strawmann.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        lock = os.fdopen(fd, "r+b")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = Path(tempfile.mkdtemp(prefix="run-", dir=root))
            # Pin the inode until cleanup. A removed directory's number can
            # otherwise be reused immediately by a replacement at this path.
            return cls(path, lock, os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW))
        except BaseException:
            lock.close()
            raise

    def close(self) -> None:
        if self.directory_fd >= 0:
            os.close(self.directory_fd)
            self.directory_fd = -1
        self.lock.close()

    def checked(self) -> Path:
        if (self.lock.closed or self.path.resolve() != self.path
                or not os.path.samestat(self.path.lstat(), os.fstat(self.directory_fd))):
            raise ValueError(f"lost ownership of {self.path}")
        return self.path


#: The image runs as root, so everything it writes is root-owned on the host;
#: deleting the *contents* from inside a container keeps the bind-mount path.
_WIPE = "rm -rf /s/..?* /s/.[!.]* /s/* 2>/dev/null; true"


def wipe_as_root(lease: StorageLease, timeout: int = 300) -> str | None:
    """Remove root-owned contents from the leased directory only."""
    storage = lease.checked()
    code, out = provenance.sh(["docker", "run", "--rm", "-v", f"{storage}:/s", "alpine:3",
                               "sh", "-c", _WIPE], timeout)
    if code != 0:
        return f"could not wipe {storage} via a container:\n{out.strip()}"
    return leftover(storage)


def leftover(storage: Path) -> str | None:
    """Why `storage` is not empty after a wipe, or None when it is."""
    left = list(storage.iterdir())
    if left:
        return (f"{storage} still holds {[p.name for p in left[:5]]}; refusing, the "
                f"next arm would inherit another run's segments")
    return None


def qdrant_container_argv(name: str, image: str, storage: Path,
                          env: dict[str, str], cpuset: str | None = None) -> list[str]:
    """`docker run` for a Qdrant container on host networking.

    `--network host` rather than `-p`: a published port puts Docker's userland
    proxy in the request path, outside `--cpuset-cpus` and charged to neither
    engine, and on some hosts it never reaches the container at all. `env` is
    Qdrant's own `QDRANT__` settings (ports, segment number).
    """
    return ["docker", "run", "-d", "--name", name,
            *(["--cpuset-cpus", cpuset] if cpuset else []),
            "--network", "host",
            *(x for k, v in env.items() for x in ("-e", f"{k}={v}")),
            "-v", f"{storage}:/qdrant/storage",
            image]


# -------------------------------------------------------------------------
# Owners, scopes and ports
# -------------------------------------------------------------------------

#: The transient systemd scopes the engines run in, so each one's cgroup holds
#: that engine and nothing else, which is what makes its PSI columns its own.
#: Named, so a leftover from an interrupted run is findable and stoppable
#: rather than anonymous.
QDRANT_SCOPE = "strawmann-fullrun-qdrant"
STRAWMANN_SCOPE = "strawmann-fullrun-engine"


def _owner_file(name: str) -> Path | None:
    """Where the driver that started scope or container `name` records itself."""
    rt = os.environ.get("XDG_RUNTIME_DIR")
    return Path(rt) / "strawmann-owners" / name if rt else None


def _proc_start(pid: int) -> str | None:
    """`pid`'s start time in clock ticks, which tells it from a reused pid."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    fields = stat.rsplit(")", 1)[-1].split()
    return fields[19] if len(fields) > 19 else None


def claim(name: str) -> None:
    """Record this driver as the owner of scope or container `name`."""
    f = _owner_file(name)
    if f is None:
        return
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{os.getpid()} {_proc_start(os.getpid())}\n")
    except OSError:
        pass


def live_owner(name: str) -> int | None:
    """The pid of another driver that started `name` and is still running.

    None when this process started it, when nothing recorded an owner, or when
    the owner is gone (its pid dead, or reused by a process started later):
    then whatever holds the name is a leftover, and stopping it is cleanup.
    """
    f = _owner_file(name)
    try:
        pid_s, start = f.read_text().split() if f else ("", "")
        pid = int(pid_s)
    except (OSError, ValueError):
        return None
    if pid == os.getpid() or _proc_start(pid) != start:
        return None
    return pid


def maybe_scope(argv: list[str], unit: str) -> list[str]:
    """`argv` wrapped in a transient systemd scope, where that is available.

    Falls through unchanged without a user manager: a container, a CI runner,
    a machine without systemd. The run then measures everything except
    pressure, and the report says which kind of blank that is rather than
    reporting a zero.
    """
    if shutil.which("systemd-run") and os.environ.get("XDG_RUNTIME_DIR"):
        # Claimed only once a leftover is gone: a scope another live driver
        # owns stays its, and taking its owner record let this driver's
        # cleanup stop that driver's engine later. `systemd-run` then refuses
        # the name, and the start fails rather than stealing it.
        if stop_scope(unit):
            claim(unit)
        return ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", *argv]
    return argv


def stop_scope(unit: str) -> bool:
    """Stop a transient scope by name, including one an interrupted run left.

    Not one another driver still runs (`commit_ab`, `w9_ab`, an overlapping
    timer): stopping it by name killed a live night's engine. Reported and
    left, and the port check that follows refuses to start beside it. Returns
    whether the scope was stopped (or there was nothing to refuse).
    """
    if (owner := live_owner(unit)) is not None:
        print(f"  not stopping {unit}: it belongs to a running driver, pid {owner}",
              file=sys.stderr, flush=True)
        return False
    if shutil.which("systemctl") and os.environ.get("XDG_RUNTIME_DIR"):
        code, _ = sh(["systemctl", "--user", "stop", f"{unit}.scope"], 60)
        if code:
            # Missing scopes are normal on first launch. A failed stop of
            # an active unit must never license deletion of its files.
            code, state = sh(["systemctl", "--user", "show", "--property=ActiveState",
                              "--value", f"{unit}.scope"], 30)
            return code == 0 and state.strip() in {"inactive", "failed"}
    return True


def stop_leftover_scopes() -> None:
    """Stop both engines' scopes by name before the ports are asked.

    A night unit stopped with `systemctl --user stop` left both engines
    running in their own scopes (they are not in the unit's cgroup), and the
    next night's port check then waited out `--wait-for-gate` on them. The
    names are this harness's, so whatever holds them is a leftover, unless
    the driver that started it still runs (`stop_scope`).
    """
    for unit in (QDRANT_SCOPE, STRAWMANN_SCOPE):
        stop_scope(unit)


def held_port(entry: str) -> int | None:
    """The port a `ports_in_use` entry names: its leading number.

    Not a substring test over the entry. The rest of it is `ss`'s process
    detail, and on 2026-09-27 `"6334" in "6344 users:((\"strawmann\",pid=156334,...))"`
    read the conformance strawmANN's pid as Qdrant's gRPC port, so the differ
    refused to start Qdrant and a full run of rows went unlicensed.
    """
    head = entry.split(" ", 1)[0]
    return int(head) if head.isdigit() else None


def ports_in_use(ports: Sequence[int], container: str | None = None) -> list[str]:
    """Which of `ports` something already holds, and what holds them.

    strawmANN binds and exits on failure, which the harness reports as `strawmann
    exited immediately`, and why only in its log: a container left by an
    interrupted run cost two full runs their first arm before anyone read one.

    Our own leftover `container` is named and removed rather than reported,
    unless the driver that started it still runs; anything else is somebody's.
    """
    if container:
        # Through `sh`, which has a timeout and answers 127 where docker is not
        # installed: a host without Docker crashed here, and a hung daemon hung.
        rc, ours = sh(["docker", "ps", "-q", "-f", f"name=^{container}$"], 30)
        if rc == 0 and ours.strip() and (owner := live_owner(container)) is not None:
            print(f"  {container} belongs to a running driver, pid {owner}; "
                  f"leaving it", file=sys.stderr, flush=True)
        elif rc == 0 and ours.strip():
            print(f"  removing a leftover {container} from an interrupted run",
                  flush=True)
            sh(["docker", "rm", "-f", container], 120)
            time.sleep(2)

    busy = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            sk.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sk.bind(("0.0.0.0", port))
            except OSError:
                rc, who = sh(["ss", "-ltnp", f"sport = :{port}"], 30)
                detail = " ".join(who.split()[-1:]) if rc == 0 else ""
                busy.append(f"{port}{' ' + detail if detail else ''}")
    return busy


def refuse_busy_ports(name: str, ports: Sequence[int]) -> bool:
    """Whether something already holds one of `ports`, said on stderr.

    Asked by every `Engine.start` before it starts anything: an engine that
    cannot bind exits (strawmANN) or never comes up (Qdrant), and one that
    shares the host network with a leftover answers the readiness poll with
    the *old* engine, so the run measures whatever was already there.
    """
    stale = [p for p in ports_in_use(ports) if held_port(p) in ports]
    if stale:
        print(f"something still holds {name}'s ports: {'; '.join(stale)}", file=sys.stderr)
        print("  refusing rather than measuring whatever answers there", file=sys.stderr)
    return bool(stale)


def _terminate(p: subprocess.Popen, timeout: float) -> None:
    """Stop `p` by its PID, and reap it, so the next arm does not start beside
    a dying engine that still holds its port and its memory."""
    p.terminate()
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=30)


# -------------------------------------------------------------------------
# The protocol
# -------------------------------------------------------------------------

class Engine(Protocol):
    """One engine a driver starts and stops.

    `start` answers what is serving (a version for Qdrant, the pid for
    strawmANN) or None when it refused or the engine did not come up, having
    said why. `stop` stops only what this object started. `wipe_storage`
    empties the engine's storage, True when it is empty after.
    """

    name: str
    log: Path | None

    @property
    def ports(self) -> tuple[int, ...]: ...

    def start(self) -> str | None: ...

    def stop(self) -> None: ...

    def wipe_storage(self) -> bool: ...


def stop_and_wipe(engine: Engine, after_stop: Callable[[], None] | None = None) -> None:
    engine.stop()
    try:
        if after_stop:
            after_stop()
    finally:
        if not engine.wipe_storage():
            raise RuntimeError(f"{engine.name} storage cleanup failed")


@contextlib.contextmanager
def running_engine(engine: Engine, *, keep: bool = False,
                   after_stop: Callable[[], None] | None = None) -> Iterator[str | None]:
    """Own only a successful start. Release it even when an upload or measurement fails."""
    version = engine.start()
    try:
        yield version
    finally:
        if version is not None and not keep:
            stop_and_wipe(engine, after_stop)


def on_sigterm(_signum, _frame) -> None:
    """SIGTERM as an exit, so the `finally` blocks that stop the engines run.

    Python's default for SIGTERM is to die where it stands, and `systemctl
    --user stop` of a night unit sends exactly that: both engines outlived
    the run. Further SIGTERMs are ignored so they cannot cut the cleanup
    short; systemd's SIGKILL after its stop timeout still ends it.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(143)


def install_sigterm_handler() -> None:
    """For the `__main__` of every driver that starts an engine: an engine in a
    scope of its own outlives a driver that dies without stopping it."""
    signal.signal(signal.SIGTERM, on_sigterm)


def run_child(cmd: list[str], **popen) -> int:
    """A child driver's exit code, stopping the child when this one is stopped.

    `subprocess.run` kills its child with SIGKILL on the way out, which leaves
    the engines the child started running. After Ctrl-C the terminal has
    signalled the child already, so it is only waited for.
    """
    with subprocess.Popen(cmd, **popen) as p:
        try:
            return p.wait()
        except KeyboardInterrupt:
            p.wait()
            raise
        except SystemExit:
            p.terminate()
            p.wait()
            raise


# -------------------------------------------------------------------------
# strawmANN
# -------------------------------------------------------------------------

def wipe_strawmann_storage() -> bool:
    """Empty strawmANN's arena directory, for the reason Qdrant's is emptied.

    Each Qdrant arm gets a fresh store. Reusing strawmANN arenas made
    the size column misleading. It was
    then wrong in the section that matters: 7.50 GB against Qdrant's 1.41 GB, of
    which 3.07 GB was conformance arenas written hours earlier by another run on
    another corpus.

    Only the arena files this harness's collections produce, matched by suffix:
    the directory is a cache the operator may keep other things in.
    """
    d = paths.STRAWMANN_STORAGE
    # Made here, because every start that maps into it wipes it first, and
    # nothing else makes it: the engine refuses an absent `--data-dir`.
    d.mkdir(parents=True, exist_ok=True)
    ok = True
    freed = 0
    for f in d.glob("*.vectors.bin"):
        try:
            size = f.lstat().st_size
            f.unlink()
            freed += size
        except OSError as exc:
            ok = False
            print(f"  could not remove {f.name}: {exc}", flush=True)
    if freed:
        print(f"  wiped {freed / 1e9:.2f} GB of previous arenas from {d}", flush=True)
    return ok


#: The banner line the engine prints once its socket is bound (main.zig).
LISTENING_BANNER = re.compile(r"^strawmann listening on \S+:\d+$", re.MULTILINE)


def strawmann_listening(log_text: str) -> bool:
    """Whether the engine's log says it is listening. Not `"bind" in log`:
    only the usage text a refused flag prints says "bind", and it meant the
    engine was about to exit, not that it was ready."""
    return LISTENING_BANNER.search(log_text) is not None


def published_strawmann_argv(server_cpus: str, port: int, workers: int, capacity: int,
                             placement: workloads.Placement = PUBLISHED_PLACEMENT,
                             binary: Path | None = None,
                             extra: Sequence[str] = ()) -> list[str]:
    """The published engine's command line, pinned to `server_cpus`.

    One I/O thread plus `workers` must fit the set, because `--cpus` refuses
    rather than wrapping around: a pool short by one used to mean a worker
    landed on a core the run had isolated *away* from the server.

    `binary` is another build of the engine and `extra` its arm's flags
    (`--filtered-plan scan`), for `commit_ab.py`.
    """
    return [
        str(binary or ROOT / "zig-out/bin/strawmann"),
        "--port", str(port),
        "--capacity", str(capacity),
        # bfb opens ~threads x connections sockets; a server with fewer closes
        # the excess before the HTTP/2 preface and W4 reports a bare transport
        # error with no status.
        "--connections", "64",
        *strawmann_pin_args(server_cpus, workers, placement),
        # No `--no-bandwidth-probe`: the startup banner is the harness's
        # preferred record of the machine's bandwidth (`provenance.memory_
        # bandwidth` reads it from server.log and only falls back to running
        # `strawmann --probe` itself, from under the client's taskset). The
        # bus is saturated once either way, before any row runs; this way the
        # server measures it with the whole machine and the record says so.
        *extra,
    ]


@dataclasses.dataclass
class StrawmannNative:
    """strawmANN as a native process, started from `argv`.

    `wipe` empties the arena directory before the start, so the storage
    figure is this run's arenas; `scope` puts the engine in a transient
    systemd scope of its own (None for none). Build `argv` with
    `published_strawmann_argv` for the published engine.
    """

    argv: list[str]
    port: int
    log: Path
    wipe: bool = True
    scope: str | None = STRAWMANN_SCOPE
    name: str = "strawmann"
    proc: subprocess.Popen | None = dataclasses.field(default=None, init=False)

    @classmethod
    def published(cls, server_cpus: str, port: int, log: Path, workers: int, capacity: int,
                  placement: workloads.Placement = PUBLISHED_PLACEMENT,
                  binary: Path | None = None, extra: Sequence[str] = ()) -> StrawmannNative:
        """The engine as `fullrun` and the A/B drivers run it: pinned, and its
        arenas wiped before it maps anything unless it holds them in RAM."""
        return cls(published_strawmann_argv(server_cpus, port, workers, capacity,
                                            placement, binary, extra),
                   port, log, wipe=workloads.Placement.pinned != placement)

    @property
    def ports(self) -> tuple[int, ...]:
        return (self.port,)

    def wipe_storage(self) -> bool:
        """Free the arenas, where this engine maps any: `wipe` is false for
        one that holds its vectors in anonymous RAM (`pinned`)."""
        return not self.wipe or wipe_strawmann_storage()

    def start(self) -> str | None:
        # In a scope of its own, as the Qdrant side already is: a process started
        # from a shell inherits the shell's cgroup, which here holds the editor and
        # the harness, so `cgroup_holds_only` correctly refuses its pressure
        # figures: Qdrant reported `psi_scope=engine` and strawmANN `shared` in the
        # same report, in a section comparing the two. Wiped before the engine maps
        # anything, so the storage figure is this run's arenas.
        # Refused before anything is wiped, as `QdrantBinary.start` refuses.
        if self.scope and not stop_scope(self.scope):
            print("  refusing to start a second strawmann under its name", file=sys.stderr)
            return None
        if refuse_busy_ports(self.name, self.ports):
            return None
        if not self.wipe_storage():
            return None
        if "--data-dir" in self.argv:
            # The engine does not make it, and a fresh cache root has none.
            Path(self.argv[self.argv.index("--data-dir") + 1]).mkdir(parents=True,
                                                                    exist_ok=True)
        # Here, not at each call site, because opening the log is here: the per-pass
        # caller made the directory and the conformance caller did not, and nothing
        # creates the merged label's until a row has run.
        self.log.parent.mkdir(parents=True, exist_ok=True)
        argv = maybe_scope(self.argv, self.scope) if self.scope else self.argv
        with self.log.open("w") as fh:
            self.proc = p = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT,
                                             cwd=ROOT)
        try:
            for _ in range(60):
                time.sleep(0.5)
                if p.poll() is not None:
                    print(f"strawmann exited immediately; see {self.log}", file=sys.stderr)
                    print(self.log.read_text()[-2000:], file=sys.stderr)
                    return None
                if strawmann_listening(self.log.read_text(errors="replace")):
                    break
            else:
                # Alive and silent for 30 s used to fall through as started, and the
                # first row's transport error was the only sign.
                print(f"WARNING: strawmann (pid {p.pid}) has not said it is listening "
                      f"after 30 s; carrying on, see {self.log}", file=sys.stderr)
            time.sleep(1)
        except BaseException:
            # `running_engine` owns only a start that returned: an interrupt
            # in here would leave the engine holding its port and its cores.
            self.stop()
            raise
        print(f"  strawmann pid {p.pid}, port {self.port}", flush=True)
        return f"pid {p.pid}"

    def stop(self) -> None:
        if self.proc is None:
            return
        p, self.proc = self.proc, None
        # The scope first: with one, `p` is `systemd-run` and terminating it is not
        # reliably the same as stopping the engine it placed in a cgroup.
        stopped = not self.scope or stop_scope(self.scope)
        _terminate(p, 30)
        # Asked again: a shutdown slower than the first ask has ended by now.
        if not (stopped or stop_scope(self.scope)):
            raise RuntimeError(f"could not confirm shutdown of {self.scope}")


# -------------------------------------------------------------------------
# Qdrant
# -------------------------------------------------------------------------

def qdrant_cwd() -> Path:
    """Where Qdrant starts, which decides the `config/*.yaml` it merges.

    An empty directory unless `$QDRANT_CWD` names one. Qdrant embeds
    `config/config.yaml` at build time (`settings.rs`, `DEFAULT_CONFIG`), so
    from an empty directory its config is a function of the binary's sha256
    alone. The old default, three levels above the binary, was a checkout for
    `target/release/qdrant` and `~/.cache` for the cached copy the night runs
    use: 0930 merged the checkout's `config/` and 1003 did not, and nothing
    said so between the pairs. `provenance` records which it was.
    """
    if env := os.environ.get("QDRANT_CWD"):
        return Path(env)
    d = paths.CACHE / "qdrant-cwd"
    d.mkdir(parents=True, exist_ok=True)
    return d


def await_qdrant(rest: int, what: str, within_s: float = 180,
                 proc: subprocess.Popen | None = None, log: Path | None = None) -> str | None:
    """Poll the REST root until it answers, and report what version did.

    With `proc`, the native server, a start that dies is reported at once
    with the end of its `log` rather than after `within_s`.

    Shared by both start paths: the readiness condition is the same question
    whichever way the process was started, and the version is read from the
    server rather than from the tag or the path, because both of those are
    claims and this is the answer.
    """
    v, last = provenance.wait_qdrant_version(rest, within_s, proc.poll if proc else lambda: None)
    if v is not None:
        return v
    if proc and proc.poll() is not None:
        print(f"{what} {last} before it answered; see {log}", file=sys.stderr)
        print(log.read_text(errors="replace")[-2000:] if log else "", file=sys.stderr)
        return None
    print(f"{what} did not answer within {within_s:.0f}s ({last})", file=sys.stderr)
    return None


class ManagedQdrant:
    """Hold the lock until a confirmed stop and disposal of our own directory."""
    storage: Path
    lease: StorageLease | None = None
    running = False

    def start(self) -> str | None:
        previous = self.lease
        version = None
        try:
            version = self._start()
            return version
        finally:
            # Dispose only a lease acquired by this call, after a confirmed stop.
            if version is None and self.lease is not None and self.lease is not previous:
                if self.running:
                    self.stop()
                if not self.running:
                    self.wipe_storage()

    def acquire_storage(self) -> bool:
        try:
            if self.lease is None:
                self.lease = StorageLease.acquire(self.storage)
            else:
                self.lease.checked()
        except (ValueError, OSError) as exc:
            print(f"refusing Qdrant storage {self.storage}: {exc}", file=sys.stderr)
            return False
        return True

    @property
    def data_dir(self) -> Path:
        assert self.lease is not None
        return self.lease.checked()

    def wipe_storage(self) -> bool:
        if self.running or self.lease is None:
            return False
        lease, self.lease = self.lease, None
        try:
            # First try an unprivileged removal. Only the image's root-owned
            # contents may require a helper container.
            try:
                shutil.rmtree(lease.checked())
            except PermissionError:
                if not shutil.which("docker"):
                    raise
                if why := wipe_as_root(lease):
                    raise OSError(why) from None
                lease.checked().rmdir()
        except (OSError, ValueError) as exc:
            print(f"could not clean {lease.path}: {exc}", file=sys.stderr)
            return False
        finally:
            lease.close()
        return True


@dataclasses.dataclass
class QdrantBinary(ManagedQdrant):
    """A Qdrant *binary* on `server_cpus`, instead of the container.

    Same configuration expressed natively: `taskset` for `--cpuset-cpus`,
    `QDRANT__` variables for what the image took through `-e`, and no port to
    publish because there is no Docker proxy in the path.

    It exists because a container cannot be counted: `perf stat -p` on it fails
    (it runs as root, we do not, and `perf_event_paranoid` grants ptrace at no
    value), so `--perf` needs a binary to get two columns instead of one.

    The trade is provenance: §8.9 pins the target by digest and a path is not one,
    so `provenance.qdrant_build` records the sha256 and the version the server
    reports. A run that does not need counters should keep the image.

    Run from an empty directory (`qdrant_cwd`), so Qdrant serves the config
    compiled into the binary plus the `QDRANT__` variables, and nothing from a
    checkout whose `config/` moves with the operator's branch.

    `wipe=False` keeps the storage for a restart of the same binary within one
    experiment, which reloads its segments instead of paying a full ingest,
    as an A/B that restarts it per arm to change one setting would.
    """

    binary: Path
    server_cpus: str
    grpc: int
    rest: int
    storage: Path
    log: Path
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    wipe: bool = True
    scope: str = QDRANT_SCOPE
    name: str = "qdrant"
    proc: subprocess.Popen | None = dataclasses.field(default=None, init=False)

    @property
    def ports(self) -> tuple[int, ...]:
        return (self.grpc, self.rest)

    def _start(self) -> str | None:
        if not self.binary.exists():
            print(f"no qdrant binary at {self.binary}", file=sys.stderr)
            return None
        self.stop()
        if self.running:
            return None
        if self.wipe and self.lease is not None and not self.wipe_storage():
            return None
        if not self.acquire_storage():
            return None
        # A leftover from an interrupted run, which `stop` cannot reach because
        # its Popen handle died with the process that held it. The container
        # path has `docker rm -f <name>` for exactly this; the native path needs
        # the scope stopped by name, or the readiness poll gets an answer from
        # the *old* engine and reports a successful start of a process that
        # never started. Found by doing it: a second dry run "succeeded"
        # against the first one's server.
        if not stop_scope(self.scope):
            print("  refusing to start a second Qdrant under its name", file=sys.stderr)
            return None
        if refuse_busy_ports(self.name, self.ports):
            return None
        env = {
            **os.environ,
            # Qdrant's `settings.rs` defaults RUN_MODE to `development` and layers
            # `config/development.yaml` over the base config when run from a
            # checkout: `max_search_threads: 4`, audit logging of every request,
            # DEBUG logs, every feature flag. The Docker image sets `production`.
            # Unset, every native pair to 2026-09-25 measured that profile, and its
            # 4-thread search cap was Qdrant's 4.46 busy cores on W4 (findings 5).
            "RUN_MODE": "production",
            **self.env,
            "QDRANT__STORAGE__STORAGE_PATH": str(self.data_dir),
            "QDRANT__SERVICE__HTTP_PORT": str(self.rest),
            "QDRANT__SERVICE__GRPC_PORT": str(self.grpc),
            "QDRANT__TELEMETRY_DISABLED": "true",
        }
        self.log.parent.mkdir(parents=True, exist_ok=True)
        # In a cgroup of its own, so its PSI columns are the engine's and not the
        # operator's session. Docker gives every container a scope for free; a
        # binary from a shell inherits the shell's, so without this the native path
        # would trade PSI for perf rather than simply gaining perf. Falls back to a
        # bare `taskset` without systemd's user manager, and the report says which
        # kind of blank that is.
        argv = maybe_scope(["taskset", "-c", self.server_cpus, str(self.binary)], self.scope)
        print(f"  {' '.join(argv)}", flush=True)
        # Closed once the child holds its own copy, as strawmANN's start does.
        with self.log.open("wb") as fh:
            self.proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT,
                                         cwd=str(qdrant_cwd()), env=env)
        self.running = True
        return self._ready(f"binary {self.binary}")

    def _ready(self, what: str) -> str | None:
        if (v := await_qdrant(self.rest, what, proc=self.proc, log=self.log)) is not None:
            print(f"  qdrant {v} on cpus {self.server_cpus}, grpc {self.grpc} ({what})",
                  flush=True)
            return v
        self.stop()
        return None

    def stop(self) -> None:
        if self.proc is None:
            return
        p, self.proc = self.proc, None
        # The scope first, where there is one: `p` is then `systemd-run`, and
        # terminating it is not reliably the same as stopping the engine it
        # placed in a cgroup. `systemctl stop` is.
        stopped = stop_scope(self.scope)
        _terminate(p, 60)
        # Asked again: a shutdown slower than the first ask has ended by now.
        self.running = not (stopped or stop_scope(self.scope))


@dataclasses.dataclass
class QdrantDocker(ManagedQdrant):
    """The Qdrant image in a container named `container`, on host networking.

    `--cpuset-cpus` (when `server_cpus` is given) is why `fullrun` does not
    start it unpinned: the container may get this host's 5.16 GHz cores while
    strawmANN had the 3.29 GHz ones, and the ratio measures the scheduler.

    Host networking means the container binds the ports its `QDRANT__SERVICE__`
    settings name, so `grpc` and `rest` are set through `env` here and describe
    where it will be rather than where it is mapped to.
    """

    image: str
    container: str
    storage: Path
    grpc: int = 6334
    rest: int = 6333
    server_cpus: str | None = None
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    within_s: float = 180
    name: str = "qdrant"
    log: Path | None = None

    @property
    def ports(self) -> tuple[int, ...]:
        return (self.grpc, self.rest)

    def container_env(self) -> dict[str, str]:
        """`env`, plus the ports when they are not the image's own defaults."""
        ports = {} if (self.rest, self.grpc) == (6333, 6334) else {
            "QDRANT__SERVICE__HTTP_PORT": str(self.rest),
            "QDRANT__SERVICE__GRPC_PORT": str(self.grpc)}
        return {**self.env, **ports, "QDRANT__STORAGE__STORAGE_PATH": "/qdrant/storage"}

    def _start(self) -> str | None:
        if (owner := live_owner(self.container)) is not None:
            print(f"{self.container} belongs to a running driver, pid {owner}; "
                  f"refusing to wipe its storage or start beside it", file=sys.stderr)
            return None
        if not self.acquire_storage():
            return None
        # Hold the storage lock before removing a leftover, including on
        # hosts without a runtime directory for the owner record.
        self.remove()
        # Host networking: a leftover holding the ports would answer the
        # readiness poll as if this container had started.
        if refuse_busy_ports(self.name, self.ports):
            return None
        argv = qdrant_container_argv(self.container, self.image, self.data_dir,
                                     self.container_env(), cpuset=self.server_cpus)
        # A client timeout can leave the container running. Require a
        # confirmed removal before disposing of the mount in that case.
        self.running = True
        code, out = sh(argv, 300)
        if code != 0:
            if code != 127:
                self.running = False
            print(f"could not start {self.image}:\n{out}", file=sys.stderr)
            return None
        claim(self.container)
        # What the server says it is, not what the tag claims: a tag is mutable and
        # the reported version is what actually ran.
        if (v := await_qdrant(self.rest, self.image, self.within_s)) is not None:
            print(f"  qdrant {v} on cpus {self.server_cpus}, grpc {self.grpc} "
                  f"({self.image})", flush=True)
            return v
        self.stop()
        return None

    def remove(self) -> bool:
        """`docker rm -f` the container by name, unless another live driver owns it."""
        if (owner := live_owner(self.container)) is not None:
            print(f"  not removing {self.container}: it belongs to a running driver, "
                  f"pid {owner}", file=sys.stderr, flush=True)
            return False
        code, _ = sh(["docker", "rm", "-f", self.container], 120)
        return code == 0

    def stop(self) -> None:
        if self.running and self.remove():
            self.running = False
