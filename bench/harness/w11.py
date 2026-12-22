"""W11's mixed read/write rows: the append volume and its throttle, the clock
that ends the search, and the qps the row reports over the write window.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import dataclasses
import json
import math
import signal
import subprocess
import threading
import time
from pathlib import Path

from context import CTX, upload_n


def w11_n() -> int:
    """`W11_N` held at its stated *ratio* to what was actually uploaded.

    The ratio is the experiment, and `--dataset` shrinks the collection without
    anyone touching a knob — so the expectation had to become arithmetic. It was
    already wrong: on dbpedia-openai-100K the unscaled row appended 200,000
    points to a 100,000-point collection and reported `write overlap 4%`, its
    writer absent for almost all of a row calling itself mixed read/write.

    Scaled by `upload_n() / UPLOAD_N`, so a reduced `UPLOAD_N` and a smaller
    corpus take the same rule and SIFT1M is untouched.
    """
    if CTX.UPLOAD_N <= 0:
        return CTX.W11_N
    return max(1, round(CTX.W11_N * upload_n() / CTX.UPLOAD_N))


#: W11 and W11-steady: the appender's batch size. Named rather than repeated as
#: a literal because the throttle below is denominated in *batches* per second,
#: so the two cannot be allowed to drift apart.
W11_BATCH = 100


def w11_stop_at(t0: float, bg_t0: float | None, bg_t1: float | None) -> float:
    """When a mixed row's search stops, on the monotonic clock: the append's
    end plus `W11_SEARCH_MARGIN` of its span, or `W11_MAX_SEARCH_S` after the
    search started, whichever is first. While the append runs, the bound."""
    cap = t0 + CTX.W11_MAX_SEARCH_S
    if bg_t0 is None or bg_t1 is None:
        return cap
    # Never in bfb's first second: a SIGINT before it installs its handler
    # kills it with no output, and a writer that failed at once would then
    # leave a row that says nothing about why.
    return max(t0 + 1.0, min(cap, bg_t1 + CTX.W11_SEARCH_MARGIN * (bg_t1 - bg_t0)))


def run_search_until(cmd: list[str], stop_at, poll_s: float = 0.2) -> subprocess.CompletedProcess:
    """Run a bfb search and SIGINT it once the monotonic clock passes
    `stop_at()`, asked again every `poll_s` because the answer moves when the
    writer ends. bfb stops issuing on SIGINT, prints its summary, writes its
    JSON and `--jsonl-searches`, and exits 0.

    `clock_stopped` on the result says whether the SIGINT was sent: a search
    that finished its `-n` first, or failed, did not end on the clock, and
    the row's `search_stop` must not say it did."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    signalled = threading.Event()

    def watch() -> None:
        while p.poll() is None:
            if time.monotonic() >= stop_at():
                # Asked again at the last moment: `send_signal` does nothing to
                # a process `poll` has already reaped, and a search that ended
                # in between ended on its own `-n`, not on the clock.
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
                    signalled.set()
                return
            time.sleep(poll_s)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    out, err = p.communicate()
    watcher.join()
    done = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    done.clock_stopped = signalled.is_set()
    return done


class BackgroundWriter:
    """A mixed row's second bfb, writing for as long as the `with` body
    searches. Leaving the body waits for it and writes its output to `log`.

    Reaped on its own thread so its finish time is when it finished, not when
    the search did: `communicate()` after the search returned timestamped every
    append at the search's end, so `overlap_s` was always the whole row. An
    exception there is recorded, not lost: `t1` is always set, so the row is
    still built and says what happened to its writer.
    """

    def __init__(self, cmd: list[str], log: Path):
        self.cmd = cmd
        self.log = log
        #: Its start and end, monotonic (`t`) and epoch (`e`) seconds.
        self.t0 = self.e0 = 0.0
        self.t1: float | None = None
        self.e1: float | None = None
        self.text = ""
        #: What the reaper raised, "" when it did not.
        self.error = ""
        #: 0 unless the writer or its reaper failed.
        self.returncode = 0

    def __enter__(self) -> BackgroundWriter:
        self.t0, self.e0 = time.monotonic(), time.time()
        self._proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True)
        self._reaper = threading.Thread(target=self._reap, daemon=True)
        self._reaper.start()
        return self

    def _reap(self) -> None:
        try:
            self.text = self._proc.communicate()[0] or ""
        except Exception as e:  # noqa: BLE001  (recorded, and the row reports it)
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.t1, self.e1 = time.monotonic(), time.time()

    def __exit__(self, exc_type, *_) -> None:
        if exc_type is not None:
            self._proc.kill()  # the row is lost, so nothing waits for its append
        self._reaper.join()
        if self._proc.poll() is None:  # the reaper died before it reaped
            self._proc.kill()
            self._proc.wait()
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        self.returncode = 1 if self.error else self._proc.returncode
        self.log.write_text(self.text)

    @property
    def failure(self) -> str:
        """Why the writer failed: the reaper's exception, else its last lines."""
        return self.error or "\n".join(self.text.strip().splitlines()[-4:])


@dataclasses.dataclass
class WriteOverlap:
    """What a mixed row's search saw of its writer, as `Result` fields."""

    #: The row's qps: over the write window when there is one.
    qps: float | None = None
    overlap_s: float | None = None
    write_overlap_pct: float | None = None
    append_covered_pct: float | None = None
    #: The whole search's qps, when `qps` is the window's.
    qps_search: float | None = None
    write_window_s: float | None = None
    notes: list[str] = dataclasses.field(default_factory=list)


def write_overlap(writer: BackgroundWriter, t0: float, t1: float, *, ok: bool,
                  qps: float | None, search_s: float, completions: Path | None,
                  batch: int) -> WriteOverlap:
    """The search from `t0` to `t1` against its writer. `search_s` is the
    reader's search phase, not its process wall: the ramp and connect are not
    searching. A row that is not `ok` keeps its overlap and gets no notes."""
    out = WriteOverlap(qps)
    if writer.t1 is None or writer.e1 is None:
        return out
    out.overlap_s = round(max(0.0, min(t1, writer.t1) - max(t0, writer.t0)), 3)
    bg_wall = writer.t1 - writer.t0
    out.write_overlap_pct = round(min(100.0, 100 * out.overlap_s / max(search_s, 1e-9)), 1)
    if not ok:
        return out
    window = write_window_qps(search_completions(completions), batch, writer.e0, writer.e1)
    if window is not None:
        # The row's qps is the searches that ran while the writer did, and
        # its overlap is how much of the append that saw; the whole
        # search's figure stays beside it.
        out.qps_search, out.qps = qps, round(window[0], 1)
        out.write_window_s = round(window[1], 3)
        out.write_overlap_pct = round(min(100.0, 100 * out.write_window_s / max(bg_wall, 1e-9)), 1)
        out.notes.append(f"qps over the {out.write_window_s:.1f} s of the append the search saw"
                         + (f" ({qps:,.0f} over the whole search)" if qps else ""))
    if out.write_overlap_pct < 100 * W11_MIN_OVERLAP:
        # The reader's qps spans its whole duration whether or not the
        # writer was still there; below the floor the row is not measuring
        # concurrent *writes*. It is still measuring concurrent engine
        # work, which is why the note below no longer calls it quiet.
        out.notes.append(f"write overlap {out.write_overlap_pct:.0f}%")
    if writer.t1 < t1:
        # Not "a quiet collection": the writer exiting is not the
        # engine going quiet. W11's fifth of the corpus trips a
        # from-scratch rebuild that far outlives the append: on
        # dbpedia-openai-1m a 15 s append left the search running 282 s
        # at 175 qps against W10-ef128's 3,001 at the same `ef`. Reading
        # the remainder as quiet inverts the row's meaning.
        out.notes.append(f"append finished {t1 - writer.t1:.1f} s before the search did")
    elif t1 < writer.t1:
        out.append_covered_pct = round(100 * out.overlap_s / max(bg_wall, 1e-9), 1)
        out.notes.append(f"search finished {writer.t1 - t1:.1f} s before the append did "
                         f"({out.append_covered_pct:.0f}% of the append was covered)")
    return out


def w11_append_rate(points: int, span_s: float) -> int:
    """Points per second the appender writes: `-T` batches of `W11_BATCH`."""
    return w11_throttle(points, span_s) * W11_BATCH


def w11_throttle(points: int, span_s: float) -> int:
    """bfb's `-T`, in batches per second, so `points` take at least `span_s`
    to append. Rounded down: a rate rounded up ends the append before the
    span, and the search it was sized for outlives the writer."""
    return max(1, math.floor(points / W11_BATCH / span_s))


#: W11-steady's write volume, as a fraction of the corpus, and below
#: `collection.rebuild_ratio` (0.10) on purpose. W11 sits at 0.20 on every
#: corpus, which crosses the ratio only if the tail builds up: since strawmANN
#: links appends in the background (1fb2e43, and from upserts since
#: 2026-09-30) that happens only where the writer outruns the drainer, as at
#: d=1536 (3,300 points/s against about 1,000 linked), and not at d=128 or
#: d=512. So W11 measures the engine's incremental path at the rate it can
#: sustain and its rebuild beyond it, whichever the corpus puts it in; this
#: row is the ordinary case, writes a rebuild would not answer anyway.
W11_STEADY_RATIO = 0.05


def w11_steady_n() -> int:
    return max(1, round(upload_n() * W11_STEADY_RATIO))


#: The share of a concurrent row's search phase the write must cover for the
#: row to count as "search during write" (W11). Since the row is measured
#: over the write window, the share of the *append* its qps saw.
W11_MIN_OVERLAP = 0.9


def search_completions(path: Path | None) -> list[float]:
    """The `timestamp` of every record in bfb's `--jsonl-searches` file."""
    out: list[float] = []
    try:
        lines = path.read_text().splitlines() if path is not None else []
    except OSError:
        return out
    for line in lines:
        try:
            ts = json.loads(line).get("timestamp")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(ts, (int, float)):
            out.append(float(ts))
    return out


def write_window_qps(completions_ms: list[float], batch: int,
                     w0: float, w1: float) -> tuple[float, float] | None:
    """`(qps, window_s)` over the searches that completed while the writer ran.

    `completions_ms` are bfb's `--jsonl-searches --absolute-time` stamps
    (epoch milliseconds, one per request, taken as it completes); `w0` and
    `w1` bound the writer in epoch seconds. The window is the writer's span
    clipped to the searches' own, so neither a search that outlived the
    append nor one that started after it is counted as searching during it.

    This is what lets a mixed row's search be as long as it likes: findings 3
    sized it to *end* inside a fixed-rate append, from the previous pair's
    rate, and the rate moved with the search (0927 covered 10 to 12% of
    W11-steady's append, 0929 51% and 84% of W11's). A search that outlives
    the append now costs time and nothing else. None when fewer than two
    requests completed inside it.
    """
    stamps = sorted(t / 1000.0 for t in completions_ms)
    if len(stamps) < 2:
        return None
    a, b = max(w0, stamps[0]), min(w1, stamps[-1])
    inside = sum(1 for t in stamps if a < t <= b)
    if b <= a or inside < 2:
        return None
    return batch * inside / (b - a), b - a
