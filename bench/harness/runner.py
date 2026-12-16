"""Running one row: the gate and its retries, the engine settling, the
contamination and short-row policies, and `run_one`.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import perfstat
from commands import command_for, scale_n, warmup_command
from context import CTX
from qdrant_config import (
    final_indexing_threshold_kb,
    finish_qdrant_index,
    payload_index_suppressed,
    with_index_finish,
)
from row_args import (
    batch_size_of,
    client_concurrency,
    collection_of,
    created_collection_of,
    ef_of,
    exact_of,
    load_mode_of,
    n_of,
    quant_of,
    static_notes,
    unimplemented_detail,
)
from tables import rows_writing_dead_collections
from w11 import W11_MIN_OVERLAP, run_search_until, search_completions, w11_stop_at, write_window_qps

import procstat
import provenance
from bfb_output import background_of, latency_of, phases_of, precision_of, wall_qps_of
from host_load import cpu_sample, foreign_between, load_pct, load_per_core_pct, poll
from identity import stamp_hash
from row_schema import Result, Status
from workload_types import Workload

# `setup` lives in bench/, beside this directory, as it does for workloads.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup

#: A row that finished faster than this measured bfb's startup and the ramp as
#: much as the engine. It is flagged, and `--min-duration` scales `-n` up.
MIN_ROW_S = 2.0


#: bfb prints both. `rps = per_sec() / search_batch_size`, so on a batched row
#: `rps` counts batch *requests* while `qps` counts the queries inside them.
#: Reading `rps` on W5 made a 2.2x speedup look like a 7x regression, and two
#: independent runs agreed on the wrong number, repetition does not correct a
#: units error.
_QPS = re.compile(r"Median qps: ([0-9.]+)")


_RPS = re.compile(r"Median rps: ([0-9.]+)")


#: §12 requires an unsupported construct answer UNIMPLEMENTED naming itself,
#: whether it is a permanent §1 non-goal (sharding, sparse vectors) or an
#: unbuilt phase of §2's surface (payload, filtering — M7, optional per §10).
#: An engine doing that is behaving as specified; reporting it as FAILED makes
#: a boundary indistinguishable from a bug.
_UNIMPL = "Operation is not implemented or not supported"


def min_duration_action(w: Workload, r: Result, tries: int) -> str | None:
    """What `--min-duration` does with a row that came in under `MIN_ROW_S`.

    `"rerun"`, a reason it is *not* re-run, or None when the row is not short
    (or has already been re-run twice: a row still short at 4x is reported
    short). A row with a concurrent writer is never re-run: a second pass of
    W11 appends the same id range again, which overwrites rather than appends,
    and searches a collection the first pass already changed.
    """
    if (r.status != Status.ok or r.duration_s is None or r.duration_s >= MIN_ROW_S
            or w.upload_only):
        return None
    if w.background:
        return (f"short row ({r.duration_s:.2f} s < {MIN_ROW_S:.0f} s) but not re-run: "
                f"{w.id} mutates its collection, so a second pass would re-append the "
                f"same ids and search a different corpus")
    if tries >= 2:
        return None
    return "rerun"


#: How long to wait for the box to go quiet before re-measuring a contaminated
#: row, and how often to look. Short: the load these rows catch is a burst, and
#: a re-measurement that waits five minutes for a two-second interruption has
#: cost more than the row it is saving.
RETRY_SETTLE_TIMEOUT_S = 180.0


RETRY_SETTLE_SAMPLE_S = 2.0


#: How long one `bench/setup.py check` may take. It samples for seconds; a
#: hung probe (a stuck `docker` or `systemctl`) blocked the arm forever.
GATE_TIMEOUT_S = 300


def env_hash_of_gate(out: str) -> str | None:
    """§7.1's environment hash, read out of the gate's own output.

    Read rather than re-derived, for the reason `profile` is: `bench/setup.py`
    decides what goes into the hash — `smt=` among them — and a second
    derivation here would be a second definition that could drift from it.

    The pattern is the one `check` prints (`setup.py`, "environment hash: ..."),
    which is *not* the `env_hash=` line in the describe-mode body. The first cut
    of this matched the latter, so it never fired and every run.json carried a
    null hash while looking like it carried a real one -- a stamp that silently
    stamps nothing is worse than no stamp, because the refusal that reads it
    (`compare.env_matches`) then permits everything.
    """
    m = re.search(r"environment hash: ([0-9a-f]+)", out)
    return m.group(1) if m else None


def transient_gate_failure(out: str) -> bool:
    """Whether a failed `bench/setup.py check` failed on quiescence alone.

    The one failure waiting can fix: foreign load goes away, a governor or a
    boost setting does not. Shared by this module's per-row retry and
    `fullrun.wait_until_admitted`, which disagreed until 2026-09-27, when
    the second waited two hours on `governor=powersave` after a reboot.
    """
    fails = [ln for ln in out.splitlines() if "FAIL" in ln]
    return bool(fails) and all("NOT quiescent" in ln for ln in fails)


def run_gate_with_retry() -> subprocess.CompletedProcess:
    """`bench/setup.py check`, taken again while its only failure is a transient.

    `fullrun.settle` waits for the box to go quiet, then the gate samples /proc
    for a second; a burst landing between the two condemns the whole arm: a
    23%-of-a-core process arrived in that window and all 25 rows of
    pass 1 were stamped `gate=FAIL`.

    A failing governor will fail again in ten seconds; a process that happened to
    be running will not. So a gate failing on anything *other* than quiescence
    returns immediately, and one failing only on quiescence is waited out. The
    last attempt's output lands in `env.txt` either way, and after `GATE_RETRIES`
    the failing verdict stands and stamps every row.
    """
    for attempt in range(CTX.GATE_RETRIES + 1):
        argv = [sys.executable, str(CTX.ROOT / "bench/setup.py"), "check"]
        try:
            gate = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=GATE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            # A failure, and not a transient one: the row is stamped FAIL
            # rather than the arm waiting on a probe that does not return.
            return subprocess.CompletedProcess(
                argv, 1, f"FAIL  bench/setup.py check timed out after {GATE_TIMEOUT_S} s\n", "")
        if gate.returncode == 0:
            return gate
        out = gate.stdout + gate.stderr
        fails = [ln for ln in out.splitlines() if "FAIL" in ln]
        if not transient_gate_failure(out) or attempt == CTX.GATE_RETRIES:
            return gate
        who = next((ln.split("NOT quiescent:", 1)[1].strip()
                    for ln in fails if "NOT quiescent:" in ln), "foreign load")
        print(f"  §7.1 gate failed on {who} alone; waiting and taking it again "
              f"({attempt + 1} of {CTX.GATE_RETRIES})", flush=True)
        # The gate has two quiescence verdicts and they need two waits: a
        # named process is watched by the sampler that condemned it, but
        # "load X over N cores" with nobody named is the one-minute average
        # still carrying the previous phase, which no process sample can see
        # go away. Waiting on the sampler there returned in one tick, so five
        # retries were spent in fifteen seconds against a sixty-second decay.
        if who.startswith("load "):
            settle_load_for_retry()
        else:
            settle_for_retry()
    return gate  # unreachable; the loop returns


def settle_load_for_retry() -> None:
    """Wait for the load average to fall under the gate's own threshold.

    The same bound as `settle_for_retry`, polled at the same interval, and
    silent about giving up for the same reason.
    """
    poll(lambda: load_per_core_pct() <= setup.LOAD_PER_CORE_MAX_PCT,
         RETRY_SETTLE_TIMEOUT_S, RETRY_SETTLE_SAMPLE_S,
         lambda: print("      waiting for the load average to decay", flush=True))


def settle_for_retry() -> None:
    """Wait for the foreign process to go away before measuring the row again.

    Uses `foreign_between`, the same sampler that condemned the row, so waiting
    and judging are one instrument — the mistake `fullrun.settle` made by
    watching the load average while the gate watched processes.

    Bounded, and silent about giving up: if the box will not go quiet the row
    is measured anyway and comes back contaminated again, which
    `contaminated_action` then reports as contaminated on every attempt. That
    is the honest outcome and it needs no second message here.
    """
    def quiet() -> bool:
        before = cpu_sample()
        time.sleep(RETRY_SETTLE_SAMPLE_S)
        return not foreign_between(before, cpu_sample())

    poll(quiet, RETRY_SETTLE_TIMEOUT_S, 0,
         lambda: print("      waiting for the box to go quiet", flush=True))


def contaminated_action(w: Workload, r: Result, tries: int) -> str | None:
    """What to do with a row that had another process on the box while it ran.

    `"rerun"`, a reason it is not, or None when the row is clean.

    A contaminated row is not a slightly worse measurement: the calibration in
    `docs/validation.md` puts 18 foreign cores at +41% and 3 at +11%, and the
    report refuses the row a ratio. One such row also refuses the whole
    document — `render` will not splice a table into README.md when either arm
    has one — so a run of 27 rows can be lost to a burst of load during one of
    them. Measuring it again costs that row's wall clock and usually recovers
    it, which is a much better trade than the run.

    Never a row with a concurrent writer, for the same reason `--min-duration`
    will not re-run one: a second pass of W11 re-appends the same id range,
    which overwrites rather than appends, and searches a collection the first
    pass already changed. That guard is the reason this is a sibling of
    `min_duration_action` rather than a flag on it.
    """
    if r.status != Status.ok or not r.foreign or w.upload_only:
        return None
    if w.background:
        return (f"contaminated ({r.foreign}) but not re-run: {w.id} mutates its "
                f"collection, so a second pass would re-append the same ids and "
                f"search a different corpus")
    if tries >= CTX.CONTAMINATED_RETRIES:
        return (f"contaminated ({r.foreign}) on every one of "
                f"{CTX.CONTAMINATED_RETRIES + 1} attempts")
    return "rerun"


#: How quiet the engine has to get after an upload before the next row starts,
#: as a fraction of one core, and for how long.
ENGINE_IDLE_CORES = 0.05


ENGINE_IDLE_WINDOW_S = 1.0


ENGINE_IDLE_STABLE = 3


ENGINE_IDLE_TIMEOUT_S = 180.0


def settle_engine(pid: int | None, what: str) -> dict[str, float | None]:
    """Wait for the engine's own background work to finish, after an upload.

    bfb's `--wait-index` returns at *green*, and green is not idle: Qdrant's
    optimizer keeps running past it, so the next row measures search plus the
    residue. Measured, W3 straight after W2, three passes: 1,180 /
    2,013 / 1,402 qps at 5,024 / 528 / 3,252 us of CPU per query, inverse across
    every column at once, while strawmANN held 520/524/518. W2's own
    `index_wait_s` says which pass got lucky — 133 s against 96 and 88.

    That is findings 38's 28% spread on W3 and findings 41's runqueue wait, and
    neither is a property of Qdrant's search.

    Engine-agnostic on purpose: it watches the process's own CPU rather than
    asking Qdrant about its optimizer, so strawmANN returns on the first window.
    A timeout, not a loop forever, and what it waited is recorded on the row.
    """
    if pid is None:
        return {"engine_settle_s": None, "engine_settle_cores": None}
    t0 = time.monotonic()
    stable = 0
    last = procstat.cpu_seconds(pid)
    cores = None
    while time.monotonic() - t0 < ENGINE_IDLE_TIMEOUT_S:
        time.sleep(ENGINE_IDLE_WINDOW_S)
        now = procstat.cpu_seconds(pid)
        if last is None or now is None:
            # Engine gone; the row after this will say so. The last rate we
            # saw is not this engine's final rate and publishing it describes
            # a process that is not there, so the row carries no rate at all.
            cores = None
            break
        cores = (now - last) / ENGINE_IDLE_WINDOW_S
        last = now
        if cores <= ENGINE_IDLE_CORES:
            stable += 1
            if stable >= ENGINE_IDLE_STABLE:
                break
        else:
            stable = 0
    waited = round(time.monotonic() - t0, 2)
    # `cores` is still None when the very first window ended with the engine
    # gone, and a slow window can push `waited` past the threshold on that same
    # path — a loaded box where one `sleep` overruns is enough. Formatting None
    # with `{:.2f}` raised out of here instead of returning the row's nulls,
    # on every upload row, unguarded from `run_one`.
    if cores is None:
        if waited >= ENGINE_IDLE_WINDOW_S:
            print(f"    engine vanished while settling after {what} "
                  f"({waited:.1f}s); the row after this will say so", flush=True)
    elif cores > ENGINE_IDLE_CORES:
        # Only worth saying when it gave up *still busy*. Reporting the last
        # window on a normal exit prints a quiet number under a "still busy"
        # heading, which reads as the opposite of what happened.
        print(f"    engine still busy after {what}: waited {waited:.1f}s and it was "
              f"using {cores:.2f} cores when the wait timed out", flush=True)
    return {"engine_settle_s": waited,
            "engine_settle_cores": None if cores is None else round(cores, 3)}


def unmeasured_blanked(status: Status, perf_row: dict, io: dict,
                       perf: str | None) -> tuple[dict, dict]:
    """A row that did not measure carries no measurement.

    laion 1111's W16 rows failed in 0 s, and their counter sidecar and
    scheduler window still produced figures (`W16-ef64 | 0.63 | 2.11 1.058x
    nominal` in the report), which the fold then counted as a pass that had
    measured them. Blank as a row measured without the sidecar is blank. The
    I/O, pressure and RSS-split figures came from the same 0 s bracket, so
    they go as well; `rss_peak_bytes` and `storage_bytes` stay, as levels of
    the engine rather than of the row.
    """
    if status not in (Status.failed, Status.no_output):
        return perf_row, io
    return perfstat.blank(perf or ""), {**io, **dict.fromkeys(
        procstat.SCHED_FIELDS + procstat.IO_FIELDS + procstat.PSI_FIELDS + procstat.RSS_FIELDS)}


@dataclasses.dataclass(frozen=True)
class RowRequest:
    """One row for `run_one`: the workload, the engine and where its files
    go, and how it is measured. A re-run of the same row (`--min-duration`,
    a contaminated retry) is the same request with another `n_factor`."""

    #: The row.
    workload: Workload
    #: The engine's gRPC URI.
    uri: str
    #: The label directory the row's files go into.
    results: Path
    #: bfb's flags every row passes (`bfb_common`).
    common: list[str]
    #: The engine's storage directory, for the I/O and on-disk size columns.
    storage: str | None = None
    #: `-n` multiplier, from `--min-duration` or a pin.
    n_factor: int = 1
    #: The harness stamp (`harness_stamp`) and build identity rows carry.
    stamp: dict | None = None
    build: dict | None = None
    #: Run the warm-up query set first (not for an upload).
    warmup: bool = True
    #: The `perf stat` event set to attach, or None.
    perf: str | None = None
    #: Sample the engine's scheduler statistics around the row.
    sched_sampler: bool = False


def run_one(req: RowRequest) -> Result:
    w, uri, results, common = req.workload, req.uri, req.results, req.common
    storage, n_factor, stamp, build = req.storage, req.n_factor, req.stamp, req.build
    warmup, perf, sched_sampler = req.warmup, req.perf, req.sched_sampler
    stdout_path = results / f"{w.id}.stdout"
    n_table = n_of(w)
    if n_factor > 1 and not w.upload_only:
        w = dataclasses.replace(w, args=scale_n(w.args, n_factor))
    cmd = command_for(w, uri, results, common)

    # The warm-up runs before anything is sampled or bracketed, so nothing it
    # does lands on the row: not its CPU, not its I/O, not its foreign load.
    warmup_s = None
    wcmd = warmup_command(cmd, results, w.id) if warmup and not w.upload_only else None
    if wcmd is not None:
        tw = time.monotonic()
        subprocess.run(wcmd, capture_output=True, text=True)
        warmup_s = round(time.monotonic() - tw, 3)
    # A mixed row is measured over its writer's span (`write_window_qps`), so
    # the reader stamps each search as it completes.
    search_jsonl = results / f"{w.id}-search.jsonl" if w.background else None
    # The previous pass's JSON goes too: a re-run that failed read its
    # latency, upload_s, index_wait_s and bfb_precision as its own, and one
    # that exited 0 without writing was filed ok on the old qps rather than
    # no-output.
    (results / f"{w.id}.json").unlink(missing_ok=True)
    (results / f"{w.id}-write.json").unlink(missing_ok=True)
    if search_jsonl is not None:
        search_jsonl.unlink(missing_ok=True)
        cmd = [*cmd, "--jsonl-searches", str(search_jsonl), "--absolute-time", "true"]

    l0, cpu0 = load_pct(), cpu_sample()
    when = provenance.now_iso()
    # Bracket the row: I/O is the difference, storage and RSS are the level
    # afterwards. Taken around `bfb` rather than around the whole run so an
    # upload row's writes are attributed to it and not smeared over the table.
    io0 = procstat.snapshot(storage)

    # `perf stat` on the same bracket as the /proc snapshots either side, so a
    # disagreement between the two instruments is about the counters and not
    # about what they covered. Off unless asked for.
    # Per-thread scheduler counters banked while the row runs, so a thread that
    # exits mid-row is still counted. Also off by default — it costs `open`s per
    # thread per tick. Without it the end-of-row sum is survivors-only and
    # `sched_coverage` says how much was missed (0.106 on Qdrant's W3,
    # findings 41).
    sampler = None
    if sched_sampler and io0 is not None:
        sampler = procstat.SchedSampler(io0.pid).start()

    car = None
    if perf and io0 is not None:
        car = perfstat.Sidecar(io0.pid, perf)
        if not car.start():
            # Said out loud. A silent failure here produces a full table of
            # blank hardware columns and nothing that says the instrument
            # never attached.
            print(f"    !! perf sidecar did not attach: {car.note}")

    # A concurrent row starts its second bfb first, so the writes are in
    # flight when the first query goes out. Its output goes to its own files
    # (`<id>-write.json`, `<id>-write.stdout`) so neither process's JSON
    # overwrites the other's.
    bg = None
    bg_t0 = bg_t1 = None
    bg_e0 = None
    bg_done: dict = {}
    if w.background:
        bg_cmd = [str(CTX.BFB), *common, "--uri", uri,
                  "--json", str(results / f"{w.id}-write.json"), *w.background]
        bg_t0, bg_e0 = time.monotonic(), time.time()
        bg = subprocess.Popen(bg_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)

        # Reaped on its own thread so its finish time is when it finished, not
        # when the search did — `communicate()` after the search returned
        # timestamped every append at the search's end, so `overlap_s` was always
        # the whole row. An exception here is recorded, not lost: `t1` is always
        # set, so the row is still built and says what happened to its writer.
        def _reap() -> None:
            try:
                bg_done["text"] = bg.communicate()[0]
            except Exception as e:  # noqa: BLE001  (recorded, and the row reports it)
                bg_done["error"] = f"{type(e).__name__}: {e}"
            finally:
                bg_done["t1"], bg_done["e1"] = time.monotonic(), time.time()

        reaper = threading.Thread(target=_reap, daemon=True)
        reaper.start()

    t0 = time.monotonic()
    if w.background:
        proc = run_search_until(cmd, lambda: w11_stop_at(t0, bg_t0, bg_done.get("t1")))
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    # The second half of a two-phase upload, inside the bracket: the build is
    # the row's work, as strawmANN's is inside bfb's own wait.
    finish_s, finish_err = None, ""
    final_kb = final_indexing_threshold_kb(w)
    if (final_kb is not None and proc.returncode == 0 and io0 is not None
            and io0.comm.startswith("qdrant")):
        try:
            finish_s = finish_qdrant_index(uri, created_collection_of(w) or "", final_kb)
        except (OSError, ValueError, TimeoutError) as e:
            finish_err = f"two-phase upload, lowering indexing_threshold: {e}"
    t1 = time.monotonic()
    wall = t1 - t0
    secs = int(wall)

    bg_text, bg_rc, bg_err = "", 0, ""
    if bg is not None:
        reaper.join()
        bg_text, bg_t1, bg_err = bg_done.get("text") or "", bg_done.get("t1"), bg_done.get("error", "")
        if bg.poll() is None:  # the reaper died before it reaped
            bg.kill()
            bg.wait()
        if bg.stdout is not None:
            bg.stdout.close()
        bg_rc = 1 if bg_err else bg.returncode
        (results / f"{w.id}-write.stdout").write_text(bg_text or "")

    # Stopped before the closing snapshot, so the hardware window ends where
    # the /proc window does rather than also covering the thread walk.
    perf_row = car.stop() if car is not None else perfstat.blank(perf or "")
    banked = sampler.stop() if sampler is not None else None
    io = procstat.delta(io0, procstat.snapshot(storage), banked)
    huge = procstat.huge_pages(io0.pid if io0 is not None else None)
    huge |= procstat.memory_state(io0.pid if io0 is not None else None)
    stdout_path.write_text(proc.stdout + proc.stderr)
    # Every number bracketing the row is closed here, ambient ones included,
    # because `foreign_between` divides foreign CPU by `after.t - before.t`: a
    # settle inside the bracket lengthens the denominator and dilutes the §7.1
    # verdict on exactly the rows that needed it (1.50 cores over a 90 s upload
    # fails; 0.61 over a wall stretched by a 130 s settle passes). The settle
    # runs after this, not before.
    l1, cpu1 = load_pct(), cpu_sample()
    # What ran beside the row, from CPU time consumed *during* it.
    foreign = foreign_between(cpu0, cpu1)
    # Now that nothing is left to measure, wait for the engine's own
    # background work. This protects the *next* row and cannot touch this one.
    # Not after a row whose collection is never read again: the caller drops
    # it, which ends the background work a settle would only have waited on
    # (`rows_writing_dead_collections`).
    dead_writer = w.id in rows_writing_dead_collections()
    if dead_writer:
        print(f"    no settle: nothing reads {collection_of(w)} again, and fullrun drops "
              f"it now; a hand run should drop it before the next row", flush=True)
    settled = (settle_engine(io0.pid if io0 is not None else None, w.id)
               if w.upload_only and not dead_writer else
               {"engine_settle_s": None, "engine_settle_cores": None})

    text = proc.stdout + proc.stderr
    if finish_err:
        status, detail = Status.failed, finish_err
    elif proc.returncode == 0 and bg_rc == 0:
        status, detail = Status.ok, ""
    elif _UNIMPL in text:
        status, detail = Status.not_applicable, unimplemented_detail(text)
    elif proc.returncode != 0:
        status, detail = Status.failed, "\n".join(text.strip().splitlines()[-4:])
    else:
        status = Status.failed
        detail = "concurrent append failed: " + (
            bg_err or "\n".join((bg_text or "").strip().splitlines()[-4:]))

    qps_med = rps = None
    wallq: dict = {}
    notes = static_notes(w)
    if n_of(w) != n_table:
        notes.append(f"-n {n_of(w)} ({n_factor}x the table's {n_table})")
    if bg_err:
        notes.append(f"append reaper failed: {bg_err}")
    if status == Status.ok:
        mq, mr = _QPS.findall(text), _RPS.findall(text)
        qps_med = float(mq[-1]) if mq else None
        rps = float(mr[-1]) if mr else None
        wallq = wall_qps_of(results, w.id, batch_size_of(w))
        if wallq and wallq["duration_s"] < MIN_ROW_S:
            notes.append(f"short (<{MIN_ROW_S:.0f} s): {wallq['duration_s']:.2f} s of "
                         f"queries; the ramp is a visible share of the row")
    # The tables print the wall figure; bfb's median stays beside it. A row
    # whose JSON was not written (a failed row) keeps the median so nothing
    # that was measured is lost.
    qps = wallq.get("qps_wall", qps_med) if status == Status.ok else None
    if status == Status.ok and qps is None and not w.upload_only:
        # Exit 0 with nothing to read is not a measurement.
        status = Status.no_output
        detail = (f"bfb exited 0 but wrote no {w.id}.json and printed no `Median qps`; "
                  f"see {stdout_path.name}")

    bgd = background_of(results, w.id) if w.background else {}
    overlap = None
    overlap_pct = None
    covered_pct = None
    qps_search = window_s = None
    if bg is not None and bg_t0 is not None and bg_t1 is not None:
        overlap = round(max(0.0, min(t1, bg_t1) - max(t0, bg_t0)), 3)
        bg_wall = bg_t1 - bg_t0
        # Against the reader's search phase (bfb's own `duration_secs`), not
        # its process wall: the ramp and connect are not searching.
        search_s = wallq.get("duration_s") or wall
        overlap_pct = round(min(100.0, 100 * overlap / max(search_s, 1e-9)), 1)
        window = (write_window_qps(search_completions(search_jsonl), batch_size_of(w),
                                   bg_e0, bg_done["e1"])
                  if status == Status.ok and search_jsonl is not None
                  and bg_e0 is not None and bg_done.get("e1") is not None else None)
        if window is not None:
            # The row's qps is the searches that ran while the writer did, and
            # its overlap is how much of the append that saw; the whole
            # search's figure stays beside it.
            qps_search, qps = qps, round(window[0], 1)
            window_s = round(window[1], 3)
            overlap_pct = round(min(100.0, 100 * window_s / max(bg_wall, 1e-9)), 1)
            notes.append(f"qps over the {window_s:.1f} s of the append the search saw"
                         + (f" ({qps_search:,.0f} over the whole search)" if qps_search else ""))
        if status == Status.ok and overlap_pct < 100 * W11_MIN_OVERLAP:
            # The reader's qps spans its whole duration whether or not the
            # writer was still there; below the floor the row is not measuring
            # concurrent *writes*. It is still measuring concurrent engine
            # work, which is why the note below no longer calls it quiet.
            notes.append(f"write overlap {overlap_pct:.0f}%")
        if status == Status.ok:
            if bg_t1 < t1:
                # Not "a quiet collection": the writer exiting is not the
                # engine going quiet. W11's fifth of the corpus trips a
                # from-scratch rebuild that far outlives the append — on
                # dbpedia-openai-1m a 15 s append left the search running 282 s
                # at 175 qps against W10-ef128's 3,001 at the same `ef`. Reading
                # the remainder as quiet inverts the row's meaning.
                notes.append(f"append finished {t1 - bg_t1:.1f} s before the search did")
            elif t1 < bg_t1:
                covered_pct = round(100 * overlap / max(bg_wall, 1e-9), 1)
                notes.append(f"search finished {bg_t1 - t1:.1f} s before the append did "
                             f"({covered_pct:.0f}% of the append was covered)")
            if bgd.get("background_pps") is not None:
                notes.append(f"append {bgd['background_pps']:,.0f} points/s")

    perf_row, io = unmeasured_blanked(status, perf_row, io, perf)

    return Result(
        w.id, status, secs, l0, l1, foreign, qps, rps, detail,
        when=when, session=CTX.SESSION,
        load_mode=load_mode_of(w),
        # Not from a row that did not measure, whatever JSON it left behind.
        latency=(latency_of(results, w.id)
                 if status not in (Status.failed, Status.no_output) else {}),
        **client_concurrency(w),
        ef=ef_of(w),
        exact=exact_of(w),
        wall_s=round(wall, 3),
        **with_index_finish(phases_of(results, w.id), finish_s),
        io_source=io.get("io_source", ""),
        rss_peak_bytes=io.get("rss_peak_bytes"),
        storage_bytes=io.get("storage_bytes"),
        **{k: io.get(k) for k in procstat.IO_FIELDS},
        **{k: io.get(k) for k in procstat.SCHED_FIELDS},
        **{k: io.get(k) for k in procstat.PSI_FIELDS},
        **{k: io.get(k) for k in procstat.RSS_FIELDS},
        psi_scope=io.get("psi_scope", ""),
        **huge,
        **perf_row,
        collection=collection_of(w), recall_joinable=w.recall_joinable,
        qps_bfb_median=qps_med,
        duration_s=wallq.get("duration_s"), n_queries=wallq.get("n_queries"),
        overlap_s=overlap, notes="; ".join(notes),
        n_requested=n_of(w),
        harness_hash=stamp_hash(stamp) if stamp is not None else None,
        ratio_policy=w.ratio_policy, write_overlap_pct=overlap_pct,
        append_covered_pct=covered_pct, qps_search=qps_search, write_window_s=window_s,
        qps_basis="write-window" if window_s is not None else "",
        needs_payload_index=w.needs_payload_index,
        payload_index_suppressed=payload_index_suppressed(w),
        warmup_s=warmup_s,
        **quant_of(w),
        acorn="--acorn" in w.args,
        **precision_of(results, w.id),
        search_stop="clock" if getattr(proc, "clock_stopped", False) else "",
        **bgd,
        **settled,
        **(build or {}),
    )
