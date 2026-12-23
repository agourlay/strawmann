"""The measured phases of one arm: the engine it runs, the rows, the recall
sweeps, the read-backs and drops, and the paging they cause.

Split out of `fullrun.py`, which keeps `main` and re-exports these.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import results_io
from gate import settle
from run_common import (
    CONF,
    QDRANT_CONTAINER,
    QDRANT_GRPC,
    QDRANT_IMAGE,
    QDRANT_REST,
    QDRANT_STORAGE,
    RESULTS,
    ROOT,
    qdrant_segment_env,
    say,
    sh,
)
from run_config import RunConfig

import engines
import paths
import procstat
import workloads


def strawmann_engine(cfg: RunConfig, port: int, log: Path, workers: int,
                     capacity: int) -> engines.StrawmannNative:
    """The published engine on this run's cores, at its `--placement`."""
    return engines.StrawmannNative.published(cfg.server_cpus, port, log, workers, capacity,
                                             cfg.placement)


def qdrant_engine(server_cpus: str, binary: Path | None,
                  segment_policy: str) -> engines.QdrantBinary | engines.QdrantDocker:
    """Qdrant on the same cores strawmANN was given: `binary` natively when
    given (what `--perf` needs), else the pinned image in a container.

    `--network host` for the container rather than `-p`, because publishing a
    port puts Docker's userland proxy in the request path. It is not part of
    Qdrant, not covered by `--cpuset-cpus`, and its CPU is charged to neither
    engine (5.13 s inside twelve minutes, all in the traffic rows, against a 2%
    noise band) while strawmANN is a native process bfb connects to directly.

    `--segments 1` is §2's documented gap, set through the env var both start
    paths read (`qdrant_segment_env`), as `segment_policy` asks.
    """
    if binary is not None:
        return engines.QdrantBinary(binary, server_cpus, QDRANT_GRPC, QDRANT_REST,
                                    QDRANT_STORAGE, RESULTS / "qdrant-server.log",
                                    qdrant_segment_env(segment_policy))
    return engines.QdrantDocker(QDRANT_IMAGE, QDRANT_CONTAINER, QDRANT_STORAGE,
                                QDRANT_GRPC, QDRANT_REST, server_cpus,
                                qdrant_segment_env(segment_policy))


#: `collection.logGraphQuality`'s line, which the engine prints after every
#: build publishes. Parsed rather than re-derived: the alternative is a second
#: implementation of reachability in Python over a graph the harness cannot see.
#: `seed` is optional so a log written before the engine printed it still
#: parses: an older arm reads as "not recorded" rather than failing to load.
_GRAPH_LINE = re.compile(
    r"index: graph checksum=(?P<checksum>[0-9a-f]+) nodes=(?P<nodes>\d+) "
    r"unreachable=(?P<unreachable>\d+) in_degree_zero=(?P<in_degree_zero>\d+) "
    r"unreachable_with_out_edges=(?P<unreachable_with_out_edges>\d+)"
    r"(?: seed=0x(?P<seed>[0-9a-f]+))?")


def _graph_field(key: str, value: str) -> object:
    """One field of a graph line, typed.

    `checksum` and `seed` stay hex strings: both are identities rather than
    quantities, and an int would print the seed in a base nobody configured it
    in. Everything else is a count.
    """
    return value if key in ("checksum", "seed") else int(value)


def record_graph_quality(label: str, dataset: str) -> None:
    """Copy the engine's per-build graph statistics into this arm's `run.json`.

    §8.7 accepts that `buildParallel`'s graph depends on thread interleaving, and
    findings 34 measured what that is worth: three builds of one collection
    spreading 0.0062 of recall@10 at `ef` 512, wider than the gap between the two
    engines. It could only infer the mechanism, because nothing recorded the graph.

    Now the engine prints one line per published build and this lifts them into
    the record in build order, so a repeated run can put each pass's graph beside
    that pass's recall. Never fails the arm: this is provenance, and a missing
    line reads as "not recorded" rather than as zero.
    """
    log = RESULTS / label / "server.log"
    meta = RESULTS / label / "run.json"
    if not log.exists() or not meta.exists():
        return
    try:
        builds = [
            {k: _graph_field(k, v) for k, v in m.groupdict().items() if v is not None}
            for m in _GRAPH_LINE.finditer(log.read_text(errors="replace"))
        ]
        if not builds:
            return
        doc = json.loads(meta.read_text())
        doc["graph_builds"] = builds
        meta.write_text(json.dumps(doc, indent=2) + "\n")
    except (OSError, ValueError):
        return
    worst = max(builds, key=lambda b: b["unreachable"])
    seeds = {b["seed"] for b in builds if b.get("seed")}
    # Named in the line because §8.7 asks for the seed as provenance (six
    # builds at four seeds sit within 0.00003 of recall@10 under the engine's
    # draw, `decisions.md`). More than one means two collections were
    # built at different seeds, which no current path does and which would
    # make their recall curves incomparable.
    seed = f", seed 0x{seeds.pop()}" if len(seeds) == 1 else (
        f", {len(seeds)} DIFFERENT SEEDS" if seeds else ", seed not recorded")
    # A text corpus uploads placeholder vectors no row searches, so its
    # unreachable count is not a defect, and the bare line read like one.
    unsearched = " (placeholder vectors of a text corpus; no row searches them)" \
        if paths.is_text(dataset) else ""
    print(f"  graph: {len(builds)} build(s) published, worst "
          f"{worst['unreachable']:,} of {worst['nodes']:,} unreachable{seed}{unsearched}",
          flush=True)


def finish_conformance(sm: engines.Engine, qd: engines.Engine | None) -> None:
    """Stop both engines after the differ and free their storage, as each
    arm's finish does.

    The differ's arenas were left behind: sift1m 0929 ended with its
    conformance collections still on disk, for the next run's arm-start wipe
    to find.
    """
    try:
        engines.stop_and_wipe(sm)
    finally:
        if qd is not None:
            finish_qdrant_arm(qd)


def finish_strawmann_arm(sm: engines.Engine, label: str, dataset: str) -> None:
    """Stop the engine, read its graph builds off the finished log, and free
    its arenas now rather than at the next strawmANN arm's start.

    Nothing reads them once the arm is over, and kept they shared the disk with
    the Qdrant arm that follows: on dbpedia-openai-1m 45.7 GB of arenas beside
    Qdrant's 65.5 GiB W11-steady peak is about 110 GB, on a host with 86 GB free.
    """
    engines.stop_and_wipe(sm, lambda: record_graph_quality(label, dataset))


def finish_qdrant_arm(qd: engines.Engine) -> None:
    """Stop Qdrant and free its storage, for the same reason as strawmANN's."""
    engines.stop_and_wipe(qd)


def keep_qdrant_log(label: str, src: Path | None) -> Path | None:
    """Copy the native Qdrant's log (`src`, its `Engine.log`) into its arm, as
    strawmANN's `server.log` is: it is rewritten at every start, so by morning
    only the conformance run's survived (h-and-m 1012, FiQA 1014). A container
    has no log (None), and must not get the last native run's."""
    if src is None or not src.is_file():
        return None
    dest = RESULTS / label / "server.log"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return dest


def n_pin_path(label: str) -> Path:
    """Where an arm's `--min-duration` pins live: its base label, every pass."""
    return RESULTS / re.sub(r"-rep\d+$", "", label) / "n_factors.json"


def clear_n_pins(labels: list[str]) -> None:
    """Forget the pins a previous invocation left under these labels.

    They are this invocation's, shared by its passes, but the file outlived
    the run: a relaunch on a reused label read the old pins in pass 1 and so
    skipped the `--min-duration` escalation that would have set its own.
    """
    for label in labels:
        n_pin_path(label).unlink(missing_ok=True)


def clear_readback(label: str) -> None:
    """Forget the collections an earlier launch read back under this label.

    A failed read-back leaves the file as it is, so after a relaunch the
    publication checks judged the earlier launch's collections instead of
    refusing a pass with no record. The base label too: its file is a fold's
    copy of the first pass's.
    """
    for name in (label, re.sub(r"-rep\d+$", "", label)):
        (RESULTS / name / "collections.json").unlink(missing_ok=True)


def run_workloads(cfg: RunConfig, uri: str, label: str, storage: str | None,
                  only: list[str] | None = None) -> int:
    """§4's rows, with the load generator kept off the server's cores.

    `taskset` on the harness rather than on bfb itself, because the harness
    spawns bfb and affinity is inherited. A load generator sharing cores with
    the engine measures the two competing, and §7.4's open-loop rows are
    already sensitive enough to the client's own capacity (findings 15).
    """
    # Every invocation re-runs the §7.1 gate and rewrites `env.txt`, so every
    # invocation needs the machine to have gone quiet first, not just the
    # first one of an arm. See `settle`.
    settle(f"{label} rows")
    argv = ["taskset", "-c", cfg.client_cpus,
            str(ROOT / "bench/harness/workloads.py"), "run", uri, label,
            # A row under `MIN_ROW_S` measures bfb's ramp as much as the
            # engine. `workloads.py` has had the re-run since it had
            # `MIN_ROW_S`, but the sequence producing every published table
            # never asked for it, so W10-ef32/ef64 and W13 shipped short on
            # with a caveat instead. Not a knob here: one command
            # means no mode that publishes a ramp measurement.
            "--min-duration"]
    # `--min-duration`'s verdict, shared by every pass of this arm. Without it
    # a row whose duration straddles `MIN_ROW_S` settles at 2x in one pass and
    # 4x in another, and `aggregate.fold` then publishes a median of two
    # configurations under one `reps: 3` stamp, measured on W12 of
    # qd-dbp1m-perf-rel-0903,. Keyed on the arm's base label, so the
    # two engines pin independently: the slower one's rows are already long
    # enough and should not inherit the faster one's escalation.
    argv += ["--n-pin", str(n_pin_path(label))]
    if storage:
        argv += ["--storage", storage]
    if cfg.rps_reference:
        argv += ["--rps-reference", str(cfg.rps_reference)]
    argv += ["--memory-vectors", str(cfg.placement)]
    # §7.3's hardware counters, asked of both arms or of neither: a row measured
    # with `perf stat` attached and one measured without are not the same
    # experiment, and the report banners a pair that disagrees.
    if cfg.perf_set:
        argv += ["--perf", cfg.perf_set]
    argv += ["--session", cfg.session]
    if only:
        argv += only
    print(f"  {' '.join(argv)}", flush=True)
    r = subprocess.run(argv, cwd=ROOT)
    return r.returncode


#: Residencies each engine can actually serve, measured rather than assumed.
#: `preflight_placement` refuses in a second rather than after an hour.
_SERVES = {
    "strawmann": {workloads.Placement.pinned, workloads.Placement.cached,
                  workloads.Placement.cold},
    "qdrant": {workloads.Placement.cached, workloads.Placement.cold},
}


def preflight_placement(placement: str, engines: list[str]) -> str | None:
    """Why `placement` cannot be the run's shared residency, or None.

    Checked before the gate, because the alternative is discovering it when the
    second arm's first collection is refused, an hour in.
    """
    bad = [e for e in engines if placement not in _SERVES.get(e, set())]
    if not bad:
        return None
    return (f"{', '.join(bad)} cannot serve `{placement}` for dense vectors, and "
            f"§7.4 compares at one residency or not at all.\n"
            f"  servable by both: "
            f"{', '.join(sorted(set.intersection(*(_SERVES[e] for e in engines))))}")


def pass_labels(label: str, root: Path) -> list[str]:
    """The labels whose read-backs describe `label`'s rows: its passes.

    A fold's own `collections.json` is pass 1's, so a check that read it alone
    never saw passes 2 and 3, whose rows are in the medians too. A label that
    is one pass, or whose passes were pruned, answers for itself.
    """
    meta = results_io.read_json(root / label / "run.json")
    reps = [r for r in meta.get("rep_labels") or [] if (root / r).is_dir()]
    return reps if reps and reps[0] == meta["rep_labels"][0] else [label, *reps]


def readback_of(label: str, root: Path) -> list[dict]:
    """The collections `label`'s engine reported, or [] with no read-back."""
    doc = results_io.read_json(root / label / "collections.json")
    return [c for c in doc.get("collections") or []
            if isinstance(c, dict) and c.get("collection")]


def placement_mismatch(labels: list[str], results: Path | None = None) -> str | None:
    """Why the arms did not end up at the same residency, or None.

    The request is not the fact: the same lesson `--segments 1` taught, where
    Qdrant treated a request as a target and missed it. This reads
    `collections.json` back and compares what the engines *said* they served
    from, per collection, over every pass of both arms. A label with no
    read-back is `publish.missing_readback`'s to refuse.
    """
    root = results or RESULTS
    seen: dict[str, dict[str, set]] = {}
    for label in labels:
        served: dict[str, set] = {}
        for one in pass_labels(label, root):
            for c in readback_of(one, root):
                served.setdefault(c["collection"], set()).add(c.get("placement"))
        if served:
            seen[label] = served
    if len(seen) < 2:
        return None
    # Per collection: a row may ask for its own residency (W22 is cold on
    # both engines), and a collection one arm never built has no ratio.
    shared = set.intersection(*(set(m) for m in seen.values()))
    bad = sorted(c for c in shared
                 if len(got := set().union(*(m[c] for m in seen.values()))) != 1 or None in got)
    if not bad:
        return None
    detail = "; ".join(
        f"{c}: " + ", ".join(f"{lab} {'/'.join(sorted(map(str, m[c])))}" for lab, m in seen.items())
        for c in bad)
    return (f"the arms did not serve from one residency ({detail}). A ratio "
            f"between two residencies measures the residency.")


#: The collection §8.9's recall@100 is measured on: the fp32 one every
#: unquantized search row queries. The quantized collections get the default
#: sweep only: their §8.9 row is about quantization fidelity (T4), and a
#: hundred-deep recall on a lossy encoding answers a question nobody asked.
RECALL_100_COLLECTION = "bench2"


def run_recall(uri: str, label: str, client_cpus: str,
               collections: list[str] | None = None,
               paged: list[str] | None = None) -> int:
    """§7.4's other half: a qps without its recall is not publishable.

    Two passes. The first is the sweep the W10 rows join on `ef`, at limit 10. The
    second is §8.9's `recall@100`, which was a row field, a sink column, and null
    in all 64 rows ever ingested because nothing asked for more than ten results.

    Two passes rather than one wider one because the engines resolve width as
    `max(ef, limit)`: at limit 100 the nominal ef=32 and ef=64 both search at 100.
    `recall.py` drops those two and writes its own `.k100` file.

    A sweep that warned `!!` is appended to `paged`, for `paging_followup`
    to check against the rows that run after it.
    """
    rc = 0
    # `bench12` holds a prefix of the corpus, so a filtered grade's restricted
    # truth has to be built over that prefix. Passed from the table rather than
    # re-derived in `recall.py`: `workloads` owns `W12_N` and its corpus cap,
    # and a second derivation is a second definition that can drift.
    prefix = ["--filtered-base-n", str(workloads.w12_n())]
    passes = ([*prefix], ["--collections", RECALL_100_COLLECTION, "--limit", "100"])
    if collections is not None:
        # One phase's own collections, at the rows' limit only: recall@100 is
        # `bench2`'s (`RECALL_100_COLLECTION`).
        passes = (["--collections", ",".join(collections)],)
    for extra in passes:
        argv = ["taskset", "-c", client_cpus,
                str(ROOT / "bench/harness/recall.py"), label, "--engine", uri, *extra]
        print(f"  {' '.join(argv)}", flush=True)
        before, t0 = engine_major_faults(), time.monotonic()
        rc |= subprocess.run(argv, cwd=ROOT).returncode
        if (warn := paging_warning(" ".join(extra) or "every collection", before,
                                   engine_major_faults(), time.monotonic() - t0)):
            print(warn, flush=True)
            if paged is not None and warn.startswith("  !!"):
                paged.append(" ".join(extra) or "every collection")
    return rc


def engine_major_faults() -> int | None:
    """The running engine's major-fault count, or None when it cannot be read."""
    procs = procstat.engine_processes()
    if len(procs) != 1:
        return None
    got = (procstat.sched_counters(procs[0][0]) or {}).get("major_faults")
    return int(got) if isinstance(got, (int, float)) else None


def paging_warning(what: str, before: int | None, after: int | None, secs: float) -> str:
    """A recall sweep that paged the engine's arenas back in, said at the sweep.

    dbpedia 0929's first k=100 sweep ran at 33.7 q/s beside 182,555 major
    faults, and nothing said so there: the only trace was a drift note on a
    later row, naming no cause. A sweep's recall is unaffected by paging, but
    its time and the rows after it are, and they are read against it.
    """
    if before is None or after is None:
        # Qdrant's sweeps printed nothing a night, so silence read as zero
        # faults when it was a count nobody could read.
        return f"  note: recall sweep ({what}) took {secs:.0f} s, major faults unreadable"
    if after <= before:
        return ""
    n = after - before
    free = mem_available_gib()
    tail = f"; {free:.1f} GiB available now" if free is not None else ""
    if n < PAGING_WARN_FAULTS:
        # dbpedia 0930 printed six `!!`, several for a few thousand faults: a
        # count that small moves no row, and the warning it earned drowned the
        # 298,000 on W11.
        return f"  note: recall sweep ({what}) took {secs:.0f} s with {n:,} major faults{tail}"
    return (f"  !! recall sweep ({what}) took {secs:.0f} s with {n:,} major "
            f"faults: the engine was paging its arenas back in, and the rows after it "
            f"may be measured on a collection that was not resident{tail}")


def paging_followup(rows: list[dict], ids: list[str]) -> str:
    """Whether the rows after a paging sweep were resident, by their own faults.

    `paging_warning` says the rows after it "may be measured on a collection
    that was not resident", and nothing checked: dbpedia 1110 printed it three
    times while every later strawmANN search row took under 1,000 major faults.
    """
    after = [r for r in rows if r.get("id") in ids]
    took = [(r["id"], int(r["major_faults"])) for r in after
            if r.get("major_faults") is not None]
    if not took:
        return ("  note: the rows after the paging sweep have no major-fault count, so "
                "whether they were resident is unknown") if after else ""
    worst_id, worst = max(took, key=lambda x: x[1])
    if worst < PAGING_WARN_FAULTS:
        return (f"  note: the rows after the paging sweep took at most {worst:,} major "
                f"faults: they were resident")
    return f"  !! {worst_id} took {worst:,} major faults after the paging sweep"


def follow_paging(label: str, ids: list[str], paged: list[str]) -> None:
    """`paging_followup` on `label`'s rows `ids`, if a sweep before them paged."""
    if not paged:
        return
    paged.clear()
    path = RESULTS / label / "rows.json"
    rows = json.loads(path.read_text()) if path.is_file() else []
    if note := paging_followup(rows, ids):
        print(note, flush=True)


#: Major faults a recall sweep may take before `paging_warning` says `!!`:
#: 10,000 4 KiB pages, 40 MB, a fraction of a percent of any corpus here.
PAGING_WARN_FAULTS = 10_000


def mem_available_gib() -> float | None:
    """`MemAvailable` from /proc/meminfo, the page cache the next rows can have."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1 << 20)
    except (OSError, ValueError, IndexError):
        return None
    return None


#: Rows that mutate a collection the recall sweeps read, so the sweeps run
#: first. W11 appends to `bench2`, which then no longer matches a ground truth
#: describing exactly `UPLOAD_N`, and `recall.py` refuses that outright (§4.3).
#: Before the guard existed a `bench2` of 70,000 against a ground truth of
#: 1,000,000 produced a confident recall@10 of 0.1132.
#:
#: Derived, not a literal list: as `["W11"]` it missed `W11-steady`, which
#: appends to `bench2` for the same reason. The property is not the id, it is
#: that the row runs a concurrent writer, and `Workload.background` says so.
def mutating_rows() -> list[str]:
    """Row ids that write to a collection while other phases read it."""
    return [w.id for w in workloads.table() if w.background]


#: Keys under which a collection record carries a *second* read-back of itself
#: rather than another collection. Preserved across merges, and skipped by
#: anything walking a record's fields.
NESTED_CAPTURES = ("after_mutating_rows",)


def parse_segment_telemetry(doc: dict) -> dict[str, list[dict]]:
    """Per collection, what each of Qdrant's segments holds, from `/telemetry`.

    gRPC's `CollectionInfo` gives `segments_count` and nothing per segment, so
    "held 2 segments" could not say whether the second was a graph or the empty
    appendable Qdrant keeps for writes: `indexed_vectors_count ==
    points_count` made it likely, the files did not prove it, and the
    equal-work note had to call the count an upper bound. REST telemetry lists
    every segment with its points, which is the fact the note needs.
    """
    out: dict[str, list[dict]] = {}
    colls = ((doc.get("result") or {}).get("collections") or {}).get("collections") or []
    for c in colls:
        if not isinstance(c, dict) or not c.get("id"):
            continue
        segs = []
        for shard in c.get("shards") or []:
            for seg in ((shard or {}).get("local") or {}).get("segments") or []:
                info = (seg or {}).get("info") or {}
                segs.append({"points": info.get("num_points"),
                             "indexed": info.get("num_indexed_vectors"),
                             "type": info.get("segment_type"),
                             "appendable": info.get("is_appendable")})
        out[c["id"]] = segs
    return out


def qdrant_segments(uri: str) -> dict[str, list[dict]]:
    """`parse_segment_telemetry` for the Qdrant at `uri`, or {} when the REST
    port does not answer. The arm is addressed on its gRPC port; telemetry is
    on the REST one beside it. Only asked of a Qdrant arm (`capture_collections`
    is told which engine it reads): the port cannot say, since strawmANN's arm
    serves on Qdrant's 6334."""
    import urllib.parse
    import urllib.request
    u = urllib.parse.urlparse(uri)
    try:
        with urllib.request.urlopen(
                f"http://{u.hostname}:{QDRANT_REST}/telemetry?details_level=10",
                timeout=30) as r:
            return parse_segment_telemetry(json.loads(r.read()))
    except (OSError, ValueError):
        return {}


def capture_collections(uri: str, label: str, client_cpus: str,
                        names: list[str] | None = None,
                        into: str | None = None, qdrant: bool = False) -> int:
    """Read back what the engine actually built, while it is still up.

    §4 stamps the settings the harness *sent* and §8.9 pins the image by digest;
    neither reads anything back, so `--segments 1` was a request in the record
    rather than a fact, and for Qdrant it sets `default_segment_number`, which
    the optimizer treats as a target, making the segment count the largest single
    confound in the `ef` comparison.

    `into` nests the read-back under a key instead of replacing it, for a second
    look at a collection whose first look is the one the report should show. Must
    run before the engine stops, so it sits at the end of the arm.
    """
    out = RESULTS / label / "collections.json"
    names = names or workloads.upload_collections()
    tmp = out.with_suffix(".part.json")
    say(f"{label}: reading back the collection config for {', '.join(names)}")
    code, text = sh(["taskset", "-c", client_cpus,
                     *paths.conformance_argv(
                         "collection-info", "--engine", uri, "--label", label,
                         # Every collection any row creates, from the table rather
                         # than from a list kept in step by hand. The default was
                         # `bench0,bench2,bench6,bench7,bench8`, so `bench1` and
                         # `bench12` were simply absent from the report, and
                         # `bench12` is the one W12's numbers depend on.
                         "--collections", ",".join(names),
                         "--json", str(tmp))], 300, cwd=CONF)
    print(text.rstrip(), flush=True)
    if code != 0:
        print(f"!! could not read {label}'s collection config; the report will "
              f"say so rather than assume the requested settings held", flush=True)
        tmp.unlink(missing_ok=True)
        return 0
    # Qdrant's segments, one by one, beside the count gRPC gives. Absent for
    # strawmANN, which holds one graph per collection by construction.
    segs = qdrant_segments(uri) if qdrant else {}
    if segs:
        try:
            doc = json.loads(tmp.read_text())
            for c in doc.get("collections", []):
                got = segs.get((c or {}).get("collection"))
                if got is not None:
                    c["segments"] = got
                    c["populated_segments_count"] = sum(1 for g in got if g.get("points"))
            tmp.write_text(json.dumps(doc, indent=2) + "\n")
        except (OSError, json.JSONDecodeError):
            pass
    # Merged by collection name, because this now runs more than once: a
    # collection is read back immediately before it is dropped, so the record
    # describes it while it existed rather than reporting it absent. Without
    # the merge the last call would overwrite the earlier ones and
    # `unindexed_remainders` (which reads `indexed_vectors_count` from here)
    # would go blind on everything dropped early.
    merged = {}
    for path in (out, tmp):
        if not path.exists():
            continue
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        nest = into if path is tmp else None
        for c in doc.get("collections", []):
            if not isinstance(c, dict) or not c.get("collection"):
                continue
            name = c["collection"]
            was = merged.get(name, {})
            if nest:
                merged[name] = {**(was or c), nest: c}
            else:
                # A later plain read-back replaces the record but keeps the
                # nested second looks already attached to it.
                merged[name] = {**c, **{k: was[k] for k in NESTED_CAPTURES
                                        if k in was}}
    order = {c: i for i, c in enumerate(workloads.upload_collections())}
    out.write_text(json.dumps({
        "label": label, "engine": uri,
        "collections": sorted(merged.values(),
                              key=lambda c: order.get(c["collection"], 99)),
    }, indent=2) + "\n")
    tmp.unlink(missing_ok=True)
    return 0  # never fails the run: this is provenance, not a measurement


def drop_collections(uri: str, client_cpus: str, names: list[str]) -> None:
    """Delete collections nothing reads again, while the engine is still up.

    strawmANN is resident by design: one arena of `capacity x dim x 4` bytes per
    collection, first-touched at create, so a collection costs its full capacity
    from creation to process exit whether or not anything still reads it. Nothing
    dropped them until a tier had more collections than fit: five 1536-dimension
    arenas is 35.4 GiB before a graph, and that arm was OOM-killed at 45.6 GiB.

    Never fails the run: a drop that does not happen costs memory, and one that
    fails the arm costs the measurement.
    """
    if not names:
        return
    say(f"dropping collections nothing reads again: {', '.join(names)}")
    code, text = sh(["taskset", "-c", client_cpus,
                     *paths.conformance_argv("drop-collections", "--engine", uri,
                                             "--collections", ",".join(names))], 300, cwd=CONF)
    print(text.rstrip(), flush=True)
    if code != 0:
        print("!! could not drop them; the run continues and simply holds the "
              "memory it would have released", flush=True)


def split_after_dead_writers(stable: list[str]) -> tuple[list[str], list[str], list[str]]:
    """`stable` cut after the last row whose collection nothing reads again.

    Returns the rows up to and including it, the rows after, and the
    collections to drop in between. With no such row, everything is in the
    first part and nothing is dropped early. A dead writer the run does not
    include (`--only` without W1) drops nothing either.
    """
    writers = [r for r in workloads.rows_writing_dead_collections() if r in stable]
    if not writers:
        return list(stable), [], []
    cut = max(stable.index(r) for r in writers) + 1
    by_id = workloads.by_id()
    early = [c for r in writers if (c := workloads.collection_of(by_id[r]))]
    return stable[:cut], stable[cut:], early


def invocations_per_arm(features_only: bool = False) -> int:
    """How many times `measure` runs `workloads.py` for one arm, each behind
    its own `settle`: the stable rows (in two parts around a dead writer), then
    the mutating rows."""
    if features_only:
        return len(workloads.feature_groups())
    rows = [w.id for w in workloads.table()]
    mutators = mutating_rows()
    groups = workloads.isolated_groups() + workloads.feature_groups()
    isolated = {r for group, _ in groups for r in group}
    _, rest, _ = split_after_dead_writers([r for r in rows if r not in mutators and r not in isolated])
    return (1 + bool(rest) + len(groups)
            + any(r in mutators for r in rows))


def text_files(name: str) -> list[Path]:
    """What a text arm reads: the oracle's corpus and queries, bfb's layout."""
    tc = paths.text_dataset(name)
    return [tc.corpus, tc.queries, tc.bfb / "vectors.npy", tc.bfb / "payloads.jsonl"]


def text_relevance_argv(dataset: str, uri: str, label: str, v: workloads.TextVariant,
                        out: Path) -> list[str]:
    """One W15 variant's recall against `bench15` as the rows left it."""
    tc = paths.text_dataset(dataset)
    return paths.conformance_argv(
        "text-relevance",
        "--engine", uri, "--label", label,
        "--collection", workloads.W15_COLLECTION, "--field", workloads.TEXT_FIELD,
        "--corpus", str(tc.corpus), "--queries", str(tc.queries),
        *paths.text_tokenizer_flags(dataset),
        "--k1", str(v.k1), "--b", str(v.b),
        *(["--parity", v.parity] if v.parity else []),
        *(["--qrels", str(tc.qrels)] if tc.qrels else []),
        "--skip-upload", "--json", str(out))


def run_text_recall(dataset: str, uri: str, label: str, client_cpus: str) -> int:
    """W15's recall: `text-relevance` once per variant the table searches,
    gathered into `recall.TEXT_RECALL_FILE` for the sink and the report."""
    import recall
    rc, variants = 0, {}
    for v in workloads.text_variants():
        out = RESULTS / label / f"text_recall.{v.key}.json"
        argv = ["taskset", "-c", client_cpus, *text_relevance_argv(dataset, uri, label, v, out)]
        print(f"  {' '.join(argv)}", flush=True)
        r = subprocess.run(argv, cwd=CONF)
        rc |= r.returncode
        if r.returncode == 0:
            variants[v.key] = json.loads(out.read_text())
    path = recall.text_recall_path(label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": dataset, "collection": workloads.W15_COLLECTION,
                                "variants": variants}, indent=2) + "\n")
    return rc


def measure_text(cfg: RunConfig, uri: str, label: str, storage: str | None,
                 qdrant: bool = False) -> int:
    """A text corpus's arm: W15's rows, then each variant's recall over the
    collection they searched. Nothing in W15 writes after its upload."""
    say(f"{label}: W15, BM25 over a text index")
    rc = run_workloads(cfg, uri, label, storage)
    capture_collections(uri, label, cfg.client_cpus, names=[workloads.W15_COLLECTION],
                        qdrant=qdrant)
    say(f"{label}: W15's recall, one run per k1/b/filter variant")
    rc |= run_text_recall(cfg.dataset, uri, label, cfg.client_cpus)
    return rc


def features_only_refusal(asked: bool, dataset: str, features: tuple[str, ...]) -> str | None:
    """Why `--features-only` cannot run, or None. A text corpus has no feature
    tables, and an empty `$FEATURES` would make an arm of nothing."""
    if not asked:
        return None
    if paths.is_text(dataset):
        return f"{dataset} is a text corpus, and the feature tables are vector rows"
    if not features:
        return "$FEATURES names no table, so each arm would run nothing"
    return None


def measure_features(cfg: RunConfig, uri: str, label: str, storage: str | None,
                     qdrant: bool = False) -> int:
    """The feature rows, one collection at a time and without a sweep: bfb
    generates their points, so no ground truth describes them
    (`workloads.feature_groups`)."""
    rc = 0
    for group, coll in workloads.feature_groups():
        say(f"{label}: {', '.join(group)} in {coll}, then it goes")
        rc |= run_workloads(cfg, uri, label, storage, only=group)
        capture_collections(uri, label, cfg.client_cpus, names=[coll], qdrant=qdrant)
        drop_collections(uri, cfg.client_cpus, [coll])
    return rc


def measure(cfg: RunConfig, uri: str, label: str, storage: str | None,
            qdrant: bool = False) -> int:
    """Every row, the recall sweeps, then the rows that would invalidate them."""
    clear_readback(label)
    if paths.is_text(cfg.dataset):
        return measure_text(cfg, uri, label, storage, qdrant)
    if cfg.features_only:
        return measure_features(cfg, uri, label, storage, qdrant)
    client_cpus = cfg.client_cpus
    rows = [w.id for w in workloads.table()]
    mutators = mutating_rows()
    groups = workloads.isolated_groups()
    features = workloads.feature_groups()
    isolated = {r for group, _ in groups + features for r in group}
    stable = [r for r in rows if r not in mutators and r not in isolated]
    mutating = [r for r in rows if r in mutators]

    say(f"{label}: §4's rows, except {', '.join(mutating)}")
    # In two parts when a row writes a collection nothing reads again: that
    # collection goes the moment its row returns, before the next row shares
    # the engine with its background index build (`split_after_dead_writers`).
    first, rest, early = split_after_dead_writers(stable)
    rc = run_workloads(cfg, uri, label, storage, only=first)
    if early:
        capture_collections(uri, label, client_cpus, names=early, qdrant=qdrant)
        drop_collections(uri, client_cpus, early)
    if rest:
        # Its own header, or "where the hours went" charges these rows to the
        # drop above: laion 1003 printed 0:11:09 against dropping bench1.
        say(f"{label}: §4's rows {rest[0]} to {rest[-1]}")
        rc |= run_workloads(cfg, uri, label, storage, only=rest)

    # Read back, *then* drop: `collections.json` is provenance and
    # `unindexed_remainders` reads `indexed_vectors_count` out of it, so a
    # collection has to be recorded while it still exists.
    dead = [c for c in workloads.collections_droppable_after_rows() if c not in early]
    capture_collections(uri, label, client_cpus, names=dead, qdrant=qdrant)
    drop_collections(uri, client_cpus, dead)

    say(f"{label}: recall sweeps, while the collections still match the ground truth")
    paged: list[str] = []
    rc |= run_recall(uri, label, client_cpus, paged=paged)

    # Before the mutating rows, which query `bench2` alone, and which are
    # exactly where a rebuild of the whole of `bench2` wants the memory.
    swept = workloads.collections_droppable_after_sweeps()
    capture_collections(uri, label, client_cpus, names=swept, qdrant=qdrant)
    drop_collections(uri, client_cpus, swept)

    # One collection at a time, with the table's quantized ones gone: rows,
    # sweep, read-back, drop (`workloads.isolated_groups`).
    for group, coll in groups:
        say(f"{label}: {', '.join(group)} in {coll}, then its sweep, then it goes")
        rc |= run_workloads(cfg, uri, label, storage, only=group)
        follow_paging(label, list(group), paged)
        rc |= run_recall(uri, label, client_cpus, collections=[coll], paged=paged)
        capture_collections(uri, label, client_cpus, names=[coll], qdrant=qdrant)
        drop_collections(uri, client_cpus, [coll])

    rc |= measure_features(cfg, uri, label, storage, qdrant)

    # Only the survivors: the rest were read back before they were dropped,
    # and the merge above keeps all of it in one file.
    survivors = [c for c in workloads.upload_collections()
                 if c not in set(early) | set(dead) | set(swept) | workloads.isolated_collections()
                 and c not in {coll for _, coll in features}]

    # Before the mutating rows, not only after them. The survivor read-back
    # used to happen once, at the end of the arm, and the mutating rows append
    # into `bench2`, so the record said 1,250,000 points for a collection
    # every throughput, latency and recall row on the page searched at
    # 1,000,000. The report banners that honestly ("captured after the mutating
    # rows ... describes a state no search row was measured in"), which is the
    # right thing to do with the wrong capture, and the wrong capture was ours.
    capture_collections(uri, label, client_cpus, names=survivors, qdrant=qdrant)

    if mutating:
        say(f"{label}: {', '.join(mutating)} (mutates bench2, so it runs after the sweeps)")
        rc |= run_workloads(cfg, uri, label, storage, only=mutating)
        follow_paging(label, mutating, paged)
        # And after them, nested rather than over the top: what the appends
        # left behind is W11's own subject (findings 25, the rebuild still
        # catching up), so both states are kept and the report says which is
        # which.
        capture_collections(uri, label, client_cpus, names=survivors,
                            into="after_mutating_rows", qdrant=qdrant)
    return rc
