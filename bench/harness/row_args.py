"""What a row's bfb arguments say: its collection, `ef`, `-n`, quantization,
client concurrency and load mode, read back off the flags so no second
record of them can drift.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import contextlib
import re

from qdrant_config import W15_COLLECTION, W16_COLLECTION

from row_schema import LoadMode
from workload_types import DatasetOperation, FeatureOperation, QueryStrategy, Workload


def exact_of(w: Workload) -> bool:
    """Whether the row searched exhaustively (`--search-exact`).

    An exact row's recall@10 is 1.0 by construction, not by measurement, and
    §8.5's T1 is what certifies the construction: it checks exact search
    against the fp64 oracle. Recording the flag is what lets the §8 sink say
    so, instead of refusing the row for a recall it can never join — the sweep
    joins on `ef`, and an exhaustive search has none. W9 was rejected on every
    run this project has made for exactly that reason.
    """
    return "--search-exact" in w.args


def ef_of(w: Workload) -> int | None:
    """The `ef` a row searches at, if it names one.

    Rows that do not name one search at the engine's default, which is not the
    same claim, so they report None rather than 128.
    """
    return _flag_int(w.args, "--search-hnsw-ef")


def n_of(w: Workload) -> int | None:
    """The `-n` a row was invoked with, or None if it names none."""
    return _flag_int(w.args, "-n")


def quant_of(w: Workload) -> dict:
    """`--quantization-oversampling` / `--quantization-rescore`, as the row sent them."""
    out: dict = {"quantization_oversampling": None, "quantization_rescore": None}
    if "--quantization-oversampling" in w.args:
        with contextlib.suppress(IndexError, ValueError):
            out["quantization_oversampling"] = float(
                w.args[w.args.index("--quantization-oversampling") + 1])
    if "--quantization-rescore" in w.args:
        try:
            v = w.args[w.args.index("--quantization-rescore") + 1].lower()
            out["quantization_rescore"] = {"true": True, "false": False}[v]
        except (IndexError, KeyError):
            pass
    return out


#: bfb's own defaults at the pinned commit (`src/args/mod.rs`): `--parallel 2`,
#: `--threads 2`, `--connections 1`. `check_bfb_pin` is what makes recording
#: them a fact rather than a guess.
BFB_DEFAULT_PARALLEL = 2


BFB_DEFAULT_THREADS = 2


BFB_DEFAULT_CONNECTIONS = 1


def _flag_value(args: list[str], *names: str) -> str | None:
    """The value after the first of `names` present in `args` with one, or None."""
    for n in names:
        if n in args:
            i = args.index(n)
            if i + 1 < len(args):
                return args[i + 1]
    return None


def _flag_int(args: list[str], *names: str) -> int | None:
    """`_flag_value` as an integer, or None where it is absent or not one."""
    v = _flag_value(args, *names)
    if v is None:
        return None
    try:
        return int(v)
    except ValueError:
        return None


def client_concurrency(w: Workload) -> dict:
    """What the load generator was asked to offer, per row.

    The rows do not agree about this and the table prints their throughput in
    one column: W3 pins `-p 1`, the W10 ladder `-p 8` and the saturating rows
    `-p 64 -t 16 -c`. None of it reached `rows.json`, and W5, W6 and W12 took
    bfb's default of 2 at the time, so a reader comparing two qps
    cells could not see that one row offered four times the concurrency of the
    other. Findings 52 has the two wrong conclusions that came of it, both drawn
    in one sitting from the published columns.

    An unpinned flag records bfb's default rather than `None`: the row *did*
    offer a concurrency, and "unset" reads as "unknown" when it is neither.
    `client_defaults` says which values were not the row's own, because "pinned
    at 8" and "bfb's default of 2" are different facts about a measurement.

    `client_parallel` is `None` on an open-loop row, where it would be a
    fiction: bfb's own help says `--parallel` is "ignored when --rps is set",
    and §4's arms omit it deliberately, the rate being what paces them.
    """
    args = [str(a) for a in w.args]
    parallel = _flag_int(args, "-p", "--parallel")
    threads = _flag_int(args, "-t", "--threads")
    conns = _flag_int(args, "-c", "--connections")
    defaulted: list[str] = []
    if "--rps" in args or w.rps_fraction is not None:
        parallel = None
    elif parallel is None:
        parallel = BFB_DEFAULT_PARALLEL
        defaulted.append("-p")
    if threads is None:
        threads = BFB_DEFAULT_THREADS
        defaulted.append("-t")
    if conns is None:
        conns = BFB_DEFAULT_CONNECTIONS
        defaulted.append("-c")
    return {"client_parallel": parallel, "client_threads": threads,
            "client_connections": conns, "client_defaults": " ".join(defaulted)}


def load_mode_of(w: Workload) -> LoadMode:
    """Closed loop, open loop, or neither.

    §7.4: "`--rps` (fixed rate) and `--parallel` (closed loop) measure
    different things. Use `--rps` for latency claims and closed-loop for
    saturation throughput. Never quote a closed-loop p99 as a latency result."
    A reader cannot apply that rule unless the row says which it is, and
    inferring it from the workload id means encoding §4's table a second time.

    `--scroll -p 8` is a closed loop too: W13 was labelled `upload` because
    the test asked only about `--search`, and a scroll row with a five-figure
    qps then carried the load mode of an ingest row.
    """
    # `rps_fraction` as well as the flag: §4's open-loop arms carry the
    # fraction in the table and gain `--rps` only once the runner has resolved
    # it against measured saturation, so a row read straight from `table()`
    # has the intent and not yet the flag. Keying on the flag alone filed
    # every one of them as a closed loop — which is the exact §7.4 confusion
    # this function exists to prevent.
    if "--rps" in w.args or w.rps_fraction is not None:
        return LoadMode.open_loop
    # W16 searches on the config path, which spells no `--search`, and so
    # does W15: every BM25 search row was filed as an upload.
    if ("--search" in w.args or "--scroll" in w.args or w.dataset_tests == DatasetOperation.search
            or (w.text is not None and w.text.kind == DatasetOperation.search)
            or (w.feature is not None
                and w.feature.kind in (FeatureOperation.search, FeatureOperation.scroll))):
        return LoadMode.closed_loop
    return LoadMode.upload


def collection_of(w: Workload) -> str | None:
    v = _flag_value(w.args, "--collection-name")
    return v if v is not None else w.query_collection


def created_collection_of(w: Workload) -> str | None:
    """The collection an upload row creates. The text and filtered-tests rows
    name theirs in a config file, where `collection_of` does not look."""
    if w.text is not None:
        return W15_COLLECTION
    if w.dataset_tests is not None:
        return W16_COLLECTION
    if w.feature is not None:
        return w.feature.collection
    return collection_of(w)


def declined_upstream(w: Workload, declined: dict[str, tuple[str, str]]) -> str | None:
    """Why `w` cannot run because the upload that creates its collection was
    declined, or None. `declined` maps a collection to (upload row, detail).

    The 1211 night sent W20 and W20-sat to a collection whose upload had
    answered UNIMPLEMENTED: both came back FAILED on "collection not found",
    and a FAILED row refused the README over a documented non-goal.
    """
    c = None if w.upload_only else collection_of(w)
    if c is None or c not in declined:
        return None
    row, detail = declined[c]
    return f"{row} was declined: {detail}"


def unimplemented_detail(text: str) -> str:
    """What an UNIMPLEMENTED answer named, from bfb's output. The message runs
    to the gRPC metadata or the end of the line; a pattern that stopped at the
    first capital M cut "always in RAM" to "always in RA"."""
    m = re.search(r"not supported (.*?)(?: MetadataMap \{|$)", text, re.MULTILINE)
    return m.group(1).strip() if m and m.group(1).strip() else "documented non-goal"


def batch_size_of(w: Workload) -> int:
    v = _flag_int(w.args, "--search-batch-size")
    return v if v is not None else 1


def static_notes(w: Workload) -> list[str]:
    """What a reader has to know about a row that the number does not say."""
    out = []
    if batch_size_of(w) > 1:
        # bfb times the batch request, so p50/p99 are per 16 queries, not per
        # query; the table would otherwise read them as a 16x slower engine.
        out.append(f"per-batch latency ({batch_size_of(w)} queries/request)")
    if w.dataset_tests == DatasetOperation.search:
        out.append("queries and their conditions: the dataset's own tests.jsonl")
    elif w.query_collection and w.query_strategy != QueryStrategy.from_start:
        out.append(f"queries: dataset, {w.query_strategy}")
    if w.background:
        out.append("concurrent append of synthetic vectors; recall not measured")
    return out
