"""§4's workload table, and what is derived from it: the isolated encodings,
W15's and W16's rows, the oversampling policies, and which collections the
phases read, drop and upload.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

from context import CTX, corpus, upload_n, w12_n
from qdrant_config import (
    EF_LADDER,
    W15_COLLECTION,
    W15_LADDER,
    W16_ACORN,
    W16_COLLECTION,
    W16_EF,
    collection_flags,
    w16_limit,
    w16_n,
)
from row_args import collection_of, ef_of
from tables_features import feature_table
from w11 import W11_BATCH, w11_n, w11_steady_n, w11_throttle

import paths
from identity import COLLECTIONS as SEARCH_COLLECTIONS
from workload_types import (
    DatasetOperation,
    OversamplingPolicy,
    QueryStrategy,
    TextSpec,
    Workload,
    flags,
)


def collections_read_after_rows() -> set[str]:
    """Collections still read once the stable-row phase is over.

    Two things read after it: the recall sweeps (`recall.COLLECTIONS`) and the
    mutating rows, which `fullrun` defers past the sweeps. Everything else a
    row created is finished with, and on a resident engine "finished with" and
    "still costing its full capacity" are the same state until something drops
    it.

    Imported here rather than duplicated: the sweep set is `recall.py`'s to
    define, and a list of collection names kept in step by hand is the bug
    `upload_collections` already exists to prevent.
    """
    live = set(SEARCH_COLLECTIONS)
    for w in table():
        if w.background and w.query_collection:
            live.add(w.query_collection)
    return live


def collections_droppable_after_rows() -> list[str]:
    """Collections nothing reads again once the stable rows are done.

    `bench1` is the one that matters: W1 measures ingest into it and no row,
    sweep or later phase touches it again, so it holds a full arena — 7.08 GiB
    at the 1M tier — from the first row to process exit for a measurement that
    finished minutes earlier.
    """
    live = collections_read_after_rows()
    return [c for c in upload_collections() if c not in live]


def rows_writing_dead_collections() -> list[str]:
    """Upload rows whose collection nothing reads once the row is done.

    W1: it uploads `bench1` with `--skip-wait-index` and no later row, sweep
    or phase reads `bench1`. Qdrant indexes it in the background regardless,
    so the settle after W1 waited its full `ENGINE_IDLE_TIMEOUT_S` and gave
    up with the engine still on 7.0 of 8 cores (qd-dbp1m-perf-0924, every
    pass), and W2's Time-to-Green was measured while Qdrant was still building
    `bench1`'s index beside it. Nothing about that background work is W2's.

    So no settle follows these rows (`run_one`): `fullrun` drops the
    collection as soon as the row returns, which ends the work instead of
    waiting it out. A hand run of `workloads.py` that goes on to W2 should
    drop it first.
    """
    rows = table()
    late = collections_read_after_rows()
    out = []
    for i, w in enumerate(rows):
        c = collection_of(w)
        if not w.upload_only or c is None or c in late:
            continue
        if any(collection_of(x) == c for x in rows[i + 1:]):
            continue
        out.append(w.id)
    return out


def collections_droppable_after_sweeps() -> list[str]:
    """Swept collections nothing reads once their sweep is done.

    The mutating rows run after the sweeps and query `bench2` alone, so the
    quantized collections can go before W11 starts — which is exactly when a
    rebuild of the whole of `bench2` wants the memory.
    """
    keep = {w.query_collection for w in table() if w.background and w.query_collection}
    # Not created until their own phase, after this drop.
    keep |= isolated_collections()
    # Only what this corpus's table creates: `recall.COLLECTIONS` names every
    # collection a sweep can read, and h-and-m, which runs no W16, read back
    # and dropped a `bench16` it never had, 12 lines a night.
    made = set(upload_collections())
    return [c for c in collections_read_after_rows() if c not in keep and c in made]


def upload_collections() -> list[str]:
    """Every collection §4's table creates, in table order.

    `fullrun.py` reads back each engine's collection config after its arm, and
    the list it asked for was a literal in the conformance CLI's default. It
    named five of the seven, so `bench1` and `bench12` were missing from the
    report — the second of which is the collection W12's numbers are entirely
    about. Derived here so a row added to the table cannot be left out of the
    read-back by omission.
    """
    seen = []
    for w in table():
        a = [str(x) for x in w.args]
        if "--collection-name" not in a:
            continue
        name = a[a.index("--collection-name") + 1]
        if name not in seen:
            seen.append(name)
    return seen


C = "bench"


#: The quantizations measured one collection at a time (`isolated_groups`),
#: each an upload row and a search row searched exactly as W7 is:
#: `(row id, what, bfb's --quantization, collection)`.
#:
#: Binary's two other storage encodings beside W7's one bit, Qdrant 1.19's
#: TwoBits and OneAndHalfBits (`quant.binary.Encoding` in the engine), and
#: TurboQuant at its four widths (`quant.turbo`, W14). Rescore on, as W7:
#: Qdrant's TurboQuant defaults 4 bits to off, and a row that let each
#: engine's default decide would compare two different searches.
ISOLATED_ENCODINGS = (
    ("W7-2bit", "binary quantization, 2 bits", "binary2bit", "bench7b2"),
    ("W7-1p5bit", "binary quantization, 1.5 bits", "binary1p5bit", "bench7b15"),
    ("W14-1bit", "TurboQuant, 1 bit", "turbo1bit", "bench14t1"),
    ("W14-1p5bit", "TurboQuant, 1.5 bits", "turbo1p5bit", "bench14t15"),
    ("W14-2bit", "TurboQuant, 2 bits", "turbo2bit", "bench14t2"),
    ("W14-4bit", "TurboQuant, 4 bits", "turbo4bit", "bench14t4"),
)


def quantized_collections() -> set[str]:
    """The collections a quantized search row reads: SQ8, binary in each of
    its encodings, PQ and TurboQuant. The oversampling policies rewrite
    exactly these."""
    return {f"{C}6", f"{C}7", f"{C}8", *(coll for *_, coll in ISOLATED_ENCODINGS)}


def isolated_encoding_rows(family: str) -> list[Workload]:
    """The upload and search rows of `ISOLATED_ENCODINGS` whose id starts
    with `family` ("W7-" or "W14-").

    Run in a phase of their own (`isolated_groups`), one collection at a
    time: more quantized collections alive beside the table's would take
    Qdrant's dbpedia-openai-1m arm past this 54 GiB host from its 43.6 GiB
    peak on 0930.
    """
    out = []
    for rid, what, quant_arg, coll in ISOLATED_ENCODINGS:
        if not rid.startswith(family):
            continue
        out.append(Workload(f"{rid}-upload", f"{what}: load",
                            flags(*CTX.CREATE, "--collection-name", coll, "--fbin", corpus(), "-n",
                                  upload_n(), "-d", CTX.DIM, "--quantization", quant_arg),
                            upload_only=True))
        out.append(Workload(rid, f"quantized: {what} + oversampling",
                            flags("--collection-name", coll, "--skip-setup", "-n", CTX.QUERIES, "--search",
                                  "--search-limit", 10, "--search-hnsw-ef", 128,
                                  "--quantization-oversampling", 4,
                                  "--quantization-rescore", "true", *CTX.SATURATING_CLIENT),
                            query_collection=coll))
    return out


def isolated_groups() -> list[tuple[list[str], str]]:
    """Rows `fullrun` runs after the sweeps, one collection at a time: each
    group's rows, then that collection's own sweep, read-back and drop, so no
    two of them are ever alive together or beside the table's own quantized
    collections (dropped before this phase). `(row ids, collection)`."""
    rows = table()
    ids = {w.id for w in rows}
    groups = [([f"{rid}-upload", rid], coll) for rid, _, _, coll in ISOLATED_ENCODINGS
              if rid in ids]
    # W16 too: its collection holds the corpus a second time, with a payload,
    # beside `bench2` and the quantized ones, and nothing else reads it.
    tests = [w.id for w in rows if w.dataset_tests]
    if tests:
        groups.append((tests, W16_COLLECTION))
    return groups


def isolated_collections() -> set[str]:
    return {coll for _, coll in isolated_groups()}


#: The parity value W15-filtered's recall is measured at. bfb draws either
#: value per query; each keeps half the corpus, so one stands for both.
W15_RECALL_PARITY = "keyword_0"


#: BM25's defaults, as both engines and the oracle take them (`text::DEFAULT_K1`).
BM25_K1, BM25_B = 1.2, 0.75


class TextVariant(NamedTuple):
    """What a W15 search row asks of the index: its `k1`, `b` and filter."""

    k1: float
    b: float
    parity: str | None

    @property
    def key(self) -> str:
        """The variant's name in `text_recall.json`."""
        return f"k{self.k1:g}-b{self.b:g}" + (f"-{self.parity}" if self.parity else "")


def text_variant(w: Workload) -> TextVariant | None:
    """The variant a W15 search row runs, which its recall is measured under:
    W15 and W15-sat share one, each ladder rung and the filter have their own."""
    if w.text is None or w.text.kind != DatasetOperation.search:
        return None
    return TextVariant(BM25_K1 if w.text.k1 is None else w.text.k1,
                       BM25_B if w.text.b is None else w.text.b,
                       W15_RECALL_PARITY if w.text.parity_filter else None)


def text_variants() -> list[TextVariant]:
    """Every variant the text table searches, once each, in table order."""
    seen: dict[str, TextVariant] = {}
    for w in text_table():
        if (v := text_variant(w)) is not None:
            seen.setdefault(v.key, v)
    return list(seen.values())


def text_table() -> list[Workload]:
    """W15, the table a text corpus runs: BM25 over a text index."""
    coll = W15_COLLECTION
    rows = [
        Workload("W15-upload", "text: load the corpus and build its BM25 index",
                 flags("-n", upload_n(), "-b", 100, "-t", 8, "-p", 8), upload_only=True,
                 spec=TextSpec(DatasetOperation.upload)),
        Workload("W15", "text: BM25 query, single client",
                 flags("-n", CTX.QUERIES, "--search-limit", 10, "-p", 1),
                 query_collection=coll, spec=TextSpec(DatasetOperation.search)),
        Workload("W15-sat", "text: BM25 query, saturating (closed loop)",
                 flags("-n", CTX.QUERIES, "--search-limit", 10, *CTX.SATURATING_CLIENT),
                 query_collection=coll, spec=TextSpec(DatasetOperation.search)),
        Workload("W15-filtered", "text: BM25 query filtered to half the points",
                 flags("-n", CTX.QUERIES, "--search-limit", 10, *CTX.SATURATING_CLIENT),
                 query_collection=coll, spec=TextSpec(DatasetOperation.search, parity_filter=True),
                 needs_payload_index=True),
    ]
    for suffix, k1, b in W15_LADDER:
        rows.append(Workload(
            f"W15-{suffix}", f"text: BM25 query at k1 {k1}, b {b}, saturating",
            flags("-n", CTX.QUERIES, "--search-limit", 10, *CTX.SATURATING_CLIENT),
            query_collection=coll, spec=TextSpec(DatasetOperation.search, k1=k1, b=b)))
    return rows


def tests_table() -> list[Workload]:
    """W16 on a corpus that ships filtered tests, or [] (`paths.filtered_tests`).

    Only on those corpora, so no other corpus's table, stamp or row set moves.
    The search rows take W12's client, the filtered rows' setting; ACORN
    follows `W16_ACORN`, off since bfb refuses it on a dataset source.
    """
    if paths.filtered_tests(CTX.DATASET) is None:
        return []
    fields = ", ".join(n for n, _ in paths.filtered_tests(CTX.DATASET).fields)
    rows = [Workload("W16-upload", f"real filters: load the corpus with its whole payload, "
                                   f"indexing {fields}",
                     flags("-n", w16_n(), "-b", 100, "-t", 8, "-p", 8),
                     upload_only=True, spec=DatasetOperation.upload)]
    for ef in W16_EF:
        rows.append(Workload(
            f"W16-ef{ef}", f"filtered search under each test's own condition, ef={ef}",
            flags("-n", CTX.FILTERED_QUERIES, "--search-limit", w16_limit(),
                  "--search-hnsw-ef", ef, *CTX.SATURATING_CLIENT,
                  *(("--acorn",) if W16_ACORN else ())),
            query_collection=W16_COLLECTION, query_strategy=QueryStrategy.tests,
            needs_payload_index=True, spec=DatasetOperation.search))
    return rows


def feature_groups() -> list[tuple[list[str], str]]:
    """The feature rows as isolated groups, one per collection, in table
    order. No recall sweep follows them: their points are bfb's, not the
    corpus's, and no ground truth describes them."""
    groups: dict[str, list[str]] = {}
    for w in table():
        if w.feature is not None:
            groups.setdefault(w.feature.collection, []).append(w.id)
    return [(ids, coll) for coll, ids in groups.items()]


def by_id() -> dict[str, Workload]:
    """`table()` keyed by row id."""
    return {w.id: w for w in table()}


def bfb_common() -> list[str]:
    """bfb's flags every row passes: no retries, the row timeout, p99.9."""
    return ["--retry", "0", "--timeout", str(CTX.BFB_TIMEOUT_S), "--p9", "3"]


def table() -> list[Workload]:
    """§4's table. `docs/workloads.md` carries the per-flag reasoning."""
    if paths.is_text(CTX.DATASET):
        return text_table()
    rows = (_baseline_rows() + _quantized_rows() + _recall_rows()
            + _filter_and_scroll_rows() + _mixed_rows())
    if CTX.OVERSAMPLING_POLICY is OversamplingPolicy.matched:
        rows = [_matched_oversampling(w) for w in rows]
    elif CTX.OVERSAMPLING_POLICY is OversamplingPolicy.pool:
        rows = [_pool_oversampling(w) for w in rows]

    # The ordering is load-bearing, so assert it rather than trusting the next
    # reader to notice the comment.
    assert rows[-2].id == "W11-steady", \
        "W11-steady needs a bench2 with nothing pending, so it runs before W11"
    assert rows[-1].id == "W11", "W11 mutates bench2 hardest and runs last"
    # After W11 in the list, but `fullrun` runs them in a phase of their own
    # (`feature_groups`), so the ordering above still holds for the rows
    # that mutate bench2.
    return rows + feature_table()


def _baseline_rows() -> list[Workload]:
    rows: list[Workload] = [
        # W0, transport floor. d=4 makes the vector irrelevant; -p 1 makes the
        # number a per-request latency. The index must exist, or this measures
        # a brute-force scan of a million vectors instead: it read 34.9 qps that
        # way, against 8,230 with an index.
        Workload("W0-upload", "transport floor: load",
                 flags(*CTX.CREATE, "--collection-name", f"{C}0", "-n", upload_n(), "-d", 4),
                 upload_only=True),
        # `upload_n()` even though these points are synthetic: W0 is the floor
        # for the rows below it and traversal cost scales with graph size, so a
        # 1M-point W0 is not the floor of a 100k-point W3. It must also fit
        # `required_capacity()`, which budgets the capped rows.
        Workload("W0", "d=4 floor: graph traversal with the distance taken out",
                 flags("--collection-name", f"{C}0", "--skip-setup", "-n", CTX.QUERIES, "-d", 4,
                       "--search", "-p", 1)),

        # W1, ingest. fbin so the corpus is the one the fp64 oracle read
        # (§4.1); its checksum matches the ground truth's base checksum.
        Workload("W1", "ingest throughput",
                 flags(*CTX.CREATE, "--collection-name", f"{C}1", "--fbin", corpus(), "-n", upload_n(),
                       "-d", CTX.DIM,
                       "-b", 100, "-t", 8, "-p", 8, "--skip-wait-index"), upload_only=True),

        # W2, index build. Time-to-Green is the measurement, and the two
        # engines do not mean the same thing by it: Qdrant indexes during
        # ingest, strawmANN bulk-builds after.
        Workload("W2", "index build time",
                 flags(*CTX.CREATE, "--collection-name", f"{C}2", "--fbin", corpus(), "-n", upload_n(),
                       "-d", CTX.DIM,
                       "-b", 100, "-t", 8, "-p", 8), upload_only=True),

        Workload("W3", "search, fp32, single query",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128, "-p", 1), query_collection="bench2"),

        # W4, saturating, plus the open-loop arms. `--parallel` is a closed
        # loop: a stalled server stops receiving requests, so latencies it did
        # not serve never appear and the tail is understated, more so for the
        # slower engine.
        Workload("W4", "search, saturating (closed loop)",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       *CTX.SATURATING_CLIENT), query_collection="bench2"),
    ]

    # §4 asks for "R x measured saturation", R in {0.5, 0.7, 0.9}. These were
    # the constants 500/1000/2000, which at strawmANN's 22,000 qps offered 2% of
    # capacity — no queue forms there, so the rows measured the generator's own
    # scheduling and the report had to disown both loops as latency results.
    # Named for the fraction, not the rate: a row called `W4-rps500` that offers
    # 11,420/s describes itself as the opposite of what it measures.
    for pct in (50, 70, 90):
        rows.append(Workload(
            f"W4-sat{pct}", f"search, fixed rate at {pct}% of saturation (open loop)",
            flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.OPEN_LOOP_QUERIES,
                  "--search",
                  "--search-limit", 10, "--search-hnsw-ef", 128,
                  "-t", 16, "-c", CTX.W4_CONNS),
            query_collection=f"{C}2", rps_fraction=pct / 100))

    rows += [
        # W5's batches must hold sixteen *different* queries. bfb's config path
        # builds every element of a batch from one `req_id`, and `from-start`
        # maps that to one file row, so the row used to send one query sixteen
        # times per request. `random-sample` is the config path's only
        # per-element draw (see `search_config`); the flag path would give
        # distinct queries too, but uniform-random ones far from the data.
        # W4's client, so W5 against W4 is batching and nothing else. It ran on
        # bfb's default of 2 requests in flight, and Qdrant serves a batch on
        # one thread per segment, one segment under `equal-work`: 1.96 busy
        # cores against strawmANN's 7.06, which fans a batch out over its
        # workers. That was 3.6x of every published W5 ratio (sift1m 5.68x).
        Workload("W5", "search batched (16 distinct dataset queries per request)",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128, "--search-batch-size", 16,
                       *CTX.SATURATING_CLIENT),
                 query_collection="bench2", query_strategy=QueryStrategy.random_sample),
    ]
    return rows


def _quantized_rows() -> list[Workload]:
    rows = [
        # W7 carries --quantization-rescore because oversampling without it is
        # inert: recall@10 is flat from 1x to 16x (README finding 6).
        Workload("W6-upload", "scalar quantization: load",
                 flags(*CTX.CREATE, "--collection-name", f"{C}6", "--fbin", corpus(), "-n", upload_n(),
                       "-d", CTX.DIM,
                       "--quantization", "scalar"), upload_only=True),
        # §6.7's three encodings, all at the same `ef` so the encoding is the
        # only variable between them, and so a recall sweep has a stated key to
        # join on. They previously searched at whatever each engine defaults
        # to, which is not the same number on both sides.
        Workload("W6", "quantized: scalar",
                 flags("--collection-name", f"{C}6", "--skip-setup", "-n", CTX.QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       "--quantization-rescore", "true", *CTX.SATURATING_CLIENT), query_collection="bench6"),
    ]

    # W6's frontier, for the same reason W10 is bench2's. W6/W7/W8 are refused a
    # ratio because the engines size their rescore pools differently
    # (decisions.md §5), which left SQ8 — the one encoding usable on both
    # corpora — with no comparison at all. Sweeping `ef` and reading the frontier
    # vertically at a recall both engines reach is the same answer W10 gives
    # fp32; only the throughput half was missing.
    #
    # On sift1m Qdrant's SQ8 recall saturates near 0.974 against strawmANN's
    # 0.997, so the top of this frontier is a recall only one engine serves.
    #
    # Straight after W6, while `bench6` is still resident. It ran after W9, and
    # by then W7-upload, W8-upload and W9's 6 GB scan had pushed Qdrant's
    # file-backed `bench6` out of the page cache: on qd-dbp1m-perf-0924 passes
    # 1 and 2 took 152,697 and 254,138 major faults on W6-ef32 and pass 3 took
    # one, so the first rows of the sweep measured a page-in and two ratios
    # were refused as drift. strawmANN pins its arena and took nine. On
    # qd-dbp1m-perf-0925, the first pair with this order, both rows took zero
    # major faults and folded at 0.3% and 0.2% (findings 2, closed).
    for ef in EF_LADDER:
        rows.append(Workload(
            f"W6-ef{ef}", f"SQ8 recall control, ef={ef} (latency only)",
            flags("--collection-name", f"{C}6", "--skip-setup", "-n", CTX.QUERIES, "--search",
                  "--search-limit", 10, "--search-hnsw-ef", ef,
                  "--quantization-rescore", "true", *CTX.SATURATING_CLIENT), query_collection=f"{C}6"))

    rows += [
        Workload("W7-upload", "binary quantization: load",
                 flags(*CTX.CREATE, "--collection-name", f"{C}7", "--fbin", corpus(), "-n", upload_n(),
                       "-d", CTX.DIM,
                       "--quantization", "binary"), upload_only=True),
        # Findings 24: binary quantization returns recall@10 ~0.026 on sift1m
        # for *both* engines, and 0.10 at 64x oversampling — one bit per
        # dimension carries almost no signal at d=128. The recall-equality rule
        # cannot catch it (0.0260 vs 0.0270 is inside the 0.01 tolerance), so a
        # ratio would compare how fast two engines return the wrong answer.
        # `compare.RECALL_FLOOR` refuses it at join time, where the recall is
        # known: as a `ratio_policy` sentence naming d=128 it was stamped onto
        # every dataset and refused a legal d=1536 ratio measuring 0.9076.

        Workload("W7", "quantized: binary + oversampling",
                 flags("--collection-name", f"{C}7", "--skip-setup", "-n", CTX.QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       "--quantization-oversampling", 4,
                       "--quantization-rescore", "true", *CTX.SATURATING_CLIENT), query_collection="bench7"),
        *isolated_encoding_rows("W7-"),
        Workload("W8-upload", "PQ: load",
                 flags(*CTX.CREATE, "--collection-name", f"{C}8", "--fbin", corpus(), "-n", upload_n(),
                       "-d", CTX.DIM,
                       "--quantization", "product-x16"), upload_only=True),
        Workload("W8", "quantized: PQ",
                 flags("--collection-name", f"{C}8", "--skip-setup", "-n", CTX.QUERIES, "--search",
                       "--search-limit", 10, "--search-hnsw-ef", 128,
                       "--quantization-rescore", "true", *CTX.SATURATING_CLIENT), query_collection="bench8"),
        # W14: TurboQuant at 1, 1.5, 2 and 4 bits, each in its own phase.
        *isolated_encoding_rows("W14-"),

        Workload("W9", "exact / brute force",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.EXACT_QUERIES,
                       "--search", "--search-exact", "--search-limit", 10, "-p", CTX.W9_PARALLEL),
                 query_collection="bench2"),
    ]
    return rows


def _recall_rows() -> list[Workload]:
    rows = []
    # W10, recall control: latency only. Recall at matched ef comes from
    # `conformance relevance`, never from bfb (§4.1); the two join on ef.
    for ef in EF_LADDER:
        rows.append(Workload(
            f"W10-ef{ef}", f"recall control, ef={ef} (latency only)",
            flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.QUERIES, "--search",
                  "--search-limit", 10, "--search-hnsw-ef", ef, "-p", 8), query_collection=f"{C}2"))
    return rows


def _filter_and_scroll_rows() -> list[Workload]:
    return [
        # W12, filtered. bfb builds the keyword index before the upload on both
        # engines — strawmANN answers `CreateFieldIndex` since 2026-09-03
        # (`core/payload.zig`, M7), so the `--skip-field-indices` this row
        # carried, and the full scan it forced on Qdrant, are gone.
        #
        # Both sides now make the same decision on the same threshold: search
        # path by estimated filter cardinality against `full_scan_threshold`
        # (Qdrant's `read_view/dispatch.rs`, our `search.searchOne`). `-k 1000`
        # over 200k points is ~200 matches per keyword, so both score the
        # matching set from the index. `compare.py` still reads the index back
        # from `collections.json` before licensing the row: flags say what was
        # asked, not what was built.
        #
        # Split into upload and search because bfb's `-n` sizes both phases, so
        # one row cannot hold the collection at 200k while cutting the query
        # count. `FILTERED_QUERIES` stays cut from the days Qdrant scanned;
        # raising it is a measurement decision.
        Workload("W12-upload", f"filtered search: load {w12_n():,} with payloads",
                 flags("--distance", CTX.METRIC,
                       *collection_flags(full_scan_threshold_kb=CTX.W12_FULL_SCAN_THRESHOLD_KB),
                       "--collection-name", f"{C}12", "--fbin", corpus(), "-n", w12_n(),
                       "-d", CTX.DIM, "-k", CTX.W12_KEYWORDS), upload_only=True),
        # `-d` because this row has no query file: it is the only searching row
        # whose queries bfb *generates*, and generation is sized by `-d`, which
        # bfb defaults to 128. That default matched SIFT1M exactly, so the flag
        # was never missed until a corpus at another width created `bench12` at
        # `DIM` and this row asked it for 128-dimensional neighbours —
        # "expected dim: 1536, got 128", from the engine rather than from here.
        # Two grades, and on the *config* path rather than the flag path. The
        # flag path's queries are `random_dense_vector`, which sit where no
        # SIFT data lives, so no recall measured on the real query set
        # describes them -- and a filtered row whose recall cannot be joined is
        # the row §8 has been refusing all along. Only the config path sends a
        # dataset query and a filter in the same request.
        #
        # `-k` is gone from the search side: the cardinality lives in the
        # generated YAML, and the flag path's keyword count has no meaning on
        # the subcommand. It stays on `W12-upload`, which is what generates the
        # payloads the conditions select from.
        #
        # A caveat the join has to state rather than hide: bfb draws the
        # keyword value *per query*, so the row filters on a different value
        # each request while the sweep fixes one. The two therefore agree on
        # the selectivity grade and not on the condition, which is the same
        # distribution-level comparability W5 takes with `random-sample`. At
        # these grades the recall denominator is unaffected -- `min(k, |M|)` is
        # `k` for both, since 1% of 200,000 is 2,000 and k is 10 -- so what the
        # caveat costs is point-for-point identity, not the number.
        Workload("W12-sel1", f"filtered search, one keyword "
                              f"(~{100 / CTX.W12_KEYWORDS:.0f}% of bench12)",
                 flags("--collection-name", f"{C}12", "--skip-setup", "-n", CTX.FILTERED_QUERIES,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128,
                       *CTX.SATURATING_CLIENT, *CTX.W12_SEARCH_FLAGS),
                 query_collection=f"{C}12", needs_payload_index=True,
                 keyword_filter=("a", CTX.W12_KEYWORDS, None)),
        Workload("W12-sel10", f"filtered search, any of {CTX.W12_MATCH_ANY} keywords "
                               f"(~{100 * (1 - (1 - 1 / CTX.W12_KEYWORDS) ** CTX.W12_MATCH_ANY):.0f}% "
                               f"of bench12)",
                 flags("--collection-name", f"{C}12", "--skip-setup", "-n", CTX.FILTERED_QUERIES,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128,
                       *CTX.SATURATING_CLIENT, *CTX.W12_SEARCH_FLAGS),
                 query_collection=f"{C}12", needs_payload_index=True,
                 keyword_filter=("a", CTX.W12_KEYWORDS, CTX.W12_MATCH_ANY)),

        # A ladder per grade, narrow first, matching the order the grades are
        # in everywhere else (`FILTER_GRADES`, the row pair, the report's
        # labels). Rows run in *table* order, so this order is part of what a
        # run measures -- `W11-steady` before `W11` is load-bearing for exactly
        # that reason and is asserted below. This one is not load-bearing, and
        # saying so beside one that is costs nothing.
        #
        # The narrow grade's ratio is licensed at `ef=128` — both
        # engines sit at ~1.0 recall there — so this is not fixing a refusal.
        # It is the same question W12-sel10 answered badly with one point: a
        # single-point ratio says nothing about the shape of either curve, and
        # on the wide grade the shapes turned out to be opposite and the
        # published point near strawmANN's worst (findings 48). 1% selectivity
        # is the cheap grade, so knowing rather than assuming costs little.
        *[Workload(
            f"W12-sel1-ef{ef}",
            f"filtered recall control, one keyword, ef={ef} (latency only)",
            flags("--collection-name", f"{C}12", "--skip-setup", "-n", CTX.FILTERED_QUERIES,
                  "--search", "--search-limit", 10, "--search-hnsw-ef", ef,
                  *CTX.SATURATING_CLIENT, *CTX.W12_SEARCH_FLAGS),
            query_collection=f"{C}12", needs_payload_index=True,
            keyword_filter=("a", CTX.W12_KEYWORDS, None))
          for ef in EF_LADDER],

        *[Workload(
            f"W12-sel10-ef{ef}",
            f"filtered recall control, any of {CTX.W12_MATCH_ANY} keywords, "
            f"ef={ef} (latency only)",
            # Every flag `W12-sel10` sends, with only the width changed. It
            # carried `-p 8` for one measurement, copied from W10's ladder,
            # and the ef=128 rung then came in 3.49x (strawmANN) and 2.31x
            # (Qdrant) above the row it is supposed to reproduce -- a ladder
            # measuring a concurrency its own row does not. The rung *is* the
            # reproduction check, so it has to be the same search.
            flags("--collection-name", f"{C}12", "--skip-setup", "-n", CTX.FILTERED_QUERIES,
                  "--search", "--search-limit", 10, "--search-hnsw-ef", ef,
                  *CTX.SATURATING_CLIENT, *CTX.W12_SEARCH_FLAGS),
            query_collection=f"{C}12", needs_payload_index=True,
            keyword_filter=("a", CTX.W12_KEYWORDS, CTX.W12_MATCH_ANY))
          for ef in EF_LADDER],

        # W16, the dataset's own filters, on the corpora that ship them; run
        # in a phase of their own (`isolated_groups`).
        *tests_table(),

        Workload("W13", "scroll / pagination",
                 flags("--collection-name", f"{C}2", "--skip-setup", "--scroll",
                       "-n", CTX.QUERIES, "-p", 8, "--search-limit", 10)),
    ]


def _mixed_rows() -> list[Workload]:
    return [
        # Both mixed rows: two concurrent bfb processes, `background` appending
        # with `--skip-wait-index` while `args` searches `bench2` at ef=128. The
        # row's qps is the search's; the append rate and overlap are recorded
        # beside it (`background_*`, `overlap_s`). No recall — the collection is
        # mutated while searched, so no sweep describes it.
        #
        # Appends are synthetic and must be: the corpus holds exactly
        # `upload_n()` rows and bfb reads row `offset + i` from the mmap
        # unchecked, so `--fbin` past the corpus panics. `--offset` is also what
        # makes it an append rather than an overwrite of ids W2 filled, and the
        # collection ends at `upload_n() + w11_n()`, which `required_capacity`
        # sizes for.
        #
        # W11-steady runs FIRST and the order is the measurement: run after W11
        # it inherited ~9% pending, its own 5% crossed `rebuild_ratio`, and the
        # row named "below the rebuild threshold" provoked a rebuild and read
        # 0.39x against W11's 0.47x.
        Workload("W11-steady", f"mixed read/write below the rebuild threshold: search "
                               f"bench2 while {w11_steady_n():,} synthetic points append",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.W11_SEARCH_N,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128, "-p", 8),
                 query_collection=f"{C}2", recall_joinable=False,
                 ratio_policy="search-during-write; no recall join",
                 background=flags("--collection-name", f"{C}2", "-n", w11_steady_n(),
                                  "-d", CTX.DIM,
                                  "--offset", upload_n(), "-b", W11_BATCH, "-t", 8,
                                  "-T", w11_throttle(w11_steady_n(), CTX.W11_STEADY_SPAN_S),
                                  "-p", 8, "--skip-create", "--skip-wait-index")),

        # W11 runs LAST: it is the only row that mutates a collection others
        # read, appending to the `bench2` that W3, W4, W5, W9, W10 and W13
        # search. Ordered earlier it made W13 scroll 1.2M points instead of 1M,
        # so measuring W13 alone differed from measuring the table. Appending to
        # an already-indexed collection is the point, so the fix is ordering
        # rather than a private collection.
        Workload("W11", f"mixed read/write: search bench2 while {w11_n():,} synthetic "
                        f"points append (runs last)",
                 flags("--collection-name", f"{C}2", "--skip-setup", "-n", CTX.W11_SEARCH_N,
                       "--search", "--search-limit", 10, "--search-hnsw-ef", 128, "-p", 8),
                 query_collection=f"{C}2", recall_joinable=False,
                 ratio_policy="search-during-write; no recall join",
                 background=flags("--collection-name", f"{C}2", "-n", w11_n(), "-d", CTX.DIM,
                                  "--offset", upload_n() + w11_steady_n(),
                                  "-b", W11_BATCH, "-t", 8, "-p", 8,
                                  "-T", w11_throttle(w11_n(), CTX.W11_SPAN_S),
                                  "--skip-create", "--skip-wait-index")),
    ]


#: What `OversamplingPolicy.matched` asks for. Two, because findings 42 swept
#: none/2/4/8 and measured `oversampling 2` taking ~90% of the total gain with 4
#: and 8 adding almost nothing above `ef` 64: the pool stops binding at roughly
#: twice `limit`. A larger number would buy nothing and cost rescore.
MATCHED_OVERSAMPLING = 2


def _searches_quantized(w: Workload) -> bool:
    """Whether an oversampling policy applies to `w`: a flag-path search of a
    quantized collection."""
    return (not w.upload_only and "--search" in [str(a) for a in w.args]
            and collection_of(w) in quantized_collections())


def _matched_oversampling(w: Workload) -> Workload:
    """`--quantization-oversampling 2` on a quantized search row that names none.

    Upload rows are left alone (the flag is a search parameter), as are rows on
    the fp32 collections, and as is any row that already names an oversampling:
    W7 sends 4 because binary quantization is inert without it, and a policy
    that overwrote a row's own choice would be changing two things at once.
    """
    if not _searches_quantized(w) or "--quantization-oversampling" in [str(a) for a in w.args]:
        return w
    return dataclasses.replace(
        w, args=[*w.args, "--quantization-oversampling", str(MATCHED_OVERSAMPLING)])


def identical_invocations() -> list[list[str]]:
    """Search rows that run the same bfb invocation under different ids.

    `W12-sel1` and `W12-sel1-ef128` send identical arguments to one
    collection; the second is the ladder's point at the base row's `ef`. Two
    measurements of one configuration, and on 0925 the verdicts disagreed
    (1.12x against parity), because each row's band came from its own
    spread and one Qdrant pass dipped on only one of them. The open-loop arms
    share their arguments too and are not one configuration: `rps_fraction`
    is in the key. So is `spec`, which is where a config-path row (W15, W16,
    the feature rows) keeps its request: without it every saturating W15 row
    was one configuration, and scifact 1130's W15-b0 gave W15-sat its band.
    """
    groups: dict[tuple, list[str]] = {}
    for w in table():
        if w.upload_only:
            continue
        key = (tuple(str(a) for a in w.args), w.query_collection, w.query_strategy,
               tuple(str(a) for a in (w.background or ())), w.keyword_filter,
               w.rps_fraction, w.spec)
        groups.setdefault(key, []).append(w.id)
    return [ids for ids in groups.values() if len(ids) > 1]


def widest_per_configuration(rsd: dict[str, float]) -> dict[str, float]:
    """`rsd` with every row of an identical invocation given the group's
    widest spread, so one configuration gets one band and one verdict."""
    out = dict(rsd)
    for ids in identical_invocations():
        got = [rsd[i] for i in ids if i in rsd]
        if got:
            for i in ids:
                if i in rsd:
                    out[i] = max(got)
    return out


def pool_oversampling(ef: int, limit: int) -> float:
    """The oversampling that makes Qdrant's rescore pool `ef` candidates:
    it takes `limit x oversampling` from the quantized walk."""
    return max(1.0, ef / limit)


def _pool_oversampling(w: Workload) -> Workload:
    """`--quantization-oversampling ef / limit` on a quantized search row.

    Replaces a row's own value, unlike `matched`: W7's 4 is binary's default
    remedy for a `limit`-sized pool, and a pool matched to `ef` is the thing it
    approximated. Upload rows and the fp32 collections are left alone.
    """
    if not _searches_quantized(w):
        return w
    args = [str(a) for a in w.args]
    ef, limit = ef_of(w), int(args[args.index("--search-limit") + 1])
    ov = f"{pool_oversampling(ef, limit):g}"
    if "--quantization-oversampling" in args:
        i = args.index("--quantization-oversampling")
        new = [*w.args[:i + 1], ov, *w.args[i + 2:]]
    else:
        new = [*w.args, "--quantization-oversampling", ov]
    return dataclasses.replace(w, args=new)
