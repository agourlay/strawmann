"""What both engines are asked for: the collection settings and flags, the
config-path uploads and searches (W15's text corpus, W16's bundle), Qdrant's
index finish, the capacity strawmANN must start with, and the `use_*` calls
that bind the dataset and the two policies for this process and its children.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

import json
import os
import time

from context import CTX, corpus_queries, upload_n, w12_n
from w11 import w11_n, w11_steady_n

import paths
import provenance
from bfb_output import time_to_green_floored
from workload_types import OversamplingPolicy, QueryStrategy, SegmentPolicy, TextSpec, Workload, flags


def use_dataset(name: str) -> str:
    """Choose the corpus for this process *and* every process it spawns.

    The mirror of `paths.use_data_dir`. `DATASET` is bound at import, before
    `fullrun.py` has parsed `--dataset`, so a process that imports and only then
    chooses holds the default — which `fullrun.py` did: every arm it spawned
    measured the right corpus while its own `required_capacity()` still answered
    for SIFT1M. Survivable only because SIFT1M needs the most of the three.

    Rebinding the globals covers this process and exporting `$STRAWMANN_DATASET`
    covers its children; doing both in one call is what stops them disagreeing.
    `METRIC` and `CREATE` too, or the new corpus's collections are created under
    the old corpus's distance.
    """
    CTX.DATASET = name
    CTX.METRIC = os.environ.get("METRIC", paths.metric(name).capitalize())
    CTX.DIM = paths.dim(name)
    CTX.CREATE = create_flags()
    os.environ["STRAWMANN_DATASET"] = name
    return name


def use_oversampling_policy(name: str) -> str:
    """Bind the oversampling policy for this process and everything it spawns.

    The same two-part move as `use_segment_policy`, and for the same reason:
    the global covers this process and `$OVERSAMPLING_POLICY` covers the
    `workloads.py` subprocesses `fullrun.py` starts per arm. Two arms that
    disagreed here would be caught as STALE rather than as a wrong answer,
    which is a correct refusal of a run that should never have happened.
    """
    CTX.OVERSAMPLING_POLICY = OversamplingPolicy(name)
    os.environ["OVERSAMPLING_POLICY"] = str(CTX.OVERSAMPLING_POLICY)
    return str(CTX.OVERSAMPLING_POLICY)


def use_run_context(harness: dict | None) -> None:
    """Bind the dataset and both policies a run was measured under, from its
    `run.json` harness stamp, so a render describes the run and not the shell.

    Every reader of `table()` sees these globals, and a render took them from
    the rendering process's environment: re-rendering the 0925 dbpedia page
    without `OVERSAMPLING_POLICY=matched` looked `bench6` up as the defaults'
    sweep, found none, and printed bench2's fp32 recalls in the SQ8
    matched-recall table; `compare.py` without the dataset described W11 with
    sift1m's volumes. A run from before the oversampling key measured the
    defaults.
    """
    h = harness or {}
    if h.get("dataset"):
        use_dataset(h["dataset"])
    use_oversampling_policy(h.get("oversampling_policy") or str(OversamplingPolicy.defaults))
    seg = (h.get("collection") or {}).get("segment_policy")
    if seg:
        use_segment_policy(seg)


def use_segment_policy(name: str) -> str:
    """Bind the segment policy for this process and everything it spawns.

    The same two-part move `use_dataset` makes and for the same reason: the
    globals cover this process, `$SEGMENT_POLICY` covers the `workloads.py`
    subprocesses `fullrun.py` starts per arm, and doing both in one call is
    what stops them from disagreeing. A run whose two arms disagreed here
    would not be caught by `compare.py` as a wrong answer — it would be caught
    as STALE, since the policy is hashed into every row, which is a correct
    refusal of a run that should never have happened.

    `CREATE` is rebuilt because it is `collection_flags()` frozen at import,
    and the policy is exactly which flags those are.
    """
    CTX.SEGMENT_POLICY = SegmentPolicy(name)
    os.environ["SEGMENT_POLICY"] = str(CTX.SEGMENT_POLICY)
    CTX.CREATE = create_flags()
    return str(CTX.SEGMENT_POLICY)


def required_capacity() -> int:
    """Points the largest single collection will hold.

    The server preallocates one capacity for every collection (§3), so this is
    a max over collections, not a sum over rows. Two of them compete for it:
    `bench2`, which W2 fills and which W11 *and then* W11-steady append to, and
    `bench12`, which W12 fills on its own.

    Both W11 rows count. They append to the same collection in sequence, so
    leaving W11-steady out here left `bench2` 50,000 points short of what the
    last row needs, and the server refuses the row rather than growing.

    W16's `bench16` holds the whole bundle (`w16_n`). At full scale that is
    `upload_n()`, which `bench2` exceeds by its appends, so this figure, and
    the `max_segment_size` stamped from it, is the same with W16 as without;
    at a reduced `UPLOAD_N` it is the term that binds.
    """
    if paths.is_text(CTX.DATASET):
        return paths.text_n(CTX.DATASET)
    return max(upload_n() + w11_n() + w11_steady_n(), w12_n(), w16_n())


def w16_n() -> int:
    """Points W16 loads: every row of the bundle where the corpus ships
    filtered tests (`paths.tests_n`), else 0. Not capped by `UPLOAD_N`: a
    test's neighbours may be any row, so a prefix would score real hits as
    misses."""
    return paths.tests_n(CTX.DATASET) if paths.filtered_tests(CTX.DATASET) is not None else 0


def _cmdline_int(cmdline: str | None, flag: str) -> int | None:
    """The integer after `flag` in an engine's command line, or None."""
    words = (cmdline or "").split()
    for i, w in enumerate(words[:-1]):
        if w == flag and words[i + 1].isdigit():
            return int(words[i + 1])
    return None


def strawmann_start_requirements(comm: str, wanted: set[str],
                                 cmdline: str | None = None) -> list[str]:
    """What strawmANN must have been started with for the rows about to run.

    Printed on every invocation until 0925, including Qdrant's nine and the
    ones that ran neither W4 nor W11, and with a sum that left W11-steady out
    of a total that included it. Given the engine's command line it checks
    rather than advises: laion 0928 printed "must be started with --capacity
    125000" six times beside an engine started with exactly that.
    """
    if not comm.startswith("strawmann"):
        return []
    conns = _cmdline_int(cmdline, "--connections")
    io_threads = _cmdline_int(cmdline, "--io-threads") or 1
    capacity = _cmdline_int(cmdline, "--capacity")
    runs = lambda pred: not wanted or any(pred(r) for r in wanted)
    out = []
    # The socket demand, stated before the run rather than discovered as a
    # bare "transport error" on W4. bfb opens roughly `threads x
    # connections`; a server with fewer closes the excess before the HTTP/2
    # preface, and the client cannot tell that from an engine fault.
    text = paths.is_text(CTX.DATASET)
    # W15-sat drives the same saturating client as W4, so it is named for the
    # client rather than for W4: a BEIR run's preamble read "covers W4's".
    if runs(lambda r: r == "W4" or r.startswith("W4-") or r == "W15-sat"):
        want_sockets = 16 * CTX.W4_CONNS
        client = "the saturating client" if text else "W4"
        if conns is not None:
            have = io_threads * conns
            out.append(f"  ok  io_threads x connections = {have} covers {client}'s "
                       f"~{want_sockets} sockets"
                       if have >= want_sockets else
                       f"  !! io_threads x connections = {have}, under {client}'s ~{want_sockets} "
                       f"sockets: restart strawmann with --connections {want_sockets}")
        else:
            out.append(f"  -> {client} will open ~{want_sockets} sockets (-t 16 -c {CTX.W4_CONNS}). "
                       f"strawmann must be started with io_threads x connections >= "
                       f"{want_sockets}, e.g. --connections {want_sockets}")
    # Name the collection that actually binds, not one of the two. The
    # message used to explain the requirement with W11's arithmetic
    # regardless, so at a smoke scale it printed a correct number beside a
    # reason that did not produce it.
    if runs(lambda r: r in ("W2", "W11", "W11-steady", "W12-upload", "W15-upload",
                            "W16-upload")):
        need = required_capacity()
        # A text run loads its corpus and appends nothing: 1014's BEIR runs
        # explained 5,183 with W11's append arithmetic.
        # W16's whole bundle binds at a reduced `UPLOAD_N`, and the reason
        # named W11's arithmetic beside a figure that was W16's.
        bench2 = upload_n() + w11_n() + w11_steady_n()
        why = (f"W15 loads {upload_n():,} into {W15_COLLECTION}" if text
               else f"W16 loads {w16_n():,} into {W16_COLLECTION}"
               if w16_n() > max(bench2, w12_n())
               else f"W11-steady and W11 append {w11_steady_n():,} + {w11_n():,} on top of "
               f"W2's {upload_n():,} in bench2"
               if bench2 >= w12_n()
               else f"W12 loads {w12_n():,} into bench12")
        if capacity is not None:
            out.append(f"  ok  --capacity {capacity} covers {need:,} ({why})"
                       if capacity >= need else
                       f"  !! --capacity {capacity}, under the {need:,} needed ({why}): "
                       f"that row fails with RESOURCE_EXHAUSTED")
        else:
            out.append(f"  -> {why}, so the largest single collection reaches {need:,}. "
                       f"strawmann must be started with --capacity {need} or that row "
                       f"fails with RESOURCE_EXHAUSTED")
    return out


def payload_index_suppressed(w: Workload) -> bool:
    """The row told bfb not to create field indices, so the engine has none.

    The one direction in which the harness's *intent* is evidence: asking for
    no index guarantees there is none, while asking for one guarantees nothing,
    which is why `Workload.needs_payload_index` reads the engine back instead
    of trusting the flags. No row in the table passes `--skip-field-indices`
    since 2026-09-03, when strawmANN began answering `CreateFieldIndex` and W12
    dropped the flag, so this is False on every current row. It stays because
    rows measured before then were suppressed, and a hand-built row could be.
    """
    return "--skip-field-indices" in w.args


#: The segment target asked of Qdrant, or None to ask for nothing and take its
#: own default. `SEGMENTS` remains an escape hatch for a one-off, and setting
#: it does not rename the experiment -- a run that overrides the number is
#: still whichever policy it declared, and the number is stamped beside the
#: name so the two cannot silently disagree.
def segments() -> int | None:
    env = os.environ.get("SEGMENTS")
    if env:
        return int(env)
    return 1 if CTX.SEGMENT_POLICY is SegmentPolicy.equal_work else None


def payload_m_config() -> str:
    """The `hnsw:` line a config-path upload sends for `PAYLOAD_M`, or ''."""
    return f"    payload_m: {CTX.PAYLOAD_M}\n" if CTX.PAYLOAD_M is not None else ""


#: The ceiling above which Qdrant's optimizer splits a segment, in kilobytes.
#:
#: `--segments 1` alone does not produce one segment. Measured on v1.19.0,
#: 990,000 x 1536 cosine: the collection settles at five, four populated
#: (188,200/208,600/251,100/342,100 vectors) plus an empty appendable. Qdrant
#: searches each at the full `ef` and merges, so a nominal `ef` of 128 explores
#: four graphs against strawmANN's one — which T3 reports as unequal recall, and
#: which voided the dbpedia-openai-1m comparative claim (findings 39).
#:
#: `default_segment_number` is a target the optimizer cannot reach while a merged
#: segment would exceed this. Above the whole corpus it can: the same collection
#: merged to one 990,000-vector graph in about three minutes.
#:
#: Sized from the corpus, not a constant, for the reason
#: `FULL_SCAN_THRESHOLD_KB` above learned the hard way. Four bytes per
#: component, times the largest collection any row builds, times four for
#: overhead and headroom.
def max_segment_size_kb() -> int | None:
    env = os.environ.get("MAX_SEGMENT_SIZE_KB")
    if env:
        return int(env)
    if CTX.SEGMENT_POLICY is not SegmentPolicy.equal_work:
        # `as-deployed` is Qdrant's own configuration, and a ceiling is not
        # part of it. Raising one is the mechanism that *defeats* the default
        # segment count, so passing it here would make the two policies differ
        # by less than their names claim.
        return None
    corpus_kb = required_capacity() * CTX.DIM * 4 // 1024
    return max(1, corpus_kb * 4)


#: Qdrant's default REST port, beside the gRPC one every row addresses. A
#: driver running Qdrant elsewhere exports `$QDRANT_REST_PORT`, which
#: `_qdrant_rest` reads through `provenance.qdrant_rest_port`.
QDRANT_REST_PORT = provenance.QDRANT_REST_DEFAULT


INDEX_FINISH_POLL_S = 0.5


def upload_indexing_threshold_kb(final_kb: int | None = None) -> int:
    """The `indexing_threshold` a creating row uploads under.

    Under `equal-work` it is above the whole corpus, and `finish_qdrant_index`
    lowers it to `final_kb` once bfb returns. Since qdrant#11587 (dev
    dee95af44) a merge is refused when one input is more than 70% of the
    batch, so a collection indexed while it loads settles at two indexed
    segments about one build in three (1209: 12 of 36 on sift1m, 18,200 +
    81,800 on laion), and `--segments 1` with a ceiling above the corpus no
    longer reaches one graph. Below the threshold nothing is indexed and every
    point stays in the one appendable segment, so lowering it builds one graph
    over all of them (1,000,000 x 128: one `plain` segment, then one `indexed`).

    Twice `max_segment_size_kb`, eight times the raw vectors. `as-deployed`
    uploads under the final value, as Qdrant's own configuration would.
    """
    final = CTX.INDEXING_THRESHOLD_KB if final_kb is None else final_kb
    ceiling = max_segment_size_kb()
    if CTX.SEGMENT_POLICY is not SegmentPolicy.equal_work or ceiling is None:
        return final
    return max(final, 2 * ceiling)


def two_phase_upload() -> bool:
    """Whether creating rows upload above their final `indexing_threshold`."""
    return upload_indexing_threshold_kb() != CTX.INDEXING_THRESHOLD_KB


def _qdrant_rest(uri: str, path: str, body: dict | None = None) -> dict:
    """One REST call to the Qdrant behind `uri` (its gRPC address), on the
    REST port its driver exported (`provenance.qdrant_rest_port`)."""
    import urllib.parse
    import urllib.request
    host = urllib.parse.urlparse(uri).hostname
    req = urllib.request.Request(
        f"http://{host}:{provenance.qdrant_rest_port()}{path}", method="PATCH" if body is not None else "GET",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def finish_qdrant_index(uri: str, collection: str, final_kb: int, rest=_qdrant_rest,
                        timeout_s: float | None = None, sleep=time.sleep,
                        clock=time.monotonic) -> float:
    """The second half of a two-phase upload: lower `indexing_threshold` to
    `final_kb` and wait for the build. Returns the seconds it took.

    Done when the collection is green with every point indexed. Green alone
    would do for bfb, but a collection whose optimizer has not yet picked the
    new threshold up is green with nothing indexed. Raises on a timeout: a
    search row over an unindexed collection would measure a full scan under
    the name of a graph.
    """
    limit = CTX.INDEX_FINISH_TIMEOUT_S if timeout_s is None else timeout_s
    t0 = clock()
    rest(uri, f"/collections/{collection}",
         {"optimizers_config": {"indexing_threshold": final_kb}})
    while True:
        info = rest(uri, f"/collections/{collection}").get("result") or {}
        points, indexed = info.get("points_count") or 0, info.get("indexed_vectors_count") or 0
        if info.get("status") == "green" and indexed >= points:
            return clock() - t0
        if clock() - t0 > limit:
            raise TimeoutError(
                f"{collection}: not indexed {limit:.0f} s after indexing_threshold was "
                f"lowered to {final_kb} KB (status {info.get('status')}, "
                f"{indexed:,} of {points:,} indexed)")
        sleep(INDEX_FINISH_POLL_S)


def with_index_finish(phases: dict, finish_s: float | None) -> dict:
    """bfb's phase timings with the second half of a two-phase upload added to
    the index wait: bfb's own wait saw a green, unindexed collection."""
    if finish_s is None:
        return phases
    wait = round((phases.get("index_wait_s") or 0.0) + finish_s, 3)
    return {**phases, "index_wait_s": wait,
            "time_to_green_floored": time_to_green_floored(wait)}


def final_indexing_threshold_kb(w: Workload) -> int | None:
    """The threshold `finish_qdrant_index` lowers `w`'s collection to, or None
    when the row has no second half: it is not an upload, it does not wait for
    the index (W1 measures ingest alone, and nothing reads its collection), or
    the policy uploads under the final value already."""
    if not w.upload_only or "--skip-wait-index" in [str(a) for a in w.args]:
        return None
    final = w15_indexing_threshold_kb() if w.text is not None else CTX.INDEXING_THRESHOLD_KB
    if final is None or upload_indexing_threshold_kb(final) == final:
        return None
    return final


def policy_means() -> str:
    """What the policy did to the collection, in one clause.

    Shared by `pin.txt` and the report banner so the two cannot drift into
    describing the same run differently.
    """
    if CTX.SEGMENT_POLICY is SegmentPolicy.equal_work:
        return "Qdrant held to one populated graph, as strawmANN serves"
    return "Qdrant's own default_segment_number, resolved to the CPU count"


def collection_flags(full_scan_threshold_kb: int | None = None) -> list[str]:
    """What every collection-creating row asks for.

    The segment flags are omitted entirely under `as-deployed` rather than
    passed with a default-looking value: "Qdrant's own default" means the one
    Qdrant chooses, and a harness that names the default is a harness that
    pins it to whatever the default was on the day someone wrote the number
    down. The indexing and full-scan thresholds stay in both policies -- they
    decide whether an HNSW graph is built at all, which is not the axis here
    and which W0 needs settled the same way either way.
    """
    seg = segments()
    ceiling = max_segment_size_kb()
    return flags(*(("--segments", seg) if seg is not None else ()),
                 *(("--max-segment-size", ceiling) if ceiling is not None else ()),
                 "--indexing-threshold", upload_indexing_threshold_kb(),
                 "--full-scan-threshold", full_scan_threshold_kb or CTX.FULL_SCAN_THRESHOLD_KB,
                 *(("--hnsw-payload-m", CTX.PAYLOAD_M) if CTX.PAYLOAD_M is not None else ()),
                 "--on-disk-payload", CTX.ON_DISK_PAYLOAD)


def collection_settings() -> dict:
    """The collection configuration every creating row asks for, for `run.json`.

    docs/workloads.md §2 says these are "recorded per row even when
    defaulted"; until this existed they were recorded nowhere. Placement and
    HNSW parameters are left at each engine's default and *say so*, which is
    different from being silent about them.
    """
    return {
        # The name first, because the numbers under it are what the name means
        # and a report that prints `segments: 1` has said which knob moved
        # without saying which question is being asked.
        "segment_policy": str(CTX.SEGMENT_POLICY),
        "segments": segments() if segments() is not None else "engine default",
        "max_segment_size_kb": max_segment_size_kb() or "engine default",
        "indexing_threshold_kb": CTX.INDEXING_THRESHOLD_KB,
        # Only where it differs, so no `as-deployed` stamp moves: the threshold
        # the upload ran under, lowered to the one above before any search.
        **({"upload_indexing_threshold_kb": upload_indexing_threshold_kb()}
           if two_phase_upload() else {}),
        "full_scan_threshold_kb": CTX.FULL_SCAN_THRESHOLD_KB,
        # Hashed with the rest: both change what W12 measures.
        "w12_full_scan_threshold_kb": CTX.W12_FULL_SCAN_THRESHOLD_KB,
        "w12_acorn": "on, Qdrant's default max_selectivity" if CTX.W12_ACORN else "off",
        "on_disk_payload": CTX.ON_DISK_PAYLOAD,
        # Not the *requested* placement: that is per engine, and this dict is
        # hashed into every row's identity, so an arm-specific value would make
        # `compare.py` refuse every ratio as STALE. The request is in `run.json`
        # (`memory_vectors_requested`) and the outcome in `collections.json`.
        "memory_placement": "per engine: see run.json memory_vectors_requested "
                            "and collections.json placement",
        "hnsw_m": "engine default", "hnsw_ef_construct": "engine default",
        **({"hnsw_payload_m": CTX.PAYLOAD_M} if CTX.PAYLOAD_M is not None else {}),
        "datatype": "float32 (bfb default)",
        "hnsw_inline_storage": False,
        # Only for a text corpus, so no vector pair's stamp moves.
        **({"text_index": paths.text_index(CTX.DATASET),
            "w15_ladder": [list(x) for x in W15_LADDER],
            "w15_indexing_threshold_kb": w15_indexing_threshold_kb()}
           if paths.is_text(CTX.DATASET) else {}),
        # Only for a corpus W16 runs on, so no other corpus's stamp moves: the
        # indexes W16 declares, the `limit` its searches send and the points it
        # loads. The bundle's path is not here: it is where the data sits, not what it is.
        **({"w16_fields": [list(f) for f in spec.fields], "w16_limit": w16_limit(),
            "w16_n": w16_n(), "w16_acorn": W16_ACORN}
           if (spec := paths.filtered_tests(CTX.DATASET)) is not None else {}),
    }


def search_config(collection: str, strategy: str = QueryStrategy.from_start,
                  keyword_filter: tuple[str, int, int | None] | None = None) -> str:
    """`bfb search --file` config sourcing queries from the dataset.

    `strategy: from-start` walks the query file in order rather than sampling
    it, so two engines measured with the same `-n` see the same queries in the
    same sequence. A random sample would make the two runs comparable only in
    distribution, and §4.1 wants them comparable point for point.

    The exception is a batched row. bfb builds every element of a batch from
    the same `req_id` (`search/from_config.rs`: `(0..batch).map(|_|
    make_query_for(template_idx, req_id))`), and `from-start` maps `req_id` to
    one file index, so a 16-query batch is one query sixteen times: the server
    answers from a hot cache and the row measures batching overhead rather than
    batched search. `random-sample` is the config path's only per-element
    draw, so W5 takes distribution-level comparability (still the dataset's
    queries, still the same distribution on both engines) over point-for-point.
    """
    assert strategy in (QueryStrategy.from_start, QueryStrategy.random_sample), strategy
    out = (
        "collection:\n"
        f"  name: {collection}\n"
        "requests:\n"
        "  - kind: dense\n"
        "    source:\n"
        "      type: file\n"
        f"      path: {corpus_queries()}\n"
        f"      strategy: {strategy}\n"
    )
    if keyword_filter is not None:
        field, cardinality, match_any = keyword_filter
        # `cardinality` must be the count the *upload* generated, or the filter
        # draws values no point carries and every query matches nothing --
        # which reads as an engine returning nothing rather than as a config
        # that asked the wrong question.
        out += (
            "    filters:\n"
            f"      - name: {field}\n"
            "        type: keyword\n"
            "        source:\n"
            "          type: random\n"
            f"          cardinality: {cardinality}\n"
        )
        if match_any is not None:
            out += f"        match_any: {match_any}\n"
    return out


def create_flags() -> list:
    """What every collection-creating row starts with: the metric and the
    collection settings above. One spelling, so no row can drop a flag.
    Frozen into `CTX.CREATE` at import and by each `use_*` that moves it."""
    return ["--distance", CTX.METRIC, *collection_flags()]


#: The payload field a text corpus's documents are stored under, and the
#: keyword beside it that halves the corpus for W15-filtered: `keyword_0` on
#: even rows, `keyword_1` on odd, the values bfb's keyword filter draws from
#: at cardinality 2 (`datasets.write_bfb_text`, conformance's `engine.rs`).
TEXT_FIELD = "body"


TEXT_PARITY_KEY = "parity"


W15_COLLECTION = "bench15"


#: The `k1`/`b` ladder beside the defaults: Anserini's BEIR setting, and no
#: length normalization.
W15_LADDER = (("k0.9-b0.4", 0.9, 0.4), ("b0", 1.2, 0.0))


def w15_indexing_threshold_kb() -> int | None:
    """Qdrant's indexing threshold for W15's collection, in KB, or None to
    send none and take Qdrant's own (10,000 KB).

    `INDEXING_THRESHOLD_KB`, as every other collection here takes it under
    either segment policy (`collection_flags`): the placeholder vectors are 16
    bytes a point, so at Qdrant's default a corpus below 640,000 points never
    leaves its appendable plain segment and Qdrant serves BM25 from its
    write-path text index, which the 2026-10-08 BEIR pairs measured on all
    four corpora (decisions.md, 2026-10-09). `W15_INDEXING_THRESHOLD_KB`
    overrides it; `default` sends none, for the write path on purpose. In
    the text-only stamp.
    """
    v = os.environ.get("W15_INDEXING_THRESHOLD_KB")
    if v == "default":
        return None
    return int(v) if v else CTX.INDEXING_THRESHOLD_KB


def config_collection_header(collection: str, indexing_kb: int | None,
                             hnsw: str | None = None, optimizers: tuple[str, ...] = (),
                             full_scan_kb: int | None = None) -> str:
    """The `collection:` lines of a config-path upload, through its
    `optimizers:` block: the settings `collection_settings()` claims for every
    row. Without them bench15 took bfb's on_disk_payload true and Qdrant's
    10,000 KB full-scan threshold under a stamp saying false and 10.
    `indexing_kb` is the final threshold, None to leave bfb's default.
    `hnsw` replaces `payload_m_config()` under `hnsw:` for a collection that
    sets its own graph (the tenant feature's `m: 0`). `optimizers` adds
    lines under `optimizers:` (the deletes feature's vacuum thresholds).
    `full_scan_kb` replaces `FULL_SCAN_THRESHOLD_KB` (the groups feature's
    shipped value)."""
    seg, ceiling = segments(), max_segment_size_kb()
    out = (
        "collection:\n"
        f"  name: {collection}\n"
        f"  on_disk_payload: {CTX.ON_DISK_PAYLOAD}\n"
        "  hnsw:\n"
        f"    full_scan_threshold: {full_scan_kb or CTX.FULL_SCAN_THRESHOLD_KB}\n"
        + (payload_m_config() if hnsw is None else hnsw)
    )
    opt = ([f"    default_segment_number: {seg}"] if seg is not None else []) + (
        [f"    max_segment_size: {ceiling}"] if ceiling is not None else []) + (
        [f"    indexing_threshold: {upload_indexing_threshold_kb(indexing_kb)}"]
        if indexing_kb is not None else []) + [f"    {x}" for x in optimizers]
    if opt:
        out += "  optimizers:\n" + "".join(f"{x}\n" for x in opt)
    return out


def text_upload_config(collection: str, memory: str | None = None) -> str:
    """bfb's upload config for a text corpus: the placeholder vectors and the
    payloads from its `bfb/` layout, the text field indexed with the corpus's
    tokenizer (`paths.text_index`) and BM25 scoring, the parity keyword indexed.
    `memory` is the run's placement (`with_placement`), which the config path
    takes on the vector entry rather than as `--memory-vectors`."""
    tc = paths.text_dataset(CTX.DATASET)
    opts = paths.text_index(CTX.DATASET)
    src = f"{{ name: {CTX.DATASET}, format: tar, path: {tc.bfb} }}"
    text_opts = "".join(f", {k}: {v}" for k, v in (("stopwords", opts.get("stopwords")),
                                                    ("stemmer", opts.get("stemmer"))) if v)
    out = config_collection_header(collection, w15_indexing_threshold_kb())
    out += (
        "  vectors:\n"
        f"    - size: {paths.TEXT_PLACEHOLDER_DIM}\n"
        f"      distance: {paths.TEXT_PLACEHOLDER_METRIC}\n"
        + (f"      memory: {memory}\n" if memory else "") +
        f"      source: {{ type: dataset, name: {CTX.DATASET}, format: tar, path: {tc.bfb} }}\n"
        "  payload:\n"
        f"    source: {{ type: dataset, dataset: {src} }}\n"
        "  fields:\n"
        f"    - {{ name: {TEXT_FIELD}, type: text, tokenizer: word, "
        f"lowercase: {str(opts['lowercase']).lower()}{text_opts}, scoring: bm25 }}\n"
        f"    - {{ name: {TEXT_PARITY_KEY}, type: keyword }}\n"
    )
    return out


def text_search_config(collection: str, spec: TextSpec) -> str:
    """bfb's `kind: text` search over `TEXT_FIELD`, the corpus's queries walked
    from the start so both engines see the same sequence (`search_config`)."""
    tc = paths.text_dataset(CTX.DATASET)
    out = (
        "collection:\n"
        f"  name: {collection}\n"
        "requests:\n"
        "  - kind: text\n"
        f"    using: {TEXT_FIELD}\n"
        f"    source: {{ type: file, path: {tc.queries}, strategy: from-start }}\n"
    )
    if spec.k1 is not None:
        out += f"    k: {spec.k1}\n"
    if spec.b is not None:
        out += f"    b: {spec.b}\n"
    if spec.parity_filter:
        out += (
            "    filters:\n"
            f"      - name: {TEXT_PARITY_KEY}\n"
            "        type: keyword\n"
            "        source: { type: random, cardinality: 2 }\n"
        )
    return out


#: W16's collection: the corpus with its whole payload, uploaded from the
#: dataset's bundle rather than from the fbin, since the payload rides in it.
W16_COLLECTION = "bench16"


#: Whether W16's searches send `--acorn`. Off, on both engines (operator's
#: call, 2026-11-12): the pinned bfb refuses `--acorn` on a `type: dataset`
#: source ("--acorn needs a config whose requests carry `filters`"), which
#: failed all 30 of laion 1111's W16 rows, and making it accept one is a bfb
#: change still to land. Recorded in the stamp (`w16_acorn`), and the recall
#: sweep follows it, so the rows and their recall are one setting.
W16_ACORN = False


#: The `ef` ladder of W6's, W10's and W12's recall controls, and of
#: `planner_ab.py`'s refit: one tuple, so the rungs cannot drift apart.
EF_LADDER = (32, 64, 128, 256, 512)


#: W16's ladder, W10's and W12's: a filtered recall moves with `ef` as W12-sel10's
#: did (findings 48), so one point would say nothing about either curve.
W16_EF = EF_LADDER


#: The widest `limit` a W16 search sends. Every recall this harness publishes
#: is recall@10 (`recall.DEFAULT_LIMIT`, the sweeps' unsuffixed files, every
#: table's column), and h-and-m's tests ship 25 neighbours: its first ten are
#: the top ten under the condition, which is the same question at k=10.
W16_MAX_LIMIT = 10


def w16_limit() -> int:
    """The `limit` W16 sends on this corpus: its tests' k, capped at ten."""
    spec = paths.filtered_tests(CTX.DATASET)
    return min(spec.k, W16_MAX_LIMIT) if spec is not None else W16_MAX_LIMIT


def _tests_source() -> str:
    """bfb's dataset reference for the bundle, inline.

    The absolute path, as W15's `bfb/` source is given: bfb joins `path` onto
    `$BFB_DATASETS_DIR` and an absolute path replaces it, so the directory
    `paths.DATA` resolved (config file, `--data-dir`) is the one bfb reads
    without a variable having to reach its environment. No `link`, so a
    missing bundle is an error rather than a download.
    """
    return f"name: {CTX.DATASET}, format: tar, path: {paths.tests_dir(CTX.DATASET)}"


def tests_upload_config(collection: str, memory: str | None = None) -> str:
    """bfb's upload config for W16: the bundle's vectors under the corpus's
    metric, its whole `payloads.jsonl`, and an index on every field the tests
    filter (`paths.FilteredTests.fields`).

    The collection settings every other collection is created with
    (`collection_flags`), spelled as the config path takes them, and W12's
    full-scan threshold rather than the 10 KB floor: Qdrant chooses a filtered
    query's path by its cardinality against it, as for W12, and at 10 KB every
    condition would walk the graph, which is not how Qdrant ships. `memory` is
    the run's placement (`with_placement`), as in `text_upload_config`.
    """
    spec = paths.filtered_tests(CTX.DATASET)
    if spec is None:
        raise SystemExit(f"{CTX.DATASET}: no filtered tests W16 can run "
                         f"(paths.FILTERED_TESTS, BFB_SENDS_KEYWORD_MATCH)")
    src = _tests_source()
    seg, ceiling = segments(), max_segment_size_kb()
    opt = ([f"    default_segment_number: {seg}"] if seg is not None else []) + (
        [f"    max_segment_size: {ceiling}"] if ceiling is not None else []) + [
        f"    indexing_threshold: {upload_indexing_threshold_kb()}"]
    return (
        "collection:\n"
        f"  name: {collection}\n"
        f"  on_disk_payload: {CTX.ON_DISK_PAYLOAD}\n"
        "  hnsw:\n"
        f"    full_scan_threshold: {CTX.W12_FULL_SCAN_THRESHOLD_KB}\n"
        + payload_m_config() +
        "  optimizers:\n" + "".join(f"{x}\n" for x in opt) +
        "  vectors:\n"
        f"    - size: {CTX.DIM}\n"
        f"      distance: {CTX.METRIC.lower()}\n"
        + (f"      memory: {memory}\n" if memory else "") +
        f"      source: {{ type: dataset, {src} }}\n"
        "  payload:\n"
        f"    source: {{ type: dataset, dataset: {{ {src} }} }}\n"
        "  fields:\n"
        + "".join(f"    - {{ name: {name}, type: {kind} }}\n" for name, kind in spec.fields)
    )


def tests_search_config(collection: str) -> str:
    """bfb's search config for W16: dense queries from the bundle's
    `tests.jsonl`, each sent under its own `conditions` (bfb applies them when
    a query set carries them, and reports precision@k against `closest_ids`).

    No `strategy`: a dataset source walks its query set in order from one
    shared cursor (`QueryDataset::next`, `% num_queries`), so every query is
    sent equally often when `-n` is a multiple of the set, which
    `FILTERED_QUERIES`' 50,000 is of laion's 5,000 and h-and-m's 10,000.
    """
    return (
        "collection:\n"
        f"  name: {collection}\n"
        "requests:\n"
        "  - kind: dense\n"
        f"    source: {{ type: dataset, {_tests_source()} }}\n"
    )
