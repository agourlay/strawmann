"""The feature rows (W17 onwards): Qdrant features beyond §4's table, each a
table `FEATURES` names, on collections bfb generates.

Moved out of `workloads.py`, which re-exports every name here.
"""

from __future__ import annotations

from bfb_pin import BFB_COMMIT
from context import CTX, corpus, corpus_queries, upload_n
from qdrant_config import config_collection_header, payload_m_config

from workload_types import Feature, FeatureOperation, FeatureSpec, Placement, VectorSource, Workload, flags

#: The dense vector a feature collection carries when the feature is not
#: dense: strawmANN keeps a dense row per point, and bfb sends it unnamed
#: beside the named ones. Four dimensions, so it costs neither engine much.
FEATURE_PLACEHOLDER_DIM = 4


def feature_n() -> int:
    return min(CTX.FEATURE_N, upload_n())


def feature_upload_config(spec: FeatureSpec, memory: str | None = None) -> str:
    """bfb's upload config for a feature collection: §4's collection settings,
    the placeholder dense vector (random, `memory` its placement), then the
    feature's own lines. A feature that names its own placement keeps it."""
    memory = spec.memory or memory
    multi = ""
    if spec.source == VectorSource.multivector:
        size, distance, source = MULTI_DIM, "cosine", "random"
        multi = f"      multivector: {{ count: {MULTI_DOC} }}\n"
    elif spec.source == VectorSource.corpus:
        size, distance = CTX.DIM, CTX.METRIC.lower()
        source = f"{{ type: file, path: {corpus()}, strategy: from-start }}"
    else:
        size, distance, source = FEATURE_PLACEHOLDER_DIM, "dot", "random"
    first = f"    - name: {spec.dense_name}\n      size: {size}\n" if spec.dense_name \
        else f"    - size: {size}\n"
    return (config_collection_header(spec.collection, CTX.INDEXING_THRESHOLD_KB, spec.hnsw,
                                     spec.optimizers, spec.full_scan_kb)
            + "  vectors:\n"
            + first
            + f"      distance: {distance}\n"
            + (f"      memory: {memory}\n" if memory else "")
            + multi
            + f"      source: {source}\n"
            + spec.body)


def feature_search_config(spec: FeatureSpec) -> str:
    return f"collection:\n  name: {spec.collection}\nrequests:\n{spec.body}"


def feature_scroll_config(spec: FeatureSpec) -> str:
    return f"collection:\n  name: {spec.collection}\n{spec.body}"


def upload_row(wid: str, purpose: str, spec: FeatureSpec) -> Workload:
    """A feature's upload: `feature_n()` points, at one load for every feature."""
    return Workload(wid, purpose, flags("-n", feature_n(), "-b", 100, "-t", 8, "-p", 8),
                    upload_only=True, spec=spec)


#: The client of a feature's latency row. Its saturating rows use
#: `CTX.SATURATING_CLIENT`.
SINGLE_CLIENT = ("-p", 1)


def query_row(wid: str, purpose: str, spec: FeatureSpec, client: tuple, *,
              ratio_policy: str = "", payload_index: bool = False, limit: int = 10) -> Workload:
    """A search or scroll of a feature's collection. `ratio_policy` is why the
    row carries no ratio; `payload_index` that it filters by an indexed field."""
    return Workload(wid, purpose, flags("-n", CTX.QUERIES, "--search-limit", limit, *client),
                    query_collection=spec.collection, ratio_policy=ratio_policy,
                    needs_payload_index=payload_index, spec=spec)


def corpus_request(extra: str = "") -> str:
    """A search config's one dense request over the corpus's own queries, and
    `extra`, its lines after them."""
    return ("  - kind: dense\n"
            f"    source: {{ type: file, path: {corpus_queries()}, strategy: from-start }}\n"
            + extra)


def keyword_field(name: str, cardinality: int, extra: str = "") -> str:
    """One upload field, a keyword drawn from `cardinality` values."""
    return (f"    - name: {name}\n"
            "      type: keyword\n"
            f"{extra}"
            f"      source: {{ type: random, cardinality: {cardinality} }}\n")


def request_filter(name: str, kind: str, source: str) -> str:
    """A request's one filter, on a value of `name` drawn from `source`."""
    return ("    filters:\n"
            f"      - name: {name}\n"
            f"        type: {kind}\n"
            f"        source: {source}\n")


def keyword_filter(name: str, cardinality: int) -> str:
    return request_filter(name, "keyword", f"{{ type: random, cardinality: {cardinality} }}")


#: W17's collection and its sparse vector: bfb's zipf generator over a
#: 30,000-term vocabulary, 100 terms a document and 10 a query, the shape of a
#: learned sparse encoding (SPLADE's vocabulary, BM25's query length). Exact on
#: both engines (an inverted index, scored in full), so recall is 1.0 by
#: construction and the ratio needs no sweep.
W17_COLLECTION = "bench17"


SPARSE_NAME = "sparse"


SPARSE_VOCAB = 30_000


SPARSE_DOC_TERMS = 100


SPARSE_QUERY_TERMS = 10


def sparse_vectors_config() -> str:
    """The upload's `sparse_vectors:` block, W17's and W19's."""
    return ("  sparse_vectors:\n"
            f"    - name: {SPARSE_NAME}\n"
            f"      source: {{ type: random, vocab_size: {SPARSE_VOCAB}, "
            f"length: {SPARSE_DOC_TERMS}, distribution: zipf }}\n")


def sparse_query_source() -> str:
    return (f"{{ type: random, vocab_size: {SPARSE_VOCAB}, length: {SPARSE_QUERY_TERMS}, "
            "distribution: zipf }")


def sparse_table() -> list[Workload]:
    """W17: sparse vectors (decisions.md, 2026-12-11)."""
    coll = W17_COLLECTION
    upload = FeatureSpec(Feature.sparse, FeatureOperation.upload, coll, (
        sparse_vectors_config() +
        "  fields:\n" + keyword_field("k", 10)))

    def search(filtered: bool) -> FeatureSpec:
        body = (
            "  - kind: sparse\n"
            f"    using: {SPARSE_NAME}\n"
            f"    source: {sparse_query_source()}\n")
        if filtered:
            body += keyword_filter("k", 10)
        return FeatureSpec(Feature.sparse, FeatureOperation.search, coll, body, random_queries=True)

    return [
        upload_row("W17-upload", f"sparse: {feature_n():,} zipf sparse vectors beside a "
                   f"{FEATURE_PLACEHOLDER_DIM}-d placeholder",
                   upload),
        query_row("W17", "sparse: exact dot product over the inverted index, single client",
                  search(False), SINGLE_CLIENT),
        query_row("W17-sat", "sparse: exact dot product, saturating (closed loop)",
                  search(False), CTX.SATURATING_CLIENT),
        query_row("W17-filtered", "sparse: filtered to one keyword in ten, saturating",
                  search(True), CTX.SATURATING_CLIENT, payload_index=True),
    ]


#: W18: Qdrant's multitenant setting (decisions.md, 2026-12-11). The corpus's
#: vectors, each point one of `TENANTS` tenants (bfb's random keyword), and
#: every query the dataset's, filtered to one tenant. `bench18` is built as
#: Qdrant documents it, `m: 0` (no global graph) with `payload_m: 16` and the
#: tenant field `is_tenant`, so each tenant is linked as a graph of its own;
#: `bench18g` keeps the global graph (`m: 16`) as the control. No ground truth
#: describes bfb's tenants, so the rows carry no ratio.
W18_COLLECTION = "bench18"


W18_CONTROL_COLLECTION = "bench18g"


TENANT_FIELD = "tenant"


TENANTS = 100


TENANT_PAYLOAD_M = 16


TENANT_RATIO_POLICY = "per-tenant filter over bfb's tenants; no filtered ground truth, no recall join"


def tenants_table() -> list[Workload]:
    """W18: one tenant's search, with and without a global graph."""
    field = "  fields:\n" + keyword_field(TENANT_FIELD, TENANTS, "      is_tenant: true\n")
    request = corpus_request(keyword_filter(TENANT_FIELD, TENANTS))
    rows = []
    for coll, suffix, hnsw, what in (
            (W18_COLLECTION, "", f"    m: 0\n    payload_m: {TENANT_PAYLOAD_M}\n",
             "per-tenant graphs only (m 0)"),
            (W18_CONTROL_COLLECTION, "-global", f"    m: 16\n    payload_m: {TENANT_PAYLOAD_M}\n",
             "a global graph beside the per-tenant ones (m 16)")):
        search = FeatureSpec(Feature.tenants, FeatureOperation.search, coll, request)
        rows += [
            upload_row(f"W18{suffix}-upload", f"tenants: {feature_n():,} corpus vectors over "
                       f"{TENANTS} tenants, {what}",
                       FeatureSpec(Feature.tenants, FeatureOperation.upload, coll, field, hnsw=hnsw,
                                   source=VectorSource.corpus,
                                   full_scan_kb=CTX.W12_FULL_SCAN_THRESHOLD_KB)),
            query_row(f"W18{suffix}", f"tenants: one tenant's search, {what}, single client",
                      search, SINGLE_CLIENT, ratio_policy=TENANT_RATIO_POLICY, payload_index=True),
            query_row(f"W18{suffix}-sat", f"tenants: one tenant's search, {what}, saturating",
                      search, CTX.SATURATING_CLIENT, ratio_policy=TENANT_RATIO_POLICY,
                      payload_index=True),
        ]
    return rows


#: W19: hybrid search, a dense and a sparse prefetch stage fused by Qdrant's
#: RRF or DBSF (decisions.md, 2026-12-11). The corpus's vectors as the named
#: dense space beside W17's sparse vectors; bfb generates a stage's dense
#: query at random, so no ground truth describes the dense stage and the rows
#: carry no ratio.
W19_COLLECTION = "bench19"


HYBRID_DENSE_NAME = "dense"


HYBRID_STAGE_LIMIT = 100


HYBRID_RATIO_POLICY = "fused over random dense queries; no ground truth, no recall join"


def hybrid_table() -> list[Workload]:
    """W19: two prefetch stages fused, RRF at one client and saturating, DBSF
    saturating."""
    coll = W19_COLLECTION
    upload = FeatureSpec(Feature.hybrid, FeatureOperation.upload, coll, sparse_vectors_config(),
                         source=VectorSource.corpus, dense_name=HYBRID_DENSE_NAME)

    def search(fusion: str) -> FeatureSpec:
        return FeatureSpec(Feature.hybrid, FeatureOperation.search, coll, (
            "  - kind: dense\n"
            f"    size: {CTX.DIM}\n"
            "    source: random\n"
            f"    fusion: {fusion}\n"
            "    prefetch:\n"
            f"      - using: {HYBRID_DENSE_NAME}\n"
            f"        size: {CTX.DIM}\n"
            f"        limit: {HYBRID_STAGE_LIMIT}\n"
            f"      - using: {SPARSE_NAME}\n"
            "        kind: sparse\n"
            f"        limit: {HYBRID_STAGE_LIMIT}\n"
            f"        source: {sparse_query_source()}\n"), random_queries=True)

    def row(wid: str, what: str, fusion: str, client: tuple) -> Workload:
        return query_row(wid, f"hybrid: dense and sparse stages of {HYBRID_STAGE_LIMIT} "
                              f"fused by {fusion.upper()}, {what}",
                         search(fusion), client, ratio_policy=HYBRID_RATIO_POLICY)

    return [
        upload_row("W19-upload", f"hybrid: {feature_n():,} corpus vectors named "
                   f"{HYBRID_DENSE_NAME} beside zipf sparse vectors",
                   upload),
        row("W19-rrf", "single client", "rrf", SINGLE_CLIENT),
        row("W19-rrf-sat", "saturating", "rrf", CTX.SATURATING_CLIENT),
        row("W19-dbsf-sat", "saturating", "dbsf", CTX.SATURATING_CLIENT),
    ]


#: W20: multivectors scored by MaxSim (decisions.md, 2026-12-11), the shape
#: of a late-interaction (ColBERT) index cut down to what a 100,000-point
#: build affords: `MULTI_DOC` sub-vectors a point and `MULTI_QUERY` a query,
#: `MULTI_DIM` each. Random on both sides, since bfb reads a multivector from
#: no dense file; no ground truth describes them, so the rows carry no ratio.
W20_COLLECTION = "bench20"


MULTI_DIM = 128


MULTI_DOC = 8


MULTI_QUERY = 4


MULTI_RATIO_POLICY = "MaxSim over random multivectors; no ground truth, no recall join"


def multivector_table() -> list[Workload]:
    """W20: a multivector collection searched by MaxSim, at one client and
    saturating."""
    coll = W20_COLLECTION
    upload = FeatureSpec(Feature.multivector, FeatureOperation.upload, coll, "",
                         source=VectorSource.multivector)
    search = FeatureSpec(Feature.multivector, FeatureOperation.search, coll, (
        "  - kind: dense\n"
        f"    size: {MULTI_DIM}\n"
        "    source: random\n"
        f"    multivector: {{ count: {MULTI_QUERY} }}\n"), random_queries=True)
    what = f"{MULTI_QUERY} query sub-vectors against {MULTI_DOC} a point"
    return [
        upload_row("W20-upload", f"multivector: {feature_n():,} points of {MULTI_DOC} random "
                   f"{MULTI_DIM}-d sub-vectors, cosine, a graph built by MaxSim",
                   upload),
        query_row("W20", f"multivector: MaxSim, {what}, single client",
                  search, SINGLE_CLIENT, ratio_policy=MULTI_RATIO_POLICY),
        query_row("W20-sat", f"multivector: MaxSim, {what}, saturating",
                  search, CTX.SATURATING_CLIENT, ratio_policy=MULTI_RATIO_POLICY),
    ]


#: W21: range filters over numeric indexes (decisions.md, 2026-12-11). The
#: corpus's vectors and queries, each point an integer in `[0, RANGE_MAX)` and
#: a float in `[-1, 1)`. bfb's integer filter is `gte` a value drawn from the
#: same range, so each query keeps a uniform random share of the points (the
#: planner sees every selectivity); its float filter is always `gte 0`, half.
#: No ground truth is restricted to bfb's values, so the rows carry no ratio.
W21_COLLECTION = "bench21"


RANGE_INT_FIELD = "num"


RANGE_FLOAT_FIELD = "score"


RANGE_MAX = 1000


RANGE_RATIO_POLICY = "range filter over bfb's random values; no filtered ground truth, no recall join"


def range_table() -> list[Workload]:
    """W21: an integer range at one client and saturating, a float range
    saturating."""
    coll = W21_COLLECTION
    int_source = f"{{ type: random, min: 0, max: {RANGE_MAX} }}"
    float_source = "{ type: random, min: -1, max: 1 }"
    upload = FeatureSpec(Feature.range, FeatureOperation.upload, coll, (
        "  fields:\n"
        f"    - name: {RANGE_INT_FIELD}\n"
        "      type: integer\n"
        f"      source: {int_source}\n"
        f"    - name: {RANGE_FLOAT_FIELD}\n"
        "      type: float\n"
        f"      source: {float_source}\n"), source=VectorSource.corpus,
        full_scan_kb=CTX.W12_FULL_SCAN_THRESHOLD_KB)

    def search(field: str, kind: str, source: str) -> FeatureSpec:
        return FeatureSpec(Feature.range, FeatureOperation.search, coll,
                           corpus_request(request_filter(field, kind, source)))

    int_search = search(RANGE_INT_FIELD, "integer", int_source)

    def row(wid: str, what: str, spec: FeatureSpec, client: tuple) -> Workload:
        return query_row(wid, f"range: {what}", spec, client,
                         ratio_policy=RANGE_RATIO_POLICY, payload_index=True)

    return [
        upload_row("W21-upload", f"range: {feature_n():,} corpus vectors with a random integer "
                   f"in [0, {RANGE_MAX}) and float in [-1, 1), both indexed",
                   upload),
        row("W21", "integer gte a random value (uniform selectivity), single client",
            int_search, SINGLE_CLIENT),
        row("W21-sat", "integer gte a random value (uniform selectivity), saturating",
            int_search, CTX.SATURATING_CLIENT),
        row("W21-float-sat", "float gte 0 (half the points), saturating",
            search(RANGE_FLOAT_FIELD, "float", float_source), CTX.SATURATING_CLIENT),
    ]


#: W22: the whole index off the heap (decisions.md, 2026-12-11). The corpus's
#: vectors cold, the graph cold (`hnsw.memory`) and SQ8 codes left to follow
#: the vectors, which by Qdrant's rule puts them cold too: every byte a query
#: reads is a 4 KiB page of an evictable mapping with readahead off. The pages
#: an upload wrote are still in the page cache, on both engines alike, so this
#: measures the mapped path warm, not a read from disk. A subset of the corpus
#: has no ground truth, so the rows carry no ratio.
W22_COLLECTION = "bench22"


DISK_RATIO_POLICY = "a cold index over a corpus subset; no ground truth for the subset, no recall join"


def disk_table() -> list[Workload]:
    """W22: a cold collection (vectors, graph and SQ8 codes) searched at one
    client and saturating."""
    coll = W22_COLLECTION
    upload = FeatureSpec(Feature.disk, FeatureOperation.upload, coll, (
        "  quantization:\n"
        "    type: scalar\n"), hnsw="    memory: cold\n" + payload_m_config(),
        source=VectorSource.corpus, memory=Placement.cold.value)
    search = FeatureSpec(Feature.disk, FeatureOperation.search, coll, corpus_request())
    what = "cold vectors, graph and SQ8 codes"

    def row(wid: str, client: tuple, who: str) -> Workload:
        return query_row(wid, f"disk: {what}, {who}", search, client,
                         ratio_policy=DISK_RATIO_POLICY)

    return [
        upload_row("W22-upload", f"disk: {feature_n():,} corpus vectors, {what}",
                   upload),
        row("W22", SINGLE_CLIENT, "single client"),
        row("W22-sat", CTX.SATURATING_CLIENT, "saturating"),
    ]


#: W23's collection, and the share of its points deleted: above Qdrant's
#: default `deleted_threshold` (0.2), so both engines vacuum, and the
#: thresholds are sent rather than left to either engine's default.
W23_COLLECTION = "bench23"


DELETE_FRACTION = 0.3


VACUUM_OPTIMIZERS = ("deleted_threshold: 0.2", "vacuum_min_vector_number: 1000")


DELETES_RATIO_POLICY = (f"search after deleting {DELETE_FRACTION:.0%} of the points; "
                        "no ground truth over the survivors, no recall join")


def deletes_n() -> int:
    return int(feature_n() * DELETE_FRACTION)


def deletes_table() -> list[Workload]:
    """W23: delete a share of a corpus collection by id, time the return to
    green (the vacuum), then search what survives."""
    coll = W23_COLLECTION
    upload = FeatureSpec(Feature.deletes, FeatureOperation.upload, coll, "", source=VectorSource.corpus,
                         optimizers=VACUUM_OPTIMIZERS)
    delete = FeatureSpec(Feature.deletes, FeatureOperation.delete, coll, "")
    search = FeatureSpec(Feature.deletes, FeatureOperation.search, coll, corpus_request())

    def row(wid: str, client: tuple, who: str) -> Workload:
        return query_row(wid, f"deletes: search after {DELETE_FRACTION:.0%} deleted, {who}",
                         search, client, ratio_policy=DELETES_RATIO_POLICY)

    return [
        upload_row("W23-upload", f"deletes: {feature_n():,} corpus vectors",
                   upload),
        # bfb's flag path: ids 0 .. deletes_n(), the first of what the upload
        # wrote, acknowledged once applied, then its wait for green.
        Workload("W23-delete", f"deletes: {deletes_n():,} points by id, then the "
                               f"wait for green (the vacuum)",
                 flags("--delete", deletes_n(), "--wait-on-upsert", "-b", 100, "-t", 8, "-p", 8),
                 upload_only=True, spec=delete),
        row("W23", SINGLE_CLIENT, "single client"),
        row("W23-sat", CTX.SATURATING_CLIENT, "saturating"),
    ]


#: Features whose rows the pinned bfb cannot send, and what it lacks.
#: Refused by name rather than run into bfb's usage error.
BFB_LACKS: dict[str, str] = {
    Feature.groups: "a search config's group_by (qdrant/bfb#199)",
    Feature.order: "a scroll config's order_by (qdrant/bfb#201)",
}


#: W24: full-text match filters (decisions.md, 2026-12-12). Each point holds
#: two text fields of `TEXT_MATCH_WORDS` words drawn uniformly from a vocab,
#: each indexed by Qdrant's default text index (`word`, lowercased, no
#: `scoring`); bfb's filter is `Match.text` (every token) of words from the
#: same vocab. Its words are `word_<n>`, which the word tokenizer splits into
#: `word` (every point has it) and `<n>`, so a query of q words over a vocab
#: of V admits about (1 - (1 - 1/V)^L)^q of the points: the narrow field
#: (one word of 1,024) about 1.6%, the wide (two words of 16) about 41%.
W24_COLLECTION = "bench24"


TEXT_MATCH_WORDS = 16


TEXT_NARROW = ("text_narrow", 1024, 1)


TEXT_WIDE = ("text_wide", 16, 2)


TEXT_MATCH_RATIO_POLICY = "full-text filter over bfb's random words; no filtered ground truth, no recall join"


def text_match_table() -> list[Workload]:
    """W24: a narrow full-text filter at one client and saturating, a wide one
    saturating."""
    coll = W24_COLLECTION

    def source(vocab: int, words: int) -> str:
        return f"{{ type: random, vocab_size: {vocab}, min_length: {words}, max_length: {words} }}"

    upload = FeatureSpec(Feature.text, FeatureOperation.upload, coll, "  fields:\n" + "".join(
        f"    - name: {name}\n"
        "      type: text\n"
        f"      source: {source(vocab, TEXT_MATCH_WORDS)}\n"
        for name, vocab, _ in (TEXT_NARROW, TEXT_WIDE)), source=VectorSource.corpus,
        full_scan_kb=CTX.W12_FULL_SCAN_THRESHOLD_KB)

    def search(field: tuple[str, int, int]) -> FeatureSpec:
        name, vocab, words = field
        return FeatureSpec(Feature.text, FeatureOperation.search, coll,
                           corpus_request(request_filter(name, "text", source(vocab, words))))

    def row(wid: str, what: str, spec: FeatureSpec, client: tuple) -> Workload:
        return query_row(wid, f"text match: {what}", spec, client,
                         ratio_policy=TEXT_MATCH_RATIO_POLICY, payload_index=True)

    narrow = search(TEXT_NARROW)
    return [
        upload_row("W24-upload", f"text match: {feature_n():,} corpus vectors with two "
                   f"{TEXT_MATCH_WORDS}-word text fields, both indexed",
                   upload),
        row("W24", "one word of 1,024 (about 1.6% of points), single client", narrow, SINGLE_CLIENT),
        row("W24-sat", "one word of 1,024 (about 1.6% of points), saturating", narrow, CTX.SATURATING_CLIENT),
        row("W24-wide-sat", "two words of 16 (about 41% of points), saturating",
            search(TEXT_WIDE), CTX.SATURATING_CLIENT),
    ]


#: W25: re-ranking, MMR and score formulas (decisions.md, 2026-12-12). Each
#: point carries a float `price` in [0, 1) and a keyword `color` of ten;
#: MMR picks 10 of the 100 nearest at diversity 0.5, and the formula rescores
#: the 100 nearest by their score, the price, a decay around 0.5 and one
#: color, so both rows read every candidate's vector or payload.
W25_COLLECTION = "bench25"


RERANK_CANDIDATES = 100


RERANK_RATIO_POLICY = "re-ranked results (MMR or a formula); no ground truth, no recall join"


#: The keyword of ten that W25 to W28's points carry.
COLOR_FIELD = "color"


RERANK_FORMULA = (
    "      expression:\n"
    "        sum:\n"
    "          - \"$score\"\n"
    "          - mult: [0.1, price]\n"
    "          - mult: [0.05, { condition: { key: color, match: keyword_0 } }]\n"
    "          - gauss_decay: { x: price, target: 0.5, scale: 0.25 }\n")


def rerank_table() -> list[Workload]:
    """W25: MMR and a formula over the corpus's nearest, each at one client
    and saturating."""
    coll = W25_COLLECTION
    upload = FeatureSpec(Feature.rerank, FeatureOperation.upload, coll, (
        "  fields:\n"
        "    - name: price\n"
        "      type: float\n"
        "      source: { type: random, min: 0, max: 1 }\n"
        + keyword_field(COLOR_FIELD, 10)), source=VectorSource.corpus)

    def search(rerank: str) -> FeatureSpec:
        return FeatureSpec(Feature.rerank, FeatureOperation.search, coll, corpus_request(rerank))

    mmr = search(f"    mmr: {{ diversity: 0.5, candidates_limit: {RERANK_CANDIDATES} }}\n")
    formula = search(f"    formula:\n      candidates: {RERANK_CANDIDATES}\n" + RERANK_FORMULA)

    def row(wid: str, what: str, spec: FeatureSpec, client: tuple) -> Workload:
        return query_row(wid, f"rerank: {what}", spec, client, ratio_policy=RERANK_RATIO_POLICY)

    of = f"10 of the {RERANK_CANDIDATES} nearest"
    return [
        upload_row("W25-upload", f"rerank: {feature_n():,} corpus vectors with a float price "
                   "and a keyword of ten",
                   upload),
        row("W25-mmr", f"MMR at diversity 0.5, {of}, single client", mmr, SINGLE_CLIENT),
        row("W25-mmr-sat", f"MMR at diversity 0.5, {of}, saturating", mmr, CTX.SATURATING_CLIENT),
        row("W25-formula", f"a score, price, decay and color formula, {of}, single client",
            formula, SINGLE_CLIENT),
        row("W25-formula-sat", f"a score, price, decay and color formula, {of}, saturating",
            formula, CTX.SATURATING_CLIENT),
    ]


#: W26: random samples (decisions.md, 2026-12-13). Each point carries a
#: keyword `color` of ten, so a filtered sample keeps about a tenth.
W26_COLLECTION = "bench26"


SAMPLE_RATIO_POLICY = "random points (sample: random); no ground truth, no recall join"


def _scroll_filters(filtered: bool) -> str:
    """A scroll config's one request: every point, or one color's."""
    return ("  - " + keyword_filter(COLOR_FIELD, 10).lstrip()) if filtered else "  - filters: []\n"


def sample_table() -> list[Workload]:
    """W26: `sample: random` pages unfiltered and filtered, and bfb's
    sequential walk, which opens each walk at a sampled point, all saturating."""
    coll = W26_COLLECTION
    upload = FeatureSpec(Feature.sample, FeatureOperation.upload, coll, (
        "  fields:\n"
        + keyword_field(COLOR_FIELD, 10)))
    def scroll(mode: str, filtered: bool) -> FeatureSpec:
        filters = _scroll_filters(filtered)
        return FeatureSpec(Feature.sample, FeatureOperation.scroll, coll,
                           f"mode: {mode}\nrequests:\n{filters}")

    def row(wid: str, what: str, spec: FeatureSpec) -> Workload:
        return query_row(wid, f"sample: {what}", spec, CTX.SATURATING_CLIENT,
                         ratio_policy=SAMPLE_RATIO_POLICY, payload_index=True)

    return [
        upload_row("W26-upload", f"sample: {feature_n():,} points with a keyword of ten, indexed",
                   upload),
        row("W26", "10 random points, saturating", scroll("sample", False)),
        row("W26-filtered", "10 random points of one color (about 10%), saturating", scroll("sample", True)),
        row("W26-walk", "sequential pages of one color from a sampled start, saturating",
            scroll("sequential", True)),
    ]


#: W27: groups (decisions.md, 2026-12-13). Each corpus vector carries a
#: `doc` of a thousand, about a hundred points a document at 100k points as
#: chunks of documents are, and a `color` of ten.
W27_COLLECTION = "bench27"


GROUPS_RATIO_POLICY = "grouped results (QueryGroups); no ground truth, no recall join"


def groups_table() -> list[Workload]:
    """W27: the corpus's queries grouped by a key of a thousand values (10
    groups of 3) at one client and saturating, and by one of ten (5 groups of
    10) saturating. bfb sends one `QueryGroups` per query.

    The collection takes Qdrant's shipped full-scan threshold, as W12's does.
    Each fill round filters to the best groups' keys, 1% of the points by
    `doc`, and at 10 KB Qdrant walked the graph for it: on 20,000 points 121
    of 200 queries came back with a short group and 558 of 1,705 full groups
    with farther hits than their own nearest; at 10,000 KB none did."""
    coll = W27_COLLECTION
    upload = FeatureSpec(Feature.groups, FeatureOperation.upload, coll, (
        "  fields:\n"
        + keyword_field("doc", 1000)
        + keyword_field(COLOR_FIELD, 10)), source=VectorSource.corpus,
        full_scan_kb=CTX.W12_FULL_SCAN_THRESHOLD_KB)

    def search(key: str, size: int) -> FeatureSpec:
        return FeatureSpec(Feature.groups, FeatureOperation.search, coll,
                           corpus_request(f"    group_by: {{ key: {key}, group_size: {size} }}\n"))

    def row(wid: str, what: str, spec: FeatureSpec, groups: int, client: tuple) -> Workload:
        return query_row(wid, f"groups: {what}", spec, client,
                         ratio_policy=GROUPS_RATIO_POLICY, payload_index=True, limit=groups)

    by_doc = search("doc", 3)
    return [
        upload_row("W27-upload", f"groups: {feature_n():,} corpus vectors with a keyword of a "
                   "thousand and one of ten, indexed",
                   upload),
        row("W27", "10 groups of 3 by a key of 1,000, single client", by_doc, 10, SINGLE_CLIENT),
        row("W27-sat", "10 groups of 3 by a key of 1,000, saturating", by_doc, 10, CTX.SATURATING_CLIENT),
        row("W27-wide", "5 groups of 10 by a key of 10, saturating", search("color", 10), 5,
            CTX.SATURATING_CLIENT),
    ]


#: W28: pages by a payload field's values (decisions.md, 2026-12-14). Each
#: point carries an integer `price` of a million values, range-indexed as bfb
#: indexes an integer, and a keyword `color` of ten.
W28_COLLECTION = "bench28"


ORDER_RATIO_POLICY = "pages ordered by a payload field (order_by); no ground truth, no recall join"


ORDER_PRICE_MAX = 1_000_000


def order_table() -> list[Workload]:
    """W28: Scroll pages of 10 by `price` ascending over every point, and
    descending over one color (about a tenth), both saturating."""
    coll = W28_COLLECTION
    upload = FeatureSpec(Feature.order, FeatureOperation.upload, coll, (
        "  fields:\n"
        "    - name: price\n"
        "      type: integer\n"
        f"      source: {{ type: random, min: 0, max: {ORDER_PRICE_MAX} }}\n"
        + keyword_field(COLOR_FIELD, 10)))

    def scroll(direction: str, filtered: bool) -> FeatureSpec:
        filters = _scroll_filters(filtered)
        return FeatureSpec(Feature.order, FeatureOperation.scroll, coll, (
            "mode: scroll\n"
            f"order_by: {{ key: price, direction: {direction} }}\n"
            f"requests:\n{filters}"))

    def row(wid: str, what: str, spec: FeatureSpec) -> Workload:
        return query_row(wid, f"order: {what}", spec, CTX.SATURATING_CLIENT,
                         ratio_policy=ORDER_RATIO_POLICY, payload_index=True)

    return [
        upload_row("W28-upload", f"order: {feature_n():,} points with an integer of a million and "
                   "a keyword of ten, indexed",
                   upload),
        row("W28", "the 10 lowest prices, saturating", scroll("asc", False)),
        row("W28-filtered", "the 10 highest prices of one color (about 10%), saturating",
            scroll("desc", True)),
    ]


#: Each feature's rows, by its `FEATURES` name.
#: W18, W21 and W24 filter dense searches, so their collections take Qdrant's
#: shipped full-scan threshold, as W12's and W27's do: strawmANN's plan ignores
#: the setting, and at the harness's 10 KB Qdrant walked the graph for any
#: filter over about 20 points. A Qdrant-only A/B on sift1m (12-15) moved W24
#: from 440 to 2,233 q/s, W24-wide-sat from 1,842 to 9,079 and W18-global from
#: 2,628 to 4,257; W21 within noise.
FEATURE_TABLES = {
    Feature.sparse: sparse_table,
    Feature.tenants: tenants_table,
    Feature.hybrid: hybrid_table,
    Feature.multivector: multivector_table,
    Feature.range: range_table,
    Feature.disk: disk_table,
    Feature.deletes: deletes_table,
    Feature.text: text_match_table,
    Feature.rerank: rerank_table,
    Feature.sample: sample_table,
    Feature.groups: groups_table,
    Feature.order: order_table,
}


def feature_table() -> list[Workload]:
    """The rows of every feature `FEATURES` names, in that order. An unknown
    name is refused rather than run as nothing."""
    if len(set(CTX.FEATURES)) != len(CTX.FEATURES):
        raise ValueError("FEATURES contains duplicate names")
    unknown = [f for f in CTX.FEATURES if f not in FEATURE_TABLES]
    if unknown:
        raise ValueError(f"FEATURES names {', '.join(unknown)}; known: "
                         f"{', '.join(FEATURE_TABLES)}")
    lacking = [f"{f} needs {BFB_LACKS[f]}" for f in CTX.FEATURES if f in BFB_LACKS]
    if lacking:
        raise ValueError(f"FEATURES: bfb {BFB_COMMIT} cannot send these rows: "
                         + "; ".join(lacking))
    return [w for f in CTX.FEATURES for w in FEATURE_TABLES[f]()]

def feature_identity(rows: list[Workload]) -> dict:
    """Hash the effective collection and requests without host-specific paths."""
    import hashlib

    settings = {}
    for row in rows:
        spec = row.feature
        if spec is None:
            continue
        body = feature_upload_config(spec) if spec.kind == FeatureOperation.upload else spec.body
        if "type: file" in body:
            body = body.replace(str(corpus_queries()), "$queries").replace(str(corpus()), "$corpus")
        settings[row.id] = {
            "collection": spec.collection, "kind": spec.kind,
            "source": (None if spec.kind == FeatureOperation.delete else
                       spec.source if row.upload_only else row.query_source),
            "config": hashlib.sha256(body.encode()).hexdigest()[:16],
            "args": row.args,
        }
    return {"features": {"points": feature_n(), "rows": settings}} if settings else {}
