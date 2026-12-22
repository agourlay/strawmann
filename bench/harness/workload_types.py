"""The types §4's table is made of: one row (`Workload`) and what it can ask
for (`TextSpec`, `FeatureSpec`), and the enumerations a run is configured by.

Split out of `workloads.py`, which re-exports every name here. Nothing in it
reads the run's configuration, so it imports nothing of the harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Placement(StrEnum):
    """Where a collection's vectors live, as `--memory-vectors` asks for it.

    Provenance rather than configuration: the engines do not offer the same
    set, and `cached` is the only one both can serve, so the report shows the
    storage and memory rows per engine instead of comparing them.

    Note `pinned` is one of two unrelated vocabularies using that word: this
    one, and `RpsSource`, where it means the offered rate came from
    `--rps-reference` rather than the engine's own measured saturation.
    """

    cold = "cold"
    cached = "cached"
    pinned = "pinned"


class OversamplingPolicy(StrEnum):
    """Which of the two quantized experiments a run is.

    Qdrant's SQ8 rescore pool is `limit`-sized and strawmANN's is
    `max(asked, ef)` (decisions.md §5), so at `limit` 10 and `ef` 128 Qdrant
    rescores ten nodes of a 128-node walk and strawmANN rescores all of them.
    That is why §7.4 refuses the three quantized rows a ratio: the engines are
    not at equal recall. Measured (findings 42), the gap is the pool and nothing
    else, and `oversampling 2` recovers ~90% of it, at which point Qdrant
    reaches 0.9888 against strawmANN's 0.9891.

    So the refusal at defaults is measuring a *default*, and a run that tunes
    the knob is measuring something else. Both are worth having and they are not
    one table, which is the same answer `SegmentPolicy` gives to the same
    question (findings 39, decisions.md). The policy is stamped into every row,
    so `compare.py` refuses a ratio across the two as STALE.

    `defaults`  each engine's own pool. What a user gets, and the state §7.4's
                equal-recall rule correctly refuses to ratio.
    `matched`   `--quantization-oversampling 2` on the quantized search rows
                that do not already name one.
    `pool`      `--quantization-oversampling ef / limit` on every quantized
                search row, replacing the row's own: Qdrant's pool becomes
                `ef`-sized, which is strawmANN's `max(asked, ef)` already, so
                the two engines rescore the same number of candidates. The
                `matched` 2 recovers ~90% of SQ8's gap and cannot reach
                binary's or PQ's at all (findings 4: Qdrant's binary recall is
                flat at 0.907 from `ef` 128), because a pool of 20 or 40 is not
                a pool of 128 (decisions, 2026-09-25).

    The flag is sent to **both** engines and moves only one, which is the
    finding rather than an asymmetry in the harness: strawmANN's stage 1 is
    already `max(asked, ef)`, so at `ef` 128 an `asked` of 20 changes nothing,
    while Qdrant's pool goes from 10 to 20. A policy that sent it to Qdrant
    alone would be the harness choosing sides; this sends one request to both
    and records what each did with it.
    """

    defaults = "defaults"
    matched = "matched"
    pool = "pool"


class SegmentPolicy(StrEnum):
    """Which of the two Qdrant experiments a run is.

    Segments are Qdrant's intra-query parallelism, and the count is worth most
    of a headline: on dbpedia-openai-1m, forcing one segment moved Qdrant's
    saturating row 1,237 -> 2,584 qps and its single-query row 584 -> 353, while
    strawmANN stayed within 0.8% of itself (decisions.md).

    `equal-work`   one populated graph, so `ef` means the same on both sides,
                   which is what §8's T3 licensing needs. Needs
                   `max_segment_size` above the corpus, not just `--segments 1`
                   (findings 39). Answers: whose code is faster on the same
                   index structure.
    `as-deployed`  Qdrant's `default_segment_number: 0`, resolved to the CPU
                   count. What a user runs, and legitimately not strawmANN's
                   recall at a fixed `ef`, so compare at matched recall there.

    Two experiments, never one table. Stamped into `collection_settings()` and
    hashed into every row, so `compare.py` refuses a ratio across them as STALE.
    Unrelated to `setup.Profile.as_deployed`, which is the scheduler.
    """

    equal_work = "equal-work"
    as_deployed = "as-deployed"


class RpsSource(StrEnum):
    """Where an open-loop row's offered rate came from.

    §4's arms are a fraction of "measured saturation", and taken per engine
    that puts the two arms at two different offered loads: the error the
    fixed rates existed to avoid. `pinned` says one reference was used for
    both; `own` says this engine's own W4.
    """

    pinned = "pinned"
    own = "own"


class Direction(StrEnum):
    """Whether two instruments agree on which engine is ahead."""

    #: Both put the same engine ahead across every pair.
    same = "same"
    #: Both put the *other* engine ahead across every pair.
    opposite = "opposite"
    #: The pairs disagree among themselves. Not a verdict about either
    #: engine, and unrelated to `Gate.mixed` despite the shared word.
    mixed = "mixed"



class Feature(StrEnum):
    """A feature beyond §4's table, by the name `FEATURES` selects it with."""

    sparse = "sparse"
    tenants = "tenants"
    hybrid = "hybrid"
    multivector = "multivector"
    range = "range"
    disk = "disk"
    deletes = "deletes"
    text = "text"
    rerank = "rerank"
    sample = "sample"
    groups = "groups"
    order = "order"


class FeatureOperation(StrEnum):
    upload = "upload"
    search = "search"
    scroll = "scroll"
    delete = "delete"


class VectorSource(StrEnum):
    placeholder = "placeholder"
    corpus = "corpus"
    multivector = "multivector"


class QueryStrategy(StrEnum):
    """How bfb's config path takes its queries: the values it spells, and
    `tests`, a dataset's own filtered tests (W16)."""

    from_start = "from-start"
    random_sample = "random-sample"
    tests = "tests"


class DatasetOperation(StrEnum):
    upload = "upload"
    search = "search"


@dataclass(frozen=True)
class TextSpec:
    """What a W15 row does on bfb's config path (decisions.md, 2026-10-07)."""

    #: `upload` (the corpus, and its text index built) or `search`.
    kind: DatasetOperation
    #: BM25's `k1` and `b` the query sends, `None` for the server's 1.2 / 0.75.
    k1: float | None = None
    b: float | None = None
    #: Filter every query to one of the two parity values (`TEXT_PARITY_KEY`):
    #: half the points, the other half's statistics still counted.
    parity_filter: bool = False


@dataclass(frozen=True)
class Workload:
    """One row of §4's table."""

    id: str
    purpose: str
    args: list[str]
    #: Rows that only load data. They produce no qps and are excluded from the
    #: comparison, but their timing is the W1/W2 measurement.
    upload_only: bool = False
    #: The collection whose queries come from the dataset; `None` keeps bfb's
    #: legacy flag path, where every query is `random_dense_vector(rng, dim)`.
    #:
    #: Not a tuning knob. Uniform random vectors sit where no SIFT data lives,
    #: so their traversal is not a real query's and the recall measured on the
    #: real query set does not describe it, which made every joined
    #: recall/throughput pair unsound. `bfb search --file <yaml>` fixes it.
    query_collection: str | None = None
    #: How the config path walks the query file. `from-start` is `req_id % n`
    #: for *every element of a batch* (bfb `generators/queries.rs`
    #: `gen_dense_vector`), so a `--search-batch-size 16` row sends sixteen
    #: copies of one query per request. `random-sample` draws each element
    #: independently, which is the only way the config path yields distinct
    #: dataset queries inside one batch. W5 uses it; see `table()`.
    query_strategy: QueryStrategy = QueryStrategy.from_start
    #: A second bfb invocation run *concurrently* with this row's own. W11 is
    #: the only user: it appends while `args` searches, which is what "mixed
    #: read/write" means and what one sequential bfb process (upload, then
    #: search) never measured.
    background: list[str] | None = None
    #: W12: the payload condition every query carries, as
    #: `(field, cardinality, match_any)`. `match_any` of `None` matches one
    #: value, so the selectivity is `1/cardinality`; an integer matches any of
    #: that many drawn values.
    #:
    #: Only the config path can send a dataset query *and* a filter, which is
    #: what makes a filtered row's recall joinable at all: the flag path's
    #: queries are `random_dense_vector`, and a recall measured on the real
    #: query set does not describe uniform random vectors (see
    #: `query_collection`).
    keyword_filter: tuple[str, int, int | None] | None = None
    #: Whether a recall sweep of `query_collection` describes this row. False
    #: for W11, whose collection is being mutated while it searches: the sweep
    #: measured a different corpus and joining it would borrow a number.
    recall_joinable: bool = True
    #: Why this row gets no ratio, when that is by design rather than by a
    #: missing measurement. `compare.py` prints it in place of "recall
    #: missing", which is what W11 said for as long as it existed and which
    #: reads as a sweep someone forgot to run.
    ratio_policy: str = ""
    #: A payload index is a precondition of a filtered row, not a tuning
    #: choice: Qdrant picks its path by filter cardinality, not by whether an
    #: index exists, so without one a low-cardinality filter checks every point
    #: (a full scan wearing a filtered search's name). `compare.py` reads the
    #: index state back out of `collections.json` and refuses the row unless the
    #: engine says it built one, because the failure is an engine quietly not
    #: doing what it was asked.
    needs_payload_index: bool = False
    #: §4's open-loop arms offer "R x measured saturation", R in {0.5,0.7,0.9}.
    #: Saturation is a property of the engine, so the row carries the fraction
    #: and the runner resolves it against W4's qps in the same session. A row
    #: with a fraction and no `--rps` is unrunnable on purpose: no default rate
    #: means anything.
    rps_fraction: float | None = None
    #: One config variant per row. Plain dense rows use the flag path.
    spec: TextSpec | DatasetOperation | FeatureSpec | None = None

    @property
    def text(self) -> TextSpec | None:
        return self.spec if isinstance(self.spec, TextSpec) else None

    @property
    def dataset_tests(self) -> DatasetOperation | None:
        return self.spec if isinstance(self.spec, DatasetOperation) else None

    @property
    def feature(self) -> FeatureSpec | None:
        return self.spec if isinstance(self.spec, FeatureSpec) else None

    @property
    def query_source(self) -> str:
        if self.feature:
            if self.feature.kind == FeatureOperation.scroll:
                return "scroll"
            if self.feature.random_queries:
                return "random"
        return "dataset:" + self.query_strategy if self.query_collection else "random"


def flags(*parts: object) -> list[str]:
    return [str(p) for p in parts]


@dataclass(frozen=True)
class FeatureSpec:
    """What a feature row does on bfb's config path."""

    #: The `FEATURES` name the row belongs to.
    name: Feature
    kind: FeatureOperation
    collection: str
    #: The upload config's lines after the dense vector, indented under
    #: `collection:` (sparse vectors, fields), or a search's one request,
    #: indented under `requests:`.
    body: str
    #: Lines under `hnsw:` in place of `payload_m_config()`, or None.
    hnsw: str | None = None
    source: VectorSource = VectorSource.placeholder
    #: The dense vector's name, None for the unnamed default. A prefetch
    #: stage names the vector it searches, so a fused collection names it.
    dense_name: str | None = None
    #: The dense vector's placement, in place of the run's, or None for the
    #: run's.
    memory: str | None = None
    #: Lines under the upload's `optimizers:`, as `key: value`.
    optimizers: tuple[str, ...] = ()
    #: The upload's `full_scan_threshold` in KB, None for the run's.
    full_scan_kb: int | None = None
    #: Whether bfb draws a search's queries at random rather than from the
    #: corpus's own, so no ground truth describes them.
    random_queries: bool = False
