"""The process-wide run context `workloads` and the modules split out of it read.

Each of these was a `workloads` module global: the dataset and what derives
from it, the two policies, the session, and every knob read from the
environment at import. Three of them are rebound mid-process (`use_dataset`,
`use_segment_policy`, `use_oversampling_policy`), so a module that bound one by
name would keep the value from before. One object, read by attribute on every
use, is what lets the code live in more than one module and still see one
value.

`workloads.NAME` still answers for each of them (a module `__getattr__`), so
the readers outside the harness core did not move. A test that patches one
patches `CTX` (`harness_fixtures.workloads_patch`); `workloads` refuses a
plain `setattr` of these names, so a patch that would miss the readers fails
instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import paths
from workload_types import OversamplingPolicy, SegmentPolicy


def _find_bfb(root: Path) -> Path:
    """Locate the pinned bfb binary.

    A single hardcoded default sent the ISA sweep looking under a path that has
    not existed on this machine for weeks, and every arm failed identically with
    a message naming that path. Searching the obvious places first makes the
    common case work and leaves $BFB as the override.
    """
    if os.environ.get("BFB"):
        return Path(os.environ["BFB"])
    for cand in (root.parent / "bfb/target/release/bfb",
                 Path.home() / "Workspace/bfb/target/release/bfb",
                 Path.home() / "src/bfb/target/release/bfb"):
        if cand.exists():
            return cand
    return root.parent / "bfb/target/release/bfb"


#: Collection settings passed explicitly to every collection-creating row, so
#: both engines are asked for the same thing and the request is on record. bfb
#: forwards them into `optimizers_config`/`hnsw_config` in kilobytes; strawmann
#: accepts the same fields (inert for the thresholds — it always builds the
#: graph). Recorded in `run.json` under `collection`.
#:
#: The thresholds mean "index everything, scan nothing", and they are 10 KB
#: rather than a size chosen per tier because an absolute size stops applying at
#: the next tier up. Qdrant's own 10,000 KB default left W0 — 1M x d=4, 2 MB per
#: segment — with no HNSW graph at all, so the row that exists to isolate
#: traversal cost compared a graph against a scan; 1000 KB fixed the 1M tier and
#: the same bug returned at 100k, unindexing 27,500 of 100,000 points and
#: reading 6.05x. 10 is Qdrant's floor ("value 1 invalid, must be 10 or larger",
#: a create-time error that would fail every row on the arm) and still far under
#: any bench segment at any tier.
QDRANT_MIN_FULL_SCAN_KB = 10


class Context:
    """The run's dataset, policies, session and environment knobs.

    `reload` reads them all again, as re-importing `workloads` used to; the
    first read happens when this module is imported. `CREATE` is set by
    `workloads`, which owns the collection flags it is built from.
    """

    #: Every name `reload` binds, plus `CREATE`: the legacy `workloads.NAME`s.
    NAMES: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.CREATE = []
        self.reload()

    def reload(self) -> None:
        """Read every knob from the environment again, and reset the session."""
        self.ROOT = Path(os.environ.get("STRAWMANN_ROOT", Path(__file__).resolve().parents[2]))

        self.BFB = _find_bfb(self.ROOT)

        #: The dataset §4's table is written for, from the environment because
        #: `fullrun.py --dataset` exports it into this subprocess. Every dataset-decided
        #: parameter below (metric, width, corpus paths) derives from this name, so no
        #: row can run against one dataset's corpus at another's dimension.
        self.DATASET = os.environ.get("STRAWMANN_DATASET", "sift1m")

        #: Queries a search row issues. Far past where the latency distribution
        #: stabilises, and small enough to keep a row to seconds.
        self.QUERIES = int(os.environ.get("QUERIES", 50_000))

        #: Exact search scans the whole collection per query, so it gets its own count.
        self.EXACT_QUERIES = int(os.environ.get("EXACT_QUERIES", 2_000))

        #: The open-loop arms only. Their length is `-n / offered rate`, so they shorten
        #: as the engine speeds up — at `QUERIES` the sift1m 90% arm lasted 2.5 s, barely
        #: over `MIN_ROW_S`, and a tail percentile wants tens of seconds. 200,000 puts
        #: the arms at ~10-35 s here. Closed-loop rows keep `QUERIES`: they saturate by
        #: construction, so no chosen rate sets their length.
        self.OPEN_LOOP_QUERIES = int(os.environ.get("OPEN_LOOP_QUERIES", 200_000))

        #: W12 only, and no longer cut. The 5,000 this held was there because an engine
        #: with its payload index suppressed scans every point per query, so the full
        #: set did not terminate in reasonable time. Nothing suppresses it since
        #: 2026-09-03: `--skip-field-indices` is gone from both halves of the row and
        #: both engines score the matching set from the index, so the reason for the cut
        #: went with it while the cut stayed.
        #:
        #: What it cost was a row too short to be a measurement. At 5,000 the filtered
        #: row came in under `MIN_ROW_S`, so `--min-duration` scaled it -- and the
        #: factor it settled on *straddled* the threshold: 4x on strawmANN for 2.10 s
        #: against 2x on Qdrant for 1.96 s, which is still short and was published
        #: saying so. Measured at 9,512 and 5,105 qps, the full count puts the row at
        #: 5.3 s and 9.8 s and needs no scaling at all; a row that never scales cannot
        #: straddle, which is a stronger guarantee than `--n-pin` freezing whichever
        #: side of 2 s the first pass happened to land on.
        self.FILTERED_QUERIES = int(os.environ.get("FILTERED_QUERIES", self.QUERIES))

        #: Points §4's table asks each loading row to upload. A *request*: the corpus
        #: is the ceiling, and `upload_n()` applies it.
        self.UPLOAD_N = int(os.environ.get("UPLOAD_N", 1_000_000))

        #: W11 only. The write volume is a *fraction* of the collection — a fifth
        #: arriving during the search is the experiment — so a smoke run at reduced
        #: `UPLOAD_N` must scale it. 200k writes into a 50k collection is a far heavier
        #: workload, not a smaller W11: the pending tail dwarfs the graph.
        self.W11_N = int(os.environ.get("W11_N", 200_000))

        #: How long each mixed row spreads its append over, in seconds.
        #:
        #: Unthrottled, bfb lands the whole append in the first few percent of the
        #: search: measured 0.09 s of writing against a 14.5 s search on strawmANN (1%
        #: overlap) and 1.0 s against 19.0 s on Qdrant (5%). Both rows then reported
        #: "the writer covered under 90% of either search", and what they measured was
        #: the rebuild the append provoked rather than a concurrent write -- which is
        #: not what a row called "search bench2 while N synthetic points append" says
        #: it is. The volumes are the experiment (W11 above `rebuild_ratio`, W11-steady
        #: deliberately below it) so the throttle changes *when* the writes land, never
        #: how many.
        #:
        #: One span per row, taken from the slower engine's measured search on sift1m
        #: plus margin: W11-steady ran 19.0 s and W11 51.3 s. Fixed, and so is the
        #: write rate they make at a given corpus size (1,900 and 3,300 points/s at
        #: 1M): the rate is what the row measures. A corpus whose searches run longer
        #: gets a shorter search (`W11_STEADY_QUERIES`, `W11_QUERIES`), not a longer
        #: append, and the row is measured over the append alone. Reading the span
        #: back off the previous search, as 0a3de76 did, set the rate from a search
        #: the rate itself had set: 2,000 points/s on 0924, 200 on 0925, and about
        #: 1,100 next (decisions, 2026-09-25).
        self.W11_STEADY_SPAN_S = float(os.environ.get("W11_STEADY_SPAN_S", 25.0))

        self.W11_SPAN_S = float(os.environ.get("W11_SPAN_S", 60.0))

        #: Each mixed row's search runs until its append has ended and then
        #: `W11_SEARCH_MARGIN` of the append's span more, and never past
        #: `W11_MAX_SEARCH_S`; the row counts only the searches inside the append
        #: (`write_window_qps`). Until 2026-10-06 it was a query count sized from the
        #: previous pair's rate, which cannot follow an engine that speeds up between
        #: pairs: strawmANN's sift1m W11 ran at 2.25x 0930's rate on 1006 and its
        #: search covered 52% of the append (findings 3). `W11_SEARCH_N` is a count no
        #: search reaches inside the bound, so the clock always ends it
        #: (`run_search_until`).
        self.W11_SEARCH_MARGIN = float(os.environ.get("W11_SEARCH_MARGIN", 0.25))

        self.W11_MAX_SEARCH_S = float(os.environ.get("W11_MAX_SEARCH_S", 240.0))

        self.W11_SEARCH_N = int(os.environ.get("W11_SEARCH_N", 100_000_000))

        #: W12's keyword cardinality, and with it the selectivity of one value.
        #:
        #: docs/workloads.md W12 point 2 asks for two grades, 10% and 1% of the
        #: collection, as separate rows -- "an engine that picks well at one
        #: selectivity and badly at the other reports a single figure that is true of
        #: neither", and Qdrant's dispatch turns on exactly that threshold.
        #:
        #: The spec writes the condition as an integer `tag` in 0-99. The load
        #: generator cannot express that: its integer filter is
        #: `tag >= random(0..range)`, whose selectivity is uniform in [0,1] *per query*
        #: rather than fixed, so a row built on it measures a different regime on every
        #: request. Its keyword filter can -- with `-k V` each of V values covers about
        #: `1/V` of the points -- so the grades are keyword conditions and the spec's
        #: substance (two fixed grades, ground truth per condition, a `min(k, |M|)`
        #: denominator) is met by a different mechanism.
        #:
        #: It was 1000, which is a 0.1% grade, and only one of them.
        self.W12_KEYWORDS = int(os.environ.get("W12_KEYWORDS", 100))

        #: How many of `W12_KEYWORDS` the wide grade accepts.
        #:
        #: The row and its sweep arrive at slightly different selectivities here, and
        #: both figures are right about different things. bfb draws the values *with
        #: replacement* per query, so the row's ten draws over a hundred values cover
        #: `100 * (1 - (1 - 1/100)^10)` = 9.56% on average. `recall.py`'s sweep fixes a
        #: list of ten *distinct* keywords, which is 10% — measured at 20,023 of
        #: 200,000, against 2,010 for the narrow grade.
        #:
        #: Half a percentage point of selectivity apart, which is inside the
        #: distribution-level caveat the rows already carry and does not reach the
        #: recall: `min(k, |M|)` is `k` on both sides at 10 against 20,023. What the
        #: page reports is the measured `n_matching`, never this arithmetic.
        self.W12_MATCH_ANY = int(os.environ.get("W12_MATCH_ANY", 10))

        #: W12's collection, sized independently of `UPLOAD_N` because the filtered
        #: row's cost is cardinality against corpus size. Here rather than a literal in
        #: `table()` so `required_capacity` can see it — as a literal it did not, and a
        #: smoke run advertised 70,000 and hit the engine's own capacity refusal.
        self.W12_N = int(os.environ.get("W12_N", 200_000))

        #: bfb opens roughly `threads x connections` sockets. `-t 16 -c 8` wants ~128;
        #: a server with fewer closes the excess *before* the HTTP/2 preface, so the
        #: client reports only `transport error` with no status. W4 lost an entire run
        #: to that.
        self.W4_CONNS = int(os.environ.get("W4_CONNS", 2))

        #: W4's client: enough requests in flight to fill every server core on both
        #: engines, each of which serves one request on one thread. W5, the quantized
        #: rows and W12 ran at bfb's default of two until 2026-10-06, so they measured
        #: two cores of either engine; a recall ladder takes its row's client, since
        #: the rung is the row's reproduction check. The stamp's `client` holds it.
        self.SATURATING_CLIENT = ("-p", 64, "-t", 16, "-c", self.W4_CONNS)

        #: W9's client concurrency, eight by default. The override exists because at
        #: `-p 1` the row is falsifiable: no engine can share a scan between queries, so
        #: one above `aggregate_bandwidth / corpus_bytes` (119 qps on dbpedia-100K here)
        #: is not scanning the corpus (validation 13).
        self.W9_PARALLEL = int(os.environ.get("W9_PARALLEL", 8))

        #: bfb's per-request `--timeout`, in seconds. docs/workloads.md §2 quotes it.
        self.BFB_TIMEOUT_S = int(os.environ.get("BFB_TIMEOUT_S", 60))

        #: `--session`, for the rows measured by this invocation. Module-level because
        #: it is a property of the process, not of any one row, and threading it
        #: through `run_one` to `Result` would put it in eight signatures that have no
        #: other use for it.
        self.SESSION: str = ""

        #: Which experiment this run is. `equal-work` is the default because it is
        #: what §8's comparative licensing needs; `as-deployed` is the one a reader
        #: asks about and the one no ratio at equal `ef` is available for.
        #: Read from the environment so a `workloads.py` subprocess inherits what
        #: `fullrun.py` bound, exactly as the segment policy does.
        self.OVERSAMPLING_POLICY = OversamplingPolicy(
            os.environ.get("OVERSAMPLING_POLICY", OversamplingPolicy.defaults))

        self.SEGMENT_POLICY = SegmentPolicy(os.environ.get("SEGMENT_POLICY",
                                                           SegmentPolicy.equal_work))

        self.INDEXING_THRESHOLD_KB = int(os.environ.get("INDEXING_THRESHOLD_KB", 1))

        self.FULL_SCAN_THRESHOLD_KB = max(QDRANT_MIN_FULL_SCAN_KB,
                                          int(os.environ.get("FULL_SCAN_THRESHOLD_KB",
                                                             QDRANT_MIN_FULL_SCAN_KB)))

        #: W12's collection takes Qdrant's shipped full-scan threshold instead. Qdrant
        #: decides between scanning a filter's matches and walking the graph by the
        #: filter's cardinality against this threshold (`read_view/dispatch.rs`), and
        #: at 10 KB that is 5 points at d=512: every W12 filter walked the graph, which
        #: is not how Qdrant ships, while strawmANN's plan ignores the setting. bench12
        #: is far above 10,000 KB at every tier, so its graph is built all the same.
        self.W12_FULL_SCAN_THRESHOLD_KB = int(os.environ.get("W12_FULL_SCAN_THRESHOLD_KB", 10_000))

        #: And W12's searches let Qdrant use ACORN, which it ships per request and off
        #: by default (`acorn.enable`, `max_selectivity` 0.4). strawmANN's plan takes
        #: its ACORN-1 two-hop walk on its own, so without the flag sel10 compared one
        #: engine with ACORN against the other without it: recall 0.77 to 0.87 against
        #: 0.94 to 0.99 at `ef` 32. strawmANN skips the field.
        self.W12_ACORN = os.environ.get("W12_ACORN", "1") != "0"

        self.W12_SEARCH_FLAGS = ("--acorn",) if self.W12_ACORN else ()

        #: bfb's own default for `--on-disk-payload` is `true` (`args/mod.rs`); it is
        #: passed rather than defaulted so the row carries it, per docs/workloads.md §2.
        #: `false`, because spec §2 lists "no on-disk payload (`--on-disk-payload
        #: false`)" as one of the documented semantic gaps: the harness passed `true`
        #: for weeks against a spec that said the opposite, and the stamp carried it.
        self.ON_DISK_PAYLOAD = os.environ.get("ON_DISK_PAYLOAD", "false")

        #: Qdrant's `hnsw_config.payload_m`, the M of the links each engine adds per
        #: indexed payload value held by enough points (Qdrant's payload blocks,
        #: strawmANN's `index/payload_links.zig`). None sends nothing, and both
        #: engines take `m`, which is how Qdrant ships; 0 builds no block on either,
        #: which is the arm that says what the blocks are worth. Stamped only when
        #: set, so no run that leaves it alone moves.
        self.PAYLOAD_M = int(v) if (v := os.environ.get("PAYLOAD_M")) else None

        #: How long `finish_qdrant_index` waits for the one build, and how often it asks.
        self.INDEX_FINISH_TIMEOUT_S = float(os.environ.get("INDEX_FINISH_TIMEOUT_S", 6 * 3600))

        #: The metric every collection is created with, derived from `DATASET` because a
        #: literal is right for exactly one corpus.
        #:
        #: bfb defaults to `Cosine` and nothing overrode it, so every collection was
        #: cosine while the ground truth, `recall.py` and the differ were all euclid.
        #: Recall survived at ~0.99 (on SIFT the neighbour sets largely coincide) so
        #: nothing looked wrong; MRDE read 0.996 against a true 0.001, comparing a
        #: cosine similarity in [0,1] to a euclid distance around 300.
        self.METRIC = os.environ.get("METRIC", paths.metric(self.DATASET).capitalize())

        #: The vector width every corpus-loading row sends as `-d`. From the descriptor
        #: for the same reason: bfb is told the dimension rather than reading it, so a
        #: stale one uploads a corpus at the wrong width and still indexes it.
        self.DIM = paths.dim(self.DATASET)

        #: The features whose rows `table()` appends, by name (`FEATURE_TABLES`),
        #: comma-separated. Empty by default, so no corpus's table, stamp or night
        #: moves until a run asks for one.
        self.FEATURES = tuple(f.strip() for f in os.environ.get("FEATURES", "").split(",")
                              if f.strip())

        #: Points a feature collection holds. Generated by bfb, not the corpus's, so
        #: no ground truth describes them; capped at the corpus's own upload so the
        #: server's preallocated capacity (`required_capacity`) never binds on one.
        self.FEATURE_N = int(os.environ.get("FEATURE_N", 100_000))

        #: §7.1: a warm-up pass before every measured search row, its output
        #: discarded. Connections, page cache and the engine's own caches are cold on
        #: the first requests, and `qps = n / duration` charged that ramp to the row.
        self.WARMUP_N = int(os.environ.get("WARMUP_N", 2_000))

        #: Retries before a contaminated row is published contaminated. The load that
        #: reaches a row is a burst rather than a standing process (the gate refuses
        #: those up front), and a burst can outlast one row — one retry was not enough
        #: on. The asymmetry is stark: a retry costs that row's wall clock,
        #: and not retrying costs the run, since one contaminated row refuses the whole
        #: document.
        self.CONTAMINATED_RETRIES = int(os.environ.get("CONTAMINATED_RETRIES", 3))

        #: How many times a §7.1 gate that fails *only* on quiescence is taken again.
        #: The static checks — governor, boost, SMT, THP, NUMA — describe the machine
        #: and do not change while a run waits; quiescence describes the moment, and a
        #: moment is exactly the thing worth sampling twice.
        self.GATE_RETRIES = int(os.environ.get("GATE_RETRIES", 5))


CTX = Context()
Context.NAMES = tuple(n for n in vars(CTX) if n.isupper())


def corpus() -> Path:
    """The converted base, resolved on call so `--data-dir` reaches it.

    A module constant would be bound at import, which is before the flag is
    parsed, so every row would keep naming the default root.
    """
    return paths.dataset(CTX.DATASET)[0]


def corpus_queries() -> Path:
    """§4.2's held-out queries, in the same `fbin` the fp64 oracle read.

    The ground truth is keyed to this file's checksum, so a search row that
    uses it and a recall sweep that uses it are talking about the same queries.
    """
    return paths.dataset(CTX.DATASET)[1]


def corpus_rows() -> int | None:
    """Rows the converted corpus actually holds, from its own fbin header.

    Not the descriptor's `n`, which is the size of the dataset upstream
    publishes: `dbpedia-openai-1m` declares 1,000,000 and its `base.fbin` holds
    990,000, because §4.2's query split is held out of the base. The difference
    is not cosmetic — bfb is *told* how many points to upload and slices the
    mmap unchecked (`fbin_reader.rs`), so asking for more than the file holds
    is a read past the end and a panic on the batch that crosses it.

    Resolved on call, so `--data-dir` reaches it. `None` when the corpus is not
    there: `workloads.py list` and every test that builds the table without a
    dataset on disk must still work, and a missing file is the preflight's
    error to report, not this function's.
    """
    if paths.is_text(CTX.DATASET):
        # A text corpus is uploaded whole from its `bfb/` layout, one point per
        # document; the descriptor's `n` is that count (`convert-beir` and
        # `synthesize-text` check it).
        return paths.text_n(CTX.DATASET)
    try:
        with open(corpus(), "rb") as f:
            head = f.read(8)
        return int.from_bytes(head[0:4], "little") if len(head) == 8 else None
    except OSError:
        return None


def upload_n() -> int:
    """`UPLOAD_N`, capped at what the corpus holds.

    SIFT1M holds exactly 1,000,000 rows, so this was invisible for as long as
    there was one dataset — the constant and the corpus agreed by coincidence,
    and the comment on W11 below states the coincidence as a fact ("`sift1m.fbin`
    holds exactly UPLOAD_N rows"). Every other corpus is smaller, so `--dataset`
    turned that coincidence into a panic on the first loading row.

    Capping rather than refusing: a row that uploads the whole corpus is the
    row §4 describes, and 100,000 points is what "load the corpus" means for a
    100,000-point dataset. `run.json` records what was actually uploaded.
    """
    rows = corpus_rows()
    return min(CTX.UPLOAD_N, rows) if rows else CTX.UPLOAD_N


def w12_n() -> int:
    """`W12_N`, capped the same way: W12 loads its 200k from the corpus too."""
    rows = corpus_rows()
    return min(CTX.W12_N, rows) if rows else CTX.W12_N
