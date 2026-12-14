//! §3, the data model, and the in-memory collection.
//!
//!   "**Collection**: name → one dense vector space. Named vectors: support the
//!    empty-name default plus N named spaces (bfb's `--vectors-per-point` > 1
//!    needs this), but optimise the single-space case.
//!    **Vector storage**: one contiguous, aligned array per space.
//!    **Deletes**: tombstone bitmap only, no compaction."
//!
//! §6.4 fixes the layout constants this file implements in memory and
//! `storage.zig` persists:
//!
//!   "**Row stride is padded to 64 B** so no vector straddles a cache line
//!    boundary it doesn't need to. For `d=768` fp32 stride is already 3072; for
//!    odd dims the padding is real and the padding bytes are zeroed (so they
//!    contribute nothing to dot/L2)."
//!
//! That last parenthesis is load-bearing and easy to lose: the kernels in
//! `dist/` read whole rows, so non-zero padding would contribute garbage to
//! every score. `addVector` zeroes it explicitly rather than relying on the
//! arena being fresh, because an update-in-place (§2's `--max-id`) writes over
//! a row that already holds another point's data.

const std = @import("std");
const dist = @import("../dist/dist.zig");
const ids = @import("ids.zig");
const storage = @import("storage.zig");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const build_hnsw = @import("../index/build.zig");
const build_options = @import("build_options");
const scroll_state = @import("scroll_state.zig");
const quantized = @import("quantized.zig");
const quant_mod = @import("../quant/quant.zig");
const lock = @import("../lock.zig");
const payload_mod = @import("payload.zig");
const sparse_mod = @import("sparse.zig");
const multi_mod = @import("multivector.zig");
const text_mod = @import("../text/text.zig");
const tu = @import("../testing_util.zig");
const vector_space = @import("vector_space.zig");
const index_build = @import("index_build.zig");
const exact_scan = @import("exact_scan.zig");

pub const row_align = vector_space.row_align;
pub const strideFor = vector_space.strideFor;
pub const VectorSpace = vector_space.VectorSpace;
pub const Probe = vector_space.Probe;
pub const scoreStored = vector_space.scoreStored;
const scoreStoredRaw = vector_space.scoreStoredRaw;
pub const scorerFor = vector_space.scorerFor;
const CodeScorer = vector_space.CodeScorer;
pub const reclaimRetired = index_build.reclaimRetired;
const destroyStore = index_build.destroyStore;
pub const mapGraph = index_build.mapGraph;
pub const BuildMode = index_build.BuildMode;
pub const buildIndex = index_build.buildIndex;
pub const fullScanThresholdPoints = index_build.fullScanThresholdPoints;
const logGraphQuality = index_build.logGraphQuality;
pub const rebuild_ratio = index_build.rebuild_ratio;
pub const needsRebuild = index_build.needsRebuild;
pub const vacuumDue = index_build.vacuumDue;
pub const invalidateIndex = index_build.invalidateIndex;
pub const drain_chunk = index_build.drain_chunk;
pub const drainTail = index_build.drainTail;
const drainChunk = index_build.drainChunk;
const liveInsert = index_build.liveInsert;
pub const bruteForceRange = exact_scan.bruteForceRange;
pub const bruteForceRangeFiltered = exact_scan.bruteForceRangeFiltered;
pub const max_gather = exact_scan.max_gather;
pub const probeScratchStride = exact_scan.probeScratchStride;
pub const bruteForceRangeMulti = exact_scan.bruteForceRangeMulti;
pub const searchSelected = exact_scan.searchSelected;
pub const bruteForce = exact_scan.bruteForce;
pub const exact_scan_cap = exact_scan.exact_scan_cap;
pub const exact_scan_large_bytes = exact_scan.exact_scan_large_bytes;
pub const ScanGate = exact_scan.ScanGate;
pub const exactScanCapped = exact_scan.exactScanCapped;
const acquireScanSlot = exact_scan.acquireScanSlot;
const releaseScanSlot = exact_scan.releaseScanSlot;
pub const exact_gather_window_ns = exact_scan.exact_gather_window_ns;
pub const ExactGather = exact_scan.ExactGather;
/// The process-wide gather (`exact_scan.exact_gather`), a `var` an alias
/// cannot copy.
pub const exact_gather = &exact_scan.exact_gather;

pub const Metric = dist.Metric;
pub const ExternalId = ids.ExternalId;
pub const Candidate = heap.Candidate;

/// Qdrant's `DEFAULT_FULL_SCAN_THRESHOLD` (`lib/segment/src/types.rs`,
/// VERIFIED at v1.19.0), in KB.
pub const default_full_scan_threshold_kb: usize = 10_000;

/// The largest dimension a non-fp32 collection accepts.
///
/// A query has to be converted into the collection's storage type once per
/// search, and §6.3 forbids allocating on the query path, so that conversion
/// lands in a fixed stack buffer. This is its size, in elements. fp32
/// collections are unaffected: they convert nothing.
///
/// A cap rather than a heap buffer because the alternative is a per-worker
/// allocation threaded through every search entry point for a case no dataset
/// in §4.2 reaches: the headline tier is d=1536.
pub const max_converted_dim = 16384;

/// §2: "**`optimizer_status` must be present and `Ok`** in `CollectionInfo`,
/// and `points_count` / `indexed_vectors_count` should be truthful."
/// No `toProto` here. It returned bare 1/2/3 while `proto/messages.zig` defined
/// `CollectionStatus` with exactly those names and values, two spellings of one
/// wire enum in two files with nothing tying them together. The mapping now
/// lives at the API boundary (`api/collections.zig` `collectionStatus`), which is the layer
/// that may name both types: nothing under `core/` depends on `proto/`.
pub const Status = enum {
    green,
    yellow,
    red,
};

/// §2: "We can accept upserts into a flat unindexed buffer, report `Yellow`,
/// run a fully parallel bulk HNSW build, then flip to `Green`."
pub const IndexState = enum(u8) {
    /// No *fresh* graph, and the collection is Yellow. `indexed_vectors_count`
    /// is what the graph searches traverse still covers: 0 when there is none,
    /// its count when there is. `graph` may still be non-null here, when `invalidateIndex`
    /// stepped aside from a published graph for a rebuild, and searches keep
    /// traversing it (`choosePath`): it is still correct for the rows it
    /// covers, only behind on the tail, which `scanPendingTail` serves. Before
    /// this state brute-forced, and W11 spent its whole row in it
    /// (findings 25).
    absent,
    /// A build is running. Yellow; searches traverse the previous graph if
    /// there is one, brute force if there is not.
    building,
    /// Graph published and current to within `rebuild_ratio`. Green.
    ready,
};

pub const Config = struct {
    dim: usize,
    metric: Metric,
    /// What vectors are stored as. §5.4's working-set argument without a
    /// codebook: f16 halves the arena, u8 quarters it. Qdrant's
    /// `VectorParams.datatype`, with Qdrant's semantics (`dist/datatype.zig`).
    datatype: dist.Datatype = .float32,
    capacity: usize,
    /// §6.5 / §12: `hnsw_config { m, ef_construct, full_scan_threshold }`.
    hnsw_m: usize = 16,
    hnsw_ef_construct: usize = 100,
    /// The dense space's name: empty for the unnamed default, or the one
    /// name of a single-entry `params_map`. Borrowed until `init` copies it.
    dense_name: []const u8 = "",
    /// A named sparse space beside the dense one (`core/sparse.zig`), and its
    /// modifier. Borrowed until `init` copies it into the space.
    sparse_name: ?[]const u8 = null,
    sparse_modifier: sparse_mod.Modifier = .none,
    /// Qdrant's `multivector_config` (comparator MaxSim): the dense space
    /// holds sets of `dim`-float sub-vectors (`core/multivector.zig`), scored
    /// by MaxSim. The arena row holds a point's first sub-vector.
    multivector: bool = false,
    /// Qdrant's `HnswConfigDiff.payload_m`: M of the payload-block links
    /// (`buildPayloadLinks`). Null means `hnsw_m`, 0 builds none.
    hnsw_payload_m: ?usize = null,
    /// Qdrant's `HnswConfigDiff.full_scan_threshold`, in kilobytes of vector
    /// storage: below it Qdrant 1.19 answers unfiltered queries with a plain
    /// scan instead of the graph. Applied at the API layer
    /// (`api/plan.zig` `fullScanPreferred`), where the request that could have
    /// asked for `exact` is; the in-process search entry points ignore it so
    /// a unit test of the graph on a small collection tests the graph.
    hnsw_full_scan_threshold_kb: usize = default_full_scan_threshold_kb,
    /// §8.7: "**Seeded RNG** for HNSW level assignment, with the seed recorded
    /// in `meta.json`."
    seed: u64 = 0x57ea3111,
    /// Where the vector arena's bytes live: Qdrant's `VectorParams.memory`,
    /// with Qdrant's three values and Qdrant's resolution order
    /// (`storage.Placement`).
    ///
    /// `pinned` needs no file and is the default. The other two are a mapping
    /// of `<dir>/<name>.vectors.bin`, so `dir` must be set for them; the API
    /// layer refuses the combination rather than silently downgrading, because
    /// a request for `cold` that quietly ran `pinned` would publish a
    /// cold-cache number taken on a warm cache.
    placement: storage.Placement = .pinned,
    /// Where the graph's links live (`mapGraph`): Qdrant's
    /// `HnswConfig.memory`. A mapped placement maps an unnamed file in `dir`.
    graph_placement: storage.Placement = .pinned,
    /// Qdrant's vacuum (`OptimizersConfigDiff.deleted_threshold` and
    /// `vacuum_min_vector_number`, with Qdrant's defaults): rebuild once this
    /// fraction of a graph of at least that many points has been deleted, and
    /// leave the deleted points out of it (`vacuumDue`).
    deleted_threshold: f64 = 0.2,
    vacuum_min_vector_number: usize = 1000,
    /// Where quantized codes live (`quantized.codesPlacement`): Qdrant's
    /// quantization `memory`. A mapped placement maps an unnamed file in `dir`.
    codes_placement: storage.Placement = .pinned,
    /// Where a mapped arena's file goes, as `<dir>/<name>.vectors.bin`.
    /// Ignored when `placement` is `pinned`.
    ///
    /// Borrowed, not owned: `Collection` stores this whole `Config`, so the
    /// slice must outlive the collection. The server passes `argv`, which
    /// outlives everything.
    ///
    /// Note this is *not* `persist`'s layout, which is one directory per
    /// collection containing a bare `vectors.bin`. A live arena is one file per
    /// collection in a shared directory, because the server holds many
    /// collections at once and a snapshot holds one. `persist.load` refuses a
    /// mapped placement rather than pretending the two agree.
    dir: ?[]const u8 = null,
    /// §5.5, back the vector arena with 2 MiB pages.
    ///
    /// Declared rather than ambient: §7.1 requires the environment be stated,
    /// and an env var read deep inside the allocator would be exactly the
    /// hidden variable that makes two result rows incomparable. It is a knob so
    /// the two arms of an A/B can run on one binary against one dataset -
    /// comparing separately-built servers confounds page size with everything
    /// else that differed.
    huge_pages: bool = true,
};

/// `Collection.overwrite_log`: the rows, and whether a build is between its
/// first arena read and its publish, which is when they are recorded.
pub const OverwriteLog = struct {
    rows: std.bit_set.Dynamic,
    active: bool = false,

    /// Record `offset` if a build is reading the arena.
    fn note(self: *OverwriteLog, offset: u32) void {
        if (self.active) self.rows.set(offset);
    }

    /// Stop recording and forget what was recorded.
    pub fn close(self: *OverwriteLog) void {
        self.active = false;
        self.rows.unsetAll();
    }
};

pub const Error = error{
    DimensionMismatch,
    CapacityExceeded,
    MapFull,
    OutOfMemory,
    /// A payload blob past `payload.max_blob`, or malformed map entries.
    PayloadRejected,
    /// `CreateFieldIndex` on a field already indexed as another type.
    IndexKindMismatch,
    /// A non-fp32 datatype at a dimension whose converted query would not fit
    /// the fixed stack buffer the query path uses (§6.3 forbids allocating
    /// there). fp32 collections are never affected.
    DimensionTooLargeForDatatype,
    /// A `cached` or `cold` placement with nowhere to put the file. Refused
    /// rather than downgraded to `pinned`: silently serving a cold-placement
    /// request from pinned memory would publish a page-fault result measured
    /// on memory that never faults.
    PlacementNeedsDirectory,
    /// The arena file could not be created or mapped, so the requested
    /// placement is not available on this host. Same argument as above for why
    /// this is an error and not a fallback.
    PlacementUnavailable,
};

/// The seqlock that lets a search read a row without the write lock once
/// rows can be overwritten in place.
pub const RowVersions = struct {
    /// Per-row write counter, odd while that row is being overwritten.
    ///
    /// Only consulted once `in_place` is set, so an append-only collection
    /// never touches this array and never pays a cache line for it.
    rows: []std.atomic.Value(u32) = &.{},
    /// Whether any row has ever been overwritten in place.
    ///
    /// A search reads rows without the write lock, which is safe for as long
    /// as rows are written once and then published: `count()` orders the
    /// contents. An *update* breaks that, because the row is already visible.
    /// This flag is what tells readers to start checking, and it is set (and
    /// drained for) before the first such write rather than after it.
    in_place: std.atomic.Value(bool) = .init(false),

    /// Row `row`'s version once no overwrite of it is in flight (even). A
    /// reader reads the row after this and keeps what it read only if `is`
    /// still holds.
    pub inline fn settled(self: *const RowVersions, row: u32) u32 {
        while (true) {
            const v = self.rows[row].load(.acquire);
            if (v & 1 == 0) return v;
            std.atomic.spinLoopHint();
        }
    }

    pub inline fn is(self: *const RowVersions, row: u32, v: u32) bool {
        return self.rows[row].load(.acquire) == v;
    }

    /// `reader.read()` over the rows in the tuple `rows`, consistent: read
    /// directly while rows are write-once (`in_place` loaded with `order`),
    /// else retried until no row moved under it. A retry costs one more
    /// read, which is cheaper than a lock held across every one.
    pub inline fn readConsistent(
        self: *const RowVersions,
        comptime order: std.builtin.AtomicOrder,
        rows: anytype,
        reader: anytype,
    ) @TypeOf(reader.read()) {
        if (!self.in_place.load(order)) return reader.read();
        while (true) {
            var v: [rows.len]u32 = undefined;
            inline for (rows, 0..) |row, i| v[i] = self.settled(row);
            const out = reader.read();
            var same = true;
            inline for (rows, 0..) |row, i| same = same and self.is(row, v[i]);
            if (same) return out;
        }
    }
};

/// An in-memory collection. §6.4 persistence lives in `persist.zig`.
pub const Collection = struct {
    alloc: std.mem.Allocator,
    name: []u8,
    config: Config,

    space: VectorSpace,
    id_space: ids.IdSpace,

    /// §3: "**Deletes**: tombstone bitmap only, no compaction."
    deleted: std.bit_set.Dynamic,
    deleted_count: usize = 0,

    /// §3: "**Payload**: opaque, append-only blob per point", and M7's
    /// keyword index. Written under `write_lock` like the arena; read
    /// lock-free like the arena (`payload.zig`).
    payload: payload_mod.Store,
    /// The named sparse space, when the collection declared one.
    sparse: ?sparse_mod.Space = null,
    /// The sub-vectors, when `config.multivector`.
    multi: ?multi_mod.Store = null,

    /// Monotonic operation counter, returned as `UpdateResult.operation_id`.
    operation_id: u64 = 0,

    /// §6.5, the HNSW graph, built in bulk once ingest stops.
    graph: ?*hnsw.Graph = null,
    /// `graph.?.count`, published atomically alongside `graph` (0 when there
    /// is no graph: a graph is only ever built over a non-empty collection).
    ///
    /// For the readers that need the number and not the graph: `needsRebuild`
    /// runs on the upsert handler's thread *without* `SearchGuard`, and it
    /// used to dereference `graph` for `count`, which a concurrent rebuild
    /// could retire and `reclaimRetired` free between the load and the
    /// read. A scalar that travels with the pointer needs no guard.
    ///
    /// Also what `indexed_vectors_count` reports: below `count()` while a
    /// build is pending.
    graph_count: std.atomic.Value(usize) = .init(0),
    /// Guards `graph` publication. A search reads it with acquire ordering, so
    /// a graph is either fully built and visible or not visible at all; there
    /// is no window in which a search can traverse a half-built graph.
    index_state: std.atomic.Value(IndexState) = .init(.absent),
    /// Guards every mutation of the collection: the id space, the arena, the
    /// tombstone bitmap and the counters.
    ///
    /// §6.3 forbids allocation on the *query* path and §6's diagram marks
    /// storage "immutable during search", but nothing makes ingest single-
    /// threaded: the worker pool pulls Upsert RPCs from one queue onto N
    /// threads, so two concurrent upserts to the same collection both read
    /// `id_space.next`, both claim the same offset, and one vector is silently
    /// overwritten while an external id resolves to a stranger's row. The
    /// counters race the same way, which can lose the increment that keeps
    /// `IdMap.getOrInsert` from probing forever.
    ///
    /// Search does not take this lock. It reads a graph published with release
    /// ordering and an arena whose rows are only ever appended, so the cost
    /// falls entirely on ingest, which §2's Yellow→Green flow already
    /// separates from querying. The one read path that does take it is
    /// `scrollOrder`, deliberately, to build the id order once per mutation
    /// epoch without racing a publish.
    write_lock: lock.Mutex = .{},

    /// §6.7, quantized codes, when a mode is configured. `null` until the
    /// first build on a quantized collection.
    ///
    /// A pointer, published atomically, rather than the `Store` by value it
    /// used to be. `Store` is a tagged union several words wide, and
    /// the build assigned it whole while `searchQuantized` read it whole from
    /// another thread with no lock between them, so a reader could observe
    /// the new tag with the old payload (or half of each): a `.scalar` tag
    /// over a `.binary` codes slice, dereferenced as scalar codes. A pointer
    /// swap is one word, and the store behind it is immutable once published
    /// and retired-not-freed on replacement, exactly like `graph`.
    quant: std.atomic.Value(?*quantized.Store) = .init(null),
    /// The mode requested at collection creation, applied after the bulk
    /// build. Kept separate from `quant` so that "configured" and "built" are
    /// distinguishable, a collection that asked for binary but has not been
    /// indexed yet must not silently search fp32 while claiming otherwise.
    quant_mode: quant_mod.Mode = .none,
    /// `ScalarQuantization.quantile`, the central fraction of the component
    /// distribution the SQ8 range covers. Only `.scalar` reads it. The API
    /// layer sets it from the request (absent there means Qdrant's 1.0, plain
    /// min/max); in-process callers get bfb's 0.99, which is what every
    /// measured row used.
    quant_quantile: f32 = quant_mod.scalar.default_quantile,

    /// Graphs and quantized stores replaced by a rebuild, kept alive until no
    /// search can still be holding one.
    ///
    /// A rebuild cannot free the artefacts it replaces. A search reads
    /// `index_state` with acquire ordering and *then* dereferences `graph`, so
    /// a rebuild that freed the old graph in between would pull it out from
    /// under a traversal already in progress, a use-after-free reachable by
    /// W11 ("mixed read/write"), which is a workload the spec explicitly runs.
    ///
    /// Retired entries are freed by `reclaimRetired`, from the build thread
    /// after the next publish, once `active_searches` reads zero; whatever is
    /// still here at `deinit` is freed there, when no searches can be running.
    /// The builder live insertion runs through, made on first use and kept.
    ///
    /// One per collection rather than one per worker, because every live insert
    /// happens under `write_lock`: there is exactly one writer, so the builder
    /// runs unsynchronised exactly as the serial build does. Null until a point
    /// is appended to a collection that already has a published graph, which on
    /// most collections is never.
    live_builder: ?build_hnsw.Builder = null,

    retired_graphs: std.ArrayList(*hnsw.Graph) = .empty,
    retired_quant: std.ArrayList(*quantized.Store) = .empty,
    /// Searches currently inside `search` or `searchQuantized`.
    ///
    /// The reclamation rule in one sentence: a search increments this *before*
    /// reading `graph` or `quant`, so once the counter reaches zero after a
    /// replacement has been published, every search that could still be
    /// holding the old pointer has finished and it can be freed.
    ///
    /// This is quiescent-state reclamation with a single counter rather than
    /// epochs or hazard pointers. It is enough here because there is exactly
    /// one writer (the build thread), replacements are rare, and the readers
    /// are short: the longest is W9's exact scan at ~28 ms.
    active_searches: std.atomic.Value(usize) = .init(0),
    /// The searches among `active_searches` that began before
    /// `versions.in_place` was set (`SearchGuard.before_in_place`).
    searches_before_in_place: std.atomic.Value(usize) = .init(0),
    /// Requests currently holding a pointer to this collection.
    ///
    /// One level up from `active_searches`, which protects a *graph* from
    /// being freed under a traversal. This protects the *collection* from
    /// being freed under a request: `Delete` runs on a worker thread like
    /// every other RPC, so a search and a drop can overlap, and the drop used
    /// to free the arena the search was reading. Held for the whole handler,
    /// not just the search, because an upsert or a scroll dereferences the
    /// same pointer.
    users: std.atomic.Value(usize) = .init(0),
    /// Set by `Engine.drop` once the collection is unlinked, so a build still
    /// running on it stops rather than finishing for nothing: the drop waits
    /// on `users`, and a bulk build is one for as long as it runs. The W1
    /// read-back started a 240 s build of `bench1` seconds before its drop on
    /// every 0925 pass, and the drop sat through all of it.
    drop_requested: std.atomic.Value(bool) = .init(false),
    /// What a lock-free reader of a row checks once rows can be overwritten.
    versions: RowVersions = .{},

    /// Handle for an in-flight background build.
    ///
    /// The build thread writes into this collection's arenas, so it must be
    /// joined before the collection is freed. A detached thread would keep
    /// running against freed memory, a use-after-free that presents as a
    /// leak report if you are lucky and as corruption if you are not.
    build_thread: ?std.Thread = null,
    /// Serialises `build_thread`'s join-then-store in `ensureIndexBuilding`.
    ///
    /// Winning the `.absent -> .building` compare-exchange elects one
    /// spawner per build, but not one at a time across builds: a fast build
    /// can complete and flip the state back to `.absent` before its spawner
    /// has stored the handle, so a second poll wins the next exchange, reads
    /// the *previous* handle (or none), and the first spawner then overwrites
    /// the second's. One handle is joined twice, the other never, and the
    /// never-joined thread outlives the collection. Holding this across the
    /// join and the store makes the sequence "join what is there, spawn,
    /// store" indivisible, whatever the state machine does meanwhile.
    build_thread_lock: lock.Mutex = .{},

    /// Held by whatever mutates or copies the published graph: a rebuild for
    /// its whole length (it copies the graph to extend it) and the tail
    /// drainer for each chunk it links. The two never write one graph at
    /// once, and a drainer waiting on a rebuild follows the graph it
    /// publishes. Taken before `write_lock` wherever both are.
    index_writer: lock.Mutex = .{},
    /// The background tail drainer (`drainTail`), joined like `build_thread`.
    drain_thread: ?std.Thread = null,
    /// Set by the spawner that wins it (`Engine.ensureTailDraining`) and
    /// cleared as the drainer returns.
    drain_running: std.atomic.Value(bool) = .init(false),
    /// The end of the chunk the drainer is linking, set under `write_lock`
    /// before it reads a row. An in-place overwrite below it lands on a node
    /// the graph will hold at its old vector's position, so `noteOverwrite`
    /// counts it as the graph's, not as the tail's.
    drain_to: std.atomic.Value(usize) = .init(0),
    /// `--build-prefetch`: the fp32 build and the drainer ask for each
    /// neighbour's row before scoring it (`build.Scorer.prefetch`). Set by
    /// `Engine.ensureIndexBuilding` before it spawns a build.
    build_prefetch: bool = false,

    /// Offsets sorted by external id, built lazily for `Scroll` and dropped on
    /// any mutation.
    ///
    /// Scroll is defined over **point-id order**, and nothing else in the
    /// engine needs that order: §3 stores points in arrival order and every
    /// other read path is either by id (hash) or by similarity (graph). Walking
    /// arrival order instead would be right only when ids happen to be assigned
    /// sequentially, which is exactly what bfb's default upload does, so the
    /// bug would pass every test we would naturally write and then produce
    /// silently wrong pages for anyone using UUIDs or a sparse id space. §1
    /// forbids the silent degradation, so the order is materialised.
    ///
    /// Published atomically and retired-not-freed on drop, for the reason
    /// `retired_graphs` gives: it used to be a plain slice, built by whichever
    /// reader got there first with no lock and freed by `upsert` under the
    /// write lock, so W13 (`-p 8` scroll) racing any write freed the order
    /// under a reader mid-page. Readers hold `SearchGuard` across a page, and
    /// `dropScrollOrder` frees a retired order only when no reader can be
    /// inside one.
    scroll_state: scroll_state.Scroll = .{},
    /// Points overwritten in place since the published graph was built.
    ///
    /// `needsRebuild` counts the *appended* tail as `total - graph.count`,
    /// which is zero for an overwrite: the row is already in the graph, at the
    /// position its old vector had. Search stays correct in the meantime, the
    /// scorer reads the arena, so an overwritten point is ranked by its new
    /// vector wherever the traversal reaches it, but its edges were chosen for
    /// the old one and stop being useful as it moves. bfb's default upload
    /// into a populated collection (W11: ids from `--offset` 0) is *all*
    /// overwrites, so without this the graph never rebuilt however far every
    /// point had moved. Reset when a build publishes.
    overwritten_since_build: std.atomic.Value(usize) = .init(0),
    /// Points the published graph links that have been deleted since: what
    /// a vacuum would drop (`vacuumDue`). Written under `write_lock`.
    deleted_since_build: std.atomic.Value(usize) = .init(0),
    /// Offsets a build left out of its graph (`hnsw.Graph.left_out`): every
    /// one is a tombstone, and nothing links to it. An upsert of the point
    /// moves it to a fresh offset at the tail instead of reviving the old one
    /// in place, where no search would reach it. Never cleared: moving is
    /// correct for any tombstone, and a reload sets every one (`persist`).
    unlinked: std.bit_set.Dynamic,
    /// Rows overwritten while a build is running, one bit per offset.
    ///
    /// The builder reads the arena over tens of seconds and publishes at the
    /// end. A row overwritten after the builder read it but before it
    /// published is in the new graph and the new codes at its *old* position,
    /// and `noteOverwrite` re-encoded only the store that was current at the
    /// time, the one about to be retired. Recording the offset lets the
    /// builder re-encode those rows into the store it is about to publish and
    /// count them as pending for the graph it is about to publish. Written by
    /// `noteOverwrite` and read/cleared by `buildIndex`, both under
    /// `write_lock`.
    overwrite_log: OverwriteLog,
    /// Test hook: called by `buildIndex` after the graph and codes are built
    /// and before either is published, so a test can land an overwrite in
    /// exactly the read-to-publish window without racing a thread.
    build_hook: ?*const fn (*Collection) void = null,
    /// Test hook: called by the payload-link phase of a build before each
    /// block is linked.
    payload_link_hook: ?*const fn (*Collection) void = null,

    /// Counts of vectors the cosine short-circuit left untouched, for §8.3's
    /// conformance check. A divergence from Qdrant's count localises a
    /// normalisation bug immediately instead of leaving it as a score delta.
    normalized_count: usize = 0,
    short_circuited_count: usize = 0,

    /// A mapped arena's file, `<dir>/<name>.vectors.bin`: the one definition,
    /// for `init` that creates it and `Engine.drop` that removes it.
    pub fn arenaPath(buf: []u8, dir: []const u8, name: []const u8) ?[]const u8 {
        return std.mem.print(buf, "{s}/{s}.vectors.bin", .{ dir, name }) catch null;
    }

    pub fn init(alloc: std.mem.Allocator, name: []const u8, config: Config) !Collection {
        if (config.datatype != .float32 and config.dim > max_converted_dim) {
            return Error.DimensionTooLargeForDatatype;
        }
        const owned = try alloc.dupe(u8, name);
        errdefer alloc.free(owned);

        var space = if (config.placement.isMapped()) blk: {
            const dir = config.dir orelse return Error.PlacementNeedsDirectory;
            var pbuf: [512]u8 = undefined;
            const path = arenaPath(&pbuf, dir, name) orelse return Error.PlacementNeedsDirectory;
            break :blk VectorSpace.initMapped(
                config.dim,
                config.datatype,
                config.capacity,
                config.metric,
                path,
                config.placement,
            ) catch return Error.PlacementUnavailable;
        } else try VectorSpace.init(alloc, config.dim, config.datatype, config.capacity, config.huge_pages);
        errdefer space.deinit(alloc);

        var id_space = try ids.IdSpace.init(alloc, config.capacity);
        errdefer id_space.deinit(alloc);

        const deleted = try std.bit_set.Dynamic.initEmpty(alloc, config.capacity);
        errdefer {
            var d = deleted;
            d.deinit(alloc);
        }

        // 4 bytes per point, against 512 for the vector itself at d=128. Not
        // allocated lazily on the first update: that would put an allocation
        // (and a failure path) inside a write that has already been accepted.
        const versions = try alloc.alloc(std.atomic.Value(u32), config.capacity);
        errdefer alloc.free(versions);
        for (versions) |*v| v.* = .init(0);

        // One bit per row, allocated up front for the same reason as
        // `versions.rows`: the write that needs it has already been accepted.
        var overwrite_log = try std.bit_set.Dynamic.initEmpty(alloc, config.capacity);
        errdefer overwrite_log.deinit(alloc);
        var unlinked = try std.bit_set.Dynamic.initEmpty(alloc, config.capacity);
        errdefer unlinked.deinit(alloc);

        var payload = try payload_mod.Store.init(alloc, config.capacity);
        errdefer payload.deinit(alloc);

        // The names outlive the request that sent them: copied here, and the
        // stored config points at the copy (dense) or at nothing (sparse,
        // whose space owns its name).
        const dense_name = try alloc.dupe(u8, config.dense_name);
        errdefer alloc.free(dense_name);
        var sparse: ?sparse_mod.Space = if (config.sparse_name) |n|
            try sparse_mod.Space.init(alloc, n, config.sparse_modifier, config.capacity)
        else
            null;
        errdefer if (sparse) |*sp| sp.deinit();
        var multi: ?multi_mod.Store = if (config.multivector)
            try multi_mod.Store.init(alloc, config.dim, config.capacity)
        else
            null;
        errdefer if (multi) |*m| m.deinit();
        var stored = config;
        stored.dense_name = dense_name;
        stored.sparse_name = null;

        return .{
            .alloc = alloc,
            .name = owned,
            .config = stored,
            .sparse = sparse,
            .multi = multi,
            .space = space,
            .id_space = id_space,
            .deleted = deleted,
            .payload = payload,
            .versions = .{ .rows = versions },
            .overwrite_log = .{ .rows = overwrite_log },
            .unlinked = unlinked,
        };
    }

    pub fn deinit(self: *Collection) void {
        // Join before freeing anything the build touches. Callers must have
        // stopped accepting requests first, so no new build can start here.
        if (self.build_thread) |t| {
            t.join();
            self.build_thread = null;
        }
        if (self.drain_thread) |t| {
            t.join();
            self.drain_thread = null;
        }
        // Before the graph it points at, though it owns none of it: the
        // builder holds six of its own allocations and nothing else frees them.
        if (self.live_builder) |*b| {
            b.deinit(self.alloc);
            self.live_builder = null;
        }
        if (self.graph) |g| {
            g.deinit();
            self.alloc.destroy(g);
        }
        for (self.retired_graphs.items) |g| {
            g.deinit();
            self.alloc.destroy(g);
        }
        self.retired_graphs.deinit(self.alloc);
        for (self.retired_quant.items) |q| destroyStore(self.alloc, q);
        self.retired_quant.deinit(self.alloc);
        if (self.quant.load(.acquire)) |q| destroyStore(self.alloc, q);
        self.scroll_state.deinit(self.alloc);
        self.alloc.free(self.name);
        self.space.deinit(self.alloc);
        self.alloc.free(self.versions.rows);
        self.id_space.deinit(self.alloc);
        self.deleted.deinit(self.alloc);
        self.overwrite_log.rows.deinit(self.alloc);
        self.unlinked.deinit(self.alloc);
        self.payload.deinit(self.alloc);
        if (self.sparse) |*sp| sp.deinit();
        if (self.multi) |*m| m.deinit();
        self.alloc.free(self.config.dense_name);
    }

    pub fn count(self: *const Collection) usize {
        return self.id_space.count() - self.deleted_count;
    }

    /// §2: "`wait_index` drives indexing semantics... We can accept upserts
    /// into a flat unindexed buffer, report `Yellow`, run a fully parallel bulk
    /// HNSW build, then flip to `Green`."
    ///
    /// **Derived, never stored.** A stored status is a second source of truth
    /// that drifts: a fresh collection would start Green, accept a million
    /// unindexed points, and still report Green, which is exactly the state §2
    /// warns makes the comparison meaningless ("we must report `Green` only
    /// when actually indexed"). Computing it from the graph state makes that
    /// drift unrepresentable.
    ///
    /// Green with a small unindexed tail. A published graph plus a tail under
    /// `rebuild_ratio` is Green, not Yellow, because the tail is served
    /// exhaustively (`scanPendingTail`), so every result is complete and
    /// §2's condition, "report `Green` only when actually indexed or the
    /// comparison is meaningless", is met in the sense that matters: the
    /// answers are the answers an indexed collection gives. It is also what
    /// Qdrant reports: a collection whose newest segment is below
    /// `indexing_threshold` is Green with `indexed_vectors_count <
    /// points_count`, and bfb's poll loop reads exactly that. Reporting Yellow
    /// here instead wedged the loop, since a tail under the ratio never
    /// triggers a rebuild, so `wait_index` after any post-build write waited
    /// forever for a Green that could not come. `indexed_vectors_count` still
    /// tells the truth about the tail.
    pub fn status(self: *const Collection) Status {
        // An empty collection is trivially fully indexed.
        if (self.id_space.count() == 0) return .green;
        if (self.index_state.load(.acquire) != .ready) return .yellow;
        // Past the ratio the collection is about to step aside for a rebuild
        // (`invalidateIndex`), and until it does the answers are still
        // complete, but the cost is no longer that of an indexed collection.
        return if (needsRebuild(self)) .yellow else .green;
    }

    /// Upsert one point.
    ///
    /// `vec` is consumed by value into the arena; the caller may reuse its
    /// buffer immediately. Returns the internal offset.
    ///
    /// The metric's ingest preprocessing (§8.3: cosine normalisation, with its
    /// short-circuit) happens here and nowhere else, so the stored form is
    /// always the form the search path expects.
    pub fn upsert(self: *Collection, id: ExternalId, vec: []f32) Error!u32 {
        return self.upsertWithPayload(id, vec, &.{}, 0);
    }

    /// `upsert`, with the point's payload: the wire bytes holding the
    /// `map<string, Value>` entries under `map_field` (`PointStruct.payload`
    /// is 3). Empty means no payload, and an upsert *replaces* the payload
    /// whole, as Qdrant's does, so a bare upsert of an existing point clears
    /// what it had. The blob is written before the row is published, so a
    /// reader that can see the point can see its payload.
    pub fn upsertWithPayload(self: *Collection, id: ExternalId, vec: []f32, payload: []const u8, map_field: u32) Error!u32 {
        return self.upsertInner(id, vec, null, payload, map_field);
    }

    /// `upsertWithPayload` for a multivector collection: `flat` is the
    /// point's sub-vectors, `count · dim` floats, preprocessed here (cosine
    /// normalises each). The arena row is the first sub-vector. A plain
    /// `upsertWithPayload` into such a collection stores its vector as a set
    /// of one, as Qdrant does with a dense vector sent to a multivector.
    pub fn upsertMultiWithPayload(self: *Collection, id: ExternalId, flat: []f32, payload: []const u8, map_field: u32) Error!u32 {
        const dim = self.config.dim;
        if (self.multi == null or flat.len == 0 or flat.len % dim != 0) return Error.DimensionMismatch;
        // The first sub-vector is preprocessed with the arena row it shares.
        var i: usize = dim;
        while (i < flat.len) : (i += dim) _ = dist.norm.preprocessInPlace(self.config.datatype, self.config.metric, flat[i .. i + dim]);
        return self.upsertInner(id, flat[0..dim], flat, payload, map_field);
    }

    fn upsertInner(self: *Collection, id: ExternalId, vec: []f32, multi_in: ?[]const f32, payload: []const u8, map_field: u32) Error!u32 {
        if (vec.len != self.config.dim) return Error.DimensionMismatch;
        // Refuse a bad payload before anything is touched: an overwrite
        // writes the row and re-encodes its codes before the payload, so a
        // refusal found there left a half-applied write reported as an error.
        _ = payload_mod.framedTotal(payload, map_field) catch return Error.PayloadRejected;
        std.debug.assert(self.id_space.count() <= self.config.capacity);

        self.write_lock.lock();
        defer self.write_lock.unlock();
        self.dropScrollOrder();

        var r = self.id_space.reserve(id) catch |e| return switch (e) {
            error.MapFull => Error.MapFull,
            error.CapacityExceeded => Error.CapacityExceeded,
        };
        // A point a vacuum left out of the graph comes back at the tail, as
        // Qdrant writes an upserted point to its appendable segment: in place
        // it would be live and unreachable. The old offset stays a tombstone.
        const moved = !r.is_new and self.unlinked.isSet(r.offset);
        if (moved) r = .{ .offset = self.id_space.reserveFresh() catch return Error.CapacityExceeded, .is_new = true };

        // §8.3 normalises cosine at ingest so the search path is a plain dot
        // product, but that rule belongs to the *storage type*, not to the
        // metric alone: a uint8 collection cannot hold normalised components,
        // since everything in [-1, 1] truncates to 0 or 1. Qdrant's byte
        // cosine therefore preprocesses with the identity and pays for the
        // norms per comparison, and this matches it (`dist/datatype.zig`).
        if (self.config.datatype.normalisesAtIngest(self.config.metric)) {
            if (dist.norm.preprocessInPlace(self.config.datatype, self.config.metric, vec)) {
                self.normalized_count += 1;
            } else {
                self.short_circuited_count += 1;
            }
        }

        // After the preprocessing, which `vec` shares with the first
        // sub-vector of `multi_in`.
        const multi_flat: []const f32 = multi_in orelse vec;

        if (r.is_new) {
            // Write first, publish second. A reader's bound is `count()`, so
            // until `publish` returns nothing can see this row and the write
            // needs no guard.
            self.space.write(r.offset, vec);
            if (self.multi) |*m| m.set(r.offset, multi_flat) catch |e| return multiError(e);
            self.payload.set(self.alloc, r.offset, payload, map_field) catch |e| return switch (e) {
                error.OutOfMemory => Error.OutOfMemory,
                else => Error.PayloadRejected,
            };
            (if (moved) self.id_space.publishMoved(id, r.offset) else self.id_space.publish(id, r.offset)) catch |e| return switch (e) {
                error.MapFull => Error.MapFull,
                error.CapacityExceeded => Error.CapacityExceeded,
            };
            // `-Dlive-insert`: join the published graph now instead of waiting
            // in the pending tail for a rebuild of the whole corpus. Off by
            // default until W11 says what the trade is worth (decisions.md).
            if (build_options.live_insert) liveInsert(self, r.offset);
        } else {
            // An in-place overwrite of a row a search may be reading right
            // now. `beginInPlace` makes that visible to readers and drains the
            // ones already inside; the version bump either side of the write
            // is what lets a reader detect that it read across it.
            beginInPlace(self);
            const ver = &self.versions.rows[r.offset];
            const v = ver.load(.monotonic);
            ver.store(v + 1, .release);
            // The multivector first: its store refuses a set whole (too
            // many sub-vectors, store full), and a refusal after the dense
            // write left the row new and its set old, with no `noteOverwrite`.
            if (self.multi) |*m| m.set(r.offset, multi_flat) catch |e| {
                ver.store(v + 2, .release);
                return multiError(e);
            };
            self.space.write(r.offset, vec);
            ver.store(v + 2, .release);
            noteOverwrite(self, r.offset, vec);
            // The slot swap is atomic on its own; a reader sees the old blob
            // or the new one, never a torn one.
            self.payload.set(self.alloc, r.offset, payload, map_field) catch |e| return switch (e) {
                error.OutOfMemory => Error.OutOfMemory,
                else => Error.PayloadRejected,
            };
        }

        // An overwrite of a tombstoned point resurrects it, which is what an
        // upsert means.
        if (self.deleted.isSet(r.offset)) {
            self.deleted.unset(r.offset);
            self.deleted_count -= 1;
            if (r.offset < self.graph_count.load(.acquire) and self.deleted_since_build.load(.acquire) > 0)
                _ = self.deleted_since_build.fetchSub(1, .release);
        }

        // A write that lands while a build is running needs no mark: the
        // build publishes under this lock and then asks `needsRebuild` with
        // the count this write has already advanced (`buildIndex`).

        return r.offset;
    }

    /// Retire the current scroll order. Called with the write lock held (or
    /// from `deinit`, when nothing else runs).
    ///
    /// Never frees the order it unpublishes: a scroll on another worker may
    /// be walking it. It goes on `Scroll.retired`, and everything on that
    /// list is freed here the next time no reader is inside a search or a
    /// scroll, the same quiescence rule `reclaimRetired` applies to graphs.
    /// In the common case, a write with no concurrent scroll, that is
    /// immediately.
    pub fn dropScrollOrder(self: *Collection) void {
        self.scroll_state.retire(self.alloc, &self.active_searches);
    }

    fn multiError(e: multi_mod.Error) Error {
        return switch (e) {
            error.OutOfMemory => Error.OutOfMemory,
            error.Empty, error.Ragged => Error.DimensionMismatch,
            error.TooMany, error.StoreFull => Error.CapacityExceeded,
        };
    }

    /// `SetPayload` on one point: merge `payload`'s entries over what it has.
    pub fn setPayload(self: *Collection, id: ExternalId, payload: []const u8, map_field: u32) Error!bool {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        const off = self.id_space.lookup(id) orelse return false;
        if (self.deleted.isSet(off)) return false;
        self.payload.merge(self.alloc, off, payload, map_field) catch |e| return switch (e) {
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.PayloadRejected,
        };
        return true;
    }

    /// `CreateFieldIndex`: index `name` as `kind` over every point so far.
    pub fn createPayloadIndex(self: *Collection, name: []const u8, kind: payload_mod.Kind) Error!void {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        self.payload.createIndex(self.alloc, name, kind, self.id_space.count()) catch |e| return switch (e) {
            error.OutOfMemory => Error.OutOfMemory,
            error.IndexKindMismatch => Error.IndexKindMismatch,
            else => Error.PayloadRejected,
        };
    }

    /// `CreateFieldIndex` for a BM25 text field (decisions.md, 2026-10-07).
    pub fn createPayloadTextIndex(self: *Collection, name: []const u8, opts: text_mod.tokenizer.Options) Error!void {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        self.payload.createTextIndex(self.alloc, name, opts, self.id_space.count(), &self.deleted) catch |e| return switch (e) {
            error.OutOfMemory => Error.OutOfMemory,
            error.IndexKindMismatch => Error.IndexKindMismatch,
            else => Error.PayloadRejected,
        };
    }

    pub fn delete(self: *Collection, id: ExternalId) bool {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        const off = self.id_space.lookup(id) orelse return false;
        self.dropScrollOrder();
        if (self.deleted.isSet(off)) return false;
        self.deleted.set(off);
        self.deleted_count += 1;
        if (off < self.graph_count.load(.acquire) and !self.unlinked.isSet(off))
            _ = self.deleted_since_build.fetchAdd(1, .release);
        // BM25's statistics are exact: a deleted point leaves N and df now,
        // not at a rebuild (decisions.md, the deletions gap).
        self.payload.forgetPoint(off);
        if (self.sparse) |*sp| sp.clear(off);
        return true;
    }

    /// Whether `off` is live and `filter` admits it: what every scan over
    /// points asks before it takes one.
    pub inline fn admitted(self: *const Collection, filter: ?hnsw.Index.Filter, off: u32) bool {
        if (self.deleted.isSet(off)) return false;
        return if (filter) |f| f.admits(off) else true;
    }

    pub const TextSearchError = error{ NoTextIndex, OutOfMemory, InvalidUtf8 };

    /// BM25 over `field`'s text index: the live points `filter` admits, into
    /// `top`. `scratch` is the worker's own; once its buffers have grown to
    /// the collection a search allocates nothing (§6.3).
    pub fn textSearch(
        self: *const Collection,
        scratch: *text_mod.index.SearchScratch,
        field: []const u8,
        query: []const u8,
        k1: f32,
        b: f32,
        filter: ?hnsw.Index.Filter,
        top: *heap.TopK,
    ) TextSearchError!void {
        self.payload.lockFields();
        defer self.payload.unlockFields();
        const f = self.payload.field(field) orelse return error.NoTextIndex;
        const ti = switch (f.index) {
            .text => |ti| ti,
            else => return error.NoTextIndex,
        };
        // A filter-only text index (no `scoring`) ranks nothing, as in Qdrant.
        if (!ti.opts.scoring) return error.NoTextIndex;
        const Allowed = struct {
            coll: *const Collection,
            filter: ?hnsw.Index.Filter,
            bound: usize,
            pub fn admits(a: @This(), point: u32) bool {
                return point < a.bound and a.coll.admitted(a.filter, point);
            }
        };
        const allowed = Allowed{ .coll = self, .filter = filter, .bound = self.id_space.count() };
        ti.search(scratch, query, k1, b, top, allowed) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidUtf8,
        };
    }

    pub fn nextOperationId(self: *Collection) u64 {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        self.operation_id += 1;
        return self.operation_id;
    }

    /// Preprocess a *query* vector the same way ingest preprocesses a stored
    /// one, into caller-provided scratch.
    ///
    /// Sharing the funnel with `upsert` is what guarantees "did we normalise
    /// the query the same way we normalised the data?" has one answer. A cosine
    /// collection whose queries were not normalised returns plausible but
    /// systematically wrong scores.
    ///
    /// The rule is the *datatype's*, not the metric's, for the same reason it
    /// is in `upsert`: a uint8 cosine collection stores raw bytes and pays for
    /// the norms per comparison (`dist/datatype.zig`). This used to ask the
    /// metric alone, so it normalised the query anyway; `Probe.init` then
    /// converted the unit query to u8 and every component but the largest
    /// truncated to 0, so every score was 0. Same funnel, same answer.
    pub fn prepareQuery(self: *const Collection, scratch: []f32, q: []const f32) Error![]const f32 {
        const dim = self.config.dim;
        // A multivector query is any number of sub-vectors, each preprocessed.
        if (self.multi != null) {
            if (q.len == 0 or q.len % dim != 0 or q.len > scratch.len) return Error.DimensionMismatch;
            if (!self.config.datatype.normalisesAtIngest(self.config.metric)) return q;
            var i: usize = 0;
            while (i < q.len) : (i += dim) _ = dist.norm.normalizeInto(scratch[i .. i + dim], q[i .. i + dim]);
            return scratch[0..q.len];
        }
        if (q.len != dim) return Error.DimensionMismatch;
        if (!self.config.datatype.normalisesAtIngest(self.config.metric)) return q;
        _ = dist.norm.normalizeInto(scratch[0..q.len], q);
        return scratch[0..q.len];
    }
};

/// Record an in-place overwrite of a row the published graph already covers,
/// and keep the quantized codes for that row current.
///
/// Called from `upsert` with the write lock held. A row past `graph_count` is
/// in the pending tail, which is scanned from the arena and re-encoded by the
/// next build, so it needs neither.
///
/// The re-encode is what keeps `searchQuantized` honest between builds. Stage
/// 1 scores on the codes, so a row whose codes still describe its old vector
/// is admitted (or not) to the rescore set on the strength of a position it no
/// longer occupies; the fp32 rescore then ranks it correctly, but only if it
/// was admitted. Encoding one row is a few hundred nanoseconds under a lock
/// the write already holds. A concurrent stage-1 read of the row being
/// re-encoded may see a mixed code and mis-score that one candidate for that
/// one query; it can never see freed memory, since the store is only ever
/// replaced by `publishQuantStore`, which retires rather than frees.
///
/// Held under `SearchGuard` for the same reason `search` is: this thread
/// holds the write lock, not the guard, and `reclaimRetired` frees a retired
/// store as soon as `active_searches` is zero. Loading the store here and
/// encoding into it while the build thread swapped and reclaimed it was a
/// write into freed memory. The guard cannot deadlock against
/// `beginInPlace`'s drain: that drain runs on this same thread, earlier in
/// the same `upsert`, and has returned by the time this is reached; no other
/// writer can be inside `beginInPlace` because this thread holds the lock.
fn noteOverwrite(self: *Collection, offset: u32, vec: []const f32) void {
    // Under the write lock, so the builder's read of this bit and its
    // publish are ordered against this write; see `overwrite_log`.
    self.overwrite_log.note(offset);

    if (offset >= @max(self.graph_count.load(.acquire), self.drain_to.load(.acquire))) return;
    _ = self.overwritten_since_build.fetchAdd(1, .monotonic);

    const guard = SearchGuard.begin(self);
    defer guard.end();
    if (self.quant.load(.acquire)) |store| {
        store.encodeRow(offset, vec);
        // `publishQuantStore` swaps the store under the write lock this
        // thread holds, so the store just written is still the published one:
        // it was not retired under this write, let alone freed.
        std.debug.assert(self.quant.load(.acquire) == store);
    }
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;
const wire = @import("../wire.zig");

pub fn makeCollection(dim: usize, metric: Metric, cap: usize) !Collection {
    return makeCollectionDt(dim, metric, .float32, cap);
}

pub fn makeCollectionDt(dim: usize, metric: Metric, dt: dist.Datatype, cap: usize) !Collection {
    return Collection.init(testing.allocator, "test", .{
        .dim = dim,
        .metric = metric,
        .datatype = dt,
        .capacity = cap,
    });
}

test "§6.4 stride is padded to 64 bytes and padding is zeroed" {
    try testing.expectEqual(@as(usize, 3072), strideFor(768, .float32)); // already aligned
    try testing.expectEqual(@as(usize, 6144), strideFor(1536, .float32));
    try testing.expectEqual(@as(usize, 512), strideFor(128, .float32));
    // d=100 fp32 is 400 bytes -> 448. This is where padding is real.
    try testing.expectEqual(@as(usize, 448), strideFor(100, .float32));

    // A narrower element is a narrower row, which is the entire point of the
    // datatype: the same collection touches half or a quarter of the cache
    // lines per candidate.
    try testing.expectEqual(@as(usize, 1536), strideFor(768, .float16));
    try testing.expectEqual(@as(usize, 768), strideFor(768, .uint8));
    // Padding still applies, and still to 64 bytes rather than to the element.
    try testing.expectEqual(@as(usize, 256), strideFor(100, .float16));
    try testing.expectEqual(@as(usize, 128), strideFor(100, .uint8));

    var c = try makeCollection(100, .dot, 8);
    defer c.deinit();

    var v: [100]f32 = undefined;
    @memset(&v, 1.0);
    _ = try c.upsert(.{ .num = 0 }, &v);

    // Bytes past the vector, within the stride, must be zero, the kernels read
    // whole rows and garbage here would contribute to every score.
    const start = c.space.stride * 0;
    const pad = c.space.arena[start + 400 .. start + 448];
    for (pad) |b| try testing.expectEqual(@as(u8, 0), b);
}

test "a first overwrite waits for the searches already running, not for a search load to stop" {
    var c = try makeCollection(4, .euclid, 8);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4 };
    _ = try c.upsert(.{ .num = 0 }, &v);
    // A reader that always holds a guard: it begins the next before it ends
    // the last, so `active_searches` never reads zero while it runs.
    const Reader = struct {
        fn run(coll: *Collection, stop: *std.atomic.Value(bool)) void {
            var held = SearchGuard.begin(coll);
            while (!stop.load(.acquire)) {
                const next = SearchGuard.begin(coll);
                held.end();
                held = next;
            }
            held.end();
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Reader.run, .{ &c, &stop });
    // Long enough that the reader is inside its loop.
    while (c.active_searches.load(.acquire) == 0) std.atomic.spinLoopHint();
    const Stopper = struct {
        fn run(s: *std.atomic.Value(bool)) void {
            const until = monotonicNs() + 3 * std.time.ns_per_s;
            while (monotonicNs() < until) std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
            s.store(true, .release);
        }
    };
    const st = try std.Thread.spawn(.{}, Stopper.run, .{&stop});
    const t0 = monotonicNs();
    var w = [_]f32{ 4, 3, 2, 1 };
    _ = try c.upsert(.{ .num = 0 }, &w);
    const waited = monotonicNs() - t0;
    const stopped_first = stop.load(.acquire);
    stop.store(true, .release);
    t.join();
    st.join();
    try testing.expect(!stopped_first);
    try testing.expect(waited < std.time.ns_per_s);
    try testing.expectEqual(@as(usize, 0), c.searches_before_in_place.load(.acquire));
}

test "padding stays zeroed after an update-in-place overwrites a row" {
    // The case a one-shot @memset at init would miss: row 0 is written twice,
    // and the second vector must not leave the first one's bytes in the pad.
    var c = try makeCollection(100, .dot, 8);
    defer c.deinit();

    var v: [100]f32 = undefined;
    @memset(&v, 3.0);
    _ = try c.upsert(.{ .num = 7 }, &v);
    @memset(&v, 5.0);
    _ = try c.upsert(.{ .num = 7 }, &v);

    const pad = c.space.arena[400..448];
    for (pad) |b| try testing.expectEqual(@as(u8, 0), b);
    try testing.expectEqual(@as(usize, 1), c.count());
}

test "upsert stores vectors retrievably and densely" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();

    for (0..5) |i| {
        var v = [_]f32{ @floatFromInt(i), 1, 2, 3 };
        const off = try c.upsert(.{ .num = i }, &v);
        try testing.expectEqual(@as(u32, @intCast(i)), off);
    }
    try testing.expectEqual(@as(usize, 5), c.count());
    for (0..5) |i| {
        const r = c.space.row(@intCast(i));
        try testing.expectEqual(@as(f32, @floatFromInt(i)), r[0]);
    }
}

test "an overwrite with a payload the store refuses changes neither the row nor its payload" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    // `{ "a": "x" }` as one wire map entry at field 3.
    var ebuf: [64]u8 = undefined;
    var w = wire.Writer.init(&ebuf);
    const entry = try w.beginNested(3, 2);
    try w.writeStringField(1, "a");
    const val = try w.beginNested(2, 2);
    try w.writeStringField(payload_mod.value_string, "x");
    try w.endNested(val);
    try w.endNested(entry);
    var v = [_]f32{ 1, 2, 3, 4 };
    const off = try c.upsertWithPayload(.{ .num = 7 }, &v, w.written(), 3);
    const blob_before = try testing.allocator.dupe(u8, c.payload.get(off));
    defer testing.allocator.free(blob_before);
    const ver_before = c.versions.rows[off].load(.monotonic);

    // A field-3 entry that claims five bytes and has none.
    const malformed = [_]u8{ 0x1a, 0x05 };
    // One entry past `max_blob`.
    const big = try testing.allocator.alloc(u8, payload_mod.max_blob + 8);
    defer testing.allocator.free(big);
    @memset(big, 0);
    var hw = wire.Writer.init(big);
    try hw.tag(3, .length_delimited);
    try hw.varint(payload_mod.max_blob);
    const oversized = big[0 .. hw.pos + payload_mod.max_blob];

    for ([_][]const u8{ &malformed, oversized }) |bad| {
        var nv = [_]f32{ 9, 9, 9, 9 };
        try testing.expectError(Error.PayloadRejected, c.upsertWithPayload(.{ .num = 7 }, &nv, bad, 3));
        try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, c.space.row(off)[0..4]);
        try testing.expectEqualSlices(u8, blob_before, c.payload.get(off));
        try testing.expectEqual(ver_before, c.versions.rows[off].load(.monotonic));
        try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));
    }
}

test "dimension mismatch is refused" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    var wrong = [_]f32{ 1, 2, 3 };
    try testing.expectError(Error.DimensionMismatch, c.upsert(.{ .num = 0 }, &wrong));
}

test "§8.3 cosine: ingest normalises and the short-circuit is counted" {
    var c = try makeCollection(4, .cosine, 16);
    defer c.deinit();

    var unnormalised = [_]f32{ 3, 4, 0, 0 }; // length 5
    _ = try c.upsert(.{ .num = 1 }, &unnormalised);
    try testing.expectEqual(@as(usize, 1), c.normalized_count);
    try testing.expectEqual(@as(usize, 0), c.short_circuited_count);
    const stored = c.space.row(0);
    try testing.expectApproxEqAbs(@as(f32, 0.6), stored[0], 1e-6);

    // Already unit: stored untouched, and counted separately so the
    // conformance harness can compare the population against Qdrant's.
    var already = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 2 }, &already);
    try testing.expectEqual(@as(usize, 1), c.normalized_count);
    try testing.expectEqual(@as(usize, 1), c.short_circuited_count);
}

test "non-cosine metrics store the vector verbatim" {
    for ([_]Metric{ .dot, .euclid, .manhattan }) |m| {
        var c = try makeCollection(4, m, 8);
        defer c.deinit();
        var v = [_]f32{ 3, 4, 0, 0 };
        _ = try c.upsert(.{ .num = 1 }, &v);
        const stored = c.space.row(0);
        try testing.expectEqual(@as(f32, 3), stored[0]);
        try testing.expectEqual(@as(f32, 4), stored[1]);
        try testing.expectEqual(@as(usize, 0), c.normalized_count);
    }
}

test "prepareQuery preprocesses exactly like ingest" {
    var c = try makeCollection(4, .cosine, 8);
    defer c.deinit();

    var stored = [_]f32{ 3, 4, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &stored);

    var scratch: [4]f32 = undefined;
    const q = try c.prepareQuery(&scratch, &[_]f32{ 3, 4, 0, 0 });
    // Query and stored vector went through the same funnel, so the self-score
    // is 1. If only one side were normalised it would be 5.
    const score = dist.similarity(c.config.metric.kernel(), q, c.space.row(0));
    try testing.expectApproxEqAbs(@as(f32, 1.0), score, 1e-6);
}

test "brute force finds the true nearest neighbours" {
    var c = try makeCollection(8, .euclid, 128);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xb0f);
    const rnd = prng.random();
    const n = 100;
    try tu.upsertRandom(&c, rnd, 8, 0, n);

    var q: [8]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var top_storage: [10]Candidate = undefined;
    var top = heap.TopK.init(&top_storage, 10);
    bruteForce(&c, &q, &top);
    const got = top.finish();

    // Cross-check against an independent full scan.
    var all: [n]Candidate = undefined;
    for (0..n) |i| {
        all[i] = .{
            .id = @intCast(i),
            .score = dist.similarity(.euclid, &q, c.space.row(@intCast(i))),
        };
    }
    std.mem.sort(Candidate, &all, {}, Candidate.betterFirst);

    try testing.expectEqual(@as(usize, 10), got.len);
    for (0..10) |i| try testing.expectEqual(all[i].id, got[i].id);
}

test "brute force is invariant to how the range is partitioned" {
    // §6.5 partitions the exact scan across threads. §8.7 requires the result
    // be identical regardless of thread count, which holds because the heap's
    // total order does not depend on arrival order.
    var c = try makeCollection(16, .dot, 256);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0x9a97);
    const rnd = prng.random();
    const n = 200;
    for (0..n) |i| {
        var v: [16]f32 = undefined;
        // Deliberately quantised values so ties are common.
        for (&v) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 3));
        _ = try c.upsert(.{ .num = i }, &v);
    }
    var q: [16]f32 = undefined;
    for (&q) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 3));

    var s1: [10]Candidate = undefined;
    var whole = heap.TopK.init(&s1, 10);
    bruteForce(&c, &q, &whole);
    const expect = whole.finish();

    // Now the same scan in four ranges, merged.
    for ([_]usize{ 2, 3, 4, 7 }) |parts| {
        var s2: [10]Candidate = undefined;
        var merged = heap.TopK.init(&s2, 10);
        const chunk = (n + parts - 1) / parts;
        var start: u32 = 0;
        while (start < n) : (start += @intCast(chunk)) {
            const end: u32 = @min(@as(u32, n), start + @as(u32, @intCast(chunk)));
            var sub_storage: [10]Candidate = undefined;
            var sub = heap.TopK.init(&sub_storage, 10);
            bruteForceRange(&c, &q, start, end, &sub);
            for (sub.finish()) |cand| merged.push(cand);
        }
        const got = merged.finish();
        for (expect, got) |e, g| {
            try testing.expectEqual(e.id, g.id);
            try testing.expectEqual(e.score, g.score);
        }
    }
}

test "deleted points are skipped by search but keep their offsets" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    for (0..5) |i| {
        var v = [_]f32{ @floatFromInt(i + 1), 0, 0, 0 };
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try testing.expect(c.delete(.{ .num = 4 })); // the best match for [1,0,0,0]
    try testing.expect(!c.delete(.{ .num = 4 })); // idempotent
    try testing.expect(!c.delete(.{ .num = 99 })); // unknown
    try testing.expectEqual(@as(usize, 4), c.count());

    var top_storage: [3]Candidate = undefined;
    var top = heap.TopK.init(&top_storage, 3);
    bruteForce(&c, &[_]f32{ 1, 0, 0, 0 }, &top);
    const got = top.finish();
    for (got) |g| try testing.expect(g.id != 4);
    // §3: tombstone only, no compaction, offset 3 is still point 3.
    try testing.expectEqual(@as(u32, 3), got[0].id);
}

test "re-upserting a deleted point resurrects it" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expect(c.delete(.{ .num = 1 }));
    try testing.expectEqual(@as(usize, 0), c.count());

    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expectEqual(@as(usize, 1), c.count());
    try testing.expect(!c.deleted.isSet(0));
}

test "capacity is enforced" {
    var c = try makeCollection(4, .dot, 2);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 0 }, &v);
    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expectError(Error.CapacityExceeded, c.upsert(.{ .num = 2 }, &v));
    // But updating an existing point still works at full capacity (§2 --max-id).
    _ = try c.upsert(.{ .num = 1 }, &v);
}

test "§8.6 metamorphic: score(x,x) is maximal for every metric" {
    for ([_]Metric{ .dot, .cosine, .euclid, .manhattan }) |m| {
        var c = try makeCollection(32, m, 64);
        defer c.deinit();

        var prng = std.Random.DefaultPrng.init(0x5e1f);
        const rnd = prng.random();
        try tu.upsertRandom(&c, rnd, 32, 0, 20);

        // Query with a stored vector; it must come back first.
        const target: u32 = 7;
        var q: [32]f32 = undefined;
        @memcpy(&q, c.space.row(target));

        var top_storage: [5]Candidate = undefined;
        var top = heap.TopK.init(&top_storage, 5);
        // Already in stored form, so no prepareQuery: normalising a normalised
        // vector is a no-op for the short-circuit but this keeps the test exact.
        bruteForce(&c, &q, &top);
        const got = top.finish();
        try testing.expectEqual(target, got[0].id);
    }
}

// =========================================================================
// §6.5, index construction and the Yellow -> Green flow
// =========================================================================

/// Monotonic nanoseconds (`sysinfo.monotonicNs`).
///
/// `std.time.nanoTimestamp` moved under the `Io` interface in Zig 0.16 and the
/// collection has no `Io` to thread through; the raw clock is what a build
/// timer needs anyway (§7.2 wants build time as a first-class W2 measurement).
pub const monotonicNs = @import("../sysinfo.zig").monotonicNs;

/// Announce that rows are no longer write-once, before the first one is.
///
/// The order matters and the other one has a hole in it. Setting the flag
/// *after* the first in-place write leaves every reader already inside a score
/// unguarded for exactly the write that needs guarding. Setting it first and
/// then draining the searches that are already running closes it: after this
/// returns, every search that starts will check the version, and every search
/// that could have skipped the check has finished.
///
/// The drain costs one wait, once per collection, on the first update. Called
/// with the write lock held, so only one thread can be here.
///
/// The flag and the counter are a store-buffering pair (Dekker): this thread
/// publishes the flag then reads the counter, a search increments the counter
/// (`SearchGuard.begin`) then reads the flag (`Probe.scoreNode`). With a
/// release store here and an acquire load there, x86 may let this thread's
/// store sit in its store buffer past its own load, so both sides read the
/// old value: the drain sees zero while a search that will never check the
/// version is inside. So the publish is a seq_cst read-modify-write and the
/// counter read after it is seq_cst, and the reader's two accesses are
/// seq_cst as well, which is the four-way ordering the store-buffering
/// litmus test needs. Zig has no `@fence` (0.16, 0.17); a seq_cst RMW is the
/// portable spelling of the full barrier, and on x86 the reader's cost is
/// nil (a locked RMW already is one, a seq_cst load is a plain load).
///
/// It drains `searches_before_in_place`, not `active_searches`: only the
/// searches that began before the flag can skip the check, and under a
/// saturating search load the total never reads zero, so waiting for it
/// held the first overwrite (and the write lock) for as long as the load ran.
fn beginInPlace(self: *Collection) void {
    if (self.versions.in_place.load(.monotonic)) return;
    _ = self.versions.in_place.swap(true, .seq_cst);
    while (self.searches_before_in_place.load(.seq_cst) != 0) std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
}

/// Marks a search as in flight, so a rebuild knows when its predecessor's
/// graph is unreachable.
///
/// Acquired *before* the collection's `graph` or `quant` pointer is read and
/// released after the last use of either. Both orderings matter: the acquire
/// on entry pairs with the release on exit so the reclaiming thread cannot
/// observe zero while a reader is still inside.
pub const SearchGuard = struct {
    coll: *const Collection,
    /// Counted in `searches_before_in_place`: begun while rows were still
    /// write-once, so a first overwrite must wait for it (`beginInPlace`).
    before_in_place: bool = false,

    pub fn begin(coll: *const Collection) SearchGuard {
        // Cast away const: the counter is the one part of a collection that a
        // *reader* mutates, which is what makes an otherwise immutable-during-
        // search structure reclaimable at all.
        const mutable: *Collection = @constCast(coll);
        // seq_cst, not acquire, and the same is required of what it pairs
        // with. Three reclamation rules have this shape: a reader bumps this
        // counter and *then* loads a pointer the writer may be replacing,
        // while the writer replaces the pointer and *then* reads this counter
        // to decide the old one is unreachable. That is store buffering, and
        // acquire/release does not forbid the outcome that breaks it -- the
        // reader seeing the old pointer while the writer sees a zero count,
        // and freeing it underneath. Only seq_cst on all four accesses does,
        // so `publishedGraph`, `Collection.quant`, `Scroll.published` and the
        // two counter loads (`reclaimRetired`, `Scroll.retire`) are seq_cst
        // as well. On x86 every one of them is the instruction it already
        // was, a locked RMW or a plain mov; the guarantee is for the weaker
        // models the source is written against, not for this host.
        //
        // The fourth instance is `beginInPlace`'s, whose other half is the
        // load of `versions.in_place` in `Probe.scoreNode`.
        _ = mutable.active_searches.fetchAdd(1, .seq_cst);
        // Once rows are overwritten in place every search checks versions,
        // and nothing waits for it. Before that, the same store-buffering
        // pair as above: count first, then read the flag, and stand down if
        // it was already set.
        if (coll.versions.in_place.load(.monotonic)) return .{ .coll = coll };
        _ = mutable.searches_before_in_place.fetchAdd(1, .seq_cst);
        if (coll.versions.in_place.load(.seq_cst)) {
            _ = mutable.searches_before_in_place.fetchSub(1, .release);
            return .{ .coll = coll };
        }
        return .{ .coll = coll, .before_in_place = true };
    }

    pub fn end(self: SearchGuard) void {
        const mutable: *Collection = @constCast(self.coll);
        if (self.before_in_place) _ = mutable.searches_before_in_place.fetchSub(1, .release);
        _ = mutable.active_searches.fetchSub(1, .release);
    }
};

/// How a query is answered. One closed set, resolved once, instead of the same
/// two booleans re-tested in each search entry point.
///
/// This was `!exact and index_state == .ready` here and
/// `coll.quant != .none and !params.exact` in the RPC handler, two conditions
/// in two files that between them selected one of four behaviours. Nothing
/// named the set, so nothing noticed when the paths diverged: the pending-tail
/// scan below was added to this function and not to the quantized one, and a
/// quantized collection silently stopped returning points written after its
/// last build.
pub const SearchPath = enum {
    /// §2's `params.exact`. Brute force over fp32, always: it is the recall
    /// ground truth (§6.5) and W9's benchmark, so it must never silently take
    /// the approximate path.
    exact,
    /// No graph published yet, so there is nothing to traverse.
    brute,
    /// Graph traversal over fp32, plus the pending tail.
    graph,
    /// §6.7's two-stage path: traverse on codes, rescore in fp32, plus the
    /// pending tail.
    quantized,
};

/// §2's `params.exact`, as a name rather than a bare `true`.
///
/// It travelled as a `bool` next to `ignore_quant`, another `bool`, so
/// `choosePath(coll, false, true)` compiled with either meaning and
/// `search(coll, q, ef, false, scratch, out)` said nothing at all at four of
/// its call sites. Two distinct enums cannot be transposed.
pub const Exactness = enum {
    /// Traverse the graph, or whatever cheaper representation is published.
    approximate,
    /// Brute force over fp32, always: it is the recall ground truth (§6.5) and
    /// W9's benchmark, so it must never silently take the approximate path.
    exact,
};

/// Whether a published quantized store may serve this query: §6.7's
/// `params.quantization.ignore`.
pub const QuantUse = enum {
    /// Take §6.7's two-stage path if a store is published.
    use,
    /// Answer from fp32 even though a store exists. Also what the fp32 entry
    /// point passes to say "not my path".
    ignore,
};

/// Resolve the path for one query.
///
/// `search` answers `.quantized` exactly as it answers `.graph`, because the
/// quantized store changes which *function* serves the query, not what this
/// one does.
pub fn choosePath(coll: *const Collection, exact: Exactness, quant: QuantUse) SearchPath {
    if (exact == .exact) return .exact;
    // Whatever graph is published is served, in every state. A graph built
    // over the first N rows stays correct for those rows when row N+1
    // arrives, and `scanPendingTail` covers the rest exhaustively; the state
    // says whether a *rebuild* is due or running (`status()`), not whether
    // the traversal is sound. Until 2026-08-19 only `.ready` traversed, so
    // stepping aside for a rebuild meant brute-forcing 1.2M rows per query
    // for the whole build: W11's 175x collapse (findings 25). The one hazard,
    // the rebuild replacing the pointer under a reader, is the same one a
    // `.ready` reader always had with a publish, and is closed the same way:
    // the old graph is retired, never freed, while a `SearchGuard` is held.
    if (publishedGraph(coll) == null) return .brute;
    if (coll.quant.load(.seq_cst) != null and quant == .use) return .quantized;
    return .graph;
}

/// The graph a search may traverse, or null. Loaded once per query, under
/// the caller's `SearchGuard`; a rebuild publishes with a release store.
pub inline fn publishedGraph(coll: *const Collection) ?*hnsw.Graph {
    // seq_cst rather than acquire: see `SearchGuard.begin`. A reader that
    // takes the guard and then reads a stale pointer here, while
    // `reclaimRetired` reads a stale zero from the counter, is exactly the
    // outcome acquire/release permits and this forbids.
    return @atomicLoad(?*hnsw.Graph, &coll.graph, .seq_cst);
}

/// Scan the points appended since the graph was built, merging them into `out`.
///
/// Shared by both graph paths rather than written twice. It is the W11 fix, and
/// leaving it out of one path is not a slower answer, it is a wrong one: the
/// tail is invisible to a traversal, so those points are absent from the result
/// set entirely.
///
/// Exhaustive on the tail means recall is *unaffected*: a pending point is
/// compared against the query directly, which is strictly better than what the
/// graph would have done for it. The cost is linear in the tail, which is why
/// the tail is bounded by `rebuild_ratio`.
///
/// Under a filter too: the tail is invisible to a traversal, so a filter
/// applied only there would let unindexed points through unfiltered; this is
/// the fourth place the predicate has to reach.
pub fn scanPendingTail(coll: *const Collection, query: []const f32, covered: u32, filter: ?hnsw.Index.Filter, out: *heap.TopK) void {
    const total: u32 = @intCast(coll.id_space.count());
    // The graph can never cover points that do not exist. If it does,
    // `bruteForceRange` would scan backwards over an empty range and the
    // pending tail would be silently skipped.
    std.debug.assert(covered <= total);
    if (total > covered) bruteForceRangeFiltered(coll, query, covered, total, filter, out);
}

/// The traversal predicate for one query: tombstones, plus whatever the
/// caller's filter admits. Null when neither applies, so the unfiltered
/// path on a collection with no deletes pays nothing.
///
/// `storage` is the caller's, because the composed predicate has to outlive
/// the call that builds it and a `Filter` is two pointers into it.
pub const Admission = struct {
    coll: *const Collection,
    extra: hnsw.Index.Filter,

    pub fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const Admission = @ptrCast(@alignCast(ctx));
        return self.coll.admitted(self.extra, node);
    }
};

/// A query's own view of the graph: nodes below `bound`, and whatever the
/// composed `Admission` admits.
///
/// A query answers from two regions, the traversal and `scanPendingTail` over
/// `[covered, total)`, where `covered` is one snapshot taken before the
/// traversal. With a graph that only ever grows by *replacement* the two can
/// never overlap. The moment anything inserts into the live graph they can, in
/// both directions: a node linked after the traversal and counted before the
/// tail scan is in neither, and a node whose edges exist while the snapshot is
/// behind is in *both* — and `heap.TopK.push` does not deduplicate, so the
/// client gets one point twice.
///
/// Bounding the traversal by the reader's own snapshot puts every node in
/// exactly one region. `bounded` is what builds it, and only when the graph
/// actually holds more than the reader covers, so a query on a graph that is
/// not being written pays nothing at all.
pub const Bounded = struct {
    bound: u32,
    inner: ?hnsw.Index.Filter,

    pub fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const Bounded = @ptrCast(@alignCast(ctx));
        if (node >= self.bound) return false;
        return if (self.inner) |f| f.admits(node) else true;
    }
};

/// The traversal filter for a reader covering `[0, bound)`, or `inner`
/// unchanged when the graph holds no more than that.
pub fn bounded(inner: ?hnsw.Index.Filter, bound: u32, graph_count: usize, storage_: *Bounded) ?hnsw.Index.Filter {
    if (graph_count <= bound) return inner;
    storage_.* = .{ .bound = bound, .inner = inner };
    return .{ .pred = Bounded.pred, .ctx = storage_, .two_hop = if (inner) |f| f.two_hop else false };
}

pub fn admission(coll: *const Collection, extra: ?hnsw.Index.Filter, storage_: *Admission) ?hnsw.Index.Filter {
    if (extra) |e| {
        storage_.* = .{ .coll = coll, .extra = e };
        return .{ .pred = Admission.pred, .ctx = storage_, .two_hop = e.two_hop };
    }
    if (coll.deleted_count > 0) return .{ .pred = notDeleted, .ctx = coll };
    return null;
}

/// Search over fp32, using the graph when one is published and brute force
/// otherwise. `searchQuantized` is the §6.7 counterpart.
pub fn search(
    coll: *const Collection,
    query: []const f32,
    ef: usize,
    exact: Exactness,
    scratch: ?*hnsw.Index.Scratch,
    out: *heap.TopK,
) void {
    searchFiltered(coll, query, ef, exact, scratch, null, out);
}

/// `search` admitting only what `filter` admits: on the graph (as results
/// are admitted, see `hnsw.Index.Filter`), on the pending tail, and on the
/// exact scan. The graph is still traversed through rejected nodes, so a
/// selective filter costs a wider walk rather than a disconnected one.
pub fn searchFiltered(
    coll: *const Collection,
    query: []const f32,
    ef: usize,
    exact: Exactness,
    scratch: ?*hnsw.Index.Scratch,
    extra: ?hnsw.Index.Filter,
    out: *heap.TopK,
) void {
    // Held across the whole search, including the pending-tail scan, because
    // everything inside may read a pointer a rebuild is about to replace.
    const guard = SearchGuard.begin(coll);
    defer guard.end();
    // SAFETY: `admission` fills it whenever the filter it returns points into it.
    var adm: Admission = undefined;
    const filter = admission(coll, extra, &adm);

    switch (choosePath(coll, exact, .ignore)) {
        .exact, .brute => {},
        // `.ignore` above: this path never chooses the quantized store.
        .quantized => unreachable,
        .graph => {
            // One load for the whole query: the traversal and the tail scan
            // must agree on which graph, and therefore which `count`.
            const g = publishedGraph(coll).?;
            // One load of the count, before the traversal, used for both the
            // traversal and the tail scan below.
            //
            // The tail is `[covered, total)`, so the two readings have to come
            // from the same instant or a node can fall between them: linked
            // into the graph after this query traversed, counted before this
            // query scanned the tail, and therefore in neither. Today the
            // count cannot move under a reader — `publishedGraph` is loaded
            // once and a rebuild publishes a whole new graph — so this is a
            // no-op that stops being one the moment anything inserts into a
            // live graph.
            const covered: u32 = @intCast(@atomicLoad(usize, &g.count, .acquire));
            // Nodes past this reader's snapshot belong to its tail scan, not to
            // its traversal, or they land in both and the client sees a point
            // twice (`Bounded`). Costs nothing while nothing inserts into the
            // live graph, because then the graph holds exactly `covered`.
            // SAFETY: `bounded` fills it whenever the filter it returns points into it.
            var bnd: Bounded = undefined;
            const traversal_filter = bounded(filter, covered, @atomicLoad(usize, &g.count, .acquire), &bnd);
            if (scratch) |sc| {
                var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
                const probe = Probe.init(coll, query, &buf);
                const idx = hnsw.Index{ .graph = g, .scorer = .of(&probe), .bound = covered };
                // Tombstones are dropped as results are admitted to `out`, not
                // after it has been truncated to `k`, see `Index.Filter`.
                idx.searchFiltered(ef, sc, out, traversal_filter);

                // Points appended since the graph was built are not in it, so
                // scan them exhaustively and let `out` merge the two sets.
                //
                // This is what keeps a write from destroying read performance.
                // The old behaviour dropped the whole graph on any upsert, so a
                // single new point sent every subsequent query through a brute
                // force of the entire collection until a rebuild finished, a
                // 15x collapse in W11 (121 qps against 1,645 for an engine that
                // indexes incrementally). The graph is still correct for the
                // points it covers; only the tail is missing, and the tail is
                // small by construction because `ensureIndexBuilding` starts a
                // rebuild once it grows past `rebuild_ratio`.
                scanPendingTail(coll, query, covered, extra, out);
                return;
            }
        },
    }
    const total: u32 = @intCast(coll.id_space.count());
    const capped = exactScanCapped(@as(usize, total) * coll.space.stride);
    if (capped) acquireScanSlot();
    defer if (capped) releaseScanSlot();
    bruteForceRangeFiltered(coll, query, 0, total, extra, out);
}

test "a build links payload blocks for an indexed value past the threshold, unless payload_m is 0" {
    const dim = 8;
    const n = 2000;
    var prng = std.Random.DefaultPrng.init(0xb10c);
    const rnd = prng.random();
    for ([_]?usize{ null, 0 }) |pm| {
        var c = try makeCollection(dim, .euclid, n + 16);
        defer c.deinit();
        c.config.hnsw_payload_m = pm;
        // 32 bytes a vector: 1 KB is 32 points. Forty values of 50 points
        // each are blocks, under the percolation cap (`maxPayloadBlock`,
        // about 400 points here); "rare" (8 points) is not.
        c.config.hnsw_full_scan_threshold_kb = 1;
        var ebuf: [64]u8 = undefined;
        var nbuf: [8]u8 = undefined;
        var v: [dim]f32 = undefined;
        for (0..n + 8) |i| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            var w = wire.Writer.init(&ebuf);
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "k");
            const val = try w.beginNested(2, 2);
            const kw = if (i >= n) "rare" else try std.mem.print(&nbuf, "v{d}", .{i % 40});
            try w.writeStringField(payload_mod.value_string, kw);
            try w.endNested(val);
            try w.endNested(entry);
            _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
        }
        try c.createPayloadIndex("k", .keyword);
        // Each block is linked with the payload lock released, so a payload
        // write is not held up for the whole phase.
        const Hook = struct {
            var blocks: usize = 0;
            var held: usize = 0;
            fn f(coll: *Collection) void {
                blocks += 1;
                if (coll.payload.index_lock.readers.load(.acquire) != 0) held += 1;
            }
        };
        Hook.blocks = 0;
        Hook.held = 0;
        c.payload_link_hook = Hook.f;
        try buildIndex(&c, .serial, 1);
        c.payload_link_hook = null;
        try testing.expectEqual(@as(usize, 0), Hook.held);
        const g = publishedGraph(&c).?;
        if (pm == null) {
            try testing.expectEqual(@as(usize, 40), Hook.blocks);
            var links: usize = 0;
            for (0..n) |i| {
                for (g.payloadLinks(@intCast(i))) |l| {
                    // A block's links stay inside its value.
                    try testing.expect(l < n and l % 40 == i % 40);
                    links += 1;
                }
            }
            try testing.expect(links > 0);
            for (n..n + 8) |i| try testing.expectEqual(@as(usize, 0), g.payloadLinks(@intCast(i)).len);
        } else {
            try testing.expectEqual(@as(usize, 0), g.payload_links.len);
        }
    }
}

test "a live insert into an m 0 graph leaves the point to the tail" {
    var c = try makeCollection(8, .euclid, 64);
    defer c.deinit();
    c.config.hnsw_m = 0;
    var prng = std.Random.DefaultPrng.init(0x11fe);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 32);
    try buildIndex(&c, .serial, 1);
    try tu.upsertRandom(&c, rnd, 8, 32, 1);
    liveInsert(&c, 32);
    try testing.expectEqual(@as(usize, 32), c.graph_count.load(.acquire));
}

test "m 0 builds no main graph, links each tenant as its own, and a tenant's walk finds its neighbours" {
    const dim = 8;
    const n = 2000;
    const tenants = 4;
    var prng = std.Random.DefaultPrng.init(0x7e4a);
    const rnd = prng.random();
    var c = try makeCollection(dim, .euclid, n);
    defer c.deinit();
    c.config.hnsw_m = 0;
    c.config.hnsw_payload_m = 16;
    c.config.hnsw_full_scan_threshold_kb = 1; // 32 points: every tenant is a block
    var ebuf: [64]u8 = undefined;
    var nbuf: [8]u8 = undefined;
    var v: [dim]f32 = undefined;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        var w = wire.Writer.init(&ebuf);
        const entry = try w.beginNested(3, 2);
        try w.writeStringField(1, "tenant");
        const val = try w.beginNested(2, 2);
        try w.writeStringField(payload_mod.value_string, try std.mem.print(&nbuf, "t{d}", .{i % tenants}));
        try w.endNested(val);
        try w.endNested(entry);
        _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
    }
    try c.createPayloadIndex("tenant", .keyword);
    try buildIndex(&c, .parallel, 2);
    const g = publishedGraph(&c).?;
    try testing.expectEqual(@as(usize, 0), g.level0.len);
    try testing.expectEqual(@as(usize, n), g.count);
    // A tenant of 500 is past the percolation cap a main graph would set
    // (`maxPayloadBlock`), and is linked all the same.
    for (0..n) |i| {
        const links = g.payloadLinks(@intCast(i));
        try testing.expect(links.len > 0);
        for (links) |l| try testing.expectEqual(i % tenants, l % tenants);
    }
    // The drainer links nothing into a graph with no stride, and the build's
    // quality line, which reads level 0, is skipped (it crashed the server).
    try testing.expect(!drainChunk(&c, 1));
    logGraphQuality(testing.allocator, g);

    const Tenant = struct {
        t: u32,
        fn pred(ctx: *const anyopaque, node: u32) bool {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            return node % tenants == self.t;
        }
    };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 64);
    defer scratch.deinit(testing.allocator);
    var hits: usize = 0;
    const queries = 20;
    for (0..queries) |qi| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        const t = Tenant{ .t = @intCast(qi % tenants) };
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = g, .scorer = .of(&probe) };
        var got_store: [10]Candidate = undefined;
        var got = heap.TopK.init(&got_store, 10);
        idx.searchFiltered(64, &scratch, &got, .{ .ctx = @ptrCast(&t), .pred = Tenant.pred });
        // An unfiltered walk has nothing to follow: the caller scans.
        var none_store: [10]Candidate = undefined;
        var none = heap.TopK.init(&none_store, 10);
        idx.searchFiltered(64, &scratch, &none, null);
        try testing.expectEqual(@as(usize, 0), none.len);

        var truth_store: [10]Candidate = undefined;
        var truth = heap.TopK.init(&truth_store, 10);
        var node: u32 = t.t;
        while (node < n) : (node += tenants) truth.push(.{ .id = node, .score = idx.scorer.call(idx.scorer.ctx, node) });
        const found = got.finish();
        for (found) |f| try testing.expectEqual(@as(u32, t.t), f.id % tenants);
        for (truth.finish()) |want| {
            for (found) |f| {
                if (f.id == want.id) hits += 1;
            }
        }
    }
    try testing.expect(hits * 100 >= queries * 10 * 95);
}

test "a multivector overwrite the store refuses leaves the point as it was" {
    const dim = 8;
    var c = try Collection.init(testing.allocator, "test", .{ .dim = dim, .metric = .euclid, .capacity = 4, .multivector = true });
    defer c.deinit();
    var flat: [2 * dim]f32 = @splat(1);
    _ = try c.upsertMultiWithPayload(.{ .num = 0 }, &flat, &.{}, 0);
    const too_many = try testing.allocator.alloc(f32, (c.multi.?.maxCount() + 1) * dim);
    defer testing.allocator.free(too_many);
    @memset(too_many, 2);
    try testing.expectError(Error.CapacityExceeded, c.upsertMultiWithPayload(.{ .num = 0 }, too_many, &.{}, 0));
    try testing.expectEqualSlices(f32, &flat, c.multi.?.get(0));
    try testing.expectEqualSlices(f32, flat[0..dim], c.space.row(0));
}

test "a multivector collection builds and searches its graph by MaxSim" {
    const dim = 8;
    const n = 1500;
    const per_point = 4;
    const per_query = 3;
    var prng = std.Random.DefaultPrng.init(0x3a51);
    const rnd = prng.random();
    var c = try Collection.init(testing.allocator, "test", .{ .dim = dim, .metric = .cosine, .capacity = n, .multivector = true });
    defer c.deinit();
    var flat: [per_point * dim]f32 = undefined;
    for (0..n) |i| {
        for (&flat) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsertMultiWithPayload(.{ .num = i }, &flat, &.{}, 0);
    }
    // Each sub-vector was normalised, the arena row is the first of them.
    const stored = c.multi.?.get(7);
    try testing.expectEqual(@as(usize, per_point * dim), stored.len);
    try testing.expectApproxEqAbs(@as(f32, 1), dist.similarity(.dot, stored[dim .. 2 * dim], stored[dim .. 2 * dim]), 1e-5);
    try testing.expectEqualSlices(f32, stored[0..dim], c.space.row(7));
    // A ragged set is refused, a dense vector is a set of one.
    try testing.expectError(Error.DimensionMismatch, c.upsertMultiWithPayload(.{ .num = n }, flat[0 .. dim + 1], &.{}, 0));
    try buildIndex(&c, .parallel, 2);
    try testing.expect(publishedGraph(&c) != null);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 64);
    defer scratch.deinit(testing.allocator);
    var hits: usize = 0;
    const queries = 20;
    var qraw: [per_query * dim]f32 = undefined;
    var qbuf: [per_query * dim]f32 = undefined;
    for (0..queries) |_| {
        for (&qraw) |*x| x.* = rnd.floatNorm(f32);
        const q = try c.prepareQuery(&qbuf, &qraw);
        var got_store: [10]Candidate = undefined;
        var got = heap.TopK.init(&got_store, 10);
        searchFiltered(&c, q, 64, .approximate, &scratch, null, &got);
        var truth_store: [10]Candidate = undefined;
        var truth = heap.TopK.init(&truth_store, 10);
        searchFiltered(&c, q, 64, .exact, null, null, &truth);
        const found = got.finish();
        const want = truth.finish();
        // The exact scan's best is the MaxSim of the query against its set.
        try testing.expectApproxEqAbs(multi_mod.maxSimFlat(.dot, dim, q, c.multi.?.get(want[0].id)), want[0].score, 1e-5);
        for (want) |w| for (found) |f| {
            if (f.id == w.id) hits += 1;
        };
    }
    try testing.expect(hits * 100 >= queries * 10 * 90);
}

test "a quantized build searches on codes, SQ8 choosing its edges on fp32, and the SQ8 code score is sound" {
    const dim = 64;
    var prng = std.Random.DefaultPrng.init(0xc0de);
    const rnd = prng.random();
    inline for (.{ quant_mod.Mode{ .binary = .one }, quant_mod.Mode.scalar }) |mode| {
        var c = try makeCollection(dim, .dot, 256);
        defer c.deinit();
        c.quant_mode = mode;
        try tu.upsertRandom(&c, rnd, dim, 0, 200);
        try buildIndex(&c, .serial, 1);
        const store = c.quant.load(.acquire).?;
        var cs: CodeScorer = undefined;
        const bound = cs.bind(&c, store);
        switch (mode) {
            .binary => try testing.expect(bound != null and bound.?.select == null),
            .scalar => {
                // Searched on codes, edges chosen on fp32.
                try testing.expect(bound != null and bound.?.select != null);
                // The kept SQ8 score tracks fp32's dot: rank agreement over
                // pairs against one base row.
                cs = .{ .store = store, .euclid = false };
                var agree: usize = 0;
                var pairs: usize = 0;
                for (1..60) |i| for (i + 1..60) |j| {
                    const qi = CodeScorer.sq8(@ptrCast(&cs), 0, @intCast(i));
                    const qj = CodeScorer.sq8(@ptrCast(&cs), 0, @intCast(j));
                    const ei = scoreStoredRaw(&c, 0, @intCast(i));
                    const ej = scoreStoredRaw(&c, 0, @intCast(j));
                    pairs += 1;
                    if ((qi > qj) == (ei > ej)) agree += 1;
                };
                try testing.expect(@as(f64, @floatFromInt(agree)) / @as(f64, @floatFromInt(pairs)) > 0.95);
            },
            else => unreachable,
        }
    }
    // Euclid has no binary code score.
    var e = try makeCollection(dim, .euclid, 16);
    defer e.deinit();
    e.quant_mode = .{ .binary = .one };
    var v: [dim]f32 = @splat(1);
    for (0..4) |i| _ = try e.upsert(.{ .num = i }, &v);
    try buildIndex(&e, .serial, 1);
    var cs: CodeScorer = undefined;
    try testing.expect(cs.bind(&e, e.quant.load(.acquire).?) == null);
}

test "fp32 rows are prefetched whole up to eight lines, and by their first past it" {
    // sift1m's 512-byte rows whole; laion's 2 KB and wider by their first line.
    try testing.expect(strideFor(128, .float32) <= Probe.whole_row_bytes);
    try testing.expect(strideFor(512, .float32) > Probe.whole_row_bytes);
    inline for (.{ 128, 512 }) |dim| {
        var c = try makeCollection(dim, .euclid, 16);
        defer c.deinit();
        var v: [dim]f32 = @splat(1);
        for (0..8) |i| _ = try c.upsert(.{ .num = i }, &v);
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &v, &buf);
        for (0..8) |i| Probe.prefetch(@ptrCast(&probe), @intCast(i));
    }
}

test "only an exact scan past the cache-sized regime waits for a slot" {
    // dbpedia-openai-1m's 6.1 GB scans are capped; sift1m's 0.5 GB and
    // h-and-m's 0.86 GB are not, where a cap measured slower.
    try testing.expect(exactScanCapped(990_000 * 1536 * 4));
    try testing.expect(!exactScanCapped(1_000_000 * 128 * 4));
    try testing.expect(!exactScanCapped(105_100 * 2048 * 4));
    try testing.expect(!exactScanCapped(0));
}

pub fn notDeleted(ctx: *const anyopaque, node: u32) bool {
    const coll: *const Collection = @ptrCast(@alignCast(ctx));
    return !coll.deleted.isSet(node);
}

test "index build flips the collection to Green and search uses the graph" {
    var c = try makeCollection(16, .euclid, 2048);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xbeef11);
    const rnd = prng.random();
    const n = 1000;
    try tu.upsertRandom(&c, rnd, 16, 0, n);

    // Before the build: no graph, count not indexed.
    try testing.expectEqual(IndexState.absent, c.index_state.load(.acquire));
    try testing.expectEqual(@as(usize, 0), c.graph_count.load(.acquire));

    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, n), c.graph_count.load(.acquire));
    try testing.expect(c.graph != null);

    // And the graph path agrees with brute force on most queries.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 2048, 256);
    defer scratch.deinit(testing.allocator);

    var hits: usize = 0;
    const queries = 100;
    const k = 10;
    for (0..queries) |_| {
        var q: [16]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var tb: [k]Candidate = undefined;
        var truth = heap.TopK.init(&tb, k);
        bruteForce(&c, &q, &truth);
        const t = truth.finish();

        var gb: [k]Candidate = undefined;
        var got = heap.TopK.init(&gb, k);
        search(&c, &q, 128, .approximate, &scratch, &got);
        hits += tu.countShared(got.finish(), t);
    }
    const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries * k));
    try testing.expect(recall > 0.95);
}

test "exact:true bypasses the graph even when one exists" {
    // §6.5: the exact path is the recall ground truth, so it must never
    // silently use the approximate index.
    var c = try makeCollection(8, .dot, 512);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x1234);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 200);
    try buildIndex(&c, .serial, 1);

    var q: [8]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var eb: [10]Candidate = undefined;
    var exact_out = heap.TopK.init(&eb, 10);
    search(&c, &q, 64, .exact, null, &exact_out);

    var bb: [10]Candidate = undefined;
    var brute = heap.TopK.init(&bb, 10);
    bruteForce(&c, &q, &brute);

    const e = exact_out.finish();
    const b = brute.finish();
    try testing.expectEqual(b.len, e.len);
    for (e, b) |x, y| try testing.expectEqual(y.id, x.id);
}

test "a vacuum leaves the deleted points out of the graph, at Qdrant's threshold" {
    var c = try makeCollection(8, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x7ac);
    const rnd = prng.random();
    const n = 2000;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);

    // A tenth deleted: under Qdrant's default 0.2, so no vacuum.
    for (0..n / 10) |i| _ = c.delete(.{ .num = i * 10 });
    try testing.expect(!vacuumDue(&c));
    try testing.expectEqual(Status.green, c.status());
    // A fifth: due, and the collection is Yellow until it has run.
    for (0..n / 10) |i| _ = c.delete(.{ .num = i * 10 + 1 });
    try testing.expect(vacuumDue(&c));
    try testing.expectEqual(Status.yellow, c.status());
    try buildIndex(&c, .parallel, 2);
    try testing.expect(!vacuumDue(&c));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 0), c.deleted_since_build.load(.acquire));

    // Nothing links a tombstone, and none is the entry point.
    const g = publishedGraph(&c).?;
    try testing.expect(!c.deleted.isSet(g.entry_point));
    for (0..n) |i| {
        if (c.deleted.isSet(i)) {
            try testing.expect(c.unlinked.isSet(i));
            try testing.expectEqual(hnsw.empty_neighbour, g.level0Slice(@intCast(i))[0]);
        }
        for (g.level0Slice(@intCast(i))) |nb| {
            if (nb == hnsw.empty_neighbour) break;
            try testing.expect(!c.deleted.isSet(nb));
        }
    }

    // And every live point is still found: its own vector's top-1.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 64);
    defer scratch.deinit(testing.allocator);
    var buf: [8]f32 = undefined;
    var hits: usize = 0;
    var live: usize = 0;
    for (0..n) |i| {
        if (c.deleted.isSet(i)) continue;
        live += 1;
        var gb: [1]Candidate = undefined;
        var got = heap.TopK.init(&gb, 1);
        search(&c, c.space.readInto(@intCast(i), &buf), 64, .approximate, &scratch, &got);
        if (got.len == 1 and got.items[0].id == i) hits += 1;
    }
    try testing.expect(hits * 100 >= live * 99);
}

test "a point the vacuum left out comes back at the tail; one deleted since, in place" {
    var c = try makeCollection(8, .euclid, 4096);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7ad);
    const rnd = prng.random();
    const n = 200;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .parallel, 2); // the vacuum
    try testing.expect(c.unlinked.isSet(0));

    // Left out: a new offset, the old one stays a tombstone, and it is found.
    var v = [_]f32{ 9, 9, 9, 9, 9, 9, 9, 9 };
    try testing.expectEqual(@as(u32, n), try c.upsert(.{ .num = 0 }, &v));
    try testing.expectEqual(@as(?u32, n), c.id_space.lookup(.{ .num = 0 }));
    try testing.expect(c.deleted.isSet(0));
    try testing.expectEqual(@as(usize, n / 2 + 1), c.count());
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 64);
    defer scratch.deinit(testing.allocator);
    var gb: [1]Candidate = undefined;
    var got = heap.TopK.init(&gb, 1);
    search(&c, &v, 64, .approximate, &scratch, &got);
    try testing.expectEqual(@as(u32, n), got.items[0].id);
    // Deleting it again and upserting once more lands it in place: the
    // tail offset was never left out of a graph.
    try testing.expect(c.delete(.{ .num = 0 }));
    try testing.expectEqual(@as(u32, n), try c.upsert(.{ .num = 0 }, &v));

    // Deleted after the vacuum, so still linked: revived in place.
    try testing.expect(c.delete(.{ .num = n - 1 }));
    try testing.expectEqual(@as(usize, 1), c.deleted_since_build.load(.acquire));
    try testing.expectEqual(@as(u32, n - 1), try c.upsert(.{ .num = n - 1 }, &v));
    try testing.expectEqual(@as(usize, 0), c.deleted_since_build.load(.acquire));
}

test "an extension after a vacuum does not count the tombstones the vacuum left out" {
    var c = try makeCollection(8, .euclid, 4096);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7ae);
    const rnd = prng.random();
    const n = 200;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .parallel, 2); // the vacuum
    try testing.expectEqual(@as(usize, 0), c.deleted_since_build.load(.acquire));

    // New points at the tail: the next build extends the vacuumed graph, and
    // the hundred tombstones it copies are still unlinked, not linked dead.
    try tu.upsertRandom(&c, rnd, 8, n, n);
    try buildIndex(&c, .parallel, 2);
    try testing.expectEqual(@as(usize, 0), c.deleted_since_build.load(.acquire));
    try testing.expect(!vacuumDue(&c));
}

test "deleted points are filtered from graph results without disconnecting it" {
    var c = try makeCollection(8, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x777);
    const rnd = prng.random();
    const n = 400;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .serial, 1);

    // Delete a quarter of the points.
    for (0..n / 4) |i| _ = c.delete(.{ .num = i * 4 });

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);

    var q: [8]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);
    var gb: [20]Candidate = undefined;
    var got = heap.TopK.init(&gb, 20);
    search(&c, &q, 128, .approximate, &scratch, &got);

    for (got.items[0..got.len]) |cand| {
        try testing.expect(!c.deleted.isSet(cand.id));
    }
    // The graph is still navigable: we still get results back.
    try testing.expect(got.len > 0);
}

test "a write keeps the graph and the pending tail is searched exhaustively" {
    // Pins the flag-off state machine: a write keeps the graph, the tail is
    // scanned, and the graph is dropped once the tail is worth rebuilding for.
    // `-Dlive-insert` deliberately removes the tail, so there is nothing here
    // to observe and the behaviour it would assert is the other arm's.
    if (build_options.live_insert) return error.SkipZigTest;
    // The old contract dropped the graph on any upsert, so one new point sent
    // every subsequent query through a brute force of the whole collection.
    // W11 measured that at 121 qps against 1,645 for an engine that indexes
    // incrementally. The graph is still correct for the points it covers.
    var c = try makeCollection(4, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rnd = prng.random();

    const indexed = 800;
    try tu.upsertRandom(&c, rnd, 4, 0, indexed);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));

    // A handful of new points: well under `rebuild_ratio`, so the graph stays.
    var target: [4]f32 = .{ 9, 9, 9, 9 };
    try tu.upsertRandom(&c, rnd, 4, indexed, 20);
    // The last point is the exact answer to `target`, and it is in the tail.
    const answer = try c.upsert(.{ .num = 9999 }, &target);

    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    try testing.expect(!needsRebuild(&c));
    // Green, with `graph_count < count()`: the tail is served exhaustively
    // so every answer is complete, which is what Qdrant reports for a small
    // unindexed segment and what bfb's `wait_index` loop needs to see. It was
    // Yellow, and since a tail this size never triggers a rebuild it stayed
    // Yellow forever, so any write after the first build wedged the poll.
    try testing.expectEqual(Status.green, c.status());
    try testing.expect(c.graph_count.load(.acquire) < c.count());

    // And the tail is found: exhaustive on the tail means recall is unaffected
    // by a point being outside the graph.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 128);
    defer scratch.deinit(testing.allocator);
    var gb: [8]Candidate = undefined;
    var got = heap.TopK.init(&gb, 5);
    search(&c, &target, 64, .approximate, &scratch, &got);
    // `finish` sorts best-first; `items[0]` before that is the heap root, which
    // for a keep-top-k heap is the *worst* of the k.
    const ranked = got.finish();
    try testing.expect(ranked.len > 0);
    try testing.expectEqual(answer, ranked[0].id);
}

test "a two-hop filtered walk returns only admitted, live points and keeps recall" {
    // ACORN-1 against the exact answer over the same bits, at two
    // selectivities, with tombstones among the admitted points: rejected
    // nodes are hopped through rather than scored, so a result the filter or
    // a tombstone rejects would mean the hop leaked one into the heap.
    const dim = 32;
    const n = 4000;
    var c = try makeCollection(dim, .euclid, n);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xac0e1);
    const rnd = prng.random();
    var v: [dim]f32 = undefined;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try buildIndex(&c, .serial, 1);
    for (0..n) |i| if (i % 97 == 0) {
        _ = c.delete(.{ .num = i });
    };

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 256);
    defer scratch.deinit(testing.allocator);
    var bits: [(n + 63) / 64]u64 = @splat(0);
    for ([_]u32{ 10, 50 }) |every| {
        @memset(&bits, 0);
        for (0..n) |i| if (rnd.uintLessThan(u32, every) == 0) {
            bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
        };
        const bctx = payload_mod.BitsCtx{ .bits = &bits, .bound = n };
        const k = 10;
        const queries = 60;
        var hits: usize = 0;
        var total: usize = 0;
        for (0..queries) |_| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            var tb: [k]Candidate = undefined;
            var truth = heap.TopK.init(&tb, k);
            searchSelected(&c, &v, &bits, n, &truth);
            const t = truth.finish();

            var gb: [k]Candidate = undefined;
            var got = heap.TopK.init(&gb, k);
            searchFiltered(&c, &v, 128, .approximate, &scratch, .{
                .pred = payload_mod.BitsCtx.pred,
                .ctx = &bctx,
                .two_hop = true,
            }, &got);
            const g = got.finish();
            try testing.expectEqual(t.len, g.len);
            for (g) |gc| {
                try testing.expect(payload_mod.testBit(&bits, gc.id));
                try testing.expect(!c.deleted.isSet(gc.id));
                for (t) |tc| {
                    if (tc.id == gc.id) {
                        hits += 1;
                        break;
                    }
                }
            }
            total += t.len;
        }
        const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total));
        try testing.expect(recall >= 0.9);
    }
}

test "a two-hop walk never returns a short list while enough admitted points exist" {
    // findings 55, laion 1111: W16's `similarity > x` ranges, which the
    // planner walks two-hop from 1/m0 of the collection up, came back with
    // fewer than 10 hits at ef 32. laion's `similarity` follows the image, so
    // the admitted set sits in one part of the space; here it is `v[0]` plus
    // noise over a threshold, from 33% of the points to fewer than `limit`.
    // Before the plain-walk retry (`hnsw.Index.searchFiltered`) up to half
    // of these queries came back empty.
    const dim = 8;
    const n = 8000;
    const limit = 10;
    var c = try makeCollection(dim, .euclid, n);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5107);
    const rnd = prng.random();
    const sims = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(sims);
    var v: [dim]f32 = undefined;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        sims[i] = v[0] + 0.5 * rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try buildIndex(&c, .parallel, 4);
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 256);
    defer scratch.deinit(testing.allocator);
    var bits: [(n + 63) / 64]u64 = undefined;
    for (0..40) |_| {
        // A threshold from the bulk to past the tail's last few points.
        const t = 0.5 + 3.0 * rnd.float(f32);
        @memset(&bits, 0);
        var admitted: usize = 0;
        for (sims, 0..) |s, i| if (s > t) {
            bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
            admitted += 1;
        };
        const bctx = payload_mod.BitsCtx{ .bits = &bits, .bound = n };
        const efs = [_]usize{ 32, 64, 128, 256 };
        const ef = efs[rnd.uintLessThan(usize, efs.len)];
        for (0..10) |_| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            var gb: [limit]Candidate = undefined;
            var got = heap.TopK.init(&gb, limit);
            searchFiltered(&c, &v, ef, .approximate, &scratch, .{
                .pred = payload_mod.BitsCtx.pred,
                .ctx = &bctx,
                .two_hop = true,
            }, &got);
            const g = got.finish();
            try testing.expectEqual(@min(limit, admitted), g.len);
            for (g) |gc| try testing.expect(payload_mod.testBit(&bits, gc.id));
        }
    }
}

test "a build asked to stop publishes nothing, on either path" {
    inline for (.{ BuildMode.serial, BuildMode.parallel }) |mode| {
        var c = try makeCollection(4, .dot, 4096);
        defer c.deinit();
        var v = [_]f32{ 1, 0, 0, 0 };
        for (0..2000) |i| _ = try c.upsert(.{ .num = i }, &v);
        c.drop_requested.store(true, .release);
        try testing.expectError(error.Cancelled, buildIndex(&c, mode, 4));
        try testing.expect(publishedGraph(&c) == null);
    }
}

test "the graph is only dropped once the tail is worth rebuilding for" {
    // Pins the flag-off state machine: a write keeps the graph, the tail is
    // scanned, and the graph is dropped once the tail is worth rebuilding for.
    // `-Dlive-insert` deliberately removes the tail, so there is nothing here
    // to observe and the behaviour it would assert is the other arm's.
    if (build_options.live_insert) return error.SkipZigTest;
    var c = try makeCollection(4, .dot, 4096);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    const indexed = 1000;
    for (0..indexed) |i| _ = try c.upsert(.{ .num = i }, &v);
    try buildIndex(&c, .serial, 1);

    // Just under the ratio: keep serving from the graph.
    // `invalidateIndex` is called by the API layer once per batch rather than
    // by `upsert` per point, a 1000-point batch should evaluate the rebuild
    // decision once, not a thousand times.
    const under = @as(usize, @intFromFloat(@as(f64, indexed) * rebuild_ratio)) - 5;
    for (0..under) |i| _ = try c.upsert(.{ .num = indexed + i }, &v);
    invalidateIndex(&c);
    try testing.expect(!needsRebuild(&c));
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));

    // Cross it: now a rebuild is worth the cores, so step aside for one.
    for (0..20) |i| _ = try c.upsert(.{ .num = indexed + under + i }, &v);
    invalidateIndex(&c);
    try testing.expect(needsRebuild(&c));
    try testing.expectEqual(IndexState.absent, c.index_state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());
}

test "concurrent upserts do not lose points or cross-wire ids" {
    // The worker pool (§6.1) runs `handler` on N threads pulling from one
    // shared queue, so nothing serialises two Upsert RPCs to the same
    // collection. Without `write_lock` this test loses points reliably: both
    // threads read the same `id_space.next`, both write the same row, and an
    // external id resolves to a stranger's vector.
    var c = try makeCollection(4, .dot, 4096);
    defer c.deinit();

    const threads = 4;
    const per = 500;
    const Worker = struct {
        fn run(coll: *Collection, base: usize) void {
            for (0..per) |i| {
                const id = base * per + i;
                // Each id gets a vector that encodes it, so a crossed mapping
                // is detectable rather than merely suspected.
                var v = [_]f32{ @floatFromInt(id), 1, 2, 3 };
                _ = coll.upsert(.{ .num = id }, &v) catch unreachable;
            }
        }
    };
    var handles: [threads]std.Thread = undefined;
    for (&handles, 0..) |*h, t| h.* = try std.Thread.spawn(.{}, Worker.run, .{ &c, t });
    for (handles) |h| h.join();

    try testing.expectEqual(@as(usize, threads * per), c.count());

    // Every id resolves, and resolves to *its own* vector.
    for (0..threads * per) |id| {
        const off = c.id_space.lookup(.{ .num = id }) orelse return error.PointLost;
        const row = c.space.row(off);
        try testing.expectEqual(@as(f32, @floatFromInt(id)), row[0]);
    }
}

test "points upserted during a build are not stranded outside the index" {
    // Two bugs, one on each side of this test. `invalidateIndex` used to act
    // only on `.ready`, so a point arriving mid-build left no trace: the
    // build published `.ready` with a stale count, `status()` stayed Yellow
    // forever, and `ensureIndexBuilding`'s `.absent -> .building` CAS could
    // never win again. The fix for that was a flag that sent *every* publish
    // with a write behind it to `.absent`, which threw away a correct graph
    // under sustained writes and brute-forced every query until the next
    // build, which the next write invalidated in turn (W11 never reached
    // `.ready`). The property is: the build publishes, the written point is
    // searchable at once through the tail scan, and the ratio decides.
    const dim = 4;
    const n = 400;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x57a1e);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, n);

    // `build_hook` runs on the build thread after the graph is built and
    // before it is published, exactly where an upsert during a build lands.
    const H = struct {
        var target: [dim]f32 = .{ 9, 9, 9, 9 };
        var appended: u32 = 0;
        fn one(coll: *Collection) void {
            appended = coll.upsert(.{ .num = 9999 }, &target) catch unreachable;
        }
    };
    c.build_hook = H.one;
    c.index_state.store(.building, .release);
    try buildIndex(&c, .serial, 1);
    c.build_hook = null;

    // Published, not thrown away: one point is under the ratio.
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    try testing.expectEqual(@as(usize, n), c.graph_count.load(.acquire));
    try testing.expectEqual(@as(usize, n + 1), c.count());
    try testing.expect(!needsRebuild(&c));
    // Green with `graph_count < count()`, the same answer as for a write
    // after publish (see "a write keeps the graph...").
    try testing.expectEqual(Status.green, c.status());
    try testing.expect(c.graph_count.load(.acquire) < c.count());

    // The point written during the build is found, via the tail scan.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);
    var gb: [8]Candidate = undefined;
    var got = heap.TopK.init(&gb, 5);
    search(&c, &H.target, 64, .approximate, &scratch, &got);
    const ranked = got.finish();
    try testing.expect(ranked.len > 0);
    try testing.expectEqual(H.appended, ranked[0].id);
}

test "the graph path returns a full page even with heavy tombstoning" {
    // Filtering tombstones *after* truncating to k returns short lists, so the
    // graph path and the exact path disagreed on result count, not just on
    // order. A client paging results sees a partial page and stops early.
    var c = try makeCollection(8, .euclid, 2048);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xd00d);
    const rnd = prng.random();
    const n = 1000;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .serial, 1);

    // 30% tombstones: enough that a k=10 query previously came back with ~7.
    for (0..n) |i| {
        if (i % 10 < 3) _ = c.delete(.{ .num = i });
    }

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 512);
    defer scratch.deinit(testing.allocator);

    const k = 10;
    for (0..25) |_| {
        var q: [8]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var gb: [64]Candidate = undefined;
        var got = heap.TopK.init(&gb, k);
        search(&c, &q, 64, .approximate, &scratch, &got);

        try testing.expectEqual(@as(usize, k), got.len);
        for (got.items[0..got.len]) |cand| try testing.expect(!c.deleted.isSet(cand.id));
    }
}

test "building an empty collection is Green immediately" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
}

test "an empty build leaves a state the first upsert can build from" {
    // The `n == 0` early return published `.ready` and skipped the rest of
    // the publish path, so a stale flag it never cleared left `.ready` over
    // no graph: Yellow, and no poll could start a build until another upsert
    // happened to invalidate. From `.ready`, the first upsert's
    // `invalidateIndex` must step aside.
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };

    c.index_state.store(.building, .release);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));

    // The first upsert after an empty build must trigger a build.
    _ = try c.upsert(.{ .num = 1 }, &v);
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.absent, c.index_state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());
    try testing.expectEqual(@as(?IndexState, null), c.index_state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic));
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 1), c.graph_count.load(.acquire));
}

// =========================================================================
// Storage datatypes (§5.4's working-set argument, as an element width)
// =========================================================================

test "uint8 storage keeps qdrant's saturating cast, all the way through ingest" {
    // The conversion is unit-tested in `dist/datatype.zig` against qdrant's own
    // pinned vector; this is the same values arriving through `upsert`, which
    // is where a client actually meets them.
    var c = try makeCollectionDt(6, .dot, .uint8, 4);
    defer c.deinit();

    var v = [_]f32{ -10.0, 1.0, 2.0, 3.0, 255.0, 300.0 };
    const off = try c.upsert(.{ .num = 1 }, &v);
    try testing.expectEqualSlices(u8, &[_]u8{ 0, 1, 2, 3, 255, 255 }, c.space.rowU8(off));

    // And a client that reads it back gets the clamped values, not the ones it
    // sent. Silent, and Qdrant's behaviour, which is why it is pinned here.
    var widened: [6]f32 = undefined;
    try testing.expectEqualSlices(
        f32,
        &[_]f32{ 0, 1, 2, 3, 255, 255 },
        c.space.readInto(off, &widened),
    );
}

test "a narrow datatype is a narrower arena, which is the whole point" {
    const dim = 768;
    var wide = try makeCollectionDt(dim, .dot, .float32, 1000);
    defer wide.deinit();
    var half = try makeCollectionDt(dim, .dot, .float16, 1000);
    defer half.deinit();
    var byte = try makeCollectionDt(dim, .dot, .uint8, 1000);
    defer byte.deinit();

    // §5.2's table: 3072 B/vector fp32, 1536 fp16, 768 uint8 at d=768.
    try testing.expectEqual(@as(usize, 3072), wide.space.stride);
    try testing.expectEqual(@as(usize, 1536), half.space.stride);
    try testing.expectEqual(@as(usize, 768), byte.space.stride);
    try testing.expectEqual(wide.space.arena.len / 2, half.space.arena.len);
    try testing.expectEqual(wide.space.arena.len / 4, byte.space.arena.len);
}

test "§8.3's ingest normalisation follows the storage type, not the metric alone" {
    const v = [_]f32{ 3, 4, 0, 0 };

    // fp32 cosine normalises at ingest, so the stored row is a unit vector and
    // the search path is a plain dot product.
    var f = try makeCollectionDt(4, .cosine, .float32, 4);
    defer f.deinit();
    var a = v;
    const off = try f.upsert(.{ .num = 1 }, &a);
    try testing.expectEqual(@as(usize, 1), f.normalized_count);
    try testing.expectApproxEqAbs(@as(f32, 0.6), f.space.row(off)[0], 1e-6);

    // uint8 cosine does not, and cannot: 0.6 would truncate to 0. Qdrant's
    // byte cosine preprocesses with the identity and divides by the norms at
    // query time instead, and this matches it.
    var b = try makeCollectionDt(4, .cosine, .uint8, 4);
    defer b.deinit();
    var bv = v;
    const boff = try b.upsert(.{ .num = 1 }, &bv);
    try testing.expectEqual(@as(usize, 0), b.normalized_count);
    try testing.expectEqualSlices(u8, &[_]u8{ 3, 4, 0, 0 }, b.space.rowU8(boff));
}

test "uint8 cosine scores match qdrant's formula, including its zero-norm case" {
    var c = try makeCollectionDt(4, .cosine, .uint8, 8);
    defer c.deinit();

    var a = [_]f32{ 3, 4, 0, 0 };
    var b = [_]f32{ 6, 8, 0, 0 }; // same direction, twice the length
    var z = [_]f32{ 0, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &a);
    const same_dir = try c.upsert(.{ .num = 2 }, &b);
    const zero = try c.upsert(.{ .num = 3 }, &z);

    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const q = [_]f32{ 3, 4, 0, 0 };
    const probe = Probe.init(&c, &q, &buf);

    // Parallel vectors: cosine 1.0 regardless of length, which is the property
    // that would have been destroyed by normalising into bytes.
    try testing.expectApproxEqAbs(@as(f32, 1.0), probe.scoreNode(same_dir), 1e-6);

    // `cosine_similarity_bytes` returns 0.0 for a zero norm rather than a NaN,
    // and a NaN here would poison the result heap's ordering.
    try testing.expectEqual(@as(f32, 0.0), probe.scoreNode(zero));
}

test "uint8 dot, euclid and manhattan are exact integers, not approximations" {
    var prng = std.Random.DefaultPrng.init(0x8b17);
    const rnd = prng.random();
    const dim = 96;

    for ([_]Metric{ .dot, .euclid, .manhattan }) |m| {
        var c = try makeCollectionDt(dim, m, .uint8, 16);
        defer c.deinit();

        var row: [dim]f32 = undefined;
        var qv: [dim]f32 = undefined;
        for (&row, &qv) |*x, *y| {
            x.* = @floatFromInt(rnd.int(u8));
            y.* = @floatFromInt(rnd.int(u8));
        }
        const off = try c.upsert(.{ .num = 1 }, &row);

        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &qv, &buf);

        var want: i32 = 0;
        for (row, qv) |x, y| {
            const a: i32 = @intFromFloat(x);
            const b: i32 = @intFromFloat(y);
            switch (m) {
                .dot => want += a * b,
                .euclid => want -= (a - b) * (a - b),
                .manhattan => want -= @intCast(@abs(a - b)),
                .cosine => unreachable,
            }
        }
        // Integer arithmetic end to end: exact equality, not a tolerance.
        try testing.expectEqual(@as(f32, @floatFromInt(want)), probe.scoreNode(off));
    }
}

test "float16 search finds the same neighbours as fp32 on data f16 can hold" {
    // f16 has an 11-bit significand, so this uses values it represents
    // exactly-ish and asks for the *ranking* to survive, which is what a
    // storage datatype has to promise.
    const dim = 64;
    const n = 300;
    var prng = std.Random.DefaultPrng.init(0x1f16);
    const rnd = prng.random();

    var wide = try makeCollectionDt(dim, .euclid, .float32, 512);
    defer wide.deinit();
    var half = try makeCollectionDt(dim, .euclid, .float16, 512);
    defer half.deinit();

    var vecs: [n][dim]f32 = undefined;
    for (&vecs, 0..) |*v, i| {
        for (v) |*x| x.* = rnd.floatNorm(f32);
        _ = try wide.upsert(.{ .num = i }, v);
        _ = try half.upsert(.{ .num = i }, v);
    }

    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var wb: [8]Candidate = undefined;
    var hb: [8]Candidate = undefined;
    var w_top = heap.TopK.init(&wb, 5);
    var h_top = heap.TopK.init(&hb, 5);
    bruteForce(&wide, &q, &w_top);
    bruteForce(&half, &q, &h_top);

    const wr = w_top.finish();
    const hr = h_top.finish();
    try testing.expectEqual(wr.len, hr.len);
    // The nearest neighbour must survive the storage conversion; the tail of
    // the list may reorder where f16 rounds two candidates together, and
    // pretending otherwise would make this test a lie about precision.
    try testing.expectEqual(wr[0].id, hr[0].id);
    var agree: usize = 0;
    for (hr) |h| {
        for (wr) |w| {
            if (w.id == h.id) agree += 1;
        }
    }
    try testing.expect(agree >= 4);
}

test "the graph builds and searches on every datatype" {
    const dim = 32;
    const n = 500;
    for ([_]dist.Datatype{ .float32, .float16, .uint8 }) |dt| {
        var c = try makeCollectionDt(dim, .euclid, dt, 1024);
        defer c.deinit();

        var prng = std.Random.DefaultPrng.init(0x9e3 + @as(u64, @backingInt(dt)));
        const rnd = prng.random();
        var target: [dim]f32 = undefined;
        for (&target) |*x| x.* = 200;

        for (0..n) |i| {
            var v: [dim]f32 = undefined;
            // Values inside u8's range so the same corpus is meaningful for
            // every datatype; a negative one would clamp to zero and the
            // comparison would be between different collections.
            for (&v) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 100));
            _ = try c.upsert(.{ .num = i }, &v);
        }
        const answer = try c.upsert(.{ .num = 9999 }, &target);
        try buildIndex(&c, .serial, 1);
        try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));

        var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
        defer scratch.deinit(testing.allocator);
        var gb: [16]Candidate = undefined;
        var got = heap.TopK.init(&gb, 5);
        search(&c, &target, 64, .approximate, &scratch, &got);

        const ranked = got.finish();
        try testing.expect(ranked.len > 0);
        try testing.expectEqual(answer, ranked[0].id);
    }
}

test "a dimension the query buffer cannot hold is refused at creation" {
    // fp32 converts nothing and is unaffected by the cap.
    var ok = try Collection.init(testing.allocator, "t", .{
        .dim = max_converted_dim + 1,
        .metric = .dot,
        .capacity = 1,
    });
    ok.deinit();

    try testing.expectError(Error.DimensionTooLargeForDatatype, Collection.init(
        testing.allocator,
        "t",
        .{ .dim = max_converted_dim + 1, .metric = .dot, .datatype = .float16, .capacity = 1 },
    ));
}

test "a rebuild after an append extends the graph, and an overwrite forces a full one" {
    // The guard that matters is the overwrite one. An extension keeps every
    // edge the published graph had, and a row overwritten in place sits in
    // that graph at the position its *old* vector occupied — so extending
    // over it would carry a wrong neighbour set forward silently, which is
    // the failure mode this whole project is built to refuse.
    var c = try makeCollection(16, .euclid, 4096);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xe5a17);
    const rnd = prng.random();
    var vec: [16]f32 = undefined;
    const put = struct {
        fn one(coll: *Collection, id: u64, v: []f32, r: std.Random) !void {
            for (v) |*x| x.* = r.floatNorm(f32);
            _ = try coll.upsert(.{ .num = id }, v);
        }
    }.one;

    for (0..400) |i| try put(&c, i, &vec, rnd);
    try buildIndex(&c, .parallel, 4);
    const first = publishedGraph(&c).?.count;
    try testing.expectEqual(@as(usize, 400), first);

    // Append: the next build must extend, and must not lose the old nodes.
    for (400..600) |i| try put(&c, i, &vec, rnd);
    try buildIndex(&c, .parallel, 4);
    const g2 = publishedGraph(&c).?;
    try testing.expectEqual(@as(usize, 600), g2.count);
    // Every point, old and new, still answers an exact self-query. A dropped
    // or mislinked prefix shows up here and nowhere else.
    var buf: [1]heap.Candidate = undefined;
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 600, 256);
    defer scratch.deinit(testing.allocator);
    for ([_]u32{ 0, 199, 399, 400, 599 }) |id| {
        var out = heap.TopK.init(&buf, 1);
        search(&c, c.space.row(id), 64, .approximate, &scratch, &out);
        const got = out.finish();
        try testing.expect(got.len == 1);
        try testing.expectEqual(id, got[0].id);
    }

    // Overwrite in place: `overwritten_since_build` is nonzero, so the next
    // build must NOT extend.
    try put(&c, 42, &vec, rnd);
    try testing.expect(c.overwritten_since_build.load(.acquire) > 0);
    try buildIndex(&c, .parallel, 4);
    try testing.expectEqual(@as(usize, 600), publishedGraph(&c).?.count);
    try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));
}

test "the previous graph is served while the collection has stepped aside and while it rebuilds" {
    // Pins the flag-off state machine: a write keeps the graph, the tail is
    // scanned, and the graph is dropped once the tail is worth rebuilding for.
    // `-Dlive-insert` deliberately removes the tail, so there is nothing here
    // to observe and the behaviour it would assert is the other arm's.
    if (build_options.live_insert) return error.SkipZigTest;
    // W11's mechanism (findings 25): once the tail crossed `rebuild_ratio`
    // the state left `.ready` and every query brute-forced the whole
    // collection until the rebuild published. The graph it had stepped
    // aside from was still correct for the rows it covered, and the tail is
    // scanned exhaustively on every path, so nothing was gained by not
    // traversing it. Pinned here: `.absent`-with-graph and `.building`
    // traverse, the tail is found, and a rebuild publishing under a reader
    // retires the old graph rather than freeing it.
    const dim = 16;
    const n = 600;
    // Euclid, so a stored vector's nearest neighbour is itself.
    var c = try makeCollection(dim, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5e7e);
    const rnd = prng.random();
    var stored = try testing.allocator.alloc(f32, 2 * n * dim);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    for (0..n) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    const g0 = c.graph.?;

    // Append past the ratio: the collection steps aside for a rebuild...
    for (n..2 * n) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.absent, c.index_state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());
    // The rows the graph covers are still indexed, and the count says so
    // rather than dropping to zero.
    try testing.expectEqual(@as(usize, n), c.graph_count.load(.acquire));
    // ...and still traverses the graph it had, rather than brute-forcing.
    try testing.expectEqual(SearchPath.graph, choosePath(&c, .approximate, .use));
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 128);
    defer scratch.deinit(testing.allocator);
    var results: [10]heap.Candidate = undefined;
    const Q = struct {
        fn top1(coll: *Collection, q: []const f32, sc: *hnsw.Index.Scratch, buf: []heap.Candidate) u32 {
            var top = heap.TopK.init(buf, 1);
            search(coll, q, 64, .approximate, sc, &top);
            return top.finish()[0].id;
        }
    };
    // An indexed point and a tail point both lead their own result.
    try testing.expectEqual(c.id_space.lookup(.{ .num = 7 }).?, Q.top1(&c, stored[7 * dim ..][0..dim], &scratch, &results));
    try testing.expectEqual(c.id_space.lookup(.{ .num = n + 5 }).?, Q.top1(&c, stored[(n + 5) * dim ..][0..dim], &scratch, &results));

    // Now a rebuild, held open by the hook while searches run against the
    // old graph from another thread, then released: the publish replaces
    // the pointer under those readers, and the old graph is retired, not
    // freed, for as long as one of them holds it.
    const H = struct {
        var gate = std.atomic.Value(bool).init(false);
        var in_hook = std.atomic.Value(bool).init(false);
        fn hook(_: *Collection) void {
            in_hook.store(true, .release);
            while (!gate.load(.acquire)) std.Thread.yield() catch {};
        }
        fn searcher(coll: *Collection, vecs: []const f32, failures: *std.atomic.Value(u32), stop: *std.atomic.Value(bool)) void {
            var sc = hnsw.Index.Scratch.init(testing.allocator, 4096, 128) catch {
                _ = failures.fetchAdd(1, .monotonic);
                return;
            };
            defer sc.deinit(testing.allocator);
            var buf: [10]heap.Candidate = undefined;
            var i: usize = 0;
            while (!stop.load(.acquire)) : (i += 1) {
                const id = (i * 37) % (2 * n);
                const got = Q.top1(coll, vecs[id * dim ..][0..dim], &sc, &buf);
                if (got != coll.id_space.lookup(.{ .num = id }).?) _ = failures.fetchAdd(1, .monotonic);
            }
        }
    };
    H.gate.store(false, .release);
    H.in_hook.store(false, .release);
    c.build_hook = H.hook;
    var failures = std.atomic.Value(u32).init(0);
    var stop = std.atomic.Value(bool).init(false);
    const t1 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &failures, &stop });
    const t2 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &failures, &stop });
    // The state machine the API layer drives: `.absent -> .building`, build,
    // publish.
    try testing.expect(c.index_state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic) == null);
    const builder = try std.Thread.spawn(.{}, struct {
        fn run(coll: *Collection) void {
            buildIndex(coll, .serial, 1) catch unreachable;
        }
    }.run, .{&c});
    while (!H.in_hook.load(.acquire)) std.Thread.yield() catch {};
    // Mid-build: still the old graph, still traversed.
    try testing.expectEqual(IndexState.building, c.index_state.load(.acquire));
    try testing.expectEqual(SearchPath.graph, choosePath(&c, .approximate, .use));
    try testing.expectEqual(g0, publishedGraph(&c).?);
    // Let it publish under the two readers.
    H.gate.store(true, .release);
    builder.join();
    c.build_hook = null;
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    try testing.expect(publishedGraph(&c).? != g0);
    // Readers keep going against the new graph for a moment, then stop.
    for (0..2000) |_| std.Thread.yield() catch {};
    stop.store(true, .release);
    t1.join();
    t2.join();
    try testing.expectEqual(@as(u32, 0), failures.load(.monotonic));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 2 * n), c.graph_count.load(.acquire));
    // Nothing holds the old graph now; the next rebuild's reclaim frees it.
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, 0), c.retired_graphs.items.len);
}

test "rebuilds do not accumulate retired graphs" {
    // Before reclamation existed this list grew by one graph per rebuild, and
    // at the headline capacity each one is ~181 MB.
    var c = try makeCollection(8, .dot, 4096);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    for (0..500) |i| _ = try c.upsert(.{ .num = i }, &v);

    for (0..5) |_| try buildIndex(&c, .serial, 1);

    // Every rebuild retires its predecessor and then reclaims it, because no
    // search is in flight in this test.
    try testing.expectEqual(@as(usize, 0), c.retired_graphs.items.len);
}

test "a graph in use by a search is not reclaimed" {
    var c = try makeCollection(8, .dot, 4096);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    for (0..200) |i| _ = try c.upsert(.{ .num = i }, &v);
    try buildIndex(&c, .serial, 1);

    // Stand in for a search that is inside `search` right now, holding the
    // pointer a rebuild is about to replace.
    const guard = SearchGuard.begin(&c);

    try buildIndex(&c, .serial, 1);
    // The reclaim ran and correctly declined: the old graph is still reachable
    // from the reader that has not returned.
    try testing.expectEqual(@as(usize, 1), c.retired_graphs.items.len);
    try testing.expectEqual(@as(usize, 0), reclaimRetired(&c));

    guard.end();
    // Once the reader is out, the same call frees it.
    try testing.expectEqual(@as(usize, 1), reclaimRetired(&c));
    try testing.expectEqual(@as(usize, 0), c.retired_graphs.items.len);
}

test "a quantized store is reclaimed on the same rule as the graph" {
    var c = try makeCollection(8, .dot, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5107);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 300);
    c.quant_mode = .scalar;
    try buildIndex(&c, .serial, 1);
    try buildIndex(&c, .serial, 1);

    // `buildIndex` re-quantizes on every build, so without reclamation this
    // grew a store per rebuild as well as a graph per rebuild.
    try testing.expectEqual(@as(usize, 0), c.retired_quant.items.len);
    try testing.expect(c.quant.load(.acquire) != null);
}

test "a search never sees half of one vector and half of another" {
    // W11's actual shape, which is not what its documentation said: bfb
    // assigns ids from `--offset` (0 by default), so uploading into a
    // populated collection *overwrites* rows rather than appending. An
    // overwrite is the one write that lands on a row a search may be reading,
    // and `upsert` takes the write lock while `search` deliberately does not.
    const dim = 64;
    var c = try makeCollection(dim, .dot, 16);
    defer c.deinit();

    var ones: [dim]f32 = @splat(1.0);
    var twos: [dim]f32 = @splat(2.0);
    _ = try c.upsert(.{ .num = 1 }, &ones);

    const Writer = struct {
        fn run(coll: *Collection, a: *[dim]f32, b: *[dim]f32, stop: *std.atomic.Value(bool)) void {
            var i: usize = 0;
            while (!stop.load(.acquire)) : (i += 1) {
                // Same id every time, so every write is an in-place overwrite.
                _ = coll.upsert(.{ .num = 1 }, if (i % 2 == 0) a else b) catch return;
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Writer.run, .{ &c, &ones, &twos, &stop });

    // A dot product against an all-ones query is `Σ row`, so a consistent read
    // is dim*1 or dim*2 and nothing else. A torn read lands in between, and
    // without the version guard it does: the vector spans eight cache lines at
    // this dimension, so there is plenty of room to catch a write mid-flight.
    var q: [dim]f32 = @splat(1.0);
    var torn: usize = 0;
    var reads: usize = 0;
    while (reads < 20_000) : (reads += 1) {
        var buf: [4]Candidate = undefined;
        var out = heap.TopK.init(&buf, 1);
        // Under the guard every search holds: the first overwrite's drain
        // waits out a scan that read the flag as clear, which is the only
        // thing keeping that scan's unversioned row read whole.
        const guard = SearchGuard.begin(&c);
        bruteForce(&c, &q, &out);
        guard.end();
        const got = out.finish();
        if (got.len == 0) continue;
        const s = got[0].score;
        if (s != dim * 1.0 and s != dim * 2.0) torn += 1;
    }
    stop.store(true, .release);
    t.join();

    try testing.expectEqual(@as(usize, 0), torn);
}

test "an appended point is never visible before its vector is" {
    // `count()` is a reader's only bound, so publishing an offset before its
    // row is written let a search score a zeroed row and a build wire a zero
    // vector into the graph. Reserve, write, then publish.
    const dim = 32;
    var c = try makeCollection(dim, .dot, 4096);
    defer c.deinit();

    const Appender = struct {
        fn run(coll: *Collection, stop: *std.atomic.Value(bool)) void {
            var v: [dim]f32 = @splat(3.0);
            var i: usize = 0;
            while (!stop.load(.acquire) and i < 4000) : (i += 1) {
                _ = coll.upsert(.{ .num = i }, &v) catch return;
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Appender.run, .{ &c, &stop });

    // Every published row holds 3.0 in every component, so `Σ row` against an
    // all-ones query is exactly 3*dim. A zero row would score 0.
    var q: [dim]f32 = @splat(1.0);
    var zeros: usize = 0;
    var reads: usize = 0;
    while (reads < 20_000) : (reads += 1) {
        var buf: [4]Candidate = undefined;
        var out = heap.TopK.init(&buf, 1);
        bruteForce(&c, &q, &out);
        const got = out.finish();
        if (got.len > 0 and got[0].score != 3.0 * dim) zeros += 1;
    }
    stop.store(true, .release);
    t.join();

    try testing.expectEqual(@as(usize, 0), zeros);
}

test "uint8 cosine: prepareQuery leaves the query raw, so scores are Qdrant's" {
    // `prepareQuery` asked the metric alone and normalised, and `Probe.init`
    // then truncated the unit query to bytes: every component but the largest
    // became 0 and every score was 0. The rule is the datatype's.
    var c = try makeCollectionDt(4, .cosine, .uint8, 8);
    defer c.deinit();

    var a = [_]f32{ 3, 4, 0, 0 };
    var b = [_]f32{ 0, 0, 5, 12 };
    const off_a = try c.upsert(.{ .num = 1 }, &a);
    const off_b = try c.upsert(.{ .num = 2 }, &b);

    var scratch: [4]f32 = undefined;
    const q = try c.prepareQuery(&scratch, &[_]f32{ 6, 8, 0, 0 });
    // Untouched: the same slice back, not a normalised copy.
    try testing.expectEqual(@as(f32, 6), q[0]);

    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const probe = Probe.init(&c, q, &buf);
    // Qdrant's `cosine_similarity_bytes`: dot / sqrt(Σq² Σr²), by hand.
    // q=(6,8,0,0), a=(3,4,0,0): 50 / sqrt(100*25) = 1.0.
    try testing.expectApproxEqAbs(@as(f32, 1.0), probe.scoreNode(off_a), 1e-6);
    // b=(0,0,5,12): 0 / ... = 0.
    try testing.expectEqual(@as(f32, 0.0), probe.scoreNode(off_b));

    // And through the search entry point, the parallel vector wins.
    var top_storage: [2]Candidate = undefined;
    var top = heap.TopK.init(&top_storage, 2);
    search(&c, q, 16, .approximate, null, &top);
    const got = top.finish();
    try testing.expectEqual(off_a, got[0].id);
    try testing.expectApproxEqAbs(@as(f32, 1.0), got[0].score, 1e-6);
}

test "an in-place overwrite counts toward the rebuild and is searched at its new position" {
    // bfb's default upload into a populated collection is all overwrites
    // (ids from `--offset` 0), and `needsRebuild` counted only the appended
    // tail, `total - graph.count`, which an overwrite leaves at zero. So a
    // collection could have every point moved and never rebuild.
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x0ae2);
    const rnd = prng.random();
    const n = 500;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));

    // Move one point far away from everything.
    var far: [dim]f32 = @splat(50.0);
    const moved = try c.upsert(.{ .num = 7 }, &far);
    try testing.expectEqual(@as(usize, 1), c.overwritten_since_build.load(.acquire));
    // One point in 500 is under the ratio: still Green, still served from
    // the graph, and correctly, because the scorer reads the arena.
    try testing.expect(!needsRebuild(&c));
    try testing.expectEqual(Status.green, c.status());

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);

    // Near the new position: exact and approximate both put the moved point
    // first. The graph reaches it through its old edges, ranks it by its new
    // vector.
    {
        var eb: [5]Candidate = undefined;
        var exact = heap.TopK.init(&eb, 5);
        search(&c, &far, 64, .exact, null, &exact);
        var gb: [5]Candidate = undefined;
        var approx = heap.TopK.init(&gb, 5);
        search(&c, &far, 64, .approximate, &scratch, &approx);
        try testing.expectEqual(moved, exact.finish()[0].id);
        try testing.expectEqual(moved, approx.finish()[0].id);
    }

    // Now overwrite enough points to cross the ratio: `needsRebuild` flips
    // and `invalidateIndex` steps aside, exactly as for an appended tail.
    const enough = @as(usize, @intFromFloat(@as(f64, n) * rebuild_ratio)) + 1;
    for (0..enough) |i| {
        var v: [dim]f32 = @splat(@floatFromInt(100 + i));
        _ = try c.upsert(.{ .num = 100 + i }, &v);
    }
    try testing.expect(needsRebuild(&c));
    try testing.expectEqual(Status.yellow, c.status());
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.absent, c.index_state.load(.acquire));

    // After the rebuild the counter is reset, the collection is Green again,
    // and exact and approximate agree near the moved point and near where it
    // used to be (nothing is there any more, so the two must agree that the
    // moved point is *not* the answer).
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
    var scratch2 = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch2.deinit(testing.allocator);
    {
        var eb: [5]Candidate = undefined;
        var exact = heap.TopK.init(&eb, 5);
        search(&c, &far, 64, .exact, null, &exact);
        var gb: [5]Candidate = undefined;
        var approx = heap.TopK.init(&gb, 5);
        search(&c, &far, 64, .approximate, &scratch2, &approx);
        try testing.expectEqual(moved, exact.finish()[0].id);
        try testing.expectEqual(moved, approx.finish()[0].id);
    }
}

test "an overwrite re-encodes the quantized row in place" {
    // Stage 1 of the quantized path scores on codes. A moved point whose
    // codes still described its old vector would be admitted to the rescore
    // set on the strength of a position it no longer holds, so a query at
    // its new position could miss it entirely.
    for ([_]quant_mod.Mode{ .scalar, .{ .binary = .one }, .{ .product = .x4 }, .{ .turbo = .b4 } }) |mode| {
        const dim = 16;
        var c = try makeCollection(dim, .dot, 1024);
        defer c.deinit();
        var prng = std.Random.DefaultPrng.init(0x0ec0de);
        const rnd = prng.random();
        for (0..400) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.floatNorm(f32) * 0.1;
            _ = try c.upsert(.{ .num = i }, &v);
        }
        c.quant_mode = mode;
        try buildIndex(&c, .serial, 1);
        const store = c.quant.load(.acquire).?;

        // Move point 3 to a corner and query there: it must come back first
        // through the quantized path, which it cannot unless its codes moved
        // with it. Compare its stage-1 score against a stale copy taken
        // before the move.
        var scratch = try quantized.QueryScratch.init(testing.allocator, dim, 64);
        defer scratch.deinit(testing.allocator);
        var target: [dim]f32 = @splat(1.0);
        const q = try quantized.prepareQuery(store, .dot, &target, &scratch, testing.allocator);
        const before = quantized.Query.score(@ptrCast(&q), 3);
        const moved = try c.upsert(.{ .num = 3 }, &target);
        try testing.expectEqual(@as(u32, 3), moved);
        const after = quantized.Query.score(@ptrCast(&q), 3);
        try testing.expect(after > before);
        try testing.expectEqual(@as(usize, 1), c.overwritten_since_build.load(.acquire));
    }
}

test "the quantized store is published as one pointer and retired, never freed, under a reader" {
    var c = try makeCollection(8, .dot, 512);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x9a1);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 200);
    try testing.expect(c.quant.load(.acquire) == null);
    c.quant_mode = .scalar;
    try buildIndex(&c, .serial, 1);
    const first = c.quant.load(.acquire).?;
    try testing.expect(first.* == .scalar);

    // A reader that loaded `first` and is still scoring against it.
    const guard = SearchGuard.begin(&c);
    c.quant_mode = .{ .binary = .one };
    try buildIndex(&c, .serial, 1);
    const second = c.quant.load(.acquire).?;
    try testing.expect(second != first);
    try testing.expect(second.* == .binary);
    // The reader's store is intact and reachable, on the retired list.
    try testing.expectEqual(@as(usize, 1), c.retired_quant.items.len);
    try testing.expectEqual(first, c.retired_quant.items[0]);
    try testing.expect(first.* == .scalar);
    try testing.expectEqual(@as(usize, 0), reclaimRetired(&c));
    guard.end();
    // The store and the graph retired with it.
    try testing.expectEqual(@as(usize, 2), reclaimRetired(&c));
}

test "an overwrite in the builder's read-to-publish window lands in the published codes and counter" {
    // `buildIndex` reads the arena, quantizes, then publishes. A row
    // overwritten between the read and the publish used to be re-encoded
    // into the store about to be *retired*, and the pending counter was then
    // reset to zero, so the published store described the old vector and
    // nothing said the graph was out of date. `build_hook` runs exactly in
    // that window, on the build thread, so the race is deterministic.
    const dim = 16;
    const n = 400;
    const H = struct {
        var far: [dim]f32 = @splat(3.0);
        var moved: usize = 0;
        fn hook(c: *Collection) void {
            // Overwrite `moved` rows the builder has already read.
            for (0..moved) |i| _ = c.upsert(.{ .num = i }, &far) catch unreachable;
        }
    };
    for ([_]usize{ 1, @as(usize, @intFromFloat(@as(f64, n) * rebuild_ratio)) + 1 }) |moved| {
        var c = try makeCollection(dim, .dot, 1024);
        defer c.deinit();
        var prng = std.Random.DefaultPrng.init(0x0b5e);
        const rnd = prng.random();
        for (0..n) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.floatNorm(f32) * 0.1;
            _ = try c.upsert(.{ .num = i }, &v);
        }
        c.quant_mode = .scalar;
        try buildIndex(&c, .serial, 1);
        try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));

        H.moved = moved;
        c.build_hook = H.hook;
        try buildIndex(&c, .serial, 1);
        c.build_hook = null;

        // The published store's codes for the moved rows are the codes of
        // the *new* vector.
        const store = c.quant.load(.acquire).?;
        var want: [dim]u8 = undefined;
        quant_mod.scalar.encode(store.scalar.params, &want, &H.far);
        for (0..moved) |i| try testing.expectEqualSlices(u8, &want, store.scalar.row(@intCast(i)));
        // And the counter says so, so `needsRebuild` and `status` see it.
        try testing.expectEqual(moved, c.overwritten_since_build.load(.acquire));
        try testing.expectEqual(moved > 1, needsRebuild(&c));
        try testing.expectEqual(if (moved > 1) Status.yellow else Status.green, c.status());
        try testing.expectEqual(@as(usize, 0), c.overwrite_log.rows.count());
        try testing.expect(!c.overwrite_log.active);

        // A build with nothing in the window publishes clean.
        try buildIndex(&c, .serial, 1);
        try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));
        try testing.expectEqual(Status.green, c.status());
    }
}

test "a build that cannot quantize publishes neither the graph nor a store over the old one" {
    // `quantize` inside `buildIndex` was `catch {}`: on OOM the graph went
    // out over the previous build's codes, which are zero for every row
    // appended since, and the collection kept answering as quantized. Sweep
    // the failure point over every allocation of a rebuild: whichever one
    // fails, the collection must still serve exactly the graph and store it
    // served before, and leak nothing (`testing.allocator` underneath).
    const dim = 8;
    var fa = std.testing.FailingAllocator.init(testing.allocator, .{});
    var c = try Collection.init(fa.allocator(), "oom", .{ .dim = dim, .metric = .dot, .capacity = 512 });
    defer {
        fa.fail_index = std.math.maxInt(usize);
        c.deinit();
    }
    c.quant_mode = .scalar;
    var prng = std.Random.DefaultPrng.init(0x00f);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 100);
    try buildIndex(&c, .serial, 1);
    const g0 = c.graph.?;
    const s0 = c.quant.load(.acquire).?;
    // The one allocation a build is allowed to fail without reporting it:
    // retiring the replaced graph keeps it alive rather than freeing it
    // (bounded, by design). Reserve it so the sweep's leak check is exact.
    try c.retired_graphs.ensureUnusedCapacity(c.alloc, 1);

    // Append a tail so the new store's codes would differ from the old.
    for (100..140) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }

    var k: usize = 0;
    var failed_at_least_once = false;
    while (true) : (k += 1) {
        fa.alloc_index = 0;
        fa.fail_index = k;
        fa.has_induced_failure = false;
        if (buildIndex(&c, .serial, 1)) |_| {
            // Success only once no allocation of the build was denied.
            try testing.expect(!fa.has_induced_failure);
            try testing.expect(c.graph.? != g0);
            try testing.expect(c.quant.load(.acquire).? != s0);
            break;
        } else |e| {
            failed_at_least_once = true;
            try testing.expectEqual(error.OutOfMemory, e);
            try testing.expectEqual(g0, c.graph.?);
            try testing.expectEqual(s0, c.quant.load(.acquire).?);
            try testing.expect(!c.overwrite_log.active);
        }
    }
    try testing.expect(failed_at_least_once);
    try testing.expect(k > 3);
}

test "a build outrun by ingest steps aside on its own, per point and not only per batch" {
    // The API layer's per-batch `invalidateIndex` can run while the build is
    // still `.building`, in which case it records nothing, and no further
    // write need ever arrive. So the build itself must make the rebuild
    // decision after publishing, under the write lock the writes took, or a
    // tail past the ratio sits `.ready`, Yellow, with `ensureIndexBuilding`
    // early-outing on `.ready` and no build ever starting again.
    var c = try makeCollection(4, .dot, 1024);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    const n = 200;
    for (0..n) |i| _ = try c.upsert(.{ .num = i }, &v);

    const H = struct {
        var far: [4]f32 = .{ 0, 1, 0, 0 };
        fn many(coll: *Collection) void {
            // Past `rebuild_ratio`, all during the build.
            const extra = @as(usize, @intFromFloat(@as(f64, n) * rebuild_ratio)) + 1;
            for (0..extra) |i| _ = coll.upsert(.{ .num = n + i }, &far) catch unreachable;
        }
    };
    c.build_hook = H.many;
    c.index_state.store(.building, .release);
    try buildIndex(&c, .serial, 1);
    c.build_hook = null;

    // The build published (the graph is there and counted) and then stepped
    // aside for the rebuild the tail warrants, without an `invalidateIndex`
    // from anyone else.
    try testing.expect(c.graph != null);
    try testing.expectEqual(@as(usize, n), c.graph_count.load(.acquire));
    try testing.expect(needsRebuild(&c));
    try testing.expectEqual(IndexState.absent, c.index_state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());

    // So the next poll wins `.absent -> .building` and that build covers
    // every point.
    try testing.expectEqual(@as(?IndexState, null), c.index_state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic));
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    try testing.expectEqual(c.count(), c.graph_count.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
}

test "tombstones among the nearest do not shorten the page when ef equals limit" {
    // Filtering the `ef` results after the traversal returned `ef - d` when
    // `d` of them were deleted, so with `ef == limit` a client asking for 20
    // got 20 minus however many of the true nearest had been deleted, while
    // plenty of live points existed. Tombstones are now skipped as the result
    // heap is filled, so it holds `ef` live points.
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xdead);
    const rnd = prng.random();
    const n = 500;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    try buildIndex(&c, .serial, 1);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);

    const k = 20;
    for (0..10) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        // Delete the 10 nearest, found exactly.
        var tb: [10]Candidate = undefined;
        var truth = heap.TopK.init(&tb, 10);
        bruteForce(&c, &q, &truth);
        for (truth.finish()) |t| _ = c.delete(c.id_space.external(t.id));

        var gb: [k]Candidate = undefined;
        var got = heap.TopK.init(&gb, k);
        // `ef == limit`, the case where a post-hoc filter is guaranteed short.
        search(&c, &q, k, .approximate, &scratch, &got);
        try testing.expectEqual(@as(usize, k), got.len);
        for (got.items[0..got.len]) |cand| try testing.expect(!c.deleted.isSet(cand.id));
    }
}

test "a gathered scan returns exactly what the same queries return one at a time" {
    // The property the gather rests on: reading a row once for K queries must
    // not change any of their answers. Randomised rather than crafted, because
    // the failure mode is an indexing slip that shows on one arrival order.
    const dim = 16;
    var c = try makeCollection(dim, .euclid, 2048);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x9A7E);
    const rnd = prng.random();
    const n = 700;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    // A tombstone among the data, since the gather skips them once per row and
    // the single-query scan skips them per query: the two must still agree.
    _ = c.delete(.{ .num = 3 });
    _ = c.delete(.{ .num = 404 });

    const stride = probeScratchStride(&c);
    const scratch = try testing.allocator.alignedAlloc(u8, .fromByteUnits(Probe.buffer_align), max_gather * stride);
    defer testing.allocator.free(scratch);

    const k = 10;
    for (1..max_gather + 1) |batch| {
        var qs: [max_gather][dim]f32 = undefined;
        var q_slices: [max_gather][]const f32 = undefined;
        for (0..batch) |i| {
            for (&qs[i]) |*x| x.* = rnd.floatNorm(f32);
            q_slices[i] = &qs[i];
        }

        var gathered_store: [max_gather][k]Candidate = undefined;
        var gathered: [max_gather]heap.TopK = undefined;
        var gathered_ptrs: [max_gather]*heap.TopK = undefined;
        for (0..batch) |i| {
            gathered[i] = heap.TopK.init(&gathered_store[i], k);
            gathered_ptrs[i] = &gathered[i];
        }
        bruteForceRangeMulti(&c, q_slices[0..batch], 0, @intCast(c.id_space.count()), null, scratch, gathered_ptrs[0..batch]);

        for (0..batch) |i| {
            var one_store: [k]Candidate = undefined;
            var one = heap.TopK.init(&one_store, k);
            bruteForce(&c, q_slices[i], &one);
            const want = one.finish();
            const got = gathered[i].finish();
            try testing.expectEqual(want.len, got.len);
            for (want, got) |w, g| {
                try testing.expectEqual(w.id, g.id);
                try testing.expectEqual(w.score, g.score);
            }
        }
    }
}

test "a gathered scan honours a filter the same way one query at a time does" {
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x1234);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 300);

    // Admit the even offsets only, which is the shape a payload index gives.
    const Even = struct {
        fn pred(_: *const anyopaque, id: u32) bool {
            return id % 2 == 0;
        }
    };
    const sentinel: u8 = 0;
    const filter: hnsw.Index.Filter = .{ .ctx = &sentinel, .pred = Even.pred };

    const stride = probeScratchStride(&c);
    const scratch = try testing.allocator.alignedAlloc(u8, .fromByteUnits(Probe.buffer_align), 4 * stride);
    defer testing.allocator.free(scratch);

    var qs: [4][dim]f32 = undefined;
    var q_slices: [4][]const f32 = undefined;
    for (0..4) |i| {
        for (&qs[i]) |*x| x.* = rnd.floatNorm(f32);
        q_slices[i] = &qs[i];
    }
    const k = 5;
    var store: [4][k]Candidate = undefined;
    var tops: [4]heap.TopK = undefined;
    var ptrs: [4]*heap.TopK = undefined;
    for (0..4) |i| {
        tops[i] = heap.TopK.init(&store[i], k);
        ptrs[i] = &tops[i];
    }
    bruteForceRangeMulti(&c, &q_slices, 0, @intCast(c.id_space.count()), filter, scratch, &ptrs);

    for (0..4) |i| {
        var one_store: [k]Candidate = undefined;
        var one = heap.TopK.init(&one_store, k);
        bruteForceRangeFiltered(&c, q_slices[i], 0, @intCast(c.id_space.count()), filter, &one);
        for (one.finish(), tops[i].finish()) |w, g| {
            try testing.expectEqual(w.id, g.id);
            try testing.expectEqual(w.score, g.score);
        }
        // And the filter actually bit.
        for (tops[i].finish()) |g| try testing.expect(g.id % 2 == 0);
    }
}

test "a graph covering more than the reader's snapshot returns a point twice" {
    // The hazard P2 item 5 has to close, and the half the search path does not
    // already anticipate. Its comment names the *invisible* case: a node
    // "linked into the graph after this query traversed, counted before this
    // query scanned the tail, and therefore in neither". The mirror case is a
    // node in *both*: the reader's `covered` snapshot is behind, so the tail
    // scan covers `[covered, total)` while the traversal reaches the same node
    // through edges that already exist. `heap.TopK.push` does not deduplicate,
    // so the client gets one point twice.
    //
    // Today this cannot happen, because a rebuild publishes a whole new graph
    // and `count` never moves under a reader. It becomes reachable the moment
    // anything inserts into a live graph, which is what item 5 proposes. The
    // requirement it implies is that the traversal be bounded by the reader's
    // own snapshot, so every node belongs to exactly one of the two regions.
    //
    // This test constructs the window directly rather than racing for it, by
    // searching with a `covered` behind what the graph holds.
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 512);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xD0B1E);
    const rnd = prng.random();
    const n = 200;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    try buildIndex(&c, .serial, 1);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 512, 64);
    defer scratch.deinit(testing.allocator);

    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    // The graph covers all 200. A reader whose snapshot says 100 scans
    // [100, 200) exhaustively *and* traverses a graph that holds them.
    const covered: u32 = 100;
    var store: [32]Candidate = undefined;
    var out = heap.TopK.init(&store, 32);
    {
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = c.graph.?, .scorer = .of(&probe) };
        idx.searchFiltered(64, &scratch, &out, null);
        scanPendingTail(&c, &q, covered, null, &out);
    }

    // At least one id appears twice, which is the defect this pins.
    const got = out.finish();
    var seen = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen.deinit();
    var dupes: usize = 0;
    for (got) |cand| {
        const e = try seen.getOrPut(cand.id);
        if (e.found_existing) dupes += 1;
    }
    try testing.expect(dupes > 0);

    // And the shape of the fix: bounding the traversal to the reader's own
    // snapshot puts every node in exactly one region, so nothing repeats.
    var one_region_store: [32]Candidate = undefined;
    var one_region = heap.TopK.init(&one_region_store, 32);
    {
        const Bound = struct {
            limit: u32,
            fn pred(ctx: *const anyopaque, node: u32) bool {
                const self: *const @This() = @ptrCast(@alignCast(ctx));
                return node < self.limit;
            }
        };
        const b = Bound{ .limit = covered };
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = c.graph.?, .scorer = .of(&probe) };
        idx.searchFiltered(64, &scratch, &one_region, .{ .ctx = @ptrCast(&b), .pred = Bound.pred });
        scanPendingTail(&c, &q, covered, null, &one_region);
    }
    var seen2 = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen2.deinit();
    for (one_region.finish()) |cand| {
        const e = try seen2.getOrPut(cand.id);
        try testing.expect(!e.found_existing);
    }

    // The form the search path uses: `Index.bound`, which neither scores nor
    // routes through a node past the snapshot.
    var bounded_store: [32]Candidate = undefined;
    var bounded_out = heap.TopK.init(&bounded_store, 32);
    {
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = c.graph.?, .scorer = .of(&probe), .bound = covered };
        idx.searchFiltered(64, &scratch, &bounded_out, null);
        scanPendingTail(&c, &q, covered, null, &bounded_out);
    }
    var seen3 = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen3.deinit();
    for (bounded_out.finish()) |cand| {
        const e = try seen3.getOrPut(cand.id);
        try testing.expect(!e.found_existing);
    }
}

test "live insertion keeps every appended point findable exactly once" {
    // The whole point of the flag, and the two failures it must not have: a
    // point that is in neither region (invisible) or in both (returned twice).
    // Compiled out unless `-Dlive-insert=true`, because with the flag off the
    // graph never grows under a reader and there is nothing to test.
    if (!build_options.live_insert) return error.SkipZigTest;

    const dim = 8;
    var c = try makeCollection(dim, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x11FE);
    const rnd = prng.random();

    const built = 800;
    try tu.upsertRandom(&c, rnd, dim, 0, built);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, built), c.graph.?.count);

    // Append past the built graph. With the flag on these join it directly.
    const appended = 400;
    for (built..built + appended) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    // The graph grew with the collection: no pending tail is left.
    try testing.expectEqual(@as(usize, built + appended), c.graph.?.count);
    try testing.expectEqual(@as(usize, built + appended), c.count());

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 256);
    defer scratch.deinit(testing.allocator);

    var dupes: usize = 0;
    var missing: usize = 0;
    for (0..60) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var store: [24]Candidate = undefined;
        var out = heap.TopK.init(&store, 24);
        search(&c, &q, 256, .approximate, &scratch, &out);

        var seen = std.AutoHashMap(u32, void).init(testing.allocator);
        defer seen.deinit();
        for (out.finish()) |cand| {
            const e = try seen.getOrPut(cand.id);
            if (e.found_existing) dupes += 1;
        }

        // Against the exact answer: an appended point must be reachable, not
        // merely present. The graph is approximate, so compare the top-1, which
        // a 256-wide search over 1200 points must not miss.
        var tb: [1]Candidate = undefined;
        var truth = heap.TopK.init(&tb, 1);
        bruteForce(&c, &q, &truth);
        const want = truth.finish()[0].id;
        var found = false;
        for (out.finish()) |cand| {
            if (cand.id == want) found = true;
        }
        if (!found) missing += 1;
    }
    try testing.expectEqual(@as(usize, 0), dupes);
    try testing.expectEqual(@as(usize, 0), missing);
}

test "live insertion leaves the collection searchable after a rebuild" {
    // The builder follows the published graph. A rebuild swaps that pointer,
    // and the next live insert must extend the new graph rather than the
    // retired one.
    if (!build_options.live_insert) return error.SkipZigTest;

    const dim = 8;
    var c = try makeCollection(dim, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x22FE);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 400);
    try buildIndex(&c, .serial, 1);
    for (400..500) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    // Rebuild over everything, then append again.
    try buildIndex(&c, .serial, 1);
    const g_after = c.graph.?;
    for (500..560) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try testing.expectEqual(g_after, c.graph.?);
    try testing.expectEqual(@as(usize, 560), c.graph.?.count);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 256);
    defer scratch.deinit(testing.allocator);
    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);
    var store: [10]Candidate = undefined;
    var out = heap.TopK.init(&store, 10);
    search(&c, &q, 256, .approximate, &scratch, &out);
    try testing.expect(out.finish().len == 10);
}

test "the drainer links the tail while searches run, and every point stays findable once" {
    try drainWhileSearching(false);
}

test "--build-prefetch: the drainer links the tail while searches run, and every point stays findable once" {
    try drainWhileSearching(true);
}

fn drainWhileSearching(build_prefetch: bool) !void {
    // findings 8: every query scans the pending tail, and at d=1536 that is
    // 304 MB a query. `drainTail` links the tail into the graph readers are
    // walking. The two failures it must not have are the two regions
    // disagreeing: a point in neither (invisible) or in both (returned
    // twice). Searchers run throughout, over two chunks.
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 8;
    const built = 12_000;
    const appended = drain_chunk + 100; // two chunks, under `rebuild_ratio`
    const total = built + appended;
    // Euclid, so a stored vector's nearest neighbour is itself.
    var c = try makeCollection(dim, .euclid, total);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xD4A1);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, total * dim);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    for (0..built) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    c.build_prefetch = build_prefetch;
    try buildIndex(&c, .parallel, 4);
    for (built..total) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.ready, c.index_state.load(.acquire));
    try testing.expectEqual(build_prefetch, scorerFor(&c).prefetch != null);
    const g = c.graph.?;
    const entry = g.entry_point;
    const max_level = g.max_level;

    const H = struct {
        fn searcher(coll: *Collection, vecs: []const f32, dupes: *std.atomic.Value(u32), missing: *std.atomic.Value(u32), stop: *std.atomic.Value(bool)) void {
            var sc = hnsw.Index.Scratch.init(testing.allocator, total, 128) catch {
                _ = missing.fetchAdd(1, .monotonic);
                return;
            };
            defer sc.deinit(testing.allocator);
            var i: usize = 0;
            while (!stop.load(.acquire)) : (i += 1) {
                // Mostly the tail, where the regions move.
                const id = if (i % 4 == 0) (i * 7919) % built else built + (i * 31) % appended;
                var buf: [16]Candidate = undefined;
                var out = heap.TopK.init(&buf, 16);
                search(coll, vecs[id * dim ..][0..dim], 128, .approximate, &sc, &out);
                const got = out.finish();
                for (got, 0..) |a, j| {
                    for (got[j + 1 ..]) |b| if (a.id == b.id) {
                        _ = dupes.fetchAdd(1, .monotonic);
                    };
                }
                if (got.len == 0 or got[0].id != coll.id_space.lookup(.{ .num = id }).?)
                    _ = missing.fetchAdd(1, .monotonic);
            }
        }
    };
    var dupes = std.atomic.Value(u32).init(0);
    var missing = std.atomic.Value(u32).init(0);
    var stop = std.atomic.Value(bool).init(false);
    const t1 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &dupes, &missing, &stop });
    const t2 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &dupes, &missing, &stop });
    c.drain_running.store(true, .release);
    drainTail(&c, 4);
    stop.store(true, .release);
    t1.join();
    t2.join();

    try testing.expectEqual(@as(u32, 0), dupes.load(.acquire));
    try testing.expectEqual(@as(u32, 0), missing.load(.acquire));
    // Linked in place, and published: the same graph, covering everything,
    // with no tail left, and the entry point where readers left it.
    try testing.expect(c.graph.? == g);
    try testing.expectEqual(@as(usize, total), g.count);
    try testing.expectEqual(@as(usize, total), c.graph_count.load(.acquire));
    try testing.expectEqual(@as(usize, total), c.graph_count.load(.acquire));
    try testing.expectEqual(entry, g.entry_point);
    try testing.expectEqual(max_level, g.max_level);
    try testing.expect(!c.drain_running.load(.acquire));
    try testing.expectEqual(Status.green, c.status());

    // And the drained points are reached through the graph, not the tail:
    // with nothing pending, the tail scan adds nothing.
    var sc = try hnsw.Index.Scratch.init(testing.allocator, total, 128);
    defer sc.deinit(testing.allocator);
    var hits: usize = 0;
    for (built..total) |i| {
        var buf: [1]Candidate = undefined;
        var out = heap.TopK.init(&buf, 1);
        search(&c, stored[i * dim ..][0..dim], 64, .approximate, &sc, &out);
        if (out.finish()[0].id == c.id_space.lookup(.{ .num = i }).?) hits += 1;
    }
    try testing.expectEqual(@as(usize, appended), hits);
}

test "the drainer leaves a tail past the rebuild ratio to the rebuild" {
    // Bulk ingest into a built graph stays on the parallel build: past
    // `rebuild_ratio` the drainer returns without linking anything.
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1000);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xD4A2);
    const rnd = prng.random();
    for (0..600) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
        if (i == 499) try buildIndex(&c, .serial, 1);
    }
    try testing.expect(needsRebuild(&c));
    c.drain_running.store(true, .release);
    drainTail(&c, 2);
    try testing.expectEqual(@as(usize, 500), c.graph.?.count);
    try testing.expect(!c.drain_running.load(.acquire));
}

test "a drain that fails gives its chunk back to the tail" {
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 4;
    var c = try makeCollection(dim, .euclid, 256);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4 };
    for (0..105) |i| {
        v[0] = @floatFromInt(i);
        _ = try c.upsert(.{ .num = i }, &v);
        if (i == 99) try buildIndex(&c, .serial, 1);
    }
    try testing.expect(!needsRebuild(&c));
    // The drain's first allocation fails.
    const real = c.alloc;
    var failing = std.testing.FailingAllocator.init(real, .{ .fail_index = 0 });
    c.alloc = failing.allocator();
    const drained = drainChunk(&c, 1);
    c.alloc = real;
    try testing.expect(!drained);
    try testing.expectEqual(@as(usize, 100), c.graph_count.load(.acquire));
    try testing.expectEqual(c.graph_count.load(.acquire), c.drain_to.load(.acquire));
    // So an overwrite in the chunk it gave up is the tail's business.
    _ = try c.upsert(.{ .num = 102 }, &v);
    try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));
}

test "an overwrite of a row being drained counts against the graph" {
    // The drainer reads a chunk's rows as it links them. A row overwritten
    // in place under it sits in the graph at its old vector's position, which
    // only a rebuild moves, so it must count as the graph's
    // (`overwritten_since_build`) and not vanish as a tail row would.
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 4;
    var c = try makeCollection(dim, .euclid, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4 };
    for (0..20) |i| {
        v[0] = @floatFromInt(i);
        _ = try c.upsert(.{ .num = i }, &v);
        if (i == 17) try buildIndex(&c, .serial, 1);
    }
    // Row 19 is tail: overwriting it is the tail's business.
    _ = try c.upsert(.{ .num = 19 }, &v);
    try testing.expectEqual(@as(usize, 0), c.overwritten_since_build.load(.acquire));
    // With a chunk covering it in flight, it is the graph's.
    c.drain_to.store(20, .release);
    _ = try c.upsert(.{ .num = 19 }, &v);
    try testing.expectEqual(@as(usize, 1), c.overwritten_since_build.load(.acquire));
}

test "a graph built under each placement is the same graph, and a mapped one lives in its file" {
    const dim = 8;
    const n = 800;
    var sums: [3]u64 = undefined;
    var firsts: [3]u32 = undefined;
    for ([_]storage.Placement{ .pinned, .cached, .cold }, 0..) |placement, pi| {
        var prng = std.Random.DefaultPrng.init(0x9a7);
        const rnd = prng.random();
        var c = try Collection.init(testing.allocator, "test", .{ .dim = dim, .metric = .euclid, .capacity = n, .graph_placement = placement, .dir = "/tmp" });
        defer c.deinit();
        var v: [dim]f32 = undefined;
        for (0..n) |i| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            _ = try c.upsertWithPayload(.{ .num = i }, &v, &.{}, 0);
        }
        try buildIndex(&c, .serial, 1);
        const g = publishedGraph(&c).?;
        try testing.expectEqual(placement.isMapped(), g.links_owner != null);
        sums[pi] = g.checksum();
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 32);
        defer scratch.deinit(testing.allocator);
        var store: [1]Candidate = undefined;
        var top = heap.TopK.init(&store, 1);
        searchFiltered(&c, &v, 32, .approximate, &scratch, null, &top);
        firsts[pi] = top.finish()[0].id;
    }
    try testing.expectEqual(sums[0], sums[1]);
    try testing.expectEqual(sums[0], sums[2]);
    try testing.expectEqual(firsts[0], firsts[1]);
    try testing.expectEqual(firsts[0], firsts[2]);
}
