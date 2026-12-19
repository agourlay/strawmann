//! Collection ownership, mutations, and visibility across readers and writers.
const columns = @import("columns.zig");
const std = @import("std");
const dist = @import("../dist/dist.zig");
const point_write = @import("point_write.zig");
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
const vector_space = @import("vector_space.zig");
pub const VectorSpace = vector_space.VectorSpace;
pub const max_converted_dim = vector_space.max_converted_dim;
pub const Scoring = vector_space.Scoring(Collection);
const scorerFor = Scoring.scorerFor;
pub const Metric = dist.Metric;
pub const ExternalId = ids.ExternalId;
pub const Candidate = heap.Candidate;

/// Qdrant's `DEFAULT_FULL_SCAN_THRESHOLD` (`lib/segment/src/types.rs`,
/// VERIFIED at v1.19.0), in KB.
pub const default_full_scan_threshold_kb: usize = 10_000;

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
    has_dense: bool = true,
    extra: []const columns.Spec = &.{},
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
    /// Create-time collection options, also returned by Collections/Get.
    metadata: []const u8 = &.{},
    rescoring: quant_mod.RescoringStrategy = .auto,
    strict_enabled: ?bool = null,
    max_query_limit: ?u32 = null,
    /// The dense space's name: empty for the unnamed default, or the one
    /// name of a single-entry `params_map`. Borrowed until `init` copies it.
    dense_name: []const u8 = "",
    dense_map: bool = false,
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
    DuplicateIndex,
    NonFinite,
    DimensionMismatch,
    CapacityExceeded,
    PayloadArenaFull,
    MultivectorTooLarge,
    MultivectorStoreFull,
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
pub const RowVersions = @import("row_versions.zig").RowVersions;

const BuildHook = if (@import("builtin").is_test) ?*const fn (*Collection) void else void;

pub const GraphLifecycle = struct {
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

    /// The background tail drainer (`drainTail`), joined like `build_thread`.
    drain_thread: ?std.Thread = null,
    /// Set by the spawner that wins it (`Engine.ensureTailDraining`) and
    /// cleared as the drainer returns.
    drain_running: std.atomic.Value(bool) = .init(false),

    // A retry keeps the last error visible until a successful publication.
    failure: std.atomic.Value(u16) = .init(0),

    pub fn lastError(self: *const GraphLifecycle) ?anyerror {
        const code = self.failure.load(.acquire);
        return if (code == 0) null else @errorFromInt(code);
    }

    pub fn join(self: *GraphLifecycle) void {
        if (self.build_thread) |t| t.join();
        if (self.drain_thread) |t| t.join();
        self.build_thread = null;
        self.drain_thread = null;
    }
};

/// An in-memory collection. §6.4 persistence lives in `persist.zig`.
pub const Collection = struct {
    /// One publication for a quantized traversal. The graph and codes have
    /// the same reader lifetime and are retired together by the builder.
    pub const QuantizedIndex = struct {
        graph: *hnsw.Graph,
        store: quantized.Store,
    };
    alloc: std.mem.Allocator,
    name: []u8,
    config: Config,

    space: VectorSpace,
    id_space: ids.IdSpace,

    /// §3: "**Deletes**: tombstone bitmap only, no compaction."
    deleted: @import("tombstones.zig"),
    // The aligned arena keeps one row per point. Presence distinguishes
    // missing vectors from actual zero vectors (including empty sparse ones).
    presence: []u8,
    extra: []columns.Column,
    point_versions: []u64,
    optional_dense: std.atomic.Value(bool) = .init(false),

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
    quant: std.atomic.Value(?*QuantizedIndex) = .init(null),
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

    /// The builder live insertion runs through, made on first use and kept.
    ///
    /// One per collection rather than one per worker, because every live insert
    /// happens under `write_lock`: there is exactly one writer, so the builder
    /// runs unsynchronised exactly as the serial build does. Null until a point
    /// is appended to a collection that already has a published graph, which on
    /// most collections is never.
    live_builder: ?build_hnsw.Builder = null,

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
    retired_graphs: std.ArrayList(*hnsw.Graph) = .empty,
    retired_quant: std.ArrayList(*QuantizedIndex) = .empty,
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
    /// One reference per request and one for the engine registry.
    users: std.atomic.Value(usize) = .init(0),
    /// Cancel outstanding indexing when the registry reference is dropped.
    drop_requested: std.atomic.Value(bool) = .init(false),
    /// What a lock-free reader of a row checks once rows can be overwritten.
    versions: RowVersions = .{},

    lifecycle: GraphLifecycle = .{},

    /// Held by whatever mutates or copies the published graph: a rebuild for
    /// its whole length (it copies the graph to extend it) and the tail
    /// drainer for each chunk it links. The two never write one graph at
    /// once, and a drainer waiting on a rebuild follows the graph it
    /// publishes. Taken before `write_lock` wherever both are.
    index_writer: lock.Mutex = .{},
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
    build_hook: BuildHook = if (@import("builtin").is_test) null else {},
    /// Test hook: called by the payload-link phase of a build before each
    /// block is linked.
    payload_link_hook: BuildHook = if (@import("builtin").is_test) null else {},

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
        const presence = try alloc.alloc(u8, config.capacity);
        errdefer alloc.free(presence);
        const point_versions = try alloc.alloc(u64, config.capacity);
        errdefer alloc.free(point_versions);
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
        const metadata = try alloc.dupe(u8, config.metadata);
        errdefer alloc.free(metadata);
        var stored = config;
        stored.metadata = metadata;
        stored.dense_name = dense_name;
        stored.sparse_name = if (sparse) |s| s.name else null;
        stored.extra = &.{};

        return .{
            .alloc = alloc,
            .name = owned,
            .config = stored,
            .sparse = sparse,
            .multi = multi,
            .space = space,
            .id_space = id_space,
            .deleted = .{ .bits = deleted },
            .presence = presence,
            .extra = try columns.Column.initAll(alloc, config.extra, config.capacity),
            .point_versions = point_versions,
            .payload = payload,
            .versions = .{ .rows = versions },
            .overwrite_log = .{ .rows = overwrite_log },
            .unlinked = unlinked,
        };
    }

    pub fn deinit(self: *Collection) void {
        // Join before freeing anything the build touches. Callers must have
        // stopped accepting requests first, so no new build can start here.
        self.lifecycle.join();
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
        self.deleted.bits.deinit(self.alloc);
        self.overwrite_log.rows.deinit(self.alloc);
        self.unlinked.deinit(self.alloc);
        self.payload.deinit(self.alloc);
        if (self.sparse) |*sp| sp.deinit();
        if (self.multi) |*m| m.deinit();
        for (self.extra) |*column| column.deinit(self.alloc);
        self.alloc.free(self.extra);
        self.alloc.free(self.presence);
        self.alloc.free(self.point_versions);
        self.alloc.free(self.config.metadata);
        self.alloc.free(self.config.dense_name);
    }

    pub fn count(self: *const Collection) usize {
        return self.deleted.live.load(.acquire);
    }

    pub const Health = union(Status) { green, yellow, red: anyerror };

    pub fn status(self: *const Collection) Status {
        return std.meta.activeTag(self.health());
    }

    pub fn buildFailed(self: *Collection, cause: anyerror) void {
        self.lifecycle.failure.store(@intFromError(cause), .release);
        self.index_state.store(.absent, .release);
    }

    pub fn buildReady(self: *Collection) void {
        self.lifecycle.failure.store(0, .release);
        self.index_state.store(.ready, .release);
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
    pub fn health(self: *const Collection) Health {
        if (self.lifecycle.lastError()) |cause| return .{ .red = cause };
        // An empty collection is trivially fully indexed.
        if (self.id_space.count() == 0) return .green;
        if (self.index_state.load(.acquire) != .ready) return .yellow;
        // Past the ratio the collection is about to step aside for a rebuild
        // (`invalidateIndex`), and until it does the answers are still
        // complete, but the cost is no longer that of an indexed collection.
        return if (needsRebuild(self)) .yellow else .green;
    }

    pub fn pointVersion(self: *const Collection, off: u32) u64 {
        return @atomicLoad(u64, &self.point_versions[off], .acquire);
    }

    pub fn markChanged(self: *Collection, off: u32) void {
        @atomicStore(u64, &self.point_versions[off], self.operation_id, .release);
    }

    pub fn extraIndex(self: *const Collection, name: []const u8) ?usize {
        for (self.extra, 0..) |column, i| if (std.mem.eql(u8, name, column.name)) return i;
        return null;
    }

    pub fn hasDense(self: *const Collection, off: u32) bool {
        return @atomicLoad(u8, &self.presence[off], .acquire) & 1 != 0;
    }

    pub fn hasSparse(self: *const Collection, off: u32) bool {
        return @atomicLoad(u8, &self.presence[off], .acquire) & 2 != 0;
    }

    pub fn liveOffset(self: *const Collection, id: ExternalId) ?u32 {
        const off = self.id_space.lookup(id) orelse return null;
        return if (off < self.id_space.count() and !self.deleted.isSet(off)) off else null;
    }

    pub fn exceedsQueryLimit(self: *const Collection, limit: u64) bool {
        if (self.config.strict_enabled != true) return false;
        return limit > (self.config.max_query_limit orelse return false);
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
        return self.put(id, .{ .dense = vec }, null, payload, map_field);
    }

    pub const Vector = union(enum) { dense: []f32, multi: []f32, absent: []f32 };

    /// Replace all components of a point in one writer critical section.
    pub fn put(self: *Collection, id: ExternalId, vector: Vector, sparse: ?sparse_mod.Space.Input, payload: []const u8, map_field: u32) Error!u32 {
        var one: [1]PreparedPoint = undefined;
        var batch = self.beginWrite(&one);
        defer batch.end();
        const off = try batch.stage(id, vector, sparse, payload, map_field);
        try batch.commit();
        return off;
    }

    pub const PreparedPoint = point_write.Prepared;

    pub fn beginWrite(self: *Collection, storage_buf: []PreparedPoint) WriteBatch {
        self.write_lock.lock();
        return .{
            .coll = self,
            .points = storage_buf,
            .scratch = std.heap.ArenaAllocator.init(self.alloc),
            .payload_mark = self.payload.checkpoint(),
            .multi_mark = if (self.multi) |*m| m.next else 0,
        };
    }

    /// The writer owns unpublished tail rows and append-only arena cursors.
    /// No fallible work remains when the first row is published. Readers
    /// retain the usual per-point visibility during a successful commit.
    pub const WriteBatch = struct {
        coll: *Collection,
        points: []PreparedPoint,
        len: usize = 0,
        scratch: std.heap.ArenaAllocator,
        destinations: point_write.Destinations = .{},
        payload_mark: payload_mod.Store.Checkpoint,
        multi_mark: usize,
        overwrites: bool = false,
        committed: bool = false,

        pub fn end(self: *WriteBatch) void {
            const c = self.coll;
            defer c.write_lock.unlock();
            defer self.scratch.deinit();
            if (self.committed) return;
            for (self.points[0..self.len]) |pt| {
                if (pt.pairs) |pairs| c.sparse.?.cancel(pairs);
                for (pt.extra) |row| row.free(c.alloc);
            }
            c.payload.rewind(c.alloc, self.payload_mark);
            if (c.multi) |*m| m.next = self.multi_mark;
        }

        pub fn stage(self: *WriteBatch, id: ExternalId, vector: Vector, sparse: ?sparse_mod.Space.Input, payload: []const u8, map_field: u32) Error!u32 {
            std.debug.assert(!self.committed and self.len < self.points.len);
            const c = self.coll;
            const dim = c.config.dim;
            const flat = switch (vector) {
                .absent => |v| if (v.len == dim) v else return Error.DimensionMismatch,
                .dense => |v| if (c.config.has_dense and v.len == dim) v else return Error.DimensionMismatch,
                .multi => |v| if (c.multi != null and v.len != 0 and v.len % dim == 0) v else return Error.DimensionMismatch,
            };
            if (sparse != null and c.sparse == null) return Error.DimensionMismatch;
            const alloc = self.scratch.allocator();
            const multiple = self.points.len > 1;
            const mutation = try self.destinations.reserve(alloc, &c.id_space, id, &c.unlinked, multiple);
            const off = mutation.offset();
            const blob = c.payload.stage(c.alloc, payload, map_field) catch |e| return payloadError(e);
            const vec = flat[0..dim];
            const preprocessing = if (vector == .absent) dist.norm.Preprocessed.not_applicable else dist.norm.preprocessInPlace(c.config.datatype, c.config.metric, vec);
            var i: usize = dim;
            while (i < flat.len) : (i += dim) _ = dist.norm.preprocessInPlace(c.config.datatype, c.config.metric, flat[i .. i + dim]);
            const slot: ?u64 = if (c.multi) |*m| (if (vector == .absent) 0 else m.prepare(flat) catch |e| return multiError(e)) else null;
            // New rows are outside the published count. Only an overwrite
            // needs to retain its input across reuse of the decoder scratch.
            var replacement: []const f32 = &.{};
            if (mutation == .overwrite) {
                self.overwrites = true;
                replacement = if (multiple) try alloc.dupe(f32, vec) else vec;
            } else c.space.write(off, vec);
            const pairs = if (sparse) |input| c.sparse.?.prepare(input) catch |e| switch (e) {
                error.LengthMismatch => return Error.DimensionMismatch,
                else => |other| return other,
            } else null;
            self.points[self.len] = .{
                .id = id,
                .mutation = mutation,
                .has_dense = vector != .absent,
                .vec = replacement,
                .payload = blob,
                .preprocessing = preprocessing,
                .slot = slot,
                .pairs = pairs,
            };
            self.len += 1;
            return off;
        }

        pub fn commit(self: *WriteBatch) Error!void {
            std.debug.assert(!self.committed);
            self.points = self.points[0..self.len];
            const c = self.coll;
            // Drain pre-overwrite readers before locking the payload index.
            // A reader may itself be waiting to acquire its shared side.
            if (self.overwrites) beginInPlace(c);
            const indexed = c.payload.fields.items.len != 0;
            if (indexed) c.payload.index_lock.lock();
            defer if (indexed) c.payload.index_lock.unlock();
            if (indexed) for (self.points) |pt| {
                if (pt.patch != null) continue;
                c.payload.prepareIndexes(c.alloc, pt.mutation.offset(), pt.payload.bytes) catch |e| return payloadError(e);
            };
            c.dropScrollOrder();
            c.operation_id += 1;
            for (self.points) |pt| c.commitPoint(pt);
            self.committed = true;
        }
    };

    fn payloadError(e: anyerror) Error {
        return switch (e) {
            error.OutOfMemory => Error.OutOfMemory,
            error.PayloadArenaFull => Error.PayloadArenaFull,
            else => Error.PayloadRejected,
        };
    }

    fn commitPoint(self: *Collection, point: PreparedPoint) void {
        const off = point.mutation.offset();
        const changes = point.patch orelse columns.Mask.all();
        const has_dense = if (changes.dense) point.has_dense else self.hasDense(off);
        const has_sparse = if (changes.sparse) point.pairs != null else self.hasSparse(off);
        if (!has_dense) self.optional_dense.store(true, .release);
        const mask: u8 = @as(u8, @intFromBool(has_dense)) | (@as(u8, @intFromBool(has_sparse)) << 1);
        @atomicStore(u8, &self.presence[off], mask, .release);
        for (self.extra, 0..) |*column, i| {
            if (changes.extra & columns.Mask.bit(i) == 0) continue;
            column.replace(self.alloc, off, if (point.extra.len > 0) point.extra[i] else .none);
        }
        if (point.patch == null) self.payload.commitReplacement(off, point.payload);
        self.markChanged(off);
        const vec = point.vec;
        const slot = point.slot;
        switch (point.preprocessing) {
            .not_applicable => {},
            .normalised => self.normalized_count += 1,
            .short_circuited => self.short_circuited_count += 1,
        }
        switch (point.mutation) {
            .insert, .move => {
                if (slot) |prepared| self.multi.?.commit(off, prepared);
                self.id_space.publish(point.id, off);
                // `-Dlive-insert`: join the published graph now instead of waiting
                // in the pending tail for a rebuild of the whole corpus. Off by
                // default until W11 says what the trade is worth (decisions.md).
                if (build_options.live_insert) liveInsert(self, off);
            },
            .overwrite => if (changes.dense) {
                // An in-place overwrite of a row a search may be reading right
                // now. `beginInPlace` makes that visible to readers and drains the
                // ones already inside; the version bump either side of the write
                // is what lets a reader detect that it read across it.
                const ver = &self.versions.rows[off];
                const v = ver.load(.monotonic);
                ver.store(v + 1, .release);
                RowVersions.fence();
                if (slot) |prepared| self.multi.?.commit(off, prepared);
                self.space.write(off, vec);
                ver.store(v + 2, .release);
                noteOverwrite(self, off, vec);
            },
        }

        // An overwrite of a tombstoned point resurrects it, which is what an
        // upsert means.
        if (self.deleted.isSet(off)) {
            self.deleted.unset(off);
            // `delete` counted it only if the graph links it.
            if (off < self.graph_count.load(.acquire) and !self.unlinked.isSet(off) and
                self.deleted_since_build.load(.acquire) > 0)
                _ = self.deleted_since_build.fetchSub(1, .release);
        }

        // A write that lands while a build is running needs no mark: the
        // build publishes under this lock and then asks `needsRebuild` with
        // the count this write has already advanced (`buildIndex`).

        // A sparse search follows postings without consulting the dense
        // count. Publish the id and its arena row before exposing a posting.
        if (self.sparse) |*sp| if (changes.sparse) {
            if (point.pairs) |prepared| sp.commit(off, prepared) else if (point.mutation == .overwrite) sp.clear(off);
        };
        self.deleted.publish(self.id_space.count());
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
            error.TooMany => Error.MultivectorTooLarge,
            error.StoreFull => Error.MultivectorStoreFull,
        };
    }

    /// `CreateFieldIndex`: index `name` as `kind` over every point so far.
    pub fn createPayloadIndex(self: *Collection, name: []const u8, kind: payload_mod.ScalarKind) Error!void {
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
        self.payload.createTextIndex(self.alloc, name, opts, self.id_space.count(), &self.deleted.bits) catch |e| return switch (e) {
            error.OutOfMemory => Error.OutOfMemory,
            error.IndexKindMismatch => Error.IndexKindMismatch,
            else => Error.PayloadRejected,
        };
    }

    pub fn delete(self: *Collection, id: ExternalId) bool {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        return self.deleteLocked(id);
    }

    /// The caller holds write_lock over both selection and mutation.
    pub fn removeVectorsLocked(self: *Collection, off: u32, mask: columns.Mask) void {
        var presence = @atomicLoad(u8, &self.presence[off], .acquire);
        if (mask.dense) {
            self.optional_dense.store(true, .release);
            presence &= ~@as(u8, 1);
        }
        if (mask.sparse) {
            if (self.sparse) |*sp| sp.clear(off);
            presence &= ~@as(u8, 2);
        }
        @atomicStore(u8, &self.presence[off], presence, .release);
        for (self.extra, 0..) |*column, i| if (mask.extra & columns.Mask.bit(i) != 0) {
            column.replace(self.alloc, off, .none);
        };
        @atomicStore(u64, &self.point_versions[off], self.operation_id + 1, .release);
    }

    pub fn deleteLocked(self: *Collection, id: ExternalId) bool {
        const off = self.id_space.lookup(id) orelse return false;
        self.dropScrollOrder();
        if (self.deleted.isSet(off)) return false;
        self.deleted.set(off);
        self.deleted.publish(self.id_space.count());
        if (off < self.graph_count.load(.acquire) and !self.unlinked.isSet(off))
            _ = self.deleted_since_build.fetchAdd(1, .release);
        // BM25's statistics are exact: a deleted point leaves N and df now,
        // not at a rebuild (decisions.md, the deletions gap).
        self.payload.forgetPoint(off);
        for (self.extra) |*column| column.replace(self.alloc, off, .none);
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
        } else if (q.len != dim or q.len > scratch.len) return Error.DimensionMismatch;
        const out = scratch[0..q.len];
        @memcpy(out, q);
        var i: usize = 0;
        while (i < q.len) : (i += dim) _ = dist.norm.preprocessInPlace(self.config.datatype, self.config.metric, out[i .. i + dim]);
        return out;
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
/// replaced when `buildIndex` publishes a new snapshot and retires the old one.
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
        store.store.encodeRow(offset, vec);
        // The builder swaps the store under the write lock this
        // thread holds, so the store just written is still the published one:
        // it was not retired under this write, let alone freed.
        std.debug.assert(self.quant.load(.acquire) == store);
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

/// The graph a search may traverse, or null. Loaded once per query, under
/// the caller's `SearchGuard`; a rebuild publishes with a release store.
pub inline fn publishedGraph(coll: *const Collection) ?*hnsw.Graph {
    // seq_cst rather than acquire: see `SearchGuard.begin`. A reader that
    // takes the guard and then reads a stale pointer here, while
    // `reclaimRetired` reads a stale zero from the counter, is exactly the
    // outcome acquire/release permits and this forbids.
    return @atomicLoad(?*hnsw.Graph, &coll.graph, .seq_cst);
}

/// Fraction of the collection allowed to sit outside the graph before a
/// rebuild is worth starting.
///
/// The pending tail is scanned exhaustively on every query (see `search`), so
/// its cost is linear and this ratio is the knob that bounds it. Ten percent of
/// a 1M collection is a 100k-vector scan, around 51 MB at d=128 (512-byte
/// padded rows), comparable to one graph traversal's random-access cost, so
/// the tail roughly doubles query time in the worst case before a rebuild
/// reclaims it.
///
/// Lower would rebuild more often. §6.5 puts the bulk build at 26 s for 1M
/// points; measurement puts it at 15-45 s for 1M at d=128, 250-348 s for
/// 990,000 at d=1536, and 105 s when it runs against the searches of the row
/// that triggered it (W11). It runs in the background, but it is
/// not free, it is not a constant, and a write-heavy workload should not spend
/// all its cores rebuilding.
///
/// This ratio is therefore a guess that has never been swept. It is the one
/// knob that decides whether W11 measures a rebuild or a graph, and 0.20 —
/// the ratio `w11_n` holds to the corpus — sits deliberately above it.
pub const rebuild_ratio: f64 = 0.10;

/// True when enough points have accumulated outside the graph to justify a
/// rebuild.
///
/// "Outside the graph" is the appended tail plus every point overwritten in
/// place since the build (`overwritten_since_build`): an overwritten point is
/// *in* the graph, but at the position its old vector had, so for the purpose
/// of "is this graph still the graph of this collection" it counts the same
/// as a point the graph has never seen.
///
/// Reads `graph_count`, not `graph`: this runs on request threads with no
/// `SearchGuard`, and the graph itself may be retired and freed underneath.
pub fn needsRebuild(coll: *const Collection) bool {
    const total = coll.id_space.count();
    const covered_n = coll.graph_count.load(.acquire);
    if (covered_n == 0) return total > 0;
    std.debug.assert(covered_n <= total);
    if (vacuumDue(coll)) return true;
    const overwritten = coll.overwritten_since_build.load(.acquire);
    if (total <= covered_n and overwritten == 0) return false;
    const pending: f64 = @floatFromInt(total - covered_n + overwritten);
    const covered: f64 = @floatFromInt(covered_n);
    return pending / covered >= rebuild_ratio;
}

/// Qdrant's vacuum condition: at least `deleted_threshold` of a graph of at
/// least `vacuum_min_vector_number` points deleted since it was built. The
/// rebuild it triggers leaves every tombstone out (`buildIndex`), so a query
/// no longer walks through them.
pub fn vacuumDue(coll: *const Collection) bool {
    const covered = coll.graph_count.load(.acquire);
    if (covered == 0 or covered < coll.config.vacuum_min_vector_number) return false;
    const dead: f64 = @floatFromInt(coll.deleted_since_build.load(.acquire));
    return dead >= coll.config.deleted_threshold * @as(f64, @floatFromInt(covered));
}

pub fn destroyStore(alloc: std.mem.Allocator, store: *Collection.QuantizedIndex) void {
    store.store.deinit(alloc);
    alloc.destroy(store);
}

/// Extend the published graph by the point just appended, or leave it to the
/// tail scan.
///
/// Best effort by design: every reason to decline leaves the point exactly
/// where it would have been without the flag, in `[graph.count, total)`, which
/// `scanPendingTail` covers exhaustively. So a declined insert costs the tail
/// scan it already cost and never correctness.
///
/// Declines when there is no graph to extend, when the graph is already behind
/// (a tail exists, and filling the frontier out of order would strand the
/// nodes in between), and when the builder cannot be made or the CSR is full.
///
/// The caller holds `write_lock`.
pub fn liveInsert(coll: *Collection, offset: u32) void {
    // No main graph to link into (`m: 0`), as `drainChunk` declines.
    if (coll.config.hnsw_m == 0) return;
    const g = publishedGraph(coll) orelse return;
    if (@atomicLoad(usize, &g.count, .acquire) != offset) return;
    // Never into a quantized collection. §6.7's stage 1 traverses on *codes*,
    // and the quantizer encoded the points the build covered: a live-inserted
    // point would be reachable in the graph with no code to score it by. The
    // pending tail is what scores those, in fp32, and it only does so while the
    // graph does not claim them. Caught by the quantized path's differential
    // test against the exact scan, which returned a stale point as the nearest.
    if (coll.quant.load(.acquire) != null) return;

    if (coll.live_builder) |*b| {
        // A rebuild publishes a new graph; the builder follows it. The scratch
        // is sized to the collection's capacity, which does not change.
        b.graph = g;
    } else {
        coll.live_builder = build_hnsw.Builder.init(coll.alloc, g, scorerFor(coll)) catch return;
    }
    build_hnsw.insertLive(&coll.live_builder.?, offset) catch return;
    coll.graph_count.store(@as(usize, offset) + 1, .release);
}
