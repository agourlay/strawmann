//! Collection ownership, mutations, and visibility across readers and writers.
const columns = @import("columns.zig");
const std = @import("std");
const dist = @import("../dist/dist.zig");
const point_write = @import("point_write.zig");
const ids = @import("ids.zig");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const build_options = @import("build_options");
const scroll_state = @import("scroll_state.zig");
const quant_mod = @import("../quant/quant.zig");
const lock = @import("../lock.zig");
const payload_mod = @import("payload.zig");
const sparse_mod = @import("sparse.zig");
const multi_mod = @import("multivector.zig");
const text_mod = @import("../text/text.zig");
const vector_space = @import("vector_space.zig");
const storage = @import("storage.zig");
const config_mod = @import("config.zig");
const Index = @import("published_index.zig").Index;
const Config = config_mod.Config;
const Status = config_mod.Status;
pub const VectorSpace = vector_space.VectorSpace;
pub const max_converted_dim = vector_space.max_converted_dim;
pub const Scoring = vector_space.Scoring(Collection);
const scorerFor = Scoring.scorerFor;
pub const Metric = dist.Metric;
pub const ExternalId = ids.ExternalId;
pub const Candidate = heap.Candidate;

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
pub const Changes = @import("changes.zig").Changes;
const read_guard = @import("read_guard.zig");
pub const SearchGuard = read_guard.SearchGuard;
const Readers = read_guard.Readers;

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

    pub fn join(self: *GraphLifecycle) void {
        if (self.build_thread) |t| t.join();
        if (self.drain_thread) |t| t.join();
        self.build_thread = null;
        self.drain_thread = null;
    }
};

/// An in-memory collection. §6.4 persistence lives in `persist.zig`.
pub const Collection = struct {
    alloc: std.mem.Allocator,
    name: []u8,
    config: Config,
    created_at: u64 = 0,
    reads: @import("strict.zig").Rate = .{},
    writes: @import("strict.zig").Rate = .{},

    space: VectorSpace,
    id_space: ids.IdSpace,

    /// §3: "**Deletes**: tombstone bitmap only, no compaction."
    deleted: @import("tombstones.zig"),
    // The aligned arena keeps one row per point. Presence distinguishes
    // missing vectors from actual zero vectors (including empty sparse ones).
    presence: []columns.Presence,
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
    /// separates from querying. The reads that do take it are `scrollOrder`,
    /// to build the id order once per mutation epoch without racing a publish,
    /// and the API's reads of stored named, sparse and multi vectors, whose
    /// rows are replaced in place (`api/output.zig`, `mmr.zig`, `examples.zig`).
    write_lock: lock.Mutex = .{},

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

    /// The searches and scrolls in flight, which decide when a replaced graph,
    /// store or scroll order can be freed.
    readers: Readers = .{},
    /// One reference per request and one for the engine registry.
    users: std.atomic.Value(usize) = .init(0),
    /// Cancel outstanding indexing when the registry reference is dropped.
    drop_requested: std.atomic.Value(bool) = .init(false),
    /// What a lock-free reader of a row checks once rows can be overwritten.
    versions: RowVersions = .{},
    /// What a filtered search checks its hits against once it is done.
    changes: Changes = .{},

    lifecycle: GraphLifecycle = .{},

    /// The graph and codes searches read, and how far behind they are.
    index: Index,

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
    /// `storedBytes`, null until a storage limit asks and after a vector
    /// name came or went. Under write_lock.
    bytes: ?Bytes = null,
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

    /// Unlink the file a mapped collection of this name keeps its vectors in.
    pub fn removeArena(name: []const u8, config: *const Config) void {
        if (!config.placement.isMapped()) return;
        var buf: [512]u8 = undefined;
        storage.removeFile(arenaPath(&buf, config.dir orelse return, name) orelse return);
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
        const presence = try alloc.alloc(columns.Presence, config.capacity);
        errdefer alloc.free(presence);
        const point_versions = try alloc.alloc(u64, config.capacity);
        errdefer alloc.free(point_versions);
        const versions = try alloc.alloc(std.atomic.Value(u32), config.capacity);
        errdefer alloc.free(versions);
        for (versions) |*v| v.* = .init(0);

        var index = try Index.init(alloc, config.capacity);
        errdefer index.deinit(alloc);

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
        if (multi) |*m| m.byte_cosine = config.datatype == .uint8 and config.metric == .cosine;
        errdefer if (multi) |*m| m.deinit();
        const metadata = try alloc.dupe(u8, config.metadata);
        errdefer alloc.free(metadata);
        var stored = config;
        // SAFETY: the timestamp is read only after clock_gettime succeeds.
        var now: std.os.linux.timespec = undefined;
        const clock_ok = std.os.linux.clock_gettime(.REALTIME, &now) == 0;
        stored.limits = try config.limits.own(alloc);
        errdefer stored.limits.deinit(alloc);
        stored.metadata = metadata;
        stored.dense_name = dense_name;
        stored.sparse_name = if (sparse) |s| s.name else null;
        stored.extra = &.{};

        return .{
            .alloc = alloc,
            .name = owned,
            .created_at = if (clock_ok) @intCast(now.sec) else 0,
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
            .index = index,
        };
    }

    pub fn deinit(self: *Collection) void {
        // Join before freeing anything the build touches. Callers must have
        // stopped accepting requests first, so no new build can start here.
        self.lifecycle.join();
        self.index.reset(self.alloc);
        self.scroll_state.deinit(self.alloc);
        self.freeData();
    }

    fn freeData(self: *Collection) void {
        self.alloc.free(self.name);
        self.space.deinit(self.alloc);
        self.alloc.free(self.versions.rows);
        self.id_space.deinit(self.alloc);
        self.deleted.bits.deinit(self.alloc);
        self.index.deinit(self.alloc);
        self.payload.deinit(self.alloc);
        if (self.sparse) |*sp| sp.deinit();
        if (self.multi) |*m| m.deinit();
        for (self.extra) |*column| column.deinit(self.alloc);
        self.alloc.free(self.extra);
        self.alloc.free(self.presence);
        self.alloc.free(self.point_versions);
        self.alloc.free(self.config.metadata);
        self.config.limits.deinit(self.alloc);
        self.alloc.free(self.config.dense_name);
    }

    pub fn count(self: *const Collection) usize {
        return self.deleted.live.load(.acquire);
    }

    pub const Health = union(Status) { green, yellow, red: anyerror };

    pub fn status(self: *const Collection) Status {
        return std.meta.activeTag(self.health());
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
        if (self.index.lastError()) |cause| return .{ .red = cause };
        // An empty collection is trivially fully indexed.
        if (self.id_space.count() == 0) return .green;
        if (self.index.state.load(.acquire) != .ready) return .yellow;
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

    pub const VectorColumn = union(enum) {
        dense,
        sparse,
        extra: usize,

        pub fn isSparse(self: VectorColumn, coll: *const Collection) bool {
            return switch (self) {
                .dense => false,
                .sparse => true,
                .extra => |i| coll.extra[i].kind == .sparse,
            };
        }
    };

    pub fn vectorColumn(self: *const Collection, name: []const u8) ?VectorColumn {
        if (self.config.has_dense and std.mem.eql(u8, name, self.config.dense_name)) return .dense;
        if (self.sparse) |*sp| if (std.mem.eql(u8, name, sp.name)) return .sparse;
        for (self.extra, 0..) |column, i| if (std.mem.eql(u8, name, column.name)) return .{ .extra = i };
        return null;
    }

    pub fn hasDense(self: *const Collection, off: u32) bool {
        return @atomicLoad(columns.Presence, &self.presence[off], .acquire).dense;
    }

    pub fn hasSparse(self: *const Collection, off: u32) bool {
        return @atomicLoad(columns.Presence, &self.presence[off], .acquire).sparse;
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

    pub const WriteBatch = point_write.Batch(Collection, Error);

    /// No fallible work remains when the first row is published. The caller
    /// holds the collection writer lock until the batch commits or rolls back.
    pub fn publishBatch(c: *Collection, prepared: []const PreparedPoint, overwrites: bool) Error!void {
        // Drain pre-overwrite readers before locking the payload index.
        // A reader may itself be waiting to acquire its shared side.
        if (overwrites) c.readers.beginInPlace(&c.versions);
        const indexed = c.payload.fields.items.len != 0;
        if (indexed) c.payload.index_lock.lock();
        defer if (indexed) c.payload.index_lock.unlock();
        if (indexed) for (prepared) |pt| {
            if (pt.patch != null) continue;
            c.payload.prepareIndexes(c.alloc, pt.mutation.offset(), pt.payload.bytes) catch |e| return payloadError(e);
        };
        c.dropScrollOrder();
        c.operation_id += 1;
        if (overwrites) c.changes.begin(c.operation_id);
        defer if (overwrites) c.changes.end();
        for (prepared) |pt| c.commitPoint(pt);
    }

    pub fn payloadError(e: anyerror) Error {
        return switch (e) {
            error.OutOfMemory => Error.OutOfMemory,
            error.PayloadArenaFull => Error.PayloadArenaFull,
            else => Error.PayloadRejected,
        };
    }

    /// The bytes strict mode's storage limits compare: live points' vectors
    /// and payloads.
    pub const Bytes = struct { vectors: usize = 0, payload: usize = 0 };

    /// What `off` adds to `storedBytes`, nothing unless it is live.
    pub fn rowBytes(self: *const Collection, off: u32) Bytes {
        if (off >= self.id_space.count() or self.deleted.isSet(off)) return .{};
        var n: Bytes = .{ .payload = self.payload.get(off).len };
        if (self.hasDense(off)) n.vectors += (if (self.multi) |*multi| multi.get(off).len else self.config.dim) * self.config.datatype.elemSize();
        if (self.hasSparse(off)) n.vectors += self.sparse.?.vectors[off].len * 8;
        for (self.extra) |*column| if (column.has(off)) {
            n.vectors += switch (column.rows[off]) {
                .dense => |v| v.len * column.kind.dense.datatype.elemSize(),
                .sparse => |v| v.len * 8,
                .none => 0,
            };
        };
        return n;
    }

    /// Counted on the first call and kept up to date from there. The caller
    /// holds write_lock.
    pub fn storedBytes(self: *Collection) Bytes {
        if (self.bytes == null) {
            var sum: Bytes = .{};
            for (0..self.id_space.count()) |i| {
                const row = self.rowBytes(@intCast(i));
                sum.vectors += row.vectors;
                sum.payload += row.payload;
            }
            self.bytes = sum;
        }
        return self.bytes.?;
    }

    /// Around every change to `off`'s row: `uncount` before, `recount` after.
    fn uncount(self: *Collection, off: u32) void {
        const sum = if (self.bytes) |*b| b else return;
        const row = self.rowBytes(off);
        sum.vectors -= row.vectors;
        sum.payload -= row.payload;
    }

    fn recount(self: *Collection, off: u32) void {
        const sum = if (self.bytes) |*b| b else return;
        const row = self.rowBytes(off);
        sum.vectors += row.vectors;
        sum.payload += row.payload;
    }

    fn commitPoint(self: *Collection, point: PreparedPoint) void {
        const off = point.mutation.offset();
        self.uncount(off);
        defer self.recount(off);
        const changes = point.patch orelse columns.Mask.all();
        // Before any change to the point (`Changes`).
        self.markChanged(off);
        RowVersions.fence();
        const has_dense = if (changes.dense) point.has_dense else self.hasDense(off);
        const has_sparse = if (changes.sparse) point.pairs != null else self.hasSparse(off);
        if (!has_dense) self.optional_dense.store(true, .release);
        @atomicStore(columns.Presence, &self.presence[off], .{ .dense = has_dense, .sparse = has_sparse }, .release);
        for (self.extra, 0..) |*column, i| {
            if (changes.extra & columns.Mask.bit(i) == 0) continue;
            column.replace(self.alloc, off, if (point.extra.len > 0) point.extra[i] else .none);
        }
        if (point.patch == null) {
            self.index.notePayload(off);
            self.payload.commitReplacement(off, point.payload);
        }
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
                if (self.index.noteOverwrite(off)) {
                    const guard = SearchGuard.begin(self);
                    defer guard.end();
                    self.index.encodeRow(off, vec);
                }
            },
        }

        // An overwrite of a tombstoned point resurrects it, which is what an
        // upsert means.
        if (self.deleted.isSet(off)) {
            self.deleted.unset(off);
            self.index.noteRevive(off);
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
        self.scroll_state.retire(self.alloc, &self.readers.active);
    }

    /// `CreateFieldIndex`: index `name` as `kind` over every point so far.
    pub fn createPayloadIndex(self: *Collection, name: []const u8, kind: payload_mod.ScalarKind) Error!void {
        return self.createPayloadIndexWithMode(name, kind, .both);
    }

    pub fn createPayloadIndexWithMode(self: *Collection, name: []const u8, kind: payload_mod.ScalarKind, mode: payload_mod.IntegerMode) Error!void {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        self.payload.createScopedIndex(self.alloc, name, .{ .kind = kind, .mode = mode }, self.id_space.count(), &self.deleted.bits) catch |e| return payloadError(e);
    }

    /// `CreateFieldIndex` for a BM25 text field (decisions.md, 2026-10-07).
    pub fn createPayloadTextIndex(self: *Collection, name: []const u8, opts: text_mod.tokenizer.Options) Error!void {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        self.payload.createTextIndex(self.alloc, name, opts, self.id_space.count(), &self.deleted.bits) catch |e| return payloadError(e);
    }

    pub fn delete(self: *Collection, id: ExternalId) bool {
        self.write_lock.lock();
        defer self.write_lock.unlock();
        return self.deleteLocked(id);
    }

    /// Change the payloads of `offsets`, each named once, all or none. The caller holds write_lock.
    pub fn mergePayloads(self: *Collection, offsets: []const u32, patch: @import("payload_merge.zig").Patch) !void {
        for (offsets) |off| {
            self.index.notePayload(off);
            self.uncount(off);
        }
        defer for (offsets) |off| self.recount(off);
        try self.payload.mergeBatch(self.alloc, offsets, patch);
    }

    /// The caller holds write_lock over both selection and mutation.
    pub fn removeVectorsLocked(self: *Collection, off: u32, mask: columns.Mask) void {
        self.uncount(off);
        defer self.recount(off);
        self.changes.begin(self.operation_id + 1);
        defer self.changes.end();
        @atomicStore(u64, &self.point_versions[off], self.operation_id + 1, .release);
        RowVersions.fence();
        var presence = @atomicLoad(columns.Presence, &self.presence[off], .acquire);
        if (mask.dense) {
            self.optional_dense.store(true, .release);
            presence.dense = false;
        }
        if (mask.sparse) {
            if (self.sparse) |*sp| sp.clear(off);
            presence.sparse = false;
        }
        @atomicStore(columns.Presence, &self.presence[off], presence, .release);
        for (self.extra, 0..) |*column, i| if (mask.extra & columns.Mask.bit(i) != 0) {
            column.replace(self.alloc, off, .none);
        };
    }

    pub fn deleteLocked(self: *Collection, id: ExternalId) bool {
        const off = self.id_space.lookup(id) orelse return false;
        self.dropScrollOrder();
        if (self.deleted.isSet(off)) return false;
        self.uncount(off);
        self.deleted.set(off);
        self.deleted.publish(self.id_space.count());
        self.index.noteDelete(off);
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

// =========================================================================
// §6.5, index construction and the Yellow -> Green flow
// =========================================================================

/// Monotonic nanoseconds (`sysinfo.monotonicNs`).
///
/// `std.time.nanoTimestamp` moved under the `Io` interface in Zig 0.16 and the
/// collection has no `Io` to thread through; the raw clock is what a build
/// timer needs anyway (§7.2 wants build time as a first-class W2 measurement).
pub const monotonicNs = @import("../sysinfo.zig").monotonicNs;

/// The graph a search may traverse, or null (`Index.published`).
pub inline fn publishedGraph(coll: *const Collection) ?*hnsw.Graph {
    return coll.index.published();
}

pub fn needsRebuild(coll: *const Collection) bool {
    return coll.index.needsRebuild(&coll.id_space, &coll.config);
}

pub fn vacuumDue(coll: *const Collection) bool {
    return coll.index.vacuumDue(&coll.config);
}

/// Link the point just appended into the published graph (`Index.insertLive`).
/// The caller holds `write_lock`.
pub fn liveInsert(coll: *Collection, offset: u32) void {
    // No main graph to link into (`m: 0`), as `drainChunk` declines.
    if (coll.config.hnsw_m == 0) return;
    coll.index.insertLive(coll.alloc, scorerFor(coll), offset);
}
