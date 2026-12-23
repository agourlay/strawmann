//! What a collection has published to its searches, the graph and the
//! quantized codes, and everything that says how far behind it is.
//!
//! One owner because the counters are one invariant with the graph: each
//! write moves the counter for how the graph now differs from the
//! collection, and a publication resets them all. Those updates used to be
//! spread over the write path, the build, the drainer and the reload, and a
//! deletion counted by one and not by another left a vacuum never due.
//!
//! Every `note*` and `publish*` method runs under `Collection.write_lock`.

const std = @import("std");
const config_mod = @import("config.zig");
const hnsw = @import("../index/hnsw.zig");
const build_hnsw = @import("../index/build.zig");
const lock = @import("../lock.zig");
const quantized = @import("quantized.zig");
const Readers = @import("read_guard.zig").Readers;
const Tombstones = @import("tombstones.zig");
const IdSpace = @import("ids.zig").IdSpace;

const Config = config_mod.Config;
const IndexState = config_mod.IndexState;

/// One publication for a quantized traversal. The graph and codes have
/// the same reader lifetime and are retired together by the builder.
pub const QuantizedIndex = struct {
    graph: *hnsw.Graph,
    store: quantized.Store,
};

/// `Index.overwrite_log`: the rows, and whether a build is between its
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
/// knob that decides whether W11 measures a rebuild or a graph, and 0.20,
/// the ratio `w11_n` holds to the corpus, sits deliberately above it.
pub const rebuild_ratio: f64 = 0.10;

pub const Index = struct {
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
    state: std.atomic.Value(IndexState) = .init(.absent),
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
    /// Graphs and quantized stores replaced by a rebuild, kept alive until no
    /// search can still be holding one.
    ///
    /// A rebuild cannot free the artefacts it replaces. A search reads
    /// `state` with acquire ordering and *then* dereferences `graph`, so
    /// a rebuild that freed the old graph in between would pull it out from
    /// under a traversal already in progress, a use-after-free reachable by
    /// W11 ("mixed read/write"), which is a workload the spec explicitly runs.
    ///
    /// Retired entries are freed by `reclaimRetired`, from the build thread
    /// after the next publish, once `readers.active` reads zero; whatever is
    /// still here at `deinit` is freed there, when no searches can be running.
    retired_graphs: std.ArrayList(*hnsw.Graph) = .empty,
    retired_quant: std.ArrayList(*QuantizedIndex) = .empty,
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
    /// Offsets a build left out of its graph (`build.BuildOptions.left_out`): every
    /// one is a tombstone, and nothing links to it. An upsert of the point
    /// moves it to a fresh offset at the tail instead of reviving the old one
    /// in place, where no search would reach it (`revived_unlinked` when there
    /// is no tail left). Moving is correct for any tombstone, and a reload
    /// sets every one (`persist`).
    unlinked: std.bit_set.Dynamic,
    /// `unlinked` points a full collection had to revive in place: live, and
    /// neither in the graph nor in the tail. One is enough to make a rebuild
    /// due, as no search finds it before that. Written under `write_lock`.
    revived_unlinked: std.atomic.Value(usize) = .init(0),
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
    /// One bit per row whose payload was written since the build of the
    /// published graph began, kept with `m: 0` only and empty otherwise. The
    /// write may have given the row a value whose block does not link it, so
    /// a filter that admits one is not walked (`dense_search.inBlock`).
    rewritten: []std.atomic.Value(u64) = &.{},
    /// The same since the running build began: `rewritten` once it publishes.
    rewritten_next: []std.atomic.Value(u64) = &.{},
    /// Held by whatever mutates or copies the published graph: a rebuild for
    /// its whole length (it copies the graph to extend it) and the tail
    /// drainer for each chunk it links. The two never write one graph at
    /// once, and a drainer waiting on a rebuild follows the graph it
    /// publishes. Taken before `write_lock` wherever both are.
    writer: lock.Mutex = .{},
    /// The end of the chunk the drainer is linking, set under `write_lock`
    /// before it reads a row. An in-place overwrite below it lands on a node
    /// the graph will hold at its old vector's position, so `noteOverwrite`
    /// counts it as the graph's, not as the tail's.
    drain_to: std.atomic.Value(usize) = .init(0),
    /// The builder live insertion runs through, made on first use and kept.
    ///
    /// One per collection rather than one per worker, because every live insert
    /// happens under `write_lock`: there is exactly one writer, so the builder
    /// runs unsynchronised exactly as the serial build does. Null until a point
    /// is appended to a collection that already has a published graph, which on
    /// most collections is never.
    live_builder: ?build_hnsw.Builder = null,

    /// Why the last build failed, 0 when it did not. A retry keeps it visible
    /// until a successful publication.
    failure: std.atomic.Value(u16) = .init(0),

    pub fn init(alloc: std.mem.Allocator, capacity: usize) !Index {
        // One bit per row, allocated up front for the same reason as
        // `RowVersions.rows`: the write that needs it has already been accepted.
        var overwrite_log = try std.bit_set.Dynamic.initEmpty(alloc, capacity);
        errdefer overwrite_log.deinit(alloc);
        return .{
            .overwrite_log = .{ .rows = overwrite_log },
            .unlinked = try std.bit_set.Dynamic.initEmpty(alloc, capacity),
        };
    }

    pub fn deinit(self: *Index, alloc: std.mem.Allocator) void {
        self.reset(alloc);
        self.overwrite_log.rows.deinit(alloc);
        self.unlinked.deinit(alloc);
    }

    /// Drop everything published. Requires exclusive access and a joined
    /// builder. The next index request will build from the live rows using the
    /// updated settings.
    pub fn reset(self: *Index, alloc: std.mem.Allocator) void {
        // Before the graph it points at, though it owns none of it: the
        // builder holds six of its own allocations and nothing else frees them.
        if (self.live_builder) |*b| {
            b.deinit(alloc);
            self.live_builder = null;
        }
        if (self.graph) |g| {
            g.deinit();
            alloc.destroy(g);
        }
        _ = self.freeRetired(alloc);
        self.retired_graphs.deinit(alloc);
        self.retired_quant.deinit(alloc);
        if (self.quant.load(.acquire)) |q| destroyStore(alloc, q);
        self.retired_graphs = .empty;
        self.retired_quant = .empty;
        self.graph = null;
        alloc.free(self.rewritten);
        alloc.free(self.rewritten_next);
        self.rewritten = &.{};
        self.rewritten_next = &.{};
        self.quant.store(null, .release);
        self.graph_count.store(0, .release);
        self.state.store(.absent, .release);
        self.failure.store(0, .release);
    }

    pub fn lastError(self: *const Index) ?anyerror {
        const code = self.failure.load(.acquire);
        return if (code == 0) null else @errorFromInt(code);
    }

    pub fn buildFailed(self: *Index, cause: anyerror) void {
        self.failure.store(@intFromError(cause), .release);
        self.state.store(.absent, .release);
    }

    pub fn buildReady(self: *Index) void {
        self.failure.store(0, .release);
        self.state.store(.ready, .release);
    }

    /// A rebuild is due: let the next index request start one. An exchange,
    /// since another writer may have stepped aside after the caller read
    /// `.ready`, and a build started since: `.absent` over its `.building`
    /// would let a second build start beside it.
    pub fn stepAside(self: *Index) void {
        _ = self.state.cmpxchgStrong(.ready, .absent, .acq_rel, .monotonic);
    }

    /// The graph a search may traverse, or null. Loaded once per query, under
    /// the caller's `SearchGuard`; a rebuild publishes with a release store.
    pub inline fn published(self: *const Index) ?*hnsw.Graph {
        // seq_cst rather than acquire: see `SearchGuard.begin`. A reader that
        // takes the guard and then reads a stale pointer here, while
        // `reclaimRetired` reads a stale zero from the counter, is exactly the
        // outcome acquire/release permits and this forbids.
        return @atomicLoad(?*hnsw.Graph, &self.graph, .seq_cst);
    }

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
    pub fn needsRebuild(self: *const Index, id_space: *const IdSpace, config: *const Config) bool {
        // The graph's count first. Points are only added, so the total read after
        // it covers it; read the other way round, an upsert and the drain that
        // linked it could land in between and leave `covered_n > total`.
        const covered_n = self.graph_count.load(.acquire);
        const total = id_space.count();
        if (covered_n == 0) return total > 0;
        std.debug.assert(covered_n <= total);
        if (self.vacuumDue(config)) return true;
        if (self.revived_unlinked.load(.acquire) != 0) return true;
        const overwritten = self.overwritten_since_build.load(.acquire);
        if (total <= covered_n and overwritten == 0) return false;
        const pending: f64 = @floatFromInt(total - covered_n + overwritten);
        const covered: f64 = @floatFromInt(covered_n);
        return pending / covered >= rebuild_ratio;
    }

    /// Qdrant's vacuum condition: more than `deleted_threshold` of a graph of at
    /// least `vacuum_min_vector_number` points deleted since it was built. Strictly
    /// more, as Qdrant's `littered_ratio > deleted_threshold`: with a threshold of
    /// 0, `>=` held for a graph with no deletions at all, so the collection stayed
    /// Yellow and every rebuild left the vacuum due again. The
    /// rebuild it triggers leaves every tombstone out (`buildIndex`), so a query
    /// no longer walks through them.
    pub fn vacuumDue(self: *const Index, config: *const Config) bool {
        const covered = self.graph_count.load(.acquire);
        if (covered == 0 or covered < config.vacuum_min_vector_number) return false;
        const dead: f64 = @floatFromInt(self.deleted_since_build.load(.acquire));
        return dead > config.deleted_threshold * @as(f64, @floatFromInt(covered));
    }

    /// An `m: 0` build is about to read which rows hold which value.
    pub fn beginBlocks(self: *Index, alloc: std.mem.Allocator, capacity: usize) !void {
        const words = (capacity + 63) / 64;
        for ([_]*[]std.atomic.Value(u64){ &self.rewritten, &self.rewritten_next }) |bits| {
            if (bits.len != 0) continue;
            bits.* = try alloc.alloc(std.atomic.Value(u64), words);
            for (bits.*) |*w| w.* = .init(0);
        }
        for (self.rewritten_next) |*w| w.store(0, .monotonic);
    }

    /// `offset`'s payload is about to be replaced. Before it is, so that a
    /// reader whose filter admits the new payload finds the bit.
    pub fn notePayload(self: *Index, offset: u32) void {
        if (self.rewritten_next.len == 0) return;
        const bit = @as(u64, 1) << @intCast(offset % 64);
        for ([_][]std.atomic.Value(u64){ self.rewritten, self.rewritten_next }) |bits| _ = bits[offset / 64].fetchOr(bit, .release);
    }

    /// Whether a row below `end` whose bit is set in `rows` was rewritten.
    pub fn anyRewritten(self: *const Index, rows: []const u64, end: usize) bool {
        for (0..(end + 63) / 64) |i| {
            var both = rows[i] & self.rewritten[i].load(.acquire);
            if (i == end / 64) both &= (@as(u64, 1) << @intCast(end % 64)) - 1;
            if (both != 0) return true;
        }
        return false;
    }

    /// Record an in-place overwrite, and answer whether the published graph
    /// covers the row, so that its codes have to follow (`encodeRow`).
    ///
    /// Called with the write lock held. A row past `graph_count` is in the
    /// pending tail, which is scanned from the arena and re-encoded by the next
    /// build, so it needs neither.
    pub fn noteOverwrite(self: *Index, offset: u32) bool {
        // Under the write lock, so the builder's read of this bit and its
        // publish are ordered against this write; see `overwrite_log`.
        self.overwrite_log.note(offset);
        if (offset >= @max(self.graph_count.load(.acquire), self.drain_to.load(.acquire))) return false;
        _ = self.overwritten_since_build.fetchAdd(1, .monotonic);
        return true;
    }

    /// Keep the quantized codes of an overwritten row the graph covers current.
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
    /// The caller holds a `SearchGuard` for the same reason `search` is: this thread
    /// holds the write lock, not the guard, and `reclaimRetired` frees a retired
    /// store as soon as `readers.active` is zero. Loading the store here and
    /// encoding into it while the build thread swapped and reclaimed it was a
    /// write into freed memory. The guard cannot deadlock against
    /// `beginInPlace`'s drain: that drain runs on this same thread, earlier in
    /// the same `upsert`, and has returned by the time this is reached; no other
    /// writer can be inside `beginInPlace` because this thread holds the lock.
    pub fn encodeRow(self: *Index, offset: u32, vec: []const f32) void {
        const store = self.quant.load(.acquire) orelse return;
        store.store.encodeRow(offset, vec);
        // The builder swaps the store under the write lock this
        // thread holds, so the store just written is still the published one:
        // it was not retired under this write, let alone freed.
        std.debug.assert(self.quant.load(.acquire) == store);
    }

    /// `offset` has just been tombstoned.
    pub fn noteDelete(self: *Index, offset: u32) void {
        if (self.unlinked.isSet(offset)) {
            _ = self.revived_unlinked.fetchSub(1, .release);
        } else if (offset < self.graph_count.load(.acquire)) {
            _ = self.deleted_since_build.fetchAdd(1, .release);
        }
    }

    /// An upsert has just revived the tombstoned `offset` in place.
    pub fn noteRevive(self: *Index, offset: u32) void {
        // `noteDelete` counted it only if the graph links it.
        if (self.unlinked.isSet(offset)) {
            _ = self.revived_unlinked.fetchAdd(1, .release);
        } else if (offset < self.graph_count.load(.acquire) and
            self.deleted_since_build.load(.acquire) > 0)
            _ = self.deleted_since_build.fetchSub(1, .release);
    }

    /// Set in `left_out` every point a build of the first `n` leaves unlinked:
    /// the tombstones from `extend_from`, and in an extended graph the ones an
    /// earlier vacuum left out. Recorded in `unlinked` with the same lock held,
    /// before any of them can be upserted again.
    pub fn leaveOut(self: *Index, deleted: *const Tombstones, extend_from: usize, n: usize, left_out: *std.bit_set.Dynamic) void {
        var it = deleted.bits.iterator(.{});
        while (it.next()) |off| {
            // An extension copies the rows of the points an earlier vacuum left
            // out: still left out here, or the repair pass takes them for
            // orphans and evicts the entry point's links to reach them.
            if (off < n and (off >= extend_from or self.unlinked.isSet(off))) left_out.set(off);
        }
        // A whole build links every live point, so it also forgets one an
        // earlier vacuum left out and an upsert revived in place.
        if (extend_from == 0) self.unlinked.unsetAll();
        self.unlinked.setUnion(left_out.*);
    }

    /// Room for what `publish` retires, so that it cannot fail.
    pub fn reserveRetired(self: *Index, alloc: std.mem.Allocator) !void {
        if (self.graph != null) try self.retired_graphs.ensureUnusedCapacity(alloc, 1);
        if (self.quant.load(.acquire) != null) try self.retired_quant.ensureUnusedCapacity(alloc, 1);
    }

    /// Serve `graph`, built over the first `n` points, and `store`, and retire
    /// what they replace. `moved` rows were overwritten while it was built.
    pub fn publish(self: *Index, graph: *hnsw.Graph, store: ?*QuantizedIndex, n: usize, moved: usize, deleted: *const Tombstones) void {
        const old = self.graph;
        // An atomic store: since the previous graph is served throughout a
        // rebuild, a search may be loading this pointer at this very moment
        // (`publishedGraph`). It sees the old one or the new one, each whole, and
        // the old one is retired below rather than freed while it is held.
        @atomicStore(?*hnsw.Graph, &self.graph, graph, .seq_cst);
        // After the graph: a reader that misses a bit cleared here searches the new one.
        for (self.rewritten, self.rewritten_next) |*now, *next_bits| now.store(next_bits.load(.monotonic), .release);
        if (self.quant.swap(store, .seq_cst)) |previous| self.retired_quant.appendAssumeCapacity(previous);
        self.graph_count.store(n, .release);
        // Not zero: the rows overwritten after the builder read them are in the
        // graph at the wrong position, and `needsRebuild` must know. Storing (not
        // subtracting) is exact here because every writer of this counter holds
        // the lock this thread holds.
        self.overwritten_since_build.store(moved, .release);
        // Tombstones this graph links: deleted after the snapshot above, or below
        // `extend_from` in the copied graph. What the next vacuum would drop.
        // Not the ones any vacuum left out (`unlinked`), this one's or an earlier
        // one's, which an extension copies unlinked: `delete` counts the same way.
        {
            var linked_dead: usize = 0;
            var it = deleted.bits.iterator(.{});
            while (it.next()) |off| {
                if (off < n and !self.unlinked.isSet(off)) linked_dead += 1;
            }
            self.deleted_since_build.store(linked_dead, .release);
            // Left out by this build, and revived in place while it ran.
            var revived: usize = 0;
            var left = self.unlinked.iterator(.{});
            while (left.next()) |off| {
                if (!deleted.isSet(off)) revived += 1;
            }
            self.revived_unlinked.store(revived, .release);
        }
        // Retire, never free *here*: a search may still be traversing it. See
        // `retired_graphs`.
        if (old) |o| self.retired_graphs.appendAssumeCapacity(o);
    }

    /// Serve `graph`, read back from a snapshot.
    pub fn restore(self: *Index, graph: *hnsw.Graph) void {
        self.graph = graph;
        self.graph_count.store(graph.count, .release);
        self.state.store(.ready, .release);
    }

    /// Which of the `total` restored points the restored graph links. Not
    /// recorded, but readable: a point a vacuum left out has an empty level-0
    /// row (`BuildOptions.left_out`), and any other node of a graph of two or
    /// more has a neighbour. A linked tombstone is what the next vacuum drops
    /// (`deleted_since_build`) and revives in place on an upsert; every other
    /// one is `unlinked`, as the build that left it out recorded. A live point
    /// without a row was revived in place at full capacity and saved before
    /// the rebuild that would have linked it (`revived_unlinked`).
    pub fn restoreUnlinked(self: *Index, deleted: *const Tombstones, total: usize) void {
        var linked_dead: usize = 0;
        var revived: usize = 0;
        for (0..total) |off| {
            const row: enum { linked, empty, none } = if (self.graph) |g|
                if (off >= g.count or g.params.m0 == 0) .none else if (g.level0Slice(@intCast(off))[0] != hnsw.empty_neighbour) .linked else .empty
            else
                .none;
            if (deleted.isSet(off)) {
                if (row == .linked) linked_dead += 1 else self.unlinked.set(off);
            } else if (row == .empty and self.graph.?.count > 1) {
                self.unlinked.set(off);
                revived += 1;
            }
        }
        self.deleted_since_build.store(linked_dead, .release);
        self.revived_unlinked.store(revived, .release);
    }

    /// `[from, to)` is about to be linked by the drainer.
    pub fn beginDrain(self: *Index, to: usize) void {
        self.drain_to.store(to, .release);
    }

    /// Nothing was published, so the chunk is tail again: an overwrite in
    /// it must not count against the graph (`noteOverwrite`).
    pub fn abandonDrain(self: *Index) void {
        self.drain_to.store(self.graph_count.load(.acquire), .release);
    }

    /// The drainer linked `[from, to)` into the published graph.
    pub fn publishDrained(self: *Index, from: usize, to: usize, deleted: *const Tombstones) void {
        self.graph_count.store(to, .release);
        // Deleted while still in the tail, where `noteDelete` does not count it.
        // The graph links it from here, so the next vacuum has it to drop.
        var linked_dead: usize = 0;
        // One `restoreUnlinked` marked was never counted, and its removal
        // from `unlinked` is a rebuild's.
        for (from..to) |off| linked_dead += @intFromBool(deleted.isSet(off) and !self.unlinked.isSet(off));
        _ = self.deleted_since_build.fetchAdd(linked_dead, .release);
    }

    /// Free everything retired by an earlier rebuild, if no search can hold it.
    ///
    /// Called by the build thread after it has published a replacement. Retained
    /// memory is not a leak in the "forgot to free" sense, it is a leak in the
    /// sense that matters: measured at 676 KB per graph at capacity 4096, which is
    /// ~181 MB per graph at the headline capacity of 1.1M, plus ~141 MB per
    /// retired SQ8 store. Five rebuilds under a write-heavy workload held about
    /// 1.3 GB that could never be returned, and `rebuild_ratio` bounds the pending
    /// tail rather than the number of rebuilds.
    ///
    /// Returns the number of items freed, which is what the test asserts on.
    pub fn reclaim(self: *Index, alloc: std.mem.Allocator, readers: *const Readers) usize {
        // Zero readers means every search that could have observed a replaced
        // pointer has returned: a search that starts after this load reads the
        // *current* graph, because publication happened before the caller invoked
        // this. A non-zero count is not a failure, it just defers the work to the
        // drainer or the next rebuild.
        // seq_cst: the writer half of the store-buffering pair `SearchGuard.begin`
        // describes, against the publication a few lines above the call site.
        if (readers.active.load(.seq_cst) != 0) return 0;
        return self.freeRetired(alloc);
    }

    /// Free every retired graph and store, and return how many there were. The
    /// caller knows no search still reads one (`reclaim`, `reset`).
    fn freeRetired(self: *Index, alloc: std.mem.Allocator) usize {
        const freed = self.retired_graphs.items.len + self.retired_quant.items.len;
        for (self.retired_graphs.items) |g| {
            g.deinit();
            alloc.destroy(g);
        }
        self.retired_graphs.clearRetainingCapacity();
        for (self.retired_quant.items) |q| destroyStore(alloc, q);
        self.retired_quant.clearRetainingCapacity();
        return freed;
    }

    /// Extend the published graph by the point just appended, or leave it to the
    /// tail scan.
    ///
    /// Best effort by design: every reason to decline leaves the point exactly
    /// where it would have been without the flag, in `[graph.count, total)`, which
    /// `scanPendingTail` covers exhaustively. So a declined insert costs the tail
    /// scan it already cost and never correctness.
    ///
    /// Declines while a rebuild copies the graph (`writer`, which is taken
    /// before `write_lock` and so cannot be waited for here), when there is no
    /// graph to extend, when the graph is already behind
    /// (a tail exists, and filling the frontier out of order would strand the
    /// nodes in between), and when the builder cannot be made or the CSR is full.
    ///
    /// The caller holds `write_lock`.
    pub fn insertLive(self: *Index, alloc: std.mem.Allocator, scorer: build_hnsw.Scorer, offset: u32) void {
        if (!self.writer.tryLock()) return;
        defer self.writer.unlock();
        const g = self.published() orelse return;
        if (@atomicLoad(usize, &g.count, .acquire) != offset) return;
        // Never into a quantized collection. §6.7's stage 1 traverses on *codes*,
        // and the quantizer encoded the points the build covered: a live-inserted
        // point would be reachable in the graph with no code to score it by. The
        // pending tail is what scores those, in fp32, and it only does so while the
        // graph does not claim them. Caught by the quantized path's differential
        // test against the exact scan, which returned a stale point as the nearest.
        if (self.quant.load(.acquire) != null) return;

        if (self.live_builder) |*b| {
            // A rebuild publishes a new graph; the builder follows it. The scratch
            // is sized to the collection's capacity, which does not change.
            b.graph = g;
        } else {
            self.live_builder = build_hnsw.Builder.init(alloc, g, scorer) catch return;
        }
        build_hnsw.insertLive(&self.live_builder.?, offset) catch return;
        self.graph_count.store(@as(usize, offset) + 1, .release);
    }
};

fn destroyStore(alloc: std.mem.Allocator, store: *QuantizedIndex) void {
    store.store.deinit(alloc);
    alloc.destroy(store);
}
