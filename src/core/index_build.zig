//! Building, publishing and retiring a collection's graph and quantized
//! store, and draining its tail into the graph (split out of
//! `collection.zig`, which re-exports these names).

const std = @import("std");
const builtin = @import("builtin");
const index_log = @import("index_log.zig");
const storage = @import("storage.zig");
const hnsw = @import("../index/hnsw.zig");
const build_hnsw = @import("../index/build.zig");
const payload_links = @import("../index/payload_links.zig");
const quantized = @import("quantized.zig");
const quant_mod = @import("../quant/quant.zig");
const collection = @import("collection_state.zig");
const vector_space = collection.Scoring;

const Collection = collection.Collection;
const Error = collection.Error;
const payload_mod = @import("payload.zig");
const QuantizedIndex = @import("published_index.zig").QuantizedIndex;
const monotonicNs = collection.monotonicNs;
const publishedGraph = collection.publishedGraph;
const CodeScorer = vector_space.CodeScorer;
const scorerFor = vector_space.scorerFor;

pub fn reclaimRetired(coll: *Collection) usize {
    return coll.index.reclaim(coll.alloc, &coll.readers);
}

/// A graph whose links live under `placement`, Qdrant's
/// `GraphLinksResidency`: `pinned` on the heap (`hnsw.Graph.init`), `cached`
/// and `cold` in a shared mapping of an unnamed file in `dir`
/// (`storage.openUnnamed`), populated at map time or faulted in by the walks
/// that read them, and evictable either way. The per-node offsets and levels
/// stay on the heap: they are what Qdrant keeps in its links file's header and
/// reads once per node, not per hop.
///
/// The build writes the links through the mapping, so a graph just built is in
/// the page cache whatever its placement, as the arena is after an upload:
/// a cold measurement drops the cache first (`storage.residentPages`'s test).
pub fn mapGraph(alloc: std.mem.Allocator, params: hnsw.Params, capacity: usize, placement: storage.Placement, dir: ?[]const u8) !hnsw.Graph {
    if (!placement.isMapped()) return hnsw.Graph.init(alloc, params, capacity);
    const d = dir orelse return Error.PlacementNeedsDirectory;
    const len = hnsw.Graph.linksLen(params, capacity);
    const words = len.level0 + len.upper;
    // `m: 0` has no links, and neither a file nor a mapping of no bytes.
    const bytes = @max(1, words * @sizeOf(u32));
    const fd = try storage.openUnnamed(d, bytes);
    // The mapping keeps the file; the descriptor is not needed past it.
    defer storage.closeFd(fd);
    const region = try alloc.create(storage.Region);
    errdefer alloc.destroy(region);
    region.* = try storage.mapRegion(fd, 0, bytes, placement);
    errdefer region.deinit();
    const links: [*]u32 = @ptrCast(region.bytes.ptr);
    const owner = try alloc.create(MappedLinks);
    errdefer alloc.destroy(owner);
    owner.* = .{ .alloc = alloc, .region = region };
    return hnsw.Graph.initBorrowed(alloc, params, capacity, links[0..len.level0], links[len.level0..words], .{ .ctx = owner, .release = MappedLinks.release });
}

const MappedLinks = struct {
    alloc: std.mem.Allocator,
    region: *storage.Region,

    fn release(ctx: *anyopaque) void {
        const self: *MappedLinks = @ptrCast(@alignCast(ctx));
        self.region.deinit();
        self.alloc.destroy(self.region);
        self.alloc.destroy(self);
    }
};

/// Simulator-only cooperative boundaries. The index writer stays held at
/// each point. Neither a collection write lock nor a reader guard may be
/// held here, as the scheduler can run a foreground request to completion.
pub const Interleave = struct {
    pub const Point = enum { graph_publish, drain_link, drain_publish };
    context: *anyopaque,
    callback: *const fn (*anyopaque, Point) void,
    pub threadlocal var current: ?Interleave = null;

    inline fn pause(point: Point) void {
        if (@import("../sysinfo.zig").simulation) {
            if (current) |hook| hook.callback(hook.context, point);
        }
    }
};

pub const BuildMode = enum {
    /// §8.7 option (c): deterministic, single-threaded. What conformance uses.
    serial,
    /// §8.7 option (b): all cores, checksum-stable per (seed, thread count).
    parallel,
};

/// Build the HNSW graph over everything currently ingested.
///
/// Synchronous. `Engine.ensureIndexBuilding` runs this on its own thread so the RPC
/// that triggers it can return Yellow immediately, which is what bfb's poll
/// loop expects to see.
pub fn buildIndex(coll: *Collection, mode: BuildMode, threads: usize) !void {
    // The drainer links into the published graph, which this copies to extend
    // and then replaces; neither may run while the other writes it.
    coll.index.writer.lock();
    defer coll.index.writer.unlock();
    const n = coll.id_space.count();
    if (n == 0) {
        // Nothing to build over, but the same publish rule as below: under
        // the write lock, then ask whether ingest already outran it. Without
        // the second step a point that landed between the read of `n` and
        // this store left the collection `.ready` over no graph, Yellow, and
        // `ensureIndexBuilding` early-outs on `.ready`, so `wait_index` hung
        // until the next upsert happened to invalidate.
        coll.write_lock.lock();
        defer coll.write_lock.unlock();
        coll.index.buildReady();
        invalidateIndex(coll);
        return;
    }

    // §6.5 quotes 26 s for a 1M bulk build. Measured, that figure
    // holds for no configuration this project runs: a quiet 1M build at d=128
    // is 15-45 s, the same count at d=1536 is 250-348 s, and a build competing
    // with the queries of the row that provoked it is 105 s. Build time scales
    // with the vector width and collapses under contention, so one number
    // cannot describe it. W11 measured 489
    // qps over a 102 s row without ever recovering, which is only explicable
    // if the build ran far longer than that under contention with the queries,
    // or did not finish. Neither could be told from the outside: `server.log`
    // recorded the startup banner and nothing else, so the question stayed a
    // hypothesis through two reports. One line in and one line out is enough
    // to settle it, and a rebuild is bounded by `rebuild_ratio` so this cannot
    // become chatter.
    const build_started_ns = monotonicNs();
    const pending_at_entry = n -| coll.index.graph_count.load(.acquire);
    if (log_rebuilds) index_log.print(
        "index: rebuild start points={d} pending={d} overwritten={d} threads={d} mode={s}\n",
        .{ n, pending_at_entry, coll.index.overwritten_since_build.load(.acquire), threads, @tagName(mode) },
    );

    const g = try coll.alloc.create(hnsw.Graph);
    errdefer coll.alloc.destroy(g);
    g.* = try mapGraph(coll.alloc, hnsw.Params.fromM(
        coll.config.hnsw_m,
        coll.config.hnsw_ef_construct,
        coll.config.seed,
    ), coll.config.capacity, coll.config.graph_placement, coll.config.dir);
    errdefer g.deinit();

    // Scratch for widening rows the builder has to re-encode at publish
    // (below). Taken before the log opens so that an allocation failure
    // cannot leave a build with overwrites it recorded but cannot apply.
    const widen = try coll.alloc.alloc(f32, coll.config.dim);
    defer coll.alloc.free(widen);

    if (coll.config.hnsw_m == 0) {
        coll.write_lock.lock();
        defer coll.write_lock.unlock();
        try coll.index.beginBlocks(coll.alloc, coll.config.capacity);
    }

    // From here until publish, every overwrite is logged as well as applied:
    // the builder is about to read rows it will not look at again.
    coll.write_lock.lock();
    coll.index.overwrite_log.active = true;
    coll.write_lock.unlock();
    // If the build fails partway, close the log so the next one starts clean.
    errdefer {
        coll.write_lock.lock();
        coll.index.overwrite_log.close();
        coll.write_lock.unlock();
    }

    const extend_from = extendPublished(coll, g, mode, n);
    if (log_rebuilds and extend_from > 0) index_log.print(
        "index: extending from {d} rather than rebuilding {d}\n",
        .{ extend_from, n },
    );
    // The vacuum: every point tombstoned now, in the range this build links,
    // is left out of the graph (`BuildOptions.left_out`). Taken under the
    // lock so it is one instant's tombstones, and recorded in `unlinked`
    // before any of them can be upserted again.
    var left_out = try std.bit_set.Dynamic.initEmpty(coll.alloc, coll.config.capacity);
    defer left_out.deinit(coll.alloc);
    {
        coll.write_lock.lock();
        defer coll.write_lock.unlock();
        coll.index.leaveOut(&coll.deleted, extend_from, n, &left_out);
    }
    const opts: build_hnsw.BuildOptions = .{ .cancel = &coll.drop_requested, .left_out = &left_out };
    // §6.7's codes first, and the graph built with them where a code-to-code
    // score exists (`CodeScorer`): findings 68, a quantized collection's graph
    // cost what the fp32 one does (dbpedia W7-upload 275 s against Qdrant's
    // 137, its cycles its W2's), where Qdrant's cost a fraction of its own.
    //
    // A failure here fails the build, like every other allocation in it: the
    // `catch {}` that used to sit here published the graph over the codes of
    // the *previous* build, zero for every row appended since, on a
    // collection that told its client it was quantized. `buildQuantStore`
    // publishes nothing on error, so the previous store stays served, the errdefers
    // above drop the graph and close the log, and the caller
    // (`ensureIndexBuilding`) returns the collection to `.absent` for the
    // next poll to retry. Built here and published with the graph below.
    var pending: ?quantized.Store = if (coll.quant_mode != .none)
        try buildQuantStore(coll, coll.quant_mode, threads)
    else
        null;
    errdefer if (pending) |*st| st.deinit(coll.alloc);
    // SAFETY: read only through the scorer `bind` returns, which it initialises first.
    var code_scorer: CodeScorer = undefined;
    const scorer = (if (pending) |*st| code_scorer.bind(coll, st) else null) orelse scorerFor(coll);
    try linkGraph(coll, g, scorer, mode, extend_from, n, threads, opts);
    try buildPayloadLinks(coll, g, scorer, n, threads);
    // Reserve all fallible bookkeeping before making either pointer visible.
    try coll.index.reserveRetired(coll.alloc);
    const next = if (pending) |st| blk: {
        const snapshot = try coll.alloc.create(QuantizedIndex);
        snapshot.* = .{ .graph = g, .store = st };
        break :blk snapshot;
    } else null;

    if (@import("builtin").is_test) {
        if (coll.build_hook) |hook| hook(coll);
    }

    Interleave.pause(.graph_publish);
    const published = publishBuilt(coll, g, next, n, widen);

    // Published, so the timing is a fact rather than an estimate. `again=true`
    // says ingest outran this build and the next one is already due, which is
    // the shape a row like W11 would show if it never returned to a quiet
    // graph for the whole measurement.
    if (log_rebuilds) index_log.print(
        "index: rebuild published points={d} re-encoded={d} ms={d} again={}\n",
        .{ n, published.moved, (monotonicNs() -| build_started_ns) / std.time.ns_per_ms, published.due_again },
    );
    if (log_rebuilds) logGraphQuality(coll.alloc, g);

    // Reclaim, now that the replacement is published. Without this the
    // retired list only ever grew: every rebuild added a graph (and, on a
    // quantized collection, a store) that lived until the collection was
    // dropped. If a search is in flight the reclaim is skipped and the drainer
    // or the next rebuild retries, so this is best-effort by design and never blocks the
    // build on a reader.
    _ = reclaimRetired(coll);
}

/// Extend the published graph rather than rebuild it, where that is sound:
/// copy it into `g` and return the count it covers, or 0 for a whole build.
///
/// A rebuild costs the whole collection every time: W11 appends 200,000
/// points to 1,000,000 and re-inserts all 1,200,000, and every query scans
/// the pending tail until it lands (findings 25, 31: the row reads 0.41x).
/// A bulk build *is* insertion one node at a time into a graph that already
/// holds its predecessors, so inserting only what arrived is the same
/// operation for six times less work.
///
/// Three conditions, and all three are about soundness rather than taste:
///
///   * the published graph must have the parameters this build was asked
///     for, or the extension inherits a graph nobody requested;
///   * nothing may have been overwritten in place since it was built. An
///     overwritten row sits in the graph at the position its *old* vector
///     occupied, and only a full rebuild moves it. `overwritten_since_build`
///     is exactly that count;
///   * and it must actually be smaller, or there is nothing to extend.
///
/// The copy is what keeps this safe with no new concurrency: readers keep
/// traversing the old graph, untouched, and see the new points when this one
/// is published. Nothing here mutates a graph a reader can reach, which is
/// what separates it from the live insertion findings 31 asks for, and is
/// why it can be done now.
fn extendPublished(coll: *Collection, g: *hnsw.Graph, mode: BuildMode, n: usize) usize {
    if (mode != .parallel) return 0;
    const old_g = publishedGraph(coll) orelse return 0;
    if (coll.index.overwritten_since_build.load(.acquire) != 0) return 0;
    // A vacuum is a whole rebuild: the copy would keep every tombstone
    // it links.
    if (vacuumDue(coll)) return 0;
    // Nor would it link a point an earlier vacuum left out.
    if (coll.index.revived_unlinked.load(.acquire) != 0) return 0;
    if (old_g.count == 0 or old_g.count >= n) return 0;
    if (entryLeftOut(old_g)) return 0;
    if (!std.meta.eql(old_g.params, g.params)) return 0;
    if (old_g.capacity != g.capacity) return 0;
    g.copyFrom(old_g);
    return old_g.count;
}

/// Whether the graph's way in is a point its build left out, which only a
/// build that left every point out has: what links from there links live
/// points to a dead one. A graph of `m: 0` links nothing at all.
fn entryLeftOut(g: *const hnsw.Graph) bool {
    return g.count > 1 and g.params.m0 != 0 and g.level0Slice(g.loadEntry().entry_point)[0] == hnsw.empty_neighbour;
}

/// Link the points `[extend_from, n)` into `g`.
fn linkGraph(coll: *Collection, g: *hnsw.Graph, scorer: build_hnsw.Scorer, mode: BuildMode, extend_from: usize, n: usize, threads: usize, opts: build_hnsw.BuildOptions) !void {
    // `m: 0` builds no main graph (Qdrant's multitenant setting): every
    // point is a node with no links, and the payload blocks below are the
    // only edges.
    if (coll.config.hnsw_m == 0) {
        g.count = n;
        g.entry_point = 0;
    } else switch (mode) {
        .serial => {
            var b = try build_hnsw.Builder.init(coll.alloc, g, scorer);
            defer b.deinit(coll.alloc);
            try b.buildSerial(n, opts);
        },
        .parallel => {
            const stats = try build_hnsw.extendParallel(coll.alloc, g, scorer, extend_from, n, threads, opts);
            // §6.5: "Measure lock contention explicitly; if it shows,
            // partition-then-merge is the fallback." The measurement was
            // taken and then parked on a `build_stats` field that nothing
            // ever read, which is the same as not taking it: the fallback
            // cannot be triggered by a number no operator can see. `repaired`
            // rides along because it is the size of the effect findings 34 is
            // about.
            if (log_rebuilds) index_log.print(
                "index: parallel build threads={d} nodes={d} repaired={d} contended={d}\n",
                .{ stats.threads, stats.nodes, stats.repaired, stats.contended_acquisitions },
            );
        },
    }
}

/// Bring the private store up to date with the overwrites the build missed,
/// make it and `g` the published ones, and settle the index state. `moved`
/// is how many rows were re-encoded, `due_again` whether ingest already
/// outran this build.
fn publishBuilt(coll: *Collection, g: *hnsw.Graph, next: ?*QuantizedIndex, n: usize, widen: []f32) struct { moved: usize, due_again: bool } {
    // Replay into the private store before readers can see it. Writers
    // racing the build recorded every overwrite under this same lock.
    coll.write_lock.lock();
    defer coll.write_lock.unlock();
    var moved: usize = 0;
    {
        var it = coll.index.overwrite_log.rows.iterator(.{});
        while (it.next()) |off| {
            // Past `n` is the tail: neither in this graph nor in these codes,
            // and the next build reads it fresh.
            if (off >= n) continue;
            moved += 1;
            if (next) |idx| idx.store.encodeRow(@intCast(off), coll.space.readInto(@intCast(off), widen));
        }
        coll.index.overwrite_log.close();
    }
    coll.index.publish(g, next, n, moved, &coll.deleted);

    // Publish first, *then* ask whether ingest already outran this graph.
    //
    // A write that landed during the build is not lost by publishing
    // `.ready`: an appended row is past `n` and served by `scanPendingTail`,
    // an overwritten row is on the log just replayed and counted above, and a
    // delete is filtered at query time. So the graph goes out, and the same
    // rule that governs a write *after* publish decides whether a rebuild is
    // due (`invalidateIndex` from `.ready`: `needsRebuild`'s ratio). It used
    // to be a flag, set by any write during the build, that sent this to
    // `.absent` unconditionally, so under sustained writes (W11) a correct
    // graph was thrown away at every publish, every query brute-forced, and
    // the collection never returned to `.ready`.
    //
    // Under the lock, so the count `needsRebuild` reads covers every write
    // that observed `.building`; a write that observes `.ready` runs the
    // same check itself from the API layer. Both downgrade from `.ready` only
    // (`Index.stepAside`), so the later one cannot undo the build that the
    // earlier one let start.
    coll.index.buildReady();
    const due_again = needsRebuild(coll);
    invalidateIndex(coll);
    return .{ .moved = moved, .due_again = due_again };
}

/// `hnsw_config.full_scan_threshold` in points, Qdrant's integer arithmetic
/// (`HnswGraphConfig`: kilobytes over the vector's bytes).
pub fn fullScanThresholdPoints(coll: *const Collection) usize {
    const avg_vector_size = coll.config.dim * coll.config.datatype.elemSize();
    // `saturating_mul`, as Qdrant's is: the value is client-supplied.
    const kb = coll.config.hnsw_full_scan_threshold_kb;
    const bytes: usize = if (kb > std.math.maxInt(usize) / 1024) std.math.maxInt(usize) else kb * 1024;
    return if (avg_vector_size == 0) 1 else bytes / avg_vector_size;
}

/// The largest payload block worth linking in a graph of `n` points with
/// `g`'s level-0 links: Qdrant's `max_block_size`, `n / K * 4` for `K` the
/// average links per point, since a block larger than the graph's
/// percolation point stays connected through the main graph.
fn maxPayloadBlock(g: *const hnsw.Graph, n: usize) usize {
    // Without a main graph nothing else connects a block: Qdrant builds
    // every one (`max_block_size`, `has_main_graph`).
    if (g.params.m0 == 0) return std.math.maxInt(usize);
    var links: usize = 0;
    for (g.level0[0 .. n * g.params.m0]) |l| {
        if (l != hnsw.empty_neighbour) links += 1;
    }
    const k = @max(links / @max(n, 1), 1);
    return n / k * 4;
}

/// Qdrant's payload blocks over `g`'s first `n` points
/// (`index/payload_links.zig`), from the indexed payload fields as they stand
/// (`payload.forEachPayloadBlock`), with `payload_m` (default `m`;
/// 0 builds none). Tombstoned points are left out of every block.
fn buildPayloadLinks(coll: *Collection, g: *hnsw.Graph, scorer: build_hnsw.Scorer, n: usize, threads: usize) !void {
    const pm = coll.config.hnsw_payload_m orelse coll.config.hnsw_m;
    if (pm == 0 or coll.payload.fields.items.len == 0) return;
    const started_ns = monotonicNs();
    // The blocks are copied out under the payload's shared lock and linked
    // after it is released: a payload upsert takes that lock exclusively
    // under `write_lock`, so holding it across every block's HNSW build
    // stalled writes, and filtered searches behind them, for the whole phase.
    const Sink = struct {
        coll: *Collection,
        n: usize,
        points: std.ArrayList(u32) = .empty,
        /// End of each block in `points`, and its `blockKey`.
        ends: std.ArrayList(struct { end: usize, key: ?u64 }) = .empty,

        pub fn block(self: *@This(), c: payload_mod.Condition, points: []const u32) !void {
            for (points) |p| {
                if (p < self.n and !self.coll.deleted.isSet(p)) try self.points.append(self.coll.alloc, p);
            }
            try self.ends.append(self.coll.alloc, .{ .end = self.points.items.len, .key = payload_mod.blockKey(c) });
        }
    };
    var sink = Sink{ .coll = coll, .n = n };
    defer sink.points.deinit(coll.alloc);
    defer sink.ends.deinit(coll.alloc);
    {
        coll.payload.lockFields();
        defer coll.payload.unlockFields();
        try payload_mod.forEachPayloadBlock(&coll.payload, coll.alloc, fullScanThresholdPoints(coll), maxPayloadBlock(g, n), &sink);
    }
    var collector: payload_links.Collector = .{};
    defer collector.deinit(coll.alloc);
    const params = hnsw.Params.fromM(pm, coll.config.hnsw_ef_construct, coll.config.seed);
    var start: usize = 0;
    for (sink.ends.items) |b| {
        if (@import("builtin").is_test) {
            if (coll.payload_link_hook) |hook| hook(coll);
        }
        try collector.linkBlock(coll.alloc, scorer, sink.points.items[start..b.end], params, threads, &coll.drop_requested);
        if (b.key) |key| try g.payload_blocks.put(g.alloc, key, {});
        start = b.end;
    }
    const kept = try collector.finish(g, n);
    if (log_rebuilds) index_log.print(
        "index: payload blocks={d} points={d} links={d} payload_m={d} ms={d}\n",
        .{ collector.blocks, collector.points, kept, pm, (monotonicNs() -| started_ns) / std.time.ns_per_ms },
    );
}

/// What `buildQuantStore` hands the builder: the collection, plus one row of
/// scratch to widen into. Single-threaded by construction, since the build
/// runs inside the build lock.
const SourceCtx = struct {
    coll: *const Collection,
    scratch: []f32,
};

/// Train and encode a store from the arena, publishing nothing. `threads`
/// is for the parts of the build that parallelise without changing the
/// store (PQ training and encoding, `quantized.BuildOptions.threads`).
fn buildQuantStore(coll: *Collection, mode: quant_mod.Mode, threads: usize) !quantized.Store {
    // Quantization trains and encodes from fp32. On a narrow collection that
    // means widening each row into scratch: quantizing an already-narrow store
    // is a second lossy step, and §6.7's codebooks are defined over the values,
    // not over their storage width.
    const widen = try coll.alloc.alloc(f32, coll.config.dim);
    defer coll.alloc.free(widen);
    var ctx = SourceCtx{ .coll = coll, .scratch = widen };
    const src = quantized.Source{
        .ctx = @ptrCast(&ctx),
        .row = struct {
            fn f(c: *const anyopaque, offset: u32) []const f32 {
                const sc: *const SourceCtx = @ptrCast(@alignCast(c));
                return sc.coll.space.readIntoGuarded(&sc.coll.versions, offset, sc.scratch);
            }
        }.f,
        // The same read into a caller-owned scratch, so the encoding threads
        // do not share `widen`.
        .row_into = struct {
            fn f(c: *const anyopaque, offset: u32, scratch: []f32) []const f32 {
                const sc: *const SourceCtx = @ptrCast(@alignCast(c));
                return sc.coll.space.readIntoGuarded(&sc.coll.versions, offset, scratch);
            }
        }.f,
        .count = coll.id_space.count(),
        .dim = coll.config.dim,
    };
    return quantized.buildWith(coll.alloc, mode, src, coll.config.capacity, .{
        .quantile = coll.quant_quantile,
        .threads = threads,
        .metric = coll.config.metric,
        .codes_placement = coll.config.codes_placement,
        .dir = coll.config.dir,
    });
}

/// What this particular build produced, beside how long it took.
///
/// §8.7 records that `buildParallel`'s graph depends on the thread
/// interleaving and offers `buildSerial` as the conformance fallback, so an
/// unstable checksum was known and accepted. What was never recorded is what
/// the instability is *worth*: findings 34 measured three builds of SIFT1M at
/// the same parameters on the same host reaching recall@10 of 0.99957, 0.99678
/// and 0.99337 at `ef` 512, a spread wider than the distance between this
/// engine and Qdrant, against Qdrant's own 0.00009 over three builds.
///
/// A node nothing points at is invisible to search at any `ef`, so the orphan
/// count is where a graph-quality difference should show. Logged rather than
/// asserted: the number is the subject of an open question, and the harness
/// reads it out of `server.log` so a run can put each pass's graph beside that
/// pass's recall instead of inferring one from the other.
///
/// Costs one pass over the edges (about 16M visits on a 1M-point graph at
/// m=16, tens of milliseconds against a build measured in tens of seconds)
/// and is skipped entirely under `zig build test` with the rest of the
/// narration. A failure to allocate is not a failure to build: it prints
/// nothing and returns.
pub fn logGraphQuality(alloc: std.mem.Allocator, graph: *const hnsw.Graph) void {
    // No main graph (`m: 0`) has nothing to reach: its only links are the
    // payload blocks', and `reachability` reads level 0, which it lacks.
    if (graph.params.m0 == 0) return;
    const r = build_hnsw.reachability(alloc, graph) catch return;
    // `seed` is on this line because nothing else in a run records it. §8.7
    // asks for it in `meta.json`; this is what lets a *run* carry it too. It
    // is provenance rather than a correction: under this level draw six builds
    // at four seeds sit within 0.00003 of recall@10 at `ef` 512 (`decisions.md`).
    index_log.print(
        "index: graph checksum={x} nodes={d} unreachable={d} in_degree_zero={d} " ++
            "unreachable_with_out_edges={d} seed=0x{x}\n",
        .{
            graph.checksum(),             graph.count,
            graph.count -| r.reachable,   r.in_degree_zero,
            r.unreachable_with_out_edges, graph.params.seed,
        },
    );
}

/// Whether `buildIndex` narrates itself.
///
/// Off under `zig build test`: the suite builds hundreds of small indexes and
/// 562 lines of rebuild narration buried the one line a failing test prints.
/// A running server rebuilds at a rate `rebuild_ratio` bounds, so there it is
/// two lines an hour, not chatter.
const log_rebuilds = !builtin.is_test;

/// Record that points were written.
///
/// **This no longer drops the graph.** It used to: any upsert set the state to
/// `.absent`, so the next query brute-forced the entire collection and kept
/// doing so until a rebuild finished. W11 measured that collapse at 121 qps
/// against 1,645 for an engine that indexes incrementally, the one workload
/// where the strawman lost, and it lost by 15x.
///
/// A graph built over the first N points stays *correct* for those N points
/// when point N+1 arrives; it is merely incomplete. `search` covers the
/// difference by scanning the tail exhaustively, which costs recall nothing and
/// costs time in proportion to the tail. So the graph is kept and a rebuild is
/// scheduled only once the tail is large enough to matter.
pub fn invalidateIndex(coll: *Collection) void {
    switch (coll.index.state.load(.acquire)) {
        .ready => {
            // Keep serving from the graph; `search` scans whatever is past
            // `graph.count`. Only step aside for a rebuild when the tail has
            // grown past `rebuild_ratio`.
            // `graph_count` is left alone. The graph is still traversed
            // (`choosePath`) and still covers its rows, so they are indexed;
            // zeroing it reported W11's bench2 as 0 of 1,250,000 indexed
            // while 1,000,000 were being answered from the graph, and Qdrant
            // in the same state reported 1,220,500. The rebuild's publish
            // stores the new count.
            if (needsRebuild(coll)) {
                coll.index.stepAside();
            }
        },
        // Points that arrive *during* a build are not in the graph it will
        // publish (`buildIndex` snapshots the count at entry), but nothing
        // needs recording here: the build re-runs this function's `.ready`
        // arm itself, under the write lock, immediately after publishing, so
        // it sees this write's count. Doing more here (a "stale" flag that
        // downgraded the publish to `.absent`) threw away a correct graph on
        // every write-during-build; doing less than the build's own check
        // stranded those points, `status()` Yellow forever with no rebuild
        // able to start.
        .building, .absent => {},
    }
}

/// How many appended points the drainer links before it publishes them.
///
/// A reader sees none of a chunk until all of it is linked, so this is the
/// drain's visibility latency: 1,024 points at d=1536 is about a quarter of a
/// second on eight threads, against a W11-steady append of 26 s.
pub const drain_chunk: usize = 1024;

/// Link the pending tail into the published graph in the background, a chunk
/// at a time, until nothing is pending or a rebuild is due.
///
/// Every query scans the tail exhaustively, so a point that waits there costs
/// every query until a rebuild: at d=1536 W11-steady's 49,500 appended points
/// were 304 MB a query and search fell from 3,570 to 244 qps (findings 8), and
/// the rebuild never published inside the row (findings 11). Linking a point
/// costs about one query, once. Past `rebuild_ratio` a rebuild takes over, as
/// before, and that keeps bulk ingest into a built graph on the parallel
/// build. Quantized collections are left to the rebuild: §6.7 traverses on
/// codes, and a linked point would have none (`liveInsert`).
pub fn drainTail(coll: *Collection, threads: usize) void {
    defer coll.lifecycle.drain_running.store(false, .release);
    const t0 = monotonicNs();
    const from = coll.index.graph_count.load(.acquire);
    var chunks: usize = 0;
    while (drainChunk(coll, threads)) chunks += 1;
    // One line per drain, as a rebuild has two: whether the drainer kept up
    // with the writer is the whole question a mixed row asks of it, and
    // `pending` at exit is the answer (0 when it caught up, or the tail it
    // left to a rebuild).
    const to = coll.index.graph_count.load(.acquire);
    if (log_rebuilds and chunks > 0) index_log.print(
        "index: drain linked={d} chunks={d} ms={d} pending={d} rebuild_due={}\n",
        .{ to - from, chunks, (monotonicNs() -| t0) / std.time.ns_per_ms, coll.id_space.count() -| to, needsRebuild(coll) },
    );
}

/// One chunk of `drainTail`; false when there is nothing to do or it must stop.
pub fn drainChunk(coll: *Collection, threads: usize) bool {
    // No main graph to link into (`m: 0`): appended points stay in the
    // scanned tail until a rebuild links their payload blocks, as Qdrant's
    // stay in its unindexed appendable segment.
    if (coll.config.hnsw_m == 0) return false;
    coll.index.writer.lock();
    defer coll.index.writer.unlock();
    if (coll.drop_requested.load(.acquire)) return false;
    // A rebuild that found a search in flight left its predecessor retired;
    // under steady appends the drainer runs long before the next rebuild does.
    if (coll.index.retired_graphs.items.len + coll.index.retired_quant.items.len != 0) _ = reclaimRetired(coll);
    if (coll.index.state.load(.acquire) != .ready) return false;
    if (coll.index.quant.load(.acquire) != null) return false;
    if (needsRebuild(coll)) return false;
    // Stable while `Index.writer` is held: only a rebuild replaces it.
    const g = publishedGraph(coll) orelse return false;
    const from = @atomicLoad(usize, &g.count, .acquire);
    const total = coll.id_space.count();
    if (from == 0 or from >= total or entryLeftOut(g)) return false;
    const to = @min(total, from + drain_chunk);

    coll.write_lock.lock();
    coll.index.beginDrain(to);
    coll.write_lock.unlock();

    Interleave.pause(.drain_link);
    build_hnsw.drainLive(coll.alloc, g, scorerFor(coll), from, to, threads, &coll.drop_requested) catch {
        coll.write_lock.lock();
        coll.index.abandonDrain();
        coll.write_lock.unlock();
        return false;
    };

    Interleave.pause(.drain_publish);
    // Published as `insertLive` publishes one node: the graph's count last,
    // with release, so a reader that loads it finds every node below it
    // linked, and one that loaded the old count scans the chunk in its tail.
    @atomicStore(usize, &g.count, to, .release);
    coll.write_lock.lock();
    defer coll.write_lock.unlock();
    coll.index.publishDrained(from, to, &coll.deleted);
    // The points deleted while in the tail count from here on, and may make a
    // vacuum due that no later write would ask for.
    invalidateIndex(coll);
    return true;
}

const needsRebuild = collection.needsRebuild;
const vacuumDue = collection.vacuumDue;
