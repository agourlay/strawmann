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
const collection = @import("collection.zig");
const vector_space = @import("vector_space.zig");

const Collection = collection.Collection;
const Error = collection.Error;
const monotonicNs = collection.monotonicNs;
const publishedGraph = collection.publishedGraph;
const CodeScorer = vector_space.CodeScorer;
const scorerFor = vector_space.scorerFor;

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
pub fn reclaimRetired(coll: *Collection) usize {
    // Zero readers means every search that could have observed a replaced
    // pointer has returned: a search that starts after this load reads the
    // *current* graph, because publication happened before the caller invoked
    // this. A non-zero count is not a failure, it just defers the work to the
    // next rebuild.
    // seq_cst: the writer half of the store-buffering pair `SearchGuard.begin`
    // describes, against the publication a few lines above the call site.
    if (coll.active_searches.load(.seq_cst) != 0) return 0;

    var freed: usize = 0;
    for (coll.retired_graphs.items) |g| {
        g.deinit();
        coll.alloc.destroy(g);
        freed += 1;
    }
    coll.retired_graphs.clearRetainingCapacity();
    for (coll.retired_quant.items) |q| {
        destroyStore(coll.alloc, q);
        freed += 1;
    }
    coll.retired_quant.clearRetainingCapacity();
    return freed;
}

pub fn destroyStore(alloc: std.mem.Allocator, store: *quantized.Store) void {
    store.deinit(alloc);
    alloc.destroy(store);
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
    const fd = try storage.openUnnamed(d, words * @sizeOf(u32));
    // The mapping keeps the file; the descriptor is not needed past it.
    defer storage.closeFd(fd);
    const region = try alloc.create(storage.Region);
    errdefer alloc.destroy(region);
    region.* = try storage.mapRegion(fd, 0, words * @sizeOf(u32), placement);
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
    coll.index_writer.lock();
    defer coll.index_writer.unlock();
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
        coll.index_state.store(.ready, .release);
        invalidateIndex(coll);
        return;
    }

    // §6.5 quotes 26 s for a 1M bulk build. Measured, that figure
    // holds for no configuration this project runs: a quiet 1M build at d=128
    // is 15-45 s, the same count at d=1536 is 250-348 s, and a build competing
    // with the queries of the row that provoked it is 105 s. Build time scales
    // with the vector width and collapses under contention, so one number
    // cannot describe it. W11 measured 489
    // qps over a 102 s row without ever recovering — which is only explicable
    // if the build ran far longer than that under contention with the queries,
    // or did not finish. Neither could be told from the outside: `server.log`
    // recorded the startup banner and nothing else, so the question stayed a
    // hypothesis through two reports. One line in and one line out is enough
    // to settle it, and a rebuild is bounded by `rebuild_ratio` so this cannot
    // become chatter.
    const build_started_ns = monotonicNs();
    const pending_at_entry = n -| coll.graph_count.load(.acquire);
    if (log_rebuilds) index_log.print(
        "index: rebuild start points={d} pending={d} overwritten={d} threads={d} mode={s}\n",
        .{ n, pending_at_entry, coll.overwritten_since_build.load(.acquire), threads, @tagName(mode) },
    );

    const g = try coll.alloc.create(hnsw.Graph);
    errdefer coll.alloc.destroy(g);
    g.* = try mapGraph(coll.alloc, hnsw.Params.fromM(
        coll.config.hnsw_m,
        coll.config.hnsw_ef_construct,
        coll.config.seed,
    ), coll.config.capacity, coll.config.graph_placement, coll.config.dir);
    errdefer g.deinit();
    g.cancel = &coll.drop_requested;

    // Scratch for widening rows the builder has to re-encode at publish
    // (below). Taken before the log opens so that an allocation failure
    // cannot leave a build with overwrites it recorded but cannot apply.
    const widen = try coll.alloc.alloc(f32, coll.config.dim);
    defer coll.alloc.free(widen);

    // From here until publish, every overwrite is logged as well as applied:
    // the builder is about to read rows it will not look at again.
    coll.write_lock.lock();
    coll.overwrite_log.active = true;
    coll.write_lock.unlock();
    // If the build fails partway, close the log so the next one starts clean.
    errdefer {
        coll.write_lock.lock();
        coll.overwrite_log.close();
        coll.write_lock.unlock();
    }

    // Extend the published graph rather than rebuild it, where that is sound.
    //
    // A rebuild costs the whole collection every time: W11 appends 200,000
    // points to 1,000,000 and re-inserts all 1,200,000, and every query scans
    // the pending tail until it lands (findings 25, 31 — the row reads 0.41x).
    // A bulk build *is* insertion one node at a time into a graph that already
    // holds its predecessors, so inserting only what arrived is the same
    // operation for six times less work.
    //
    // Three conditions, and all three are about soundness rather than taste:
    //
    //   * the published graph must have the parameters this build was asked
    //     for, or the extension inherits a graph nobody requested;
    //   * nothing may have been overwritten in place since it was built. An
    //     overwritten row sits in the graph at the position its *old* vector
    //     occupied, and only a full rebuild moves it. `overwritten_since_build`
    //     is exactly that count;
    //   * and it must actually be smaller, or there is nothing to extend.
    //
    // The copy is what keeps this safe with no new concurrency: readers keep
    // traversing the old graph, untouched, and see the new points when this one
    // is published. Nothing here mutates a graph a reader can reach — which is
    // what separates it from the live insertion findings 31 asks for, and is
    // why it can be done now.
    const prior = publishedGraph(coll);
    const extend_from: usize = blk: {
        if (mode != .parallel) break :blk 0;
        const old_g = prior orelse break :blk 0;
        if (coll.overwritten_since_build.load(.acquire) != 0) break :blk 0;
        // A vacuum is a whole rebuild: the copy would keep every tombstone
        // it links.
        if (vacuumDue(coll)) break :blk 0;
        if (old_g.count == 0 or old_g.count >= n) break :blk 0;
        if (!std.meta.eql(old_g.params, g.params)) break :blk 0;
        if (old_g.capacity != g.capacity) break :blk 0;
        g.copyFrom(old_g);
        break :blk old_g.count;
    };
    if (log_rebuilds and extend_from > 0) index_log.print(
        "index: extending from {d} rather than rebuilding {d}\n",
        .{ extend_from, n },
    );
    // The vacuum: every point tombstoned now, in the range this build links,
    // is left out of the graph (`hnsw.Graph.left_out`). Taken under the
    // lock so it is one instant's tombstones, and recorded in `unlinked`
    // before any of them can be upserted again.
    var left_out = try std.bit_set.Dynamic.initEmpty(coll.alloc, coll.config.capacity);
    defer left_out.deinit(coll.alloc);
    {
        coll.write_lock.lock();
        defer coll.write_lock.unlock();
        var it = coll.deleted.iterator(.{});
        while (it.next()) |off| {
            if (off >= extend_from and off < n) left_out.set(off);
        }
        // A whole build links every live point, so it also forgets one an
        // earlier vacuum left out and an upsert revived in place.
        if (extend_from == 0) coll.unlinked.unsetAll();
        coll.unlinked.setUnion(left_out);
    }
    g.left_out = &left_out;
    defer g.left_out = null;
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
            try b.buildSerial(n);
        },
        .parallel => {
            const stats = try build_hnsw.extendParallel(coll.alloc, g, scorer, extend_from, n, threads);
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
    try buildPayloadLinks(coll, g, scorer, n, threads);
    // Free any previous graph only after the new one is ready, so a concurrent
    // search never observes a freed pointer.
    const old = coll.graph;
    // The codes the graph was built with go out first and whole, at the point
    // they always did: a build that fails before here publishes neither, and
    // the overwrite log below replays into this store.
    if (pending) |st| {
        pending = null;
        try publishQuantStore(coll, st);
    }

    if (coll.build_hook) |hook| hook(coll);

    // Publish, under the write lock.
    //
    // The lock is what closes the read-to-publish window. An overwrite that
    // landed after the builder read its row is in the graph and (until here)
    // in the codes at the row's *old* position, and `noteOverwrite` encoded
    // it into the store that was current at the time, which
    // `publishQuantStore` has just retired. Every such row is on `overwrite_log`, so: re-encode it
    // into the store about to be served, and count it as pending for the
    // graph about to be served, exactly as an overwrite after publish would
    // be counted. Nothing can be added to the log while the lock is held, so
    // the log, the counter and the pointers move together.
    coll.write_lock.lock();
    var moved: usize = 0;
    {
        const store = coll.quant.load(.acquire);
        var it = coll.overwrite_log.rows.iterator(.{});
        while (it.next()) |off| {
            // Past `n` is the tail: neither in this graph nor in these codes,
            // and the next build reads it fresh.
            if (off >= n) continue;
            moved += 1;
            if (store) |st| st.encodeRow(@intCast(off), coll.space.readInto(@intCast(off), widen));
        }
        coll.overwrite_log.close();
    }
    // An atomic store: since the previous graph is served throughout a
    // rebuild, a search may be loading this pointer at this very moment
    // (`publishedGraph`). It sees the old one or the new one, each whole, and
    // the old one is retired below rather than freed while it is held.
    @atomicStore(?*hnsw.Graph, &coll.graph, g, .seq_cst);
    coll.graph_count.store(n, .release);
    // Not zero: the rows overwritten after the builder read them are in the
    // graph at the wrong position, and `needsRebuild` must know. Storing (not
    // subtracting) is exact here because every writer of this counter holds
    // the lock this thread holds.
    coll.overwritten_since_build.store(moved, .release);
    // Tombstones this graph links: deleted after the snapshot above, or below
    // `extend_from` in the copied graph. What the next vacuum would drop.
    // Not the ones any vacuum left out (`unlinked`), this one's or an earlier
    // one's, which an extension copies unlinked: `delete` counts the same way.
    {
        var linked_dead: usize = 0;
        var it = coll.deleted.iterator(.{});
        while (it.next()) |off| {
            if (off < n and !coll.unlinked.isSet(off)) linked_dead += 1;
        }
        coll.deleted_since_build.store(linked_dead, .release);
    }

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
    // same check itself from the API layer. Both downgrades are idempotent.
    coll.index_state.store(.ready, .release);
    const due_again = needsRebuild(coll);
    invalidateIndex(coll);
    coll.write_lock.unlock();

    // Published, so the timing is a fact rather than an estimate. `again=true`
    // says ingest outran this build and the next one is already due, which is
    // the shape a row like W11 would show if it never returned to a quiet
    // graph for the whole measurement.
    if (log_rebuilds) index_log.print(
        "index: rebuild published points={d} re-encoded={d} ms={d} again={}\n",
        .{ n, moved, (monotonicNs() -| build_started_ns) / std.time.ns_per_ms, due_again },
    );
    if (log_rebuilds) logGraphQuality(coll.alloc, g);

    // Retire, never free *here*: a search may still be traversing it. See
    // `retired_graphs`.
    if (old) |o| {
        coll.retired_graphs.append(coll.alloc, o) catch |e| {
            // Nothing safe to do on OOM here except keep the graph alive. It is
            // reachable only from this list, so the leak is bounded by the
            // number of rebuilds and is preferable to a use-after-free.
            std.log.warn("retire graph: {t}; leaking it", .{e});
        };
    }

    // Then reclaim, now that the replacement is published. Without this the
    // retired list only ever grew: every rebuild added a graph (and, on a
    // quantized collection, a store) that lived until the collection was
    // dropped. If a search is in flight the reclaim is skipped and the next
    // rebuild retries, so this is best-effort by design and never blocks the
    // build on a reader.
    _ = reclaimRetired(coll);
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
/// (`payload.Store.forEachPayloadBlock`), with `payload_m` (default `m`;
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
        /// End of each block in `points`.
        ends: std.ArrayList(usize) = .empty,

        pub fn block(self: *@This(), points: []const u32) !void {
            for (points) |p| {
                if (p < self.n and !self.coll.deleted.isSet(p)) try self.points.append(self.coll.alloc, p);
            }
            try self.ends.append(self.coll.alloc, self.points.items.len);
        }
    };
    var sink = Sink{ .coll = coll, .n = n };
    defer sink.points.deinit(coll.alloc);
    defer sink.ends.deinit(coll.alloc);
    {
        coll.payload.lockFields();
        defer coll.payload.unlockFields();
        try coll.payload.forEachPayloadBlock(coll.alloc, fullScanThresholdPoints(coll), maxPayloadBlock(g, n), &sink);
    }
    var collector: payload_links.Collector = .{};
    defer collector.deinit(coll.alloc);
    const params = hnsw.Params.fromM(pm, coll.config.hnsw_ef_construct, coll.config.seed);
    var start: usize = 0;
    for (sink.ends.items) |end| {
        if (coll.payload_link_hook) |hook| hook(coll);
        try collector.linkBlock(coll.alloc, scorer, sink.points.items[start..end], params, threads, &coll.drop_requested);
        start = end;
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
                return sc.coll.space.readIntoGuarded(sc.coll, offset, sc.scratch);
            }
        }.f,
        // The same read into a caller-owned scratch, so the encoding threads
        // do not share `widen`.
        .row_into = struct {
            fn f(c: *const anyopaque, offset: u32, scratch: []f32) []const f32 {
                const sc: *const SourceCtx = @ptrCast(@alignCast(c));
                return sc.coll.space.readIntoGuarded(sc.coll, offset, scratch);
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

/// Publish `store` in place of the served one, taking ownership of it: freed
/// here if the publish cannot happen.
fn publishQuantStore(coll: *Collection, store_in: quantized.Store) !void {
    var store = store_in;
    errdefer store.deinit(coll.alloc);
    // `buildIndex` builds a store only for a mode other than `.none`, so
    // `choosePath` never sends a query down the quantized path to score
    // against nothing.
    std.debug.assert(store != .none);

    // Reserve the retire slot *before* publishing, so the publish cannot fail
    // halfway: swapping in the new store and then failing to record the old
    // one would leak the old one, 141 MB for SQ8 at the headline capacity,
    // which is what the previous `catch {}` did. If the reservation fails
    // the collection keeps the encoding it already had and the `errdefer`
    // above frees the new, unpublished store, which nobody can be holding.
    coll.retired_quant.ensureUnusedCapacity(coll.alloc, 1) catch return error.OutOfMemory;
    const boxed = coll.alloc.create(quantized.Store) catch return error.OutOfMemory;
    boxed.* = store;

    // One-word publish; `searchQuantized` loads it under `SearchGuard`, so it
    // sees a whole store or none, and the one it saw stays allocated until no
    // reader can hold it (`reclaimRetired`). seq_cst on both, per
    // `SearchGuard.begin`: this store and that load are the two halves of the
    // same store-buffering pair as the graph pointer's.
    //
    // Under the write lock, so that `noteOverwrite`, which runs under the
    // same lock, never encodes into a store that has just been retired: the
    // one it loads is the one that is still published when it is done.
    coll.write_lock.lock();
    defer coll.write_lock.unlock();
    if (coll.quant.swap(boxed, .seq_cst)) |old| {
        coll.retired_quant.appendAssumeCapacity(old);
    }
}

/// What this particular build produced, beside how long it took.
///
/// §8.7 records that `buildParallel`'s graph depends on the thread
/// interleaving and offers `buildSerial` as the conformance fallback, so an
/// unstable checksum was known and accepted. What was never recorded is what
/// the instability is *worth*: findings 34 measured three builds of SIFT1M at
/// the same parameters on the same host reaching recall@10 of 0.99957, 0.99678
/// and 0.99337 at `ef` 512 — a spread wider than the distance between this
/// engine and Qdrant, against Qdrant's own 0.00009 over three builds.
///
/// A node nothing points at is invisible to search at any `ef`, so the orphan
/// count is where a graph-quality difference should show. Logged rather than
/// asserted: the number is the subject of an open question, and the harness
/// reads it out of `server.log` so a run can put each pass's graph beside that
/// pass's recall instead of inferring one from the other.
///
/// Costs one pass over the edges — about 16M visits on a 1M-point graph at
/// m=16, tens of milliseconds against a build measured in tens of seconds —
/// and is skipped entirely under `zig build test` with the rest of the
/// narration. A failure to allocate is not a failure to build: it prints
/// nothing and returns.
fn logGraphQuality(alloc: std.mem.Allocator, graph: *const hnsw.Graph) void {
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

/// Whether `buildIndex` narrates itself.
///
/// Off under `zig build test`: the suite builds hundreds of small indexes and
/// 562 lines of rebuild narration buried the one line a failing test prints.
/// A running server rebuilds at a rate `rebuild_ratio` bounds, so there it is
/// two lines an hour, not chatter.
const log_rebuilds = !builtin.is_test;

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
    switch (coll.index_state.load(.acquire)) {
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
                coll.index_state.store(.absent, .release);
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
const drain_chunk: usize = 1024;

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
    defer coll.drain_running.store(false, .release);
    const t0 = monotonicNs();
    const from = coll.graph_count.load(.acquire);
    var chunks: usize = 0;
    while (drainChunk(coll, threads)) chunks += 1;
    // One line per drain, as a rebuild has two: whether the drainer kept up
    // with the writer is the whole question a mixed row asks of it, and
    // `pending` at exit is the answer (0 when it caught up, or the tail it
    // left to a rebuild).
    const to = coll.graph_count.load(.acquire);
    if (log_rebuilds and chunks > 0) index_log.print(
        "index: drain linked={d} chunks={d} ms={d} pending={d} rebuild_due={}\n",
        .{ to - from, chunks, (monotonicNs() -| t0) / std.time.ns_per_ms, coll.id_space.count() -| to, needsRebuild(coll) },
    );
}

/// One chunk of `drainTail`; false when there is nothing to do or it must stop.
fn drainChunk(coll: *Collection, threads: usize) bool {
    // No main graph to link into (`m: 0`): appended points stay in the
    // scanned tail until a rebuild links their payload blocks, as Qdrant's
    // stay in its unindexed appendable segment.
    if (coll.config.hnsw_m == 0) return false;
    coll.index_writer.lock();
    defer coll.index_writer.unlock();
    if (coll.drop_requested.load(.acquire)) return false;
    if (coll.index_state.load(.acquire) != .ready) return false;
    if (coll.quant.load(.acquire) != null) return false;
    if (needsRebuild(coll)) return false;
    // Stable while `index_writer` is held: only a rebuild replaces it.
    const g = publishedGraph(coll) orelse return false;
    const from = @atomicLoad(usize, &g.count, .acquire);
    const total = coll.id_space.count();
    if (from == 0 or from >= total) return false;
    const to = @min(total, from + drain_chunk);

    coll.write_lock.lock();
    coll.drain_to.store(to, .release);
    coll.write_lock.unlock();

    build_hnsw.drainLive(coll.alloc, g, scorerFor(coll), from, to, threads) catch {
        // Nothing was published, so the chunk is tail again: an overwrite in
        // it must not count against the graph (`noteOverwrite`).
        coll.write_lock.lock();
        coll.drain_to.store(coll.graph_count.load(.acquire), .release);
        coll.write_lock.unlock();
        return false;
    };

    // Published as `insertLive` publishes one node: the graph's count last,
    // with release, so a reader that loads it finds every node below it
    // linked, and one that loaded the old count scans the chunk in its tail.
    @atomicStore(usize, &g.count, to, .release);
    coll.write_lock.lock();
    coll.graph_count.store(to, .release);
    coll.write_lock.unlock();
    return true;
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

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const heap = @import("../heap.zig");
const Candidate = heap.Candidate;
const IndexState = collection.IndexState;
const Probe = vector_space.Probe;
const SearchGuard = collection.SearchGuard;
const SearchPath = collection.SearchPath;
const Status = collection.Status;
const exact_scan = @import("exact_scan.zig");
const bruteForce = exact_scan.bruteForce;
const build_options = @import("build_options");
const choosePath = collection.choosePath;
const makeCollection = collection.makeCollection;
const payload_mod = @import("payload.zig");
const search = collection.search;
const searchFiltered = collection.searchFiltered;
const testing = std.testing;
const tu = @import("../testing_util.zig");
const wire = @import("../wire.zig");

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

test "a point the vacuum left out is revived in place at full capacity, and the next build links it" {
    const n = 200;
    var c = try makeCollection(8, .euclid, n);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7af);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .parallel, 2); // the vacuum
    try testing.expect(c.unlinked.isSet(0));

    // No tail to move to: an update of a known point still succeeds.
    var v = [_]f32{ 9, 9, 9, 9, 9, 9, 9, 9 };
    try testing.expectEqual(@as(u32, 0), try c.upsert(.{ .num = 0 }, &v));
    try testing.expect(!c.deleted.isSet(0));
    try testing.expectEqual(@as(usize, 0), c.deleted_since_build.load(.acquire));
    try testing.expectEqual(@as(usize, n / 2 + 1), c.count());

    // The next build is a whole one, links it, and it is no longer unlinked.
    try buildIndex(&c, .parallel, 2);
    try testing.expect(!c.unlinked.isSet(0));
    try testing.expect(c.unlinked.isSet(1));
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 64);
    defer scratch.deinit(testing.allocator);
    var gb: [1]Candidate = undefined;
    var got = heap.TopK.init(&gb, 1);
    search(&c, &v, 64, .approximate, &scratch, &got);
    try testing.expectEqual(@as(u32, 0), got.items[0].id);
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
