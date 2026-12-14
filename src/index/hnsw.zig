//! §6.5, HNSW.
//!
//! ## Layout, which is where a from-scratch implementation differs most
//!
//! §6.5: "**Level 0**: a single flat array, stride `M0 = 2×M` `u32`s, indexed
//! by internal offset. For `M=16`: 128 B/node = exactly two cache lines, 128 MB
//! for 1M points. No per-node allocation, no pointer chasing, no indirection.
//! **Upper levels**: CSR (offsets + neighbours), tiny (~1/M of level 0), and
//! hot."
//!
//! The flat level-0 array is the single most consequential choice here. An
//! incrementally-grown implementation stores each node's neighbour list
//! separately, so expanding a node costs a pointer dereference *before* the
//! neighbour ids are even known, a dependent miss that must complete before
//! the M independent vector fetches can be issued. A flat array computes the
//! address, which means the neighbour ids arrive in one or two cache lines and
//! the vector prefetches can be issued immediately.
//!
//! ## Build
//!
//! §6.5: "Bulk, post-ingest, all cores. Triggered when a collection transitions
//! out of the ingest phase (status `Yellow` → build → `Green`, which is exactly
//! what bfb's poll loop wants)." §2 explains why this is legitimate rather than
//! a shortcut: bfb polls `collection_info` and waits for Green, so there is no
//! requirement to index concurrently with ingest.
//!
//! ## Determinism
//!
//! §8.7 is the hard constraint on the build:
//!
//!   "**Reproducible graph builds.** This is the hard one: a lock-based
//!    parallel build with neighbour lists mutated in arrival order produces a
//!    thread-count-dependent graph. Options, in preference order: (a)
//!    deterministic build order with parallelism only inside each insertion's
//!    candidate search, (b) accept nondeterminism but checksum the resulting
//!    graph and require the checksum to be stable for a given (seed, thread
//!    count, dataset), (c) a slow deterministic build mode used only for
//!    conformance. Pick (b) as the default with (c) available."
//!
//! Both (b) and (c) are implemented. `buildSerial` is (c): insertion in
//! ascending offset order, single-threaded, bit-reproducible for a given seed
//! regardless of anything else. `buildParallel` is (b): work is partitioned by
//! node and neighbour lists are mutated under per-node locks, so the graph
//! depends on thread count, and `checksum` exists precisely so that dependence
//! can be asserted stable rather than hoped for.

const std = @import("std");
const heap = @import("../heap.zig");
const visited = @import("visited.zig");

pub const Candidate = heap.Candidate;

pub const graph = @import("graph.zig");
pub const graph_walk = @import("walk.zig");
pub const select = @import("select.zig");

pub const empty_neighbour = graph.empty_neighbour;
pub const Params = graph.Params;
pub const Graph = graph.Graph;
pub const assignLevel = graph.assignLevel;
pub const assignLevelKey = graph.assignLevelKey;
pub const level_cap = graph.level_cap;
pub const ScoreFn = graph_walk.ScoreFn;
pub const PrefetchFn = graph_walk.PrefetchFn;
pub const Scorer = graph_walk.Scorer;
pub const Walk = graph_walk.Walk;
pub const selectNeighboursHeuristic = select.selectNeighboursHeuristic;
pub const selectNeighbours = select.selectNeighbours;
pub const keep_pruned_default = select.keep_pruned_default;

/// The query path's scorer adapter for `Walk`: a prepared query, filtered and
/// two-hop walks, and the reader's `bound`.
const QueryScore = struct {
    pub const filtered = true;
    pub const bounded = true;
    pub const gate_next_row = false;

    ctx: *const anyopaque,
    call: ScoreFn,
    prefetch: ?PrefetchFn,
    bound: u32,

    pub inline fn score(s: QueryScore, node: u32) f32 {
        return s.call(s.ctx, node);
    }
};

const QueryWalk = Walk(QueryScore, visited.Selected);

pub const Index = struct {
    graph: *Graph,
    scorer: Scorer,
    /// Nodes at or past this id are neither scored nor traversed.
    ///
    /// A reader's snapshot of `graph.count`, for a graph a drainer extends in
    /// place (`build.drainLive`): the nodes it is linking are reachable from
    /// published ones before the count covers them, and until it does they
    /// are the reader's pending tail, scanned there. Traversing them as well
    /// returned a point twice; traversing a half-linked one costs recall.
    /// One compare beside a cache-missing score, where a `Filter` would be
    /// an indirect call and would still route through them.
    bound: u32 = std.math.maxInt(u32),

    /// Per-worker scratch. §6.3: "No allocation on the query path."
    pub const Scratch = struct {
        vis: visited.Selected,
        frontier: []Candidate,
        results: []Candidate,

        /// Sized by the point count (the visited set) and the traversal width
        /// (the heaps). It took an `m0` for a selection buffer the build never
        /// used, and every caller threaded a graph degree through to it.
        pub fn init(alloc: std.mem.Allocator, capacity: usize, max_ef: usize) !Scratch {
            // Built field by field with errdefers rather than as one struct
            // literal. In a literal, a `try` that fails on the third field
            // returns before the struct exists and the first two are already
            // allocated and unreachable: a leak whose only trigger is the
            // allocation failure it is trying to report.
            // `initSelected` rather than a type name: the two implementations
            // are constructed differently and the search path does not need to
            // know which `-Dvisited` gave it.
            var vis = try visited.initSelected(alloc, capacity);
            errdefer vis.deinit(alloc);
            const frontier = try alloc.alloc(Candidate, max_ef * 2);
            errdefer alloc.free(frontier);
            const results = try alloc.alloc(Candidate, max_ef);
            return .{
                .vis = vis,
                .frontier = frontier,
                .results = results,
            };
        }

        pub fn deinit(self: *Scratch, alloc: std.mem.Allocator) void {
            self.vis.deinit(alloc);
            alloc.free(self.frontier);
            alloc.free(self.results);
        }
    };

    /// The walk over this index's graph, with this search's scratch.
    fn walk(self: *const Index, scratch: *Scratch) QueryWalk {
        return .{
            .graph = self.graph,
            .vis = &scratch.vis,
            .s = .{
                .ctx = self.scorer.ctx,
                .call = self.scorer.call,
                .prefetch = self.scorer.prefetch,
                .bound = self.bound,
            },
        };
    }

    /// `Walk.searchLayer` into `out`, emptied to `ef` first: the `ef` best
    /// candidates found that `filter` admits.
    fn searchLayer(
        self: *const Index,
        entries: []const Candidate,
        level: u8,
        ef: usize,
        scratch: *Scratch,
        out: *heap.TopK,
        filter: ?Filter,
    ) void {
        // `ef == 0` would make `out.isFull()` true while empty, and
        // `peekWorst` reads an unwritten slot. Not reachable from the API
        // (the handler takes `max(hnsw_ef, limit)` with `limit >= 1`), so
        // this documents the invariant rather than defending against a
        // client.
        std.debug.assert(ef >= 1);
        out.reset(ef);
        self.walk(scratch).searchLayer(scratch.frontier, entries, level, out, filter);
    }

    pub const bridge_width = graph_walk.bridge_width;

    pub const Filter = graph_walk.Filter;

    pub fn search(self: *const Index, ef: usize, scratch: *Scratch, out: *heap.TopK) void {
        self.searchFiltered(ef, scratch, out, null);
    }

    /// How many admitted points a walk over a graph with no main links
    /// starts from (`searchBlocks`).
    pub const block_seeds = 4;

    /// A search of a graph with no main links (`m: 0`, Qdrant's multitenant
    /// setting), whose only edges are the payload blocks'. Unfiltered there is
    /// nothing to walk, and the caller scans instead. Filtered, the walk starts
    /// on admitted points, as Qdrant's starts on a filtered entry point
    /// (`get_entry_point`): the first admitted at `block_seeds` evenly spaced
    /// offsets, which costs about `1 / s` predicate tests each at selectivity
    /// `s`. Each block is linked as an HNSW of its own, so its level 0 is a
    /// navigable graph from any of its points.
    fn searchBlocks(self: *const Index, ef: usize, scratch: *Scratch, out: *heap.TopK, filter: ?Filter) void {
        const f = filter orelse return;
        const g = self.graph;
        var seeds: [block_seeds]Candidate = undefined;
        var k: usize = 0;
        var next: usize = 0;
        for (0..block_seeds) |i| {
            var node = @max(next, i * g.count / block_seeds);
            while (node < g.count and !f.admits(@intCast(node))) node += 1;
            if (node >= g.count) break;
            seeds[k] = .{ .id = @intCast(node), .score = self.scorer.call(self.scorer.ctx, @intCast(node)) };
            k += 1;
            next = node + 1;
        }
        if (k == 0) return;
        scratch.vis.beginQuery();
        var results = heap.TopK.init(scratch.results, ef);
        var plain = f;
        plain.two_hop = false;
        self.searchLayer(seeds[0..k], 0, ef, scratch, &results, plain);
        for (results.items[0..results.len]) |c| out.push(c);
    }

    /// The level-0 search alone, from `entry`, with no descent.
    ///
    /// An instrument, and nothing in the engine calls it. findings 34's seed
    /// loss is flat across `ef`, which says some true neighbours cannot be
    /// reached at any beam width, and there are two places that can happen:
    /// the descent through the upper levels lands somewhere the neighbours are
    /// not reachable from, or level 0 itself does not link them. Started at a
    /// query's true nearest neighbour, the first cannot happen, so the recall
    /// that comes back is the part the upper levels were costing
    /// (`bench/graphdiff`, `--oracle-entry`).
    pub fn searchFrom(self: *const Index, entry: u32, ef: usize, scratch: *Scratch, out: *heap.TopK) void {
        std.debug.assert(ef <= scratch.results.len);
        std.debug.assert(entry < self.graph.count);
        scratch.vis.beginQuery();
        var results = heap.TopK.init(scratch.results, ef);
        const entries = [_]Candidate{.{ .id = entry, .score = self.scorer.call(self.scorer.ctx, entry) }};
        self.searchLayer(&entries, 0, ef, scratch, &results, null);
        for (results.items[0..results.len]) |c| out.push(c);
    }

    pub fn searchFiltered(
        self: *const Index,
        ef: usize,
        scratch: *Scratch,
        out: *heap.TopK,
        filter: ?Filter,
    ) void {
        // §6.3 sizes the frontier and result heaps once at startup. An `ef`
        // past that is a client-controlled out-of-bounds write in ReleaseFast,
        // which is how an unbounded `hnsw_ef` got in once already.
        std.debug.assert(ef <= scratch.results.len);
        const g = self.graph;
        // Nothing to add: the contract is "merge into `out`" (the caller
        // follows this with the pending-tail scan), and this path used to be
        // the one exit that cleared the heap instead.
        const start = g.loadEntry();
        if (g.count == 0 or start.entry_point == empty_neighbour) return;
        if (g.params.m0 == 0) return self.searchBlocks(ef, scratch, out, filter);

        scratch.vis.beginQuery();

        // Descend the upper levels greedily, one node at a time.
        var entry = start.entry_point;
        var entry_score = self.scorer.call(self.scorer.ctx, entry);
        var level = start.max_level;
        const w = self.walk(scratch);
        while (level > 0) : (level -= 1) {
            const best = w.descend(entry, entry_score, level);
            entry = best.id;
            entry_score = best.score;
        }

        // Then a full ef-bounded search on level 0, admitting only what the
        // filter accepts.
        var results = heap.TopK.init(scratch.results, ef);
        const entries = [_]Candidate{.{ .id = entry, .score = entry_score }};
        self.searchLayer(&entries, 0, ef, scratch, &results, filter);

        // A two-hop walk whose heap is not full ran out of frontier: it only
        // queues admitted points, so once none is within two hops of what it
        // holds it stops, and returns what it met (findings 55, laion 1111:
        // W16's `similarity > x` ranges came back with fewer than 10 hits at
        // ef 32 on 32 of 2,530 conditioned tests, where Qdrant had none). In
        // process, a range correlated with the vector, admitting 33% to 1.2%
        // of 20,000 points, left 1.3% to 55% of queries *empty* at ef 32 and 128:
        // the unfiltered descent lands where nothing within two hops is
        // admitted. The plain walk expands rejected nodes too, so it stops
        // only on a full heap or a spent graph, and none of those queries
        // came back short under it. Qdrant gets the same guarantee another
        // way, starting its filtered walk on an admitted entry point or on
        // filtered seeds (`graph.rs`, `get_entry_point`) over a graph with
        // per-payload-block links; strawmANN has neither, so a stranded walk
        // is redone plain. Only stranded queries pay for it.
        if (filter) |f| if (f.two_hop and results.len < ef) {
            scratch.vis.beginQuery();
            var plain = f;
            plain.two_hop = false;
            self.searchLayer(&entries, 0, ef, scratch, &results, plain);
        };

        // Copy into the caller's heap, which may want fewer than `ef`.
        for (results.items[0..results.len]) |c| out.push(c);
    }
};

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;

test "searchLayer at ef = 1 returns the single best neighbour of a tiny graph" {
    // The smallest legal `ef`. `ef == 0` is asserted against at the top of
    // `searchLayer` because a zero-capacity result heap reads as full while
    // empty and its `peekWorst` is an unwritten slot; `ef == 1` is the edge
    // that has to keep working.
    const Ctx = struct {
        // Higher is better; node 2 is the best, node 0 the entry.
        pub fn score(_: *const anyopaque, node: u32) f32 {
            return @floatFromInt(node);
        }
    };
    var g = try Graph.init(testing.allocator, Params.fromM(4, 8, 1), 4);
    defer g.deinit();
    g.count = 3;
    g.entry_point = 0;
    g.level0Slice(0)[0] = 1;
    g.level0Slice(1)[0] = 0;
    g.level0Slice(1)[1] = 2;
    g.level0Slice(2)[0] = 1;

    const ctx: u8 = 0;
    const idx = Index{ .graph = &g, .scorer = .{ .ctx = @ptrCast(&ctx), .call = Ctx.score } };
    var scratch = try Index.Scratch.init(testing.allocator, 4, 8);
    defer scratch.deinit(testing.allocator);

    var buf: [1]Candidate = undefined;
    var out = heap.TopK.init(&buf, 1);
    idx.search(1, &scratch, &out);
    const got = out.finish();
    try testing.expectEqual(@as(usize, 1), got.len);
    try testing.expectEqual(@as(u32, 2), got[0].id);
}

test "a two-hop walk crosses rejected points to an admitted one more than two hops away" {
    // laion-small-clip's W16 in seven nodes. Higher is better, and the filter
    // admits 2 and 6:
    //
    //     0 (entry) - 1 - 2          the admitted point two hops away
    //         \
    //          3 - 4 - 5 - 6         the best one, behind three rejected
    //
    // The two-hop walk queued admitted points only: from 0 it met 2 through
    // 1, filled its heap with it, and had no way on to 6. A full heap is not
    // a stranded walk, so nothing redid it.
    const Ctx = struct {
        pub fn score(_: *const anyopaque, node: u32) f32 {
            return @floatFromInt(node);
        }
        pub fn admits(_: *const anyopaque, node: u32) bool {
            return node == 2 or node == 6;
        }
    };
    var g = try Graph.init(testing.allocator, Params.fromM(4, 8, 1), 8);
    defer g.deinit();
    g.count = 7;
    g.entry_point = 0;
    const edges = [_][2]u32{ .{ 0, 1 }, .{ 1, 2 }, .{ 0, 3 }, .{ 3, 4 }, .{ 4, 5 }, .{ 5, 6 } };
    var degree: [7]usize = @splat(0);
    for (edges) |e| {
        for ([_][2]u32{ .{ e[0], e[1] }, .{ e[1], e[0] } }) |d| {
            g.level0Slice(d[0])[degree[d[0]]] = d[1];
            degree[d[0]] += 1;
        }
    }

    const ctx: u8 = 0;
    const idx = Index{ .graph = &g, .scorer = .{ .ctx = @ptrCast(&ctx), .call = Ctx.score } };
    var scratch = try Index.Scratch.init(testing.allocator, 8, 8);
    defer scratch.deinit(testing.allocator);
    var buf: [1]Candidate = undefined;
    var out = heap.TopK.init(&buf, 1);
    idx.searchFiltered(1, &scratch, &out, .{ .pred = Ctx.admits, .ctx = @ptrCast(&ctx), .two_hop = true });
    const got = out.finish();
    try testing.expectEqual(@as(usize, 1), got.len);
    try testing.expectEqual(@as(u32, 6), got[0].id);

    // The plain walk always could; the two agree now.
    out = heap.TopK.init(&buf, 1);
    idx.searchFiltered(1, &scratch, &out, .{ .pred = Ctx.admits, .ctx = @ptrCast(&ctx) });
    try testing.expectEqual(@as(u32, 6), out.finish()[0].id);
}

test "a filtered walk follows payload-block links, an unfiltered one does not" {
    // 0 (entry) - 1 - 2 on the main graph, and 3, alone on it, linked to 2
    // only by a payload block. Higher is better; the filter admits 2 and 3.
    const Ctx = struct {
        pub fn score(_: *const anyopaque, node: u32) f32 {
            return @floatFromInt(node);
        }
        pub fn admits(_: *const anyopaque, node: u32) bool {
            return node == 2 or node == 3;
        }
    };
    var g = try Graph.init(testing.allocator, Params.fromM(4, 8, 1), 4);
    defer g.deinit();
    g.count = 4;
    g.entry_point = 0;
    g.level0Slice(0)[0] = 1;
    g.level0Slice(1)[0] = 0;
    g.level0Slice(1)[1] = 2;
    g.level0Slice(2)[0] = 1;
    g.payload_offsets = try testing.allocator.dupe(u32, &.{ 0, 0, 0, 1, 2 });
    g.payload_links = try testing.allocator.dupe(u32, &.{ 3, 2 });

    const ctx: u8 = 0;
    const idx = Index{ .graph = &g, .scorer = .{ .ctx = @ptrCast(&ctx), .call = Ctx.score } };
    var scratch = try Index.Scratch.init(testing.allocator, 4, 8);
    defer scratch.deinit(testing.allocator);
    var buf: [1]Candidate = undefined;
    for ([_]bool{ false, true }) |two_hop| {
        var out = heap.TopK.init(&buf, 1);
        idx.searchFiltered(4, &scratch, &out, .{ .pred = Ctx.admits, .ctx = @ptrCast(&ctx), .two_hop = two_hop });
        try testing.expectEqual(@as(u32, 3), out.finish()[0].id);
    }
    var out = heap.TopK.init(&buf, 1);
    idx.search(4, &scratch, &out);
    try testing.expectEqual(@as(u32, 2), out.finish()[0].id);
}

test "searchFrom starts where it is told and ignores the entry point" {
    // Two islands on level 0: {0, 1} and {2, 3}, with nothing between them.
    // From the entry point (0) the best node (3) is unreachable; started on
    // the other island it is found. That is the whole difference between
    // what the descent cost and what level 0 cost.
    const Ctx = struct {
        pub fn score(_: *const anyopaque, node: u32) f32 {
            return @floatFromInt(node);
        }
    };
    var g = try Graph.init(testing.allocator, Params.fromM(4, 8, 1), 4);
    defer g.deinit();
    g.count = 4;
    g.entry_point = 0;
    g.level0Slice(0)[0] = 1;
    g.level0Slice(1)[0] = 0;
    g.level0Slice(2)[0] = 3;
    g.level0Slice(3)[0] = 2;

    const ctx: u8 = 0;
    const idx = Index{ .graph = &g, .scorer = .{ .ctx = @ptrCast(&ctx), .call = Ctx.score } };
    var scratch = try Index.Scratch.init(testing.allocator, 4, 8);
    defer scratch.deinit(testing.allocator);
    var buf: [1]Candidate = undefined;

    var out = heap.TopK.init(&buf, 1);
    idx.search(4, &scratch, &out);
    try testing.expectEqual(@as(u32, 1), out.finish()[0].id);

    out = heap.TopK.init(&buf, 1);
    idx.searchFrom(2, 4, &scratch, &out);
    try testing.expectEqual(@as(u32, 3), out.finish()[0].id);
}

test {
    _ = graph;
    _ = graph_walk;
    _ = select;
}
