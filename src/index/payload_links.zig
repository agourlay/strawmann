//! Qdrant's payload blocks (`hnsw_config.payload_m`): for every indexed
//! payload value held by enough points, an HNSW over those points alone,
//! whose level-0 links are added to the main graph's.
//!
//! Qdrant's build (`hnsw/build/payload_blocks.rs`, `block.rs` at dev
//! 4f4580b8c): each block is linked in its own id space with `payload_m`
//! (`Block::new`, `GraphLayersBuilder::new_with_params`), then merged into
//! the segment graph by appending each point's block links to its own,
//! skipping links it already has (`merge_point_links`). A filter on that
//! value then walks a connected set even where the main graph scatters it.
//!
//! What differs here: the links live beside the flat level-0 array rather
//! than in it (`hnsw.Graph.payload_offsets`), so only a filtered walk reads
//! them, and only level 0's are kept, since strawmANN descends the upper
//! levels unfiltered. Which blocks are built is `core/payload.zig`
//! `payload.forEachPayloadBlock`'s rule.

const std = @import("std");
const hnsw = @import("hnsw.zig");
const build = @import("build.zig");

/// The smallest block graph allocated, whatever the block's size.
const min_capacity = 64;
/// Blocks smaller than this are linked on the calling thread: spawning
/// `threads` workers for a few hundred insertions costs more than it saves.
const serial_below = 1024;

/// The capacity a block of `len` points allocates its graph at.
fn blockCapacity(len: usize) usize {
    return @max(len, min_capacity);
}

/// The links of every block built so far, as `node << 32 | neighbour` in
/// collection ids, merged into a graph by `finish`.
pub const Collector = struct {
    pairs: std.ArrayList(u64) = .empty,
    /// Blocks linked, for the build's log line.
    blocks: usize = 0,
    /// Points linked, summed over the blocks.
    points: usize = 0,

    pub fn deinit(self: *Collector, alloc: std.mem.Allocator) void {
        self.pairs.deinit(alloc);
    }

    /// Link one block: an HNSW of `params` over `points` (collection ids,
    /// distinct), scored by `scorer` in collection ids, whose level-0 links
    /// are kept. `cancel` is the collection's drop flag, as for the main build.
    pub fn linkBlock(
        self: *Collector,
        alloc: std.mem.Allocator,
        scorer: build.Scorer,
        points: []const u32,
        params: hnsw.Params,
        threads: usize,
        cancel: ?*const std.atomic.Value(bool),
    ) !void {
        if (points.len < 2) return;
        const remap = Remap{ .inner = scorer, .points = points };
        // At least `min_capacity`: `Graph.init` sizes the upper levels from
        // the capacity's expected level distribution, and two points that
        // both draw a high level overflow a two-point arena (`CsrOverflow`).
        var bg = try hnsw.Graph.init(alloc, params, blockCapacity(points.len));
        defer bg.deinit();
        const opts: build.BuildOptions = .{ .cancel = cancel };
        if (points.len < serial_below) {
            var b = try build.Builder.init(alloc, &bg, remap.scorer());
            defer b.deinit(alloc);
            try b.buildSerial(points.len, opts);
            // As `buildParallel` ends: with `m: 0` these links are the only way to a point.
            _ = try build.repair.repairUnreachable(alloc, &bg, opts);
        } else {
            _ = try build.buildParallel(alloc, &bg, remap.scorer(), points.len, threads, opts);
        }
        try self.pairs.ensureUnusedCapacity(alloc, points.len * params.m0);
        for (points, 0..) |p, i| {
            for (bg.level0Slice(@intCast(i))) |n| {
                if (n == hnsw.empty_neighbour) break;
                self.pairs.appendAssumeCapacity(@as(u64, p) << 32 | points[n]);
            }
        }
        self.blocks += 1;
        self.points += points.len;
    }

    /// Merge the collected links into `g` for its first `count` nodes,
    /// replacing any it had: each link once, and none the node's own level-0
    /// list already holds (`merge_point_links`). Returns the links kept.
    pub fn finish(self: *Collector, g: *hnsw.Graph, count: usize) !usize {
        const items = self.pairs.items;
        std.mem.sort(u64, items, {}, std.sort.asc(u64));
        var kept: usize = 0;
        var prev: u64 = std.math.maxInt(u64);
        for (items) |p| {
            if (p == prev) continue;
            prev = p;
            const node: u32 = @intCast(p >> 32);
            const nbr: u32 = @truncate(p);
            if (node >= count or nbr >= count or node == nbr) continue;
            if (std.mem.indexOfScalar(u32, g.level0Slice(node), nbr) != null) continue;
            items[kept] = p;
            kept += 1;
        }
        const offsets = try g.alloc.alloc(u32, count + 1);
        errdefer g.alloc.free(offsets);
        const links = try g.alloc.alloc(u32, kept);
        @memset(offsets, 0);
        for (items[0..kept], links) |p, *l| {
            offsets[@as(usize, @intCast(p >> 32)) + 1] += 1;
            l.* = @truncate(p);
        }
        for (1..offsets.len) |i| offsets[i] += offsets[i - 1];
        g.alloc.free(g.payload_offsets);
        g.alloc.free(g.payload_links);
        g.payload_offsets = offsets;
        g.payload_links = links;
        return kept;
    }
};

/// A scorer over block ids `0..points.len`, answering in collection ids.
const Remap = struct {
    inner: build.Scorer,
    points: []const u32,

    fn of(ctx: *const anyopaque) *const Remap {
        return @ptrCast(@alignCast(ctx));
    }

    fn between(ctx: *const anyopaque, a: u32, b: u32) f32 {
        const r = of(ctx);
        return r.inner.between(r.inner.ctx, r.points[a], r.points[b]);
    }

    fn select(ctx: *const anyopaque, a: u32, b: u32) f32 {
        const r = of(ctx);
        const s = r.inner.selectBetween();
        return s.f(s.ctx, r.points[a], r.points[b]);
    }

    fn prefetch(ctx: *const anyopaque, node: u32) void {
        const r = of(ctx);
        r.inner.prefetch.?(r.inner.ctx, r.points[node]);
    }

    fn scorer(self: *const Remap) build.Scorer {
        return .{
            .ctx = self,
            .between = between,
            .select_ctx = if (self.inner.select != null) self else null,
            .select = if (self.inner.select != null) select else null,
            .prefetch = if (self.inner.prefetch != null) prefetch else null,
        };
    }
};

const testing = std.testing;

/// Points on a line at their own id: closer is better.
const Line = struct {
    fn between(_: *const anyopaque, a: u32, b: u32) f32 {
        const d = @as(f32, @floatFromInt(a)) - @as(f32, @floatFromInt(b));
        return -@abs(d);
    }
};

test "a block links its points to each other only, past what the main graph has" {
    const ctx: u8 = 0;
    const scorer = build.Scorer{ .ctx = @ptrCast(&ctx), .between = Line.between };
    const n = 200;
    var g = try hnsw.Graph.init(testing.allocator, hnsw.Params.fromM(4, 16, 7), n);
    defer g.deinit();
    var b = try build.Builder.init(testing.allocator, &g, scorer);
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    // Every tenth point: on the line, the main graph links each to its
    // nearest neighbours, none of which is in the block.
    var points: [n / 10]u32 = undefined;
    for (&points, 0..) |*p, i| p.* = @intCast(i * 10);
    var c: Collector = .{};
    defer c.deinit(testing.allocator);
    try c.linkBlock(testing.allocator, scorer, &points, hnsw.Params.fromM(4, 16, 7), 2, null);
    try testing.expectEqual(@as(usize, 1), c.blocks);
    const kept = try c.finish(&g, n);
    try testing.expect(kept > 0);

    for (0..n) |i| {
        const node: u32 = @intCast(i);
        const links = g.payloadLinks(node);
        if (i % 10 != 0) {
            try testing.expectEqual(@as(usize, 0), links.len);
            continue;
        }
        try testing.expect(links.len > 0);
        for (links, 0..) |l, k| {
            try testing.expect(l % 10 == 0 and l != node);
            try testing.expect(std.mem.indexOfScalar(u32, g.level0Slice(node), l) == null);
            try testing.expect(std.mem.indexOfScalar(u32, links[k + 1 ..], l) == null);
        }
    }
    // A node past the merged range has none.
    try testing.expectEqual(@as(usize, 0), g.payloadLinks(n).len);
}

test "no block size overflows its arena's upper levels at payload_m 4" {
    // `Graph.init` budgets the upper levels from the expected level
    // distribution, and a block's levels are drawn per local index, so for a
    // given seed whether a block of `k` points fits is fixed: a size that
    // does not fails every build that has a value held by exactly `k`
    // points (`CsrOverflow`). The collection's default seed and a few others.
    const seeds = [_]u64{ 0x57ea3111, 0, 1, 2, 3, 42 };
    for (seeds) |seed| {
        const params = hnsw.Params.fromM(4, 16, seed);
        var used: usize = 0;
        for (1..8192) |k| {
            used += @as(usize, hnsw.assignLevel(params, @intCast(k - 1))) * params.m;
            if (k < 2) continue;
            const budget = hnsw.Graph.linksLen(params, blockCapacity(k)).upper;
            if (used > budget) {
                std.debug.print("seed {x} block of {d}: {d} upper slots, budget {d}\n", .{ seed, k, used, budget });
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "a two-point block links, however high its points' levels" {
    const ctx: u8 = 0;
    const scorer = build.Scorer{ .ctx = @ptrCast(&ctx), .between = Line.between };
    var c: Collector = .{};
    defer c.deinit(testing.allocator);
    // Every seed draws its own levels; none may overflow the block's arena.
    for (0..64) |seed| {
        try c.linkBlock(testing.allocator, scorer, &.{ 3, 9 }, hnsw.Params.fromM(16, 32, seed), 1, null);
    }
    try testing.expectEqual(@as(usize, 64), c.blocks);
}

test "a walk of a small block of repeated points finds the nearest" {
    // Repeated points prune each other's links, and with `m: 0` the block's
    // links are the only edges.
    const a = testing.allocator;
    const Flat = @import("flat.zig").Flat;
    const heap = @import("../heap.zig");
    const dim = 16;
    const n = 1000;
    const distinct = n / 40;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    var v: [n * dim]f32 = undefined;
    for (v[0 .. distinct * dim]) |*x| x.* = rnd.floatNorm(f32);
    for (v[distinct * dim ..], distinct * dim..) |*x, i| x.* = v[i % (distinct * dim)];
    var points: [n]u32 = undefined;
    for (&points, 0..) |*p, i| p.* = @intCast(i);

    const flat = Flat{ .dim = dim, .vectors = &v, .kernel = .euclid };
    var c: Collector = .{};
    defer c.deinit(a);
    try c.linkBlock(a, .{ .ctx = @ptrCast(&flat), .between = Flat.between }, &points, hnsw.Params.fromM(16, 100, 7), 1, null);
    var g = try hnsw.Graph.init(a, hnsw.Params.fromM(0, 100, 7), n);
    defer g.deinit();
    g.count = n;
    g.entry_point = 0;
    _ = try c.finish(&g, n);
    var scratch = try hnsw.Index.Scratch.init(a, n, 128);
    defer scratch.deinit(a);
    const All = struct {
        fn pred(_: *const anyopaque, _: u32) bool {
            return true;
        }
    };
    var hits: usize = 0;
    for (0..50) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        var best: [10]heap.Candidate = undefined;
        const truth = flat.bruteTop(n, &q, &best);
        var found: [10]heap.Candidate = undefined;
        var out = heap.TopK.init(&found, 10);
        var probe = flat.probe(&q);
        const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
        idx.searchFiltered(32, &scratch, &out, .{ .pred = All.pred, .ctx = @ptrCast(&g) });
        // By score: any copy of a point is as good as another.
        for (out.finish()) |hit| hits += @intFromBool(hit.score >= truth[truth.len - 1].score);
    }
    try testing.expect(hits >= 450);
}
