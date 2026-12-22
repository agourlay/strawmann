//! Two graphs of one corpus compared edge by edge, and the report of it.

const std = @import("std");
const Io = std.Io;
const strawmann = @import("strawmann");
const Corpus = @import("corpus.zig").Corpus;

const hnsw = strawmann.index.hnsw;
const dist = strawmann.dist;
const Graph = hnsw.Graph;
const empty = hnsw.empty_neighbour;

/// One node's neighbour list as a set: sorted, empties dropped.
///
/// Slot order is an artifact of the order the builder's threads arrived in, not
/// a property of the graph a search can observe, so comparing rows positionally
/// would report every node as differing for two graphs that are the same graph.
fn rowSet(view: View, row: []const u32, buf: []u32) []u32 {
    var n: usize = 0;
    for (row) |v| {
        if (v == empty) continue;
        buf[n] = view.vectorOf(v);
        n += 1;
    }
    const out = buf[0..n];
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return out;
}

/// A graph together with the insertion order it was built under.
///
/// Two builds of one corpus in *file* order share a node space and the
/// identity view is right. Two builds in different arrival orders do not: node
/// 7 is a different point in each, and comparing their rows by node id would
/// report two graphs of the same shape as completely different. Everything the
/// diff reports is therefore in *vector* space, which both builds agree on.
pub const View = struct {
    g: *const Graph,
    /// `order[node]` is the vector that node holds.
    order: ?[]const u32 = null,
    /// `inv[vector]` is the node holding it. Required whenever `order` is set.
    inv: ?[]const u32 = null,

    pub fn of(g: *const Graph) View {
        return .{ .g = g };
    }

    pub fn vectorOf(self: View, node: u32) u32 {
        return if (self.order) |o| o[node] else node;
    }

    pub fn nodeOf(self: View, vector: u32) u32 {
        return if (self.inv) |iv| iv[vector] else vector;
    }

    /// The entry point as a vector id, so two node spaces are comparable.
    pub fn entry(self: View) u32 {
        if (self.g.entry_point == empty) return empty;
        return self.vectorOf(self.g.entry_point);
    }
};

pub const LevelDiff = struct {
    /// Nodes that participate in this level in either graph.
    nodes: u64 = 0,
    /// Nodes whose neighbour *set* is identical in both.
    same_nodes: u64 = 0,
    edges_a: u64 = 0,
    edges_b: u64 = 0,
    only_a: u64 = 0,
    only_b: u64 = 0,

    pub fn common(self: LevelDiff) u64 {
        return self.edges_a - self.only_a;
    }

    /// `|A n B| / |A u B|` over directed edges. 1.0 is the same graph.
    pub fn jaccard(self: LevelDiff) f64 {
        const union_size = self.common() + self.only_a + self.only_b;
        if (union_size == 0) return 1.0;
        return @as(f64, @floatFromInt(self.common())) / @as(f64, @floatFromInt(union_size));
    }
};

/// Mean edge similarity, higher being closer (euclid's kernel is the negated
/// squared distance).
///
/// The hypothesis findings 34 leaves open is that the race eats the long-range
/// links a traversal depends on. If it does, the edges present in one build and
/// not the other are *further* on average than the ones both builds kept, and
/// these three means say so directly.
pub const EdgeLengths = struct {
    common_sum: f64 = 0,
    common_n: u64 = 0,
    only_a_sum: f64 = 0,
    only_a_n: u64 = 0,
    only_b_sum: f64 = 0,
    only_b_n: u64 = 0,

    fn mean(sum: f64, n: u64) f64 {
        if (n == 0) return 0;
        return sum / @as(f64, @floatFromInt(n));
    }
};

pub const Report = struct {
    count: u64,
    /// Nodes whose `node_levels` entry differs. Expected zero: level
    /// assignment is seeded and pure in the node id, so anything else here is
    /// a bigger finding than the rest of this report.
    level_mismatches: u64 = 0,
    entry_a: u32,
    entry_b: u32,
    max_level_a: u8,
    max_level_b: u8,
    /// Index `l` is level `l`.
    levels: []LevelDiff,
    /// Level-0 nodes with no in-edge, per graph.
    indeg0_a: u64 = 0,
    indeg0_b: u64 = 0,
    /// `hist[k]`: nodes whose level-0 symmetric difference is `k` edges,
    /// saturating at the last slot.
    hist: []u64,
    lengths: ?EdgeLengths = null,
    /// Whether the two builds inserted in the same order. Under one order the
    /// level assignment is identical by construction and a mismatch is a bug;
    /// under two it is the *first* thing that differs and the reason the rest
    /// does.
    same_node_space: bool = true,
    /// Whether the two builds drew levels from the same seed. Set by the
    /// caller, which knows; two seeds are two level assignments by design.
    same_seed: bool = true,

    pub fn deinit(self: *Report, alloc: std.mem.Allocator) void {
        alloc.free(self.levels);
        alloc.free(self.hist);
    }
};

pub const hist_len = 33;

/// Compare two graphs built from the same points.
///
/// `corpus` is optional: with it the report carries edge lengths, without it
/// the diff is pure structure.
pub fn diff(
    alloc: std.mem.Allocator,
    va: View,
    vb: View,
    corpus: ?*const Corpus,
) !Report {
    const a = va.g;
    const b = vb.g;
    if (a.params.m != b.params.m or a.params.m0 != b.params.m0) return error.ShapeMismatch;
    if (a.count != b.count) return error.CountMismatch;

    const n = a.count;
    const top = @max(a.max_level, b.max_level);
    const levels = try alloc.alloc(LevelDiff, @as(usize, top) + 1);
    errdefer alloc.free(levels);
    @memset(levels, .{});
    const hist = try alloc.alloc(u64, hist_len);
    errdefer alloc.free(hist);
    @memset(hist, 0);

    // In-degree over level 0, both graphs. A count rather than a bit, because
    // "held by one edge" and "held by twenty" are different situations for a
    // builder that evicts back-edges; at 1.1M nodes this is 8 MB.
    const indeg_a = try alloc.alloc(u32, n);
    defer alloc.free(indeg_a);
    @memset(indeg_a, 0);
    const indeg_b = try alloc.alloc(u32, n);
    defer alloc.free(indeg_b);
    @memset(indeg_b, 0);

    var report: Report = .{
        .count = n,
        .entry_a = va.entry(),
        .entry_b = vb.entry(),
        .max_level_a = a.max_level,
        .max_level_b = b.max_level,
        .levels = levels,
        .hist = hist,
    };
    var lengths: EdgeLengths = .{};

    const m0 = a.params.m0;
    const set_a = try alloc.alloc(u32, m0);
    defer alloc.free(set_a);
    const set_b = try alloc.alloc(u32, m0);
    defer alloc.free(set_b);

    // Indexed by vector, not by node: under two different arrival orders the
    // same vector wears two different node ids, and it is the vector the two
    // builds agree about.
    for (0..n) |i| {
        const vec: u32 = @intCast(i);
        const node_a = va.nodeOf(vec);
        const node_b = vb.nodeOf(vec);
        const la = a.node_levels[node_a];
        const lb = b.node_levels[node_b];
        if (la != lb) report.level_mismatches += 1;

        var lvl: u8 = 0;
        while (lvl <= @max(la, lb)) : (lvl += 1) {
            const row_a = if (lvl <= la) a.neighbours(node_a, lvl) else &[_]u32{};
            const row_b = if (lvl <= lb) b.neighbours(node_b, lvl) else &[_]u32{};
            const sa = rowSet(va, row_a, set_a);
            const sb = rowSet(vb, row_b, set_b);
            const ld = &levels[lvl];
            ld.nodes += 1;
            ld.edges_a += sa.len;
            ld.edges_b += sb.len;

            // One merge over the two sorted sets, classifying each edge as
            // common, only-A or only-B. The counters and the edge lengths come
            // from the same walk so they cannot disagree about which is which.
            var ia: usize = 0;
            var ib: usize = 0;
            var only_a: u32 = 0;
            var only_b: u32 = 0;
            while (ia < sa.len or ib < sb.len) {
                const take_a = ib == sb.len or (ia < sa.len and sa[ia] < sb[ib]);
                const take_b = ia == sa.len or (ib < sb.len and sb[ib] < sa[ia]);
                if (take_a) {
                    only_a += 1;
                    if (corpus) |c| {
                        lengths.only_a_sum += dist.similarity(c.flat.kernel, c.vectorRow(vec), c.vectorRow(sa[ia]));
                        lengths.only_a_n += 1;
                    }
                    ia += 1;
                } else if (take_b) {
                    only_b += 1;
                    if (corpus) |c| {
                        lengths.only_b_sum += dist.similarity(c.flat.kernel, c.vectorRow(vec), c.vectorRow(sb[ib]));
                        lengths.only_b_n += 1;
                    }
                    ib += 1;
                } else {
                    if (corpus) |c| {
                        lengths.common_sum += dist.similarity(c.flat.kernel, c.vectorRow(vec), c.vectorRow(sa[ia]));
                        lengths.common_n += 1;
                    }
                    ia += 1;
                    ib += 1;
                }
            }
            ld.only_a += only_a;
            ld.only_b += only_b;
            if (only_a == 0 and only_b == 0) ld.same_nodes += 1;

            if (lvl == 0) {
                const sym = @as(usize, only_a) + @as(usize, only_b);
                hist[@min(sym, hist_len - 1)] += 1;
                for (sa) |nb| {
                    if (nb < n) indeg_a[nb] += 1;
                }
                for (sb) |nb| {
                    if (nb < n) indeg_b[nb] += 1;
                }
            }
        }
    }

    for (indeg_a) |d| {
        if (d == 0) report.indeg0_a += 1;
    }
    for (indeg_b) |d| {
        if (d == 0) report.indeg0_b += 1;
    }
    if (corpus != null) report.lengths = lengths;
    report.same_node_space = (va.order == null) == (vb.order == null) and
        (va.order == null or va.order.?.ptr == vb.order.?.ptr);
    return report;
}

fn pct(part: u64, whole: u64) f64 {
    if (whole == 0) return 0;
    return 100.0 * @as(f64, @floatFromInt(part)) / @as(f64, @floatFromInt(whole));
}

pub fn write(w: *Io.Writer, r: Report, histogram: bool) !void {
    if (r.level_mismatches == 0) {
        try w.print("level assignment identical ({d} nodes)\n", .{r.count});
    } else if (!r.same_seed) {
        try w.print("level assignment: {d} of {d} points ({d:.1}%) sit at a different " ++
            "level,\n                  which is what a different seed does\n", .{
            r.level_mismatches, r.count, pct(r.level_mismatches, r.count),
        });
    } else if (r.same_node_space) {
        try w.print("level assignment: {d} nodes DIFFER, expected 0 " ++
            "(`assignLevel` is pure in (seed, node))\n", .{r.level_mismatches});
    } else {
        try w.print("level assignment: {d} of {d} points ({d:.1}%) sit at a different " ++
            "level,\n                  which is what a different arrival order does\n", .{
            r.level_mismatches, r.count, pct(r.level_mismatches, r.count),
        });
    }
    try w.print("entry point      {s} ({d} / {d}), max level {d} / {d}\n\n", .{
        if (r.entry_a == r.entry_b) "same" else "DIFFERS",
        r.entry_a,
        r.entry_b,
        r.max_level_a,
        r.max_level_b,
    });

    try w.print("{s:<6} {s:>11} {s:>13} {s:>13} {s:>12} {s:>9} {s:>10}\n", .{
        "level", "nodes", "edges A", "edges B", "differing", "jaccard", "same rows",
    });
    var lvl: usize = r.levels.len;
    while (lvl > 0) {
        lvl -= 1;
        const d = r.levels[lvl];
        if (d.nodes == 0) continue;
        try w.print("{d:<6} {d:>11} {d:>13} {d:>13} {d:>12} {d:>9.5} {d:>9.2}%\n", .{
            lvl,                 d.nodes,     d.edges_a,                  d.edges_b,
            d.only_a + d.only_b, d.jaccard(), pct(d.same_nodes, d.nodes),
        });
    }

    const l0 = r.levels[0];
    try w.print("\nlevel 0        {d:.3}% of A's edges are not in B\n", .{pct(l0.only_a, l0.edges_a)});
    try w.print("in-degree 0    A {d}, B {d}\n", .{ r.indeg0_a, r.indeg0_b });

    if (r.lengths) |e| {
        try w.print("\nmean edge similarity (higher is closer)\n", .{});
        try w.print("  kept by both   {d:>14.2}  over {d} edges\n", .{
            EdgeLengths.mean(e.common_sum, e.common_n), e.common_n,
        });
        try w.print("  only in A      {d:>14.2}  over {d} edges\n", .{
            EdgeLengths.mean(e.only_a_sum, e.only_a_n), e.only_a_n,
        });
        try w.print("  only in B      {d:>14.2}  over {d} edges\n", .{
            EdgeLengths.mean(e.only_b_sum, e.only_b_n), e.only_b_n,
        });
    }

    if (histogram) {
        try w.print("\nper-node level-0 symmetric difference\n", .{});
        for (r.hist, 0..) |c, k| {
            if (c == 0) continue;
            try w.print("  {s}{d:<3} {d:>12}  {d:>6.2}%\n", .{
                if (k == hist_len - 1) ">=" else "  ", k, c, pct(c, r.count),
            });
        }
    }
}

const testing = std.testing;

/// A graph with `n` nodes, level 0 only, where node `i` points at `i+1..i+deg`.
fn chainGraph(alloc: std.mem.Allocator, n: usize, deg: usize) !Graph {
    var g = try Graph.init(alloc, hnsw.Params.fromM(4, 16, 7), n);
    g.count = n;
    g.entry_point = 0;
    for (0..n) |i| {
        const row = g.level0Slice(@intCast(i));
        for (0..deg) |k| row[k] = @intCast((i + 1 + k) % n);
    }
    return g;
}

test "two identical graphs diff to nothing" {
    var a = try chainGraph(testing.allocator, 64, 3);
    defer a.deinit();
    var b = try chainGraph(testing.allocator, 64, 3);
    defer b.deinit();

    var r = try diff(testing.allocator, View.of(&a), View.of(&b), null);
    defer r.deinit(testing.allocator);

    try testing.expectEqual(@as(u64, 0), r.level_mismatches);
    try testing.expectEqual(@as(u64, 0), r.levels[0].only_a);
    try testing.expectEqual(@as(u64, 0), r.levels[0].only_b);
    try testing.expectEqual(@as(f64, 1.0), r.levels[0].jaccard());
    try testing.expectEqual(@as(u64, 64), r.levels[0].same_nodes);
    try testing.expectEqual(@as(u64, 0), r.indeg0_a);
    try testing.expectEqual(@as(?EdgeLengths, null), r.lengths);
}

test "row order is not a difference" {
    // The slot a neighbour lands in is decided by the order the builder's
    // threads arrived in. A diff that read rows positionally would report every
    // node as differing on two graphs that are the same graph, which would make
    // the whole instrument useless while looking like a finding.
    var a = try chainGraph(testing.allocator, 32, 3);
    defer a.deinit();
    var b = try chainGraph(testing.allocator, 32, 3);
    defer b.deinit();
    for (0..32) |i| std.mem.reverse(u32, b.level0Slice(@intCast(i))[0..3]);

    var r = try diff(testing.allocator, View.of(&a), View.of(&b), null);
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 0), r.levels[0].only_a + r.levels[0].only_b);
    try testing.expectEqual(@as(u64, 32), r.levels[0].same_nodes);
}

test "one swapped edge is one edge each way" {
    var a = try chainGraph(testing.allocator, 32, 3);
    defer a.deinit();
    var b = try chainGraph(testing.allocator, 32, 3);
    defer b.deinit();
    b.level0Slice(0)[1] = 31;

    var r = try diff(testing.allocator, View.of(&a), View.of(&b), null);
    defer r.deinit(testing.allocator);

    try testing.expectEqual(@as(u64, 1), r.levels[0].only_a);
    try testing.expectEqual(@as(u64, 1), r.levels[0].only_b);
    try testing.expectEqual(@as(u64, 31), r.levels[0].same_nodes);
    try testing.expectEqual(@as(u64, 1), r.hist[2]);
}

test "a shorter row is a difference, not a shape error" {
    // `empty_neighbour` is a suffix and a build that pruned harder leaves a
    // shorter row. That is a real difference in the graph, not a malformed one.
    var a = try chainGraph(testing.allocator, 16, 3);
    defer a.deinit();
    var b = try chainGraph(testing.allocator, 16, 3);
    defer b.deinit();
    b.level0Slice(0)[2] = empty;

    var r = try diff(testing.allocator, View.of(&a), View.of(&b), null);
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 1), r.levels[0].only_a);
    try testing.expectEqual(@as(u64, 0), r.levels[0].only_b);
    try testing.expectEqual(@as(u64, 1), r.hist[1]);
    try testing.expectEqual(@as(u64, 15), r.levels[0].same_nodes);
}

test "a node nothing points at is counted" {
    var a = try chainGraph(testing.allocator, 16, 1);
    defer a.deinit();
    var b = try chainGraph(testing.allocator, 16, 1);
    defer b.deinit();
    // Node 0's only in-edge is from node 15 in a 1-degree chain.
    b.level0Slice(15)[0] = 14;

    var r = try diff(testing.allocator, View.of(&a), View.of(&b), null);
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 0), r.indeg0_a);
    try testing.expectEqual(@as(u64, 1), r.indeg0_b);
}

test "graphs of different shapes are refused" {
    var a = try chainGraph(testing.allocator, 16, 3);
    defer a.deinit();
    var b = try chainGraph(testing.allocator, 16, 3);
    defer b.deinit();
    b.count = 15;
    try testing.expectError(error.CountMismatch, diff(testing.allocator, View.of(&a), View.of(&b), null));
}
