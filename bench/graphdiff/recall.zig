//! Recall, so the diff knows which build is the good one.

const std = @import("std");
const strawmann = @import("strawmann");
const Corpus = @import("corpus.zig").Corpus;

const hnsw = strawmann.index.hnsw;
const heap = strawmann.index.heap;
const Graph = hnsw.Graph;
const Candidate = heap.Candidate;
const empty = hnsw.empty_neighbour;

/// Exact top-`k` for one query, by scanning every point.
fn bruteTop(c: *const Corpus, q: []const f32, k: usize, scratch: []Candidate, out: []u32) void {
    const top = c.flat.bruteTop(c.count, q, scratch[0..k]);
    for (0..k) |i| out[i] = if (i < top.len) top[i].id else empty;
}

/// Ground truth for the first `nq` queries, computed in parallel.
///
/// The gt files beside the datasets are keyed to the full corpus, and this
/// tool runs at `--limit` as well, so it computes its own: at SIFT1M's
/// 1,000,000 x 128 this is a minute over every core, and it is exact.
pub fn groundTruth(
    alloc: std.mem.Allocator,
    c: *const Corpus,
    queries: *const Corpus,
    nq: usize,
    k: usize,
    threads: usize,
) ![]u32 {
    const gt = try alloc.alloc(u32, nq * k);
    errdefer alloc.free(gt);

    // One buffer a worker, before any starts: a worker that could not allocate
    // its own used to leave its queries' truth unwritten.
    const workers = @max(1, threads);
    const scratch = try alloc.alloc(Candidate, workers * k);
    defer alloc.free(scratch);

    const Job = struct {
        c: *const Corpus,
        queries: *const Corpus,
        gt: []u32,
        nq: usize,
        k: usize,
        scratch: []Candidate,
        worker: std.atomic.Value(usize) = .init(0),
        next: std.atomic.Value(usize) = .init(0),

        fn work(self: *@This()) void {
            const w = self.worker.fetchAdd(1, .monotonic);
            const top = self.scratch[w * self.k ..][0..self.k];
            while (true) {
                const i = self.next.fetchAdd(1, .monotonic);
                if (i >= self.nq) return;
                bruteTop(self.c, self.queries.row(@intCast(i)), self.k, top, self.gt[i * self.k ..][0..self.k]);
            }
        }
    };
    var job: Job = .{ .c = c, .queries = queries, .gt = gt, .nq = nq, .k = k, .scratch = scratch };

    // No thread at all: the work is done here instead.
    if (try strawmann.parallel.spawnWorkers(alloc, threads, Job.work, .{&job}) == 0) job.work();
    return gt;
}

/// recall@k of `g` at `ef`, against `gt`.
pub fn recall(
    alloc: std.mem.Allocator,
    g: *Graph,
    c: *const Corpus,
    queries: *const Corpus,
    gt: []const u32,
    nq: usize,
    k: usize,
    ef: usize,
    hits_out: ?[]u8,
) !f64 {
    var scratch = try hnsw.Index.Scratch.init(alloc, c.count, ef);
    defer scratch.deinit(alloc);
    const out = try alloc.alloc(Candidate, k);
    defer alloc.free(out);

    var hits: u64 = 0;
    for (0..nq) |qi| {
        var probe = c.probe(queries.row(@intCast(qi)));
        const index = hnsw.Index{ .graph = g, .scorer = hnsw.Scorer.of(&probe) };
        var top = heap.TopK.init(out, k);
        index.search(ef, &scratch, &top);
        const h = hitsOf(c, top.items[0..top.len], gt[qi * k ..][0..k]);
        if (hits_out) |ho| ho[qi] = h;
        hits += h;
    }
    return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(nq * k));
}

/// How many of `want` a result set holds.
fn hitsOf(c: *const Corpus, got: []const Candidate, want: []const u32) u8 {
    var h: u8 = 0;
    for (got) |cand| {
        // The search answers in node ids and the ground truth is in vector
        // ids. Identical until `--shuffle`, and silently wrong after it.
        const v = c.vectorOf(cand.id);
        for (want) |w| {
            if (w == v) {
                h += 1;
                break;
            }
        }
    }
    return h;
}

/// Per-query hits with the descent skipped: level 0 searched from each query's
/// true nearest neighbour (`hnsw.Index.searchFrom`).
///
/// The seed loss of findings 34 is flat across `ef`, so some true neighbours
/// are out of reach at any beam width, and there are two places that can
/// happen. If the descent lands where they cannot be reached from, starting at
/// the answer recovers them; if level 0 does not link them, it does not.
/// `inv` maps a vector to the node holding it, null in file order.
pub fn oracleHits(
    alloc: std.mem.Allocator,
    g: *Graph,
    c: *const Corpus,
    queries: *const Corpus,
    gt: []const u32,
    nq: usize,
    k: usize,
    ef: usize,
    inv: ?[]const u32,
    out_hits: []u8,
) !void {
    var scratch = try hnsw.Index.Scratch.init(alloc, c.count, ef);
    defer scratch.deinit(alloc);
    const out = try alloc.alloc(Candidate, k);
    defer alloc.free(out);
    for (0..nq) |qi| {
        const want = gt[qi * k ..][0..k];
        var probe = c.probe(queries.row(@intCast(qi)));
        const index = hnsw.Index{ .graph = g, .scorer = hnsw.Scorer.of(&probe) };
        var top = heap.TopK.init(out, k);
        const entry = if (inv) |iv| iv[want[0]] else want[0];
        index.searchFrom(entry, ef, &scratch, &top);
        out_hits[qi] = hitsOf(c, top.items[0..top.len], want);
    }
}

/// One build's per-query hits against the best build's.
pub const Loss = struct {
    /// Queries this build answered worse and better than the best build did.
    worse: usize = 0,
    better: usize = 0,
    /// Neighbours lost and gained across those queries.
    lost: usize = 0,
    gained: usize = 0,
    /// Of the worse queries, how many lost 1, 2, 3 and 4 or more neighbours.
    by_size: [4]usize = @splat(0),
    /// Queries that miss at least one neighbour, whatever the best build did.
    imperfect: usize = 0,

    pub fn of(best: []const u8, this: []const u8, k: usize) Loss {
        var l: Loss = .{};
        for (best, this) |b, t| {
            if (t < k) l.imperfect += 1;
            if (t < b) {
                l.worse += 1;
                l.lost += b - t;
                l.by_size[@min(b - t, 4) - 1] += 1;
            } else if (t > b) {
                l.better += 1;
                l.gained += t - b;
            }
        }
        return l;
    }
};

/// |A & B| / |A | B| over the queries two builds answer worse than `best`.
/// Near 1 says the loss is a fixed set of queries whatever the seed; near 0
/// says each seed loses its own.
pub fn worseOverlap(best: []const u8, a: []const u8, b: []const u8) f64 {
    var both: usize = 0;
    var either: usize = 0;
    for (best, a, b) |x, y, z| {
        const in_a = y < x;
        const in_b = z < x;
        if (in_a and in_b) both += 1;
        if (in_a or in_b) either += 1;
    }
    if (either == 0) return 1;
    return @as(f64, @floatFromInt(both)) / @as(f64, @floatFromInt(either));
}

const testing = std.testing;

test "a loss is counted against the best build, by size" {
    const best = [_]u8{ 10, 10, 10, 9, 10 };
    const this = [_]u8{ 10, 9, 6, 10, 10 };
    const l = Loss.of(&best, &this, 10);
    try testing.expectEqual(@as(usize, 2), l.worse);
    try testing.expectEqual(@as(usize, 5), l.lost);
    try testing.expectEqual(@as(usize, 1), l.better);
    try testing.expectEqual(@as(usize, 1), l.gained);
    try testing.expectEqual([4]usize{ 1, 0, 0, 1 }, l.by_size);
    try testing.expectEqual(@as(usize, 2), l.imperfect);
}

test "two builds that lose the same queries overlap fully, disjoint ones not at all" {
    const best = [_]u8{ 10, 10, 10, 10 };
    const a = [_]u8{ 9, 10, 8, 10 };
    try testing.expectEqual(@as(f64, 1), worseOverlap(&best, &a, &a));
    const b = [_]u8{ 10, 9, 10, 9 };
    try testing.expectEqual(@as(f64, 0), worseOverlap(&best, &a, &b));
}

test "ground truth lists each query's neighbours nearest first, so --oracle-entry starts at the nearest" {
    // Points on a line at 0, 1, ..., 9; the query at 6.2 is nearest 6, then 7
    // and 5. `oracleHits` seeds from `want[0]`: the heap root it was before,
    // the k-th nearest, is not the answer its doc promises to start from.
    var v: [10]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = @floatFromInt(i);
    const c = Corpus{ .flat = .{ .dim = 1, .vectors = &v, .kernel = .euclid }, .count = 10, .map = undefined };
    var qv = [_]f32{6.2};
    const q = Corpus{ .flat = .{ .dim = 1, .vectors = &qv, .kernel = .euclid }, .count = 1, .map = undefined };
    const gt = try groundTruth(testing.allocator, &c, &q, 1, 3, 0);
    defer testing.allocator.free(gt);
    try testing.expectEqualSlices(u32, &.{ 6, 7, 5 }, gt);

    // Out of memory for a worker's buffer is an error, not a truth left
    // unwritten.
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1 });
    try testing.expectError(error.OutOfMemory, groundTruth(failing.allocator(), &c, &q, 1, 3, 0));
}
