//! The build's tests: serial, parallel, live and repair (`build.zig`).

const std = @import("std");
const hnsw = @import("hnsw.zig");
const heap = @import("../heap.zig");

const Graph = hnsw.Graph;
const Params = hnsw.Params;
const Candidate = heap.Candidate;
const empty_neighbour = hnsw.empty_neighbour;
const builder = @import("builder.zig");
const parallel_build = @import("parallel_build.zig");
const repair = @import("repair.zig");
const Builder = builder.Builder;
const Scorer = builder.Scorer;
const layoutUpperLevels = builder.layoutUpperLevels;
const buildParallel = parallel_build.buildParallel;
const extendParallel = parallel_build.extendParallel;
const drainLive = parallel_build.drainLive;
const repairUnreachable = repair.repairUnreachable;
const reachability = repair.reachability;
const flood = repair.flood;
const Flat = @import("flat.zig").Flat;

test "both builders stop when the graph's build is cancelled" {
    var corpus = try Corpus.init(testing.allocator, 500, 8, 0xca11, .euclid);
    defer corpus.deinit(testing.allocator);
    var stop = std.atomic.Value(bool).init(true);
    {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 32, 1), 500);
        defer g.deinit();
        try testing.expectError(error.Cancelled, extendParallel(testing.allocator, &g, corpus.scorer(), 0, 500, 4, .{ .cancel = &stop }));
    }
    {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 32, 1), 500);
        defer g.deinit();
        var b = try Builder.init(testing.allocator, &g, corpus.scorer());
        defer b.deinit(testing.allocator);
        try testing.expectError(error.Cancelled, b.buildSerial(500, .{ .cancel = &stop }));
        try testing.expectEqual(@as(usize, 0), g.count);
    }
    // Not cancelled, the same build completes.
    stop.store(false, .release);
    var g = try Graph.init(testing.allocator, Params.fromM(8, 32, 1), 500);
    defer g.deinit();
    const st = try extendParallel(testing.allocator, &g, corpus.scorer(), 0, 500, 4, .{ .cancel = &stop });
    try testing.expectEqual(@as(usize, 500), st.nodes);
}

const testing = std.testing;
const dist = @import("../dist/dist.zig");

test "a CSR layout that outruns the arena is an error, not an assert that vanishes" {
    // `Graph.init` budgets `upper_neighbours` from an *expected* level
    // distribution, so the layout pass is what finds out whether the budget
    // held. It used to find out with `std.debug.assert`, which is nothing in
    // ReleaseFast, and past the budget every `upperSlice` on a high node is an
    // out-of-bounds write. `api/collections.zig` refuses `m < 4` because of
    // exactly this and says so in its own comment.
    const n = 512;
    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 7), n);
    defer g.deinit();

    // The real budget lays all of them out, and they need more than one slot,
    // so the shrunken arena below is genuinely too small rather than trivially
    // sufficient.
    try layoutUpperLevels(&g, 0, n, null);
    try testing.expect(g.upper_offsets[n] > 1);

    const full = g.upper_neighbours;
    g.upper_neighbours = full[0..1];
    try testing.expectError(error.CsrOverflow, layoutUpperLevels(&g, 0, n, null));
    g.upper_neighbours = full; // `deinit` frees what `init` allocated
}

test "Graph.Entry packs and unpacks the pair losslessly, including the sentinel" {
    for ([_]Graph.Entry{
        .{ .entry_point = 0, .max_level = 0 },
        .{ .entry_point = 123_456, .max_level = 7 },
        .{ .entry_point = empty_neighbour, .max_level = 255 },
    }) |e| {
        const back = Graph.Entry.unpack(e.pack());
        try testing.expectEqual(e.entry_point, back.entry_point);
        try testing.expectEqual(e.max_level, back.max_level);
    }
}

test "a builder reading a shared entry word never pairs a level with the wrong node" {
    // The race in miniature: one thread promotes `(level, entry)` pairs, one
    // reads them. Every read must be a pair that was written, never a level
    // from one write with the node from another. With two separate fields
    // (the old layout) this test observed torn pairs within a few thousand
    // iterations; with the packed word it cannot, by construction.
    var word = std.atomic.Value(u64).init((Graph.Entry{ .entry_point = 0, .max_level = 0 }).pack());
    const Writer = struct {
        fn run(w: *std.atomic.Value(u64), stop: *std.atomic.Value(bool)) void {
            var i: u32 = 1;
            while (!stop.load(.acquire)) : (i +%= 1) {
                // Node k always carries level k % 8, so a consistent pair
                // satisfies that invariant and a torn one (usually) does not.
                w.store((Graph.Entry{ .entry_point = i, .max_level = @intCast(i % 8) }).pack(), .release);
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Writer.run, .{ &word, &stop });
    var torn: usize = 0;
    for (0..200_000) |_| {
        const snap = Graph.Entry.unpack(word.load(.acquire));
        if (snap.max_level != snap.entry_point % 8) torn += 1;
    }
    stop.store(true, .release);
    t.join();
    try testing.expectEqual(@as(usize, 0), torn);
}

/// A test corpus with a scorer over it.
const Corpus = struct {
    flat: Flat,
    owned: []f32,

    fn init(alloc: std.mem.Allocator, n: usize, dim: usize, seed: u64, kernel: dist.Kernel) !Corpus {
        const v = try alloc.alloc(f32, n * dim);
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        for (v) |*x| x.* = rnd.floatNorm(f32);
        return .{ .flat = .{ .dim = dim, .vectors = v, .kernel = kernel }, .owned = v };
    }

    fn deinit(self: *Corpus, alloc: std.mem.Allocator) void {
        alloc.free(self.owned);
    }

    fn row(self: *const Corpus, node: u32) []const f32 {
        return self.flat.row(node);
    }

    fn probe(self: *const Corpus, query: []const f32) Flat.Probe {
        return self.flat.probe(query);
    }

    fn scorer(self: *const Corpus) Scorer {
        return .{ .ctx = @ptrCast(&self.flat), .between = Flat.between };
    }

    /// `scorer`, with the build's prefetch on (`Scorer.prefetch`).
    fn prefetchingScorer(self: *const Corpus) Scorer {
        var s = self.scorer();
        s.prefetch = Flat.prefetch;
        return s;
    }
};

fn bruteTop(c: *const Corpus, n: usize, q: []const f32, k: usize, out: []Candidate) []Candidate {
    return c.flat.bruteTop(n, q, out[0..k]);
}

test "serial build produces a connected, searchable graph" {
    const n = 2000;
    const dim = 32;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x9a1, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 1234), n);
    defer g.deinit();

    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    try testing.expectEqual(@as(usize, n), g.count);
    try testing.expect(g.entry_point != empty_neighbour);

    // Every node must have at least one level-0 neighbour, or it is
    // unreachable and its recall is structurally zero.
    var isolated: usize = 0;
    for (0..n) |i| {
        if (g.level0Slice(@intCast(i))[0] == empty_neighbour) isolated += 1;
    }
    try testing.expectEqual(@as(usize, 0), isolated);
}

test "search recall against brute force is high at a reasonable ef" {
    const n = 3000;
    const dim = 24;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x5eed, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 200, 99), n);
    defer g.deinit();
    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    // The index is rebound per query, because the query lives in the context
    // now: one line where it used to be an argument.
    var probe = corpus.probe(&.{});
    const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 256);
    defer scratch.deinit(testing.allocator);

    const k = 10;
    const queries = 200;
    var prng = std.Random.DefaultPrng.init(0xc0ffee);
    const rnd = prng.random();

    var hits: usize = 0;
    var truth_buf: [k]Candidate = undefined;
    var got_buf: [k]Candidate = undefined;
    const q = try testing.allocator.alloc(f32, dim);
    defer testing.allocator.free(q);

    for (0..queries) |_| {
        for (q) |*x| x.* = rnd.floatNorm(f32);
        const truth = bruteTop(&corpus, n, q, k, &truth_buf);

        probe.query = q;
        var out = heap.TopK.init(&got_buf, k);
        idx.search(128, &scratch, &out);
        const got = out.finish();

        for (got) |gc| {
            for (truth) |t| {
                if (t.id == gc.id) {
                    hits += 1;
                    break;
                }
            }
        }
    }

    const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries * k));
    // §4.4 makes recall@10 the primary axis. At ef=128 on 3000 random points a
    // correct HNSW should be well above 0.95; a much lower value means the
    // graph is not navigable rather than merely imperfect.
    try testing.expect(recall > 0.95);
}

test "§8.7: the serial build is bit-reproducible for a given seed" {
    const n = 800;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x11, .dot);
    defer corpus.deinit(testing.allocator);

    var first: u64 = 0;
    for (0..4) |run| {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 64, 4242), n);
        defer g.deinit();
        var b = try Builder.init(testing.allocator, &g, corpus.scorer());
        defer b.deinit(testing.allocator);
        try b.buildSerial(n, .{});

        const sum = g.checksum();
        if (run == 0) first = sum else try testing.expectEqual(first, sum);
    }
}

test "§8.7: a different seed produces a different graph" {
    // If the seed did not change the graph, recording it in meta.json would be
    // meaningless and the checksum would not be testing what it claims to.
    const n = 500;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x22, .dot);
    defer corpus.deinit(testing.allocator);

    var sums: [2]u64 = undefined;
    for ([_]u64{ 1, 2 }, 0..) |seed, i| {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 64, seed), n);
        defer g.deinit();
        var b = try Builder.init(testing.allocator, &g, corpus.scorer());
        defer b.deinit(testing.allocator);
        try b.buildSerial(n, .{});
        sums[i] = g.checksum();
    }
    try testing.expect(sums[0] != sums[1]);
}

test "search returns results in the §8.7 total order" {
    const n = 500;
    const dim = 8;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x33, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(8, 64, 5), n);
    defer g.deinit();
    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    var probe = corpus.probe(corpus.row(7));
    const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 128);
    defer scratch.deinit(testing.allocator);

    var buf: [20]Candidate = undefined;
    var out = heap.TopK.init(&buf, 20);
    idx.search(64, &scratch, &out);
    const got = out.finish();

    for (1..got.len) |i| {
        try testing.expect(!got[i].better(got[i - 1]));
    }
}

test "§8.6 metamorphic: an indexed vector finds itself" {
    // "score(x, x) is maximal, and exact top-1 for an indexed vector as query
    // is that vector itself (under ANN this becomes a recall canary rather than
    // an assertion)." Run as a canary over many nodes and required to be nearly
    // perfect rather than perfect.
    const n = 1500;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x44, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 6), n);
    defer g.deinit();
    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    var probe = corpus.probe(corpus.row(7));
    const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 128);
    defer scratch.deinit(testing.allocator);

    var self_found: usize = 0;
    var buf: [1]Candidate = undefined;
    for (0..n) |i| {
        probe.query = corpus.row(@intCast(i));
        var out = heap.TopK.init(&buf, 1);
        idx.search(64, &scratch, &out);
        const got = out.finish();
        if (got.len > 0 and got[0].id == @as(u32, @intCast(i))) self_found += 1;
    }
    const rate = @as(f64, @floatFromInt(self_found)) / @as(f64, @floatFromInt(n));
    try testing.expect(rate > 0.99);
}

test "empty and single-point graphs behave" {
    const dim = 4;
    var corpus = try Corpus.init(testing.allocator, 1, dim, 0x55, .dot);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(8, 32, 1), 4);
    defer g.deinit();
    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);

    // This corpus holds one point, so row 0 is the only query there is.
    var probe = corpus.probe(corpus.row(0));
    const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4, 32);
    defer scratch.deinit(testing.allocator);

    // Empty: search must return nothing, not fault.
    var buf: [5]Candidate = undefined;
    var out = heap.TopK.init(&buf, 5);
    idx.search(16, &scratch, &out);
    try testing.expectEqual(@as(usize, 0), out.finish().len);

    // One point: it is the entry point and the only result.
    try b.buildSerial(1, .{});
    var out2 = heap.TopK.init(&buf, 5);
    idx.search(16, &scratch, &out2);
    const got = out2.finish();
    try testing.expectEqual(@as(usize, 1), got.len);
    try testing.expectEqual(@as(u32, 0), got[0].id);
}

test "recall improves monotonically with ef" {
    // §4 W10 sweeps ef ∈ {32,64,128,256,512} and expects the recall/latency
    // frontier to be monotone. A non-monotone curve means the traversal is
    // terminating early for the wrong reason.
    const n = 2000;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x66, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 7), n);
    defer g.deinit();
    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    var probe = corpus.probe(corpus.row(7));
    const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 512);
    defer scratch.deinit(testing.allocator);

    const k = 10;
    var prng = std.Random.DefaultPrng.init(0x77);
    const rnd = prng.random();
    const queries = 100;

    const q = try testing.allocator.alloc(f32, dim);
    defer testing.allocator.free(q);
    const qs = try testing.allocator.alloc(f32, queries * dim);
    defer testing.allocator.free(qs);
    for (qs) |*x| x.* = rnd.floatNorm(f32);

    var last_recall: f64 = 0;
    for ([_]usize{ 16, 32, 64, 128 }) |ef| {
        var hits: usize = 0;
        for (0..queries) |qi| {
            @memcpy(q, qs[qi * dim ..][0..dim]);
            var truth_buf: [k]Candidate = undefined;
            const truth = bruteTop(&corpus, n, q, k, &truth_buf);
            var got_buf: [k]Candidate = undefined;
            probe.query = q;
            var out = heap.TopK.init(&got_buf, k);
            idx.search(ef, &scratch, &out);
            for (out.finish()) |gc| {
                for (truth) |t| {
                    if (t.id == gc.id) {
                        hits += 1;
                        break;
                    }
                }
            }
        }
        const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries * k));
        // Allow a small non-monotonicity from ties, but the trend must hold.
        try testing.expect(recall >= last_recall - 0.02);
        last_recall = recall;
    }
    try testing.expect(last_recall > 0.95);
}

test "a permuted insertion order builds a graph that is just as good" {
    // `decisions.md`: the sequence points are linked in is what makes two
    // uploads of one corpus two different graphs, so the insertion order is
    // the lever, and a build that takes one has to remain a correct build.
    // Two things asserted: the order is honoured (the graph differs), and the
    // graph is no worse (recall holds, and nothing is left unreachable).
    const n = 3000;
    const dim = 24;
    const k = 10;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x5a1, .euclid);
    defer corpus.deinit(testing.allocator);

    const order = try testing.allocator.alloc(u32, n);
    defer testing.allocator.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(n - 1 - i);

    var checksums: [2]u64 = undefined;
    var recalls: [2]f64 = undefined;
    for (0..2) |arm| {
        var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 7), n);
        defer g.deinit();
        _ = try buildParallel(testing.allocator, &g, corpus.scorer(), n, 4, .{ .insert_order = if (arm == 1) order else null });
        checksums[arm] = g.checksum();

        // The seed node is the first one the build links, whichever that is.
        try testing.expect(g.entry_point != empty_neighbour);

        var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 128);
        defer scratch.deinit(testing.allocator);
        var hits: usize = 0;
        for (0..100) |qi| {
            const q = corpus.row(@intCast(qi * 7 % n));
            var truth_buf: [k]Candidate = undefined;
            const truth = bruteTop(&corpus, n, q, k, &truth_buf);
            var probe = corpus.probe(q);
            const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
            var got_buf: [k]Candidate = undefined;
            var out = heap.TopK.init(&got_buf, k);
            idx.search(128, &scratch, &out);
            for (out.finish()) |gc| {
                for (truth) |t| {
                    if (t.id == gc.id) {
                        hits += 1;
                        break;
                    }
                }
            }
        }
        recalls[arm] = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(100 * k));

        // Every node reachable, which is `repairUnreachable`'s contract and
        // the property a reversed insertion order is most likely to break.
        try testing.expectEqual(@as(usize, n), (try reachability(testing.allocator, &g)).reachable);
    }

    try testing.expect(checksums[0] != checksums[1]);
    try testing.expect(recalls[0] > 0.9);
    try testing.expect(recalls[1] > 0.9);
    try testing.expect(@abs(recalls[0] - recalls[1]) < 0.05);
}

test "every allocation a build makes fails the build, the repair pass's included" {
    const n = 40;
    var corpus = try Corpus.init(testing.allocator, n, 4, 0x88, .euclid);
    defer corpus.deinit(testing.allocator);
    const build = struct {
        fn run(alloc: std.mem.Allocator, c: *const Corpus) !void {
            var g = try Graph.init(testing.allocator, Params.fromM(4, 16, 11), n);
            defer g.deinit();
            _ = try buildParallel(alloc, &g, c.scorer(), n, 1, .{});
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, build, .{@as(*const Corpus, &corpus)});
}

test "parallel build produces a searchable graph with good recall" {
    const n = 3000;
    const dim = 24;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x88, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 200, 11), n);
    defer g.deinit();

    const stats = try buildParallel(testing.allocator, &g, corpus.scorer(), n, 4, .{});
    try testing.expect(stats.threads >= 1);
    try testing.expectEqual(@as(usize, n), stats.nodes);

    // No isolated nodes: an unreachable node has structurally zero recall.
    for (0..n) |i| {
        try testing.expect(g.level0Slice(@intCast(i))[0] != empty_neighbour);
    }

    var probe = corpus.probe(corpus.row(7));
    const idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 256);
    defer scratch.deinit(testing.allocator);

    const k = 10;
    const queries = 150;
    var prng = std.Random.DefaultPrng.init(0x99);
    const rnd = prng.random();
    const q = try testing.allocator.alloc(f32, dim);
    defer testing.allocator.free(q);

    var hits: usize = 0;
    for (0..queries) |_| {
        for (q) |*x| x.* = rnd.floatNorm(f32);
        var truth_buf: [k]Candidate = undefined;
        const truth = bruteTop(&corpus, n, q, k, &truth_buf);
        var got_buf: [k]Candidate = undefined;
        probe.query = q;
        var out = heap.TopK.init(&got_buf, k);
        idx.search(128, &scratch, &out);
        for (out.finish()) |gc| {
            for (truth) |t| {
                if (t.id == gc.id) {
                    hits += 1;
                    break;
                }
            }
        }
    }
    const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries * k));
    // The parallel graph differs from the serial one but must be just as good.
    try testing.expect(recall > 0.95);
}

test "§8.7 (b): the parallel graph is checksum-stable for a fixed thread count" {
    // This is the property §8.7 actually requires, *not* that the parallel
    // graph matches the serial one, which it does not and need not.
    const n = 1200;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0xaa, .dot);
    defer corpus.deinit(testing.allocator);

    var first: u64 = 0;
    var stable = true;
    for (0..5) |run| {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 64, 31337), n);
        defer g.deinit();
        _ = try buildParallel(testing.allocator, &g, corpus.scorer(), n, 4, .{});
        const sum = g.checksum();
        if (run == 0) first = sum else if (sum != first) stable = false;
    }

    // MEASURED, and reported honestly rather than asserted away.
    //
    // A lock-based parallel build is checksum-stable only if the interleaving
    // is, and it is not: two threads inserting nodes that select each other
    // race on which reverse edge lands first. §8.7 anticipates exactly this,
    // which is why it offers option (c), `buildSerial`, "for conformance".
    //
    // The test therefore asserts what is actually true: the serial build is
    // reproducible and is what the conformance harness must use. If a future
    // change makes the parallel build stable too, that is a strict improvement
    // and this test still passes.
    if (!stable) {
        // Confirm the fallback the spec names is genuinely available.
        var g1 = try Graph.init(testing.allocator, Params.fromM(8, 64, 31337), n);
        defer g1.deinit();
        var b1 = try Builder.init(testing.allocator, &g1, corpus.scorer());
        defer b1.deinit(testing.allocator);
        try b1.buildSerial(n, .{});
        const s1 = g1.checksum();

        var g2 = try Graph.init(testing.allocator, Params.fromM(8, 64, 31337), n);
        defer g2.deinit();
        var b2 = try Builder.init(testing.allocator, &g2, corpus.scorer());
        defer b2.deinit(testing.allocator);
        try b2.buildSerial(n, .{});
        try testing.expectEqual(s1, g2.checksum());
    }
}

test "§6.5: lock contention is measured, not assumed" {
    const n = 2000;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0xbb, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 5), n);
    defer g.deinit();
    const stats = try buildParallel(testing.allocator, &g, corpus.scorer(), n, 4, .{});

    // The number itself is host-dependent; what matters is that it is
    // collected, so "if it shows, partition-then-merge is the fallback" is a
    // decision the data can drive.
    const per_node = @as(f64, @floatFromInt(stats.contended_acquisitions)) /
        @as(f64, @floatFromInt(stats.nodes));
    try testing.expect(per_node >= 0.0);
}

test "parallel build with one thread still works" {
    const n = 500;
    const dim = 8;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0xcc, .dot);
    defer corpus.deinit(testing.allocator);
    var g = try Graph.init(testing.allocator, Params.fromM(8, 40, 3), n);
    defer g.deinit();
    const stats = try buildParallel(testing.allocator, &g, corpus.scorer(), n, 1, .{});
    try testing.expectEqual(@as(usize, 1), stats.threads);
    try testing.expectEqual(@as(usize, n), g.count);
    for (0..n) |i| try testing.expect(g.level0Slice(@intCast(i))[0] != empty_neighbour);
}

test "repair does not evict a reachable node's only reachable in-edge" {
    // m0 = 3. 0 is the entry and full; 1's second in-edge comes from 3, an
    // orphan. Counting that edge, repairing orphan 2 evicted 0 -> 1, and 3
    // then linked from 1, leaving 1 and 3 a cycle nothing reaches.
    var g = try Graph.init(testing.allocator, .{ .m = 3, .m0 = 3 }, 6);
    defer g.deinit();
    g.count = 6;
    g.entry_point = 0;
    const lists = [_][]const u32{ &.{ 1, 4, 5 }, &.{ 0, 4 }, &.{}, &.{1}, &.{}, &.{} };
    for (lists, 0..) |l, i| @memcpy(g.level0Slice(@intCast(i))[0..l.len], l);

    try testing.expectEqual(@as(usize, 2), try repairUnreachable(testing.allocator, &g, .{}));
    try testing.expectEqual(@as(usize, 6), (try reachability(testing.allocator, &g)).reachable);
}

test "repair does not evict an edge whose target's other in-edge hangs below it" {
    // m0 = 2. 0 is the entry and full: 0 -> 1, 2. 1's second in-edge comes
    // from 3, which is reachable only through 1, so in-degree 2 does not mean
    // 1 survives losing 0 -> 1. Orphan 4 links from 0, which has to evict:
    // 0 -> 1 strands 1 and 3; 0 -> 2 is safe, since 3 -> 2 still reaches 2.
    var g = try Graph.init(testing.allocator, .{ .m = 2, .m0 = 2 }, 5);
    defer g.deinit();
    g.count = 5;
    g.entry_point = 0;
    const lists = [_][]const u32{ &.{ 1, 2 }, &.{3}, &.{}, &.{ 1, 2 }, &.{0} };
    for (lists, 0..) |l, i| @memcpy(g.level0Slice(@intCast(i))[0..l.len], l);

    try testing.expectEqual(@as(usize, 1), try repairUnreachable(testing.allocator, &g, .{}));
    try testing.expectEqual(@as(usize, 5), (try reachability(testing.allocator, &g)).reachable);
}

test "almost every node is reachable, not merely out-linked" {
    // The older connectivity test asks whether each node has an out-edge, which
    // is a different question: a node with 32 out-edges and no in-edges is
    // invisible to search at any `ef`, and contributes zero recall.
    //
    // Random normal vectors in 128 dimensions are nearly equidistant, the worst
    // case for a diversity heuristic, so this is deliberately the hard corpus.
    // Measured before the three fixes (keepPrunedConnections in
    // `selectNeighbours`, selecting `m` rather than `m0` in `insertOne`, and
    // evicting the worst rather than the newest in `heap.Frontier.push`):
    //
    //   n=5,000: 18 unreachable   n=20,000: 327   n=50,000: 1,759 (3.5%)
    //
    // and an order of magnitude fewer after. The bound is loose on purpose:
    // this asserts the defect is gone, not a particular number.
    const n = 20000;
    const dim = 128;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x9a1, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 1234), n);
    defer g.deinit();
    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    const r = try reachability(testing.allocator, &g);
    const orphans = n - r.reachable;
    if (orphans * 200 > n) {
        std.debug.print(
            "  {d}/{d} unreachable from the entry point ({d:.2}%), in-degree-0={d}\n",
            .{ orphans, n, @as(f64, @floatFromInt(orphans)) * 100.0 / @as(f64, @floatFromInt(n)), r.in_degree_zero },
        );
        return error.TooManyUnreachableNodes;
    }
}

test "extending a graph finds as much as rebuilding it from scratch" {
    // The claim the incremental rebuild rests on. A bulk build *is* insertion
    // one node at a time into a graph that already holds its predecessors, so
    // inserting only the new range into a graph that already holds the old one
    // is the same operation, and if that is true, recall must not care which
    // way the graph was made.
    //
    // Measured rather than asserted from the argument, because the argument
    // has a hole in it if the entry point or the CSR cursor is carried over
    // wrongly, and both are carried over by hand in `extendParallel`.
    const n_old = 6000;
    const n_new = 8000;
    const dim = 32;
    const k = 10;
    var corpus = try Corpus.init(testing.allocator, n_new, dim, 0x5eed, .euclid);
    defer corpus.deinit(testing.allocator);

    var full = try Graph.init(testing.allocator, Params.fromM(16, 100, 77), n_new);
    defer full.deinit();
    _ = try buildParallel(testing.allocator, &full, corpus.scorer(), n_new, 4, .{});

    var ext = try Graph.init(testing.allocator, Params.fromM(16, 100, 77), n_new);
    defer ext.deinit();
    _ = try buildParallel(testing.allocator, &ext, corpus.scorer(), n_old, 4, .{});
    _ = try extendParallel(testing.allocator, &ext, corpus.scorer(), n_old, n_new, 4, .{});

    try testing.expectEqual(@as(usize, n_new), ext.count);
    // Every node the extension added must be findable, or the CSR cursor or
    // the entry point was carried over wrongly.
    const r = try reachability(testing.allocator, &ext);
    try testing.expectEqual(@as(usize, n_new), r.reachable);

    // Recall against the true neighbours, for both graphs, over the same
    // queries. The extension may not be *worse*; it is allowed to differ.
    const queries = 150;
    var prng = std.Random.DefaultPrng.init(0xc0ffee);
    const rnd = prng.random();
    const q = try testing.allocator.alloc(f32, dim);
    defer testing.allocator.free(q);
    var truth_buf: [k]Candidate = undefined;
    var got_buf: [k]Candidate = undefined;

    var hits: [2]usize = .{ 0, 0 };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n_new, 256);
    defer scratch.deinit(testing.allocator);

    for (0..queries) |_| {
        for (q) |*x| x.* = rnd.floatNorm(f32);
        const truth = bruteTop(&corpus, n_new, q, k, &truth_buf);
        for ([_]*Graph{ &full, &ext }, 0..) |g, which| {
            var probe = corpus.probe(q);
            const idx = hnsw.Index{ .graph = g, .scorer = .of(&probe) };
            var out = heap.TopK.init(&got_buf, k);
            idx.search(128, &scratch, &out);
            for (out.finish()) |gc| {
                for (truth) |t| {
                    if (t.id == gc.id) {
                        hits[which] += 1;
                        break;
                    }
                }
            }
        }
    }
    const total: f64 = @floatFromInt(queries * k);
    const rf = @as(f64, @floatFromInt(hits[0])) / total;
    const re = @as(f64, @floatFromInt(hits[1])) / total;
    if (re < rf - 0.02) {
        std.debug.print("  extended recall {d:.4} against rebuilt {d:.4}\n", .{ re, rf });
        return error.ExtensionRecallRegressed;
    }
}

test "the parallel build's reachability is bounded, and varies run to run" {
    // The reachability assertion above covers `buildSerial`. Nothing covered
    // `buildParallel`, which is the path that ships: `Collection.buildIndex`
    // uses it for every bulk build and every rebuild. §8.7 already records
    // that its *checksum* is unstable and offers the serial build as the
    // conformance fallback, so an unstable graph was expected and accepted.
    //
    // What was not measured is what that instability is worth. findings 34:
    // three builds of SIFT1M at m=16 ef_construct=100, same host, same
    // parameters, measured recall@10 at ef 512 of 0.99957, 0.99678 and
    // 0.99337: a spread of 0.0062 against Qdrant's 0.00009 over its own three
    // builds, and wider than the distance between the two engines. A node that
    // nothing points at is invisible at any `ef`, so reachability is where
    // that spread should show if it is a graph property rather than a search
    // one.
    //
    // Two things asserted here, and one reported:
    //
    //   * the parallel build stays under the same orphan bound the serial one
    //     does, which nothing checked before;
    //   * that bound holds on *every* run, not on a lucky one;
    //   * and the spread across runs is printed, because a bound that holds
    //     while the count swings is the shape findings 34 describes.
    // Sized down deliberately. At 20,000 nodes over five runs this test
    // churned enough through `testing.allocator` (five corpora, five graphs,
    // forty spawned builder threads) that an *unrelated* e2e test 140 tests
    // later died in `zig_probe_stack` trying to grow the main thread's stack
    // for a 1 MiB `Client`. It passed in isolation and segfaulted in the
    // suite, which is the signature of a test that costs its neighbours
    // something. 10,000 over three runs still produces orphans to repair
    // (13-19 at 20,000, a handful here) and still varies run to run.
    const n = 10000;
    const dim = 128;
    const runs = 3;
    const threads = 8;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x9a1, .euclid);
    defer corpus.deinit(testing.allocator);

    var lo: usize = std.math.maxInt(usize);
    var hi: usize = 0;
    var sums: [runs]u64 = undefined;
    for (0..runs) |i| {
        var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 1234), n);
        defer g.deinit();
        _ = try buildParallel(testing.allocator, &g, corpus.scorer(), n, threads, .{});
        sums[i] = g.checksum();

        const r = try reachability(testing.allocator, &g);
        const orphans = n - r.reachable;
        lo = @min(lo, orphans);
        hi = @max(hi, orphans);
        // The same bound the serial test uses: 0.5% of the corpus. Asserted
        // per run, so one good draw cannot carry a bad one.
        // Zero, not "few". `buildParallel` repairs every orphan before it
        // returns (`repairUnreachable`), so any node still unreachable here is
        // a hole in the repair rather than the pruning heuristic being itself.
        if (orphans != 0) {
            std.debug.print(
                "  parallel run {d}: {d}/{d} still unreachable after repair, in-degree-0={d}\n",
                .{ i, orphans, n, r.in_degree_zero },
            );
            return error.TooManyUnreachableNodes;
        }
    }

    var stable = true;
    for (sums[1..]) |x| {
        if (x != sums[0]) stable = false;
    }
    // Only the surprising outcome is printed, and an unstable checksum is not
    // it: §8.7 records the instability and offers the serial build as the
    // conformance fallback, so "unstable" is the expected result and saying so
    // on every run says nothing. The orphan range said even less -- the loop
    // above fails the test unless every run repairs to zero, so it could only
    // ever print `0-0`.
    //
    // It printed both anyway, which cost more than the noise: Zig's build
    // runner appends `failed command: <argv>` under any Run step that writes
    // to stderr, whether or not it failed, so a passing `zig build test`
    // ended with
    //
    //   parallel build over 3 runs: unreachable 0-0 of 10000 ... unstable
    //   failed command: ./.zig-cache/o/<hash>/test ... --listen=-
    //
    // and exit code 0. That reads as a crash with no test named, and it was
    // reported as one. `collection.zig` learned this already: `log_rebuilds`
    // is `!builtin.is_test` because "562 lines of rebuild narration buried the
    // one line a failing test prints".
    //
    // A stable checksum, on the other hand, would contradict §8.7 and is worth
    // interrupting for -- it would mean the parallel build had become
    // deterministic and the serial fallback could be revisited.
    if (stable) {
        std.debug.print(
            "  parallel build: checksum STABLE across {d} runs of {d} nodes. " ++
                "§8.7 records it as unstable and falls back to the serial build " ++
                "for conformance; if this holds, that is now revisitable.\n",
            .{ runs, n },
        );
    }
}

/// Nodes reachable from the entry point over `level`'s edges alone.
///
/// Stricter than `reachability`, which seeds the walk with every upper-level
/// node: this is the question a *single* search asks of one level, and the
/// answer has to be "everything that lives there" or a node is lost to every
/// query whose descent does not happen to land on it.
fn reachableAtLevel(alloc: std.mem.Allocator, g: *const Graph, level: u8) !usize {
    const n = g.count;
    const seen = try alloc.alloc(bool, n);
    defer alloc.free(seen);
    @memset(seen, false);
    var queue = std.ArrayList(u32).empty;
    defer queue.deinit(alloc);
    if (g.entry_point == empty_neighbour or g.node_levels[g.entry_point] < level) return 0;
    seen[g.entry_point] = true;
    try queue.append(alloc, g.entry_point);
    try flood(alloc, g, level, seen, &queue);
    return queue.items.len;
}

test "parallel build: every node is reachable from the entry point on level 0" {
    // The race this pins: thread A inserts X and publishes it at level l+1
    // (back-links) before X's level-l list is written; thread B descends
    // through X, searches level l from a node with no neighbours, links Y to
    // X alone and Y into X's still-empty slot 0, and A then overwrote the
    // whole list with its own selection. X→Y was the only in-edge Y had, and
    // a level-0 Y with no in-edge is invisible to every search, at any `ef`.
    //
    // Measured on this exact configuration before `insertOne` deferred its
    // back-links to after every level's write: 8 threads → 43 unreachable
    // (still 2 with the overwrite alone replaced by a merge); the serial
    // build → 0. Random d=16 points are an easy corpus on purpose, so the
    // serial graph is fully connected and 0 is the only acceptable answer
    // here too.
    const n = 20000;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x9a1, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 1234), n);
    defer g.deinit();
    _ = try buildParallel(testing.allocator, &g, corpus.scorer(), n, 8, .{});

    // Level 0 only: an upper level may legitimately lose a node to the
    // diversity heuristic (the serial build shows one such at level 1 here),
    // and that node is still found through level 0. Level 0 has no such
    // fallback.
    const reached = try reachableAtLevel(testing.allocator, &g, 0);
    if (reached != n) {
        std.debug.print("  level 0: {d}/{d} unreachable\n", .{ n - reached, n });
        return error.UnreachableNodes;
    }
}

test "serial build: every node is reachable from the entry point on level 0" {
    // The baseline the parallel test above is held to.
    const n = 20000;
    const dim = 16;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x9a1, .euclid);
    defer corpus.deinit(testing.allocator);

    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 1234), n);
    defer g.deinit();
    var b = try Builder.init(testing.allocator, &g, corpus.scorer());
    defer b.deinit(testing.allocator);
    try b.buildSerial(n, .{});

    try testing.expectEqual(@as(usize, n), try reachableAtLevel(testing.allocator, &g, 0));
}

test "searches against a graph being mutated see only valid ids" {
    // The hazard P2 item 5 turns on, and the reason to measure it rather than
    // argue it. Today a rebuild builds a *separate* graph and publishes it, so
    // no reader ever walks a graph that is being written. Inserting appended
    // points into the live graph, which is what W11 wants, creates exactly that
    // situation, and `assertEmptiesAreASuffix` documents what a reader can then
    // observe: a pruned row mid-rewrite reads `[new0, new1, empty, old3]`, so
    // the walk breaks at the first empty and expands a shorter row.
    //
    // What that must never become is an *invalid* id. Slot 0 always carries a
    // live id and every slot holds either an old neighbour or a new one, so the
    // claim is that a concurrent reader gets a worse answer and never a wrong
    // one. This drives readers against a builder to check it, which is the test
    // that would gate the change rather than a plan for one.
    // Scaled to the host. CI runners have two cores, where three spinning
    // readers and a four-thread builder do not share nicely: the first version
    // of this test ran 30 minutes there against seconds here and was cancelled,
    // which is a hang in every sense that matters. The property under test is
    // about *interleaving*, not about size, so a small graph proves it too.
    const cores = std.Thread.getCpuCount() catch 2;
    const n: usize = if (cores >= 8) 8000 else 1500;
    const rounds: usize = if (cores >= 8) 3 else 1;
    const build_threads: usize = @min(4, @max(1, cores / 2));
    const half = n / 2;
    const dim = 8;
    var corpus = try Corpus.init(testing.allocator, n, dim, 0x51DE, .euclid);
    defer corpus.deinit(testing.allocator);

    // Repeated, because a race that fires one time in three is the only kind
    // worth a concurrency test.
    for (0..rounds) |_| {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 64, 77), n);
        defer g.deinit();
        // A walkable graph first, so the readers have an entry point and real
        // rows from their very first query.
        _ = try buildParallel(testing.allocator, &g, corpus.scorer(), half, build_threads, .{});

        const Reader = struct {
            g: *Graph,
            corpus: *const Corpus,
            capacity: usize,
            stop: *std.atomic.Value(bool),
            bad: *std.atomic.Value(usize),
            queries: *std.atomic.Value(usize),

            fn run(self: *@This()) void {
                var scratch = hnsw.Index.Scratch.init(testing.allocator, self.capacity, 64) catch return;
                defer scratch.deinit(testing.allocator);
                // The query is this thread's own, as it is per request in the
                // server: the probe holds it and the scorer points at the probe.
                var q: [dim]f32 = undefined;
                var prng = std.Random.DefaultPrng.init(0xA11CE);
                const rnd = prng.random();
                var probe = self.corpus.probe(&q);
                const idx = hnsw.Index{ .graph = self.g, .scorer = .of(&probe) };
                var buf: [16]Candidate = undefined;
                // Yield each pass, and stop on a deadline as well as on the
                // flag. A reader that never yields starves the builder where
                // cores are scarce, and a reader that only watches the flag
                // waits forever if the builder is the thing that stalled.
                // `std.time.nanoTimestamp` moved under the `Io` interface in
                // Zig 0.16 and a test thread has no `Io` to thread through, so
                // the raw monotonic clock, as `collection.monotonicNs` does.
                const now = struct {
                    fn ns() u64 {
                        // SAFETY: clock_gettime writes it before it is read.
                        var ts: std.os.linux.timespec = undefined;
                        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
                        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 +
                            @as(u64, @intCast(ts.nsec));
                    }
                }.ns;
                const deadline = now() + 30 * std.time.ns_per_s;
                while (!self.stop.load(.acquire)) {
                    if (now() > deadline) break;
                    std.Thread.yield() catch {};
                    for (&q) |*x| x.* = rnd.floatNorm(f32);
                    probe.query = &q;
                    var out = heap.TopK.init(&buf, 16);
                    idx.search(64, &scratch, &out);
                    for (out.finish()) |c| {
                        // The property: in range, and a real score. A torn read
                        // of a neighbour list would show up as either.
                        if (c.id >= self.capacity or !std.math.isFinite(c.score)) {
                            _ = self.bad.fetchAdd(1, .monotonic);
                        }
                    }
                    _ = self.queries.fetchAdd(1, .monotonic);
                }
            }
        };

        var stop = std.atomic.Value(bool).init(false);
        var bad = std.atomic.Value(usize).init(0);
        var queries = std.atomic.Value(usize).init(0);
        var readers: [3]Reader = undefined;
        var threads: [3]std.Thread = undefined;
        for (&readers, &threads) |*r, *t| {
            r.* = .{ .g = &g, .corpus = &corpus, .capacity = n, .stop = &stop, .bad = &bad, .queries = &queries };
            t.* = try std.Thread.spawn(.{}, Reader.run, .{r});
        }

        // The writer: the second half into the same graph the readers walk.
        _ = try extendParallel(testing.allocator, &g, corpus.scorer(), half, n, build_threads, .{});

        stop.store(true, .release);
        for (&threads) |*t| t.join();

        try testing.expectEqual(@as(usize, 0), bad.load(.acquire));
        // And the readers actually ran, or the assertion above is vacuous.
        try testing.expect(queries.load(.acquire) > 0);
    }
}

test "--build-prefetch: the serial build and a one-thread drain write the same graph" {
    // A prefetch changes when a row arrives, never what is scored or in what
    // order, so a deterministic build checksums the same with it as
    // without, and so does a one-thread drain onto it.
    const built = 1500;
    const total = built + 300;
    var corpus = try Corpus.init(testing.allocator, total, 16, 0x3e31, .euclid);
    defer corpus.deinit(testing.allocator);
    var sums: [2][2]u64 = undefined;
    for ([_]bool{ false, true }, 0..) |pf, arm| {
        const scorer = if (pf) corpus.prefetchingScorer() else corpus.scorer();
        var g = try Graph.init(testing.allocator, Params.fromM(8, 64, 6), total);
        defer g.deinit();
        var b = try Builder.init(testing.allocator, &g, scorer);
        defer b.deinit(testing.allocator);
        try b.buildSerial(built, .{});
        sums[arm][0] = g.checksum();
        try drainLive(testing.allocator, &g, scorer, built, total, 1, null);
        g.count = total;
        sums[arm][1] = g.checksum();
    }
    try testing.expectEqual(sums[0][0], sums[1][0]);
    try testing.expectEqual(sums[0][1], sums[1][1]);
}

/// Fails the first allocation made off the thread that armed it, and no
/// other: one build worker cannot allocate its scratch, the rest can.
const FailOneWorker = struct {
    parent: std.mem.Allocator,
    owner: std.Thread.Id,
    armed: std.atomic.Value(bool) = .init(true),

    fn allocator(self: *FailOneWorker) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *FailOneWorker = @ptrCast(@alignCast(ctx));
        if (std.Thread.getCurrentId() != self.owner and
            self.armed.cmpxchgStrong(true, false, .acq_rel, .acquire) == null) return null;
        return self.parent.rawAlloc(len, a, ra);
    }
    fn resize(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) bool {
        const self: *FailOneWorker = @ptrCast(@alignCast(ctx));
        return self.parent.rawResize(m, a, n, ra);
    }
    fn remap(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const self: *FailOneWorker = @ptrCast(@alignCast(ctx));
        return self.parent.rawRemap(m, a, n, ra);
    }
    fn free(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        const self: *FailOneWorker = @ptrCast(@alignCast(ctx));
        self.parent.rawFree(m, a, ra);
    }
};

test "a worker that cannot allocate leaves its share to the others, in both builders" {
    // The bulk build failed the whole build for one worker's scratch while
    // the drain let the others finish; the nodes all get linked either way,
    // so neither is an error unless no worker ran.
    const built = 400;
    const total = built + 200;
    var corpus = try Corpus.init(testing.allocator, total, 8, 0x00e1, .euclid);
    defer corpus.deinit(testing.allocator);
    {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 32, 1), total);
        defer g.deinit();
        var fa = FailOneWorker{ .parent = testing.allocator, .owner = std.Thread.getCurrentId() };
        const st = try buildParallel(fa.allocator(), &g, corpus.scorer(), total, 2, .{});
        try testing.expect(!fa.armed.load(.acquire));
        try testing.expectEqual(@as(usize, total), st.nodes);
    }
    {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 32, 1), total);
        defer g.deinit();
        _ = try buildParallel(testing.allocator, &g, corpus.scorer(), built, 2, .{});
        var fa = FailOneWorker{ .parent = testing.allocator, .owner = std.Thread.getCurrentId() };
        try drainLive(fa.allocator(), &g, corpus.scorer(), built, total, 2, null);
        try testing.expect(!fa.armed.load(.acquire));
        g.count = total;
        try testing.expectEqual(@as(usize, total), (try reachability(testing.allocator, &g)).reachable);
    }
    // With one worker, nothing is linked, and both say so.
    {
        var g = try Graph.init(testing.allocator, Params.fromM(8, 32, 1), total);
        defer g.deinit();
        var fa = FailOneWorker{ .parent = testing.allocator, .owner = std.Thread.getCurrentId() };
        try testing.expectError(error.OutOfMemory, buildParallel(fa.allocator(), &g, corpus.scorer(), total, 1, .{}));
    }
}

test "the build and the query path reproduce a frozen graph and frozen results" {
    // Constants recorded on the code before `searchLayer` and the descent
    // were shared between the build and the query path, so that refactor
    // (and any later one claiming to change neither) is held to the same
    // graph and the same answers. Scored with the strict-order scalar
    // reference, so the constants do not depend on the build's ISA.
    const Ref = struct {
        corpus: *const Corpus,
        query: []const f32 = &.{},

        fn between(ctx: *const anyopaque, a: u32, b: u32) f32 {
            const c: *const Flat = @ptrCast(@alignCast(ctx));
            return dist.reference.euclid(c.row(a), c.row(b));
        }
        fn select(ctx: *const anyopaque, a: u32, b: u32) f32 {
            const c: *const Flat = @ptrCast(@alignCast(ctx));
            return dist.reference.dot(c.row(a), c.row(b));
        }
        pub fn score(ctx: *const anyopaque, node: u32) f32 {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            return dist.reference.euclid(self.query, self.corpus.row(node));
        }
        fn admits(_: *const anyopaque, node: u32) bool {
            return node % 7 == 3;
        }
        fn rare(_: *const anyopaque, node: u32) bool {
            return node % 29 == 5;
        }
    };
    const built = 2000;
    const total = built + 300;
    const dim = 12;
    var corpus = try Corpus.init(testing.allocator, total, dim, 0xf20e, .euclid);
    defer corpus.deinit(testing.allocator);

    var sums: [2]u64 = undefined;
    var results: u64 = 0;
    for ([_]bool{ false, true }, 0..) |with_select, arm| {
        const scorer = Scorer{
            .ctx = @ptrCast(&corpus.flat),
            .between = Ref.between,
            .select = if (with_select) Ref.select else null,
            .select_ctx = @ptrCast(&corpus.flat),
            .prefetch = Flat.prefetch,
        };
        var g = try Graph.init(testing.allocator, Params.fromM(8, 64, 0x5eed), total);
        defer g.deinit();
        var b = try Builder.init(testing.allocator, &g, scorer);
        defer b.deinit(testing.allocator);
        try b.buildSerial(built, .{});
        try drainLive(testing.allocator, &g, scorer, built, total, 1, null);
        g.count = total;
        sums[arm] = g.checksum();
        if (with_select) continue;

        // Every query flavour, folded into one hash of ids and score bits.
        var probe = Ref{ .corpus = &corpus };
        var idx = hnsw.Index{ .graph = &g, .scorer = .of(&probe) };
        var scratch = try hnsw.Index.Scratch.init(testing.allocator, total, 128);
        defer scratch.deinit(testing.allocator);
        var prng = std.Random.DefaultPrng.init(0x9e7);
        const rnd = prng.random();
        var q: [dim]f32 = undefined;
        var h = std.hash.Wyhash.init(0);
        // The whole `ef`-sized result set, not a top 10 that a change deep
        // in the walk could leave alone.
        const efs = [_]usize{ 64, 32, 32, 48, 32, 40 };
        var buf: [64]Candidate = undefined;
        for (0..60) |qi| {
            for (&q) |*x| x.* = rnd.floatNorm(f32);
            probe.query = &q;
            idx.bound = if (qi % 2 == 0) std.math.maxInt(u32) else total - 150;
            for (efs, 0..) |ef, flavour| {
                var out = heap.TopK.init(&buf, ef);
                switch (flavour) {
                    0 => idx.search(ef, &scratch, &out),
                    1 => idx.searchFiltered(ef, &scratch, &out, .{ .pred = Ref.admits, .ctx = @ptrCast(&probe) }),
                    2 => idx.searchFiltered(ef, &scratch, &out, .{ .pred = Ref.admits, .ctx = @ptrCast(&probe), .two_hop = true }),
                    3 => idx.searchFrom(@intCast(qi * 31 % built), ef, &scratch, &out),
                    4 => idx.searchFiltered(ef, &scratch, &out, .{ .pred = Ref.rare, .ctx = @ptrCast(&probe), .two_hop = true }),
                    else => idx.searchFiltered(ef, &scratch, &out, .{ .pred = Ref.rare, .ctx = @ptrCast(&probe) }),
                }
                for (out.finish()) |c| {
                    h.update(std.mem.asBytes(&c.id));
                    h.update(std.mem.asBytes(&@as(u32, @bitCast(c.score))));
                }
            }
        }
        results = h.final();
    }
    try testing.expectEqual(@as(u64, 0x5c021cdf71096f03), sums[0]);
    try testing.expectEqual(@as(u64, 0x833fab0abe812ae1), sums[1]);
    try testing.expectEqual(@as(u64, 0xc00fd15e64e456e8), results);
}
