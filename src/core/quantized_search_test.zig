const std = @import("std");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const quant_mod = @import("../quant/quant.zig");
const quantized = @import("quantized.zig");
const tu = @import("../testing_util.zig");
const collection = @import("collection.zig");
const Collection = collection.Collection;
const bruteForce = collection.bruteForce;
const buildIndex = collection.buildIndex;
const makeCollection = collection.makeCollection;
const search = collection.search;
const subject = @import("quantized_search.zig");
const QuantParams = subject.QuantParams;
const RescorePrefetch = subject.RescorePrefetch;
const Scratch = subject.Scratch;
const searchQuantized = subject.searchQuantized;
const Candidate = heap.Candidate;
const testing = std.testing;

test "the quantized scorer gives the traversal a prefetch" {
    // Without one, `hnsw.Scorer.of` leaves `prefetch` null and every quantized
    // traversal takes each neighbour's codes as a demand miss: sift1m W6 read
    // 3.2x the demand DRAM fills and PQ's W8 ran at 60% of its speed with it.
    var q: quantized.Query = .{ .kernel = .dot };
    const scorer = hnsw.Scorer.of(&q);
    try std.testing.expect(scorer.prefetch != null);
}

/// What the two-stage tests share: `n` random points in a collection of
/// `capacity`, indexed and quantized under `mode`, with scratch for a pool of
/// `pool`. Initialised in place, since the searches borrow its fields.
const TwoStage = struct {
    c: Collection,
    prng: std.Random.DefaultPrng,
    hs: hnsw.Index.Scratch,
    qs: quantized.QueryScratch,

    const Options = struct {
        n: usize,
        capacity: usize,
        pool: usize,
        mode: quant_mod.Mode,
        seed: u64,
    };

    fn init(self: *TwoStage, comptime dim: usize, o: Options) !void {
        self.c = try makeCollection(dim, .dot, o.capacity);
        errdefer self.c.deinit();
        self.prng = std.Random.DefaultPrng.init(o.seed);
        try tu.upsertRandom(&self.c, self.prng.random(), dim, 0, o.n);
        self.c.quant_mode = o.mode;
        try buildIndex(&self.c, .serial, 1);
        self.hs = try hnsw.Index.Scratch.init(testing.allocator, o.capacity, o.pool);
        errdefer self.hs.deinit(testing.allocator);
        self.qs = try quantized.QueryScratch.init(testing.allocator, dim, o.pool);
    }

    fn deinit(self: *TwoStage) void {
        self.qs.deinit(testing.allocator);
        self.hs.deinit(testing.allocator);
        self.c.deinit();
    }

    fn scratch(self: *TwoStage) Scratch {
        return .{ .hnsw = &self.hs, .quant = &self.qs, .alloc = testing.allocator };
    }
};

test "§6.7 two-stage search: quantized traversal plus rescore matches fp32 closely" {
    const dim = 64;
    const n = 1500;
    var f: TwoStage = undefined;
    try f.init(dim, .{ .n = n, .capacity = 2048, .pool = 512, .mode = .scalar, .seed = 0x977 });
    defer f.deinit();
    const c = &f.c;
    const rnd = f.prng.random();

    const k = 10;
    const queries = 60;
    var hits: usize = 0;
    for (0..queries) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var tb: [k]Candidate = undefined;
        var truth = heap.TopK.init(&tb, k);
        bruteForce(c, &q, &truth);
        const t = truth.finish();

        var gb: [128]Candidate = undefined;
        var got = heap.TopK.init(&gb, k);
        try searchQuantized(
            c,
            .{ .query = &q, .ef = 128, .limit = k, .quant = .{ .oversampling = 4.0 } },
            f.scratch(),
            &got,
        );
        hits += tu.countShared(got.finish(), t);
    }
    const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries * k));
    // SQ8 traversal with 4x oversampling and fp32 rescore should land very
    // close to the unquantized result, that is the trade §6.7 is making.
    try testing.expect(recall > 0.9);
}

test "§6.7: every --rescore-prefetch mode returns the same answer" {
    // Stage 2's prefetch changes when a row's loads issue, never which rows
    // are scored or how (findings 74). At d=256 a row is 1 KiB, so `first`
    // asks for one line of it and `whole` for all sixteen.
    const dim = 256;
    const n = 1200;
    var f: TwoStage = undefined;
    try f.init(dim, .{ .n = n, .capacity = 2048, .pool = 512, .mode = .scalar, .seed = 0x1111 });
    defer f.deinit();
    const c = &f.c;
    const rnd = f.prng.random();
    for (0..20) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        var want_buf: [128]Candidate = undefined;
        var want = heap.TopK.init(&want_buf, 10);
        try searchQuantized(c, .{ .query = &q, .ef = 128, .limit = 10 }, f.scratch(), &want);
        const expected = want.finish();
        try testing.expectEqual(@as(usize, 10), expected.len);
        for ([_]RescorePrefetch{ .first, .whole }) |mode| {
            var got_buf: [128]Candidate = undefined;
            var got = heap.TopK.init(&got_buf, 10);
            try searchQuantized(c, .{ .query = &q, .ef = 128, .limit = 10, .quant = .{ .rescore_prefetch = mode } }, f.scratch(), &got);
            try testing.expectEqualSlices(Candidate, expected, got.finish());
        }
    }
}

test "§6.7: with rescore on, a wide `ef` reaches the fp32 answer" {
    // findings 42's property, asserted as the *ceiling* rather than the slope.
    //
    // The slope does not discriminate: `searchFiltered(@max(ef, pool))` widens
    // the walk with `ef` whatever the pool is, so recall@10 climbs under a
    // `limit`-sized pool too. Mutating the sizing to Qdrant's and running the
    // first version of this test left it green at 291 -> 371 hits of 400,
    // against 294 -> 400 unmutated. What separates them is where they *stop*:
    // a pool that grows with `ef` reaches the exact answer, and one fixed at
    // `limit` tops out short of it -- 0.928 in that measurement.
    //
    // So: at a wide `ef` on a small corpus, stage 2 rescores enough of the
    // walk to return the fp32 top-10 exactly. That is the assertion a
    // `limit`-sized pool fails.
    const dim = 64;
    const n = 2000;
    var f: TwoStage = undefined;
    try f.init(dim, .{ .n = n, .capacity = 2560, .pool = 1024, .mode = .scalar, .seed = 0x42f2 });
    defer f.deinit();
    const c = &f.c;
    const rnd = f.prng.random();

    const k = 10;
    const queries = 40;
    const ef = 256;
    var hits: usize = 0;
    for (0..queries) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var tb: [k]Candidate = undefined;
        var truth = heap.TopK.init(&tb, k);
        bruteForce(c, &q, &truth);
        const want = truth.finish();

        // Sized to `ef`: stage 1 builds its heap in this buffer, so anything
        // smaller caps the pool below `ef` and measures the mutation instead
        // of the engine.
        var sb: [ef]Candidate = undefined;
        var got_h = heap.TopK.init(&sb, k);
        try searchQuantized(
            c,
            .{ .query = &q, .ef = ef, .limit = k },
            f.scratch(),
            &got_h,
        );
        hits += tu.countShared(want, got_h.finish());
    }
    // Exact, not "better than the narrow arm". A `limit`-sized pool cannot
    // reach this, which is the whole point of the assertion.
    try testing.expectEqual(queries * k, hits);
}

test "§6.7: with rescore on, oversampling below ef changes nothing" {
    // The invariant the stage-1 sizing buys: stage 2 rescores what the walk
    // scored, so asking for a pool smaller than `ef` cannot make the answer
    // worse. Before that, oversampling 1 rescored 10 of the 128 nodes visited
    // and oversampling 4 rescored 40 of them, and the two disagreed, which at
    // d=1536 was worth ten points of recall@10.
    const dim = 256;
    const n = 1500;
    var f: TwoStage = undefined;
    try f.init(dim, .{ .n = n, .capacity = 2048, .pool = 512, .mode = .scalar, .seed = 0x5c8a });
    defer f.deinit();
    const c = &f.c;
    const rnd = f.prng.random();

    const k = 10;
    const ef = 128;
    for (0..25) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var ab: [ef]Candidate = undefined;
        var none = heap.TopK.init(&ab, k);
        try searchQuantized(
            c,
            .{ .query = &q, .ef = ef, .limit = k, .quant = .{ .oversampling = 1.0 } },
            f.scratch(),
            &none,
        );

        var bb: [ef]Candidate = undefined;
        var over = heap.TopK.init(&bb, k);
        try searchQuantized(
            c,
            .{ .query = &q, .ef = ef, .limit = k, .quant = .{ .oversampling = 4.0 } },
            f.scratch(),
            &over,
        );

        const a = none.finish();
        const b = over.finish();
        try testing.expectEqual(a.len, b.len);
        for (a, b) |x, y| try testing.expectEqual(x.id, y.id);
    }
}

test "§6.7: quantization.ignore falls back to the fp32 path" {
    const dim = 32;
    const n = 400;
    var f: TwoStage = undefined;
    try f.init(dim, .{ .n = n, .capacity = 512, .pool = 256, .mode = .{ .binary = .one }, .seed = 0x1a1a });
    defer f.deinit();
    const c = &f.c;
    const rnd = f.prng.random();

    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var ab: [32]Candidate = undefined;
    var ignored = heap.TopK.init(&ab, 10);
    try searchQuantized(c, .{ .query = &q, .ef = 128, .limit = 10, .quant = .{ .use = .ignore } }, f.scratch(), &ignored);

    var bb: [32]Candidate = undefined;
    var plain = heap.TopK.init(&bb, 10);
    search(c, &q, 128, .approximate, &f.hs, &plain);

    const a = ignored.finish();
    const b = plain.finish();
    try testing.expectEqual(b.len, a.len);
    for (a, b) |x, y| try testing.expectEqual(y.id, x.id);
}

fn oddOnly(_: *const anyopaque, node: u32) bool {
    return node % 2 == 1;
}

/// `searchQuantized` with `filter` against `collection.searchFiltered`: same
/// ids, and only admitted ones.
fn expectFilteredAsFp32(c: *const Collection, q: []const f32, quant: QuantParams, sc: Scratch) !void {
    const filter: hnsw.Index.Filter = .{ .pred = oddOnly, .ctx = c };
    var ab: [32]Candidate = undefined;
    var got = heap.TopK.init(&ab, 10);
    try searchQuantized(c, .{ .query = q, .ef = 128, .limit = 10, .quant = quant, .filter = filter }, sc, &got);
    var bb: [32]Candidate = undefined;
    var want = heap.TopK.init(&bb, 10);
    collection.searchFiltered(c, q, 128, .approximate, sc.hnsw, filter, &want);
    const a = got.finish();
    const b = want.finish();
    try testing.expectEqual(@as(usize, 10), a.len);
    try testing.expectEqual(b.len, a.len);
    for (a, b) |x, y| {
        try testing.expectEqual(y.id, x.id);
        try testing.expect(x.id % 2 == 1);
    }
}

test "§6.7: a quantized search that falls back to fp32 keeps its filter" {
    const dim = 16;
    var f: TwoStage = undefined;
    try f.init(dim, .{ .n = 300, .capacity = 512, .pool = 256, .mode = .scalar, .seed = 0xf17 });
    defer f.deinit();
    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = f.prng.random().floatNorm(f32);
    // A graph, and the store ignored.
    try expectFilteredAsFp32(&f.c, &q, .{ .use = .ignore }, f.scratch());

    // No graph: the exact scan.
    var c = try makeCollection(dim, .dot, 512);
    defer c.deinit();
    try tu.upsertRandom(&c, f.prng.random(), dim, 0, 300);
    try expectFilteredAsFp32(&c, &q, .{}, f.scratch());
}

test "points written after the build are found on the quantized path too" {
    // The W11 fix keeps the graph across writes and scans whatever is past
    // `graph.count`. That scan lived only in `search`, so this exact sequence -
    // build, quantize, write, query - dropped the tail on the quantized path
    // and returned a result set missing the best answer. No §4 workload writes
    // to a quantized collection, so nothing measured it.
    for ([_]quant_mod.Mode{ .scalar, .{ .binary = .one }, .{ .product = .x16 } }) |mode| {
        const dim = 32;
        const indexed = 600;
        var c = try makeCollection(dim, .dot, 1024);
        defer c.deinit();

        var prng = std.Random.DefaultPrng.init(0x7a11);
        const rnd = prng.random();
        for (0..indexed) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.floatNorm(f32) * 0.1;
            _ = try c.upsert(.{ .num = i }, &v);
        }
        c.quant_mode = mode;
        try buildIndex(&c, .serial, 1);

        // A tail well under `rebuild_ratio`, so the collection stays `.ready`
        // and the quantized traversal is still the chosen path.
        for (0..20) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.floatNorm(f32) * 0.1;
            _ = try c.upsert(.{ .num = indexed + i }, &v);
        }
        var target: [dim]f32 = @splat(1.0);
        const answer = try c.upsert(.{ .num = 9999 }, &target);
        collection.invalidateIndex(&c);
        try testing.expectEqual(collection.IndexState.ready, c.index.state.load(.acquire));
        try testing.expectEqual(collection.SearchPath.quantized, collection.choosePath(&c, .approximate, .use));

        var hs = try hnsw.Index.Scratch.init(testing.allocator, 1024, 256);
        defer hs.deinit(testing.allocator);
        var qs = try quantized.QueryScratch.init(testing.allocator, dim, 256);
        defer qs.deinit(testing.allocator);

        // The target is its own nearest neighbour by a wide margin, and it is
        // in the tail, so it must come back first whatever the encoding.
        var gb: [64]Candidate = undefined;
        var got = heap.TopK.init(&gb, 10);
        try searchQuantized(&c, .{ .query = &target, .ef = 64, .limit = 10, .quant = .{} }, .{ .hnsw = &hs, .quant = &qs, .alloc = testing.allocator }, &got);
        const ranked = got.finish();
        try testing.expect(ranked.len > 0);
        try testing.expectEqual(answer, ranked[0].id);

        // And with rescore off: the tail forces it back on rather than merging
        // two scales, so the answer still surfaces.
        var nb: [64]Candidate = undefined;
        var no_rescore = heap.TopK.init(&nb, 10);
        try searchQuantized(&c, .{ .query = &target, .ef = 64, .limit = 10, .quant = .{ .rescore = false } }, .{ .hnsw = &hs, .quant = &qs, .alloc = testing.allocator }, &no_rescore);
        const nr = no_rescore.finish();
        try testing.expect(nr.len > 0);
        try testing.expectEqual(answer, nr[0].id);
    }
}

test "§6.7: the (oversampling, rescore) frontier for binary quantization" {
    // §6.7 asks for "the **combined** curve of (recall, latency) across
    // `(ef, oversampling, rescore-encoding)` rather than tuning stages
    // independently". This is that curve's recall axis, measured rather than
    // assumed, and the numbers are the point.
    //
    // MEASURED on 1200 random normal vectors at d=64, ef=128, recall@10:
    //
    //   oversampling |  no rescore | with fp32 rescore
    //   -------------|-------------|------------------
    //             1x |       0.173 |             0.173
    //             4x |       0.173 |             0.410
    //            16x |       0.173 |             0.768
    //            64x |       0.178 |             1.000
    //
    // Three things follow, all of which matter for how results get reported:
    //
    //  1. **Oversampling without rescore does nothing.** The no-rescore column
    //     is flat. Oversampling widens the candidate set, but if the final
    //     ranking is still by binary score then the same ten codes win however
    //     many were considered. The two knobs are not independent, one is
    //     inert without the other, which is exactly why §6.7 insists on "the
    //     **combined** curve ... rather than tuning stages independently".
    //
    //  2. **Rescore is not polish, it is the entire recall story.** At 64x it
    //     is the difference between 0.18 and 1.00. §5.3 prices the rescore
    //     stage at roughly the cost of the whole traversal for binary; these
    //     numbers say that is a trade worth making, and that a "binary
    //     quantization is Nx faster" claim measured without rescore is
    //     describing a configuration nobody should run.
    //
    //  3. **Binary needs large oversampling on data like this.** §4.1 warns
    //     that isotropic noise is unrepresentative and 1 bit/dim is where that
    //     bites hardest: the sign vector discards magnitude entirely, and in
    //     random high-dimensional data magnitude is most of what separates near
    //     neighbours. Real embeddings compress far better; §4.2's dataset tiers
    //     exist so the headline numbers are not measured here.
    const dim = 64;
    const n = 1200;
    var f: TwoStage = undefined;
    try f.init(dim, .{ .n = n, .capacity = 2048, .pool = 2048, .mode = .{ .binary = .one }, .seed = 0x2b2b });
    defer f.deinit();
    const c = &f.c;
    const rnd = f.prng.random();

    const k = 10;
    const queries = 40;

    // Fixed query set, so every cell of the sweep sees identical work.
    const qbuf = try testing.allocator.alloc(f32, queries * dim);
    defer testing.allocator.free(qbuf);
    for (qbuf) |*x| x.* = rnd.floatNorm(f32);

    var last_with: f64 = -1.0;
    var last_without: f64 = -1.0;
    var best_with: f64 = 0;

    for ([_]f64{ 1.0, 4.0, 16.0, 64.0 }) |ov| {
        var hits_with: usize = 0;
        var hits_without: usize = 0;

        for (0..queries) |qi| {
            const q = qbuf[qi * dim ..][0..dim];

            var tb: [k]Candidate = undefined;
            var truth = heap.TopK.init(&tb, k);
            bruteForce(c, q, &truth);
            const t = truth.finish();

            inline for ([_]bool{ true, false }) |do_rescore| {
                var gb: [1024]Candidate = undefined;
                var got = heap.TopK.init(&gb, k);
                try searchQuantized(
                    c,
                    .{ .query = q, .ef = 128, .limit = k, .quant = .{
                        .rescore = do_rescore,
                        .oversampling = ov,
                    } },
                    f.scratch(),
                    &got,
                );
                const shared = tu.countShared(got.finish(), t);
                if (do_rescore) hits_with += shared else hits_without += shared;
            }
        }

        const with = @as(f64, @floatFromInt(hits_with)) / @as(f64, @floatFromInt(queries * k));
        const without = @as(f64, @floatFromInt(hits_without)) / @as(f64, @floatFromInt(queries * k));

        // §8.6's "quantization dominance": recall is monotonically
        // non-decreasing in oversampling, for both settings.
        try testing.expect(with >= last_with - 1e-9);
        try testing.expect(without >= last_without - 1e-9);
        // Rescore is never worse, and in practice is much better.
        try testing.expect(with >= without);

        last_with = with;
        last_without = without;
        best_with = @max(best_with, with);
    }

    // At the top of the sweep, binary + rescore recovers most of the true
    // top-10, the configuration §6.7 actually recommends.
    try testing.expect(best_with > 0.85);
}

// =========================================================================
// Rebuilds racing writes and reads
// =========================================================================

test "rebuilds racing overwrites and searches never touch a freed store, and end consistent" {
    // Three threads on one quantized collection: one rebuilds in a loop, one
    // overwrites indexed rows in a loop, one runs quantized searches in a
    // loop. Two things used to go wrong here. `noteOverwrite` loaded the
    // store without `SearchGuard` and encoded into it while the build thread
    // swapped and reclaimed it, a write into freed memory (the codes are a
    // large allocation, so the test allocator unmaps them and that write is
    // a fault). And an overwrite that landed after the builder read its row
    // was encoded into the store about to be retired, so the published store
    // described the old vector.
    //
    // The end-state check is what pins the second: once every thread has
    // stopped, every indexed row's codes must equal the encoding of the
    // vector the arena holds now, whichever of build, log-replay or
    // `noteOverwrite` was responsible for writing them.
    const dim = 16;
    const n = 500;
    var c = try makeCollection(dim, .dot, 2048);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5afe);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    c.quant_mode = .scalar;
    try buildIndex(&c, .serial, 1);

    const Shared = struct {
        coll: *Collection,
        stop: std.atomic.Value(bool) = .init(false),
        builds: usize = 0,
        writes: usize = 0,
        searches: usize = 0,
        failed: std.atomic.Value(bool) = .init(false),
    };
    var sh = Shared{ .coll = &c };

    const Builder = struct {
        fn run(s: *Shared) void {
            for (0..25) |_| {
                buildIndex(s.coll, .serial, 1) catch {
                    s.failed.store(true, .release);
                    break;
                };
                s.builds += 1;
            }
            s.stop.store(true, .release);
        }
    };
    const Writer = struct {
        fn run(s: *Shared) void {
            var p = std.Random.DefaultPrng.init(0x11);
            const r = p.random();
            while (!s.stop.load(.acquire)) {
                var v: [dim]f32 = undefined;
                for (&v) |*x| x.* = r.floatNorm(f32);
                _ = s.coll.upsert(.{ .num = r.uintLessThan(usize, n) }, &v) catch {
                    s.failed.store(true, .release);
                    return;
                };
                s.writes += 1;
            }
        }
    };
    const Searcher = struct {
        fn run(s: *Shared) void {
            var hs = hnsw.Index.Scratch.init(testing.allocator, 2048, 128) catch return;
            defer hs.deinit(testing.allocator);
            var qs = quantized.QueryScratch.init(testing.allocator, dim, 128) catch return;
            defer qs.deinit(testing.allocator);
            var p = std.Random.DefaultPrng.init(0x22);
            const r = p.random();
            while (!s.stop.load(.acquire)) {
                var q: [dim]f32 = undefined;
                for (&q) |*x| x.* = r.floatNorm(f32);
                var gb: [64]Candidate = undefined;
                var got = heap.TopK.init(&gb, 10);
                searchQuantized(
                    s.coll,
                    .{ .query = &q, .ef = 64, .limit = 10, .quant = .{ .oversampling = 2.0 } },
                    .{ .hnsw = &hs, .quant = &qs, .alloc = testing.allocator },
                    &got,
                ) catch {
                    s.failed.store(true, .release);
                    return;
                };
                if (got.len != 10) s.failed.store(true, .release);
                s.searches += 1;
            }
        }
    };

    const tb = try std.Thread.spawn(.{}, Builder.run, .{&sh});
    const tw = try std.Thread.spawn(.{}, Writer.run, .{&sh});
    const ts = try std.Thread.spawn(.{}, Searcher.run, .{&sh});
    tb.join();
    tw.join();
    ts.join();

    try testing.expect(!sh.failed.load(.acquire));
    try testing.expectEqual(@as(usize, 25), sh.builds);
    try testing.expect(sh.writes > 0);
    try testing.expect(sh.searches > 0);

    // End state: codes are the codes of what is stored, for every indexed row.
    const store = &c.index.quant.load(.acquire).?.store;
    var widen: [dim]f32 = undefined;
    var want: [dim]u8 = undefined;
    const covered = c.index.graph_count.load(.acquire);
    try testing.expectEqual(@as(usize, n), covered);
    for (0..covered) |off| {
        const row = c.space.readInto(@intCast(off), &widen);
        quant_mod.scalar.encode(store.scalar.params, &want, row);
        try testing.expectEqualSlices(u8, &want, store.scalar.row(@intCast(off)));
    }
    // Nothing is left mid-flight: the log is closed and empty, and whatever
    // was retired under a reader is reclaimable now that none is running.
    try testing.expect(!c.index.overwrite_log.active);
    try testing.expectEqual(@as(usize, 0), c.index.overwrite_log.rows.count());
    _ = collection.reclaimRetired(&c);
    try testing.expectEqual(@as(usize, 0), c.index.retired_quant.items.len);
    try testing.expectEqual(@as(usize, 0), c.index.retired_graphs.items.len);

    // And a search now agrees with the exact scan on the moved points: the
    // published store and graph describe the collection as it is.
    var hs = try hnsw.Index.Scratch.init(testing.allocator, 2048, 128);
    defer hs.deinit(testing.allocator);
    var qs = try quantized.QueryScratch.init(testing.allocator, dim, 128);
    defer qs.deinit(testing.allocator);
    var hits: usize = 0;
    const queries = 40;
    for (0..queries) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        var tbuf: [10]Candidate = undefined;
        var truth = heap.TopK.init(&tbuf, 10);
        bruteForce(&c, &q, &truth);
        // Sized to `ef`, not to `limit`: stage 1 builds its heap in this
        // buffer, so a 64-slot array at `ef` 128 halves the rescore pool and
        // measures something other than what this test is about.
        var gb: [128]Candidate = undefined;
        var got = heap.TopK.init(&gb, 10);
        try searchQuantized(&c, .{ .query = &q, .ef = 128, .limit = 10, .quant = .{ .oversampling = 4.0 } }, .{ .hnsw = &hs, .quant = &qs, .alloc = testing.allocator }, &got);
        hits += tu.countShared(got.finish(), truth.finish());
    }
    const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries * 10));
    try testing.expect(recall > 0.85);
}

// =========================================================================
// Randomised differential test: approximate against exact
// =========================================================================

// The invariants every approximate answer must satisfy against the exact
// scan, on a collection that has been deleted from, overwritten and appended
// to since its build. Ran across seeds, metrics, and fp32 / SQ8.
//
//  1. No tombstoned point is returned.
//  2. The page is full: `min(k, live)` results, however many of the true
//     nearest are deleted.
//  3. A point in the pending tail that is among the exact top-k is in the
//     result: the tail is scanned exhaustively, so this is not a matter of
//     recall.
//  4. Recall against the exact scan is high in aggregate.
test "randomised differential: approximate search against the exact scan under mutation" {
    const k = 10;
    var seed: u64 = 0;
    var total_hits: usize = 0;
    var total_wanted: usize = 0;
    while (seed < 10) : (seed += 1) {
        var prng = std.Random.DefaultPrng.init(0xd1ff_0000 + seed);
        const rnd = prng.random();
        const dim: usize = 16 + 8 * rnd.uintLessThan(usize, 3); // 16, 24, 32
        const n: usize = 300 + rnd.uintLessThan(usize, 500);
        const metric: collection.Metric = ([_]collection.Metric{ .dot, .euclid, .cosine })[rnd.uintLessThan(usize, 3)];
        const mode: quant_mod.Mode = if (seed % 2 == 0) .none else .scalar;

        var c = try collection.Collection.init(testing.allocator, "diff", .{
            .dim = dim,
            .metric = metric,
            .capacity = 1024,
        });
        defer c.deinit();
        var vec: [32]f32 = undefined;
        for (0..n) |i| {
            for (vec[0..dim]) |*x| x.* = rnd.floatNorm(f32);
            _ = try c.upsert(.{ .num = i }, vec[0..dim]);
        }
        c.quant_mode = mode;
        try buildIndex(&c, .serial, 1);

        // Mutate: ~10% deleted, ~5% overwritten in place, a tail under the
        // rebuild ratio appended.
        for (0..n / 10) |_| _ = c.delete(.{ .num = rnd.uintLessThan(usize, n) });
        for (0..n / 20) |_| {
            for (vec[0..dim]) |*x| x.* = rnd.floatNorm(f32);
            _ = try c.upsert(.{ .num = rnd.uintLessThan(usize, n) }, vec[0..dim]);
        }
        const tail = n / 20;
        for (0..tail) |i| {
            for (vec[0..dim]) |*x| x.* = rnd.floatNorm(f32);
            _ = try c.upsert(.{ .num = n + i }, vec[0..dim]);
        }
        try testing.expectEqual(collection.IndexState.ready, c.index.state.load(.acquire));
        const covered: u32 = @intCast(c.index.graph_count.load(.acquire));
        // Either the appended tail is pending (the default), or `-Dlive-insert`
        // put it in the graph and there is no tail. Both are correct states and
        // this test is about the *answers*, which must match the exact scan
        // either way, so it asserts the state it is in rather than one of them.
        try testing.expect(covered == n or covered == n + tail);

        var hs = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
        defer hs.deinit(testing.allocator);
        var qs = try quantized.QueryScratch.init(testing.allocator, dim, 128);
        defer qs.deinit(testing.allocator);

        var scratch: [32]f32 = undefined;
        for (0..20) |_| {
            var raw: [32]f32 = undefined;
            for (raw[0..dim]) |*x| x.* = rnd.floatNorm(f32);
            const q = try c.prepareQuery(&scratch, raw[0..dim]);

            var tb: [k]Candidate = undefined;
            var truth = heap.TopK.init(&tb, k);
            bruteForce(&c, q, &truth);
            const t = truth.finish();

            var gb: [128]Candidate = undefined;
            var got = heap.TopK.init(&gb, k);
            if (mode == .none) {
                search(&c, q, 128, .approximate, &hs, &got);
            } else {
                try searchQuantized(&c, .{ .query = q, .ef = 128, .limit = k, .quant = .{ .oversampling = 4.0 } }, .{ .hnsw = &hs, .quant = &qs, .alloc = testing.allocator }, &got);
            }
            const g = got.finish();

            // 1, 2.
            try testing.expectEqual(@min(k, c.count()), g.len);
            for (g) |cand| try testing.expect(!c.deleted.isSet(cand.id));
            // 3, 4.
            for (t) |tc| {
                var found = false;
                for (g) |gc| {
                    if (gc.id == tc.id) {
                        found = true;
                        break;
                    }
                }
                if (found) total_hits += 1;
                if (tc.id >= covered) try testing.expect(found);
            }
            total_wanted += t.len;
        }
    }
    const recall = @as(f64, @floatFromInt(total_hits)) / @as(f64, @floatFromInt(total_wanted));
    try testing.expect(recall > 0.9);
}
