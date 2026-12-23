const std = @import("std");
const dist = @import("../dist/dist.zig");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const build_options = @import("build_options");
const quantized = @import("quantized.zig");
const quant_mod = @import("../quant/quant.zig");
const payload_mod = @import("payload.zig");
const multi_mod = @import("multivector.zig");
const tu = @import("../testing_util.zig");
const collection = @import("collection.zig");
const monotonicNs = collection.monotonicNs;
const Probe = collection.Probe;
const reclaimRetired = collection.reclaimRetired;
const buildIndex = collection.buildIndex;
const invalidateIndex = collection.invalidateIndex;
const searchSelected = collection.searchSelected;
const bruteForce = collection.bruteForce;
const max_converted_dim = collection.max_converted_dim;
const Metric = collection.Metric;
const ExternalId = collection.ExternalId;
const Candidate = collection.Candidate;
const Status = collection.Status;
const IndexState = collection.IndexState;
const Error = collection.Error;
const Collection = collection.Collection;
const SearchGuard = collection.SearchGuard;
const publishedGraph = collection.publishedGraph;
const rebuild_ratio = collection.rebuild_ratio;
const needsRebuild = collection.needsRebuild;
const scanPendingTail = collection.scanPendingTail;
const search = collection.search;
const searchFiltered = collection.searchFiltered;
const makeCollection = collection.makeCollection;
const makeCollectionDt = collection.makeCollectionDt;
const testing = std.testing;
const wire = @import("../wire.zig");

test "a rejected payload allocation leaves dense and sparse vectors intact" {
    var c = try Collection.init(testing.allocator, "mixed", .{ .dim = 2, .metric = .dot, .capacity = 2, .sparse_name = "s" });
    defer c.deinit();
    const id: ExternalId = .{ .num = 7 };
    var old = [_]f32{ 1, 2 };
    var new = [_]f32{ 3, 4 };
    const off = try c.put(id, .{ .dense = &old }, .{ .indices = &.{1}, .values = &.{2} }, &.{}, 0);
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    {
        const original = c.alloc;
        defer c.alloc = original;
        c.alloc = failing.allocator();
        try testing.expectError(error.OutOfMemory, c.put(id, .{ .dense = &new }, .{ .indices = &.{3}, .values = &.{4} }, &.{ 0x1a, 3, 10, 1, 'a' }, 3));
    }
    try testing.expectEqualSlices(f32, &old, c.space.row(off)[0..2]);
    try testing.expectEqual(1, c.sparse.?.vectors[off][0].dim);
    _ = try c.put(id, .{ .dense = &new }, .{ .indices = &.{}, .values = &.{} }, &.{}, 0);
    try testing.expectEqual(0, c.sparse.?.holders);
}

test "an overwrite with a payload the store refuses changes neither the row nor its payload" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    // `{ "a": "x" }` as one wire map entry at field 3.
    var ebuf: [64]u8 = undefined;
    var w = wire.Writer.init(&ebuf);
    const entry = try w.beginNested(3, 2);
    try w.writeStringField(1, "a");
    const val = try w.beginNested(2, 2);
    try w.writeStringField(payload_mod.value_string, "x");
    try w.endNested(val);
    try w.endNested(entry);
    var v = [_]f32{ 1, 2, 3, 4 };
    const off = try c.upsertWithPayload(.{ .num = 7 }, &v, w.written(), 3);
    const blob_before = try testing.allocator.dupe(u8, c.payload.get(off));
    defer testing.allocator.free(blob_before);
    const ver_before = c.versions.rows[off].load(.monotonic);

    // A field-3 entry that claims five bytes and has none.
    const malformed = [_]u8{ 0x1a, 0x05 };
    // One entry past `max_blob`.
    const big = try testing.allocator.alloc(u8, payload_mod.max_blob + 8);
    defer testing.allocator.free(big);
    @memset(big, 0);
    var hw = wire.Writer.init(big);
    try hw.tag(3, .length_delimited);
    try hw.varint(payload_mod.max_blob);
    const oversized = big[0 .. hw.pos + payload_mod.max_blob];

    for ([_][]const u8{ &malformed, oversized }) |bad| {
        var nv = [_]f32{ 9, 9, 9, 9 };
        try testing.expectError(Error.PayloadRejected, c.upsertWithPayload(.{ .num = 7 }, &nv, bad, 3));
        try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, c.space.row(off)[0..4]);
        try testing.expectEqualSlices(u8, blob_before, c.payload.get(off));
        try testing.expectEqual(ver_before, c.versions.rows[off].load(.monotonic));
        try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));
    }
}

test "dimension mismatch is refused" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    var wrong = [_]f32{ 1, 2, 3 };
    try testing.expectError(Error.DimensionMismatch, c.upsert(.{ .num = 0 }, &wrong));
}

test "§8.3 cosine: ingest normalises and the short-circuit is counted" {
    var c = try makeCollection(4, .cosine, 16);
    defer c.deinit();

    var unnormalised = [_]f32{ 3, 4, 0, 0 }; // length 5
    _ = try c.upsert(.{ .num = 1 }, &unnormalised);
    try testing.expectEqual(@as(usize, 1), c.normalized_count);
    try testing.expectEqual(@as(usize, 0), c.short_circuited_count);
    const stored = c.space.row(0);
    try testing.expectApproxEqAbs(@as(f32, 0.6), stored[0], 1e-6);

    // Already unit: stored untouched, and counted separately so the
    // conformance harness can compare the population against Qdrant's.
    var already = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 2 }, &already);
    try testing.expectEqual(@as(usize, 1), c.normalized_count);
    try testing.expectEqual(@as(usize, 1), c.short_circuited_count);
}

test "non-cosine metrics store the vector verbatim" {
    for ([_]Metric{ .dot, .euclid, .manhattan }) |m| {
        var c = try makeCollection(4, m, 8);
        defer c.deinit();
        var v = [_]f32{ 3, 4, 0, 0 };
        _ = try c.upsert(.{ .num = 1 }, &v);
        const stored = c.space.row(0);
        try testing.expectEqual(@as(f32, 3), stored[0]);
        try testing.expectEqual(@as(f32, 4), stored[1]);
        try testing.expectEqual(@as(usize, 0), c.normalized_count);
    }
}

test "prepareQuery preprocesses exactly like ingest" {
    var c = try makeCollection(4, .cosine, 8);
    defer c.deinit();

    var stored = [_]f32{ 3, 4, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &stored);

    var scratch: [4]f32 = undefined;
    const q = try c.prepareQuery(&scratch, &[_]f32{ 3, 4, 0, 0 });
    // Query and stored vector went through the same funnel, so the self-score
    // is 1. If only one side were normalised it would be 5.
    const score = dist.similarity(c.config.metric.kernel(), q, c.space.row(0));
    try testing.expectApproxEqAbs(@as(f32, 1.0), score, 1e-6);
}

test "deleted points are skipped by search but keep their offsets" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    for (0..5) |i| {
        var v = [_]f32{ @floatFromInt(i + 1), 0, 0, 0 };
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try testing.expect(c.delete(.{ .num = 4 })); // the best match for [1,0,0,0]
    try testing.expect(!c.delete(.{ .num = 4 })); // idempotent
    try testing.expect(!c.delete(.{ .num = 99 })); // unknown
    try testing.expectEqual(@as(usize, 4), c.count());

    var top_storage: [3]Candidate = undefined;
    var top = heap.TopK.init(&top_storage, 3);
    bruteForce(&c, &[_]f32{ 1, 0, 0, 0 }, &top);
    const got = top.finish();
    for (got) |g| try testing.expect(g.id != 4);
    // §3: tombstone only, no compaction, offset 3 is still point 3.
    try testing.expectEqual(@as(u32, 3), got[0].id);
}

test "re-upserting a deleted point resurrects it" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expect(c.delete(.{ .num = 1 }));
    try testing.expectEqual(@as(usize, 0), c.count());

    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expectEqual(@as(usize, 1), c.count());
    try testing.expect(!c.deleted.isSet(0));
}

test "capacity is enforced" {
    var c = try makeCollection(4, .dot, 2);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 0 }, &v);
    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expectError(Error.CapacityExceeded, c.upsert(.{ .num = 2 }, &v));
    // But updating an existing point still works at full capacity (§2 --max-id).
    _ = try c.upsert(.{ .num = 1 }, &v);
}

test "a multivector overwrite the store refuses leaves the point as it was" {
    const dim = 8;
    var c = try Collection.init(testing.allocator, "test", .{ .dim = dim, .metric = .euclid, .capacity = 4, .multivector = true });
    defer c.deinit();
    var flat: [2 * dim]f32 = @splat(1);
    _ = try c.put(.{ .num = 0 }, .{ .multi = &flat }, null, &.{}, 0);
    const too_many = try testing.allocator.alloc(f32, (c.multi.?.maxCount() + 1) * dim);
    defer testing.allocator.free(too_many);
    @memset(too_many, 2);
    try testing.expectError(Error.MultivectorTooLarge, c.put(.{ .num = 0 }, .{ .multi = too_many }, null, &.{}, 0));
    try testing.expectEqualSlices(f32, &flat, c.multi.?.get(0));
    try testing.expectEqualSlices(f32, flat[0..dim], c.space.row(0));
}

test "a multivector collection builds and searches its graph by MaxSim" {
    const dim = 8;
    const n = 1500;
    const per_point = 4;
    const per_query = 3;
    var prng = std.Random.DefaultPrng.init(0x3a51);
    const rnd = prng.random();
    var c = try Collection.init(testing.allocator, "test", .{ .dim = dim, .metric = .cosine, .capacity = n, .multivector = true });
    defer c.deinit();
    var flat: [per_point * dim]f32 = undefined;
    for (0..n) |i| {
        for (&flat) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.put(.{ .num = i }, .{ .multi = &flat }, null, &.{}, 0);
    }
    // Each sub-vector was normalised, the arena row is the first of them.
    const stored = c.multi.?.get(7);
    try testing.expectEqual(@as(usize, per_point * dim), stored.len);
    try testing.expectApproxEqAbs(@as(f32, 1), dist.similarity(.dot, stored[dim .. 2 * dim], stored[dim .. 2 * dim]), 1e-5);
    try testing.expectEqualSlices(f32, stored[0..dim], c.space.row(7));
    // A ragged set is refused, a dense vector is a set of one.
    try testing.expectError(Error.DimensionMismatch, c.put(.{ .num = n }, .{ .multi = flat[0 .. dim + 1] }, null, &.{}, 0));
    try buildIndex(&c, .parallel, 2);
    try testing.expect(publishedGraph(&c) != null);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 64);
    defer scratch.deinit(testing.allocator);
    var hits: usize = 0;
    const queries = 20;
    var qraw: [per_query * dim]f32 = undefined;
    var qbuf: [per_query * dim]f32 = undefined;
    for (0..queries) |_| {
        for (&qraw) |*x| x.* = rnd.floatNorm(f32);
        const q = try c.prepareQuery(&qbuf, &qraw);
        var got_store: [10]Candidate = undefined;
        var got = heap.TopK.init(&got_store, 10);
        searchFiltered(&c, q, 64, .approximate, &scratch, null, &got);
        var truth_store: [10]Candidate = undefined;
        var truth = heap.TopK.init(&truth_store, 10);
        searchFiltered(&c, q, 64, .exact, null, null, &truth);
        const found = got.finish();
        const want = truth.finish();
        // The exact scan's best is the MaxSim of the query against its set.
        try testing.expectApproxEqAbs(multi_mod.maxSimFlat(.dot, dim, q, c.multi.?.get(want[0].id)), want[0].score, 1e-5);
        for (want) |w| for (found) |f| {
            if (f.id == w.id) hits += 1;
        };
    }
    try testing.expect(hits * 100 >= queries * 10 * 90);
}

test "exact:true bypasses the graph even when one exists" {
    // §6.5: the exact path is the recall ground truth, so it must never
    // silently use the approximate index.
    var c = try makeCollection(8, .dot, 512);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x1234);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 200);
    try buildIndex(&c, .serial, 1);

    var q: [8]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var eb: [10]Candidate = undefined;
    var exact_out = heap.TopK.init(&eb, 10);
    search(&c, &q, 64, .exact, null, &exact_out);

    var bb: [10]Candidate = undefined;
    var brute = heap.TopK.init(&bb, 10);
    bruteForce(&c, &q, &brute);

    const e = exact_out.finish();
    const b = brute.finish();
    try testing.expectEqual(b.len, e.len);
    for (e, b) |x, y| try testing.expectEqual(y.id, x.id);
}

test "deleted points are filtered from graph results without disconnecting it" {
    var c = try makeCollection(8, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x777);
    const rnd = prng.random();
    const n = 400;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .serial, 1);

    // Delete a quarter of the points.
    for (0..n / 4) |i| _ = c.delete(.{ .num = i * 4 });

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);

    var q: [8]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);
    var gb: [20]Candidate = undefined;
    var got = heap.TopK.init(&gb, 20);
    search(&c, &q, 128, .approximate, &scratch, &got);

    for (got.items[0..got.len]) |cand| {
        try testing.expect(!c.deleted.isSet(cand.id));
    }
    // The graph is still navigable: we still get results back.
    try testing.expect(got.len > 0);
}

test "a write keeps the graph and the pending tail is searched exhaustively" {
    // Pins the flag-off state machine: a write keeps the graph, the tail is
    // scanned, and the graph is dropped once the tail is worth rebuilding for.
    // `-Dlive-insert` deliberately removes the tail, so there is nothing here
    // to observe and the behaviour it would assert is the other arm's.
    if (build_options.live_insert) return error.SkipZigTest;
    // The old contract dropped the graph on any upsert, so one new point sent
    // every subsequent query through a brute force of the whole collection.
    // W11 measured that at 121 qps against 1,645 for an engine that indexes
    // incrementally. The graph is still correct for the points it covers.
    var c = try makeCollection(4, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rnd = prng.random();

    const indexed = 800;
    try tu.upsertRandom(&c, rnd, 4, 0, indexed);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));

    // A handful of new points: well under `rebuild_ratio`, so the graph stays.
    var target: [4]f32 = .{ 9, 9, 9, 9 };
    try tu.upsertRandom(&c, rnd, 4, indexed, 20);
    // The last point is the exact answer to `target`, and it is in the tail.
    const answer = try c.upsert(.{ .num = 9999 }, &target);

    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    try testing.expect(!needsRebuild(&c));
    // Green, with `graph_count < count()`: the tail is served exhaustively
    // so every answer is complete, which is what Qdrant reports for a small
    // unindexed segment and what bfb's `wait_index` loop needs to see. It was
    // Yellow, and since a tail this size never triggers a rebuild it stayed
    // Yellow forever, so any write after the first build wedged the poll.
    try testing.expectEqual(Status.green, c.status());
    try testing.expect(c.index.graph_count.load(.acquire) < c.count());

    // And the tail is found: exhaustive on the tail means recall is unaffected
    // by a point being outside the graph.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 128);
    defer scratch.deinit(testing.allocator);
    var gb: [8]Candidate = undefined;
    var got = heap.TopK.init(&gb, 5);
    search(&c, &target, 64, .approximate, &scratch, &got);
    // `finish` sorts best-first; `items[0]` before that is the heap root, which
    // for a keep-top-k heap is the *worst* of the k.
    const ranked = got.finish();
    try testing.expect(ranked.len > 0);
    try testing.expectEqual(answer, ranked[0].id);
}

test "a two-hop filtered walk returns only admitted, live points and keeps recall" {
    // ACORN-1 against the exact answer over the same bits, at two
    // selectivities, with tombstones among the admitted points: rejected
    // nodes are hopped through rather than scored, so a result the filter or
    // a tombstone rejects would mean the hop leaked one into the heap.
    const dim = 32;
    const n = 4000;
    var c = try makeCollection(dim, .euclid, n);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xac0e1);
    const rnd = prng.random();
    var v: [dim]f32 = undefined;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try buildIndex(&c, .serial, 1);
    for (0..n) |i| if (i % 97 == 0) {
        _ = c.delete(.{ .num = i });
    };

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 256);
    defer scratch.deinit(testing.allocator);
    var bits: [(n + 63) / 64]u64 = @splat(0);
    for ([_]u32{ 10, 50 }) |every| {
        @memset(&bits, 0);
        for (0..n) |i| if (rnd.uintLessThan(u32, every) == 0) {
            bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
        };
        const bctx = payload_mod.BitsCtx{ .bits = &bits, .bound = n };
        const k = 10;
        const queries = 60;
        var hits: usize = 0;
        var total: usize = 0;
        for (0..queries) |_| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            var tb: [k]Candidate = undefined;
            var truth = heap.TopK.init(&tb, k);
            searchSelected(&c, &v, &bits, n, &truth);
            const t = truth.finish();

            var gb: [k]Candidate = undefined;
            var got = heap.TopK.init(&gb, k);
            searchFiltered(&c, &v, 128, .approximate, &scratch, .{
                .pred = payload_mod.BitsCtx.pred,
                .ctx = &bctx,
                .two_hop = true,
            }, &got);
            const g = got.finish();
            try testing.expectEqual(t.len, g.len);
            for (g) |gc| {
                try testing.expect(payload_mod.testBit(&bits, gc.id));
                try testing.expect(!c.deleted.isSet(gc.id));
                for (t) |tc| {
                    if (tc.id == gc.id) {
                        hits += 1;
                        break;
                    }
                }
            }
            total += t.len;
        }
        const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total));
        try testing.expect(recall >= 0.9);
    }
}

test "a two-hop walk never returns a short list while enough admitted points exist" {
    // findings 55, laion 1111: W16's `similarity > x` ranges, which the
    // planner walks two-hop from 1/m0 of the collection up, came back with
    // fewer than 10 hits at ef 32. laion's `similarity` follows the image, so
    // the admitted set sits in one part of the space; here it is `v[0]` plus
    // noise over a threshold, from 33% of the points to fewer than `limit`.
    // Before the plain-walk retry (`hnsw.Index.searchFiltered`) up to half
    // of these queries came back empty.
    const dim = 8;
    const n = 8000;
    const limit = 10;
    var c = try makeCollection(dim, .euclid, n);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5107);
    const rnd = prng.random();
    const sims = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(sims);
    var v: [dim]f32 = undefined;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        sims[i] = v[0] + 0.5 * rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try buildIndex(&c, .parallel, 4);
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 256);
    defer scratch.deinit(testing.allocator);
    var bits: [(n + 63) / 64]u64 = undefined;
    for (0..40) |_| {
        // A threshold from the bulk to past the tail's last few points.
        const t = 0.5 + 3.0 * rnd.float(f32);
        @memset(&bits, 0);
        var admitted: usize = 0;
        for (sims, 0..) |s, i| if (s > t) {
            bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
            admitted += 1;
        };
        const bctx = payload_mod.BitsCtx{ .bits = &bits, .bound = n };
        const efs = [_]usize{ 32, 64, 128, 256 };
        const ef = efs[rnd.uintLessThan(usize, efs.len)];
        for (0..10) |_| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            var gb: [limit]Candidate = undefined;
            var got = heap.TopK.init(&gb, limit);
            searchFiltered(&c, &v, ef, .approximate, &scratch, .{
                .pred = payload_mod.BitsCtx.pred,
                .ctx = &bctx,
                .two_hop = true,
            }, &got);
            const g = got.finish();
            try testing.expectEqual(@min(limit, admitted), g.len);
            for (g) |gc| try testing.expect(payload_mod.testBit(&bits, gc.id));
        }
    }
}

test "concurrent upserts do not lose points or cross-wire ids" {
    // The worker pool (§6.1) runs `handler` on N threads pulling from one
    // shared queue, so nothing serialises two Upsert RPCs to the same
    // collection. Without `write_lock` this test loses points reliably: both
    // threads read the same `id_space.next`, both write the same row, and an
    // external id resolves to a stranger's vector.
    var c = try makeCollection(4, .dot, 4096);
    defer c.deinit();

    const threads = 4;
    const per = 500;
    const Worker = struct {
        fn run(coll: *Collection, base: usize) void {
            for (0..per) |i| {
                const id = base * per + i;
                // Each id gets a vector that encodes it, so a crossed mapping
                // is detectable rather than merely suspected.
                var v = [_]f32{ @floatFromInt(id), 1, 2, 3 };
                _ = coll.upsert(.{ .num = id }, &v) catch unreachable;
            }
        }
    };
    var handles: [threads]std.Thread = undefined;
    for (&handles, 0..) |*h, t| h.* = try std.Thread.spawn(.{}, Worker.run, .{ &c, t });
    for (handles) |h| h.join();

    try testing.expectEqual(@as(usize, threads * per), c.count());

    // Every id resolves, and resolves to *its own* vector.
    for (0..threads * per) |id| {
        const off = c.id_space.lookup(.{ .num = id }) orelse return error.PointLost;
        const row = c.space.row(off);
        try testing.expectEqual(@as(f32, @floatFromInt(id)), row[0]);
    }
}

test "the graph path returns a full page even with heavy tombstoning" {
    // Filtering tombstones *after* truncating to k returns short lists, so the
    // graph path and the exact path disagreed on result count, not just on
    // order. A client paging results sees a partial page and stops early.
    var c = try makeCollection(8, .euclid, 2048);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xd00d);
    const rnd = prng.random();
    const n = 1000;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .serial, 1);

    // 30% tombstones: enough that a k=10 query previously came back with ~7.
    for (0..n) |i| {
        if (i % 10 < 3) _ = c.delete(.{ .num = i });
    }

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 512);
    defer scratch.deinit(testing.allocator);

    const k = 10;
    for (0..25) |_| {
        var q: [8]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var gb: [64]Candidate = undefined;
        var got = heap.TopK.init(&gb, k);
        search(&c, &q, 64, .approximate, &scratch, &got);

        try testing.expectEqual(@as(usize, k), got.len);
        for (got.items[0..got.len]) |cand| try testing.expect(!c.deleted.isSet(cand.id));
    }
}

// =========================================================================
// Storage datatypes (§5.4's working-set argument, as an element width)
// =========================================================================

test "uint8 storage keeps qdrant's saturating cast, all the way through ingest" {
    // The conversion is unit-tested in `dist/datatype.zig` against qdrant's own
    // pinned vector; this is the same values arriving through `upsert`, which
    // is where a client actually meets them.
    var c = try makeCollectionDt(6, .dot, .uint8, 4);
    defer c.deinit();

    var v = [_]f32{ -10.0, 1.0, 2.0, 3.0, 255.0, 300.0 };
    const off = try c.upsert(.{ .num = 1 }, &v);
    try testing.expectEqualSlices(u8, &[_]u8{ 0, 1, 2, 3, 255, 255 }, c.space.rowU8(off));

    // And a client that reads it back gets the clamped values, not the ones it
    // sent. Silent, and Qdrant's behaviour, which is why it is pinned here.
    var widened: [6]f32 = undefined;
    try testing.expectEqualSlices(
        f32,
        &[_]f32{ 0, 1, 2, 3, 255, 255 },
        c.space.readInto(off, &widened),
    );
}

test "§8.3's ingest normalisation follows the storage type, not the metric alone" {
    const v = [_]f32{ 3, 4, 0, 0 };

    // fp32 cosine normalises at ingest, so the stored row is a unit vector and
    // the search path is a plain dot product.
    var f = try makeCollectionDt(4, .cosine, .float32, 4);
    defer f.deinit();
    var a = v;
    const off = try f.upsert(.{ .num = 1 }, &a);
    try testing.expectEqual(@as(usize, 1), f.normalized_count);
    try testing.expectApproxEqAbs(@as(f32, 0.6), f.space.row(off)[0], 1e-6);

    // uint8 cosine does not, and cannot: 0.6 would truncate to 0. Qdrant's
    // byte cosine preprocesses with the identity and divides by the norms at
    // query time instead, and this matches it.
    var b = try makeCollectionDt(4, .cosine, .uint8, 4);
    defer b.deinit();
    var bv = v;
    const boff = try b.upsert(.{ .num = 1 }, &bv);
    try testing.expectEqual(@as(usize, 0), b.normalized_count);
    try testing.expectEqualSlices(u8, &[_]u8{ 3, 4, 0, 0 }, b.space.rowU8(boff));
}

test "the graph builds and searches on every datatype" {
    const dim = 32;
    const n = 500;
    for ([_]dist.Datatype{ .float32, .float16, .uint8 }) |dt| {
        var c = try makeCollectionDt(dim, .euclid, dt, 1024);
        defer c.deinit();

        var prng = std.Random.DefaultPrng.init(0x9e3 + @as(u64, @backingInt(dt)));
        const rnd = prng.random();
        var target: [dim]f32 = undefined;
        for (&target) |*x| x.* = 200;

        for (0..n) |i| {
            var v: [dim]f32 = undefined;
            // Values inside u8's range so the same corpus is meaningful for
            // every datatype; a negative one would clamp to zero and the
            // comparison would be between different collections.
            for (&v) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 100));
            _ = try c.upsert(.{ .num = i }, &v);
        }
        const answer = try c.upsert(.{ .num = 9999 }, &target);
        try buildIndex(&c, .serial, 1);
        try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));

        var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
        defer scratch.deinit(testing.allocator);
        var gb: [16]Candidate = undefined;
        var got = heap.TopK.init(&gb, 5);
        search(&c, &target, 64, .approximate, &scratch, &got);

        const ranked = got.finish();
        try testing.expect(ranked.len > 0);
        try testing.expectEqual(answer, ranked[0].id);
    }
}

test "a dimension the query buffer cannot hold is refused at creation" {
    // fp32 converts nothing and is unaffected by the cap.
    var ok = try Collection.init(testing.allocator, "t", .{
        .dim = max_converted_dim + 1,
        .metric = .dot,
        .capacity = 1,
    });
    ok.deinit();

    try testing.expectError(Error.DimensionTooLargeForDatatype, Collection.init(
        testing.allocator,
        "t",
        .{ .dim = max_converted_dim + 1, .metric = .dot, .datatype = .float16, .capacity = 1 },
    ));
}

test "a search never sees half of one vector and half of another" {
    // W11's actual shape, which is not what its documentation said: bfb
    // assigns ids from `--offset` (0 by default), so uploading into a
    // populated collection *overwrites* rows rather than appending. An
    // overwrite is the one write that lands on a row a search may be reading,
    // and `upsert` takes the write lock while `search` deliberately does not.
    const dim = 64;
    var c = try makeCollection(dim, .dot, 16);
    defer c.deinit();

    var ones: [dim]f32 = @splat(1.0);
    var twos: [dim]f32 = @splat(2.0);
    _ = try c.upsert(.{ .num = 1 }, &ones);

    const Writer = struct {
        fn run(coll: *Collection, a: *[dim]f32, b: *[dim]f32, stop: *std.atomic.Value(bool)) void {
            var i: usize = 0;
            while (!stop.load(.acquire)) : (i += 1) {
                // Same id every time, so every write is an in-place overwrite.
                _ = coll.upsert(.{ .num = 1 }, if (i % 2 == 0) a else b) catch return;
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Writer.run, .{ &c, &ones, &twos, &stop });

    // A dot product against an all-ones query is `Σ row`, so a consistent read
    // is dim*1 or dim*2 and nothing else. A torn read lands in between, and
    // without the version guard it does: the vector spans eight cache lines at
    // this dimension, so there is plenty of room to catch a write mid-flight.
    var q: [dim]f32 = @splat(1.0);
    var torn: usize = 0;
    var reads: usize = 0;
    while (reads < 20_000) : (reads += 1) {
        var buf: [4]Candidate = undefined;
        var out = heap.TopK.init(&buf, 1);
        // Under the guard every search holds: the first overwrite's drain
        // waits out a scan that read the flag as clear, which is the only
        // thing keeping that scan's unversioned row read whole.
        const guard = SearchGuard.begin(&c);
        bruteForce(&c, &q, &out);
        guard.end();
        const got = out.finish();
        if (got.len == 0) continue;
        const s = got[0].score;
        if (s != dim * 1.0 and s != dim * 2.0) torn += 1;
    }
    stop.store(true, .release);
    t.join();

    try testing.expectEqual(@as(usize, 0), torn);
}

test "an appended point is never visible before its vector is" {
    // `count()` is a reader's only bound, so publishing an offset before its
    // row is written let a search score a zeroed row and a build wire a zero
    // vector into the graph. Reserve, write, then publish.
    const dim = 32;
    var c = try makeCollection(dim, .dot, 4096);
    defer c.deinit();

    const Appender = struct {
        fn run(coll: *Collection, stop: *std.atomic.Value(bool)) void {
            var v: [dim]f32 = @splat(3.0);
            var i: usize = 0;
            while (!stop.load(.acquire) and i < 4000) : (i += 1) {
                _ = coll.upsert(.{ .num = i }, &v) catch return;
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Appender.run, .{ &c, &stop });

    // Every published row holds 3.0 in every component, so `Σ row` against an
    // all-ones query is exactly 3*dim. A zero row would score 0.
    var q: [dim]f32 = @splat(1.0);
    var zeros: usize = 0;
    var reads: usize = 0;
    while (reads < 20_000) : (reads += 1) {
        var buf: [4]Candidate = undefined;
        var out = heap.TopK.init(&buf, 1);
        bruteForce(&c, &q, &out);
        const got = out.finish();
        if (got.len > 0 and got[0].score != 3.0 * dim) zeros += 1;
    }
    stop.store(true, .release);
    t.join();

    try testing.expectEqual(@as(usize, 0), zeros);
}

test "uint8 cosine: prepareQuery leaves the query raw, so scores are Qdrant's" {
    // `prepareQuery` asked the metric alone and normalised, and `Probe.init`
    // then truncated the unit query to bytes: every component but the largest
    // became 0 and every score was 0. The rule is the datatype's.
    var c = try makeCollectionDt(4, .cosine, .uint8, 8);
    defer c.deinit();

    var a = [_]f32{ 3, 4, 0, 0 };
    var b = [_]f32{ 0, 0, 5, 12 };
    const off_a = try c.upsert(.{ .num = 1 }, &a);
    const off_b = try c.upsert(.{ .num = 2 }, &b);

    var scratch: [4]f32 = undefined;
    const q = try c.prepareQuery(&scratch, &[_]f32{ 6, 8, 0, 0 });
    // Untouched: the same slice back, not a normalised copy.
    try testing.expectEqual(@as(f32, 6), q[0]);

    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const probe = Probe.init(&c, q, &buf);
    // Qdrant's `cosine_similarity_bytes`: dot / sqrt(Σq² Σr²), by hand.
    // q=(6,8,0,0), a=(3,4,0,0): 50 / sqrt(100*25) = 1.0.
    try testing.expectApproxEqAbs(@as(f32, 1.0), probe.scoreNode(off_a), 1e-6);
    // b=(0,0,5,12): 0 / ... = 0.
    try testing.expectEqual(@as(f32, 0.0), probe.scoreNode(off_b));

    // And through the search entry point, the parallel vector wins.
    var top_storage: [2]Candidate = undefined;
    var top = heap.TopK.init(&top_storage, 2);
    search(&c, q, 16, .approximate, null, &top);
    const got = top.finish();
    try testing.expectEqual(off_a, got[0].id);
    try testing.expectApproxEqAbs(@as(f32, 1.0), got[0].score, 1e-6);
}

test "an in-place overwrite counts toward the rebuild and is searched at its new position" {
    // bfb's default upload into a populated collection is all overwrites
    // (ids from `--offset` 0), and `needsRebuild` counted only the appended
    // tail, `total - graph.count`, which an overwrite leaves at zero. So a
    // collection could have every point moved and never rebuild.
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x0ae2);
    const rnd = prng.random();
    const n = 500;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));

    // Move one point far away from everything.
    var far: [dim]f32 = @splat(50.0);
    const moved = try c.upsert(.{ .num = 7 }, &far);
    try testing.expectEqual(@as(usize, 1), c.index.overwritten_since_build.load(.acquire));
    // One point in 500 is under the ratio: still Green, still served from
    // the graph, and correctly, because the scorer reads the arena.
    try testing.expect(!needsRebuild(&c));
    try testing.expectEqual(Status.green, c.status());

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);

    // Near the new position: exact and approximate both put the moved point
    // first. The graph reaches it through its old edges, ranks it by its new
    // vector.
    {
        var eb: [5]Candidate = undefined;
        var exact = heap.TopK.init(&eb, 5);
        search(&c, &far, 64, .exact, null, &exact);
        var gb: [5]Candidate = undefined;
        var approx = heap.TopK.init(&gb, 5);
        search(&c, &far, 64, .approximate, &scratch, &approx);
        try testing.expectEqual(moved, exact.finish()[0].id);
        try testing.expectEqual(moved, approx.finish()[0].id);
    }

    // Now overwrite enough points to cross the ratio: `needsRebuild` flips
    // and `invalidateIndex` steps aside, exactly as for an appended tail.
    const enough = @as(usize, @intFromFloat(@as(f64, n) * rebuild_ratio)) + 1;
    for (0..enough) |i| {
        var v: [dim]f32 = @splat(@floatFromInt(100 + i));
        _ = try c.upsert(.{ .num = 100 + i }, &v);
    }
    try testing.expect(needsRebuild(&c));
    try testing.expectEqual(Status.yellow, c.status());
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.absent, c.index.state.load(.acquire));

    // After the rebuild the counter is reset, the collection is Green again,
    // and exact and approximate agree near the moved point and near where it
    // used to be (nothing is there any more, so the two must agree that the
    // moved point is *not* the answer).
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
    var scratch2 = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch2.deinit(testing.allocator);
    {
        var eb: [5]Candidate = undefined;
        var exact = heap.TopK.init(&eb, 5);
        search(&c, &far, 64, .exact, null, &exact);
        var gb: [5]Candidate = undefined;
        var approx = heap.TopK.init(&gb, 5);
        search(&c, &far, 64, .approximate, &scratch2, &approx);
        try testing.expectEqual(moved, exact.finish()[0].id);
        try testing.expectEqual(moved, approx.finish()[0].id);
    }
}

test "an overwrite re-encodes the quantized row in place" {
    // Stage 1 of the quantized path scores on codes. A moved point whose
    // codes still described its old vector would be admitted to the rescore
    // set on the strength of a position it no longer holds, so a query at
    // its new position could miss it entirely.
    for ([_]quant_mod.Mode{ .scalar, .{ .binary = .one }, .{ .product = .x4 }, .{ .turbo = .b4 } }) |mode| {
        const dim = 16;
        var c = try makeCollection(dim, .dot, 1024);
        defer c.deinit();
        var prng = std.Random.DefaultPrng.init(0x0ec0de);
        const rnd = prng.random();
        for (0..400) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.floatNorm(f32) * 0.1;
            _ = try c.upsert(.{ .num = i }, &v);
        }
        c.quant_mode = mode;
        try buildIndex(&c, .serial, 1);
        const store = &c.index.quant.load(.acquire).?.store;

        // Move point 3 to a corner and query there: it must come back first
        // through the quantized path, which it cannot unless its codes moved
        // with it. Compare its stage-1 score against a stale copy taken
        // before the move.
        var scratch = try quantized.QueryScratch.init(testing.allocator, dim, 64);
        defer scratch.deinit(testing.allocator);
        var target: [dim]f32 = @splat(1.0);
        const q = try quantized.prepareQuery(store, .dot, &target, &scratch, testing.allocator);
        const before = quantized.Query.score(@ptrCast(&q), 3);
        const moved = try c.upsert(.{ .num = 3 }, &target);
        try testing.expectEqual(@as(u32, 3), moved);
        const after = quantized.Query.score(@ptrCast(&q), 3);
        try testing.expect(after > before);
        try testing.expectEqual(@as(usize, 1), c.index.overwritten_since_build.load(.acquire));
    }
}

test "an overwrite's codes are the ones a build encodes from the stored row" {
    // uint8 and float16 storage round the vector. The overwrite used to be
    // encoded from the client's values, so its codes changed at the rebuild.
    for ([_]dist.Datatype{ .uint8, .float16 }) |dt| {
        const dim = 16;
        var c = try makeCollectionDt(dim, .dot, dt, 256);
        defer c.deinit();
        var prng = std.Random.DefaultPrng.init(0xc0de5);
        const rnd = prng.random();
        for (0..200) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.float(f32) * 6;
            _ = try c.upsert(.{ .num = i }, &v);
        }
        c.quant_mode = .scalar;
        try buildIndex(&c, .serial, 1);
        const store = &c.index.quant.load(.acquire).?.store;
        for (0..200) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.float(f32) * 6;
            _ = try c.upsert(.{ .num = i }, &v);
        }
        const got = try testing.allocator.dupe(u8, store.scalar.codes);
        defer testing.allocator.free(got);
        var row: [dim]f32 = undefined;
        for (0..200) |i| store.encodeRow(@intCast(i), c.space.readInto(@intCast(i), &row));
        try testing.expectEqualSlices(u8, store.scalar.codes, got);
    }
}

test "the quantized store is published as one pointer and retired, never freed, under a reader" {
    var c = try makeCollection(8, .dot, 512);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x9a1);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 200);
    try testing.expect(c.index.quant.load(.acquire) == null);
    c.quant_mode = .scalar;
    try buildIndex(&c, .serial, 1);
    const first = c.index.quant.load(.acquire).?;
    try testing.expect(first.store == .scalar);

    // A reader that loaded `first` and is still scoring against it.
    const guard = SearchGuard.begin(&c);
    try tu.upsertRandom(&c, rnd, 8, 200, 220);
    c.quant_mode = .{ .binary = .one };
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, 200), first.graph.count);
    try testing.expectEqual(c.index.graph.?, c.index.quant.load(.acquire).?.graph);
    try testing.expect(first.graph != c.index.graph.?);
    const second = c.index.quant.load(.acquire).?;
    try testing.expect(second != first);
    try testing.expect(second.store == .binary);
    // The reader's store is intact and reachable, on the retired list.
    try testing.expectEqual(@as(usize, 1), c.index.retired_quant.items.len);
    try testing.expectEqual(first, c.index.retired_quant.items[0]);
    try testing.expect(first.store == .scalar);
    try testing.expectEqual(@as(usize, 0), reclaimRetired(&c));
    guard.end();
    // The store and the graph retired with it.
    try testing.expectEqual(@as(usize, 2), reclaimRetired(&c));
}

test "tombstones among the nearest do not shorten the page when ef equals limit" {
    // Filtering the `ef` results after the traversal returned `ef - d` when
    // `d` of them were deleted, so with `ef == limit` a client asking for 20
    // got 20 minus however many of the true nearest had been deleted, while
    // plenty of live points existed. Tombstones are now skipped as the result
    // heap is filled, so it holds `ef` live points.
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xdead);
    const rnd = prng.random();
    const n = 500;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    try buildIndex(&c, .serial, 1);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);

    const k = 20;
    for (0..10) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        // Delete the 10 nearest, found exactly.
        var tb: [10]Candidate = undefined;
        var truth = heap.TopK.init(&tb, 10);
        bruteForce(&c, &q, &truth);
        for (truth.finish()) |t| _ = c.delete(c.id_space.external(t.id));

        var gb: [k]Candidate = undefined;
        var got = heap.TopK.init(&gb, k);
        // `ef == limit`, the case where a post-hoc filter is guaranteed short.
        search(&c, &q, k, .approximate, &scratch, &got);
        try testing.expectEqual(@as(usize, k), got.len);
        for (got.items[0..got.len]) |cand| try testing.expect(!c.deleted.isSet(cand.id));
    }
}

test "a graph covering more than the reader's snapshot returns a point twice" {
    // The hazard P2 item 5 has to close, and the half the search path does not
    // already anticipate. Its comment names the *invisible* case: a node
    // "linked into the graph after this query traversed, counted before this
    // query scanned the tail, and therefore in neither". The mirror case is a
    // node in *both*: the reader's `covered` snapshot is behind, so the tail
    // scan covers `[covered, total)` while the traversal reaches the same node
    // through edges that already exist. `heap.TopK.push` does not deduplicate,
    // so the client gets one point twice.
    //
    // Today this cannot happen, because a rebuild publishes a whole new graph
    // and `count` never moves under a reader. It becomes reachable the moment
    // anything inserts into a live graph, which is what item 5 proposes. The
    // requirement it implies is that the traversal be bounded by the reader's
    // own snapshot, so every node belongs to exactly one of the two regions.
    //
    // This test constructs the window directly rather than racing for it, by
    // searching with a `covered` behind what the graph holds.
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 512);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xD0B1E);
    const rnd = prng.random();
    const n = 200;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    try buildIndex(&c, .serial, 1);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 512, 64);
    defer scratch.deinit(testing.allocator);

    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    // The graph covers all 200. A reader whose snapshot says 100 scans
    // [100, 200) exhaustively *and* traverses a graph that holds them.
    const covered: u32 = 100;
    var store: [32]Candidate = undefined;
    var out = heap.TopK.init(&store, 32);
    {
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = c.index.graph.?, .scorer = .of(&probe) };
        idx.searchFiltered(64, &scratch, &out, null);
        scanPendingTail(&c, &q, covered, null, &out);
    }

    // At least one id appears twice, which is the defect this pins.
    const got = out.finish();
    var seen = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen.deinit();
    var dupes: usize = 0;
    for (got) |cand| {
        const e = try seen.getOrPut(cand.id);
        if (e.found_existing) dupes += 1;
    }
    try testing.expect(dupes > 0);

    // And the shape of the fix: bounding the traversal to the reader's own
    // snapshot puts every node in exactly one region, so nothing repeats.
    var one_region_store: [32]Candidate = undefined;
    var one_region = heap.TopK.init(&one_region_store, 32);
    {
        const Bound = struct {
            limit: u32,
            fn pred(ctx: *const anyopaque, node: u32) bool {
                const self: *const @This() = @ptrCast(@alignCast(ctx));
                return node < self.limit;
            }
        };
        const b = Bound{ .limit = covered };
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = c.index.graph.?, .scorer = .of(&probe) };
        idx.searchFiltered(64, &scratch, &one_region, .{ .ctx = @ptrCast(&b), .pred = Bound.pred });
        scanPendingTail(&c, &q, covered, null, &one_region);
    }
    var seen2 = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen2.deinit();
    for (one_region.finish()) |cand| {
        const e = try seen2.getOrPut(cand.id);
        try testing.expect(!e.found_existing);
    }

    // The form the search path uses: `Index.bound`, which neither scores nor
    // routes through a node past the snapshot.
    var bounded_store: [32]Candidate = undefined;
    var bounded_out = heap.TopK.init(&bounded_store, 32);
    {
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = c.index.graph.?, .scorer = .of(&probe), .bound = covered };
        idx.searchFiltered(64, &scratch, &bounded_out, null);
        scanPendingTail(&c, &q, covered, null, &bounded_out);
    }
    var seen3 = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen3.deinit();
    for (bounded_out.finish()) |cand| {
        const e = try seen3.getOrPut(cand.id);
        try testing.expect(!e.found_existing);
    }
}
test "a first overwrite waits for the searches already running, not for a search load to stop" {
    var c = try makeCollection(4, .euclid, 8);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4 };
    _ = try c.upsert(.{ .num = 0 }, &v);
    // A reader that always holds a guard: it begins the next before it ends
    // the last, so `readers.active` never reads zero while it runs.
    const Reader = struct {
        fn run(coll: *Collection, stop: *std.atomic.Value(bool)) void {
            var held = SearchGuard.begin(coll);
            while (!stop.load(.acquire)) {
                const next = SearchGuard.begin(coll);
                held.end();
                held = next;
            }
            held.end();
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Reader.run, .{ &c, &stop });
    // Long enough that the reader is inside its loop.
    while (c.readers.active.load(.acquire) == 0) std.atomic.spinLoopHint();
    const Stopper = struct {
        fn run(s: *std.atomic.Value(bool)) void {
            const until = monotonicNs() + 3 * std.time.ns_per_s;
            while (monotonicNs() < until) std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
            s.store(true, .release);
        }
    };
    const st = try std.Thread.spawn(.{}, Stopper.run, .{&stop});
    const t0 = monotonicNs();
    var w = [_]f32{ 4, 3, 2, 1 };
    _ = try c.upsert(.{ .num = 0 }, &w);
    const waited = monotonicNs() - t0;
    const stopped_first = stop.load(.acquire);
    stop.store(true, .release);
    t.join();
    st.join();
    try testing.expect(!stopped_first);
    try testing.expect(waited < std.time.ns_per_s);
    try testing.expectEqual(@as(usize, 0), c.readers.before_in_place.load(.acquire));
}

test "upsert stores vectors retrievably and densely" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();

    for (0..5) |i| {
        var v = [_]f32{ @floatFromInt(i), 1, 2, 3 };
        const off = try c.upsert(.{ .num = i }, &v);
        try testing.expectEqual(@as(u32, @intCast(i)), off);
    }
    try testing.expectEqual(@as(usize, 5), c.count());
    for (0..5) |i| {
        const r = c.space.row(@intCast(i));
        try testing.expectEqual(@as(f32, @floatFromInt(i)), r[0]);
    }
}

test "concurrent writers leave both vector spaces on the same revision" {
    var c = try Collection.init(testing.allocator, "mixed", .{ .dim = 2, .metric = .dot, .capacity = 1, .sparse_name = "s" });
    defer c.deinit();
    const Writer = struct {
        fn run(coll: *Collection, value: f32) void {
            var v = [_]f32{ value, value };
            for (0..100) |_| {
                _ = coll.put(.{ .num = 7 }, .{ .dense = &v }, .{ .indices = &.{1}, .values = v[0..1] }, &.{}, 0) catch unreachable;
            }
        }
    };
    const t = try std.Thread.spawn(.{}, Writer.run, .{ &c, 1.0 });
    Writer.run(&c, 2.0);
    t.join();
    try testing.expectEqual(1, c.count());
    try testing.expectEqual(1, c.sparse.?.holders);
    try testing.expectEqual(c.space.row(0)[0], c.sparse.?.vectors[0][0].value);
}

test "index failures remain visible until successful publication" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    c.index.buildFailed(error.OutOfMemory);
    try testing.expectEqual(Status.red, c.status());
    try testing.expectEqual(error.OutOfMemory, c.index.lastError().?);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(Status.green, c.status());
    try testing.expect(c.index.lastError() == null);
}

test "deletion and revival publish bounded counts while readers scan" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    const Worker = struct {
        fn run(coll: *Collection) void {
            var v = [_]f32{ 1, 2, 3, 4 };
            for (0..1000) |_| {
                _ = coll.upsert(.{ .num = 0 }, &v) catch unreachable;
                _ = coll.delete(.{ .num = 0 });
            }
        }
    };
    const t = try std.Thread.spawn(.{}, Worker.run, .{&c});
    {
        defer t.join();
        for (0..10000) |_| {
            try testing.expect(c.count() <= 1);
            try testing.expect(!c.deleted.isSet(1));
            _ = c.admitted(null, 0);
        }
    }
    try testing.expectEqual(0, c.count());
    try testing.expect(c.deleted.isSet(0));
}

test "staging past the slots a batch was given is an error" {
    var c = try Collection.init(testing.allocator, "full", .{ .dim = 2, .metric = .dot, .capacity = 8 });
    defer c.deinit();
    var one: [1]Collection.PreparedPoint = undefined;
    var batch = c.beginWrite(&one);
    defer batch.end();
    var v = [_]f32{ 1, 2 };
    _ = try batch.stage(.{ .num = 1 }, .{ .dense = &v }, null, &.{}, 0);
    try testing.expectError(error.CapacityExceeded, batch.stage(.{ .num = 2 }, .{ .dense = &v }, null, &.{}, 0));
}

test "upsert batch rolls back arena and posting reservations, reuses duplicate ids at capacity" {
    const n = 20;
    var c = try Collection.init(testing.allocator, "mixed", .{ .dim = 2, .metric = .dot, .capacity = n, .sparse_name = "s", .multivector = true });
    defer c.deinit();
    try c.createPayloadTextIndex("key", .{});
    const blob = "\x1a\x0e\x0a\x03key\x12\x07\x22\x05value";
    var flat = [_]f32{ 1, 0, 0, 1 };
    var points: [n + 1]Collection.PreparedPoint = undefined;
    for ([_]bool{ false, true }) |duplicate| {
        try testing.expectEqual(0, c.multi.?.next);
        try testing.expectEqual(0, c.payload.chunk_count);
        var batch = c.beginWrite(&points);
        defer batch.end();
        for (0..n) |i| {
            _ = try batch.stage(.{ .num = i }, .{ .multi = &flat }, .{ .indices = &.{5}, .values = &.{1} }, blob, 3);
        }
        try testing.expectEqual(0, c.count());
        if (!duplicate) {
            try testing.expectError(error.CapacityExceeded, batch.stage(.{ .num = n }, .{ .multi = &flat }, null, &.{}, 0));
            continue;
        }
        var last = [_]f32{ 3, 4 };
        _ = try batch.stage(.{ .num = 0 }, .{ .dense = &last }, null, &.{}, 0);
        try batch.commit();
    }
    try testing.expectEqual(n, c.count());
    try testing.expectEqualSlices(f32, &.{ 3, 4 }, c.multi.?.get(0));
    try testing.expectEqual(n - 1, c.sparse.?.dimensions.get(5).?.df);
    try testing.expectEqual(n - 1, c.payload.with_payload);
    const ti = c.payload.fields.items[0].index.text;
    try testing.expectEqual(n - 1, ti.df.items[ti.lookup("value").?]);

    try c.createPayloadIndex("other", .keyword);
    const indexed = "\x1a\x10\x0a\x05other\x12\x07\x22\x05value";
    // Fail during index preparation, after the first document is queued.
    // The second entry has a length-delimited integer instead of a varint.
    {
        var batch = c.beginWrite(points[0..2]);
        defer batch.end();
        _ = try batch.stage(.{ .num = 0 }, .{ .multi = &flat }, null, blob ++ indexed, 3);
        _ = try batch.stage(.{ .num = 1 }, .{ .multi = &flat }, null, "\x1a\x0e\x0a\x03key\x12\x07\x1a\x05value", 3);
        try testing.expectError(error.PayloadRejected, batch.commit());
    }
    try testing.expectEqualSlices(f32, &.{ 3, 4 }, c.multi.?.get(0));
    try testing.expectEqual(0, c.payload.get(0).len);
    try testing.expectEqual(n - 1, ti.documents);
    try testing.expectEqual(0, ti.pending.items.len);
    try testing.expectEqual(0, c.payload.field("other").?.points);
    try testing.expectEqual(n - 1, c.sparse.?.holders);
}

test "the stored bytes kept up to date agree with a recount through any history of writes" {
    const columns = @import("columns.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = @import("payload_testing.zig").Vb{ .a = arena.allocator() };
    for ([_]bool{ false, true }) |multivector| {
        var c = try Collection.init(testing.allocator, "sizes", .{
            .dim = 2,
            .metric = .dot,
            .capacity = 128,
            .multivector = multivector,
            .sparse_name = "s",
            .extra = &.{
                .{ .name = "x", .kind = .{ .dense = .{ .dim = 3, .metric = .dot, .datatype = .float16 } } },
                .{ .name = "y", .kind = .sparse },
            },
        });
        defer c.deinit();
        var prng = std.Random.DefaultPrng.init(0xB17E5);
        const rnd = prng.random();
        try testing.expectEqual(Collection.Bytes{}, c.storedBytes());
        for (0..2000) |step| {
            const id: ExternalId = .{ .num = rnd.uintLessThan(u64, 40) };
            const text = "aaaaaaaaaaaaaaaa"[0..rnd.uintAtMost(usize, 16)];
            const payload = if (rnd.boolean()) v.payload(&.{.{ "k", v.str(text) }}) else "";
            switch (rnd.uintLessThan(u8, 8)) {
                0...3 => {
                    var points: [2]Collection.PreparedPoint = undefined;
                    var batch = c.beginWrite(&points);
                    defer batch.end();
                    for ([_]ExternalId{ id, .{ .num = 40 + step % 2 } }) |each| {
                        var flat = [_]f32{ 1, 2, 3, 4 };
                        const vector: Collection.Vector = if (rnd.uintLessThan(u8, 4) == 0) .{ .absent = flat[0..2] } else if (multivector) .{ .multi = flat[0 .. 2 * rnd.intRangeAtMost(usize, 1, 2)] } else .{ .dense = flat[0..2] };
                        const n = rnd.uintAtMost(usize, 3);
                        const indices = [_]u32{ 1, 5, 9 };
                        const values = [_]f32{ 1, 1, 1 };
                        const live = c.liveOffset(each) != null;
                        _ = try batch.stage(each, vector, if (rnd.boolean()) .{ .indices = indices[0..n], .values = values[0..n] } else null, payload, 3);
                        const staged = &points[batch.len - 1];
                        if (live and rnd.boolean()) staged.patch = .{ .dense = vector != .absent, .sparse = staged.pairs != null, .extra = rnd.int(u2) };
                        const extra = try batch.scratch.allocator().alloc(columns.Row, 2);
                        @memset(extra, .none);
                        staged.extra = extra;
                        const changed = if (staged.patch) |p| p.extra else 3;
                        if (changed & 1 != 0 and rnd.boolean()) extra[0] = .{ .dense = try testing.allocator.dupe(f32, &.{ 1, 2, 3 }) };
                        if (changed & 2 != 0 and rnd.boolean()) extra[1] = .{ .sparse = try testing.allocator.dupe(columns.SparsePair, &.{.{ .dim = 1, .value = 1 }}) };
                    }
                    try batch.commit();
                },
                4 => _ = c.delete(id),
                5 => if (c.liveOffset(id)) |off| {
                    c.write_lock.lock();
                    defer c.write_lock.unlock();
                    c.removeVectorsLocked(off, .{ .dense = rnd.boolean(), .sparse = rnd.boolean(), .extra = rnd.int(u2) });
                },
                6 => {
                    var offsets: [2]u32 = undefined;
                    var n: usize = 0;
                    for ([_]ExternalId{ id, .{ .num = 40 } }) |each| if (c.liveOffset(each)) |off| {
                        offsets[n] = off;
                        n += 1;
                    };
                    c.write_lock.lock();
                    defer c.write_lock.unlock();
                    try c.mergePayloads(offsets[0..n], .{ .entries = payload, .mode = if (rnd.boolean()) .merge else .replace });
                },
                // A vacuum: a point written again moves to a fresh row.
                else => if (!multivector and step % 50 == 0 and c.count() > 0) try buildIndex(&c, .serial, 1),
            }
            const kept = c.bytes.?;
            c.bytes = null;
            try testing.expectEqual(c.storedBytes(), kept);
        }
        try testing.expect(c.storedBytes().vectors > 0 and c.storedBytes().payload > 0);
    }
}

/// What a caller can read of `c`, and the counters its writes keep.
fn stateDigest(c: *Collection) u64 {
    var h = std.hash.Wyhash.init(0);
    const n = c.id_space.count();
    h.update(std.mem.asBytes(&n));
    for (0..n) |i| {
        const off: u32 = @intCast(i);
        h.update(c.payload.get(off));
        h.update(&.{ @intFromBool(c.hasDense(off)), @intFromBool(c.hasSparse(off)), @intFromBool(c.deleted.isSet(i)) });
        h.update(c.space.rowBytes(off));
        h.update(std.mem.asBytes(&c.point_versions[off]));
        for (c.sparse.?.vectors[off]) |pair| h.update(std.mem.asBytes(&pair));
    }
    h.update(std.mem.asBytes(&c.sparse.?.holders));
    h.update(std.mem.asBytes(&c.payload.with_payload));
    h.update(std.mem.asBytes(&c.operation_id));
    for (c.payload.fields.items) |*f| {
        h.update(f.name);
        h.update(std.mem.asBytes(&f.points));
        if (f.index == .text) {
            h.update(std.mem.asBytes(&f.index.text.documents));
            h.update(std.mem.asBytes(&f.index.text.total_tokens));
        } else for (0..n) |i| h.update(&.{@intFromBool(f.members.isSet(i))});
    }
    return h.final();
}

test "a write that runs out of memory at any allocation changes nothing" {
    const pt = @import("payload_testing.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    const blob = struct {
        fn of(vb: pt.Vb, i: i64) []const u8 {
            const words = std.fmt.allocPrint(vb.a, "word{d} common tail{d}", .{ i, i * 3 }) catch @panic("oom");
            return vb.payload(&.{ .{ "k", vb.str(words) }, .{ "t", vb.str(words) }, .{ "i", vb.int(i) }, .{ "f", vb.dbl(@floatFromInt(i)) }, .{ "d", vb.str("2024-01-01T00:00:00Z") } });
        }
    }.of;
    var c = try Collection.init(testing.allocator, "t", .{ .dim = 2, .metric = .dot, .capacity = 64, .sparse_name = "s", .sparse_modifier = .idf });
    defer c.deinit();
    for ([_][]const u8{ "k", "i", "f", "d" }, [_]payload_mod.ScalarKind{ .keyword, .integer, .float, .datetime }) |name, kind|
        try c.createPayloadIndex(name, kind);
    try c.createPayloadTextIndex("t", .{});
    for (0..4) |i| {
        var vec = [_]f32{ @floatFromInt(i), 1 };
        _ = try c.put(.{ .num = i }, .{ .dense = &vec }, .{ .indices = &.{ 1, @intCast(i + 2) }, .values = &.{ 1, 2 } }, blob(v, @intCast(i)), 3);
    }
    _ = c.delete(.{ .num = 3 });

    const Write = enum {
        batch,
        merge,
        index,
        text_index,

        fn run(w: @This(), coll: *Collection, vb: pt.Vb) !void {
            switch (w) {
                .batch => {
                    // SAFETY: `stage` writes the entries it counts.
                    var points: [4]Collection.PreparedPoint = undefined;
                    var batch = coll.beginWrite(&points);
                    defer batch.end();
                    // An overwrite, a new point twice, and a deleted one.
                    for ([_]u64{ 1, 50, 50, 3 }, 0..) |id, j| {
                        var vec = [_]f32{ 9, @floatFromInt(j) };
                        _ = try batch.stage(.{ .num = id }, .{ .dense = &vec }, .{ .indices = &.{ 1, @intCast(20 + j) }, .values = &.{ 1, 2 } }, blob(vb, @intCast(70 + j)), 3);
                    }
                    try batch.commit();
                },
                .merge => {
                    coll.write_lock.lock();
                    defer coll.write_lock.unlock();
                    try coll.mergePayloads(&.{ 0, 1, 2 }, .{ .entries = blob(vb, 200) });
                },
                .index => try coll.createPayloadIndex("new", .integer),
                .text_index => try coll.createPayloadTextIndex("k", .{ .custom = "\x0a\x03foo" }),
            }
        }

        fn allocWith(coll: *Collection, alloc: std.mem.Allocator) void {
            coll.alloc = alloc;
            coll.sparse.?.alloc = alloc;
            for (coll.payload.fields.items) |*f| if (f.index == .text) {
                f.index.text.gpa = alloc;
            };
        }
    };
    const real = c.alloc;
    for (std.enums.values(Write)) |write| {
        var fail: usize = 0;
        while (true) : (fail += 1) {
            errdefer std.debug.print("{t}, allocation {d}\n", .{ write, fail });
            const before = stateDigest(&c);
            var failing = testing.FailingAllocator.init(real, .{ .fail_index = fail });
            Write.allocWith(&c, failing.allocator());
            const result = write.run(&c, v);
            Write.allocWith(&c, real);
            if (result) |_| break else |e| try testing.expectEqual(error.OutOfMemory, e);
            try testing.expectEqual(before, stateDigest(&c));
        }
        try testing.expect(fail > 0);
    }
}
