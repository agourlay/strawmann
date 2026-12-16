//! End-to-end search tests.
const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const api = @import("api.zig");
const core = @import("../core/core.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const msg = proto.messages;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildCreateCollectionWith = client_mod.buildCreateCollectionWith;
const buildUpsert = client_mod.buildUpsert;
const buildQueryBatch = client_mod.buildQueryBatch;
const writePointVector = client_mod.writePointVector;
const Batches = client_mod.Batches;
const Points = client_mod.Points;
const testing = std.testing;
const helpers = @import("e2e.zig");
const decodeScroll = helpers.decodeScroll;
const buildQuery = helpers.buildQuery;
const readFirstBatch = helpers.readFirstBatch;
const getInfo = helpers.getInfo;
const waitGreen = helpers.waitGreen;
const uploadRandom = helpers.uploadRandom;

test "e2e: Scroll limit 0 is INVALID_ARGUMENT, absent is 10" {
    // Qdrant validates `ScrollPoints.limit` as `range(min = 1)` and defaults
    // it to 10. An explicit 0 used to be an empty page *with* a cursor: a
    // pager following `next_page_offset` never terminates.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "sl", 2, 3), &out);
    var ids: [12]u64 = undefined;
    var vecs: [12][]const f32 = undefined;
    const v0 = [_]f32{ 1, 0 };
    for (&ids, 0..) |*id, i| {
        id.* = i;
        vecs[i] = &v0;
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "sl", true, &ids, &vecs), &out);

    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "sl");
        try w.writeVarintFieldAlways(4, 0);
        const resp = try c.call("/qdrant.Points/Scroll", w.written(), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "limit") != null);
    }
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "sl");
        const resp = try c.call("/qdrant.Points/Scroll", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const page = try decodeScroll(resp.body);
        try testing.expectEqual(@as(usize, 10), page.n);
        try testing.expectEqual(@as(u64, 10), page.next.?);
    }
}

test "e2e: an exact query does not start a background build, an approximate one does" {
    // W9 (`--search-exact`) is the bandwidth measurement, and a build it did
    // not ask for would run on `build_threads` cores underneath it.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "ex2", 8, 3), &out);
    var prng = std.Random.DefaultPrng.init(0xe7);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, 100 * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "ex2", 8, stored, &req_buf, &out);
    const coll = h.engine.find("ex2").?;
    try testing.expectEqual(core.collection.IndexState.absent, coll.index_state.load(.acquire));

    const q = stored[0..8];
    for (0..5) |_| {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "ex2", q, .{ .limit = 5, .exact = true }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(core.collection.IndexState.absent, coll.index_state.load(.acquire));

    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "ex2", q, .{ .limit = 5 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expect(coll.index_state.load(.acquire) != .absent);
}

test "e2e: --exact-gather answers exact queries as before, and without it nothing gathers" {
    // The gather's threshold is lowered for the test (a 4 GiB collection is
    // not a unit test); the engine flag is what decides whether it is used.
    const saved = core.collection.exact_gather.threshold_bytes;
    core.collection.exact_gather.threshold_bytes = 0;
    defer core.collection.exact_gather.threshold_bytes = saved;
    var off_ids: [6][5]u64 = undefined;
    var off_scores: [6][5]f32 = undefined;
    try exactAnswersWithGather(false, &off_ids, &off_scores);
    var on_ids: [6][5]u64 = undefined;
    var on_scores: [6][5]f32 = undefined;
    try exactAnswersWithGather(true, &on_ids, &on_scores);
    for (0..6) |qi| {
        try testing.expectEqualSlices(u64, &off_ids[qi], &on_ids[qi]);
        try testing.expectEqualSlices(f32, &off_scores[qi], &on_scores[qi]);
        // Each query is a stored vector, so it leads its own result.
        try testing.expectEqual(@as(u64, qi * 37), off_ids[qi][0]);
    }
}

/// Six exact queries on the same seeded collection, answered with the
/// gather on or off; counts what went through the gather.
fn exactAnswersWithGather(on: bool, ids: *[6][5]u64, scores: *[6][5]f32) !void {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    h.engine.exact_gather = on;
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "xg", 8, 1), &out);
    var prng = std.Random.DefaultPrng.init(0x96a7);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, 300 * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "xg", 8, stored, &req_buf, &out);

    const before = api.search.exact_queries_gathered.load(.monotonic);
    for (0..6) |qi| {
        const q = stored[qi * 37 * 8 ..][0..8];
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "xg", q, .{ .limit = 5, .exact = true }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 5), try readFirstBatch(resp.body, &ids[qi], &scores[qi]));
    }
    try testing.expectEqual(before + @as(u64, if (on) 6 else 0), api.search.exact_queries_gathered.load(.monotonic));
}

test "e2e: below full_scan_threshold, an approximate query does not start a build either" {
    // The trigger keys on the computed `exact`: a collection Qdrant would
    // plain-scan is one whose graph would never be consulted, so building it
    // on the query path is the W9 confound under a different name.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Default threshold (10 000 KB): the helper's collection sends 0, so this
    // one is built without an hnsw_config at all.
    const create = try testing.allocator.dupe(u8, try buildCreateCollectionWith(&req_buf, "tiny", 8, 3, .{ .full_scan_threshold = null })); // Dot
    defer testing.allocator.free(create);
    _ = try c.call("/qdrant.Collections/Create", create, &out);

    var prng = std.Random.DefaultPrng.init(0x71);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, 100 * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "tiny", 8, stored, &req_buf, &out);
    const coll = h.engine.find("tiny").?;
    try testing.expectEqual(core.collection.IndexState.absent, coll.index_state.load(.acquire));

    // No Collections/Get here (that path polls a build on purpose): only
    // approximate queries, which are answered by the plain scan.
    for (0..5) |_| {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "tiny", stored[0..8], .{ .limit = 5, .hnsw_ef = 16 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(core.collection.IndexState.absent, coll.index_state.load(.acquire));
}

test "e2e: two concurrent Creates of one name: one result=true, one ALREADY_EXISTS, config from the winner" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    const Racer = struct {
        fn run(port: u16, dim: u64, status: *grpc.Status, start: *std.atomic.Value(bool)) void {
            var c = Client.connect(port) catch {
                status.* = .internal;
                return;
            };
            defer c.close();
            var req_buf: [4096]u8 = undefined;
            var out: [4096]u8 = undefined;
            const body = buildCreateCollection(&req_buf, "twice", dim, 3) catch {
                status.* = .internal;
                return;
            };
            while (!start.load(.acquire)) std.atomic.spinLoopHint();
            const resp = c.call("/qdrant.Collections/Create", body, &out) catch {
                status.* = .internal;
                return;
            };
            status.* = resp.status;
        }
    };
    var statuses: [2]grpc.Status = .{ .unknown, .unknown };
    var start = std.atomic.Value(bool).init(false);
    const t0 = try std.Thread.spawn(.{}, Racer.run, .{ h.port, 4, &statuses[0], &start });
    const t1 = try std.Thread.spawn(.{}, Racer.run, .{ h.port, 8, &statuses[1], &start });
    start.store(true, .release);
    t0.join();
    t1.join();

    var oks: usize = 0;
    var exists: usize = 0;
    var winner_dim: usize = 0;
    for (statuses, [_]usize{ 4, 8 }) |st, dim| {
        switch (st) {
            .ok => {
                oks += 1;
                winner_dim = dim;
            },
            .already_exists => exists += 1,
            else => return error.UnexpectedStatus,
        }
    }
    try testing.expectEqual(@as(usize, 1), oks);
    try testing.expectEqual(@as(usize, 1), exists);
    try testing.expectEqual(winner_dim, h.engine.find("twice").?.config.dim);
}

test "e2e: deletes past deleted_threshold vacuum the graph, and the wait for green covers it" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Qdrant's semantics for the two fields, and its range for the first.
    const bad = try c.call("/qdrant.Collections/Create", try buildCreateCollectionWith(&req_buf, "bad", 4, 1, .{ .deleted_threshold = 1.5 }), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, bad.status);

    const dim = 4;
    const n = 300;
    const create = try buildCreateCollectionWith(&req_buf, "vac", dim, 1, .{ .deleted_threshold = 0.25, .vacuum_min_vector_number = 100 });
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Collections/Create", create, &out)).status);
    const coll = h.engine.find("vac").?;
    try testing.expectEqual(@as(f64, 0.25), coll.config.deleted_threshold);
    try testing.expectEqual(@as(usize, 100), coll.config.vacuum_min_vector_number);

    var prng = std.Random.DefaultPrng.init(0x7af);
    const stored = try testing.allocator.alloc(f32, n * dim);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = prng.random().floatNorm(f32);
    try uploadRandom(&c, "vac", dim, stored, &req_buf, &out);
    _ = try waitGreen(&c, "vac", &req_buf, &out);

    // A third deleted, one request.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "vac");
        try w.writeBoolField(2, true);
        const sel = try w.beginNested(3, 2);
        const ids = try w.beginNested(1, 2);
        for (0..n / 3) |i| {
            const pid = try w.beginNested(1, 2);
            try w.writeVarintFieldAlways(1, i * 3);
            try w.endNested(pid);
        }
        try w.endNested(ids);
        try w.endNested(sel);
        try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/Delete", w.written(), &out)).status);
    }
    try testing.expect(core.collection.vacuumDue(coll));
    _ = try waitGreen(&c, "vac", &req_buf, &out);
    try testing.expect(!core.collection.vacuumDue(coll));
    try testing.expect(coll.unlinked.isSet(0));
    try testing.expect(coll.unlinked.isSet(3));
    try testing.expect(!coll.unlinked.isSet(1));
}

test "e2e: a collection created with m 0 reads m 0 back, as Qdrant does" {
    // The 1211 night read bench18 (m 0) back as `"hnsw_m": null` from
    // strawmANN and 0 from Qdrant: the field is `optional uint64`, and a
    // zero was elided on the wire.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    const resp = try c.call("/qdrant.Collections/Create", try buildCreateCollectionWith(&req_buf, "nograph", 4, 3, .{ .m = 0 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(@as(?u64, 0), (try getInfo(&c, "nograph", &req_buf, &out)).hnsw_m);
}

test "e2e: below full_scan_threshold a query is answered exactly, as Qdrant 1.19 answers it" {
    // 1000 points at d=128 fp32 is 512 KB, under Qdrant's default threshold
    // of 10 000 KB, so Qdrant answers every unfiltered query with a plain
    // scan whatever `hnsw_ef` says. strawmann used to accept the field and
    // traverse anyway, so a small-collection comparison was exact against
    // approximate.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    const dim = 128;
    const n = 1000;
    var prng = std.Random.DefaultPrng.init(0xf5c4);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, n * dim);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);

    // Two collections over the same data: Qdrant's default threshold, and
    // threshold 0. Both get a deliberately poor graph (M=4, ef_construct=1)
    // so that "the graph was consulted" is visible as imperfect recall at
    // ef=16 rather than hidden by a graph good enough to be exact anyway.
    const Create = struct {
        fn build(buf: []u8, name: []const u8, threshold: ?u64) ![]const u8 {
            return buildCreateCollectionWith(buf, name, dim, 3, .{ .m = 4, .ef_construct = 1, .full_scan_threshold = threshold }); // Dot
        }
    };
    _ = try c.call("/qdrant.Collections/Create", try Create.build(&req_buf, "small", null), &out);
    _ = try c.call("/qdrant.Collections/Create", try Create.build(&req_buf, "graph", 0), &out);
    try uploadRandom(&c, "small", dim, stored, &req_buf, &out);
    try uploadRandom(&c, "graph", dim, stored, &req_buf, &out);
    _ = try waitGreen(&c, "small", &req_buf, &out);
    _ = try waitGreen(&c, "graph", &req_buf, &out);

    // The threshold reads back in `CollectionInfo.config.hnsw_config`.
    try testing.expectEqual(@as(?u64, 10_000), (try getInfo(&c, "small", &req_buf, &out)).hnsw_full_scan_threshold);
    try testing.expectEqual(@as(?u64, 0), (try getInfo(&c, "graph", &req_buf, &out)).hnsw_full_scan_threshold);

    var truth_ids: [10]u64 = undefined;
    var got_ids: [10]u64 = undefined;
    var scores: [10]f32 = undefined;
    var small_mismatch: usize = 0;
    var graph_mismatch: usize = 0;
    for (0..20) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        const exact = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "small", &q, .{ .limit = 10, .exact = true }), &out);
        try testing.expectEqual(@as(usize, 10), try readFirstBatch(exact.body, &truth_ids, &scores));

        const small = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "small", &q, .{ .limit = 10, .hnsw_ef = 16 }), &out);
        try testing.expectEqual(@as(usize, 10), try readFirstBatch(small.body, &got_ids, &scores));
        if (!std.mem.eql(u64, &truth_ids, &got_ids)) small_mismatch += 1;

        const graph = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "graph", &q, .{ .limit = 10, .hnsw_ef = 16 }), &out);
        var got_n: [10]u64 = undefined;
        const gn = try readFirstBatch(graph.body, &got_n, &scores);
        if (gn != 10 or !std.mem.eql(u64, &truth_ids, &got_n)) graph_mismatch += 1;
    }
    // Under the threshold: exactly the exact answer, every time, at ef=16.
    try testing.expectEqual(@as(usize, 0), small_mismatch);
    // Threshold 0: the graph answered, and this graph is not exact.
    try testing.expect(graph_mismatch > 0);
}

test "e2e: QueryBatch offset pages past the first results" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "off", 2, 3), &out);
    // Point i scores i against [1, 0], so the ranking is 5, 4, 3, 2, 1.
    const ids = [_]u64{ 1, 2, 3, 4, 5 };
    const v = [_][2]f32{ .{ 1, 0 }, .{ 2, 0 }, .{ 3, 0 }, .{ 4, 0 }, .{ 5, 0 } };
    var vecs: [5][]const f32 = undefined;
    for (&vecs, 0..) |*p, i| p.* = &v[i];
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "off", true, &ids, &vecs), &out);

    var got: [8]u64 = undefined;
    var scores: [8]f32 = undefined;
    const q = [_]f32{ 1, 0 };
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "off", &q, .{ .limit = 2, .offset = 2 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 2), try readFirstBatch(resp.body, &got, &scores));
        try testing.expectEqualSlices(u64, &.{ 3, 2 }, got[0..2]);
    }
    // An offset past the end is an empty page, not an error.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "off", &q, .{ .limit = 2, .offset = 10 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 0), try readFirstBatch(resp.body, &got, &scores));
    }
}

test "e2e: QueryBatch limit + offset beyond the result heap is INVALID_ARGUMENT, not a silent clamp" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "lim", 2, 3), &out);
    const ids = [_]u64{ 1, 2 };
    const v0 = [_]f32{ 1, 0 };
    var vecs: [2][]const f32 = .{ &v0, &v0 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "lim", true, &ids, &vecs), &out);

    const m = api.Workspace.max_limit;
    const q = [_]f32{ 1, 0 };
    const cases = [_]struct { limit: u64, offset: ?u64, status: grpc.Status }{
        .{ .limit = 5000, .offset = null, .status = .invalid_argument },
        .{ .limit = m, .offset = 1, .status = .invalid_argument },
        .{ .limit = 1, .offset = std.math.maxInt(u64), .status = .invalid_argument },
        .{ .limit = m, .offset = null, .status = .ok },
        .{ .limit = m - 10, .offset = 10, .status = .ok },
    };
    for (cases) |cs| {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "lim", &q, .{ .limit = cs.limit, .offset = cs.offset }), &out);
        try testing.expectEqual(cs.status, resp.status);
        // Loud, and naming the bound, the way an oversized body is refused.
        if (cs.status != .ok) try testing.expect(std.mem.indexOf(u8, resp.message, "4096") != null);
    }
}

test "e2e: a NaN or infinite component is INVALID_ARGUMENT on upsert and on query" {
    // A NaN score compares false both ways in the result heaps, so one such
    // vector would poison every search that touched it. Qdrant refuses them.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "nan", 2, 3), &out);

    const bad = [_][2]f32{
        .{ 1, std.math.nan(f32) },
        .{ std.math.inf(f32), 0 },
        .{ 0, -std.math.inf(f32) },
    };
    for (bad) |b| {
        const ids = [_]u64{7};
        var vecs: [1][]const f32 = .{&b};
        const up = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "nan", true, &ids, &vecs), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, up.status);
        try testing.expect(std.mem.indexOf(u8, up.message, "NaN") != null);

        const qr = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "nan", &b, .{}), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, qr.status);
        try testing.expect(std.mem.indexOf(u8, qr.message, "NaN") != null);
    }
    // Nothing was written by the refused upserts, and a finite one still works.
    try testing.expectEqual(@as(usize, 0), h.engine.find("nan").?.count());
    const good = [_]f32{ 1, 0 };
    const ids = [_]u64{7};
    var vecs: [1][]const f32 = .{&good};
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "nan", true, &ids, &vecs), &out)).status);
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "nan", &good, .{}), &out)).status);
}

test "e2e: an empty collection name is INVALID_ARGUMENT at create" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;

    const resp = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "", 2, 3), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "collection_name") != null);
    try testing.expect(h.engine.find("") == null);
}

test "e2e: a vector of the wrong dimension is INVALID_ARGUMENT on upsert and on query" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "dim", 4, 3), &out);
    for ([_][]const f32{ &[_]f32{ 1, 0, 0 }, &[_]f32{ 1, 0, 0, 0, 0 } }) |v| {
        const ids = [_]u64{1};
        var vecs: [1][]const f32 = .{v};
        const up = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "dim", true, &ids, &vecs), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, up.status);
        try testing.expect(std.mem.indexOf(u8, up.message, "dimension") != null);

        const qr = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "dim", v, .{}), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, qr.status);
        try testing.expect(std.mem.indexOf(u8, qr.message, "dimension") != null);
    }
    try testing.expectEqual(@as(usize, 0), h.engine.find("dim").?.count());
}

test "e2e: Upsert, QueryBatch and Scroll on a missing collection are NOT_FOUND" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    const v = [_]f32{ 1, 0 };
    const ids = [_]u64{1};
    var vecs: [1][]const f32 = .{&v};
    const up = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "ghost", true, &ids, &vecs), &out);
    try testing.expectEqual(grpc.Status.not_found, up.status);

    const qr = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "ghost", &v, .{}), &out);
    try testing.expectEqual(grpc.Status.not_found, qr.status);

    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "ghost");
    const sc = try c.call("/qdrant.Points/Scroll", w.written(), &out);
    try testing.expectEqual(grpc.Status.not_found, sc.status);
}

/// `buildUpsert` for string (UUID) ids: `PointId.uuid = 2`.
fn buildUpsertUuid(buf: []u8, name: []const u8, ids: []const []const u8, vecs: []const []const f32) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    for (ids, vecs) |id, v| {
        const pt = try w.beginNested(3, 3);
        {
            const idn = try w.beginNested(1, 2);
            try w.writeStringField(2, id);
            try w.endNested(idn);
        }
        try writePointVector(&w, v);
        try w.endNested(pt);
    }
    return w.written();
}

/// The UUID text of every `PointId` in `body` at `path`: the ids of the first
/// `BatchResult` for a QueryBatch response, or of the page for a Scroll
/// response (both nest `PointId` at field 1 of a repeated field). Copies each
/// out, since the response buffer is reused.
fn readUuidIds(body: []const u8, list_field: u32, out_ids: [][36]u8) !usize {
    var r = wire.Reader.init(body);
    var n: usize = 0;
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != list_field) {
            try r.skip(t.wire_type);
            continue;
        }
        var list = try r.nested();
        // QueryBatch: BatchResult { repeated ScoredPoint result = 1 }; Scroll:
        // the repeated RetrievedPoint is the list itself, one per tag.
        if (list_field == 1) {
            var pts: Points = .{ .r = list };
            while (try pts.next()) |point| {
                var sp = point;
                n += try readOneUuid(&sp, out_ids[n..]);
            }
        } else {
            n += try readOneUuid(&list, out_ids[n..]);
        }
    }
    return n;
}

/// Scroll's `next_page_offset` (field 1, a bare `PointId`), copied out.
fn scrollNextUuid(body: []const u8, out_id: *[36]u8) !bool {
    var r = wire.Reader.init(body);
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != 1) {
            try r.skip(t.wire_type);
            continue;
        }
        var idr = try r.nested();
        const s = switch (try msg.PointId.decode(&idr)) {
            .uuid => |u| u,
            .num => return error.ExpectedUuid,
        };
        if (s.len != 36) return error.NotCanonical;
        @memcpy(out_id, s);
        return true;
    }
    return false;
}

fn readOneUuid(sp: *wire.Reader, out_ids: [][36]u8) !usize {
    while (!sp.atEnd()) {
        const st = try sp.tag();
        if (st.field == 1) {
            var idr = try sp.nested();
            const pid = try msg.PointId.decode(&idr);
            const s = switch (pid) {
                .uuid => |u| u,
                .num => return error.ExpectedUuid,
            };
            if (s.len != 36) return error.NotCanonical;
            @memcpy(&out_ids[0], s);
            return 1;
        } else try sp.skip(st.wire_type);
    }
    return 0;
}

test "e2e: UUID ids round-trip through upsert, query and scroll in canonical form" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "uu", 2, 3), &out);

    // Three spellings Qdrant accepts, deliberately not in sorted order, and
    // one canonical id per point so the answers below can be checked by eye:
    // point k scores k against [1, 0].
    const spelled = [_][]const u8{
        "{00000000-0000-4000-8000-000000000003}",
        "urn:uuid:00000000-0000-4000-8000-000000000001",
        "00000000000040008000000000000002",
    };
    const canon = [_][]const u8{
        "00000000-0000-4000-8000-000000000003",
        "00000000-0000-4000-8000-000000000001",
        "00000000-0000-4000-8000-000000000002",
    };
    const v = [_][2]f32{ .{ 3, 0 }, .{ 1, 0 }, .{ 2, 0 } };
    var vecs: [3][]const f32 = undefined;
    for (&vecs, 0..) |*p, i| p.* = &v[i];
    const up = try c.call("/qdrant.Points/Upsert", try buildUpsertUuid(&req_buf, "uu", &spelled, &vecs), &out);
    try testing.expectEqual(grpc.Status.ok, up.status);
    try testing.expectEqual(@as(usize, 3), h.engine.find("uu").?.count());

    // Query: ranked 3, 2, 1, every id in the canonical hyphenated lowercase form.
    var got: [4][36]u8 = undefined;
    {
        const q = [_]f32{ 1, 0 };
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "uu", &q, .{ .limit = 3 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 3), try readUuidIds(resp.body, 1, &got));
        try testing.expectEqualStrings(canon[0], &got[0]);
        try testing.expectEqualStrings(canon[2], &got[1]);
        try testing.expectEqualStrings(canon[1], &got[2]);
    }

    // Scroll: id order, first page of two, cursor to the third, then the rest.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "uu");
        try w.writeVarintField(4, 2);
        const p1 = try c.call("/qdrant.Points/Scroll", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, p1.status);
        try testing.expectEqual(@as(usize, 2), try readUuidIds(p1.body, 2, &got));
        try testing.expectEqualStrings(canon[1], &got[0]);
        try testing.expectEqualStrings(canon[2], &got[1]);
        var next: [36]u8 = undefined;
        try testing.expect(try scrollNextUuid(p1.body, &next));
        try testing.expectEqualStrings(canon[0], &next);

        // Resume from the cursor, spelled the simple way, to show the offset
        // goes through the same lenient parse.
        var w2 = wire.Writer.init(&req_buf);
        try w2.writeStringField(1, "uu");
        {
            const off = try w2.beginNested(3, 2);
            try w2.writeStringField(2, "00000000000040008000000000000003");
            try w2.endNested(off);
        }
        try w2.writeVarintField(4, 2);
        const p2 = try c.call("/qdrant.Points/Scroll", w2.written(), &out);
        try testing.expectEqual(grpc.Status.ok, p2.status);
        try testing.expectEqual(@as(usize, 1), try readUuidIds(p2.body, 2, &got));
        try testing.expectEqualStrings(canon[0], &got[0]);
        try testing.expect(!try scrollNextUuid(p2.body, &next));
    }

    // Upserting under a different spelling of the same id overwrites, it does
    // not add: the forms are one id.
    {
        const again = [_][]const u8{"00000000-0000-4000-8000-000000000003"};
        const nv = [_]f32{ 9, 0 };
        var nvecs: [1][]const f32 = .{&nv};
        const r2 = try c.call("/qdrant.Points/Upsert", try buildUpsertUuid(&req_buf, "uu", &again, &nvecs), &out);
        try testing.expectEqual(grpc.Status.ok, r2.status);
        try testing.expectEqual(@as(usize, 3), h.engine.find("uu").?.count());
    }

    // And a malformed one is still refused.
    {
        const badid = [_][]const u8{"not-a-uuid"};
        const nv = [_]f32{ 1, 0 };
        var nvecs: [1][]const f32 = .{&nv};
        const r3 = try c.call("/qdrant.Points/Upsert", try buildUpsertUuid(&req_buf, "uu", &badid, &nvecs), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, r3.status);
    }
}

test "e2e: every deferred RPC answers UNIMPLEMENTED, names itself, and cites §2" {
    // `Rpc.disposition` groups the routed methods into `implemented`,
    // `deferred`, `legacy_alias` and `unlisted`, and the comment above the
    // dispatch says why the enum is closed: adding a member should be a
    // compile error "rather than a working endpoint that answers UNIMPLEMENTED
    // forever". Nothing checked the other half of that — that everything in
    // `deferred` still *does* answer UNIMPLEMENTED, with the message §12 asks
    // for. `Points/Delete` had a test and the other five did not, so five
    // shipped refusals were unexercised.
    //
    // `CreateFieldIndex` and `SetPayload` were on this list until 2026-09-03,
    // and the first had a bill attached: bfb panics on the refusal rather
    // than degrading, which is why every run passed `--skip-field-indices`
    // and why Qdrant's W12 measured the cost of *this* engine's missing
    // feature (findings 43). Both answer now (`payload.zig`), so they are
    // exercised by the payload tests instead.
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var out: [4096]u8 = undefined;

    const deferred = [_][]const u8{
        "/qdrant.Collections/List",
        "/qdrant.Collections/Update",
        "/qdrant.Points/Get",
    };

    for (deferred) |path| {
        const resp = try c.call(path, &.{}, &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
        // §12: "with a message naming the RPC" — and naming *which* one, since
        // a client reaching several of these cannot tell them apart otherwise.
        try testing.expect(std.mem.indexOf(u8, resp.message, path[1..]) != null);
        // Deferred to a later phase, not a §1 non-goal. Sending a client to
        // "non-goals" for a scheduled RPC is a wrong answer that reads like a
        // right one.
        try testing.expect(std.mem.indexOf(u8, resp.message, "§2") != null);
        try testing.expect(std.mem.indexOf(u8, resp.message, "§1") == null);
        // Trailers-only: a refusal carries no DATA frame.
        try testing.expectEqual(@as(usize, 0), resp.data_frames);
        try testing.expectEqual(@as(usize, 1), resp.headers_frames);
    }
}

test "e2e: a gathered exact batch answers what the same queries answer one at a time" {
    // `runGatheredExact` reads the arena once and scores every query in the
    // batch against each row, instead of one pass per query. The property it
    // has to hold is that nothing about the answers changes, so this asks the
    // server the same questions twice: once as a batch of four, once as four
    // batches of one, which take different paths through the handler.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // `full_scan_threshold` left at Qdrant's default (the test builder sets
    // 0 unless told otherwise), and the collection small enough to sit under
    // it: that makes every query on it exact, and so the batch gathered.
    {
        const body = try buildCreateCollectionWith(&req_buf, "gather", 4, 3, .{ .full_scan_threshold = null });
        const resp = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    var prng = std.Random.DefaultPrng.init(0x6A17);
    const rnd = prng.random();
    const n = 64;
    var vecs: [n][4]f32 = undefined;
    var slices: [n][]const f32 = undefined;
    var ids: [n]u64 = undefined;
    for (0..n) |i| {
        for (&vecs[i]) |*x| x.* = rnd.floatNorm(f32);
        slices[i] = &vecs[i];
        ids[i] = 100 + i;
    }
    {
        const body = try buildUpsert(&req_buf, "gather", true, &ids, &slices);
        const resp = try c.call("/qdrant.Points/Upsert", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    const Parsed = struct {
        // SAFETY: only the first `total` entries are read.
        ids: [8]u64 = undefined,
        // SAFETY: only the first `total` entries are read.
        scores: [8]f32 = undefined,
        // SAFETY: only the first `queries` entries are read.
        per_query: [8]usize = undefined,
        queries: usize = 0,
        total: usize = 0,
    };
    const parse = struct {
        fn go(body: []const u8) !Parsed {
            var p: Parsed = .{};
            var r = Batches.init(body);
            while (try r.next()) |b| {
                var batch = b;
                var this_query: usize = 0;
                while (try batch.nextHit()) |hit| {
                    p.ids[p.total] = hit.id;
                    p.scores[p.total] = hit.score;
                    p.total += 1;
                    this_query += 1;
                }
                p.per_query[p.queries] = this_query;
                p.queries += 1;
            }
            return p;
        }
    }.go;

    // Four queries in one request: the gathered path.
    var qv: [4][4]f32 = undefined;
    var qs: [4][]const f32 = undefined;
    for (0..4) |i| {
        for (&qv[i]) |*x| x.* = rnd.floatNorm(f32);
        qs[i] = &qv[i];
    }
    const limit = 2;
    const before = api.batch.batches_gathered.load(.monotonic);
    const gathered = blk: {
        const body = try buildQueryBatch(&req_buf, "gather", &qs, limit);
        const resp = try c.call("/qdrant.Points/QueryBatch", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        break :blk try parse(resp.body);
    };
    // The batch did take the gathered path.
    try testing.expectEqual(before + 1, api.batch.batches_gathered.load(.monotonic));
    try testing.expectEqual(@as(usize, 4), gathered.queries);
    try testing.expectEqual(@as(usize, 4 * limit), gathered.total);

    // The same four, one request each: the sequential path, since a batch of
    // one is not a gather.
    for (0..4) |i| {
        var one: [1][]const f32 = .{qs[i]};
        const body = try buildQueryBatch(&req_buf, "gather", &one, limit);
        const resp = try c.call("/qdrant.Points/QueryBatch", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const solo = try parse(resp.body);
        try testing.expectEqual(before + 1, api.batch.batches_gathered.load(.monotonic));
        try testing.expectEqual(@as(usize, 1), solo.queries);
        try testing.expectEqual(@as(usize, limit), solo.total);
        for (0..limit) |k| {
            try testing.expectEqual(solo.ids[k], gathered.ids[i * limit + k]);
            try testing.expectEqual(solo.scores[k], gathered.scores[i * limit + k]);
        }
    }
}
