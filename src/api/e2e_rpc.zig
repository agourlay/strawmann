//! End-to-end rpc tests.
const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const api = @import("api.zig");
const core = @import("../core/core.zig");
const sysinfo = @import("../sysinfo.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildUpsert = client_mod.buildUpsert;
const buildQueryBatch = client_mod.buildQueryBatch;
const writePointId = client_mod.writePointId;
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

test "e2e: HealthCheck, the RPC on every connection's critical path" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var out: [4096]u8 = undefined;
    const resp = try c.call("/qdrant.Qdrant/HealthCheck", &.{}, &out);

    try testing.expectEqual(grpc.Status.ok, resp.status);
    // §8.5 T0: the *shape* matters, not only the values. A success is HEADERS,
    // DATA, trailers, two header frames and one data frame.
    try testing.expectEqual(@as(usize, 2), resp.headers_frames);
    try testing.expectEqual(@as(usize, 1), resp.data_frames);
    try testing.expect(resp.saw_end_stream);

    // §2: qdrant-client compares the returned version against its own
    // major/minor, so it must be present and parseable.
    var r = wire.Reader.init(resp.body);
    var title: []const u8 = &.{};
    var version: []const u8 = &.{};
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => title = try r.bytes(),
            2 => version = try r.bytes(),
            else => try r.skip(t.wire_type),
        }
    }
    try testing.expectEqualStrings("strawmann", title);
    try testing.expect(version.len > 0);
    // Must look like `major.minor.patch` or qdrant-client's check misparses.
    try testing.expect(std.mem.count(u8, version, ".") >= 1);
}

test "e2e: the collection lifecycle bfb performs at startup" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;

    // CollectionExists on a collection that does not exist (--create-if-missing).
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "bench");
        const resp = try c.call("/qdrant.Collections/CollectionExists", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);

        var r = wire.Reader.init(resp.body);
        const t = try r.tag();
        try testing.expectEqual(@as(u32, 1), t.field);
        var sub = try r.nested();
        var exists = false;
        while (!sub.atEnd()) {
            const st = try sub.tag();
            if (st.field == 1) exists = try sub.boolean() else try sub.skip(st.wire_type);
        }
        try testing.expect(!exists);
    }

    // Delete (bfb issues this unconditionally during setup).
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "bench");
        const resp = try c.call("/qdrant.Collections/Delete", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    // Create, Cosine, d=8.
    {
        const body = try buildCreateCollection(&req_buf, "bench", 8, 1);
        const resp = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    // Now it exists.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "bench");
        const resp = try c.call("/qdrant.Collections/CollectionExists", w.written(), &out);
        var r = wire.Reader.init(resp.body);
        _ = try r.tag();
        var sub = try r.nested();
        var exists = false;
        while (!sub.atEnd()) {
            const st = try sub.tag();
            if (st.field == 1) exists = try sub.boolean() else try sub.skip(st.wire_type);
        }
        try testing.expect(exists);
    }

    // §2: the `wait_index` poll loop reads CollectionInfo and requires
    // status == Green three consecutive times, with optimizer_status Ok.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "bench");
        const resp = try c.call("/qdrant.Collections/Get", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);

        var r = wire.Reader.init(resp.body);
        const t = try r.tag();
        try testing.expectEqual(@as(u32, 1), t.field);
        var info = try r.nested();

        var status: u64 = 0;
        var optimizer_ok = false;
        var saw_optimizer = false;
        var points: ?u64 = null;
        var segments: u64 = 0;
        while (!info.atEnd()) {
            const it = try info.tag();
            switch (it.field) {
                1 => status = try info.varint(),
                2 => {
                    saw_optimizer = true;
                    var os = try info.nested();
                    while (!os.atEnd()) {
                        const ot = try os.tag();
                        if (ot.field == 1) optimizer_ok = try os.boolean() else try os.skip(ot.wire_type);
                    }
                },
                4 => segments = try info.varint(),
                9 => points = try info.varint(),
                else => try info.skip(it.wire_type),
            }
        }
        try testing.expectEqual(@as(u64, 1), status); // Green
        try testing.expect(saw_optimizer);
        try testing.expect(optimizer_ok);
        // Present and zero, not absent: `points_count` is `optional uint64`
        // and Qdrant always sends it. The assertion used to compare against
        // the decoder's own initialiser and could not fail.
        try testing.expectEqual(@as(?u64, 0), points);
        try testing.expectEqual(@as(u64, 1), segments); // §2's declared gap
    }
}

test "e2e: upsert then QueryBatch returns the true nearest neighbours" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Dot metric (3) so the expected ordering is easy to state exactly.
    {
        const body = try buildCreateCollection(&req_buf, "bench", 4, 3);
        const resp = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    const vecs = [_][4]f32{
        .{ 1, 0, 0, 0 },
        .{ 0.9, 0.1, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0.5, 0.5, 0, 0 },
    };
    var slices: [5][]const f32 = undefined;
    for (&slices, 0..) |*s, i| s.* = &vecs[i];
    const ids = [_]u64{ 10, 11, 12, 13, 14 };

    {
        const body = try buildUpsert(&req_buf, "bench", true, &ids, &slices);
        const resp = try c.call("/qdrant.Points/Upsert", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);

        // PointsOperationResponse { UpdateResult result = 1 { op_id, status } }
        var r = wire.Reader.init(resp.body);
        const t = try r.tag();
        try testing.expectEqual(@as(u32, 1), t.field);
        var ur = try r.nested();
        var status: u64 = 0;
        while (!ur.atEnd()) {
            const ut = try ur.tag();
            if (ut.field == 2) status = try ur.varint() else try ur.skip(ut.wire_type);
        }
        // wait: true -> Completed (2).
        try testing.expectEqual(@as(u64, 2), status);
    }

    // Query [1,0,0,0]: expect 10 (dot 1.0), 11 (0.9), 14 (0.5).
    {
        const q = [_]f32{ 1, 0, 0, 0 };
        var qs: [1][]const f32 = .{&q};
        const body = try buildQueryBatch(&req_buf, "bench", &qs, 3);
        const resp = try c.call("/qdrant.Points/QueryBatch", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);

        // QueryBatchResponse { repeated BatchResult result = 1 }
        var r = wire.Reader.init(resp.body);
        const t = try r.tag();
        try testing.expectEqual(@as(u32, 1), t.field);
        var batch: Points = .{ .r = try r.nested() };

        var got_ids: [8]u64 = undefined;
        var got_scores: [8]f32 = undefined;
        var n: usize = 0;
        while (try batch.nextHit()) |hit| : (n += 1) {
            got_ids[n] = hit.id;
            got_scores[n] = hit.score;
        }

        try testing.expectEqual(@as(usize, 3), n);
        try testing.expectEqual(@as(u64, 10), got_ids[0]);
        try testing.expectEqual(@as(u64, 11), got_ids[1]);
        try testing.expectEqual(@as(u64, 14), got_ids[2]);
        try testing.expectApproxEqAbs(@as(f32, 1.0), got_scores[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.9), got_scores[1], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.5), got_scores[2], 1e-6);
    }
}

test "e2e: §8.3 Euclid returns the square root while ranking on the square" {
    // The trap that would otherwise show up as a structured error distribution
    // in the differ. Ranking must be by increasing distance and the returned
    // score must be the distance itself, not its square and not its negation.
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "e", 4, 2), &out);

    const vecs = [_][4]f32{
        .{ 3, 4, 0, 0 }, // distance 5 from origin
        .{ 1, 0, 0, 0 }, // distance 1
        .{ 0, 0, 6, 8 }, // distance 10
    };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*s, i| s.* = &vecs[i];
    const ids = [_]u64{ 1, 2, 3 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "e", true, &ids, &slices), &out);

    const q = [_]f32{ 0, 0, 0, 0 };
    var qs: [1][]const f32 = .{&q};
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "e", &qs, 3), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    var batch = try Points.first(resp.body);
    var got_ids: [4]u64 = undefined;
    var got_scores: [4]f32 = undefined;
    var n: usize = 0;
    while (try batch.nextHit()) |hit| : (n += 1) {
        got_ids[n] = hit.id;
        got_scores[n] = hit.score;
    }

    try testing.expectEqual(@as(usize, 3), n);
    // Nearest first, by actual distance.
    try testing.expectEqual(@as(u64, 2), got_ids[0]);
    try testing.expectEqual(@as(u64, 1), got_ids[1]);
    try testing.expectEqual(@as(u64, 3), got_ids[2]);
    // Returned scores are distances, not squared distances.
    try testing.expectApproxEqAbs(@as(f32, 1.0), got_scores[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 5.0), got_scores[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 10.0), got_scores[2], 1e-6);
}

test "e2e: §1 non-goals return UNIMPLEMENTED naming the construct" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;

    // An RPC we do not implement, listed in §2 against a later phase.
    //
    // §12 asks for UNIMPLEMENTED "with a message naming the RPC", and the
    // message has to name *which* one: bfb reaches half a dozen unimplemented
    // paths and a generic string sends the reader back to the client's source
    // to work out which call failed.
    {
        const resp = try c.call("/qdrant.Points/Get", &.{}, &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "qdrant.Points/Get") != null);
        // Deferred, not refused. Sending a client to "§1 non-goals" for a
        // scheduled RPC is a wrong answer that reads like a right one.
        try testing.expect(std.mem.indexOf(u8, resp.message, "§2") != null);
        try testing.expect(std.mem.indexOf(u8, resp.message, "§1") == null);
        // Trailers-only: no DATA frame at all.
        try testing.expectEqual(@as(usize, 0), resp.data_frames);
        try testing.expectEqual(@as(usize, 1), resp.headers_frames);
    }

    // An RPC that is genuinely a §1 non-goal, not a deferred phase, must be
    // attributed to §1 instead.
    {
        const resp = try c.call("/qdrant.Snapshots/Create", &.{}, &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "qdrant.Snapshots/Create") != null);
        try testing.expect(std.mem.indexOf(u8, resp.message, "§1") != null);
    }

    // A fusion query with nothing to fuse: Qdrant's INVALID_ARGUMENT.
    {
        _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "u", 4, 3), &out);

        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "u");
        const qp = try w.beginNested(2, 3);
        try w.writeStringField(1, "u");
        const query = try w.beginNested(3, 3);
        try w.writeVarintFieldAlways(6, 0); // Query.fusion
        try w.endNested(query);
        try w.endNested(qp);

        const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "prefetch") != null);
    }

    // Qdrant dev's BM25 `text` query reaches the text path (it was skipped as
    // an unknown field, then refused by name while unbuilt): on a field with
    // no scoring text index, Qdrant's INVALID_ARGUMENT.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "u");
        const qp = try w.beginNested(2, 3);
        try w.writeStringField(1, "u");
        const query = try w.beginNested(3, 3);
        const text = try w.beginNested(12, 2); // Query.text
        try w.writeStringField(1, "alpha gamma"); // TextQuery.query
        try w.endNested(text);
        try w.endNested(query);
        try w.writeStringField(4, "body"); // using: the payload field
        try w.endNested(qp);

        const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "scoring text index") != null);
    }

    // One sparse space is served (`core/sparse.zig`); a second is refused at
    // create rather than at the first upsert that names it. An empty
    // `sparse_vectors_config` declares nothing and is accepted.
    for ([_]usize{ 2, 0 }) |declared| {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, if (declared > 0) "sparse" else "sparse_empty");
        const vc = try w.beginNested(10, 2);
        const vp = try w.beginNested(1, 2);
        try w.writeVarintField(1, 4);
        try w.writeVarintField(2, 3);
        try w.endNested(vp);
        try w.endNested(vc);
        const svc = try w.beginNested(16, 2); // sparse_vectors_config
        for (0..declared) |i| {
            const entry = try w.beginNested(1, 2); // map entry
            try w.writeStringField(1, if (i == 0) "bm25" else "splade");
            try w.endNested(entry);
        }
        try w.endNested(svc);

        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        if (declared > 1) {
            try testing.expectEqual(grpc.Status.unimplemented, resp.status);
            try testing.expect(std.mem.indexOf(u8, resp.message, "more than one sparse vector space") != null);
        } else {
            try testing.expectEqual(grpc.Status.ok, resp.status);
        }
    }

    // Filtering is phase 3 and must not be silently ignored, ignoring it would
    // return more results than asked for and quietly invalidate W12. An
    // *empty* `Filter{}` carries no condition, though, and Qdrant answers it
    // as no filter; it used to be refused here too, and this test pinned that.
    for ([_]bool{ false, true }) |with_condition| {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "u");
        const qp = try w.beginNested(2, 3);
        try w.writeStringField(1, "u");
        {
            const query = try w.beginNested(3, 3);
            const nearest = try w.beginNested(1, 3);
            const dv = try w.beginNested(2, 3);
            try w.writePackedFloats(1, &[_]f32{ 1, 0, 0, 0 });
            try w.endNested(dv);
            try w.endNested(nearest);
            try w.endNested(query);
        }
        {
            const f = try w.beginNested(5, 2); // filter (VERIFIED: field 5)
            if (with_condition) {
                // `Filter.must = 2`, one `Condition { FieldCondition field = 1 }`
                // with a key: the smallest filter that actually filters.
                const cond = try w.beginNested(2, 2);
                const fc = try w.beginNested(1, 2);
                try w.writeStringField(1, "k");
                try w.endNested(fc);
                try w.endNested(cond);
            }
            try w.endNested(f);
        }
        try w.endNested(qp);

        const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
        if (with_condition) {
            // A `FieldCondition` with a key and no `match` is not a filter
            // this engine can evaluate, and not one Qdrant accepts either.
            try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
            try testing.expect(std.mem.indexOf(u8, resp.message, "FieldCondition without a match") != null);
        } else {
            try testing.expectEqual(grpc.Status.ok, resp.status);
        }
    }

    // `params.indexed_only` asks to skip the unindexed tail, which this
    // engine cannot do; ignoring it would return points the client asked not
    // to see, so it is refused by name like `hnsw_config.on_disk`.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "u");
        const qp = try w.beginNested(2, 3);
        try w.writeStringField(1, "u");
        {
            const query = try w.beginNested(3, 3);
            const nearest = try w.beginNested(1, 3);
            const dv = try w.beginNested(2, 3);
            try w.writePackedFloats(1, &[_]f32{ 1, 0, 0, 0 });
            try w.endNested(dv);
            try w.endNested(nearest);
            try w.endNested(query);
        }
        {
            const params = try w.beginNested(6, 2);
            try w.writeBoolField(4, true); // indexed_only
            try w.endNested(params);
        }
        try w.endNested(qp);
        const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
        try testing.expectEqualStrings("params.indexed_only", resp.message);
    }

    // The legacy single-query spellings are aliases of QueryBatch, not §1
    // non-goals, and the message has to point a client at the right endpoint.
    for ([_][]const u8{ "/qdrant.Points/Search", "/qdrant.Points/SearchBatch" }) |path| {
        const resp = try c.call(path, &.{}, &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, path[1..]) != null);
        try testing.expect(std.mem.indexOf(u8, resp.message, "QueryBatch") != null);
        try testing.expect(std.mem.indexOf(u8, resp.message, "§1") == null);
    }
}

test "e2e: unknown collection is NOT_FOUND, not a hang" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1024]u8 = undefined;
    var out: [4096]u8 = undefined;
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "nope");

    const resp = try c.call("/qdrant.Collections/Get", w.written(), &out);
    try testing.expectEqual(grpc.Status.not_found, resp.status);
}

test "e2e: many sequential RPCs on one connection (bfb's -c 1 default)" {
    // §6.1: "`-c 1` is the bfb default. One connection means all concurrency is
    // multiplexed over a single TCP stream." This exercises stream-slot reuse
    // and HPACK dynamic-table continuity across many requests.
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "many", 4, 3), &out);

    // Well beyond `streams_per_conn = 4`, so slots must be recycled.
    for (0..64) |i| {
        const v = [_]f32{ @floatFromInt(i), 1, 2, 3 };
        var slices: [1][]const f32 = .{&v};
        const one = [_]u64{i};
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "many", true, &one, &slices), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "many");
    const info = try c.call("/qdrant.Collections/Get", w.written(), &out);
    var r = wire.Reader.init(info.body);
    _ = try r.tag();
    var sub = try r.nested();
    var points: u64 = 0;
    while (!sub.atEnd()) {
        const t = try sub.tag();
        if (t.field == 9) points = try sub.varint() else try sub.skip(t.wire_type);
    }
    try testing.expectEqual(@as(u64, 64), points);
}

test "e2e: a batch of queries returns one BatchResult per query, in order" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "b", 4, 3), &out);

    const vecs = [_][4]f32{ .{ 1, 0, 0, 0 }, .{ 0, 1, 0, 0 }, .{ 0, 0, 1, 0 } };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*s, i| s.* = &vecs[i];
    const ids = [_]u64{ 100, 200, 300 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "b", true, &ids, &slices), &out);

    // Three queries, each of which should return its own vector first.
    const q0 = [_]f32{ 1, 0, 0, 0 };
    const q1 = [_]f32{ 0, 1, 0, 0 };
    const q2 = [_]f32{ 0, 0, 1, 0 };
    var qs: [3][]const f32 = .{ &q0, &q1, &q2 };

    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "b", &qs, 1), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    var r = Batches.init(resp.body);
    var first_ids: [8]u64 = undefined;
    var batches: usize = 0;
    while (try r.next()) |b| : (batches += 1) {
        var batch = b;
        while (try batch.nextHit()) |hit| first_ids[batches] = hit.id;
    }

    try testing.expectEqual(@as(usize, 3), batches);
    try testing.expectEqual(@as(u64, 100), first_ids[0]);
    try testing.expectEqual(@as(u64, 200), first_ids[1]);
    try testing.expectEqual(@as(u64, 300), first_ids[2]);
}

/// Read every `BatchResult` of a `QueryBatchResponse`: `ids[k][..]` and
/// `scores[k][..]` for batch k, `counts[k]` how many. Returns the batch count.
fn readAllBatches(body: []const u8, ids: [][]u64, scores: [][]f32, counts: []usize) !usize {
    var r = Batches.init(body);
    var b: usize = 0;
    while (try r.next()) |pts| : (b += 1) {
        var batch = pts;
        var n: usize = 0;
        while (try batch.nextHit()) |hit| : (n += 1) {
            if (b < ids.len and n < ids[b].len) {
                ids[b][n] = hit.id;
                scores[b][n] = hit.score;
            }
        }
        if (b < counts.len) counts[b] = n;
    }
    return b;
}

/// Create `name` (d=16, Euclid), upsert `n` random vectors under ids 0..n,
/// wait until the collection is Green, and return the stored vectors.
fn fillIndexed(alloc: std.mem.Allocator, c: *Client, name: []const u8, n: usize, seed: u64) ![]f32 {
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, name, 16, 2), &out);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const stored = try alloc.alloc(f32, n * 16);
    errdefer alloc.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    var batch_ids: [50]u64 = undefined;
    var batch_vecs: [50][]const f32 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 50) {
        const m = @min(50, n - i);
        for (0..m) |j| {
            batch_ids[j] = i + j;
            batch_vecs[j] = stored[(i + j) * 16 ..][0..16];
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, name, true, batch_ids[0..m], batch_vecs[0..m]), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    // Green three times, the way bfb polls; a build racing the queries
    // below would make graph and brute-force answers differ mid-test.
    _ = try waitGreen(c, name, &req_buf, &out);
    return stored;
}

test "e2e: a QueryBatch fanned out across workers answers exactly what one query per request does" {
    // The dispatching worker used to run a batch's queries one after
    // another on its own core. Now queries 1..n-1 go back on the worker
    // queue and run wherever they are picked up (`batch.BatchJob`), so
    // the property to pin is that nothing about the answer changed: same
    // ids, same scores, same order per query, and the batches in wire order.
    try batchAnswersAsSingles(true);
}

test "e2e: a QueryBatch with --no-batch-fanout runs on one worker and answers the same" {
    // The A/B arm for laion W5 at 0.86x (1109): under W4's load the fan-out
    // spreads a batch over every worker's cache, and Qdrant runs one
    // segment's batch on one thread.
    try batchAnswersAsSingles(false);
}

fn batchAnswersAsSingles(fan_out: bool) !void {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    h.engine.batch_fanout = fan_out;
    var c = try Client.connect(h.port);
    defer c.close();

    const n = 600;
    const stored = try fillIndexed(testing.allocator, &c, "fan", n, 0xfa17);
    defer testing.allocator.free(stored);

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    const k = 7;
    const nq = 64;

    // One query per request: the reference.
    var ref_ids: [nq][k]u64 = undefined;
    var ref_scores: [nq][k]f32 = undefined;
    var ref_counts: [nq]usize = undefined;
    var qs: [nq][]const f32 = undefined;
    for (0..nq) |qi| {
        qs[qi] = stored[((qi * 13 + 5) % n) * 16 ..][0..16];
        var one: [1][]const f32 = .{qs[qi]};
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "fan", &one, k), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        var ids: [1][]u64 = .{&ref_ids[qi]};
        var scores: [1][]f32 = .{&ref_scores[qi]};
        var counts: [1]usize = undefined;
        try testing.expectEqual(@as(usize, 1), try readAllBatches(resp.body, &ids, &scores, &counts));
        ref_counts[qi] = counts[0];
        try testing.expectEqual(@as(usize, k), counts[0]);
        // The query is a stored vector, so it leads its own result.
        try testing.expectEqual(@as(u64, (qi * 13 + 5) % n), ref_ids[qi][0]);
    }

    // The same 64 as one batch, fanned out unless the engine says not to.
    const before = api.batch.batches_fanned_out.load(.monotonic);
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "fan", &qs, k), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(before + @intFromBool(fan_out), api.batch.batches_fanned_out.load(.monotonic));
    var got_ids: [nq][k]u64 = undefined;
    var got_scores: [nq][k]f32 = undefined;
    var got_counts: [nq]usize = undefined;
    var ids_v: [nq][]u64 = undefined;
    var scores_v: [nq][]f32 = undefined;
    for (0..nq) |i| {
        ids_v[i] = &got_ids[i];
        scores_v[i] = &got_scores[i];
    }
    try testing.expectEqual(@as(usize, nq), try readAllBatches(resp.body, &ids_v, &scores_v, &got_counts));
    for (0..nq) |qi| {
        try testing.expectEqual(ref_counts[qi], got_counts[qi]);
        try testing.expectEqualSlices(u64, &ref_ids[qi], &got_ids[qi]);
        try testing.expectEqualSlices(f32, &ref_scores[qi], &got_scores[qi]);
    }
    // And `time` is still on the wire (field 2, fixed64) for the detached
    // completion, appended by the finishing worker rather than the loop.
    {
        var r = wire.Reader.init(resp.body);
        var saw_time = false;
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == 2 and t.wire_type == .fixed64) {
                const secs: f64 = @bitCast(try r.fixed64());
                try testing.expect(secs > 0 and secs < 10);
                saw_time = true;
            } else try r.skip(t.wire_type);
        }
        try testing.expect(saw_time);
    }
}

test "e2e: a batch that does not fit its request buffer's spare bytes runs sequentially, unchanged" {
    // The job lives after the body in the stream's request buffer; a
    // buffer too small for it must not refuse the batch, only stop
    // parallelising it. 8 KiB leaves less than the job header, so nothing
    // fans out and the answers are the same.
    var h = try Harness.startWith(testing.allocator, 8192);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    const n = 200;
    const stored = try fillIndexed(testing.allocator, &c, "seq", n, 0x5e9);
    defer testing.allocator.free(stored);

    var req_buf: [8192]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    const nq = 8;
    var qs: [nq][]const f32 = undefined;
    for (0..nq) |qi| qs[qi] = stored[(qi * 17 % n) * 16 ..][0..16];
    const before = api.batch.batches_fanned_out.load(.monotonic);
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "seq", &qs, 3), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(before, api.batch.batches_fanned_out.load(.monotonic));
    var ids: [nq][3]u64 = undefined;
    var scores: [nq][3]f32 = undefined;
    var counts: [nq]usize = undefined;
    var ids_v: [nq][]u64 = undefined;
    var scores_v: [nq][]f32 = undefined;
    for (0..nq) |i| {
        ids_v[i] = &ids[i];
        scores_v[i] = &scores[i];
    }
    try testing.expectEqual(@as(usize, nq), try readAllBatches(resp.body, &ids_v, &scores_v, &counts));
    for (0..nq) |qi| try testing.expectEqual(@as(u64, qi * 17 % n), ids[qi][0]);
}

test "e2e: a point with an empty vectors message is refused for having no vector" {
    // `Vectors` is a oneof; neither field set used to read as the named
    // case and came back "named vector spaces (phase 2)".
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "nv", 4, 2), &out);

    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "nv");
    try w.writeBoolField(2, true);
    const pt = try w.beginNested(3, 3);
    try writePointId(&w, 7);
    const vs = try w.beginNested(4, 3);
    try w.endNested(vs);
    try w.endNested(pt);
    const resp = try c.call("/qdrant.Points/Upsert", w.written(), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "no vector") != null);
}

test "e2e: one refused query fails the whole fanned-out batch, as Qdrant does" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    const n = 300;
    const stored = try fillIndexed(testing.allocator, &c, "bad", n, 0xbad);
    defer testing.allocator.free(stored);

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    const nq = 40;
    var qs: [nq][]const f32 = undefined;
    for (0..nq) |qi| qs[qi] = stored[(qi % n) * 16 ..][0..16];
    // Query 20 has the wrong dimension: refused by name, whichever worker
    // meets it, and the batch carries no partial result.
    const short = [_]f32{ 1, 2, 3 };
    qs[20] = &short;
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "bad", &qs, 5), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "dimension") != null);
    try testing.expectEqual(@as(usize, 0), resp.body.len);
}

test "e2e: fanned-out batches from concurrent connections interleave on the pool and stay correct" {
    // Two connections each send batches back to back while two workers
    // serve both; sub-requests of one batch queue behind pieces of the
    // other. Every answer must still lead with the query's own id.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    const n = 400;
    // Filled through a connection that is closed before the runners start:
    // the harness has two connection slots and each runner wants one.
    const stored = blk: {
        var c0 = try Client.connect(h.port);
        defer c0.close();
        break :blk try fillIndexed(testing.allocator, &c0, "mix", n, 0x1e5);
    };
    defer testing.allocator.free(stored);

    const Runner = struct {
        fn run(port: u16, vecs: []const f32, seed: usize, failures: *std.atomic.Value(u32)) void {
            var c = Client.connect(port) catch {
                _ = failures.fetchAdd(1, .monotonic);
                return;
            };
            defer c.close();
            var req_buf: [1 << 17]u8 = undefined;
            var out: [1 << 17]u8 = undefined;
            const nq = 24;
            var qs: [nq][]const f32 = undefined;
            var expect: [nq]u64 = undefined;
            for (0..40) |round| {
                for (0..nq) |qi| {
                    const id = (round * 31 + qi * 7 + seed) % n;
                    qs[qi] = vecs[id * 16 ..][0..16];
                    expect[qi] = id;
                }
                const body = buildQueryBatch(&req_buf, "mix", &qs, 3) catch {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                };
                const resp = c.call("/qdrant.Points/QueryBatch", body, &out) catch {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                };
                if (resp.status != .ok) {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                }
                var ids: [nq][3]u64 = undefined;
                var scores: [nq][3]f32 = undefined;
                var counts: [nq]usize = undefined;
                var ids_v: [nq][]u64 = undefined;
                var scores_v: [nq][]f32 = undefined;
                for (0..nq) |i| {
                    ids_v[i] = &ids[i];
                    scores_v[i] = &scores[i];
                }
                const got = readAllBatches(resp.body, &ids_v, &scores_v, &counts) catch 0;
                if (got != nq) {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                }
                for (0..nq) |qi| {
                    if (counts[qi] != 3 or ids[qi][0] != expect[qi]) {
                        _ = failures.fetchAdd(1, .monotonic);
                        return;
                    }
                }
            }
        }
    };
    var failures = std.atomic.Value(u32).init(0);
    const before = api.batch.batches_fanned_out.load(.monotonic);
    var t1 = try std.Thread.spawn(.{}, Runner.run, .{ h.port, stored, @as(usize, 1), &failures });
    var t2 = try std.Thread.spawn(.{}, Runner.run, .{ h.port, stored, @as(usize, 2), &failures });
    t1.join();
    t2.join();
    try testing.expectEqual(@as(u32, 0), failures.load(.monotonic));
    try testing.expectEqual(before + 80, api.batch.batches_fanned_out.load(.monotonic));
}

test "e2e: §2 wait_index, Yellow while building, Green once indexed" {
    // §2: "After upload, bfb polls `collection_info` once per second and
    // requires `status == Green` **three consecutive times**." The server must
    // therefore not report Green until the graph actually exists, §2 again:
    // "we must report `Green` only when actually indexed or the comparison is
    // meaningless."
    var h = try Harness.start(testing.allocator);
    defer h.stop();

    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "idx", 16, 2), &out);

    // Upload enough points that a graph is worth building.
    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rnd = prng.random();
    const n = 600;
    var stored = try testing.allocator.alloc(f32, n * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);

    {
        var batch_ids: [50]u64 = undefined;
        var batch_vecs: [50][]const f32 = undefined;
        var i: usize = 0;
        while (i < n) : (i += 50) {
            for (0..50) |j| {
                batch_ids[j] = i + j;
                batch_vecs[j] = stored[(i + j) * 16 ..][0..16];
            }
            const body = try buildUpsert(&req_buf, "idx", true, &batch_ids, &batch_vecs);
            const resp = try c.call("/qdrant.Points/Upsert", body, &out);
            try testing.expectEqual(grpc.Status.ok, resp.status);
        }
    }

    // Poll exactly the way bfb does: read status until Green three times.
    const readStatus = struct {
        fn f(cl: *Client, rb: []u8, ob: []u8) !struct { status: u64, indexed: u64 } {
            var w = wire.Writer.init(rb);
            try w.writeStringField(1, "idx");
            const resp = try cl.call("/qdrant.Collections/Get", w.written(), ob);
            var r = wire.Reader.init(resp.body);
            _ = try r.tag();
            var info = try r.nested();
            var status: u64 = 0;
            var indexed: u64 = 0;
            while (!info.atEnd()) {
                const t = try info.tag();
                switch (t.field) {
                    1 => status = try info.varint(),
                    10 => indexed = try info.varint(),
                    else => try info.skip(t.wire_type),
                }
            }
            return .{ .status = status, .indexed = indexed };
        }
    }.f;

    // Bounded by time, as `waitGreen` is: under the whole suite's load the
    // build outlasted 2,000 back-to-back polls (the 12-14 gate).
    const deadline = sysinfo.monotonicNs() + 120 * std.time.ns_per_s;
    var greens: usize = 0;
    while (greens < 3 and sysinfo.monotonicNs() < deadline) {
        const st = try readStatus(&c, &req_buf, &out);
        if (st.status == 1) {
            greens += 1;
            // Green must mean genuinely indexed, not merely "no build running".
            try testing.expectEqual(@as(u64, n), st.indexed);
        } else {
            greens = 0;
        }
    }
    try testing.expectEqual(@as(usize, 3), greens);
    // Yellow polls are informational: on a fast host the build can finish
    // before the first poll, so observing Yellow is not guaranteed. The
    // property §2 actually depends on is the one asserted in the loop, Green
    // never appears with `indexed < n`, and its complement: once Green with
    // nothing written since, it *stays* Green. bfb needs three in a row, and
    // a status that flickered back to Yellow would never satisfy it.
    for (0..20) |_| {
        const st = try readStatus(&c, &req_buf, &out);
        try testing.expectEqual(@as(u64, 1), st.status);
        try testing.expectEqual(@as(u64, n), st.indexed);
    }

    // And the indexed collection answers queries with high recall.
    const k = 10;
    var hits: usize = 0;
    const queries = 40;
    for (0..queries) |qi| {
        const q = stored[(qi * 7 % n) * 16 ..][0..16];
        var qs: [1][]const f32 = .{q};
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "idx", &qs, k), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);

        // Truth: the query is a stored vector, so its own id must come back.
        var batch = try Points.first(resp.body);
        var first_id: u64 = std.math.maxInt(u64);
        var got: usize = 0;
        while (try batch.nextHit()) |hit| : (got += 1) {
            if (got == 0) first_id = hit.id;
        }
        try testing.expectEqual(@as(usize, k), got);
        if (first_id == @as(u64, qi * 7 % n)) hits += 1;
    }
    // §8.6's self-retrieval canary, through the full stack. §8.6 is explicit
    // that "under ANN this becomes a recall canary rather than an assertion",
    // so this is a threshold rather than a demand for perfection, an occasional
    // miss is HNSW behaving normally, while a low rate means the graph is not
    // navigable.
    const self_rate = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries));
    try testing.expect(self_rate >= 0.9);
}

test "e2e: exact search bypasses the index and matches brute force" {
    // §6.5: the exact path is the recall ground truth, so going through the
    // graph would make W9 measure the wrong thing.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "ex", 8, 3), &out);

    var prng = std.Random.DefaultPrng.init(0x1122);
    const rnd = prng.random();
    const n = 200;
    var stored = try testing.allocator.alloc(f32, n * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);

    var ids: [200]u64 = undefined;
    var vecs: [200][]const f32 = undefined;
    for (0..n) |i| {
        ids[i] = i;
        vecs[i] = stored[i * 8 ..][0..8];
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "ex", true, &ids, &vecs), &out);

    // Wait for the graph, or "bypasses the index" tests nothing: with no
    // index the exact path and the default path are the same brute force.
    _ = try waitGreen(&c, "ex", &req_buf, &out);
    try testing.expectEqual(@as(u64, n), (try getInfo(&c, "ex", &req_buf, &out)).indexed);
    try testing.expectEqual(core.collection.IndexState.ready, h.engine.find("ex").?.index_state.load(.acquire));

    // Build a QueryBatch with params.exact = true.
    const q = stored[0..8];
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "ex");
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, "ex");
    {
        const query = try w.beginNested(3, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3); // VectorInput.dense (VERIFIED)
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(query);
    }
    {
        const params = try w.beginNested(6, 2);
        try w.writeBoolField(2, true); // exact
        try w.endNested(params);
    }
    try w.writeVarintFieldAlways(8, 5); // limit (VERIFIED: field 8)
    try w.endNested(qp);

    const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    // Compute the true top-5 by dot product independently.
    var truth: [200]struct { id: u64, s: f64 } = undefined;
    for (0..n) |i| {
        var acc: f64 = 0;
        for (0..8) |d| acc += @as(f64, q[d]) * @as(f64, stored[i * 8 + d]);
        truth[i] = .{ .id = i, .s = acc };
    }
    std.mem.sort(@TypeOf(truth[0]), &truth, {}, struct {
        fn lt(_: void, a: @TypeOf(truth[0]), b: @TypeOf(truth[0])) bool {
            return a.s > b.s;
        }
    }.lt);

    var batch = try Points.first(resp.body);
    var idx: usize = 0;
    while (try batch.nextHit()) |hit| : (idx += 1) {
        try testing.expectEqual(truth[idx].id, hit.id);
    }
    try testing.expectEqual(@as(usize, 5), idx);

    // The same query through the graph. Its answer is allowed to differ (it
    // is approximate, and that is the point of having an exact path to
    // measure it against), but the exact answer above was the truth *without*
    // consulting it, and the graph's answer must at least be a plausible one:
    // five results, led by the query's own vector.
    {
        var qs: [1][]const f32 = .{q};
        const aresp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "ex", &qs, 5), &out);
        try testing.expectEqual(grpc.Status.ok, aresp.status);
        var aids: [5]u64 = undefined;
        var ascores: [5]f32 = undefined;
        try testing.expectEqual(@as(usize, 5), try readFirstBatch(aresp.body, &aids, &ascores));
        try testing.expectEqual(truth[0].id, aids[0]);
    }
}

test "e2e: §6.7 quantization is configured on the collection and used for search" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    // CreateCollection with a scalar quantization_config (field 8 on
    // CreateCollection, `ScalarQuantization` = field 1 of the oneof).
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "q");
        {
            const vc = try w.beginNested(10, 2); // vectors_config (VERIFIED)
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 16); // size
            try w.writeVarintField(2, 3); // Dot
            {
                // Nested `hnsw_config { full_scan_threshold = 0 }`: 300
                // points would otherwise be plain-scanned, see
                // `buildCreateCollectionDt`.
                const hc = try w.beginNested(3, 2);
                try w.writeVarintFieldAlways(3, 0);
                try w.endNested(hc);
            }
            {
                const qc = try w.beginNested(4, 2); // quantization_config
                const sq = try w.beginNested(1, 2); // scalar
                try w.writeVarintField(1, 1); // QuantizationType::Int8
                try w.endNested(sq);
                try w.endNested(qc);
            }
            try w.endNested(p);
            try w.endNested(vc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    // Upload, then wait for Green so the codes exist.
    var prng = std.Random.DefaultPrng.init(0x9911);
    const rnd = prng.random();
    const n = 300;
    const stored = try testing.allocator.alloc(f32, n * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);

    {
        var ids: [300]u64 = undefined;
        var vecs: [300][]const f32 = undefined;
        for (0..n) |i| {
            ids[i] = i;
            vecs[i] = stored[i * 16 ..][0..16];
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "q", true, &ids, &vecs), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    _ = try waitGreen(&c, "q", &req_buf, &out);

    // "Configured on the collection": the request's scalar config reached
    // the collection, and Green means the codes were actually built, so the
    // search below is the two-stage path (`coll.quant != null and !exact`
    // in `search.searchOne`) and not the fp32 one.
    {
        const info = try getInfo(&c, "q", &req_buf, &out);
        try testing.expectEqual(@as(u64, 1), info.quant_kind);
        const coll = h.engine.find("q").?;
        try testing.expectEqual(@import("../quant/quant.zig").Mode.scalar, coll.quant_mode);
        try testing.expect(coll.quant.load(.acquire) != null);
    }

    // Query with oversampling + rescore, the configuration §6.7 recommends.
    {
        const q = stored[0..16];
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "q");
        const qp = try w.beginNested(2, 3);
        try w.writeStringField(1, "q");
        {
            const query = try w.beginNested(3, 3);
            const nearest = try w.beginNested(1, 3);
            const dv = try w.beginNested(2, 3);
            try w.writePackedFloats(1, q);
            try w.endNested(dv);
            try w.endNested(nearest);
            try w.endNested(query);
        }
        {
            const params = try w.beginNested(6, 2);
            try w.writeVarintField(1, 128); // hnsw_ef
            const qsp = try w.beginNested(3, 2);
            try w.writeBoolField(2, true); // rescore
            try w.writeDoubleField(3, 8.0); // oversampling
            try w.endNested(qsp);
            try w.endNested(params);
        }
        try w.writeVarintFieldAlways(8, 5);
        try w.endNested(qp);

        const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);

        var batch = try Points.first(resp.body);
        var first: u64 = std.math.maxInt(u64);
        var got: usize = 0;
        while (try batch.nextHit()) |hit| : (got += 1) {
            if (got == 0) first = hit.id;
        }
        try testing.expectEqual(@as(usize, 5), got);
        // SQ8 with rescore must still self-retrieve.
        try testing.expectEqual(@as(u64, 0), first);
    }
}

test "e2e: a TurboQuant collection serves its nearest neighbours, and with Manhattan is refused" {
    // `QuantizationConfig { TurboQuantization turbo = 4 { bits = 2 } }`, in
    // scope since 2026-09-30 (§6.7).
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    const dim = 32;

    const Create = struct {
        fn body(buf: []u8, name: []const u8, d: u32, distance: u64, bits: u64) ![]const u8 {
            var w = wire.Writer.init(buf);
            try w.writeStringField(1, name);
            {
                const vc = try w.beginNested(10, 2);
                const p = try w.beginNested(1, 2);
                try w.writeVarintField(1, d);
                try w.writeVarintField(2, distance);
                try w.endNested(p);
                try w.endNested(vc);
            }
            {
                const qc = try w.beginNested(14, 2);
                const tq = try w.beginNested(4, 2);
                try w.writeVarintFieldAlways(2, bits);
                try w.endNested(tq);
                try w.endNested(qc);
            }
            return w.written();
        }
    };
    // Manhattan (4) is the one distance it does not serve.
    {
        const resp = try c.call("/qdrant.Collections/Create", try Create.body(&req_buf, "tqm", dim, 4, 3), &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
    }
    for ([_]u64{ 0, 1, 2, 3 }) |bits| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "tq{d}", .{bits});
        // Dot (3), so each stored vector's own score leads.
        const resp = try c.call("/qdrant.Collections/Create", try Create.body(&req_buf, name, dim, 3, bits), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        var prng = std.Random.DefaultPrng.init(0x7b0 + bits);
        const rnd = prng.random();
        const n = 400;
        const stored = try testing.allocator.alloc(f32, n * dim);
        defer testing.allocator.free(stored);
        for (stored) |*x| x.* = rnd.floatNorm(f32);
        try uploadRandom(&c, name, dim, stored, &req_buf, &out);
        _ = try waitGreen(&c, name, &req_buf, &out);
        const coll = h.engine.find(name).?;
        try testing.expect(coll.quant.load(.acquire).?.* == .turbo);
        // Rescored top-1 of a stored vector is itself, at every width.
        var hits: usize = 0;
        for (0..20) |i| {
            const q = stored[i * dim ..][0..dim];
            const r = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, name, q, .{ .limit = 1 }), &out);
            try testing.expectEqual(grpc.Status.ok, r.status);
            var got_ids: [1]u64 = undefined;
            var got_scores: [1]f32 = undefined;
            if (try readFirstBatch(r.body, &got_ids, &got_scores) == 1 and got_ids[0] == i) hits += 1;
        }
        try testing.expect(hits >= 18);
    }
}

test "e2e: a huge hnsw_ef is clamped, not fatal" {
    // `hnsw_ef` is client-controlled and feeds a heap whose storage is
    // preallocated at `Workspace.max_ef` (§6.3 forbids allocating on the query
    // path). Before it was clamped, a large value indexed past that storage:
    // an assertion failure in Debug and out-of-bounds writes in ReleaseFast,
    // from a single well-formed request.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "ef", 8, 3), &out);

    var prng = std.Random.DefaultPrng.init(0x3f3f);
    const rnd = prng.random();
    const n = 64;
    var stored: [64 * 8]f32 = undefined;
    for (&stored) |*x| x.* = rnd.floatNorm(f32);
    var ids: [n]u64 = undefined;
    var vecs: [n][]const f32 = undefined;
    for (0..n) |i| {
        ids[i] = i;
        vecs[i] = stored[i * 8 ..][0..8];
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "ef", true, &ids, &vecs), &out);

    for ([_]u64{ 1, 128, 100_000, 4_000_000_000 }) |ef| {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "ef");
        const qp = try w.beginNested(2, 3);
        try w.writeStringField(1, "ef");
        {
            const query = try w.beginNested(3, 3);
            const nearest = try w.beginNested(1, 3);
            const dv = try w.beginNested(2, 3);
            try w.writePackedFloats(1, stored[0..8]);
            try w.endNested(dv);
            try w.endNested(nearest);
            try w.endNested(query);
        }
        {
            const params = try w.beginNested(6, 3);
            try w.writeVarintFieldAlways(1, ef);
            try w.endNested(params);
        }
        try w.writeVarintFieldAlways(8, 5);
        try w.endNested(qp);

        const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        // And the answer is still right, not merely non-fatal.
        var batch = try Points.first(resp.body);
        var got: usize = 0;
        while (try batch.next()) |_| got += 1;
        try testing.expectEqual(@as(usize, 5), got);
    }
}

test "e2e: a collection larger than --max-dim is refused at create, not on upsert" {
    // §6.3 sizes the per-worker scratch once at startup. Without a bound at
    // creation, a well-formed CreateCollection with a large `size` produces a
    // collection whose very first upsert writes past that scratch, a
    // client-triggerable out-of-bounds, reported (if at all) from a place far
    // from its cause.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // The harness builds workspaces at max_dim = 1536.
    const resp = try c.call(
        "/qdrant.Collections/Create",
        try buildCreateCollection(&req_buf, "toobig", 100_000, 3),
        &out,
    );
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "max-dim") != null);

    // And a dimension inside the bound still works.
    const ok_resp = try c.call(
        "/qdrant.Collections/Create",
        try buildCreateCollection(&req_buf, "fine", 1536, 3),
        &out,
    );
    try testing.expectEqual(grpc.Status.ok, ok_resp.status);
}

test "e2e: §12 Scroll pages the collection in id order" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [8192]u8 = undefined;
    var out: [8192]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "s", 2, 3), &out);

    // Uploaded out of id order, so a handler walking arrival order fails here.
    const ids = [_]u64{ 40, 10, 30, 20 };
    var vecs: [4][]const f32 = undefined;
    const v0 = [_]f32{ 1, 0 };
    for (&vecs) |*v| v.* = &v0;
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "s", true, &ids, &vecs), &out);

    // Page 1: limit 2, no cursor.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "s");
    try w.writeVarintField(4, 2); // limit, field 4, VERIFIED against 1.19
    const p1 = try c.call("/qdrant.Points/Scroll", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, p1.status);

    const page1 = try decodeScroll(p1.body);
    try testing.expectEqual(@as(usize, 2), page1.n);
    try testing.expectEqual(@as(u64, 10), page1.ids[0]);
    try testing.expectEqual(@as(u64, 20), page1.ids[1]);
    try testing.expectEqual(@as(u64, 30), page1.next.?);

    // Page 2: resume from the cursor. Nothing repeated, nothing skipped.
    var w2 = wire.Writer.init(&req_buf);
    try w2.writeStringField(1, "s");
    {
        const off = try w2.beginNested(3, 2); // offset, field 3, VERIFIED
        try w2.writeVarintFieldAlways(1, page1.next.?);
        try w2.endNested(off);
    }
    try w2.writeVarintField(4, 2);
    const p2 = try c.call("/qdrant.Points/Scroll", w2.written(), &out);
    const page2 = try decodeScroll(p2.body);
    try testing.expectEqual(@as(usize, 2), page2.n);
    try testing.expectEqual(@as(u64, 30), page2.ids[0]);
    try testing.expectEqual(@as(u64, 40), page2.ids[1]);
    // Collection exhausted: no cursor, which is how a client knows to stop.
    try testing.expectEqual(@as(?u64, null), page2.next);

    // `time` must land on field 3. The worker appends it generically and every
    // other response in §12 puts it at field 2, appending 2 here writes a
    // fixed64 into the middle of the repeated `result` list, so a conformant
    // decoder reads a garbage length for the next point. The page above decodes
    // only because the corruption lands after the last element we read.
    try testing.expectEqual(@as(?u32, 3), page1.time_field);
    try testing.expectEqual(@as(?u32, 3), page2.time_field);
}

test "e2e: Scroll refuses what it cannot answer rather than answering emptily" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "s", 2, 3), &out);

    // `with_vectors: true`. Returning points with the vectors field simply
    // absent would read as "these points have no vectors", a different and
    // wrong answer, and exactly the silent degradation §1 forbids.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "s");
    const wv = try w.beginNested(7, 2);
    try w.writeBoolField(1, true);
    try w.endNested(wv);
    const resp = try c.call("/qdrant.Points/Scroll", w.written(), &out);
    try testing.expectEqual(grpc.Status.unimplemented, resp.status);
    try testing.expectEqualStrings("vector retrieval in results (phase 2)", resp.message);

    // A limit above the server's page size: refused, as QueryBatch refuses
    // one, not clamped into a short page with a cursor.
    for ([_]u64{ 4096, 4097 }) |limit| {
        var wl = wire.Writer.init(&req_buf);
        try wl.writeStringField(1, "s");
        try wl.writeVarintField(4, limit);
        const lr = try c.call("/qdrant.Points/Scroll", wl.written(), &out);
        if (limit == 4096) {
            try testing.expectEqual(grpc.Status.ok, lr.status);
        } else {
            try testing.expectEqual(grpc.Status.invalid_argument, lr.status);
            try testing.expectEqualStrings("limit exceeds this server's maximum of 4096", lr.message);
        }
    }
}
