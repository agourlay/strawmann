//! End-to-end tests: a real socket, a real HTTP/2 handshake, real gRPC frames.
//!
//! The client that drives them is `e2e_client.zig`. Everything below is a test.

const std = @import("std");
const linux = std.os.linux;
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const api = @import("api.zig");
const dist = @import("../dist/dist.zig");
const core = @import("../core/core.zig");
const build_options = @import("build_options");
const sysinfo = @import("../sysinfo.zig");
const h2 = strawmann_net.h2;
const grpc = strawmann_net.grpc;
const server = strawmann_net.server;
const wire = proto.wire;
const msg = proto.messages;

const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildCreateCollectionDt = client_mod.buildCreateCollectionDt;
const buildCreateCollectionWith = client_mod.buildCreateCollectionWith;
const buildUpsert = client_mod.buildUpsert;
const buildQueryBatch = client_mod.buildQueryBatch;
const writePointId = client_mod.writePointId;
const writePointVector = client_mod.writePointVector;
const Batches = client_mod.Batches;
const Points = client_mod.Points;

// =========================================================================
// Tests
// =========================================================================

const testing = std.testing;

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

const ScrollPage = struct {
    // SAFETY: only the first `n` entries are read.
    ids: [64]u64 = undefined,
    n: usize = 0,
    next: ?u64 = null,
    /// Which field the `time` double actually arrived in.
    time_field: ?u32 = null,
};

fn decodeScroll(body: []const u8) !ScrollPage {
    var p = ScrollPage{};
    var r = wire.Reader.init(body);
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => {
                var sub = try r.nested();
                p.next = (try msg.PointId.decode(&sub)).num;
            },
            2 => {
                var sub = try r.nested();
                while (!sub.atEnd()) {
                    const it = try sub.tag();
                    if (it.field == 1) {
                        var idr = try sub.nested();
                        p.ids[p.n] = (try msg.PointId.decode(&idr)).num;
                        p.n += 1;
                    } else try sub.skip(it.wire_type);
                }
            },
            else => {
                if (t.wire_type == .fixed64) p.time_field = t.field;
                try r.skip(t.wire_type);
            },
        }
    }
    return p;
}

test "e2e: an oversized request fails its stream and leaves the connection usable" {
    const small_limit = 64 * 1024;
    var h = try Harness.startWith(testing.allocator, small_limit);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "big", 4, 3), &out);

    // A body larger than the per-stream request buffer. This used to GOAWAY the
    // connection, so the client saw a transport error and every other in-flight
    // stream died with it.
    const huge = try testing.allocator.alloc(u8, small_limit + 4096);
    defer testing.allocator.free(huge);
    @memset(huge, 0);
    const resp = try c.call("/qdrant.Points/Upsert", huge, &out);
    try testing.expectEqual(grpc.Status.resource_exhausted, resp.status);
    // The message states the limit, so a client can pick a batch size instead
    // of bisecting one.
    try testing.expect(std.mem.indexOf(u8, resp.message, "KiB") != null);

    // The connection is still alive: the next request on it succeeds.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "big");
    const after = try c.call("/qdrant.Collections/CollectionExists", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, after.status);
}

test "e2e: connections beyond the slot count are refused and counted, not silently dropped" {
    // W4 died for a whole benchmark run on this: `-c 8` against 8 slots, where
    // the client's own version-handshake channel needed a ninth. The fd is
    // closed before the HTTP/2 preface, so there is no stream to carry a status
    // and the client can only report `transport error` with no detail. The
    // counter is what makes that diagnosable.
    var h = try Harness.startWith(testing.allocator, Harness.request_buffer);
    defer h.stop();

    const slots = h.srv.config.connections_per_io * h.srv.config.io_threads;

    var open: std.ArrayList(Client) = .empty;
    defer {
        for (open.items) |*c| c.close();
        open.deinit(testing.allocator);
    }

    // Fill every slot. Each must work.
    var out: [512]u8 = undefined;
    for (0..slots) |_| {
        var c = try Client.connect(h.port);
        const resp = try c.call("/qdrant.Qdrant/HealthCheck", &.{}, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try open.append(testing.allocator, c);
    }
    try testing.expectEqual(@as(u64, 0), h.srv.totalStats().connections_refused);

    // One more than capacity: the connect may succeed at the TCP level, the
    // kernel completes the handshake from the backlog, but the request cannot,
    // and the server must record why.
    if (Client.connect(h.port)) |*extra| {
        var e = extra.*;
        defer e.close();
        _ = e.call("/qdrant.Qdrant/HealthCheck", &.{}, &out) catch {};
    } else |_| {}

    try testing.expect(h.srv.totalStats().connections_refused >= 1);
}

test "e2e: a uint8 collection stores bytes and searches them" {
    // The wire path for §5.4's storage datatypes: a client sets
    // `VectorParams.datatype` and the server stores one byte per component
    // rather than four, with Qdrant's saturating conversion.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Dot (3) with Uint8 (2).
    const resp_c = try c.call(
        "/qdrant.Collections/Create",
        try buildCreateCollectionDt(&req_buf, "bytes", 4, 3, 2),
        &out,
    );
    try testing.expectEqual(grpc.Status.ok, resp_c.status);

    const coll = h.engine.find("bytes").?;
    try testing.expectEqual(dist.Datatype.uint8, coll.config.datatype);
    // One byte per component, still padded to the cache line.
    try testing.expectEqual(@as(usize, 64), coll.space.stride);

    const vecs = [_][4]f32{
        .{ 10, 0, 0, 0 },
        .{ 200, 1, 0, 0 },
        // Out of range on both sides. Qdrant clamps rather than refusing, so
        // this asserts the clamp: §8.5's T1 compares values with the real
        // server, and being stricter is still a difference.
        .{ 300, -5, 2.9, 0 },
    };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*sl, i| sl.* = &vecs[i];
    const ids = [_]u64{ 1, 2, 3 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "bytes", true, &ids, &slices), &out);

    try testing.expectEqualSlices(u8, &[_]u8{ 255, 0, 2, 0 }, coll.space.rowU8(2));

    const q = [_]f32{ 255, 0, 0, 0 };
    var qs: [1][]const f32 = .{&q};
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "bytes", &qs, 2), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    var r = Batches.init(resp.body);
    var top_id: u64 = 0;
    var top_score: f32 = 0;
    var seen: usize = 0;
    while (try r.next()) |b| {
        var batch = b;
        while (try batch.nextHit()) |hit| : (seen += 1) {
            if (seen == 0) {
                top_id = hit.id;
                top_score = hit.score;
            }
        }
    }

    // The clamped third point is the nearest under dot, and the score is the
    // integer product 255*255 exactly: u8 storage computes in i32, so this is
    // an equality rather than a tolerance.
    try testing.expect(seen >= 1);
    try testing.expectEqual(@as(u64, 3), top_id);
    try testing.expectEqual(@as(f32, 255 * 255), top_score);
}

// =========================================================================
// §5.5 / Qdrant `VectorParams.memory`: where the vectors actually live
// =========================================================================

/// A scratch directory for the placement tests, removed on `deinit`.
const TmpDir = struct {
    // SAFETY: only the first `len` bytes are read.
    path: [64]u8 = undefined,
    len: usize = 0,

    fn make(tag: []const u8) !TmpDir {
        var d = TmpDir{};
        const p = try std.mem.print(&d.path, "/tmp/strawmann-place-{d}-{s}\x00", .{ std.os.linux.getpid(), tag });
        d.len = p.len - 1;
        // The linux syscalls directly, as `storage.zig`'s own tests do: this
        // has to work the same way the code under test opens its files.
        _ = linux.mkdir(@ptrCast(d.path[0..].ptr), 0o755); // EEXIST is fine
        return d;
    }

    fn slice(self: *const TmpDir) []const u8 {
        return self.path[0..self.len];
    }

    /// A NUL-terminated path inside this directory.
    fn file(self: *const TmpDir, buf: []u8, name: []const u8) [:0]const u8 {
        const p = std.mem.printSentinel(buf, "{s}/{s}", .{ self.slice(), name }, 0) catch @panic("path exceeds its buffer");
        return p;
    }

    /// The size of a file in this directory, or null if it does not exist.
    fn sizeOf(self: *const TmpDir, name: []const u8) ?u64 {
        var buf: [256]u8 = undefined;
        const path = self.file(&buf, name);
        // SAFETY: statx writes it before it is read.
        var st: linux.Statx = undefined;
        const rc = linux.statx(linux.AT.FDCWD, path.ptr, 0, .{ .SIZE = true }, &st);
        if (linux.errno(rc) != .SUCCESS) return null;
        return st.size;
    }

    fn deinit(self: *TmpDir) void {
        // Only the files these tests create, then the directory itself.
        for ([_][]const u8{
            "warm.vectors.bin",   "chilly.vectors.bin",  "both.vectors.bin",
            "legacy.vectors.bin", "notdisk.vectors.bin", "g.vectors.bin",
        }) |n| {
            var buf: [256]u8 = undefined;
            _ = linux.unlink(self.file(&buf, n).ptr);
        }
        var z: [64]u8 = undefined;
        const p = std.mem.printSentinel(&z, "{s}", .{self.slice()}, 0) catch return;
        _ = linux.rmdir(p.ptr);
    }
};

/// Build a CreateCollection body with an explicit placement.
///
/// `memory` is `VectorParams.memory` (field 8, 0 = unset) and `on_disk` is the
/// deprecated field 5. Both are writable so the precedence between them can be
/// tested rather than assumed.
fn createWithPlacement(
    w: *wire.Writer,
    name: []const u8,
    dim: u64,
    memory: ?i32,
    on_disk: ?bool,
) !void {
    try w.writeStringField(1, name);
    const vc = try w.beginNested(10, 2);
    const p = try w.beginNested(1, 2);
    try w.writeVarintField(1, dim);
    try w.writeVarintField(2, 3); // Dot
    // Written as a raw tag rather than through `writeBoolField`, which elides
    // `false` as a proto3 default. `on_disk` is `optional bool` — explicit
    // presence — so a real client puts `5: 0` on the wire and means "Cached",
    // not "unstated". Eliding it here would make the test agree with the
    // server for the wrong reason.
    if (on_disk) |d| {
        try w.tag(5, .varint);
        try w.varint(if (d) 1 else 0);
    }
    if (memory) |m| try w.writeVarintField(8, @intCast(m));
    try w.endNested(p);
    try w.endNested(vc);
}

test "e2e: quantized codes are placed by memory, always_ram, then the vectors, as Qdrant places them" {
    var tmp = try TmpDir.make("codes");
    defer tmp.deinit();
    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    const Case = struct { vectors: ?i32, always_ram: ?bool, memory: u64, want: grpc.Status, codes: core.storage.Placement };
    for ([_]Case{
        .{ .vectors = 1, .always_ram = null, .memory = 0, .want = .ok, .codes = .cold },
        .{ .vectors = 1, .always_ram = false, .memory = 0, .want = .ok, .codes = .cold },
        .{ .vectors = 1, .always_ram = true, .memory = 0, .want = .ok, .codes = .pinned },
        .{ .vectors = 2, .always_ram = null, .memory = 0, .want = .ok, .codes = .pinned },
        .{ .vectors = null, .always_ram = true, .memory = 2, .want = .ok, .codes = .cached },
        .{ .vectors = null, .always_ram = null, .memory = 9, .want = .invalid_argument, .codes = .pinned },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "q{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, name, 8, case.vectors, null);
        {
            const qc = try w.beginNested(14, 2); // quantization_config
            const sq = try w.beginNested(1, 2); // scalar
            try w.writeVarintField(1, 1); // Int8
            if (case.always_ram) |a| {
                try w.tag(3, .varint);
                try w.varint(@intFromBool(a));
            }
            try w.writeVarintField(4, case.memory);
            try w.endNested(sq);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        if (case.want != .ok) {
            try testing.expect(std.mem.indexOf(u8, resp.message, "memory") != null);
            continue;
        }
        try testing.expectEqual(case.codes, h.engine.find(name).?.config.codes_placement);
    }
}

test "e2e: §5.5 a cached collection maps its arena from a file and still searches" {
    var tmp = try TmpDir.make("cached");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "warm", 8, 2, null); // Memory::Cached
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    // The placement is what was asked for, and the arena is a mapping rather
    // than heap memory. Checking `region` and not only the enum: the enum is
    // what we were told, the region is what happened.
    const coll = h.engine.find("warm").?;
    try testing.expectEqual(core.storage.Placement.cached, coll.space.placement);
    try testing.expect(coll.space.region != null);
    try testing.expectEqual(core.storage.Placement.cached, coll.space.region.?.placement);

    // The file exists, and is preallocated to the full capacity rather than
    // grown as points arrive (§6.4).
    try testing.expectEqual(
        @as(?u64, core.storage.header_size + coll.space.stride * coll.config.capacity),
        tmp.sizeOf("warm.vectors.bin"),
    );

    // And it answers queries: a mapped arena is not a separate code path for
    // search, which is the entire point of doing it this way.
    var ids: [4]u64 = undefined;
    var vecs: [4][]const f32 = undefined;
    var data: [4][8]f32 = undefined;
    for (0..4) |i| {
        for (&data[i], 0..) |*x, j| x.* = if (j == @as(usize, i)) 1.0 else 0.0;
        ids[i] = i;
        vecs[i] = &data[i];
    }
    {
        const body = try buildUpsert(&req_buf, "warm", true, ids[0..], vecs[0..]);
        const resp = try c.call("/qdrant.Points/Upsert", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(@as(usize, 4), coll.count());

    // The bytes went through the mapping and are visible in the file's rows:
    // row 2 is the third basis vector, so its third component is 1.
    const row = std.mem.bytesAsSlice(f32, coll.space.rowBytes(2));
    try testing.expectEqual(@as(f32, 1.0), row[2]);
}

test "e2e: a cold collection is not prefaulted, which is the whole difference" {
    var tmp = try TmpDir.make("cold");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "chilly", 8, 1, null); // Memory::Cold
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const coll = h.engine.find("chilly").?;
    try testing.expectEqual(core.storage.Placement.cold, coll.space.placement);
    try testing.expect(coll.space.region != null);
}

test "e2e: memory overrides the deprecated on_disk, as Memory::resolve does" {
    var tmp = try TmpDir.make("resolve");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    // on_disk = true would be Cold on its own; memory = Cached must win.
    // Qdrant's `Memory::resolve` is `memory.or(legacy)`, documented as "the
    // explicit parameter always wins".
    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "both", 8, 2, true);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(
        core.storage.Placement.cached,
        h.engine.find("both").?.space.placement,
    );

    // on_disk alone still decides, so a client too old to send `memory` is
    // honoured rather than ignored.
    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "legacy", 8, null, true);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(
        core.storage.Placement.cold,
        h.engine.find("legacy").?.space.placement,
    );

    // And `on_disk: false` is Cached, NOT pinned. This is the misreading that
    // would let strawmANN claim it matched Qdrant's in-RAM configuration while
    // running a placement Qdrant does not offer for dense vectors.
    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "notdisk", 8, null, false);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(
        core.storage.Placement.cached,
        h.engine.find("notdisk").?.space.placement,
    );
}

test "e2e: an unstated placement is pinned, and stays heap-allocated" {
    var tmp = try TmpDir.make("default");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "plain", 8, null, null);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const coll = h.engine.find("plain").?;
    try testing.expectEqual(core.storage.Placement.pinned, coll.space.placement);
    try testing.expect(coll.space.region == null);

    // No file was created for it. Qdrant would have made one: its default for
    // dense vectors is Cached. That divergence is the §2 semantic gap, and it
    // is asserted here so it cannot drift silently.
    try testing.expectEqual(@as(?u64, null), tmp.sizeOf("plain.vectors.bin"));
}

test "e2e: a mapped placement without --data-dir is refused, not downgraded" {
    var h = try Harness.start(testing.allocator); // no data_dir
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    var w = wire.Writer.init(&req_buf);
    try createWithPlacement(&w, "nowhere", 8, 1, null);
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    // Refused, and the message names the flag that fixes it. Serving this from
    // pinned memory would answer the request and measure something else.
    try testing.expectEqual(grpc.Status.failed_precondition, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "--data-dir") != null);
    try testing.expect(h.engine.find("nowhere") == null);
}

test "e2e: a graph placement maps the links, read back as asked, and an unknown one is refused" {
    var tmp = try TmpDir.make("graph");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    // hnsw_config { memory } inside VectorParams: Cold, Cached, Pinned, and
    // a value past the enum.
    for ([_]struct { memory: u64, want: grpc.Status, placement: core.storage.Placement }{
        .{ .memory = 1, .want = .ok, .placement = .cold },
        .{ .memory = 2, .want = .ok, .placement = .cached },
        .{ .memory = 3, .want = .ok, .placement = .pinned },
        .{ .memory = 9, .want = .invalid_argument, .placement = .pinned },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "g{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, name);
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 8);
            try w.writeVarintField(2, 3);
            {
                const hc = try w.beginNested(3, 2); // hnsw_config
                try w.writeVarintField(8, case.memory);
                try w.endNested(hc);
            }
            try w.endNested(p);
            try w.endNested(vc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        if (case.want != .ok) {
            try testing.expect(std.mem.indexOf(u8, resp.message, "hnsw_config") != null);
            continue;
        }
        const coll = h.engine.find(name).?;
        try testing.expectEqual(case.placement, coll.config.graph_placement);
        // The vectors keep their own placement: unstated is the server's.
        try testing.expectEqual(core.storage.Placement.pinned, coll.config.placement);
    }
}

test "e2e: an unrecognised memory value is refused, not defaulted" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    var w = wire.Writer.init(&req_buf);
    try createWithPlacement(&w, "future", 8, 99, null);
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    // Not silently pinned. A build that has never heard of placement 99 must
    // say so, or it reports a number for a configuration it did not run.
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(h.engine.find("future") == null);
}

// =========================================================================
// Create-time config, semantics that drifted from Qdrant, and the poll loop
// =========================================================================

/// One `QueryPoints` with the knobs these tests turn. `buildQueryBatch` is
/// the minimal request; this is the same message with `params` and
/// `score_threshold` filled.
const QueryOpts = struct {
    limit: ?u64 = 10,
    /// Written even when null-equivalent: `writeVarintFieldAlways`, so an
    /// explicit 0 goes on the wire.
    limit_always: bool = false,
    hnsw_ef: ?u64 = null,
    exact: bool = false,
    score_threshold: ?f32 = null,
    /// `QueryPoints.offset`, field 9 (VERIFIED).
    offset: ?u64 = null,
};

fn buildQuery(buf: []u8, name: []const u8, q: []const f32, opts: QueryOpts) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    {
        const query = try w.beginNested(3, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(query);
    }
    if (opts.hnsw_ef != null or opts.exact) {
        const params = try w.beginNested(6, 2);
        if (opts.hnsw_ef) |ef| try w.writeVarintField(1, ef);
        try w.writeBoolField(2, opts.exact);
        try w.endNested(params);
    }
    if (opts.score_threshold) |th| try w.writeFloatFieldAlways(7, th);
    if (opts.limit) |l| {
        if (opts.limit_always) try w.writeVarintFieldAlways(8, l) else try w.writeVarintField(8, l);
    }
    if (opts.offset) |o| try w.writeVarintFieldAlways(9, o);
    try w.endNested(qp);
    return w.written();
}

/// Ids and scores of the first `BatchResult`, in order. Returns the count.
fn readFirstBatch(body: []const u8, ids: []u64, scores: []f32) !usize {
    var r = Batches.init(body);
    var batch = (try r.next()) orelse return 0;
    var n: usize = 0;
    while (try batch.nextHit()) |hit| : (n += 1) {
        if (n < ids.len) {
            ids[n] = hit.id;
            scores[n] = hit.score;
        }
    }
    return n;
}

/// The bits of `CollectionInfo` these tests read back.
const Info = struct {
    status: u64 = 0,
    points: u64 = 0,
    indexed: u64 = 0,
    saw_config: bool = false,
    size: u64 = 0,
    distance: u64 = 0,
    datatype: u64 = 0,
    /// Null when absent: `optional uint64`, and an m of 0 must arrive as 0.
    hnsw_m: ?u64 = null,
    hnsw_ef_construct: u64 = 0,
    /// Null when the field was absent: it is `optional uint64`, and a
    /// threshold of 0 must arrive as 0, not as nothing.
    hnsw_full_scan_threshold: ?u64 = null,
    /// 0 none, 1 scalar, 2 product, 3 binary: the `QuantizationConfig` oneof.
    quant_kind: u64 = 0,
    quantile: f32 = 0,
};

fn getInfo(c: *Client, name: []const u8, rb: []u8, ob: []u8) !Info {
    var w = wire.Writer.init(rb);
    try w.writeStringField(1, name);
    const resp = try c.call("/qdrant.Collections/Get", w.written(), ob);
    if (resp.status != .ok) return error.GetFailed;
    var info: Info = .{};
    var r = wire.Reader.init(resp.body);
    _ = try r.tag();
    var ci = try r.nested();
    while (!ci.atEnd()) {
        const t = try ci.tag();
        switch (t.field) {
            1 => info.status = try ci.varint(),
            7 => {
                info.saw_config = true;
                var cfg = try ci.nested();
                while (!cfg.atEnd()) {
                    const ct = try cfg.tag();
                    switch (ct.field) {
                        1 => { // CollectionParams
                            var params = try cfg.nested();
                            while (!params.atEnd()) {
                                const pt = try params.tag();
                                if (pt.field != 5) {
                                    try params.skip(pt.wire_type);
                                    continue;
                                }
                                var vc = try params.nested(); // VectorsConfig
                                while (!vc.atEnd()) {
                                    const vt = try vc.tag();
                                    if (vt.field != 1) {
                                        try vc.skip(vt.wire_type);
                                        continue;
                                    }
                                    var vp = try vc.nested(); // VectorParams
                                    while (!vp.atEnd()) {
                                        const ft = try vp.tag();
                                        switch (ft.field) {
                                            1 => info.size = try vp.varint(),
                                            2 => info.distance = try vp.varint(),
                                            6 => info.datatype = try vp.varint(),
                                            else => try vp.skip(ft.wire_type),
                                        }
                                    }
                                }
                            }
                        },
                        2 => { // HnswConfigDiff
                            var hc = try cfg.nested();
                            while (!hc.atEnd()) {
                                const ht = try hc.tag();
                                switch (ht.field) {
                                    1 => info.hnsw_m = try hc.varint(),
                                    2 => info.hnsw_ef_construct = try hc.varint(),
                                    3 => info.hnsw_full_scan_threshold = try hc.varint(),
                                    else => try hc.skip(ht.wire_type),
                                }
                            }
                        },
                        5 => { // QuantizationConfig
                            var qc = try cfg.nested();
                            while (!qc.atEnd()) {
                                const qt = try qc.tag();
                                info.quant_kind = qt.field;
                                var inner = try qc.nested();
                                while (!inner.atEnd()) {
                                    const it = try inner.tag();
                                    if (qt.field == 1 and it.field == 2) {
                                        info.quantile = try inner.float();
                                    } else try inner.skip(it.wire_type);
                                }
                            }
                        },
                        else => try cfg.skip(ct.wire_type),
                    }
                }
            },
            9 => info.points = try ci.varint(),
            10 => info.indexed = try ci.varint(),
            else => try ci.skip(t.wire_type),
        }
    }
    return info;
}

/// Poll `Collections/Get` the way bfb's `wait_index` does, until Green three
/// times in a row, for up to two minutes. Returns the number of polls it took.
/// Bounded by time rather than by a count of back-to-back polls: a debug
/// build on a busy CI runner outlasted 3,000 polls (4213459's first run).
fn waitGreen(c: *Client, name: []const u8, rb: []u8, ob: []u8) !usize {
    const deadline = sysinfo.monotonicNs() + 120 * std.time.ns_per_s;
    var greens: usize = 0;
    var polls: usize = 0;
    while (greens < 3 and sysinfo.monotonicNs() < deadline) : (polls += 1) {
        const info = try getInfo(c, name, rb, ob);
        if (info.status == 1) greens += 1 else greens = 0;
    }
    if (greens < 3) return error.NeverGreen;
    return polls;
}

fn uploadRandom(c: *Client, name: []const u8, dim: usize, stored: []f32, rb: []u8, ob: []u8) !void {
    const n = stored.len / dim;
    var batch_ids: [50]u64 = undefined;
    var batch_vecs: [50][]const f32 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 50) {
        const take = @min(50, n - i);
        for (0..take) |j| {
            batch_ids[j] = i + j;
            batch_vecs[j] = stored[(i + j) * dim ..][0..dim];
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsert(rb, name, true, batch_ids[0..take], batch_vecs[0..take]), ob);
        if (resp.status != .ok) return error.UpsertFailed;
    }
}

test "e2e: top-level hnsw_config and quantization_config take effect, and read back" {
    // bfb puts both at the top level of `CreateCollection` (`from_args.rs`),
    // and always sends `optimizers_config` and `hnsw_config.on_disk = false`
    // with them. Before this was parsed, `--quantization scalar --hnsw-m 32`
    // built an fp32 collection at M=16 and said nothing.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "top");
        {
            // hnsw_config = 4: m=32, ef_construct=64, on_disk=false.
            const hc = try w.beginNested(4, 2);
            try w.writeVarintField(1, 32);
            try w.writeVarintField(2, 64);
            try w.writeVarintFieldAlways(5, 0); // on_disk = false, as bfb sends
            try w.endNested(hc);
        }
        {
            // optimizers_config = 6, as bfb sends with `--segments 1`.
            const oc = try w.beginNested(6, 2);
            try w.writeVarintField(3, 1); // default_segment_number
            try w.writeVarintField(4, 200_000); // max_segment_size
            try w.endNested(oc);
        }
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 16); // size
            try w.writeVarintField(2, 3); // Dot
            try w.endNested(p);
            try w.endNested(vc);
        }
        {
            // quantization_config = 14: scalar Int8 at quantile 0.9, always_ram.
            const qc = try w.beginNested(14, 2);
            const sq = try w.beginNested(1, 2);
            try w.writeVarintField(1, 1);
            try w.writeFloatFieldAlways(2, 0.9);
            try w.writeBoolField(3, true);
            try w.endNested(sq);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    // The engine's view.
    const coll = h.engine.find("top").?;
    try testing.expectEqual(@as(usize, 32), coll.config.hnsw_m);
    try testing.expectEqual(@as(usize, 64), coll.config.hnsw_ef_construct);
    try testing.expect(coll.quant_mode == .scalar);
    try testing.expectApproxEqAbs(@as(f32, 0.9), coll.quant_quantile, 1e-6);

    // The client's view, via `CollectionInfo.config`.
    const info = try getInfo(&c, "top", &req_buf, &out);
    try testing.expect(info.saw_config);
    try testing.expectEqual(@as(u64, 16), info.size);
    try testing.expectEqual(@as(u64, 3), info.distance);
    try testing.expectEqual(@as(u64, 1), info.datatype); // Float32
    try testing.expectEqual(@as(?u64, 32), info.hnsw_m);
    try testing.expectEqual(@as(u64, 64), info.hnsw_ef_construct);
    try testing.expectEqual(@as(u64, 1), info.quant_kind); // scalar
    try testing.expectApproxEqAbs(@as(f32, 0.9), info.quantile, 1e-6);

    // And the collection is *actually* quantized once built: the graph is at
    // M=32 and a store exists.
    var prng = std.Random.DefaultPrng.init(0x7071);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, 300 * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "top", 16, stored, &req_buf, &out);
    _ = try waitGreen(&c, "top", &req_buf, &out);
    try testing.expect(coll.quant.load(.acquire) != null);
    try testing.expect(coll.quant.load(.acquire).?.* == .scalar);
    try testing.expectEqual(@as(usize, 32), coll.graph.?.params.m);
}

test "e2e: a nested VectorParams.hnsw_config overrides the top-level one" {
    // Qdrant's precedence: per-vector over collection.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "prec");
    {
        const hc = try w.beginNested(4, 2);
        try w.writeVarintField(1, 32);
        try w.writeVarintField(2, 64);
        try w.endNested(hc);
    }
    {
        const vc = try w.beginNested(10, 2);
        const p = try w.beginNested(1, 2);
        try w.writeVarintField(1, 8);
        try w.writeVarintField(2, 3);
        {
            const nh = try w.beginNested(3, 2);
            try w.writeVarintField(1, 8); // m only; ef_construct falls through
            try w.endNested(nh);
        }
        try w.endNested(p);
        try w.endNested(vc);
    }
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    const coll = h.engine.find("prec").?;
    try testing.expectEqual(@as(usize, 8), coll.config.hnsw_m);
    try testing.expectEqual(@as(usize, 64), coll.config.hnsw_ef_construct);
}

fn writeTopLevelGraphCreate(w: *wire.Writer, name: []const u8, on_disk: bool, memory: u64) !void {
    try w.writeStringField(1, name);
    {
        const hc = try w.beginNested(4, 2);
        try w.writeVarintFieldAlways(5, @intFromBool(on_disk));
        try w.writeVarintField(8, memory);
        try w.endNested(hc);
    }
    const vc = try w.beginNested(10, 2);
    const p = try w.beginNested(1, 2);
    try w.writeVarintField(1, 8);
    try w.writeVarintField(2, 3);
    try w.endNested(p);
    try w.endNested(vc);
}

test "e2e: a top-level hnsw_config places the graph, and on_disk=false leaves it pinned" {
    var tmp = try TmpDir.make("tgraph");
    defer tmp.deinit();
    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    for ([_]struct { on_disk: bool, memory: u64, want: grpc.Status, placement: core.storage.Placement }{
        .{ .on_disk = false, .memory = 0, .want = .ok, .placement = .pinned },
        .{ .on_disk = true, .memory = 0, .want = .ok, .placement = .cold },
        .{ .on_disk = false, .memory = 2, .want = .ok, .placement = .cached },
        .{ .on_disk = true, .memory = 3, .want = .ok, .placement = .pinned },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "od{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try writeTopLevelGraphCreate(&w, name, case.on_disk, case.memory);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        try testing.expectEqual(case.placement, h.engine.find(name).?.config.graph_placement);
    }
}

test "e2e: a mapped graph needs a data dir, and is refused by name without one" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    var w = wire.Writer.init(&req_buf);
    try writeTopLevelGraphCreate(&w, "cold", true, 0);
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    try testing.expectEqual(grpc.Status.failed_precondition, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "hnsw_config") != null);
    w = wire.Writer.init(&req_buf);
    try writeTopLevelGraphCreate(&w, "pinned", false, 0);
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Collections/Create", w.written(), &out)).status);
}

test "e2e: the binary storage encodings are accepted, and scalar query encodings and a bad quantile refused by name" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    const Case = struct { oneof: u32, field: u32, value: u64, nested_setting: bool = false, want: grpc.Status, name_in_msg: []const u8 };
    for ([_]Case{
        // binary.encoding = TwoBits and OneAndHalfBits: implemented
        .{ .oneof = 3, .field = 2, .value = 1, .want = .ok, .name_in_msg = "" },
        .{ .oneof = 3, .field = 2, .value = 2, .want = .ok, .name_in_msg = "" },
        // binary.encoding past the enum: not a request anyone can mean
        .{ .oneof = 3, .field = 2, .value = 9, .want = .invalid_argument, .name_in_msg = "encoding" },
        // binary.query_encoding { setting = Scalar8Bits }
        .{ .oneof = 3, .field = 3, .value = 3, .nested_setting = true, .want = .unimplemented, .name_in_msg = "query_encoding" },
        // binary.query_encoding { setting = Binary }: fine
        .{ .oneof = 3, .field = 3, .value = 1, .nested_setting = true, .want = .ok, .name_in_msg = "" },
        // binary.always_ram = true: accepted (§6.7)
        .{ .oneof = 3, .field = 1, .value = 1, .want = .ok, .name_in_msg = "" },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "bq{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, name);
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 8);
            try w.writeVarintField(2, 3);
            try w.endNested(p);
            try w.endNested(vc);
        }
        {
            const qc = try w.beginNested(14, 2);
            const inner = try w.beginNested(case.oneof, 2);
            if (case.nested_setting) {
                const qe = try w.beginNested(case.field, 2);
                try w.writeVarintFieldAlways(4, case.value);
                try w.endNested(qe);
            } else {
                try w.writeVarintFieldAlways(case.field, case.value);
            }
            try w.endNested(inner);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        if (case.name_in_msg.len > 0) try testing.expect(std.mem.indexOf(u8, resp.message, case.name_in_msg) != null);
    }

    // scalar.quantile = 0.3: outside Qdrant's [0.5, 1.0].
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "qq");
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 8);
            try w.writeVarintField(2, 3);
            try w.endNested(p);
            try w.endNested(vc);
        }
        {
            const qc = try w.beginNested(14, 2);
            const sq = try w.beginNested(1, 2);
            try w.writeVarintField(1, 1);
            try w.writeFloatFieldAlways(2, 0.3);
            try w.endNested(sq);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "quantile") != null);
    }
}

test "e2e: uint8 cosine scores are Qdrant's cosine_similarity_bytes, not zero" {
    // The query was normalised as for fp32 cosine and then truncated to
    // bytes, so every score was 0. Expected values by hand: dot / sqrt(Σq²·Σr²).
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Cosine (1), Uint8 (2).
    const cr = try c.call("/qdrant.Collections/Create", try buildCreateCollectionDt(&req_buf, "u8cos", 4, 1, 2), &out);
    try testing.expectEqual(grpc.Status.ok, cr.status);

    const vecs = [_][4]f32{
        .{ 3, 4, 0, 0 }, // parallel to the query: 1.0
        .{ 4, 3, 0, 0 }, // (24+24)/(10*5) = 0.96
        .{ 0, 0, 5, 12 }, // orthogonal: 0
    };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*sl, i| sl.* = &vecs[i];
    const ids = [_]u64{ 1, 2, 3 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "u8cos", true, &ids, &slices), &out);

    const q = [_]f32{ 6, 8, 0, 0 };
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "u8cos", &q, .{ .limit = 3 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    var got_ids: [3]u64 = undefined;
    var got_scores: [3]f32 = undefined;
    try testing.expectEqual(@as(usize, 3), try readFirstBatch(resp.body, &got_ids, &got_scores));
    try testing.expectEqual(@as(u64, 1), got_ids[0]);
    try testing.expectApproxEqAbs(@as(f32, 1.0), got_scores[0], 1e-6);
    try testing.expectEqual(@as(u64, 2), got_ids[1]);
    try testing.expectApproxEqAbs(@as(f32, 0.96), got_scores[1], 1e-6);
    try testing.expectEqual(@as(u64, 3), got_ids[2]);
    try testing.expectEqual(@as(f32, 0.0), got_scores[2]);
}

test "e2e: a small write after Green keeps the collection Green, and a query starts the build" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "tail", 8, 2), &out);
    var prng = std.Random.DefaultPrng.init(0x7a17);
    const rnd = prng.random();
    const n = 500;
    const stored = try testing.allocator.alloc(f32, n * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "tail", 8, stored, &req_buf, &out);

    // `--skip-wait-index --search`: no Collections/Get at all. The first
    // query must kick the build off; before, nothing did, and the collection
    // brute-forced (and reported Yellow) for the whole run.
    const coll = h.engine.find("tail").?;
    try testing.expectEqual(core.collection.IndexState.absent, coll.index_state.load(.acquire));
    {
        const q = stored[0..8];
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "tail", q, .{ .limit = 5 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expect(coll.index_state.load(.acquire) != .absent);
    _ = try waitGreen(&c, "tail", &req_buf, &out);

    // A handful of new points, well under `rebuild_ratio`: still Green, with
    // an honest `indexed_vectors_count`. It used to go Yellow and stay there,
    // since a tail this size never triggers a rebuild.
    {
        var extra: [3][8]f32 = undefined;
        var sl: [3][]const f32 = undefined;
        for (&extra, 0..) |*e, i| {
            for (e) |*x| x.* = rnd.floatNorm(f32);
            sl[i] = e;
        }
        const ids = [_]u64{ n, n + 1, n + 2 };
        _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "tail", true, &ids, &sl), &out);
    }
    var greens: usize = 0;
    for (0..3) |_| {
        const info = try getInfo(&c, "tail", &req_buf, &out);
        if (info.status == 1) greens += 1;
        try testing.expectEqual(@as(u64, n + 3), info.points);
        try testing.expect(info.indexed <= n + 3);
    }
    try testing.expectEqual(@as(usize, 3), greens);

    // Cross the ratio: the poll path must be able to start a rebuild and
    // reach Green with everything indexed.
    {
        const more = @as(usize, @intFromFloat(@as(f64, n) * core.collection.rebuild_ratio)) + 5;
        const buf = try testing.allocator.alloc(f32, more * 8);
        defer testing.allocator.free(buf);
        for (buf) |*x| x.* = rnd.floatNorm(f32);
        var batch_ids: [50]u64 = undefined;
        var batch_vecs: [50][]const f32 = undefined;
        var i: usize = 0;
        while (i < more) : (i += 50) {
            const take = @min(50, more - i);
            for (0..take) |j| {
                batch_ids[j] = n + 3 + i + j;
                batch_vecs[j] = buf[(i + j) * 8 ..][0..8];
            }
            _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "tail", true, batch_ids[0..take], batch_vecs[0..take]), &out);
        }
        _ = try waitGreen(&c, "tail", &req_buf, &out);
        const info = try getInfo(&c, "tail", &req_buf, &out);
        try testing.expectEqual(info.points, info.indexed);
    }
}

test "e2e: an append to a built collection is linked with no read after it" {
    // findings 8: the drainer started only from a search or an info call, so
    // once W11's search stopped, the rest of its tail waited for the next
    // rebuild. An upsert starts it now; nothing below reads the collection
    // over the wire after the append, and the graph must still cover it.
    if (build_options.live_insert) return error.SkipZigTest;
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "drain", 8, 2), &out);
    var prng = std.Random.DefaultPrng.init(0xd4a4);
    const rnd = prng.random();
    const n = 500;
    const stored = try testing.allocator.alloc(f32, n * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "drain", 8, stored, &req_buf, &out);
    _ = try waitGreen(&c, "drain", &req_buf, &out);

    const coll = h.engine.find("drain").?;
    var extra: [40][8]f32 = undefined;
    var sl: [40][]const f32 = undefined;
    var ids: [40]u64 = undefined;
    for (&extra, 0..) |*e, i| {
        for (e) |*x| x.* = rnd.floatNorm(f32);
        sl[i] = e;
        ids[i] = n + i;
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "drain", true, &ids, &sl), &out);
    var spins: usize = 0;
    while (coll.graph_count.load(.acquire) < n + 40) : (spins += 1) {
        if (spins > 10_000) return error.DrainerNeverPublished;
        const ts: linux.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    }
    try testing.expectEqual(core.collection.IndexState.ready, coll.index_state.load(.acquire));
}

test "e2e: score_threshold is strict, as Qdrant's check_threshold is" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Dot (3): scores against (1,0,0,0) are 3, 2, 1.
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "th", 4, 3), &out);
    const vecs = [_][4]f32{ .{ 3, 0, 0, 0 }, .{ 2, 0, 0, 0 }, .{ 1, 0, 0, 0 } };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*sl, i| sl.* = &vecs[i];
    const ids = [_]u64{ 1, 2, 3 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "th", true, &ids, &slices), &out);

    const q = [_]f32{ 1, 0, 0, 0 };
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "th", &q, .{ .limit = 10, .score_threshold = 2.0 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    var got_ids: [3]u64 = undefined;
    var got_scores: [3]f32 = undefined;
    // `> 2.0`: only the score of 3 passes; the point scoring exactly 2 is out.
    try testing.expectEqual(@as(usize, 1), try readFirstBatch(resp.body, &got_ids, &got_scores));
    try testing.expectEqual(@as(u64, 1), got_ids[0]);

    // Euclid (2): distances from the origin are 3, 2, 1; `< 2.0` keeps one.
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "the", 4, 2), &out);
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "the", true, &ids, &slices), &out);
    const zero = [_]f32{ 0, 0, 0, 0 };
    const resp2 = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "the", &zero, .{ .limit = 10, .score_threshold = 2.0 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp2.status);
    try testing.expectEqual(@as(usize, 1), try readFirstBatch(resp2.body, &got_ids, &got_scores));
    try testing.expectEqual(@as(u64, 3), got_ids[0]);
}

test "e2e: limit 0 is INVALID_ARGUMENT, absent is 10" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "lim", 4, 3), &out);
    var vecs: [12][4]f32 = undefined;
    var slices: [12][]const f32 = undefined;
    var ids: [12]u64 = undefined;
    for (&vecs, 0..) |*v, i| {
        v.* = .{ @floatFromInt(i + 1), 0, 0, 0 };
        slices[i] = v;
        ids[i] = i;
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "lim", true, &ids, &slices), &out);

    const q = [_]f32{ 1, 0, 0, 0 };
    var got_ids: [12]u64 = undefined;
    var got_scores: [12]f32 = undefined;
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "lim", &q, .{ .limit = 0, .limit_always = true }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "limit") != null);
    }
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "lim", &q, .{ .limit = null }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatch(resp.body, &got_ids, &got_scores));
    }
}

test "e2e: a point's payload is stored with it and comes back with with_payload, and a bare upsert clears it" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "pl", 4, 3), &out);

    // One point with `payload { "k": Value{ string_value: "v" }, "n": 7 }`:
    // map entries at field 3, key = 1, value = 2; `Value.string_value` = 4
    // and `Value.integer_value` = 3 (VERIFIED, json_with_int.proto). Two
    // entries, because the decoder used to keep only the last.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "pl");
    try w.writeBoolField(2, true);
    {
        const pt = try w.beginNested(3, 3);
        try writePointId(&w, 1);
        try writePayloadEntry(&w, "k", "v");
        {
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "n");
            const val = try w.beginNested(2, 2);
            try w.writeVarintFieldAlways(3, 7);
            try w.endNested(val);
            try w.endNested(entry);
        }
        try writePointVector(&w, &[_]f32{ 1, 2, 3, 4 });
        try w.endNested(pt);
    }
    const resp = try c.call("/qdrant.Points/Upsert", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(@as(usize, 1), h.engine.find("pl").?.count());

    // Both entries come back, bytes as sent, under `ScoredPoint.payload`.
    var pts: [4]PointPayload = undefined;
    const q = [_]f32{ 1, 2, 3, 4 };
    const qr = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "pl", &q, .{ .with_payload = true }), &out);
    try testing.expectEqual(grpc.Status.ok, qr.status);
    const n = try readFirstBatchPayloads(qr.body, &pts);
    try testing.expectEqual(@as(usize, 1), n);
    try testing.expectEqual(@as(u64, 1), pts[0].id);
    try testing.expectEqualStrings("v", pts[0].keyword("k").?);
    try testing.expectEqual(@as(?i64, 7), pts[0].integer("n"));
    // Without `with_payload`, none of it is sent.
    const qr2 = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "pl", &q, .{}), &out);
    try testing.expectEqual(@as(usize, 1), try readFirstBatchPayloads(qr2.body, &pts));
    try testing.expect(pts[0].keyword("k") == null);

    // The same point upserted without a payload has none: an upsert replaces
    // the payload whole, as Qdrant's does.
    const ids = [_]u64{1};
    const v = [_]f32{ 1, 2, 3, 4 };
    const sl = [_][]const f32{&v};
    const ok_resp = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "pl", true, &ids, &sl), &out);
    try testing.expectEqual(grpc.Status.ok, ok_resp.status);
    const qr3 = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "pl", &q, .{ .with_payload = true }), &out);
    try testing.expectEqual(@as(usize, 1), try readFirstBatchPayloads(qr3.body, &pts));
    try testing.expect(pts[0].keyword("k") == null);
}

/// A `{ key: Value{ string_value } }` map entry at field 3, inside a point
/// (or a `SetPayloadPoints`, which uses the same field number).
fn writePayloadEntry(w: *wire.Writer, key: []const u8, value: []const u8) !void {
    const entry = try w.beginNested(3, 2);
    try w.writeStringField(1, key);
    const val = try w.beginNested(2, 2);
    try w.writeStringField(4, value);
    try w.endNested(val);
    try w.endNested(entry);
}

fn writeIntegerPayloadEntry(w: *wire.Writer, key: []const u8, value: i64) !void {
    const entry = try w.beginNested(3, 2);
    try w.writeStringField(1, key);
    const val = try w.beginNested(2, 2);
    try w.writeVarintFieldAlways(3, @bitCast(value));
    try w.endNested(val);
    try w.endNested(entry);
}

/// `buildUpsert` with a keyword payload `a` and an integer payload `n` per
/// point — bfb's `-k` shape plus the integer `tag` docs/workloads.md asks
/// W12 to grow into.
fn buildUpsertWithPayload(buf: []u8, name: []const u8, ids: []const u64, vecs: []const []const f32, kws: []const []const u8, ints: []const i64) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    for (ids, vecs, kws, ints) |id, v, kw, n| {
        const pt = try w.beginNested(3, 3);
        try writePointId(&w, id);
        try writePayloadEntry(&w, "a", kw);
        try writeIntegerPayloadEntry(&w, "n", n);
        try writePointVector(&w, v);
        try w.endNested(pt);
    }
    return w.written();
}

const FilterSpec = struct {
    /// `must` on `key` matching `keyword`, or on `key` matching `integer`.
    key: []const u8 = "a",
    keyword: ?[]const u8 = null,
    integer: ?i64 = null,
    /// A second `must_not` keyword condition on the same key.
    must_not_keyword: ?[]const u8 = null,
    /// Two `should` keyword conditions on `key`.
    should: ?[2][]const u8 = null,
    /// `must` on `key` with `Range { gt = 2 }`.
    range_gt: ?f64 = null,
    /// `Filter` fields already encoded, written after the rest.
    raw: ?[]const u8 = null,
};

const FilteredQueryOpts = struct {
    limit: u64 = 10,
    hnsw_ef: ?u64 = null,
    exact: bool = false,
    with_payload: bool = false,
    filter: ?FilterSpec = null,
};

fn writeKeywordCondition(w: *wire.Writer, clause: u32, key: []const u8, keyword: []const u8) !void {
    const cond = try w.beginNested(clause, 2);
    const fc = try w.beginNested(1, 2);
    try w.writeStringField(1, key);
    const m = try w.beginNested(2, 2);
    try w.writeStringField(1, keyword);
    try w.endNested(m);
    try w.endNested(fc);
    try w.endNested(cond);
}

/// A one-query `QueryBatch` in bfb's W12 shape: `Filter.must = 2` holding a
/// `Condition.field = 1` with `FieldCondition { key = 1; match = 2 }` and
/// `Match.keyword = 1` (or `Match.integer = 2`); `with_payload = 11`.
fn buildFilteredQuery(buf: []u8, name: []const u8, q: []const f32, opts: FilteredQueryOpts) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    {
        const query = try w.beginNested(3, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(query);
    }
    if (opts.filter) |f| {
        const fl = try w.beginNested(5, 2);
        if (f.keyword) |kw| try writeKeywordCondition(&w, 2, f.key, kw);
        if (f.integer) |i| {
            const cond = try w.beginNested(2, 2);
            const fc = try w.beginNested(1, 2);
            try w.writeStringField(1, f.key);
            const m = try w.beginNested(2, 2);
            try w.writeVarintFieldAlways(2, @bitCast(i));
            try w.endNested(m);
            try w.endNested(fc);
            try w.endNested(cond);
        }
        if (f.range_gt) |gt| {
            const cond = try w.beginNested(2, 2);
            const fc = try w.beginNested(1, 2);
            try w.writeStringField(1, f.key);
            const rg = try w.beginNested(3, 2);
            try w.tag(2, .fixed64);
            try w.fixed64(@bitCast(gt));
            try w.endNested(rg);
            try w.endNested(fc);
            try w.endNested(cond);
        }
        if (f.must_not_keyword) |kw| try writeKeywordCondition(&w, 3, f.key, kw);
        if (f.should) |pair| {
            try writeKeywordCondition(&w, 1, f.key, pair[0]);
            try writeKeywordCondition(&w, 1, f.key, pair[1]);
        }
        if (f.raw) |raw| try w.raw(raw);
        try w.endNested(fl);
    }
    if (opts.hnsw_ef != null or opts.exact) {
        const params = try w.beginNested(6, 2);
        if (opts.hnsw_ef) |ef| try w.writeVarintField(1, ef);
        try w.writeBoolField(2, opts.exact);
        try w.endNested(params);
    }
    try w.writeVarintFieldAlways(8, opts.limit);
    if (opts.with_payload) {
        const wp = try w.beginNested(11, 2);
        try w.writeBoolField(1, true);
        try w.endNested(wp);
    }
    try w.endNested(qp);
    return w.written();
}

/// One point of a response with its payload entries kept as bytes.
const PointPayload = struct {
    id: u64 = 0,
    score: f32 = 0,
    // SAFETY: only the first `n` entries are read.
    entries: [8][]const u8 = undefined,
    n: usize = 0,

    fn keyword(self: *const PointPayload, key: []const u8) ?[]const u8 {
        for (self.entries[0..self.n]) |e| {
            const kv = core.payload.splitEntry(e) orelse continue;
            if (!std.mem.eql(u8, kv.key, key)) continue;
            var r = wire.Reader.init(kv.value);
            while (!r.atEnd()) {
                const t = r.tag() catch return null;
                if (t.field == 4) return r.bytes() catch null;
                r.skip(t.wire_type) catch return null;
            }
        }
        return null;
    }

    fn integer(self: *const PointPayload, key: []const u8) ?i64 {
        for (self.entries[0..self.n]) |e| {
            const kv = core.payload.splitEntry(e) orelse continue;
            if (!std.mem.eql(u8, kv.key, key)) continue;
            var r = wire.Reader.init(kv.value);
            while (!r.atEnd()) {
                const t = r.tag() catch return null;
                if (t.field == 3) return @bitCast(r.varint() catch return null);
                r.skip(t.wire_type) catch return null;
            }
        }
        return null;
    }
};

/// The first `BatchResult`'s points with their payloads. Returns the count.
fn readFirstBatchPayloads(body: []const u8, pts: []PointPayload) !usize {
    var r = Batches.init(body);
    var batch = (try r.next()) orelse return 0;
    var n: usize = 0;
    while (try batch.next()) |point| : (n += 1) {
        var sp = point;
        var p = PointPayload{};
        while (!sp.atEnd()) {
            const st = try sp.tag();
            switch (st.field) {
                1 => {
                    var idr = try sp.nested();
                    p.id = (try msg.PointId.decode(&idr)).num;
                },
                2 => {
                    const e = try sp.bytes();
                    if (p.n < p.entries.len) {
                        p.entries[p.n] = e;
                        p.n += 1;
                    }
                },
                3 => p.score = try sp.float(),
                else => try sp.skip(st.wire_type),
            }
        }
        if (n < pts.len) pts[n] = p;
    }
    return n;
}

/// `UpdateResult.status` of a `PointsOperationResponse`.
fn readUpdateStatus(body: []const u8) !u64 {
    var r = wire.Reader.init(body);
    _ = try r.tag();
    var ur = try r.nested();
    var status: u64 = 0;
    while (!ur.atEnd()) {
        const ut = try ur.tag();
        if (ut.field == 2) status = try ur.varint() else try ur.skip(ut.wire_type);
    }
    return status;
}

test "e2e: Delete and CreateFieldIndex report wait as upsert does, Acknowledged without it" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 12]u8 = undefined;
    var out: [1 << 12]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "ws", 4, 3), &out);
    for ([_]bool{ false, true }) |wait| {
        const want: u64 = if (wait) 2 else 1; // Completed, Acknowledged

        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "ws");
        try w.writeBoolField(2, wait);
        const sel = try w.beginNested(3, 2); // points
        const ids = try w.beginNested(1, 2); // PointsIdsList
        const pid = try w.beginNested(1, 2);
        try w.writeVarintFieldAlways(1, 7);
        try w.endNested(pid);
        try w.endNested(ids);
        try w.endNested(sel);
        const del = try c.call("/qdrant.Points/Delete", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, del.status);
        try testing.expectEqual(want, try readUpdateStatus(del.body));

        var wf = wire.Writer.init(&req_buf);
        try wf.writeStringField(1, "ws");
        try wf.writeBoolField(2, wait);
        try wf.writeStringField(3, if (wait) "a" else "b");
        try wf.writeVarintFieldAlways(4, 0);
        const cf = try c.call("/qdrant.Points/CreateFieldIndex", wf.written(), &out);
        try testing.expectEqual(grpc.Status.ok, cf.status);
        try testing.expectEqual(want, try readUpdateStatus(cf.body));
    }
}

/// `CreateFieldIndexCollection { collection_name = 1; wait = 2; field_name = 3;
/// field_type = 4 }`, the call bfb makes before uploading with `-k`.
fn buildCreateFieldIndex(buf: []u8, name: []const u8, field: []const u8, field_type: u64) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    try w.writeStringField(3, field);
    try w.writeVarintFieldAlways(4, field_type);
    return w.written();
}

/// Names of the `payload_schema` entries (field 8) in a `CollectionInfo`,
/// with their `data_type`.
const SchemaEntry = struct { name: []const u8, data_type: u64, points: u64 };

fn readPayloadSchema(body: []const u8, out: []SchemaEntry) !usize {
    var r = wire.Reader.init(body);
    _ = try r.tag();
    var info = try r.nested();
    var n: usize = 0;
    while (!info.atEnd()) {
        const t = try info.tag();
        if (t.field != 8) {
            try info.skip(t.wire_type);
            continue;
        }
        var entry = try info.nested();
        var e = SchemaEntry{ .name = &.{}, .data_type = 0, .points = 0 };
        while (!entry.atEnd()) {
            const et = try entry.tag();
            switch (et.field) {
                1 => e.name = try entry.bytes(),
                2 => {
                    var si = try entry.nested();
                    while (!si.atEnd()) {
                        const st = try si.tag();
                        switch (st.field) {
                            1 => e.data_type = try si.varint(),
                            3 => e.points = try si.varint(),
                            else => try si.skip(st.wire_type),
                        }
                    }
                },
                else => try entry.skip(et.wire_type),
            }
        }
        if (n < out.len) out[n] = e;
        n += 1;
    }
    return n;
}

/// The exact filtered top-k over `stored` (d=16, Euclid): the ids, nearest
/// first, of points `admit` accepts.
fn filteredTruth(stored: []const f32, q: []const f32, admit: *const fn (usize) bool, k: usize, out: []u64) usize {
    const n = stored.len / 16;
    var best_ids: [64]u64 = undefined;
    var best_d: [64]f32 = undefined;
    var m: usize = 0;
    for (0..n) |i| {
        if (!admit(i)) continue;
        var d: f32 = 0;
        for (0..16) |j| {
            const x = stored[i * 16 + j] - q[j];
            d += x * x;
        }
        // Insert into the sorted top-k.
        var pos = m;
        while (pos > 0 and best_d[pos - 1] > d) : (pos -= 1) {
            if (pos < k) {
                best_d[pos] = best_d[pos - 1];
                best_ids[pos] = best_ids[pos - 1];
            }
        }
        if (pos < k) {
            best_d[pos] = d;
            best_ids[pos] = i;
            if (m < k) m += 1;
        }
    }
    @memcpy(out[0..m], best_ids[0..m]);
    return m;
}

test "e2e: W12's shape: CreateFieldIndex, keyword payloads, filtered QueryBatch exact on every path" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    // `full_scan_threshold = 1` KB, 16 points at d=16 fp32, so a filter
    // admitting more than that traverses the graph under the predicate and
    // one admitting fewer scores its set directly: both of Qdrant's arms.
    {
        const body = try buildCreateCollectionWith(&req_buf, "w12", 16, 2, .{ .full_scan_threshold = 1 });
        const cr = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, cr.status);
    }
    // bfb creates the keyword index *before* uploading (`create_field_indices`).
    {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "w12", "a", 0), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    const n = 600;
    var prng = std.Random.DefaultPrng.init(0x1212);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, n * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    const Tags = struct {
        fn kw(i: usize) []const u8 {
            return switch (i % 5) {
                0 => "keyword_0",
                1 => "keyword_1",
                2 => "keyword_2",
                3 => "keyword_3",
                else => "keyword_4",
            };
        }
        fn tag(i: usize) i64 {
            return @intCast(i % 7);
        }
        fn isK1(i: usize) bool {
            return i % 5 == 1;
        }
        fn isTag3(i: usize) bool {
            return i % 7 == 3;
        }
        fn isRare(i: usize) bool {
            return i < 10;
        }
        fn isK0or4(i: usize) bool {
            return i % 5 == 0 or i % 5 == 4;
        }
    };
    var batch_ids: [50]u64 = undefined;
    var batch_vecs: [50][]const f32 = undefined;
    var batch_kws: [50][]const u8 = undefined;
    var batch_ints: [50]i64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 50) {
        for (0..50) |j| {
            batch_ids[j] = i + j;
            batch_vecs[j] = stored[(i + j) * 16 ..][0..16];
            // The first ten carry a rarer keyword instead, so a filter on it
            // admits fewer points than the threshold.
            batch_kws[j] = if (Tags.isRare(i + j)) "rare" else Tags.kw(i + j);
            batch_ints[j] = Tags.tag(i + j);
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "w12", &batch_ids, &batch_vecs, &batch_kws, &batch_ints), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    _ = try waitGreen(&c, "w12", &req_buf, &out);

    const q = stored[7 * 16 ..][0..16];
    var truth: [16]u64 = undefined;
    var pts: [16]PointPayload = undefined;

    // An indexed keyword, 120 of 600 admitted. Scored directly: at n=600 both
    // of the dispatch's crossovers (`filteredPlan`: the two-hop walk's
    // 1.5·ef·m0 rows, the plain walk's sqrt(ef*m0*n)) are past the collection
    // itself, so every filter on a collection this small scores its matching
    // set rather than traversing. Exact either way, which is what this
    // asserts; which arm runs is pinned by that function's own test, the
    // two-hop walk by `collection.zig`'s, and the plain traversal arm is
    // exercised at the end of this test.
    {
        const tn = filteredTruth(stored, q, &Tags.isK1, 10, &truth);
        try testing.expectEqual(@as(usize, 10), tn);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .hnsw_ef = n,
            .with_payload = true,
            .filter = .{ .keyword = "keyword_1" },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| {
            try testing.expectEqual(want, p.id);
            try testing.expectEqualStrings("keyword_1", p.keyword("a").?);
        }
    }
    // "rare" admits 10 points, fewer than `limit`, and the page says so
    // rather than padding.
    {
        const tn = filteredTruth(stored, q, &Tags.isRare, 10, &truth);
        try testing.expectEqual(@as(usize, 10), tn);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .limit = 16,
            .with_payload = true,
            .filter = .{ .keyword = "rare" },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
    }
    // Unindexed integer field: evaluated against the blobs (no
    // `CreateFieldIndex` for `n` yet), on the graph.
    {
        const tn = filteredTruth(stored, q, &Tags.isTag3, 10, &truth);
        try testing.expectEqual(@as(usize, 10), tn);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .hnsw_ef = n,
            .with_payload = true,
            .filter = .{ .key = "n", .integer = 3 },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| {
            try testing.expectEqual(want, p.id);
            try testing.expectEqual(@as(?i64, 3), p.integer("n"));
        }
        // Then indexed after the fact, over the points already stored: the
        // same answer from the posting list.
        const cf = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "w12", "n", 1), &out);
        try testing.expectEqual(grpc.Status.ok, cf.status);
        const again = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .hnsw_ef = n,
            .filter = .{ .key = "n", .integer = 3 },
        }), &out);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(again.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
    }
    // `exact` over a filter: the fp32 scan, filtered, same answer.
    {
        const tk = filteredTruth(stored, q, &Tags.isK1, 10, &truth);
        try testing.expectEqual(@as(usize, 10), tk);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .exact = true,
            .filter = .{ .keyword = "keyword_1" },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
    }
    // must + must_not on one key: keyword_1 minus keyword_1 is nothing;
    // keyword_1 minus keyword_2 is keyword_1.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .hnsw_ef = n,
            .filter = .{ .keyword = "keyword_1", .must_not_keyword = "keyword_1" },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 0), try readFirstBatchPayloads(resp.body, &pts));
        const resp2 = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .hnsw_ef = n,
            .filter = .{ .keyword = "keyword_1", .must_not_keyword = "keyword_2" },
        }), &out);
        const tk = filteredTruth(stored, q, &Tags.isK1, 10, &truth);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp2.body, &pts));
        for (pts[0..tk], truth[0..tk]) |p, want| try testing.expectEqual(want, p.id);
    }
    // `should`: either of two keywords.
    {
        const tn = filteredTruth(stored, q, &Tags.isK0or4, 10, &truth);
        try testing.expectEqual(@as(usize, 10), tn);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .hnsw_ef = n,
            .with_payload = true,
            .filter = .{ .should = .{ "keyword_0", "keyword_4" } },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| {
            try testing.expectEqual(want, p.id);
            const kw = p.keyword("a").?;
            try testing.expect(std.mem.eql(u8, kw, "keyword_0") or std.mem.eql(u8, kw, "keyword_4"));
        }
    }
    // A value nobody carries: an empty page, not an error.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .filter = .{ .keyword = "keyword_9" },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 0), try readFirstBatchPayloads(resp.body, &pts));
    }
    // The traversal arm, which the cases above no longer reach on a
    // collection this small: a `must_not` alone has no indexed `must` for
    // `select` to build a bitset from, so the filter is evaluated against
    // the blobs *during* a graph walk. Permissive (590 of 600 admitted) at a
    // narrow `ef`, so the result heap fills and the walk terminates — the
    // regime the dispatch keeps for the traversal. Approximate by
    // construction at ef=16, so what is asserted is the filter's own
    // property: a full page, and nothing on it that the filter excludes.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "w12", q, .{
            .hnsw_ef = 16,
            .with_payload = true,
            .filter = .{ .must_not_keyword = "rare" },
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10]) |p| {
            try testing.expect(!std.mem.eql(u8, p.keyword("a").?, "rare"));
            try testing.expect(p.id >= 10); // the first ten are the rare ones
        }
    }

    // The harness reads the index back from `payload_schema`
    // (docs/workloads.md, W12 point 1): both fields, with their types.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "w12");
        const resp = try c.call("/qdrant.Collections/Get", w.written(), &out);
        var schema: [4]SchemaEntry = undefined;
        try testing.expectEqual(@as(usize, 2), try readPayloadSchema(resp.body, &schema));
        try testing.expectEqualStrings("a", schema[0].name);
        try testing.expectEqual(@as(u64, 1), schema[0].data_type); // Keyword
        try testing.expectEqual(@as(u64, n), schema[0].points);
        try testing.expectEqualStrings("n", schema[1].name);
        try testing.expectEqual(@as(u64, 2), schema[1].data_type); // Integer
    }
}

/// `buildUpsert` with one double payload, `similarity`, per point.
fn buildUpsertSimilarity(buf: []u8, name: []const u8, ids: []const u64, vecs: []const []const f32, sims: []const f64) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    for (ids, vecs, sims) |id, v, sim| {
        const pt = try w.beginNested(3, 3);
        try writePointId(&w, id);
        {
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "similarity");
            const val = try w.beginNested(2, 2);
            try w.tag(core.payload.value_double, .fixed64);
            try w.fixed64(@bitCast(sim));
            try w.endNested(val);
            try w.endNested(entry);
        }
        try writePointVector(&w, v);
        try w.endNested(pt);
    }
    return w.written();
}

test "e2e: a float index answers range gt with the exact filtered top-k, through overwrite and delete" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    {
        const body = try buildCreateCollectionWith(&req_buf, "fl", 16, 2, .{ .full_scan_threshold = null }); // Euclid
        const cr = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, cr.status);
    }

    const n = 600;
    var prng = std.Random.DefaultPrng.init(0xf10a);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, n * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    const Sim = struct {
        /// Rewritten and deleted by the test, so the truth leaves them out.
        var lowered: usize = n;
        var deleted: usize = n;

        /// Spread over [0, 1) and not monotone in the id, so the nearest
        /// points are a mix of admitted and refused.
        fn of(i: usize) f64 {
            return @as(f64, @floatFromInt((i * 7919) % 1000)) / 1000;
        }
        fn above(i: usize) bool {
            if (i == lowered or i == deleted) return false;
            return of(i) > 0.7;
        }
    };
    // The first half before the index exists (backfilled), the second
    // after (indexed on write).
    var batch_ids: [50]u64 = undefined;
    var batch_vecs: [50][]const f32 = undefined;
    var batch_sims: [50]f64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 50) {
        if (i == n / 2) {
            const cf = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "fl", "similarity", 2), &out);
            try testing.expectEqual(grpc.Status.ok, cf.status);
        }
        for (0..50) |j| {
            batch_ids[j] = i + j;
            batch_vecs[j] = stored[(i + j) * 16 ..][0..16];
            batch_sims[j] = Sim.of(i + j);
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertSimilarity(&req_buf, "fl", &batch_ids, &batch_vecs, &batch_sims), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    _ = try waitGreen(&c, "fl", &req_buf, &out);

    const q = stored[11 * 16 ..][0..16];
    var truth: [16]u64 = undefined;
    var pts: [16]PointPayload = undefined;
    const spec = FilterSpec{ .key = "similarity", .range_gt = 0.7 };
    for ([_]bool{ false, true }) |exact| {
        const tn = filteredTruth(stored, q, &Sim.above, 10, &truth);
        try testing.expectEqual(@as(usize, 10), tn);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "fl", q, .{
            .hnsw_ef = n,
            .exact = exact,
            .filter = spec,
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
    }

    // Lower the nearest admitted point below the bound (its old entry is
    // now stale) and delete the next: neither may come back.
    const first = truth[0];
    const second = truth[1];
    {
        const ids = [_]u64{first};
        const vecs = [_][]const f32{stored[first * 16 ..][0..16]};
        const sims = [_]f64{0.1};
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertSimilarity(&req_buf, "fl", &ids, &vecs, &sims), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        Sim.lowered = first;
    }
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "fl");
        try w.writeBoolField(2, true);
        const sel = try w.beginNested(3, 2); // points
        const ids = try w.beginNested(1, 2); // PointsIdsList
        const pid = try w.beginNested(1, 2);
        try w.writeVarintFieldAlways(1, second);
        try w.endNested(pid);
        try w.endNested(ids);
        try w.endNested(sel);
        const del = try c.call("/qdrant.Points/Delete", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, del.status);
        Sim.deleted = second;
    }
    for ([_]bool{ false, true }) |exact| {
        const tn = filteredTruth(stored, q, &Sim.above, 10, &truth);
        try testing.expectEqual(@as(usize, 10), tn);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "fl", q, .{
            .hnsw_ef = n,
            .exact = exact,
            .filter = spec,
        }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
        for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
    }

    // The schema reports the field as `Float = 3`, over every value written.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "fl");
        const resp = try c.call("/qdrant.Collections/Get", w.written(), &out);
        var schema: [2]SchemaEntry = undefined;
        try testing.expectEqual(@as(usize, 1), try readPayloadSchema(resp.body, &schema));
        try testing.expectEqualStrings("similarity", schema[0].name);
        try testing.expectEqual(@as(u64, 3), schema[0].data_type);
        try testing.expectEqual(@as(u64, n + 1), schema[0].points);
    }
}

test "e2e: a two-hop walk under a float range returns the exact filtered top-k when few points match" {
    // findings 55, laion 1111: W16's `similarity > x` ranges came back with
    // fewer than 10 hits at ef 32 where Qdrant returned 10. laion's
    // `similarity` follows the image, so the admitted points sit together
    // and the unfiltered descent can land where none is within two hops;
    // the two-hop walk then ran out of frontier. Here `similarity` is the
    // first coordinate, a range admits its top `k`, and the queries are the
    // points at the other end. `k` is under `ef`, so the walk can never fill
    // its heap and must find every admitted point: the page is the
    // brute-force one, `min(limit, k)` long.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    // Forced, because the planner scans a set this small; at laion's size
    // (d = 512, n = 100,000) it walks two-hop from 3,125 admitted points.
    h.engine.filtered_plan = .two_hop;
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    {
        // full_scan_threshold 0: always the graph. Euclid.
        const body = try buildCreateCollectionWith(&req_buf, "rg", 16, 2, .{ .full_scan_threshold = 0 });
        const cr = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, cr.status);
    }
    {
        const cf = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "rg", "similarity", 2), &out);
        try testing.expectEqual(grpc.Status.ok, cf.status);
    }

    const n = 1000;
    var prng = std.Random.DefaultPrng.init(0x55f1);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, n * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    const Sim = struct {
        var vecs: []const f32 = &.{};
        var gt: f64 = 0;
        fn of(i: usize) f64 {
            return vecs[i * 16];
        }
        fn above(i: usize) bool {
            return of(i) > gt;
        }
    };
    Sim.vecs = stored;
    var batch_ids: [50]u64 = undefined;
    var batch_vecs: [50][]const f32 = undefined;
    var batch_sims: [50]f64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 50) {
        for (0..50) |j| {
            batch_ids[j] = i + j;
            batch_vecs[j] = stored[(i + j) * 16 ..][0..16];
            batch_sims[j] = Sim.of(i + j);
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertSimilarity(&req_buf, "rg", &batch_ids, &batch_vecs, &batch_sims), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    _ = try waitGreen(&c, "rg", &req_buf, &out);

    // The first coordinates in order: a bound at the `k + 1`-th largest
    // admits exactly `k`, and the smallest are the queries.
    var order: [n]f64 = undefined;
    for (&order, 0..) |*o, j| o.* = Sim.of(j);
    std.mem.sort(f64, &order, {}, std.sort.asc(f64));
    var truth: [16]u64 = undefined;
    var pts: [16]PointPayload = undefined;
    for ([_]usize{ 5, 20 }) |k| {
        Sim.gt = order[n - k - 1];
        for (order[0..8]) |low| {
            const qi = for (0..n) |j| {
                if (Sim.of(j) == low) break j;
            } else unreachable;
            const q = stored[qi * 16 ..][0..16];
            const want = @min(10, k);
            try testing.expectEqual(want, filteredTruth(stored, q, &Sim.above, 10, &truth));
            const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "rg", q, .{
                .hnsw_ef = 32,
                .filter = .{ .key = "similarity", .range_gt = Sim.gt },
            }), &out);
            try testing.expectEqual(grpc.Status.ok, resp.status);
            try testing.expectEqual(want, try readFirstBatchPayloads(resp.body, &pts));
            for (pts[0..want], truth[0..want]) |pt, t| try testing.expectEqual(t, pt.id);
        }
    }
}

/// The payload of point `i` in the shape-condition e2e test: `t` cycles
/// through seven shapes, `d` is a datetime `i` hours after 2024-01-01T00:00Z
/// written in one of three forms, or an integer Qdrant never reads as one.
const ShapePayload = struct {
    const base: i64 = 1_704_067_200;

    /// `t`'s encoded `Value`, or null for no `t` at all.
    fn t(i: usize) ?[]const u8 {
        return switch (i % 7) {
            0 => null,
            1 => "\x08\x00", // null
            2 => "\x3a\x00", // []
            3 => "\x3a\x08\x0a\x02\x08\x00\x0a\x02\x18\x01", // [null, 1]
            4 => "\x22\x01x", // "x"
            5 => "\x3a\x08\x0a\x02\x18\x01\x0a\x02\x18\x02", // [1, 2]
            else => "\x18\x00", // 0
        };
    }

    fn isEmpty(i: usize) bool {
        return i % 7 <= 2;
    }
    fn isNull(i: usize) bool {
        return i % 7 == 1 or i % 7 == 3;
    }
    /// `d` parses as a datetime.
    fn dated(i: usize) bool {
        return i % 4 != 3;
    }

    /// `d` as a string, the same instant in each form.
    fn d(buf: []u8, i: usize) []const u8 {
        const h = i;
        return switch (i % 4) {
            0 => std.fmt.bufPrint(buf, "2024-01-{d:0>2}T{d:0>2}:00:00Z", .{ 1 + h / 24, h % 24 }) catch @panic("timestamp exceeds its buffer"),
            1 => std.fmt.bufPrint(buf, "2024-01-{d:0>2}T{d:0>2}:00:00+01:00", .{ 1 + (h + 1) / 24, (h + 1) % 24 }) catch @panic("timestamp exceeds its buffer"),
            else => std.fmt.bufPrint(buf, "2024-01-{d:0>2} {d:0>2}:00:00", .{ 1 + h / 24, h % 24 }) catch @panic("timestamp exceeds its buffer"),
        };
    }
};

fn buildUpsertShapes(buf: []u8, name: []const u8, first: usize, vecs: []const []const f32) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    var dbuf: [64]u8 = undefined;
    for (vecs, first..) |v, i| {
        const pt = try w.beginNested(3, 3);
        try writePointId(&w, i);
        if (ShapePayload.t(i)) |tv| {
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "t");
            try w.tag(2, .length_delimited);
            try w.varint(tv.len);
            try w.raw(tv);
            try w.endNested(entry);
        }
        {
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "d");
            const val = try w.beginNested(2, 2);
            if (ShapePayload.dated(i)) {
                try w.writeStringField(core.payload.value_string, ShapePayload.d(&dbuf, i));
            } else {
                try w.writeVarintFieldAlways(core.payload.value_integer, @intCast(ShapePayload.base + @as(i64, @intCast(i)) * 3600));
            }
            try w.endNested(val);
            try w.endNested(entry);
        }
        try writePointVector(&w, v);
        try w.endNested(pt);
    }
    return w.written();
}

test "e2e: is_empty, is_null and datetime_range filters return the brute-force filtered top-k" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    {
        const body = try buildCreateCollectionWith(&req_buf, "sh", 16, 2, .{ .full_scan_threshold = null }); // Euclid
        const cr = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, cr.status);
    }

    const n = 420;
    var prng = std.Random.DefaultPrng.init(0x15e3);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, n * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    var batch: [60][]const f32 = undefined;
    var i: usize = 0;
    while (i < n) : (i += batch.len) {
        for (&batch, 0..) |*v, j| v.* = stored[(i + j) * 16 ..][0..16];
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertShapes(&req_buf, "sh", i, &batch), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    _ = try waitGreen(&c, "sh", &req_buf, &out);

    // [base + 50 h, base + 300 h).
    const lo: i64 = ShapePayload.base + 50 * 3600;
    const hi: i64 = ShapePayload.base + 300 * 3600;
    const Admit = struct {
        /// A point deleted once the datetime index exists.
        var deleted: usize = std.math.maxInt(usize);
        fn inWindow(j: usize) bool {
            return ShapePayload.dated(j) and j >= 50 and j < 300 and j != deleted;
        }
        fn empty(j: usize) bool {
            return ShapePayload.isEmpty(j);
        }
        fn isNull(j: usize) bool {
            return ShapePayload.isNull(j);
        }
        fn notEmptyInWindow(j: usize) bool {
            return !ShapePayload.isEmpty(j) and inWindow(j);
        }
    };
    var conds: [4][256]u8 = undefined;
    // must Condition.is_empty("t").
    var w0 = wire.Writer.init(&conds[0]);
    {
        const cond = try w0.beginNested(2, 2);
        const ie = try w0.beginNested(2, 2);
        try w0.writeStringField(1, "t");
        try w0.endNested(ie);
        try w0.endNested(cond);
    }
    // must FieldCondition { key "t", is_null = true }.
    var w1 = wire.Writer.init(&conds[1]);
    {
        const cond = try w1.beginNested(2, 2);
        const fc = try w1.beginNested(1, 2);
        try w1.writeStringField(1, "t");
        try w1.writeVarintFieldAlways(10, 1);
        try w1.endNested(fc);
        try w1.endNested(cond);
    }
    // must FieldCondition { key "d", datetime_range { gte = lo, lt = hi } }.
    var w2 = wire.Writer.init(&conds[2]);
    try writeDatetimeWindow(&w2, lo, hi);
    // The window, and must_not Condition.is_empty("t").
    var w3 = wire.Writer.init(&conds[3]);
    try writeDatetimeWindow(&w3, lo, hi);
    {
        const cond = try w3.beginNested(3, 2);
        const ie = try w3.beginNested(2, 2);
        try w3.writeStringField(1, "t");
        try w3.endNested(ie);
        try w3.endNested(cond);
    }
    const Case = struct { raw: []const u8, admit: *const fn (usize) bool };
    const cases = [_]Case{
        .{ .raw = w0.written(), .admit = &Admit.empty },
        .{ .raw = w1.written(), .admit = &Admit.isNull },
        .{ .raw = w2.written(), .admit = &Admit.inWindow },
        .{ .raw = w3.written(), .admit = &Admit.notEmptyInWindow },
    };
    var truth: [16]u64 = undefined;
    var pts: [16]PointPayload = undefined;
    for ([_]usize{ 7, 123, 301 }) |qi| {
        const q = stored[qi * 16 ..][0..16];
        for (cases) |cs| {
            const tn = filteredTruth(stored, q, cs.admit, 10, &truth);
            try testing.expectEqual(@as(usize, 10), tn);
            for ([_]bool{ false, true }) |exact| {
                const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "sh", q, .{
                    .hnsw_ef = n,
                    .exact = exact,
                    .filter = .{ .raw = cs.raw },
                }), &out);
                try testing.expectEqual(grpc.Status.ok, resp.status);
                try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
                for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
            }
        }
    }

    // A datetime index on `d` (`FieldTypeDatetime = 6`), backfilled, then a
    // delete inside the window: the planner now answers the window from the
    // index, and the answers stay the brute force's.
    {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "sh", "d", 6), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "sh");
        const info = try c.call("/qdrant.Collections/Get", w.written(), &out);
        var schema: [2]SchemaEntry = undefined;
        try testing.expectEqual(@as(usize, 1), try readPayloadSchema(info.body, &schema));
        try testing.expectEqualStrings("d", schema[0].name);
        try testing.expectEqual(@as(u64, 7), schema[0].data_type); // `Datetime = 7`
        // Every instant that parses, none of the integers.
        try testing.expectEqual(@as(u64, n - n / 4), schema[0].points);
    }
    // Inside the window, and the nearest point to query 124, its own vector,
    // so the delete changes that answer.
    const victim: usize = 124;
    try testing.expect(Admit.inWindow(victim));
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "sh");
        try w.writeBoolField(2, true);
        const sel = try w.beginNested(3, 2);
        const ids = try w.beginNested(1, 2);
        const pid = try w.beginNested(1, 2);
        try w.writeVarintFieldAlways(1, victim);
        try w.endNested(pid);
        try w.endNested(ids);
        try w.endNested(sel);
        const del = try c.call("/qdrant.Points/Delete", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, del.status);
        Admit.deleted = victim;
    }
    for ([_]usize{ 7, 123, 124, 301 }) |qi| {
        const q = stored[qi * 16 ..][0..16];
        for (cases[2..]) |cs| {
            const tn = filteredTruth(stored, q, cs.admit, 10, &truth);
            try testing.expectEqual(@as(usize, 10), tn);
            for ([_]bool{ false, true }) |exact| {
                const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "sh", q, .{
                    .hnsw_ef = n,
                    .exact = exact,
                    .filter = .{ .raw = cs.raw },
                }), &out);
                try testing.expectEqual(grpc.Status.ok, resp.status);
                try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
                for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
            }
        }
    }
}

/// `must` a `FieldCondition` on `d` with `DatetimeRange { lt = hi, gte = lo }`,
/// whole seconds.
fn writeDatetimeWindow(w: *wire.Writer, lo: i64, hi: i64) !void {
    const cond = try w.beginNested(2, 2);
    const fc = try w.beginNested(1, 2);
    try w.writeStringField(1, "d");
    const dr = try w.beginNested(8, 2);
    for ([_]struct { u32, i64 }{ .{ 1, hi }, .{ 3, lo } }) |b| {
        const ts = try w.beginNested(b[0], 2);
        try w.writeVarintFieldAlways(1, @bitCast(b[1]));
        try w.endNested(ts);
    }
    try w.endNested(dr);
    try w.endNested(fc);
    try w.endNested(cond);
}

/// One `Struct.fields` entry (field 1) of a `struct_value`, `key: value`
/// with the value a string or an integer.
fn writeStructField(w: *wire.Writer, key: []const u8, value: union(enum) { s: []const u8, i: i64 }) !void {
    const f = try w.beginNested(1, 2);
    try w.writeStringField(1, key);
    const v = try w.beginNested(2, 2);
    switch (value) {
        .s => |s| try w.writeStringField(core.payload.value_string, s),
        .i => |i| try w.writeVarintFieldAlways(core.payload.value_integer, @bitCast(i)),
    }
    try w.endNested(v);
    try w.endNested(f);
}

/// Points `first..` with `{"m": [{"k": "k<i % 5>"}, {"k": "z", "n": i}],
/// "o": {"p": "yes" when i % 3 == 0 else "no"}}`.
fn buildUpsertNested(buf: []u8, name: []const u8, first: usize, vecs: []const []const f32) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    var kb: [8]u8 = undefined;
    for (vecs, first..) |v, i| {
        const pt = try w.beginNested(3, 3);
        try writePointId(&w, i);
        {
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "m");
            const val = try w.beginNested(2, 2);
            const list = try w.beginNested(core.payload.value_list, 2);
            const e0 = try w.beginNested(1, 2);
            const s0 = try w.beginNested(core.payload.value_struct, 2);
            try writeStructField(&w, "k", .{ .s = try std.fmt.bufPrint(&kb, "k{d}", .{i % 5}) });
            try w.endNested(s0);
            try w.endNested(e0);
            const e1 = try w.beginNested(1, 2);
            const s1 = try w.beginNested(core.payload.value_struct, 2);
            try writeStructField(&w, "k", .{ .s = "z" });
            try writeStructField(&w, "n", .{ .i = @intCast(i) });
            try w.endNested(s1);
            try w.endNested(e1);
            try w.endNested(list);
            try w.endNested(val);
            try w.endNested(entry);
        }
        {
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "o");
            const val = try w.beginNested(2, 2);
            const s = try w.beginNested(core.payload.value_struct, 2);
            try writeStructField(&w, "p", .{ .s = if (i % 3 == 0) "yes" else "no" });
            try w.endNested(s);
            try w.endNested(val);
            try w.endNested(entry);
        }
        try writePointVector(&w, v);
        try w.endNested(pt);
    }
    return w.written();
}

/// A `Condition.field` under `clause` with `Range { gte = 3, lt = 1 }`.
fn writeRangeWindow(w: *wire.Writer, clause: u32, key: []const u8, gte: f64, lt: f64) !void {
    const cond = try w.beginNested(clause, 2);
    const fc = try w.beginNested(1, 2);
    try w.writeStringField(1, key);
    const rg = try w.beginNested(3, 2);
    try w.tag(1, .fixed64);
    try w.fixed64(@bitCast(lt));
    try w.tag(3, .fixed64);
    try w.fixed64(@bitCast(gte));
    try w.endNested(rg);
    try w.endNested(fc);
    try w.endNested(cond);
}

test "e2e: filters on nested payload paths return the brute-force filtered top-k, indexed or not" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    {
        const body = try buildCreateCollectionWith(&req_buf, "nk", 16, 2, .{ .full_scan_threshold = null }); // Euclid
        const cr = try c.call("/qdrant.Collections/Create", body, &out);
        try testing.expectEqual(grpc.Status.ok, cr.status);
    }
    const n = 300;
    var prng = std.Random.DefaultPrng.init(0x4e57);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, n * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    var batch: [60][]const f32 = undefined;
    var i: usize = 0;
    while (i < n) : (i += batch.len) {
        for (&batch, 0..) |*v, j| v.* = stored[(i + j) * 16 ..][0..16];
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertNested(&req_buf, "nk", i, &batch), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    _ = try waitGreen(&c, "nk", &req_buf, &out);

    const Admit = struct {
        fn k2(j: usize) bool {
            return j % 5 == 2;
        }
        fn yesInWindow(j: usize) bool {
            return j % 3 == 0 and j >= 100 and j < 200;
        }
        fn notK1Below150(j: usize) bool {
            return j % 5 != 1 and j < 150;
        }
    };
    var conds: [3][256]u8 = undefined;
    // must `m[].k` = "k2".
    var w0 = wire.Writer.init(&conds[0]);
    try writeKeywordCondition(&w0, 2, "m[].k", "k2");
    // must `o.p` = "yes", must `m[].n` in [100, 200).
    var w1 = wire.Writer.init(&conds[1]);
    try writeKeywordCondition(&w1, 2, "o.p", "yes");
    try writeRangeWindow(&w1, 2, "m[].n", 100, 200);
    // must_not `m[].k` = "k1", must `m[1].n` in [0, 150).
    var w2 = wire.Writer.init(&conds[2]);
    try writeKeywordCondition(&w2, 3, "m[].k", "k1");
    try writeRangeWindow(&w2, 2, "m[1].n", 0, 150);
    const Case = struct { raw: []const u8, admit: *const fn (usize) bool };
    const cases = [_]Case{
        .{ .raw = w0.written(), .admit = &Admit.k2 },
        .{ .raw = w1.written(), .admit = &Admit.yesInWindow },
        .{ .raw = w2.written(), .admit = &Admit.notK1Below150 },
    };
    var truth: [16]u64 = undefined;
    var pts: [16]PointPayload = undefined;
    // Unindexed, then with a keyword index on `m[].k` and a float index on
    // `m[].n`, which the planner reads for the first two cases.
    for (0..2) |pass| {
        if (pass == 1) {
            for ([_]struct { []const u8, u64 }{ .{ "m[].k", 0 }, .{ "m[].n", 2 } }) |fi| {
                const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "nk", fi[0], fi[1]), &out);
                try testing.expectEqual(grpc.Status.ok, resp.status);
            }
            var w = wire.Writer.init(&req_buf);
            try w.writeStringField(1, "nk");
            const info = try c.call("/qdrant.Collections/Get", w.written(), &out);
            var schema: [4]SchemaEntry = undefined;
            try testing.expectEqual(@as(usize, 2), try readPayloadSchema(info.body, &schema));
            try testing.expectEqualStrings("m[].k", schema[0].name);
            try testing.expectEqual(@as(u64, 1), schema[0].data_type);
            // Two `k`s per point, one `n`.
            try testing.expectEqual(@as(u64, 2 * n), schema[0].points);
            try testing.expectEqualStrings("m[].n", schema[1].name);
            try testing.expectEqual(@as(u64, n), schema[1].points);
        }
        for ([_]usize{ 2, 140, 299 }) |qi| {
            const q = stored[qi * 16 ..][0..16];
            for (cases) |cs| {
                const tn = filteredTruth(stored, q, cs.admit, 10, &truth);
                try testing.expectEqual(@as(usize, 10), tn);
                for ([_]bool{ false, true }) |exact| {
                    const resp = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "nk", q, .{
                        .hnsw_ef = n,
                        .exact = exact,
                        .filter = .{ .raw = cs.raw },
                    }), &out);
                    try testing.expectEqual(grpc.Status.ok, resp.status);
                    try testing.expectEqual(@as(usize, 10), try readFirstBatchPayloads(resp.body, &pts));
                    for (pts[0..10], truth[0..10]) |p, want| try testing.expectEqual(want, p.id);
                }
            }
        }
    }

    // A path Qdrant does not parse is refused with its message, in a filter
    // and in CreateFieldIndex.
    var wb = wire.Writer.init(&conds[0]);
    try writeKeywordCondition(&wb, 2, "m[x]", "k2");
    const bad = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "nk", stored[0..16], .{ .filter = .{ .raw = wb.written() } }), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, bad.status);
    try testing.expectEqualStrings("Invalid json path: 'm[x]'", bad.message);
    const bad_index = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "nk", "m.", 0), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, bad_index.status);
    try testing.expectEqualStrings("Invalid json path: 'm.'", bad_index.message);
}

test "e2e: Scroll with a filter pages the matching points in id order, with their payloads" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "sf", 2, 3), &out);

    var ids: [40]u64 = undefined;
    var vecs: [40][]const f32 = undefined;
    var kws: [40][]const u8 = undefined;
    var ints: [40]i64 = undefined;
    const v0 = [_]f32{ 1, 0 };
    for (0..40) |i| {
        ids[i] = 39 - i; // out of order on the wire, in order on the page
        vecs[i] = &v0;
        kws[i] = if ((39 - i) % 2 == 1) "odd" else "even";
        ints[i] = @intCast(39 - i);
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "sf", &ids, &vecs, &kws, &ints), &out);

    // `ScrollPoints { collection_name = 1; filter = 2; limit = 4; with_payload = 6 }`.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "sf");
    {
        const fl = try w.beginNested(2, 2);
        try writeKeywordCondition(&w, 2, "a", "odd");
        try w.endNested(fl);
    }
    try w.writeVarintField(4, 5);
    {
        const wp = try w.beginNested(6, 2);
        try w.writeBoolField(1, true);
        try w.endNested(wp);
    }
    const p1 = try c.call("/qdrant.Points/Scroll", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, p1.status);
    const page = try decodeScroll(p1.body);
    try testing.expectEqual(@as(usize, 5), page.n);
    for (page.ids[0..5], [_]u64{ 1, 3, 5, 7, 9 }) |got, want| try testing.expectEqual(want, got);
    // The cursor is the next *admitted* point.
    try testing.expectEqual(@as(?u64, 11), page.next);
    // And the payload rode along: the first point's entries carry `a = odd`.
    var r = wire.Reader.init(p1.body);
    var saw_payload = false;
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != 2) {
            try r.skip(t.wire_type);
            continue;
        }
        var rp = try r.nested();
        while (!rp.atEnd()) {
            const rt = try rp.tag();
            if (rt.field == 2) {
                const kv = core.payload.splitEntry(try rp.bytes()).?;
                if (std.mem.eql(u8, kv.key, "a")) saw_payload = true;
            } else try rp.skip(rt.wire_type);
        }
        break;
    }
    try testing.expect(saw_payload);
}

test "e2e: SetPayload merges keys, and a filter sees the merged value" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "sp", 2, 3), &out);

    var ids: [4]u64 = .{ 0, 1, 2, 3 };
    var vecs: [4][]const f32 = undefined;
    var kws: [4][]const u8 = .{ "k0", "k0", "k0", "k0" };
    var ints: [4]i64 = .{ 0, 1, 2, 3 };
    const v0 = [_]f32{ 1, 0 };
    for (&vecs) |*v| v.* = &v0;
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "sp", &ids, &vecs, &kws, &ints), &out);

    // `SetPayloadPoints { collection_name = 1; wait = 2; payload = 3;
    // points_selector = 5 { PointsIdsList points = 1 { ids = 1 } } }`.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "sp");
    try w.writeBoolField(2, true);
    try writePayloadEntry(&w, "a", "zzz");
    {
        const sel = try w.beginNested(5, 2);
        const list = try w.beginNested(1, 2);
        const pid = try w.beginNested(1, 2);
        try w.writeVarintFieldAlways(1, 3);
        try w.endNested(pid);
        try w.endNested(list);
        try w.endNested(sel);
    }
    const resp = try c.call("/qdrant.Points/SetPayload", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    const q = [_]f32{ 1, 0 };
    var pts: [4]PointPayload = undefined;
    const fq = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "sp", &q, .{
        .with_payload = true,
        .filter = .{ .keyword = "zzz" },
    }), &out);
    try testing.expectEqual(grpc.Status.ok, fq.status);
    try testing.expectEqual(@as(usize, 1), try readFirstBatchPayloads(fq.body, &pts));
    try testing.expectEqual(@as(u64, 3), pts[0].id);
    // The key not set survived the merge.
    try testing.expectEqual(@as(?i64, 3), pts[0].integer("n"));

    // A point that does not exist: NOT_FOUND, as Qdrant answers.
    var w2 = wire.Writer.init(&req_buf);
    try w2.writeStringField(1, "sp");
    try writePayloadEntry(&w2, "a", "zzz");
    {
        const sel = try w2.beginNested(5, 2);
        const list = try w2.beginNested(1, 2);
        const pid = try w2.beginNested(1, 2);
        try w2.writeVarintFieldAlways(1, 99);
        try w2.endNested(pid);
        try w2.endNested(list);
        try w2.endNested(sel);
    }
    const missing = try c.call("/qdrant.Points/SetPayload", w2.written(), &out);
    try testing.expectEqual(grpc.Status.not_found, missing.status);

    // As Qdrant's chunks of 32: a missing id fails the request after its
    // chunk's existing points took the payload, and later chunks are not
    // applied. Ids 99 (missing), then 0 thirty-one times, then 1.
    var w3 = wire.Writer.init(&req_buf);
    try w3.writeStringField(1, "sp");
    try w3.writeBoolField(2, true);
    try writePayloadEntry(&w3, "a", "yyy");
    {
        const sel = try w3.beginNested(5, 2);
        const list = try w3.beginNested(1, 2);
        for (0..33) |k| {
            const pid = try w3.beginNested(1, 2);
            try w3.writeVarintFieldAlways(1, if (k == 0) 99 else if (k < 32) 0 else 1);
            try w3.endNested(pid);
        }
        try w3.endNested(list);
        try w3.endNested(sel);
    }
    const partial = try c.call("/qdrant.Points/SetPayload", w3.written(), &out);
    try testing.expectEqual(grpc.Status.not_found, partial.status);
    const pq = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "sp", &q, .{
        .with_payload = true,
        .filter = .{ .keyword = "yyy" },
    }), &out);
    try testing.expectEqual(grpc.Status.ok, pq.status);
    try testing.expectEqual(@as(usize, 1), try readFirstBatchPayloads(pq.body, &pts));
    try testing.expectEqual(@as(u64, 0), pts[0].id);
}

test "e2e: filter constructs outside the keyword/integer match are refused by name" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "rf", 2, 3), &out);

    // A `GeoRadius` condition (`FieldCondition.geo_radius = 5`).
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "rf");
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, "rf");
    {
        const query = try w.beginNested(3, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, &[_]f32{ 1, 0 });
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(query);
    }
    {
        const fl = try w.beginNested(5, 2);
        const cond = try w.beginNested(2, 2);
        const fc = try w.beginNested(1, 2);
        try w.writeStringField(1, "n");
        const gr = try w.beginNested(5, 2);
        try w.endNested(gr);
        try w.endNested(fc);
        try w.endNested(cond);
        try w.endNested(fl);
    }
    try w.endNested(qp);
    const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
    try testing.expectEqual(grpc.Status.unimplemented, resp.status);
    try testing.expectEqualStrings("geo conditions (§1 non-goal)", resp.message);

    // A geo field index.
    const geo = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "rf", "loc", 3), &out);
    try testing.expectEqual(grpc.Status.unimplemented, geo.status);
    try testing.expect(std.mem.indexOf(u8, geo.message, "keyword, integer, float, datetime and text") != null);

    // `field_type` as Qdrant's `convert_field_type` reads it: absent is not
    // keyword, an unknown value is refused, and params must match the type.
    {
        const FieldTypeCase = struct { field_type: ?u64, variant: ?u32, status: grpc.Status, says: []const u8 };
        for ([_]FieldTypeCase{
            .{ .field_type = null, .variant = null, .status = .invalid_argument, .says = "cannot convert field_type" },
            .{ .field_type = 99, .variant = 3, .status = .invalid_argument, .says = "field type is missing" },
            .{ .field_type = 99, .variant = null, .status = .unimplemented, .says = "field index type inference (an unknown field_type without params)" },
            .{ .field_type = 0, .variant = 2, .status = .invalid_argument, .says = "field_type and field_index_params do not match" },
        }) |ft| {
            var wf = wire.Writer.init(&req_buf);
            try wf.writeStringField(1, "rf");
            try wf.writeBoolField(2, true);
            try wf.writeStringField(3, "a");
            if (ft.field_type) |v| try wf.writeVarintFieldAlways(4, v);
            if (ft.variant) |v| {
                const pip = try wf.beginNested(5, 2);
                const vp = try wf.beginNested(v, 2);
                try wf.endNested(vp);
                try wf.endNested(pip);
            }
            const fr = try c.call("/qdrant.Points/CreateFieldIndex", wf.written(), &out);
            try testing.expectEqual(ft.status, fr.status);
            try testing.expectEqualStrings(ft.says, fr.message);
        }
    }

    // `UpsertPoints.update_mode = 8` (`update_only`): used to be skipped and
    // answered with an unconditional upsert, which inserts the points the
    // client asked not to insert.
    var wu = wire.Writer.init(&req_buf);
    try wu.writeStringField(1, "rf");
    try wu.writeVarintFieldAlways(8, 1);
    const um = try c.call("/qdrant.Points/Upsert", wu.written(), &out);
    try testing.expectEqual(grpc.Status.unimplemented, um.status);
    try testing.expectEqualStrings("UpsertPoints.update_mode", um.message);

    // `ScrollPoints.with_vectors { include = 2 }`: the same refusal
    // `QueryPoints` gives, not a bare `true` that returned every vector.
    var ws = wire.Writer.init(&req_buf);
    try ws.writeStringField(1, "rf");
    {
        const wv = try ws.beginNested(7, 2);
        const inc = try ws.beginNested(2, 2);
        try ws.writeStringField(1, "v");
        try ws.endNested(inc);
        try ws.endNested(wv);
    }
    const sv = try c.call("/qdrant.Points/Scroll", ws.written(), &out);
    try testing.expectEqual(grpc.Status.unimplemented, sv.status);
    try testing.expectEqualStrings("named vector output selectors", sv.message);
}

test "e2e: Delete of a missing collection is result=false, Create over an existing one is ALREADY_EXISTS" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    const readResult = struct {
        fn f(body: []const u8) !bool {
            var r = wire.Reader.init(body);
            var result = false;
            while (!r.atEnd()) {
                const t = try r.tag();
                if (t.field == 1) result = try r.boolean() else try r.skip(t.wire_type);
            }
            return result;
        }
    }.f;

    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "ghost");
        const resp = try c.call("/qdrant.Collections/Delete", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expect(!try readResult(resp.body));
    }
    {
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "dup", 4, 3), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expect(try readResult(resp.body));
    }
    {
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "dup", 8, 2), &out);
        try testing.expectEqual(grpc.Status.already_exists, resp.status);
        // And the original is untouched.
        try testing.expectEqual(@as(usize, 4), h.engine.find("dup").?.config.dim);
    }
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "dup");
        const resp = try c.call("/qdrant.Collections/Delete", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expect(try readResult(resp.body));
    }
}

// =========================================================================
// §2: `time` is measured from arrival, not from dequeue
// =========================================================================

/// A handler that takes a fixed 40 ms and answers OK, so queueing is the only
/// variable between requests.
fn slowDispatch(_: *anyopaque, _: usize, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 40 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    var w = wire.Writer.init(out.available());
    w.writeBoolField(1, true) catch @panic("response buffer full");
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = .ok,
        .body = out.commit(w.pos),
    };
}

fn timedCall(port: u16, out_time: *f64, failed: *std.atomic.Value(bool)) void {
    var c = Client.connect(port) catch {
        failed.store(true, .release);
        return;
    };
    defer c.close();
    var out: [1024]u8 = undefined;
    const resp = c.call("/x/y", &.{}, &out) catch {
        failed.store(true, .release);
        return;
    };
    if (resp.status != .ok) {
        failed.store(true, .release);
        return;
    }
    // `time` is field 2, appended by the worker.
    var r = wire.Reader.init(resp.body);
    var t: f64 = -1;
    while (!r.atEnd()) {
        const tag = r.tag() catch break;
        if (tag.field == 2) t = r.double() catch break else r.skip(tag.wire_type) catch break;
    }
    if (t < 0) failed.store(true, .release);
    out_time.* = t;
}

test "e2e: reported time includes the time spent queued for a worker" {
    // Two workers, four simultaneous requests, each 40 ms of handler time.
    // Two run at once; the other two wait a full request behind them, so
    // their `time` must be about twice the first pair's. Timing from dequeue
    // (the old behaviour) reports ~40 ms for all four, hiding a saturated
    // pool from the one number bfb takes as the server-side latency.
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 2,
        .streams_per_conn = 2,
        .connections_per_io = 4,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, slowDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();
    defer srv.stop();

    var times = [_]f64{ 0, 0, 0, 0 };
    var failed = std.atomic.Value(bool).init(false);
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, timedCall, .{ port, &times[i], &failed });
    for (threads) |t| t.join();
    try testing.expect(!failed.load(.acquire));

    std.mem.sort(f64, &times, {}, std.sort.asc(f64));
    // Everyone waited at least the handler's own 40 ms.
    try testing.expect(times[0] >= 0.039);
    // And the slowest waited for a whole earlier request as well. 1.6x rather
    // than 2x leaves room for scheduling jitter without letting the
    // dequeue-timed answer (ratio ~1.0) through.
    try testing.expect(times[3] >= times[0] * 1.6);
}

// =========================================================================
// Transport: frame sizes, flow control, cancellation, backpressure
// =========================================================================

/// The number of `ScoredPoint`s in each `BatchResult` of a QueryBatch
/// response, in order. Returns how many batches there were.
fn countBatchResults(body: []const u8, counts: []usize) !usize {
    var r = Batches.init(body);
    var n: usize = 0;
    while (try r.next()) |b| : (n += 1) {
        var batch = b;
        var k: usize = 0;
        while (try batch.next()) |_| k += 1;
        if (n < counts.len) counts[n] = k;
    }
    return n;
}

test "e2e: a QueryBatch response over 16 KiB is split into frames the client's max frame size allows" {
    // bfb's default search shape, 16 queries x limit 100, encodes to well
    // over hyper's 16 384-byte SETTINGS_MAX_FRAME_SIZE. Written as one DATA
    // frame it drew FRAME_SIZE_ERROR and a GOAWAY from the client, which
    // took every in-flight call on the connection with it. The test client
    // enforces the same limit (`Client.max_frame_size`), so this failed with
    // `error.FrameSizeError` before the body was split.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    const dim = 8;
    const n = 256;
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "wide", dim, 3), &out);

    const stored = try testing.allocator.alloc(f32, n * dim);
    defer testing.allocator.free(stored);
    var prng = std.Random.DefaultPrng.init(0xbead);
    for (stored) |*x| x.* = prng.random().float(f32);
    try uploadRandom(&c, "wide", dim, stored, &req_buf, &out);

    var qs: [16][]const f32 = undefined;
    for (&qs, 0..) |*q, i| q.* = stored[i * dim ..][0..dim];
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "wide", &qs, 100), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    // The shape: several DATA frames, each within the limit (checked by the
    // client as it reads), then trailers.
    try testing.expect(resp.body.len > 16 * 1024);
    try testing.expect(resp.data_frames >= 2);
    try testing.expect(resp.saw_end_stream);

    var counts: [16]usize = undefined;
    try testing.expectEqual(@as(usize, 16), try countBatchResults(resp.body, &counts));
    for (counts) |k| try testing.expectEqual(@as(usize, 100), k);
}

/// A handler that answers with a body of `big_body_len` patterned bytes after
/// a short delay, so several are in flight at once and the responses are far
/// larger than a frame, a small write buffer, or a default flow-control
/// window.
const big_body_len: usize = 200 * 1024;
fn bigDispatch(_: *anyopaque, _: usize, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    const dst = out.available()[0..big_body_len];
    for (dst, 0..) |*b, i| b.* = @truncate(i ^ req.stream_id);
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = .ok,
        .body = out.commit(big_body_len),
        // The body is not a protobuf message; keep the worker from
        // appending a `time` field to it.
        .wants_time = false,
    };
}

fn expectBigBody(resp: Client.Response, sid: u31) !void {
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(big_body_len, resp.body.len);
    for (resp.body, 0..) |b, i| {
        if (b != @as(u8, @truncate(i ^ sid))) return error.BodyCorrupt;
    }
}

/// A server around `bigDispatch` with a deliberately small write buffer.
fn startBigServer(write_buffer: usize, workers: usize) !*server.Server {
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = workers,
        .streams_per_conn = 8,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = big_body_len + 64,
        .write_buffer = write_buffer,
        // Small, so a client that stops reading backs the write buffer up
        // within a few frames instead of after megabytes of kernel buffer.
        .sndbuf = 16 * 1024,
    }, bigDispatch, @ptrCast(&dummy));
    errdefer srv.deinit();
    _ = try srv.bind();
    try srv.start();
    return srv;
}

fn stopServer(srv: *server.Server) void {
    srv.stop();
    srv.deinit();
}

test "e2e: a body larger than the peer's windows is parked and finishes as WINDOW_UPDATEs arrive" {
    // A client at the RFC defaults, 65 535-byte windows, asking for 200 KiB:
    // the server may only send a window's worth, then must wait. It used to
    // send everything, which a conforming client answers with
    // FLOW_CONTROL_ERROR; the test client checks the same thing.
    const srv = try startBigServer(1 << 20, 2);
    defer stopServer(srv);
    const port = try server.boundPort(srv.io[0].listen_fd);

    var c = try Client.connectWith(port, .{ .stream_window = 65535, .conn_window = 65535 });
    defer c.close();
    const out = try testing.allocator.alloc(u8, big_body_len + 4096);
    defer testing.allocator.free(out);

    // Two in flight, so the connection window is contended as well.
    const a = try c.send("/x/y", &.{});
    const b = try c.send("/x/y", &.{});
    try expectBigBody(try c.readResponse(a, out), a);
    try expectBigBody(try c.readResponse(b, out), b);
    // Every DATA frame was released, so the window is back where it began.
    try testing.expectEqual(@as(i64, 65535), c.conn_window);
}

test "e2e: a slow reader with a small write buffer gets every response and no GOAWAY" {
    // Eight 200 KiB responses into a 32 KiB write buffer, to a client that
    // has stopped reading. Before parking, a completion that did not fit
    // became INTERNAL "response buffer overflow" (or was silently dropped),
    // and a PING arriving while the buffer was full turned into a
    // PROTOCOL_ERROR GOAWAY because its ACK could not be written.
    const srv = try startBigServer(32 * 1024, 2);
    defer stopServer(srv);
    const port = try server.boundPort(srv.io[0].listen_fd);

    var c = try Client.connectWith(port, .{ .rcvbuf = 4096 });
    defer c.close();

    var sids: [8]u31 = undefined;
    for (&sids, 0..) |*sid, i| {
        sid.* = try c.send("/x/y", &.{});
        // Control frames while the server's output is backed up.
        if (i % 2 == 0) try c.ping();
    }
    // Do not read: let the socket, then the write buffer, fill up.
    var ts = linux.timespec{ .sec = 0, .nsec = 300 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    // Now that the buffer is nearly full, a burst of PINGs whose ACKs
    // (17 bytes each) exceed the whole 32 KiB buffer, so the reader has to
    // pause and resume, whatever headroom the parked bodies left.
    for (0..2500) |_| try c.ping();
    _ = linux.nanosleep(&ts, null);

    const out = try testing.allocator.alloc(u8, big_body_len + 4096);
    defer testing.allocator.free(out);
    for (sids) |sid| try expectBigBody(try c.readResponse(sid, out), sid);
    try testing.expectEqual(@as(usize, 0), c.retainedFrames());

    // The connection is still good, and every PING was answered, none was
    // dropped and none turned into a GOAWAY.
    const again = try c.send("/x/y", &.{});
    try expectBigBody(try c.readResponse(again, out), again);
    try testing.expectEqual(@as(usize, 2504), c.ping_acks);
    // The reader did pause on the full buffer at least once, so the above
    // exercised the pause-and-resume path rather than a buffer that never
    // filled.
    try testing.expect(srv.totalStats().pauses > 0);
}

/// A handler that takes 20 ms and echoes the stream id, so a response can be
/// matched to its request.
fn echoDispatch(_: *anyopaque, _: usize, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    var w = wire.Writer.init(out.available());
    w.writeVarintFieldAlways(1, req.stream_id) catch @panic("response buffer full");
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = .ok,
        .body = out.commit(w.pos),
    };
}

fn expectEcho(resp: Client.Response, sid: u31) !void {
    try testing.expectEqual(grpc.Status.ok, resp.status);
    var r = wire.Reader.init(resp.body);
    const t = try r.tag();
    try testing.expectEqual(@as(u32, 1), t.field);
    try testing.expectEqual(@as(u64, sid), try r.varint());
}

test "e2e: streams cancelled under load are dropped, and every later request is answered" {
    // Four slots, one worker, and a client that cancels two of every four
    // requests while they are queued or running. A cancelled slot used to be
    // freed on the spot; the next HEADERS reused it under the worker, and
    // when that worker's completion arrived its `closeStream` reset the new
    // stream, whose response then never went out, while the cancelled
    // stream's response *did*. Here that shows up as a timeout on a later
    // read, or as frames retained for a cancelled stream id.
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 4,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, echoDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();
    defer srv.stop();

    var c = try Client.connect(port);
    defer c.close();
    var out: [4096]u8 = undefined;

    for (0..8) |round| {
        // Fill the pool: the first runs, the rest queue behind it.
        var sids: [4]u31 = undefined;
        for (&sids) |*sid| sid.* = try c.send("/x/y", &.{});
        // Cancel two: on even rounds two that are queued, on odd rounds the
        // one the worker is running and the one behind it. The RSTs land
        // within microseconds, while the worker is still on the first, so
        // every cancelled stream is dispatched-and-owned when reset. The
        // last stream is always kept: the single worker completes in order,
        // so by the time its response is read every cancelled completion
        // has drained and freed its slot for the next round.
        const drop = if (round % 2 == 0) [_]usize{ 1, 2 } else [_]usize{ 0, 1 };
        for (drop) |d| try c.reset(sids[d]);
        for (sids, 0..) |sid, i| {
            if (i == drop[0] or i == drop[1]) continue;
            try expectEcho(try c.readResponse(sid, &out), sid);
        }
    }
    // Every kept request was answered exactly once above. A cancelled one may
    // legally have been answered if its response beat the RST (counted in
    // `late_cancelled`, timing-dependent, so not asserted either way); what
    // must hold is that nothing is left over, nothing was stranded, and the
    // connection still serves.
    try testing.expectEqual(@as(usize, 0), c.retainedFrames());
    try testing.expectEqual(@as(u64, 32), srv.totalStats().requests);
    const after = try c.send("/x/y", &.{});
    try expectEcho(try c.readResponse(after, &out), after);
    try testing.expectEqual(@as(usize, 0), c.retainedFrames());
}

test "e2e: a stream reset while its body is parked frees the slot and the connection stays usable" {
    // With 65 535-byte windows the 200 KiB body parks after the first
    // window's worth. A reset then must drop the parked remainder and free
    // the slot; the parked state used to be dropped but the slot kept
    // `.closed` forever, since no completion was ever going to free it.
    // Eight slots, so nine further calls fail with REFUSED_STREAM if even one
    // leaked.
    const srv = try startBigServer(1 << 20, 1);
    defer stopServer(srv);
    const port = try server.boundPort(srv.io[0].listen_fd);

    var c = try Client.connectWith(port, .{ .stream_window = 65535, .conn_window = 65535 });
    defer c.close();
    const out = try testing.allocator.alloc(u8, big_body_len + 4096);
    defer testing.allocator.free(out);

    for (0..9) |_| {
        const sid = try c.send("/x/y", &.{});
        // Wait until the first window's worth is here, unread: the body is
        // parked on the server at exactly this point, so the reset lands on
        // a parked stream every time rather than whenever a sleep says.
        try c.awaitData(sid, 65535);
        try c.reset(sid);
        try c.dropResetFrames();
    }
    // Every slot must be free again: eight in flight at once, then a ninth,
    // each answered in full. A leaked slot shows as REFUSED_STREAM.
    var sids: [8]u31 = undefined;
    for (&sids) |*sid| sid.* = try c.send("/x/y", &.{});
    for (sids) |sid| try expectBigBody(try c.readResponse(sid, out), sid);
    const last = try c.send("/x/y", &.{});
    try expectBigBody(try c.readResponse(last, out), last);
    // The parked bodies did go out up to the window, were dropped as late
    // frames for a reset stream, and their bytes released.
    try testing.expect(c.late_cancelled > 0);
    try testing.expectEqual(@as(i64, 65535), c.conn_window);
}

test "e2e: stopping the server sends GOAWAY to open connections" {
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 2,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, echoDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();

    var c = try Client.connect(port);
    defer c.close();
    var out: [4096]u8 = undefined;
    const sid = try c.send("/x/y", &.{});
    try expectEcho(try c.readResponse(sid, &out), sid);

    srv.stop();
    // The next read yields the GOAWAY, then EOF: `readResponse` reports it
    // as an error rather than a timeout, and the frame names the last
    // stream the server processed.
    try testing.expectError(error.Goaway, c.readResponse(sid + 2, &out));
    var pos: usize = 0;
    var saw = false;
    while (pos + h2.frame_header_len <= c.len) {
        const fh = h2.FrameHeader.parse(c.buf[pos..][0..h2.frame_header_len]);
        if (fh.frame_type == .goaway) {
            const last = std.mem.readInt(u32, c.buf[pos + h2.frame_header_len ..][0..4], .big);
            try testing.expectEqual(@as(u32, sid), last);
            saw = true;
        }
        pos += h2.frame_header_len + fh.length;
    }
    try testing.expect(saw);
}

test "e2e: requests arriving during stop are answered or named below the GOAWAY, never stranded" {
    // One worker at 20 ms per request and a queue built up ahead of `stop`,
    // with the client still sending while the workers drain and join. `stop`
    // used to close the submit queue and join the workers with the I/O
    // threads still dispatching into it: those requests were counted in the
    // GOAWAY's last stream id and never answered.
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 32,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, echoDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();

    var c = try Client.connect(port);
    defer c.close();
    var out: [4096]u8 = undefined;

    // Settle the connection (SETTINGS exchanged) before the server goes away.
    const warm = try c.send("/x/y", &.{});
    try expectEcho(try c.readResponse(warm, &out), warm);

    var sids: [32]u31 = undefined;
    var sent: usize = 0;
    // Enough queued that the join takes ~100 ms.
    while (sent < 5) : (sent += 1) sids[sent] = try c.send("/x/y", &.{});
    const stopper = try std.Thread.spawn(.{}, server.Server.stop, .{srv});
    // Keep sending while it stops, until the socket refuses or the slots
    // run out. Sends after the fd is closed fail; that is the end of it.
    while (sent < sids.len) : (sent += 1) {
        sids[sent] = c.send("/x/y", &.{}) catch break;
        var ts = linux.timespec{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    }
    stopper.join();
    c.peer_may_be_gone = true;

    // Every request is either answered (OK, or UNAVAILABLE once the workers
    // were gone), or lies above the GOAWAY's last stream id. None below it
    // may go unanswered.
    var answered: usize = 0;
    for (sids[0..sent]) |sid| {
        const resp = c.readResponse(sid, &out) catch |e| switch (e) {
            error.Goaway => {
                const last = c.goawayLastStream() orelse return error.GoawayWithoutFrame;
                try testing.expect(last < sid);
                break;
            },
            else => return e,
        };
        switch (resp.status) {
            .ok => try expectEcho(resp, sid),
            .unavailable => {},
            else => return error.UnexpectedStatus,
        }
        answered += 1;
    }
    // The five queued ahead of `stop` were all served.
    try testing.expect(answered >= 5);
}

// =========================================================================
// Semantics pinned after the conformance review
// =========================================================================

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

/// `CreateFieldIndexCollection` for a text field (`field_type = 4`) with
/// `TextIndexParams` (`field_index_params = 5`, `text_index_params = 1`).
fn buildCreateTextIndex(buf: []u8, name: []const u8, field: []const u8, opts: struct {
    tokenizer: u64 = 3,
    scoring: bool = true,
    stopwords: ?[]const u8 = "english",
    stemmer: ?[]const u8 = "english",
    phrase_matching: bool = false,
}) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    try w.writeStringField(3, field);
    try w.writeVarintFieldAlways(4, 4);
    const pip = try w.beginNested(5, 2);
    const tip = try w.beginNested(1, 2);
    try w.writeVarintFieldAlways(1, opts.tokenizer);
    try w.writeBoolField(2, true);
    if (opts.stopwords) |lang| {
        const sw = try w.beginNested(6, 2);
        try w.writeStringField(1, lang);
        try w.endNested(sw);
    }
    if (opts.stemmer) |lang| {
        const st = try w.beginNested(8, 2);
        const sb = try w.beginNested(1, 2);
        try w.writeStringField(1, lang);
        try w.endNested(sb);
        try w.endNested(st);
    }
    if (opts.phrase_matching) try w.writeBoolField(7, true);
    if (opts.scoring) {
        const sc = try w.beginNested(12, 2);
        try w.writeVarintFieldAlways(1, 0); // Bm25
        try w.endNested(sc);
    }
    try w.endNested(tip);
    try w.endNested(pip);
    return w.written();
}

/// One point with a 4-d vector and `body` as a string, or as an array.
fn buildUpsertText(buf: []u8, name: []const u8, id: u64, values: []const []const u8, as_array: bool) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    const pt = try w.beginNested(3, 3);
    try writePointId(&w, id);
    {
        const entry = try w.beginNested(3, 2);
        try w.writeStringField(1, "body");
        const val = try w.beginNested(2, 2);
        if (as_array) {
            const list = try w.beginNested(7, 2); // list_value
            for (values) |v| {
                const item = try w.beginNested(1, 2);
                // A oneof member is on the wire even when empty, as a client
                // encodes `""`; `writeStringField` would drop it.
                try w.tag(4, .length_delimited);
                try w.varint(v.len);
                try w.raw(v);
                try w.endNested(item);
            }
            try w.endNested(list);
        } else {
            try w.writeStringField(4, values[0]);
        }
        try w.endNested(val);
        try w.endNested(entry);
    }
    try writePointVector(&w, &[_]f32{ 1, 0, 0, 0 });
    try w.endNested(pt);
    return w.written();
}

/// A `QueryBatch` of one `text` query on `using`.
fn buildTextQuery(buf: []u8, name: []const u8, using: ?[]const u8, query: []const u8, threshold: ?f32) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    const qv = try w.beginNested(3, 3);
    const tq = try w.beginNested(12, 2);
    try w.writeStringField(1, query);
    try w.endNested(tq);
    try w.endNested(qv);
    if (using) |u| try w.writeStringField(4, u);
    if (threshold) |th| try w.writeFloatFieldAlways(7, th);
    try w.writeVarintFieldAlways(8, 10);
    try w.endNested(qp);
    return w.written();
}

test "e2e: BM25 over a text index, Qdrant's text query with its scores and refusals" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "bm25", 4, 3), &out);

    // Outside decisions.md's scope, refused by name; an unset tokenizer is
    // Qdrant's own INVALID_ARGUMENT.
    const Refusal = struct { status: grpc.Status, says: []const u8, req: []const u8 };
    var rb3: [1 << 12]u8 = undefined;
    var rb4: [1 << 12]u8 = undefined;
    for ([_]Refusal{
        .{ .status = .unimplemented, .says = "other than `word`", .req = try buildCreateTextIndex(&req_buf, "bm25", "body", .{ .tokenizer = 2 }) },
        .{ .status = .invalid_argument, .says = "unknown tokenizer", .req = try buildCreateTextIndex(&rb3, "bm25", "body", .{ .tokenizer = 0 }) },
        .{ .status = .unimplemented, .says = "stopwords other than", .req = try buildCreateTextIndex(&rb4, "bm25", "body", .{ .stopwords = "german" }) },
    }) |r| {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", r.req, &out);
        try testing.expectEqual(r.status, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, r.says) != null);
    }
    {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateTextIndex(&req_buf, "bm25", "body", .{}), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    _ = try c.call("/qdrant.Points/Upsert", try buildUpsertText(&req_buf, "bm25", 1, &.{"alpha beta"}, false), &out);
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsertText(&req_buf, "bm25", 2, &.{"gamma"}, false), &out);

    var pts: [4]PointPayload = undefined;
    // qdrant/qdrant#11010's numbers: N 2, avgdl 1.5 scores point 1 at 0.609970.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildTextQuery(&req_buf, "bm25", "body", "Alpha", null), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readFirstBatchPayloads(resp.body, &pts);
        try testing.expectEqual(@as(usize, 1), n);
        try testing.expectEqual(@as(u64, 1), pts[0].id);
        try testing.expectApproxEqRel(@as(f32, 0.609970), pts[0].score, 1e-5);
    }
    // An array whose values tokenize to nothing is not a document, as in
    // Qdrant since 8cec8ad (qdrant/qdrant#11016): N stays 2, avgdl 1.5, and
    // point 1 stays at 0.609970 (it read 0.696072 when the array counted).
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsertText(&req_buf, "bm25", 3, &.{ "", "" }, true), &out);
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildTextQuery(&req_buf, "bm25", "body", "alpha", null), &out);
        _ = try readFirstBatchPayloads(resp.body, &pts);
        try testing.expectApproxEqRel(@as(f32, 0.609970), pts[0].score, 1e-5);
    }
    // Deleting the empty array over the wire leaves the statistics as they
    // were: still 0.609970.
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "bm25");
        try w.writeBoolField(2, true);
        const sel = try w.beginNested(3, 2); // points
        const ids = try w.beginNested(1, 2); // PointsIdsList
        const pid = try w.beginNested(1, 2);
        try w.writeVarintFieldAlways(1, 3);
        try w.endNested(pid);
        try w.endNested(ids);
        try w.endNested(sel);
        const del = try c.call("/qdrant.Points/Delete", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, del.status);
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildTextQuery(&req_buf, "bm25", "body", "alpha", null), &out);
        _ = try readFirstBatchPayloads(resp.body, &pts);
        try testing.expectApproxEqRel(@as(f32, 0.609970), pts[0].score, 1e-5);
    }
    // The threshold is on the BM25 score, strictly above it.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildTextQuery(&req_buf, "bm25", "body", "alpha", 0.61), &out);
        try testing.expectEqual(@as(usize, 0), try readFirstBatchPayloads(resp.body, &pts));
    }
    // `using` names the field; one without a scoring text index is refused.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildTextQuery(&req_buf, "bm25", null, "alpha", null), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "needs `using`") != null);
    }
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildTextQuery(&req_buf, "bm25", "title", "alpha", null), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "scoring text index") != null);
    }
}

/// A dense QueryBatch of one query, `[1, 0, 0, 0]`, filtered by `must` one
/// full-text match on `body`: `Match.text = 4`, `phrase = 9`, `text_any = 10`.
fn buildTextMatchQuery(buf: []u8, name: []const u8, match_field: u32, query: []const u8) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    {
        const q = try w.beginNested(3, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, &[_]f32{ 1, 0, 0, 0 });
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(q);
    }
    {
        const fl = try w.beginNested(5, 2);
        const cond = try w.beginNested(2, 2); // must
        const fc = try w.beginNested(1, 2); // FieldCondition
        try w.writeStringField(1, "body");
        const m = try w.beginNested(2, 2);
        try w.writeStringField(match_field, query);
        try w.endNested(m);
        try w.endNested(fc);
        try w.endNested(cond);
        try w.endNested(fl);
    }
    try w.writeVarintFieldAlways(8, 10);
    try w.endNested(qp);
    return w.written();
}

test "e2e: full-text match filters, indexed with the index's tokenizer or not, as Qdrant answers them" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "ft", 4, 3), &out);
    const docs = [_][]const u8{ "Running shoes for trail", "trail running guide", "a quiet road", "shoes on the road" };
    for (docs, 1..) |d, id| _ = try c.call("/qdrant.Points/Upsert", try buildUpsertText(&req_buf, "ft", id, &.{d}, false), &out);

    const Case = struct { field: u32, q: []const u8, ids: []const u64 };
    var pts: [8]PointPayload = undefined;
    const check = struct {
        fn run(cl: *Client, rb: []u8, ob: []u8, ps: []PointPayload, cases: []const Case) !void {
            for (cases) |cs| {
                const resp = try cl.call("/qdrant.Points/QueryBatch", try buildTextMatchQuery(rb, "ft", cs.field, cs.q), ob);
                try testing.expectEqual(grpc.Status.ok, resp.status);
                const n = try readFirstBatchPayloads(resp.body, ps);
                try testing.expectEqual(cs.ids.len, n);
                for (cs.ids) |want| {
                    var seen = false;
                    for (ps[0..n]) |p| seen = seen or p.id == want;
                    try testing.expect(seen);
                }
            }
        }
    }.run;

    // Unindexed: Qdrant's default word tokenizer, lowercased, no stemming.
    try check(&c, &req_buf, &out, &pts, &.{
        .{ .field = 4, .q = "RUNNING trail", .ids = &.{ 1, 2 } },
        .{ .field = 4, .q = "run", .ids = &.{} },
        .{ .field = 10, .q = "quiet shoes", .ids = &.{ 1, 3, 4 } },
        .{ .field = 9, .q = "trail running", .ids = &.{2} },
        .{ .field = 9, .q = "running trail", .ids = &.{} },
    });

    // A filter-only index (no `scoring`) with the English stemmer and
    // positions: "run" and "running" are one token now, on both sides.
    {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateTextIndex(&req_buf, "ft", "body", .{ .scoring = false, .stopwords = null, .phrase_matching = true }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try check(&c, &req_buf, &out, &pts, &.{
        .{ .field = 4, .q = "run", .ids = &.{ 1, 2 } },
        .{ .field = 4, .q = "runs trails", .ids = &.{ 1, 2 } },
        .{ .field = 9, .q = "trail runs", .ids = &.{2} },
        .{ .field = 10, .q = "roads zebra", .ids = &.{ 3, 4 } },
    });
    // It answers filters, not BM25 queries.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildTextQuery(&req_buf, "ft", "body", "run", null), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "scoring text index") != null);
    }
}

/// `SparseVector { values = 1; indices = 2 }`, both packed, as the field
/// `field` of the message being written.
fn writeSparse(w: *wire.Writer, field: u32, indices: []const u32, values: []const f32) !void {
    const sv = try w.beginNested(field, 2);
    try w.writePackedFloats(1, values);
    try w.tag(2, .length_delimited);
    var len: usize = 0;
    for (indices) |i| len += wire.varintSize(i);
    try w.varint(len);
    for (indices) |i| try w.varint(i);
    try w.endNested(sv);
}

/// One point with a dense vector under `dense_name` and a sparse one under
/// "s", as bfb sends them: `Vectors.vectors = 2`, a `NamedVectors` map.
/// A one-query `QueryBatch` of `Query.nearest_with_mmr = 9`, or, with
/// `formula` (an `Expression`'s encoded fields), one prefetch stage of the
/// nearest `stage_limit` and `Query.formula = 8` over it.
fn buildRerankQuery(buf: []u8, name: []const u8, q: []const f32, opts: struct {
    limit: u64,
    diversity: ?f32 = null,
    candidates_limit: ?u32 = null,
    formula: ?[]const u8 = null,
    prefetch: bool = true,
    stage_limit: u64 = 10,
}) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    if (opts.formula) |expr| {
        if (opts.prefetch) {
            const pf = try w.beginNested(2, 3);
            const pq = try w.beginNested(2, 3);
            const nearest = try w.beginNested(1, 3);
            const dv = try w.beginNested(2, 3);
            try w.writePackedFloats(1, q);
            try w.endNested(dv);
            try w.endNested(nearest);
            try w.endNested(pq);
            try w.writeVarintFieldAlways(7, opts.stage_limit);
            try w.endNested(pf);
        }
        const query = try w.beginNested(3, 3);
        const f = try w.beginNested(8, 3);
        const e = try w.beginNested(1, 3);
        try w.raw(expr);
        try w.endNested(e);
        try w.endNested(f);
        try w.endNested(query);
    } else {
        const query = try w.beginNested(3, 3);
        const mmr = try w.beginNested(9, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        const params = try w.beginNested(2, 2);
        if (opts.diversity) |d| try w.writeFloatFieldAlways(2, d);
        if (opts.candidates_limit) |cl| try w.writeVarintField(3, cl);
        try w.endNested(params);
        try w.endNested(mmr);
        try w.endNested(query);
    }
    try w.writeVarintFieldAlways(8, opts.limit);
    try w.endNested(qp);
    return w.written();
}

test "e2e: MMR spreads the picks and a formula rescores a prefetch, as Qdrant answers them" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "rr", 2, 1), &out);
    // Point 2 nearly duplicates point 1; point 4 is orthogonal to both.
    const vecs = [_][]const f32{ &.{ 1, 0 }, &.{ 0.99, 0.14 }, &.{ 0.7, 0.7 }, &.{ 0, 1 } };
    {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "rr", &.{ 1, 2, 3, 4 }, &vecs, &.{ "a", "a", "a", "a" }, &.{ 0, 1, 2, 30 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const q = [_]f32{ 1, 0.05 };
    var ids: [8]u64 = undefined;
    var scores: [8]f32 = undefined;
    var nearest_scores: [8]f32 = undefined;
    // No diversity is the nearest; the default candidates are `limit`.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 4, .diversity = 0 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 4), try readFirstBatch(resp.body, &ids, &nearest_scores));
        try testing.expectEqualSlices(u64, &.{ 1, 2, 3, 4 }, ids[0..4]);
    }
    // At 0.8, the near duplicate loses to the orthogonal point, and each
    // point keeps its nearest score.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 2, .diversity = 0.8, .candidates_limit = 4 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 2), try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqualSlices(u64, &.{ 1, 4 }, ids[0..2]);
        try testing.expectEqual(nearest_scores[3], scores[1]);
    }
    // $score + 0.1 * n: point 4's payload carries it to the top, and
    // point 2's lifts it past point 1.
    var expr_buf: [256]u8 = undefined;
    var ew = wire.Writer.init(&expr_buf);
    {
        const sum = try ew.beginNested(8, 2);
        const e1 = try ew.beginNested(1, 2);
        try ew.writeStringField(2, "$score");
        try ew.endNested(e1);
        const e2 = try ew.beginNested(1, 2);
        const mult = try ew.beginNested(7, 2);
        const m1 = try ew.beginNested(1, 2);
        try ew.writeFloatField(1, 0.1);
        try ew.endNested(m1);
        const m2 = try ew.beginNested(1, 2);
        try ew.writeStringField(2, "n");
        try ew.endNested(m2);
        try ew.endNested(mult);
        try ew.endNested(e2);
        try ew.endNested(sum);
    }
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 2, .formula = ew.written() }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 2), try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqualSlices(u64, &.{ 4, 2 }, ids[0..2]);
        try testing.expectApproxEqAbs(nearest_scores[3] + 3.0, scores[0], 1e-5);
    }
    // A formula without a prefetch, and a variable no point has, are refused.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 2, .formula = ew.written(), .prefetch = false }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expectEqualStrings("Validation failed: cannot apply Formula without prefetches", resp.message);
    }
    ew = wire.Writer.init(&expr_buf);
    try ew.writeStringField(2, "price");
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 2, .formula = ew.written() }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "Expected number value for price") != null);
    }
    // A stage's own refusal is reported (and taken, so it cannot attach
    // itself to a later request on the worker).
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 2, .formula = ew.written(), .stage_limit = 0 }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expectEqualStrings("prefetch limit must be at least 1", resp.message);
    }
}

test "e2e: an MMR prefetch stage leaves the stages before it to the fusion" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "rm", 2, 1), &out);
    const vecs = [_][]const f32{ &.{ 1, 0 }, &.{ 0.99, 0.14 }, &.{ 0.7, 0.7 }, &.{ 0, 1 } };
    {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "rm", &.{ 1, 2, 3, 4 }, &vecs, &.{ "a", "a", "a", "a" }, &.{ 0, 1, 2, 30 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const q = [_]f32{ 1, 0.05 };
    // RRF (k 2) over the nearest 4 (1, 2, 3, 4) and MMR's 2 at diversity
    // 0.8 (1, 4): 1 scores 1/2 + 1/2, 4 1/5 + 1/3, 2 1/3, 3 1/4. The MMR
    // stage once wrote its candidates over the first stage's hits.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "rm");
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, "rm");
    for (0..2) |stage| {
        const pf = try w.beginNested(2, 3);
        const pq = try w.beginNested(2, 3);
        const wrap = if (stage == 1) try w.beginNested(9, 3) else null;
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, &q);
        try w.endNested(dv);
        try w.endNested(nearest);
        if (wrap) |m| {
            const params = try w.beginNested(2, 2);
            try w.writeFloatFieldAlways(2, 0.8);
            try w.writeVarintField(3, 4);
            try w.endNested(params);
            try w.endNested(m);
        }
        try w.endNested(pq);
        try w.writeVarintField(7, if (stage == 1) 2 else 4);
        try w.endNested(pf);
    }
    const query = try w.beginNested(3, 3);
    try w.writeVarintFieldAlways(6, 0); // Query.fusion = RRF
    try w.endNested(query);
    try w.writeVarintFieldAlways(8, 4);
    try w.endNested(qp);
    const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    var ids: [8]u64 = undefined;
    var scores: [8]f32 = undefined;
    try testing.expectEqual(@as(usize, 4), try readFirstBatch(resp.body, &ids, &scores));
    try testing.expectEqualSlices(u64, &.{ 1, 4, 2, 3 }, ids[0..4]);
    try testing.expectApproxEqAbs(@as(f32, 1.0), scores[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 5.0 + 1.0 / 3.0), scores[1], 1e-6);
}

fn buildUpsertNamedSparse(buf: []u8, name: []const u8, dense_name: []const u8, id: u64, kw: []const u8, dense: []const f32, indices: []const u32, values: []const f32) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    const pt = try w.beginNested(3, 3);
    try writePointId(&w, id);
    try writePayloadEntry(&w, "k", kw);
    const vs = try w.beginNested(4, 3);
    const named = try w.beginNested(2, 3);
    {
        const e = try w.beginNested(1, 3);
        try w.writeStringField(1, dense_name);
        const v = try w.beginNested(2, 3);
        const dv = try w.beginNested(101, 3);
        try w.writePackedFloats(1, dense);
        try w.endNested(dv);
        try w.endNested(v);
        try w.endNested(e);
    }
    if (indices.len > 0) {
        const e = try w.beginNested(1, 3);
        try w.writeStringField(1, "s");
        const v = try w.beginNested(2, 3);
        try writeSparse(&w, 102, indices, values);
        try w.endNested(v);
        try w.endNested(e);
    }
    try w.endNested(named);
    try w.endNested(vs);
    try w.endNested(pt);
    return w.written();
}

fn buildSparseQuery(buf: []u8, name: []const u8, using: []const u8, indices: []const u32, values: []const f32, keyword: ?[]const u8) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    const query = try w.beginNested(3, 3);
    const nearest = try w.beginNested(1, 3);
    try writeSparse(&w, 3, indices, values); // VectorInput.sparse = 3
    try w.endNested(nearest);
    try w.endNested(query);
    try w.writeStringField(4, using);
    if (keyword) |kw| {
        const f = try w.beginNested(5, 2);
        try writeKeywordCondition(&w, 2, "k", kw); // must
        try w.endNested(f);
    }
    try w.writeVarintFieldAlways(8, 10);
    try w.endNested(qp);
    return w.written();
}

test "e2e: a named sparse vector beside the dense one, searched exactly, with Qdrant's refusals" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "sp");
        const vc = try w.beginNested(10, 2);
        const vp = try w.beginNested(1, 2);
        try w.writeVarintField(1, 4);
        try w.writeVarintField(2, 3);
        try w.endNested(vp);
        try w.endNested(vc);
        const svc = try w.beginNested(16, 2);
        const entry = try w.beginNested(1, 2);
        try w.writeStringField(1, "s");
        try w.endNested(entry);
        try w.endNested(svc);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "sp", "k", 0), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const d = [_]f32{ 0, 0, 0, 0 };
    const pts = [_]struct { u64, []const u8, []const u32, []const f32 }{
        .{ 1, "a", &.{ 3, 70 }, &.{ 1.0, 2.0 } },
        .{ 2, "b", &.{ 70, 900 }, &.{ 3.0, 1.0 } },
        .{ 3, "a", &.{5}, &.{4.0} },
    };
    for (pts) |p| {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertNamedSparse(&req_buf, "sp", "", p[0], p[1], &d, p[2], p[3]), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var ids: [8]u64 = undefined;
    var scores: [8]f32 = undefined;
    {
        // 1: 10*1 + 1*2 = 12; 2: 1*3 = 3; 3 shares nothing.
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildSparseQuery(&req_buf, "sp", "s", &.{ 70, 3 }, &.{ 1.0, 10.0 }, null), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readFirstBatch(resp.body, &ids, &scores);
        try testing.expectEqual(@as(usize, 2), n);
        try testing.expectEqual(@as(u64, 1), ids[0]);
        try testing.expectEqual(@as(f32, 12), scores[0]);
        try testing.expectEqual(@as(u64, 2), ids[1]);
        try testing.expectEqual(@as(f32, 3), scores[1]);
    }
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildSparseQuery(&req_buf, "sp", "s", &.{ 70, 3 }, &.{ 1.0, 10.0 }, "b"), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 1), try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqual(@as(u64, 2), ids[0]);
    }
    // A refused sparse vector leaves the point as it was. Checked after the
    // dense write, point 1 took payload "b" before the refusal.
    for ([_][]const f32{ &.{ 1.0, 2.0 }, &.{ std.math.nan(f32), 2.0 } }, [_][]const u32{ &.{ 4, 4 }, &.{ 4, 5 } }) |vals, idx| {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertNamedSparse(&req_buf, "sp", "", 1, "b", &d, idx, vals), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        const q = try c.call("/qdrant.Points/QueryBatch", try buildSparseQuery(&req_buf, "sp", "s", &.{ 70, 3 }, &.{ 1.0, 10.0 }, "b"), &out);
        try testing.expectEqual(@as(usize, 1), try readFirstBatch(q.body, &ids, &scores));
        try testing.expectEqual(@as(u64, 2), ids[0]);
    }
    // An overwrite without the sparse vector leaves the point without one.
    {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertNamedSparse(&req_buf, "sp", "", 1, "a", &d, &.{}, &.{}), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const q = try c.call("/qdrant.Points/QueryBatch", try buildSparseQuery(&req_buf, "sp", "s", &.{3}, &.{1.0}, null), &out);
        try testing.expectEqual(@as(usize, 0), try readFirstBatch(q.body, &ids, &scores));
    }
    // A sparse query naming no space, or the dense one, is Qdrant's INVALID_ARGUMENT.
    for ([_][]const u8{ "", "nope" }) |using| {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildSparseQuery(&req_buf, "sp", using, &.{3}, &.{1.0}, null), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    }
}

test "e2e: m 0 with payload_m, Qdrant's multitenant setting: unfiltered scans, a tenant walks its own block" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    const dim = 4;
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "mt");
        const hc = try w.beginNested(4, 2); // hnsw_config
        try w.writeVarintFieldAlways(1, 0); // m
        try w.writeVarintField(3, 10); // full_scan_threshold, KB: 640 points at d=4
        try w.writeVarintField(6, 16); // payload_m
        try w.endNested(hc);
        const vc = try w.beginNested(10, 2);
        const vp = try w.beginNested(1, 2);
        try w.writeVarintField(1, dim);
        try w.writeVarintField(2, 3); // euclid
        try w.endNested(vp);
        try w.endNested(vc);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    // Two tenants of 1,000, past the threshold; `a` is the tenant.
    var prng = std.Random.DefaultPrng.init(0x7e4b);
    const rnd = prng.random();
    const n = 2000;
    var stored: [n][dim]f32 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 100) {
        var ids: [100]u64 = undefined;
        var vecs: [100][]const f32 = undefined;
        var kws: [100][]const u8 = undefined;
        var ints: [100]i64 = undefined;
        for (0..100) |j| {
            ids[j] = i + j;
            for (&stored[i + j]) |*x| x.* = rnd.floatNorm(f32);
            vecs[j] = &stored[i + j];
            kws[j] = if ((i + j) % 2 == 0) "even" else "odd";
            ints[j] = 0;
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "mt", &ids, &vecs, &kws, &ints), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "mt", "a", 0), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    // Two serially linked blocks of 1,000 outlast `waitGreen`'s polls in a
    // debug build: poll in rounds, 50 ms apart, for up to a minute.
    var rounds: usize = 0;
    while (true) : (rounds += 1) {
        if (waitGreen(&c, "mt", &req_buf, &out)) |_| break else |e| if (rounds == 1200) return e;
        var ts = linux.timespec{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    }

    var ids: [10]u64 = undefined;
    var scores: [10]f32 = undefined;
    var exact_ids: [10]u64 = undefined;
    var exact_scores: [10]f32 = undefined;
    var hits: usize = 0;
    for (0..10) |qi| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        // Unfiltered: nothing to walk, so the answer is the exact one.
        {
            const a = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "mt", &q, .{}), &out);
            try testing.expectEqual(@as(usize, 10), try readFirstBatch(a.body, &ids, &scores));
            const b = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "mt", &q, .{ .exact = true }), &out);
            _ = try readFirstBatch(b.body, &exact_ids, &exact_scores);
            try testing.expectEqualSlices(u64, &exact_ids, &ids);
        }
        // A tenant: its own points, found by the block walk.
        const kw: []const u8 = if (qi % 2 == 0) "even" else "odd";
        const a = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "mt", &q, .{ .hnsw_ef = 64, .filter = .{ .keyword = kw } }), &out);
        try testing.expectEqual(@as(usize, 10), try readFirstBatch(a.body, &ids, &scores));
        const b = try c.call("/qdrant.Points/QueryBatch", try buildFilteredQuery(&req_buf, "mt", &q, .{ .exact = true, .filter = .{ .keyword = kw } }), &out);
        _ = try readFirstBatch(b.body, &exact_ids, &exact_scores);
        for (ids) |id| try testing.expectEqual(qi % 2, id % 2);
        for (exact_ids) |want| {
            if (std.mem.indexOfScalar(u64, &ids, want) != null) hits += 1;
        }
    }
    try testing.expect(hits >= 95);
}

/// A fusion query over a dense stage (`using` "d") and a sparse one ("s"),
/// each `limit` deep: `Query.fusion = 6` (RRF 0, DBSF 1), or `Query.rrf = 10`
/// with `k` and weights when `rrf_k` is set.
fn buildFusionQuery(buf: []u8, name: []const u8, dense: []const f32, indices: []const u32, values: []const f32, opts: struct {
    dbsf: bool = false,
    rrf_k: ?u32 = null,
    weights: []const f32 = &.{},
    limit: u64 = 10,
    stage_limit: u64 = 10,
    keyword: ?[]const u8 = null,
}) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    {
        const pf = try w.beginNested(2, 3);
        const q = try w.beginNested(2, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, dense);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(q);
        try w.writeStringField(3, "d");
        try w.writeVarintField(7, opts.stage_limit);
        try w.endNested(pf);
    }
    {
        const pf = try w.beginNested(2, 3);
        const q = try w.beginNested(2, 3);
        const nearest = try w.beginNested(1, 3);
        try writeSparse(&w, 3, indices, values);
        try w.endNested(nearest);
        try w.endNested(q);
        try w.writeStringField(3, "s");
        try w.writeVarintField(7, opts.stage_limit);
        try w.endNested(pf);
    }
    {
        const q = try w.beginNested(3, 3);
        if (opts.dbsf and opts.weights.len > 0) {
            const dbsf = try w.beginNested(13, 2); // Dbsf { repeated float weights = 1; }
            try w.writePackedFloats(1, opts.weights);
            try w.endNested(dbsf);
        } else if (opts.rrf_k != null or opts.weights.len > 0) {
            const rrf = try w.beginNested(10, 2);
            if (opts.rrf_k) |k| try w.writeVarintField(1, k);
            if (opts.weights.len > 0) try w.writePackedFloats(2, opts.weights);
            try w.endNested(rrf);
        } else try w.writeVarintFieldAlways(6, if (opts.dbsf) 1 else 0);
        try w.endNested(q);
    }
    if (opts.keyword) |kw| {
        const f = try w.beginNested(5, 2);
        try writeKeywordCondition(&w, 2, "k", kw);
        try w.endNested(f);
    }
    try w.writeVarintFieldAlways(8, opts.limit);
    try w.endNested(qp);
    return w.written();
}

/// A dense query of the space named "d", `limit` deep.
fn buildNamedDenseQuery(buf: []u8, name: []const u8, q: []const f32, limit: u64) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    const query = try w.beginNested(3, 3);
    const nearest = try w.beginNested(1, 3);
    const dv = try w.beginNested(2, 3);
    try w.writePackedFloats(1, q);
    try w.endNested(dv);
    try w.endNested(nearest);
    try w.endNested(query);
    try w.writeStringField(4, "d");
    try w.writeVarintFieldAlways(8, limit);
    try w.endNested(qp);
    return w.written();
}

/// The first length-delimited `field` of a message, or null.
fn fieldBytes(msg_bytes: []const u8, field: u32) !?[]const u8 {
    var r = wire.Reader.init(msg_bytes);
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field == field and t.wire_type == .length_delimited) return try r.bytes();
        try r.skip(t.wire_type);
    }
    return null;
}

/// The first varint `field` of a message, or null.
fn fieldVarint(msg_bytes: []const u8, field: u32) !?u64 {
    var r = wire.Reader.init(msg_bytes);
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field == field and t.wire_type == .varint) return try r.varint();
        try r.skip(t.wire_type);
    }
    return null;
}

test "e2e: collection info echoes a named dense space, payload_m, the sparse space and the multivector config" {
    // It echoed a named dense space as the unnamed `params`, and left out
    // payload_m, the sparse space and multivector_config, all of which
    // Qdrant's answer carries.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 12]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "nm");
        const hc = try w.beginNested(4, 2); // hnsw_config
        try w.writeVarintField(6, 8); // payload_m
        try w.endNested(hc);
        const vc = try w.beginNested(10, 2);
        const pm = try w.beginNested(2, 2); // params_map
        const entry = try w.beginNested(1, 2);
        try w.writeStringField(1, "img");
        const vp = try w.beginNested(2, 2);
        try w.writeVarintField(1, 2);
        try w.writeVarintField(2, 3); // dot
        const mc = try w.beginNested(7, 2); // multivector_config, MaxSim
        try w.endNested(mc);
        try w.endNested(vp);
        try w.endNested(entry);
        try w.endNested(pm);
        try w.endNested(vc);
        const svc = try w.beginNested(16, 2);
        const se = try w.beginNested(1, 2);
        try w.writeStringField(1, "s");
        const sp = try w.beginNested(2, 2);
        try w.writeVarintField(2, 1); // Modifier::Idf
        try w.endNested(sp);
        try w.endNested(se);
        try w.endNested(svc);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "nm");
    const resp = try c.call("/qdrant.Collections/Get", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    const info = (try fieldBytes(resp.body, 1)).?;
    const config = (try fieldBytes(info, 7)).?;
    const params = (try fieldBytes(config, 1)).?;
    const vectors = (try fieldBytes(params, 5)).?;
    try testing.expectEqual(@as(?[]const u8, null), try fieldBytes(vectors, 1));
    const dense = (try fieldBytes((try fieldBytes(vectors, 2)).?, 1)).?;
    try testing.expectEqualStrings("img", (try fieldBytes(dense, 1)).?);
    const vparams = (try fieldBytes(dense, 2)).?;
    try testing.expectEqual(@as(?u64, 2), try fieldVarint(vparams, 1));
    try testing.expect(try fieldBytes(vparams, 7) != null);
    const sparse = (try fieldBytes((try fieldBytes(params, 10)).?, 1)).?;
    try testing.expectEqualStrings("s", (try fieldBytes(sparse, 1)).?);
    try testing.expectEqual(@as(?u64, 1), try fieldVarint((try fieldBytes(sparse, 2)).?, 2));
    try testing.expectEqual(@as(?u64, 8), try fieldVarint((try fieldBytes(config, 2)).?, 6));
}

test "e2e: prefetch stages fused by RRF and DBSF, as Qdrant scores them" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    const dim = 4;
    {
        // A named dense space "d" (`params_map`) beside the sparse "s".
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "fu");
        const vc = try w.beginNested(10, 2);
        const pm = try w.beginNested(2, 2);
        const entry = try w.beginNested(1, 2);
        try w.writeStringField(1, "d");
        const vp = try w.beginNested(2, 2);
        try w.writeVarintField(1, dim);
        try w.writeVarintField(2, 2); // dot
        try w.endNested(vp);
        try w.endNested(entry);
        try w.endNested(pm);
        try w.endNested(vc);
        const svc = try w.beginNested(16, 2);
        const se = try w.beginNested(1, 2);
        try w.writeStringField(1, "s");
        try w.endNested(se);
        try w.endNested(svc);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var prng = std.Random.DefaultPrng.init(0xf05e);
    const rnd = prng.random();
    const n = 60;
    for (0..n) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        const idx = [_]u32{ @intCast(i % 7), @intCast(7 + i % 5) };
        const val = [_]f32{ rnd.float(f32) + 0.1, rnd.float(f32) + 0.1 };
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertNamedSparse(&req_buf, "fu", "d", i, if (i % 2 == 0) "a" else "b", &v, &idx, &val), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    {
        const resp = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "fu", "k", 0), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const q = [_]f32{ 0.3, -0.2, 0.9, 0.1 };
    const qi = [_]u32{ 2, 8 };
    const qv = [_]f32{ 1.0, 0.5 };
    // Each stage alone, as the client would see it (a collection this small
    // is scanned, so both are exact).
    var d_ids: [10]u64 = undefined;
    var d_scores: [10]f32 = undefined;
    var s_ids: [10]u64 = undefined;
    var s_scores: [10]f32 = undefined;
    const dn = try readFirstBatch((try c.call("/qdrant.Points/QueryBatch", try buildNamedDenseQuery(&req_buf, "fu", &q, 10), &out)).body, &d_ids, &d_scores);
    const sn = try readFirstBatch((try c.call("/qdrant.Points/QueryBatch", try buildSparseQuery(&req_buf, "fu", "s", &qi, &qv, null), &out)).body, &s_ids, &s_scores);
    try testing.expectEqual(@as(usize, 10), dn);
    try testing.expect(sn > 0);

    for ([_]bool{ false, true }) |dbsf| {
        // The fusion, computed here from the stages and Qdrant's formulas.
        var want: [n]f32 = @splat(0);
        if (dbsf) {
            const stages = [_]struct { []const u64, []const f32 }{ .{ d_ids[0..dn], d_scores[0..dn] }, .{ s_ids[0..sn], s_scores[0..sn] } };
            for (stages) |st| {
                var norm: [10]@import("../index/index.zig").Candidate = undefined;
                for (st[0], st[1], 0..) |id, sc, j| norm[j] = .{ .id = @intCast(id), .score = sc };
                api.search.dbsfNormalise(norm[0..st[0].len]);
                for (norm[0..st[0].len]) |x| want[x.id] += x.score;
            }
        } else {
            for (d_ids[0..dn], 0..) |id, pos| want[id] += 1.0 / (@as(f32, @floatFromInt(pos + 1)) + 2.0 - 1.0);
            for (s_ids[0..sn], 0..) |id, pos| want[id] += 1.0 / (@as(f32, @floatFromInt(pos + 1)) + 2.0 - 1.0);
        }
        var ids: [10]u64 = undefined;
        var scores: [10]f32 = undefined;
        var fb: [1 << 12]u8 = undefined;
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFusionQuery(&fb, "fu", &q, &qi, &qv, .{ .dbsf = dbsf }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const got = try readFirstBatch(resp.body, &ids, &scores);
        try testing.expectEqual(@as(usize, 10), got);
        for (ids[0..got], scores[0..got]) |id, sc| try testing.expectApproxEqAbs(want[id], sc, 1e-5);
        // Ranked best first, and nothing left out ranks above the last kept.
        for (1..got) |j| try testing.expect(scores[j - 1] >= scores[j]);
        for (want, 0..) |wv, id| {
            if (std.mem.indexOfScalar(u64, ids[0..got], id) == null) try testing.expect(wv <= scores[got - 1] + 1e-6);
        }
    }
    // Weights that do not match the stages: Qdrant's INVALID_ARGUMENT, for
    // either fusion (DBSF's used to be read past the ones sent as 1.0).
    for ([_]bool{ false, true }, [_][]const u8{ "RRF", "DBSF" }) |dbsf, method| {
        var fb: [1 << 12]u8 = undefined;
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFusionQuery(&fb, "fu", &q, &qi, &qv, .{ .dbsf = dbsf, .weights = &.{1.0} }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        var want: [96]u8 = undefined;
        try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "{s} weights length (1) does not match number of prefetches (2)", .{method}), resp.message);
    }
    // The query's filter reaches every stage.
    {
        var fb: [1 << 12]u8 = undefined;
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildFusionQuery(&fb, "fu", &q, &qi, &qv, .{ .keyword = "b", .rrf_k = 60, .weights = &.{ 2.0, 1.0 } }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        var ids: [10]u64 = undefined;
        var scores: [10]f32 = undefined;
        const got = try readFirstBatch(resp.body, &ids, &scores);
        try testing.expect(got > 0);
        for (ids[0..got]) |id| try testing.expectEqual(@as(u64, 1), id % 2);
    }
}

/// `MultiDenseVector { repeated DenseVector vectors = 1; }` as the field
/// `field` of the message being written.
fn writeMulti(w: *wire.Writer, field: u32, subs: []const []const f32) !void {
    const mv = try w.beginNested(field, 3);
    for (subs) |sub| {
        const dv = try w.beginNested(1, 3);
        try w.writePackedFloats(1, sub);
        try w.endNested(dv);
    }
    try w.endNested(mv);
}

/// One point whose unnamed vector is a multivector (`Vector.multi_dense = 103`).
fn buildUpsertMulti(buf: []u8, name: []const u8, id: u64, subs: []const []const f32) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    const pt = try w.beginNested(3, 3);
    try writePointId(&w, id);
    const vs = try w.beginNested(4, 3);
    const v = try w.beginNested(1, 3);
    try writeMulti(&w, 103, subs);
    try w.endNested(v);
    try w.endNested(vs);
    try w.endNested(pt);
    return w.written();
}

fn buildMultiQuery(buf: []u8, name: []const u8, subs: []const []const f32) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    const query = try w.beginNested(3, 3);
    const nearest = try w.beginNested(1, 3);
    try writeMulti(&w, 4, subs); // VectorInput.multi_dense = 4
    try w.endNested(nearest);
    try w.endNested(query);
    try w.writeVarintFieldAlways(8, 10);
    try w.endNested(qp);
    return w.written();
}

fn buildCreateMulti(buf: []u8, name: []const u8, dim: u64, distance: u64) ![]const u8 {
    return buildCreateMultiAt(buf, name, dim, distance, null);
}

/// `buildCreateMulti` with `memory` (Qdrant's `Memory`: 1 Cold, 2 Cached,
/// 3 Pinned) when given.
fn buildCreateMultiAt(buf: []u8, name: []const u8, dim: u64, distance: u64, memory: ?u64) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const vc = try w.beginNested(10, 2);
    const vp = try w.beginNested(1, 2);
    try w.writeVarintField(1, dim);
    try w.writeVarintField(2, distance);
    const mc = try w.beginNested(7, 2); // multivector_config, comparator MaxSim = 0
    try w.endNested(mc);
    if (memory) |m| try w.writeVarintField(8, m);
    try w.endNested(vp);
    try w.endNested(vc);
    return w.written();
}

test "e2e: multivectors scored by MaxSim, a dense query as a set of one, with Qdrant's refusals" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    {
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateMulti(&req_buf, "mv", 2, 3), &out); // dot
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const pts = [_]struct { u64, []const []const f32 }{
        .{ 1, &.{ &.{ 1, 0 }, &.{ 0, 1 } } },
        .{ 2, &.{ &.{ 2, 0 }, &.{ 0, 0.5 } } },
        .{ 3, &.{ &.{ 0, 3 }, &.{ 0.5, 0.5 }, &.{ 0, 0 } } },
    };
    for (pts) |p| {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertMulti(&req_buf, "mv", p[0], p[1]), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var ids: [8]u64 = undefined;
    var scores: [8]f32 = undefined;
    {
        // 3: max(0, .5, 0) + max(3, .5, 0) = 3.5; 2: 2 + .5; 1: 1 + 1.
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildMultiQuery(&req_buf, "mv", &.{ &.{ 1, 0 }, &.{ 0, 1 } }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 3), try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqualSlices(u64, &.{ 3, 2, 1 }, ids[0..3]);
        try testing.expectEqualSlices(f32, &.{ 3.5, 2.5, 2 }, scores[0..3]);
    }
    {
        // A dense query is one sub-vector: 2: 2; 1: 1; 3: .5.
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "mv", &.{ 1, 0 }, .{}), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 3), try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqualSlices(u64, &.{ 2, 1, 3 }, ids[0..3]);
        try testing.expectEqualSlices(f32, &.{ 2, 1, 0.5 }, scores[0..3]);
    }
    // A sub-vector of the wrong size, on upsert or query.
    {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertMulti(&req_buf, "mv", 4, &.{ &.{ 1, 0 }, &.{ 1, 0, 0 } }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        const q = try c.call("/qdrant.Points/QueryBatch", try buildMultiQuery(&req_buf, "mv", &.{&.{ 1, 0, 0 }}), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, q.status);
    }
    // A multivector against a dense collection, and the configurations not served.
    {
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "dense", 2, 2), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const up = try c.call("/qdrant.Points/Upsert", try buildUpsertMulti(&req_buf, "dense", 1, &.{&.{ 1, 0 }}), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, up.status);
        const q = try c.call("/qdrant.Points/QueryBatch", try buildMultiQuery(&req_buf, "dense", &.{&.{ 1, 0 }}), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, q.status);
    }
    for ([_]u64{ 2, 4 }) |distance| { // euclid, manhattan
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateMulti(&req_buf, "mv_far", 2, distance), &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
    }
}

test "e2e: a cached multivector collection maps its arena and scores by MaxSim; cold is refused" {
    // W20 asks both engines for Qdrant's default, Cached; refusing it left
    // the row with no strawmANN number on 1214.
    var tmp = try TmpDir.make("mv-cached");
    defer tmp.deinit();
    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    {
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateMultiAt(&req_buf, "mv", 2, 3, 2), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const coll = h.engine.find("mv").?;
    try testing.expectEqual(core.storage.Placement.cached, coll.space.placement);
    try testing.expect(coll.space.region != null);
    const pts = [_]struct { u64, []const []const f32 }{
        .{ 1, &.{ &.{ 1, 0 }, &.{ 0, 1 } } },
        .{ 2, &.{ &.{ 2, 0 }, &.{ 0, 0.5 } } },
        .{ 3, &.{ &.{ 0, 3 }, &.{ 0.5, 0.5 }, &.{ 0, 0 } } },
    };
    for (pts) |p| {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertMulti(&req_buf, "mv", p[0], p[1]), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var ids: [8]u64 = undefined;
    var scores: [8]f32 = undefined;
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildMultiQuery(&req_buf, "mv", &.{ &.{ 1, 0 }, &.{ 0, 1 } }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 3), try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqualSlices(u64, &.{ 3, 2, 1 }, ids[0..3]);
        try testing.expectEqualSlices(f32, &.{ 3.5, 2.5, 2 }, scores[0..3]);
    }
    {
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateMultiAt(&req_buf, "mv_cold", 2, 3, 1), &out);
        try testing.expectEqual(grpc.Status.unimplemented, resp.status);
    }
}

/// A `QueryPointGroups` for the nearest to `query`.
fn buildGroupsQuery(buf: []u8, name: []const u8, query: []const f32, opts: struct {
    group_by: []const u8,
    limit: u64,
    group_size: u64,
    score_threshold: ?f32 = null,
}) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const q = try w.beginNested(3, 2);
    const nearest = try w.beginNested(1, 2);
    const dv = try w.beginNested(2, 2);
    try w.writePackedFloats(1, query);
    try w.endNested(dv);
    try w.endNested(nearest);
    try w.endNested(q);
    if (opts.score_threshold) |th| try w.writeFloatFieldAlways(7, th);
    try w.writeVarintFieldAlways(11, opts.limit);
    try w.writeVarintFieldAlways(12, opts.group_size);
    try w.tag(13, .length_delimited);
    try w.varint(opts.group_by.len);
    try w.raw(opts.group_by);
    return w.written();
}

/// One group of a `QueryGroupsResponse`: its key as text (`u<n>`, `i<n>`
/// or `s:<string>`) and its hits' ids.
const ReadGroup = struct {
    key: [32]u8 = @splat(0),
    key_len: usize = 0,
    ids: [8]u64 = @splat(0),
    scores: [8]f32 = @splat(0),
    n: usize = 0,

    fn keyText(self: *const ReadGroup) []const u8 {
        return self.key[0..self.key_len];
    }
};

fn readGroups(body: []const u8, out: []ReadGroup) !usize {
    var r = wire.Reader.init(body);
    var n: usize = 0;
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != 1) {
            try r.skip(t.wire_type);
            continue;
        }
        var result = try r.nested();
        while (!result.atEnd()) {
            const gt = try result.tag();
            if (gt.field != 1) {
                try result.skip(gt.wire_type);
                continue;
            }
            var group = try result.nested();
            var g = ReadGroup{};
            while (!group.atEnd()) {
                const ft = try group.tag();
                switch (ft.field) {
                    1 => {
                        var id = try group.nested();
                        while (!id.atEnd()) {
                            const it = try id.tag();
                            const text = switch (it.field) {
                                1 => try std.fmt.bufPrint(&g.key, "u{d}", .{try id.varint()}),
                                2 => try std.fmt.bufPrint(&g.key, "i{d}", .{@as(i64, @bitCast(try id.varint()))}),
                                3 => try std.fmt.bufPrint(&g.key, "s:{s}", .{try id.bytes()}),
                                else => blk: {
                                    try id.skip(it.wire_type);
                                    break :blk g.key[0..0];
                                },
                            };
                            g.key_len = text.len;
                        }
                    },
                    2 => {
                        var sp = try group.nested();
                        while (!sp.atEnd()) {
                            const st = try sp.tag();
                            switch (st.field) {
                                1 => {
                                    var idr = try sp.nested();
                                    g.ids[g.n] = (try msg.PointId.decode(&idr)).num;
                                },
                                3 => g.scores[g.n] = try sp.float(),
                                else => try sp.skip(st.wire_type),
                            }
                        }
                        g.n += 1;
                    },
                    else => try group.skip(ft.wire_type),
                }
            }
            out[n] = g;
            n += 1;
        }
    }
    return n;
}

fn buildSampleQuery(buf: []u8, name: []const u8, opts: struct {
    limit: u64,
    keyword: ?[]const u8 = null,
    score_threshold: ?f32 = null,
    /// A nearest-`stage_limit` prefetch stage around this vector.
    prefetch: ?[]const f32 = null,
    stage_limit: u64 = 3,
    sample: u64 = 0,
    /// A bare `QueryPoints`, for `/qdrant.Points/Query`, not a batch of one.
    single: bool = false,
}) ![]const u8 {
    var w = wire.Writer.init(buf);
    if (!opts.single) try w.writeStringField(1, name);
    const qp = if (opts.single) null else try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    if (opts.prefetch) |q| {
        const pf = try w.beginNested(2, 3);
        const pq = try w.beginNested(2, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(pq);
        try w.writeVarintField(7, opts.stage_limit);
        try w.endNested(pf);
    }
    const query = try w.beginNested(3, 2);
    try w.writeVarintFieldAlways(7, opts.sample);
    try w.endNested(query);
    if (opts.keyword) |kw| {
        const fl = try w.beginNested(5, 2);
        try writeKeywordCondition(&w, 2, "a", kw);
        try w.endNested(fl);
    }
    if (opts.score_threshold) |th| try w.writeFloatFieldAlways(7, th);
    try w.writeVarintFieldAlways(8, opts.limit);
    if (qp) |n| try w.endNested(n);
    return w.written();
}

/// A `QueryResponse`'s points: its `result = 1` read as one `BatchResult`,
/// whose points sit at the same field number.
fn readQueryResponse(body: []const u8, ids: []u64, scores: []f32) !usize {
    var buf: [1 << 14]u8 = undefined;
    var w = wire.Writer.init(&buf);
    const n = try w.beginNested(1, 3);
    try w.raw(body);
    try w.endNested(n);
    return readFirstBatch(w.written(), ids, scores);
}

test "e2e: QueryGroups returns the best groups by their nearest point, each its nearest points, as Qdrant answers it" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;

    // Euclid, point i + 1 at (i, 0): its distance to the origin is i.
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "gr", 2, 2), &out);
    var point_ids: [40]u64 = undefined;
    var vec_store: [40][2]f32 = undefined;
    var vecs: [40][]const f32 = undefined;
    var kws: [40][]const u8 = undefined;
    var ints: [40]i64 = undefined;
    for (0..40) |i| {
        point_ids[i] = i + 1;
        vec_store[i] = .{ @floatFromInt(i), 0 };
        vecs[i] = &vec_store[i];
        kws[i] = if (i % 4 == 0) "red" else "blue";
        ints[i] = @as(i64, @intCast(i % 5)) - 2;
    }
    {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "gr", &point_ids, &vecs, &kws, &ints), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var groups: [8]ReadGroup = undefined;
    const origin = [_]f32{ 0, 0 };
    // By keyword: red holds 1, 5, 9; blue 2, 3, 4. Red leads, at distance 0.
    {
        const resp = try c.call("/qdrant.Points/QueryGroups", try buildGroupsQuery(&req_buf, "gr", &origin, .{ .group_by = "a", .limit = 2, .group_size = 3 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 2), try readGroups(resp.body, &groups));
        try testing.expectEqualStrings("s:red", groups[0].keyText());
        try testing.expectEqualSlices(u64, &.{ 1, 5, 9 }, groups[0].ids[0..groups[0].n]);
        try testing.expectEqualSlices(f32, &.{ 0, 4, 8 }, groups[0].scores[0..groups[0].n]);
        try testing.expectEqualStrings("s:blue", groups[1].keyText());
        try testing.expectEqualSlices(u64, &.{ 2, 3, 4 }, groups[1].ids[0..groups[1].n]);
    }
    // By integer: i % 5 - 2, negative keys as `integer_value`, the others
    // as `unsigned_value`; and a threshold under distance 2.5 keeps three
    // points, so three groups of one.
    {
        const resp = try c.call("/qdrant.Points/QueryGroups", try buildGroupsQuery(&req_buf, "gr", &origin, .{ .group_by = "n", .limit = 5, .group_size = 2, .score_threshold = 2.5 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 3), try readGroups(resp.body, &groups));
        for ([_][]const u8{ "i-2", "i-1", "u0" }, 0..) |key, i| {
            try testing.expectEqualStrings(key, groups[i].keyText());
            try testing.expectEqualSlices(u64, &.{i + 1}, groups[i].ids[0..groups[i].n]);
        }
    }
    // Qdrant's validation.
    {
        const resp = try c.call("/qdrant.Points/QueryGroups", try buildGroupsQuery(&req_buf, "gr", &origin, .{ .group_by = "a", .limit = 2, .group_size = 0 }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    }
    {
        const resp = try c.call("/qdrant.Points/QueryGroups", try buildGroupsQuery(&req_buf, "gr", &origin, .{ .group_by = "a.", .limit = 2, .group_size = 1 }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expectEqualStrings("Invalid json path: 'a.'", resp.message);
    }
}

test "e2e: sample random returns distinct points the filter admits, each scored 1, as Qdrant answers it" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;

    // Euclid, so a score passed through the metric's postprocessing would
    // not come back as 1.
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "sm", 2, 2), &out);
    var point_ids: [40]u64 = undefined;
    var vec_store: [40][2]f32 = undefined;
    var vecs: [40][]const f32 = undefined;
    var kws: [40][]const u8 = undefined;
    var ints: [40]i64 = undefined;
    for (0..40) |i| {
        point_ids[i] = i + 1;
        vec_store[i] = .{ @floatFromInt(i), 0 };
        vecs[i] = &vec_store[i];
        kws[i] = if (i % 4 == 0) "red" else "blue";
        ints[i] = @intCast(i);
    }
    {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "sm", &point_ids, &vecs, &kws, &ints), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var ids: [64]u64 = undefined;
    var scores: [64]f32 = undefined;
    // Unfiltered: as many as asked, distinct, each scored 1 whatever the
    // threshold says.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildSampleQuery(&req_buf, "sm", .{ .limit = 15, .score_threshold = 5 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readFirstBatch(resp.body, &ids, &scores);
        try testing.expectEqual(@as(usize, 15), n);
        for (ids[0..n], scores[0..n], 0..) |id, s, i| {
            try testing.expectEqual(@as(f32, 1), s);
            try testing.expect(id >= 1 and id <= 40);
            for (ids[0..i]) |prev| try testing.expect(prev != id);
        }
    }
    // Filtered to the ten red points, asking for more: all ten.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildSampleQuery(&req_buf, "sm", .{ .limit = 30, .keyword = "red" }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readFirstBatch(resp.body, &ids, &scores);
        try testing.expectEqual(@as(usize, 10), n);
        std.mem.sort(u64, ids[0..n], {}, std.sort.asc(u64));
        for (ids[0..n], 0..) |id, i| try testing.expectEqual(@as(u64, 4 * i + 1), id);
    }
    // Over a prefetch: two of the three nearest to the origin, ids 1 to 3.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildSampleQuery(&req_buf, "sm", .{ .limit = 2, .prefetch = &.{ 0, 0 } }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readFirstBatch(resp.body, &ids, &scores);
        try testing.expectEqual(@as(usize, 2), n);
        for (ids[0..n], scores[0..n]) |id, s| {
            try testing.expect(id >= 1 and id <= 3);
            try testing.expectEqual(@as(f32, 1), s);
        }
        try testing.expect(ids[0] != ids[1]);
    }
    // The same through `/qdrant.Points/Query`, bfb's route for a sample.
    {
        const resp = try c.call("/qdrant.Points/Query", try buildSampleQuery(&req_buf, "sm", .{ .limit = 30, .keyword = "red", .single = true }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readQueryResponse(resp.body, &ids, &scores);
        try testing.expectEqual(@as(usize, 10), n);
        for (ids[0..n], scores[0..n]) |id, s| {
            try testing.expectEqual(@as(u64, 1), id % 4);
            try testing.expectEqual(@as(f32, 1), s);
        }
    }
    // An unknown sample is refused.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildSampleQuery(&req_buf, "sm", .{ .limit = 2, .sample = 1 }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    }
}

fn writeOrderBy(w: *wire.Writer, field: u32, key: []const u8, desc: bool, start: ?i64) !void {
    const ob = try w.beginNested(field, 2);
    try w.writeStringField(1, key);
    if (desc) try w.writeVarintFieldAlways(2, 1);
    if (start) |s| {
        const sf = try w.beginNested(3, 2);
        try w.writeVarintFieldAlways(2, @bitCast(s));
        try w.endNested(sf);
    }
    try w.endNested(ob);
}

const OrderOpts = struct {
    key: []const u8 = "n",
    desc: bool = false,
    start: ?i64 = null,
    limit: u64,
    keyword: ?[]const u8 = null,
    offset: ?u64 = null,
    /// Query only: a nearest-`stage_limit` prefetch stage around this vector.
    prefetch: ?[]const f32 = null,
    stage_limit: u64 = 3,
    /// Query only: a bare `QueryPoints`, for `/qdrant.Points/Query`.
    single: bool = false,
};

/// `ScrollPoints { collection_name = 1; filter = 2; offset = 3; limit = 4;
/// order_by = 10; }`.
fn buildOrderScroll(buf: []u8, name: []const u8, opts: OrderOpts) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    if (opts.keyword) |kw| {
        const fl = try w.beginNested(2, 2);
        try writeKeywordCondition(&w, 2, "a", kw);
        try w.endNested(fl);
    }
    if (opts.offset) |o| {
        const pid = try w.beginNested(3, 1);
        try w.writeVarintFieldAlways(1, o);
        try w.endNested(pid);
    }
    try w.writeVarintField(4, opts.limit);
    try writeOrderBy(&w, 10, opts.key, opts.desc, opts.start);
    return w.written();
}

/// A `QueryPoints` with `query = Query { order_by = 5 }`, batched unless
/// `single`.
fn buildOrderQuery(buf: []u8, name: []const u8, opts: OrderOpts) ![]const u8 {
    var w = wire.Writer.init(buf);
    if (!opts.single) try w.writeStringField(1, name);
    const qp = if (opts.single) null else try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    if (opts.prefetch) |q| {
        const pf = try w.beginNested(2, 3);
        const pq = try w.beginNested(2, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(pq);
        try w.writeVarintField(7, opts.stage_limit);
        try w.endNested(pf);
    }
    const query = try w.beginNested(3, 2);
    try writeOrderBy(&w, 5, opts.key, opts.desc, opts.start);
    try w.endNested(query);
    if (opts.keyword) |kw| {
        const fl = try w.beginNested(5, 2);
        try writeKeywordCondition(&w, 2, "a", kw);
        try w.endNested(fl);
    }
    try w.writeVarintFieldAlways(8, opts.limit);
    if (opts.offset) |o| try w.writeVarintField(9, o);
    if (qp) |n| try w.endNested(n);
    return w.written();
}

const OrderedPoint = struct { id: u64 = 0, score: f32 = 0, value: ?i64 = null };

/// The points at `point_field` of `body`, each its id, score and integer
/// order value at `value_field`: a `ScrollResponse` (2, 6) or a
/// `QueryResponse` (1, 8). `batched` reads a `QueryBatchResponse`'s first
/// `BatchResult` instead.
fn readOrdered(body: []const u8, point_field: u32, value_field: u32, batched: bool, out: []OrderedPoint) !usize {
    var r = wire.Reader.init(body);
    if (batched) {
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == 1) {
                r = try r.nested();
                break;
            }
            try r.skip(t.wire_type);
        }
    }
    var n: usize = 0;
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != point_field or t.wire_type != .length_delimited) {
            try r.skip(t.wire_type);
            continue;
        }
        var p = try r.nested();
        var got = OrderedPoint{};
        while (!p.atEnd()) {
            const pt = try p.tag();
            if (pt.field == 1) {
                var id = try p.nested();
                while (!id.atEnd()) {
                    const it = try id.tag();
                    if (it.field == 1) got.id = try id.varint() else try id.skip(it.wire_type);
                }
            } else if (pt.field == 3 and point_field == 1 and pt.wire_type == .fixed32) {
                got.score = try p.float();
            } else if (pt.field == value_field) {
                var v = try p.nested();
                while (!v.atEnd()) {
                    const vt = try v.tag();
                    if (vt.field == 1) got.value = @bitCast(try v.varint()) else try v.skip(vt.wire_type);
                }
            } else try p.skip(pt.wire_type);
        }
        if (n < out.len) out[n] = got;
        n += 1;
    }
    return n;
}

fn expectOrdered(got: []const OrderedPoint, want: []const [2]i64) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expectEqual(@as(u64, @intCast(w[0])), g.id);
        try testing.expectEqual(@as(?i64, w[1]), g.value);
    }
}

test "e2e: order_by pages a field's values through Scroll and Query, as Qdrant answers it" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;

    // Euclid; point i + 1 at (i, 0), `n` = i % 7, red every fourth.
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "ob", 2, 2), &out);
    var point_ids: [40]u64 = undefined;
    var vec_store: [40][2]f32 = undefined;
    var vecs: [40][]const f32 = undefined;
    var kws: [40][]const u8 = undefined;
    var ints: [40]i64 = undefined;
    for (0..40) |i| {
        point_ids[i] = i + 1;
        vec_store[i] = .{ @floatFromInt(i), 0 };
        vecs[i] = &vec_store[i];
        kws[i] = if (i % 4 == 0) "red" else "blue";
        ints[i] = @intCast(i % 7);
    }
    {
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsertWithPayload(&req_buf, "ob", &point_ids, &vecs, &kws, &ints), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    // No index that orders on `n` yet: Qdrant's bad request.
    {
        const resp = try c.call("/qdrant.Points/Scroll", try buildOrderScroll(&req_buf, "ob", .{ .limit = 3 }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.startsWith(u8, resp.message, "No range index for `order_by` key: `n`."));
    }
    // `FieldType` Integer = 1 on `n`, and Keyword = 0 on `a`, which orders nothing.
    _ = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "ob", "n", 1), &out);
    _ = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "ob", "a", 0), &out);
    var pts: [64]OrderedPoint = undefined;
    // Ascending: the zeros (ids 1, 8, 15, 22, 29, 36) by id, then a one.
    {
        const resp = try c.call("/qdrant.Points/Scroll", try buildOrderScroll(&req_buf, "ob", .{ .limit = 7 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readOrdered(resp.body, 2, 6, false, &pts);
        try expectOrdered(pts[0..n], &.{ .{ 1, 0 }, .{ 8, 0 }, .{ 15, 0 }, .{ 22, 0 }, .{ 29, 0 }, .{ 36, 0 }, .{ 2, 1 } });
    }
    // Descending from 5, red only: red ids are 4k + 1, n = 4k % 7, so 13
    // (5), 33 and 5 (4, descending by id), 25 (3).
    {
        const resp = try c.call("/qdrant.Points/Scroll", try buildOrderScroll(&req_buf, "ob", .{ .limit = 4, .desc = true, .start = 5, .keyword = "red" }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readOrdered(resp.body, 2, 6, false, &pts);
        try expectOrdered(pts[0..n], &.{ .{ 13, 5 }, .{ 33, 4 }, .{ 5, 4 }, .{ 25, 3 } });
    }
    // An offset with an order is Qdrant's bad request; a keyword field orders nothing.
    {
        const resp = try c.call("/qdrant.Points/Scroll", try buildOrderScroll(&req_buf, "ob", .{ .limit = 3, .offset = 4 }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.startsWith(u8, resp.message, "Cannot use an `offset` when using `order_by`."));
        const kw = try c.call("/qdrant.Points/Scroll", try buildOrderScroll(&req_buf, "ob", .{ .limit = 3, .key = "a" }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, kw.status);
    }
    // QueryBatch: each point scored 1 with its order value, the offset skipped.
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildOrderQuery(&req_buf, "ob", .{ .limit = 3, .offset = 5, .desc = true }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readOrdered(resp.body, 1, 8, true, &pts);
        // Sixes are ids 35, 28, 21, 14, 7 descending, then the fives 34, 27, 20.
        try expectOrdered(pts[0..n], &.{ .{ 34, 5 }, .{ 27, 5 }, .{ 20, 5 } });
        for (pts[0..n]) |p| try testing.expectEqual(@as(f32, 1), p.score);
    }
    // Over a prefetch, through `/qdrant.Points/Query`: the five nearest the
    // origin (ids 1 to 5, n 0 to 4) by n descending.
    {
        const origin = [_]f32{ 0, 0 };
        const resp = try c.call("/qdrant.Points/Query", try buildOrderQuery(&req_buf, "ob", .{ .limit = 2, .desc = true, .prefetch = &origin, .stage_limit = 5, .single = true }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const n = try readOrdered(resp.body, 1, 8, false, &pts);
        try expectOrdered(pts[0..n], &.{ .{ 5, 4 }, .{ 4, 3 } });
    }
}
