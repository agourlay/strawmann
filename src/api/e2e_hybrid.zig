//! End-to-end hybrid tests.
const std = @import("std");
const linux = std.os.linux;
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const api = @import("api.zig");
const core = @import("../core/core.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const writePointId = client_mod.writePointId;
const testing = std.testing;
const helpers = @import("e2e.zig");
const TmpDir = helpers.TmpDir;
const buildQuery = helpers.buildQuery;
const readFirstBatch = helpers.readFirstBatch;
const waitGreen = helpers.waitGreen;
const writePayloadEntry = helpers.writePayloadEntry;
const buildUpsertWithPayload = helpers.buildUpsertWithPayload;
const writeKeywordCondition = helpers.writeKeywordCondition;
const buildFilteredQuery = helpers.buildFilteredQuery;
const buildCreateFieldIndex = helpers.buildCreateFieldIndex;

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

/// A one-query `QueryBatch` of `Query.nearest_with_mmr = 9`, or, with
/// `formula` (an `Expression`'s encoded fields), one prefetch stage of the
/// nearest `stage_limit` and `Query.formula = 8` over it.
fn buildRerankQuery(buf: []u8, name: []const u8, q: []const f32, opts: struct {
    limit: u64,
    offset: u64 = 0,
    diversity: ?f32 = null,
    candidates_limit: ?u32 = null,
    formula: ?[]const u8 = null,
    default_key: ?[]const u8 = null,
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
        if (opts.default_key) |key| {
            const entry = try w.beginNested(2, 2);
            try w.writeStringField(1, key);
            const value = try w.beginNested(2, 2);
            try w.writeVarintField(3, 7);
            try w.endNested(value);
            try w.endNested(entry);
        }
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
    try w.writeVarintField(9, opts.offset);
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
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 2, .offset = 2, .diversity = 0 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(2, try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqualSlices(u64, &.{ 3, 4 }, ids[0..2]);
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
    // A float index skips the strings stored in "a". Only then can the
    // formula use its default in place of those non-numeric values.
    ew = wire.Writer.init(&expr_buf);
    try ew.writeStringField(2, "a");
    for ([_]bool{ false, true }) |indexed| {
        if (indexed) {
            const cf = try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "rr", "a", 2), &out);
            try testing.expectEqual(grpc.Status.ok, cf.status);
        }
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildRerankQuery(&req_buf, "rr", &q, .{ .limit = 2, .formula = ew.written(), .default_key = "a" }), &out);
        if (indexed) {
            try testing.expectEqual(grpc.Status.ok, resp.status);
            try testing.expectEqual(2, try readFirstBatch(resp.body, &ids, &scores));
            try testing.expectEqualSlices(f32, &.{ 7, 7 }, scores[0..2]);
        } else try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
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

/// `Condition { field { key = "a"; match { keywords } } }` as a `must`.
fn writeAnyKeyword(w: *wire.Writer, keywords: []const []const u8) !void {
    const cond = try w.beginNested(2, 2);
    const field = try w.beginNested(1, 2);
    try w.writeStringField(1, "a");
    const match = try w.beginNested(2, 2);
    const list = try w.beginNested(5, 2);
    for (keywords) |k| try w.writeStringField(1, k);
    try w.endNested(list);
    try w.endNested(match);
    try w.endNested(field);
    try w.endNested(cond);
}

test "e2e: m 0 answers a filter no payload block holds exactly, quantized or not" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    const dim = 4;
    const tenants = [_][]const u8{ "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7" };
    for ([_][]const u8{ "plain", "scalar" }) |name| {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, name);
        const hc = try w.beginNested(4, 2); // hnsw_config
        try w.writeVarintFieldAlways(1, 0); // m
        try w.writeVarintField(3, 1); // full_scan_threshold, KB: 64 points at d=4
        try w.writeVarintField(6, 8); // payload_m
        try w.endNested(hc);
        const vc = try w.beginNested(10, 2);
        const vp = try w.beginNested(1, 2);
        try w.writeVarintField(1, dim);
        try w.writeVarintField(2, 2); // euclid
        try w.endNested(vp);
        try w.endNested(vc);
        if (std.mem.eql(u8, name, "scalar")) try w.writeStringField(14, "\x0a\x02\x08\x01");
        try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Collections/Create", w.written(), &out)).status);
        var prng = std.Random.DefaultPrng.init(0x7e4c);
        const rnd = prng.random();
        const n = 800;
        var row: [dim]f32 = undefined;
        for (0..n) |i| {
            for (&row) |*x| x.* = rnd.floatNorm(f32);
            const up = try buildUpsertWithPayload(&req_buf, name, &.{i}, &.{&row}, &.{tenants[i % tenants.len]}, &.{@intCast(i)});
            try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/Upsert", up, &out)).status);
        }
        try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, name, "a", 0), &out)).status);
        _ = try waitGreen(&c, name, &req_buf, &out);
        // Indexed after the build, so the graph has no block for it.
        try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, name, "n", 1), &out)).status);
        const blocks = &h.engine.find(name).?.index.graph.?.payload_blocks;
        try testing.expectEqual(tenants.len, blocks.count());
        try testing.expect(blocks.contains(core.payload.blockKey(.{ .key = "a", .match = .{ .keyword = "t3" } }).?));

        var any_buf: [256]u8 = undefined;
        var any = wire.Writer.init(&any_buf);
        try writeAnyKeyword(&any, tenants[1..]);
        for (0..10) |_| {
            for (&row) |*x| x.* = rnd.floatNorm(f32);
            for ([_]helpers.FilterSpec{
                .{ .key = "n", .range_gt = 2 },
                .{ .raw = any.written() },
            }) |filter| {
                var ids: [2][10]u64 = undefined;
                var scores: [10]f32 = undefined;
                for (&ids, [_]bool{ false, true }) |*got, exact| {
                    const q = try buildFilteredQuery(&req_buf, name, &row, .{ .hnsw_ef = 64, .exact = exact, .filter = filter });
                    try testing.expectEqual(@as(usize, 10), try readFirstBatch((try c.call("/qdrant.Points/QueryBatch", q, &out)).body, got, &scores));
                }
                try testing.expectEqualSlices(u64, &ids[1], &ids[0]);
            }
        }
    }
}

test "e2e: m 0 finds a covered point that joined a tenant after the build, or during it" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    // m 0, full_scan_threshold 1 KB, payload_m 8; size 4, Euclid.
    const create = "\x0a\x02mt\x22\x06\x08\x00\x18\x01\x30\x08\x52\x06\x0a\x04\x08\x04\x10\x02";
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Collections/Create", create, &out)).status);
    // Each point at its id on a line, in the four tenants by turns.
    const tenants = [_][]const u8{ "t0", "t1", "t2", "t3" };
    for (0..400) |i| {
        const up = try buildUpsertWithPayload(&req_buf, "mt", &.{i}, &.{&.{ @floatFromInt(i), 0, 0, 0 }}, &.{tenants[i % 4]}, &.{0});
        try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/Upsert", up, &out)).status);
    }
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/CreateFieldIndex", try buildCreateFieldIndex(&req_buf, "mt", "a", 0), &out)).status);
    const Mover = struct {
        // The build has read which points are in which tenant.
        fn duringBuild(coll: *core.Collection) void {
            coll.build_hook = null;
            coll.write_lock.lock();
            defer coll.write_lock.unlock();
            const t0 = "\x1a\x09\x0a\x01a\x12\x04\x22\x02t0";
            coll.mergePayloads(&.{coll.liveOffset(.{ .num = 151 }).?}, .{ .entries = t0 }) catch @panic("merge failed");
        }
    };
    const coll = h.engine.find("mt").?;
    coll.build_hook = Mover.duringBuild;
    _ = try waitGreen(&c, "mt", &req_buf, &out);

    // Three points of the last tenant, each to a tenant of its own.
    for ([_]u64{ 151, 155, 159 }, tenants[0..3]) |moved, tenant| {
        const at: []const f32 = &.{ @floatFromInt(moved), 0, 0, 0 };
        if (moved == 155) {
            // SetPayload of `a` = "t1" on one id.
            var w = wire.Writer.init(&req_buf);
            try w.writeStringField(1, "mt");
            try w.raw("\x1a\x09\x0a\x01a\x12\x04\x22\x02t1");
            const selector = try w.beginNested(5, 2);
            const list = try w.beginNested(1, 2);
            try writePointId(&w, moved);
            try w.endNested(list);
            try w.endNested(selector);
            try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/SetPayload", w.written(), &out)).status);
        }
        if (moved == 159) {
            const up = try buildUpsertWithPayload(&req_buf, "mt", &.{moved}, &.{at}, &.{tenant}, &.{0});
            try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/Upsert", up, &out)).status);
        }
        var ids: [10]u64 = undefined;
        var scores: [10]f32 = undefined;
        const q = try buildFilteredQuery(&req_buf, "mt", at, .{ .hnsw_ef = 16, .filter = .{ .keyword = tenant } });
        try testing.expectEqual(@as(usize, 10), try readFirstBatch((try c.call("/qdrant.Points/QueryBatch", q, &out)).body, &ids, &scores));
        try testing.expectEqual(moved, ids[0]);
    }
    // A filter that admits none of the three is still walked.
    const all: [7]u64 = @splat(std.math.maxInt(u64));
    try testing.expect(!coll.index.anyRewritten(&all, 151));
    try testing.expect(coll.index.anyRewritten(&all, 152));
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
                api.fusion.dbsfNormalise(norm[0..st[0].len]);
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

test "e2e: average recommendations distinguish dense examples from one-row multivectors" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    const created = try c.call("/qdrant.Collections/Create", try buildCreateMulti(&buf, "mv", 2, 3), &out);
    try testing.expectEqual(grpc.Status.ok, created.status);
    const upsert = try c.call("/qdrant.Points/Upsert", try buildUpsertMulti(&buf, "mv", 1, &.{ &.{ -1, 1 }, &.{ -3, 3 } }), &out);
    try testing.expectEqual(grpc.Status.ok, upsert.status);

    for ([_]enum { dense, multi, mixed }{ .dense, .multi, .mixed }) |kind| {
        var w = wire.Writer.init(&buf);
        try w.writeStringField(1, "mv");
        const point = try w.beginNested(2, 2);
        const query = try w.beginNested(3, 2);
        const rec = try w.beginNested(2, 2);
        for ([_][]const f32{ &.{ 1, 2 }, &.{ 3, 4 } }, 1..) |row, field| {
            const example = try w.beginNested(@intCast(field), 2);
            if (kind == .multi or (kind == .mixed and field == 2)) {
                try writeMulti(&w, 4, &.{row});
            } else {
                const dense = try w.beginNested(2, 2);
                try w.writePackedFloats(1, row);
                try w.endNested(dense);
            }
            try w.endNested(example);
        }
        try w.endNested(rec);
        try w.endNested(query);
        try w.endNested(point);
        const resp = try c.call("/qdrant.Points/QueryBatch", w.written(), &out);
        if (kind == .mixed) {
            try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
            continue;
        }
        try testing.expectEqual(grpc.Status.ok, resp.status);
        var ids: [1]u64 = undefined;
        var scores: [1]f32 = undefined;
        try testing.expectEqual(1, try readFirstBatch(resp.body, &ids, &scores));
        try testing.expectEqual(@as(f32, if (kind == .dense) 3 else 2), scores[0]);
    }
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
        const resp = try c.call("/qdrant.Collections/Create", try buildCreateMulti(&req_buf, if (distance == 2) "mv_euclid" else "mv_manhattan", 2, distance), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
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
