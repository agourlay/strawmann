//! End-to-end text tests.
const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const writePointId = client_mod.writePointId;
const writePointVector = client_mod.writePointVector;
const testing = std.testing;
const helpers = @import("e2e.zig");
const PointPayload = helpers.PointPayload;
const readFirstBatchPayloads = helpers.readFirstBatchPayloads;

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
        .{ .status = .unimplemented, .says = "unsupported tokenizer", .req = try buildCreateTextIndex(&req_buf, "bm25", "body", .{ .tokenizer = 4 }) },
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
