//! End-to-end payload tests.
const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const core = @import("../core/core.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildCreateCollectionWith = client_mod.buildCreateCollectionWith;
const buildUpsert = client_mod.buildUpsert;
const writePointId = client_mod.writePointId;
const writePointVector = client_mod.writePointVector;
const testing = std.testing;
const helpers = @import("e2e.zig");
const decodeScroll = helpers.decodeScroll;
const waitGreen = helpers.waitGreen;
const writePayloadEntry = helpers.writePayloadEntry;
const buildUpsertWithPayload = helpers.buildUpsertWithPayload;
const FilterSpec = helpers.FilterSpec;
const writeKeywordCondition = helpers.writeKeywordCondition;
const buildFilteredQuery = helpers.buildFilteredQuery;
const PointPayload = helpers.PointPayload;
const readFirstBatchPayloads = helpers.readFirstBatchPayloads;
const buildCreateFieldIndex = helpers.buildCreateFieldIndex;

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
