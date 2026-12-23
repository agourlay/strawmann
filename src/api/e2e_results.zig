//! End-to-end results tests.
const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const core = @import("../core/core.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const msg = proto.messages;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const testing = std.testing;
const helpers = @import("e2e.zig");
const readFirstBatch = helpers.readFirstBatch;
const buildUpsertWithPayload = helpers.buildUpsertWithPayload;
const writeKeywordCondition = helpers.writeKeywordCondition;
const buildCreateFieldIndex = helpers.buildCreateFieldIndex;

/// A `QueryPointGroups` for the nearest to `query`.
fn buildGroupsQuery(buf: []u8, name: []const u8, query: []const f32, opts: struct {
    group_by: []const u8,
    limit: u64,
    group_size: u64,
    score_threshold: ?f32 = null,
    lookup: ?[]const u8 = null,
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
    if (opts.lookup) |name_of| {
        const l = try w.beginNested(15, 1);
        try w.writeStringField(1, name_of);
        try w.endNested(l);
    }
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

test "e2e: QueryGroups looks a group's record up by its key, a UUID in any spelling" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    for ([_][]const u8{ "gr", "docs" }) |name| _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&buf, name, 1, 2), &out);
    const canonical = "550e8400-e29b-41d4-a716-446655440000";
    var v = [_]f32{0};
    const docs = h.engine.find("docs").?;
    _ = try docs.upsert(core.ExternalId.parseUuid(canonical).?, &v);
    _ = try docs.upsert(.{ .num = 7 }, &v);
    const row: []const f32 = &.{0};
    const cases = [_]struct { key: []const u8, group_by: []const u8 = "a", found: bool }{
        .{ .key = "550e8400e29b41d4a716446655440000", .found = true },
        .{ .key = "{550E8400-E29B-41D4-A716-446655440000}", .found = true },
        .{ .key = "550e8400", .found = false },
        .{ .key = "", .group_by = "n", .found = true },
    };
    for (cases) |case| {
        const up = try buildUpsertWithPayload(&buf, "gr", &.{1}, &.{row}, &.{case.key}, &.{7});
        try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/Upsert", up, &out)).status);
        const resp = try c.call("/qdrant.Points/QueryGroups", try buildGroupsQuery(&buf, "gr", row, .{ .group_by = case.group_by, .limit = 1, .group_size = 1, .lookup = "docs" }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        // PointGroup.lookup = 3, of the one group.
        var r = wire.Reader.init(resp.body);
        try testing.expectEqual(1, (try r.tag()).field);
        var result = try r.nested();
        try testing.expectEqual(1, (try result.tag()).field);
        var group = try result.nested();
        var found: ?msg.PointId = null;
        while (!group.atEnd()) {
            const t = try group.tag();
            if (t.field != 3) {
                try group.skip(t.wire_type);
                continue;
            }
            var record = try group.nested();
            try testing.expectEqual(1, (try record.tag()).field);
            var id = try record.nested();
            found = try msg.PointId.decode(&id);
        }
        try testing.expectEqual(case.found, found != null);
    }
}

test "e2e: strict mode groups by a field whose index supports match, as Qdrant's" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&buf, "gr", 1, 2), &out);
    // enabled, unindexed_filtering_retrieve: false.
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Collections/Update", "\x0a\x02gr\x4a\x04\x08\x01\x20\x00", &out)).status);
    const group = "/qdrant.Points/QueryGroups";
    const Kind = core.payload.ScalarKind;
    for ([_]?struct { Kind, bool }{ null, .{ .keyword, true }, .{ .integer, true }, .{ .boolean, true }, .{ .uuid, true }, .{ .float, false }, .{ .datetime, false }, .{ .geo, false } }) |case| {
        const coll = h.engine.find("gr").?;
        if (case) |k| try coll.payload.createIndex(coll.alloc, "n", k[0], coll.config.capacity);
        const resp = try c.call(group, try buildGroupsQuery(&buf, "gr", &.{0}, .{ .group_by = "n", .limit = 1, .group_size = 1 }), &out);
        const allowed = if (case) |k| k[1] else false;
        try testing.expectEqual(if (allowed) grpc.Status.ok else .invalid_argument, resp.status);
        if (case != null) try coll.payload.dropField(coll.alloc, "n");
    }
}

test "e2e: an ordered page is full although a row it chose was deleted or left the filter meanwhile" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var buf: [1 << 14]u8 = undefined;
    var out: [1 << 14]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&buf, "ob", 1, 3), &out);
    const row: []const f32 = &.{1};
    const up = try helpers.buildUpsertWithPayload(&buf, "ob", &.{ 1, 2, 3, 4 }, &.{ row, row, row, row }, &.{ "red", "red", "red", "red" }, &.{ 1, 2, 3, 4 });
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Points/Upsert", up, &out)).status);
    _ = try c.call("/qdrant.Points/CreateFieldIndex", try helpers.buildCreateFieldIndex(&buf, "ob", "n", 1), &out);

    const Hook = struct {
        fn delete(coll: *core.Collection) void {
            _ = coll.delete(.{ .num = 1 });
        }
        fn clear(coll: *core.Collection) void {
            var v = [_]f32{1};
            _ = coll.upsert(.{ .num = 2 }, &v) catch @panic("upsert failed");
        }
    };
    const checkpoint = @import("checkpoint.zig");
    defer checkpoint.read_hook = null;
    for ([_]*const fn (*core.Collection) void{ Hook.delete, Hook.clear }, [_][2]u64{ .{ 2, 3 }, .{ 3, 4 } }) |hook, want| {
        checkpoint.read_hook = hook;
        const resp = try c.call("/qdrant.Points/Scroll", try buildOrderScroll(&buf, "ob", .{ .limit = 2, .keyword = "red" }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        const page = try helpers.decodeScroll(resp.body);
        try testing.expectEqualSlices(u64, &want, page.ids[0..page.n]);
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
