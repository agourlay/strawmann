const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const core = @import("../core/core.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollectionWith = client_mod.buildCreateCollectionWith;
const writePointId = client_mod.writePointId;
const writePointVector = client_mod.writePointVector;
const testing = std.testing;
const helpers = @import("e2e.zig");
const waitGreen = helpers.waitGreen;
const writeKeywordCondition = helpers.writeKeywordCondition;
const buildFilteredQuery = helpers.buildFilteredQuery;
const PointPayload = helpers.PointPayload;
const readFirstBatchPayloads = helpers.readFirstBatchPayloads;
const buildCreateFieldIndex = helpers.buildCreateFieldIndex;
const SchemaEntry = @import("e2e_payload.zig").SchemaEntry;
const readPayloadSchema = @import("e2e_payload.zig").readPayloadSchema;
const filteredTruth = @import("e2e_payload.zig").filteredTruth;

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
            // Both k values on the same point count once.
            try testing.expectEqual(@as(u64, n), schema[0].points);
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
