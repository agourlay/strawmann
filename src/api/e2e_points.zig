//! Qdrant OpenAPI cases translated to the corresponding gRPC messages.
//! The field numbers here are independent of the production decoders.
const std = @import("std");
const testing = std.testing;
const proto = @import("../proto/proto.zig");
const wire = proto.wire;
const client = @import("e2e_client.zig");
const helpers = @import("e2e.zig");

fn message(w: *wire.Writer, field: u32, bytes: []const u8) !void {
    const n = try w.beginNested(field, 2);
    try w.raw(bytes);
    try w.endNested(n);
}

fn start(buf: []u8) !wire.Writer {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, "items");
    return w;
}

fn call(c: *client.Client, method: []const u8, w: wire.Writer, out: []u8) ![]const u8 {
    const result = try c.call(method, w.written(), out);
    try testing.expectEqual(.ok, result.status);
    return result.body;
}

fn fieldAt(body: []const u8, path: []const u32) ![]const u8 {
    var current = body;
    for (path) |field| {
        var it = proto.messages.RepeatedField.init(current, field);
        const child = (try it.nextNested()) orelse return error.MissingField;
        current = child.buf;
    }
    return current;
}

fn number(body: []const u8, field: u32) !u64 {
    var r = wire.Reader.init(body);
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field == field) return try r.varint();
        try r.skip(t.wire_type);
    }
    return 0;
}

fn count(c: *client.Client, w: wire.Writer, out: []u8) !u64 {
    const body = try call(c, "/qdrant.Points/Count", w, out);
    return number(try fieldAt(body, &.{1}), 1);
}

fn add(w: *wire.Writer, id: u64, color: []const u8, vector: ?[]const f32) !void {
    const pt = try w.beginNested(3, 2);
    try client.writePointId(w, id);
    try helpers.writePayloadEntry(w, "color", color);
    if (vector) |v| try client.writePointVector(w, v) else try message(w, 4, "\x12\x00");
    try w.endNested(pt);
}

fn byColor(w: *wire.Writer, field: u32, color: []const u8) !void {
    const filter = try w.beginNested(field, 2);
    try helpers.writeKeywordCondition(w, 2, "color", color);
    try w.endNested(filter);
}

test "e2e: conditional writes, filtered payload merge and delete keep Get, Count and Facet consistent" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "items", 2, 3), &out);
    const upsert = "/qdrant.Points/Upsert";
    var w = try start(&buf);
    try add(&w, 1, "red", &.{ 1, 2 });
    _ = try call(&c, upsert, w, &out);

    w = try start(&buf);
    try w.writeVarintField(8, 1);
    try add(&w, 1, "blue", null);
    try add(&w, 2, "red", null);
    _ = try call(&c, upsert, w, &out);
    w = try start(&buf);
    try byColor(&w, 2, "red");
    try testing.expectEqual(2, try count(&c, w, &out));

    w = try start(&buf);
    try w.writeVarintField(8, 2);
    try byColor(&w, 6, "red");
    try add(&w, 2, "blue", null);
    try add(&w, 3, "green", null);
    _ = try call(&c, upsert, w, &out);
    w = try start(&buf);
    try byColor(&w, 6, "blue");
    try add(&w, 1, "green", null);
    _ = try call(&c, upsert, w, &out);
    try testing.expectEqual(2, try count(&c, try start(&buf), &out));

    w = try start(&buf);
    for ([_]u8{ 1, 1, 7, 2 }) |id| try message(&w, 2, &.{ 8, id });
    try message(&w, 5, "\x08\x01");
    var results = proto.messages.RepeatedField.init(try call(&c, "/qdrant.Points/Get", w, &out), 1);
    const first = (try results.nextNested()).?;
    const data = try fieldAt(first.buf, &.{ 4, 1, 101, 1 });
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]f32{ 1, 2 }), data);
    const empty = (try results.nextNested()).?;
    try testing.expectEqual(0, (try fieldAt(empty.buf, &.{ 4, 2 })).len);
    try testing.expect(try results.nextNested() == null);

    w = try start(&buf);
    const selector = try w.beginNested(5, 2);
    try byColor(&w, 2, "blue");
    try w.endNested(selector);
    try helpers.writePayloadEntry(&w, "color", "red");
    _ = try call(&c, "/qdrant.Points/SetPayload", w, &out);
    _ = try c.call("/qdrant.Points/CreateFieldIndex", try helpers.buildCreateFieldIndex(&buf, "items", "color", 0), &out);
    w = try start(&buf);
    try w.writeStringField(2, "color");
    const hit = try fieldAt(try call(&c, "/qdrant.Points/Facet", w, &out), &.{1});
    try testing.expectEqualStrings("red", try fieldAt(hit, &.{ 1, 1 }));
    try testing.expectEqual(2, try number(hit, 2));
    w = try start(&buf);
    const del = try w.beginNested(3, 2);
    try byColor(&w, 2, "red");
    try w.endNested(del);
    _ = try call(&c, "/qdrant.Points/Delete", w, &out);
    try testing.expectEqual(0, try count(&c, try start(&buf), &out));
}

test "e2e: query by ID, recommendation and discovery exclude references and isolate missing IDs" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "items", 2, 3), &out);
    var w = try start(&buf);
    try add(&w, 1, "a", &.{ 1, 0 });
    try add(&w, 2, "b", &.{ 0.5, 0 });
    try add(&w, 3, "c", &.{ 0, 1 });
    try add(&w, 4, "d", null);
    _ = try call(&c, "/qdrant.Points/Upsert", w, &out);
    // MMR's ID must also be excluded from a sibling before its limit.
    for ([_]usize{ 0, 1 }) |mmr_stage| {
        w = try start(&buf);
        for (0..2) |i| {
            const stage = try w.beginNested(2, 2);
            const query = try w.beginNested(2, 2);
            if (i == mmr_stage) {
                const mmr = try w.beginNested(9, 2);
                try message(&w, 1, &.{ 10, 2, 8, 1 });
                try message(&w, 2, &.{ 24, 2 });
                try w.endNested(mmr);
            } else {
                const nearest = try w.beginNested(1, 2);
                const dense = try w.beginNested(2, 2);
                try w.writePackedFloats(1, &.{ 1, 0 });
                try w.endNested(dense);
                try w.endNested(nearest);
            }
            try w.endNested(query);
            try w.writeVarintField(7, 1);
            try w.endNested(stage);
        }
        try message(&w, 3, &.{ 48, 0 });
        var hits = proto.messages.RepeatedField.init(try call(&c, "/qdrant.Points/Query", w, &out), 1);
        try testing.expectEqual(2, try number(try fieldAt((try hits.nextNested()).?.buf, &.{1}), 1));
        try testing.expect(try hits.nextNested() == null);
    }
    // ID 1 would consume the only prefetch slot if excluded during rescoring.
    for ([_]u32{ 1, 2, 3 }) |kind| {
        w = try start(&buf);
        const stage = try w.beginNested(2, 2);
        const prequery = try w.beginNested(2, 2);
        const nearest = try w.beginNested(1, 2);
        const dense = try w.beginNested(2, 2);
        try w.writePackedFloats(1, &.{ 1, 0 });
        try w.endNested(dense);
        try w.endNested(nearest);
        try w.endNested(prequery);
        try w.writeVarintField(7, 1);
        try w.endNested(stage);
        const root = try w.beginNested(3, 2);
        const example = try w.beginNested(kind, 2);
        if (kind == 1) try client.writePointId(&w, 1) else try message(&w, 1, &.{ 10, 2, 8, 1 });
        try w.endNested(example);
        try w.endNested(root);
        const top = try fieldAt(try call(&c, "/qdrant.Points/Query", w, &out), &.{ 1, 1 });
        try testing.expectEqual(2, try number(top, 1));
    }
    w = try start(&buf);
    try w.writeVarintField(5, 1);
    for ([_]u8{ 1, 2, 2, 3 }, [_]u8{ 1, 9, 1, 1 }) |kind, id| {
        const point = try w.beginNested(2, 2);
        const query = try w.beginNested(3, 2);
        const example = try w.beginNested(kind, 2);
        if (kind == 1) try client.writePointId(&w, id) else try message(&w, 1, &.{ 10, 2, 8, id });
        try w.endNested(example);
        try w.endNested(query);
        try w.endNested(point);
    }
    var results = proto.messages.RepeatedField.init(try call(&c, "/qdrant.Points/QueryBatch", w, &out), 1);
    for (0..4) |i| {
        const row = (try results.nextNested()).?.buf;
        if (i == 1) {
            try testing.expectEqual(9, try number(try fieldAt(row, &.{ 2, 3 }), 1));
        } else {
            var points = proto.messages.RepeatedField.init(row, 1);
            try testing.expectEqual(2, try number(try fieldAt((try points.nextNested()).?.buf, &.{1}), 1));
            try testing.expectEqual(3, try number(try fieldAt((try points.nextNested()).?.buf, &.{1}), 1));
            try testing.expect(try points.nextNested() == null);
        }
    }
}

test "e2e: vectorless points support nested payload writes, substring and minimum conditions" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try call(&c, "/qdrant.Collections/Create", try start(&buf), &out);
    var w = try start(&buf);
    try add(&w, 1, "red", null);
    _ = try call(&c, "/qdrant.Points/Upsert", w, &out);
    w = try start(&buf);
    try helpers.writePayloadEntry(&w, "city", "Berlin");
    try w.writeStringField(8, "address");
    try message(&w, 5, "\x12\x00");
    _ = try call(&c, "/qdrant.Points/SetPayload", w, &out);
    w = try start(&buf);
    const filter = try w.beginNested(2, 2);
    // must_not has_vector("")
    try message(&w, 3, "\x3a\x00");
    const minimum = try w.beginNested(4, 2);
    try w.writeVarintField(2, 2);
    // has_id([1])
    try message(&w, 1, "\x1a\x04\x0a\x02\x08\x01");
    const cond = try w.beginNested(1, 2);
    const field = try w.beginNested(1, 2);
    try w.writeStringField(1, "address.city");
    const match = try w.beginNested(2, 2);
    try w.writeStringField(12, "erl");
    try w.endNested(match);
    try w.endNested(field);
    try w.endNested(cond);
    try w.endNested(minimum);
    try w.endNested(filter);
    try testing.expectEqual(1, try count(&c, w, &out));
    w = try start(&buf);
    try message(&w, 10, "\x08\x01");
    const point = try fieldAt(try call(&c, "/qdrant.Points/Query", w, &out), &.{1});
    try testing.expectEqual(0, (try fieldAt(point, &.{ 6, 2 })).len);
}

fn named(w: *wire.Writer, name: []const u8, v: []const f32) !void {
    const entry = try w.beginNested(1, 2);
    try w.writeStringField(1, name);
    const vector = try w.beginNested(2, 2);
    const dense = try w.beginNested(101, 2);
    try w.writePackedFloats(1, v);
    try w.endNested(dense);
    try w.endNested(vector);
    try w.endNested(entry);
}

test "e2e: named vector updates and deletions preserve the other spaces and payload" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    var w = try start(&buf);
    const config = try w.beginNested(10, 2);
    const params = try w.beginNested(2, 2);
    for ([_][]const u8{ "image", "text" }, 2..) |name, dim| {
        const entry = try w.beginNested(1, 2);
        try w.writeStringField(1, name);
        const vp = try w.beginNested(2, 2);
        try w.writeVarintField(1, dim);
        try w.writeVarintField(2, 3);
        try w.endNested(vp);
        try w.endNested(entry);
    }
    try w.endNested(params);
    try w.endNested(config);
    _ = try call(&c, "/qdrant.Collections/Create", w, &out);
    for ([_]bool{ false, true }) |update| {
        w = try start(&buf);
        const pt = try w.beginNested(3, 2);
        try client.writePointId(&w, 1);
        if (!update) try helpers.writePayloadEntry(&w, "color", "red");
        const vectors = try w.beginNested(if (update) 2 else 4, 2);
        const names = try w.beginNested(2, 2);
        if (update) try named(&w, "text", &.{ 1, 2, 3 }) else try named(&w, "image", &.{ 4, 5 });
        try w.endNested(names);
        try w.endNested(vectors);
        try w.endNested(pt);
        _ = try call(&c, if (update) "/qdrant.Points/UpdateVectors" else "/qdrant.Points/Upsert", w, &out);
    }
    w = try start(&buf);
    try byColor(&w, 5, "red");
    try w.writeStringField(4, "text");
    const q = try w.beginNested(3, 2);
    const nearest = try w.beginNested(1, 2);
    const dense = try w.beginNested(2, 2);
    try w.writePackedFloats(1, &.{ 0, 0, 1 });
    try w.endNested(dense);
    try w.endNested(nearest);
    try w.endNested(q);
    const point = try fieldAt(try call(&c, "/qdrant.Points/Query", w, &out), &.{1});
    try testing.expectEqual(1, try number(try fieldAt(point, &.{1}), 1));

    w = try start(&buf);
    try message(&w, 3, "\x12\x00");
    const selection = try w.beginNested(4, 2);
    try w.writeStringField(1, "text");
    try w.endNested(selection);
    _ = try call(&c, "/qdrant.Points/DeleteVectors", w, &out);
    w = try start(&buf);
    try message(&w, 2, "\x08\x01");
    try message(&w, 5, "\x08\x01");
    const map = try fieldAt(try call(&c, "/qdrant.Points/Get", w, &out), &.{ 1, 4, 2 });
    var entries = proto.messages.RepeatedField.init(map, 1);
    const entry = (try entries.nextNested()).?.buf;
    try testing.expectEqualStrings("image", try fieldAt(entry, &.{1}));
    try testing.expect(try entries.nextNested() == null);
}

test "e2e: a nested filter must match the same array element" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try call(&c, "/qdrant.Collections/Create", try start(&buf), &out);
    var w = try start(&buf);
    const pt = try w.beginNested(3, 2);
    try client.writePointId(&w, 1);
    try message(&w, 4, "\x12\x00");
    const payload = try w.beginNested(3, 2);
    try w.writeStringField(1, "diet");
    const value = try w.beginNested(2, 2);
    const list = try w.beginNested(7, 2);
    for ([_][]const u8{ "apple", "pear" }, [_][]const u8{ "yes", "no" }) |food, like| {
        const elem = try w.beginNested(1, 2);
        const object = try w.beginNested(6, 2);
        for ([_][]const u8{ "food", "like" }, [_][]const u8{ food, like }) |key, v| {
            const entry = try w.beginNested(1, 2);
            try w.writeStringField(1, key);
            const string = try w.beginNested(2, 2);
            try w.writeStringField(4, v);
            try w.endNested(string);
            try w.endNested(entry);
        }
        try w.endNested(object);
        try w.endNested(elem);
    }
    try w.endNested(list);
    try w.endNested(value);
    try w.endNested(payload);
    try w.endNested(pt);
    _ = try call(&c, "/qdrant.Points/Upsert", w, &out);
    // Only an array supplies nested objects. A point's ID does not
    // become the ID of every object in it.
    for ([_][]const u8{ "diet", "diet[]", "diet[0]", "diet" }, 0..) |key, i| {
        w = try start(&buf);
        const filter = try w.beginNested(2, 2);
        const must = try w.beginNested(2, 2);
        const nested = try w.beginNested(6, 2);
        try w.writeStringField(1, key);
        const child = try w.beginNested(2, 2);
        try helpers.writeKeywordCondition(&w, 2, "food", "apple");
        try helpers.writeKeywordCondition(&w, 2, "like", if (i == 0) "no" else "yes");
        if (i == 3) try message(&w, 2, "\x1a\x04\x0a\x02\x08\x01");
        try w.endNested(child);
        try w.endNested(nested);
        try w.endNested(must);
        try w.endNested(filter);
        try testing.expectEqual(@as(u64, @intFromBool(i == 1)), try count(&c, w, &out));
    }

    // Projection walks arrays at the wildcard path, even for an indexed selector.
    for ([_][]const u8{ "diet[0].food", "diet[].food", "diet[].food.more" }, 0..) |key, i| {
        w = try start(&buf);
        try message(&w, 2, "\x08\x01");
        const projection = try w.beginNested(4, 2);
        const include = try w.beginNested(2, 2);
        try w.writeStringField(1, key);
        try w.endNested(include);
        try w.endNested(projection);
        const arr = try fieldAt(try call(&c, "/qdrant.Points/Get", w, &out), &.{ 1, 2, 2, 7 });
        if (i == 0) {
            try testing.expectEqual(0, arr.len);
        } else {
            try testing.expectEqualStrings("apple", try fieldAt(arr, &.{ 1, 6, 1, 2, 4 }));
        }
    }

    // A case-sensitive index is registered at the absolute array path.
    w = try start(&buf);
    try w.writeStringField(3, "diet[].food");
    try w.writeVarintField(4, 4);
    try message(&w, 5, "\x0a\x04\x08\x03\x10\x00");
    _ = try call(&c, "/qdrant.Points/CreateFieldIndex", w, &out);
    for ([_][]const u8{ "APPLE", "apple" }, 0..) |term, expected| {
        w = try start(&buf);
        const filter = try w.beginNested(2, 2);
        const must = try w.beginNested(2, 2);
        const nested = try w.beginNested(6, 2);
        try w.writeStringField(1, "diet");
        const child = try w.beginNested(2, 2);
        const cond = try w.beginNested(2, 2);
        const field = try w.beginNested(1, 2);
        try w.writeStringField(1, "food");
        const match = try w.beginNested(2, 2);
        try w.writeStringField(4, term);
        try w.endNested(match);
        try w.endNested(field);
        try w.endNested(cond);
        try w.endNested(child);
        try w.endNested(nested);
        try w.endNested(must);
        try w.endNested(filter);
        try testing.expectEqual(expected, try count(&c, w, &out));
    }
}

test "e2e: collection info retains many named spaces of the longest legal name" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [24000]u8 = undefined;
    var out: [24000]u8 = undefined;
    const n = 20;
    var w = try start(&buf);
    const config = try w.beginNested(10, 3);
    const params = try w.beginNested(2, 3);
    for (0..n) |i| {
        const name: [200]u8 = @splat('a' + @as(u8, @intCast(i)));
        const entry = try w.beginNested(1, 3);
        try w.writeStringField(1, &name);
        try message(&w, 2, "\x08\x02\x10\x03");
        try w.endNested(entry);
    }
    try w.endNested(params);
    try w.endNested(config);
    _ = try call(&c, "/qdrant.Collections/Create", w, &out);
    const info = try call(&c, "/qdrant.Collections/Get", try start(&buf), &out);
    var entries = proto.messages.RepeatedField.init(try fieldAt(info, &.{ 1, 7, 1, 5, 2 }), 1);
    for (0..n) |_| try testing.expectEqual(200, (try fieldAt((try entries.nextNested()).?.buf, &.{1})).len);
    try testing.expect(try entries.nextNested() == null);
}

fn namedCollection(w: *wire.Writer, reverse: bool) !void {
    const config = try w.beginNested(10, 2);
    const params = try w.beginNested(2, 2);
    for ([_]bool{ reverse, !reverse }) |special| {
        const entry = try w.beginNested(1, 2);
        if (special) try w.writeStringField(1, "image");
        const vp = try w.beginNested(2, 2);
        try w.writeVarintField(1, 2);
        try w.writeVarintField(2, 3);
        if (special) try w.writeVarintField(6, 2); // Uint8
        try w.endNested(vp);
        try w.endNested(entry);
    }
    try w.endNested(params);
    try w.endNested(config);
    const sparse = try w.beginNested(16, 2);
    for ([_]bool{ reverse, !reverse }) |idf| {
        const entry = try w.beginNested(1, 2);
        try w.writeStringField(1, if (idf) "idf" else "plain");
        try message(w, 2, if (idf) "\x10\x01" else "");
        try w.endNested(entry);
    }
    try w.endNested(sparse);
}

test "named vector map order preserves storage options, default vector and rescoring policy" {
    var buf: [4096]u8 = undefined;
    for ([_]bool{ false, true }) |reverse| {
        var w = try start(&buf);
        try namedCollection(&w, reverse);
        var r = wire.Reader.init(w.written());
        const cc = try proto.messages.CreateCollection.decode(&r);
        try testing.expectEqualStrings("image", cc.dense_name);
        try testing.expectEqual(2, cc.params.?.datatype);
        try testing.expectEqualStrings("idf", cc.sparse_name.?);
        try testing.expect(cc.sparse_idf);
        try testing.expectEqual(2, cc.extra_len);
        try testing.expectEqualStrings("", cc.extra[0].name);
        try testing.expectEqualStrings("plain", cc.extra[1].name);
    }
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var out: [4096]u8 = undefined;
    var w = try start(&buf);
    try namedCollection(&w, false);
    try w.writeVarintField(21, 2);
    _ = try call(&c, "/qdrant.Collections/Create", w, &out);
    const info = try call(&c, "/qdrant.Collections/Get", try start(&buf), &out);
    try testing.expectEqual(2, try number(try fieldAt(info, &.{ 1, 7 }), 8));

    // The unnamed space is stored in a separate float32 column.
    w = try start(&buf);
    for ([_][2]f32{ .{ 3, 2 }, .{ 2, 1 }, .{ 1, -5 } }, 1..) |v, id| try add(&w, id, "ok", &v);
    _ = try call(&c, "/qdrant.Points/Upsert", w, &out);
    w = try start(&buf);
    try message(&w, 2, "\x08\x02");
    try message(&w, 5, "\x08\x01");
    const data = try fieldAt(try call(&c, "/qdrant.Points/Get", w, &out), &.{ 1, 4, 1, 101, 1 });
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]f32{ 2, 1 }), data);

    w = try start(&buf);
    try w.writeVarintField(8, 2);
    const query = try w.beginNested(3, 2);
    const mmr = try w.beginNested(9, 2);
    const nearest = try w.beginNested(1, 2);
    const dense = try w.beginNested(2, 2);
    try w.writePackedFloats(1, &.{ 1, 0 });
    try w.endNested(dense);
    try w.endNested(nearest);
    const opts = try w.beginNested(2, 2);
    try w.writeFloatField(2, 0.9);
    try w.writeVarintField(3, 3);
    try w.endNested(opts);
    try w.endNested(mmr);
    try w.endNested(query);
    var hits = proto.messages.RepeatedField.init(try call(&c, "/qdrant.Points/Query", w, &out), 1);
    for ([_]u64{ 1, 3 }) |id| {
        const hit = (try hits.nextNested()).?;
        try testing.expectEqual(id, try number(try fieldAt(hit.buf, &.{1}), 1));
    }

    // A skipped row still validates before the preceding insert can commit.
    for ([_][]const u8{ "", "plain", "idf" }) |key| {
        w = try start(&buf);
        try w.writeVarintField(8, 1);
        try add(&w, 4, "new", &.{ 1, 0 });
        const pt = try w.beginNested(3, 2);
        try client.writePointId(&w, 1);
        const vectors = try w.beginNested(4, 2);
        const names = try w.beginNested(2, 2);
        if (key.len == 0) {
            try named(&w, key, &.{1});
        } else {
            const entry = try w.beginNested(1, 2);
            try w.writeStringField(1, key);
            const vector = try w.beginNested(2, 2);
            const sparse = try w.beginNested(102, 2);
            try w.writePackedFloats(1, &.{ 1, 2, 3 });
            try message(&w, 2, "\x01\x03\x01");
            try w.endNested(sparse);
            try w.endNested(vector);
            try w.endNested(entry);
        }
        try w.endNested(names);
        try w.endNested(vectors);
        try w.endNested(pt);
        try testing.expectEqual(.invalid_argument, (try c.call("/qdrant.Points/Upsert", w.written(), &out)).status);
        try testing.expectEqual(3, try count(&c, try start(&buf), &out));
    }
}

test "DeleteVectors stops at the end of the first chunk with a missing ID" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [8192]u8 = undefined;
    var out: [8192]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "items", 2, 3), &out);
    for ([_]usize{ 1, 32, 33 }) |missing| {
        var w = try start(&buf);
        for (1..45) |i| try add(&w, i, "a", &.{ 1, 0 });
        _ = try call(&c, "/qdrant.Points/Upsert", w, &out);
        w = try start(&buf);
        const selector = try w.beginNested(3, 2);
        const ids = try w.beginNested(1, 2);
        for (1..45) |i| try client.writePointId(&w, if (i == missing) 999 else i);
        try w.endNested(ids);
        try w.endNested(selector);
        try message(&w, 4, &.{ 10, 0 });
        const response = try c.call("/qdrant.Points/DeleteVectors", w.written(), &out);
        try testing.expectEqual(.not_found, response.status);
        w = try start(&buf);
        const filter = try w.beginNested(2, 2);
        const cond = try w.beginNested(2, 2);
        try message(&w, 7, &.{ 10, 0 });
        try w.endNested(cond);
        try w.endNested(filter);
        try testing.expectEqual(@as(u64, if (missing <= 32) 13 else 1), try count(&c, w, &out));
    }
}

test "index timeout reports the wait outcome separately from index creation" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [1024]u8 = undefined;
    var out: [1024]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "items", 2, 3), &out);
    for ([_]bool{ true, false }) |wait| {
        var w = try start(&buf);
        try w.writeVarintFieldAlways(2, @intFromBool(wait));
        try w.writeStringField(3, "color");
        try w.writeVarintFieldAlways(4, 0);
        try w.writeVarintFieldAlways(7, 0);
        const result = try fieldAt(try call(&c, "/qdrant.Points/CreateFieldIndex", w, &out), &.{1});
        try testing.expectEqual(@as(u64, if (wait) 4 else 1), try number(result, 2));
        w = try start(&buf);
        try w.writeStringField(2, "color");
        _ = try call(&c, "/qdrant.Points/Facet", w, &out);
    }
}

test "ids and query_points of another wire type are refused, not read as none" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [256]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "items", 2, 3), &out);

    // Delete { points: PointsSelector { points: PointsIdsList { ids: 5 } } }
    var w = try start(&buf);
    try message(&w, 3, "\x0a\x02\x08\x05");
    try testing.expectEqual(.invalid_argument, (try c.call("/qdrant.Points/Delete", w.written(), &out)).status);
    for ([_][]const u8{ "/qdrant.Points/Get", "/qdrant.Points/QueryBatch" }) |method| {
        w = try start(&buf);
        try w.writeVarintFieldAlways(2, 5);
        try testing.expectEqual(.invalid_argument, (try c.call(method, w.written(), &out)).status);
    }
}
