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
    for ([_][]const u8{ "no", "yes" }, 0..) |like, expected| {
        w = try start(&buf);
        const filter = try w.beginNested(2, 2);
        const must = try w.beginNested(2, 2);
        const nested = try w.beginNested(6, 2);
        try w.writeStringField(1, "diet");
        const child = try w.beginNested(2, 2);
        try helpers.writeKeywordCondition(&w, 2, "food", "apple");
        try helpers.writeKeywordCondition(&w, 2, "like", like);
        try w.endNested(child);
        try w.endNested(nested);
        try w.endNested(must);
        try w.endNested(filter);
        try testing.expectEqual(expected, try count(&c, w, &out));
    }
}
