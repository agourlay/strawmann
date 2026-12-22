//! Test helpers shared by the payload modules' tests (`value.zig`,
//! `path.zig`, `filter.zig`, `field_index.zig`, `store.zig`): encoded map
//! entries and payloads, and the filters the tests ask with. Compiled only
//! into tests.

const std = @import("std");
const select = @import("payload_select.zig").select;

const filter_mod = @import("filter.zig");
const FlatFilter = filter_mod.FlatFilter;
const Match = filter_mod.Match;
const value_mod = @import("value.zig");
const Range = value_mod.Range;
const Instant = value_mod.Instant;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const TextKind = filter_mod.TextKind;
const entry_key = value_mod.entry_key;
const entry_value = value_mod.entry_value;
const testBit = @import("payload_select.zig").testBit;
const testing = std.testing;
const value_bool = value_mod.value_bool;
const value_double = value_mod.value_double;
const value_integer = value_mod.value_integer;
const value_list = value_mod.value_list;
const value_string = value_mod.value_string;
const value_struct = value_mod.value_struct;
const wire = @import("../wire.zig");
const writeVarint = value_mod.writeVarint;

/// `{ key: Value }` as a map entry, `Value` being one of the scalar kinds.
pub fn entryBytes(buf: []u8, key: []const u8, comptime value_field: u32, value: anytype) []const u8 {
    var w = wire.Writer.init(buf);
    w.writeStringField(entry_key, key) catch @panic("test entry exceeds its buffer");
    const val = w.beginNested(entry_value, 2) catch @panic("test entry exceeds its buffer");
    if (comptime value_field == value_string) {
        w.writeStringField(value_string, value) catch @panic("test entry exceeds its buffer");
    } else if (comptime value_field == value_integer) {
        w.writeVarintFieldAlways(value_integer, @bitCast(@as(i64, value))) catch @panic("test entry exceeds its buffer");
    } else if (comptime value_field == value_bool) {
        w.writeBoolField(value_bool, value) catch @panic("test entry exceeds its buffer");
    } else if (comptime value_field == value_double) {
        // Always written: `writeDoubleField` drops a 0.0, which is a value.
        w.tag(value_double, .fixed64) catch @panic("test entry exceeds its buffer");
        w.fixed64(@bitCast(@as(f64, value))) catch @panic("test entry exceeds its buffer");
    } else {
        @compileError("unsupported value kind");
    }
    w.endNested(val) catch @panic("test entry exceeds its buffer");
    return w.written();
}

/// A payload map with the entries in `entries`, each tagged as field 3.
pub fn mapBytes(buf: []u8, entries: []const []const u8) []const u8 {
    var w = wire.Writer.init(buf);
    for (entries) |e| {
        w.tag(3, .length_delimited) catch @panic("test entry exceeds its buffer");
        w.varint(e.len) catch @panic("test entry exceeds its buffer");
        w.raw(e) catch @panic("test entry exceeds its buffer");
    }
    return w.written();
}

pub fn keywordFilter(key: []const u8, value: []const u8) FlatFilter {
    var f = FlatFilter{};
    f.add(.must, .{ .key = key, .match = .{ .keyword = value } }) catch @panic("test filter is full");
    return f;
}

pub fn textFilter(key: []const u8, query: []const u8, kind: TextKind) FlatFilter {
    var f = FlatFilter{};
    f.add(.must, .{ .key = key, .match = .{ .text = .{ .query = query, .kind = kind } } }) catch @panic("test filter is full");
    return f;
}

pub fn boundText(store: *const Store, key: []const u8, query: []const u8, kind: TextKind) FlatFilter {
    var f = textFilter(key, query, kind);
    store.bindFlat(&f);
    return f;
}

pub const Num = union(enum) { int: i64, dbl: f64 };

/// `{ key: n }`, or `{ key: [n, ...] }` when `as_list`.
pub fn numEntry(buf: []u8, key: []const u8, nums: []const Num, as_list: bool) []const u8 {
    var w = wire.Writer.init(buf);
    w.writeStringField(entry_key, key) catch @panic("test entry exceeds its buffer");
    const val = w.beginNested(entry_value, 2) catch @panic("test entry exceeds its buffer");
    if (as_list) {
        const list = w.beginNested(value_list, 2) catch @panic("test entry exceeds its buffer");
        for (nums) |n| {
            const v = w.beginNested(1, 2) catch @panic("test entry exceeds its buffer");
            writeNum(&w, n);
            w.endNested(v) catch @panic("test entry exceeds its buffer");
        }
        w.endNested(list) catch @panic("test entry exceeds its buffer");
    } else writeNum(&w, nums[0]);
    w.endNested(val) catch @panic("test entry exceeds its buffer");
    return w.written();
}

pub fn writeNum(w: *wire.Writer, n: Num) void {
    switch (n) {
        .int => |i| w.writeVarintFieldAlways(value_integer, @bitCast(i)) catch @panic("test entry exceeds its buffer"),
        .dbl => |d| {
            w.tag(value_double, .fixed64) catch @panic("test entry exceeds its buffer");
            w.fixed64(@bitCast(d)) catch @panic("test entry exceeds its buffer");
        },
    }
}

/// The range models' check of one query: the condition alone (the trusted
/// path while nothing was rewritten), then with `middle` as a must_not beside
/// it (verified). Under `bound`, the model, the blob scan and the selected
/// bits agree on every offset, and the selection counts them.
pub fn checkSelect(
    model: anytype,
    key: []const u8,
    match: Match,
    not_match: Match,
    r: anytype,
    middle: @TypeOf(r),
    bits: []u64,
    bound: usize,
) !void {
    var f = FlatFilter{};
    try f.add(.must, .{ .key = key, .match = match });
    for (0..2) |pass| {
        if (pass == 1) try f.add(.must_not, .{ .key = key, .match = not_match });
        const sel = select(&model.store, &f, bits, bound).?;
        var want: usize = 0;
        for (0..bound) |off| {
            const scan = model.store.matches(@intCast(off), &f);
            const expected = model.modelMatches(off, r) and
                (pass == 0 or !model.modelMatches(off, middle));
            try testing.expectEqual(expected, scan);
            try testing.expectEqual(scan, testBit(bits, @intCast(off)));
            want += @intFromBool(scan);
        }
        try testing.expectEqual(want, sel.count);
    }
}

pub fn rangeFilter(key: []const u8, r: Range) FlatFilter {
    var f = FlatFilter{};
    f.add(.must, .{ .key = key, .match = .{ .range = r } }) catch @panic("test filter is full");
    return f;
}

/// `{ key: value }`, the value given as its encoded `Value` bytes.
pub fn rawEntry(buf: []u8, key: []const u8, value: []const u8) []const u8 {
    var w = wire.Writer.init(buf);
    w.writeStringField(entry_key, key) catch @panic("test entry exceeds its buffer");
    w.tag(entry_value, .length_delimited) catch @panic("test entry exceeds its buffer");
    w.varint(value.len) catch @panic("test entry exceeds its buffer");
    w.raw(value) catch @panic("test entry exceeds its buffer");
    return w.written();
}

/// Hand-built protobuf `Value`s and payload maps, in an arena.
pub const Vb = struct {
    a: std.mem.Allocator,

    pub fn wrap(self: Vb, field: u32, body: []const u8) []const u8 {
        var head: [11]u8 = undefined;
        head[0] = @intCast(field << 3 | 2);
        const n = writeVarint(head[1..], body.len);
        return std.mem.concat(self.a, u8, &.{ head[0 .. 1 + n], body }) catch @panic("oom");
    }

    pub fn str(self: Vb, s: []const u8) []const u8 {
        return self.wrap(value_string, s);
    }

    pub fn int(self: Vb, v: i64) []const u8 {
        var b: [11]u8 = undefined;
        b[0] = value_integer << 3;
        const n = writeVarint(b[1..], @bitCast(v));
        return self.a.dupe(u8, b[0 .. 1 + n]) catch @panic("oom");
    }

    pub fn dbl(self: Vb, v: f64) []const u8 {
        var b: [9]u8 = undefined;
        b[0] = value_double << 3 | 1;
        std.mem.writeInt(u64, b[1..9], @bitCast(v), .little);
        return self.a.dupe(u8, &b) catch @panic("oom");
    }

    pub const nul: []const u8 = "\x08\x00";

    pub fn list(self: Vb, elems: []const []const u8) []const u8 {
        var body: []const u8 = &.{};
        for (elems) |e| body = std.mem.concat(self.a, u8, &.{ body, self.wrap(1, e) }) catch @panic("oom");
        return self.wrap(value_list, body);
    }

    pub fn entries(self: Vb, field: u32, kvs: []const [2][]const u8) []const u8 {
        var body: []const u8 = &.{};
        for (kvs) |kv| {
            const entry = std.mem.concat(self.a, u8, &.{ self.wrap(entry_key, kv[0]), self.wrap(entry_value, kv[1]) }) catch @panic("oom");
            body = std.mem.concat(self.a, u8, &.{ body, self.wrap(field, entry) }) catch @panic("oom");
        }
        return body;
    }

    pub fn obj(self: Vb, kvs: []const [2][]const u8) []const u8 {
        return self.wrap(value_struct, self.entries(1, kvs));
    }

    /// A `PointStruct.payload` (field 3) holding `kvs`.
    pub fn payload(self: Vb, kvs: []const [2][]const u8) []const u8 {
        return self.entries(3, kvs);
    }
};

/// The payloads the path tests resolve against, by point offset.
pub fn pathShapes(v: Vb) [14][]const u8 {
    return .{
        // 0: {"a": {"b": "x"}}
        v.payload(&.{.{ "a", v.obj(&.{.{ "b", v.str("x") }}) }}),
        // 1: {"a": [{"b": "x"}, {"b": "y"}]}
        v.payload(&.{.{ "a", v.list(&.{ v.obj(&.{.{ "b", v.str("x") }}), v.obj(&.{.{ "b", v.str("y") }}) }) }}),
        // 2: {"a": [{"b": "y"}, {"c": 1}]}
        v.payload(&.{.{ "a", v.list(&.{ v.obj(&.{.{ "b", v.str("y") }}), v.obj(&.{.{ "c", v.int(1) }}) }) }}),
        // 3: {"a": {"b": ["x", "z"]}}
        v.payload(&.{.{ "a", v.obj(&.{.{ "b", v.list(&.{ v.str("x"), v.str("z") }) }}) }}),
        // 4: {"a": {"b": null}}
        v.payload(&.{.{ "a", v.obj(&.{.{ "b", Vb.nul }}) }}),
        // 5: {"a": {"c": 1}}
        v.payload(&.{.{ "a", v.obj(&.{.{ "c", v.int(1) }}) }}),
        // 6: {"a": [{"b": []}, {"b": 1}]}
        v.payload(&.{.{ "a", v.list(&.{ v.obj(&.{.{ "b", v.list(&.{}) }}), v.obj(&.{.{ "b", v.int(1) }}) }) }}),
        // 7: {"a": [1, null]}
        v.payload(&.{.{ "a", v.list(&.{ v.int(1), Vb.nul }) }}),
        // 8: {"a": "x"}
        v.payload(&.{.{ "a", v.str("x") }}),
        // 9: {"o": 1}
        v.payload(&.{.{ "o", v.int(1) }}),
        // 10: {"a": [[{"b": "x"}]]}
        v.payload(&.{.{ "a", v.list(&.{v.list(&.{v.obj(&.{.{ "b", v.str("x") }})})}) }}),
        // 11: {"a": [{"b": "2024-01-02"}, {"b": 2.5}]}
        v.payload(&.{.{ "a", v.list(&.{ v.obj(&.{.{ "b", v.str("2024-01-02") }}), v.obj(&.{.{ "b", v.dbl(2.5) }}) }) }}),
        // 12: {"a.b": "x"}
        v.payload(&.{.{ "a.b", v.str("x") }}),
        // 13: {"a": {"b": {"c": 5}}}
        v.payload(&.{.{ "a", v.obj(&.{.{ "b", v.obj(&.{.{ "c", v.int(5) }}) }}) }}),
    };
}

/// `a` then `k` wildcard steps, for the tests of the step bound.
pub fn wildcardPath(comptime k: usize) [1 + 2 * k]u8 {
    var s: [1 + 2 * k]u8 = undefined;
    s[0] = 'a';
    for (0..k) |i| {
        s[1 + 2 * i] = '[';
        s[2 + 2 * i] = ']';
    }
    return s;
}

/// 2024-01-01T00:00:00Z.
pub const new_year = Instant{ .secs = 1_704_067_200, .micros = 0 };

pub const TestValue = union(enum) { s: []const u8, i: i64, list: []const TestValue, dbl: f64 };

pub fn writeValue(w: *wire.Writer, v: TestValue) !void {
    switch (v) {
        .s => |str| try w.writeStringField(value_string, str),
        .i => |n| try w.writeVarintFieldAlways(value_integer, @bitCast(n)),
        .dbl => |d| try w.writeDoubleField(value_double, d),
        .list => |items| {
            const l = try w.beginNested(value_list, 2);
            for (items) |item| {
                const e = try w.beginNested(1, 1);
                try writeValue(w, item);
                try w.endNested(e);
            }
            try w.endNested(l);
        },
    }
}

/// A payload map of the one entry `{ key: v }`, tagged as field 3.
pub fn oneEntry(buf: []u8, key: []const u8, v: TestValue) ![]const u8 {
    var w = wire.Writer.init(buf);
    const e = try w.beginNested(3, 2);
    try w.writeStringField(entry_key, key);
    const val = try w.beginNested(entry_value, 2);
    try writeValue(&w, v);
    try w.endNested(val);
    try w.endNested(e);
    return w.written();
}
