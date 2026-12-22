const std = @import("std");
const wire = @import("../wire.zig");
const subject = @import("value.zig");
const value_double = subject.value_double;
const value_integer = subject.value_integer;
const value_string = subject.value_string;
const value_bool = subject.value_bool;
const value_list = subject.value_list;
const entry_key = subject.entry_key;
const entry_value = subject.entry_value;
const Range = subject.Range;
const Instant = subject.Instant;
const daysFromCivil = subject.daysFromCivil;
const timestamp_min_secs = subject.timestamp_min_secs;
const timestamp_max_secs = subject.timestamp_max_secs;
const instantFromTimestamp = subject.instantFromTimestamp;
const parseDatetime = subject.parseDatetime;
const valueNumber = subject.valueNumber;

const filter_mod = @import("filter.zig");
const FlatFilter = filter_mod.FlatFilter;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const pt = @import("payload_testing.zig");
const keywordFilter = pt.keywordFilter;
const mapBytes = pt.mapBytes;
const rangeFilter = pt.rangeFilter;
const rawEntry = pt.rawEntry;
const testing = std.testing;
const value_mod = @import("value.zig");

test "a range folds its bounds into Qdrant's OrderedFloat order" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    // Inclusive and exclusive ends.
    const gt = Range.fromBounds(null, 1, null, null);
    try testing.expect(!gt.contains(1));
    try testing.expect(gt.contains(1.0000001));
    const gte = Range.fromBounds(null, null, 1, null);
    try testing.expect(gte.contains(1));
    try testing.expect(!gte.contains(0.999));
    const lt = Range.fromBounds(2, null, null, null);
    try testing.expect(!lt.contains(2));
    try testing.expect(lt.contains(1.999));
    const lte = Range.fromBounds(null, null, null, 2);
    try testing.expect(lte.contains(2));
    try testing.expect(!lte.contains(2.001));
    // Combined: the strictest of each side holds, whichever order they came.
    const both = Range.fromBounds(5, 1, 1, 6);
    try testing.expect(!both.contains(1));
    try testing.expect(both.contains(4.5));
    try testing.expect(!both.contains(5));
    const looser_strict = Range.fromBounds(null, 0, 1, null);
    try testing.expect(looser_strict.contains(1));
    // An empty interval admits nothing.
    try testing.expect(!Range.fromBounds(1, 2, null, null).contains(1.5));
    // No bounds: every number, infinities included, as `check_range` with
    // every bound `None`.
    const all = Range{};
    try testing.expect(all.contains(-inf));
    try testing.expect(all.contains(inf));
    try testing.expect(all.contains(0));
    // A NaN value never matches; a NaN bound is OrderedFloat's maximum.
    try testing.expect(!all.contains(nan));
    try testing.expect(Range.fromBounds(nan, null, null, null).contains(1e300));
    try testing.expect(!Range.fromBounds(null, nan, null, null).contains(inf));
    try testing.expect(!Range.fromBounds(null, null, nan, null).contains(inf));
    // `-0.0 == 0.0`.
    try testing.expect(!Range.fromBounds(null, 0.0, null, null).contains(-0.0));
    try testing.expect(Range.fromBounds(null, null, -0.0, null).contains(0.0));
}

test "a datetime string parses to Qdrant's instant in the forms it accepts, and to null otherwise" {
    try testing.expectEqual(@as(i64, 0), daysFromCivil(1970, 1, 1));
    try testing.expectEqual(@as(i64, -1), daysFromCivil(1969, 12, 31));
    try testing.expectEqual(@as(i64, 11017), daysFromCivil(2000, 3, 1));
    const midnight: i64 = 1_704_067_200; // 2024-01-01T00:00:00Z
    const Case = struct { s: []const u8, want: ?Instant };
    const at = struct {
        fn f(secs: i64, micros: u32) ?Instant {
            return .{ .secs = secs, .micros = micros };
        }
    }.f;
    const cases = [_]Case{
        // The naive forms are UTC.
        .{ .s = "2024-01-01", .want = at(midnight, 0) },
        .{ .s = "2024-01-01T10:20", .want = at(midnight + 37_200, 0) },
        .{ .s = "2024-01-01 10:20", .want = at(midnight + 37_200, 0) },
        .{ .s = "2024-01-01T10:20:30", .want = at(midnight + 37_230, 0) },
        .{ .s = "2024-01-01 10:20:30.5", .want = at(midnight + 37_230, 500_000) },
        // Fraction digits past six are truncated, not rounded.
        .{ .s = "2024-01-01T10:20:30.1234567", .want = at(midnight + 37_230, 123_456) },
        .{ .s = "2024-01-01T10:20:30.9999999999Z", .want = at(midnight + 37_230, 999_999) },
        // Offsets: the instant is UTC.
        .{ .s = "2024-01-01T10:20:30Z", .want = at(midnight + 37_230, 0) },
        .{ .s = "2024-01-01t10:20:30z", .want = at(midnight + 37_230, 0) },
        .{ .s = "2024-01-01T01:00:00+01:00", .want = at(midnight, 0) },
        .{ .s = "2023-12-31 22:30:00-0130", .want = at(midnight, 0) },
        .{ .s = "2024-01-01T05:00:00+05", .want = at(midnight, 0) },
        .{ .s = "2024-01-01t01:00:00+0100", .want = at(midnight, 0) },
        .{ .s = "2024-01-01T00:00:00+23:59", .want = at(midnight - 86_340, 0) },
        // A leap second sorts after :59.999999 and before the next minute.
        .{ .s = "2016-12-31T23:59:60Z", .want = at(1_483_228_799, 1_000_000) },
        .{ .s = "2016-12-31 23:59:60.25", .want = at(1_483_228_799, 1_250_000) },
        // Calendar checks.
        .{ .s = "2024-02-29", .want = at(daysFromCivil(2024, 2, 29) * 86_400, 0) },
        .{ .s = "2000-02-29", .want = at(daysFromCivil(2000, 2, 29) * 86_400, 0) },
        .{ .s = "2023-02-29", .want = null },
        .{ .s = "1900-02-29", .want = null },
        .{ .s = "2024-04-31", .want = null },
        .{ .s = "2024-13-01", .want = null },
        .{ .s = "2024-00-10", .want = null },
        .{ .s = "2024-01-01T24:00:00", .want = null },
        .{ .s = "2024-01-01T10:60", .want = null },
        .{ .s = "2024-01-01T10:20:61", .want = null },
        // Not forms Qdrant accepts: an offset without seconds, a naive time
        // with a lowercase `t`, `+HH` after a lowercase `t`, an empty
        // fraction, an offset of a day or more, trailing bytes.
        .{ .s = "2024-01-01T10:20Z", .want = null },
        .{ .s = "2024-01-01t10:20:30", .want = null },
        .{ .s = "2024-01-01t10:20:30+01", .want = null },
        .{ .s = "2024-01-01T10:20:30.", .want = null },
        .{ .s = "2024-01-01T10:20:30+24:00", .want = null },
        .{ .s = "2024-01-01T10:20:30+01:60", .want = null },
        .{ .s = "2024-01-01T10:20:30+1", .want = null },
        .{ .s = "2024-01-01T10:20:30Zx", .want = null },
        .{ .s = "2024-01-01x", .want = null },
        // Forms chrono takes that this does not (doc comment): never a match.
        .{ .s = "2024-01-01T10:20:30 Z", .want = null },
        .{ .s = "2024-01-01T10:20:30UTC", .want = null },
        .{ .s = " 2024-01-01", .want = null },
        .{ .s = "+12024-01-01", .want = null },
        .{ .s = "keyword", .want = null },
        .{ .s = "", .want = null },
    };
    for (cases) |c| {
        const got = parseDatetime(c.s);
        testing.expectEqual(c.want, got) catch |e| {
            std.debug.print("parsing \"{s}\"\n", .{c.s});
            return e;
        };
    }
}

test "a Timestamp bound is read as Qdrant reads it: microseconds, leap seconds, chrono's range" {
    try testing.expectEqual(Instant{ .secs = 10, .micros = 123_456 }, instantFromTimestamp(10, 123_456_789).?);
    // A negative `nanos` is 0.
    try testing.expectEqual(Instant{ .secs = 10, .micros = 0 }, instantFromTimestamp(10, -5).?);
    // A leap second only on second 59, and below two seconds.
    try testing.expectEqual(Instant{ .secs = 59, .micros = 1_500_000 }, instantFromTimestamp(59, 1_500_000_000).?);
    try testing.expectEqual(Instant{ .secs = -1, .micros = 1_000_000 }, instantFromTimestamp(-1, 1_000_000_000).?);
    try testing.expect(instantFromTimestamp(58, 1_000_000_000) == null);
    try testing.expect(instantFromTimestamp(59, 2_000_000_000) == null);
    // `NaiveDate::MIN` is -262143-01-01 (chrono's own serde test).
    try testing.expect(instantFromTimestamp(timestamp_min_secs, 0) != null);
    try testing.expect(instantFromTimestamp(timestamp_min_secs - 1, 0) == null);
    try testing.expect(instantFromTimestamp(timestamp_max_secs, 0) != null);
    try testing.expect(instantFromTimestamp(timestamp_max_secs + 1, 0) == null);
    try testing.expectEqual(@as(i64, 86_399), @mod(timestamp_max_secs, 86_400));
}

test "a double under the wrong wire type makes the value malformed for every reader" {
    // Qdrant's decoder refuses `double_value` under any wire type but fixed64
    // (prost `check_wire_type`), so the whole `Value` is malformed: no number,
    // no match on any arm, and an indexed field refuses it.
    var store = try Store.init(testing.allocator, 2);
    defer store.deinit(testing.allocator);
    var vb: [32]u8 = undefined;
    var vw = wire.Writer.init(&vb);
    try vw.tag(value_double, .varint);
    try vw.varint(3);
    try vw.writeStringField(value_string, "a");
    const value = vw.written();
    try testing.expectEqual(@as(?f64, null), valueNumber(value));
    var e: [64]u8 = undefined;
    var ew = wire.Writer.init(&e);
    try ew.writeStringField(entry_key, "x");
    try ew.tag(entry_value, .length_delimited);
    try ew.varint(value.len);
    try ew.raw(value);
    var m: [128]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{ew.written()}), 3);
    try testing.expect(!store.matches(0, &rangeFilter("x", .{})));
    try testing.expect(!store.matches(0, &keywordFilter("x", "a")));
    try store.createIndex(testing.allocator, "y", .float, 1);
    var e2: [64]u8 = undefined;
    var ew2 = wire.Writer.init(&e2);
    try ew2.writeStringField(entry_key, "y");
    try ew2.tag(entry_value, .length_delimited);
    try ew2.varint(value.len);
    try ew2.raw(value);
    try testing.expectError(error.InvalidWireType, store.set(testing.allocator, 1, mapBytes(&m, &.{ew2.written()}), 3));
}

test "an integer, string or bool under the wrong wire type makes the value malformed for every reader" {
    // prost refuses each the way it refuses a double (`check_wire_type`):
    // no number, no key, no match on any arm, and an indexed field refuses it.
    const Case = struct { field: u32, wt: wire.WireType };
    const cases = [_]Case{
        .{ .field = value_integer, .wt = .length_delimited },
        .{ .field = value_string, .wt = .varint },
        .{ .field = value_bool, .wt = .fixed64 },
    };
    for (cases) |cs| {
        var vb: [32]u8 = undefined;
        var vw = wire.Writer.init(&vb);
        try vw.tag(cs.field, cs.wt);
        switch (cs.wt) {
            .varint => try vw.varint(7),
            .fixed64 => try vw.fixed64(7),
            else => try vw.writeStringField(1, "a"),
        }
        try vw.writeStringField(value_string, "a");
        const value = vw.written();
        try testing.expectEqual(@as(?f64, null), valueNumber(value));
        try testing.expect(value_mod.keyElem(value) == .other);
        try testing.expect(value_mod.valueShape(value) == null);

        var store = try Store.init(testing.allocator, 2);
        defer store.deinit(testing.allocator);
        var m: [128]u8 = undefined;
        var e: [64]u8 = undefined;
        try store.set(testing.allocator, 0, mapBytes(&m, &.{rawEntry(&e, "x", value)}), 3);
        try testing.expect(!store.matches(0, &keywordFilter("x", "a")));
        var bf = FlatFilter{};
        try bf.add(.must, .{ .key = "x", .match = .{ .boolean = true } });
        try testing.expect(!store.matches(0, &bf));
        try store.createIndex(testing.allocator, "y", .keyword, 1);
        try testing.expectError(error.InvalidWireType, store.set(testing.allocator, 1, mapBytes(&m, &.{rawEntry(&e, "y", value)}), 3));
    }
}

test "a value setting its oneof twice is its last member for every reader, as prost keeps it" {
    // `string_value: "a"` then `integer_value: 5`: an integer, and only one.
    var vb: [32]u8 = undefined;
    var vw = wire.Writer.init(&vb);
    try vw.writeStringField(value_string, "a");
    try vw.writeVarintFieldAlways(value_integer, 5);
    const value = vw.written();
    try testing.expectEqual(@as(?f64, 5), valueNumber(value));
    try testing.expectEqual(@as(i64, 5), value_mod.keyElem(value).integer);

    var store = try Store.init(testing.allocator, 2);
    defer store.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{rawEntry(&e, "x", value)}), 3);
    try testing.expect(!store.matches(0, &keywordFilter("x", "a")));
    var inf = FlatFilter{};
    try inf.add(.must, .{ .key = "x", .match = .{ .integer = 5 } });
    try testing.expect(store.matches(0, &inf));

    // An index holds the integer alone.
    try store.createIndex(testing.allocator, "y", .keyword, 1);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{rawEntry(&e, "y", value)}), 3);
    try testing.expectEqual(@as(usize, 0), store.field("y").?.index.keyword.count());

    // A list then a string: the string, not the list's elements.
    var lb: [64]u8 = undefined;
    var lw = wire.Writer.init(&lb);
    const list = try lw.beginNested(value_list, 1);
    const el = try lw.beginNested(1, 1);
    try lw.writeStringField(value_string, "b");
    try lw.endNested(el);
    try lw.endNested(list);
    try lw.writeStringField(value_string, "c");
    const lv = lw.written();
    try store.set(testing.allocator, 0, mapBytes(&m, &.{rawEntry(&e, "x", lv)}), 3);
    try testing.expect(!store.matches(0, &keywordFilter("x", "b")));
    try testing.expect(store.matches(0, &keywordFilter("x", "c")));
    try testing.expectEqual(@as(usize, 1), value_mod.valueShape(lv).?.count);
}
