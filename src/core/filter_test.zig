const std = @import("std");
const value_mod = @import("value.zig");
const DatetimeRange = value_mod.DatetimeRange;
const Range = value_mod.Range;
const subject = @import("filter.zig");
const TextKind = subject.TextKind;
const textMatches = subject.textMatches;
const ValuesCount = subject.ValuesCount;
const Condition = subject.Condition;
const Filter = subject.Filter;
const forEachKeyElem = subject.forEachKeyElem;
const allEmptyAt = subject.allEmptyAt;

const Instant = value_mod.Instant;
const KeyElem = value_mod.KeyElem;
const pt = @import("payload_testing.zig");
const Num = pt.Num;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const entryBytes = pt.entryBytes;
const entry_key = value_mod.entry_key;
const entry_value = value_mod.entry_value;
const keywordFilter = pt.keywordFilter;
const mapBytes = pt.mapBytes;
const rangeFilter = pt.rangeFilter;
const rawEntry = pt.rawEntry;
const testBit = store_mod.testBit;
const testing = std.testing;
const value_bool = value_mod.value_bool;
const value_double = value_mod.value_double;
const value_integer = value_mod.value_integer;
const value_list = value_mod.value_list;
const value_null = value_mod.value_null;
const value_string = value_mod.value_string;
const wire = @import("../wire.zig");
const writeNum = pt.writeNum;

test "must, must_not and should evaluate against the blob with Qdrant's semantics" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var e3: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    const a = entryBytes(&e1, "a", value_string, "red");
    const n = entryBytes(&e2, "n", value_integer, 42);
    const b = entryBytes(&e3, "b", value_bool, true);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{ a, n, b }), 3);

    try testing.expect(store.matches(0, &keywordFilter("a", "red")));
    try testing.expect(!store.matches(0, &keywordFilter("a", "blue")));
    // A key the point does not carry matches nothing.
    try testing.expect(!store.matches(0, &keywordFilter("zzz", "red")));
    // Types do not coerce: the integer 42 is not the keyword "42".
    try testing.expect(!store.matches(0, &keywordFilter("n", "42")));

    var f = Filter{};
    try f.add(.must, .{ .key = "n", .match = .{ .integer = 42 } });
    try f.add(.must, .{ .key = "b", .match = .{ .boolean = true } });
    try testing.expect(store.matches(0, &f));
    try f.add(.must_not, .{ .key = "a", .match = .{ .keyword = "red" } });
    try testing.expect(!store.matches(0, &f));

    // `should`: at least one when any is given.
    var s = Filter{};
    try s.add(.should, .{ .key = "a", .match = .{ .keyword = "blue" } });
    try testing.expect(!store.matches(0, &s));
    try s.add(.should, .{ .key = "a", .match = .{ .keyword = "red" } });
    try testing.expect(store.matches(0, &s));

    // `must_not` alone on an absent key holds; an empty filter admits all.
    var mn = Filter{};
    try mn.add(.must_not, .{ .key = "zzz", .match = .{ .keyword = "x" } });
    try testing.expect(store.matches(0, &mn));
    try testing.expect(store.matches(1, &Filter{}));
    try testing.expect(!store.matches(1, &keywordFilter("a", "red")));
}

test "match_any over a RepeatedStrings and a list-valued field" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    // `{ tags: ["x", "y"] }`: a ListValue of two string Values.
    var ebuf: [128]u8 = undefined;
    var w = wire.Writer.init(&ebuf);
    try w.writeStringField(entry_key, "tags");
    const val = try w.beginNested(entry_value, 2);
    const list = try w.beginNested(value_list, 2);
    for ([_][]const u8{ "x", "y" }) |s| {
        const v = try w.beginNested(1, 2);
        try w.writeStringField(value_string, s);
        try w.endNested(v);
    }
    try w.endNested(list);
    try w.endNested(val);
    var m: [256]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{w.written()}), 3);

    try testing.expect(store.matches(0, &keywordFilter("tags", "y")));
    try testing.expect(!store.matches(0, &keywordFilter("tags", "z")));

    // `RepeatedStrings { strings = ["q", "x"] }`.
    var rs: [32]u8 = undefined;
    var rw = wire.Writer.init(&rs);
    try rw.writeStringField(1, "q");
    try rw.writeStringField(1, "x");
    var f = Filter{};
    try f.add(.must, .{ .key = "tags", .match = .{ .keywords = rw.written() } });
    try testing.expect(store.matches(0, &f));

    // And the index sees both list elements.
    try store.createIndex(testing.allocator, "tags", .keyword, 1);
    var bits: [1]u64 = undefined;
    const sel = store.select(&keywordFilter("tags", "x"), &bits, 1).?;
    try testing.expectEqual(@as(usize, 1), sel.count);
    try testing.expect(testBit(&bits, 0));
    try testing.expectEqual(@as(usize, 1), store.select(&f, &bits, 1).?.count);
}

test "group keys: strings and integers each a key, a list's elements each one, the rest not" {
    // `{ g: ["x", 7, -3, null, 1.5, ["n"]] }` and `{ e: [] }`.
    var ebuf: [256]u8 = undefined;
    var w = wire.Writer.init(&ebuf);
    try w.writeStringField(entry_key, "g");
    const val = try w.beginNested(entry_value, 2);
    const list = try w.beginNested(value_list, 2);
    {
        const v = try w.beginNested(1, 1);
        try w.writeStringField(value_string, "x");
        try w.endNested(v);
    }
    for ([_]i64{ 7, -3 }) |n| {
        const v = try w.beginNested(1, 1);
        try w.writeVarintFieldAlways(value_integer, @bitCast(n));
        try w.endNested(v);
    }
    {
        const v = try w.beginNested(1, 1);
        try w.writeVarintFieldAlways(value_null, 0);
        try w.endNested(v);
    }
    {
        const v = try w.beginNested(1, 1);
        try w.writeDoubleField(value_double, 1.5);
        try w.endNested(v);
    }
    {
        const v = try w.beginNested(1, 1);
        const inner = try w.beginNested(value_list, 1);
        const iv = try w.beginNested(1, 1);
        try w.writeStringField(value_string, "n");
        try w.endNested(iv);
        try w.endNested(inner);
        try w.endNested(v);
    }
    try w.endNested(list);
    try w.endNested(val);
    const g = w.written();
    var ebuf2: [32]u8 = undefined;
    var w2 = wire.Writer.init(&ebuf2);
    try w2.writeStringField(entry_key, "e");
    const val2 = try w2.beginNested(entry_value, 1);
    const empty = try w2.beginNested(value_list, 1);
    try w2.endNested(empty);
    try w2.endNested(val2);
    var m: [512]u8 = undefined;
    var store = try Store.init(testing.allocator, 2);
    defer store.deinit(testing.allocator);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{ g, w2.written() }), 3);
    const blob = store.get(0);

    const Collect = struct {
        got: [8]KeyElem = @splat(.null),
        n: usize = 0,
        pub fn elem(self: *@This(), e: KeyElem) bool {
            self.got[self.n] = e;
            self.n += 1;
            return false;
        }
    };
    var c = Collect{};
    try testing.expect(!forEachKeyElem(blob, .{ .key = "g", .match = .all_empty }, &.{}, &c));
    try testing.expectEqual(@as(usize, 6), c.n);
    try testing.expectEqualStrings("x", c.got[0].string);
    try testing.expectEqual(@as(i64, 7), c.got[1].integer);
    try testing.expectEqual(@as(i64, -3), c.got[2].integer);
    try testing.expect(c.got[3] == .null);
    try testing.expect(c.got[4] == .other);
    try testing.expect(c.got[5] == .other);

    // An empty list and an absent key are empty; a list with elements is not.
    try testing.expect(!allEmptyAt(blob, .{ .key = "g", .match = .all_empty }, &.{}));
    try testing.expect(allEmptyAt(blob, .{ .key = "e", .match = .all_empty }, &.{}));
    try testing.expect(allEmptyAt(blob, .{ .key = "zzz", .match = .all_empty }, &.{}));
}

test "a full-text match: every token, any token, or the phrase in order, as Qdrant's word tokenizer reads them" {
    const doc = "The quick, brown Fox jumps over the lazy dog.";
    const Case = struct { q: []const u8, kind: TextKind, want: bool };
    for ([_]Case{
        // Lowercased, punctuation split away, order free.
        .{ .q = "fox QUICK", .kind = .all, .want = true },
        .{ .q = "fox cat", .kind = .all, .want = false },
        .{ .q = "fox cat", .kind = .any, .want = true },
        .{ .q = "cat bird", .kind = .any, .want = false },
        // A phrase is consecutive and in order.
        .{ .q = "brown fox", .kind = .phrase, .want = true },
        .{ .q = "fox brown", .kind = .phrase, .want = false },
        .{ .q = "quick fox", .kind = .phrase, .want = false },
        .{ .q = "lazy dog", .kind = .phrase, .want = true },
        // A query with no token matches nothing, whatever the kind.
        .{ .q = " ,. ", .kind = .all, .want = false },
        .{ .q = "", .kind = .any, .want = false },
        .{ .q = "", .kind = .phrase, .want = false },
    }) |c| {
        try testing.expectEqual(c.want, textMatches(doc, .{ .query = c.q, .kind = c.kind }));
    }
    // A repeated token: the phrase restarts inside a run of it.
    try testing.expect(textMatches("a a a b", .{ .query = "a a b", .kind = .phrase }));
    try testing.expect(!textMatches("a b a b", .{ .query = "a a b", .kind = .phrase }));
    // The `code` tokenizer's joined identifiers are next to no other token.
    for ([_][]const u8{ "http server id", "getusername", "httpserverid" }) |q| {
        try testing.expect(textMatches("httpServer_id getUserName", .{ .query = q, .kind = .phrase, .opts = .{ .kind = .code } }));
    }
    try testing.expect(!textMatches("httpServer_id getUserName", .{ .query = "httpserverid getusername", .kind = .phrase, .opts = .{ .kind = .code } }));
    try testing.expect(!textMatches("httpServer_id getUserName", .{ .query = "name httpserver", .kind = .phrase, .opts = .{ .kind = .code } }));
    // Without lowercase the case must agree.
    try testing.expect(!textMatches(doc, .{ .query = "fox", .kind = .all, .opts = .{ .lowercase = false } }));
    try testing.expect(textMatches(doc, .{ .query = "Fox", .kind = .all, .opts = .{ .lowercase = false } }));
}

test "a range matches double and integer payloads, any list element, never a missing field" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [128]u8 = undefined;
    var m: [256]u8 = undefined;
    // 0: double 0.5; 1: integer 3; 2: [string, 10, 0.25]; 3: string "4";
    // 4: no `x`; 5: NaN; 6: bool.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e1, "x", value_double, 0.5)}), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e1, "x", value_integer, 3)}), 3);
    {
        var w = wire.Writer.init(&e2);
        try w.writeStringField(entry_key, "x");
        const val = try w.beginNested(entry_value, 2);
        const list = try w.beginNested(value_list, 2);
        const s = try w.beginNested(1, 2);
        try w.writeStringField(value_string, "7");
        try w.endNested(s);
        for ([_]Num{ .{ .int = 10 }, .{ .dbl = 0.25 } }) |n| {
            const v = try w.beginNested(1, 2);
            writeNum(&w, n);
            try w.endNested(v);
        }
        try w.endNested(list);
        try w.endNested(val);
        try store.set(testing.allocator, 2, mapBytes(&m, &.{w.written()}), 3);
    }
    try store.set(testing.allocator, 3, mapBytes(&m, &.{entryBytes(&e1, "x", value_string, "4")}), 3);
    try store.set(testing.allocator, 4, mapBytes(&m, &.{entryBytes(&e1, "y", value_double, 0.5)}), 3);
    try store.set(testing.allocator, 5, mapBytes(&m, &.{entryBytes(&e1, "x", value_double, std.math.nan(f64))}), 3);
    try store.set(testing.allocator, 6, mapBytes(&m, &.{entryBytes(&e1, "x", value_bool, true)}), 3);

    const Case = struct { r: Range, want: [7]bool };
    const cases = [_]Case{
        // Below 1: the double, and the list's 0.25.
        .{ .r = Range.fromBounds(1, null, null, null), .want = .{ true, false, true, false, false, false, false } },
        // At least 3: the integer, and the list's 10.
        .{ .r = Range.fromBounds(null, null, 3, null), .want = .{ false, true, true, false, false, false, false } },
        .{ .r = Range.fromBounds(null, 3, null, null), .want = .{ false, false, true, false, false, false, false } },
        // `(0.5, 3]`: an integer compared as f64, the double's bound excluded.
        .{ .r = Range.fromBounds(null, 0.5, null, 3), .want = .{ false, true, false, false, false, false, false } },
        // No bounds: every numeric value; a string, a bool, NaN and a missing
        // field are not numbers.
        .{ .r = .{}, .want = .{ true, true, true, false, false, false, false } },
    };
    for (cases) |cs| {
        for (cs.want, 0..) |want, off| {
            try testing.expectEqual(want, store.matches(@intCast(off), &rangeFilter("x", cs.r)));
        }
    }
    // must_not on a range holds for the missing field and the NaN; should
    // ORs a range with a keyword match.
    var mn = Filter{};
    try mn.add(.must_not, .{ .key = "x", .match = .{ .range = .{} } });
    for ([_]bool{ false, false, false, true, true, true, true }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &mn));
    }
    var sh = Filter{};
    try sh.add(.should, .{ .key = "x", .match = .{ .range = Range.fromBounds(null, 5, null, null) } });
    try sh.add(.should, .{ .key = "x", .match = .{ .keyword = "4" } });
    for ([_]bool{ false, false, true, true, false, false, false }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &sh));
    }
    // A FieldCondition with both a match and a range admits either.
    var both = Filter{};
    try both.add(.must, .{ .key = "x", .match = .{ .keyword = "4" }, .or_match = .{ .range = Range.fromBounds(null, null, null, 0.5) } });
    for ([_]bool{ true, false, true, true, false, false, false }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &both));
    }
}

/// Encoded `Value`s, by hand: `null_value = 1` (varint), `integer_value =
/// 3`, `string_value = 4`, `struct_value = 6`, `list_value = 7`, a list's
/// elements at `ListValue.values = 1`.
const shape_values = [_][]const u8{
    "\x08\x00", // null
    "", // no kind set: null to Qdrant
    "\x3a\x00", // []
    "\x3a\x04\x0a\x02\x08\x00", // [null]
    "\x3a\x08\x0a\x02\x18\x01\x0a\x02\x08\x00", // [1, null]
    "\x3a\x08\x0a\x02\x18\x01\x0a\x02\x18\x02", // [1, 2]
    "\x22\x01s", // "s"
    "\x32\x09\x0a\x07\x0a\x01b\x12\x02\x08\x00", // {"b": null}
    "\x18\x00", // 0
    "\x3a\x04\x0a\x02\x3a\x00", // [[]]
    "\x3a\x02\x0a\x00", // [<no kind>]
};

/// A store whose point `i < shape_values.len` holds `t` = `shape_values[i]`
/// beside an unrelated key; the next point has only the unrelated key, and
/// the one after it no payload at all.
fn shapeStore() !Store {
    var store = try Store.init(testing.allocator, 16);
    errdefer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    const other = entryBytes(&e2, "o", value_integer, 1);
    for (shape_values, 0..) |v, i| {
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{ rawEntry(&e1, "t", v), other }), 3);
    }
    try store.set(testing.allocator, shape_values.len, mapBytes(&m, &.{other}), 3);
    return store;
}

fn expectAdmits(store: *const Store, clause: Filter.Clause, c: Condition, want: [shape_values.len + 2]bool) !void {
    var f = Filter{};
    try f.add(clause, c);
    for (want, 0..) |w, off| {
        testing.expectEqual(w, store.matches(@intCast(off), &f)) catch |e| {
            std.log.warn("point {d}", .{off});
            return e;
        };
    }
}

test "is_empty, is_null and values_count read a value as Qdrant's checks do, a missing field included" {
    var store = try shapeStore();
    defer store.deinit(testing.allocator);
    const T = true;
    const F = false;
    // Columns: null, no kind, [], [null], [1, null], [1, 2], "s", {"b": null},
    // 0, [[]], [<no kind>], `t` missing, no payload.
    //
    // `check_is_empty`: null or an empty list; missing is empty (`check_empty`
    // returns `is_empty`). `[null]` has an element, so it is not.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_empty = true } }, .{ T, T, T, F, F, F, F, F, F, F, F, T, T });
    // `is_empty: false` is the complement on a present field, and false on a
    // missing one.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_empty = false } }, .{ F, F, F, T, T, T, T, T, T, T, T, F, F });
    // `check_is_null`: null, or a list holding a null; a struct holding one
    // is an object, and a missing field is not null.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_null = true } }, .{ T, T, F, T, T, F, F, F, F, F, T, F, F });
    // `is_null: false` on a missing field holds (`check_empty` returns
    // `!is_null`).
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_null = false } }, .{ F, F, T, F, F, T, T, T, T, T, F, T, T });
    // Counts: 0, 0, 0, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = ValuesCount.fromBounds(1, null, null, null) } }, .{ T, T, T, F, F, F, F, F, F, F, F, T, T });
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 2, null) } }, .{ F, F, F, F, T, T, F, F, F, F, F, F, F });
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = ValuesCount.fromBounds(null, 0, null, 1) } }, .{ F, F, F, T, F, F, T, T, T, T, T, F, F });
    // No bounds: every count, so every point.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = .{} } }, .{ T, T, T, T, T, T, T, T, T, T, T, T, T });
    // must_not negates per point, missing field and absent payload alike.
    try expectAdmits(&store, .must_not, .{ .key = "t", .match = .{ .is_empty = true } }, .{ F, F, F, T, T, T, T, T, T, T, T, F, F });
    try expectAdmits(&store, .must_not, .{ .key = "t", .match = .{ .is_null = true } }, .{ F, F, T, F, F, T, T, T, T, T, F, T, T });
    // should ORs a shape condition with a value match.
    var sh = Filter{};
    try sh.add(.should, .{ .key = "t", .match = .{ .is_null = true } });
    try sh.add(.should, .{ .key = "t", .match = .{ .keyword = "s" } });
    for ([_]bool{ T, T, F, T, T, F, T, F, F, F, T, F, F }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &sh));
    }
}

test "values_count folds its bounds, the u64 ends included" {
    const max = std.math.maxInt(u64);
    try testing.expect(!ValuesCount.fromBounds(null, 2, null, null).contains(2));
    try testing.expect(ValuesCount.fromBounds(null, 2, null, null).contains(3));
    try testing.expect(ValuesCount.fromBounds(null, null, 2, null).contains(2));
    try testing.expect(!ValuesCount.fromBounds(2, null, null, null).contains(2));
    try testing.expect(ValuesCount.fromBounds(null, null, null, 2).contains(2));
    try testing.expect(!ValuesCount.fromBounds(null, null, null, 2).contains(3));
    // `lt: 0` admits nothing, `gt: max` nothing, `lte: max` everything.
    try testing.expect(!ValuesCount.fromBounds(0, null, null, null).contains(0));
    try testing.expect(!ValuesCount.fromBounds(null, max, null, null).contains(max));
    try testing.expect(ValuesCount.fromBounds(null, null, null, max).contains(max));
    // The strictest of each side.
    const both = ValuesCount.fromBounds(5, 1, 0, 9);
    try testing.expect(!both.contains(1) and both.contains(2) and both.contains(4) and !both.contains(5));
}

test "a datetime range matches parsed strings and any list element, never a number or a missing field" {
    var store = try Store.init(testing.allocator, 16);
    defer store.deinit(testing.allocator);
    var e1: [128]u8 = undefined;
    var m: [256]u8 = undefined;
    const strs = [_][]const u8{
        "2024-01-01T00:00:00Z",
        "2024-01-01T01:00:00+01:00", // the same instant
        "2024-01-01", // the same instant
        "", // replaced by a list below
        "not a date",
        "", // an integer below
        "", // missing below
        "2023-12-31T23:59:59.9999999Z",
    };
    for (strs, 0..) |s, i| {
        const entry = switch (i) {
            // ["garbage", "2024-06-01T12:00:00.500000Z"]
            3 => rawEntry(&e1, "d", "\x3a\x2a\x0a\x09\x22\x07garbage\x0a\x1d\x22\x1b2024-06-01T12:00:00.500000Z"),
            5 => entryBytes(&e1, "d", value_integer, 1_704_067_200),
            6 => entryBytes(&e1, "x", value_string, "2024-01-01"),
            else => entryBytes(&e1, "d", value_string, s),
        };
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entry}), 3);
    }
    const midnight = Instant{ .secs = 1_704_067_200, .micros = 0 };
    const last_micro = Instant{ .secs = 1_704_067_199, .micros = 999_999 };
    const Case = struct { clause: Filter.Clause, r: DatetimeRange, want: [8]bool };
    const cases = [_]Case{
        .{ .clause = .must, .r = DatetimeRange.fromBounds(null, null, midnight, null), .want = .{ true, true, true, true, false, false, false, false } },
        .{ .clause = .must, .r = DatetimeRange.fromBounds(null, midnight, null, null), .want = .{ false, false, false, true, false, false, false, false } },
        .{ .clause = .must, .r = DatetimeRange.fromBounds(midnight, null, null, null), .want = .{ false, false, false, false, false, false, false, true } },
        // The payload's seventh fraction digit is truncated: it equals the
        // bound, which `lt` excludes and `lte` admits.
        .{ .clause = .must, .r = DatetimeRange.fromBounds(last_micro, null, null, null), .want = .{ false, false, false, false, false, false, false, false } },
        .{ .clause = .must, .r = DatetimeRange.fromBounds(null, null, null, last_micro), .want = .{ false, false, false, false, false, false, false, true } },
        // No bounds: every value that parses.
        .{ .clause = .must, .r = .{}, .want = .{ true, true, true, true, false, false, false, true } },
        // must_not: the rest, the unparsable, the number and the missing.
        .{ .clause = .must_not, .r = DatetimeRange.fromBounds(null, null, midnight, null), .want = .{ false, false, false, false, true, true, true, true } },
    };
    for (cases) |cs| {
        var f = Filter{};
        try f.add(cs.clause, .{ .key = "d", .match = .{ .datetime = cs.r } });
        for (cs.want, 0..) |want, off| {
            try testing.expectEqual(want, store.matches(@intCast(off), &f));
        }
    }
    // A match ORed with a datetime range, as one FieldCondition.
    var mo = Filter{};
    try mo.add(.must, .{ .key = "d", .match = .{ .keyword = "not a date" }, .or_match = .{ .datetime = DatetimeRange.fromBounds(null, midnight, null, null) } });
    for ([_]bool{ false, false, false, true, true, false, false, false }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &mo));
    }
    // No index answers a datetime or a shape condition, even on an indexed
    // field: the blobs decide.
    try store.createIndex(testing.allocator, "d", .keyword, 8);
    var bits: [1]u64 = undefined;
    var sel = Filter{};
    try sel.add(.must, .{ .key = "d", .match = .{ .datetime = .{} } });
    try testing.expect(store.select(&sel, &bits, 8) == null);
    var se = Filter{};
    try se.add(.must, .{ .key = "d", .match = .{ .is_empty = false } });
    try testing.expect(store.select(&se, &bits, 8) == null);
}

test "prefix and except matches distinguish case, missing fields and excluded values" {
    var store = try Store.init(testing.allocator, 2);
    defer store.deinit(testing.allocator);
    var e: [64]u8 = undefined;
    var m: [128]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "Red")}), 3);
    var f = keywordFilter("a", "");
    f.must[0].match = .{ .prefix = "Re" };
    try testing.expect(store.matches(0, &f));
    f.must[0].match = .{ .prefix = "re" };
    try testing.expect(!store.matches(0, &f));
    f.must[0].match = .{ .except_keywords = "\x0a\x03Red" };
    try testing.expect(!store.matches(0, &f));
    f.must[0].match = .{ .except_keywords = "\x0a\x03red" };
    try testing.expect(store.matches(0, &f));
    try testing.expect(!store.matches(1, &f));
}

test "except admits any element that is not null nor excepted, a list in a list included" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 1);
    defer store.deinit(testing.allocator);
    const red = v.str("red");
    for ([_]struct { []const u8, bool }{
        .{ v.list(&.{v.list(&.{red})}), true },
        .{ v.list(&.{ red, pt.Vb.nul }), false },
        .{ v.list(&.{ red, v.dbl(1) }), true },
        .{ v.list(&.{}), false },
        .{ v.obj(&.{}), true },
    }) |case| {
        try store.set(testing.allocator, 0, v.payload(&.{.{ "a", case[0] }}), 3);
        var f = keywordFilter("a", "");
        f.must[0].match = .{ .except_keywords = "\x0a\x03red" };
        try testing.expectEqual(case[1], store.matches(0, &f));
    }
}

test "slices partition numeric and UUID point IDs" {
    for ([_]@import("ids.zig").ExternalId{ .{ .num = 0 }, .{ .num = 47 }, .{ .uuid = 0x5c4704cd90984c78a401ac7d3f26735f } }) |id| {
        var count: usize = 0;
        for (0..7) |i| {
            const slice = subject.Slice{ .total = 7, .index = @intCast(i) };
            if (slice.contains(id)) count += 1;
        }
        try testing.expectEqual(1, count);
    }
}
