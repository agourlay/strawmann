//! §3: "**Payload**: opaque, append-only blob per point, phase 2." And M7's
//! keyword index, which is what turns W12 from a row this engine declines into
//! a filtered-search row.
//!
//! ## What is stored
//!
//! The map entries of `PointStruct.payload` (`map<string, Value>`, field 3),
//! **as they arrived on the wire**, framed one after another as
//! `[varint len][entry bytes]`. An entry is a protobuf map entry — a nested
//! message with `key = 1` (string) and `value = 2` (`qdrant.Value`) — and the
//! response messages carry the same map under a different field number
//! (`ScoredPoint.payload = 2`, `RetrievedPoint.payload = 2`), so `with_payload`
//! is a re-tag and a copy, never a decode and re-encode. Opaque, as §3 says:
//! nothing here knows what a `Value` *means* beyond the two kinds a filter can
//! ask about.
//!
//! ## Where it lives
//!
//! An append-only chunk arena. Chunks are allocated as they fill and never
//! moved, so a reader holding a slice into one is safe for as long as the
//! store exists; a point's slot is a single `u64` — chunk-relative offset and
//! length packed — published with release ordering *after* the bytes are
//! written, so a reader that can see the slot can see the blob. Overwriting a
//! point's payload appends a new blob and repoints the slot; the old bytes are
//! garbage until the store is freed, which is §3's "no compaction" applied to
//! payloads. The write side runs under `Collection.write_lock`; the read side
//! takes no lock (§6.3).
//!
//! ## The index
//!
//! Per indexed field, a posting list per value: `keyword` maps string to
//! offsets, `integer` maps `i64` to offsets. Postings are **hints, never
//! truth**: an overwrite leaves the old value's posting in place rather than
//! searching it out (a linear scan of a posting list on every overwrite is the
//! cost W11 would pay for an index it does not use), so every offset a posting
//! yields is re-checked against the point's actual blob before it is admitted,
//! unless no write has yet made any posting stale (`Store.exact_postings`).
//! The index can only over-approximate, never miss, and an unindexed filter is
//! answered by evaluating the blob directly, so the answer does not depend on
//! whether `CreateFieldIndex` was ever called, only its cost does. That is
//! Qdrant's contract too, and decisions.md records what the unindexed cost is:
//! a scan of every point per query.
//!
//! Only the postings take a lock — a `RwLock`, read for the length of one
//! `select` and written for one insert — because the maps behind them are
//! rehashed as they grow, and a reader on a map mid-rehash is a use-after-free.

const std = @import("std");
const wire = @import("../wire.zig");

const value_mod = @import("value.zig");
const path_mod = @import("path.zig");
const filter_mod = @import("filter.zig");
const field_index_mod = @import("field_index.zig");
const store_mod = @import("store.zig");

pub const value_null = value_mod.value_null;
pub const value_double = value_mod.value_double;
pub const value_integer = value_mod.value_integer;
pub const value_string = value_mod.value_string;
pub const value_bool = value_mod.value_bool;
pub const value_struct = value_mod.value_struct;
pub const value_list = value_mod.value_list;
const entry_key = value_mod.entry_key;
const entry_value = value_mod.entry_value;
pub const Match = filter_mod.Match;
pub const TextKind = filter_mod.TextKind;
pub const TextMatch = filter_mod.TextMatch;
pub const max_text_query_tokens = filter_mod.max_text_query_tokens;
pub const max_text_query_bytes = filter_mod.max_text_query_bytes;
pub const TextMatcher = filter_mod.TextMatcher;
pub const textMatches = filter_mod.textMatches;
pub const Range = value_mod.Range;
pub const ValuesCount = filter_mod.ValuesCount;
pub const Instant = value_mod.Instant;
pub const DatetimeRange = value_mod.DatetimeRange;
pub const daysFromCivil = value_mod.daysFromCivil;
pub const timestamp_min_secs = value_mod.timestamp_min_secs;
pub const timestamp_max_secs = value_mod.timestamp_max_secs;
pub const instantFromTimestamp = value_mod.instantFromTimestamp;
pub const parseDatetime = value_mod.parseDatetime;
pub const PathStep = path_mod.PathStep;
pub const max_path_steps = path_mod.max_path_steps;
pub const PathError = path_mod.PathError;
pub const ParsedPath = path_mod.ParsedPath;
pub const parsePath = path_mod.parsePath;
pub const StepSpan = filter_mod.StepSpan;
pub const Condition = filter_mod.Condition;
pub const max_conditions = filter_mod.max_conditions;
pub const Filter = filter_mod.Filter;
pub const NumberAt = filter_mod.NumberAt;
pub const numberAt = filter_mod.numberAt;
pub const KeyElem = value_mod.KeyElem;
pub const KeyKinds = filter_mod.KeyKinds;
pub const forEachKeyElem = filter_mod.forEachKeyElem;
pub const allEmptyAt = filter_mod.allEmptyAt;
pub const OrderKind = field_index_mod.OrderKind;
pub const OrderValue = field_index_mod.OrderValue;
pub const OrderKey = field_index_mod.OrderKey;
pub const forEachOrderValue = field_index_mod.forEachOrderValue;
pub const MicrosEntry = field_index_mod.MicrosEntry;
pub const order_settle_min = field_index_mod.order_settle_min;
pub const OrderEntries = field_index_mod.OrderEntries;
pub const valueNumber = value_mod.valueNumber;
pub const mustRangeMatches = filter_mod.mustRangeMatches;
pub const ValueArms = value_mod.ValueArms;
pub const BlobIterator = value_mod.BlobIterator;
pub const WireEntries = value_mod.WireEntries;
pub const splitEntry = value_mod.splitEntry;
const writeVarint = value_mod.writeVarint;
pub const framedLen = value_mod.framedLen;
pub const framedTotal = value_mod.framedTotal;
pub const frameInto = value_mod.frameInto;
pub const Kind = field_index_mod.Kind;
const FloatIndex = field_index_mod.FloatIndex;
pub const FloatEntry = field_index_mod.FloatEntry;
const microsKey = field_index_mod.microsKey;
const MicrosRange = field_index_mod.MicrosRange;
const microsRange = field_index_mod.microsRange;
const SortedIndex = field_index_mod.SortedIndex;
pub const Field = field_index_mod.Field;
pub const max_blob = value_mod.max_blob;
pub const chunk_size = store_mod.chunk_size;
pub const max_chunks = store_mod.max_chunks;
pub const RwLock = store_mod.RwLock;
pub const Selection = store_mod.Selection;
pub const Store = store_mod.Store;
pub const BitsCtx = store_mod.BitsCtx;
pub const testBit = store_mod.testBit;
pub const EvalCtx = store_mod.EvalCtx;

test {
    _ = value_mod;
    _ = path_mod;
    _ = filter_mod;
    _ = field_index_mod;
    _ = store_mod;
}

// =========================================================================
// Tests
// =========================================================================

const testing = std.testing;

/// `{ key: Value }` as a map entry, `Value` being one of the scalar kinds.
fn entryBytes(buf: []u8, key: []const u8, comptime value_field: u32, value: anytype) []const u8 {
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
fn mapBytes(buf: []u8, entries: []const []const u8) []const u8 {
    var w = wire.Writer.init(buf);
    for (entries) |e| {
        w.tag(3, .length_delimited) catch @panic("test entry exceeds its buffer");
        w.varint(e.len) catch @panic("test entry exceeds its buffer");
        w.raw(e) catch @panic("test entry exceeds its buffer");
    }
    return w.written();
}

fn keywordFilter(key: []const u8, value: []const u8) Filter {
    var f = Filter{};
    f.add(.must, .{ .key = key, .match = .{ .keyword = value } }) catch @panic("test filter is full");
    return f;
}

test "a payload round-trips as the bytes it arrived as, and a bare upsert clears it" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    const a = entryBytes(&e1, "a", value_string, "keyword_7");
    const b = entryBytes(&e2, "n", value_integer, -3);
    try store.set(testing.allocator, 2, mapBytes(&m, &.{ a, b }), 3);
    try testing.expect(store.has(2));
    try testing.expect(!store.has(1));
    try testing.expectEqual(@as(usize, 1), store.with_payload);

    var it = BlobIterator.init(store.get(2));
    try testing.expectEqualSlices(u8, a, it.next().?);
    try testing.expectEqualSlices(u8, b, it.next().?);
    try testing.expect(it.next() == null);

    // Overwrite with nothing: gone, as a Qdrant upsert without a payload does.
    try store.set(testing.allocator, 2, &.{}, 3);
    try testing.expect(!store.has(2));
    try testing.expectEqual(@as(usize, 0), store.with_payload);
    try testing.expectEqual(@as(usize, 0), store.get(2).len);
}

test "payload blocks: values reaching the threshold, verified, and overlapping float runs" {
    const n = 40;
    var store = try Store.init(testing.allocator, n);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    // `k`: "big" on 30 points, "mid" on 8, "tiny" on 2. `x`: the offset.
    for (0..n) |i| {
        const kw: []const u8 = if (i < 30) "big" else if (i < 38) "mid" else "tiny";
        const a = entryBytes(&e1, "k", value_string, kw);
        const b = entryBytes(&e2, "x", value_double, @as(f64, @floatFromInt(i)));
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{ a, b }), 3);
    }
    try store.createIndex(testing.allocator, "k", .keyword, n);
    // A stale posting: point 0 is "mid" now, so "big"'s block drops it and
    // "mid"'s takes it.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{
        entryBytes(&e1, "k", value_string, "mid"),
        entryBytes(&e2, "x", value_double, @as(f64, 0)),
    }), 3);
    try store.createIndex(testing.allocator, "x", .float, n);

    const Sink = struct {
        got: std.ArrayList([]u32) = .empty,
        pub fn block(self: *@This(), points: []const u32) !void {
            try self.got.append(testing.allocator, try testing.allocator.dupe(u32, points));
        }
    };
    var sink: Sink = .{};
    defer {
        for (sink.got.items) |b| testing.allocator.free(b);
        sink.got.deinit(testing.allocator);
    }
    // Threshold 8, at most 30 postings a block.
    try store.forEachPayloadBlock(testing.allocator, 8, 30, &sink);
    const got = sink.got.items;
    // `k` first, by name: "big" (30 postings, 29 verified) and "mid" (9).
    // "tiny" is under the threshold.
    // The two values come in the map's order.
    try testing.expect(got.len >= 2);
    const big = if (got[0].len == 29) got[0] else got[1];
    const mid = if (got[0].len == 29) got[1] else got[0];
    try testing.expectEqual(@as(usize, 29), big.len);
    try testing.expectEqual(@as(u32, 1), big[0]);
    try testing.expectEqual(@as(usize, 9), mid.len);
    try testing.expectEqual(@as(u32, 0), mid[0]);
    try testing.expectEqual(@as(u32, 30), mid[1]);
    // Then `x`: runs of 4 over 40 values, each block two runs, overlapping.
    const floats = got[2..];
    try testing.expectEqual(@as(usize, 9), floats.len);
    for (floats, 0..) |b, k| {
        try testing.expectEqual(@as(usize, 8), b.len);
        try testing.expectEqual(@as(u32, @intCast(4 * k)), b[0]);
    }
}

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

test "the index selects exactly the matching points, whether built before or after the writes" {
    var store = try Store.init(testing.allocator, 128);
    defer store.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    var nbuf: [16]u8 = undefined;
    // 64 points, keyword `a` = "k<i % 4>", indexed after the first half.
    for (0..64) |i| {
        if (i == 32) try store.createIndex(testing.allocator, "a", .keyword, 32);
        const s = try std.mem.print(&nbuf, "k{d}", .{i % 4});
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "a", value_string, s)}), 3);
    }
    var bits: [2]u64 = undefined;
    const sel = store.select(&keywordFilter("a", "k1"), &bits, 64).?;
    try testing.expectEqual(@as(usize, 16), sel.count);
    for (0..64) |i| try testing.expectEqual(i % 4 == 1, testBit(&bits, @intCast(i)));

    // A value nobody has: an empty selection, not null.
    try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "k9"), &bits, 64).?.count);
    // An unindexed key: null, so the caller evaluates blobs.
    try testing.expect(store.select(&keywordFilter("zzz", "k1"), &bits, 64) == null);
    // A bound below the postings: offsets past it are not admitted.
    try testing.expectEqual(@as(usize, 4), store.select(&keywordFilter("a", "k1"), &bits, 16).?.count);

    // The same kind again is a no-op; another kind on the name is refused.
    try store.createIndex(testing.allocator, "a", .keyword, 64);
    try testing.expectError(error.IndexKindMismatch, store.createIndex(testing.allocator, "a", .integer, 64));
    try testing.expectEqual(@as(usize, 1), store.fields.items.len);
}

test "a text field and a keyword field refuse each other's name, and a text field selects nothing" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [64]u8 = undefined;
    var e: [32]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "k1")}), 3);
    try store.createTextIndex(testing.allocator, "t", .{}, 1, &deleted);
    try store.createIndex(testing.allocator, "a", .keyword, 1);
    try testing.expectError(error.IndexKindMismatch, store.createIndex(testing.allocator, "t", .keyword, 1));
    try testing.expectError(error.IndexKindMismatch, store.createTextIndex(testing.allocator, "a", .{}, 1, &deleted));
    try testing.expectEqual(Kind.text, store.field("t").?.kind());
    try testing.expectEqual(Kind.keyword, store.field("a").?.kind());
    // A keyword match on the text field has no posting list to read.
    var bits: [1]u64 = undefined;
    try testing.expect(store.select(&keywordFilter("t", "k1"), &bits, 1) == null);
}

fn textFilter(key: []const u8, query: []const u8, kind: TextKind) Filter {
    var f = Filter{};
    f.add(.must, .{ .key = key, .match = .{ .text = .{ .query = query, .kind = kind } } }) catch @panic("test filter is full");
    return f;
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
    // Without lowercase the case must agree.
    try testing.expect(!textMatches(doc, .{ .query = "fox", .kind = .all, .opts = .{ .lowercase = false } }));
    try testing.expect(textMatches(doc, .{ .query = "Fox", .kind = .all, .opts = .{ .lowercase = false } }));
}

test "a full-text match reads an indexed field with the index's tokenizer, and the index selects its candidates" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [96]u8 = undefined;
    const docs = [_][]const u8{ "the runners running", "a quiet morning run", "nothing here", "running late again" };
    for (docs, 0..) |d, i| try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "t", value_string, d)}), 3);
    for (docs, 0..) |d, i| try store.set(testing.allocator, @intCast(i + 4), mapBytes(&m, &.{entryBytes(&e, "u", value_string, d)}), 3);
    var bits: [1]u64 = undefined;

    // Unindexed: the default tokenizer, no stemming, read from the blobs.
    var unindexed = textFilter("t", "running", .all);
    store.bindText(&unindexed);
    try testing.expect(store.select(&unindexed, &bits, 8) == null);
    try testing.expect(store.matches(0, &unindexed));
    try testing.expect(!store.matches(1, &unindexed));
    try testing.expect(store.matches(3, &unindexed));

    // Indexed with the English stemmer: "running" is "run", in both sides.
    try store.createTextIndex(testing.allocator, "t", .{ .english_stemmer = true, .scoring = false, .phrase_matching = true }, 8, &deleted);
    var stemmed = textFilter("t", "running", .all);
    store.bindText(&stemmed);
    try testing.expect(stemmed.must[0].match.text.opts.english_stemmer);
    const sel = store.select(&stemmed, &bits, 8).?;
    try testing.expectEqual(@as(usize, 3), sel.count);
    for (0..8) |i| try testing.expectEqual(i == 0 or i == 1 or i == 3, testBit(&bits, @intCast(i)));
    // The field `u` is not indexed: the condition binds nothing there.
    var other = textFilter("u", "running", .all);
    store.bindText(&other);
    try testing.expect(!other.must[0].match.text.opts.english_stemmer);

    // `any` reads every token's postings, a phrase the rarest token's, and
    // each candidate is decided on its text.
    try testing.expectEqual(@as(usize, 2), store.select(&boundText(&store, "t", "late quiet", .any), &bits, 8).?.count);
    try testing.expectEqual(@as(usize, 1), store.select(&boundText(&store, "t", "running late", .phrase), &bits, 8).?.count);
    try testing.expectEqual(@as(usize, 0), store.select(&boundText(&store, "t", "late running", .phrase), &bits, 8).?.count);
    // A token the index has never seen: an empty selection.
    try testing.expectEqual(@as(usize, 0), store.select(&boundText(&store, "t", "running zebra", .all), &bits, 8).?.count);

    // A rewrite: the old document's tokens no longer match it.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "walking")}), 3);
    try testing.expectEqual(@as(usize, 2), store.select(&stemmed, &bits, 8).?.count);
    try testing.expect(!testBit(&bits, 0));
}

/// `{ key: [s, ...] }`.
fn stringsEntry(buf: []u8, key: []const u8, strings: []const []const u8) []const u8 {
    var w = wire.Writer.init(buf);
    w.writeStringField(entry_key, key) catch @panic("test entry exceeds its buffer");
    const val = w.beginNested(entry_value, 2) catch @panic("test entry exceeds its buffer");
    const list = w.beginNested(value_list, 2) catch @panic("test entry exceeds its buffer");
    for (strings) |str| {
        const v = w.beginNested(1, 2) catch @panic("test entry exceeds its buffer");
        w.writeStringField(value_string, str) catch @panic("test entry exceeds its buffer");
        w.endNested(v) catch @panic("test entry exceeds its buffer");
    }
    w.endNested(list) catch @panic("test entry exceeds its buffer");
    w.endNested(val) catch @panic("test entry exceeds its buffer");
    return w.written();
}

test "an array of strings: one string at a time unindexed, one document indexed, as Qdrant reads each" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [256]u8 = undefined;
    var e: [192]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{stringsEntry(&e, "t", &.{ "red apple", "green pear" })}), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{stringsEntry(&e, "t", &.{"red pear"})}), 3);
    var bits: [1]u64 = undefined;

    // Unindexed (`ValueChecker` per element): "apple pear" is in no one string.
    try testing.expect(!store.matches(0, &boundText(&store, "t", "apple pear", .all)));
    try testing.expect(store.matches(0, &boundText(&store, "t", "green pear", .phrase)));

    try store.createTextIndex(testing.allocator, "t", .{ .scoring = false, .phrase_matching = true }, 2, &deleted);
    // Indexed: the array is one document, so "apple pear" holds across its
    // elements, but a phrase does not run from one into the next.
    const all = boundText(&store, "t", "apple pear", .all);
    try testing.expect(store.matches(0, &all));
    try testing.expect(!store.matches(1, &all));
    try testing.expect(!store.matches(0, &boundText(&store, "t", "apple green", .phrase)));
    // The index decides it alike (nothing rewritten, so trusted) ...
    try testing.expect(store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 1), store.select(&all, &bits, 2).?.count);
    try testing.expect(testBit(&bits, 0));
    try testing.expectEqual(@as(usize, 2), store.select(&boundText(&store, "t", "apple pear", .any), &bits, 2).?.count);
    try testing.expectEqual(@as(usize, 0), store.select(&boundText(&store, "t", "apple green", .phrase), &bits, 2).?.count);
    // ... and once a rewrite makes it untrusted, from the stored text.
    try store.set(testing.allocator, 1, mapBytes(&m, &.{stringsEntry(&e, "t", &.{ "pear", "apple" })}), 3);
    try testing.expect(!store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 2), store.select(&all, &bits, 2).?.count);
}

test "a phrase on a text index without positions matches nothing, as in Qdrant" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [96]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "green pear")}), 3);
    var bits: [1]u64 = undefined;
    try testing.expect(store.matches(0, &boundText(&store, "t", "green pear", .phrase)));
    // `phrase_matching` off, as Qdrant's default and its BM25 index leave it.
    try store.createTextIndex(testing.allocator, "t", .{}, 1, &deleted);
    const phrase = boundText(&store, "t", "green pear", .phrase);
    try testing.expect(!store.matches(0, &phrase));
    try testing.expectEqual(@as(usize, 0), store.select(&phrase, &bits, 1).?.count);
    // `all` and `any` need no positions.
    try testing.expectEqual(@as(usize, 1), store.select(&boundText(&store, "t", "pear green", .all), &bits, 1).?.count);
}

fn boundText(store: *const Store, key: []const u8, query: []const u8, kind: TextKind) Filter {
    var f = textFilter(key, query, kind);
    store.bindText(&f);
    return f;
}

test "an overwrite leaves a stale posting that verification drops" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "old")}), 3);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "new")}), 3);
    var bits: [1]u64 = undefined;
    // The "old" posting still names offset 0; the blob says otherwise.
    try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "old"), &bits, 1).?.count);
    try testing.expectEqual(@as(usize, 1), store.select(&keywordFilter("a", "new"), &bits, 1).?.count);
    // A point whose payload was cleared drops out of every selection.
    try store.set(testing.allocator, 0, &.{}, 3);
    try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "new"), &bits, 1).?.count);
}

test "postings stay exact until a payload is rewritten, and select trusts them only then" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    try store.createIndex(testing.allocator, "b", .keyword, 0);
    var m: [128]u8 = undefined;
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    // Append-only: 0 is (x, y), 1 is (x, z), 2 has no payload.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{
        entryBytes(&e1, "a", value_string, "x"), entryBytes(&e2, "b", value_string, "y"),
    }), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{
        entryBytes(&e1, "a", value_string, "x"), entryBytes(&e2, "b", value_string, "z"),
    }), 3);
    try store.set(testing.allocator, 2, &.{}, 3);
    try testing.expect(store.exact_postings.load(.acquire));
    var bits: [1]u64 = undefined;
    try testing.expectEqual(@as(usize, 2), store.select(&keywordFilter("a", "x"), &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b11), bits[0]);
    // Two conditions: the postings answer one of them, so the blobs still
    // decide, and only point 0 satisfies both.
    var both = keywordFilter("a", "x");
    try both.add(.must, .{ .key = "b", .match = .{ .keyword = "y" } });
    try testing.expectEqual(@as(usize, 1), store.select(&both, &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b01), bits[0]);
    // A must_not is not answered by a posting either.
    var not_y = keywordFilter("a", "x");
    try not_y.add(.must_not, .{ .key = "b", .match = .{ .keyword = "y" } });
    try testing.expectEqual(@as(usize, 1), store.select(&not_y, &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b10), bits[0]);

    // Rewriting 1 leaves its "x" posting stale: from here the blobs decide.
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e1, "a", value_string, "w")}), 3);
    try testing.expect(!store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 1), store.select(&keywordFilter("a", "x"), &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b01), bits[0]);
}

test "a dense posting answers as its list does, and only for published points" {
    var store = try Store.init(testing.allocator, 4096);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    var m: [64]u8 = undefined;
    var e: [32]u8 = undefined;
    // 200 points of "dense", past capacity / 32, and 4 of "sparse".
    var off: u32 = 0;
    while (off < 204) : (off += 1) {
        const v = if (off < 200) "dense" else "sparse";
        try store.set(testing.allocator, off, mapBytes(&m, &.{entryBytes(&e, "a", value_string, v)}), 3);
    }
    const field = &store.fields.items[0];
    try testing.expect(field.index.keyword.get("dense").?.dense.len != 0);
    try testing.expectEqual(@as(usize, 0), field.index.keyword.get("sparse").?.dense.len);
    var bits: [64]u64 = undefined;
    try testing.expectEqual(@as(usize, 200), store.select(&keywordFilter("a", "dense"), &bits, 204).?.count);
    try testing.expectEqual(~@as(u64, 0), bits[0]);
    try testing.expectEqual(@as(u64, 0xff), bits[3]);
    try testing.expectEqual(@as(usize, 4), store.select(&keywordFilter("a", "sparse"), &bits, 204).?.count);
    // Indexed but not yet published: the dense answer leaves it out, as
    // `has` leaves a list's out.
    const blob = mapBytes(&m, &.{entryBytes(&e, "a", value_string, "dense")});
    var framed: [64]u8 = undefined;
    const n = writeVarint(&framed, blob.len);
    @memcpy(framed[n..][0..blob.len], blob);
    try store.indexBlob(testing.allocator, 300, framed[0 .. n + blob.len]);
    try testing.expectEqual(@as(usize, 200), store.select(&keywordFilter("a", "dense"), &bits, 301).?.count);
    // A bound below the points cuts the answer at the bound.
    try testing.expectEqual(@as(usize, 70), store.select(&keywordFilter("a", "dense"), &bits, 70).?.count);
    try testing.expectEqual(@as(u64, 0x3f), bits[1]);
}

test "a first payload keeps the postings exact; a clear or a merge does not" {
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    // Clearing a published payload.
    {
        var store = try Store.init(testing.allocator, 4);
        defer store.deinit(testing.allocator);
        try store.createIndex(testing.allocator, "a", .keyword, 0);
        try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "x")}), 3);
        try testing.expect(store.exact_postings.load(.acquire));
        try store.set(testing.allocator, 0, &.{}, 3);
        try testing.expect(!store.exact_postings.load(.acquire));
        var bits: [1]u64 = undefined;
        try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "x"), &bits, 1).?.count);
    }
    // Merging over a published payload.
    {
        var store = try Store.init(testing.allocator, 4);
        defer store.deinit(testing.allocator);
        try store.createIndex(testing.allocator, "a", .keyword, 0);
        try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "x")}), 3);
        try store.merge(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "y")}), 3);
        try testing.expect(!store.exact_postings.load(.acquire));
        var bits: [1]u64 = undefined;
        try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "x"), &bits, 1).?.count);
        try testing.expectEqual(@as(usize, 1), store.select(&keywordFilter("a", "y"), &bits, 1).?.count);
    }
}

test "SetPayload merges by key and indexes the merged values" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "n", .integer, 0);
    var m: [256]u8 = undefined;
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    try store.set(testing.allocator, 3, mapBytes(&m, &.{
        entryBytes(&e1, "a", value_string, "red"),
        entryBytes(&e2, "n", value_integer, 1),
    }), 3);
    // Set `n` to 2 and add `c`: `a` survives, `n` is replaced, `c` appended.
    var e3: [64]u8 = undefined;
    var e4: [64]u8 = undefined;
    try store.merge(testing.allocator, 3, mapBytes(&m, &.{
        entryBytes(&e3, "n", value_integer, 2),
        entryBytes(&e4, "c", value_string, "z"),
    }), 3);
    try testing.expect(store.matches(3, &keywordFilter("a", "red")));
    try testing.expect(store.matches(3, &keywordFilter("c", "z")));
    var f1 = Filter{};
    try f1.add(.must, .{ .key = "n", .match = .{ .integer = 1 } });
    var f2 = Filter{};
    try f2.add(.must, .{ .key = "n", .match = .{ .integer = 2 } });
    try testing.expect(!store.matches(3, &f1));
    try testing.expect(store.matches(3, &f2));
    var bits: [1]u64 = undefined;
    try testing.expectEqual(@as(usize, 1), store.select(&f2, &bits, 4).?.count);
    try testing.expectEqual(@as(usize, 0), store.select(&f1, &bits, 4).?.count);
    // Exactly three entries, `a` first as it was stored.
    var it = BlobIterator.init(store.get(3));
    var n: usize = 0;
    while (it.next()) |entry| : (n += 1) {
        const kv = splitEntry(entry).?;
        const want: []const u8 = switch (n) {
            0 => "a",
            1 => "n",
            2 => "c",
            else => unreachable,
        };
        try testing.expectEqualStrings(want, kv.key);
    }
    try testing.expectEqual(@as(usize, 3), n);
}

test "blobs cross chunk boundaries without moving what readers hold" {
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    // One entry of ~half a chunk, written three times: the third opens a
    // second chunk, and the first two stay readable where they were.
    const big = try testing.allocator.alloc(u8, chunk_size / 2 - 64);
    defer testing.allocator.free(big);
    @memset(big, 'x');
    const ebuf = try testing.allocator.alloc(u8, big.len + 64);
    defer testing.allocator.free(ebuf);
    var w = wire.Writer.init(ebuf);
    try w.writeStringField(entry_key, "blob");
    const val = try w.beginNested(entry_value, 4);
    try w.writeStringField(value_string, big);
    try w.endNested(val);
    const entry = w.written();
    const mbuf = try testing.allocator.alloc(u8, entry.len + 16);
    defer testing.allocator.free(mbuf);
    const map = mapBytes(mbuf, &.{entry});
    try store.set(testing.allocator, 0, map, 3);
    const first = store.get(0);
    try store.set(testing.allocator, 1, map, 3);
    try store.set(testing.allocator, 2, map, 3);
    try testing.expectEqual(@as(usize, 2), store.chunk_count);
    try testing.expectEqual(first.ptr, store.get(0).ptr);
    var it = BlobIterator.init(store.get(2));
    try testing.expectEqualSlices(u8, entry, it.next().?);
}

const Num = union(enum) { int: i64, dbl: f64 };

/// `{ key: n }`, or `{ key: [n, ...] }` when `as_list`.
fn numEntry(buf: []u8, key: []const u8, nums: []const Num, as_list: bool) []const u8 {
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

fn writeNum(w: *wire.Writer, n: Num) void {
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
fn checkSelect(
    model: anytype,
    key: []const u8,
    match: Match,
    not_match: Match,
    r: anytype,
    middle: @TypeOf(r),
    bits: []u64,
    bound: usize,
) !void {
    var f = Filter{};
    try f.add(.must, .{ .key = key, .match = match });
    for (0..2) |pass| {
        if (pass == 1) try f.add(.must_not, .{ .key = key, .match = not_match });
        const sel = model.store.select(&f, bits, bound).?;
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

fn rangeFilter(key: []const u8, r: Range) Filter {
    var f = Filter{};
    f.add(.must, .{ .key = key, .match = .{ .range = r } }) catch @panic("test filter is full");
    return f;
}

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

/// `{ key: value }`, the value given as its encoded `Value` bytes.
fn rawEntry(buf: []u8, key: []const u8, value: []const u8) []const u8 {
    var w = wire.Writer.init(buf);
    w.writeStringField(entry_key, key) catch @panic("test entry exceeds its buffer");
    w.tag(entry_value, .length_delimited) catch @panic("test entry exceeds its buffer");
    w.varint(value.len) catch @panic("test entry exceeds its buffer");
    w.raw(value) catch @panic("test entry exceeds its buffer");
    return w.written();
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

test "a range on an integer field holding a double is read from the blobs, and a float field answers it" {
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "n", .integer, 0);
    var e: [64]u8 = undefined;
    var m: [128]u8 = undefined;
    // A double under an integer field has no posting, and a range admits it.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "n", value_double, 2.5)}), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e, "n", value_integer, 2)}), 3);
    var bits: [1]u64 = undefined;
    const f = rangeFilter("n", Range.fromBounds(null, null, 2, null));
    try testing.expect(store.select(&f, &bits, 2) == null);
    try testing.expect(store.matches(0, &f));
    try testing.expect(store.matches(1, &f));
    // A float field answers it, and ingests both.
    try store.createIndex(testing.allocator, "f", .float, 2);
    try store.set(testing.allocator, 2, mapBytes(&m, &.{entryBytes(&e, "f", value_double, 2.5)}), 3);
    try store.set(testing.allocator, 3, mapBytes(&m, &.{entryBytes(&e, "f", value_integer, 2)}), 3);
    const g = rangeFilter("f", Range.fromBounds(null, null, 2, null));
    try testing.expectEqual(@as(usize, 2), store.select(&g, &bits, 4).?.count);
    try testing.expectEqual(@as(u64, 0b1100), bits[0]);
    // A match on a float field, or a match-or-range condition, reads no
    // entries either.
    var k = Filter{};
    try k.add(.must, .{ .key = "f", .match = .{ .integer = 2 } });
    try testing.expect(store.select(&k, &bits, 4) == null);
    var mr = Filter{};
    try mr.add(.must, .{ .key = "f", .match = .{ .integer = 2 }, .or_match = .{ .range = Range{} } });
    try testing.expect(store.select(&mr, &bits, 4) == null);
    try testing.expectEqual(Kind.float, store.field("f").?.kind());
    try testing.expectEqual(@as(u32, 3), Kind.float.schemaType());
    try testing.expectEqual(Kind.float, Kind.fromFieldType(2).?);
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

test "an integer field answers a range from its sorted values, as the blobs do" {
    const n = 3000;
    var store = try Store.init(testing.allocator, n);
    defer store.deinit(testing.allocator);
    var prng = std.Random.DefaultPrng.init(0x1a7e);
    const rnd = prng.random();
    var e: [64]u8 = undefined;
    var m: [128]u8 = undefined;
    // Half the points before the index (the backfill), half after; some
    // overwritten, so stale entries exist and are verified away.
    for (0..n) |i| {
        if (i == n / 2) try store.createIndex(testing.allocator, "n", .integer, i);
        const v: i64 = rnd.intRangeLessThan(i64, -50, 150);
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "n", value_integer, v)}), 3);
    }
    for (0..200) |_| {
        const i = rnd.uintLessThan(u32, n);
        const v: i64 = rnd.intRangeLessThan(i64, -50, 150);
        try store.set(testing.allocator, i, mapBytes(&m, &.{entryBytes(&e, "n", value_integer, v)}), 3);
    }
    var bits: [(n + 63) / 64]u64 = undefined;
    for (0..50) |_| {
        const lo: f64 = @floatFromInt(rnd.intRangeLessThan(i64, -60, 160));
        const r = if (rnd.boolean())
            Range.fromBounds(null, null, lo, null)
        else
            Range.fromBounds(lo + 20.5, lo, null, null);
        const f = rangeFilter("n", r);
        const sel = store.select(&f, &bits, n).?;
        var want: usize = 0;
        for (0..n) |i| {
            const in = store.matches(@intCast(i), &f);
            if (in) want += 1;
            try testing.expectEqual(in, bits[i / 64] & (@as(u64, 1) << @intCast(i % 64)) != 0);
        }
        try testing.expectEqual(want, sel.count);
    }
    try testing.expect(!store.field("n").?.index.integer.has_double);
}

/// The float index against two references: a scan of the blobs (what an
/// unindexed filter answers) and a model of each point's current values.
const FloatModel = struct {
    const n = 6000;
    /// Up to three values per point, `lens` of them in use.
    vals: [][3]f64,
    lens: []u8,
    /// Every non-NaN value the index was given, stale ones included.
    entries: std.ArrayList(FloatEntry) = .empty,
    store: Store,
    indexed: bool = false,
    rnd: std.Random,

    fn init(rnd: std.Random) !FloatModel {
        const vals = try testing.allocator.alloc([3]f64, n);
        errdefer testing.allocator.free(vals);
        const lens = try testing.allocator.alloc(u8, n);
        errdefer testing.allocator.free(lens);
        @memset(lens, 0);
        return .{ .vals = vals, .lens = lens, .store = try Store.init(testing.allocator, n), .rnd = rnd };
    }

    fn deinit(self: *FloatModel) void {
        testing.allocator.free(self.vals);
        testing.allocator.free(self.lens);
        self.entries.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
    }

    /// A value from a small domain, so ties, integer/double equality, the
    /// bounds' edges, `-0.0` and NaN all occur.
    fn value(self: *FloatModel) Num {
        const base: i64 = self.rnd.intRangeAtMost(i64, -40, 40);
        return switch (self.rnd.uintLessThan(u8, 10)) {
            0...4 => .{ .int = base },
            5...7 => .{ .dbl = @as(f64, @floatFromInt(base)) + 0.5 },
            8 => .{ .dbl = @floatFromInt(base) },
            else => .{ .dbl = if (base == 0) std.math.nan(f64) else -0.0 },
        };
    }

    fn write(self: *FloatModel, off: u32) !void {
        var nums: [3]Num = undefined;
        const count = self.rnd.uintLessThan(u8, 4);
        var e1: [128]u8 = undefined;
        var e2: [64]u8 = undefined;
        var m: [256]u8 = undefined;
        if (count == 0) {
            // A cleared payload, or one without the field.
            if (self.rnd.boolean()) {
                try self.store.set(testing.allocator, off, &.{}, 3);
            } else {
                try self.store.set(testing.allocator, off, mapBytes(&m, &.{entryBytes(&e2, "s", value_string, "z")}), 3);
            }
            self.lens[off] = 0;
            return;
        }
        for (nums[0..count], 0..) |*x, i| {
            x.* = self.value();
            self.vals[off][i] = switch (x.*) {
                .int => |v| @floatFromInt(v),
                .dbl => |v| v,
            };
            if (self.indexed and !std.math.isNan(self.vals[off][i])) {
                try self.entries.append(testing.allocator, .{ .v = self.vals[off][i], .off = off });
            }
        }
        self.lens[off] = count;
        const as_list = count > 1 or self.rnd.boolean();
        const entry = numEntry(&e1, "x", nums[0..count], as_list);
        try self.store.set(testing.allocator, off, mapBytes(&m, &.{ entryBytes(&e2, "s", value_string, "z"), entry }), 3);
    }

    fn createIndex(self: *FloatModel, written: u32) !void {
        try self.store.createIndex(testing.allocator, "x", .float, written);
        self.indexed = true;
        for (0..written) |off| {
            for (self.vals[off][0..self.lens[off]]) |v| {
                if (!std.math.isNan(v)) try self.entries.append(testing.allocator, .{ .v = v, .off = @intCast(off) });
            }
        }
    }

    fn modelMatches(self: *const FloatModel, off: usize, r: Range) bool {
        for (self.vals[off][0..self.lens[off]]) |v| if (r.contains(v)) return true;
        return false;
    }

    fn randomRange(self: *FloatModel) Range {
        var b: [4]?f64 = .{ null, null, null, null };
        for (&b) |*x| {
            if (self.rnd.uintLessThan(u8, 3) == 0) {
                const base: f64 = @floatFromInt(self.rnd.intRangeAtMost(i64, -45, 45));
                x.* = if (self.rnd.boolean()) base else base + 0.5;
            }
        }
        if (self.rnd.uintLessThan(u8, 50) == 0) b[self.rnd.uintLessThan(usize, 4)] = std.math.nan(f64);
        return Range.fromBounds(b[0], b[1], b[2], b[3]);
    }

    fn check(self: *FloatModel, written: u32, queries: usize) !void {
        var bits: [(n + 63) / 64]u64 = undefined;
        const field = self.store.field("x").?;
        const middle = Range.fromBounds(null, null, -10, 10);
        for (0..queries) |q| {
            const r = self.randomRange();
            const bound: usize = if (q % 4 == 0) self.rnd.uintAtMost(usize, written) else written;
            // The planner's count is the index's entries in range.
            var want_entries: usize = 0;
            for (self.entries.items) |e| {
                if (r.contains(e.v)) want_entries += 1;
            }
            try testing.expectEqual(want_entries, Store.postingLen(field, .{ .range = r }).?);
            try checkSelect(self, "x", .{ .range = r }, .{ .range = middle }, r, middle, &bits, bound);
        }
    }
};

test "the float index counts and selects what a blob scan admits, across merges, overwrites and clears" {
    var prng = std.Random.DefaultPrng.init(0xf10a7);
    var model = try FloatModel.init(prng.random());
    defer model.deinit();
    const n = FloatModel.n;
    // A backfilled first part, then appends: past `tail_max` entries, so
    // the tail has been merged at least once and holds the latest writes.
    for (0..1000) |off| try model.write(@intCast(off));
    try model.createIndex(1000);
    for (1000..n) |off| try model.write(@intCast(off));
    const fi = &model.store.field("x").?.index.float;
    try testing.expect(fi.sorted.items.len >= FloatIndex.tail_max);
    try testing.expect(fi.tail.items.len > 0);
    try testing.expect(std.sort.isSorted(FloatEntry, fi.sorted.items, {}, FloatEntry.lessThan));
    try testing.expect(model.store.exact_postings.load(.acquire));
    try model.check(n, 150);
    // Overwrites and clears leave stale entries the verification drops.
    for (0..1500) |_| try model.write(model.rnd.uintLessThan(u32, n));
    try testing.expect(!model.store.exact_postings.load(.acquire));
    try testing.expect(std.sort.isSorted(FloatEntry, fi.sorted.items, {}, FloatEntry.lessThan));
    try model.check(n, 150);
}

test "a JSON path parses as Qdrant's json_path parses it, and nothing else does" {
    var buf: [max_path_steps]PathStep = undefined;
    const Ok = struct { raw: []const u8, first: []const u8, steps: []const PathStep };
    const oks = [_]Ok{
        .{ .raw = "a", .first = "a", .steps = &.{} },
        .{ .raw = "foo_123-Bar", .first = "foo_123-Bar", .steps = &.{} },
        .{ .raw = "a.b", .first = "a", .steps = &.{.{ .key = "b" }} },
        .{ .raw = "a[]", .first = "a", .steps = &.{.wildcard} },
        .{ .raw = "a[0]", .first = "a", .steps = &.{.{ .index = 0 }} },
        .{ .raw = "a[007]", .first = "a", .steps = &.{.{ .index = 7 }} },
        .{ .raw = "a[].b[2].c", .first = "a", .steps = &.{ .wildcard, .{ .key = "b" }, .{ .index = 2 }, .{ .key = "c" } } },
        // parse.rs's own test case.
        .{ .raw = "foo[1][50].bar-baz[].\"qux[.]quux\"", .first = "foo", .steps = &.{ .{ .index = 1 }, .{ .index = 50 }, .{ .key = "bar-baz" }, .wildcard, .{ .key = "qux[.]quux" } } },
        // Quoted keys, the first one too, and an empty one.
        .{ .raw = "\"a.b\"", .first = "a.b", .steps = &.{} },
        .{ .raw = "\"a\"", .first = "a", .steps = &.{} },
        .{ .raw = "\"\"", .first = "", .steps = &.{} },
        .{ .raw = "a.\"b c\"[]", .first = "a", .steps = &.{ .{ .key = "b c" }, .wildcard } },
        // Non-ASCII alphanumerics are raw key characters.
        .{ .raw = "été.ü", .first = "été", .steps = &.{.{ .key = "ü" }} },
    };
    for (oks) |ok| {
        const p = try parsePath(ok.raw, &buf);
        try testing.expectEqualStrings(ok.first, p.first);
        try testing.expectEqual(ok.steps.len, p.steps);
        for (ok.steps, buf[0..p.steps]) |want, got| try testing.expect(want.eql(got));
    }
    const bad = [_][]const u8{
        "",      ".a",   "a.",   "a..b", "a b",   " a",                      "a ",
        "[0]",   "[]",   "a[",   "a[0",  "a]",    "a[x]",                    "a[-1]",
        "a[ 0]", "a.[]", "a[]b", "\"a",  "a.\"b", "\"a\\\"b\"",              "\"a\\b\"",
        "a.b.",  "a/b",  "a:b",  "a,b",  "a[0]]", "a[99999999999999999999]",
    };
    for (bad) |raw| {
        testing.expectError(error.InvalidPath, parsePath(raw, &buf)) catch |e| {
            std.debug.print("path {s}\n", .{raw});
            return e;
        };
    }
    try testing.expectError(error.PathTooLong, parsePath(&wildcardPath(max_path_steps + 1), &buf));
    _ = try parsePath(&wildcardPath(max_path_steps), &buf);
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

/// Hand-built protobuf `Value`s and payload maps, in an arena.
const Vb = struct {
    a: std.mem.Allocator,

    fn wrap(self: Vb, field: u32, body: []const u8) []const u8 {
        var head: [11]u8 = undefined;
        head[0] = @intCast(field << 3 | 2);
        const n = writeVarint(head[1..], body.len);
        return std.mem.concat(self.a, u8, &.{ head[0 .. 1 + n], body }) catch @panic("oom");
    }

    fn str(self: Vb, s: []const u8) []const u8 {
        return self.wrap(value_string, s);
    }

    fn int(self: Vb, v: i64) []const u8 {
        var b: [11]u8 = undefined;
        b[0] = value_integer << 3;
        const n = writeVarint(b[1..], @bitCast(v));
        return self.a.dupe(u8, b[0 .. 1 + n]) catch @panic("oom");
    }

    fn dbl(self: Vb, v: f64) []const u8 {
        var b: [9]u8 = undefined;
        b[0] = value_double << 3 | 1;
        std.mem.writeInt(u64, b[1..9], @bitCast(v), .little);
        return self.a.dupe(u8, &b) catch @panic("oom");
    }

    const nul: []const u8 = "\x08\x00";

    fn list(self: Vb, elems: []const []const u8) []const u8 {
        var body: []const u8 = &.{};
        for (elems) |e| body = std.mem.concat(self.a, u8, &.{ body, self.wrap(1, e) }) catch @panic("oom");
        return self.wrap(value_list, body);
    }

    fn entries(self: Vb, field: u32, kvs: []const [2][]const u8) []const u8 {
        var body: []const u8 = &.{};
        for (kvs) |kv| {
            const entry = std.mem.concat(self.a, u8, &.{ self.wrap(entry_key, kv[0]), self.wrap(entry_value, kv[1]) }) catch @panic("oom");
            body = std.mem.concat(self.a, u8, &.{ body, self.wrap(field, entry) }) catch @panic("oom");
        }
        return body;
    }

    fn obj(self: Vb, kvs: []const [2][]const u8) []const u8 {
        return self.wrap(value_struct, self.entries(1, kvs));
    }

    /// A `PointStruct.payload` (field 3) holding `kvs`.
    fn payload(self: Vb, kvs: []const [2][]const u8) []const u8 {
        return self.entries(3, kvs);
    }
};

/// The payloads the path tests resolve against, by point offset.
fn pathShapes(v: Vb) [14][]const u8 {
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

const PathCase = struct {
    path: []const u8,
    clause: Filter.Clause = .must,
    match: Match,
    /// Per point of `pathShapes`, `T` where the filter admits it.
    want: *const [14]u8,
};

const new_year = Instant{ .secs = 1_704_067_200, .micros = 0 };

/// Each expectation is Qdrant's `value_get` (json_path/mod.rs:320) then
/// `check_field_condition` (query_checker.rs:203) worked by hand: a key step
/// only into an object, `[i]` and `[]` only into a list, any value
/// matching, and `check_empty` when the path reaches none.
const path_cases = [_]PathCase{
    // Columns: 0 {"a":{"b":"x"}}, 1 [{"b":"x"},{"b":"y"}], 2 [{"b":"y"},{"c":1}],
    // 3 {"b":["x","z"]}, 4 {"b":null}, 5 {"c":1}, 6 [{"b":[]},{"b":1}], 7 [1,null],
    // 8 "x", 9 no "a", 10 [[{"b":"x"}]], 11 [{"b":"2024-01-02"},{"b":2.5}],
    // 12 {"a.b":"x"}, 13 {"b":{"c":5}}.
    // `a.b` reads an object's field, a list's element only through `[]`.
    .{ .path = "a.b", .match = .{ .keyword = "x" }, .want = "TFFTFFFFFFFFFF" },
    .{ .path = "a[].b", .match = .{ .keyword = "x" }, .want = "FTFFFFFFFFFFFF" },
    .{ .path = "a[].b", .clause = .must_not, .match = .{ .keyword = "x" }, .want = "TFTTTTTTTTTTTT" },
    .{ .path = "a[].b", .clause = .should, .match = .{ .keyword = "y" }, .want = "FTTFFFFFFFFFFF" },
    .{ .path = "a[0].b", .match = .{ .keyword = "y" }, .want = "FFTFFFFFFFFFFF" },
    .{ .path = "a[1].b", .match = .{ .keyword = "y" }, .want = "FTFFFFFFFFFFFF" },
    .{ .path = "a[5].b", .match = .{ .keyword = "y" }, .want = "FFFFFFFFFFFFFF" },
    .{ .path = "a[].b", .match = .{ .keywords = "\x0a\x01q\x0a\x01y" }, .want = "FTTFFFFFFFFFFF" },
    .{ .path = "a[].c", .match = .{ .integer = 1 }, .want = "FFTFFFFFFFFFFF" },
    .{ .path = "a.b.c", .match = .{ .integers = "\x0a\x02\x05\x06" }, .want = "FFFFFFFFFFFFFT" },
    // A list at the path's end is one value, matched per element.
    .{ .path = "a[]", .match = .{ .integer = 1 }, .want = "FFFFFFFTFFFFFF" },
    .{ .path = "a", .match = .{ .integer = 1 }, .want = "FFFFFFFTFFFFFF" },
    .{ .path = "a[].b", .match = .{ .range = Range.fromBounds(null, null, 1, null) }, .want = "FFFFFFTFFFFTFF" },
    .{ .path = "a[].b", .match = .{ .datetime = DatetimeRange.fromBounds(null, null, new_year, null) }, .want = "FFFFFFFFFFFTFF" },
    // A quoted key is one top-level key.
    .{ .path = "\"a.b\"", .match = .{ .keyword = "x" }, .want = "FFFFFFFFFFFFTF" },
    // values_count: any one value's count in range, 0 when none.
    .{ .path = "a[].b", .match = .{ .values_count = ValuesCount.fromBounds(1, null, null, null) }, .want = "TFFTTTTTTTTFTT" },
    .{ .path = "a[].b", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 2, null) }, .want = "FFFFFFFFFFFFFF" },
    .{ .path = "a.b", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 2, null) }, .want = "FFFTFFFFFFFFFF" },
    .{ .path = "a[]", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 1, 1) }, .want = "FTTFFFTTFFTTFF" },
    // FieldCondition.is_empty: any value empty, or none.
    .{ .path = "a[].b", .match = .{ .is_empty = true }, .want = "TFFTTTTTTTTFTT" },
    .{ .path = "a[].b", .match = .{ .is_empty = false }, .want = "FTTFFFTFFFFTFF" },
    .{ .path = "a[]", .match = .{ .is_empty = true }, .want = "TFFTTTFTTTFFTT" },
    // Condition.is_empty: every value empty, or none.
    .{ .path = "a[].b", .match = .all_empty, .want = "TFFTTTFTTTTFTT" },
    .{ .path = "a[]", .match = .all_empty, .want = "TFFTTTFFTTFFTT" },
    .{ .path = "a[]", .clause = .must_not, .match = .all_empty, .want = "FTTFFFTTFFTTFF" },
    // is_null: any value null or a list holding one; never when none.
    .{ .path = "a.b", .match = .{ .is_null = true }, .want = "FFFFTFFFFFFFFF" },
    .{ .path = "a.b", .match = .{ .is_null = false }, .want = "TTTTFTTTTTTTTT" },
    .{ .path = "a[]", .match = .{ .is_null = true }, .want = "FFFFFFFTFFFFFF" },
    .{ .path = "a", .match = .{ .is_null = true }, .want = "FFFFFFFTFFFFFF" },
};

test "a path resolves over nested objects and lists for every condition, as Qdrant's value_get and checks do" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 16);
    defer store.deinit(testing.allocator);
    for (pathShapes(v), 0..) |p, i| try store.set(testing.allocator, @intCast(i), p, 3);
    for (path_cases) |cs| {
        var f = Filter{};
        try f.addPath(cs.clause, .{ .key = cs.path, .match = cs.match });
        for (cs.want, 0..) |w, off| {
            testing.expectEqual(w == 'T', store.matches(@intCast(off), &f)) catch |e| {
                std.debug.print("path {s} point {d}\n", .{ cs.path, off });
                return e;
            };
        }
    }
    // A filter holds several paths' steps side by side.
    var f = Filter{};
    try f.addPath(.must, .{ .key = "a[].b", .match = .{ .keyword = "y" } });
    try f.addPath(.must, .{ .key = "a[1].c", .match = .{ .integer = 1 } });
    try f.addPath(.must_not, .{ .key = "a[0].b", .match = .{ .keyword = "x" } });
    for (0..14) |off| try testing.expectEqual(off == 2, store.matches(@intCast(off), &f));
}

test "an index on a nested path holds what a condition on that path reads, and answers only that path" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 64);
    defer store.deinit(testing.allocator);
    const shapes = pathShapes(v);
    for (shapes[0..7], 0..) |p, i| try store.set(testing.allocator, @intCast(i), p, 3);
    try store.createIndex(testing.allocator, "a[].b", .keyword, 7);
    try store.createIndex(testing.allocator, "a[].b[]", .float, 7);
    try store.createIndex(testing.allocator, "\"a\".b", .integer, 7);
    for (shapes[7..], 7..) |p, i| try store.set(testing.allocator, @intCast(i), p, 3);
    // The same path however spelled is one field; another kind on it is refused.
    try store.createIndex(testing.allocator, "\"a\"[].\"b\"", .keyword, 14);
    try testing.expectError(error.IndexKindMismatch, store.createIndex(testing.allocator, "a[].b", .integer, 14));
    try testing.expectError(error.InvalidPath, store.createIndex(testing.allocator, "a b", .keyword, 14));
    try testing.expectEqual(@as(usize, 3), store.fields.items.len);
    try testing.expectEqual(Kind.keyword, store.field("a[].\"b\"").?.kind());
    try testing.expect(store.field("a b") == null);

    var bits: [1]u64 = undefined;
    const Sel = struct { path: []const u8, match: Match, indexed: bool };
    const sels = [_]Sel{
        .{ .path = "a[].b", .match = .{ .keyword = "y" }, .indexed = true },
        .{ .path = "a[].b", .match = .{ .keyword = "x" }, .indexed = true },
        .{ .path = "a.b", .match = .{ .keyword = "x" }, .indexed = false },
        .{ .path = "a[]", .match = .{ .keyword = "x" }, .indexed = false },
        .{ .path = "a[].b[]", .match = .{ .range = Range.fromBounds(null, null, 1, null) }, .indexed = true },
        .{ .path = "a.b", .match = .{ .integer = 1 }, .indexed = true },
    };
    for (sels) |s| {
        for (0..2) |pass| {
            var f = Filter{};
            try f.addPath(.must, .{ .key = s.path, .match = s.match });
            // The second pass verifies every entry, the first trusts them.
            if (pass == 1) try f.addPath(.must_not, .{ .key = "o", .match = .{ .integer = 2 } });
            const sel = store.select(&f, &bits, 14);
            try testing.expectEqual(s.indexed, sel != null);
            if (sel == null) continue;
            var want: u64 = 0;
            for (0..14) |off| {
                if (store.matches(@intCast(off), &f)) want |= @as(u64, 1) << @intCast(off);
            }
            try testing.expectEqual(want, bits[0]);
            try testing.expectEqual(@as(usize, @popCount(want)), sel.?.count);
        }
    }
    try testing.expect(store.exact_postings.load(.acquire));
    // `a[].b[]` reaches the elements of a list under `b` only: 6's `[]`.
    try testing.expectEqual(@as(usize, 0), store.field("a[].b[]").?.points);
}

/// The datetime index against a scan of the blobs and a model of each
/// point's current instants, as `FloatModel` checks the float index.
const DatetimeModel = struct {
    const n = 6000;
    const DtItem = SortedIndex(i64, MicrosRange).Item;
    vals: [][3]Instant,
    lens: []u8,
    /// Every instant the index was given, stale ones included.
    entries: std.ArrayList(DtItem) = .empty,
    store: Store,
    indexed: bool = false,
    /// Whether writes may hold leap seconds.
    leap: bool = false,
    rnd: std.Random,
    arena: std.heap.ArenaAllocator,

    fn init(rnd: std.Random) !DatetimeModel {
        const vals = try testing.allocator.alloc([3]Instant, n);
        errdefer testing.allocator.free(vals);
        const lens = try testing.allocator.alloc(u8, n);
        errdefer testing.allocator.free(lens);
        @memset(lens, 0);
        return .{
            .vals = vals,
            .lens = lens,
            .store = try Store.init(testing.allocator, n),
            .rnd = rnd,
            .arena = std.heap.ArenaAllocator.init(testing.allocator),
        };
    }

    fn deinit(self: *DatetimeModel) void {
        testing.allocator.free(self.vals);
        testing.allocator.free(self.lens);
        self.entries.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.arena.deinit();
    }

    /// An instant in a three-minute window, so ties and the bounds' edges
    /// occur, written in one of the forms `parseDatetime` takes.
    fn datetimeString(self: *DatetimeModel) []const u8 {
        const a = self.arena.allocator();
        const minute = self.rnd.uintLessThan(u32, 3);
        var second = self.rnd.uintLessThan(u32, 60);
        if (self.leap and self.rnd.uintLessThan(u8, 10) == 0) second = 60;
        const micros: u32 = switch (self.rnd.uintLessThan(u8, 4)) {
            0 => 0,
            1 => 500_000,
            2 => 999_999,
            else => self.rnd.uintLessThan(u32, 1_000_000),
        };
        return switch (self.rnd.uintLessThan(u8, 3)) {
            0 => std.fmt.allocPrint(a, "2024-01-01T00:{d:0>2}:{d:0>2}.{d:0>6}Z", .{ minute, second, micros }),
            1 => std.fmt.allocPrint(a, "2024-01-01T01:{d:0>2}:{d:0>2}.{d:0>6}+01:00", .{ minute, second, micros }),
            else => std.fmt.allocPrint(a, "2024-01-01 00:{d:0>2}:{d:0>2}.{d:0>6}", .{ minute, second, micros }),
        } catch @panic("oom");
    }

    fn write(self: *DatetimeModel, off: u32) !void {
        const v = Vb{ .a = self.arena.allocator() };
        const count = self.rnd.uintLessThan(u8, 4);
        if (count == 0) {
            // A cleared payload, or one without the field.
            if (self.rnd.boolean()) {
                try self.store.set(testing.allocator, off, &.{}, 3);
            } else {
                try self.store.set(testing.allocator, off, v.payload(&.{.{ "s", v.str("z") }}), 3);
            }
            self.lens[off] = 0;
            return;
        }
        var elems: [4][]const u8 = undefined;
        for (0..count) |i| {
            const s = self.datetimeString();
            const at = parseDatetime(s).?;
            self.vals[off][i] = at;
            if (self.indexed) try self.entries.append(testing.allocator, .{ .v = microsKey(at), .off = off });
            elems[i] = v.str(s);
        }
        self.lens[off] = count;
        // Beside the instants, a string and a number no range admits.
        var len: usize = count;
        if (self.rnd.uintLessThan(u8, 4) == 0) {
            elems[len] = if (self.rnd.boolean()) v.str("not a date") else v.int(1_704_067_200);
            len += 1;
        }
        const value = if (len == 1 and self.rnd.boolean()) elems[0] else v.list(elems[0..len]);
        try self.store.set(testing.allocator, off, v.payload(&.{ .{ "s", v.str("z") }, .{ "d", value } }), 3);
    }

    fn createIndex(self: *DatetimeModel, written: u32) !void {
        try self.store.createIndex(testing.allocator, "d", .datetime, written);
        self.indexed = true;
        for (0..written) |off| {
            for (self.vals[off][0..self.lens[off]]) |at| {
                try self.entries.append(testing.allocator, .{ .v = microsKey(at), .off = @intCast(off) });
            }
        }
    }

    fn modelMatches(self: *const DatetimeModel, off: usize, r: DatetimeRange) bool {
        for (self.vals[off][0..self.lens[off]]) |at| if (r.contains(at)) return true;
        return false;
    }

    /// Bounds in and around the window, some a leap second's.
    fn randomRange(self: *DatetimeModel) DatetimeRange {
        var b: [4]?Instant = .{ null, null, null, null };
        for (&b) |*x| {
            if (self.rnd.uintLessThan(u8, 3) != 0) continue;
            const secs = new_year.secs - 2 + @as(i64, self.rnd.uintLessThan(u32, 185));
            const micros: u32 = switch (self.rnd.uintLessThan(u8, 5)) {
                0 => 0,
                1 => 500_000,
                2 => 999_999,
                3 => self.rnd.uintLessThan(u32, 1_000_000),
                else => if (@mod(secs, 60) == 59) 1_000_000 + self.rnd.uintLessThan(u32, 1_000_000) else 0,
            };
            x.* = .{ .secs = secs, .micros = micros };
        }
        return DatetimeRange.fromBounds(b[0], b[1], b[2], b[3]);
    }

    fn check(self: *DatetimeModel, written: u32, queries: usize) !void {
        var bits: [(n + 63) / 64]u64 = undefined;
        const field = self.store.field("d").?;
        const middle = DatetimeRange.fromBounds(null, null, .{ .secs = new_year.secs + 60, .micros = 0 }, .{ .secs = new_year.secs + 120, .micros = 0 });
        for (0..queries) |q| {
            const r = self.randomRange();
            const bound: usize = if (q % 4 == 0) self.rnd.uintAtMost(usize, written) else written;
            // The planner's count is the index's entries in range.
            var want_entries: usize = 0;
            const mr = microsRange(r).range;
            for (self.entries.items) |e| {
                if (mr.contains(e.v)) want_entries += 1;
            }
            try testing.expectEqual(want_entries, Store.postingLen(field, .{ .datetime = r }).?);
            try checkSelect(self, "d", .{ .datetime = r }, .{ .datetime = middle }, r, middle, &bits, bound);
        }
    }
};

test "the datetime index counts and selects what a blob scan admits, across merges, overwrites, clears and leap seconds" {
    var prng = std.Random.DefaultPrng.init(0xda7e);
    var model = try DatetimeModel.init(prng.random());
    defer model.deinit();
    const n = DatetimeModel.n;
    for (0..1000) |off| try model.write(@intCast(off));
    try model.createIndex(1000);
    for (1000..n) |off| try model.write(@intCast(off));
    const field = model.store.field("d").?;
    try testing.expectEqual(Kind.datetime, field.kind());
    const di = &field.index.datetime;
    try testing.expect(di.sorted.sorted.items.len >= SortedIndex(i64, MicrosRange).tail_max);
    try testing.expect(di.sorted.tail.items.len > 0);
    try testing.expect(!di.leap);
    // Nothing rewritten and no leap second: the trusted path, exact.
    try testing.expect(model.store.exact_postings.load(.acquire));
    try model.check(n, 150);
    // Overwrites and clears leave stale entries the verification drops.
    for (0..1500) |_| try model.write(model.rnd.uintLessThan(u32, n));
    try testing.expect(!model.store.exact_postings.load(.acquire));
    try model.check(n, 150);
    // Leap seconds: keys tie, so every entry is verified.
    model.leap = true;
    for (0..1500) |_| try model.write(model.rnd.uintLessThan(u32, n));
    try testing.expect(di.leap);
    try testing.expect(std.sort.isSorted(DatetimeModel.DtItem, di.sorted.sorted.items, {}, DatetimeModel.DtItem.lessThan));
    try model.check(n, 150);
}

test "a leap second's key ties with the second's last microsecond, and a range over keys is a superset" {
    const leap = parseDatetime("2016-12-31T23:59:60.25Z").?;
    const last = parseDatetime("2016-12-31T23:59:59.999999Z").?;
    const next = parseDatetime("2017-01-01T00:00:00Z").?;
    try testing.expectEqual(std.math.Order.lt, last.order(leap));
    try testing.expectEqual(std.math.Order.lt, leap.order(next));
    try testing.expectEqual(microsKey(last), microsKey(leap));
    try testing.expectEqual(microsKey(next), microsKey(leap) + 1);
    // `gt: last` excludes `last` and admits `leap`; over keys it is made
    // inclusive only when a bound is a leap second.
    const r = microsRange(DatetimeRange.fromBounds(null, last, null, null));
    try testing.expect(r.exact and !r.range.contains(microsKey(last)));
    const rl = microsRange(DatetimeRange.fromBounds(leap, null, null, null));
    try testing.expect(!rl.exact and rl.range.contains(microsKey(leap)) and rl.range.contains(microsKey(last)));
    const open = microsRange(.{});
    try testing.expect(open.exact and open.range.contains(std.math.minInt(i64)) and open.range.contains(std.math.maxInt(i64)));
    try testing.expectEqual(@as(u32, 7), Kind.datetime.schemaType());
    try testing.expectEqual(Kind.datetime, Kind.fromFieldType(6).?);
}

test "a keyword whose key copy fails leaves no entry behind" {
    var f = try Field.init(testing.allocator, "k", .{ .keyword = .{} }, 16);
    defer f.deinit(testing.allocator);
    // The first allocation is the map's table, the second the key's copy.
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1 });
    var key = [_]u8{ 'a', 'b' };
    try testing.expectError(error.OutOfMemory, f.addKeyword(failing.allocator(), 0, &key));
    try testing.expectEqual(@as(u32, 0), f.index.keyword.count());
    try testing.expectEqual(@as(usize, 0), f.points);
    // The field is still usable, and owns the key it stores.
    try f.addKeyword(testing.allocator, 1, &key);
    key[0] = 'z';
    try testing.expect(f.index.keyword.get("ab") != null);
}

test "a trusted all match ANDs its terms' holders when given scratch, and selects what the per-entry check selects" {
    var store = try Store.init(testing.allocator, 200);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 200);
    defer deleted.deinit(testing.allocator);
    var m: [256]u8 = undefined;
    var e: [200]u8 = undefined;
    var doc: [96]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    try store.createTextIndex(testing.allocator, "t", .{}, 200, &deleted);
    for (0..130) |i| {
        var len: usize = 0;
        for (0..4) |_| len += (try std.fmt.bufPrint(doc[len..], "w_{d} ", .{rnd.uintLessThan(u32, 4)})).len;
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "t", value_string, doc[0..len])}), 3);
    }
    // SAFETY: `select` clears the words it reads.
    var two: [8]u64 = undefined;
    // SAFETY: as above.
    var one: [3]u64 = undefined;
    const queries = [_][]const u8{ "w_1 w_2", "w_2", "w_1 w_1 w_3", "w_0 w_1 w_2 w_3", "w_9", "w_1 w_9" };
    for (0..2) |round| {
        for (queries) |q| {
            const f = boundText(&store, "t", q, .all);
            const a = store.select(&f, &one, 130).?;
            const b = store.select(&f, &two, 130).?;
            try testing.expectEqual(a.count, b.count);
            try testing.expectEqualSlices(u64, one[0..3], two[0..3]);
            if (round == 0 and std.mem.eql(u8, q, "w_2")) try testing.expect(a.count > 0);
        }
        // A cleared payload leaves its postings behind while they stay
        // trusted, so the holders must skip the stale ones.
        if (round == 0) for (0..40) |i| store.forgetPoint(@intCast(i * 3));
        try testing.expect(store.exact_postings.load(.acquire));
        try testing.expect(store.field("t").?.index.text.stale_postings > 0);
    }
}
