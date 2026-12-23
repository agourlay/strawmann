const std = @import("std");
const select = @import("payload_select.zig").select;
const forEachPayloadBlock = @import("payload_blocks.zig").forEachPayloadBlock;
const field_index_mod = @import("field_index.zig");
const filter_mod = @import("filter.zig");
const value_mod = @import("value.zig");
const BlobIterator = value_mod.BlobIterator;
const FlatFilter = filter_mod.FlatFilter;
const Kind = field_index_mod.Kind;
const max_blob = value_mod.max_blob;
const splitEntry = value_mod.splitEntry;
const writeVarint = value_mod.writeVarint;
const subject = @import("store.zig");
const chunk_size = subject.chunk_size;
const Store = subject.Store;
const testBit = @import("payload_select.zig").testBit;
const pt = @import("payload_testing.zig");
const boundText = pt.boundText;
const entryBytes = pt.entryBytes;
const entry_key = value_mod.entry_key;
const entry_value = value_mod.entry_value;
const keywordFilter = pt.keywordFilter;
const mapBytes = pt.mapBytes;
const testing = std.testing;
const textFilter = pt.textFilter;
const value_double = value_mod.value_double;
const value_integer = value_mod.value_integer;
const value_list = value_mod.value_list;
const value_string = value_mod.value_string;
const wire = @import("../wire.zig");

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
        pub fn block(self: *@This(), _: filter_mod.Condition, points: []const u32) !void {
            try self.got.append(testing.allocator, try testing.allocator.dupe(u32, points));
        }
    };
    var sink: Sink = .{};
    defer {
        for (sink.got.items) |b| testing.allocator.free(b);
        sink.got.deinit(testing.allocator);
    }
    // Threshold 8, at most 30 postings a block.
    try forEachPayloadBlock(&store, testing.allocator, 8, 30, &sink);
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
    const sel = select(&store, &keywordFilter("a", "k1"), &bits, 64).?;
    try testing.expectEqual(@as(usize, 16), sel.count);
    for (0..64) |i| try testing.expectEqual(i % 4 == 1, testBit(&bits, @intCast(i)));

    // A value nobody has: an empty selection, not null.
    try testing.expectEqual(@as(usize, 0), select(&store, &keywordFilter("a", "k9"), &bits, 64).?.count);
    // An unindexed key: null, so the caller evaluates blobs.
    try testing.expect(select(&store, &keywordFilter("zzz", "k1"), &bits, 64) == null);
    // A bound below the postings: offsets past it are not admitted.
    try testing.expectEqual(@as(usize, 4), select(&store, &keywordFilter("a", "k1"), &bits, 16).?.count);

    // Rebuilding the same path replaces its old index.
    try store.createIndex(testing.allocator, "a", .keyword, 64);
    try store.createIndex(testing.allocator, "a", .integer, 64);
    try testing.expectEqual(Kind.integer, store.field("a").?.kind());
    try testing.expectEqual(0, store.field("a").?.points);
    try testing.expectEqual(@as(usize, 1), store.fields.items.len);
}

test "a text field and keyword field can replace each other" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [64]u8 = undefined;
    var e: [32]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "k1")}), 3);
    try store.createTextIndex(testing.allocator, "t", .{}, 1, &deleted);
    try store.createIndex(testing.allocator, "a", .keyword, 1);
    try store.createIndex(testing.allocator, "t", .keyword, 1);
    try store.createTextIndex(testing.allocator, "a", .{}, 1, &deleted);
    try testing.expectEqual(1, store.field("t").?.points);
    try testing.expectEqual(Kind.keyword, store.field("t").?.kind());
    try testing.expectEqual(Kind.text, store.field("a").?.kind());
    try store.createTextIndex(testing.allocator, "t", .{}, 1, &deleted);
    try store.createIndex(testing.allocator, "a", .keyword, 1);
    try testing.expectEqual(Kind.text, store.field("t").?.kind());
    try testing.expectEqual(Kind.keyword, store.field("a").?.kind());
    // A keyword match on the text field has no posting list to read.
    var bits: [1]u64 = undefined;
    try testing.expect(select(&store, &keywordFilter("t", "k1"), &bits, 1) == null);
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
    store.bindFlat(&unindexed);
    try testing.expect(select(&store, &unindexed, &bits, 8) == null);
    try testing.expect(store.matches(0, &unindexed));
    try testing.expect(!store.matches(1, &unindexed));
    try testing.expect(store.matches(3, &unindexed));

    // Indexed with the English stemmer: "running" is "run", in both sides.
    try store.createTextIndex(testing.allocator, "t", .{ .english_stemmer = true, .scoring = false, .phrase_matching = true }, 8, &deleted);
    var stemmed = textFilter("t", "running", .all);
    store.bindFlat(&stemmed);
    try testing.expect(stemmed.must[0].reads.text.english_stemmer);
    const sel = select(&store, &stemmed, &bits, 8).?;
    try testing.expectEqual(@as(usize, 3), sel.count);
    for (0..8) |i| try testing.expectEqual(i == 0 or i == 1 or i == 3, testBit(&bits, @intCast(i)));
    // The field `u` is not indexed: the condition binds nothing there.
    var other = textFilter("u", "running", .all);
    store.bindFlat(&other);
    try testing.expect(other.must[0].reads == .raw);

    // `any` reads every token's postings, a phrase the rarest token's, and
    // each candidate is decided on its text.
    try testing.expectEqual(@as(usize, 2), select(&store, &boundText(&store, "t", "late quiet", .any), &bits, 8).?.count);
    try testing.expectEqual(@as(usize, 1), select(&store, &boundText(&store, "t", "running late", .phrase), &bits, 8).?.count);
    try testing.expectEqual(@as(usize, 0), select(&store, &boundText(&store, "t", "late running", .phrase), &bits, 8).?.count);
    // A token the index has never seen: an empty selection.
    try testing.expectEqual(@as(usize, 0), select(&store, &boundText(&store, "t", "running zebra", .all), &bits, 8).?.count);

    // A rewrite: the old document's tokens no longer match it.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "walking")}), 3);
    try testing.expectEqual(@as(usize, 2), select(&store, &stemmed, &bits, 8).?.count);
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
    try testing.expectEqual(@as(usize, 1), select(&store, &all, &bits, 2).?.count);
    try testing.expect(testBit(&bits, 0));
    try testing.expectEqual(@as(usize, 2), select(&store, &boundText(&store, "t", "apple pear", .any), &bits, 2).?.count);
    try testing.expectEqual(@as(usize, 0), select(&store, &boundText(&store, "t", "apple green", .phrase), &bits, 2).?.count);
    // ... and once a rewrite makes it untrusted, from the stored text.
    try store.set(testing.allocator, 1, mapBytes(&m, &.{stringsEntry(&e, "t", &.{ "pear", "apple" })}), 3);
    try testing.expect(!store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 2), select(&store, &all, &bits, 2).?.count);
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
    try testing.expectEqual(@as(usize, 0), select(&store, &phrase, &bits, 1).?.count);
    // `all` and `any` need no positions.
    try testing.expectEqual(@as(usize, 1), select(&store, &boundText(&store, "t", "pear green", .all), &bits, 1).?.count);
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
    try testing.expectEqual(@as(usize, 0), select(&store, &keywordFilter("a", "old"), &bits, 1).?.count);
    try testing.expectEqual(@as(usize, 1), select(&store, &keywordFilter("a", "new"), &bits, 1).?.count);
    // A point whose payload was cleared drops out of every selection.
    try store.set(testing.allocator, 0, &.{}, 3);
    try testing.expectEqual(@as(usize, 0), select(&store, &keywordFilter("a", "new"), &bits, 1).?.count);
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
    try testing.expectEqual(@as(usize, 2), select(&store, &keywordFilter("a", "x"), &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b11), bits[0]);
    // Two conditions: the postings answer one of them, so the blobs still
    // decide, and only point 0 satisfies both.
    var both = keywordFilter("a", "x");
    try both.add(.must, .{ .key = "b", .match = .{ .keyword = "y" } });
    try testing.expectEqual(@as(usize, 1), select(&store, &both, &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b01), bits[0]);
    // A must_not is not answered by a posting either.
    var not_y = keywordFilter("a", "x");
    try not_y.add(.must_not, .{ .key = "b", .match = .{ .keyword = "y" } });
    try testing.expectEqual(@as(usize, 1), select(&store, &not_y, &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b10), bits[0]);

    // Rewriting 1 leaves its "x" posting stale: from here the blobs decide.
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e1, "a", value_string, "w")}), 3);
    try testing.expect(!store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 1), select(&store, &keywordFilter("a", "x"), &bits, 3).?.count);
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
    try testing.expectEqual(@as(usize, 200), select(&store, &keywordFilter("a", "dense"), &bits, 204).?.count);
    try testing.expectEqual(~@as(u64, 0), bits[0]);
    try testing.expectEqual(@as(u64, 0xff), bits[3]);
    try testing.expectEqual(@as(usize, 4), select(&store, &keywordFilter("a", "sparse"), &bits, 204).?.count);
    // Indexed but not yet published: the dense answer leaves it out, as
    // `has` leaves a list's out.
    const blob = mapBytes(&m, &.{entryBytes(&e, "a", value_string, "dense")});
    var framed: [64]u8 = undefined;
    const n = writeVarint(&framed, blob.len);
    @memcpy(framed[n..][0..blob.len], blob);
    try store.prepareIndexes(testing.allocator, 300, framed[0 .. n + blob.len]);
    try testing.expectEqual(@as(usize, 200), select(&store, &keywordFilter("a", "dense"), &bits, 301).?.count);
    // A bound below the points cuts the answer at the bound.
    try testing.expectEqual(@as(usize, 70), select(&store, &keywordFilter("a", "dense"), &bits, 70).?.count);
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
        try testing.expectEqual(@as(usize, 0), select(&store, &keywordFilter("a", "x"), &bits, 1).?.count);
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
        try testing.expectEqual(@as(usize, 0), select(&store, &keywordFilter("a", "x"), &bits, 1).?.count);
        try testing.expectEqual(@as(usize, 1), select(&store, &keywordFilter("a", "y"), &bits, 1).?.count);
    }
}

test "a refused oversized payload leaves the postings exact, by set or by merge" {
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "x")}), 3);
    // One entry of `max_blob` bytes, past it once framed. Its contents are
    // never read: the size alone refuses it.
    const big = try testing.allocator.alloc(u8, max_blob + 8);
    defer testing.allocator.free(big);
    @memset(big, 0);
    var w = wire.Writer.init(big);
    try w.tag(3, .length_delimited);
    try w.varint(max_blob);
    const entries = big[0 .. w.pos + max_blob];
    try testing.expectError(error.PayloadTooLarge, store.set(testing.allocator, 0, entries, 3));
    try testing.expectError(error.PayloadTooLarge, store.merge(testing.allocator, 0, entries, 3));
    try testing.expect(store.exact_postings.load(.acquire));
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
    var f1 = FlatFilter{};
    try f1.add(.must, .{ .key = "n", .match = .{ .integer = 1 } });
    var f2 = FlatFilter{};
    try f2.add(.must, .{ .key = "n", .match = .{ .integer = 2 } });
    try testing.expect(!store.matches(3, &f1));
    try testing.expect(store.matches(3, &f2));
    var bits: [1]u64 = undefined;
    try testing.expectEqual(@as(usize, 1), select(&store, &f2, &bits, 4).?.count);
    try testing.expectEqual(@as(usize, 0), select(&store, &f1, &bits, 4).?.count);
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
            const a = select(&store, &f, &one, 130).?;
            const b = select(&store, &f, &two, 130).?;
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

test "a rejected second text field leaves the first field and arena reusable" {
    var store = try Store.init(testing.allocator, 1);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 1);
    defer deleted.deinit(testing.allocator);
    for ([_][]const u8{ "a", "b" }) |key| try store.createTextIndex(testing.allocator, key, .{}, 0, &deleted);
    var a: [64]u8 = undefined;
    var b: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&a, "a", value_string, "apple")}), 3);
    const used = store.used;
    const first = store.field("a").?.index.text;
    const second = store.field("b").?.index.text;
    const apple = first.lookup("apple").?;
    const replacement = mapBytes(&m, &.{ entryBytes(&a, "a", value_string, "pear"), entryBytes(&b, "b", value_string, "banana") });
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    {
        second.gpa = failing.allocator();
        defer second.gpa = testing.allocator;
        try testing.expectError(error.OutOfMemory, store.set(testing.allocator, 0, replacement, 3));
    }
    try testing.expectEqual(used, store.used);
    try testing.expect(first.current(first.postingsOf(apple)[0]));
    try testing.expectEqual(0, first.postingsOf(first.lookup("pear").?).len);
    try testing.expectEqual(0, second.documents);
    try store.set(testing.allocator, 0, replacement, 3);
    try testing.expect(!first.current(first.postingsOf(apple)[0]));
    try testing.expectEqual(1, first.postingsOf(first.lookup("pear").?).len);
    try testing.expectEqual(1, second.documents);
}

test "indexed membership counts live points once through repeated writes and replacement" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v: pt.Vb = .{ .a = arena.allocator() };
    const blob = v.payload(&.{.{ "k", v.list(&.{ v.str("red"), v.str("blue") }) }});
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "k", .keyword, 0);
    for (0..3) |_| {
        try store.set(testing.allocator, 0, blob, 3);
        try testing.expectEqual(1, store.field("k").?.points);
    }
    try store.set(testing.allocator, 1, blob, 3);
    try testing.expectEqual(2, store.field("k").?.points);
    try store.set(testing.allocator, 1, &.{}, 3);
    try testing.expectEqual(1, store.field("k").?.points);
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    try testing.expectError(error.OutOfMemory, store.createIndex(failing.allocator(), "k", .integer, 2));
    try testing.expectEqual(Kind.keyword, store.field("k").?.kind());
    try testing.expectEqual(1, store.field("k").?.points);
    store.forgetPoint(0);
    try testing.expectEqual(0, store.field("k").?.points);
}

test "an except an index answers reads only the values it holds" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    const values = [_][]const u8{ v.str("blue"), v.int(1), v.dbl(2), v.list(&.{v.list(&.{v.str("blue")})}), v.list(&.{ v.str("red"), v.int(2) }) };
    for ([_]struct { filter_mod.Match, field_index_mod.ScalarKind, [5]bool }{
        .{ .{ .except_keywords = "\x0a\x03red" }, .keyword, .{ true, false, false, false, false } },
        .{ .{ .except_integers = "\x08\x01" }, .integer, .{ false, false, true, false, true } },
        // An index of another type leaves the condition to the payload.
        .{ .{ .except_integers = "\x08\x01" }, .keyword, .{ true, false, true, true, true } },
        // One that excludes nothing keeps to them too.
        .{ .{ .except_keywords = "" }, .keyword, .{ true, false, false, false, true } },
        .{ .{ .except_keywords = "" }, .uuid, @splat(false) },
        .{ .{ .except_integers = "" }, .integer, .{ false, true, true, false, true } },
    }) |case| {
        var store = try Store.init(testing.allocator, values.len);
        defer store.deinit(testing.allocator);
        for (values, 0..) |value, i| try store.set(testing.allocator, @intCast(i), v.payload(&.{.{ "k", value }}), 3);
        try store.createIndex(testing.allocator, "k", case[1], values.len);
        var f = FlatFilter{};
        try f.addPath(.must, .{ .key = "k", .match = case[0] });
        try testing.expect(f.needsBinding());
        store.bindFlat(&f);
        for (case[2], 0..) |want, off| try testing.expectEqual(want, store.matches(@intCast(off), &f));
    }
}

test "beside an index, is_empty and is_null read all the values a path reaches at once" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    const one = v.obj(&.{.{ "b", v.int(1) }});
    const none = v.obj(&.{.{ "b", pt.Vb.nul }});
    // One value of each, values only, a null only, nothing reached.
    const lists = [_][]const u8{ v.list(&.{ none, one }), v.list(&.{ one, one }), v.list(&.{none}), v.list(&.{}) };
    for ([_]struct { filter_mod.Match, [4]bool, [4]bool }{
        .{ .{ .is_empty = true }, .{ true, false, true, true }, .{ false, false, true, true } },
        .{ .{ .is_empty = false }, .{ true, true, false, false }, .{ true, true, false, false } },
        .{ .{ .is_null = true }, .{ true, false, true, false }, .{ true, false, true, false } },
        .{ .{ .is_null = false }, .{ true, true, false, true }, .{ false, true, false, true } },
    }) |case| {
        var store = try Store.init(testing.allocator, lists.len);
        defer store.deinit(testing.allocator);
        for (lists, 0..) |list, i| try store.set(testing.allocator, @intCast(i), v.payload(&.{.{ "a", list }}), 3);
        for ([_][4]bool{ case[1], case[2] }, 0..) |want, indexed| {
            if (indexed == 1) try store.createIndex(testing.allocator, "a[].b", .integer, lists.len);
            var f = FlatFilter{};
            try f.addPath(.must, .{ .key = "a[].b", .match = case[0] });
            store.bindFlat(&f);
            for (want, 0..) |expected, off| try testing.expectEqual(expected, store.matches(@intCast(off), &f));
        }
    }
}

test "a flat condition on a nested index is answered per element, but for a count, whatever is beside it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    const one = v.obj(&.{.{ "b", v.int(1) }});
    const elements = [_][]const u8{
        v.list(&.{ one, v.obj(&.{}) }),
        v.list(&.{ one, v.obj(&.{.{ "b", pt.Vb.nul }}) }),
        v.list(&.{v.obj(&.{.{ "b", pt.Vb.nul }})}),
        v.list(&.{}),
    };
    for (elements, 0..) |list, i| try store.set(testing.allocator, @intCast(i), v.payload(&.{.{ "a", list }}), 3);
    try store.createScopedIndex(testing.allocator, "a[].b", .{ .kind = .integer, .nested = true }, 4, null);
    for ([_]struct { filter_mod.Match, [4]bool }{
        .{ .{ .is_null = false }, .{ true, true, false, false } },
        .{ .{ .is_null = true }, .{ false, true, true, false } },
        .{ .{ .is_empty = true }, .{ true, true, true, false } },
        .{ .{ .values_count = filter_mod.ValuesCount.fromBounds(1, null, null, null) }, .{ false, true, true, true } },
    }) |case| {
        // Alone, then beside a condition that binds and holds everywhere.
        for ([_]bool{ false, true }) |beside| {
            var f = FlatFilter{};
            try f.addPath(.must, .{ .key = "a[].b", .match = case[0] });
            if (beside) try f.addPath(.must_not, .{ .key = "c", .match = .{ .integer = 7 } });
            if (f.needsBinding()) store.bindFlat(&f);
            for (case[1], 0..) |want, off| try testing.expectEqual(want, store.matches(@intCast(off), &f));
        }
    }
}

test "a uuid index compares UUIDs, not their spelling, unless a listed string is none" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    const lower = "5c4704cd-9098-4c78-a401-ac7d3f26735f";
    const upper = "{5C4704CD-9098-4C78-A401-AC7D3F26735F}";
    const other = "00000000-0000-4000-8000-000000000001";
    for ([_][]const u8{ lower, "5C4704CD90984C78A401AC7D3F26735F", other, "red" }, 0..) |s, i| {
        try store.set(testing.allocator, @intCast(i), v.payload(&.{.{ "k", v.str(s) }}), 3);
    }
    const cases = [_]struct { filter_mod.Match, [4]bool, [4]bool }{
        // The condition, its answer unindexed, its answer indexed.
        .{ .{ .keyword = upper }, @splat(false), .{ true, true, false, false } },
        .{ .{ .keyword = "red" }, .{ false, false, false, true }, .{ false, false, false, true } },
        .{ .{ .keywords = v.wrap(1, upper) }, @splat(false), .{ true, true, false, false } },
        .{ .{ .except_keywords = v.wrap(1, upper) }, @splat(true), .{ false, false, true, false } },
        .{ .{ .keywords = "\x0a\x03red\x0a\x24" ++ lower }, .{ true, false, false, true }, .{ true, false, false, true } },
    };
    for ([_]bool{ false, true }) |indexed| {
        if (indexed) try store.createIndex(testing.allocator, "k", .uuid, 4);
        for (cases) |case| {
            var f = FlatFilter{};
            try f.addPath(.must, .{ .key = "k", .match = case[0] });
            if (f.needsBinding()) store.bindFlat(&f);
            for (if (indexed) case[2] else case[1], 0..) |want, off| {
                try testing.expectEqual(want, store.matches(@intCast(off), &f));
            }
        }
    }
}

test "a text match ORed with another condition keeps both on a text index, and no posting answers it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 4);
    defer deleted.deinit(testing.allocator);
    const values = [_][]const u8{
        v.str("quiet run"),
        v.int(7),
        v.obj(&.{ .{ "lon", v.dbl(1) }, .{ "lat", v.dbl(1) } }),
        v.list(&.{ v.str("late"), v.int(3) }),
    };
    for (values, 0..) |value, i| try store.set(testing.allocator, @intCast(i), v.payload(&.{.{ "k", value }}), 3);
    const cases = [_]struct { filter_mod.Match, [4]bool }{
        .{ .{ .range = value_mod.Range.fromBounds(null, 5, null, null) }, .{ true, true, false, false } },
        .{ .{ .geo = .{ .radius = .{ .center = .{ .lon = 1, .lat = 1 }, .meters = 10 } } }, .{ true, false, true, false } },
    };
    for ([_]bool{ false, true }) |indexed| {
        if (indexed) try store.createTextIndex(testing.allocator, "k", .{}, 4, &deleted);
        for (cases) |case| {
            var f = textFilter("k", "run", .all);
            f.must[0].or_match = case[0];
            store.bindFlat(&f);
            try testing.expectEqual(indexed, f.must[0].reads == .text);
            for (case[1], 0..) |want, off| try testing.expectEqual(want, store.matches(@intCast(off), &f));
            var bits: [1]u64 = undefined;
            try testing.expect(select(&store, &f, &bits, 4) == null);
        }
    }
}

test "a nested filter reads the payload when a uuid index declines one of its strings" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    const id = "5c4704cd-9098-4c78-a401-ac7d3f26735f";
    for ([_]struct { stored: []const u8, match: filter_mod.Match, want: bool }{
        .{ .stored = id, .match = .{ .keyword = id }, .want = true },
        .{ .stored = id, .match = .{ .except_keywords = "" }, .want = true },
        .{ .stored = "xyz", .match = .{ .keyword = "xyz" }, .want = false },
        .{ .stored = "xyz", .match = .{ .keywords = v.wrap(1, "xyz") }, .want = false },
        .{ .stored = "xyz", .match = .{ .prefix = "x" }, .want = false },
    }) |case| {
        // 1.0 is the integer 1 to an integer index alone.
        const element = v.obj(&.{ .{ "b", v.dbl(1.0) }, .{ "u", v.str(case.stored) } });
        var store = try Store.init(testing.allocator, 1);
        defer store.deinit(testing.allocator);
        try store.set(testing.allocator, 0, v.payload(&.{.{ "a", v.list(&.{element}) }}), 3);
        try store.createScopedIndex(testing.allocator, "a[].b", .{ .kind = .integer, .nested = true }, 1, null);
        try store.createScopedIndex(testing.allocator, "a[].u", .{ .kind = .uuid, .nested = true }, 1, null);
        var t = filter_mod.TreeFilter{ .node_count = 3 };
        t.nodes[0] = .{ .clause = .must, .end = 3, .test_value = .{ .nested = try t.addArray("a") } };
        t.nodes[1] = .{ .clause = .must, .end = 2, .test_value = .{ .field = try t.addPath(.{ .key = "b", .match = .{ .integer = 1 } }) } };
        t.nodes[2] = .{ .clause = .must, .end = 3, .test_value = .{ .field = try t.addPath(.{ .key = "u", .match = case.match }) } };
        var f = filter_mod.Filter{ .tree = t };
        store.bindIndexes(&f);
        // SAFETY: a nested filter reads nothing of the point itself.
        try testing.expectEqual(case.want, f.matchesPoint(store.get(0), undefined));
    }
}

test "a nested index below an object answers per element too" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 1);
    defer store.deinit(testing.allocator);
    const list = v.list(&.{ v.obj(&.{.{ "c", v.int(1) }}), v.obj(&.{}) });
    try store.set(testing.allocator, 0, v.payload(&.{.{ "a", v.obj(&.{.{ "b", list }}) }}), 3);
    try store.createScopedIndex(testing.allocator, "a.b[].c", .{ .kind = .integer, .nested = true }, 1, null);
    var f = FlatFilter{};
    try f.addPath(.must, .{ .key = "a.b[].c", .match = .{ .is_empty = true } });
    store.bindFlat(&f);
    try testing.expect(store.matches(0, &f));
}

test "a nested filter reads an index only when one of elements serves all of it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    const blob = v.payload(&.{.{ "a", v.list(&.{v.obj(&.{.{ "b", v.dbl(1.0) }})}) }});
    const one = filter_mod.Match{ .integer = 1 };
    const filled = filter_mod.Match{ .is_empty = false };
    const single = filter_mod.Match{ .values_count = filter_mod.ValuesCount.fromBounds(2, null, null, null) };
    // 1.0 is the integer 1 to an integer index alone.
    for ([_]struct { nested: bool, beside: filter_mod.Match, want: bool }{
        .{ .nested = true, .beside = filled, .want = true },
        .{ .nested = true, .beside = single, .want = false },
        .{ .nested = false, .beside = filled, .want = false },
    }) |case| {
        var store = try Store.init(testing.allocator, 1);
        defer store.deinit(testing.allocator);
        try store.set(testing.allocator, 0, blob, 3);
        try store.createScopedIndex(testing.allocator, "a[].b", .{ .kind = .integer, .nested = case.nested }, 1, null);
        var t = filter_mod.TreeFilter{ .node_count = 3 };
        t.nodes[0] = .{ .clause = .must, .end = 3, .test_value = .{ .nested = try t.addArray("a") } };
        t.nodes[1] = .{ .clause = .must, .end = 2, .test_value = .{ .field = try t.addPath(.{ .key = "b", .match = one }) } };
        t.nodes[2] = .{ .clause = .must, .end = 3, .test_value = .{ .field = try t.addPath(.{ .key = "b", .match = case.beside }) } };
        var f = filter_mod.Filter{ .tree = t };
        store.bindIndexes(&f);
        // SAFETY: a nested filter reads nothing of the point itself.
        try testing.expectEqual(case.want, f.matchesPoint(store.get(0), undefined));
    }
}
