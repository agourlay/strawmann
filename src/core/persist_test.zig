const std = @import("std");
const testing = std.testing;

const collection = @import("collection.zig");
const Collection = collection.Collection;
const Status = collection.Status;
const storage = @import("storage.zig");
const ids = @import("ids.zig");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const dist = @import("../dist/dist.zig");
const Candidate = heap.Candidate;
const ExternalId = ids.ExternalId;

/// The shared test fixture lives with the type it builds. Duplicating it here
/// would mean two constructors drifting apart, which is exactly the split this
/// refactor was meant to avoid creating.
const makeCollection = collection.makeCollection;
const buildIndex = collection.buildIndex;
const scroll_mod = @import("scroll.zig");
const payload_mod = @import("payload.zig");
const wire = @import("../wire.zig");
const text = @import("../text/text.zig");
const tu = @import("../testing_util.zig");
const scrollFiltered = scroll_mod.scrollFiltered;
const search = collection.search;
const invalidateIndex = collection.invalidateIndex;
const idLess = scroll_mod.idLess;

const persist = @import("persist.zig");
const save = persist.save;
const load = persist.load;

fn snapshotFile(buf: []u8, dir: []const u8, name: []const u8) ![]const u8 {
    return std.mem.print(buf, "{s}/.strawmann-snapshot/{s}", .{ dir, name });
}

test "integer index capabilities survive a snapshot" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    try c.createPayloadIndexWithMode("a", .integer, .lookup_only);
    try c.createPayloadIndexWithMode("b", .integer, .range_only);
    try c.createPayloadIndex("c", .integer);

    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "integer_modes");
    try save(&c, dir);
    var restored = try load(testing.allocator, "test", dir, .pinned);
    defer restored.deinit();
    const store = &restored.payload;
    try testing.expect(store.orderKind("a", &.{}) == null);
    try testing.expect(store.keyIndexKinds("a", &.{}).integers);
    try testing.expect(store.orderKind("b", &.{}) == .integer);
    try testing.expect(!store.keyIndexKinds("b", &.{}).integers);
    const Empty = struct {
        pub fn posting(_: @This(), _: u32) void {
            unreachable;
        }
    };
    try testing.expect(!store.keyPostings("b", &.{}, .{ .integer = 1 }, Empty{}));
    try testing.expect(store.keyPostings("a", &.{}, .{ .integer = 1 }, Empty{}));
    try testing.expect(store.orderKind("c", &.{}) == .integer);
    try testing.expect(store.keyIndexKinds("c", &.{}).integers);
}

test "§6.4: a point moved by a vacuum reloads at its new offset" {
    var c = try makeCollection(8, .euclid, 1024);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7ae);
    try tu.upsertRandom(&c, prng.random(), 8, 0, 100);
    try buildIndex(&c, .serial, 1);
    for (0..50) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .serial, 1);
    var v = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try testing.expectEqual(@as(u32, 100), try c.upsert(.{ .num = 3 }, &v));

    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "vacuum-moved");
    // The lowered vacuum minimum is not persisted, so `save` refuses it.
    try testing.expectError(error.ConfigNotPersisted, save(&c, dir));
    c.config.vacuum_min_vector_number = (collection.Config{ .dim = 8, .metric = .euclid, .capacity = 1 }).vacuum_min_vector_number;
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();
    try testing.expectEqual(@as(?u32, 100), reloaded.id_space.lookup(.{ .num = 3 }));
    try testing.expectEqual(c.count(), reloaded.count());
    // A tombstone the vacuum left out is still left out after a reload.
    try testing.expect(reloaded.index.unlinked.isSet(10));
    try testing.expectEqual(@as(usize, 0), reloaded.index.deleted_since_build.load(.acquire));
}

test "§6.4: a tombstone the reloaded graph links counts toward the next vacuum" {
    var c = try makeCollection(8, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x7af);
    try tu.upsertRandom(&c, prng.random(), 8, 0, 100);
    try buildIndex(&c, .serial, 1);
    for (0..10) |i| _ = c.delete(.{ .num = i });
    try testing.expectEqual(@as(usize, 10), c.index.deleted_since_build.load(.acquire));

    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "linked-dead");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();
    try testing.expectEqual(@as(usize, 10), reloaded.index.deleted_since_build.load(.acquire));
    // Linked, so an upsert revives it in place, as before the save.
    try testing.expect(!reloaded.index.unlinked.isSet(3));
    var v = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try testing.expectEqual(@as(u32, 3), try reloaded.upsert(.{ .num = 3 }, &v));
}

test "a point revived in place at full capacity and saved before its rebuild is still due one" {
    const n = 40;
    var c = try makeCollection(4, .euclid, n);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var v = [_]f32{ 0, 0, 0, 1 };
    for (0..n) |i| {
        v[0] = @floatFromInt(i);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try buildIndex(&c, .serial, 1);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .serial, 1); // the vacuum
    c.config.vacuum_min_vector_number = 1000; // the default, which `save` asks for
    v[0] = 3;
    try testing.expectEqual(@as(u32, 3), try c.upsert(.{ .num = 3 }, &v));

    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "revived");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();
    try testing.expectEqual(@as(usize, 1), reloaded.index.revived_unlinked.load(.acquire));
    try testing.expect(collection.needsRebuild(&reloaded));
    try testing.expectEqual(.yellow, reloaded.status());
    // Deleted again before the rebuild, it is due none.
    try testing.expect(reloaded.delete(.{ .num = 3 }));
    try testing.expect(!collection.needsRebuild(&reloaded));
}

test "§6.4: a collection round-trips through save and load" {
    const dim = 32;
    const n = 500;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0x5a7e);
    const rnd = prng.random();
    for (0..n) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i * 3 }, &v);
    }
    _ = c.delete(.{ .num = 9 });
    try buildIndex(&c, .serial, 1);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "collection");
    try save(&c, dir);

    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();

    try testing.expectEqual(c.config.dim, reloaded.config.dim);
    try testing.expectEqual(c.config.metric, reloaded.config.metric);
    try testing.expectEqual(c.count(), reloaded.count());
    try testing.expectEqual(c.deleted.count(), reloaded.deleted.count());

    // Vectors identical, bit for bit.
    for (0..n) |i| {
        try testing.expectEqualSlices(f32, c.space.row(@intCast(i)), reloaded.space.row(@intCast(i)));
    }
    // External ids resolve to the same offsets.
    for (0..n) |i| {
        try testing.expectEqual(c.id_space.lookup(.{ .num = i * 3 }), reloaded.id_space.lookup(.{ .num = i * 3 }));
    }
    // §6.4: "no index rebuild", the graph came back, not rebuilt.
    try testing.expect(reloaded.index.graph != null);
    try testing.expectEqual(c.index.graph.?.checksum(), reloaded.index.graph.?.checksum());
    try testing.expectEqual(Status.green, reloaded.status());

    // And it answers queries identically.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);
    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var ab: [10]Candidate = undefined;
    var a_out = heap.TopK.init(&ab, 10);
    search(&c, &q, 128, .approximate, &scratch, &a_out);
    var bb: [10]Candidate = undefined;
    var b_out = heap.TopK.init(&bb, 10);
    search(&reloaded, &q, 128, .approximate, &scratch, &b_out);

    const ra = a_out.finish();
    const rb = b_out.finish();
    try testing.expectEqual(ra.len, rb.len);
    for (ra, rb) |x, y| {
        try testing.expectEqual(x.id, y.id);
        try testing.expectEqual(x.score, y.score);
    }
}

test "§6.4: payloads and the field indexes survive the round-trip" {
    var c = try makeCollection(4, .euclid, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    // `{ "a": "k<i % 3>" }` as wire map entries at field 3.
    var ebuf: [64]u8 = undefined;
    var nbuf: [8]u8 = undefined;
    for (0..30) |i| {
        var w = wire.Writer.init(&ebuf);
        const entry = try w.beginNested(3, 2);
        try w.writeStringField(1, "a");
        const val = try w.beginNested(2, 2);
        try w.writeStringField(payload_mod.value_string, try std.mem.print(&nbuf, "k{d}", .{i % 3}));
        try w.endNested(val);
        try w.endNested(entry);
        _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
    }
    // Point 5 has none.
    _ = try c.upsert(.{ .num = 5 }, &v);
    try c.createPayloadIndex("a", .keyword);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "payload");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();

    for (0..30) |i| {
        try testing.expectEqualSlices(u8, c.payload.get(@intCast(i)), reloaded.payload.get(@intCast(i)));
    }
    try testing.expectEqual(@as(usize, 0), reloaded.payload.get(5).len);
    try testing.expectEqual(@as(usize, 29), reloaded.payload.with_payload);
    // The index came back as a schema and was rebuilt into postings.
    try testing.expectEqual(@as(usize, 1), reloaded.payload.fields.items.len);
    try testing.expectEqualStrings("a", reloaded.payload.fields.items[0].name);
    var f = payload_mod.FlatFilter{};
    try f.add(.must, .{ .key = "a", .match = .{ .keyword = "k1" } });
    var bits: [1]u64 = undefined;
    const sel = payload_mod.select(&reloaded.payload, &f, &bits, 30).?;
    try testing.expectEqual(@as(usize, 10), sel.count);
    for (0..30) |i| try testing.expectEqual(i % 3 == 1, payload_mod.testBit(&bits, @intCast(i)));
}

test "§6.4: a float index survives the round-trip as its kind, rebuilt from the blobs" {
    var c = try makeCollection(4, .euclid, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    try c.createPayloadIndex("s", .float);
    // `{ "s": i / 4 }`, a double, with every third point an integer instead.
    var ebuf: [64]u8 = undefined;
    for (0..40) |i| {
        var w = wire.Writer.init(&ebuf);
        const entry = try w.beginNested(3, 2);
        try w.writeStringField(1, "s");
        const val = try w.beginNested(2, 2);
        if (i % 3 == 0) {
            try w.writeVarintFieldAlways(payload_mod.value_integer, i);
        } else {
            try w.tag(payload_mod.value_double, .fixed64);
            try w.fixed64(@bitCast(@as(f64, @floatFromInt(i)) / 4));
        }
        try w.endNested(val);
        try w.endNested(entry);
        _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
    }

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "payload-float");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();

    try testing.expectEqual(@as(usize, 1), reloaded.payload.fields.items.len);
    try testing.expectEqual(payload_mod.Kind.float, reloaded.payload.fields.items[0].kind());
    try testing.expectEqual(c.payload.fields.items[0].points, reloaded.payload.fields.items[0].points);
    var f = payload_mod.FlatFilter{};
    try f.add(.must, .{ .key = "s", .match = .{ .range = payload_mod.Range.fromBounds(null, 2, null, 9) } });
    var a_bits: [1]u64 = undefined;
    var b_bits: [1]u64 = undefined;
    const a = payload_mod.select(&c.payload, &f, &a_bits, 40).?;
    const b = payload_mod.select(&reloaded.payload, &f, &b_bits, 40).?;
    try testing.expectEqual(a.count, b.count);
    try testing.expectEqual(a_bits[0], b_bits[0]);
    for (0..40) |i| {
        const s: f64 = if (i % 3 == 0) @floatFromInt(i) else @as(f64, @floatFromInt(i)) / 4;
        try testing.expectEqual(s > 2 and s <= 9, payload_mod.testBit(&b_bits, @intCast(i)));
    }
}

test "§6.4: a datetime index and a nested-path index survive the round-trip, rebuilt from the blobs" {
    var c = try makeCollection(4, .euclid, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    try c.createPayloadIndex("d", .datetime);
    try c.createPayloadIndex("n[].k", .keyword);
    // `{ "d": "2024-01-01T00:00:<i>Z", "n": [{ "k": "k<i % 3>" }] }`.
    var ebuf: [256]u8 = undefined;
    var sbuf: [32]u8 = undefined;
    for (0..40) |i| {
        var w = wire.Writer.init(&ebuf);
        const d = try w.beginNested(3, 2);
        try w.writeStringField(1, "d");
        const dv = try w.beginNested(2, 2);
        try w.writeStringField(payload_mod.value_string, try std.fmt.bufPrint(&sbuf, "2024-01-01T00:00:{d:0>2}Z", .{i}));
        try w.endNested(dv);
        try w.endNested(d);
        const e = try w.beginNested(3, 2);
        try w.writeStringField(1, "n");
        const nv = try w.beginNested(2, 2);
        const list = try w.beginNested(payload_mod.value_list, 2);
        const elem = try w.beginNested(1, 2);
        const st = try w.beginNested(payload_mod.value_struct, 2);
        const f = try w.beginNested(1, 2);
        try w.writeStringField(1, "k");
        const kv = try w.beginNested(2, 2);
        try w.writeStringField(payload_mod.value_string, try std.fmt.bufPrint(&sbuf, "k{d}", .{i % 3}));
        try w.endNested(kv);
        try w.endNested(f);
        try w.endNested(st);
        try w.endNested(elem);
        try w.endNested(list);
        try w.endNested(nv);
        try w.endNested(e);
        _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
    }

    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "payload-datetime");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();

    try testing.expectEqual(@as(usize, 2), reloaded.payload.fields.items.len);
    try testing.expectEqual(payload_mod.Kind.datetime, reloaded.payload.fields.items[0].kind());
    try testing.expectEqualStrings("n[].k", reloaded.payload.fields.items[1].name);
    try testing.expectEqual(payload_mod.Kind.keyword, reloaded.payload.fields.items[1].kind());
    for (c.payload.fields.items, reloaded.payload.fields.items) |a, b| try testing.expectEqual(a.points, b.points);
    const base: i64 = 1_704_067_200;
    var dt = payload_mod.FlatFilter{};
    try dt.add(.must, .{ .key = "d", .match = .{ .datetime = payload_mod.DatetimeRange.fromBounds(
        .{ .secs = base + 30, .micros = 0 },
        .{ .secs = base + 10, .micros = 0 },
        null,
        null,
    ) } });
    var nk = payload_mod.FlatFilter{};
    try nk.addPath(.must, .{ .key = "n[].k", .match = .{ .keyword = "k1" } });
    for ([_]*const payload_mod.FlatFilter{ &dt, &nk }, 0..) |filter, which| {
        var a_bits: [1]u64 = undefined;
        var b_bits: [1]u64 = undefined;
        const a = payload_mod.select(&c.payload, filter, &a_bits, 40).?;
        const b = payload_mod.select(&reloaded.payload, filter, &b_bits, 40).?;
        try testing.expectEqual(a.count, b.count);
        try testing.expectEqual(a_bits[0], b_bits[0]);
        for (0..40) |i| {
            const want = if (which == 0) i > 10 and i < 30 else i % 3 == 1;
            try testing.expectEqual(want, payload_mod.testBit(&b_bits, @intCast(i)));
        }
    }
}

test "a text index keeps exact BM25 statistics through delete and the round-trip" {
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    var ebuf: [128]u8 = undefined;
    const bodies = [_][]const u8{ "alpha beta", "gamma", "Running dogs" };
    for (bodies, 0..) |body, i| {
        var w = wire.Writer.init(&ebuf);
        const entry = try w.beginNested(3, 2);
        try w.writeStringField(1, "body");
        const val = try w.beginNested(2, 2);
        try w.writeStringField(payload_mod.value_string, body);
        try w.endNested(val);
        try w.endNested(entry);
        _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
    }
    const opts = text.tokenizer.Options{ .english_stopwords = true, .english_stemmer = true };
    try c.createPayloadTextIndex("body", opts);
    var scratch = text.index.SearchScratch.init(testing.allocator);
    defer scratch.deinit();
    var storage_a: [4]heap.Candidate = undefined;
    var top = heap.TopK.init(&storage_a, 4);
    // Three documents; deleting the third leaves N 2 and avgdl 1.5, where
    // "alpha" scores qdrant/qdrant#11010's 0.609970.
    try testing.expect(c.delete(.{ .num = 2 }));
    try c.textSearch(&scratch, "body", "alpha", 1.2, 0.75, null, &top);
    const out = top.finish();
    try testing.expectEqual(@as(usize, 1), out.len);
    try testing.expectApproxEqRel(@as(f32, 0.609970), out[0].score, 1e-5);
    // A deleted point is never a hit, however its terms match.
    var storage_b: [4]heap.Candidate = undefined;
    var none = heap.TopK.init(&storage_b, 4);
    try c.textSearch(&scratch, "body", "run", 1.2, 0.75, null, &none);
    try testing.expectEqual(@as(usize, 0), none.finish().len);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "text-index");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();
    const f = reloaded.payload.field("body").?;
    try testing.expectEqual(payload_mod.Kind.text, f.kind());
    try testing.expectEqual(opts, f.index.text.opts);
    // Rebuilt from the blobs without the deleted point: the same score.
    var storage_c: [4]heap.Candidate = undefined;
    var again = heap.TopK.init(&storage_c, 4);
    try reloaded.textSearch(&scratch, "body", "alpha", 1.2, 0.75, null, &again);
    const back = again.finish();
    try testing.expectEqual(@as(usize, 1), back.len);
    try testing.expectEqual(out[0].score, back[0].score);
}

test "a filter-only text index reloads filter-only, ranking nothing" {
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    const opts = text.tokenizer.Options{ .kind = .code, .min_len = 2, .max_len = 8, .custom = "\x12\x04word", .lowercase = false, .scoring = false, .phrase_matching = true };
    try c.createPayloadTextIndex("body", opts);
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "text-filter-index");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();
    try testing.expect(opts.eql(reloaded.payload.field("body").?.index.text.opts));
    var scratch = text.index.SearchScratch.init(testing.allocator);
    defer scratch.deinit();
    var storage_a: [4]heap.Candidate = undefined;
    var top = heap.TopK.init(&storage_a, 4);
    try testing.expectError(error.NoTextIndex, reloaded.textSearch(&scratch, "body", "alpha", 1.2, 0.75, null, &top));
}

test "§6.4: hnsw_m, ef_construct and both id kinds survive the round-trip" {
    // `load` built its `Config` with default `hnsw_m` / `hnsw_ef_construct`,
    // so a collection created at m=24 came back as m=16 wearing a m=24
    // graph, and its next rebuild silently changed shape. And `ids.bin` was
    // the raw bytes of a Zig tagged union, a layout no format owns.
    const dim = 8;
    var c = try Collection.init(testing.allocator, "cfg", .{
        .dim = dim,
        .metric = .dot,
        .capacity = 128,
        .hnsw_m = 24,
        .hnsw_ef_construct = 77,
    });
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for (0..30) |i| {
        v[0] = @floatFromInt(i);
        // Alternate the two `PointId` kinds, with a uuid whose high and low
        // halves differ so a truncated payload would be caught.
        const id: ExternalId = if (i % 2 == 0) .{ .num = i * 7 } else .{ .uuid = (@as(u128, i) << 64) | 0xabcd };
        _ = try c.upsert(id, &v);
    }
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, 24), c.index.graph.?.params.m);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "config");
    try save(&c, dir);
    var reloaded = try load(testing.allocator, "cfg", dir, .pinned);
    defer reloaded.deinit();

    try testing.expectEqual(@as(usize, 24), reloaded.config.hnsw_m);
    try testing.expectEqual(@as(usize, 77), reloaded.config.hnsw_ef_construct);
    try testing.expectEqual(@as(usize, 24), reloaded.index.graph.?.params.m);
    try testing.expectEqual(@as(usize, 77), reloaded.index.graph.?.params.ef_construct);
    for (0..30) |i| {
        const id: ExternalId = if (i % 2 == 0) .{ .num = i * 7 } else .{ .uuid = (@as(u128, i) << 64) | 0xabcd };
        try testing.expectEqual(@as(?u32, @intCast(i)), reloaded.id_space.lookup(id));
        try testing.expect(reloaded.id_space.external(@intCast(i)).eql(id));
    }
    // A rebuild after reload keeps the shape it was created with.
    invalidateIndex(&reloaded);
    reloaded.index.state.store(.absent, .release);
    try buildIndex(&reloaded, .serial, 1);
    try testing.expectEqual(@as(usize, 24), reloaded.index.graph.?.params.m);
}

test "§6.4: a save over an earlier one leaves none of its optional files behind" {
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "resave");
    var v = [_]f32{ 1, 0, 0, 0 };
    // A: a graph, a payload and an index.
    {
        var a = try makeCollection(4, .euclid, 64);
        defer a.deinit();
        var ebuf: [64]u8 = undefined;
        for (0..20) |i| {
            var w = wire.Writer.init(&ebuf);
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "a");
            const val = try w.beginNested(2, 2);
            try w.writeStringField(payload_mod.value_string, "x");
            try w.endNested(val);
            try w.endNested(entry);
            v[1] = @floatFromInt(i);
            _ = try a.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
        }
        try a.createPayloadIndex("a", .keyword);
        try buildIndex(&a, .serial, 1);
        try save(&a, dir);
    }
    // B: none of them, saved into the same dir.
    var b = try makeCollection(4, .euclid, 64);
    defer b.deinit();
    for (0..5) |i| {
        v[1] = @floatFromInt(i);
        _ = try b.upsert(.{ .num = i }, &v);
    }
    {
        const original = b.alloc;
        defer b.alloc = original;
        var failing = testing.FailingAllocator.init(original, .{ .fail_index = 0 });
        b.alloc = failing.allocator();
        try testing.expectError(error.OutOfMemory, save(&b, dir));
        var preserved = try load(testing.allocator, "test", dir, .pinned);
        defer preserved.deinit();
        try testing.expectEqual(@as(usize, 20), preserved.count());
        try testing.expect(preserved.index.graph != null);
        try testing.expectEqual(@as(usize, 20), preserved.payload.with_payload);
    }
    try save(&b, dir);

    var reloaded = try load(testing.allocator, "test", dir, .pinned);
    defer reloaded.deinit();
    try testing.expectEqual(@as(usize, 5), reloaded.count());
    try testing.expect(reloaded.index.graph == null);
    try testing.expectEqual(@as(usize, 0), reloaded.payload.with_payload);
    try testing.expectEqual(@as(usize, 0), reloaded.payload.fields.items.len);
}

test "§6.4: a truncated deleted.bits is refused, not read as random tombstones" {
    // The bitmap was read into uninitialised words with the byte count
    // ignored, the one file in `load` that did not return `ShortFile`.
    var c = try makeCollection(4, .dot, 256);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..10) |i| _ = try c.upsert(.{ .num = i }, &v);
    _ = c.delete(.{ .num = 3 });

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "short-deleted");
    try save(&c, dir);
    var pbuf: [512]u8 = undefined;
    const p = try snapshotFile(&pbuf, dir, "deleted.bits");
    const fd = try storage.openSized(p, 0, false);
    // Keep the header and one byte of bitmap: a plausible, short file.
    _ = std.os.linux.ftruncate(fd, storage.header_size + 1);
    storage.closeFd(fd);

    try testing.expectError(error.ShortFile, load(testing.allocator, "test", dir, .pinned));
}

test "a missing or inconsistent deletion bitmap cannot revive a deleted point" {
    var c = try makeCollection(4, .dot, 8);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expect(c.delete(.{ .num = 1 }));
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "deleted-missing");
    try save(&c, dir);
    var pbuf: [512]u8 = undefined;
    const path = try snapshotFile(&pbuf, dir, "deleted.bits");
    const fd = try storage.openSized(path, 0, false);
    {
        defer storage.closeFd(fd);
        try storage.writeData(fd, &@as([8]u8, @splat(0)));
    }
    try testing.expectError(error.Mismatch, load(testing.allocator, "test", dir, .pinned));
    storage.removeFile(path);
    try testing.expectError(error.FileNotFound, load(testing.allocator, "test", dir, .pinned));
}

test "an optional file that is there but cannot be opened fails the load" {
    // It read as absent, and the collection came back without its payloads,
    // its schema or its graph.
    const linux = std.os.linux;
    var c = try makeCollection(4, .dot, 8);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &v);
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "unreadable");
    var pbuf: [512]u8 = undefined;
    for ([_][]const u8{ "payload.bin", "payload.schema", "graph.bin" }) |name| {
        try save(&c, dir);
        const path = try snapshotFile(&pbuf, dir, name);
        storage.removeFile(path);
        {
            var ok = try load(testing.allocator, "test", dir, .pinned);
            ok.deinit();
        }
        // A link to itself, which not even root can open.
        var zbuf: [512]u8 = undefined;
        const z = storage.pathZ(&zbuf, path).?;
        try testing.expectEqual(.SUCCESS, linux.errno(linux.symlink(z, z)));
        defer storage.removeFile(path);
        try testing.expectError(error.OpenFailed, load(testing.allocator, "test", dir, .pinned));
    }
}

test "§6.4: a tombstone past the point count is refused, not counted" {
    var c = try makeCollection(4, .dot, 256);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..10) |i| _ = try c.upsert(.{ .num = i }, &v);
    _ = c.delete(.{ .num = 3 });

    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "deleted-past-n");
    try save(&c, dir);
    var pbuf: [512]u8 = undefined;
    const p = try snapshotFile(&pbuf, dir, "deleted.bits");
    const fd = try storage.openSized(p, 0, false);
    // Bit 100: inside the capacity, past the ten points. The header's CRC
    // covers only the header, so nothing else notices.
    const byte = [_]u8{1 << 4};
    _ = std.os.linux.pwrite(fd, &byte, 1, storage.header_size + 100 / 8);
    storage.closeFd(fd);

    try testing.expectError(error.Mismatch, load(testing.allocator, "test", dir, .pinned));
}

test "a quantized collection is refused by save rather than reloaded as fp32" {
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..10) |i| {
        v[1] = @floatFromInt(i);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    // Configured but not yet built is refused too: the collection would
    // reload as one that never asked.
    c.quant_mode = .scalar;
    var q_buf: [128]u8 = undefined;
    const q_dir = storage.testPath(&q_buf, "quant-refused");
    try testing.expectError(error.QuantizedNotPersisted, save(&c, q_dir));
    try buildIndex(&c, .serial, 1);
    try testing.expectError(error.QuantizedNotPersisted, save(&c, q_dir));
}

test "save refuses what it would drop: a sparse space, multivectors, unpersisted config" {
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "unpersisted-refused");
    {
        var c = try Collection.init(testing.allocator, "t", .{ .dim = 4, .metric = .dot, .capacity = 8, .sparse_name = "sp" });
        defer c.deinit();
        try testing.expectError(error.SparseNotPersisted, save(&c, dir));
    }
    {
        var c = try Collection.init(testing.allocator, "t", .{ .dim = 4, .metric = .dot, .capacity = 8, .multivector = true });
        defer c.deinit();
        try testing.expectError(error.MultivectorNotPersisted, save(&c, dir));
    }
    {
        var c = try Collection.init(testing.allocator, "t", .{ .dim = 4, .metric = .dot, .capacity = 8, .hnsw_payload_m = 0 });
        defer c.deinit();
        try testing.expectError(error.ConfigNotPersisted, save(&c, dir));
    }
    const unsupported = [_]collection.Config{
        .{ .dim = 4, .metric = .dot, .capacity = 8, .dense_map = true },
        .{ .dim = 4, .metric = .dot, .capacity = 8, .rescoring = .by_segment },
        .{ .dim = 4, .metric = .dot, .capacity = 8, .extra = &.{.{ .name = "x", .kind = .{ .dense = .{ .dim = 2, .metric = .dot } } }} },
        .{ .dim = 4, .metric = .dot, .capacity = 8, .strict_enabled = true, .max_query_limit = 3 },
        .{ .dim = 4, .metric = .dot, .capacity = 8, .metadata = "\x00" },
        // Where the bytes live: `load` would bring each back pinned.
        .{ .dim = 4, .metric = .dot, .capacity = 8, .placement = .cold, .dir = "/tmp" },
        .{ .dim = 4, .metric = .dot, .capacity = 8, .graph_placement = .cold, .dir = "/tmp" },
        .{ .dim = 4, .metric = .dot, .capacity = 8, .huge_pages = false },
    };
    for (unsupported) |cfg| {
        var c = try Collection.init(testing.allocator, "t", cfg);
        defer c.deinit();
        try testing.expectError(error.ConfigNotPersisted, save(&c, dir));
    }
}

test "§6.4: a cosine collection records that it stored normalised vectors" {
    const dim = 16;
    var c = try makeCollection(dim, .cosine, 64);
    defer c.deinit();
    var v = [_]f32{ 3, 4 } ++ @as([14]f32, @splat(0));
    _ = try c.upsert(.{ .num = 1 }, &v);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "cosine");
    try save(&c, dir);

    var pbuf: [512]u8 = undefined;
    const p = try snapshotFile(&pbuf, dir, "vectors.bin");
    const fd = try storage.openSized(p, 0, false);
    defer storage.closeFd(fd);
    const h = try storage.readHeader(fd, .vectors);
    // Without this flag a reader would normalise already-normalised data a
    // second time, which for most vectors is a no-op thanks to §8.3's
    // short-circuit, and for the rest is silent corruption.
    try testing.expect(h.flags & storage.Header.Flags.normalised != 0);

    var reloaded = try load(testing.allocator, "c", dir, .pinned);
    defer reloaded.deinit();
    try testing.expectApproxEqAbs(@as(f32, 0.6), reloaded.space.row(0)[0], 1e-6);
}

test "§8.7: a corrupted graph file is refused rather than silently degrading recall" {
    const dim = 8;
    var c = try makeCollection(dim, .dot, 128);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    for (0..50) |i| {
        v[i % dim] = @floatFromInt(i);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try buildIndex(&c, .serial, 1);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "corrupt");
    var pbuf: [512]u8 = undefined;

    const poke = struct {
        fn f(path: []const u8, off: usize, word: u32) !void {
            const fd = try storage.openSized(path, 0, false);
            defer storage.closeFd(fd);
            var bytes: [4]u8 = undefined;
            std.mem.writeInt(u32, &bytes, word, .little);
            _ = std.os.linux.pwrite(fd, &bytes, 4, @intCast(off));
        }
        fn peek(path: []const u8, off: usize) !u32 {
            const fd = try storage.openSized(path, 0, false);
            defer storage.closeFd(fd);
            var bytes: [4]u8 = undefined;
            _ = std.os.linux.pread(fd, &bytes, 4, @intCast(off));
            return std.mem.readInt(u32, &bytes, .little);
        }
    };

    const g = c.index.graph.?;
    const w = @sizeOf(u32);
    const upper_off = storage.header_size + g.level0.len * w;
    const offsets_off = upper_off + g.upper_neighbours.len * w;
    const levels_off = offsets_off + g.upper_offsets.len * w;

    // A neighbour id that names no node. Structural, so it is refused by
    // `validateGraph` before the checksum: the checksum walks every neighbour
    // list, so an id it cannot dereference has to be caught ahead of it.
    {
        try save(&c, dir);
        const p = try snapshotFile(&pbuf, dir, "graph.bin");
        try poke.f(p, storage.header_size + 16, 0xefbeadde);
        try testing.expectError(error.GraphCorrupt, load(testing.allocator, "c", dir, .pinned));
    }

    // A CSR base offset that points outside the arena. This is the one that
    // used to crash: `Graph.checksum` walks `neighbours(node, lvl)` up to
    // `node_levels[node]`, and `upperSlice` slices
    // `upper_neighbours[upper_offsets[node] + (lvl - 1) * m ..][0..m]` with no
    // bounds check, so the checksum meant to catch the corruption was itself
    // the out-of-bounds read: a panic here, a wild read in ReleaseFast.
    {
        var node: u32 = 0;
        while (node < g.count and g.node_levels[node] == 0) node += 1;
        // The fixture must contain a node with an upper level, or this case
        // corrupts a row nothing reads and passes for the wrong reason.
        try testing.expect(node < g.count);
        try save(&c, dir);
        const p = try snapshotFile(&pbuf, dir, "graph.bin");
        try poke.f(p, offsets_off + node * w, 0xffff0000);
        try testing.expectError(error.GraphCorrupt, load(testing.allocator, "c", dir, .pinned));
    }

    // A level that does not match the CSR the file also carries: in range, so
    // it is the layout check rather than the range check that refuses it.
    {
        try save(&c, dir);
        const p = try snapshotFile(&pbuf, dir, "graph.bin");
        const orig = try poke.peek(p, levels_off);
        const swapped: u32 = (orig & 0xffffff00) | @as(u32, if (orig & 0xff == 1) 2 else 1);
        try poke.f(p, levels_off, swapped);
        try testing.expectError(error.GraphCorrupt, load(testing.allocator, "c", dir, .pinned));
    }

    // And a corruption that is structurally fine: one valid neighbour id
    // replaced by another. Nothing but the checksum can see this one, which is
    // what §8.7 option (b) is for.
    {
        try save(&c, dir);
        const p = try snapshotFile(&pbuf, dir, "graph.bin");
        const orig = try poke.peek(p, storage.header_size + 16);
        try poke.f(p, storage.header_size + 16, @intCast((@as(u64, orig) + 1) % 50));
        try testing.expectError(error.GraphChecksumMismatch, load(testing.allocator, "c", dir, .pinned));
    }

    // The untouched file still loads, so the cases above are refusals of the
    // corruption rather than of the format.
    {
        try save(&c, dir);
        var reloaded = try load(testing.allocator, "c", dir, .pinned);
        defer reloaded.deinit();
        try testing.expectEqual(g.checksum(), reloaded.index.graph.?.checksum());
    }
}

test "§6.4: a header whose count exceeds its capacity is refused, not read past the arena" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..8) |i| _ = try c.upsert(.{ .num = i }, &v);
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "overcount");
    try save(&c, dir);

    // Rewrite the vectors header with a count past its capacity and a
    // repaired CRC, which is what `load` used to trust: it sliced
    // `arena[0..count * stride]` past the arena's end.
    var pbuf: [512]u8 = undefined;
    const p = try snapshotFile(&pbuf, dir, "vectors.bin");
    const fd = try storage.openSized(p, 0, false);
    var h = try storage.readHeader(fd, .vectors);
    h.count = h.capacity + 1;
    try storage.writeHeader(fd, &h);
    storage.closeFd(fd);
    try testing.expectError(error.Mismatch, load(testing.allocator, "c", dir, .pinned));
}

test "a rebuild retires the old graph rather than freeing it under a search" {
    // The use-after-free this guards: `search` reads `index_state` with acquire
    // ordering and *then* dereferences `graph`. A rebuild that freed the old
    // graph between those two steps would pull it out from under a traversal
    // already in progress, reachable by W11 ("mixed read/write").
    const dim = 16;
    var c = try makeCollection(dim, .euclid, 512);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xf1f1);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 200);

    try buildIndex(&c, .serial, 1);
    const first = c.index.graph.?;
    try testing.expectEqual(@as(usize, 0), c.index.retired_graphs.items.len);

    // A second build must publish a new graph and retire the old one, and
    // must *not* free it while a search could still be traversing it. The
    // guard stands in for that search, which is what the title has always
    // claimed and what this test did not previously establish: without it the
    // rebuild now reclaims the old graph immediately, and the reads below
    // would be a use-after-free rather than an assertion.
    const guard = collection.SearchGuard.begin(&c);
    invalidateIndex(&c);
    try buildIndex(&c, .serial, 1);
    try testing.expect(c.index.graph.? != first);
    try testing.expectEqual(@as(usize, 1), c.index.retired_graphs.items.len);
    try testing.expectEqual(first, c.index.retired_graphs.items[0]);

    // The retired graph is still readable, that is the whole point.
    try testing.expect(first.count > 0);
    try testing.expect(first.entry_point != hnsw.empty_neighbour);
    guard.end();

    // And the live graph answers queries.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 512, 128);
    defer scratch.deinit(testing.allocator);
    var buf: [10]Candidate = undefined;
    var out = heap.TopK.init(&buf, 10);
    search(&c, c.space.row(3), 64, .approximate, &scratch, &out);
    try testing.expectEqual(@as(usize, 10), out.finish().len);
}

test "§12 scroll pages through id order, not arrival order" {
    // Arrival order is deliberately not id order: walking the arena directly
    // would pass a test that uploads sequentially, which is what bfb does by
    // default, and produce silently wrong pages for anyone else.
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    const arrival = [_]u64{ 50, 10, 40, 20, 30 };
    for (arrival) |id| _ = try c.upsert(.{ .num = id }, &v);

    var buf: [8]ExternalId = undefined;
    const page = try scrollFiltered(&c, null, null, buf[0..2]);
    try testing.expectEqual(@as(usize, 2), page.ids.len);
    try testing.expectEqual(@as(u64, 10), page.ids[0].num);
    try testing.expectEqual(@as(u64, 20), page.ids[1].num);
    try testing.expectEqual(@as(u64, 30), page.next.?.num);

    // Resuming from the cursor repeats nothing and skips nothing.
    const page2 = try scrollFiltered(&c, page.next, null, buf[0..2]);
    try testing.expectEqual(@as(u64, 30), page2.ids[0].num);
    try testing.expectEqual(@as(u64, 40), page2.ids[1].num);

    const page3 = try scrollFiltered(&c, page2.next, null, buf[0..2]);
    try testing.expectEqual(@as(usize, 1), page3.ids.len);
    try testing.expectEqual(@as(u64, 50), page3.ids[0].num);
    try testing.expectEqual(@as(?ExternalId, null), page3.next);
}

test "scroll walks the whole collection exactly once" {
    var c = try makeCollection(4, .dot, 512);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    // Sparse, shuffled id space.
    var prng = std.Random.DefaultPrng.init(0xabc);
    const rnd = prng.random();
    var expected: [200]u64 = undefined;
    for (&expected, 0..) |*e, i| e.* = @as(u64, i) * 7 + rnd.uintLessThan(u64, 5);
    var shuffled = expected;
    rnd.shuffle(u64, &shuffled);
    var inserted: usize = 0;
    for (shuffled) |id| {
        _ = c.upsert(.{ .num = id }, &v) catch continue;
        inserted += 1;
    }

    var seen = std.ArrayList(u64).empty;
    defer seen.deinit(testing.allocator);
    var buf: [7]ExternalId = undefined;
    var cursor: ?ExternalId = null;
    var pages: usize = 0;
    while (true) {
        const p = try scrollFiltered(&c, cursor, null, &buf);
        for (p.ids) |id| try seen.append(testing.allocator, id.num);
        pages += 1;
        try testing.expect(pages < 1000); // no infinite paging
        cursor = p.next orelse break;
    }
    try testing.expectEqual(c.count(), seen.items.len);
    // Strictly ascending: no repeats, no regressions.
    for (seen.items[1..], seen.items[0 .. seen.items.len - 1]) |cur, prev| {
        try testing.expect(cur > prev);
    }
}

test "scroll skips tombstones and never hands back a dead cursor" {
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..20) |i| _ = try c.upsert(.{ .num = i }, &v);
    // A long run of tombstones straddling a page boundary: a cursor pointing at
    // a deleted point would yield a page that looks like the end of the
    // collection when it is not.
    for (2..15) |i| _ = c.delete(.{ .num = i });

    var buf: [2]ExternalId = undefined;
    var seen = std.ArrayList(u64).empty;
    defer seen.deinit(testing.allocator);
    var cursor: ?ExternalId = null;
    while (true) {
        const p = try scrollFiltered(&c, cursor, null, &buf);
        for (p.ids) |id| try seen.append(testing.allocator, id.num);
        cursor = p.next orelse break;
    }
    try testing.expectEqual(@as(usize, 7), seen.items.len);
    for (seen.items) |id| try testing.expect(id < 2 or id >= 15);
}

test "upsert invalidates a cached scroll order" {
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for ([_]u64{ 10, 30 }) |id| _ = try c.upsert(.{ .num = id }, &v);

    var buf: [8]ExternalId = undefined;
    _ = try scrollFiltered(&c, null, null, &buf); // caches the order
    _ = try c.upsert(.{ .num = 20 }, &v);

    const p = try scrollFiltered(&c, null, null, &buf);
    try testing.expectEqual(@as(usize, 3), p.ids.len);
    try testing.expectEqual(@as(u64, 20), p.ids[1].num);
}

test "idLess is a total order across both PointId variants" {
    try testing.expect(idLess(.{ .num = 1 }, .{ .num = 2 }));
    try testing.expect(!idLess(.{ .num = 2 }, .{ .num = 1 }));
    try testing.expect(!idLess(.{ .num = 1 }, .{ .num = 1 }));
    // Numeric before uuid, by stated convention.
    try testing.expect(idLess(.{ .num = std.math.maxInt(u64) }, .{ .uuid = 0 }));
    try testing.expect(!idLess(.{ .uuid = 0 }, .{ .num = 0 }));
    try testing.expect(idLess(.{ .uuid = 1 }, .{ .uuid = 2 }));
}

test "§6.4: every storage datatype round-trips, and the header carries which" {
    const dim = 32;
    const n = 200;
    for ([_]dist.Datatype{ .float32, .float16, .uint8 }) |dt| {
        var c = try collection.makeCollectionDt(dim, .euclid, dt, 512);
        defer c.deinit();

        var prng = std.Random.DefaultPrng.init(0x0d7 + @as(u64, @backingInt(dt)));
        const rnd = prng.random();
        for (0..n) |i| {
            var v: [dim]f32 = undefined;
            // In u8's range so the same corpus survives every datatype and the
            // comparison below is about persistence, not about clamping.
            for (&v) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 200));
            _ = try c.upsert(.{ .num = i }, &v);
        }
        try buildIndex(&c, .serial, 1);

        var dir_buf: [128]u8 = undefined;

        const dir = storage.testPath(&dir_buf, "datatype");
        try save(&c, dir);
        var reloaded = try load(testing.allocator, "test", dir, .pinned);
        defer reloaded.deinit();

        // The datatype survives, and with it the only way to read the arena.
        try testing.expectEqual(dt, reloaded.config.datatype);
        try testing.expectEqual(c.space.stride, reloaded.space.stride);
        try testing.expectEqualSlices(
            u8,
            c.space.arena[0 .. n * c.space.stride],
            reloaded.space.arena[0 .. n * reloaded.space.stride],
        );

        // And the reloaded collection answers the same as the original, which
        // is the property a byte comparison alone does not establish.
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 200));
        var ab: [8]Candidate = undefined;
        var bb: [8]Candidate = undefined;
        var before = heap.TopK.init(&ab, 5);
        var after = heap.TopK.init(&bb, 5);
        collection.bruteForce(&c, &q, &before);
        collection.bruteForce(&reloaded, &q, &after);
        const x = before.finish();
        const y = after.finish();
        try testing.expectEqual(x.len, y.len);
        for (x, y) |bx, by| {
            try testing.expectEqual(bx.id, by.id);
            try testing.expectEqual(bx.score, by.score);
        }
    }
}

test "a header whose stride does not match the layout is refused" {
    // The stride in the header is the writer's row pitch. Reading a file
    // written with a different `row_align` (or a different element size) as
    // if it matched this build would place every row past the first at the
    // wrong offset and score garbage with no error, so the mismatch has to be
    // a refusal.
    var c = try collection.makeCollectionDt(8, .dot, .float32, 16);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    _ = try c.upsert(.{ .num = 1 }, &v);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "bad-stride");
    try save(&c, dir);

    var pbuf: [512]u8 = undefined;
    const path = try snapshotFile(&pbuf, dir, "vectors.bin");
    const fd = try storage.openSized(path, 0, false);
    var h = try storage.readHeader(fd, .vectors);
    // As written, the header agrees with the layout, and loads.
    try testing.expectEqual(collection.strideFor(8, .float32), @as(usize, @intCast(h.stride)));
    // A stride that is a plausible pitch (dim * 4, unpadded) but not ours.
    h.stride = 32;
    h.header_crc = h.computeCrc();
    try storage.writeHeader(fd, &h);
    storage.closeFd(fd);

    try testing.expectError(error.StrideMismatch, load(testing.allocator, "test", dir, .pinned));
}

test "a header naming an unknown datatype is refused, not read as fp32" {
    // The failure this guards is not a crash, it is a full result set computed
    // by reading f16 pairs as f32: plausible, wrong, and silent.
    var c = try collection.makeCollectionDt(8, .dot, .float16, 16);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    _ = try c.upsert(.{ .num = 1 }, &v);

    var dir_buf: [128]u8 = undefined;

    const dir = storage.testPath(&dir_buf, "bad-datatype");
    try save(&c, dir);

    // Corrupt only the datatype byte, then repair the CRC so the file is
    // otherwise valid: without the CRC repair this would fail for the wrong
    // reason and prove nothing about the datatype check.
    var pbuf: [512]u8 = undefined;
    const path = try snapshotFile(&pbuf, dir, "vectors.bin");
    const fd = try storage.openSized(path, 0, false);
    var h = try storage.readHeader(fd, .vectors);
    h.datatype = 99;
    h.header_crc = h.computeCrc();
    try storage.writeHeader(fd, &h);
    storage.closeFd(fd);

    try testing.expectError(error.BadDatatype, load(testing.allocator, "test", dir, .pinned));
}

test "every kind of payload index and its settings survive a snapshot" {
    const pt = @import("payload_testing.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = pt.Vb{ .a = arena.allocator() };
    var c = try makeCollection(2, .dot, 64);
    defer c.deinit();
    const names = [_][]const u8{ "k", "i", "f", "g", "d", "b", "u", "a[].z" };
    const kinds = [_]payload_mod.ScalarKind{ .keyword, .integer, .float, .geo, .datetime, .boolean, .uuid, .keyword };
    for (names, kinds, 0..) |name, kind, i|
        try c.payload.createScopedIndex(c.alloc, name, .{ .kind = kind, .tenant = i == 0, .nested = i == 7 }, 0, null);
    try c.createPayloadTextIndex("t", .{ .phrase_matching = true, .custom = "\x0a\x03foo", .min_len = 2, .max_len = 9, .kind = .prefix, .lowercase = false });
    for (0..10) |i| {
        var vec = [_]f32{ @floatFromInt(i), 1 };
        _ = try c.upsertWithPayload(.{ .num = i }, &vec, v.payload(&.{
            .{ "k", v.str("x") },
            .{ "i", v.int(@intCast(i)) },
            .{ "f", v.dbl(1.5) },
            .{ "g", v.obj(&.{ .{ "lon", v.dbl(1) }, .{ "lat", v.dbl(2) } }) },
            .{ "d", v.str("2024-01-01T00:00:00Z") },
            .{ "b", if (i % 2 == 0) "\x28\x00" else "\x28\x01" },
            .{ "u", v.str("550e8400-e29b-41d4-a716-446655440000") },
            .{ "a", v.list(&.{v.obj(&.{.{ "z", v.str("q") }})}) },
            .{ "t", v.str("hello foo world") },
        }), 3);
    }
    _ = c.delete(.{ .num = 4 });
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "index_kinds");
    try save(&c, dir);
    var restored = try load(testing.allocator, "test", dir, .pinned);
    defer restored.deinit();
    try testing.expectEqual(names.len + 1, restored.payload.fields.items.len);
    for (c.payload.fields.items, restored.payload.fields.items) |a, b| {
        errdefer std.debug.print("{s}\n", .{a.name});
        try testing.expectEqualStrings(a.name, b.name);
        try testing.expectEqual(a.kind(), b.kind());
        try testing.expect(a.points > 0);
        try testing.expectEqual(a.points, b.points);
        try testing.expectEqual(a.nested, b.nested);
        try testing.expectEqual(a.tenant, b.tenant);
        if (a.index != .text) continue;
        try testing.expect(a.index.text.opts.eql(b.index.text.opts));
        try testing.expectEqual(a.index.text.total_tokens, b.index.text.total_tokens);
    }
}
