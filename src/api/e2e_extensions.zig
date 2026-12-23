//! Schema and mutation tests through the public gRPC dispatcher.
const std = @import("std");
const testing = std.testing;
const wire = @import("../wire.zig");
const client = @import("e2e_client.zig");
const helpers = @import("e2e.zig");
const Status = @import("../net/grpc.zig").Status;
const core = @import("../core/core.zig");
const checkpoint = @import("checkpoint.zig");

fn call(c: *client.Client, path: []const u8, body: []const u8, status: Status) !void {
    var out: [8192]u8 = undefined;
    const resp = try c.call(path, body, &out);
    try testing.expectEqual(status, resp.status);
}

test "e2e: collection patches merge strict limits and metadata, rejected patches change nothing" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    const update = "/qdrant.Collections/Update";
    const coll = h.engine.find("x").?;
    const held = h.engine.acquire("x").?;
    {
        defer held.release();
        try call(&c, update, "\x0a\x01x", .aborted);
    }
    // StrictModeConfig(enabled=true, max_query_limit=1, max_timeout=3) and old=1.
    try call(&c, update, "\x0a\x01x\x4a\x06\x08\x01\x10\x01\x18\x03\x52\x09\x0a\x03old\x12\x02\x18\x01", .ok);
    // Only update the timeout. A null metadata value removes the old key.
    try call(&c, update, "\x0a\x01x\x4a\x02\x18\x05\x52\x09\x0a\x03old\x12\x02\x08\x00\x52\x09\x0a\x03new\x12\x02\x18\x02", .ok);
    try testing.expectEqual(5, coll.config.limits.max_timeout.?);
    try testing.expectEqualStrings("\x09\x0a\x03new\x12\x02\x18\x02", coll.config.metadata);
    try call(&c, update, "\x0a\x01x\x2a\x02\x08\x02\x4a\x02\x08\x00", .invalid_argument);
    const query = try helpers.buildQuery(&buf, "x", &.{ 1, 2 }, .{ .limit = 2 });
    try call(&c, "/qdrant.Points/QueryBatch", query, .invalid_argument);
    try call(&c, update, "\x0a\x01x\x2a\x02\x08\x18\x4a\x02\x08\x00", .ok);
    try testing.expectEqual(24, coll.config.hnsw_m);
    try call(&c, update, "\x0a\x01x\x2a\x04\x08\x0c\x18\x00", .invalid_argument);
    try testing.expectEqual(24, coll.config.hnsw_m);
    try call(&c, "/qdrant.Points/QueryBatch", query, .ok);
    const resp = try c.call("/qdrant.Collections/List", "", &buf);
    try testing.expectEqual(Status.ok, resp.status);
    var r = wire.Reader.init(resp.body);
    try testing.expectEqual(1, (try r.tag()).field);
    try testing.expectEqualStrings("\x0a\x01x", try r.bytes());
}

test "e2e: settings under Qdrant's minimum are refused by Create and Update" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    // HnswConfigDiff.ef_construct = 2, OptimizersConfigDiff.vacuum_min_vector_number = 2.
    const Config = struct { hnsw: []const u8 = "", optimizers: []const u8 = "", strict: []const u8 = "", want: Status };
    const cases = comptime [_]Config{
        .{ .hnsw = "\x10\x03", .want = .invalid_argument },
        .{ .hnsw = "\x10\x04", .want = .ok },
        .{ .optimizers = "\x10\x63", .want = .invalid_argument },
        .{ .optimizers = "\x10\x64", .want = .ok },
        // StrictModeConfig: max_query_limit, max_timeout, the two rate
        // limits, max_points_count, and the per-vector sizes.
        .{ .strict = "\x10\x00", .want = .invalid_argument },
        .{ .strict = "\x18\x00", .want = .invalid_argument },
        .{ .strict = "\x58\x00", .want = .invalid_argument },
        .{ .strict = "\x60\x00", .want = .invalid_argument },
        .{ .strict = "\x90\x01\x00", .want = .invalid_argument },
        .{ .strict = "\x82\x01\x09\x0a\x07\x0a\x01v\x12\x02\x08\x00", .want = .invalid_argument },
        .{ .strict = "\x8a\x01\x09\x0a\x07\x0a\x01v\x12\x02\x50\x00", .want = .invalid_argument },
        // filter_max_conditions and max_payload_index_count have none.
        .{ .strict = "\x70\x00\x98\x01\x00", .want = .ok },
    };
    inline for (cases) |case| {
        errdefer std.debug.print("hnsw {x} optimizers {x} strict {x}\n", .{ case.hnsw, case.optimizers, case.strict });
        try call(&c, "/qdrant.Collections/Update", comptime (bytesField(1, "x") ++ bytesField(2, case.optimizers) ++ bytesField(5, case.hnsw) ++ bytesField(9, case.strict)), case.want);
        // VectorParams { size: 2, distance: Dot }, strict_mode_config = 17.
        try call(&c, "/qdrant.Collections/Create", comptime (bytesField(1, "y") ++ bytesField(4, case.hnsw) ++ bytesField(6, case.optimizers) ++
            bytesField(10, bytesField(1, "\x08\x02\x10\x03")) ++ "\x8a\x01" ++ [_]u8{case.strict.len} ++ case.strict), case.want);
        if (case.want == .ok) try call(&c, "/qdrant.Collections/Delete", comptime bytesField(1, "y"), .ok);
    }
}

test "e2e: removing the primary vector and reusing its name preserves the other column" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var w = wire.Writer.init(&buf);
    try w.writeStringField(1, "x");
    const vc = try w.beginNested(10, 2);
    const map = try w.beginNested(2, 2);
    for ([_][]const u8{ "a", "b" }) |name| {
        const entry = try w.beginNested(1, 2);
        try w.writeStringField(1, name);
        try w.writeStringField(2, "\x08\x02\x10\x03");
        try w.endNested(entry);
    }
    try w.endNested(map);
    try w.endNested(vc);
    try call(&c, "/qdrant.Collections/Create", w.written(), .ok);
    w = wire.Writer.init(&buf);
    try w.writeStringField(1, "x");
    const point = try w.beginNested(3, 2);
    try w.writeStringField(1, "\x08\x01");
    const vectors = try w.beginNested(4, 2);
    const named = try w.beginNested(2, 2);
    for ([_][]const u8{ "a", "b" }) |name| {
        const item = try w.beginNested(1, 2);
        try w.writeStringField(1, name);
        const row = try w.beginNested(2, 2);
        try w.writePackedFloats(1, &.{ 1, 2 });
        try w.endNested(row);
        try w.endNested(item);
    }
    try w.endNested(named);
    try w.endNested(vectors);
    try w.endNested(point);
    try call(&c, "/qdrant.Points/Upsert", w.written(), .ok);
    const coll = h.engine.find("x").?;
    const off = coll.liveOffset(.{ .num = 1 }).?;
    try testing.expect(coll.hasDense(off));
    const a = "\x0a\x01x\x10\x01\x1a\x01a";
    try call(&c, "/qdrant.Points/DeleteVectorName", a, .ok);
    try testing.expect(!coll.hasDense(off));
    try testing.expect(coll.vectorColumn("a") == null);
    // No build links a graph over the empty rows that are left.
    try testing.expectEqual(0, coll.config.hnsw_m);
    try call(&c, "/qdrant.Points/CreateVectorName", a ++ "\x22\x04\x08\x03\x10\x03", .ok);
    const new = &coll.extra[coll.vectorColumn("a").?.extra];
    try testing.expectEqual(3, new.kind.dense.dim);
    try testing.expect(!new.has(off));
    try testing.expectEqualSlices(f32, &.{ 1, 2 }, coll.extra[coll.vectorColumn("b").?.extra].rows[off].dense);
    try call(&c, "/qdrant.Points/DeleteVectorName", "\x0a\x01x\x1a\x01b", .ok);
    try testing.expectEqual(0, coll.vectorColumn("a").?.extra);
    try call(&c, "/qdrant.Collections/Get", "\x0a\x01x", .ok);
}

test "e2e: batch preflight rejects an invalid trailing vector before clearing payload" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    try call(&c, "/qdrant.Points/Upsert", try helpers.buildUpsertWithPayload(&buf, "x", &.{1}, &.{&.{ 1, 2 }}, &.{"blue"}, &.{7}), .ok);
    const coll = h.engine.find("x").?;
    const off = coll.liveOffset(.{ .num = 1 }).?;
    const before = coll.operation_id;
    // ClearPayload for id 1, then UpdateVectors with a 1D vector.
    const clear = "\x0a\x01x\x10\x01\x1a\x0a\x52\x08\x0a\x06\x0a\x04\x0a\x02\x08\x01";
    const bad = "\x1a\x12\x3a\x10\x0a\x0e\x0a\x02\x08\x01\x12\x08\x0a\x06\x0a\x04\x00\x00\x00\x3f";
    const path = "/qdrant.Points/UpdateBatch";
    try call(&c, path, clear ++ bad, .invalid_argument);
    try testing.expectEqual(before, coll.operation_id);
    try testing.expect(coll.payload.get(off).len > 0);
    try call(&c, path, clear, .ok);
    try testing.expectEqual(0, coll.payload.get(off).len);
}

fn nearest(w: *wire.Writer, field: u32, values: []const f32) !void {
    const query = try w.beginNested(field, 2);
    const input = try w.beginNested(1, 2);
    const dense = try w.beginNested(2, 2);
    try w.writePackedFloats(1, values);
    try w.endNested(dense);
    try w.endNested(input);
    try w.endNested(query);
}

test "e2e: nested prefetch looks up a foreign ID before taking the leaf limit" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    for ([_][]const u8{ "x", "y" }) |name| try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, name, 2, 3), .ok);
    try call(&c, "/qdrant.Points/Upsert", try client.buildUpsert(&buf, "x", true, &.{ 1, 2 }, &.{ &.{ 1, 2 }, &.{ 8, 0 } }), .ok);
    try call(&c, "/qdrant.Points/Upsert", try client.buildUpsert(&buf, "y", true, &.{1}, &.{&.{ 0, 1 }}), .ok);
    // The leaf must keep x:1. Both subsequent stages would choose x:2
    // if they ignored the candidate set returned by their child.
    var w = wire.Writer.init(&buf);
    try w.writeStringField(1, "x");
    const stage = try w.beginNested(2, 2);
    const leaf = try w.beginNested(1, 2);
    try w.writeStringField(2, "\x0a\x04\x0a\x02\x08\x01");
    try w.writeVarintField(7, 1);
    try w.writeStringField(8, "\x0a\x01y");
    try w.endNested(leaf);
    try nearest(&w, 2, &.{ 1, 0 });
    try w.endNested(stage);
    try nearest(&w, 3, &.{ 2, 0 });
    var out: [4096]u8 = undefined;
    const resp = try c.call("/qdrant.Points/Query", w.written(), &out);
    try testing.expectEqual(Status.ok, resp.status);
    var hits = client.Points{ .r = wire.Reader.init(resp.body) };
    const hit = (try hits.nextHit()).?;
    try testing.expectEqual(1, hit.id);
    try testing.expectEqual(2, hit.score);
    try testing.expect(try hits.nextHit() == null);
}

/// What `checkpoint.read_hook` does in the tests below, on the search's worker.
const Overwriter = struct {
    const Mode = enum { once, always, past_deadline, remove_vector };
    var mode: Mode = .once;
    var calls: usize = 0;

    fn run(coll: *core.Collection) void {
        calls += 1;
        if (calls > 1 and mode != .always) return;
        const id: core.ExternalId = .{ .num = 1 };
        if (mode == .remove_vector) {
            coll.write_lock.lock();
            defer coll.write_lock.unlock();
            return coll.removeVectorsLocked(coll.liveOffset(id).?, .{ .extra = 1 });
        }
        // Onto the query, and no longer red unless the point must stay a hit.
        const red = "\x1a\x0a\x0a\x01a\x12\x05\x22\x03red";
        var v = [_]f32{ 0, 0 };
        _ = coll.upsertWithPayload(id, &v, if (mode == .once) "" else red, 3) catch @panic("upsert failed");
        if (mode != .past_deadline) return;
        const time = @import("../sysinfo.zig");
        const now = time.monotonicNs();
        time.VirtualTime.start();
        time.VirtualTime.advance(now + 2 * std.time.ns_per_s) catch @panic("the virtual clock overflowed");
    }
};

/// A length-delimited field of a message written out at compile time.
fn bytesField(comptime id: u8, comptime bytes: []const u8) []const u8 {
    comptime std.debug.assert(id < 16 and bytes.len < 128);
    return &[_]u8{ id << 3 | 2, bytes.len } ++ bytes;
}

const zeros: *const [8]u8 = &@splat(0); // two floats

/// Queries of `x` near the origin whose only filter is `a` = "red", with a
/// timeout of one second.
const Red = struct {
    const input = bytesField(2, bytesField(1, zeros)); // VectorInput.dense
    const near = bytesField(1, input); // Query.nearest
    const mmr_query = bytesField(3, bytesField(9, bytesField(1, input))); // Query.nearest_with_mmr
    const filter = bytesField(2, bytesField(1, bytesField(1, "a") ++ bytesField(2, bytesField(1, "red"))));
    const stage = bytesField(2, near) ++ bytesField(4, filter);
    const timeout = "\x78\x01";

    const rescored = bytesField(1, "x") ++ bytesField(2, stage) ++ bytesField(3, near) ++ timeout;
    const nested = bytesField(1, "x") ++ bytesField(2, bytesField(1, stage) ++ bytesField(2, near)) ++ bytesField(3, near) ++ timeout;
    const mmr = bytesField(1, "x") ++ mmr_query ++ bytesField(5, filter) ++ timeout;
    const mmr_over_b = bytesField(1, "x") ++ mmr_query ++ bytesField(4, "b") ++ bytesField(5, filter) ++ timeout;
};

test "e2e: a point overwritten between a filter and the scoring over it is searched again, until the timeout" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    checkpoint.read_hook = Overwriter.run;
    defer checkpoint.read_hook = null;
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    const path = "/qdrant.Points/Query";
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 2), .ok);
    const seed = try helpers.buildUpsertWithPayload(&buf, "x", &.{ 1, 2 }, &.{ &.{ 9, 0 }, &.{ 5, 0 } }, &.{ "red", "red" }, &.{ 0, 0 });
    Overwriter.mode = .once;
    // Point 1 was never red at distance 0, so the answer is point 2 alone.
    for ([_][]const u8{ Red.rescored, Red.nested, Red.mmr }) |query| {
        try call(&c, "/qdrant.Points/Upsert", seed, .ok);
        Overwriter.calls = 0;
        const resp = try c.call(path, query, &out);
        try testing.expectEqual(Status.ok, resp.status);
        var hits = client.Points{ .r = wire.Reader.init(resp.body) };
        try testing.expectEqual(client.Hit{ .id = 2, .score = 5 }, (try hits.nextHit()).?);
        try testing.expect(try hits.nextHit() == null);
    }
    // A point overwritten every time ends the repeats.
    try call(&c, "/qdrant.Points/Upsert", seed, .ok);
    Overwriter.mode = .always;
    Overwriter.calls = 0;
    try call(&c, path, Red.mmr, .ok);
    try testing.expectEqual(@import("search.zig").max_repeats + 1, Overwriter.calls);
    // So does the timeout.
    Overwriter.mode = .past_deadline;
    Overwriter.calls = 0;
    try call(&c, path, Red.rescored, .deadline_exceeded);
    try testing.expectEqual(1, Overwriter.calls);
}

test "e2e: an MMR search whose candidate loses its vector meanwhile runs again, filtered, unfiltered or a stage" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    checkpoint.read_hook = Overwriter.run;
    defer checkpoint.read_hook = null;
    // params_map { a, b }, both { size: 2, distance: Euclid }.
    const space = comptime bytesField(2, "\x08\x02\x10\x02");
    const map = comptime bytesField(1, bytesField(1, "a") ++ space) ++ bytesField(1, bytesField(1, "b") ++ space);
    try call(&c, "/qdrant.Collections/Create", comptime (bytesField(1, "x") ++ bytesField(10, bytesField(2, map))), .ok);
    // Points 1 and 2, red, each vector the origin.
    const vector = comptime bytesField(2, bytesField(1, zeros));
    const vectors = comptime bytesField(4, bytesField(2, bytesField(1, bytesField(1, "a") ++ vector) ++ bytesField(1, bytesField(1, "b") ++ vector)));
    const payload = comptime bytesField(3, bytesField(1, "a") ++ bytesField(2, bytesField(4, "red")));
    const x = comptime bytesField(1, "x");
    // PrefetchQuery: query = 2, using = 3.
    const stage = comptime bytesField(2, bytesField(2, bytesField(9, bytesField(1, Red.input))) ++ bytesField(3, "b"));
    // Each with the reads its two attempts make: a stage's repeat has two.
    const queries = comptime .{
        .{ Red.mmr_over_b, 2 },
        .{ x ++ Red.mmr_query ++ bytesField(4, "b"), 2 },
        .{ x ++ stage ++ bytesField(3, Red.near) ++ bytesField(4, "a"), 3 },
    };
    inline for (queries, 0..) |query, i| {
        errdefer std.debug.print("query {d}\n", .{i});
        inline for (.{ "\x08\x01", "\x08\x02" }) |id|
            try call(&c, "/qdrant.Points/Upsert", comptime (x ++ bytesField(3, bytesField(1, id) ++ payload ++ vectors)), .ok);
        Overwriter.mode = .remove_vector;
        Overwriter.calls = 0;
        var out: [4096]u8 = undefined;
        const resp = try c.call("/qdrant.Points/Query", comptime query[0], &out);
        try testing.expectEqual(Status.ok, resp.status);
        try testing.expectEqual(query[1], Overwriter.calls);
        var hits = client.Points{ .r = wire.Reader.init(resp.body) };
        try testing.expectEqual(2, (try hits.nextHit()).?.id);
        try testing.expect(try hits.nextHit() == null);
    }
}

test "e2e: strict mode checks a filter as it was sent, a prefetch's apart from its query's" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 2), .ok);
    // CreateFieldIndex on `a`, a keyword with is_tenant.
    try call(&c, "/qdrant.Points/CreateFieldIndex", comptime (bytesField(1, "x") ++ bytesField(3, "a") ++ "\x20\x00" ++ bytesField(5, bytesField(3, "\x08\x01"))), .ok);
    try call(&c, "/qdrant.Points/Upsert", try helpers.buildUpsertWithPayload(&buf, "x", &.{1}, &.{&.{ 0, 0 }}, &.{"red"}, &.{0}), .ok);

    const grouped = comptime bytesField(2, bytesField(4, Red.filter));
    const x = comptime bytesField(1, "x");
    const near = comptime (x ++ bytesField(3, Red.near));
    // StrictModeConfig fields, the query, and the refusal, null for none.
    const cases = comptime .{
        // require_tenant_filter: the query answers for its stage.
        .{ "\xb8\x01\x01", near, "query is not restricted to tenants" },
        .{ "\xb8\x01\x01", near ++ bytesField(5, Red.filter), null },
        .{ "\xb8\x01\x01", near ++ bytesField(5, Red.filter) ++ bytesField(2, Red.stage), null },
        .{ "\xb8\x01\x01", near ++ bytesField(5, Red.filter) ++ bytesField(2, bytesField(2, Red.near)), null },
        .{ "\xb8\x01\x01", near ++ bytesField(2, Red.stage), "query is not restricted to tenants" },
        // filter_max_conditions: 1. Groups are not conditions.
        .{ "\x70\x01", near ++ bytesField(5, Red.filter) ++ bytesField(2, Red.stage), null },
        .{ "\x70\x01", near ++ bytesField(5, grouped), null },
        .{ "\x70\x01", near ++ bytesField(5, Red.filter ++ Red.filter), "filter_max_conditions exceeded" },
        .{ "\x70\x01", near ++ bytesField(2, bytesField(2, Red.near) ++ bytesField(4, Red.filter ++ Red.filter)), "filter_max_conditions exceeded" },
        // condition_max_size: 1. Match.keywords = 5 { strings }.
        .{ "\x78\x01", near ++ bytesField(5, bytesField(2, bytesField(1, bytesField(1, "a") ++ bytesField(2, bytesField(5, bytesField(1, "p")))))), null },
        .{ "\x78\x01", near ++ bytesField(5, bytesField(2, bytesField(1, bytesField(1, "a") ++ bytesField(2, bytesField(5, bytesField(1, "p") ++ bytesField(1, "q")))))), "condition_max_size exceeded" },
        // search_max_hnsw_ef: 9, on the query and on a stage.
        .{ "\x30\x09", near ++ bytesField(6, "\x08\x09"), null },
        .{ "\x30\x09", near ++ bytesField(6, "\x08\x0a"), "search_max_hnsw_ef exceeded" },
        .{ "\x30\x09", near ++ bytesField(2, bytesField(2, Red.near) ++ bytesField(5, "\x08\x0a")), "search_max_hnsw_ef exceeded" },
        // search_max_oversampling: 2, asked for 2 and 4.
        .{ "\x45\x00\x00\x00\x40", near ++ bytesField(6, bytesField(3, "\x19" ++ "\x00\x00\x00\x00\x00\x00\x00\x40")), null },
        .{ "\x45\x00\x00\x00\x40", near ++ bytesField(6, bytesField(3, "\x19" ++ "\x00\x00\x00\x00\x00\x00\x10\x40")), "search_max_oversampling exceeded" },
        // Any strict mode refuses Match.substring = 12.
        .{ "", near ++ bytesField(5, bytesField(2, bytesField(1, bytesField(1, "a") ++ bytesField(2, bytesField(12, "e"))))), "substring matching is not allowed" },
        // unindexed_filtering_retrieve: false, on the corpus of SearchParams.idf.
        .{ "\x20\x00", near ++ bytesField(6, bytesField(6, bytesField(1, bytesField(2, bytesField(1, bytesField(1, "b") ++ bytesField(2, bytesField(1, "red"))))))), "filter requires a compatible payload index" },
    };
    inline for (cases, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const coll = h.engine.find("x").?;
        coll.config.limits.deinit(coll.alloc);
        coll.config.limits = .{};
        try call(&c, "/qdrant.Collections/Update", comptime (x ++ bytesField(9, "\x08\x01" ++ case[0])), .ok);
        const resp = try c.call("/qdrant.Points/Query", comptime case[1], &out);
        if (@as(?[]const u8, case[2])) |why| {
            try testing.expectEqual(Status.invalid_argument, resp.status);
            try testing.expectEqualStrings(why, resp.message);
        } else try testing.expectEqual(Status.ok, resp.status);
    }
}

test "e2e: an IDF corpus filter weighs a dimension by the points it matches" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    // sparse_vectors_config = 16 { map { "s", { modifier = 2: Idf } } }.
    const map = comptime bytesField(1, bytesField(1, "s") ++ bytesField(2, "\x10\x01"));
    try call(&c, "/qdrant.Collections/Create", comptime (bytesField(1, "x") ++ "\x82\x01" ++ [_]u8{map.len} ++ map), .ok);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = @import("../core/payload_testing.zig").Vb{ .a = arena.allocator() };
    const coll = h.engine.find("x").?;
    // Dimension 1 is in one of the three red points and two of all four.
    for ([_]struct { u64, u32, []const u8 }{ .{ 1, 1, "red" }, .{ 2, 1, "blue" }, .{ 3, 2, "red" }, .{ 4, 2, "red" } }) |row| {
        var absent = [_]f32{0};
        _ = try coll.put(.{ .num = row[0] }, .{ .absent = &absent }, .{ .indices = &.{row[1]}, .values = &.{1} }, v.payload(&.{.{ "a", v.str(row[2]) }}), 3);
    }
    // Query.nearest.sparse { values: [1], indices: [1] }, using "s".
    const query = comptime (bytesField(1, "x") ++ bytesField(3, bytesField(1, bytesField(3, bytesField(1, "\x00\x00\x80\x3f") ++ bytesField(2, "\x01")))) ++ bytesField(4, "s"));
    const corpus = comptime bytesField(6, bytesField(6, bytesField(1, Red.filter)));
    var out: [4096]u8 = undefined;
    inline for (.{ .{ "", 4.0, 2.0 }, .{ corpus, 3.0, 1.0 } }) |case| {
        const resp = try c.call("/qdrant.Points/Query", comptime (query ++ case[0]), &out);
        try testing.expectEqual(Status.ok, resp.status);
        var hits = client.Points{ .r = wire.Reader.init(resp.body) };
        const idf = @log((case[1] - case[2] + 0.5) / (case[2] + 0.5) + 1.0);
        // The corpus weighs dimensions and filters nothing.
        for (0..2) |_| try testing.expectApproxEqAbs(@as(f32, idf), (try hits.nextHit()).?.score, 1e-6);
        try testing.expect(try hits.nextHit() == null);
    }
}

test "e2e: strict mode bounds the points and the payload indexes of a collection" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 1, 2), .ok);
    // max_points_count 1, max_payload_index_count 1.
    try call(&c, "/qdrant.Collections/Update", comptime (bytesField(1, "x") ++ bytesField(9, "\x08\x01\x90\x01\x01\x98\x01\x01")), .ok);
    try call(&c, "/qdrant.Points/Upsert", try client.buildUpsert(&buf, "x", true, &.{1}, &.{&.{1}}), .ok);
    try call(&c, "/qdrant.Points/Upsert", try client.buildUpsert(&buf, "x", true, &.{2}, &.{&.{1}}), .invalid_argument);
    try testing.expectEqual(1, h.engine.find("x").?.count());
    try call(&c, "/qdrant.Points/CreateFieldIndex", try helpers.buildCreateFieldIndex(&buf, "x", "a", 0), .ok);
    try call(&c, "/qdrant.Points/CreateFieldIndex", try helpers.buildCreateFieldIndex(&buf, "x", "b", 0), .invalid_argument);
}

test "e2e: strict budgets charge point counts and reject unindexed filtering after index deletion" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    // Enable strict mode, require indexes on reads and allow one point per minute.
    try call(&c, "/qdrant.Collections/Update", "\x0a\x01x\x4a\x06\x08\x01\x20\x00\x60\x01", .ok);
    try call(&c, "/qdrant.Points/Upsert", try client.buildUpsert(&buf, "x", true, &.{ 1, 2 }, &.{ &.{ 1, 0 }, &.{ 0, 1 } }), .resource_exhausted);
    try call(&c, "/qdrant.Points/Upsert", try helpers.buildUpsertWithPayload(&buf, "x", &.{1}, &.{&.{ 1, 0 }}, &.{"blue"}, &.{1}), .ok);
    try call(&c, "/qdrant.Points/CreateFieldIndex", try helpers.buildCreateFieldIndex(&buf, "x", "a", 0), .ok);
    const count = "\x0a\x01x\x12\x0f\x12\x0d\x0a\x0b\x0a\x01a\x12\x06\x0a\x04blue";
    try call(&c, "/qdrant.Points/Count", count, .ok);
    // Count defaults to exact. An explicit false is allowed in strict mode.
    try call(&c, "/qdrant.Collections/Update", "\x0a\x01x\x4a\x02\x38\x00", .ok);
    try call(&c, "/qdrant.Points/Count", count, .invalid_argument);
    try call(&c, "/qdrant.Points/Count", count ++ "\x18\x00", .ok);
    try call(&c, "/qdrant.Points/DeleteFieldIndex", "\x0a\x01x\x1a\x01a", .ok);
    try call(&c, "/qdrant.Points/Count", count ++ "\x18\x00", .invalid_argument);
    try testing.expect(h.engine.find("x").?.payload.get(0).len > 0);
}

test "e2e: update accepts segment tuning, applies vacuum settings and refuses other optimizer fields" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    // optimizers_config = 2 { deleted_threshold = 1: 0.0, vacuum_min_vector_number = 2: 100,
    //   default_segment_number = 3: 1, indexing_threshold = 6: 1 }
    const tuning = "\x0a\x01x\x12\x0f\x09\x00\x00\x00\x00\x00\x00\x00\x00\x10\x64\x18\x01\x30\x01";
    try call(&c, "/qdrant.Collections/Update", tuning, .ok);
    const coll = h.engine.find("x").?;
    try testing.expectEqual(0.0, coll.config.deleted_threshold);
    try testing.expectEqual(100, coll.config.vacuum_min_vector_number);
    // max_segment_size = 4 stays refused.
    try call(&c, "/qdrant.Collections/Update", "\x0a\x01x\x12\x02\x20\x01", .unimplemented);
}

test "e2e: an update that makes a vacuum due rebuilds without waiting for a write" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    const coll = h.engine.find("x").?;
    // 101 points, indexed, then one deleted: under the default 0.2.
    for (0..101) |i| {
        var v = [_]f32{ @floatFromInt(i), 1 };
        _ = try coll.upsert(.{ .num = i }, &v);
    }
    try core.collection.buildIndex(coll, .serial, 1);
    try testing.expect(coll.delete(.{ .num = 7 }));
    try testing.expectEqual(core.collection.Status.green, coll.status());
    // deleted_threshold 0, vacuum_min_vector_number 100: the vacuum is due.
    try call(&c, "/qdrant.Collections/Update", "\x0a\x01x\x12\x0b\x09\x00\x00\x00\x00\x00\x00\x00\x00\x10\x64", .ok);
    var spins: usize = 0;
    while (coll.status() != .green) : (spins += 1) {
        if (spins > 10_000) return error.VacuumNeverRan;
        try call(&c, "/qdrant.Collections/Get", "\x0a\x01x", .ok);
        const ts: std.os.linux.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = std.os.linux.nanosleep(&ts, null);
    }
    try testing.expectEqual(@as(usize, 0), coll.index.deleted_since_build.load(.acquire));
}

test "e2e: strict unindexed writes allow point conditions but reject collection selectors" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    try call(&c, "/qdrant.Collections/Update", "\x0a\x01x\x4a\x04\x08\x01\x28\x00", .ok);
    const initial = try helpers.buildUpsertWithPayload(&buf, "x", &.{1}, &.{&.{ 1, 0 }}, &.{"blue"}, &.{1});
    try call(&c, "/qdrant.Points/Upsert", initial, .ok);
    const condition = "\x12\x0d\x0a\x0b\x0a\x01a\x12\x06\x0a\x04blue";
    try call(&c, "/qdrant.Points/Delete", "\x0a\x01x\x1a\x11\x12\x0f" ++ condition, .invalid_argument);
    const update = try client.buildUpsert(&buf, "x", true, &.{1}, &.{&.{ 0, 1 }});
    var tail = wire.Writer.init(buf[update.len..]);
    try tail.writeStringField(6, condition);
    try call(&c, "/qdrant.Points/Upsert", buf[0 .. update.len + tail.pos], .ok);
    try testing.expectEqual(0, h.engine.find("x").?.payload.get(0).len);
}

test "e2e: malformed except lists cannot broaden a filtered delete" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    try call(&c, "/qdrant.Points/Upsert", try helpers.buildUpsertWithPayload(&buf, "x", &.{1}, &.{&.{ 1, 2 }}, &.{"blue"}, &.{1}), .ok);
    const coll = h.engine.find("x").?;
    const before = coll.operation_id;
    // Both have a valid outer envelope. The first list truncates a string,
    // the second ends in the middle of a packed integer.
    for ([_][]const u8{ "\x42\x03\x0a\x04x", "\x3a\x03\x0a\x01\x80" }) |bad| {
        var w = wire.Writer.init(&buf);
        try w.writeStringField(1, "x");
        const selector = try w.beginNested(3, 2);
        const filter = try w.beginNested(2, 2);
        const must = try w.beginNested(2, 2);
        const field = try w.beginNested(1, 2);
        try w.writeStringField(1, "a");
        try w.writeStringField(2, bad);
        try w.endNested(field);
        try w.endNested(must);
        try w.endNested(filter);
        try w.endNested(selector);
        try call(&c, "/qdrant.Points/Delete", w.written(), .invalid_argument);
        try testing.expectEqual(before, coll.operation_id);
        try testing.expectEqual(1, coll.count());
    }
}

test "e2e: strict payload storage limits apply before batch execution and still allow clear" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    try call(&c, "/qdrant.Points/Upsert", try helpers.buildUpsertWithPayload(&buf, "x", &.{1}, &.{&.{ 1, 2 }}, &.{"blue"}, &.{1}), .ok);
    const coll = h.engine.find("x").?;
    try call(&c, "/qdrant.Collections/Update", "\x0a\x01x\x4a\x04\x08\x01\x68\x01", .ok);
    const before = coll.operation_id;
    const header = "\x0a\x01x\x10\x01";
    const ids = "\x0a\x04\x0a\x02\x08\x01";
    const entry = "\x07\x0a\x01a\x12\x02\x18\x02";
    const set = header ++ "\x1a" ++ entry ++ "\x2a\x06" ++ ids;
    try call(&c, "/qdrant.Points/SetPayload", set, .invalid_argument);
    try call(&c, "/qdrant.Points/OverwritePayload", set, .invalid_argument);
    const clear = "\x1a\x0a\x52\x08\x0a\x06" ++ ids;
    const overwrite = "\x1a\x13\x22\x11\x0a" ++ entry ++ "\x12\x06" ++ ids;
    try call(&c, "/qdrant.Points/UpdateBatch", header ++ clear ++ overwrite, .invalid_argument);
    try testing.expectEqual(before, coll.operation_id);
    try testing.expect(coll.payload.get(0).len > 0);
    try call(&c, "/qdrant.Points/ClearPayload", header ++ "\x1a\x06" ++ ids, .ok);
    try testing.expectEqual(0, coll.payload.get(0).len);
}

/// An `UpdateBatch` holding one operation on `x`: `kind` is the operation's
/// oneof field, `op` its message.
fn buildOperation(buf: []u8, kind: u32, op: []const u8) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, "x");
    const outer = try w.beginNested(3, 2);
    try w.writeStringField(kind, op);
    try w.endNested(outer);
    return w.written();
}

test "e2e: a batch refuses points whose count and iteration would disagree" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    var pts: [256]u8 = undefined;
    var pw = wire.Writer.init(&pts);
    for ([_]u64{ 1, 2 }) |id| {
        const p = try pw.beginNested(1, 2);
        try client.writePointId(&pw, id);
        try client.writePointVector(&pw, &.{ 1, 2 });
        try pw.endNested(p);
    }
    const path = "/qdrant.Points/UpdateBatch";
    // Field 1 as a varint holding the length of what follows: read as bytes
    // it is one entry, skipped as a varint it uncovers both points.
    var op: [260]u8 = undefined;
    op[0] = 0x08;
    op[1] = @intCast(pw.pos);
    @memcpy(op[2..][0..pw.pos], pw.written());
    for ([_]u32{ 1, 7 }) |kind| {
        try call(&c, path, try buildOperation(&buf, kind, op[0 .. pw.pos + 2]), .invalid_argument);
    }
    try testing.expectEqual(0, h.engine.find("x").?.id_space.count());
    try call(&c, path, try buildOperation(&buf, 1, pw.written()), .ok);
    try testing.expectEqual(2, h.engine.find("x").?.id_space.count());

    // The same disagreement in a payload entry, and in Update's metadata.
    const selector = "\x12\x06\x0a\x04\x0a\x02\x08\x01";
    const entry = "\x0a\x01k\x12\x02\x18\x01";
    inline for (.{ "\x0a", "\x08" }, .{ Status.ok, Status.invalid_argument }) |tag, status| {
        try call(&c, path, try buildOperation(&buf, 3, tag ++ "\x07" ++ entry ++ selector), status);
    }
    try call(&c, "/qdrant.Collections/Update", "\x50\x07" ++ entry ++ "\x0a\x01x", .invalid_argument);
}

test "e2e: a schema change waits for a build without blocking other collections" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    for ([_][]const u8{ "x", "y" }) |name| try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, name, 2, 3), .ok);
    const update = "/qdrant.Collections/Update";
    const coll = h.engine.find("x").?;
    const Updater = struct {
        fn run(port: u16, status: *Status) !void {
            var own = try client.Client.connect(port);
            defer own.close();
            var out: [512]u8 = undefined;
            status.* = (try own.call(update, "\x0a\x01x\x2a\x02\x08\x18", &out)).status;
        }
    };
    // A build no thread runs: only this test ends it. The updater's handle
    // says that it is waiting.
    coll.index.state.store(.building, .release);
    var status: Status = .unknown;
    const updater = try std.Thread.spawn(.{}, Updater.run, .{ h.port, &status });
    for (0..5000) |_| {
        if (coll.users.load(.acquire) == 2) break;
        var ts = std.os.linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = std.os.linux.nanosleep(&ts, null);
    }
    const users = coll.users.load(.acquire);
    // Were the registry still locked, these would never answer, so they run
    // before anything can fail and leave the updater unjoined.
    var out: [512]u8 = undefined;
    const other = c.call("/qdrant.Points/Count", "\x0a\x01y", &out);
    const second = c.call(update, "\x0a\x01x", &out);
    // A reader that outlives the build by a little does not fail the change.
    const reader = h.engine.acquire("x").?;
    coll.index.state.store(.absent, .release);
    var ts = std.os.linux.timespec{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
    _ = std.os.linux.nanosleep(&ts, null);
    reader.release();
    updater.join();
    try testing.expectEqual(2, users);
    try testing.expectEqual(Status.ok, (try other).status);
    try testing.expectEqual(Status.aborted, (try second).status);
    try testing.expectEqual(Status.ok, status);
    try testing.expectEqual(24, coll.config.hnsw_m);

    // The timeout ends the wait, and the change does not apply.
    coll.index.state.store(.building, .release);
    defer coll.index.state.store(.absent, .release);
    try call(&c, update, "\x0a\x01x\x2a\x02\x08\x10\x18\x01", .deadline_exceeded);
    try testing.expectEqual(24, coll.config.hnsw_m);
    try testing.expectEqual(1, coll.users.load(.acquire));
}

test "e2e: Update refuses a zero timeout, as Qdrant validates it" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    try call(&c, "/qdrant.Collections/Update", "\x0a\x01x\x18\x00", .invalid_argument);
}

test "e2e: vector names follow Qdrant's rules, and a missing example names the vector looked up" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    const create = "/qdrant.Collections/Create";
    // CreateCollection { x, vectors_config { params_map { <name>: size 2, Dot } } }
    try call(&c, create, "\x0a\x01z\x52\x0d\x12\x0b\x0a\x09\x0a\x01/\x12\x04\x08\x02\x10\x03", .invalid_argument);
    try call(&c, create, "\x0a\x01z\x52\x0d\x12\x0b\x0a\x09\x0a\x01v\x12\x04\x08\x02\x10\x03", .ok);
    try call(&c, create, try client.buildCreateCollection(&buf, "x", 2, 3), .ok);
    // CreateVectorName { x, <name>, sparse }.
    try call(&c, "/qdrant.Points/CreateVectorName", "\x0a\x01x\x1a\x01/\x2a\x00", .invalid_argument);

    // z:7 has no vector. Query x by z:7, looked up under "v".
    try call(&c, "/qdrant.Points/Upsert", "\x0a\x01z\x1a\x08\x0a\x02\x08\x07\x22\x02\x12\x00", .ok);
    var out: [512]u8 = undefined;
    const resp = try c.call("/qdrant.Points/Query", "\x0a\x01x\x1a\x06\x0a\x04\x0a\x02\x08\x07\x72\x06\x0a\x01z\x12\x01v", &out);
    try testing.expectEqual(Status.not_found, resp.status);
    try testing.expectEqualStrings("Vector with name \"v\" for point not found", resp.message);
}

test "e2e: Update refuses a config as Create does" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [1024]u8 = undefined;
    // Manhattan is Distance 4.
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 4), .ok);
    // Each field body goes at Update's number and at Create's.
    const cases = .{
        // hnsw_config { m: 1 }, { memory: 9 }, { memory: Cold }.
        .{ "\x2a", "\x22", "\x02\x08\x01", Status.invalid_argument },
        .{ "\x2a", "\x22", "\x02\x40\x09", Status.invalid_argument },
        .{ "\x2a", "\x22", "\x02\x40\x01", Status.failed_precondition },
        // optimizers_config { deleted_threshold: 2.0 }.
        .{ "\x12", "\x32", "\x09\x09\x00\x00\x00\x00\x00\x00\x00\x40", Status.invalid_argument },
        // quantization_config scalar { memory: Cold } and { memory: 9 }.
        .{ "\x3a", "\x72", "\x04\x0a\x02\x20\x01", Status.failed_precondition },
        .{ "\x3a", "\x72", "\x04\x0a\x02\x20\x09", Status.invalid_argument },
    };
    inline for (cases) |case| {
        const updated = try c.call("/qdrant.Collections/Update", "\x0a\x01x" ++ case[0] ++ case[2], &out);
        try testing.expectEqual(case[3], updated.status);
        var said: [256]u8 = undefined;
        const reason = try std.fmt.bufPrint(&said, "{s}", .{updated.message});
        var w = wire.Writer.init(&buf);
        w.pos = (try client.buildCreateCollection(&buf, "y", 2, 4)).len;
        try w.raw(case[1] ++ case[2]);
        const created = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case[3], created.status);
        try testing.expectEqualStrings(reason, created.message);
    }
}

test "e2e: a read strict mode refuses costs nothing of the read rate" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 2), .ok);
    try call(&c, "/qdrant.Points/CreateFieldIndex", try helpers.buildCreateFieldIndex(&buf, "x", "a", 0), .ok);
    const x = comptime bytesField(1, "x");
    const near = comptime (x ++ bytesField(3, Red.near));
    // enabled, max_query_limit 1, read_rate_limit 100. Each default limit is 10.
    try call(&c, "/qdrant.Collections/Update", comptime (x ++ bytesField(9, "\x08\x01\x10\x01\x58\x64")), .ok);
    const coll = h.engine.find("x").?;
    const refused = comptime .{
        .{ "Query", near },
        .{ "Query", near ++ bytesField(2, bytesField(2, Red.near)) ++ "\x40\x01" },
        .{ "QueryBatch", x ++ bytesField(2, near) },
        .{ "QueryGroups", near ++ "\x6a\x01a" },
        .{ "Scroll", x },
        .{ "Facet", x ++ bytesField(2, "a") },
    };
    inline for (refused) |case| {
        errdefer std.debug.print("{s} {x}\n", .{ case[0], case[1] });
        try call(&c, "/qdrant.Points/" ++ case[0], comptime case[1], .invalid_argument);
        try testing.expectEqual(0, coll.reads.last);
    }
    try call(&c, "/qdrant.Points/Query", comptime (near ++ "\x40\x01"), .ok);
    try testing.expect(coll.reads.last != 0);
}

test "e2e: max_timeout bounds a new payload index and a vector's schema change" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 2), .ok);
    const x = comptime bytesField(1, "x");
    try call(&c, "/qdrant.Collections/Update", comptime (x ++ bytesField(9, "\x08\x01\x18\x03")), .ok);
    const field = comptime (x ++ bytesField(3, "a") ++ "\x20\x00");
    try call(&c, "/qdrant.Points/CreateFieldIndex", comptime (field ++ "\x38\x04"), .invalid_argument);
    try call(&c, "/qdrant.Points/CreateFieldIndex", comptime (field ++ "\x38\x03"), .ok);
    // The index is there: nothing is checked.
    try call(&c, "/qdrant.Points/CreateFieldIndex", comptime (field ++ "\x38\x04"), .ok);
    const vector = comptime (x ++ bytesField(3, "v"));
    const create = comptime (vector ++ bytesField(5, "")); // sparse
    try call(&c, "/qdrant.Points/CreateVectorName", comptime (create ++ "\x30\x04"), .invalid_argument);
    try call(&c, "/qdrant.Points/CreateVectorName", comptime (create ++ "\x30\x03"), .ok);
    try call(&c, "/qdrant.Points/DeleteVectorName", comptime (vector ++ "\x20\x04"), .invalid_argument);
    try call(&c, "/qdrant.Points/DeleteVectorName", comptime (vector ++ "\x20\x03"), .ok);
}

test "e2e: a strict limit of zero is refused by its name" {
    var h = try client.Harness.start(testing.allocator);
    defer h.stop();
    var c = try client.Client.connect(h.port);
    defer c.close();
    var buf: [4096]u8 = undefined;
    var out: [512]u8 = undefined;
    try call(&c, "/qdrant.Collections/Create", try client.buildCreateCollection(&buf, "x", 2, 2), .ok);
    inline for (.{ .{ "\x18\x00", "max_timeout" }, .{ "\x58\x00", "read_rate_limit" } }) |case| {
        const resp = try c.call("/qdrant.Collections/Update", comptime (bytesField(1, "x") ++ bytesField(9, case[0])), &out);
        try testing.expectEqual(Status.invalid_argument, resp.status);
        try testing.expect(std.mem.endsWith(u8, resp.message, "strict_mode_config." ++ case[1]));
    }
}
