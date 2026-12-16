//! End-to-end storage tests.
const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const dist = @import("../dist/dist.zig");
const core = @import("../core/core.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildCreateCollectionDt = client_mod.buildCreateCollectionDt;
const buildUpsert = client_mod.buildUpsert;
const buildQueryBatch = client_mod.buildQueryBatch;
const Batches = client_mod.Batches;
const testing = std.testing;
const helpers = @import("e2e.zig");
const TmpDir = helpers.TmpDir;

test "e2e: an oversized request fails its stream and leaves the connection usable" {
    const small_limit = 64 * 1024;
    var h = try Harness.startWith(testing.allocator, small_limit);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "big", 4, 3), &out);

    // A body larger than the per-stream request buffer. This used to GOAWAY the
    // connection, so the client saw a transport error and every other in-flight
    // stream died with it.
    const huge = try testing.allocator.alloc(u8, small_limit + 4096);
    defer testing.allocator.free(huge);
    @memset(huge, 0);
    const resp = try c.call("/qdrant.Points/Upsert", huge, &out);
    try testing.expectEqual(grpc.Status.resource_exhausted, resp.status);
    // The message states the limit, so a client can pick a batch size instead
    // of bisecting one.
    try testing.expect(std.mem.indexOf(u8, resp.message, "KiB") != null);

    // The connection is still alive: the next request on it succeeds.
    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "big");
    const after = try c.call("/qdrant.Collections/CollectionExists", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, after.status);
}

test "e2e: connections beyond the slot count are refused and counted, not silently dropped" {
    // W4 died for a whole benchmark run on this: `-c 8` against 8 slots, where
    // the client's own version-handshake channel needed a ninth. The fd is
    // closed before the HTTP/2 preface, so there is no stream to carry a status
    // and the client can only report `transport error` with no detail. The
    // counter is what makes that diagnosable.
    var h = try Harness.startWith(testing.allocator, Harness.request_buffer);
    defer h.stop();

    const slots = h.srv.config.connections_per_io * h.srv.config.io_threads;

    var open: std.ArrayList(Client) = .empty;
    defer {
        for (open.items) |*c| c.close();
        open.deinit(testing.allocator);
    }

    // Fill every slot. Each must work.
    var out: [512]u8 = undefined;
    for (0..slots) |_| {
        var c = try Client.connect(h.port);
        const resp = try c.call("/qdrant.Qdrant/HealthCheck", &.{}, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try open.append(testing.allocator, c);
    }
    try testing.expectEqual(@as(u64, 0), h.srv.totalStats().connections_refused);

    // One more than capacity: the connect may succeed at the TCP level, the
    // kernel completes the handshake from the backlog, but the request cannot,
    // and the server must record why.
    if (Client.connect(h.port)) |*extra| {
        var e = extra.*;
        defer e.close();
        _ = e.call("/qdrant.Qdrant/HealthCheck", &.{}, &out) catch {};
    } else |_| {}

    try testing.expect(h.srv.totalStats().connections_refused >= 1);
}

test "e2e: a uint8 collection stores bytes and searches them" {
    // The wire path for §5.4's storage datatypes: a client sets
    // `VectorParams.datatype` and the server stores one byte per component
    // rather than four, with Qdrant's saturating conversion.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Dot (3) with Uint8 (2).
    const resp_c = try c.call(
        "/qdrant.Collections/Create",
        try buildCreateCollectionDt(&req_buf, "bytes", 4, 3, 2),
        &out,
    );
    try testing.expectEqual(grpc.Status.ok, resp_c.status);

    const coll = h.engine.find("bytes").?;
    try testing.expectEqual(dist.Datatype.uint8, coll.config.datatype);
    // One byte per component, still padded to the cache line.
    try testing.expectEqual(@as(usize, 64), coll.space.stride);

    const vecs = [_][4]f32{
        .{ 10, 0, 0, 0 },
        .{ 200, 1, 0, 0 },
        // Out of range on both sides. Qdrant clamps rather than refusing, so
        // this asserts the clamp: §8.5's T1 compares values with the real
        // server, and being stricter is still a difference.
        .{ 300, -5, 2.9, 0 },
    };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*sl, i| sl.* = &vecs[i];
    const ids = [_]u64{ 1, 2, 3 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "bytes", true, &ids, &slices), &out);

    try testing.expectEqualSlices(u8, &[_]u8{ 255, 0, 2, 0 }, coll.space.rowU8(2));

    const q = [_]f32{ 255, 0, 0, 0 };
    var qs: [1][]const f32 = .{&q};
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "bytes", &qs, 2), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    var r = Batches.init(resp.body);
    var top_id: u64 = 0;
    var top_score: f32 = 0;
    var seen: usize = 0;
    while (try r.next()) |b| {
        var batch = b;
        while (try batch.nextHit()) |hit| : (seen += 1) {
            if (seen == 0) {
                top_id = hit.id;
                top_score = hit.score;
            }
        }
    }

    // The clamped third point is the nearest under dot, and the score is the
    // integer product 255*255 exactly: u8 storage computes in i32, so this is
    // an equality rather than a tolerance.
    try testing.expect(seen >= 1);
    try testing.expectEqual(@as(u64, 3), top_id);
    try testing.expectEqual(@as(f32, 255 * 255), top_score);
}

// =========================================================================
// §5.5 / Qdrant `VectorParams.memory`: where the vectors actually live
// =========================================================================

/// Build a CreateCollection body with an explicit placement.
///
/// `memory` is `VectorParams.memory` (field 8, 0 = unset) and `on_disk` is the
/// deprecated field 5. Both are writable so the precedence between them can be
/// tested rather than assumed.
fn createWithPlacement(
    w: *wire.Writer,
    name: []const u8,
    dim: u64,
    memory: ?i32,
    on_disk: ?bool,
) !void {
    try w.writeStringField(1, name);
    const vc = try w.beginNested(10, 2);
    const p = try w.beginNested(1, 2);
    try w.writeVarintField(1, dim);
    try w.writeVarintField(2, 3); // Dot
    // Written as a raw tag rather than through `writeBoolField`, which elides
    // `false` as a proto3 default. `on_disk` is `optional bool` — explicit
    // presence — so a real client puts `5: 0` on the wire and means "Cached",
    // not "unstated". Eliding it here would make the test agree with the
    // server for the wrong reason.
    if (on_disk) |d| {
        try w.tag(5, .varint);
        try w.varint(if (d) 1 else 0);
    }
    if (memory) |m| try w.writeVarintField(8, @intCast(m));
    try w.endNested(p);
    try w.endNested(vc);
}

test "e2e: quantized codes are placed by memory, always_ram, then the vectors, as Qdrant places them" {
    var tmp = try TmpDir.make("codes");
    defer tmp.deinit();
    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    const Case = struct { vectors: ?i32, always_ram: ?bool, memory: u64, want: grpc.Status, codes: core.storage.Placement };
    for ([_]Case{
        .{ .vectors = 1, .always_ram = null, .memory = 0, .want = .ok, .codes = .cold },
        .{ .vectors = 1, .always_ram = false, .memory = 0, .want = .ok, .codes = .cold },
        .{ .vectors = 1, .always_ram = true, .memory = 0, .want = .ok, .codes = .pinned },
        .{ .vectors = 2, .always_ram = null, .memory = 0, .want = .ok, .codes = .pinned },
        .{ .vectors = null, .always_ram = true, .memory = 2, .want = .ok, .codes = .cached },
        .{ .vectors = null, .always_ram = null, .memory = 9, .want = .invalid_argument, .codes = .pinned },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "q{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, name, 8, case.vectors, null);
        {
            const qc = try w.beginNested(14, 2); // quantization_config
            const sq = try w.beginNested(1, 2); // scalar
            try w.writeVarintField(1, 1); // Int8
            if (case.always_ram) |a| {
                try w.tag(3, .varint);
                try w.varint(@intFromBool(a));
            }
            try w.writeVarintField(4, case.memory);
            try w.endNested(sq);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        if (case.want != .ok) {
            try testing.expect(std.mem.indexOf(u8, resp.message, "memory") != null);
            continue;
        }
        try testing.expectEqual(case.codes, h.engine.find(name).?.config.codes_placement);
    }
}

test "e2e: §5.5 a cached collection maps its arena from a file and still searches" {
    var tmp = try TmpDir.make("cached");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "warm", 8, 2, null); // Memory::Cached
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    // The placement is what was asked for, and the arena is a mapping rather
    // than heap memory. Checking `region` and not only the enum: the enum is
    // what we were told, the region is what happened.
    const coll = h.engine.find("warm").?;
    try testing.expectEqual(core.storage.Placement.cached, coll.space.placement);
    try testing.expect(coll.space.region != null);
    try testing.expectEqual(core.storage.Placement.cached, coll.space.region.?.placement);

    // The file exists, and is preallocated to the full capacity rather than
    // grown as points arrive (§6.4).
    try testing.expectEqual(
        @as(?u64, core.storage.header_size + coll.space.stride * coll.config.capacity),
        tmp.sizeOf("warm.vectors.bin"),
    );

    // And it answers queries: a mapped arena is not a separate code path for
    // search, which is the entire point of doing it this way.
    var ids: [4]u64 = undefined;
    var vecs: [4][]const f32 = undefined;
    var data: [4][8]f32 = undefined;
    for (0..4) |i| {
        for (&data[i], 0..) |*x, j| x.* = if (j == @as(usize, i)) 1.0 else 0.0;
        ids[i] = i;
        vecs[i] = &data[i];
    }
    {
        const body = try buildUpsert(&req_buf, "warm", true, ids[0..], vecs[0..]);
        const resp = try c.call("/qdrant.Points/Upsert", body, &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(@as(usize, 4), coll.count());

    // The bytes went through the mapping and are visible in the file's rows:
    // row 2 is the third basis vector, so its third component is 1.
    const row = std.mem.bytesAsSlice(f32, coll.space.rowBytes(2));
    try testing.expectEqual(@as(f32, 1.0), row[2]);
}

test "e2e: a cold collection is not prefaulted, which is the whole difference" {
    var tmp = try TmpDir.make("cold");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "chilly", 8, 1, null); // Memory::Cold
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const coll = h.engine.find("chilly").?;
    try testing.expectEqual(core.storage.Placement.cold, coll.space.placement);
    try testing.expect(coll.space.region != null);
}

test "e2e: memory overrides the deprecated on_disk, as Memory::resolve does" {
    var tmp = try TmpDir.make("resolve");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    // on_disk = true would be Cold on its own; memory = Cached must win.
    // Qdrant's `Memory::resolve` is `memory.or(legacy)`, documented as "the
    // explicit parameter always wins".
    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "both", 8, 2, true);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(
        core.storage.Placement.cached,
        h.engine.find("both").?.space.placement,
    );

    // on_disk alone still decides, so a client too old to send `memory` is
    // honoured rather than ignored.
    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "legacy", 8, null, true);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(
        core.storage.Placement.cold,
        h.engine.find("legacy").?.space.placement,
    );

    // And `on_disk: false` is Cached, NOT pinned. This is the misreading that
    // would let strawmANN claim it matched Qdrant's in-RAM configuration while
    // running a placement Qdrant does not offer for dense vectors.
    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "notdisk", 8, null, false);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expectEqual(
        core.storage.Placement.cached,
        h.engine.find("notdisk").?.space.placement,
    );
}

test "e2e: an unstated placement is pinned, and stays heap-allocated" {
    var tmp = try TmpDir.make("default");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try createWithPlacement(&w, "plain", 8, null, null);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    const coll = h.engine.find("plain").?;
    try testing.expectEqual(core.storage.Placement.pinned, coll.space.placement);
    try testing.expect(coll.space.region == null);

    // No file was created for it. Qdrant would have made one: its default for
    // dense vectors is Cached. That divergence is the §2 semantic gap, and it
    // is asserted here so it cannot drift silently.
    try testing.expectEqual(@as(?u64, null), tmp.sizeOf("plain.vectors.bin"));
}

test "e2e: a mapped placement without --data-dir is refused, not downgraded" {
    var h = try Harness.start(testing.allocator); // no data_dir
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    var w = wire.Writer.init(&req_buf);
    try createWithPlacement(&w, "nowhere", 8, 1, null);
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    // Refused, and the message names the flag that fixes it. Serving this from
    // pinned memory would answer the request and measure something else.
    try testing.expectEqual(grpc.Status.failed_precondition, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "--data-dir") != null);
    try testing.expect(h.engine.find("nowhere") == null);
}

test "e2e: a graph placement maps the links, read back as asked, and an unknown one is refused" {
    var tmp = try TmpDir.make("graph");
    defer tmp.deinit();

    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    // hnsw_config { memory } inside VectorParams: Cold, Cached, Pinned, and
    // a value past the enum.
    for ([_]struct { memory: u64, want: grpc.Status, placement: core.storage.Placement }{
        .{ .memory = 1, .want = .ok, .placement = .cold },
        .{ .memory = 2, .want = .ok, .placement = .cached },
        .{ .memory = 3, .want = .ok, .placement = .pinned },
        .{ .memory = 9, .want = .invalid_argument, .placement = .pinned },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "g{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, name);
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 8);
            try w.writeVarintField(2, 3);
            {
                const hc = try w.beginNested(3, 2); // hnsw_config
                try w.writeVarintField(8, case.memory);
                try w.endNested(hc);
            }
            try w.endNested(p);
            try w.endNested(vc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        if (case.want != .ok) {
            try testing.expect(std.mem.indexOf(u8, resp.message, "hnsw_config") != null);
            continue;
        }
        const coll = h.engine.find(name).?;
        try testing.expectEqual(case.placement, coll.config.graph_placement);
        // The vectors keep their own placement: unstated is the server's.
        try testing.expectEqual(core.storage.Placement.pinned, coll.config.placement);
    }
}

test "e2e: an unrecognised memory value is refused, not defaulted" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    var w = wire.Writer.init(&req_buf);
    try createWithPlacement(&w, "future", 8, 99, null);
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    // Not silently pinned. A build that has never heard of placement 99 must
    // say so, or it reports a number for a configuration it did not run.
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(h.engine.find("future") == null);
}

// =========================================================================
// Create-time config, semantics that drifted from Qdrant, and the poll loop
// =========================================================================
