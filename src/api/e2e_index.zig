//! End-to-end index tests.
const std = @import("std");
const linux = std.os.linux;
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const core = @import("../core/core.zig");
const build_options = @import("build_options");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildCreateCollectionDt = client_mod.buildCreateCollectionDt;
const buildUpsert = client_mod.buildUpsert;
const testing = std.testing;
const helpers = @import("e2e.zig");
const TmpDir = helpers.TmpDir;
const buildQuery = helpers.buildQuery;
const readFirstBatch = helpers.readFirstBatch;
const getInfo = helpers.getInfo;
const waitGreen = helpers.waitGreen;
const uploadRandom = helpers.uploadRandom;

test "e2e: top-level hnsw_config and quantization_config take effect, and read back" {
    // bfb puts both at the top level of `CreateCollection` (`from_args.rs`),
    // and always sends `optimizers_config` and `hnsw_config.on_disk = false`
    // with them. Before this was parsed, `--quantization scalar --hnsw-m 32`
    // built an fp32 collection at M=16 and said nothing.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "top");
        {
            // hnsw_config = 4: m=32, ef_construct=64, on_disk=false.
            const hc = try w.beginNested(4, 2);
            try w.writeVarintField(1, 32);
            try w.writeVarintField(2, 64);
            try w.writeVarintFieldAlways(5, 0); // on_disk = false, as bfb sends
            try w.endNested(hc);
        }
        {
            // optimizers_config = 6, as bfb sends with `--segments 1`.
            const oc = try w.beginNested(6, 2);
            try w.writeVarintField(3, 1); // default_segment_number
            try w.writeVarintField(4, 200_000); // max_segment_size
            try w.endNested(oc);
        }
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 16); // size
            try w.writeVarintField(2, 3); // Dot
            try w.endNested(p);
            try w.endNested(vc);
        }
        {
            // quantization_config = 14: scalar Int8 at quantile 0.9, always_ram.
            const qc = try w.beginNested(14, 2);
            const sq = try w.beginNested(1, 2);
            try w.writeVarintField(1, 1);
            try w.writeFloatFieldAlways(2, 0.9);
            try w.writeBoolField(3, true);
            try w.endNested(sq);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }

    // The engine's view.
    const coll = h.engine.find("top").?;
    try testing.expectEqual(@as(usize, 32), coll.config.hnsw_m);
    try testing.expectEqual(@as(usize, 64), coll.config.hnsw_ef_construct);
    try testing.expect(coll.quant_mode == .scalar);
    try testing.expectApproxEqAbs(@as(f32, 0.9), coll.quant_quantile, 1e-6);

    // The client's view, via `CollectionInfo.config`.
    const info = try getInfo(&c, "top", &req_buf, &out);
    try testing.expect(info.saw_config);
    try testing.expectEqual(@as(u64, 16), info.size);
    try testing.expectEqual(@as(u64, 3), info.distance);
    try testing.expectEqual(@as(u64, 1), info.datatype); // Float32
    try testing.expectEqual(@as(?u64, 32), info.hnsw_m);
    try testing.expectEqual(@as(u64, 64), info.hnsw_ef_construct);
    try testing.expectEqual(@as(u64, 1), info.quant_kind); // scalar
    try testing.expectApproxEqAbs(@as(f32, 0.9), info.quantile, 1e-6);

    // And the collection is *actually* quantized once built: the graph is at
    // M=32 and a store exists.
    var prng = std.Random.DefaultPrng.init(0x7071);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, 300 * 16);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "top", 16, stored, &req_buf, &out);
    _ = try waitGreen(&c, "top", &req_buf, &out);
    try testing.expect(coll.index.quant.load(.acquire) != null);
    try testing.expect(coll.index.quant.load(.acquire).?.store == .scalar);
    try testing.expectEqual(@as(usize, 32), coll.index.graph.?.params.m);
}

test "e2e: a quantization set on the vector reads back on the vector, and moves with the update that sets it" {
    // Qdrant answers a quantization from `VectorParams.quantization_config`
    // (or a `VectorParamsDiff`) in that vector's params, and one from the
    // collection-level field in `CollectionConfig.quantization_config`.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "v");
        const vc = try w.beginNested(10, 2);
        const p = try w.beginNested(1, 2);
        try w.writeVarintField(1, 4); // size
        try w.writeVarintField(2, 3); // Dot
        const qc = try w.beginNested(4, 2); // VectorParams.quantization_config
        const sq = try w.beginNested(1, 2); // scalar
        try w.writeVarintField(1, 1); // Int8
        try w.endNested(sq);
        try w.endNested(qc);
        try w.endNested(p);
        try w.endNested(vc);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    var info = try getInfo(&c, "v", &req_buf, &out);
    try testing.expectEqual(@as(u64, 1), info.vector_quant_kind);
    try testing.expectEqual(@as(u64, 0), info.quant_kind);

    // `QuantizationConfigDiff` oneof: scalar 1, product 2, disabled 3, binary 4.
    const Level = enum { vector, collection };
    const steps = [_]struct { level: Level, diff: u32, vector: u64, collection: u64 }{
        .{ .level = .vector, .diff = 4, .vector = 3, .collection = 0 },
        .{ .level = .collection, .diff = 1, .vector = 0, .collection = 1 },
        .{ .level = .vector, .diff = 3, .vector = 0, .collection = 0 },
    };
    for (steps) |step| {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "v");
        // UpdateCollection: vectors_config = 6 (VectorsConfigDiff.params = 1,
        // VectorParamsDiff.quantization_config = 2), quantization_config = 7.
        const vc = if (step.level == .vector) try w.beginNested(6, 2) else null;
        const vp = if (step.level == .vector) try w.beginNested(1, 2) else null;
        const qc = try w.beginNested(if (step.level == .vector) 2 else 7, 2);
        if (step.diff == 3) {
            try w.endNested(try w.beginNested(3, 2)); // Disabled
        } else {
            const v = try w.beginNested(step.diff, 2);
            if (step.diff == 1) try w.writeVarintField(1, 1); // Int8
            try w.endNested(v);
        }
        try w.endNested(qc);
        if (vp) |n| try w.endNested(n);
        if (vc) |n| try w.endNested(n);
        const resp = try c.call("/qdrant.Collections/Update", w.written(), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        info = try getInfo(&c, "v", &req_buf, &out);
        try testing.expectEqual(step.vector, info.vector_quant_kind);
        try testing.expectEqual(step.collection, info.quant_kind);
    }
}

test "e2e: a nested VectorParams.hnsw_config overrides the top-level one" {
    // Qdrant's precedence: per-vector over collection.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "prec");
    {
        const hc = try w.beginNested(4, 2);
        try w.writeVarintField(1, 32);
        try w.writeVarintField(2, 64);
        try w.endNested(hc);
    }
    {
        const vc = try w.beginNested(10, 2);
        const p = try w.beginNested(1, 2);
        try w.writeVarintField(1, 8);
        try w.writeVarintField(2, 3);
        {
            const nh = try w.beginNested(3, 2);
            try w.writeVarintField(1, 8); // m only; ef_construct falls through
            try w.endNested(nh);
        }
        try w.endNested(p);
        try w.endNested(vc);
    }
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    const coll = h.engine.find("prec").?;
    try testing.expectEqual(@as(usize, 8), coll.config.hnsw_m);
    try testing.expectEqual(@as(usize, 64), coll.config.hnsw_ef_construct);
}

fn writeTopLevelGraphCreate(w: *wire.Writer, name: []const u8, on_disk: bool, memory: u64) !void {
    try w.writeStringField(1, name);
    {
        const hc = try w.beginNested(4, 2);
        try w.writeVarintFieldAlways(5, @intFromBool(on_disk));
        try w.writeVarintField(8, memory);
        try w.endNested(hc);
    }
    const vc = try w.beginNested(10, 2);
    const p = try w.beginNested(1, 2);
    try w.writeVarintField(1, 8);
    try w.writeVarintField(2, 3);
    try w.endNested(p);
    try w.endNested(vc);
}

test "e2e: a top-level hnsw_config places the graph, and on_disk=false leaves it pinned" {
    var tmp = try TmpDir.make("tgraph");
    defer tmp.deinit();
    var h = try Harness.startWithDataDir(testing.allocator, tmp.slice());
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    for ([_]struct { on_disk: bool, memory: u64, want: grpc.Status, placement: core.storage.Placement }{
        .{ .on_disk = false, .memory = 0, .want = .ok, .placement = .pinned },
        .{ .on_disk = true, .memory = 0, .want = .ok, .placement = .cold },
        .{ .on_disk = false, .memory = 2, .want = .ok, .placement = .cached },
        .{ .on_disk = true, .memory = 3, .want = .ok, .placement = .pinned },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "od{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try writeTopLevelGraphCreate(&w, name, case.on_disk, case.memory);
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        try testing.expectEqual(case.placement, h.engine.find(name).?.config.graph_placement);
    }
}

test "e2e: a mapped graph needs a data dir, and is refused by name without one" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    var w = wire.Writer.init(&req_buf);
    try writeTopLevelGraphCreate(&w, "cold", true, 0);
    const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
    try testing.expectEqual(grpc.Status.failed_precondition, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "hnsw_config") != null);
    w = wire.Writer.init(&req_buf);
    try writeTopLevelGraphCreate(&w, "pinned", false, 0);
    try testing.expectEqual(grpc.Status.ok, (try c.call("/qdrant.Collections/Create", w.written(), &out)).status);
}

test "e2e: the binary storage encodings are accepted, and scalar query encodings and a bad quantile refused by name" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    const Case = struct { oneof: u32, field: u32, value: u64, nested_setting: bool = false, want: grpc.Status, name_in_msg: []const u8 };
    for ([_]Case{
        // binary.encoding = TwoBits and OneAndHalfBits: implemented
        .{ .oneof = 3, .field = 2, .value = 1, .want = .ok, .name_in_msg = "" },
        .{ .oneof = 3, .field = 2, .value = 2, .want = .ok, .name_in_msg = "" },
        // binary.encoding past the enum: not a request anyone can mean
        .{ .oneof = 3, .field = 2, .value = 9, .want = .invalid_argument, .name_in_msg = "encoding" },
        // binary.query_encoding { setting = Scalar8Bits }
        .{ .oneof = 3, .field = 3, .value = 3, .nested_setting = true, .want = .unimplemented, .name_in_msg = "query_encoding" },
        // binary.query_encoding { setting = Binary }: fine
        .{ .oneof = 3, .field = 3, .value = 1, .nested_setting = true, .want = .ok, .name_in_msg = "" },
        // binary.always_ram = true: accepted (§6.7)
        .{ .oneof = 3, .field = 1, .value = 1, .want = .ok, .name_in_msg = "" },
    }, 0..) |case, i| {
        var name_buf: [8]u8 = undefined;
        const name = try std.mem.print(&name_buf, "bq{d}", .{i});
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, name);
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 8);
            try w.writeVarintField(2, 3);
            try w.endNested(p);
            try w.endNested(vc);
        }
        {
            const qc = try w.beginNested(14, 2);
            const inner = try w.beginNested(case.oneof, 2);
            if (case.nested_setting) {
                const qe = try w.beginNested(case.field, 2);
                try w.writeVarintFieldAlways(4, case.value);
                try w.endNested(qe);
            } else {
                try w.writeVarintFieldAlways(case.field, case.value);
            }
            try w.endNested(inner);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(case.want, resp.status);
        if (case.name_in_msg.len > 0) try testing.expect(std.mem.indexOf(u8, resp.message, case.name_in_msg) != null);
    }

    // scalar.quantile = 0.3: outside Qdrant's [0.5, 1.0].
    {
        var w = wire.Writer.init(&req_buf);
        try w.writeStringField(1, "qq");
        {
            const vc = try w.beginNested(10, 2);
            const p = try w.beginNested(1, 2);
            try w.writeVarintField(1, 8);
            try w.writeVarintField(2, 3);
            try w.endNested(p);
            try w.endNested(vc);
        }
        {
            const qc = try w.beginNested(14, 2);
            const sq = try w.beginNested(1, 2);
            try w.writeVarintField(1, 1);
            try w.writeFloatFieldAlways(2, 0.3);
            try w.endNested(sq);
            try w.endNested(qc);
        }
        const resp = try c.call("/qdrant.Collections/Create", w.written(), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "quantile") != null);
    }
}

test "e2e: uint8 cosine scores are Qdrant's cosine_similarity_bytes, not zero" {
    // The query was normalised as for fp32 cosine and then truncated to
    // bytes, so every score was 0. Expected values by hand: dot / sqrt(Σq²·Σr²).
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Cosine (1), Uint8 (2).
    const cr = try c.call("/qdrant.Collections/Create", try buildCreateCollectionDt(&req_buf, "u8cos", 4, 1, 2), &out);
    try testing.expectEqual(grpc.Status.ok, cr.status);

    const vecs = [_][4]f32{
        .{ 3, 4, 0, 0 }, // parallel to the query: 1.0
        .{ 4, 3, 0, 0 }, // (24+24)/(10*5) = 0.96
        .{ 0, 0, 5, 12 }, // orthogonal: 0
    };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*sl, i| sl.* = &vecs[i];
    const ids = [_]u64{ 1, 2, 3 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "u8cos", true, &ids, &slices), &out);

    const q = [_]f32{ 6, 8, 0, 0 };
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "u8cos", &q, .{ .limit = 3 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    var got_ids: [3]u64 = undefined;
    var got_scores: [3]f32 = undefined;
    try testing.expectEqual(@as(usize, 3), try readFirstBatch(resp.body, &got_ids, &got_scores));
    try testing.expectEqual(@as(u64, 1), got_ids[0]);
    try testing.expectApproxEqAbs(@as(f32, 1.0), got_scores[0], 1e-6);
    try testing.expectEqual(@as(u64, 2), got_ids[1]);
    try testing.expectApproxEqAbs(@as(f32, 0.96), got_scores[1], 1e-6);
    try testing.expectEqual(@as(u64, 3), got_ids[2]);
    try testing.expectEqual(@as(f32, 0.0), got_scores[2]);
}

test "e2e: a small write after Green keeps the collection Green, and a query starts the build" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "tail", 8, 2), &out);
    var prng = std.Random.DefaultPrng.init(0x7a17);
    const rnd = prng.random();
    const n = 500;
    const stored = try testing.allocator.alloc(f32, n * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "tail", 8, stored, &req_buf, &out);

    // `--skip-wait-index --search`: no Collections/Get at all. The first
    // query must kick the build off; before, nothing did, and the collection
    // brute-forced (and reported Yellow) for the whole run.
    const coll = h.engine.find("tail").?;
    try testing.expectEqual(core.collection.IndexState.absent, coll.index.state.load(.acquire));
    {
        const q = stored[0..8];
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "tail", q, .{ .limit = 5 }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    try testing.expect(coll.index.state.load(.acquire) != .absent);
    _ = try waitGreen(&c, "tail", &req_buf, &out);

    // A handful of new points, well under `rebuild_ratio`: still Green, with
    // an honest `indexed_vectors_count`. It used to go Yellow and stay there,
    // since a tail this size never triggers a rebuild.
    {
        var extra: [3][8]f32 = undefined;
        var sl: [3][]const f32 = undefined;
        for (&extra, 0..) |*e, i| {
            for (e) |*x| x.* = rnd.floatNorm(f32);
            sl[i] = e;
        }
        const ids = [_]u64{ n, n + 1, n + 2 };
        _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "tail", true, &ids, &sl), &out);
    }
    var greens: usize = 0;
    for (0..3) |_| {
        const info = try getInfo(&c, "tail", &req_buf, &out);
        if (info.status == 1) greens += 1;
        try testing.expectEqual(@as(u64, n + 3), info.points);
        try testing.expect(info.indexed <= n + 3);
    }
    try testing.expectEqual(@as(usize, 3), greens);

    // Cross the ratio: the poll path must be able to start a rebuild and
    // reach Green with everything indexed.
    {
        const more = @as(usize, @intFromFloat(@as(f64, n) * core.collection.rebuild_ratio)) + 5;
        const buf = try testing.allocator.alloc(f32, more * 8);
        defer testing.allocator.free(buf);
        for (buf) |*x| x.* = rnd.floatNorm(f32);
        var batch_ids: [50]u64 = undefined;
        var batch_vecs: [50][]const f32 = undefined;
        var i: usize = 0;
        while (i < more) : (i += 50) {
            const take = @min(50, more - i);
            for (0..take) |j| {
                batch_ids[j] = n + 3 + i + j;
                batch_vecs[j] = buf[(i + j) * 8 ..][0..8];
            }
            _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "tail", true, batch_ids[0..take], batch_vecs[0..take]), &out);
        }
        _ = try waitGreen(&c, "tail", &req_buf, &out);
        const info = try getInfo(&c, "tail", &req_buf, &out);
        try testing.expectEqual(info.points, info.indexed);
    }
}

test "e2e: an append to a built collection is linked with no read after it" {
    // findings 8: the drainer started only from a search or an info call, so
    // once W11's search stopped, the rest of its tail waited for the next
    // rebuild. An upsert starts it now; nothing below reads the collection
    // over the wire after the append, and the graph must still cover it.
    if (build_options.live_insert) return error.SkipZigTest;
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "drain", 8, 2), &out);
    var prng = std.Random.DefaultPrng.init(0xd4a4);
    const rnd = prng.random();
    const n = 500;
    const stored = try testing.allocator.alloc(f32, n * 8);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    try uploadRandom(&c, "drain", 8, stored, &req_buf, &out);
    _ = try waitGreen(&c, "drain", &req_buf, &out);

    const coll = h.engine.find("drain").?;
    var extra: [40][8]f32 = undefined;
    var sl: [40][]const f32 = undefined;
    var ids: [40]u64 = undefined;
    for (&extra, 0..) |*e, i| {
        for (e) |*x| x.* = rnd.floatNorm(f32);
        sl[i] = e;
        ids[i] = n + i;
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "drain", true, &ids, &sl), &out);
    var spins: usize = 0;
    while (coll.index.graph_count.load(.acquire) < n + 40) : (spins += 1) {
        if (spins > 10_000) return error.DrainerNeverPublished;
        const ts: linux.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    }
    try testing.expectEqual(core.collection.IndexState.ready, coll.index.state.load(.acquire));
}

test "e2e: score_threshold is strict, as Qdrant's check_threshold is" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    // Dot (3): scores against (1,0,0,0) are 3, 2, 1.
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "th", 4, 3), &out);
    const vecs = [_][4]f32{ .{ 3, 0, 0, 0 }, .{ 2, 0, 0, 0 }, .{ 1, 0, 0, 0 } };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*sl, i| sl.* = &vecs[i];
    const ids = [_]u64{ 1, 2, 3 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "th", true, &ids, &slices), &out);

    const q = [_]f32{ 1, 0, 0, 0 };
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "th", &q, .{ .limit = 10, .score_threshold = 2.0 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    var got_ids: [3]u64 = undefined;
    var got_scores: [3]f32 = undefined;
    // `> 2.0`: only the score of 3 passes; the point scoring exactly 2 is out.
    try testing.expectEqual(@as(usize, 1), try readFirstBatch(resp.body, &got_ids, &got_scores));
    try testing.expectEqual(@as(u64, 1), got_ids[0]);

    // Euclid (2): distances from the origin are 3, 2, 1; `< 2.0` keeps one.
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "the", 4, 2), &out);
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "the", true, &ids, &slices), &out);
    const zero = [_]f32{ 0, 0, 0, 0 };
    const resp2 = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "the", &zero, .{ .limit = 10, .score_threshold = 2.0 }), &out);
    try testing.expectEqual(grpc.Status.ok, resp2.status);
    try testing.expectEqual(@as(usize, 1), try readFirstBatch(resp2.body, &got_ids, &got_scores));
    try testing.expectEqual(@as(u64, 3), got_ids[0]);
}

test "e2e: limit 0 is INVALID_ARGUMENT, absent is 10" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "lim", 4, 3), &out);
    var vecs: [12][4]f32 = undefined;
    var slices: [12][]const f32 = undefined;
    var ids: [12]u64 = undefined;
    for (&vecs, 0..) |*v, i| {
        v.* = .{ @floatFromInt(i + 1), 0, 0, 0 };
        slices[i] = v;
        ids[i] = i;
    }
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "lim", true, &ids, &slices), &out);

    const q = [_]f32{ 1, 0, 0, 0 };
    var got_ids: [12]u64 = undefined;
    var got_scores: [12]f32 = undefined;
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "lim", &q, .{ .limit = 0, .limit_always = true }), &out);
        try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
        try testing.expect(std.mem.indexOf(u8, resp.message, "limit") != null);
    }
    {
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQuery(&req_buf, "lim", &q, .{ .limit = null }), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        try testing.expectEqual(@as(usize, 10), try readFirstBatch(resp.body, &got_ids, &got_scores));
    }
}
