const std = @import("std");
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const api = @import("api.zig");
const grpc = strawmann_net.grpc;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildUpsert = client_mod.buildUpsert;
const buildQueryBatch = client_mod.buildQueryBatch;
const writePointId = client_mod.writePointId;
const Batches = client_mod.Batches;
const testing = std.testing;
const helpers = @import("e2e.zig");
const waitGreen = helpers.waitGreen;

test "e2e: a batch of queries returns one BatchResult per query, in order" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    var req_buf: [1 << 16]u8 = undefined;
    var out: [1 << 16]u8 = undefined;

    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "b", 4, 3), &out);

    const vecs = [_][4]f32{ .{ 1, 0, 0, 0 }, .{ 0, 1, 0, 0 }, .{ 0, 0, 1, 0 } };
    var slices: [3][]const f32 = undefined;
    for (&slices, 0..) |*s, i| s.* = &vecs[i];
    const ids = [_]u64{ 100, 200, 300 };
    _ = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, "b", true, &ids, &slices), &out);

    // Three queries, each of which should return its own vector first.
    const q0 = [_]f32{ 1, 0, 0, 0 };
    const q1 = [_]f32{ 0, 1, 0, 0 };
    const q2 = [_]f32{ 0, 0, 1, 0 };
    var qs: [3][]const f32 = .{ &q0, &q1, &q2 };

    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "b", &qs, 1), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);

    var r = Batches.init(resp.body);
    var first_ids: [8]u64 = undefined;
    var batches: usize = 0;
    while (try r.next()) |b| : (batches += 1) {
        var batch = b;
        while (try batch.nextHit()) |hit| first_ids[batches] = hit.id;
    }

    try testing.expectEqual(@as(usize, 3), batches);
    try testing.expectEqual(@as(u64, 100), first_ids[0]);
    try testing.expectEqual(@as(u64, 200), first_ids[1]);
    try testing.expectEqual(@as(u64, 300), first_ids[2]);
}

/// Read every `BatchResult` of a `QueryBatchResponse`: `ids[k][..]` and
/// `scores[k][..]` for batch k, `counts[k]` how many. Returns the batch count.
fn readAllBatches(body: []const u8, ids: [][]u64, scores: [][]f32, counts: []usize) !usize {
    var r = Batches.init(body);
    var b: usize = 0;
    while (try r.next()) |pts| : (b += 1) {
        var batch = pts;
        var n: usize = 0;
        while (try batch.nextHit()) |hit| : (n += 1) {
            if (b < ids.len and n < ids[b].len) {
                ids[b][n] = hit.id;
                scores[b][n] = hit.score;
            }
        }
        if (b < counts.len) counts[b] = n;
    }
    return b;
}

/// Create `name` (d=16, Euclid), upsert `n` random vectors under ids 0..n,
/// wait until the collection is Green, and return the stored vectors.
fn fillIndexed(alloc: std.mem.Allocator, c: *Client, name: []const u8, n: usize, seed: u64) ![]f32 {
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, name, 16, 2), &out);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const stored = try alloc.alloc(f32, n * 16);
    errdefer alloc.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    var batch_ids: [50]u64 = undefined;
    var batch_vecs: [50][]const f32 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 50) {
        const m = @min(50, n - i);
        for (0..m) |j| {
            batch_ids[j] = i + j;
            batch_vecs[j] = stored[(i + j) * 16 ..][0..16];
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsert(&req_buf, name, true, batch_ids[0..m], batch_vecs[0..m]), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
    }
    // Green three times, the way bfb polls; a build racing the queries
    // below would make graph and brute-force answers differ mid-test.
    _ = try waitGreen(c, name, &req_buf, &out);
    return stored;
}

test "e2e: a QueryBatch fanned out across workers answers exactly what one query per request does" {
    // The dispatching worker used to run a batch's queries one after
    // another on its own core. Now queries 1..n-1 go back on the worker
    // queue and run wherever they are picked up (`batch.BatchJob`), so
    // the property to pin is that nothing about the answer changed: same
    // ids, same scores, same order per query, and the batches in wire order.
    try batchAnswersAsSingles(true);
}

test "e2e: a QueryBatch with --no-batch-fanout runs on one worker and answers the same" {
    // The A/B arm for laion W5 at 0.86x (1109): under W4's load the fan-out
    // spreads a batch over every worker's cache, and Qdrant runs one
    // segment's batch on one thread.
    try batchAnswersAsSingles(false);
}

fn batchAnswersAsSingles(fan_out: bool) !void {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    h.engine.batch_fanout = fan_out;
    var c = try Client.connect(h.port);
    defer c.close();

    const n = 600;
    const stored = try fillIndexed(testing.allocator, &c, "fan", n, 0xfa17);
    defer testing.allocator.free(stored);

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    const k = 7;
    const nq = 64;

    // One query per request: the reference.
    var ref_ids: [nq][k]u64 = undefined;
    var ref_scores: [nq][k]f32 = undefined;
    var ref_counts: [nq]usize = undefined;
    var qs: [nq][]const f32 = undefined;
    for (0..nq) |qi| {
        qs[qi] = stored[((qi * 13 + 5) % n) * 16 ..][0..16];
        var one: [1][]const f32 = .{qs[qi]};
        const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "fan", &one, k), &out);
        try testing.expectEqual(grpc.Status.ok, resp.status);
        var ids: [1][]u64 = .{&ref_ids[qi]};
        var scores: [1][]f32 = .{&ref_scores[qi]};
        var counts: [1]usize = undefined;
        try testing.expectEqual(@as(usize, 1), try readAllBatches(resp.body, &ids, &scores, &counts));
        ref_counts[qi] = counts[0];
        try testing.expectEqual(@as(usize, k), counts[0]);
        // The query is a stored vector, so it leads its own result.
        try testing.expectEqual(@as(u64, (qi * 13 + 5) % n), ref_ids[qi][0]);
    }

    // The same 64 as one batch, fanned out unless the engine says not to.
    const before = api.batch.batches_fanned_out.load(.monotonic);
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "fan", &qs, k), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(before + @intFromBool(fan_out), api.batch.batches_fanned_out.load(.monotonic));
    var got_ids: [nq][k]u64 = undefined;
    var got_scores: [nq][k]f32 = undefined;
    var got_counts: [nq]usize = undefined;
    var ids_v: [nq][]u64 = undefined;
    var scores_v: [nq][]f32 = undefined;
    for (0..nq) |i| {
        ids_v[i] = &got_ids[i];
        scores_v[i] = &got_scores[i];
    }
    try testing.expectEqual(@as(usize, nq), try readAllBatches(resp.body, &ids_v, &scores_v, &got_counts));
    for (0..nq) |qi| {
        try testing.expectEqual(ref_counts[qi], got_counts[qi]);
        try testing.expectEqualSlices(u64, &ref_ids[qi], &got_ids[qi]);
        try testing.expectEqualSlices(f32, &ref_scores[qi], &got_scores[qi]);
    }
    // And `time` is still on the wire (field 2, fixed64) for the detached
    // completion, appended by the finishing worker rather than the loop.
    {
        var r = wire.Reader.init(resp.body);
        var saw_time = false;
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == 2 and t.wire_type == .fixed64) {
                const secs: f64 = @bitCast(try r.fixed64());
                try testing.expect(secs > 0 and secs < 10);
                saw_time = true;
            } else try r.skip(t.wire_type);
        }
        try testing.expect(saw_time);
    }
}

test "e2e: a batch that does not fit its request buffer's spare bytes runs sequentially, unchanged" {
    // The job lives after the body in the stream's request buffer; a
    // buffer too small for it must not refuse the batch, only stop
    // parallelising it. 8 KiB leaves less than the job header, so nothing
    // fans out and the answers are the same.
    var h = try Harness.startWith(testing.allocator, 8192);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    const n = 200;
    const stored = try fillIndexed(testing.allocator, &c, "seq", n, 0x5e9);
    defer testing.allocator.free(stored);

    var req_buf: [8192]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    const nq = 8;
    var qs: [nq][]const f32 = undefined;
    for (0..nq) |qi| qs[qi] = stored[(qi * 17 % n) * 16 ..][0..16];
    const before = api.batch.batches_fanned_out.load(.monotonic);
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "seq", &qs, 3), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(before, api.batch.batches_fanned_out.load(.monotonic));
    var ids: [nq][3]u64 = undefined;
    var scores: [nq][3]f32 = undefined;
    var counts: [nq]usize = undefined;
    var ids_v: [nq][]u64 = undefined;
    var scores_v: [nq][]f32 = undefined;
    for (0..nq) |i| {
        ids_v[i] = &ids[i];
        scores_v[i] = &scores[i];
    }
    try testing.expectEqual(@as(usize, nq), try readAllBatches(resp.body, &ids_v, &scores_v, &counts));
    for (0..nq) |qi| try testing.expectEqual(@as(u64, qi * 17 % n), ids[qi][0]);
}

test "e2e: a point with an empty vectors message is refused for having no vector" {
    // `Vectors` is a oneof; neither field set used to read as the named
    // case and came back "named vector spaces (phase 2)".
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    var req_buf: [4096]u8 = undefined;
    var out: [4096]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "nv", 4, 2), &out);

    var w = wire.Writer.init(&req_buf);
    try w.writeStringField(1, "nv");
    try w.writeBoolField(2, true);
    const pt = try w.beginNested(3, 3);
    try writePointId(&w, 7);
    const vs = try w.beginNested(4, 3);
    try w.endNested(vs);
    try w.endNested(pt);
    const resp = try c.call("/qdrant.Points/Upsert", w.written(), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "no vector") != null);
}

test "e2e: one refused query fails the whole fanned-out batch, as Qdrant does" {
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();
    const n = 300;
    const stored = try fillIndexed(testing.allocator, &c, "bad", n, 0xbad);
    defer testing.allocator.free(stored);

    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 16]u8 = undefined;
    const nq = 40;
    var qs: [nq][]const f32 = undefined;
    for (0..nq) |qi| qs[qi] = stored[(qi % n) * 16 ..][0..16];
    // Query 20 has the wrong dimension: refused by name, whichever worker
    // meets it, and the batch carries no partial result.
    const short = [_]f32{ 1, 2, 3 };
    qs[20] = &short;
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "bad", &qs, 5), &out);
    try testing.expectEqual(grpc.Status.invalid_argument, resp.status);
    try testing.expect(std.mem.indexOf(u8, resp.message, "dimension") != null);
    try testing.expectEqual(@as(usize, 0), resp.body.len);
}

test "e2e: fanned-out batches from concurrent connections interleave on the pool and stay correct" {
    // Two connections each send batches back to back while two workers
    // serve both; sub-requests of one batch queue behind pieces of the
    // other. Every answer must still lead with the query's own id.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    const n = 400;
    // Filled through a connection that is closed before the runners start:
    // the harness has two connection slots and each runner wants one.
    const stored = blk: {
        var c0 = try Client.connect(h.port);
        defer c0.close();
        break :blk try fillIndexed(testing.allocator, &c0, "mix", n, 0x1e5);
    };
    defer testing.allocator.free(stored);

    const Runner = struct {
        fn run(port: u16, vecs: []const f32, seed: usize, failures: *std.atomic.Value(u32)) void {
            var c = Client.connect(port) catch {
                _ = failures.fetchAdd(1, .monotonic);
                return;
            };
            defer c.close();
            var req_buf: [1 << 17]u8 = undefined;
            var out: [1 << 17]u8 = undefined;
            const nq = 24;
            var qs: [nq][]const f32 = undefined;
            var expect: [nq]u64 = undefined;
            for (0..40) |round| {
                for (0..nq) |qi| {
                    const id = (round * 31 + qi * 7 + seed) % n;
                    qs[qi] = vecs[id * 16 ..][0..16];
                    expect[qi] = id;
                }
                const body = buildQueryBatch(&req_buf, "mix", &qs, 3) catch {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                };
                const resp = c.call("/qdrant.Points/QueryBatch", body, &out) catch {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                };
                if (resp.status != .ok) {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                }
                var ids: [nq][3]u64 = undefined;
                var scores: [nq][3]f32 = undefined;
                var counts: [nq]usize = undefined;
                var ids_v: [nq][]u64 = undefined;
                var scores_v: [nq][]f32 = undefined;
                for (0..nq) |i| {
                    ids_v[i] = &ids[i];
                    scores_v[i] = &scores[i];
                }
                const got = readAllBatches(resp.body, &ids_v, &scores_v, &counts) catch 0;
                if (got != nq) {
                    _ = failures.fetchAdd(1, .monotonic);
                    return;
                }
                for (0..nq) |qi| {
                    if (counts[qi] != 3 or ids[qi][0] != expect[qi]) {
                        _ = failures.fetchAdd(1, .monotonic);
                        return;
                    }
                }
            }
        }
    };
    var failures = std.atomic.Value(u32).init(0);
    const before = api.batch.batches_fanned_out.load(.monotonic);
    var t1 = try std.Thread.spawn(.{}, Runner.run, .{ h.port, stored, @as(usize, 1), &failures });
    var t2 = try std.Thread.spawn(.{}, Runner.run, .{ h.port, stored, @as(usize, 2), &failures });
    t1.join();
    t2.join();
    try testing.expectEqual(@as(u32, 0), failures.load(.monotonic));
    try testing.expectEqual(before + 80, api.batch.batches_fanned_out.load(.monotonic));
}
