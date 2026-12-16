//! End-to-end transport tests.
const std = @import("std");
const linux = std.os.linux;
const strawmann_net = @import("../net/net.zig");
const proto = @import("../proto/proto.zig");
const h2 = strawmann_net.h2;
const grpc = strawmann_net.grpc;
const server = strawmann_net.server;
const wire = proto.wire;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const Harness = client_mod.Harness;
const buildCreateCollection = client_mod.buildCreateCollection;
const buildQueryBatch = client_mod.buildQueryBatch;
const Batches = client_mod.Batches;
const testing = std.testing;
const helpers = @import("e2e.zig");
const uploadRandom = helpers.uploadRandom;

/// A handler that takes a fixed 40 ms and answers OK, so queueing is the only
/// variable between requests.
fn slowDispatch(_: *anyopaque, _: usize, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 40 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    var w = wire.Writer.init(out.available());
    w.writeBoolField(1, true) catch @panic("response buffer full");
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = .ok,
        .body = out.commit(w.pos),
    };
}

fn timedCall(port: u16, out_time: *f64, failed: *std.atomic.Value(bool)) void {
    var c = Client.connect(port) catch {
        failed.store(true, .release);
        return;
    };
    defer c.close();
    var out: [1024]u8 = undefined;
    const resp = c.call("/x/y", &.{}, &out) catch {
        failed.store(true, .release);
        return;
    };
    if (resp.status != .ok) {
        failed.store(true, .release);
        return;
    }
    // `time` is field 2, appended by the worker.
    var r = wire.Reader.init(resp.body);
    var t: f64 = -1;
    while (!r.atEnd()) {
        const tag = r.tag() catch break;
        if (tag.field == 2) t = r.double() catch break else r.skip(tag.wire_type) catch break;
    }
    if (t < 0) failed.store(true, .release);
    out_time.* = t;
}

test "e2e: reported time includes the time spent queued for a worker" {
    // Two workers, four simultaneous requests, each 40 ms of handler time.
    // Two run at once; the other two wait a full request behind them, so
    // their `time` must be about twice the first pair's. Timing from dequeue
    // (the old behaviour) reports ~40 ms for all four, hiding a saturated
    // pool from the one number bfb takes as the server-side latency.
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 2,
        .streams_per_conn = 2,
        .connections_per_io = 4,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, slowDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();
    defer srv.stop();

    var times = [_]f64{ 0, 0, 0, 0 };
    var failed = std.atomic.Value(bool).init(false);
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, timedCall, .{ port, &times[i], &failed });
    for (threads) |t| t.join();
    try testing.expect(!failed.load(.acquire));

    std.mem.sort(f64, &times, {}, std.sort.asc(f64));
    // Everyone waited at least the handler's own 40 ms.
    try testing.expect(times[0] >= 0.039);
    // And the slowest waited for a whole earlier request as well. 1.6x rather
    // than 2x leaves room for scheduling jitter without letting the
    // dequeue-timed answer (ratio ~1.0) through.
    try testing.expect(times[3] >= times[0] * 1.6);
}

// =========================================================================
// Transport: frame sizes, flow control, cancellation, backpressure
// =========================================================================

/// The number of `ScoredPoint`s in each `BatchResult` of a QueryBatch
/// response, in order. Returns how many batches there were.
fn countBatchResults(body: []const u8, counts: []usize) !usize {
    var r = Batches.init(body);
    var n: usize = 0;
    while (try r.next()) |b| : (n += 1) {
        var batch = b;
        var k: usize = 0;
        while (try batch.next()) |_| k += 1;
        if (n < counts.len) counts[n] = k;
    }
    return n;
}

test "e2e: a QueryBatch response over 16 KiB is split into frames the client's max frame size allows" {
    // bfb's default search shape, 16 queries x limit 100, encodes to well
    // over hyper's 16 384-byte SETTINGS_MAX_FRAME_SIZE. Written as one DATA
    // frame it drew FRAME_SIZE_ERROR and a GOAWAY from the client, which
    // took every in-flight call on the connection with it. The test client
    // enforces the same limit (`Client.max_frame_size`), so this failed with
    // `error.FrameSizeError` before the body was split.
    var h = try Harness.start(testing.allocator);
    defer h.stop();
    var c = try Client.connect(h.port);
    defer c.close();

    const dim = 8;
    const n = 256;
    var req_buf: [1 << 18]u8 = undefined;
    var out: [1 << 18]u8 = undefined;
    _ = try c.call("/qdrant.Collections/Create", try buildCreateCollection(&req_buf, "wide", dim, 3), &out);

    const stored = try testing.allocator.alloc(f32, n * dim);
    defer testing.allocator.free(stored);
    var prng = std.Random.DefaultPrng.init(0xbead);
    for (stored) |*x| x.* = prng.random().float(f32);
    try uploadRandom(&c, "wide", dim, stored, &req_buf, &out);

    var qs: [16][]const f32 = undefined;
    for (&qs, 0..) |*q, i| q.* = stored[i * dim ..][0..dim];
    const resp = try c.call("/qdrant.Points/QueryBatch", try buildQueryBatch(&req_buf, "wide", &qs, 100), &out);
    try testing.expectEqual(grpc.Status.ok, resp.status);
    // The shape: several DATA frames, each within the limit (checked by the
    // client as it reads), then trailers.
    try testing.expect(resp.body.len > 16 * 1024);
    try testing.expect(resp.data_frames >= 2);
    try testing.expect(resp.saw_end_stream);

    var counts: [16]usize = undefined;
    try testing.expectEqual(@as(usize, 16), try countBatchResults(resp.body, &counts));
    for (counts) |k| try testing.expectEqual(@as(usize, 100), k);
}

/// A handler that answers with a body of `big_body_len` patterned bytes after
/// a short delay, so several are in flight at once and the responses are far
/// larger than a frame, a small write buffer, or a default flow-control
/// window.
const big_body_len: usize = 200 * 1024;
fn bigDispatch(_: *anyopaque, _: usize, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    const dst = out.available()[0..big_body_len];
    for (dst, 0..) |*b, i| b.* = @truncate(i ^ req.stream_id);
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = .ok,
        .body = out.commit(big_body_len),
        // The body is not a protobuf message; keep the worker from
        // appending a `time` field to it.
        .wants_time = false,
    };
}

fn expectBigBody(resp: Client.Response, sid: u31) !void {
    try testing.expectEqual(grpc.Status.ok, resp.status);
    try testing.expectEqual(big_body_len, resp.body.len);
    for (resp.body, 0..) |b, i| {
        if (b != @as(u8, @truncate(i ^ sid))) return error.BodyCorrupt;
    }
}

/// A server around `bigDispatch` with a deliberately small write buffer.
fn startBigServer(write_buffer: usize, workers: usize) !*server.Server {
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = workers,
        .streams_per_conn = 8,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = big_body_len + 64,
        .write_buffer = write_buffer,
        // Small, so a client that stops reading backs the write buffer up
        // within a few frames instead of after megabytes of kernel buffer.
        .sndbuf = 16 * 1024,
    }, bigDispatch, @ptrCast(&dummy));
    errdefer srv.deinit();
    _ = try srv.bind();
    try srv.start();
    return srv;
}

fn stopServer(srv: *server.Server) void {
    srv.stop();
    srv.deinit();
}

test "e2e: a body larger than the peer's windows is parked and finishes as WINDOW_UPDATEs arrive" {
    // A client at the RFC defaults, 65 535-byte windows, asking for 200 KiB:
    // the server may only send a window's worth, then must wait. It used to
    // send everything, which a conforming client answers with
    // FLOW_CONTROL_ERROR; the test client checks the same thing.
    const srv = try startBigServer(1 << 20, 2);
    defer stopServer(srv);
    const port = try server.boundPort(srv.io[0].listen_fd);

    var c = try Client.connectWith(port, .{ .stream_window = 65535, .conn_window = 65535 });
    defer c.close();
    const out = try testing.allocator.alloc(u8, big_body_len + 4096);
    defer testing.allocator.free(out);

    // Two in flight, so the connection window is contended as well.
    const a = try c.send("/x/y", &.{});
    const b = try c.send("/x/y", &.{});
    try expectBigBody(try c.readResponse(a, out), a);
    try expectBigBody(try c.readResponse(b, out), b);
    // Every DATA frame was released, so the window is back where it began.
    try testing.expectEqual(@as(i64, 65535), c.conn_window);
}

test "e2e: a slow reader with a small write buffer gets every response and no GOAWAY" {
    // Eight 200 KiB responses into a 32 KiB write buffer, to a client that
    // has stopped reading. Before parking, a completion that did not fit
    // became INTERNAL "response buffer overflow" (or was silently dropped),
    // and a PING arriving while the buffer was full turned into a
    // PROTOCOL_ERROR GOAWAY because its ACK could not be written.
    const srv = try startBigServer(32 * 1024, 2);
    defer stopServer(srv);
    const port = try server.boundPort(srv.io[0].listen_fd);

    var c = try Client.connectWith(port, .{ .rcvbuf = 4096 });
    defer c.close();

    var sids: [8]u31 = undefined;
    for (&sids, 0..) |*sid, i| {
        sid.* = try c.send("/x/y", &.{});
        // Control frames while the server's output is backed up.
        if (i % 2 == 0) try c.ping();
    }
    // Do not read: let the socket, then the write buffer, fill up.
    var ts = linux.timespec{ .sec = 0, .nsec = 300 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    // Now that the buffer is nearly full, a burst of PINGs whose ACKs
    // (17 bytes each) exceed the whole 32 KiB buffer, so the reader has to
    // pause and resume, whatever headroom the parked bodies left.
    for (0..2500) |_| try c.ping();
    _ = linux.nanosleep(&ts, null);

    const out = try testing.allocator.alloc(u8, big_body_len + 4096);
    defer testing.allocator.free(out);
    for (sids) |sid| try expectBigBody(try c.readResponse(sid, out), sid);
    try testing.expectEqual(@as(usize, 0), c.retainedFrames());

    // The connection is still good, and every PING was answered, none was
    // dropped and none turned into a GOAWAY.
    const again = try c.send("/x/y", &.{});
    try expectBigBody(try c.readResponse(again, out), again);
    try testing.expectEqual(@as(usize, 2504), c.ping_acks);
    // The reader did pause on the full buffer at least once, so the above
    // exercised the pause-and-resume path rather than a buffer that never
    // filled.
    try testing.expect(srv.totalStats().pauses > 0);
}

/// A handler that takes 20 ms and echoes the stream id, so a response can be
/// matched to its request.
fn echoDispatch(_: *anyopaque, _: usize, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    var w = wire.Writer.init(out.available());
    w.writeVarintFieldAlways(1, req.stream_id) catch @panic("response buffer full");
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = .ok,
        .body = out.commit(w.pos),
    };
}

fn expectEcho(resp: Client.Response, sid: u31) !void {
    try testing.expectEqual(grpc.Status.ok, resp.status);
    var r = wire.Reader.init(resp.body);
    const t = try r.tag();
    try testing.expectEqual(@as(u32, 1), t.field);
    try testing.expectEqual(@as(u64, sid), try r.varint());
}

test "e2e: streams cancelled under load are dropped, and every later request is answered" {
    // Four slots, one worker, and a client that cancels two of every four
    // requests while they are queued or running. A cancelled slot used to be
    // freed on the spot; the next HEADERS reused it under the worker, and
    // when that worker's completion arrived its `closeStream` reset the new
    // stream, whose response then never went out, while the cancelled
    // stream's response *did*. Here that shows up as a timeout on a later
    // read, or as frames retained for a cancelled stream id.
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 4,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, echoDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();
    defer srv.stop();

    var c = try Client.connect(port);
    defer c.close();
    var out: [4096]u8 = undefined;

    for (0..8) |round| {
        // Fill the pool: the first runs, the rest queue behind it.
        var sids: [4]u31 = undefined;
        for (&sids) |*sid| sid.* = try c.send("/x/y", &.{});
        // Cancel two: on even rounds two that are queued, on odd rounds the
        // one the worker is running and the one behind it. The RSTs land
        // within microseconds, while the worker is still on the first, so
        // every cancelled stream is dispatched-and-owned when reset. The
        // last stream is always kept: the single worker completes in order,
        // so by the time its response is read every cancelled completion
        // has drained and freed its slot for the next round.
        const drop = if (round % 2 == 0) [_]usize{ 1, 2 } else [_]usize{ 0, 1 };
        for (drop) |d| try c.reset(sids[d]);
        for (sids, 0..) |sid, i| {
            if (i == drop[0] or i == drop[1]) continue;
            try expectEcho(try c.readResponse(sid, &out), sid);
        }
    }
    // Every kept request was answered exactly once above. A cancelled one may
    // legally have been answered if its response beat the RST (counted in
    // `late_cancelled`, timing-dependent, so not asserted either way); what
    // must hold is that nothing is left over, nothing was stranded, and the
    // connection still serves.
    try testing.expectEqual(@as(usize, 0), c.retainedFrames());
    try testing.expectEqual(@as(u64, 32), srv.totalStats().requests);
    const after = try c.send("/x/y", &.{});
    try expectEcho(try c.readResponse(after, &out), after);
    try testing.expectEqual(@as(usize, 0), c.retainedFrames());
}

test "e2e: a stream reset while its body is parked frees the slot and the connection stays usable" {
    // With 65 535-byte windows the 200 KiB body parks after the first
    // window's worth. A reset then must drop the parked remainder and free
    // the slot; the parked state used to be dropped but the slot kept
    // `.closed` forever, since no completion was ever going to free it.
    // Eight slots, so nine further calls fail with REFUSED_STREAM if even one
    // leaked.
    const srv = try startBigServer(1 << 20, 1);
    defer stopServer(srv);
    const port = try server.boundPort(srv.io[0].listen_fd);

    var c = try Client.connectWith(port, .{ .stream_window = 65535, .conn_window = 65535 });
    defer c.close();
    const out = try testing.allocator.alloc(u8, big_body_len + 4096);
    defer testing.allocator.free(out);

    for (0..9) |_| {
        const sid = try c.send("/x/y", &.{});
        // Wait until the first window's worth is here, unread: the body is
        // parked on the server at exactly this point, so the reset lands on
        // a parked stream every time rather than whenever a sleep says.
        try c.awaitData(sid, 65535);
        try c.reset(sid);
        try c.dropResetFrames();
    }
    // Every slot must be free again: eight in flight at once, then a ninth,
    // each answered in full. A leaked slot shows as REFUSED_STREAM.
    var sids: [8]u31 = undefined;
    for (&sids) |*sid| sid.* = try c.send("/x/y", &.{});
    for (sids) |sid| try expectBigBody(try c.readResponse(sid, out), sid);
    const last = try c.send("/x/y", &.{});
    try expectBigBody(try c.readResponse(last, out), last);
    // The parked bodies did go out up to the window, were dropped as late
    // frames for a reset stream, and their bytes released.
    try testing.expect(c.late_cancelled > 0);
    try testing.expectEqual(@as(i64, 65535), c.conn_window);
}

test "e2e: stopping the server sends GOAWAY to open connections" {
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 2,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, echoDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();

    var c = try Client.connect(port);
    defer c.close();
    var out: [4096]u8 = undefined;
    const sid = try c.send("/x/y", &.{});
    try expectEcho(try c.readResponse(sid, &out), sid);

    srv.stop();
    // The next read yields the GOAWAY, then EOF: `readResponse` reports it
    // as an error rather than a timeout, and the frame names the last
    // stream the server processed.
    try testing.expectError(error.Goaway, c.readResponse(sid + 2, &out));
    var pos: usize = 0;
    var saw = false;
    while (pos + h2.frame_header_len <= c.len) {
        const fh = h2.FrameHeader.parse(c.buf[pos..][0..h2.frame_header_len]);
        if (fh.frame_type == .goaway) {
            const last = std.mem.readInt(u32, c.buf[pos + h2.frame_header_len ..][0..4], .big);
            try testing.expectEqual(@as(u32, sid), last);
            saw = true;
        }
        pos += h2.frame_header_len + fh.length;
    }
    try testing.expect(saw);
}

test "e2e: requests arriving during stop are answered or named below the GOAWAY, never stranded" {
    // One worker at 20 ms per request and a queue built up ahead of `stop`,
    // with the client still sending while the workers drain and join. `stop`
    // used to close the submit queue and join the workers with the I/O
    // threads still dispatching into it: those requests were counted in the
    // GOAWAY's last stream id and never answered.
    var dummy: u8 = 0;
    const srv = try server.Server.init(testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 32,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, echoDispatch, @ptrCast(&dummy));
    defer srv.deinit();
    const port = try srv.bind();
    try srv.start();

    var c = try Client.connect(port);
    defer c.close();
    var out: [4096]u8 = undefined;

    // Settle the connection (SETTINGS exchanged) before the server goes away.
    const warm = try c.send("/x/y", &.{});
    try expectEcho(try c.readResponse(warm, &out), warm);

    var sids: [32]u31 = undefined;
    var sent: usize = 0;
    // Enough queued that the join takes ~100 ms.
    while (sent < 5) : (sent += 1) sids[sent] = try c.send("/x/y", &.{});
    const stopper = try std.Thread.spawn(.{}, server.Server.stop, .{srv});
    // Keep sending while it stops, until the socket refuses or the slots
    // run out. Sends after the fd is closed fail; that is the end of it.
    while (sent < sids.len) : (sent += 1) {
        sids[sent] = c.send("/x/y", &.{}) catch break;
        var ts = linux.timespec{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    }
    stopper.join();
    c.peer_may_be_gone = true;

    // Every request is either answered (OK, or UNAVAILABLE once the workers
    // were gone), or lies above the GOAWAY's last stream id. None below it
    // may go unanswered.
    var answered: usize = 0;
    for (sids[0..sent]) |sid| {
        const resp = c.readResponse(sid, &out) catch |e| switch (e) {
            error.Goaway => {
                const last = c.goawayLastStream() orelse return error.GoawayWithoutFrame;
                try testing.expect(last < sid);
                break;
            },
            else => return e,
        };
        switch (resp.status) {
            .ok => try expectEcho(resp, sid),
            .unavailable => {},
            else => return error.UnexpectedStatus,
        }
        answered += 1;
    }
    // The five queued ahead of `stop` were all served.
    try testing.expect(answered >= 5);
}

// =========================================================================
// Semantics pinned after the conformance review
// =========================================================================
