//! Socket-level tests: a real server on a loopback port and a raw h2 client
//! small enough to live here, so connection-lifecycle behaviour is pinned
//! next to the code rather than only in the API-level suite. The tests that
//! drive the event loop's private steps stay in `server.zig`.

const std = @import("std");
const linux = std.os.linux;
const testing = std.testing;

const grpc = @import("grpc.zig");
const h2 = @import("h2.zig");
const hpack = @import("hpack.zig");
const server = @import("server.zig");
const notify = @import("worker.zig").notify;
const Address = server.Address;
const Completion = server.Completion;
const HandlerFn = server.HandlerFn;
const Memory = server.Memory;
const Request = server.Request;
const ResponseBuf = server.ResponseBuf;
const Server = server.Server;
const ioMain = server.ioMain;
const nowNs = @import("../sysinfo.zig").monotonicNs;
const setNoDelay = server.setNoDelay;
const sys = server.sys;

/// A blocking h2c client that speaks just enough to open a stream and read
/// frames back, with a receive timeout so a server that stops answering is a
/// test failure rather than a hang.
const RawClient = struct {
    fd: linux.fd_t,
    // SAFETY: only the first `len` bytes are read.
    buf: [64 * 1024]u8 = undefined,
    len: usize = 0,
    /// Bytes of the frame handed out by the last `readFrame`, dropped on
    /// the next.
    consumed: usize = 0,

    fn connect(port: u16) !RawClient {
        var c = try connectSilent(port);
        errdefer c.close();
        try c.writeAll(h2.client_preface);
        var ob: [64]u8 = undefined;
        var out = h2.OutBuf.init(&ob);
        try out.frame(.settings, 0, 0, &.{});
        try c.writeAll(out.written());
        return c;
    }

    /// A TCP connection that has sent nothing, not even the preface.
    fn connectSilent(port: u16) !RawClient {
        const fd = try sys.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
        errdefer sys.close(fd);
        var tv = linux.timeval{ .sec = 5, .usec = 0 };
        _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.RCVTIMEO, @ptrCast(&tv), @sizeOf(linux.timeval));
        setNoDelay(fd);
        const sa = Address.init(Address.loopback, port).sockaddrIn();
        if (linux.errno(linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;
        return .{ .fd = fd };
    }

    fn close(self: *RawClient) void {
        sys.close(self.fd);
    }

    fn writeAll(self: *RawClient, bytes: []const u8) !void {
        var sent: usize = 0;
        while (sent < bytes.len) {
            const n = try sys.write(self.fd, bytes[sent..]) orelse continue;
            if (n == 0) return error.Closed;
            sent += n;
        }
    }

    /// HEADERS with END_STREAM: a bodyless request for `path` on `sid`.
    fn sendRequest(self: *RawClient, sid: u31, path: []const u8) !void {
        var hb: [256]u8 = undefined;
        var hn: usize = 0;
        hn += try hpack.Encoder.writeHeader(hb[hn..], ":method", "POST");
        hn += try hpack.Encoder.writeHeader(hb[hn..], ":path", path);
        var ob: [512]u8 = undefined;
        var out = h2.OutBuf.init(&ob);
        try out.frame(.headers, h2.Flags.end_headers | h2.Flags.end_stream, sid, hb[0..hn]);
        try self.writeAll(out.written());
    }

    fn sendGoaway(self: *RawClient, last: u31) !void {
        var p: [8]u8 = undefined;
        std.mem.writeInt(u32, p[0..4], last, .big);
        std.mem.writeInt(u32, p[4..8], @backingInt(h2.ErrorCode.no_error), .big);
        var ob: [64]u8 = undefined;
        var out = h2.OutBuf.init(&ob);
        try out.frame(.goaway, 0, 0, &p);
        try self.writeAll(out.written());
    }

    const Frame = struct { header: h2.FrameHeader, payload: []const u8 };

    /// The next frame, or null on a clean EOF from the server. Errors on the
    /// receive timeout. The returned view into `buf` is valid until the next
    /// call, which is when the frame is compacted away.
    fn readFrame(self: *RawClient) !?Frame {
        if (self.consumed > 0) {
            const rest = self.len - self.consumed;
            std.mem.copyForwards(u8, self.buf[0..rest], self.buf[self.consumed..self.len]);
            self.len = rest;
            self.consumed = 0;
        }
        while (true) {
            if (self.len >= h2.frame_header_len) {
                const hd = h2.FrameHeader.parse(self.buf[0..h2.frame_header_len]);
                const total = h2.frame_header_len + hd.length;
                if (self.len >= total) {
                    self.consumed = total;
                    return .{ .header = hd, .payload = self.buf[h2.frame_header_len..total] };
                }
            }
            const got = sys.read(self.fd, self.buf[self.len..]) catch return error.ReadFailed;
            const n = got orelse return error.Timeout;
            if (n == 0) return null;
            self.len += n;
        }
    }

    /// The next frame on `sid` of the given type, skipping SETTINGS acks,
    /// WINDOW_UPDATEs and anything else on other streams.
    fn expectFrame(self: *RawClient, sid: u31, t: h2.FrameType) !Frame {
        while (true) {
            const f = (try self.readFrame()) orelse return error.UnexpectedEof;
            if (f.header.stream_id == sid and f.header.frame_type == t) return f;
        }
    }
};

/// A handler answering `ok` with an *empty* body, the shape of
/// `CollectionOperationResponse{result=false}` (proto3 omits a false bool).
fn emptyOkDispatch(_: *anyopaque, _: usize, req: *const Request, _: *ResponseBuf) Completion {
    return .{ .conn = req.conn, .stream_idx = req.stream_idx, .stream_id = req.stream_id, .result = .{ .success = .{} } };
}

/// The same after a pause, so a GOAWAY can land while the request is in
/// flight.
fn slowEmptyOkDispatch(ctx: *anyopaque, worker: usize, req: *const Request, out: *ResponseBuf) Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    return emptyOkDispatch(ctx, worker, req, out);
}

const TestServer = struct { srv: *Server, port: u16 };

fn startTestServer(handler: HandlerFn) !TestServer {
    return startTestServerTimeouts(handler, 30_000, 0);
}

fn startTestServerTimeouts(handler: HandlerFn, preface_timeout_ms: u64, idle_timeout_ms: u64) !TestServer {
    var dummy: u8 = 0;
    const srv = try Server.init(testing.allocator, .{
        .addr = Address.init(Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 4,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
        .write_buffer = 64 * 1024,
        .preface_timeout_ms = preface_timeout_ms,
        .idle_timeout_ms = idle_timeout_ms,
    }, handler, @ptrCast(&dummy));
    errdefer srv.deinit();
    const port = try srv.bind();
    try srv.start();
    return .{ .srv = srv, .port = port };
}

test "a server whose construction runs out of memory at any point frees what it had" {
    const T = struct {
        fn build(alloc: std.mem.Allocator) !void {
            var dummy: u8 = 0;
            const srv = try Server.init(alloc, .{
                .addr = Address.init(Address.loopback, 0),
                .streams_per_conn = 2,
                .connections_per_io = 2,
                .request_buffer = 16,
                .response_buffer = 16,
                .read_buffer = 16,
            }, emptyOkDispatch, @ptrCast(&dummy));
            srv.deinit();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, T.build, .{});
}

test "a second server on a taken port is refused, not given a share of its connections" {
    const s = try startTestServer(emptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var dummy: u8 = 0;
    const second = try Server.init(testing.allocator, .{
        .addr = Address.init(Address.loopback, s.port),
        .streams_per_conn = 1,
        .connections_per_io = 1,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, emptyOkDispatch, @ptrCast(&dummy));
    defer second.deinit();
    try testing.expectError(error.AddressInUse, second.bind());
}

test "time is appended even when the response body encodes to zero bytes" {
    // `CollectionOperationResponse{result=false}` (a delete of a missing
    // collection) has an empty body, and `time` used to be skipped for it,
    // so the client decoded `time = 0.0`. Qdrant always sends it.
    const s = try startTestServer(emptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    try cl.sendRequest(1, "/qdrant.Collections/Delete");
    _ = try cl.expectFrame(1, .headers);
    const data = try cl.expectFrame(1, .data);
    // 5-byte gRPC prefix, then exactly the `time` field: tag (2 << 3 | 1) and
    // a little-endian f64.
    try testing.expectEqual(@as(usize, grpc.prefix_len + 9), data.payload.len);
    try testing.expectEqual(@as(u8, 0x11), data.payload[grpc.prefix_len]);
    const t: f64 = @bitCast(std.mem.readInt(u64, data.payload[grpc.prefix_len + 1 ..][0..8], .little));
    try testing.expect(t >= 0 and t < 5);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
}

test "a client GOAWAY still gets its in-flight response, and new streams are refused" {
    // RFC 9113 §6.8: the GOAWAY sender expects responses on the streams it
    // already opened. The server used to close the connection on the spot
    // and drop the completion; the client saw EOF and no response.
    const s = try startTestServer(slowEmptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    try cl.sendRequest(1, "/a");
    try cl.sendGoaway(1);
    // A stream opened after our own GOAWAY: refused, not served.
    try cl.sendRequest(3, "/b");

    // Read to EOF: stream 3's RST arrives first (sent while parsing), then
    // stream 1's full response once the worker is done, then the server
    // closes.
    var saw_rst3 = false;
    var frames1: usize = 0;
    var ended1 = false;
    while (try cl.readFrame()) |f| {
        if (f.header.stream_id == 3) {
            try testing.expectEqual(h2.FrameType.rst_stream, f.header.frame_type);
            try testing.expectEqual(@backingInt(h2.ErrorCode.refused_stream), std.mem.readInt(u32, f.payload[0..4], .big));
            saw_rst3 = true;
        } else if (f.header.stream_id == 1) {
            frames1 += 1;
            switch (frames1) {
                1 => try testing.expectEqual(h2.FrameType.headers, f.header.frame_type),
                2 => {
                    try testing.expectEqual(h2.FrameType.data, f.header.frame_type);
                    try testing.expectEqual(@as(usize, grpc.prefix_len + 9), f.payload.len);
                },
                3 => {
                    try testing.expectEqual(h2.FrameType.headers, f.header.frame_type);
                    try testing.expect(f.header.hasFlag(h2.Flags.end_stream));
                    ended1 = true;
                },
                else => return error.TooManyFrames,
            }
        }
    }
    try testing.expect(saw_rst3);
    try testing.expect(ended1);
}

test "a client GOAWAY waits for the body of a stream already open" {
    const s = try startTestServer(emptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    var hb: [128]u8 = undefined;
    var ob: [256]u8 = undefined;
    var out = h2.OutBuf.init(&ob);
    const hn = try hpack.Encoder.writeHeader(&hb, ":path", "/a");
    try out.frame(.headers, h2.Flags.end_headers, 1, hb[0..hn]);
    try cl.writeAll(out.written());
    try cl.sendGoaway(1);
    // Longer than the I/O thread's 50 ms wait, so it has looked at the
    // connection at least once with only the open stream left.
    var ts = linux.timespec{ .sec = 0, .nsec = 150 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);

    out.reset();
    try out.frame(.data, h2.Flags.end_stream, 1, &.{ 0, 0, 0, 0, 0 });
    try cl.writeAll(out.written());
    _ = try cl.expectFrame(1, .headers);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
    // Answered: now the connection closes.
    while (try cl.readFrame()) |_| {}
}

/// Parks its request until `GatedDispatch.open` is set, so a test can order
/// the worker's completion against the I/O thread's exit.
const GatedDispatch = struct {
    var entered: std.atomic.Value(bool) = .init(false);
    var open: std.atomic.Value(bool) = .init(false);

    fn dispatch(ctx: *anyopaque, worker: usize, req: *const Request, out: *ResponseBuf) Completion {
        entered.store(true, .release);
        while (!open.load(.acquire)) {
            var ts = linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
            _ = linux.nanosleep(&ts, null);
        }
        return emptyOkDispatch(ctx, worker, req, out);
    }
};

fn waitFor(flag: *const std.atomic.Value(bool)) !void {
    for (0..5000) |_| {
        if (flag.load(.acquire)) return;
        var ts = linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    }
    return error.Timeout;
}

test "an I/O thread that stops with a completion queued still writes it" {
    // The window `stop` cannot close on its own: a worker pushes its last
    // completion after the I/O thread's final in-loop drain, and `running`
    // goes false before the loop looks again. Forced here by stopping the
    // I/O thread by hand while the worker is parked, then letting the
    // worker finish, then running `ioMain` once with `running` already
    // false, so only the drain after the loop can deliver the response.
    GatedDispatch.entered.store(false, .release);
    GatedDispatch.open.store(false, .release);
    const s = try startTestServer(GatedDispatch.dispatch);
    const io_threads = s.srv.io_threads;
    defer {
        GatedDispatch.open.store(true, .release);
        s.srv.stop();
        s.srv.io_threads = io_threads;
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    try cl.sendRequest(1, "/a");
    try waitFor(&GatedDispatch.entered);

    s.srv.running.store(false, .release);
    notify(s.srv.io[0].event_fd);
    io_threads[0].join();
    // `stop` joins nothing that was joined here.
    s.srv.io_threads = io_threads[0..0];

    const t = &s.srv.io[0];
    const before = t.completions.seq.load(.acquire);
    GatedDispatch.open.store(true, .release);
    for (0..5000) |_| {
        if (t.completions.seq.load(.acquire) != before) break;
        var ts = linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    } else return error.Timeout;

    ioMain(s.srv, 0);
    _ = try cl.expectFrame(1, .headers);
    _ = try cl.expectFrame(1, .data);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
}

fn sleepMs(ms: u64) void {
    var ts = linux.timespec{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * std.time.ns_per_ms) };
    _ = linux.nanosleep(&ts, null);
}

test "a connection that never sends the preface is closed after the preface timeout" {
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connectSilent(s.port);
    defer cl.close();
    // EOF well inside the client's 5 s receive timeout, with no frame: the
    // server never got far enough to send its SETTINGS.
    try testing.expectEqual(@as(?RawClient.Frame, null), try cl.readFrame());
}

/// Whether the server has closed its end, without blocking: a peek that
/// reads EOF.
fn peerClosed(cl: *RawClient) bool {
    var b: [1]u8 = undefined;
    const rc = linux.recvfrom(cl.fd, &b, 1, linux.MSG.PEEK | linux.MSG.DONTWAIT, null, null);
    return linux.errno(rc) == .SUCCESS and rc == 0;
}

test "the preface timeout counts from accept, so a trickled preface is closed too" {
    // It counted from the last byte: one byte every 29 s held a slot for
    // twelve minutes under the 30 s default.
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connectSilent(s.port);
    defer cl.close();
    // One byte every 40 ms, well inside the timeout each time; the whole
    // preface would take close to a second. Checked before each write, so
    // at most one byte lands on a closed socket (no SIGPIPE).
    var closed = false;
    for (h2.client_preface) |b| {
        if (peerClosed(&cl)) {
            closed = true;
            break;
        }
        try cl.writeAll(&.{b});
        sleepMs(40);
    }
    try testing.expect(closed);
}

test "a connection that sent the preface magic but no SETTINGS is closed after the preface timeout" {
    // The magic alone set `preface_seen`, and with idle off by default the
    // slot was held forever.
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connectSilent(s.port);
    defer cl.close();
    try cl.writeAll(h2.client_preface);
    // The server's SETTINGS, then EOF well inside the client's 5 s receive
    // timeout.
    while (try cl.readFrame()) |_| {}
}

test "the preface timeout does not apply once the preface is in, and idle is off by default" {
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();
    sleepMs(300);
    try cl.sendRequest(1, "/a");
    _ = try cl.expectFrame(1, .headers);
    _ = try cl.expectFrame(1, .data);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
}

/// Answers after 300 ms, three idle timeouts in the test below.
fn slowerEmptyOkDispatch(ctx: *anyopaque, worker: usize, req: *const Request, out: *ResponseBuf) Completion {
    sleepMs(300);
    return emptyOkDispatch(ctx, worker, req, out);
}

test "an idle connection gets a GOAWAY and is closed, but not while a request is in flight" {
    const s = try startTestServerTimeouts(slowerEmptyOkDispatch, 30_000, 100);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();
    try cl.sendRequest(1, "/a");
    // The request outlives the idle timeout three times over and is still
    // answered in full; only then does the quiet connection get its GOAWAY,
    // a whole idle timeout after the answer rather than with it: quiet
    // counts from the stream's completion, not from the request's last byte.
    var ended_ns: ?u64 = null;
    var goaway: ?u32 = null;
    while (try cl.readFrame()) |f| {
        if (f.header.stream_id == 1 and f.header.frame_type == .headers and f.header.hasFlag(h2.Flags.end_stream)) ended_ns = nowNs();
        if (f.header.frame_type == .goaway) {
            const gap_ms = (nowNs() - ended_ns.?) / std.time.ns_per_ms;
            try testing.expect(gap_ms >= 80);
            goaway = std.mem.readInt(u32, f.payload[4..8], .big);
        }
    }
    try testing.expect(ended_ns != null);
    try testing.expectEqual(@as(?u32, @backingInt(h2.ErrorCode.no_error)), goaway);
}

test "simulation in-memory peer splits a preface and flushes one byte at a time" {
    var context: u8 = 0;
    const srv = try Server.init(testing.allocator, .{
        .addr = Address.init(Address.loopback, 0),
        .connections_per_io = 1,
        .streams_per_conn = 1,
        .request_buffer = 2048,
        .response_buffer = 2048,
    }, emptyOkDispatch, &context);
    defer srv.deinit();
    const peer: Memory = .{ .server = srv, .slot = 0 };
    try peer.open();
    try testing.expectError(error.SlotBusy, peer.open());
    try peer.receive(h2.client_preface[0..5]);
    try testing.expect(!peer.connection().h2c.preface_seen);
    try peer.receive(h2.client_preface[5..]);
    const expected = peer.connection().out.len;
    try testing.expect(expected > 1);
    var byte: [1]u8 = undefined;
    for (0..expected) |_| try testing.expectEqual(1, peer.flush(&byte));
    try testing.expectEqual(0, peer.flush(&byte));
    peer.close();
    try peer.open();
    try testing.expect(!peer.connection().h2c.preface_seen);
    peer.close();
}
