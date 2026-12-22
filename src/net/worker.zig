//! A worker's side of a request: run the handler, stamp the `time` field,
//! and hand the completion back to the I/O thread that owns the connection.

const std = @import("std");
const linux = std.os.linux;

const connection = @import("connection.zig");
const Completion = connection.Completion;
const Connection = connection.Connection;
const HandlerFn = connection.HandlerFn;
const IoThread = connection.IoThread;
const Request = connection.Request;
const ResponseBuf = connection.ResponseBuf;
const sys = @import("sockets.zig").sys;
const sysinfo = @import("../sysinfo.zig");
const nowNs = sysinfo.monotonicNs;

/// One dequeued request. All returned slices belong to this stream, so the
/// worker can safely yield before publishing. Detached jobs publish later.
pub fn executeRequest(handler: HandlerFn, ctx: *anyopaque, index: usize, req: Request) ?Completion {
    var rb = responseArena(&req);
    var r = req;
    if (r.started_ns == 0) r.started_ns = nowNs();
    var completion = handler(ctx, index, &r, &rb);
    if (completion.result == .detached) return null;
    completion.conn = req.conn;
    completion.stream_idx = req.stream_idx;
    completion.stream_id = req.stream_id;
    return prepareCompletion(&rb, completion, r.started_ns);
}

/// Complete a stream from a handler that returned `detached`: the same
/// timing, `time` field and hand-off to the I/O thread an ordinary completion
/// gets from the worker loop, invoked by whichever worker finished the last
/// piece of the work. `rb` must be the stream's own response arena
/// (`responseArena`), with the body already committed into it.
pub fn completeDetached(req: *const Request, rb: *ResponseBuf, completion_in: Completion) void {
    var completion = completion_in;
    completion.conn = req.conn;
    completion.stream_idx = req.stream_idx;
    completion.stream_id = req.stream_id;
    std.debug.assert(completion.result != .detached);
    publish(prepareCompletion(rb, completion, req.started_ns));
}

/// The stream's response arena, for a handler completing a stream later than
/// the call that dispatched it (`completeDetached`). The worker loop builds
/// the same view for the synchronous path.
pub fn responseArena(req: *const Request) ResponseBuf {
    return .{ .buf = req.conn.scratch[req.stream_idx].response };
}

/// The bytes of the stream's request buffer after the body: free until the
/// stream completes, since the body was the last thing written there and the
/// slot is held until its completion is drained (a second `.request` for a
/// dispatched slot is refused, `h2.zig`). A handler may use them as scratch
/// that has to outlive its own call, which is what a batch fanned out across
/// workers needs and what §6.3's no-allocation-on-the-query-path rule leaves
/// no other room for. 64-byte aligned, so any struct fits.
pub fn requestSpare(req: *const Request) []align(64) u8 {
    const buf = req.conn.scratch[req.stream_idx].request;
    const base = @intFromPtr(buf.ptr);
    const body_end = @intFromPtr(req.body.ptr) + req.body.len;
    std.debug.assert(body_end >= base and body_end <= base + buf.len);
    const start = std.mem.alignForward(usize, body_end, 64);
    if (start >= base + buf.len) return &.{};
    const off = start - base;
    return @alignCast(buf[off..]);
}

/// Hand a sub-request to the worker pool: the same queue the I/O threads
/// submit to, so a sub-request queues behind whatever is already waiting and
/// no worker is reserved for it. False when the queue is full or closed; the
/// caller runs the piece itself then, so a batch never depends on the push.
pub fn submitSub(req: *const Request, sub: Request) bool {
    return req.conn.owner.submit.push(sub);
}

/// Time, `time` field, hand-off. Shared by the worker loop and
/// `completeDetached`; see the comments inline for why each part is here.
fn prepareCompletion(rb: *ResponseBuf, completion_in: Completion, started_ns: u64) Completion {
    var completion = completion_in;
    // §2: `time` must be "measured honestly at the RPC boundary". From
    // arrival on the I/O thread to the end of the handler: queueing plus
    // execution, which is what the client's server-side latency is. The
    // response write is not included, and neither is it in Qdrant's.
    switch (completion.result) {
        .detached => unreachable,
        .failure => |*failure| failure.message = ownMessage(rb, failure.message),
        .success => |*success| if (success.time_field) |field| {
            const tail = rb.available();
            if (tail.len < 9) {
                completion.result = .{ .failure = .{
                    .status = .resource_exhausted,
                    .message = "response too large for timing field: request fewer results or omit payloads",
                } };
            } else {
                const body = success.body;
                std.debug.assert(body.len == 0 or @intFromPtr(body.ptr) + body.len == @intFromPtr(tail.ptr));
                tail[0] = (@as(u8, field) << 3) | 1;
                std.mem.writeInt(u64, tail[1..9], @bitCast(elapsedSince(started_ns)), .little);
                const appended = rb.commit(9);
                success.body = if (body.len == 0) appended else body.ptr[0 .. body.len + 9];
            }
        },
    }
    return completion;
}

pub fn publish(completion: Completion) void {
    const conn = completion.conn;
    while (!conn.owner.completions.push(completion)) {
        std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
    }
    if (!sysinfo.simulation) notify(conn.owner.event_fd);
}

/// Notify an I/O thread that a completion is waiting.
pub fn notify(event_fd: linux.fd_t) void {
    const one: u64 = 1;
    _ = sys.write(event_fd, std.mem.asBytes(&one)) catch {};
}

/// `message`, in the stream's arena `rb`: as is when it is already there,
/// copied otherwise, cut to what the arena has left.
fn ownMessage(rb: *ResponseBuf, message: []const u8) []const u8 {
    const base = @intFromPtr(rb.buf.ptr);
    const at = @intFromPtr(message.ptr);
    if (message.len == 0 or (at >= base and at + message.len <= base + rb.buf.len)) return message;
    const n = @min(message.len, rb.available().len);
    @memcpy(rb.available()[0..n], message[0..n]);
    return rb.commit(n);
}

/// Seconds since a `nowNs()` stamp, saturating at zero for a stamp that
/// somehow post-dates now.
fn elapsedSince(started_ns: u64) f64 {
    const now = nowNs();
    return @as(f64, @floatFromInt(now -| started_ns)) / 1e9;
}

const testing = std.testing;

test "a refusal's message is the stream's own, not the worker's scratch it was built in" {
    const t = try testing.allocator.create(IoThread);
    defer testing.allocator.destroy(t);
    t.* = .{ .index = 0 };
    var conn: Connection = .{ .owner = t };
    var arena: [64]u8 = undefined;
    var rb = ResponseBuf{ .buf = &arena };
    var scratch = "Invalid json path: 'a['".*;
    publish(prepareCompletion(&rb, .{ .conn = &conn, .stream_idx = 0, .stream_id = 1, .result = .{ .failure = .{ .status = .invalid_argument, .message = &scratch } } }, nowNs()));
    // The worker's next request reuses its scratch before the I/O thread
    // writes the trailers.
    @memset(&scratch, 'x');
    const cm = t.completions.tryPop().?;
    try testing.expectEqualStrings("Invalid json path: 'a['", cm.result.failure.message);
}
