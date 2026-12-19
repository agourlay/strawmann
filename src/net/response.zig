//! Flow-controlled response emission for the owning I/O thread.
//! The connection is supplied by the server to avoid a transport import cycle.
const std = @import("std");
const h2 = @import("h2.zig");
const grpc = @import("grpc.zig");
const nowNs = @import("../sysinfo.zig").monotonicNs;

/// A response in progress on the I/O thread.
///
/// A completion is not written in one piece: the DATA is bounded by the
/// peer's max frame size and by both flow-control windows, and every frame is
/// bounded by the room left in the connection's write buffer. Whatever cannot
/// go out now is left here and picked up by `resumePending` after a
/// WINDOW_UPDATE arrives or the buffer is flushed. Holding it in the stream's
/// own scratch keeps the completion queue free of head-of-line blocking: one
/// slow reader parks its own streams and nobody else's.
pub const PendingResponse = struct {
    stage: enum { none, headers, data, trailers } = .none,
    status: grpc.Status = .ok,
    /// Static storage or this stream's response arena, both stable until the
    /// slot is freed.
    message: []const u8 = "",
    body: []const u8 = "",
    /// Progress through `body` as `grpc.writeData` counts it.
    off: usize = 0,
};

/// Take ownership of a response for stream slot `idx` and write as much of
/// it as fits now. Whatever remains is picked up by `resumePending`.
pub fn queueResponse(c: anytype, idx: usize, status: grpc.Status, message: []const u8, body: []const u8) void {
    const pr = &c.scratch[idx].resp;
    std.debug.assert(pr.stage == .none);
    pr.* = .{ .stage = .headers, .status = status, .message = message, .body = body };
    pumpResponse(c, idx);
}

/// Advance a pending response as far as the write buffer and the send
/// windows allow, freeing the stream slot once the trailers are out.
///
/// Each stage starts only with `OutBuf.reserve` free, and each writes less
/// than that, so the buffer never drops below the control-frame headroom the
/// frame reader needs by more than one small frame.
fn pumpResponse(c: anytype, idx: usize) void {
    const pr = &c.scratch[idx].resp;
    const sid = c.h2c.streams[idx].id;
    while (true) switch (pr.stage) {
        .none => return,
        .headers => {
            if (c.out.available() < h2.OutBuf.reserve) return;
            if (pr.status != .ok) {
                // Trailers-only. Cannot fail: the message is bounded to
                // `grpc.max_message` encoded bytes and the headroom was just checked.
                grpc.writeError(&c.out, sid, pr.status, pr.message) catch @panic("trailers-only response exceeds the checked headroom");
                pr.stage = .none;
                streamDone(c, idx);
                return;
            }
            grpc.writeResponseHeaders(&c.out, sid) catch @panic("response headers exceed the checked headroom");
            pr.stage = .data;
        },
        .data => {
            pr.off = grpc.writeData(&c.h2c, &c.out, idx, pr.body, pr.off);
            if (pr.off < grpc.prefix_len + pr.body.len) return; // parked
            pr.stage = .trailers;
        },
        .trailers => {
            if (c.out.available() < h2.OutBuf.reserve) return;
            grpc.writeTrailers(&c.out, sid, .ok, "") catch @panic("trailers exceed the checked headroom");
            pr.stage = .none;
            streamDone(c, idx);
            return;
        },
    };
}

/// A response is fully written: free the slot, and start the idle clock
/// again. Quiet counted only from the last byte received, so a request that
/// ran longer than `--idle-timeout` had its connection sent a GOAWAY the
/// moment its answer was out.
fn streamDone(c: anytype, idx: usize) void {
    c.h2c.closeStream(idx);
    c.last_active_ns = nowNs();
}

/// Resume every parked response on the connection. Called after input has
/// been parsed (a WINDOW_UPDATE may have arrived) and after the write buffer
/// has been flushed (there is room again).
pub fn resumePending(c: anytype) void {
    for (c.scratch[0..c.h2c.usable_streams], 0..) |*sc, i| {
        if (sc.resp.stage != .none) pumpResponse(c, i);
    }
}
