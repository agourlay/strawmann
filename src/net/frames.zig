const std = @import("std");
const hpack = @import("hpack.zig");
/// RFC 9113 §3.4. Sent by the client immediately on connect.
pub const client_preface = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

pub const frame_header_len = 9;

pub const FrameType = enum(u8) {
    data = 0x0,
    headers = 0x1,
    priority = 0x2,
    rst_stream = 0x3,
    settings = 0x4,
    push_promise = 0x5,
    ping = 0x6,
    goaway = 0x7,
    window_update = 0x8,
    continuation = 0x9,
    _,
};

pub const Flags = struct {
    pub const end_stream: u8 = 0x1;
    pub const ack: u8 = 0x1; // SETTINGS and PING reuse bit 0
    pub const end_headers: u8 = 0x4;
    pub const padded: u8 = 0x8;
    pub const priority: u8 = 0x20;
};

/// RFC 9113 §7.
pub const ErrorCode = enum(u32) {
    no_error = 0x0,
    protocol_error = 0x1,
    internal_error = 0x2,
    flow_control_error = 0x3,
    settings_timeout = 0x4,
    stream_closed = 0x5,
    frame_size_error = 0x6,
    refused_stream = 0x7,
    cancel = 0x8,
    compression_error = 0x9,
    connect_error = 0xa,
    enhance_your_calm = 0xb,
    inadequate_security = 0xc,
    http_1_1_required = 0xd,
    _,
};

pub const SettingId = enum(u16) {
    header_table_size = 0x1,
    enable_push = 0x2,
    max_concurrent_streams = 0x3,
    initial_window_size = 0x4,
    max_frame_size = 0x5,
    max_header_list_size = 0x6,
    _,
};

pub const Error = error{
    /// A frame violated the protocol in a way that must close the connection.
    ProtocolError,
    /// A frame's length is illegal for its type.
    FrameSizeError,
    /// Flow-control accounting went negative or a window overflowed 2^31-1.
    FlowControlError,
    /// HPACK failed. RFC 9113 requires this be treated as a connection error.
    CompressionError,
    /// More concurrent streams than the pool allows.
    RefusedStream,
    /// The output buffer could not hold a frame we needed to write.
    OutputFull,
};

/// The GOAWAY code a connection error closes with. Exhaustive, so a new
/// `Error` needs its own code: the server's `else => .protocol_error` told a
/// client "protocol error" when the server had run out of output buffer
/// (`OutputFull`) or streams (`RefusedStream`).
pub fn errorCode(e: Error) ErrorCode {
    return switch (e) {
        Error.ProtocolError => .protocol_error,
        Error.FrameSizeError => .frame_size_error,
        Error.FlowControlError => .flow_control_error,
        Error.CompressionError => .compression_error,
        Error.RefusedStream => .refused_stream,
        Error.OutputFull => .internal_error,
    };
}

test "each connection error closes with its own GOAWAY code" {
    try std.testing.expectEqual(ErrorCode.protocol_error, errorCode(Error.ProtocolError));
    try std.testing.expectEqual(ErrorCode.frame_size_error, errorCode(Error.FrameSizeError));
    try std.testing.expectEqual(ErrorCode.flow_control_error, errorCode(Error.FlowControlError));
    try std.testing.expectEqual(ErrorCode.compression_error, errorCode(Error.CompressionError));
    try std.testing.expectEqual(ErrorCode.refused_stream, errorCode(Error.RefusedStream));
    try std.testing.expectEqual(ErrorCode.internal_error, errorCode(Error.OutputFull));
}

pub const FrameHeader = struct {
    length: u32,
    frame_type: FrameType,
    flags: u8,
    stream_id: u31,

    pub fn parse(buf: *const [frame_header_len]u8) FrameHeader {
        return .{
            .length = (@as(u32, buf[0]) << 16) | (@as(u32, buf[1]) << 8) | buf[2],
            .frame_type = @fromBackingInt(@intCast(buf[3])),
            .flags = buf[4],
            // The high bit is reserved and RFC 9113 §4.1 says a receiver must
            // ignore it rather than reject the frame.
            .stream_id = @truncate(std.mem.readInt(u32, buf[5..9], .big)),
        };
    }

    pub fn write(self: FrameHeader, buf: *[frame_header_len]u8) void {
        buf[0] = @truncate(self.length >> 16);
        buf[1] = @truncate(self.length >> 8);
        buf[2] = @truncate(self.length);
        buf[3] = @backingInt(self.frame_type);
        buf[4] = self.flags;
        std.mem.writeInt(u32, buf[5..9], self.stream_id, .big);
    }

    pub fn hasFlag(self: FrameHeader, f: u8) bool {
        return self.flags & f != 0;
    }
};

/// Settings we advertise, and the ones the peer has told us about. Of the
/// peer's, only the window and frame sizes are kept: nothing here would read
/// the others.
pub const Settings = struct {
    /// One source of truth with the decoder: `hpack.Decoder` refuses a
    /// dynamic table size update above this, so advertising anything else
    /// would break a peer that took us at our word.
    header_table_size: u32 = hpack.default_table_size,
    max_concurrent_streams: u32 = default_max_streams,
    initial_window_size: u32 = default_window,
    max_frame_size: u32 = default_max_frame,
    /// Advertised by `sendInitialFrames`, because it *is* enforced: the
    /// decoder's arena refuses a block past this size (`hpack.zig`), and a
    /// block that cannot be decoded in full desynchronises the dynamic table
    /// for every later request, so the refusal is a COMPRESSION_ERROR for the
    /// connection. Advisory in the RFC (§6.5.2), but a limit a peer is not
    /// told about is one it cannot stay under: a tonic client attaching a
    /// large auth token or tracing baggage used to lose every in-flight
    /// stream to a limit it had no way to know.
    ///
    /// The peer's value is not kept: what we send is `:status`,
    /// `content-type`, `grpc-status` and a `grpc-message` the encoder already
    /// bounds at 512 bytes of header block (`grpc.zig`), so there is no size
    /// decision here for a peer's limit to inform.
    max_header_list_size: u32 = 32 * 1024,

    /// §6.1: "Advertise a large `SETTINGS_INITIAL_WINDOW_SIZE` (e.g. 8 MiB)".
    /// The RFC's default is 65535, which stalls a 307 KB upsert batch into five
    /// round trips.
    pub const default_window: u32 = 8 * 1024 * 1024;

    /// The largest DATA payload we accept in one frame. The RFC permits
    /// 16384..16777215; 1 MiB keeps per-frame overhead negligible for large
    /// upserts without letting a peer force a huge single allocation.
    pub const default_max_frame: u32 = 1024 * 1024;

    pub const default_max_streams: u32 = 128;
};

/// Maximum concurrent streams, and therefore the size of the stream pool.
///
/// bfb's `-p` sets request concurrency and `-c 1` is its default, so all of it
/// multiplexes onto one connection (§6.1). 128 covers `-p 64` with headroom;
/// beyond it we return REFUSED_STREAM, which is a legal, retryable response
/// rather than a stall.
pub const max_streams = Settings.default_max_streams;
/// A fixed output buffer with frame-writing helpers.
///
/// §6.1: "Writev batching: coalesce all completed responses for a connection
/// into a single `writev` per epoll wakeup." Accumulating every frame into one
/// contiguous buffer is the simpler form of that: one `write` per wakeup rather
/// than one per frame, with no iovec bookkeeping.
pub const OutBuf = struct {
    buf: []u8,
    len: usize = 0,

    /// Headroom that response bodies leave free. Control frames the reader
    /// must emit while parsing (SETTINGS ack, PING ack, WINDOW_UPDATE top-ups,
    /// RST_STREAM for a refused stream, GOAWAY) and a response's trailers are
    /// all far smaller than this, so as long as bodies stop at `reserve` and
    /// the reader pauses input below `control_reserve`, `OutputFull` cannot
    /// reach a place that would have to drop a frame or tear the connection
    /// down.
    pub const reserve: usize = 1024;
    /// The most output a single inbound frame can generate: at most two
    /// control frames of 13 bytes each (a DATA frame that is padded, or being
    /// drained after an over-sized body, credits both the connection and the
    /// stream window), or one PING ack of 17. The reader stops parsing input while less than
    /// this is free and resumes once the buffer has been flushed.
    pub const control_reserve: usize = 64;

    pub fn init(buf: []u8) OutBuf {
        return .{ .buf = buf };
    }

    pub fn reset(self: *OutBuf) void {
        self.len = 0;
    }

    pub fn written(self: *const OutBuf) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn available(self: *const OutBuf) usize {
        return self.buf.len - self.len;
    }

    pub fn frame(self: *OutBuf, t: FrameType, flags: u8, stream_id: u31, payload: []const u8) Error!void {
        if (self.available() < frame_header_len + payload.len) return Error.OutputFull;
        const h = FrameHeader{
            .length = @intCast(payload.len),
            .frame_type = t,
            .flags = flags,
            .stream_id = stream_id,
        };
        h.write(self.buf[self.len..][0..frame_header_len]);
        self.len += frame_header_len;
        @memcpy(self.buf[self.len..][0..payload.len], payload);
        self.len += payload.len;
    }

    /// Reserve space for a frame header and return where the body starts, so a
    /// payload can be built in place and the length backfilled. Avoids staging
    /// a response in a scratch buffer and then copying it.
    pub fn beginFrame(self: *OutBuf, t: FrameType, flags: u8, stream_id: u31) Error!FrameCursor {
        if (self.available() < frame_header_len) return Error.OutputFull;
        const at = self.len;
        self.len += frame_header_len;
        return .{ .header_at = at, .frame_type = t, .flags = flags, .stream_id = stream_id };
    }

    pub const FrameCursor = struct {
        header_at: usize,
        frame_type: FrameType,
        flags: u8,
        stream_id: u31,
    };

    /// The writable region after a `beginFrame`.
    pub fn body(self: *OutBuf) []u8 {
        return self.buf[self.len..];
    }

    pub fn endFrame(self: *OutBuf, c: FrameCursor, body_len: usize) Error!void {
        if (self.available() < body_len) return Error.OutputFull;
        const h = FrameHeader{
            .length = @intCast(body_len),
            .frame_type = c.frame_type,
            .flags = c.flags,
            .stream_id = c.stream_id,
        };
        h.write(self.buf[c.header_at..][0..frame_header_len]);
        self.len += body_len;
    }
};
