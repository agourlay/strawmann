//! A bounded unary gRPC peer. Each peer owns one stream in a round.
//! Flow control, reset and completion go through the server's HTTP/2 stack.
const std = @import("std");
const net = @import("strawmann").net;
const h2 = net.h2;

pub const Call = struct {
    method: enum { create, upsert, delete, scroll, query, health },
    body: []const u8,
    fault: enum { none, reset, disconnect } = .none,
    stall: bool = false,

    fn path(self: Call) []const u8 {
        return switch (self.method) {
            .create => "/qdrant.Collections/Create",
            .upsert => "/qdrant.Points/Upsert",
            .delete => "/qdrant.Points/Delete",
            .scroll => "/qdrant.Points/Scroll",
            .query => "/qdrant.Points/Query",
            .health => "/qdrant.Qdrant/HealthCheck",
        };
    }
};

pub const Reply = struct {
    status: u32,
    body: []const u8,
};

pub const Peer = struct {
    socket: net.server.Memory,
    call: Call,
    sent: usize = 0,
    received: usize = 0,
    faulted: bool = false,
    credited: bool = false,
    input: []const u8,
    output: []u8,

    pub fn init(alloc: std.mem.Allocator, socket: net.server.Memory, call: Call) !Peer {
        if (call.body.len > 8192) return error.RequestTooLarge;
        try socket.open();
        const bytes = try alloc.alloc(u8, 9216);
        @memcpy(bytes[0..h2.client_preface.len], h2.client_preface);
        var out = h2.OutBuf.init(bytes[h2.client_preface.len..]);
        // SETTINGS_INITIAL_WINDOW_SIZE = 0 parks DATA until WINDOW_UPDATE.
        try out.frame(.settings, 0, 0, if (call.stall) &.{ 0, 4, 0, 0, 0, 0 } else &.{});
        var headers: [256]u8 = undefined;
        var n = try net.hpack.Encoder.writeHeader(&headers, ":method", "POST");
        n += try net.hpack.Encoder.writeHeader(headers[n..], ":path", call.path());
        try out.frame(.headers, h2.Flags.end_headers, 1, headers[0..n]);
        const cursor = try out.beginFrame(.data, h2.Flags.end_stream, 1);
        net.grpc.writePrefix(out.body()[0..5], @intCast(call.body.len));
        @memcpy(out.body()[5..][0..call.body.len], call.body);
        try out.endFrame(cursor, call.body.len + 5);
        return .{
            .socket = socket,
            .call = call,
            .input = bytes[0 .. h2.client_preface.len + out.len],
            .output = try alloc.alloc(u8, 65536),
        };
    }

    pub fn receive(self: *Peer) !void {
        const end = @min(self.sent + 31, self.input.len);
        try self.socket.receive(self.input[self.sent..end]);
        self.sent = end;
    }

    pub fn flush(self: *Peer) !void {
        const end = @min(self.received + 23, self.output.len);
        const n = self.socket.flush(self.output[self.received..end]);
        if (n == 0) return error.OutputStalled;
        self.received += n;
    }

    pub fn control(self: *Peer, fault: bool) !void {
        var bytes: [16]u8 = undefined;
        var out = h2.OutBuf.init(&bytes);
        if (fault) {
            self.faulted = true;
            if (self.call.fault == .disconnect) return self.socket.close();
            try out.frame(.rst_stream, 0, 1, &.{ 0, 0, 0, 8 });
        } else {
            self.credited = true;
            try out.frame(.window_update, 0, 1, &.{ 0, 0, 255, 255 });
        }
        try self.socket.receive(out.written());
    }

    pub fn reply(self: *Peer, alloc: std.mem.Allocator) !?Reply {
        if (self.faulted and self.call.fault == .disconnect) return null;
        var bytes: []const u8 = self.output[0..self.received];
        var decoder = net.hpack.Decoder.init();
        var body: std.ArrayList(u8) = .empty;
        var status: ?u32 = null;
        var headers = false;
        while (bytes.len != 0) {
            if (bytes.len < 9) return error.ShortFrame;
            const header = h2.FrameHeader.parse(bytes[0..9]);
            if (header.length > bytes.len - 9) return error.ShortFrame;
            const data = bytes[9..][0..header.length];
            bytes = bytes[9 + header.length ..];
            if (header.frame_type == .goaway or header.frame_type == .rst_stream) return error.ServerReset;
            if (header.stream_id == 0 or header.frame_type == .window_update) continue;
            if (self.faulted or header.stream_id != 1 or status != null) return error.UnexpectedResponse;
            switch (header.frame_type) {
                .headers => {
                    for (try decoder.decode(data)) |field| {
                        if (std.mem.eql(u8, field.name, ":status")) {
                            if (headers or !std.mem.eql(u8, field.value, "200")) return error.HttpStatus;
                            headers = true;
                        }
                        if (std.mem.eql(u8, field.name, "grpc-status")) {
                            if (status != null) return error.DuplicateStatus;
                            status = try std.fmt.parseInt(u32, field.value, 10);
                        }
                    }
                    if (header.hasFlag(h2.Flags.end_stream) != (status != null)) return error.InvalidTrailers;
                },
                .data => {
                    if (!headers or header.hasFlag(h2.Flags.end_stream)) return error.InvalidData;
                    try body.appendSlice(alloc, data);
                },
                else => return error.UnexpectedFrame,
            }
        }
        if (self.faulted) return null;
        if (!headers or status == null) return error.MissingReply;
        return .{ .status = status.?, .body = if (status.? == 0) try net.grpc.decodeMessage(body.items) else "" };
    }
};
