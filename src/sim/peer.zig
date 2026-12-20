//! Each logical peer owns a unary gRPC stream. Streams on the same socket
//! share a preface, SETTINGS, output buffer and HPACK decoder.
//! Flow control, reset and completion go through the server's HTTP/2 stack.
const std = @import("std");
const net = @import("strawmann").net;
const h2 = net.h2;

pub const Call = struct {
    method: enum { health, list, exists, schema, groups, get, count, facet, query_batch, update_batch, update_vectors, delete_vectors, merge, replace, clear, remove, create_index, drop_index, create_vector, drop_vector, create, upsert, delete, scroll, query, timed_query, limit, drop, recreate },
    body: []const u8,
    fault: enum { none, reset, disconnect } = .none,
    stall: bool = false,

    fn path(self: Call) []const u8 {
        return switch (self.method) {
            .health => "/qdrant.Qdrant/HealthCheck",
            .list => "/qdrant.Collections/List",
            .exists => "/qdrant.Collections/CollectionExists",
            .schema => "/qdrant.Collections/Get",
            .groups => "/qdrant.Points/QueryGroups",
            .get => "/qdrant.Points/Get",
            .count => "/qdrant.Points/Count",
            .facet => "/qdrant.Points/Facet",
            .query_batch => "/qdrant.Points/QueryBatch",
            .update_batch => "/qdrant.Points/UpdateBatch",
            .update_vectors => "/qdrant.Points/UpdateVectors",
            .delete_vectors => "/qdrant.Points/DeleteVectors",
            .merge => "/qdrant.Points/SetPayload",
            .replace => "/qdrant.Points/OverwritePayload",
            .clear => "/qdrant.Points/ClearPayload",
            .remove => "/qdrant.Points/DeletePayload",
            .create_index => "/qdrant.Points/CreateFieldIndex",
            .drop_index => "/qdrant.Points/DeleteFieldIndex",
            .create_vector => "/qdrant.Points/CreateVectorName",
            .drop_vector => "/qdrant.Points/DeleteVectorName",
            .limit => "/qdrant.Collections/Update",
            .drop => "/qdrant.Collections/Delete",
            .create, .recreate => "/qdrant.Collections/Create",
            .upsert => "/qdrant.Points/Upsert",
            .delete => "/qdrant.Points/Delete",
            .scroll => "/qdrant.Points/Scroll",
            .query, .timed_query => "/qdrant.Points/Query",
        };
    }
};

pub const Reply = struct {
    delivered: bool = true,
    status: u32,
    body: []const u8,
};

pub const Options = struct {
    mode: enum { model, normal, persistent, saturate, backpressure, rate, allocation, build_failure, recovery, foreground } = .normal,
    fragment: ?u64 = null,
    window: u8 = 2,
    delay_ms: u32 = 0,
    fail_after: ?u16 = null,
};

pub const Session = struct {
    next: u31 = 1,
    decoder: net.hpack.Decoder = .init(),
};

pub const Peer = struct {
    incoming: ?std.Random.DefaultPrng,
    outgoing: ?std.Random.DefaultPrng,
    initial: u8,
    session: ?*Session,
    owner: bool,
    socket: net.server.Memory,
    call: Call,
    sid: u31,
    shared: bool,
    resumed: bool = false,
    response: Response = .{},
    sent: usize = 0,
    received: usize = 0,
    flushes: std.ArrayList(struct { end: usize, step: usize }) = .empty,
    transfers: std.ArrayList(struct { step: usize, sid: u31, len: usize }) = .empty,
    faulted: bool = false,
    credited: bool = false,
    suppressed: ?Reply = null,
    input: []const u8,
    output: []u8,

    pub fn init(alloc: std.mem.Allocator, socket: net.server.Memory, call: Call, shared: bool, index: usize, options: Options, session: ?*Session) !Peer {
        if (call.body.len > 8192) return error.RequestTooLarge;
        const owner = !shared or index == 0;
        const sid: u31 = if (session) |s| s.next else if (owner) 1 else 3;
        if (session) |s| s.next += 2;
        const bytes = try alloc.alloc(u8, 9216);
        const preface = if (sid == 1) h2.client_preface.len else 0;
        var out = h2.OutBuf.init(bytes[preface..]);
        if (sid == 1) {
            try socket.open();
            // Model a connection with most DATA bytes already spent.
            // SETTINGS controls stream credit only. All subsequent grants
            // go through the ordinary HTTP/2 input path.
            if (shared) socket.connection().h2c.send_window = options.window;
            @memcpy(bytes[0..preface], h2.client_preface);
            try out.frame(.settings, 0, 0, if (call.stall) &.{ 0, 4, 0, 0, 0, 0 } else &.{});
        }
        var headers: [256]u8 = undefined;
        var n = try net.hpack.Encoder.writeHeader(&headers, ":method", "POST");
        n += try net.hpack.Encoder.writeHeader(headers[n..], ":path", call.path());
        try out.frame(.headers, h2.Flags.end_headers, sid, headers[0..n]);
        const cursor = try out.beginFrame(.data, h2.Flags.end_stream, sid);
        net.grpc.writePrefix(out.body()[0..5], @intCast(call.body.len));
        @memcpy(out.body()[5..][0..call.body.len], call.body);
        try out.endFrame(cursor, call.body.len + 5);
        return .{
            .socket = socket,
            .call = call,
            .sid = sid,
            .session = session,
            .owner = owner,
            .initial = options.window,
            .incoming = if (options.fragment) |seed| std.Random.DefaultPrng.init(seed +% index) else null,
            .outgoing = if (options.fragment) |seed| std.Random.DefaultPrng.init((seed ^ 0xafe43d108fa8c17b) +% index) else null,
            .shared = shared,
            .input = bytes[0 .. preface + out.len],
            .output = if (owner) try alloc.alloc(u8, 65536) else &.{},
        };
    }

    fn chunk(source: *?std.Random.DefaultPrng, default: usize) usize {
        if (source.*) |*rng| return rng.random().intRangeAtMost(usize, 1, default * 2);
        return default;
    }

    pub fn receive(self: *Peer) !void {
        const end = @min(self.sent + chunk(&self.incoming, 31), self.input.len);
        try self.socket.receive(self.input[self.sent..end]);
        self.sent = end;
    }

    pub fn flush(self: *Peer, alloc: std.mem.Allocator, step: usize) !void {
        const end = @min(self.received + chunk(&self.outgoing, 23), self.output.len);
        const n = self.socket.flush(self.output[self.received..end]);
        if (n == 0) return error.OutputStalled;
        self.received += n;
        if (self.shared) try self.flushes.append(alloc, .{ .end = self.received, .step = step });
    }

    // Pause partway through the gRPC prefix or two bytes into the message.
    // The ordinary window recovery must allow the whole reply to drain.
    fn grant(self: *const Peer) u32 {
        return switch (self.call.fault) {
            .reset => 3,
            .disconnect => net.grpc.prefix_len + 2,
            .none => 65535,
        };
    }

    fn streamIndex(self: *const Peer) usize {
        // Both streams stay live until the second request has arrived.
        return if (self.owner) 0 else 1;
    }

    fn expectParked(self: *const Peer, offset: usize, window: i32) !void {
        const c = self.socket.connection();
        const i = self.streamIndex();
        const pending = &c.scratch[i].resp;
        const stream = &c.h2c.streams[i];
        if (stream.id != self.sid or pending.stage != .data or pending.off != offset or stream.window != window)
            return error.ExpectedBlockedData;
    }

    fn update(self: *Peer, sid: u31, amount: u32) !void {
        var bytes: [16]u8 = undefined;
        var out = h2.OutBuf.init(&bytes);
        var increment: [4]u8 = undefined;
        std.mem.writeInt(u32, &increment, amount, .big);
        try out.frame(.window_update, 0, sid, &increment);
        try self.socket.receive(out.written());
    }

    pub fn credit(self: *Peer) !void {
        try self.expectParked(0, 0);
        self.credited = true;
        if (!self.shared) return self.update(self.sid, self.grant());
        const conn = &self.socket.connection().h2c;
        const remaining = conn.send_window;
        if (remaining != self.initial and remaining != 0) return error.InvalidConnectionCredit;
        try self.update(self.sid, 3);
        // The first stream spends the remaining bytes. Its sibling has stream
        // credit but cannot send any DATA until stream zero gets credit.
        try self.expectParked(@intCast(remaining), 3 - remaining);
        if (conn.send_window != 0) return error.InvalidConnectionCredit;
    }

    pub fn replenish(peers: []Peer) !void {
        const first = &peers[0];
        try first.update(0, 65535);
        for (peers) |*peer| try peer.expectParked(3, 0);
        // Six prefix bytes in total, irrespective of which stream won.
        if (first.socket.connection().h2c.send_window != 65535 - 6 + @as(i32, first.initial))
            return error.InvalidConnectionCredit;
    }

    pub fn resumeStream(self: *Peer) !void {
        try self.expectParked(3, 0);
        try self.update(self.sid, 65535);
        self.resumed = true;
    }

    pub fn cancel(self: *Peer) !void {
        if (self.call.stall) try self.expectParked(self.grant(), 0);
        self.faulted = true;
        if (self.call.fault == .disconnect) return self.socket.close();
        var bytes: [16]u8 = undefined;
        var out = h2.OutBuf.init(&bytes);
        try out.frame(.rst_stream, 0, self.sid, &.{ 0, 0, 0, 8 });
        try self.socket.receive(out.written());
        if (self.call.stall) {
            const c = self.socket.connection();
            const i = self.streamIndex();
            if (c.state != .open or c.h2c.streams[i].state != .idle or c.scratch[i].resp.stage != .none)
                return error.StrandedReset;
        }
    }

    fn checkFragment(self: *const Peer, data: []const u8, completed: Reply) !void {
        if (data.len != self.grant() or completed.status != 0) return error.InvalidFragment;
        var prefix: [net.grpc.prefix_len]u8 = undefined;
        net.grpc.writePrefix(&prefix, @intCast(completed.body.len));
        const n = @min(data.len, prefix.len);
        if (!std.mem.eql(u8, data[0..n], prefix[0..n]) or !std.mem.startsWith(u8, completed.body, data[n..]))
            return error.InvalidFragment;
    }

    // Keep an independent copy before cancellation frees the stream arena.
    // Even when another write masks its effect, the handler must succeed.
    pub fn record(self: *Peer, alloc: std.mem.Allocator, completion: net.Completion) !void {
        if (self.call.fault == .none) return;
        self.suppressed = switch (completion.result) {
            .success => |ok| .{ .delivered = false, .status = 0, .body = try alloc.dupe(u8, ok.body) },
            .failure => |err| .{ .delivered = false, .status = @backingInt(err.status), .body = "" },
            .detached => unreachable,
        };
    }

    const Response = struct {
        body: std.ArrayList(u8) = .empty,
        status: ?u32 = null,
        headers: bool = false,
    };

    // Decode in wire order, keeping HPACK connection-wide and assembling
    // DATA and trailers separately for each stream.
    pub fn decode(alloc: std.mem.Allocator, peers: []Peer) !void {
        const owner = &peers[0];
        if (owner.call.fault == .disconnect and !owner.call.stall) return;
        var bytes: []const u8 = owner.output[0..owner.received];
        var local = net.hpack.Decoder.init();
        const decoder = if (owner.session) |session| &session.decoder else &local;
        var flush_index: usize = 0;
        while (bytes.len != 0) {
            if (bytes.len < 9) return error.ShortFrame;
            const header = h2.FrameHeader.parse(bytes[0..9]);
            if (header.length > bytes.len - 9) return error.ShortFrame;
            const data = bytes[9..][0..header.length];
            bytes = bytes[9 + header.length ..];
            if (header.frame_type == .goaway or header.frame_type == .rst_stream) return error.ServerReset;
            if (header.stream_id == 0 or header.frame_type == .window_update) continue;
            const peer = for (peers) |*candidate| {
                if (candidate.sid == header.stream_id) break candidate;
            } else return error.UnexpectedStream;
            const r = &peer.response;
            if ((peer.faulted and !peer.call.stall) or r.status != null) return error.UnexpectedResponse;
            switch (header.frame_type) {
                .headers => {
                    for (try decoder.decode(data)) |field| {
                        if (std.mem.eql(u8, field.name, ":status")) {
                            if (r.headers or !std.mem.eql(u8, field.value, "200")) return error.HttpStatus;
                            r.headers = true;
                        }
                        if (std.mem.eql(u8, field.name, "grpc-status")) {
                            if (r.status != null) return error.DuplicateStatus;
                            r.status = try std.fmt.parseInt(u32, field.value, 10);
                        }
                    }
                    if (header.hasFlag(h2.Flags.end_stream) != (r.status != null)) return error.InvalidTrailers;
                },
                .data => {
                    if (!r.headers or header.hasFlag(h2.Flags.end_stream)) return error.InvalidData;
                    try r.body.appendSlice(alloc, data);
                    if (owner.shared) {
                        // Attribute a frame to the flush carrying its last
                        // byte. The Rust audit accounts for DATA on the wire
                        // independently of the server's pending responses.
                        const end = owner.received - bytes.len;
                        while (owner.flushes.items[flush_index].end < end) flush_index += 1;
                        try owner.transfers.append(alloc, .{
                            .step = owner.flushes.items[flush_index].step,
                            .sid = header.stream_id,
                            .len = data.len,
                        });
                    }
                },
                else => return error.UnexpectedFrame,
            }
        }
        if (owner.shared) {
            const conn = owner.socket.connection();
            var total: usize = 0;
            for (peers) |*peer| {
                total += peer.response.body.items.len;
                const i = peer.streamIndex();
                if (conn.h2c.streams[i].state != .idle or conn.scratch[i].resp.stage != .none)
                    return error.StrandedStream;
            }
            if (conn.state != .open or conn.h2c.send_window < 0 or
                total + @as(usize, @intCast(conn.h2c.send_window)) != @as(usize, owner.initial) + 65535)
                return error.InvalidConnectionCredit;
        }
    }

    pub fn reply(self: *Peer) !Reply {
        if (self.faulted != (self.call.fault != .none) or self.credited != self.call.stall)
            return error.MissingControl;
        if (self.call.fault == .disconnect) {
            if (self.socket.connection().state != .free) return error.StrandedDisconnect;
            if (!self.call.stall) return self.suppressed orelse error.MissingCompletion;
        }
        const headers = self.response.headers;
        const status = self.response.status;
        const body = self.response.body;
        if (self.faulted) {
            const completed = self.suppressed orelse return error.MissingCompletion;
            if (self.call.stall) {
                if (!headers or status != null) return error.InvalidFragment;
                try self.checkFragment(body.items, completed);
            }
            return completed;
        }
        if (!headers or status == null) return error.MissingReply;
        if (status.? != 0 and body.items.len != 0) return error.UnexpectedErrorData;
        return .{ .status = status.?, .body = if (status.? == 0) try net.grpc.decodeMessage(body.items) else "" };
    }
};
