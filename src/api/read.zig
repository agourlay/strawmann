//! Point lookup and exact aggregations. The filtered scans share the search predicate.
const std = @import("std");
const core = @import("../core/core.zig");
const value = @import("../core/value.zig");
const path = @import("../core/path.zig");
const wire = @import("../wire.zig");
const msg = @import("../proto/messages.zig");
const query = @import("../proto/queries.zig");
const server = @import("../net/net.zig").server;
const Context = @import("engine.zig").Context;
const reply = @import("reply.zig");
const predicate = @import("predicate.zig");
const points = @import("points.zig");
const output = @import("output.zig");

const Kind = enum { get, count, facet };
const Request = struct {
    name: []const u8 = "",
    key: []const u8 = "",
    limit: u64 = 10,
    timeout: ?u64 = null,
    payload: bool = false,
    selector: ?query.PayloadSelector = null,
    vectors: query.VectorSelector = .none,
    filter: ?core.payload.Filter = null,

    fn decode(kind: Kind, body: []const u8) !Request {
        var request: Request = .{};
        var r = wire.Reader.init(body);
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == 1) {
                request.name = try r.bytes();
                continue;
            }
            switch (kind) {
                .get => switch (t.field) {
                    4 => request.payload = try query.decodeWithPayloadSelector(&r, &request.selector),
                    5 => request.vectors = try query.decodeWithVectorsSelector(&r),
                    6 => try query.readConsistency(&r),
                    7 => return error.ShardKey,
                    8 => request.timeout = try query.readTimeout(&r),
                    else => try r.skip(t.wire_type),
                },
                .count => switch (t.field) {
                    2 => request.filter = try msg.decodeFilter(try r.bytes()),
                    3 => _ = try r.boolean(),
                    4 => try query.readConsistency(&r),
                    5 => return error.ShardKey,
                    6 => request.timeout = try query.readTimeout(&r),
                    else => try r.skip(t.wire_type),
                },
                .facet => switch (t.field) {
                    2 => request.key = try r.bytes(),
                    3 => request.filter = try msg.decodeFilter(try r.bytes()),
                    4 => request.limit = try r.varint(),
                    5 => _ = try r.boolean(),
                    6 => request.timeout = try query.queryTimeout(&r),
                    7 => try query.readConsistency(&r),
                    8 => return error.ShardKey,
                    else => try r.skip(t.wire_type),
                },
            }
        }
        return request;
    }
};

pub fn handle(kind: Kind, ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    const params = Request.decode(kind, body) catch |e| return switch (e) {
        error.ShardKey => reply.err(req, .unimplemented, "sharding"),
        else => reply.decodeErr(req, e),
    };
    if (reply.queryExpired(req, params.timeout)) |failure| return failure;
    const held = ctx.engine.acquire(params.name) orelse return reply.notFound(req);
    defer held.release();
    const coll = held.coll;
    var w = wire.Writer.init(out.available());
    switch (kind) {
        .get => {
            const selection = output.resolve(coll, params.vectors) orelse return reply.err(req, .invalid_argument, "unknown vector name in with_vectors");
            var ids: msg.SetPayloadPoints.IdIterator = .{ .inner = msg.RepeatedField.init(body, 2) };
            var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
            defer seen.deinit(ctx.engine.alloc);
            while (ids.next() catch |e| return reply.decodeErr(req, e)) |raw| {
                const id = points.toExternalId(raw) orelse return reply.err(req, .invalid_argument, "invalid point id");
                const off = coll.liveOffset(id) orelse continue;
                const entry = seen.getOrPut(ctx.engine.alloc, off) catch return reply.err(req, .resource_exhausted, "id allocation failed");
                if (!entry.found_existing) output.retrieved(&w, 1, coll, off, params.payload, params.selector, selection, null) catch return overflow(req);
            }
        },
        .count, .facet => {
            // SAFETY: only prepared predicates read their initialized state.
            var state: predicate.PredicateState = undefined;
            const filter = if (params.filter) |*f| blk: {
                ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch return reply.err(req, .resource_exhausted, "predicate allocation failed");
                break :blk predicate.preparePredicate(ctx, coll, f, &state).filter;
            } else null;
            const bound = coll.id_space.count();
            if (kind == .count) {
                var count: u64 = 0;
                for (0..bound) |off| count += @intFromBool(coll.admitted(filter, @intCast(off)));
                const result = w.beginNested(1, 1) catch return overflow(req);
                w.writeVarintField(1, count) catch return overflow(req);
                w.endNested(result) catch return overflow(req);
            } else {
                if (coll.exceedsQueryLimit(params.limit)) return reply.err(req, .invalid_argument, "facet limit exceeds collection limit");
                coll.payload.lockFields();
                defer coll.payload.unlockFields();
                const field = coll.payload.field(params.key) orelse return noIndex(req);
                var facets: Facets = .{ .alloc = ctx.engine.alloc, .kind = switch (field.index) {
                    .keyword, .integer, .uuid, .boolean => field.kind(),
                    else => return noIndex(req),
                } };
                defer facets.deinit();
                for (0..bound) |i| {
                    facets.offset = @intCast(i);
                    if (!coll.admitted(filter, facets.offset)) continue;
                    if (path.visitPath(coll.payload.get(facets.offset), field.first, field.steps, &facets))
                        return reply.err(req, .resource_exhausted, "facet allocation failed");
                }
                facets.encode(&w, params.limit) catch return overflow(req);
            }
        },
    }
    return reply.queryResult(req, out.commit(w.pos), params.timeout);
}

test "read options validate replica counts and distinguish omitted and invalid deadlines" {
    for ([_]Kind{ .get, .count, .facet }, [_]u8{ 0x32, 0x22, 0x3a }) |kind, tag| {
        try std.testing.expectError(error.InvalidArgument, Request.decode(kind, &.{ tag, 2, 16, 0 }));
        _ = try Request.decode(kind, &.{ tag, 2, 16, 2 });
    }
    try std.testing.expect((try Request.decode(.get, &.{ 64, 0 })).timeout == null);
    try std.testing.expect((try Request.decode(.count, &.{ 48, 0 })).timeout == null);
    try std.testing.expectError(error.InvalidArgument, Request.decode(.facet, &.{ 48, 0 }));
    try std.testing.expectEqual(3, (try Request.decode(.facet, &.{ 48, 3 })).timeout.?);
}

fn overflow(req: *const server.Request) server.Completion {
    return reply.err(req, .resource_exhausted, "read response exceeds the buffer");
}
fn noIndex(req: *const server.Request) server.Completion {
    return reply.err(req, .invalid_argument, "No appropriate index for faceting");
}

const Facets = struct {
    alloc: std.mem.Allocator,
    kind: core.payload.Kind,
    uuids: std.AutoHashMapUnmanaged(u128, usize) = .empty,
    offset: u32 = 0,
    strings: std.StringHashMapUnmanaged(usize) = .empty,
    numbers: std.AutoHashMapUnmanaged(i64, usize) = .empty,
    hits: std.ArrayList(Hit) = .empty,

    const Hit = struct {
        key: value.Decoded,
        count: usize = 0,
        last: ?u32 = null,
        fn before(_: void, a: Hit, b: Hit) bool {
            if (a.count != b.count) return a.count > b.count;
            return switch (a.key) {
                .boolean => |v| !v and b.key.boolean,
                .integer => |n| n < b.key.integer,
                .string => |s| std.mem.lessThan(u8, s, b.key.string),
                else => unreachable,
            };
        }
    };

    fn deinit(self: *Facets) void {
        self.uuids.deinit(self.alloc);
        self.strings.deinit(self.alloc);
        self.numbers.deinit(self.alloc);
        self.hits.deinit(self.alloc);
    }

    pub fn visit(self: *Facets, raw: []const u8) bool {
        var values = value.Scalars.init(raw) catch return false;
        while (values.next() catch return false) |key| {
            const slot = if (self.kind == .uuid) blk: {
                if (key != .string) continue;
                const id = core.ids.parseUuidLenient(key.string) orelse continue;
                const e = self.uuids.getOrPut(self.alloc, id.uuid) catch return true;
                if (!e.found_existing) e.value_ptr.* = self.hits.items.len;
                break :blk e.value_ptr.*;
            } else if (self.kind == .integer or self.kind == .boolean) blk: {
                const number: i64 = if (self.kind == .integer) (if (key == .integer) key.integer else continue) else if (key == .boolean) @intFromBool(key.boolean) else continue;
                const e = self.numbers.getOrPut(self.alloc, number) catch return true;
                if (!e.found_existing) e.value_ptr.* = self.hits.items.len;
                break :blk e.value_ptr.*;
            } else blk: {
                if (key != .string) continue;
                const e = self.strings.getOrPut(self.alloc, key.string) catch return true;
                if (!e.found_existing) e.value_ptr.* = self.hits.items.len;
                break :blk e.value_ptr.*;
            };
            if (slot == self.hits.items.len) self.hits.append(self.alloc, .{ .key = key }) catch return true;
            const hit = &self.hits.items[slot];
            if (hit.last != self.offset) hit.count += 1;
            hit.last = self.offset;
        }
        return false;
    }

    fn encode(self: *Facets, w: *wire.Writer, limit: u64) !void {
        std.mem.sort(Hit, self.hits.items, {}, Hit.before);
        for (self.hits.items[0..@min(limit, self.hits.items.len)]) |hit| {
            const h = try w.beginNested(1, 4);
            const v = try w.beginNested(1, 4);
            switch (hit.key) {
                .boolean => |b| try w.writeVarintFieldAlways(3, @intFromBool(b)),
                .integer => |n| try w.writeVarintFieldAlways(2, @bitCast(n)),
                .string => |s| {
                    var uuid: [36]u8 = undefined;
                    const str = if (self.kind == .uuid) points.toPointId(core.ids.parseUuidLenient(s).?, &uuid).uuid else s;
                    try w.tag(1, .length_delimited);
                    try w.varint(str.len);
                    try w.raw(str);
                },
                else => unreachable,
            }
            try w.endNested(v);
            try w.writeVarintField(2, hit.count);
            try w.endNested(h);
        }
    }
};
