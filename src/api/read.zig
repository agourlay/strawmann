//! Point lookup and exact aggregations. The filtered scans share the search predicate.
const std = @import("std");
const core = @import("../core/core.zig");
const Facets = @import("facets.zig").Facets;
const path = @import("../core/path.zig");
const wire = @import("../wire.zig");
const msg = @import("../proto/messages.zig");
const query = @import("../proto/queries.zig");
const server = @import("../net/net.zig").server;
const Context = @import("engine.zig").Context;
const reply = @import("reply.zig");
const predicate = @import("predicate.zig");
const limits = @import("limits.zig");
const points = @import("points.zig");
const output = @import("output.zig");

const Kind = enum { get, count, facet };
const Request = struct {
    name: []const u8 = "",
    count_exact: bool = true,
    timeout: ?u64 = null,
    operation: union(Kind) {
        get: struct {
            payload: bool = false,
            selector: ?query.PayloadSelector = null,
            vectors: query.VectorSelector = .none,
        },
        count: ?core.payload.Filter,
        facet: struct {
            key: []const u8 = "",
            limit: u64 = 10,
            filter: ?core.payload.Filter = null,
        },
    },

    fn decode(kind: Kind, body: []const u8) !Request {
        var request: Request = .{ .operation = switch (kind) {
            .get => .{ .get = .{} },
            .count => .{ .count = null },
            .facet => .{ .facet = .{} },
        } };
        var r = wire.Reader.init(body);
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == 1) {
                request.name = try r.bytes();
                continue;
            }
            switch (request.operation) {
                .get => |*get| switch (t.field) {
                    4 => get.payload = try query.decodeWithPayloadSelector(&r, &get.selector),
                    5 => get.vectors = try query.decodeWithVectorsSelector(&r),
                    6 => try query.readConsistency(&r),
                    7 => return error.ShardKey,
                    8 => request.timeout = try query.readTimeout(&r),
                    else => try r.skip(t.wire_type),
                },
                .count => |*count| switch (t.field) {
                    2 => count.* = try msg.decodeFilter(try r.bytes()),
                    3 => request.count_exact = try r.boolean(),
                    4 => try query.readConsistency(&r),
                    5 => return error.ShardKey,
                    6 => request.timeout = try query.readTimeout(&r),
                    else => try r.skip(t.wire_type),
                },
                .facet => |*facet| switch (t.field) {
                    2 => facet.key = try r.bytes(),
                    3 => facet.filter = try msg.decodeFilter(try r.bytes()),
                    4 => facet.limit = try r.varint(),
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
        error.ShardKey => reply.err(req, .unimplemented, @import("../proto/decode_error.zig").sharding_detail),
        else => reply.decodeErr(req, e),
    };
    if (reply.queryExpired(req, params.timeout)) |failure| return failure;
    const held = ctx.engine.acquire(params.name) orelse return reply.notFound(req);
    defer held.release();
    const coll = held.coll;
    if (coll.config.strict_enabled == true) {
        const f = switch (params.operation) {
            .get => null,
            .count => |filter| filter,
            .facet => |fac| fac.filter,
        };
        if (params.operation == .get) {
            if (limits.exceeds(coll.config.limits.max_timeout, params.timeout orelse 0)) return reply.err(req, .invalid_argument, "max_timeout exceeded");
        } else if (limits.check(coll, params.timeout, &f, .read)) |why| return reply.err(req, .invalid_argument, why);
        if (params.operation == .count and params.count_exact and coll.config.limits.search_allow_exact == false)
            return reply.err(req, .invalid_argument, "exact count disabled");
        if (params.operation == .facet and coll.exceedsQueryLimit(params.operation.facet.limit)) return reply.err(req, .invalid_argument, "facet limit exceeds collection limit");
        const cost = if (params.operation == .get) limits.repeatedCount(body, 2) else 1 + limits.conditions(&f);
        if (!limits.rate(coll, false, cost)) return reply.err(req, .resource_exhausted, "read rate limit exceeded");
    }
    var w = wire.Writer.init(out.available());
    switch (params.operation) {
        .get => |get| {
            const selection = output.resolve(coll, get.vectors) orelse return reply.err(req, .invalid_argument, "unknown vector name in with_vectors");
            var ids: msg.PointsSelector.IdIterator = .{ .inner = msg.RepeatedField.init(body, 2) };
            var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
            defer seen.deinit(ctx.engine.alloc);
            while (ids.next() catch |e| return reply.decodeErr(req, e)) |raw| {
                const id = points.toExternalId(raw) orelse return reply.err(req, .invalid_argument, "invalid point id");
                const off = coll.liveOffset(id) orelse continue;
                const entry = seen.getOrPut(ctx.engine.alloc, off) catch return reply.err(req, .resource_exhausted, "id allocation failed");
                if (!entry.found_existing) output.retrieved(&w, 1, coll, off, get.payload, get.selector, selection, null) catch return overflow(req);
            }
        },
        .count, .facet => {
            // SAFETY: only prepared predicates read their initialized state.
            var state: predicate.PredicateState = undefined;
            const requested = if (params.operation == .count) &params.operation.count else &params.operation.facet.filter;
            const filter = if (requested.*) |*f| blk: {
                ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch return reply.err(req, .resource_exhausted, "predicate allocation failed");
                break :blk predicate.preparePredicate(ctx, coll, f, &state).filter;
            } else null;
            const bound = coll.id_space.count();
            if (params.operation == .count) {
                var count: u64 = 0;
                for (0..bound) |off| count += @intFromBool(coll.admitted(filter, @intCast(off)));
                const result = w.beginNested(1, 1) catch return overflow(req);
                w.writeVarintField(1, count) catch return overflow(req);
                w.endNested(result) catch return overflow(req);
            } else {
                coll.payload.lockFields();
                defer coll.payload.unlockFields();
                const field = coll.payload.field(params.operation.facet.key) orelse return noIndex(req);
                var facets: Facets = .{ .alloc = ctx.engine.alloc, .kind = switch (field.index) {
                    .keyword, .uuid, .boolean => field.kind(),
                    .integer => |*ii| if (ii.mode == .range_only) return noIndex(req) else .integer,
                    else => return noIndex(req),
                } };
                defer facets.deinit();
                for (0..bound) |i| {
                    facets.offset = @intCast(i);
                    if (!coll.admitted(filter, facets.offset)) continue;
                    if (path.visitPath(coll.payload.get(facets.offset), field.first, field.steps, &facets))
                        return reply.err(req, .resource_exhausted, "facet allocation failed");
                }
                facets.encode(&w, params.operation.facet.limit) catch return overflow(req);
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
