//! UpdateBatch shares the standalone mutation handlers. Decode and validate the
//! entire operation list before executing its ordered, individually committed writes.

const limits = @import("limits.zig");
const msg = @import("../proto/messages.zig");
const errors = @import("../proto/decode_error.zig");
const Reader = @import("../wire.zig").Reader;
const Context = @import("engine.zig").Context;
const server = @import("../net/net.zig").server;
const points = @import("points.zig");
const reply = @import("reply.zig");
const Collection = @import("../core/core.zig").Collection;

const Header = struct {
    name: []const u8 = "",
    options: msg.WriteOptions = .{},
    field: []const u8 = "",
    count: usize = 0,
    fn decode(body: []const u8) !Header {
        var r = Reader.init(body);
        var h: Header = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => h.name = try r.bytes(),
                2 => h.options.wait = try r.boolean(),
                3 => {
                    h.field = try r.bytes();
                    h.count += 1;
                },
                5 => h.options.timeout = try @import("../proto/queries.zig").readTimeout(&r),
                else => try r.skip(t.wire_type),
            }
        }
        return h;
    }
};

pub fn dropIndex(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    const h = Header.decode(body) catch |e| return reply.decodeErr(req, e);
    const held = ctx.engine.acquire(h.name) orelse return reply.notFound(req);
    defer held.release();
    const coll = held.coll;
    coll.write_lock.lock();
    defer coll.write_lock.unlock();
    coll.payload.dropField(coll.alloc, h.field) catch return reply.err(req, .invalid_argument, "invalid field path");
    coll.operation_id += 1;
    return points.writeOperationResponse(req, out, coll.operation_id, h.options);
}

const Kind = enum(u32) { upsert = 1, legacy_delete, merge, replace, remove, legacy_clear, update_vectors, delete_vectors, delete, clear };
const Op = union(enum) {
    write: struct { up: msg.UpsertPoints, vectors: bool },
    delete: struct { dp: msg.DeletePoints, vectors: bool },
    payload: struct { sp: msg.SetPayloadPoints, action: points.PayloadAction },

    fn decode(r: *Reader, options: msg.WriteOptions) !Op {
        if (r.atEnd()) return error.InvalidArgument;
        const t = try r.tag();
        if (t.field < 1 or t.field > 10) return error.InvalidArgument;
        const kind: Kind = @fromBackingInt(@intCast(t.field));
        if (kind == .legacy_delete or kind == .legacy_clear) {
            const sel = try msg.PointsSelector.decode(r, null);
            if (!r.atEnd()) return error.InvalidArgument;
            return if (kind == .legacy_delete) .{ .delete = .{ .dp = .{ .selector = sel, .options = options }, .vectors = false } } else .{ .payload = .{ .sp = .{ .selector = sel, .options = options }, .action = .clear } };
        }
        var sub = try r.nested();
        if (!r.atEnd()) return error.InvalidArgument;
        var up: msg.UpsertPoints = .{ .body = sub.buf, .points_field = 1, .options = options };
        var sp: msg.SetPayloadPoints = .{ .options = options };
        var dp: msg.DeletePoints = .{ .options = options };
        while (!sub.atEnd()) {
            const f = try sub.tag();
            switch (kind) {
                .upsert, .update_vectors => switch (f.field) {
                    1 => {
                        _ = try sub.bytes();
                        up.point_count += 1;
                    },
                    2 => return errors.unimplemented("sharding"),
                    3 => up.update_filter = try sub.bytes(),
                    4 => up.mode = switch (try sub.varint()) {
                        0 => .upsert,
                        1 => .insert_only,
                        2 => .update_only,
                        else => return error.InvalidArgument,
                    },
                    else => try sub.skip(f.wire_type),
                },
                .merge, .replace, .remove => switch (f.field) {
                    1 => {
                        const item = try sub.bytes();
                        if (kind != .remove) try msg.validateEntry(item);
                        sp.payload_raw = sub.buf;
                    },
                    2 => sp.selector = try msg.PointsSelector.decode(&sub, sp.selector),
                    3 => return errors.unimplemented("sharding"),
                    4 => sp.key = try sub.bytes(),
                    else => try sub.skip(f.wire_type),
                },
                .delete_vectors, .delete, .clear => switch (f.field) {
                    1 => dp.selector = try msg.PointsSelector.decode(&sub, dp.selector),
                    2 => if (kind == .delete_vectors) {
                        dp.vectors_raw = try sub.bytes();
                    } else return errors.unimplemented("sharding"),
                    3 => return errors.unimplemented("sharding"),
                    else => try sub.skip(f.wire_type),
                },
                else => unreachable,
            }
        }
        return switch (kind) {
            .upsert, .update_vectors => .{ .write = .{ .up = up, .vectors = kind == .update_vectors } },
            .delete, .delete_vectors => .{ .delete = .{ .dp = dp, .vectors = kind == .delete_vectors } },
            .clear => .{ .payload = .{ .sp = .{ .selector = dp.selector, .options = options }, .action = .clear } },
            .merge, .replace, .remove => .{ .payload = .{ .sp = sp, .action = switch (kind) {
                .merge => .merge,
                .remove => .remove,
                else => .replace,
            } } },
            else => unreachable,
        };
    }

    fn cost(self: Op, c: *Collection) usize {
        return switch (self) {
            .write => |x| x.up.point_count,
            .delete => |x| limits.writeCost(c, x.dp.selector),
            .payload => |x| limits.writeCost(c, x.sp.selector),
        };
    }

    fn apply(self: Op, ctx: *Context, req: *const server.Request, coll: *Collection, out: *server.ResponseBuf, check: bool) server.Completion {
        return switch (self) {
            .write => |x| points.writePoints(ctx, req, coll, out, x.up, x.vectors, check),
            .delete => |x| points.applyDelete(req, out, coll, x.dp, x.vectors, check),
            .payload => |x| points.applyPayload(req, out, coll, x.sp, x.action, 1, check),
        };
    }
};

pub fn run(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var h = Header.decode(body) catch |e| return reply.decodeErr(req, e);
    h.options.batch = true;
    if (h.count == 0) return reply.err(req, .invalid_argument, "empty batch");
    if (h.count > out.available().len / 16) return reply.err(req, .resource_exhausted, "batch response too large");
    const held = ctx.engine.acquire(h.name) orelse return reply.notFound(req);
    defer held.release();
    const start = out.len;
    var cost: usize = 0;
    for ([_]bool{ true, false }) |check| {
        if (!check and !limits.rate(held.coll, true, cost)) return reply.err(req, .resource_exhausted, "write rate limit exceeded");
        var it = msg.RepeatedField.init(body, 3);
        while (it.nextNested() catch |e| return reply.decodeErr(req, e)) |raw| {
            var r = raw;
            const op = Op.decode(&r, h.options) catch |e| return reply.decodeErr(req, e);
            if (check) cost +|= op.cost(held.coll);
            const result = op.apply(ctx, req, held.coll, out, check);
            if (result.result == .failure) return result;
        }
    }
    // Both responses encode each UpdateResult as field 1.
    return reply.ok(req, out.buf[start..out.len]);
}
