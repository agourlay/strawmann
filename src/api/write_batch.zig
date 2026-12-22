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
                    // `run` iterates only length-delimited operations.
                    if (t.wire_type != .length_delimited) return error.InvalidWireType;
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
    write: struct { up: msg.UpsertPoints, target: msg.Target },
    delete: struct { dp: msg.DeletePoints, target: msg.Target },
    payload: struct { sp: msg.SetPayloadPoints, action: points.PayloadAction },

    fn decode(r: *Reader, options: msg.WriteOptions) !Op {
        if (r.atEnd()) return error.InvalidArgument;
        const t = try r.tag();
        if (t.field < 1 or t.field > 10) return error.InvalidArgument;
        const kind: Kind = @fromBackingInt(@intCast(t.field));
        if (kind == .legacy_delete or kind == .legacy_clear) {
            const sel = try msg.PointsSelector.decode(r, null);
            if (!r.atEnd()) return error.InvalidArgument;
            return if (kind == .legacy_delete) .{ .delete = .{ .dp = .{ .selector = sel, .options = options }, .target = .points } } else .{ .payload = .{ .sp = .{ .selector = sel, .options = options }, .action = .clear } };
        }
        var sub = try r.nested();
        if (!r.atEnd()) return error.InvalidArgument;
        switch (kind) {
            .upsert, .update_vectors => {
                var up = try msg.UpsertPoints.decodeAs(&sub, &msg.UpsertPoints.operation);
                up.options = options;
                return .{ .write = .{ .up = up, .target = if (kind == .upsert) .points else .vectors } };
            },
            .delete, .delete_vectors => {
                const target: msg.Target = if (kind == .delete) .points else .vectors;
                var dp = try msg.DeletePoints.decodeAs(&sub, switch (target) {
                    .points => &msg.DeletePoints.operation,
                    .vectors => &msg.DeletePoints.vectors_operation,
                });
                dp.options = options;
                return .{ .delete = .{ .dp = dp, .target = target } };
            },
            .clear => {
                const dp = try msg.DeletePoints.decodeAs(&sub, &msg.DeletePoints.operation);
                return .{ .payload = .{ .sp = .{ .selector = dp.selector, .options = options }, .action = .clear } };
            },
            .merge, .replace, .remove => {
                const action: points.PayloadAction = switch (kind) {
                    .merge => .merge,
                    .remove => .remove,
                    else => .replace,
                };
                var sp = try msg.SetPayloadPoints.decodeAs(&sub, if (action == .remove) &msg.SetPayloadPoints.keys_operation else &msg.SetPayloadPoints.operation);
                sp.options = options;
                return .{ .payload = .{ .sp = sp, .action = action } };
            },
            .legacy_delete, .legacy_clear => unreachable, // returned above
        }
    }

    fn cost(self: Op, c: *Collection) usize {
        return switch (self) {
            .write => |x| x.up.point_count,
            .delete => |x| limits.writeCost(c, x.dp.selector),
            .payload => |x| limits.writeCost(c, x.sp.selector),
        };
    }

    fn apply(self: Op, ctx: *Context, req: *const server.Request, coll: *Collection, out: *server.ResponseBuf, pass: points.Pass) server.Completion {
        return switch (self) {
            .write => |x| points.writePoints(ctx, req, coll, out, x.up, x.target, pass),
            .delete => |x| points.applyDelete(req, out, coll, x.dp, x.target, pass),
            .payload => |x| points.applyPayload(req, out, coll, x.sp, x.action, pass),
        };
    }
};

pub fn run(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var h = Header.decode(body) catch |e| return reply.decodeErr(req, e);
    h.options.origin = .batch;
    if (h.count == 0) return reply.err(req, .invalid_argument, "empty batch");
    if (h.count > out.available().len / 16) return reply.err(req, .resource_exhausted, "batch response too large");
    const held = ctx.engine.acquire(h.name) orelse return reply.notFound(req);
    defer held.release();
    const start = out.len;
    var cost: usize = 0;
    for ([_]points.Pass{ .check, .apply }) |pass| {
        if (pass == .apply and !limits.rate(held.coll, true, cost)) return reply.err(req, .resource_exhausted, "write rate limit exceeded");
        var it = msg.RepeatedField.init(body, 3);
        while (it.nextNested() catch |e| return reply.decodeErr(req, e)) |raw| {
            var r = raw;
            const op = Op.decode(&r, h.options) catch |e| return reply.decodeErr(req, e);
            if (pass == .check) cost +|= op.cost(held.coll);
            const result = op.apply(ctx, req, held.coll, out, pass);
            if (result.result == .failure) return result;
        }
    }
    // Both responses encode each UpdateResult as field 1.
    return reply.ok(req, out.buf[start..out.len]);
}
