//! Resolve each supplied vector to a collection space, validate its type and
//! prepare the data a collection batch owns until commit or abort.
const std = @import("std");
const core = @import("../core/core.zig");
const columns = @import("../core/columns.zig");
const msg = @import("../proto/messages.zig");
const Context = @import("engine.zig").Context;
const server = @import("../net/server.zig");
const reply = @import("reply.zig");
const err = reply.err;
const decodeErr = reply.decodeErr;

pub fn allFinite(v: []const f32) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}

pub const Input = struct {
    changed: columns.Mask = .{},
    primary: ?msg.Vector = null,
    sparse_opt: ?msg.SparseVector = null,
    // SAFETY: changed.extra tracks initialized slots.
    extra: [32]msg.Vector = undefined,

    pub fn parse(self: *Input, req: *const server.Request, coll: *core.Collection, pt: msg.PointStruct) ?server.Completion {
        switch (pt.vectors) {
            .single => |v| switch (v) {
                .dense, .multi => {
                    if (coll.config.dense_name.len == 0) {
                        self.primary = v;
                    } else if (coll.extraIndex("")) |i| {
                        self.extra[i] = v;
                        self.changed.extra |= columns.Mask.bit(i);
                    } else return err(req, .invalid_argument, "a named vector needs its name");
                },
                .sparse => return err(req, .invalid_argument, "a sparse vector must be sent under its name"),
            },
            .named => |bytes| {
                var nit = msg.NamedVectorIterator.init(bytes);
                while (nit.next() catch |e| return decodeErr(req, e)) |e| {
                    if (coll.sparse) |*sp| if (std.mem.eql(u8, e.name, sp.name)) {
                        if (e.vector != .sparse) return err(req, .invalid_argument, "a dense vector under the sparse vector's name");
                        self.sparse_opt = e.vector.sparse;
                        continue;
                    };
                    if (coll.extraIndex(e.name)) |i| {
                        self.extra[i] = e.vector;
                        self.changed.extra |= columns.Mask.bit(i);
                        continue;
                    }
                    if (!std.mem.eql(u8, e.name, coll.config.dense_name)) {
                        return err(req, .invalid_argument, "Wrong input: Not existing vector name");
                    }
                    switch (e.vector) {
                        .dense, .multi => self.primary = e.vector,
                        .sparse => return err(req, .invalid_argument, "a sparse vector under the dense vector's name"),
                    }
                }
            },
            .none => return err(req, .invalid_argument, "point has no vector"),
        }
        self.changed.dense = self.primary != null;
        self.changed.sparse = self.sparse_opt != null;
        return null;
    }
    pub fn stage(self: *const Input, ctx: *Context, req: *const server.Request, batch: *core.Collection.WriteBatch, pt: msg.PointStruct, external: core.ExternalId, vectors_only: bool, skip: bool) ?server.Completion {
        const coll = batch.coll;
        const primary = self.primary;
        const sparse_opt = self.sparse_opt;
        // Every point needs an arena row. A multivector's first row
        // already lives in mutable scratch, just like a decoded dense row.
        if (primary != null and !coll.config.has_dense) return err(req, .invalid_argument, "collection has no dense vector");
        const vector: core.Collection.Vector = if (primary) |input| switch (input) {
            .multi => |mv| blk: {
                if (coll.multi == null) return err(req, .invalid_argument, "Wrong input: a multivector sent to a vector that is not one");
                const buf = ctx.workspace.ensureMulti(ctx.engine.alloc) catch return err(req, .internal, "workspace allocation failed");
                const n = mv.copyInto(buf, coll.config.dim) catch |e| return decodeErr(req, e);
                break :blk .{ .multi = buf[0..n] };
            },
            .dense => |dense| blk: {
                if (dense.dim() != coll.config.dim) return err(req, .invalid_argument, "vector dimension does not match collection");
                const scratch = ctx.workspace.query[0..coll.config.dim];
                _ = dense.copyInto(scratch) catch return err(req, .invalid_argument, "vector too large");
                break :blk .{ .dense = scratch };
            },
            .sparse => unreachable,
        } else blk: {
            const zero = ctx.workspace.query[0..coll.config.dim];
            @memset(zero, 0);
            break :blk .{ .absent = zero };
        };
        const components = switch (vector) {
            inline else => |v| v,
        };
        if (!allFinite(components)) return err(req, .invalid_argument, "vector contains a NaN or infinite component");
        var sparse_n: usize = 0;
        if (sparse_opt) |sv| {
            ctx.workspace.ensureSparseBuffers(ctx.engine.alloc) catch return err(req, .internal, "workspace allocation failed");
            sparse_n = sv.read(ctx.workspace.sparse_indices, ctx.workspace.sparse_values) catch |e| return decodeErr(req, e);
        }
        // The payload goes in with the vector (§3: a blob per point), as the
        // wire bytes of its map entries; an upsert without one clears what
        // the point had, which is what Qdrant's does.
        const payload_bytes = pt.payload_raw orelse &.{};
        const sparse: ?core.sparse.Space.Input = if (sparse_opt != null) .{
            .indices = ctx.workspace.sparse_indices[0..sparse_n],
            .values = ctx.workspace.sparse_values[0..sparse_n],
        } else null;
        if (vectors_only and self.changed.empty()) return err(req, .invalid_argument, "must specify vectors to update for point");
        // The condition selects writes, not which inputs must be valid.
        // Validate skipped vectors without reserving any published rows.
        var extra: []columns.Row = &.{};
        if (skip) {
            if (sparse) |s| {
                const pairs = s.toPairs(coll.alloc) catch |e| return switch (e) {
                    error.OutOfMemory => err(req, .resource_exhausted, "out of memory validating sparse vectors"),
                    else => err(req, .invalid_argument, "invalid sparse vector"),
                };
                coll.alloc.free(pairs);
            }
        } else {
            _ = batch.stage(external, vector, sparse, payload_bytes, msg.PointStruct.payload_field) catch |e| return writeFailure(req, e);
            const staged = &batch.points[batch.len - 1];
            if (vectors_only) staged.patch = self.changed;
            if (self.changed.extra != 0) {
                extra = batch.scratch.allocator().alloc(columns.Row, coll.extra.len) catch return err(req, .resource_exhausted, "out of memory staging vectors");
                @memset(extra, .none);
                staged.extra = extra;
            }
        }
        if (self.changed.extra == 0) return null;
        for (coll.extra, 0..) |*column, i| {
            if (self.changed.extra & columns.Mask.bit(i) == 0) continue;
            const row = prepareExtra(ctx, column, self.extra[i]) catch |e| return switch (e) {
                error.OutOfMemory => err(req, .resource_exhausted, "out of memory staging vectors"),
                else => err(req, .invalid_argument, "invalid named vector"),
            };
            if (skip) row.free(coll.alloc) else extra[i] = row;
        }
        return null;
    }
};
fn prepareExtra(ctx: *Context, column: *const columns.Column, input: msg.Vector) !columns.Row {
    const alloc = ctx.engine.alloc;
    switch (column.kind) {
        .dense => |d| {
            if (input != .dense or input.dense.dim() != d.dim) return error.InvalidArgument;
            const row = try alloc.alloc(f32, d.dim);
            errdefer alloc.free(row);
            _ = try input.dense.copyInto(row);
            if (!allFinite(row)) return error.InvalidArgument;
            _ = @import("../dist/dist.zig").norm.preprocessInPlace(.float32, d.metric, row);
            return .{ .dense = row };
        },
        .sparse => {
            if (input != .sparse) return error.InvalidArgument;
            try ctx.workspace.ensureSparseBuffers(alloc);
            const n = try input.sparse.read(ctx.workspace.sparse_indices, ctx.workspace.sparse_values);
            const data: core.sparse.Space.Input = .{ .indices = ctx.workspace.sparse_indices[0..n], .values = ctx.workspace.sparse_values[0..n] };
            return .{ .sparse = try data.toPairs(alloc) };
        },
    }
}

pub fn writeFailure(req: *const server.Request, e: core.collection.Error) server.Completion {
    return switch (e) {
        error.MultivectorTooLarge => err(req, .invalid_argument, "too many sub-vectors for one point"),
        error.MultivectorStoreFull => err(req, .resource_exhausted, "multivector storage is full"),
        error.DuplicateIndex => err(req, .invalid_argument, "sparse vector has a duplicate index"),
        error.NonFinite => err(req, .invalid_argument, "sparse vector contains a NaN or infinite value"),
        error.OutOfMemory => err(req, .resource_exhausted, "out of memory writing point"),
        core.collection.Error.CapacityExceeded => err(req, .resource_exhausted, "collection at preallocated capacity (§3)"),
        core.collection.Error.DimensionMismatch => err(req, .invalid_argument, "vector dimension does not match collection"),
        error.PayloadArenaFull => err(req, .resource_exhausted, "payload storage is full"),
        core.collection.Error.PayloadRejected => err(req, .invalid_argument, "payload rejected: malformed map entries, or over 16 MiB for one point"),
        else => err(req, .internal, "upsert failed"),
    };
}
