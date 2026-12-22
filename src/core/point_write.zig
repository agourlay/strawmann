//! A point's reserved destination and prepared components. The caller
//! holds the collection writer lock from reservation through publication.
const columns = @import("columns.zig");
const std = @import("std");
const Store = @import("store.zig").Store;
const ids = @import("ids.zig");
const sparse = @import("sparse.zig");
const norm = @import("../dist/norm.zig");

pub const Mutation = union(enum) {
    insert: u32,
    move: u32,
    overwrite: u32,

    pub fn offset(self: Mutation) u32 {
        return switch (self) {
            inline else => |off| off,
        };
    }
};

pub const Prepared = struct {
    id: ids.ExternalId,
    mutation: Mutation,
    has_dense: bool,
    patch: ?columns.Mask = null,
    extra: []columns.Row = &.{},
    payload: Store.Reserved,
    vec: []const f32,
    preprocessing: norm.Preprocessed,
    slot: ?u64,
    pairs: ?[]sparse.Pair,
};

/// Map only the ids that will gain a new offset. A repeated id in this
/// request overwrites its first reservation, even at full capacity.
pub const Destinations = struct {
    fresh: std.AutoHashMapUnmanaged(ids.ExternalId, u32) = .empty,

    pub fn reserve(self: *Destinations, alloc: std.mem.Allocator, space: *ids.IdSpace, id: ids.ExternalId, unlinked: anytype, batch: bool) !Mutation {
        if (self.fresh.get(id)) |off| return .{ .overwrite = off };
        const r = try space.reserve(id);
        if (!r.is_new and !unlinked.isSet(r.offset)) return .{ .overwrite = r.offset };
        // A vacuumed row should rejoin the graph via the tail. At
        // capacity revive it in place until the next complete build.
        const off = space.reserveFresh(self.fresh.count()) catch |e| {
            if (r.is_new) return e;
            return .{ .overwrite = r.offset };
        };
        if (batch) try self.fresh.put(alloc, id, off);
        return if (r.is_new) .{ .insert = off } else .{ .move = off };
    }
};

/// The writer owns unpublished tail rows and append-only arena cursors.
/// No fallible work remains when the first row is published. Readers
/// retain the usual per-point visibility during a successful commit.
pub fn Batch(comptime Collection: type, comptime Error: type) type {
    return struct {
        const WriteBatch = @This();
        coll: *Collection,
        points: []Prepared,
        len: usize = 0,
        scratch: std.heap.ArenaAllocator,
        destinations: Destinations = .{},
        payload_mark: Store.Checkpoint,
        multi_mark: usize,
        overwrites: bool = false,
        committed: bool = false,

        pub fn end(self: *WriteBatch) void {
            const c = self.coll;
            defer c.write_lock.unlock();
            defer self.scratch.deinit();
            if (self.committed) return;
            for (self.points[0..self.len]) |pt| {
                if (pt.pairs) |pairs| c.sparse.?.cancel(pairs);
                for (pt.extra) |row| row.free(c.alloc);
            }
            c.payload.rewind(c.alloc, self.payload_mark);
            if (c.multi) |*m| m.next = self.multi_mark;
        }

        pub fn stage(self: *WriteBatch, id: ids.ExternalId, vector: Collection.Vector, sparse_input: ?sparse.Space.Input, payload: []const u8, map_field: u32) Error!u32 {
            std.debug.assert(!self.committed);
            // The slots were sized from a client's request. An error, not an
            // assert: ReleaseFast drops asserts and would write past them.
            if (self.len == self.points.len) return Error.CapacityExceeded;
            const c = self.coll;
            const dim = c.config.dim;
            const flat = switch (vector) {
                .absent => |v| if (v.len == dim) v else return Error.DimensionMismatch,
                .dense => |v| if (c.config.has_dense and v.len == dim) v else return Error.DimensionMismatch,
                .multi => |v| if (c.multi != null and v.len != 0 and v.len % dim == 0) v else return Error.DimensionMismatch,
            };
            if (sparse_input != null and c.sparse == null) return Error.DimensionMismatch;
            const alloc = self.scratch.allocator();
            const multiple = self.points.len > 1;
            const mutation = try self.destinations.reserve(alloc, &c.id_space, id, &c.index.unlinked, multiple);
            const off = mutation.offset();
            const blob = c.payload.stage(c.alloc, payload, map_field) catch |e| return Collection.payloadError(e);
            const vec = flat[0..dim];
            const preprocessing = if (vector == .absent) norm.Preprocessed.not_applicable else norm.preprocessInPlace(c.config.datatype, c.config.metric, vec);
            var i: usize = dim;
            while (i < flat.len) : (i += dim) _ = norm.preprocessInPlace(c.config.datatype, c.config.metric, flat[i .. i + dim]);
            // An overwrite's codes are encoded from this input (`noteOverwrite`)
            // and a build's from the stored row, so both see what is stored.
            const stored = if (c.multi != null) flat else if (mutation == .overwrite) vec else flat[0..0];
            @import("multivector.zig").convert(c.config.datatype, stored);
            const slot: ?u64 = if (c.multi) |*m| (if (vector == .absent) 0 else m.prepare(flat) catch |e| return multiError(e)) else null;
            // New rows are outside the published count. Only an overwrite
            // needs to retain its input across reuse of the decoder scratch.
            var replacement: []const f32 = &.{};
            if (mutation == .overwrite) {
                self.overwrites = true;
                replacement = if (multiple) try alloc.dupe(f32, vec) else vec;
            } else c.space.write(off, vec);
            const pairs = if (sparse_input) |input| c.sparse.?.prepare(input) catch |e| switch (e) {
                error.LengthMismatch => return Error.DimensionMismatch,
                else => |other| return other,
            } else null;
            self.points[self.len] = .{
                .id = id,
                .mutation = mutation,
                .has_dense = vector != .absent,
                .vec = replacement,
                .payload = blob,
                .preprocessing = preprocessing,
                .slot = slot,
                .pairs = pairs,
            };
            self.len += 1;
            return off;
        }

        pub fn commit(self: *WriteBatch) Error!void {
            std.debug.assert(!self.committed);
            self.points = self.points[0..self.len];
            try self.coll.publishBatch(self.points, self.overwrites);
            self.committed = true;
        }

        fn multiError(e: @import("multivector.zig").Error) Error {
            return switch (e) {
                error.OutOfMemory => Error.OutOfMemory,
                error.Empty, error.Ragged => Error.DimensionMismatch,
                error.TooMany => Error.MultivectorTooLarge,
                error.StoreFull => Error.MultivectorStoreFull,
            };
        }
    };
}
