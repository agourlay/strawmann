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
