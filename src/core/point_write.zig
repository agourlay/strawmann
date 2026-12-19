//! A point's reserved destination and prepared components. The caller
//! holds the collection writer lock from reservation through publication.
const ids = @import("ids.zig");
const sparse = @import("sparse.zig");
const norm = @import("../dist/norm.zig");

pub const Mutation = union(enum) {
    insert: u32,
    move: u32,
    overwrite: u32,

    pub fn reserve(space: *ids.IdSpace, id: ids.ExternalId, unlinked: anytype) !Mutation {
        const r = try space.reserve(id);
        if (r.is_new) return .{ .insert = r.offset };
        // A vacuumed row needs a fresh tail slot for graph searches.
        // At capacity, revive it in place until the next complete build.
        if (unlinked.isSet(r.offset)) {
            const fresh = space.reserveFresh() catch return .{ .overwrite = r.offset };
            return .{ .move = fresh };
        }
        return .{ .overwrite = r.offset };
    }

    pub fn offset(self: Mutation) u32 {
        return switch (self) {
            inline else => |off| off,
        };
    }
};

pub const Prepared = struct {
    mutation: Mutation,
    vec: []const f32,
    preprocessing: norm.Preprocessed,
    slot: ?u64,
    pairs: ?[]sparse.Pair,
};
