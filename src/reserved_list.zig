//! A posting list with room promised to writers that have yet to publish.
//! Multiple points in one batch can share a term or sparse dimension.
const std = @import("std");

pub fn ReservedList(comptime T: type) type {
    return struct {
        list: std.ArrayList(T) = .empty,
        pending: usize = 0,

        pub fn reserve(self: *@This(), alloc: std.mem.Allocator) !void {
            try self.list.ensureUnusedCapacity(alloc, self.pending + 1);
            self.pending += 1;
        }

        pub fn cancel(self: *@This()) void {
            self.pending -= 1;
        }

        pub fn commit(self: *@This(), value: T) void {
            self.cancel();
            self.list.appendAssumeCapacity(value);
        }
    };
}
