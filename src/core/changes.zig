//! Which points were overwritten while a search ran.
//!
//! A filtered search tests a point's payload at one moment and scores its
//! vector at another. An upsert in between makes a hit that never was: the
//! old payload passed the filter, the new vector gave the score. Writers
//! announce every change of a stored vector here, and stamp each point's
//! version before they change it. A search that saw an overwrite looks at the
//! versions of its hits, and searches again if one was touched.

const std = @import("std");
const RowVersions = @import("row_versions.zig").RowVersions;

pub const Changes = struct {
    /// Odd while an overwrite is being published.
    count: std.atomic.Value(u64) = .init(0),
    /// The operation of the latest overwrite.
    operation: std.atomic.Value(u64) = .init(0),

    pub const Mark = struct { count: u64, operation: u64 };

    /// Writers hold the collection's writer lock from `begin` to `end`. The
    /// caller stamps a point with `operation`, or a later one, before it
    /// changes that point.
    pub fn begin(self: *Changes, operation: u64) void {
        self.operation.store(operation, .release);
        self.count.store(self.count.raw + 1, .release);
        RowVersions.fence();
    }

    pub fn end(self: *Changes) void {
        self.count.store(self.count.raw + 1, .release);
    }

    pub fn mark(self: *const Changes) Mark {
        const count = self.count.load(.acquire);
        return .{ .count = count, .operation = self.operation.load(.acquire) };
    }

    /// Whether an overwrite was under way at `since` or began after it.
    pub fn any(self: *const Changes, since: Mark) bool {
        RowVersions.fence();
        return since.count & 1 != 0 or self.count.load(.acquire) != since.count;
    }

    /// Given `any`, whether that overwrite may have touched a point of this
    /// version. One finished just before `since` can count too.
    pub fn touched(since: Mark, version: u64) bool {
        return version >= since.operation;
    }
};

test "a mark sees the overwrites under way and after it, and not those before" {
    var changes: Changes = .{};
    changes.begin(5);
    const during = changes.mark();
    try std.testing.expect(changes.any(during));
    changes.end();
    try std.testing.expect(changes.any(during));
    try std.testing.expect(Changes.touched(during, 5));
    try std.testing.expect(!Changes.touched(during, 4));

    const quiet = changes.mark();
    try std.testing.expect(!changes.any(quiet));
    changes.begin(6);
    changes.end();
    try std.testing.expect(changes.any(quiet));
    try std.testing.expect(Changes.touched(quiet, 6));
}
