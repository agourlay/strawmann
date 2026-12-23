//! Readers use atomic mask loads. Writers and bulk iterators hold the
//! collection write lock. Publish the live count in one store so a reader
//! cannot combine an old high-water mark with a newer deletion count.
const std = @import("std");
const Bits = std.bit_set.Dynamic;
const width = @bitSizeOf(Bits.MaskInt);
const Tombstones = @This();

bits: Bits,
removed: std.atomic.Value(usize) = .init(0),
live: std.atomic.Value(usize) = .init(0),

pub fn isSet(self: *const Tombstones, i: usize) bool {
    std.debug.assert(i < self.bits.bit_length);
    const word = @atomicLoad(usize, &self.bits.masks[i / width], .acquire);
    return word & (@as(usize, 1) << @intCast(i % width)) != 0;
}

/// Counted before the bit is set, and uncounted after it is cleared: a reader
/// that finds a count of zero has no tombstone to look for.
pub fn set(self: *Tombstones, i: usize) void {
    std.debug.assert(!self.isSet(i));
    _ = self.removed.fetchAdd(1, .release);
    _ = @atomicRmw(usize, &self.bits.masks[i / width], .Or, @as(usize, 1) << @intCast(i % width), .release);
}

pub fn unset(self: *Tombstones, i: usize) void {
    std.debug.assert(self.isSet(i));
    _ = @atomicRmw(usize, &self.bits.masks[i / width], .And, ~(@as(usize, 1) << @intCast(i % width)), .release);
    _ = self.removed.fetchSub(1, .release);
}

pub fn count(self: *const Tombstones) usize {
    return self.removed.load(.acquire);
}

/// The tombstones below `bound` as they are now, copied into `out`; null when
/// there is none.
pub fn snapshot(self: *const Tombstones, bound: usize, out: []u64) ?[]const u64 {
    if (self.count() == 0) return null;
    const words = (bound + 63) / 64;
    for (out[0..words], self.bits.masks[0..words]) |*w, *mask| w.* = @atomicLoad(usize, mask, .acquire);
    return out[0..words];
}

pub fn publish(self: *Tombstones, total: usize) void {
    self.live.store(total - self.count(), .release);
}

test "a snapshot holds the tombstones below its bound, as they were" {
    const testing = std.testing;
    var t: Tombstones = .{ .bits = try Bits.initEmpty(testing.allocator, 200) };
    defer t.bits.deinit(testing.allocator);
    var out: [4]u64 = undefined;
    try testing.expect(t.snapshot(200, &out) == null);
    for ([_]usize{ 3, 70, 199 }) |i| t.set(i);
    const held = t.snapshot(100, &out).?;
    try testing.expectEqualSlices(u64, &.{ 1 << 3, 1 << 6 }, held);
    t.unset(3);
    try testing.expectEqual(@as(u64, 1 << 3), held[0]);
}
