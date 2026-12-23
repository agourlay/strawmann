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

pub fn set(self: *Tombstones, i: usize) void {
    std.debug.assert(!self.isSet(i));
    _ = @atomicRmw(usize, &self.bits.masks[i / width], .Or, @as(usize, 1) << @intCast(i % width), .release);
    _ = self.removed.fetchAdd(1, .release);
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
