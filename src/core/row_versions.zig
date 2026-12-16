//! Stable reads during in-place overwrites.
const builtin = @import("builtin");
const std = @import("std");
pub const RowVersions = struct {
    /// Per-row write counter, odd while that row is being overwritten.
    ///
    /// Only consulted once `in_place` is set, so an append-only collection
    /// never touches this array and never pays a cache line for it.
    rows: []std.atomic.Value(u32) = &.{},
    /// Whether any row has ever been overwritten in place.
    ///
    /// A search reads rows without the write lock, which is safe for as long
    /// as rows are written once and then published: `count()` orders the
    /// contents. An *update* breaks that, because the row is already visible.
    /// This flag is what tells readers to start checking, and it is set (and
    /// drained for) before the first such write rather than after it.
    in_place: std.atomic.Value(bool) = .init(false),

    /// Row `row`'s version once no overwrite of it is in flight (even). A
    /// reader reads the row after this and keeps what it read only if `is`
    /// still holds.
    pub inline fn settled(self: *const RowVersions, row: u32) u32 {
        while (true) {
            const v = self.rows[row].load(.acquire);
            if (v & 1 == 0) return v;
            std.atomic.spinLoopHint();
        }
    }

    pub inline fn is(self: *const RowVersions, row: u32, v: u32) bool {
        return self.rows[row].load(.acquire) == v;
    }

    /// The two fences a seqlock needs that no ordering on the version gives,
    /// since the row's bytes are plain memory: between a reader's row read
    /// and its `is` (an acquire load orders what follows it, not what came
    /// before), and between the writer's odd store and its row write (a
    /// release store orders what came before it). Zig has no `@fence`
    /// (0.14 onwards). On x86 TSO keeps loads in order with loads and stores
    /// with stores, so only the compiler needs stopping, by an empty asm
    /// with a memory clobber: no instruction. Elsewhere a seq_cst RMW is the
    /// portable full barrier, on a thread-local word so readers share no
    /// cache line.
    pub inline fn fence() void {
        switch (builtin.cpu.arch) {
            .x86, .x86_64 => asm volatile ("" ::: .{ .memory = true }),
            else => _ = fence_word.fetchAdd(0, .seq_cst),
        }
    }

    threadlocal var fence_word: std.atomic.Value(u32) = .init(0);

    /// `reader.read()` over the rows in the tuple `rows`, consistent: read
    /// directly while rows are write-once (`in_place` loaded with `order`),
    /// else retried until no row moved under it. A retry costs one more
    /// read, which is cheaper than a lock held across every one.
    pub inline fn readConsistent(
        self: *const RowVersions,
        comptime order: std.builtin.AtomicOrder,
        rows: anytype,
        reader: anytype,
    ) @TypeOf(reader.read()) {
        if (!self.in_place.load(order)) return reader.read();
        while (true) {
            var v: [rows.len]u32 = undefined;
            inline for (rows, 0..) |row, i| v[i] = self.settled(row);
            const out = reader.read();
            fence();
            var same = true;
            inline for (rows, 0..) |row, i| same = same and self.is(row, v[i]);
            if (same) return out;
        }
    }
};
