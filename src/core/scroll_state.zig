//! The published scroll order and its reclamation (`Scroll`), apart from
//! the operations that build and page through it (`scroll.zig`).
//!
//! A leaf, so `Collection` can hold one as a field without importing the
//! scroll operations, which take a `*Collection`: the two files imported
//! each other.

const std = @import("std");

/// The materialised id order. Heap-allocated so the published order is a
/// single pointer that can be swapped atomically.
pub const ScrollOrder = struct {
    items: []u32,
};

/// The published id order and the orders waiting to be freed.
///
/// One owner because the two are one invariant: an order is retired rather
/// than freed while a reader may be inside a page, and freed only once
/// `active_searches` is zero. That rule lived in `dropScrollOrder`, twelve
/// hundred lines from the two `Collection` fields it governed, and `deinit`
/// open-coded half of it. Nothing else on `Collection` could tell you the
/// two fields had to move together.
pub const Scroll = struct {
    published: std.atomic.Value(?*ScrollOrder) = .init(null),
    /// Orders replaced by a mutation. Mutated only under `write_lock`.
    retired: std.ArrayList(*ScrollOrder) = .empty,

    /// seq_cst, not acquire: a scroll takes `SearchGuard` and *then* calls
    /// this, while `retire` unpublishes and *then* reads the guard counter.
    /// See `SearchGuard.begin` for why both halves have to be seq_cst for
    /// "the reader has it, so do not free it" to hold.
    pub fn current(self: *const Scroll) ?*ScrollOrder {
        return self.published.load(.seq_cst);
    }

    pub fn publish(self: *Scroll, order: *ScrollOrder) void {
        self.published.store(order, .release);
    }

    /// Unpublish the current order, and free anything retired that no reader
    /// can still be inside. `readers` is `active_searches`, read *here*, after
    /// the swap: it used to arrive as a value sampled before it, and a scroll
    /// that took its guard and loaded the order in that gap had the order
    /// freed under its binary search. `reclaimRetired` reads its counter after
    /// publication for the same reason; this is the same rule.
    pub fn retire(self: *Scroll, alloc: std.mem.Allocator, readers: *const std.atomic.Value(usize)) void {
        if (self.published.swap(null, .seq_cst)) |old| {
            self.retired.append(alloc, old) catch {
                // Keep it alive rather than free it under a reader; `deinit`
                // cannot reach it from here, so this is a bounded leak on OOM,
                // which is the lesser evil.
                return;
            };
        }
        if (self.retired.items.len == 0) return;
        if (readers.load(.seq_cst) != 0) return;
        for (self.retired.items) |o| destroyScrollOrder(alloc, o);
        self.retired.clearRetainingCapacity();
    }

    /// Free everything, published included. Only when nothing else runs.
    pub fn deinit(self: *Scroll, alloc: std.mem.Allocator) void {
        if (self.published.swap(null, .acq_rel)) |o| destroyScrollOrder(alloc, o);
        for (self.retired.items) |o| destroyScrollOrder(alloc, o);
        self.retired.deinit(alloc);
    }
};

fn destroyScrollOrder(alloc: std.mem.Allocator, o: *ScrollOrder) void {
    alloc.free(o.items);
    alloc.destroy(o);
}
