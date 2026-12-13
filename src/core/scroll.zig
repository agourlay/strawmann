//! §12 scroll: id-ordered pagination, and the order it pages through.
//!
//! Split out of `collection.zig` as the most separable of that
//! file's concerns: a published, snapshot-ordered id list with its own
//! reclamation rule, touching no distance kernel, no graph and no quantized
//! store. It still needs six fields off a collection (`alloc`, `id_space`,
//! `deleted`, `write_lock`, `active_searches`, `scroll_state`), so the
//! operations take a `*Collection`; the dependency runs one way, since nothing
//! here owns a collection back and `Scroll` is a plain field on it.
//!
//! The reclamation rule is why this is a file and not a section. It is
//! `active_searches`-gated quiescence -- the same discipline
//! `Collection.retired_graphs` uses and a *different instance* of it -- and
//! the two were interleaved across 3,700 lines where neither could be read
//! without tripping over the other.

const std = @import("std");
const ids = @import("ids.zig");
const collection = @import("collection.zig");
const hnsw = @import("../index/hnsw.zig");

const Collection = collection.Collection;
const SearchGuard = collection.SearchGuard;
const ExternalId = ids.ExternalId;

/// Total order on external ids, matching what `Scroll` must page through.
///
/// Numeric ids sort before UUIDs, then by value. Qdrant's `PointId` is a oneof
/// and the two variants are not mutually comparable, so *some* convention is
/// required; this one is stated rather than inherited so pagination is at least
/// stable and total. A collection mixing the two is unusual, and the choice
/// only becomes visible there.
pub fn idLess(a: ExternalId, b: ExternalId) bool {
    return switch (a) {
        .num => |x| switch (b) {
            .num => |y| x < y,
            .uuid => true,
        },
        .uuid => |x| switch (b) {
            .num => false,
            .uuid => |y| x < y,
        },
    };
}

const ScrollCtx = struct {
    space: *const ids.IdSpace,
    fn lessThan(self: ScrollCtx, a: u32, b: u32) bool {
        return idLess(self.space.external(a), self.space.external(b));
    }
};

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

/// Build (or return) the id-ordered offset list.
///
/// The fast path is one atomic load: after the first page of an epoch every
/// scroll finds the order published and allocates nothing (§6.3). The build
/// itself runs under the write lock, which is what makes it safe to read the
/// id space and to publish: two readers cannot both build, and no upsert can
/// publish an offset between the count being read and the order being
/// stored, which used to leave an order one point short that no mutation
/// would ever drop. The cost is one sort's worth of ingest stall, once per
/// mutation epoch, on a workload that interleaves scrolling with writes.
///
/// The caller must hold `SearchGuard` for as long as it uses the result, and
/// must **not** hold it while this builds: `beginInPlace` drains
/// `active_searches` with the write lock held, so a guard-holder waiting for
/// the write lock here would deadlock against the first in-place upsert.
/// `scroll` does the dance; test callers with no concurrent writer need not.
pub fn scrollOrder(coll: *Collection) ![]const u32 {
    if (coll.scroll_state.current()) |o| return o.items;

    coll.write_lock.lock();
    defer coll.write_lock.unlock();
    // Another reader may have built it while this one waited for the lock.
    if (coll.scroll_state.current()) |o| return o.items;

    const n = coll.id_space.count();
    const items = try coll.alloc.alloc(u32, n);
    errdefer coll.alloc.free(items);
    for (items, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, items, ScrollCtx{ .space = &coll.id_space }, ScrollCtx.lessThan);
    const order = try coll.alloc.create(ScrollOrder);
    order.* = .{ .items = items };
    coll.scroll_state.publish(order);
    return items;
}

/// Retire the current order. Called with the write lock held (or from
/// `deinit`, when nothing else runs).
///
/// Never frees the order it unpublishes: a scroll on another worker may be
/// walking it. It goes on `Scroll.retired`, and everything on that list is
/// freed here the next time no reader is inside a search or a scroll, the
/// same quiescence rule `reclaimRetired` applies to graphs. In the common
/// case, a write with no concurrent scroll, that is immediately.
pub fn dropScrollOrder(coll: *Collection) void {
    coll.scroll_state.retire(coll.alloc, &coll.active_searches);
}

/// One page of `Scroll`.
pub const Page = struct {
    /// Ids in this page, borrowed from the caller's buffer.
    ids: []ExternalId,
    /// The id to resume from, or null when the collection is exhausted.
    next: ?ExternalId,
};

/// §12 phase 2: page through points in id order, skipping tombstones.
///
/// `out` bounds the page. `start` is inclusive, so a cursor returned by the
/// previous call resumes exactly where it left off with no point repeated and
/// none skipped.
pub fn scroll(coll: *Collection, start: ?ExternalId, out: []ExternalId) !Page {
    return scrollFiltered(coll, start, null, out);
}

/// `scroll` admitting only what `filter` admits, tombstones aside. The
/// cursor is the next *admitted* point, for the same reason it is the next
/// live one: a cursor onto a point the filter rejects yields an empty page.
pub fn scrollFiltered(coll: *Collection, start: ?ExternalId, filter: ?hnsw.Index.Filter, out: []ExternalId) !Page {
    // Held for the whole page: `dropScrollOrder` frees a retired order only
    // when this counter is zero. Taken *after* the order exists, see
    // `scrollOrder` for why the build must not run under it; the loop covers
    // a mutation landing between the build and the guard.
    const order: []const u32 = while (true) {
        const guard = SearchGuard.begin(coll);
        if (coll.scroll_state.current()) |o| break o.items;
        guard.end();
        _ = try scrollOrder(coll);
    };
    defer SearchGuard.end(.{ .coll = coll });
    // Built under the write lock, so it is exactly as long as the id space
    // was then; a later append drops it before publishing, so it is either
    // current or already unpublished, never short.
    std.debug.assert(order.len <= coll.id_space.count());

    // Binary search for the first id >= start. Linear scanning from the
    // beginning would make a full walk quadratic in the number of pages, which
    // is precisely the traversal W13's `sequential` mode measures.
    var lo: usize = 0;
    if (start) |s| {
        var hi = order.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (idLess(coll.id_space.external(order[mid]), s)) lo = mid + 1 else hi = mid;
        }
    }

    var n: usize = 0;
    var i = lo;
    while (i < order.len and n < out.len) : (i += 1) {
        const off = order[i];
        if (coll.deleted.isSet(off)) continue;
        if (filter) |f| if (!f.admits(off)) continue;
        out[n] = coll.id_space.external(off);
        n += 1;
    }

    // The cursor is the next *live* point, so a page boundary landing on a run
    // of tombstones does not hand back a cursor that yields an empty page.
    var next: ?ExternalId = null;
    while (i < order.len) : (i += 1) {
        if (coll.deleted.isSet(order[i])) continue;
        if (filter) |f| if (!f.admits(order[i])) continue;
        next = coll.id_space.external(order[i]);
        break;
    }

    return .{ .ids = out[0..n], .next = next };
}

/// The empty slot of `sampleRandom`'s seen table.
pub const sample_empty: u32 = std.math.maxInt(u32);

/// Qdrant's `sample: random` (`read_random_filtered`): up to `out.len`
/// distinct live points `filter` admits, uniformly at random, in no order.
///
/// As Qdrant's `iter_random_visible`, offsets are drawn uniformly and a
/// repeat, a tombstone or a point the filter rejects is drawn again. Under a
/// selective filter that rarely lands, so once the misses outnumber
/// `8 * out.len + 64` the remaining slots are filled by one reservoir pass
/// over every offset, as Qdrant's index path samples its filtered ids: still
/// uniform over what is left, at the cost of one scan.
///
/// `seen` is the caller's scratch: a power of two of at least `2 * out.len`
/// slots, all `sample_empty` on entry, and left so on return.
pub fn sampleRandom(coll: *Collection, rng: std.Random, filter: ?hnsw.Index.Filter, seen: []u32, out: []u32) []u32 {
    std.debug.assert(std.math.isPowerOfTwo(seen.len) and seen.len >= 2 * out.len);
    const n = coll.id_space.count();
    if (n == 0 or out.len == 0) return out[0..0];
    const want = out.len;
    var k: usize = 0;
    var misses: usize = 0;
    const patience = 8 * want + 64;
    while (k < want and misses < patience) {
        const off: u32 = @intCast(rng.uintLessThan(usize, n));
        if (!admitted(coll, filter, off) or !insertSeen(seen, off)) {
            misses += 1;
            continue;
        }
        out[k] = off;
        k += 1;
    }
    if (k < want) {
        // Reservoir over the admitted offsets not yet picked: the i-th of
        // them replaces a random slot with probability `slots / i`.
        const slots = out[k..want];
        var filled: usize = 0;
        var i: usize = 0;
        for (0..n) |o| {
            const off: u32 = @intCast(o);
            if (!admitted(coll, filter, off) or containsSeen(seen, off)) continue;
            i += 1;
            if (filled < slots.len) {
                slots[filled] = off;
                filled += 1;
            } else {
                const j = rng.uintLessThan(usize, i);
                if (j < slots.len) slots[j] = off;
            }
        }
        k += filled;
    }
    for (out[0..k]) |off| clearSeen(seen, off);
    return out[0..k];
}

fn admitted(coll: *Collection, filter: ?hnsw.Index.Filter, off: u32) bool {
    if (coll.deleted.isSet(off)) return false;
    return if (filter) |f| f.admits(off) else true;
}

fn seenSlot(seen: []const u32, off: u32) usize {
    // Fibonacci hashing spreads the dense offsets over the table.
    return @intCast((@as(u64, off) *% 0x9E3779B97F4A7C15) >> 32 & (seen.len - 1));
}

/// False when `off` was already there.
fn insertSeen(seen: []u32, off: u32) bool {
    var i = seenSlot(seen, off);
    while (seen[i] != sample_empty) : (i = (i + 1) & (seen.len - 1)) {
        if (seen[i] == off) return false;
    }
    seen[i] = off;
    return true;
}

fn containsSeen(seen: []const u32, off: u32) bool {
    var i = seenSlot(seen, off);
    while (seen[i] != sample_empty) : (i = (i + 1) & (seen.len - 1)) {
        if (seen[i] == off) return true;
    }
    return false;
}

/// Empties the table one key at a time. Linear probing cannot delete a key
/// alone, but every key is cleared before the table is used again, so the
/// whole run each sat in is emptied too.
fn clearSeen(seen: []u32, off: u32) void {
    var i = seenSlot(seen, off);
    while (seen[i] != sample_empty) : (i = (i + 1) & (seen.len - 1)) seen[i] = sample_empty;
}

// =========================================================================
// Tests
// =========================================================================

const testing = std.testing;
const makeCollection = collection.makeCollection;

test "a scroll order is retired, not freed, while a page is being read" {
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..10) |i| _ = try c.upsert(.{ .num = 9 - i }, &v);

    const order = try scrollOrder(&c);
    try testing.expectEqual(@as(usize, 10), order.len);
    const published = c.scroll_state.current().?;

    // A page in flight on another worker.
    const guard = SearchGuard.begin(&c);
    // A write drops the order. It must stay allocated and readable.
    _ = try c.upsert(.{ .num = 100 }, &v);
    try testing.expect(c.scroll_state.current() == null);
    try testing.expectEqual(@as(usize, 1), c.scroll_state.retired.items.len);
    try testing.expectEqual(published, c.scroll_state.retired.items[0]);
    // Still the id order it was: offset of id 0 is 9.
    try testing.expectEqual(@as(u32, 9), published.items[0]);
    guard.end();

    // With no reader inside, the next mutation reclaims it.
    _ = try c.upsert(.{ .num = 101 }, &v);
    try testing.expectEqual(@as(usize, 0), c.scroll_state.retired.items.len);

    // And a fresh page sees the new points.
    var page_buf: [16]ExternalId = undefined;
    const page = try scroll(&c, null, &page_buf);
    try testing.expectEqual(@as(usize, 12), page.ids.len);
}

fn sampleTable() [128]u32 {
    return @splat(sample_empty);
}

const EveryTenth = struct {
    fn pred(_: *const anyopaque, node: u32) bool {
        return node % 10 == 0;
    }
};

const OnlyThree = struct {
    fn pred(_: *const anyopaque, node: u32) bool {
        return node == 3 or node == 400 or node == 777;
    }
};

test "a random sample is distinct live points, as many as asked, and leaves its table empty" {
    var c = try makeCollection(4, .dot, 1024);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..1000) |i| _ = try c.upsert(.{ .num = i }, &v);
    for (0..1000) |i| if (i % 2 == 1) {
        _ = c.delete(.{ .num = i });
    };
    var prng = std.Random.DefaultPrng.init(1);
    var seen = sampleTable();
    var out: [64]u32 = undefined;
    for (0..50) |_| {
        const got = sampleRandom(&c, prng.random(), null, &seen, &out);
        try testing.expectEqual(@as(usize, 64), got.len);
        for (got, 0..) |off, i| {
            try testing.expect(!c.deleted.isSet(off));
            for (got[0..i]) |prev| try testing.expect(prev != off);
        }
        for (seen) |slot| try testing.expectEqual(sample_empty, slot);
    }
}

test "a random sample under a filter takes only what it admits, and all of it when that is fewer than asked" {
    var c = try makeCollection(4, .dot, 1024);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..1000) |i| _ = try c.upsert(.{ .num = i }, &v);
    var prng = std.Random.DefaultPrng.init(2);
    var seen = sampleTable();
    var out: [32]u32 = undefined;

    const tenth = hnsw.Index.Filter{ .pred = EveryTenth.pred, .ctx = undefined };
    const got = sampleRandom(&c, prng.random(), tenth, &seen, &out);
    try testing.expectEqual(@as(usize, 32), got.len);
    for (got) |off| try testing.expectEqual(@as(u32, 0), off % 10);

    // Three of a thousand: rejection gives up and the reservoir pass finds them.
    const three = hnsw.Index.Filter{ .pred = OnlyThree.pred, .ctx = undefined };
    const few = sampleRandom(&c, prng.random(), three, &seen, &out);
    try testing.expectEqual(@as(usize, 3), few.len);
    var sorted: [3]u32 = few[0..3].*;
    std.mem.sort(u32, &sorted, {}, std.sort.asc(u32));
    try testing.expectEqualSlices(u32, &.{ 3, 400, 777 }, &sorted);
    for (seen) |slot| try testing.expectEqual(sample_empty, slot);

    // Nothing admitted, or an empty collection: an empty sample.
    _ = c.delete(.{ .num = 3 });
    _ = c.delete(.{ .num = 400 });
    _ = c.delete(.{ .num = 777 });
    try testing.expectEqual(@as(usize, 0), sampleRandom(&c, prng.random(), three, &seen, &out).len);
}

test "a random sample is uniform, through rejection and through the reservoir alike" {
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..40) |i| _ = try c.upsert(.{ .num = i }, &v);
    var prng = std.Random.DefaultPrng.init(3);
    var seen = sampleTable();
    var out: [2]u32 = undefined;

    // Unfiltered, two of 40: each point is picked 1/20 of the time.
    var hits: [40]u32 = @splat(0);
    const draws = 40_000;
    for (0..draws) |_| for (sampleRandom(&c, prng.random(), null, &seen, &out)) |off| {
        hits[off] += 1;
    };
    for (hits) |h| try testing.expect(h > 1700 and h < 2300);

    // Three of a thousand admitted, two asked: rejection gives up every
    // time and the reservoir picks each of the three 2/3 of the time.
    var big = try makeCollection(4, .dot, 1024);
    defer big.deinit();
    for (0..1000) |i| _ = try big.upsert(.{ .num = i }, &v);
    const three = hnsw.Index.Filter{ .pred = OnlyThree.pred, .ctx = undefined };
    var picked: [3]u32 = @splat(0);
    for (0..3000) |_| for (sampleRandom(&big, prng.random(), three, &seen, &out)) |off| {
        picked[if (off == 3) 0 else if (off == 400) 1 else 2] += 1;
    };
    for (picked) |p| try testing.expect(p > 1850 and p < 2150);
}
