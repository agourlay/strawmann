//! Exact scans: brute force over a range, a selection or a gathered batch
//! (split out of `collection.zig`, which re-exports these names). What bounds
//! and shares them is `exact_gather.zig`.

const std = @import("std");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const testing = std.testing;
const collection = @import("collection_state.zig");
const vector_space = collection.Scoring;

const Candidate = collection.Candidate;
const Collection = collection.Collection;
const SearchGuard = collection.SearchGuard;
const makeCollection = @import("collection_testing.zig").makeCollection;
const Probe = vector_space.Probe;

/// §6.5: "`exact: true` → brute force with a range-partitioned parallel scan,
/// since it's the recall ground truth and the pure-bandwidth benchmark."
///
/// §4: W9 (`--search-exact`) "is the most SIMD-revealing full-stack workload -
/// a linear scan with perfect hardware prefetching, so the memory system stops
/// hiding the kernel, and it doubles as the recall ground truth."
///
/// The scan is deterministic by construction: it visits offsets in ascending
/// order and the heap's total order (§8.7) breaks ties by id, so the result is
/// independent of how the range is partitioned across threads.
pub fn bruteForceRange(
    coll: *const Collection,
    query: []const f32,
    from: u32,
    to: u32,
    out: *heap.TopK,
) void {
    bruteForceRangeFiltered(coll, query, from, to, null, out);
}

/// `bruteForceRange` admitting only what `filter` admits, beside the
/// tombstone check. The predicate runs before the distance, since a payload
/// test is cheaper than a d=1536 dot product and most points fail it.
pub fn bruteForceRangeFiltered(
    coll: *const Collection,
    query: []const f32,
    from: u32,
    to: u32,
    filter: ?hnsw.Index.Filter,
    out: *heap.TopK,
) void {
    std.debug.assert(from <= to);
    std.debug.assert(to <= coll.id_space.count());
    // The query's shape is `Probe.init`'s to check: `dim`, or a multiple of
    // it for a multivector collection.
    // Converted once for the whole range. A per-row conversion would be a
    // correctness-preserving way to make the narrow datatypes slower than the
    // wide one, which is the opposite of why they exist.
    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const probe = Probe.init(coll, query, &buf);
    var off = from;
    while (off < to) : (off += 1) {
        if (!coll.admitted(filter, off)) continue;
        out.push(.{ .id = off, .score = probe.scoreNode(off) });
    }
}

/// The most queries one pass of the arena may carry.
///
/// A gathered scan reads each row once for K queries instead of K times, so the
/// arena's bytes cross the bus once rather than K times. K is bounded because
/// the probes are per-query state and §6.3 forbids allocating on the query
/// path: the caller hands over scratch, and at d=1536 sixteen probes are 48 KiB
/// of it.
pub const max_gather = 16;

/// Bytes of scratch one probe needs for this collection, at its alignment.
///
/// `Probe.max_buffer` is the worst case over every dimension this server
/// accepts (16,384 elements at f16, so 32 KiB) and is what a *stack* buffer has
/// to declare. A gathered scan sizes from the collection instead, because K of
/// the worst case is not a stack, and at d=128 this is 256 bytes.
pub fn probeScratchStride(coll: *const Collection) usize {
    const bytes = coll.config.dim * @sizeOf(f16);
    return std.mem.alignForward(usize, bytes, Probe.buffer_align);
}

/// `bruteForceRangeFiltered` for several queries in one pass of the arena.
///
/// findings 45: W9 is bandwidth-bound at 85% of the bus, so nothing about the
/// kernel, the ISA or prefetching moves it. The engine ahead is the one that
/// *reads less*, and Qdrant's plain index scores a whole batch per walk
/// (`BatchFilteredSearcher`), which is why it scales 2.22x from `-p 1` to `-p 8`
/// against strawmANN's 1.51x. `api/batch.zig` `BatchJob` established that a request's
/// queries can be fanned across workers; this is the inverse, and for an exact
/// search the inverse is the right direction: fanning K exact queries out costs
/// K passes over the same bytes.
///
/// The row is read once and scored K times, so the tombstone and filter tests
/// are paid once too. `outs[i]` receives query `i`'s candidates; the results are
/// identical to calling `bruteForceRangeFiltered` per query, which is what the
/// differential test asserts.
pub fn bruteForceRangeMulti(
    coll: *const Collection,
    queries: []const []const f32,
    from: u32,
    to: u32,
    filter: ?hnsw.Index.Filter,
    scratch: []u8,
    outs: []*heap.TopK,
) void {
    std.debug.assert(from <= to);
    std.debug.assert(to <= coll.id_space.count());
    std.debug.assert(queries.len == outs.len);
    std.debug.assert(queries.len <= max_gather);
    const stride = probeScratchStride(coll);
    std.debug.assert(scratch.len >= queries.len * stride);
    std.debug.assert(@intFromPtr(scratch.ptr) % Probe.buffer_align == 0);

    // Converted once each, for the whole range, exactly as the single-query
    // scan converts once: a per-row conversion would make the narrow datatypes
    // slower than the wide one, which is the opposite of why they exist.
    var probes: [max_gather]Probe = undefined;
    for (queries, 0..) |q, i| {
        std.debug.assert(q.len == coll.config.dim);
        probes[i] = Probe.init(coll, q, scratch[i * stride ..][0..stride]);
    }

    var off = from;
    while (off < to) : (off += 1) {
        if (!coll.admitted(filter, off)) continue;
        // The row's bytes are in cache now, which is the whole point: every
        // query pays the distance and none of them pays the fetch again.
        for (probes[0..queries.len], outs) |*probe, out| {
            out.push(.{ .id = off, .score = probe.scoreNode(off) });
        }
    }
}

/// Score exactly the points whose bit is set in `bits` (`payload.Store.select`
/// wrote them), skipping tombstones. This is the plain path for a selective
/// filter: when the index says the matching set is small, walking it is both
/// cheaper than a traversal and exact, which is the dispatch Qdrant makes on
/// the same threshold (`decisions.md`, W12).
pub fn searchSelected(
    coll: *const Collection,
    query: []const f32,
    bits: []const u64,
    bound: u32,
    out: *heap.TopK,
) void {
    const guard = SearchGuard.begin(coll);
    defer guard.end();
    std.debug.assert(bound <= coll.id_space.count());
    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const probe = Probe.init(coll, query, &buf);
    const words = (@as(usize, bound) + 63) / 64;
    for (bits[0..words], 0..) |word_in, w| {
        var word = word_in;
        while (word != 0) {
            const bit: u6 = @intCast(@ctz(word));
            word &= word - 1;
            const off: u32 = @intCast(w * 64 + bit);
            if (off >= bound) break;
            if (coll.deleted.isSet(off)) continue;
            out.push(.{ .id = off, .score = probe.scoreNode(off) });
        }
    }
}

/// Single-threaded brute force over the whole collection.
pub fn bruteForce(coll: *const Collection, query: []const f32, out: *heap.TopK) void {
    bruteForceRange(coll, query, 0, @intCast(coll.id_space.count()), out);
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const dist = @import("../dist/dist.zig");
const tu = @import("../testing_util.zig");

test "brute force finds the true nearest neighbours" {
    var c = try makeCollection(8, .euclid, 128);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xb0f);
    const rnd = prng.random();
    const n = 100;
    try tu.upsertRandom(&c, rnd, 8, 0, n);

    var q: [8]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var top_storage: [10]Candidate = undefined;
    var top = heap.TopK.init(&top_storage, 10);
    bruteForce(&c, &q, &top);
    const got = top.finish();

    // Cross-check against an independent full scan.
    var all: [n]Candidate = undefined;
    for (0..n) |i| {
        all[i] = .{
            .id = @intCast(i),
            .score = dist.similarity(.euclid, &q, c.space.row(@intCast(i))),
        };
    }
    std.mem.sort(Candidate, &all, {}, Candidate.betterFirst);

    try testing.expectEqual(@as(usize, 10), got.len);
    for (0..10) |i| try testing.expectEqual(all[i].id, got[i].id);
}

test "brute force is invariant to how the range is partitioned" {
    // §6.5 partitions the exact scan across threads. §8.7 requires the result
    // be identical regardless of thread count, which holds because the heap's
    // total order does not depend on arrival order.
    var c = try makeCollection(16, .dot, 256);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0x9a97);
    const rnd = prng.random();
    const n = 200;
    for (0..n) |i| {
        var v: [16]f32 = undefined;
        // Deliberately quantised values so ties are common.
        for (&v) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 3));
        _ = try c.upsert(.{ .num = i }, &v);
    }
    var q: [16]f32 = undefined;
    for (&q) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 3));

    var s1: [10]Candidate = undefined;
    var whole = heap.TopK.init(&s1, 10);
    bruteForce(&c, &q, &whole);
    const expect = whole.finish();

    // Now the same scan in four ranges, merged.
    for ([_]usize{ 2, 3, 4, 7 }) |parts| {
        var s2: [10]Candidate = undefined;
        var merged = heap.TopK.init(&s2, 10);
        const chunk = (n + parts - 1) / parts;
        var start: u32 = 0;
        while (start < n) : (start += @intCast(chunk)) {
            const end: u32 = @min(@as(u32, n), start + @as(u32, @intCast(chunk)));
            var sub_storage: [10]Candidate = undefined;
            var sub = heap.TopK.init(&sub_storage, 10);
            bruteForceRange(&c, &q, start, end, &sub);
            for (sub.finish()) |cand| merged.push(cand);
        }
        const got = merged.finish();
        for (expect, got) |e, g| {
            try testing.expectEqual(e.id, g.id);
            try testing.expectEqual(e.score, g.score);
        }
    }
}

test "a gathered scan returns exactly what the same queries return one at a time" {
    // The property the gather rests on: reading a row once for K queries must
    // not change any of their answers. Randomised rather than crafted, because
    // the failure mode is an indexing slip that shows on one arrival order.
    const dim = 16;
    var c = try makeCollection(dim, .euclid, 2048);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x9A7E);
    const rnd = prng.random();
    const n = 700;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    // A tombstone among the data, since the gather skips them once per row and
    // the single-query scan skips them per query: the two must still agree.
    _ = c.delete(.{ .num = 3 });
    _ = c.delete(.{ .num = 404 });

    const stride = probeScratchStride(&c);
    const scratch = try testing.allocator.alignedAlloc(u8, .fromByteUnits(Probe.buffer_align), max_gather * stride);
    defer testing.allocator.free(scratch);

    const k = 10;
    for (1..max_gather + 1) |batch| {
        var qs: [max_gather][dim]f32 = undefined;
        var q_slices: [max_gather][]const f32 = undefined;
        for (0..batch) |i| {
            for (&qs[i]) |*x| x.* = rnd.floatNorm(f32);
            q_slices[i] = &qs[i];
        }

        var gathered_store: [max_gather][k]Candidate = undefined;
        var gathered: [max_gather]heap.TopK = undefined;
        var gathered_ptrs: [max_gather]*heap.TopK = undefined;
        for (0..batch) |i| {
            gathered[i] = heap.TopK.init(&gathered_store[i], k);
            gathered_ptrs[i] = &gathered[i];
        }
        bruteForceRangeMulti(&c, q_slices[0..batch], 0, @intCast(c.id_space.count()), null, scratch, gathered_ptrs[0..batch]);

        for (0..batch) |i| {
            var one_store: [k]Candidate = undefined;
            var one = heap.TopK.init(&one_store, k);
            bruteForce(&c, q_slices[i], &one);
            const want = one.finish();
            const got = gathered[i].finish();
            try testing.expectEqual(want.len, got.len);
            for (want, got) |w, g| {
                try testing.expectEqual(w.id, g.id);
                try testing.expectEqual(w.score, g.score);
            }
        }
    }
}

test "a gathered scan honours a filter the same way one query at a time does" {
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x1234);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 300);

    // Admit the even offsets only, which is the shape a payload index gives.
    const Even = struct {
        fn pred(_: *const anyopaque, id: u32) bool {
            return id % 2 == 0;
        }
    };
    const sentinel: u8 = 0;
    const filter: hnsw.Index.Filter = .{ .ctx = &sentinel, .pred = Even.pred };

    const stride = probeScratchStride(&c);
    const scratch = try testing.allocator.alignedAlloc(u8, .fromByteUnits(Probe.buffer_align), 4 * stride);
    defer testing.allocator.free(scratch);

    var qs: [4][dim]f32 = undefined;
    var q_slices: [4][]const f32 = undefined;
    for (0..4) |i| {
        for (&qs[i]) |*x| x.* = rnd.floatNorm(f32);
        q_slices[i] = &qs[i];
    }
    const k = 5;
    var store: [4][k]Candidate = undefined;
    var tops: [4]heap.TopK = undefined;
    var ptrs: [4]*heap.TopK = undefined;
    for (0..4) |i| {
        tops[i] = heap.TopK.init(&store[i], k);
        ptrs[i] = &tops[i];
    }
    bruteForceRangeMulti(&c, &q_slices, 0, @intCast(c.id_space.count()), filter, scratch, &ptrs);

    for (0..4) |i| {
        var one_store: [k]Candidate = undefined;
        var one = heap.TopK.init(&one_store, k);
        bruteForceRangeFiltered(&c, q_slices[i], 0, @intCast(c.id_space.count()), filter, &one);
        for (one.finish(), tops[i].finish()) |w, g| {
            try testing.expectEqual(w.id, g.id);
            try testing.expectEqual(w.score, g.score);
        }
        // And the filter actually bit.
        for (tops[i].finish()) |g| try testing.expect(g.id % 2 == 0);
    }
}
