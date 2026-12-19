//! Multivectors (Qdrant's `multivector_config`, comparator MaxSim): each point
//! holds any number of sub-vectors of the collection's dimension, and a query,
//! itself a set of sub-vectors, scores a point by
//! `Σ over query sub-vectors of max over the point's sub-vectors of sim(q, d)`
//! (`score_max_similarity`, `vector_storage/query_scorer/mod.rs`).
//!
//! The sub-vectors live here, beside the dense arena rather than in it: the
//! arena is preallocated at `--capacity` rows of one width, and a row wide
//! enough for a point's whole set would cost the arena that width times the
//! capacity, for counts the create request does not even state. Here they are
//! appended to chunks allocated as they fill, and a point's slot names where
//! its run starts and how long it is, swapped atomically, so a reader sees the
//! old run or the new one and never a torn one. An overwrite appends and
//! leaves the old run behind; nothing reclaims it.
//!
//! Every sub-vector is stored as it arrives after the metric's preprocessing,
//! which the caller applies (cosine normalises each one, as Qdrant's
//! `MultiMetricQueryScorer` and storage do).

const std = @import("std");
const dist = @import("../dist/dist.zig");

/// Floats per chunk: 4 MiB. A point's run never straddles two chunks, so this
/// also bounds one point's sub-vector count (`max_count`).
const chunk_floats: usize = 1 << 20;
/// Chunks a store may ever hold: 256 GiB of sub-vectors, and a 512 KiB table.
const max_chunks: usize = 1 << 16;
/// A slot packs `start << count_bits | count`; count 0 means no multivector.
const count_bits = 24;

pub const Error = error{ OutOfMemory, Empty, TooMany, Ragged, StoreFull };

pub fn convert(dtype: dist.Datatype, values: []f32) void {
    if (dtype == .float32) return;
    for (values) |*v| v.* = switch (dtype) {
        .float16 => @floatCast(dist.datatype.toF16(v.*)),
        .uint8 => @floatFromInt(dist.datatype.toU8(v.*)),
        .float32 => unreachable,
    };
}

pub const Store = struct {
    byte_cosine: bool = false,
    alloc: std.mem.Allocator,
    dim: usize,
    /// Sub-vectors per chunk.
    chunk_rows: usize,
    slots: []std.atomic.Value(u64),
    chunks: []std.atomic.Value(?[*]f32),
    /// The next free sub-vector, as a global index. Writers only, under the
    /// collection's write lock.
    next: usize = 0,

    pub fn init(alloc: std.mem.Allocator, dim: usize, capacity: usize) !Store {
        std.debug.assert(dim > 0 and dim <= chunk_floats);
        const slots = try alloc.alloc(std.atomic.Value(u64), capacity);
        errdefer alloc.free(slots);
        for (slots) |*s| s.* = .init(0);
        const chunks = try alloc.alloc(std.atomic.Value(?[*]f32), max_chunks);
        for (chunks) |*c| c.* = .init(null);
        return .{ .alloc = alloc, .dim = dim, .chunk_rows = chunk_floats / dim, .slots = slots, .chunks = chunks };
    }

    pub fn deinit(self: *Store) void {
        for (self.chunks) |*c| if (c.load(.monotonic)) |p| self.alloc.free(@as([*]align(64) f32, @alignCast(p))[0..chunk_floats]);
        self.alloc.free(self.chunks);
        self.alloc.free(self.slots);
    }

    /// The most sub-vectors one point may hold.
    pub fn maxCount(self: *const Store) usize {
        return @min(self.chunk_rows, (1 << count_bits) - 1);
    }

    /// The writer can stage several runs before publishing any slot. On
    /// failure it restores the original cursor, retaining chunks for reuse.
    pub fn prepare(self: *Store, flat: []const f32) Error!u64 {
        if (flat.len == 0) return Error.Empty;
        if (flat.len % self.dim != 0) return Error.Ragged;
        const count = flat.len / self.dim;
        if (count > self.maxCount()) return Error.TooMany;
        var start = self.next;
        // A run never straddles two chunks: skip the tail of this one.
        if (start % self.chunk_rows + count > self.chunk_rows) start = (start / self.chunk_rows + 1) * self.chunk_rows;
        const chunk = start / self.chunk_rows;
        if (chunk >= max_chunks) return Error.StoreFull;
        const base = self.chunks[chunk].load(.acquire) orelse blk: {
            const mem = self.alloc.alignedAlloc(f32, .@"64", chunk_floats) catch return Error.OutOfMemory;
            self.chunks[chunk].store(mem.ptr, .release);
            break :blk mem.ptr;
        };
        const at = (start % self.chunk_rows) * self.dim;
        @memcpy(base[at .. at + flat.len], flat);
        self.next = start + count;
        return @as(u64, start) << count_bits | count;
    }

    pub fn commit(self: *Store, offset: u32, slot: u64) void {
        self.slots[offset].store(slot, .release);
    }

    /// `offset`'s sub-vectors, `count · dim` floats; empty when it has none.
    pub fn get(self: *const Store, offset: u32) []const f32 {
        const slot = self.slots[offset].load(.acquire);
        const count: usize = @intCast(slot & ((1 << count_bits) - 1));
        if (count == 0) return &.{};
        const start: usize = @intCast(slot >> count_bits);
        const base = self.chunks[start / self.chunk_rows].load(.acquire).?;
        const at = (start % self.chunk_rows) * self.dim;
        return base[at .. at + count * self.dim];
    }

    /// MaxSim of the query sub-vectors `query` against `node`'s. A point
    /// without a multivector scores lowest.
    pub fn maxSim(self: *const Store, kernel: dist.Kernel, query: []const f32, node: u32) f32 {
        return score(kernel, self.dim, query, self.get(node), self.byte_cosine);
    }

    /// The builder's question: `a`'s sub-vectors as the query against `b`'s.
    pub fn maxSimStored(self: *const Store, kernel: dist.Kernel, a: u32, b: u32) f32 {
        return score(kernel, self.dim, self.get(a), self.get(b), self.byte_cosine);
    }
};

/// `Σ_i max_j sim(q_i, d_j)` over two flat runs of `dim`-float sub-vectors.
/// Not inlined, so the dense scorer it sits beside (`Probe.scoreRow`) keeps
/// the shape it is measured at.
pub noinline fn maxSimFlat(kernel: dist.Kernel, dim: usize, query: []const f32, doc: []const f32) f32 {
    return score(kernel, dim, query, doc, false);
}
noinline fn score(kernel: dist.Kernel, dim: usize, query: []const f32, doc: []const f32, byte_cosine: bool) f32 {
    if (query.len == 0 or doc.len == 0) return -std.math.floatMax(f32);
    var sum: f32 = 0;
    var i: usize = 0;
    while (i < query.len) : (i += dim) {
        const q = query[i .. i + dim];
        var best = -std.math.inf(f32);
        var j: usize = 0;
        while (j < doc.len) : (j += dim) {
            const d = doc[j .. j + dim];
            var s = dist.similarity(kernel, q, d);
            if (byte_cosine and s != 0) s /= @sqrt(dist.similarity(.dot, q, q) * dist.similarity(.dot, d, d));
            if (s > best) best = s;
        }
        sum += best;
    }
    return sum;
}

const testing = std.testing;

fn setForTest(self: *Store, offset: u32, flat: []const f32) Error!void {
    self.commit(offset, try self.prepare(flat));
}

test "MaxSim sums each query sub-vector's best match" {
    // Two query sub-vectors against three stored ones, d=2, dot.
    const query = [_]f32{ 1, 0, 0, 1 };
    const doc = [_]f32{ 0.5, 0.1, 0.2, 0.9, 0.7, 0.3 };
    // q0 best: 0.7 (third); q1 best: 0.9 (second).
    try testing.expectApproxEqAbs(@as(f32, 1.6), maxSimFlat(.dot, 2, &query, &doc), 1e-6);
    // Asymmetric, as Qdrant's is: the doc as query sums three maxima.
    try testing.expectApproxEqAbs(@as(f32, 0.5 + 0.9 + 0.7), maxSimFlat(.dot, 2, &doc, &query), 1e-6);
}

test "a store keeps each point's run, ragged, and an overwrite replaces it" {
    var s = try Store.init(testing.allocator, 2, 4);
    defer s.deinit();
    try testing.expectEqual(@as(usize, 0), s.get(0).len);
    try setForTest(&s, 0, &.{ 1, 2, 3, 4 });
    try setForTest(&s, 1, &.{ 5, 6 });
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, s.get(0));
    try testing.expectEqualSlices(f32, &.{ 5, 6 }, s.get(1));
    try setForTest(&s, 0, &.{ 7, 8, 9, 10, 11, 12 });
    try testing.expectEqualSlices(f32, &.{ 7, 8, 9, 10, 11, 12 }, s.get(0));
    try testing.expectEqualSlices(f32, &.{ 5, 6 }, s.get(1));
    try testing.expectError(Error.Ragged, setForTest(&s, 2, &.{ 1, 2, 3 }));
    try testing.expectError(Error.Empty, setForTest(&s, 2, &.{}));
    // A point without a multivector loses to any that has one.
    try testing.expect(s.maxSim(.dot, &.{ 1, 0 }, 3) < s.maxSim(.dot, &.{ 1, 0 }, 1));
}

test "a run that would straddle two chunks starts the next one" {
    // dim chunk_floats/3: three sub-vectors per chunk.
    var s = try Store.init(testing.allocator, chunk_floats / 3, 3);
    defer s.deinit();
    const v = try testing.allocator.alloc(f32, 2 * s.dim);
    defer testing.allocator.free(v);
    for (v, 0..) |*x, k| x.* = @floatFromInt(k);
    try setForTest(&s, 0, v);
    try setForTest(&s, 1, v);
    try testing.expectEqual(@as(usize, 5), s.next);
    try testing.expectEqualSlices(f32, v, s.get(0));
    try testing.expectEqualSlices(f32, v, s.get(1));
    // Four sub-vectors fit in no chunk.
    const long = try testing.allocator.alloc(f32, 4 * s.dim);
    defer testing.allocator.free(long);
    @memset(long, 0);
    try testing.expectError(Error.TooMany, setForTest(&s, 2, long));
}
