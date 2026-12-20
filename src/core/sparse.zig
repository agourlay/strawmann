//! A named sparse vector space: Qdrant's `sparse_vectors_config`, searched by
//! `Query.nearest` with a `SparseVector` and `using` naming it.
//!
//! Qdrant answers a sparse query exactly from an inverted index (one posting
//! list per dimension, scored term at a time, `lib/sparse`), so recall is 1.0
//! on both engines by construction and a ratio needs no recall join. So does
//! this one: a posting list per dimension, `(point, generation, value)`, and a
//! query accumulates `q[d] * v` per point over its dimensions' lists.
//!
//! - **Overwrites.** A point's generation moves on every write, and a posting
//!   counts only while its generation is the point's current one, so an
//!   overwritten vector's postings go dead without a compaction (§3's rule
//!   for every store here).
//! - **The IDF modifier** (`Modifier::Idf`): each query weight is multiplied by
//!   `ln((N - df + 0.5) / (df + 0.5) + 1)`, clamped at zero, with `N` the points
//!   holding a sparse vector and `df` those whose current vector holds the
//!   dimension (`fancy_idf`, segment/src/data_types/query_context.rs at dev
//!   4f4580b8c).
//! - **Results** share a dimension with the query. An unfiltered inverted
//!   search omits zero scores, including cancellation across dimensions.

const std = @import("std");
const heap = @import("../heap.zig");
const payload = @import("payload.zig");

pub const Modifier = enum(u8) { none = 0, idf = 1 };

/// One dimension of a sparse vector.
pub const Pair = @import("columns.zig").SparsePair;

/// Sorted sparse vectors with no shared dimension are absent from search
/// results. Keep that case distinct from an overlapping zero score.
pub fn dot(a: []const Pair, b: []const Pair) ?f32 {
    var overlap = false;
    var total: f32 = 0;
    var j: usize = 0;
    for (a) |pair| {
        while (j < b.len and b[j].dim < pair.dim) j += 1;
        if (j == b.len) break;
        if (b[j].dim == pair.dim) {
            overlap = true;
            total += pair.value * b[j].value;
        }
    }
    return if (overlap) total else null;
}

const PostingList = @import("../reserved_list.zig").ReservedList(Posting);
const Dimension = struct {
    rows: PostingList = .{},
    /// Live vectors holding this dimension, for the IDF.
    df: u32 = 0,
};
const Posting = struct { point: u32, gen: u32, value: f32 };

pub const Error = error{ OutOfMemory, DuplicateIndex, LengthMismatch, NonFinite };

pub const Space = struct {
    alloc: std.mem.Allocator,
    name: []u8,
    modifier: Modifier,
    dimensions: std.AutoHashMapUnmanaged(u32, Dimension) = .empty,
    /// Each point's current vector, owned, empty when it has none.
    vectors: [][]Pair,
    /// Each point's generation; a posting counts only at its point's current one.
    gens: []u32,
    /// Points holding a non-empty vector: the IDF's `N`.
    holders: usize = 0,
    /// Postings an overwrite or a clear left behind, never decreasing. While
    /// it is zero every posting is current and a search skips `gens`.
    stale: usize = 0,
    lock: payload.RwLock = .{},

    pub fn init(alloc: std.mem.Allocator, name: []const u8, modifier: Modifier, capacity: usize) !Space {
        const owned = try alloc.dupe(u8, name);
        errdefer alloc.free(owned);
        const vectors = try alloc.alloc([]Pair, capacity);
        errdefer alloc.free(vectors);
        @memset(vectors, &.{});
        const gens = try alloc.alloc(u32, capacity);
        @memset(gens, 0);
        return .{ .alloc = alloc, .name = owned, .modifier = modifier, .vectors = vectors, .gens = gens };
    }

    pub fn deinit(self: *Space) void {
        var it = self.dimensions.valueIterator();
        while (it.next()) |d| d.rows.list.deinit(self.alloc);
        self.dimensions.deinit(self.alloc);
        for (self.vectors) |v| self.alloc.free(v);
        self.alloc.free(self.vectors);
        self.alloc.free(self.gens);
        self.alloc.free(self.name);
    }

    pub const Input = struct {
        indices: []const u32,
        values: []const f32,
        pub fn validate(input: Input) Error!bool {
            const indices = input.indices;
            const values = input.values;
            if (indices.len != values.len) return error.LengthMismatch;
            for (values) |v| if (!std.math.isFinite(v)) return error.NonFinite;

            var sorted = true;
            for (@min(1, indices.len)..indices.len) |i| {
                if (indices[i] == indices[i - 1]) return error.DuplicateIndex;
                if (indices[i] < indices[i - 1]) sorted = false;
            }
            return sorted;
        }
        pub fn toPairs(input: Input, alloc: std.mem.Allocator) Error![]Pair {
            const sorted = try input.validate();
            const pairs = try alloc.alloc(Pair, input.indices.len);
            errdefer alloc.free(pairs);
            try input.fill(pairs, sorted);
            return pairs;
        }

        pub fn fill(input: Input, pairs: []Pair, sorted: bool) Error!void {
            const indices = input.indices;
            const values = input.values;
            for (pairs, indices, values) |*p, d, v| p.* = .{ .dim = d, .value = v };
            if (sorted) return;
            std.mem.sort(Pair, pairs, {}, struct {
                fn lt(_: void, a: Pair, b: Pair) bool {
                    return a.dim < b.dim;
                }
            }.lt);
            for (@min(1, pairs.len)..pairs.len) |i| if (pairs[i].dim == pairs[i - 1].dim) return error.DuplicateIndex;
        }
    };

    /// The collection serializes writers between prepare and commit. Release
    /// the index lock between them so an overlapping reader can finish.
    pub fn prepare(self: *Space, input: Input) Error![]Pair {
        const pairs = try input.toPairs(self.alloc);
        errdefer self.alloc.free(pairs);
        self.lock.lock();
        defer self.lock.unlock();
        var reserved: usize = 0;
        errdefer self.releaseReservations(pairs[0..reserved]);
        for (pairs) |p| {
            const gop = try self.dimensions.getOrPut(self.alloc, p.dim);
            if (!gop.found_existing) gop.value_ptr.* = .{};
            errdefer if (!gop.found_existing) self.dimensions.removeByPtr(gop.key_ptr);
            try gop.value_ptr.rows.reserve(self.alloc);
            reserved += 1;
        }
        return pairs;
    }

    fn releaseReservations(self: *Space, pairs: []const Pair) void {
        for (pairs) |p| {
            const rows = &self.dimensions.getPtr(p.dim).?.rows;
            rows.cancel();
            if (rows.pending == 0 and rows.list.items.len == 0) {
                rows.list.deinit(self.alloc);
                _ = self.dimensions.remove(p.dim);
            }
        }
    }

    pub fn cancel(self: *Space, pairs: []Pair) void {
        self.lock.lock();
        defer self.lock.unlock();
        self.releaseReservations(pairs);
        self.alloc.free(pairs);
    }

    pub fn commit(self: *Space, point: u32, pairs: []Pair) void {
        self.lock.lock();
        defer self.lock.unlock();
        const old = self.vectors[point];
        for (old) |p| self.dimensions.getPtr(p.dim).?.df -= 1;
        if (old.len > 0) self.holders -= 1;
        self.stale += old.len;
        self.alloc.free(old);
        const gen = self.gens[point] +% 1;
        self.gens[point] = gen;
        for (pairs) |p| {
            const dimension = self.dimensions.getPtr(p.dim).?;
            // Qdrant applies the configured datatype only when compressing
            // immutable segments. Our single segment remains mutable.
            dimension.rows.commit(.{ .point = point, .gen = gen, .value = p.value });
            dimension.df += 1;
        }
        self.vectors[point] = pairs;
        if (pairs.len > 0) self.holders += 1;
    }

    /// Drop `point`'s vector, as a delete does.
    pub fn clear(self: *Space, point: u32) void {
        self.lock.lock();
        defer self.lock.unlock();
        const old = self.vectors[point];
        for (old) |p| self.dimensions.getPtr(p.dim).?.df -= 1;
        if (old.len > 0) self.holders -= 1;
        self.stale += old.len;
        self.alloc.free(old);
        self.vectors[point] = &.{};
        self.gens[point] +%= 1;
    }

    /// `ln((N - df + 0.5) / (df + 0.5) + 1)`, clamped at zero.
    pub fn idf(n: usize, df: usize) f32 {
        const nf: f64 = @floatFromInt(n);
        const d: f64 = @floatFromInt(df);
        return @floatCast(@max(@log((nf - d + 0.5) / (d + 0.5) + 1.0), 0.0));
    }

    /// Per-worker scratch: a score per point and a bit per point touched,
    /// both zero between searches.
    pub const Scratch = struct {
        scores: []f32,
        seen: []u64,
        allocator: std.mem.Allocator,
        pairs: std.ArrayList(Pair) = .empty,

        pub fn init(alloc: std.mem.Allocator, capacity: usize) !Scratch {
            const scores = try alloc.alloc(f32, capacity);
            errdefer alloc.free(scores);
            @memset(scores, 0);
            const seen = try alloc.alloc(u64, (capacity + 63) / 64);
            @memset(seen, 0);
            return .{ .scores = scores, .seen = seen, .allocator = alloc };
        }

        pub fn deinit(self: *Scratch, alloc: std.mem.Allocator) void {
            alloc.free(self.scores);
            alloc.free(self.seen);
            self.pairs.deinit(alloc);
        }
    };

    /// The best points for the query into `out`, those `admit` accepts.
    /// `admit` null admits every point.
    pub fn search(
        self: *Space,
        indices: []const u32,
        values: []const f32,
        admit: ?struct { pred: *const fn (ctx: *const anyopaque, node: u32) bool, ctx: *const anyopaque },
        scratch: *Scratch,
        out: *heap.TopK,
    ) Error!void {
        const input: Input = .{ .indices = indices, .values = values };
        if (!try input.validate()) {
            try scratch.pairs.resize(scratch.allocator, indices.len);
            try input.fill(scratch.pairs.items, false);
        }
        self.lock.lockShared();
        defer self.lock.unlockShared();
        std.debug.assert(scratch.scores.len >= self.gens.len);
        const words = (self.gens.len + 63) / 64;
        std.debug.assert(scratch.seen.len >= words);
        // A frequent dimension's list covers most points (W17's zipf
        // vectors: 329,000 postings a query at 100,000 points), so the loop
        // is the search: one bit OR and one add per posting, and the
        // generation read only once something has gone stale. The touched
        // list and the test before each bit cost 4.6 ns a posting.
        const fresh = self.stale == 0;
        for (indices, values) |d, qv| {
            const dimension = self.dimensions.getPtr(d) orelse continue;
            const w = switch (self.modifier) {
                .none => qv,
                .idf => qv * idf(self.holders, dimension.df),
            };
            for (dimension.rows.list.items) |e| {
                if (!fresh and self.gens[e.point] != e.gen) continue;
                scratch.seen[e.point / 64] |= @as(u64, 1) << @intCast(e.point % 64);
                scratch.scores[e.point] += w * e.value;
            }
        }
        for (scratch.seen[0..words], 0..) |*word, wi| {
            var left = word.*;
            word.* = 0;
            while (left != 0) : (left &= left - 1) {
                const p: u32 = @intCast(wi * 64 + @ctz(left));
                const score = scratch.scores[p];
                scratch.scores[p] = 0;
                // Qdrant's publish_scores skips zero accumulators. A small
                // filtered scan instead keeps overlapping vectors scoring zero.
                if (admit == null and score == 0) continue;
                if (admit) |a| if (!a.pred(a.ctx, p)) continue;
                out.push(.{ .id = p, .score = score });
            }
        }
    }
};

const testing = std.testing;

fn setForTest(self: *Space, point: u32, indices: []const u32, values: []const f32) Error!void {
    self.commit(point, try self.prepare(.{ .indices = indices, .values = values }));
}

test "a sparse query scores the dot product over shared dimensions, exactly" {
    var s = try Space.init(testing.allocator, "sp", .none, 8);
    defer s.deinit();
    try setForTest(&s, 0, &.{ 1, 5 }, &.{ 1.0, 2.0 });
    try setForTest(&s, 1, &.{ 5, 9 }, &.{ 3.0, 1.0 });
    try setForTest(&s, 2, &.{7}, &.{4.0});
    var sc = try Space.Scratch.init(testing.allocator, 8);
    defer sc.deinit(testing.allocator);
    var buf: [8]heap.Candidate = undefined;
    var out = heap.TopK.init(&buf, 8);
    try s.search(&.{ 5, 1 }, &.{ 1.0, 10.0 }, null, &sc, &out);
    const got = out.finish();
    // 0: 10*1 + 1*2 = 12; 1: 1*3 = 3; 2 shares nothing and is not returned.
    try testing.expectEqual(@as(usize, 2), got.len);
    try testing.expectEqual(@as(u32, 0), got[0].id);
    try testing.expectEqual(@as(f32, 12), got[0].score);
    try testing.expectEqual(@as(u32, 1), got[1].id);
    try testing.expectEqual(@as(f32, 3), got[1].score);
    // The scratch is clean for the next query.
    for (sc.scores) |x| try testing.expectEqual(@as(f32, 0), x);
}

test "mutable sparse postings and example queries agree on fractional weights and overlap" {
    var s = try Space.init(testing.allocator, "sp", .none, 3);
    defer s.deinit();
    try setForTest(&s, 0, &.{ 1, 2 }, &.{ 1.31, 2.31 });
    try setForTest(&s, 1, &.{ 1, 2 }, &.{ 1.31, 1.34 });
    try setForTest(&s, 2, &.{3}, &.{1.0});
    var sc = try Space.Scratch.init(testing.allocator, 3);
    defer sc.deinit(testing.allocator);
    var buf: [3]heap.Candidate = undefined;
    var out = heap.TopK.init(&buf, 3);
    try s.search(&.{ 1, 2 }, &.{ 1.31, 2.31 }, null, &sc, &out);
    const got = out.finish();
    try testing.expectEqual(2, got.len);
    const score = dot(s.vectors[0], s.vectors[1]).?;
    try testing.expectApproxEqAbs(@as(f32, 4.8115), score, 0.00001);
    try testing.expectApproxEqAbs(score, got[1].score, 0.00001);
    try testing.expectEqual(null, dot(s.vectors[0], s.vectors[2]));
    try testing.expectEqual(@as(?f32, 0), dot(s.vectors[0], &.{.{ .dim = 1, .value = 0 }}));
}

test "a first vector registers the frequency of every dimension" {
    var s = try Space.init(testing.allocator, "sp", .idf, 4);
    defer s.deinit();
    var dims: [64]u32 = undefined;
    var vals: [64]f32 = undefined;
    for (&dims, &vals, 0..) |*d, *v, i| {
        d.* = @intCast(i * 7);
        v.* = 1.0;
    }
    try setForTest(&s, 0, &dims, &vals);
    try testing.expectEqual(@as(u32, 64), s.dimensions.count());
    for (dims) |d| try testing.expectEqual(@as(u32, 1), s.dimensions.get(d).?.df);
}

test "sparse search drops cancellation without dropping negative scores" {
    var s = try Space.init(testing.allocator, "sp", .none, 3);
    defer s.deinit();
    try setForTest(&s, 0, &.{ 1, 101 }, &.{ 1, -1 });
    try setForTest(&s, 1, &.{1}, &.{-2});
    try setForTest(&s, 2, &.{2}, &.{3});
    var sc = try Space.Scratch.init(testing.allocator, 3);
    defer sc.deinit(testing.allocator);
    var buf: [3]heap.Candidate = undefined;
    var out = heap.TopK.init(&buf, 3);
    try s.search(&.{ 1, 101 }, &.{ 1, 1 }, null, &sc, &out);
    const got = out.finish();
    try testing.expectEqual(1, got.len);
    try testing.expectEqual(1, got[0].id);
    try testing.expectEqual(-2, got[0].score);
}

test "an overwrite retires the old postings, a clear drops the point" {
    var s = try Space.init(testing.allocator, "sp", .none, 4);
    defer s.deinit();
    try setForTest(&s, 0, &.{1}, &.{1.0});
    try testing.expectEqual(@as(usize, 0), s.stale);
    try setForTest(&s, 0, &.{2}, &.{1.0});
    // The old posting is stale, so the search reads the generations again.
    try testing.expectEqual(@as(usize, 1), s.stale);
    var sc = try Space.Scratch.init(testing.allocator, 4);
    defer sc.deinit(testing.allocator);
    var buf: [4]heap.Candidate = undefined;
    var out = heap.TopK.init(&buf, 4);
    try s.search(&.{1}, &.{1.0}, null, &sc, &out);
    try testing.expectEqual(@as(usize, 0), out.finish().len);
    out = heap.TopK.init(&buf, 4);
    try s.search(&.{2}, &.{1.0}, null, &sc, &out);
    try testing.expectEqual(@as(usize, 1), out.finish().len);
    s.clear(0);
    out = heap.TopK.init(&buf, 4);
    try s.search(&.{2}, &.{1.0}, null, &sc, &out);
    try testing.expectEqual(@as(usize, 0), out.finish().len);
    try testing.expectEqual(@as(usize, 0), s.holders);
    try testing.expectEqual(@as(u32, 0), s.dimensions.get(2).?.df);
    try testing.expectEqual(@as(usize, 2), s.stale);
    // The scratch is clean for the next query.
    for (sc.scores) |x| try testing.expectEqual(@as(f32, 0), x);
    for (sc.seen) |w| try testing.expectEqual(@as(u64, 0), w);
}

test "the IDF modifier weighs a rare dimension over a common one, as Qdrant's fancy_idf" {
    try testing.expectApproxEqAbs(@as(f32, @floatCast(@log(@as(f64, (4.0 - 1.0 + 0.5) / 1.5 + 1.0)))), Space.idf(4, 1), 1e-6);
    // A dimension every point holds still weighs more than zero.
    try testing.expect(Space.idf(4, 4) > 0);
    var s = try Space.init(testing.allocator, "sp", .idf, 4);
    defer s.deinit();
    // Dimension 1 on every point, dimension 2 on point 3 only.
    for (0..4) |i| try setForTest(&s, @intCast(i), &.{1}, &.{1.0});
    try setForTest(&s, 3, &.{ 1, 2 }, &.{ 1.0, 1.0 });
    var sc = try Space.Scratch.init(testing.allocator, 4);
    defer sc.deinit(testing.allocator);
    var buf: [4]heap.Candidate = undefined;
    var out = heap.TopK.init(&buf, 4);
    try s.search(&.{ 1, 2 }, &.{ 1.0, 1.0 }, null, &sc, &out);
    const got = out.finish();
    try testing.expectEqual(@as(u32, 3), got[0].id);
    try testing.expectApproxEqAbs(Space.idf(4, 4) + Space.idf(4, 1), got[0].score, 1e-6);
}

test "a filter admits, a duplicate index and unequal lengths are refused" {
    var s = try Space.init(testing.allocator, "sp", .none, 4);
    defer s.deinit();
    try testing.expectError(error.DuplicateIndex, setForTest(&s, 0, &.{ 3, 3 }, &.{ 1.0, 2.0 }));
    try testing.expectError(error.LengthMismatch, setForTest(&s, 0, &.{3}, &.{ 1.0, 2.0 }));
    try testing.expectError(error.NonFinite, setForTest(&s, 0, &.{3}, &.{std.math.nan(f32)}));
    try setForTest(&s, 0, &.{3}, &.{1.0});
    try setForTest(&s, 1, &.{3}, &.{2.0});
    const Odd = struct {
        fn pred(_: *const anyopaque, n: u32) bool {
            return n % 2 == 0;
        }
    };
    var sc = try Space.Scratch.init(testing.allocator, 4);
    defer sc.deinit(testing.allocator);
    var buf: [4]heap.Candidate = undefined;
    var out = heap.TopK.init(&buf, 4);
    try testing.expectError(error.NonFinite, s.search(&.{3}, &.{std.math.nan(f32)}, null, &sc, &out));
    try testing.expectError(error.DuplicateIndex, s.search(&.{ 3, 1, 3 }, &.{ 1, 2, 3 }, null, &sc, &out));
    const ctx: u8 = 0;
    try s.search(&.{3}, &.{1.0}, .{ .pred = Odd.pred, .ctx = @ptrCast(&ctx) }, &sc, &out);
    const got = out.finish();
    try testing.expectEqual(@as(usize, 1), got.len);
    try testing.expectEqual(@as(u32, 0), got[0].id);
}

test "aborting sparse reservations drops only unused dimensions, including on allocation failure" {
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var fa = testing.FailingAllocator.init(testing.allocator, .{});
        var s = try Space.init(fa.allocator(), "s", .idf, 3);
        defer s.deinit();
        try setForTest(&s, 0, &.{1}, &.{2});
        const first = try s.prepare(.{ .indices = &.{ 1, 2 }, .values = &.{ 1, 1 } });
        fa.fail_index = fa.alloc_index + fail_index;
        const second = s.prepare(.{ .indices = &.{ 2, 3, 4 }, .values = &.{ 1, 1, 1 } }) catch |e| {
            try testing.expectEqual(error.OutOfMemory, e);
            try testing.expectEqual(2, s.dimensions.count());
            try testing.expectEqual(1, s.dimensions.get(2).?.rows.pending);
            s.cancel(first);
            try testing.expectEqual(1, s.dimensions.count());
            continue;
        };
        s.cancel(first);
        try testing.expectEqual(1, s.dimensions.get(2).?.rows.pending);
        s.cancel(second);
        try testing.expectEqual(1, s.dimensions.count());
        try testing.expectEqual(1, s.dimensions.get(1).?.df);
        break;
    }
}
