//! Row-major fp32 vectors under one kernel, scored the way the builder and a
//! search ask: the corpus the build tests and `bench/graphdiff` share.

const std = @import("std");
const dist = @import("../dist/dist.zig");
const heap = @import("../heap.zig");

const Candidate = heap.Candidate;

pub const Flat = struct {
    dim: usize,
    vectors: []const f32,
    kernel: dist.Kernel,
    /// `order[node]` is the vector node `node` holds, or identity when null.
    order: ?[]const u32 = null,

    /// The vector node `node` holds.
    pub fn vectorOf(self: *const Flat, node: u32) u32 {
        return if (self.order) |o| o[node] else node;
    }

    pub fn row(self: *const Flat, node: u32) []const f32 {
        return self.vectorRow(self.vectorOf(node));
    }

    /// The row of a *vector*, whatever node holds it.
    pub fn vectorRow(self: *const Flat, vec: u32) []const f32 {
        return self.vectors[@as(usize, vec) * self.dim ..][0..self.dim];
    }

    /// `Scorer.between` over this corpus, `ctx` a `*const Flat`.
    pub fn between(ctx: *const anyopaque, a: u32, b: u32) f32 {
        const self: *const Flat = @ptrCast(@alignCast(ctx));
        return dist.similarity(self.kernel, self.row(a), self.row(b));
    }

    /// `Scorer.prefetch` over this corpus: a node's first line.
    pub fn prefetch(ctx: *const anyopaque, node: u32) void {
        const self: *const Flat = @ptrCast(@alignCast(ctx));
        @prefetch(self.row(node).ptr, .{ .rw = .read, .locality = 3, .cache = .data });
    }

    /// A query bound to a corpus, which is what `hnsw.Index` scores against.
    ///
    /// The same shape the engine uses: `core.Probe` for a dense collection,
    /// `quantized.Query` for the §6.7 path. The query lives in the context
    /// because only the context knows what form it has to be in.
    pub const Probe = struct {
        flat: *const Flat,
        query: []const f32,

        pub fn score(ctx: *const anyopaque, node: u32) f32 {
            const self: *const Probe = @ptrCast(@alignCast(ctx));
            return dist.similarity(self.flat.kernel, self.query, self.flat.row(node));
        }
    };

    pub fn probe(self: *const Flat, query: []const f32) Probe {
        return .{ .flat = self, .query = query };
    }

    /// The exact top `out.len` of nodes `[0, n)` for `q`, best first in the
    /// §8.7 total order; shorter when `n` is.
    pub fn bruteTop(self: *const Flat, n: usize, q: []const f32, out: []Candidate) []Candidate {
        var top = heap.TopK.init(out, out.len);
        for (0..n) |i| {
            const id: u32 = @intCast(i);
            top.push(.{ .id = id, .score = dist.similarity(self.kernel, q, self.row(id)) });
        }
        return top.finish();
    }
};

test "bruteTop is the best-first head of a full sort" {
    var prng = std.Random.DefaultPrng.init(0xf1a7);
    const rnd = prng.random();
    var v: [64 * 4]f32 = undefined;
    for (&v) |*x| x.* = rnd.floatNorm(f32);
    const flat = Flat{ .dim = 4, .vectors = &v, .kernel = .euclid };
    var all: [64]Candidate = undefined;
    for (&all, 0..) |*c, i| c.* = .{ .id = @intCast(i), .score = dist.similarity(.euclid, v[0..4], flat.row(@intCast(i))) };
    std.mem.sort(Candidate, &all, {}, Candidate.betterFirst);
    var out: [10]Candidate = undefined;
    try std.testing.expectEqualSlices(Candidate, all[0..10], flat.bruteTop(64, v[0..4], &out));
    try std.testing.expectEqual(@as(u32, 0), flat.bruteTop(64, v[0..4], &out)[0].id);
}
