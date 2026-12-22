//! What a query's prefetch stages returned, and the fusions that merge it:
//! RRF and DBSF. Running the stages is `search.zig`'s.

const std = @import("std");
const index = @import("../index/index.zig");
const msg = @import("../proto/messages.zig");
const reply_mod = @import("reply.zig");
const QueryFailure = reply_mod.QueryFailure;
const Searched = reply_mod.Searched;
const Context = @import("engine.zig").Context;

/// Qdrant's `DEFAULT_RRF_K` (`reciprocal_rank_fusion.rs` at dev 4f4580b8c):
/// 2, not the literature's 60.
const default_rrf_k = 2;

/// RRF's score for rank `pos` (from 0) of a stage weighted `weight`:
/// Qdrant's `position_score`, in f32 as Qdrant computes it.
fn rrfPositionScore(pos: usize, k: u32, weight: f32) f32 {
    if (weight <= 0) return 0;
    return 1.0 / (@as(f32, @floatFromInt(pos + 1)) / weight + @as(f32, @floatFromInt(k)) - 1.0);
}

/// DBSF's normalisation of one stage's scores, in place: Qdrant's
/// `distr_norm` (`score_fusion.rs`). The sample mean and variance by
/// Welford's method, then `(s - min) / (max - min)` over mean ± 3σ; one
/// point, or no spread, scores 0.5.
pub fn dbsfNormalise(c: []index.Candidate) void {
    if (c.len == 0) return;
    if (c.len == 1) {
        c[0].score = 0.5;
        return;
    }
    var mean: f32 = 0;
    var aggregate: f32 = 0;
    for (c, 1..) |x, k| {
        const old_delta = x.score - mean;
        mean += old_delta / @as(f32, @floatFromInt(k));
        aggregate += old_delta * (x.score - mean);
    }
    const sd = @sqrt(aggregate / @as(f32, @floatFromInt(c.len - 1)));
    const lo = mean - 3.0 * sd;
    const hi = mean + 3.0 * sd;
    for (c) |*x| x.score = if (lo == hi) 0.5 else (x.score - lo) / (hi - lo);
}

threadlocal var weights_detail: [96]u8 = undefined;

/// Why `fusion` cannot merge `n` prefetch stages, or null.
pub fn checkFusion(fusion: *const msg.Fusion, n: usize) ?QueryFailure {
    if (fusion.kind == .rrf and fusion.k == 0) return .{ .status = .invalid_argument, .message = "RRF `k` must be at least 1" };
    // Qdrant's `validate_weights_len` (lib/shard/src/query/validation.rs at
    // dee95af44), for either fusion: one weight per prefetch, or none.
    const w = fusion.weightsSlice() orelse return null;
    if (w.len == n) return null;
    const method = switch (fusion.kind) {
        .rrf => "RRF",
        .dbsf => "DBSF",
    };
    return .{
        .status = .invalid_argument,
        .message = std.fmt.bufPrint(&weights_detail, "{s} weights length ({d}) does not match number of prefetches ({d})", .{ method, w.len, n }) catch "fusion weights do not match the prefetches",
    };
}

/// The best `want` points of `stages`, their scores rewritten in place by
/// the fusion's rule and summed per point.
pub fn fuse(ctx: *Context, fusion: *const msg.Fusion, stages: *const Stages, want: usize) Searched {
    for (0..stages.len) |i| {
        const ranked = stages.slice(i);
        // `checkFusion`: one weight per stage, or none and every stage 1.
        const weight: f32 = if (fusion.weightsSlice()) |w| w[i] else 1.0;
        switch (fusion.kind) {
            .rrf => for (ranked, 0..) |*c, pos| {
                c.score = rrfPositionScore(pos, fusion.k orelse default_rrf_k, weight);
            },
            .dbsf => {
                dbsfNormalise(ranked);
                for (ranked) |*c| c.score *= weight;
            },
        }
    }
    // Summed per point: sorted by id, each run one point.
    const all = stages.hits;
    sortById(all);
    var top = index.TopK.init(ctx.workspace.results, want);
    var i: usize = 0;
    while (i < all.len) {
        var sum = all[i];
        var j = i + 1;
        while (j < all.len and all[j].id == sum.id) : (j += 1) sum.score += all[j].score;
        top.push(sum);
        i = j;
    }
    return .{ .ok = top.finish() };
}

/// What a query's prefetch stages returned, one ranking after the other.
pub const Stages = struct {
    hits: []index.Candidate,
    len: usize,
    starts: [msg.max_prefetch + 1]usize = @splat(0),

    fn slice(self: *const Stages, i: usize) []index.Candidate {
        return self.hits[self.starts[i]..self.starts[i + 1]];
    }

    /// Every point the stages returned, once each, sorted by id, in place.
    pub fn distinct(self: *const Stages) []index.Candidate {
        const all = self.hits;
        sortById(all);
        var n: usize = 0;
        for (all, 0..) |c, i| {
            if (i > 0 and c.id == all[i - 1].id) continue;
            all[n] = c;
            n += 1;
        }
        return all[0..n];
    }
};

pub const CandidateSet = struct {
    hits: []const index.Candidate,
    pub fn admits(ptr: *const anyopaque, id: u32) bool {
        const self: *const CandidateSet = @ptrCast(@alignCast(ptr));
        var lo: usize = 0;
        var hi = self.hits.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.hits[mid].id < id) lo = mid + 1 else hi = mid;
        }
        return lo < self.hits.len and self.hits[lo].id == id;
    }
};

fn sortById(c: []index.Candidate) void {
    std.mem.sort(index.Candidate, c, {}, struct {
        fn lt(_: void, a: index.Candidate, b: index.Candidate) bool {
            return a.id < b.id;
        }
    }.lt);
}
