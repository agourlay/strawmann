//! `sample: random`, over the collection or over prefetch stages.

const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const predicate_mod = @import("predicate.zig");
const PredicateState = predicate_mod.PredicateState;
const requestFilter = predicate_mod.requestFilter;
const reply_mod = @import("reply.zig");
const Searched = reply_mod.Searched;
const refuse = reply_mod.refuse;
const Context = @import("engine.zig").Context;

/// Qdrant's `sample: random` (`scroll_randomly`): up to `limit + offset`
/// random live points the filter admits, each scored 1, uniformly
/// (`core.scroll.sampleRandom`). Qdrant applies no `score_threshold` to it.
pub fn sampleSearchOne(ctx: *Context, coll: *core.Collection, filter_opt: ?core.payload.Filter, want: usize) Searched {
    const ws = &ctx.workspace;
    ws.ensureSample(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    // SAFETY: `requestFilter` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    const pred = requestFilter(ctx, coll, &filter_opt, &pred_state);
    const picks = core.scroll.sampleRandom(coll, ws.sample_prng.random(), pred, ws.sample_seen, ws.sample_out[0..want]);
    for (picks, ws.results[0..picks.len]) |off, *c| c.* = .{ .id = off, .score = 1 };
    return .{ .ok = ws.results[0..picks.len] };
}

/// `sample: random` over prefetch stages: Qdrant samples the points the
/// stages returned (a scroll filtered to their ids), each once, scored 1.
pub fn sampleOverHits(ctx: *Context, stage_hits: Searched, want: usize) Searched {
    const ws = &ctx.workspace;
    ws.ensureSample(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const all = switch (stage_hits) {
        .ok => |h| h,
        .refused => |r| return .{ .refused = r },
    };
    const distinct = all.len;
    // A partial Fisher-Yates shuffle: the first `n` are a uniform sample.
    const rng = ws.sample_prng.random();
    const n = @min(want, distinct);
    for (0..n) |i| {
        const j = i + rng.uintLessThan(usize, distinct - i);
        std.mem.swap(index.Candidate, &all[i], &all[j]);
        ws.results[i] = .{ .id = all[i].id, .score = 1 };
    }
    return .{ .ok = ws.results[0..n] };
}
