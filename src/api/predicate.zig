//! A request's filter as the predicate a search, scroll or order path
//! evaluates: the per-request state, and when to precompute a selection.
//! Split out of `handlers.zig`.

const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const engine_mod = @import("engine.zig");
const Context = engine_mod.Context;

/// Where a query's predicate keeps its context: the two shapes outlive the
/// call that builds them, so the caller owns the storage.
pub const PredicateState = struct {
    bits: core.payload.BitsCtx,
    eval: core.payload.EvalCtx,
    /// The filter bound to its text and integer index settings.
    bound: core.payload.Filter,
    prefetch: GatedCtx,
    gated: GatedCtx,
};

/// Combine the request predicate with a prefetch exclusion or group round.
const GatedCtx = struct {
    inner: ?index.hnsw.Index.Filter,
    gate: index.hnsw.Index.Filter,

    fn combine(self: *GatedCtx, base: ?Prepared, gate: index.hnsw.Index.Filter, bound: usize) Prepared {
        self.* = .{ .inner = if (base) |b| b.filter else null, .gate = gate };
        return .{ .filter = .{ .pred = pred, .ctx = self }, .selected = null, .bound = bound };
    }

    fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const GatedCtx = @ptrCast(@alignCast(ctx));
        if (self.inner) |f| if (!f.admits(node)) return false;
        return self.gate.admits(node);
    }
};

/// `requestPredicate` for a caller that only asks which points are admitted,
/// not how many an index selected. Inline, so that the searches it feeds
/// compile to the code they had with these lines written out.
pub inline fn requestFilter(ctx: *Context, coll: *core.Collection, filter_opt: *const ?core.payload.Filter, state: *PredicateState) ?index.hnsw.Index.Filter {
    var filter: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, filter_opt, state)) |prepared| filter = prepared.filter;
    return filter;
}

/// Combine the query filter, prefetch exclusions and group round. An
/// additional predicate makes the size of the selection unknown.
pub fn requestPredicate(ctx: *Context, coll: *core.Collection, filter_opt: *const ?core.payload.Filter, state: *PredicateState) ?Prepared {
    var base: ?Prepared = if (filter_opt.*) |*f| preparePredicate(ctx, coll, f, state) else null;
    if (ctx.workspace.prefetch_filter) |gate| base = state.prefetch.combine(base, gate, coll.id_space.count());
    const run = ctx.workspace.group_run orelse return base;
    if (run.round_cands) |cands| {
        // The round's points are listed: those the request's filter admits
        // become the selection, so the planner sees how few they are.
        const ws = &ctx.workspace;
        const bound = coll.id_space.count();
        const kept = &ws.groups.kept;
        kept.clearRetainingCapacity();
        for (cands) |off| {
            if (off >= bound) continue;
            if (base) |b| if (!b.filter.admits(off)) continue;
            kept.appendAssumeCapacity(off);
        }
        const words = (bound + 63) / 64;
        @memset(ws.filter_bits[0..words], 0);
        for (kept.items) |off| ws.filter_bits[off / 64] |= @as(u64, 1) << @intCast(off % 64);
        state.bits = .{ .bits = ws.filter_bits, .bound = bound };
        return .{
            .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits },
            .selected = kept.items.len,
            .bound = bound,
        };
    }
    return state.gated.combine(base, run.filter(), coll.id_space.count());
}

const Prepared = struct {
    filter: index.hnsw.Index.Filter,
    /// Points the index selected, verified; null when no `must` condition
    /// is indexed and the predicate evaluates blobs directly.
    selected: ?usize,
    /// The point count the selection was built against.
    bound: usize,
};

/// Build the admission predicate for `f`: from the index into this worker's
/// bitset when a `must` condition has one, else by direct evaluation.
/// `ensureHnsw` must have run, so `filter_bits` covers the collection.
pub fn preparePredicate(ctx: *Context, coll: *core.Collection, request_filter: *const core.payload.Filter, state: *PredicateState) Prepared {
    const f: *const core.payload.Filter = if (request_filter.needsBinding()) blk: {
        state.bound = request_filter.*;
        coll.payload.bindIndexes(&state.bound);
        break :blk &state.bound;
    } else request_filter;
    const bound = coll.id_space.count();
    std.debug.assert(ctx.workspace.filter_bits.len * 64 >= coll.config.capacity);
    const flat = switch (f.*) {
        .flat => |*flat| flat,
        .tree => return preparedTree(ctx, coll, f, state, bound),
    };
    if (core.payload.select(&coll.payload, flat, ctx.workspace.filter_bits, bound)) |sel| {
        state.bits = .{ .bits = ctx.workspace.filter_bits, .bound = bound };
        return .{
            .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits },
            .selected = sel.count,
            .bound = bound,
        };
    }
    state.eval = .{ .store = &coll.payload, .filter = flat };
    return .{
        .filter = .{ .pred = core.payload.EvalCtx.pred, .ctx = &state.eval },
        .selected = null,
        .bound = bound,
    };
}

/// A compound filter reads no posting list: every point is evaluated.
fn preparedTree(ctx: *Context, coll: *core.Collection, f: *const core.payload.Filter, state: *PredicateState, bound: usize) Prepared {
    const bits = ctx.workspace.filter_bits[0 .. (bound + 63) / 64];
    @memset(bits, 0);
    var selected: usize = 0;
    for (0..bound) |i| {
        if (matchesPoint(coll, f, @intCast(i))) {
            bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
            selected += 1;
        }
    }
    state.bits = .{ .bits = bits, .bound = bound };
    return .{ .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits }, .selected = selected, .bound = bound };
}

/// `f` ready for `matchesPoint`, bound to the collection's indexes.
pub fn bindFilter(coll: *const core.Collection, f: ?core.payload.Filter) ?core.payload.Filter {
    var copy = f orelse return null;
    if (copy.needsBinding()) coll.payload.bindIndexes(&copy);
    return copy;
}

pub fn matchesPoint(coll: *const core.Collection, f: *const core.payload.Filter, off: u32) bool {
    return f.matchesPoint(coll.payload.get(off), .{
        .id = coll.id_space.external(off),
        .columns = coll.extra,
        .offset = off,
        .dense = if (coll.hasDense(off)) coll.config.dense_name else null,
        .sparse = if (coll.hasSparse(off)) coll.config.sparse_name else null,
    });
}
