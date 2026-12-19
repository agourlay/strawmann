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
    /// The request's filter with its full-text matches bound to their
    /// fields' tokenizers (`Store.bindText`), when it has any.
    bound: core.payload.Filter,
    gated: GatedCtx,
};

/// The request's predicate ANDed with a group query's round filter
/// (`core.groups.Run.admits`), which `PredicateState.gated` holds while a
/// `QueryGroups` runs.
const GatedCtx = struct {
    inner: ?index.hnsw.Index.Filter,
    gate: index.hnsw.Index.Filter,

    fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const GatedCtx = @ptrCast(@alignCast(ctx));
        if (self.inner) |f| if (!f.admits(node)) return false;
        return self.gate.admits(node);
    }
};

/// The predicate a query's search takes: its filter's, and a group round's
/// when one is running. Null for neither. Gated, the selection is unknown,
/// so the planner evaluates rather than scans a bitset.
pub fn requestPredicate(ctx: *Context, coll: *core.Collection, filter_opt: *const ?core.payload.Filter, state: *PredicateState) ?Prepared {
    const base: ?Prepared = if (filter_opt.*) |*f| preparePredicate(ctx, coll, f, state) else null;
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
    state.gated = .{ .inner = if (base) |b| b.filter else null, .gate = run.filter() };
    return .{
        .filter = .{ .pred = GatedCtx.pred, .ctx = &state.gated },
        .selected = null,
        .bound = coll.id_space.count(),
    };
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
    const f: *const core.payload.Filter = if (request_filter.hasText()) blk: {
        state.bound = request_filter.*;
        coll.payload.bindText(&state.bound);
        break :blk &state.bound;
    } else request_filter;
    const bound = coll.id_space.count();
    std.debug.assert(ctx.workspace.filter_bits.len * 64 >= coll.config.capacity);
    if (f.node_count != 0) {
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
    if (coll.payload.select(f, ctx.workspace.filter_bits, bound)) |sel| {
        state.bits = .{ .bits = ctx.workspace.filter_bits, .bound = bound };
        return .{
            .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits },
            .selected = sel.count,
            .bound = bound,
        };
    }
    state.eval = .{ .store = &coll.payload, .filter = f };
    return .{
        .filter = .{ .pred = core.payload.EvalCtx.pred, .ctx = &state.eval },
        .selected = null,
        .bound = bound,
    };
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
