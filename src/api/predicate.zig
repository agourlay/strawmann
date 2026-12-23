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
        return .{
            .filter = .{ .pred = pred, .ctx = self },
            .selected = if (base) |b| switch (b.selected) {
                .exact, .at_most => |n| .{ .at_most = n },
                .unknown => .unknown,
            } else .unknown,
            .bound = bound,
        };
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
/// additional predicate makes the size of the selection an upper bound.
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
            .selected = .{ .exact = kept.items.len },
            .bound = bound,
        };
    }
    return state.gated.combine(base, run.filter(), coll.id_space.count());
}

/// What is known of how many points a predicate admits.
const Selected = union(enum) {
    /// They are the workspace's `filter_bits`, this many.
    exact: usize,
    /// They are among the workspace's `filter_bits`, this many: a gate the
    /// bits do not know narrows them (`GatedCtx`).
    at_most: usize,
    /// No `must` condition is indexed and the predicate reads the blobs.
    unknown,
};

const Prepared = struct {
    filter: index.hnsw.Index.Filter,
    selected: Selected,
    /// The point count the selection was built against.
    bound: usize,
};

/// Make `filter_bits` what `prepared` admits, when its bits are an upper bound.
pub fn narrow(ctx: *Context, prepared: Prepared) void {
    if (prepared.selected != .at_most) return;
    for (ctx.workspace.filter_bits[0 .. (prepared.bound + 63) / 64], 0..) |*word, wi| {
        var m = word.*;
        while (m != 0) : (m &= m - 1) {
            const bit = @ctz(m);
            if (!prepared.filter.admits(@intCast(wi * 64 + bit))) word.* &= ~(@as(u64, 1) << @intCast(bit));
        }
    }
}

/// Build the admission predicate for `f`: from the index into this worker's
/// bitset when a `must` condition has one, else by direct evaluation.
/// `ensureHnsw` must have run, so `filter_bits` covers the collection.
///
/// A row deleted before its payload is read here is left out. Its payload
/// stays stored, and an upsert may revive the row with another before the
/// search visits it: the visit reads the tombstone then, not this payload.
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
    const dead = coll.deleted.snapshot(bound, ctx.workspace.dead_bits);
    if (core.payload.select(&coll.payload, flat, ctx.workspace.filter_bits, bound)) |sel| {
        var count = sel.count;
        if (dead) |words| for (ctx.workspace.filter_bits[0..words.len], words) |*w, d| {
            count -= @popCount(w.* & d);
            w.* &= ~d;
        };
        state.bits = .{ .bits = ctx.workspace.filter_bits, .bound = bound };
        return .{
            .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits },
            .selected = .{ .exact = count },
            .bound = bound,
        };
    }
    state.eval = .{ .store = &coll.payload, .filter = flat };
    return .{
        .filter = .{ .pred = core.payload.EvalCtx.pred, .ctx = &state.eval },
        .selected = .unknown,
        .bound = bound,
    };
}

/// A compound filter reads no posting list: every point is evaluated.
fn preparedTree(ctx: *Context, coll: *core.Collection, f: *const core.payload.Filter, state: *PredicateState, bound: usize) Prepared {
    const bits = ctx.workspace.filter_bits[0 .. (bound + 63) / 64];
    @memset(bits, 0);
    var selected: usize = 0;
    for (0..bound) |i| {
        if (!coll.deleted.isSet(i) and matchesPoint(coll, f, @intCast(i))) {
            bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
            selected += 1;
        }
    }
    state.bits = .{ .bits = bits, .bound = bound };
    return .{ .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits }, .selected = .{ .exact = selected }, .bound = bound };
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

const testing = std.testing;

test "a row deleted before its payload is read stays left out when an upsert revives it" {
    const pt = @import("../core/payload_testing.zig");
    var e = engine_mod.Engine.init(testing.allocator);
    defer e.deinit();
    const coll = (try e.createOrFind("c", .{ .dim = 2, .metric = .dot, .capacity = 64 }, .{})).coll;
    var ctx = Context{ .engine = &e, .workspace = try engine_mod.Workspace.init(testing.allocator, 2) };
    defer ctx.workspace.deinit(testing.allocator);
    try ctx.workspace.ensureHnsw(testing.allocator, 64);
    try coll.createPayloadIndex("k", .keyword);

    // `k` = "red", as a flat filter and nested in a group.
    const red = "\x12\x0c\x0a\x0a\x0a\x01k\x12\x05\x0a\x03red";
    var buf: [64]u8 = undefined;
    for ([_][]const u8{ red, "\x12\x10\x22\x0e" ++ red }) |bytes| {
        const filter = try @import("../proto/filter.zig").decodeFilter(bytes);
        var v = [_]f32{ 1, 0 };
        for (1..3) |id| _ = try coll.upsertWithPayload(.{ .num = id }, &v, try pt.oneEntry(&buf, "k", .{ .s = "red" }), 3);
        const off = coll.liveOffset(.{ .num = 1 }).?;
        try testing.expect(coll.delete(.{ .num = 1 }));
        // SAFETY: `preparePredicate` fills what the filter it returns uses.
        var state: PredicateState = undefined;
        const prepared = preparePredicate(&ctx, coll, &filter, &state);
        try testing.expectEqual(Selected{ .exact = 1 }, prepared.selected);
        // Back in its row, and blue: its old payload must not admit it.
        try testing.expectEqual(off, try coll.upsertWithPayload(.{ .num = 1 }, &v, try pt.oneEntry(&buf, "k", .{ .s = "blue" }), 3));
        try testing.expect(!prepared.filter.admits(off));
        try testing.expect(prepared.filter.admits(coll.liveOffset(.{ .num = 2 }).?));
    }
}

test "narrow leaves the bits the gate admits, of a count that is an upper bound" {
    var e = engine_mod.Engine.init(testing.allocator);
    defer e.deinit();
    var ctx = Context{ .engine = &e, .workspace = try engine_mod.Workspace.init(testing.allocator, 2) };
    defer ctx.workspace.deinit(testing.allocator);
    try ctx.workspace.ensureHnsw(testing.allocator, 128);
    const bits = ctx.workspace.filter_bits;
    @memset(bits, 0);
    for ([_]u32{ 1, 2, 65, 66 }) |i| bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
    const Even = struct {
        fn pred(_: *const anyopaque, node: u32) bool {
            return node % 2 == 0;
        }
    };
    const base_ctx = core.payload.BitsCtx{ .bits = bits[0..2], .bound = 128 };
    const base = Prepared{ .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &base_ctx }, .selected = .{ .exact = 4 }, .bound = 128 };
    // SAFETY: `combine` writes it.
    var gated: GatedCtx = undefined;
    const both = gated.combine(base, .{ .pred = Even.pred, .ctx = &ctx }, 128);
    try testing.expectEqual(Selected{ .at_most = 4 }, both.selected);
    narrow(&ctx, both);
    try testing.expectEqualSlices(u64, &.{ 1 << 2, 1 << 2 }, bits[0..2]);
}
