//! `order_by`: Qdrant's scroll by a payload field, as a Scroll's page
//! (`scroll.zig`), a query of its own, or the order over a query's prefetch
//! stages (`search.zig`). The plan for a key, the rows in its order under a
//! filter, and the hits a query answers with.

const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const msg = @import("../proto/messages.zig");
const engine_mod = @import("engine.zig");
const reply_mod = @import("reply.zig");
const predicate_mod = @import("predicate.zig");
const Context = engine_mod.Context;
const QueryFailure = reply_mod.QueryFailure;
const Refusable = reply_mod.Refusable;
const Searched = reply_mod.Searched;
const PredicateState = predicate_mod.PredicateState;
const pathFailure = reply_mod.pathFailure;
const refuse = reply_mod.refuse;
const requestPredicate = predicate_mod.requestPredicate;

pub fn isOrderQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .order_by else false;
}

/// `order_by` over prefetch stages: Qdrant orders the points the stages
/// returned (a scroll by field filtered to their ids), `stage_hits` here.
pub fn orderOverHits(ctx: *Context, coll: *core.Collection, ob: msg.OrderBy, stage_hits: Searched, want: usize) Searched {
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const plan = switch (orderPlan(coll, ob, &steps)) {
        .ok => |p| p,
        .refused => |f| return .{ .refused = f },
    };
    const ws = &ctx.workspace;
    ws.ensureOrder(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const all = switch (stage_hits) {
        .ok => |h| h,
        .refused => |r| return .{ .refused = r },
    };
    ws.order.reset();
    for (all) |c| {
        core.order.collect(coll, &ws.order, ctx.engine.alloc, &plan.order, plan.kind, null, c.id) catch
            return refuse(.internal, "workspace allocation failed");
    }
    return orderHits(ctx, core.order.finish(coll, &ws.order, &plan.order, want));
}

/// The order values `encodeOne` writes beside `results`: an `order_by`
/// query's, from this worker's last search, else none.
pub fn orderValuesOf(ctx: *const Context, q: msg.QueryPoints, results: []const index.Candidate) []const core.payload.OrderValue {
    return if (isOrderQuery(q)) ctx.workspace.order_values[0..results.len] else &.{};
}

/// What an `order_by` orders: its key's path, and what the index there
/// holds.
pub const OrderPlan = struct { order: core.order.Order, kind: core.order.Kind };

threadlocal var order_detail: [400]u8 = undefined;

/// The plan for `ob`, its path's steps written to `steps`, or Qdrant's
/// refusal: a key that is not a path, or one with no index that orders
/// (`MissingRangeIndexForOrderBy`, a bad request).
pub fn orderPlan(coll: *const core.Collection, ob: msg.OrderBy, steps: *[core.payload.max_path_steps]core.payload.PathStep) Refusable(OrderPlan) {
    const path = core.payload.parsePath(ob.key, steps) catch |e| return .{ .refused = pathFailure(e, ob.key, "an order_by path of more than 32 steps") };
    const order: core.order.Order = .{
        .first = path.first,
        .steps = steps[0..path.steps],
        .dir = if (ob.desc) .desc else .asc,
        .start = ob.start,
    };
    const kind = coll.payload.orderKind(order.first, order.steps) orelse {
        const shown = ob.key[0..@min(ob.key.len, 120)];
        const message = std.fmt.bufPrint(&order_detail, "No range index for `order_by` key: `{s}`. Please create one to use `order_by`. Check https://qdrant.tech/documentation/concepts/indexing/#payload-index to see which payload schemas support Range conditions", .{shown}) catch "No range index for `order_by` key";
        return .{ .refused = .{ .status = .invalid_argument, .message = message } };
    };
    return .{ .ok = .{ .order = order, .kind = kind } };
}

/// The first `want` rows of `plan` among the points `filter_opt` admits, by
/// Qdrant's choice between its two plans (`read_ordered_filtered`): a
/// filter its index selects is read point by point and sorted when
/// streaming the order would check more points than it holds
/// (`should_pre_filter`); anything else streams. `ensureHnsw` must have run.
pub fn orderedRows(ctx: *Context, coll: *core.Collection, plan: *const OrderPlan, filter_opt: *const ?core.payload.Filter, want: usize) Refusable([]const core.order.Row) {
    const ws = &ctx.workspace;
    const oom: QueryFailure = .{ .status = .internal, .message = "workspace allocation failed" };
    // SAFETY: `requestPredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    const prepared = requestPredicate(ctx, coll, filter_opt, &pred_state);
    if (prepared) |p| if (p.selected == .exact and preFilterOrder(p.selected.exact, coll.id_space.count(), want)) {
        ws.order.reset();
        const bits = ws.filter_bits;
        for (bits[0 .. (p.bound + 63) / 64], 0..) |word, wi| {
            var m = word;
            while (m != 0) : (m &= m - 1) {
                const off: u32 = @intCast(wi * 64 + @ctz(m));
                if (off >= p.bound) break;
                core.order.collect(coll, &ws.order, ctx.engine.alloc, &plan.order, plan.kind, null, off) catch return .{ .refused = oom };
            }
        }
        return .{ .ok = core.order.finish(coll, &ws.order, &plan.order, want) };
    };
    const filter: ?index.hnsw.Index.Filter = if (prepared) |p| p.filter else null;
    const rows = core.order.byIndex(coll, &ws.order, ctx.engine.alloc, &plan.order, filter, want) catch |e| return .{
        .refused = switch (e) {
            error.OutOfMemory => oom,
            // An index dropped since `orderPlan` looked.
            error.NoIndex => .{ .status = .invalid_argument, .message = "No range index for `order_by` key" },
        },
    };
    return .{ .ok = rows };
}

/// Qdrant's `should_pre_filter`: reading the `selected` points beats
/// streaming when the stream would check more points than that to find
/// `want` of them.
fn preFilterOrder(selected: usize, points: usize, want: usize) bool {
    const p = (@as(f64, @floatFromInt(selected)) + 1.0) / (@as(f64, @floatFromInt(points)) + 1.0);
    return @as(f64, @floatFromInt(want)) / p > @as(f64, @floatFromInt(selected));
}

/// An `order_by` query (Qdrant's `query_scroll` by field): the first `want`
/// rows, each scored 1, their order values beside them.
pub fn orderSearchOne(ctx: *Context, coll: *core.Collection, ob: msg.OrderBy, filter_opt: ?core.payload.Filter, want: usize) Searched {
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const plan = switch (orderPlan(coll, ob, &steps)) {
        .ok => |p| p,
        .refused => |f| return .{ .refused = f },
    };
    ctx.workspace.ensureOrder(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const rows = switch (orderedRows(ctx, coll, &plan, &filter_opt, want)) {
        .ok => |r| r,
        .refused => |f| return .{ .refused = f },
    };
    return orderHits(ctx, rows);
}

fn orderHits(ctx: *Context, rows: []const core.order.Row) Searched {
    const ws = &ctx.workspace;
    for (rows, ws.results[0..rows.len], ws.order_values[0..rows.len]) |row, *c, *v| {
        c.* = .{ .id = row.off, .score = 1 };
        v.* = row.value;
    }
    return .{ .ok = ws.results[0..rows.len] };
}
