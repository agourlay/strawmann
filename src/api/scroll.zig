//! `qdrant.Points/Scroll`, and the order_by paths a scroll and a query share.
//! Split out of `handlers.zig`.

const std = @import("std");
const proto = @import("../proto/proto.zig");
const net = @import("../net/net.zig");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const wire = proto.wire;
const msg = proto.messages;
const server = net.server;
const engine_mod = @import("engine.zig");
const reply_mod = @import("reply.zig");
const Workspace = engine_mod.Workspace;
const Context = engine_mod.Context;
const QueryFailure = reply_mod.QueryFailure;
const err = reply_mod.err;
const notFound = reply_mod.notFound;
const ok = reply_mod.ok;
const decodeErr = reply_mod.decodeErr;
const predicate_mod = @import("predicate.zig");
const workspace_mod = @import("workspace.zig");
const points_mod = @import("points.zig");
const PredicateState = predicate_mod.PredicateState;
const Searched = reply_mod.Searched;
const max_limit_text = workspace_mod.max_limit_text;
const pathFailure = reply_mod.pathFailure;
const preparePredicate = predicate_mod.preparePredicate;
const refuse = reply_mod.refuse;
const requestPredicate = predicate_mod.requestPredicate;
const toExternalId = points_mod.toExternalId;
const toPointId = points_mod.toPointId;

// =========================================================================
// qdrant.Points/Scroll
// =========================================================================

/// §2: `/qdrant.Points/Scroll`, `--scroll`, and UUID pre-fetch for
/// `--uuid-query`. §12 puts it in the phase-2 proto set; W13 is the workload.
///
/// Paging is by point id, which is a different traversal from anything else in
/// the engine: no vector is touched at all. That makes it the one workload that
/// exercises storage and the id map without the distance kernel in the way.
pub fn scroll(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const sp = msg.ScrollPoints.decode(&r) catch |e| return decodeErr(req, e);

    const held = ctx.engine.acquire(sp.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    // Everything we do not store is refused rather than ignored. Returning a
    // page with the vectors field simply absent would read as "these points
    // have no vectors", which is a different and wrong answer.
    if (sp.with_vectors) return err(req, .unimplemented, "vector retrieval in results (phase 2)");
    if (sp.has_shard_key) return err(req, .unimplemented, "sharding (§1 non-goal)");
    if (sp.order_by) |ob| return scrollOrdered(ctx, req, coll, sp, ob, out);

    const start: ?core.ExternalId = if (sp.offset) |o| toExternalId(o) orelse
        return err(req, .invalid_argument, "malformed point id in offset") else null;

    // A filtered scroll admits the points the filter does, in id order, the
    // same predicate a filtered query uses (`preparePredicate`).
    const filter_opt = sp.filter() catch |e| return decodeErr(req, e);
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (filter_opt) |*f| {
        ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
            return err(req, .internal, "workspace allocation failed");
        pred = preparePredicate(ctx, coll, f, &pred_state).filter;
    }

    // The page is bounded by the per-worker scratch, and a larger `limit` is
    // refused as QueryBatch refuses one: clamping it would answer a short
    // page with a cursor, which a client reads as "fewer than you asked
    // for, more to come" rather than as a refusal.
    if (sp.limit > ctx.workspace.scroll_ids.len)
        return err(req, .invalid_argument, "limit exceeds this server's maximum of " ++ max_limit_text);
    const page = core.scroll.scrollFiltered(coll, start, pred, ctx.workspace.scroll_ids[0..sp.limit]) catch
        return err(req, .internal, "scroll failed");

    var w = wire.Writer.init(out.available());
    var uuid_buf: [36]u8 = undefined;
    if (page.next) |n| {
        const nested = w.beginNested(1, 2) catch return err(req, .internal, "response buffer overflow");
        toPointId(n, &uuid_buf).encode(&w) catch return err(req, .internal, "response buffer overflow");
        w.endNested(nested) catch return err(req, .internal, "response buffer overflow");
    }
    for (page.ids) |id| {
        const blob: []const u8 = if (sp.with_payload) coll.payload.get(coll.id_space.lookup(id).?) else &.{};
        if (writeRetrievedPoint(req, &w, .{ .id = toPointId(id, &uuid_buf), .payload = blob })) |refused| return refused;
    }
    // `time` is field 3 here, not the 2 every other response in §12 uses, and
    // the worker appends it after the handler returns.
    var completion = ok(req, out.commit(w.pos));
    completion.time_field = 3;
    return completion;
}

/// One scroll page row, `ScrollResponse.result = 2`, or why it was not
/// written. Payloads are unbounded where ids are not: a page that would not
/// fit is refused by name rather than failing mid-encode.
fn writeRetrievedPoint(req: *const server.Request, w: *wire.Writer, p: msg.RetrievedPoint) ?server.Completion {
    const need = 64 + @as(usize, if (p.order_value != null) msg.order_value_max else 0) + msg.payloadEncodedBound(p.payload);
    if (w.buf.len - w.pos < need) return err(req, .resource_exhausted, "Scroll page with payloads would exceed the response buffer; lower limit, or raise the server's response_buffer");
    const nested = w.beginNested(2, if (p.payload.len > 8000) 3 else 2) catch return err(req, .internal, "response buffer overflow");
    p.encode(w) catch return err(req, .internal, "response buffer overflow");
    w.endNested(nested) catch return err(req, .internal, "response buffer overflow");
    return null;
}

/// A scroll page by `order_by`: the rows `orderedRows` answers, each with
/// its order value, and no next page (Qdrant pages an order by its
/// `start_from` and a filter instead).
fn scrollOrdered(ctx: *Context, req: *const server.Request, coll: *core.Collection, sp: msg.ScrollPoints, ob: msg.OrderBy, out: *server.ResponseBuf) server.Completion {
    // Qdrant's check comes first (`LocalShard::scroll_by`).
    if (sp.offset != null) return err(req, .invalid_argument, "Cannot use an `offset` when using `order_by`. The alternative for paging is to use `order_by.start_from` and a filter to exclude the IDs that you've already seen for the `order_by.start_from` value");
    if (sp.limit > Workspace.max_limit)
        return err(req, .invalid_argument, "limit exceeds this server's maximum of " ++ max_limit_text);
    const filter_opt = sp.filter() catch |e| return decodeErr(req, e);
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const plan = switch (orderPlan(coll, ob, &steps)) {
        .plan => |p| p,
        .refused => |f| return err(req, f.status, f.message),
    };
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");
    const rows = switch (orderedRows(ctx, coll, &plan, &filter_opt, sp.limit)) {
        .rows => |r| r,
        .refused => |f| return err(req, f.status, f.message),
    };
    var w = wire.Writer.init(out.available());
    var uuid_buf: [36]u8 = undefined;
    for (rows) |row| {
        const blob: []const u8 = if (sp.with_payload) coll.payload.get(row.off) else &.{};
        if (writeRetrievedPoint(req, &w, .{ .id = toPointId(coll.id_space.external(row.off), &uuid_buf), .payload = blob, .order_value = row.value })) |refused| return refused;
    }
    var completion = ok(req, out.commit(w.pos));
    completion.time_field = 3;
    return completion;
}

/// What an `order_by` orders: its key's path, and what the index there
/// holds.
const OrderPlan = struct { order: core.order.Order, kind: core.order.Kind };

threadlocal var order_detail: [400]u8 = undefined;

/// The plan for `ob`, its path's steps written to `steps`, or Qdrant's
/// refusal: a key that is not a path, or one with no index that orders
/// (`MissingRangeIndexForOrderBy`, a bad request).
pub fn orderPlan(coll: *const core.Collection, ob: msg.OrderBy, steps: *[core.payload.max_path_steps]core.payload.PathStep) union(enum) { plan: OrderPlan, refused: QueryFailure } {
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
    return .{ .plan = .{ .order = order, .kind = kind } };
}

/// The first `want` rows of `plan` among the points `filter_opt` admits, by
/// Qdrant's choice between its two plans (`read_ordered_filtered`): a
/// filter its index selects is read point by point and sorted when
/// streaming the order would check more points than it holds
/// (`should_pre_filter`); anything else streams. `ensureHnsw` must have run.
fn orderedRows(ctx: *Context, coll: *core.Collection, plan: *const OrderPlan, filter_opt: *const ?core.payload.Filter, want: usize) union(enum) { rows: []const core.order.Row, refused: QueryFailure } {
    const ws = &ctx.workspace;
    const oom: QueryFailure = .{ .status = .internal, .message = "workspace allocation failed" };
    // SAFETY: `requestPredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    const prepared = requestPredicate(ctx, coll, filter_opt, &pred_state);
    if (prepared) |p| if (p.selected) |sel| if (preFilterOrder(sel, coll.id_space.count(), want)) {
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
        return .{ .rows = core.order.finish(coll, &ws.order, &plan.order, want) };
    };
    const filter: ?index.hnsw.Index.Filter = if (prepared) |p| p.filter else null;
    const rows = core.order.byIndex(coll, &ws.order, ctx.engine.alloc, &plan.order, filter, want) catch |e| return .{
        .refused = switch (e) {
            error.OutOfMemory => oom,
            // An index dropped since `orderPlan` looked.
            error.NoIndex => .{ .status = .invalid_argument, .message = "No range index for `order_by` key" },
        },
    };
    return .{ .rows = rows };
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
        .plan => |p| p,
        .refused => |f| return .{ .refused = f },
    };
    ctx.workspace.ensureOrder(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const rows = switch (orderedRows(ctx, coll, &plan, &filter_opt, want)) {
        .rows => |r| r,
        .refused => |f| return .{ .refused = f },
    };
    return orderHits(ctx, rows);
}

pub fn orderHits(ctx: *Context, rows: []const core.order.Row) Searched {
    const ws = &ctx.workspace;
    for (rows, ws.results[0..rows.len], ws.order_values[0..rows.len]) |row, *c, *v| {
        c.* = .{ .id = row.off, .score = 1 };
        v.* = row.value;
    }
    return .{ .hits = ws.results[0..rows.len] };
}
