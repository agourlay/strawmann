//! `qdrant.Points/Scroll`, and the order_by paths a scroll and a query share.
//! Split out of `handlers.zig`.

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
const err = reply_mod.err;
const notFound = reply_mod.notFound;
const ok = reply_mod.ok;
const decodeErr = reply_mod.decodeErr;
const predicate_mod = @import("predicate.zig");
const workspace_mod = @import("workspace.zig");
const points_mod = @import("points.zig");
const PredicateState = predicate_mod.PredicateState;
const order = @import("order.zig");
const max_limit_text = workspace_mod.max_limit_text;
const preparePredicate = predicate_mod.preparePredicate;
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
    if (coll.exceedsQueryLimit(sp.limit)) return err(req, .invalid_argument, "limit exceeds strict_mode_config.max_query_limit");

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
    // The same bound and words as an ordered page's, `Workspace.max_limit`,
    // which `scroll_ids` is sized to.
    if (sp.limit > Workspace.max_limit)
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
    if (reply_mod.queryExpired(req, sp.timeout)) |failure| return failure;
    var completion = ok(req, out.commit(w.pos));
    completion.result.success.time_field = 3;
    return completion;
}

/// One scroll page row, `ScrollResponse.result = 2`, or why it was not
/// written. Payloads are unbounded where ids are not: a page that would not
/// fit is refused by name rather than failing mid-encode.
fn writeRetrievedPoint(req: *const server.Request, w: *wire.Writer, p: msg.RetrievedPoint) ?server.Completion {
    const need = 64 + @as(usize, if (p.order_value != null) msg.order_value_max else 0) + msg.payloadEncodedBound(p.payload);
    if (w.buf.len - w.pos < need) return err(req, .resource_exhausted, "Scroll page with payloads would exceed the response buffer; lower limit or omit payloads");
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
    const plan = switch (order.orderPlan(coll, ob, &steps)) {
        .ok => |p| p,
        .refused => |f| return err(req, f.status, f.message),
    };
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");
    const rows = switch (order.orderedRows(ctx, coll, &plan, &filter_opt, sp.limit)) {
        .ok => |r| r,
        .refused => |f| return err(req, f.status, f.message),
    };
    var w = wire.Writer.init(out.available());
    var uuid_buf: [36]u8 = undefined;
    for (rows) |row| {
        const blob: []const u8 = if (sp.with_payload) coll.payload.get(row.off) else &.{};
        if (writeRetrievedPoint(req, &w, .{ .id = toPointId(coll.id_space.external(row.off), &uuid_buf), .payload = blob, .order_value = row.value })) |refused| return refused;
    }
    if (reply_mod.queryExpired(req, sp.timeout)) |failure| return failure;
    var completion = ok(req, out.commit(w.pos));
    completion.result.success.time_field = 3;
    return completion;
}
