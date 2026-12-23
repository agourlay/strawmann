//! `qdrant.Points/Scroll`, and the order_by paths a scroll and a query share.
//! Split out of `handlers.zig`.

const checkpoint = @import("checkpoint.zig");
const output = @import("output.zig");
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
    checkpoint.pause(.read_acquired);
    const coll = held.coll;
    if (coll.config.strict_enabled == true) {
        const f = sp.filter() catch |e| return decodeErr(req, e);
        const limits = @import("limits.zig");
        if (!limits.rate(coll, false, 1 + limits.conditions(&f))) return err(req, .resource_exhausted, "read rate limit exceeded");
        if (@import("limits.zig").check(coll, sp.timeout, &f, false)) |why| return err(req, .invalid_argument, why);
    }
    if (coll.exceedsQueryLimit(sp.limit)) return err(req, .invalid_argument, "limit exceeds strict_mode_config.max_query_limit");

    // Validate the projection even on an empty page.
    const vectors = output.resolve(coll, sp.with_vectors) orelse return err(req, .invalid_argument, "unknown vector name in with_vectors");
    if (sp.has_shard_key) return err(req, .unimplemented, @import("../proto/decode_error.zig").sharding_detail);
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
    const choice = predicate_mod.bindFilter(coll, filter_opt);
    for (page.ids) |id| {
        const off = coll.liveOffset(id) orelse continue;
        output.retrieved(&w, 2, coll, off, sp.with_payload, sp.payload_selector, vectors, if (choice) |*f| f else null) catch return err(req, .resource_exhausted, "scroll response exceeds the buffer");
    }
    // `time` is field 3 here, not the 2 every other response in §12 uses, and
    // the worker appends it after the handler returns.
    if (reply_mod.queryExpired(req, sp.timeout)) |failure| return failure;
    var completion = ok(req, out.commit(w.pos));
    completion.result.success.time_field = 3;
    checkpoint.pause(.read_encoded);
    return completion;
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
    var w = wire.Writer.init(out.available());
    const page: OrderedPage = .{ .ctx = ctx, .coll = coll, .sp = &sp, .plan = &plan, .filter = &filter_opt };
    // A write between the choice of the rows and their encoding may move a
    // row within the order or out of the page. The page is then read again
    // with writes held off.
    const refused = page.write(&w, false) catch |e| retry: {
        if (e != error.Moved) return err(req, .resource_exhausted, "scroll response exceeds the buffer");
        coll.write_lock.lock();
        defer coll.write_lock.unlock();
        w = wire.Writer.init(out.available());
        break :retry page.write(&w, true) catch return err(req, .resource_exhausted, "scroll response exceeds the buffer");
    };
    if (refused) |f| return err(req, f.status, f.message);
    if (reply_mod.queryExpired(req, sp.timeout)) |failure| return failure;
    var completion = ok(req, out.commit(w.pos));
    completion.result.success.time_field = 3;
    return completion;
}

const OrderedPage = struct {
    ctx: *Context,
    coll: *core.Collection,
    sp: *const msg.ScrollPoints,
    plan: *const order.OrderPlan,
    filter: *const ?core.payload.Filter,

    /// `held` when the caller holds the writer lock for the whole page.
    fn write(self: *const OrderedPage, w: *wire.Writer, held: bool) (wire.Writer.Error || error{Moved})!?reply_mod.QueryFailure {
        const coll = self.coll;
        const rows = switch (order.orderedRows(self.ctx, coll, self.plan, self.filter, self.sp.limit)) {
            .ok => |r| r,
            .refused => |f| return f,
        };
        const vectors = output.resolve(coll, self.sp.with_vectors).?;
        const choice = predicate_mod.bindFilter(coll, self.filter.*);
        if (!held) checkpoint.betweenReads(coll);
        for (rows) |row| {
            if (!held) coll.write_lock.lock();
            defer if (!held) coll.write_lock.unlock();
            if (!output.stands(coll, row.off, if (choice) |*f| f else null)) {
                // Without it the page is short, and an ordered page has no
                // cursor to say that more follow.
                if (!held) return error.Moved;
                continue;
            }
            if (!core.order.holds(coll, &self.plan.order, self.plan.kind, row.off, row.value)) return error.Moved;
            try output.livePoint(w, 2, coll, row.off, self.sp.with_payload, self.sp.payload_selector, vectors, row.value);
        }
        return null;
    }
};
