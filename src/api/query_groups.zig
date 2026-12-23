//! `qdrant.Points/QueryGroups`: a query run in rounds, its hits grouped by a
//! payload value.

const core = @import("../core/core.zig");
const msg = @import("../proto/messages.zig");
const wire = @import("../wire.zig");
const server = @import("../net/server.zig");
const example_inputs = @import("example_inputs.zig");
const limits = @import("limits.zig");
const output = @import("output.zig");
const order_mod = @import("order.zig");
const isOrderQuery = order_mod.isOrderQuery;
const orderValuesOf = order_mod.orderValuesOf;
const reply_mod = @import("reply.zig");
const err = reply_mod.err;
const notFound = reply_mod.notFound;
const decodeErr = reply_mod.decodeErr;
const pathFailure = reply_mod.pathFailure;
const Context = @import("engine.zig").Context;
const workspace_mod = @import("workspace.zig");
const Workspace = workspace_mod.Workspace;
const max_limit_text = workspace_mod.max_limit_text;
const response = @import("query_response.zig");
const queryBatchFits = response.queryBatchFits;
const reportedScore = response.reportedScore;
const passesThreshold = response.passesThreshold;
const searchOne = @import("search.zig").searchOne;
const strictRefusal = @import("search.zig").strictRefusal;

/// `QueryGroups`: the query run in rounds by `core.groups.Run`, as Qdrant's
/// `GroupByDriver` runs it, each round's search with the round's filter
/// ANDed in, then the best groups encoded as `QueryGroupsResponse {
/// GroupsResult result = 1; }`, `GroupsResult { repeated PointGroup groups
/// = 1; }`, `PointGroup { GroupId id = 1; repeated ScoredPoint hits = 2; }`.
pub fn queryGroups(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const qg = msg.QueryPointGroups.decode(&r) catch |e| return decodeErr(req, e);
    const lookup = if (qg.lookup) |l| ctx.engine.acquire(l.collection) orelse return notFound(req) else null;
    defer if (lookup) |h| h.release();
    if (lookup) |h| _ = output.resolve(h.coll, qg.lookup.?.vectors) orelse return err(req, .invalid_argument, "unknown lookup vector");
    const held = ctx.engine.acquire(qg.query.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;
    const ws = &ctx.workspace;
    ws.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");

    // Each round asks for `groups x group_size` points, which this
    // engine's result buffers bound as they bound a page.
    if (coll.config.strict_enabled == true and coll.config.limits.unindexed_filtering_retrieve == false) {
        coll.payload.lockFields();
        defer coll.payload.unlockFields();
        const field = coll.payload.field(qg.group_by) orelse return err(req, .invalid_argument, "group_by requires a payload index");
        // Qdrant's `supports_match`.
        const matches = switch (field.index) {
            .keyword, .uuid, .boolean => true,
            .integer => |ix| ix.mode != .range_only,
            .float, .geo, .text, .datetime => false,
        };
        if (!matches) return err(req, .invalid_argument, "group_by requires a payload index that supports match");
    }
    const per_round = qg.query.limit *| qg.group_size;
    if (per_round > Workspace.max_limit)
        return err(req, .invalid_argument, "limit x group_size exceeds this server's maximum of " ++ max_limit_text);
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const path = core.payload.parsePath(qg.group_by, &steps) catch |e| {
        const f = pathFailure(e, qg.group_by, "a group_by path of more than 32 steps");
        return err(req, f.status, f.message);
    };
    ws.groups.reset(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");

    var q = qg.query;
    q.limit = per_round;
    q.offset = 0;
    q.prefetch_limit_scale = qg.group_size;
    if (strictRefusal(coll, q)) |f| return err(req, f.status, f.message);
    if (!limits.rate(coll, false, example_inputs.queryCost(coll, qg.query))) return err(req, .resource_exhausted, "read rate limit exceeded");
    const with_payload = q.with_payload;
    q.with_payload = false;
    var run = core.groups.Run.init(
        &ws.groups,
        ctx.engine.alloc,
        &coll.payload,
        .{ .key = path.first, .match = .all_empty },
        steps[0..path.steps],
        @intCast(qg.query.limit),
        @intCast(qg.group_size),
        if (isSampleQuery(q) or isOrderQuery(q)) .none else .by_score,
    );
    ws.group_run = &run;
    defer ws.group_run = null;
    while (run.next() catch return err(req, .internal, "group allocation failed")) {
        if (reply_mod.queryExpired(req, qg.query.timeout)) |failure| return failure;
        const results = switch (searchOne(ctx, req, qg.query.timeout, coll, q, per_round)) {
            .ok => |hits| hits,
            .refused => |f| return err(req, f.status, f.message),
        };
        var returned: usize = 0;
        const ordered = orderValuesOf(ctx, q, results);
        for (results, 0..) |c, i| {
            if (!passesThreshold(coll, q, c.score)) continue;
            run.addOrdered(c.id, c.score, if (ordered.len == 0) null else ordered[i]) catch return err(req, .internal, "group allocation failed");
            returned += 1;
        }
        run.roundDone(returned);
    }
    run.distill();

    var points: usize = 0;
    var extra: usize = 0;
    for (0..run.bestCount()) |i| {
        const hits = run.groupHits(i);
        points += hits.len;
        extra += 32 + switch (run.groupKey(i)) {
            .string => |str| str.len,
            .integer => 0,
        };
        if (with_payload and q.payload_selector == null) for (hits) |h| {
            extra += msg.payloadEncodedBound(coll.payload.get(h.offset));
        };
    }
    var w = wire.Writer.init(out.available());
    if (!queryBatchFits(w.buf.len, points, extra))
        return err(req, .resource_exhausted, "QueryGroups response would exceed the response buffer; lower limit or group_size, or omit payloads");
    encodeGroups(coll, q, &run, with_payload, &w, qg.lookup, if (lookup) |h| h.coll else null) catch
        return err(req, .resource_exhausted, "group response exceeds the buffer, lower limit or omit vectors");
    return reply_mod.queryResult(req, out.commit(w.pos), qg.query.timeout);
}

fn encodeGroups(coll: *core.Collection, q: msg.QueryPoints, run: *const core.groups.Run, with_payload: bool, w: *wire.Writer, lookup: ?msg.QueryPointGroups.WithLookup, source: ?*core.Collection) wire.Writer.Error!void {
    const result = try w.beginNested(1, 4);
    const vectors = output.resolve(coll, q.with_vectors).?;
    for (0..run.bestCount()) |i| {
        const group = try w.beginNested(1, 4);
        const key = run.groupKey(i);
        const id = try w.beginNested(1, if (key == .string and key.string.len > 100) 3 else 1);
        switch (key) {
            // `GroupId { uint64 unsigned_value = 1; int64 integer_value = 2;
            // string string_value = 3; }`: a non-negative integer is
            // Qdrant's `NumberU64`, a negative one `NumberI64`.
            .integer => |n| if (n >= 0)
                try w.writeVarintFieldAlways(1, @intCast(n))
            else
                try w.writeVarintFieldAlways(2, @bitCast(n)),
            // Written even when empty: a oneof member set to "" is set.
            .string => |str| {
                try w.tag(3, .length_delimited);
                try w.varint(str.len);
                try w.raw(str);
            },
        }
        try w.endNested(id);
        for (run.groupHits(i)) |h| {
            try output.scored(w, 2, coll, h.offset, .{
                .score = reportedScore(coll, q, h.score),
                .order_value = h.order_value,
                .with_payload = with_payload,
            }, q.payload_selector, vectors);
        }
        if (lookup) |l| {
            const external: ?core.ExternalId = switch (key) {
                .integer => |n| if (n >= 0) .{ .num = @intCast(n) } else null,
                .string => |s| core.ids.parseUuidLenient(s),
            };
            const other = source.?;
            if (external) |ext| if (other.liveOffset(ext)) |off|
                try output.retrieved(w, 3, other, off, l.payload, l.selector, output.resolve(other, l.vectors).?, null);
        }
        try w.endNested(group);
    }
    try w.endNested(result);
}

fn isSampleQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .sample else false;
}
