//! Query dispatch, grouping, prefetch stages and response encoding.
const dense_search = @import("dense_search.zig");
pub const exact_queries_gathered = &dense_search.exact_queries_gathered;
const examples = @import("examples.zig");
const output = @import("output.zig");
const std = @import("std");
const proto = @import("../proto/proto.zig");
const net = @import("../net/net.zig");
const core = @import("../core/core.zig");
const dist = @import("../dist/dist.zig");
const text_mod = @import("../text/text.zig");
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
const decodeErr = reply_mod.decodeErr;
const decodeFailure = reply_mod.decodeFailure;
const predicate_mod = @import("predicate.zig");
const workspace_mod = @import("workspace.zig");
const points_mod = @import("points.zig");
const order_mod = @import("order.zig");
const isOrderQuery = order_mod.isOrderQuery;
const orderValuesOf = order_mod.orderValuesOf;
const PredicateState = predicate_mod.PredicateState;
const Searched = reply_mod.Searched;
const Refusable = reply_mod.Refusable;
const max_limit_text = workspace_mod.max_limit_text;
const pageWant = workspace_mod.pageWant;
const pathFailure = reply_mod.pathFailure;
const refuse = reply_mod.refuse;
const requestPredicate = predicate_mod.requestPredicate;
const toPointId = points_mod.toPointId;

/// `Query`: one `QueryPoints`, answered as a `QueryBatch` of one is, its
/// points straight in `QueryResponse.result = 1` with no `BatchResult`
/// around them. bfb sends it for `sample: random` (its scroll's `sample`
/// mode, and the start of each `sequential` walk).
pub fn querySingle(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const q = msg.QueryPoints.decode(&r) catch |e| return decodeErr(req, e);
    if (reply_mod.queryExpired(req, q.timeout)) |failure| return failure;
    const held = ctx.engine.acquire(q.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");
    const want = pageWant(q.limit, q.offset) orelse
        return err(req, .invalid_argument, "limit + offset exceeds this server's maximum of " ++ max_limit_text);
    const results = switch (searchOne(ctx, coll, q, want)) {
        .ok => |hits| hits,
        .refused => |f| return err(req, f.status, f.message),
    };
    var w = wire.Writer.init(out.available());
    var resp = msg.QueryBatchResponseWriter{ .w = &w, .flat = true };
    if (encodeOne(coll, q, results, orderValuesOf(ctx, q, results), &w, &resp)) |f| return err(req, f.status, f.message);
    return reply_mod.queryResult(req, out.commit(w.pos), q.timeout);
}

/// `QueryGroups`: the query run in rounds by `core.groups.Run`, as Qdrant's
/// `GroupByDriver` runs it, each round's search with the round's filter
/// ANDed in, then the best groups encoded as `QueryGroupsResponse {
/// GroupsResult result = 1; }`, `GroupsResult { repeated PointGroup groups
/// = 1; }`, `PointGroup { GroupId id = 1; repeated ScoredPoint hits = 2; }`.
pub fn queryGroups(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const qg = msg.QueryPointGroups.decode(&r) catch |e| return decodeErr(req, e);
    // Every point scores 1 there, so its groups would rank in no order a
    // client could rely on.
    if (isOrderQuery(qg.query)) return err(req, .unimplemented, "order_by in a groups query");
    const held = ctx.engine.acquire(qg.query.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;
    const ws = &ctx.workspace;
    ws.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");

    // Each round asks for `groups x group_size` points, which this
    // engine's result buffers bound as they bound a page.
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
        if (isSampleQuery(q)) .none else .by_score,
    );
    ws.group_run = &run;
    defer ws.group_run = null;
    while (run.next() catch return err(req, .internal, "group allocation failed")) {
        if (reply_mod.queryExpired(req, qg.query.timeout)) |failure| return failure;
        const results = switch (searchOne(ctx, coll, q, per_round)) {
            .ok => |hits| hits,
            .refused => |f| return err(req, f.status, f.message),
        };
        var returned: usize = 0;
        for (results) |c| {
            if (!passesThreshold(coll, q, c.score)) continue;
            run.add(c.id, c.score) catch return err(req, .internal, "group allocation failed");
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
    encodeGroups(coll, q, &run, with_payload, &w) catch
        return err(req, .resource_exhausted, "group response exceeds the buffer, lower limit or omit vectors");
    return reply_mod.queryResult(req, out.commit(w.pos), qg.query.timeout);
}

fn encodeGroups(coll: *core.Collection, q: msg.QueryPoints, run: *const core.groups.Run, with_payload: bool, w: *wire.Writer) wire.Writer.Error!void {
    const result = try w.beginNested(1, 4);
    var uuid_buf: [36]u8 = undefined;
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
            const ext = coll.id_space.external(h.offset);
            const p: msg.ScoredPoint = .{
                .id = toPointId(ext, &uuid_buf),
                .score = reportedScore(coll, q, h.score),
                .version = coll.pointVersion(h.offset),
                .payload = if (with_payload) coll.payload.get(h.offset) else &.{},
            };
            try output.scored(w, 2, coll, h.offset, p, q.payload_selector, output.resolve(coll, q.with_vectors).?);
        }
        try w.endNested(group);
    }
    try w.endNested(result);
}

/// Validate one query and search it into this worker's result heap. Returns
/// the ranked candidates, or why the query was refused. Everything about the
/// query but the response encoding, so a fanned-out batch and the sequential
/// path answer a query identically.
///
/// Aligned because the graph walk is inlined here: see `dot_f32.Dot.call`.
pub fn searchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) align(64) Searched {
    if (coll.exceedsQueryLimit(q.limit)) return refuse(.invalid_argument, "limit exceeds strict_mode_config.max_query_limit");
    if (q.score_threshold != null and q.query != null and q.query.? == .order_by)
        return refuse(.invalid_argument, "score_threshold cannot be used with order_by");
    // An *empty* `Filter{}` is a filter with no conditions, which Qdrant
    // answers as no filter at all (`QueryPoints.filter`); a condition this
    // engine cannot evaluate is refused by name at decode.
    const filter_opt = q.filter() catch |e| return .{ .refused = decodeFailure(e, "malformed filter", "malformed filter") };
    // Honouring it would mean skipping the unindexed tail, which this
    // engine has no way to do; ignoring it would return points the client
    // asked not to see. Same rule as `hnsw_config.on_disk`: refused by
    // name rather than silently degraded.
    if (q.params.indexed_only) return refuse(.unimplemented, "params.indexed_only");
    _ = output.resolve(coll, q.with_vectors) orelse return refuse(.invalid_argument, "unknown vector name in with_vectors");

    if (q.prefetch_len > 0) return fusedSearchOne(ctx, coll, q, want);
    const query = q.query orelse {
        if (q.score_threshold != null) return refuse(.invalid_argument, "a query is needed to use score_threshold");
        // SAFETY: requestPredicate fills any state its predicate reads.
        var state: PredicateState = undefined;
        const prepared = requestPredicate(ctx, coll, &filter_opt, &state);
        const page = core.scroll.scrollFiltered(coll, null, if (prepared) |p| p.filter else null, ctx.workspace.scroll_ids[0..want]) catch return refuse(.internal, "scroll failed");
        var n: usize = 0;
        for (page.ids) |id| {
            const off = coll.liveOffset(id) orelse continue;
            ctx.workspace.results[n] = .{ .id = off, .score = 1 };
            n += 1;
        }
        return .{ .ok = ctx.workspace.results[0..n] };
    };
    const nearest = switch (query) {
        .examples => return examples.run(ctx, coll, q, filter_opt, want, null),
        .nearest => |near| if (near == .id) return examples.run(ctx, coll, q, filter_opt, want, null) else near,
        .text => |tq| return textSearchOne(ctx, coll, q, tq, filter_opt, want),
        .fusion => return refuse(.invalid_argument, "a fusion query needs prefetch stages to fuse"),
        .mmr => |m| return mmrSearchOne(ctx, coll, q, m, want),
        .formula => return refuse(.invalid_argument, "Validation failed: cannot apply Formula without prefetches"),
        .sample => return sampleSearchOne(ctx, coll, filter_opt, want),
        .order_by => |ob| return order_mod.orderSearchOne(ctx, coll, ob, filter_opt, want),
    };
    if (coll.extraIndex(q.using orelse "") != null) return examples.run(ctx, coll, q, filter_opt, want, null);
    if (nearest == .sparse) return sparseSearchOne(ctx, coll, q, nearest.sparse, filter_opt, want);
    return dense_search.run(ctx, coll, q, nearest, filter_opt, want);
}

fn textRequestError(message: []const u8) Searched {
    return .{ .refused = .{ .status = .invalid_argument, .message = message, .per_query = .bad_request } };
}

/// Qdrant dev's `text` query: BM25 over the text index of the payload field
/// `using` names (decisions.md, 2026-10-07). The checks are Qdrant's
/// (`collection_query.rs`, `check_text_query`), in its order and with its
/// wording where the wording names no field.
fn textSearchOne(
    ctx: *Context,
    coll: *core.Collection,
    q: msg.QueryPoints,
    tq: msg.TextQuery,
    filter_opt: ?core.payload.Filter,
    want: usize,
) Searched {
    const field = q.using orelse "";
    if (field.len == 0) return textRequestError("A text query needs `using` to name the payload field to search");
    const k1 = tq.k orelse text_mod.index.default_k1;
    const b = tq.b orelse text_mod.index.default_b;
    if (!std.math.isFinite(k1) or k1 < 0) return refuse(.invalid_argument, "`k` must be non-negative");
    if (!std.math.isFinite(b) or b < 0 or b > 1) return refuse(.invalid_argument, "`b` must be within [0, 1]");

    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| pred = prepared.filter;

    const scratch = ctx.workspace.ensureText(ctx.engine.alloc) catch
        return refuse(.internal, "workspace allocation failed");
    var top = index.TopK.init(ctx.workspace.results, want);
    coll.textSearch(scratch, field, tq.query, k1, b, pred, &top) catch |e| return switch (e) {
        error.NoTextIndex => textRequestError("A text query needs a scoring text index on the field `using` names, which has none"),
        error.InvalidUtf8 => refuse(.invalid_argument, "text query is not valid UTF-8"),
        error.OutOfMemory => refuse(.resource_exhausted, "out of memory scoring a text query"),
    };
    return .{ .ok = top.finish() };
}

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

/// Each prefetch stage searched as a query of its own (`searchOne`), its
/// ranking kept with the scores its client would see, then fused as Qdrant's
/// `fusion_rescore`: RRF by rank, DBSF by normalised score, summed per point.
/// One level of prefetch; the query's filter applies to every stage, as
/// Qdrant merges it into them.
fn fusedSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    const query = q.query orelse return refuse(.invalid_argument, "a query is needed to merge prefetch stages");
    const fusion = switch (query) {
        .fusion => |f| f,
        .formula => |bytes| return formulaSearchOne(ctx, coll, q, bytes, want),
        .sample => return sampleOverStages(ctx, coll, q, want),
        .order_by => |ob| return order_mod.orderOverHits(ctx, coll, ob, distinctStageHits(ctx, coll, q), want),
        .examples, .nearest => {
            const hits = switch (distinctStageHits(ctx, coll, q)) {
                .ok => |hits| hits,
                .refused => |failure| return .{ .refused = failure },
            };
            return examples.run(ctx, coll, q, null, want, hits);
        },
        else => return refuse(.unimplemented, "rescoring prefetched candidates with a text query"),
    };
    const n = q.prefetch_len;
    const k: u32 = fusion.k orelse default_rrf_k;
    if (fusion.kind == .rrf and k == 0) return refuse(.invalid_argument, "RRF `k` must be at least 1");
    // Qdrant's `validate_weights_len` (lib/shard/src/query/validation.rs at
    // dee95af44), for either fusion: one weight per prefetch, or none.
    if (fusion.weightsSlice()) |w| if (w.len != n) {
        const method = switch (fusion.kind) {
            .rrf => "RRF",
            .dbsf => "DBSF",
        };
        return refuse(.invalid_argument, std.fmt.bufPrint(&weights_detail, "{s} weights length ({d}) does not match number of prefetches ({d})", .{ method, w.len, n }) catch "fusion weights do not match the prefetches");
    };
    const stages = switch (collectStages(ctx, coll, q)) {
        .ok => |hits| hits,
        .refused => |r| return .{ .refused = r },
    };
    for (0..n) |i| {
        const ranked = stages.slice(i);
        // Checked above: one weight per stage, or none and every stage 1.
        const weight: f32 = if (fusion.weightsSlice()) |w| w[i] else 1.0;
        switch (fusion.kind) {
            .rrf => for (ranked, 0..) |*c, pos| {
                c.score = rrfPositionScore(pos, k, weight);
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

const Stages = struct {
    hits: []index.Candidate,
    starts: [msg.max_prefetch + 1]usize = @splat(0),

    fn slice(self: *const Stages, i: usize) []index.Candidate {
        return self.hits[self.starts[i]..self.starts[i + 1]];
    }
};

/// A stage borrows the result heap until the next search. Copy it once
/// with its reported scores and remember the boundary even for empty stages.
fn collectStages(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints) Refusable(Stages) {
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc) catch
        return .{ .refused = .{ .status = .internal, .message = "workspace allocation failed" } };
    var stages: Stages = .{ .hits = buf };
    var total: usize = 0;
    for (0..q.prefetch_len) |i| {
        const stage = switch (runStage(ctx, coll, q, i)) {
            .ok => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        for (stage.hits) |c| {
            buf[total] = .{ .id = c.id, .score = reportedScore(coll, stage.stage, c.score) };
            total += 1;
        }
        stages.starts[i + 1] = total;
    }
    stages.hits = buf[0..total];
    return .{ .ok = stages };
}

/// One prefetch stage of `q`, as every query over stages runs it: the root
/// filter pushed down, the stage's limit bounded by the page.
fn runStage(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, i: usize) Refusable(struct { stage: msg.QueryPoints, hits: []index.Candidate }) {
    var stage = q.prefetchStage(i) catch |e| return .{ .refused = decodeFailure(e, "malformed prefetch stage", "malformed prefetch stage") };
    if (stage.score_threshold != null) return .{ .refused = .{ .status = .unimplemented, .message = "a prefetch stage's score_threshold" } };
    if (stage.filter_raw != null and q.filter_raw != null) return .{ .refused = .{ .status = .unimplemented, .message = "a filter on both a prefetch stage and its query" } };
    if (stage.filter_raw == null) stage.filter_raw = q.filter_raw;
    const stage_want = std.math.cast(usize, stage.limit *| q.prefetch_limit_scale) orelse Workspace.max_limit + 1;
    if (stage_want > Workspace.max_limit) return .{ .refused = .{ .status = .invalid_argument, .message = "prefetch limit past the page bound" } };
    return switch (searchOne(ctx, coll, stage, stage_want)) {
        .ok => |h| .{ .ok = .{ .stage = stage, .hits = h } },
        .refused => |r| .{ .refused = r },
    };
}

fn sortById(c: []index.Candidate) void {
    std.mem.sort(index.Candidate, c, {}, struct {
        fn lt(_: void, a: index.Candidate, b: index.Candidate) bool {
            return a.id < b.id;
        }
    }.lt);
}

/// Every point `q`'s prefetch stages return, once each, sorted by id, in
/// the fusion buffer: what `sample` and `order_by` over stages read.
fn distinctStageHits(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints) Searched {
    const all = switch (collectStages(ctx, coll, q)) {
        .ok => |stages| stages.hits,
        .refused => |r| return .{ .refused = r },
    };
    sortById(all);
    var distinct: usize = 0;
    for (all, 0..) |c, i| {
        if (i > 0 and c.id == all[i - 1].id) continue;
        all[distinct] = c;
        distinct += 1;
    }
    return .{ .ok = all[0..distinct] };
}

/// Qdrant's `sample: random` (`scroll_randomly`): up to `limit + offset`
/// random live points the filter admits, each scored 1, uniformly
/// (`core.scroll.sampleRandom`). Qdrant applies no `score_threshold` to it.
fn sampleSearchOne(ctx: *Context, coll: *core.Collection, filter_opt: ?core.payload.Filter, want: usize) Searched {
    const ws = &ctx.workspace;
    ws.ensureSample(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| pred = prepared.filter;
    const picks = core.scroll.sampleRandom(coll, ws.sample_prng.random(), pred, ws.sample_seen, ws.sample_out[0..want]);
    for (picks, ws.results[0..picks.len]) |off, *c| c.* = .{ .id = off, .score = 1 };
    return .{ .ok = ws.results[0..picks.len] };
}

/// `sample: random` over prefetch stages: Qdrant samples the points the
/// stages returned (a scroll filtered to their ids), each once, scored 1.
fn sampleOverStages(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    const ws = &ctx.workspace;
    ws.ensureSample(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const all = switch (distinctStageHits(ctx, coll, q)) {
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

/// A formula over the points its prefetch stages return
/// (`core/formula.zig`): each point once, scored by the expression over its
/// stage scores (as each stage reports them) and its payload. A point the
/// formula cannot score fails the query, as in Qdrant.
fn formulaSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, bytes: []const u8, want: usize) Searched {
    var f: core.formula.Formula = .{};
    msg.decodeFormula(bytes, &f) catch |e| return .{ .refused = decodeFailure(e, "malformed formula", "malformed formula") };
    if (f.conds.hasText()) coll.payload.bindText(&f.conds);
    const stages = switch (collectStages(ctx, coll, q)) {
        .ok => |hits| hits,
        .refused => |r| return .{ .refused = r },
    };
    const buf = stages.hits;
    const total = buf.len;
    var stage_of: [msg.max_prefetch * Workspace.max_limit]u8 = undefined;
    for (0..q.prefetch_len) |i| @memset(stage_of[stages.starts[i]..stages.starts[i + 1]], @intCast(i));
    // Grouped by point; a stable sort keeps each point's stages in order.
    var order: [msg.max_prefetch * Workspace.max_limit]u32 = undefined;
    for (order[0..total], 0..) |*o, k| o.* = @intCast(k);
    std.mem.sort(u32, order[0..total], buf, struct {
        fn lt(b: []index.Candidate, x: u32, y: u32) bool {
            return b[x].id < b[y].id or (b[x].id == b[y].id and x < y);
        }
    }.lt);
    var top = index.TopK.init(ctx.workspace.results, want);
    var i: usize = 0;
    while (i < total) {
        const id = buf[order[i]].id;
        var scores: core.formula.Scores = @splat(null);
        while (i < total and buf[order[i]].id == id) : (i += 1) {
            const k = order[i];
            if (scores[stage_of[k]] == null) scores[stage_of[k]] = buf[k].score;
        }
        var detail: []const u8 = "";
        const s = core.formula.score(&f, .{ .blob = coll.payload.get(id), .scores = &scores }, &detail) catch |e| {
            return refuse(.invalid_argument, formulaFailure(e, detail));
        };
        top.push(.{ .id = id, .score = s });
    }
    return .{ .ok = top.finish() };
}

threadlocal var formula_detail: [256]u8 = undefined;

/// Qdrant's messages for a point the formula cannot score.
fn formulaFailure(e: core.formula.EvalError, detail: []const u8) []const u8 {
    const shown = detail[0..@min(detail.len, 120)];
    return switch (e) {
        error.NoValue => std.fmt.bufPrint(&formula_detail, "Expected number value for {s} in the payload and/or in the formula defaults. Error: No value found in a payload nor defaults", .{shown}),
        error.NotANumber => std.fmt.bufPrint(&formula_detail, "Expected number value for {s} in the payload and/or in the formula defaults. Error: Value is not a number", .{shown}),
        error.NonFinite => std.fmt.bufPrint(&formula_detail, "The expression {s} produced a non-finite number", .{shown}),
    } catch "the formula could not score a point";
}

/// Maximal marginal relevance, as Qdrant's `maximal_marginal_relevance`
/// (lib/shard/src/query/mmr/mod.rs at dee95af44): the `candidates_limit`
/// nearest (the requested page depth by default), then greedily the one with
/// the best `lambda * relevance - (1 - lambda) * max similarity to those
/// already picked`, `lambda = 1 - diversity`. Relevance is each candidate's
/// score against the query and similarity is between stored vectors, both
/// in the metric's internal score. Ties go to the last candidate in
/// Qdrant's order, which moves the last remaining candidate into a picked
/// one's place. Each point keeps its nearest score.
fn mmrSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, m: msg.Mmr, want: usize) Searched {
    const name = q.using orelse "";
    const column = if (coll.extraIndex(name)) |i| &coll.extra[i] else null;
    if (column == null and coll.multi != null) return refuse(.unimplemented, "MMR over a multivector");
    if (q.score_threshold != null) return refuse(.unimplemented, "score_threshold with an MMR query");
    const sparse = if (column) |c| c.kind == .sparse else coll.sparse != null and std.mem.eql(u8, name, coll.sparse.?.name);
    if (m.nearest == .sparse or sparse) return refuse(.unimplemented, "MMR over a sparse vector");
    const diversity: f32 = m.diversity orelse 0.5;
    if (!(diversity >= 0 and diversity <= 1)) return refuse(.invalid_argument, "MMR diversity must be in [0, 1]");
    const lambda = 1.0 - diversity;
    const cands_want: usize = if (m.candidates_limit) |limit| limit else want;
    if (cands_want > Workspace.max_limit) return refuse(.invalid_argument, "MMR candidates_limit past the page bound");
    var stage = q;
    stage.query = .{ .nearest = m.nearest };
    stage.offset = 0;
    const hits = switch (searchOne(ctx, coll, stage, cands_want)) {
        .ok => |h| h,
        .refused => |r| return .{ .refused = r },
    };
    const n = hits.len;
    if (n < 2 or want == 0) return .{ .ok = hits[0..@min(n, want)] };
    const buf = ctx.workspace.ensureMmr(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    // `buf[0..n]` the candidates, `buf[n..2n]` each one's best similarity
    // to the picks so far, `remaining` Qdrant's index set.
    const cands = buf[0..n];
    @memcpy(cands, hits);
    const max_sim = buf[n .. 2 * n];
    var remaining: [Workspace.max_limit]u16 = undefined;
    for (remaining[0..n], 0..) |*r, k| r.* = @intCast(k);
    var n_rem = n;
    const out = ctx.workspace.results;
    // Rerank in the same vector space used for candidate selection.
    // Extra rows can be freed on replacement. Take the lock before the
    // guard, because the first overwrite waits for unversioned readers.
    if (column != null) coll.write_lock.lock();
    defer if (column != null) coll.write_lock.unlock();
    const guard = core.collection.SearchGuard.begin(coll);
    defer guard.end();
    if (column) |col| {
        for (cands) |c| if (!col.has(c.id)) return refuse(.aborted, "vector removed during MMR");
    }
    var picked: usize = 0;
    while (picked < want and n_rem > 0) {
        var best_pos: usize = 0;
        var best: f32 = -std.math.inf(f32);
        for (remaining[0..n_rem], 0..) |c, pos| {
            const v = if (picked == 0) cands[c].score else lambda * cands[c].score - (1.0 - lambda) * max_sim[c].score;
            if (v >= best) {
                best = v;
                best_pos = pos;
            }
        }
        const chosen = remaining[best_pos];
        remaining[best_pos] = remaining[n_rem - 1];
        n_rem -= 1;
        out[picked] = cands[chosen];
        picked += 1;
        for (remaining[0..n_rem]) |c| {
            const a = cands[c].id;
            const b = cands[chosen].id;
            const sim = if (column) |col|
                dist.similarity(col.kind.dense.metric.kernel(), col.rows[a].dense, col.rows[b].dense)
            else
                core.collection.scoreStored(coll, a, b);
            if (picked == 1 or sim > max_sim[c].score) max_sim[c].score = sim;
        }
    }
    return .{ .ok = out[0..picked] };
}

/// A sparse query over the sparse space `using` names (`core/sparse.zig`):
/// exact, as Qdrant's inverted index is, over the points `filter_opt` admits.
fn sparseSearchOne(
    ctx: *Context,
    coll: *core.Collection,
    q: msg.QueryPoints,
    sv: msg.SparseVector,
    filter_opt: ?core.payload.Filter,
    want: usize,
) Searched {
    const sp = if (coll.sparse) |*s| s else return refuse(.invalid_argument, "Wrong input: the collection has no sparse vector");
    if (!std.mem.eql(u8, q.using orelse "", sp.name)) {
        return refuse(.invalid_argument, "Wrong input: a sparse query needs `using` to name the sparse vector");
    }
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| pred = prepared.filter;

    ctx.workspace.ensureSparseBuffers(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const scratch = ctx.workspace.ensureSparseScratch(ctx.engine.alloc, coll.config.capacity) catch
        return refuse(.internal, "workspace allocation failed");
    const n = sv.read(ctx.workspace.sparse_indices, ctx.workspace.sparse_values) catch
        return refuse(.invalid_argument, "malformed sparse query vector");
    var top = index.TopK.init(ctx.workspace.results, want);
    sp.search(
        ctx.workspace.sparse_indices[0..n],
        ctx.workspace.sparse_values[0..n],
        if (pred) |p| .{ .pred = p.pred, .ctx = p.ctx } else null,
        scratch,
        &top,
    ) catch |e| return switch (e) {
        error.OutOfMemory => refuse(.resource_exhausted, "out of memory scoring a sparse query"),
        else => refuse(.invalid_argument, "malformed sparse query vector"),
    };
    return .{ .ok = top.finish() };
}

fn isSampleQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .sample else false;
}

/// What a query's scores are, for what a client sees and how its
/// `score_threshold` reads them.
const ScoreKind = enum {
    /// The vector metric's similarity, postprocessed (Euclid's square root,
    /// Manhattan's sign) and, for those two, smaller better.
    metric,
    /// As computed, larger better: a BM25 or sparse dot product, a fusion
    /// or a formula.
    as_computed,
    /// Every point scores 1 (`sample`, `order_by`) and no threshold applies.
    constant,

    fn of(q: msg.QueryPoints) ScoreKind {
        const query = q.query orelse return .constant;
        return switch (query) {
            .examples => |ex| if (ex.kind == .average) .metric else .as_computed,
            .sample, .order_by => .constant,
            .text, .fusion, .formula => .as_computed,
            .nearest => |n| if (n == .sparse) .as_computed else .metric,
            .mmr => .metric,
        };
    }
};

test "a score reported as computed is thresholded larger better on any metric" {
    const fusion: msg.QueryPoints = .{ .query = .{ .fusion = .{ .kind = .rrf } }, .score_threshold = 0.5 };
    const sample: msg.QueryPoints = .{ .query = .sample, .score_threshold = 5 };
    try std.testing.expectEqual(ScoreKind.as_computed, ScoreKind.of(fusion));
    try std.testing.expectEqual(ScoreKind.constant, ScoreKind.of(sample));
    try std.testing.expectEqual(ScoreKind.constant, ScoreKind.of(.{}));
    var coll: core.Collection = undefined;
    coll.config.metric = .euclid;
    try std.testing.expect(passesThreshold(&coll, fusion, 0.9));
    try std.testing.expect(!passesThreshold(&coll, fusion, 0.1));
    try std.testing.expect(passesThreshold(&coll, sample, 0));
}

/// The score a client sees.
fn queryMetric(coll: *const core.Collection, q: msg.QueryPoints) dist.Metric {
    const name = q.using orelse "";
    if (coll.extraIndex(name)) |i| return switch (coll.extra[i].kind) {
        .sparse => .dot,
        .dense => |d| d.metric,
    };
    if (coll.sparse) |*s| if (std.mem.eql(u8, name, s.name)) return .dot;
    return coll.config.metric;
}

fn reportedScore(coll: *const core.Collection, q: msg.QueryPoints, internal: f32) f32 {
    return switch (ScoreKind.of(q)) {
        .metric => queryMetric(coll, q).postprocess(internal),
        .as_computed, .constant => internal,
    };
}

/// Whether a candidate passes the query's `score_threshold`. Qdrant
/// applies none to a sample or an order: every point scores 1.
///
/// The threshold applies to the *returned* score, which for Euclid and
/// Manhattan is order-reversed relative to the internal similarity (§8.3).
/// Comparing the wrong one would silently invert the filter. A score
/// reported as computed is larger better whatever the collection's metric.
///
/// Strict, as Qdrant's is: `Distance::check_threshold` is `score >
/// threshold` for LargeBetter and `score < threshold` for SmallBetter
/// (VERIFIED, `lib/segment/src/types.rs`). A point scoring exactly the
/// threshold is dropped there, and it used to be kept here, so the two
/// engines disagreed on result count for the same request whenever a score
/// landed on the threshold, which for `score_threshold: 0` with
/// integer-valued uint8 dot products is not rare.
fn passesThreshold(coll: *const core.Collection, q: msg.QueryPoints, internal: f32) bool {
    const th = q.score_threshold orelse return true;
    const kind = ScoreKind.of(q);
    if (kind == .constant) return true;
    const returned = reportedScore(coll, q, internal);
    return if (kind == .metric and queryMetric(coll, q).postprocessReversesOrder())
        returned < th
    else
        returned > th;
}

/// Encode one query's ranked candidates as its `BatchResult`, applying the
/// query's `offset` and `score_threshold`. Null when it was written, else
/// why it was not.
pub fn encodeOne(
    coll: *core.Collection,
    q: msg.QueryPoints,
    results: []const index.Candidate,
    order_values: []const core.payload.OrderValue,
    w: *wire.Writer,
    resp: *msg.QueryBatchResponseWriter,
) ?QueryFailure {
    const vectors = output.resolve(coll, q.with_vectors) orelse return .{ .status = .invalid_argument, .message = "unknown vector name in with_vectors" };
    const offset: usize = @intCast(q.offset);
    const start = @min(offset, results.len);

    // The response arena is fixed (`Config.response_buffer`, 256 KiB by
    // default) and a batch of large limits can exceed it. Checked before
    // any of this query's points are written, so the answer is the same
    // RESOURCE_EXHAUSTED naming the limit that an oversized request gets,
    // not an INTERNAL "response buffer overflow" that reads as a bug.
    // Payloads are the one part of a point with no fixed bound, so they are
    // summed here rather than priced into `maxEncodedSize`.
    var count: usize = 0;
    var payload_bytes: usize = 0;
    if (q.score_threshold == null and !q.with_payload) {
        count = results.len - start;
    } else {
        for (results[start..]) |c| {
            if (!passesThreshold(coll, q, c.score)) continue;
            count += 1;
            if (q.with_payload and q.payload_selector == null) payload_bytes += msg.payloadEncodedBound(coll.payload.get(c.id));
        }
    }
    if (order_values.len > 0) payload_bytes += count * msg.order_value_max;
    if (!queryBatchFits(w.buf.len - w.pos, count, payload_bytes)) {
        return .{ .status = .resource_exhausted, .message = if (resp.flat) "Query response too large: lower limit or omit payloads" else "QueryBatch response too large: lower limit or batch size, or omit payloads" };
    }

    const overflow = QueryFailure{ .status = .internal, .message = "response buffer overflow" };
    const batch = if (resp.flat) null else resp.beginBatch() catch return overflow;
    // Hoisted out of the loop: `ScoredPoint.encode` copies the text into
    // the response buffer, but the slice must still be live at the moment
    // it is read, so it cannot be scoped to the expression that builds it.
    var uuid_buf: [36]u8 = undefined;
    for (results[start..], start..) |c, i| {
        // Qdrant applies none to a sample: every point scores 1.
        if (!passesThreshold(coll, q, c.score)) continue;
        const ext = coll.id_space.external(c.id);
        const point: msg.ScoredPoint = .{
            .id = toPointId(ext, &uuid_buf),
            .score = reportedScore(coll, q, c.score),
            .version = coll.pointVersion(c.id),
            .payload = if (q.with_payload) coll.payload.get(c.id) else &.{},
            .order_value = if (order_values.len > 0) order_values[i] else null,
        };
        output.scored(w, 1, coll, c.id, point, q.payload_selector, vectors) catch
            return .{ .status = .resource_exhausted, .message = "query response exceeds the buffer, lower limit or omit vectors" };
    }
    if (batch) |b| resp.endBatch(b) catch return overflow;
    return null;
}

/// Whether one more `BatchResult` of `points` scored points fits in the
/// `remaining` bytes of the response buffer, at the worst-case encoding.
///
/// Per point: the `BatchResult.result` tag and 2-byte length reservation the
/// writer uses, plus `ScoredPoint.maxEncodedSize` (a UUID id is the widest).
/// Per batch: the `QueryBatchResponse.result` tag and its 4-byte reservation.
/// And the `time` field the I/O thread appends after the handler returns
/// (tag + f64), which the last batch must leave room for.
fn queryBatchFits(remaining: usize, points: usize, payload_bytes: usize) bool {
    // Four, not three: a point carrying a payload over 8 KiB reserves a
    // third length byte (`QueryBatchResponseWriter.point`).
    const per_point = 4 + msg.ScoredPoint.maxEncodedSize();
    const per_batch = 5;
    const time_field = 9;
    const need = std.math.mul(usize, points, per_point) catch return false;
    const with_payload = std.math.add(usize, need, payload_bytes) catch return false;
    return with_payload + per_batch + time_field <= remaining;
}

test "queryBatchFits is the worst-case bound: never says yes to what cannot be encoded" {
    // Encode a batch of `n` UUID points, the widest kind, into a buffer
    // exactly as large as the predicate allows, and check it always fits.
    const per_point = comptime 4 + msg.ScoredPoint.maxEncodedSize();
    var storage_buf: [100 * per_point + 5 + 9]u8 = undefined;
    for ([_]usize{ 0, 1, 7, 100 }) |n| {
        const buf = storage_buf[0 .. n * per_point + 5 + 9];
        var w = wire.Writer.init(buf);
        var resp = msg.QueryBatchResponseWriter.init(&w);
        try std.testing.expect(queryBatchFits(buf.len, n, 0));
        try std.testing.expect(!queryBatchFits(buf.len - 1, n, 0));
        try std.testing.expect(!queryBatchFits(buf.len, n, 1));
        const b = try resp.beginBatch();
        for (0..n) |_| {
            try resp.point(.{
                .id = .{ .uuid = "550e8400-e29b-41d4-a716-446655440000" },
                .score = -1.0e30,
                .version = std.math.maxInt(u64),
            });
        }
        try resp.endBatch(b);
        // The `time` double server.zig's finishCompletion appends: 9 bytes.
        try w.writeDoubleField(2, 1.0);
    }
    // 256 KiB, the production default: one page at the largest limit fits,
    // a second one in the same response does not.
    const default_buffer = 256 * 1024;
    try std.testing.expect(queryBatchFits(default_buffer, Workspace.max_limit, 0));
    try std.testing.expect(!queryBatchFits(default_buffer - Workspace.max_limit * per_point, Workspace.max_limit, 0));
    // Overflow of the multiplication is "does not fit", not a panic.
    try std.testing.expect(!queryBatchFits(std.math.maxInt(usize), std.math.maxInt(usize), 0));
    try std.testing.expect(!queryBatchFits(std.math.maxInt(usize), 1, std.math.maxInt(usize)));
}

test "searchOne starts on a cache line (findings 69)" {
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&searchOne) % 64);
}

test "a threshold can remove an entire page before response sizing" {
    var coll = try core.Collection.init(std.testing.allocator, "empty", .{ .dim = 1, .metric = .dot, .capacity = 1 });
    defer coll.deinit();
    var buf: [64]u8 = undefined;
    var w = wire.Writer.init(&buf);
    var resp = msg.QueryBatchResponseWriter.init(&w);
    const hits: [4096]index.Candidate = @splat(.{ .id = 0, .score = 0 });
    const q: msg.QueryPoints = .{ .query = .{ .nearest = .{ .dense = .{ .raw = .{} } } }, .limit = 4096, .score_threshold = 1, .with_payload = true };
    try std.testing.expect(encodeOne(&coll, q, &hits, &.{}, &w, &resp) == null);
}
