//! One query, answered: `searchOne` and its variants (text, sparse, fusion,
//! formula, MMR, sample, order over stages), the encoding of its hits, and
//! the Query and QueryGroups RPCs. Split out of `handlers.zig`.

const std = @import("std");
const proto = @import("../proto/proto.zig");
const net = @import("../net/net.zig");
const core = @import("../core/core.zig");
const text_mod = @import("../text/text.zig");
const index = @import("../index/index.zig");
const dist = @import("../dist/dist.zig");
const wire = proto.wire;
const msg = proto.messages;
const server = net.server;
const engine_mod = @import("engine.zig");
const reply_mod = @import("reply.zig");
const Workspace = engine_mod.Workspace;
const Context = engine_mod.Context;
const FilteredPlan = engine_mod.FilteredPlan;
const plan_mod = @import("plan.zig");
const fullScanPreferred = plan_mod.fullScanPreferred;
const filteredPlan = plan_mod.filteredPlan;
const fullScanThresholdPoints = plan_mod.fullScanThresholdPoints;
const effectiveEf = plan_mod.effectiveEf;
const QueryFailure = reply_mod.QueryFailure;
const err = reply_mod.err;
const notFound = reply_mod.notFound;
const ok = reply_mod.ok;
const decodeErr = reply_mod.decodeErr;
const decodeFailure = reply_mod.decodeFailure;
const predicate_mod = @import("predicate.zig");
const workspace_mod = @import("workspace.zig");
const points_mod = @import("points.zig");
const scroll_mod = @import("scroll.zig");
const PredicateState = predicate_mod.PredicateState;
const Searched = reply_mod.Searched;
const allFinite = points_mod.allFinite;
const max_limit_text = workspace_mod.max_limit_text;
const orderHits = scroll_mod.orderHits;
const orderPlan = scroll_mod.orderPlan;
const orderSearchOne = scroll_mod.orderSearchOne;
const pageWant = workspace_mod.pageWant;
const pathFailure = reply_mod.pathFailure;
const refuse = reply_mod.refuse;
const requestPredicate = predicate_mod.requestPredicate;
const toPointId = points_mod.toPointId;

/// Qdrant's default when a request does not say: rescore on, except for
/// TurboQuant at 4 bits (`quantized_vectors.rs:198-203`), whose scores it
/// serves as they are.
fn defaultRescore(coll: *const core.Collection) bool {
    return switch (coll.quant_mode) {
        .turbo => |bits| bits != .b4,
        else => true,
    };
}

/// `order_by` over prefetch stages: Qdrant orders the points the stages
/// returned (a scroll by field filtered to their ids).
fn orderOverStages(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, ob: msg.OrderBy, want: usize) Searched {
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const plan = switch (orderPlan(coll, ob, &steps)) {
        .plan => |p| p,
        .refused => |f| return .{ .refused = f },
    };
    const ws = &ctx.workspace;
    ws.ensureOrder(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const all = switch (distinctStageHits(ctx, coll, q)) {
        .hits => |h| h,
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

/// `Query`: one `QueryPoints`, answered as a `QueryBatch` of one is, its
/// points straight in `QueryResponse.result = 1` with no `BatchResult`
/// around them. bfb sends it for `sample: random` (its scroll's `sample`
/// mode, and the start of each `sequential` walk).
pub fn querySingle(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const q = msg.QueryPoints.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(q.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");
    const want = pageWant(q.limit, q.offset) orelse
        return err(req, .invalid_argument, "limit + offset exceeds this server's maximum of " ++ max_limit_text);
    const results = switch (searchOne(ctx, coll, q, want)) {
        .hits => |hits| hits,
        .refused => |f| return err(req, f.status, f.message),
    };
    var w = wire.Writer.init(out.available());
    var resp = msg.QueryBatchResponseWriter{ .w = &w, .flat = true };
    if (encodeOne(coll, q, results, orderValuesOf(ctx, q, results), &w, &resp)) |f| return err(req, f.status, f.message);
    return ok(req, out.commit(w.pos));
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
        const results = switch (searchOne(ctx, coll, q, per_round)) {
            .hits => |hits| hits,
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
        if (with_payload) for (hits) |h| {
            extra += msg.payloadEncodedBound(coll.payload.get(h.offset));
        };
    }
    var w = wire.Writer.init(out.available());
    if (!queryBatchFits(w.buf.len, points, extra))
        return err(req, .resource_exhausted, "QueryGroups response would exceed the response buffer; lower limit or group_size, or raise the server's response_buffer");
    encodeGroups(coll, q, &run, with_payload, &w) catch
        return err(req, .internal, "response buffer overflow");
    return ok(req, out.commit(w.pos));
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
                .version = 0,
                .payload = if (with_payload) coll.payload.get(h.offset) else &.{},
            };
            const n = try w.beginNested(2, if (p.payload.len > 8000) 3 else 2);
            try p.encode(w);
            try w.endNested(n);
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
    // An *empty* `Filter{}` is a filter with no conditions, which Qdrant
    // answers as no filter at all (`QueryPoints.filter`); a condition this
    // engine cannot evaluate is refused by name at decode.
    const filter_opt = q.filter() catch |e| return .{ .refused = decodeFailure(e, "malformed filter", "malformed filter") };
    // Honouring it would mean skipping the unindexed tail, which this
    // engine has no way to do; ignoring it would return points the client
    // asked not to see. Same rule as `hnsw_config.on_disk`: refused by
    // name rather than silently degraded.
    if (q.params.indexed_only) return refuse(.unimplemented, "params.indexed_only");
    if (q.with_vectors) return refuse(.unimplemented, "vector retrieval in results (phase 2)");

    if (q.prefetch_len > 0) return fusedSearchOne(ctx, coll, q, want);
    const query = q.query orelse return refuse(.invalid_argument, "query is required");
    const nearest = switch (query) {
        .nearest => |near| near,
        .text => |tq| return textSearchOne(ctx, coll, q, tq, filter_opt, want),
        .fusion => return refuse(.invalid_argument, "a fusion query needs prefetch stages to fuse"),
        .mmr => |m| return mmrSearchOne(ctx, coll, q, m, want),
        .formula => return refuse(.invalid_argument, "Validation failed: cannot apply Formula without prefetches"),
        .sample => return sampleSearchOne(ctx, coll, filter_opt, want),
        .order_by => |ob| return orderSearchOne(ctx, coll, ob, filter_opt, want),
    };
    if (nearest == .sparse) return sparseSearchOne(ctx, coll, q, nearest.sparse, filter_opt, want);
    // The dense space by its name, or unnamed; Qdrant's message otherwise.
    if (q.using) |name| {
        if (name.len > 0 and !std.mem.eql(u8, name, coll.config.dense_name)) {
            return refuse(.invalid_argument, "Wrong input: Not existing vector name");
        }
    }
    const raw: []f32 = switch (nearest) {
        .dense => |dense| blk: {
            if (dense.dim() != coll.config.dim) {
                return refuse(.invalid_argument, "query dimension does not match collection");
            }
            const raw = ctx.workspace.query[0..coll.config.dim];
            _ = dense.copyInto(raw) catch return refuse(.invalid_argument, "query vector too large");
            break :blk raw;
        },
        // A dense query against a multivector collection is a set of one,
        // as in Qdrant; a multivector against a dense one is refused.
        .multi => |mv| blk: {
            if (coll.multi == null) return refuse(.invalid_argument, "Wrong input: a multivector query against a vector that is not one");
            const buf = ctx.workspace.ensureMulti(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
            const n = mv.copyInto(buf, coll.config.dim) catch return refuse(.invalid_argument, "malformed multivector query");
            break :blk buf[0..n];
        },
        .sparse => unreachable,
        .id => return refuse(.unimplemented, "query by point id (phase 2)"),
        .none => return refuse(.invalid_argument, "query.nearest.dense is required"),
    };

    // Decode into workspace, then preprocess exactly as ingest did.
    //
    // "Exactly as ingest did" is per *datatype*, not per metric
    // (`dist/datatype.zig`): a uint8 cosine collection stores raw bytes
    // and divides by the norms per comparison, because unit-vector
    // components truncate to 0 or 1 in a byte. Normalising the query
    // here anyway did just that: `Probe.init` converted the unit query to
    // u8, every component but the largest became 0, and every score was 0
    // (or NaN-guarded to 0). `Collection.prepareQuery` is the same funnel
    // for the in-process callers.
    // A NaN score compares false both ways in the heaps (`heap.zig`
    // `better`), so one non-finite component poisons the whole result
    // set. Qdrant refuses these too.
    if (!allFinite(raw)) return refuse(.invalid_argument, "query vector contains a NaN or infinite component");
    // Each sub-vector of a multivector, as ingest did.
    var i: usize = 0;
    while (i < raw.len) : (i += coll.config.dim) _ = dist.norm.preprocessInPlace(coll.config.datatype, coll.config.metric, raw[i .. i + coll.config.dim]);

    // A query is as good a reason to start the build as a poll is. Builds
    // used to start only from `Collections/Get`, because that is what
    // bfb's `wait_index` loop calls; with `--skip-wait-index --search`
    // nothing ever called it, so the collection answered every query by
    // brute force for the whole run and reported Yellow throughout. One
    // atomic load per query when the index is already `.ready` or
    // `.building`, which is the steady state; the spawn happens once.
    //
    // Only for a query that would *use* the graph. An `exact` query never
    // does, and W9 (`--search-exact`) is the bandwidth measurement: a
    // background build it did not ask for, running on `build_threads`
    // cores while it scans, is exactly the confound §7.1 forbids.
    // §2: `params.hnsw_ef` and `params.exact` are the two knobs bfb sets.
    // `exact` forces brute force, it is the recall ground truth (§6.5) and
    // W9's benchmark, so the approximate path must never serve it.
    //
    // Not the only reason for a plain scan: Qdrant 1.19 answers an
    // unfiltered query with a plain scan whenever the collection is
    // smaller than `hnsw_config.full_scan_threshold` (`fullScanPreferred`
    // below), and a comparison of Qdrant-exact against strawmann-
    // approximate on a small collection is not a comparison of engines.
    // `m: 0` has no main graph, so an unfiltered query scans
    // (`hnsw.Index.searchBlocks`), and so does a filter the block walk below
    // cannot start on.
    const no_main_graph = coll.config.hnsw_m == 0;
    var exact = q.params.exact or fullScanPreferred(coll) or (no_main_graph and filter_opt == null);
    // The build trigger keys on the *computed* `exact`, not the flag: a
    // collection under the full-scan threshold would never use the graph
    // either, and spawning a build for it is the same confound.
    if (!exact and coll.count() > 0) ctx.engine.ensureIndexBuilding(coll);
    //
    // `hnsw_ef` is client-controlled and must be clamped to the preallocated
    // scratch. §6.3 forbids allocating on the query path, so the frontier
    // and result heaps are sized once at `Workspace.max_ef`; an unclamped
    // `hnsw_ef` of 10^9 would index past them. §4's sweep tops out at
    // ef=512, so the ceiling is far above any legitimate request.
    //
    // Absent means the collection's `ef_construct`, which is Qdrant's
    // rule (`HnswGraphConfig::new`: `ef: ef_construct`; then
    // `search_with_graph`: `params.hnsw_ef.unwrap_or(self.config.ef)`,
    // then `max(ef, top)`, VERIFIED in `lib/segment/src/index/hnsw_index/`).
    // It was 128 here, so a query with no `hnsw_ef` ran at a width
    // unrelated to how the graph was built and different from what
    // Qdrant would use for the same request, a recall difference with no
    // flag behind it.
    const ef = effectiveEf(q.params.hnsw_ef, coll.config.hnsw_ef_construct, want);
    var top = index.TopK.init(ctx.workspace.results, want);

    // The filter, as the traversal's admission predicate, or, when scoring
    // the matching set outright is cheaper, as the whole search
    // (`filteredPlan`). `select` verified every admitted point against its
    // blob, so the plain path is exact over the set.
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| {
        pred = prepared.filter;
        if (no_main_graph and prepared.selected == null) exact = true;
        if (prepared.selected) |n| {
            const m0 = coll.config.hnsw_m * 2;
            // Without a main graph, only a payload block links the matching
            // set, and a value is a block from `full_scan_threshold` points
            // up: below that Qdrant's own planner scans too.
            const plan: FilteredPlan = if (exact)
                .scan
            else if (no_main_graph)
                (if (n < fullScanThresholdPoints(coll)) .scan else .walk)
            else
                ctx.engine.filtered_plan orelse filteredPlan(n, prepared.bound, ef, m0, coll.config.dim);
            switch (plan) {
                .scan => {
                    core.collection.searchSelected(coll, raw, ctx.workspace.filter_bits, @intCast(prepared.bound), &top);
                    return .{ .hits = top.finish() };
                },
                .two_hop => pred.?.two_hop = true,
                .walk => {},
            }
        }
    }

    // findings 10: concurrent exact scans of a 6 GB arena share no cache
    // lines, so separate requests' queries share one pass instead. Unfiltered
    // only; a filtered exact query scans the ordinary way.
    if (exact and pred == null and ctx.engine.exact_gather and
        core.collection.exact_gather.applies(coll))
    {
        ctx.workspace.ensureGather(ctx.engine.alloc, coll) catch
            return refuse(.internal, "workspace allocation failed");
        const scratch: core.collection.ExactGather.Scratch = .{
            .probe = ctx.workspace.gather_probe,
            .parts = ctx.workspace.gather_results,
        };
        if (core.collection.exact_gather.search(coll, raw, scratch, &top)) |_| {
            _ = exact_queries_gathered.fetchAdd(1, .monotonic);
            return .{ .hits = top.finish() };
        }
    }

    if (coll.quant.load(.acquire) != null and !exact) {
        // §6.7's two-stage path. `rescore` absent means the collection
        // default, which is on: silently skipping it would report a recall
        // the configuration cannot deliver (see the measured frontier in
        // core/collection.zig).
        const qp = core.quantized_search.QuantParams{
            .use = if (q.params.quantization.ignore orelse false) .ignore else .use,
            .rescore = q.params.quantization.rescore orelse defaultRescore(coll),
            .oversampling = q.params.quantization.oversampling orelse 1.0,
            .rescore_prefetch = ctx.engine.rescore_prefetch,
        };
        ctx.workspace.ensureQuant(ctx.engine.alloc, coll.config.dim) catch
            return refuse(.internal, "workspace allocation failed");
        core.quantized_search.searchQuantized(
            coll,
            .{ .query = raw, .ef = ef, .limit = want, .quant = qp, .filter = pred },
            ctx.workspace.searchScratch(ctx.engine.alloc),
            &top,
        ) catch return refuse(.internal, "quantized search failed");
    } else {
        core.collection.searchFiltered(coll, raw, ef, if (exact) .exact else .approximate, ctx.workspace.hnsw, pred, &top);
    }
    return .{ .hits = top.finish() };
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
    if (field.len == 0) return refuse(.invalid_argument, "A text query needs `using` to name the payload field to search");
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
        error.NoTextIndex => refuse(.invalid_argument, "A text query needs a scoring text index on the field `using` names, which has none"),
        error.InvalidUtf8 => refuse(.invalid_argument, "text query is not valid UTF-8"),
        error.OutOfMemory => refuse(.resource_exhausted, "out of memory scoring a text query"),
    };
    return .{ .hits = top.finish() };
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
fn dbsfNormalise(c: []index.Candidate) void {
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

pub const dbsfNormaliseForTest = dbsfNormalise;

/// Each prefetch stage searched as a query of its own (`searchOne`), its
/// ranking kept with the scores its client would see, then fused as Qdrant's
/// `fusion_rescore`: RRF by rank, DBSF by normalised score, summed per point.
/// One level of prefetch; the query's filter applies to every stage, as
/// Qdrant merges it into them.
fn fusedSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    const query = q.query orelse return refuse(.unimplemented, "prefetch stages without a query (ordering by id)");
    const fusion = switch (query) {
        .fusion => |f| f,
        .formula => |bytes| return formulaSearchOne(ctx, coll, q, bytes, want),
        .sample => return sampleOverStages(ctx, coll, q, want),
        .order_by => |ob| return orderOverStages(ctx, coll, q, ob, want),
        else => return refuse(.unimplemented, "rescoring prefetched candidates with a vector or text query"),
    };
    const n = q.prefetch_len;
    const k: u32 = fusion.k orelse default_rrf_k;
    if (fusion.kind == .rrf) {
        if (k == 0) return refuse(.invalid_argument, "RRF `k` must be at least 1");
        if (fusion.weightsSlice()) |w| if (w.len != n) {
            return refuse(.invalid_argument, "Number of weights in RRF should match number of pre-fetches");
        };
    }
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    var total: usize = 0;
    for (0..n) |i| {
        const run = switch (runStage(ctx, coll, q, i)) {
            .hits => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        const from = total;
        for (run.hits) |c| {
            buf[total] = .{ .id = c.id, .score = reportedScore(coll, run.stage, c.score) };
            total += 1;
        }
        const ranked = buf[from..total];
        switch (fusion.kind) {
            .rrf => {
                const weight: f32 = if (fusion.weightsSlice()) |w| w[i] else 1.0;
                for (ranked, 0..) |*c, pos| c.score = rrfPositionScore(pos, k, weight);
            },
            .dbsf => {
                dbsfNormalise(ranked);
                const weight: f32 = if (i < fusion.weights_len) fusion.weights[i] else 1.0;
                for (ranked) |*c| c.score *= weight;
            },
        }
    }
    // Summed per point: sorted by id, each run one point.
    const all = buf[0..total];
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
    return .{ .hits = top.finish() };
}

/// One prefetch stage of `q`, as every query over stages runs it: the root
/// filter pushed down, the stage's limit bounded by the page.
fn runStage(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, i: usize) union(enum) { hits: struct { stage: msg.QueryPoints, hits: []index.Candidate }, refused: QueryFailure } {
    var stage = q.prefetchStage(i) catch |e| return .{ .refused = decodeFailure(e, "malformed prefetch stage", "malformed prefetch stage") };
    if (stage.score_threshold != null) return .{ .refused = .{ .status = .unimplemented, .message = "a prefetch stage's score_threshold" } };
    if (stage.filter_raw != null and q.filter_raw != null) return .{ .refused = .{ .status = .unimplemented, .message = "a filter on both a prefetch stage and its query" } };
    if (stage.filter_raw == null) stage.filter_raw = q.filter_raw;
    const stage_want = std.math.cast(usize, stage.limit) orelse Workspace.max_limit + 1;
    if (stage_want > Workspace.max_limit) return .{ .refused = .{ .status = .invalid_argument, .message = "prefetch limit past the page bound" } };
    return switch (searchOne(ctx, coll, stage, stage_want)) {
        .hits => |h| .{ .hits = .{ .stage = stage, .hits = h } },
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
fn distinctStageHits(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints) union(enum) { hits: []index.Candidate, refused: QueryFailure } {
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc) catch return .{ .refused = .{ .status = .internal, .message = "workspace allocation failed" } };
    var total: usize = 0;
    for (0..q.prefetch_len) |i| {
        const run = switch (runStage(ctx, coll, q, i)) {
            .hits => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        @memcpy(buf[total..][0..run.hits.len], run.hits);
        total += run.hits.len;
    }
    const all = buf[0..total];
    sortById(all);
    var distinct: usize = 0;
    for (all, 0..) |c, i| {
        if (i > 0 and c.id == all[i - 1].id) continue;
        all[distinct] = c;
        distinct += 1;
    }
    return .{ .hits = all[0..distinct] };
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
    return .{ .hits = ws.results[0..picks.len] };
}

/// `sample: random` over prefetch stages: Qdrant samples the points the
/// stages returned (a scroll filtered to their ids), each once, scored 1.
fn sampleOverStages(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    const ws = &ctx.workspace;
    ws.ensureSample(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const all = switch (distinctStageHits(ctx, coll, q)) {
        .hits => |h| h,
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
    return .{ .hits = ws.results[0..n] };
}

/// A formula over the points its prefetch stages return
/// (`core/formula.zig`): each point once, scored by the expression over its
/// stage scores (as each stage reports them) and its payload. A point the
/// formula cannot score fails the query, as in Qdrant.
fn formulaSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, bytes: []const u8, want: usize) Searched {
    var f: core.formula.Formula = .{};
    msg.decodeFormula(bytes, &f) catch |e| return .{ .refused = decodeFailure(e, "malformed formula", "malformed formula") };
    if (f.conds.hasText()) coll.payload.bindText(&f.conds);
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    // Each hit's stage in the id's high bits would not fit a u32; the
    // stage rides in the candidate order instead: `stage_of[k]` for `buf[k]`.
    var stage_of: [msg.max_prefetch * Workspace.max_limit]u8 = undefined;
    var total: usize = 0;
    for (0..q.prefetch_len) |i| {
        const run = switch (runStage(ctx, coll, q, i)) {
            .hits => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        for (run.hits) |c| {
            buf[total] = .{ .id = c.id, .score = reportedScore(coll, run.stage, c.score) };
            stage_of[total] = @intCast(i);
            total += 1;
        }
    }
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
    return .{ .hits = top.finish() };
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
/// nearest (the request's `limit` by default), then greedily the one with
/// the best `lambda * relevance - (1 - lambda) * max similarity to those
/// already picked`, `lambda = 1 - diversity`. Relevance is each candidate's
/// score against the query and similarity is between stored vectors, both
/// in the metric's internal score. Ties go to the last candidate in
/// Qdrant's order, which moves the last remaining candidate into a picked
/// one's place. Each point keeps its nearest score.
fn mmrSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, m: msg.Mmr, want: usize) Searched {
    if (coll.multi != null) return refuse(.unimplemented, "MMR over a multivector");
    if (q.score_threshold != null) return refuse(.unimplemented, "score_threshold with an MMR query");
    if (m.nearest == .sparse) return refuse(.unimplemented, "MMR over a sparse vector");
    const diversity: f32 = m.diversity orelse 0.5;
    if (!(diversity >= 0 and diversity <= 1)) return refuse(.invalid_argument, "MMR diversity must be in [0, 1]");
    const lambda = 1.0 - diversity;
    const cands_want: usize = m.candidates_limit orelse std.math.cast(u32, q.limit) orelse Workspace.max_limit + 1;
    if (cands_want > Workspace.max_limit) return refuse(.invalid_argument, "MMR candidates_limit past the page bound");
    var stage = q;
    stage.query = .{ .nearest = m.nearest };
    stage.limit = cands_want;
    stage.offset = 0;
    const hits = switch (searchOne(ctx, coll, stage, cands_want)) {
        .hits => |h| h,
        .refused => |r| return .{ .refused = r },
    };
    const n = hits.len;
    if (n < 2 or want == 0) return .{ .hits = hits[0..@min(n, want)] };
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
            const sim = core.collection.scoreStored(coll, cands[c].id, cands[chosen].id);
            if (picked == 1 or sim > max_sim[c].score) max_sim[c].score = sim;
        }
    }
    return .{ .hits = out[0..picked] };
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
    return .{ .hits = top.finish() };
}

fn isSampleQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .sample else false;
}

pub fn isOrderQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .order_by else false;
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
        const query = q.query orelse return .metric;
        return switch (query) {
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
    try std.testing.expectEqual(ScoreKind.metric, ScoreKind.of(.{}));
    var coll: core.Collection = undefined;
    coll.config.metric = .euclid;
    try std.testing.expect(passesThreshold(&coll, fusion, 0.9));
    try std.testing.expect(!passesThreshold(&coll, fusion, 0.1));
    try std.testing.expect(passesThreshold(&coll, sample, 0));
}

/// The score a client sees.
fn reportedScore(coll: *const core.Collection, q: msg.QueryPoints, internal: f32) f32 {
    return switch (ScoreKind.of(q)) {
        .metric => coll.config.metric.postprocess(internal),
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
    return if (kind == .metric and coll.config.metric.postprocessReversesOrder())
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
    const offset: usize = @intCast(q.offset);
    const start = @min(offset, results.len);

    // The response arena is fixed (`Config.response_buffer`, 256 KiB by
    // default) and a batch of large limits can exceed it. Checked before
    // any of this query's points are written, so the answer is the same
    // RESOURCE_EXHAUSTED naming the limit that an oversized request gets,
    // not an INTERNAL "response buffer overflow" that reads as a bug.
    // Payloads are the one part of a point with no fixed bound, so they are
    // summed here rather than priced into `maxEncodedSize`.
    var payload_bytes: usize = 0;
    if (q.with_payload) {
        for (results[start..]) |c| payload_bytes += msg.payloadEncodedBound(coll.payload.get(c.id));
    }
    // Order values are priced as payloads are, by the query that has them.
    if (order_values.len > 0) payload_bytes += (results.len - start) * msg.order_value_max;
    if (!queryBatchFits(w.buf.len - w.pos, results.len - start, payload_bytes)) {
        return .{ .status = .resource_exhausted, .message = "QueryBatch response would exceed the response buffer; lower limit or batch size, or raise the server's response_buffer" };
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
        resp.point(.{
            .id = toPointId(ext, &uuid_buf),
            .score = reportedScore(coll, q, c.score),
            .version = 0,
            .payload = if (q.with_payload) coll.payload.get(c.id) else &.{},
            .order_value = if (order_values.len > 0) order_values[i] else null,
        }) catch {
            return overflow;
        };
    }
    if (batch) |b| resp.endBatch(b) catch return overflow;
    return null;
}

/// Exact queries answered through `collection.exact_gather`, for the tests
/// that pin `--exact-gather` on and off.
pub var exact_queries_gathered: std.atomic.Value(u64) = .init(0);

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
