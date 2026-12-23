//! `qdrant.Points/Query`, and one query searched: the dispatch by its kind and
//! the prefetch stages, which are queries of their own.

const std = @import("std");
const core = @import("../core/core.zig");
const msg = @import("../proto/messages.zig");
const wire = @import("../wire.zig");
const server = @import("../net/server.zig");
const example_inputs = @import("example_inputs.zig");
const output = @import("output.zig");
const order_mod = @import("order.zig");
const orderValuesOf = order_mod.orderValuesOf;
const predicate_mod = @import("predicate.zig");
const PredicateState = predicate_mod.PredicateState;
const requestPredicate = predicate_mod.requestPredicate;
const reply_mod = @import("reply.zig");
const Searched = reply_mod.Searched;
const Refusable = reply_mod.Refusable;
const err = reply_mod.err;
const notFound = reply_mod.notFound;
const decodeErr = reply_mod.decodeErr;
const decodeFailure = reply_mod.decodeFailure;
const QueryFailure = reply_mod.QueryFailure;
const refuse = reply_mod.refuse;
const Context = @import("engine.zig").Context;
const workspace_mod = @import("workspace.zig");
const Workspace = workspace_mod.Workspace;
const max_limit_text = workspace_mod.max_limit_text;
const pageWant = workspace_mod.pageWant;
const fusion_mod = @import("fusion.zig");
const Stages = fusion_mod.Stages;
const CandidateSet = fusion_mod.CandidateSet;
const response = @import("query_response.zig");
const encodeOne = response.encodeOne;
const reportedScore = response.reportedScore;
const passesThreshold = response.passesThreshold;
const dense_search = @import("dense_search.zig");
const examples = @import("examples.zig");
const formula_search = @import("formula_search.zig");
const Mmr = @import("mmr.zig").Mmr;
const postings_search = @import("postings_search.zig");
const limits = @import("limits.zig");
const sample = @import("sample.zig");
const betweenReads = @import("checkpoint.zig").betweenReads;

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
    if (strictRefusal(coll, q)) |f| return err(req, f.status, f.message);
    if (!limits.rate(coll, false, example_inputs.queryCost(coll, q))) return err(req, .resource_exhausted, "read rate limit exceeded");
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");
    const want = pageWant(q.limit, q.offset) orelse
        return err(req, .invalid_argument, "limit + offset exceeds this server's maximum of " ++ max_limit_text);
    const results = switch (searchOne(ctx, req, q.timeout, coll, q, want)) {
        .ok => |hits| hits,
        .refused => |f| return err(req, f.status, f.message),
    };
    var w = wire.Writer.init(out.available());
    var resp = msg.QueryBatchResponseWriter{ .w = &w, .flat = true };
    if (encodeOne(coll, q, results, orderValuesOf(ctx, q, results), &w, &resp)) |f| return err(req, f.status, f.message);
    return reply_mod.queryResult(req, out.commit(w.pos), q.timeout);
}

/// Validate one query and search it into this worker's result heap. Returns
/// the ranked candidates, or why the query was refused. Everything about the
/// query but the response encoding, so a fanned-out batch and the sequential
/// path answer a query identically.
///
/// An upsert between two reads of a point can make a hit that never was: a
/// filter saw the old payload, and the score the new vector or, over prefetch
/// stages, the new payload. The whole query then runs again, its stages with
/// it, until none of its hits was overwritten meanwhile, `req` has spent
/// `timeout` or `max_repeats` is reached. SetPayload changes no vector and
/// repeats nothing. The payload a hit is returned with is read later still
/// (docs/model-testing.md).
pub fn searchOne(ctx: *Context, req: *const server.Request, timeout: ?u64, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    if (!readsTwice(&q)) return searchOnce(ctx, coll, q, want);
    for (0..max_repeats) |_| {
        const since = coll.changes.mark();
        const found = searchOnce(ctx, coll, q, want);
        switch (found) {
            .ok => |hits| {
                if (!coll.changes.any(since)) return found;
                for (hits) |hit| {
                    if (core.Changes.touched(since, coll.pointVersion(hit.id))) break;
                } else return found;
            },
            // A vector went missing under the search (`Mmr.pick`).
            .refused => |f| if (f.status != .aborted) return found,
        }
        if (reply_mod.expired(req, timeout)) return found;
    }
    return searchOnce(ctx, coll, q, want);
}

/// Why strict mode refuses `q` or a prefetch stage of it, each checked on its
/// filter as the client sent it. Before the read rate is charged, as Qdrant:
/// a refused query costs nothing.
pub fn strictRefusal(coll: *core.Collection, q: msg.QueryPoints) ?QueryFailure {
    if (coll.config.strict_enabled != true) return null;
    if (coll.exceedsQueryLimit(q.limit)) return .{ .status = .invalid_argument, .message = "limit exceeds strict_mode_config.max_query_limit" };
    const own = q.filter() catch |e| return decodeFailure(e, "malformed filter", "malformed filter");
    if (limits.query(coll, q, &own)) |reason| return .{ .status = .invalid_argument, .message = reason };
    // The search refuses a deeper one.
    if (q.depth >= msg.QueryPoints.max_depth) return null;
    for (0..q.prefetch_len) |i| {
        const stage = q.prefetchStage(i) catch |e| return decodeFailure(e, "malformed prefetch stage", "malformed prefetch stage");
        if (strictRefusal(coll, stage)) |f| return f;
    }
    return null;
}

/// Whether the query chooses points by one read of them and scores or
/// compares them by another: a payload filter and then the vector, MMR's
/// nearest points and then their vectors, a stage's score and then a formula
/// over the payload.
fn readsTwice(q: *const msg.QueryPoints) bool {
    if (q.query) |mode| switch (mode) {
        .mmr, .formula => return true,
        .sample, .order_by => if (q.prefetch_len == 0) return false,
        .nearest, .examples, .text, .fusion => {},
    } else if (q.prefetch_len == 0) return false;
    if (q.filter_raw) |raw| if (raw.len != 0) return true;
    for (0..q.prefetch_len) |i| {
        const stage = q.prefetchStage(i) catch {
            // The search refuses the stage itself.
            _ = msg.takeInvalidDetail();
            return false;
        };
        if (readsTwice(&stage)) return true;
    }
    return false;
}

/// Clients that overwrite the hits faster than a search takes could repeat it
/// for ever. The answer after this many attempts stands as it is.
pub const max_repeats = 16;

/// Aligned because the graph walk is inlined here: see `dot_f32.Dot.call`. Not
/// inlined itself, or the walk would move into `searchOne`, which is not.
noinline fn searchOnce(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) align(64) Searched {
    if (q.lookup) |l| {
        const other = ctx.engine.acquire(l.collection) orelse return refuse(.not_found, "lookup collection not found");
        other.release();
    }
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
    if (q.params.idf_corpus != null) {
        const space = coll.vectorColumn(q.using orelse "") orelse return refuse(.invalid_argument, "IDF corpus requires a sparse vector");
        if (space != .sparse or coll.sparse.?.modifier != .idf) return refuse(.invalid_argument, "IDF corpus requires an IDF sparse index");
        if (query == .nearest) return examples.run(ctx, coll, q, filter_opt, want, null);
    }
    const nearest = switch (query) {
        .examples => return examples.run(ctx, coll, q, filter_opt, want, null),
        .nearest => |near| if (near == .id) return examples.run(ctx, coll, q, filter_opt, want, null) else near,
        .text => |tq| return postings_search.textSearchOne(ctx, coll, q, tq, filter_opt, want),
        .fusion => return refuse(.invalid_argument, "a fusion query needs prefetch stages to fuse"),
        .mmr => |m| return mmrSearchOne(ctx, coll, q, m, want),
        .formula => return refuse(.invalid_argument, "Validation failed: cannot apply Formula without prefetches"),
        .sample => return sample.sampleSearchOne(ctx, coll, filter_opt, want),
        .order_by => |ob| return order_mod.orderSearchOne(ctx, coll, ob, filter_opt, want),
    };
    if (coll.vectorColumn(q.using orelse "")) |space| if (space == .extra) return examples.run(ctx, coll, q, filter_opt, want, null);
    if (nearest == .sparse) return postings_search.sparseSearchOne(ctx, coll, q, nearest.sparse, filter_opt, want);
    return dense_search.run(ctx, coll, q, nearest, filter_opt, want);
}

/// Each prefetch stage searched as a query of its own (`searchOnce`), its
/// ranking kept with the scores its client would see, then fused as Qdrant's
/// `fusion_rescore`: RRF by rank, DBSF by normalised score, summed per point.
/// Each level pushes its filter into every child before ranking candidates.
fn fusedSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    const query = q.query orelse return refuse(.invalid_argument, "a query is needed to merge prefetch stages");
    const fusion = switch (query) {
        .fusion => |f| f,
        .formula => |bytes| {
            var f: core.formula.Formula = .{};
            if (formula_search.prepareFormula(coll, bytes, &f)) |failure| return .{ .refused = failure };
            return switch (collectStages(ctx, coll, q)) {
                .ok => |stages| formula_search.formulaOverStages(ctx, coll, &f, &stages, want),
                .refused => |r| .{ .refused = r },
            };
        },
        .sample => return sample.sampleOverHits(ctx, distinctStageHits(ctx, coll, q), want),
        .order_by => |ob| return order_mod.orderOverHits(ctx, coll, ob, distinctStageHits(ctx, coll, q), want),
        .examples, .nearest => {
            const hits = switch (distinctStageHits(ctx, coll, q)) {
                .ok => |hits| hits,
                .refused => |failure| return .{ .refused = failure },
            };
            return examples.run(ctx, coll, q, null, want, hits);
        },
        .text => |tq| {
            const hits = switch (distinctStageHits(ctx, coll, q)) {
                .ok => |h| h,
                .refused => |r| return .{ .refused = r },
            };
            const only = CandidateSet{ .hits = hits };
            const previous = ctx.workspace.prefetch_filter;
            ctx.workspace.prefetch_filter = .{ .ctx = &only, .pred = CandidateSet.admits };
            defer ctx.workspace.prefetch_filter = previous;
            return postings_search.textSearchOne(ctx, coll, q, tq, null, want);
        },
        .mmr => |m| return mmrSearchOne(ctx, coll, q, m, want),
    };
    if (fusion_mod.checkFusion(&fusion, q.prefetch_len)) |failure| return .{ .refused = failure };
    return switch (collectStages(ctx, coll, q)) {
        .ok => |stages| fusion_mod.fuse(ctx, &fusion, &stages, want),
        .refused => |r| .{ .refused = r },
    };
}

/// A stage borrows the result heap until the next search. Copy it once
/// with its reported scores and remember the boundary even for empty stages.
fn collectStages(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints) Refusable(Stages) {
    if (q.depth >= msg.QueryPoints.max_depth) return .{ .refused = .{ .status = .invalid_argument, .message = "prefetch nesting exceeds four levels" } };
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc, q.depth) catch
        return .{ .refused = .{ .status = .internal, .message = "workspace allocation failed" } };
    // Resolve exclusions across the whole query before any stage takes its top k.
    var excluded: example_inputs.Exclusions = .{ .coll = coll, .alloc = ctx.engine.alloc };
    defer excluded.deinit();
    // SAFETY: every element of the active slice is decoded before searching.
    var decoded: [msg.max_prefetch]msg.QueryPoints = undefined;
    const queries = decoded[0..q.prefetch_len];
    for (queries, 0..) |*stage, i| {
        stage.* = q.prefetchStage(i) catch |e| return .{ .refused = decodeFailure(e, "malformed prefetch stage", "malformed prefetch stage") };
    }
    if (q.depth == 0) excluded.collect(q, queries) catch |e| return .{ .refused = switch (e) {
        error.OutOfMemory => .{ .status = .resource_exhausted, .message = "example allocation failed" },
        else => decodeFailure(e, "invalid example", "malformed example"),
    } };
    if (q.depth == 0) ctx.workspace.prefetch_filter = excluded.filter();
    defer if (q.depth == 0) {
        ctx.workspace.prefetch_filter = null;
    };

    var stages: Stages = .{ .hits = buf, .len = q.prefetch_len };
    var total: usize = 0;
    for (queries, 0..) |*query, i| {
        const stage = switch (runStage(ctx, coll, q, query)) {
            .ok => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        for (stage) |c| {
            if (!passesThreshold(coll, query.*, c.score)) continue;
            buf[total] = .{ .id = c.id, .score = reportedScore(coll, query.*, c.score) };
            total += 1;
        }
        stages.starts[i + 1] = total;
    }
    stages.hits = buf[0..total];
    betweenReads(coll);
    return .{ .ok = stages };
}

/// One prefetch stage of `q`, as every query over stages runs it: the root
/// filter pushed down, the stage's limit bounded by the page.
fn runStage(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, stage: *msg.QueryPoints) Searched {
    const original = stage.filter_raw;
    defer stage.filter_raw = original;
    var combined: ?[]u8 = null;
    defer if (combined) |bytes| ctx.engine.alloc.free(bytes);
    if (q.filter_raw) |outer| {
        if (stage.filter_raw) |inner| {
            // Two must/filter clauses preserve each filter's independent should conditions.
            combined = ctx.engine.alloc.alloc(u8, outer.len + inner.len + 32) catch return refuse(.resource_exhausted, "filter allocation failed");
            var w = wire.Writer.init(combined.?);
            for ([_][]const u8{ outer, inner }) |raw| {
                const clause = w.beginNested(2, 5) catch return refuse(.resource_exhausted, "combined filter too large");
                w.writeStringField(4, raw) catch return refuse(.resource_exhausted, "combined filter too large");
                if (raw.len == 0) w.raw("\x22\x00") catch return refuse(.resource_exhausted, "combined filter too large");
                w.endNested(clause) catch return refuse(.resource_exhausted, "combined filter too large");
            }
            stage.filter_raw = w.written();
        } else stage.filter_raw = outer;
    }
    const stage_want = std.math.cast(usize, stage.limit *| q.prefetch_limit_scale) orelse Workspace.max_limit + 1;
    if (stage_want > Workspace.max_limit) return .{ .refused = .{ .status = .invalid_argument, .message = "prefetch limit past the page bound" } };
    return searchOnce(ctx, coll, stage.*, stage_want);
}

/// Every point `q`'s prefetch stages return, once each, sorted by id, in
/// the fusion buffer: what `sample` and `order_by` over stages read.
fn distinctStageHits(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints) Searched {
    return switch (collectStages(ctx, coll, q)) {
        .ok => |stages| .{ .ok = stages.distinct() },
        .refused => |r| .{ .refused = r },
    };
}

/// `Mmr` over the nearest points, which are searched here.
fn mmrSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, m: msg.Mmr, want: usize) Searched {
    const mmr = switch (Mmr.init(coll, q, m, want)) {
        .ok => |v| v,
        .refused => |r| return .{ .refused = r },
    };
    var stage = q;
    stage.query = .{ .nearest = m.nearest };
    stage.offset = 0;
    return switch (searchOnce(ctx, coll, stage, mmr.candidates)) {
        .ok => |hits| {
            betweenReads(coll);
            return mmr.pick(ctx, coll, hits, want);
        },
        .refused => |r| .{ .refused = r },
    };
}

test "searchOnce starts on a cache line (findings 69)" {
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&searchOnce) % 64);
}
