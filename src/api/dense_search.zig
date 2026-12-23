//! Dense query preparation, planning and execution.
const std = @import("std");
const proto = @import("../proto/proto.zig");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const dist = @import("../dist/dist.zig");
const msg = proto.messages;
const engine_mod = @import("engine.zig");
const reply_mod = @import("reply.zig");
const Context = engine_mod.Context;
const FilteredPlan = engine_mod.FilteredPlan;
const plan_mod = @import("plan.zig");
const fullScanPreferred = plan_mod.fullScanPreferred;
const effectiveEf = plan_mod.effectiveEf;
const QueryFailure = reply_mod.QueryFailure;
const predicate_mod = @import("predicate.zig");
const points_mod = @import("points.zig");
const PredicateState = predicate_mod.PredicateState;
const Searched = reply_mod.Searched;
const allFinite = points_mod.allFinite;
const refuse = reply_mod.refuse;
const requestPredicate = predicate_mod.requestPredicate;
const narrow = predicate_mod.narrow;

/// Qdrant's default when a request does not say: rescore on, except for
/// TurboQuant at 4 bits (`quantized_vectors.rs:198-203`), whose scores it
/// serves as they are.
fn defaultRescore(coll: *const core.Collection) bool {
    return switch (coll.quant_mode) {
        .turbo => |bits| bits != .b4,
        else => true,
    };
}

/// Exact queries answered through `collection.exact_gather`, for the tests
/// that pin `--exact-gather` on and off.
pub var exact_queries_gathered: std.atomic.Value(u64) = .init(0);

/// Shared by gathered batches and ordinary requests. Decode into
/// worker-owned scratch before applying the storage datatype's preprocessing.
pub fn prepareDense(coll: *const core.Collection, dense: msg.DenseVector, raw: []f32) ?QueryFailure {
    if (dense.dim() != coll.config.dim) return .{ .status = .invalid_argument, .message = "query dimension does not match collection" };
    _ = dense.copyInto(raw) catch return .{ .status = .invalid_argument, .message = "query vector too large" };
    return preprocess(coll, raw);
}

pub fn preprocess(coll: *const core.Collection, raw: []f32) ?QueryFailure {
    if (!allFinite(raw)) return .{ .status = .invalid_argument, .message = "query vector contains a NaN or infinite component" };
    const dim = coll.config.dim;
    var i: usize = 0;
    while (i < raw.len) : (i += dim) _ = dist.norm.preprocessInPlace(coll.config.datatype, coll.config.metric, raw[i .. i + dim]);
    if (coll.multi != null) core.multivector.convert(coll.config.datatype, raw);
    return null;
}

const DenseOnly = struct {
    coll: *const core.Collection,
    inner: ?index.hnsw.Index.Filter,

    fn admits(ptr: *const anyopaque, off: u32) bool {
        const gate: *const DenseOnly = @ptrCast(@alignCast(ptr));
        return gate.coll.hasDense(off) and (if (gate.inner) |f| f.admits(off) else true);
    }
};

const Plan = union(enum) {
    selected: u32,
    exact,
    approximate,
    quantized: core.quantized_search.QuantParams,
};

pub fn run(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, nearest: msg.VectorInput, filter_opt: ?core.payload.Filter, want: usize) align(64) Searched {
    if (!coll.config.has_dense) return refuse(.invalid_argument, "collection has no dense vector");
    // The dense space by its name, or unnamed; Qdrant's message otherwise.
    if (!std.mem.eql(u8, q.using orelse "", coll.config.dense_name))
        return refuse(.invalid_argument, "Wrong input: Not existing vector name");
    const raw: []f32 = switch (nearest) {
        .dense => |dense| blk: {
            const raw = ctx.workspace.query[0..coll.config.dim];
            if (prepareDense(coll, dense, raw)) |failure| return .{ .refused = failure };
            break :blk raw;
        },
        // A dense query against a multivector collection is a set of one,
        // as in Qdrant; a multivector against a dense one is refused.
        .multi => |mv| blk: {
            if (coll.multi == null) return refuse(.invalid_argument, "Wrong input: a multivector query against a vector that is not one");
            const buf = ctx.workspace.ensureMulti(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
            const n = mv.copyInto(buf, coll.config.dim) catch return refuse(.invalid_argument, "malformed multivector query");
            if (preprocess(coll, buf[0..n])) |failure| return .{ .refused = failure };
            break :blk buf[0..n];
        },
        .sparse => unreachable,
        .id => unreachable, // resolved by examples.run
        .none => return refuse(.invalid_argument, "query.nearest.dense is required"),
    };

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
    const exact = q.params.exact or fullScanPreferred(coll) or (no_main_graph and filter_opt == null);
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
    if (coll.optional_dense.load(.acquire)) {
        const prepared = requestPredicate(ctx, coll, &filter_opt, &pred_state);
        const gate = DenseOnly{ .coll = coll, .inner = if (prepared) |f| f.filter else null };
        core.collection.searchFiltered(coll, raw, ef, .exact, ctx.workspace.hnsw, .{ .ctx = &gate, .pred = DenseOnly.admits }, &top);
        return .{ .ok = top.finish() };
    }
    switch (resolve(ctx, coll, q, ef, exact, &filter_opt, &pred_state, &pred)) {
        .selected => |bound| core.collection.searchSelected(coll, raw, ctx.workspace.filter_bits, bound, &top),
        .approximate => core.collection.searchFiltered(coll, raw, ef, .approximate, ctx.workspace.hnsw, pred, &top),
        .exact => {
            // findings 10: concurrent exact scans of a 6 GB arena share no cache
            // lines, so separate requests' queries share one pass instead. Unfiltered
            // only; a filtered exact query scans the ordinary way.
            if (pred == null and ctx.engine.exact_gather and
                core.collection.exact_gather.applies(coll))
            {
                ctx.workspace.ensureGather(ctx.engine.alloc, coll) catch
                    return refuse(.internal, "workspace allocation failed");
                const scratch: core.collection.ExactGather.Scratch = .{
                    .probe = ctx.workspace.gather_probe,
                    .parts = ctx.workspace.gather_results,
                };
                if (core.collection.exact_gather.search(coll, raw, scratch, &top)) |_| {
                    if (@import("builtin").is_test) _ = exact_queries_gathered.fetchAdd(1, .monotonic);
                    return .{ .ok = top.finish() };
                }
            }

            core.collection.searchFiltered(coll, raw, ef, .exact, ctx.workspace.hnsw, pred, &top);
        },
        .quantized => |qp| {
            ctx.workspace.ensureQuant(ctx.engine.alloc, coll.config.dim) catch
                return refuse(.internal, "workspace allocation failed");
            core.quantized_search.searchQuantized(
                coll,
                .{ .query = raw, .ef = ef, .limit = want, .quant = qp, .filter = pred },
                ctx.workspace.searchScratch(ctx.engine.alloc),
                &top,
            ) catch return refuse(.internal, "quantized search failed");
        },
    }
    return .{ .ok = top.finish() };
}

/// Whether the published graph has a payload block linking every point the
/// filter admits, `rows` below `bound`: that of a value one of its `must`
/// conditions asks for, unless a point's payload was written since the build.
fn inBlock(coll: *const core.Collection, filter_opt: *const ?core.payload.Filter, rows: []const u64, bound: usize) bool {
    const f = if (filter_opt.*) |*f| f else return false;
    if (f.* != .flat) return false;
    const guard = core.collection.SearchGuard.begin(coll);
    defer guard.end();
    const g = core.collection.publishedGraph(coll) orelse return false;
    for (f.flat.musts()) |c| {
        if (g.payload_blocks.contains(core.payload.blockKey(c) orelse continue)) return !coll.index.anyRewritten(rows, @min(bound, g.count));
    }
    return false;
}

fn resolve(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, ef: usize, exact: bool, filter_opt: *const ?core.payload.Filter, pred_state: *PredicateState, pred: *?index.hnsw.Index.Filter) Plan {
    const no_main_graph = coll.config.hnsw_m == 0;

    if (requestPredicate(ctx, coll, filter_opt, pred_state)) |prepared| {
        pred.* = prepared.filter;
        if (no_main_graph and prepared.selected == .unknown) return .exact;
        const count: ?usize = switch (prepared.selected) {
            .exact, .at_most => |n| n,
            .unknown => null,
        };
        if (count) |n| {
            const m0 = coll.config.hnsw_m * 2;
            // Without a main graph, only a payload block links the matching
            // set. Under `full_scan_threshold` Qdrant's own planner scans too.
            const plan: FilteredPlan = if (exact)
                .scan
            else if (no_main_graph)
                (if (prepared.selected == .at_most or n < core.collection.fullScanThresholdPoints(coll) or !inBlock(coll, filter_opt, ctx.workspace.filter_bits, prepared.bound)) .scan else .walk)
            else
                ctx.engine.filtered_plan orelse plan_mod.requestedPlan(n, prepared.bound, ef, m0, coll.config.dim, q.params.acorn_max_selectivity);
            switch (plan) {
                .scan => {
                    narrow(ctx, prepared);
                    return .{ .selected = @intCast(prepared.bound) };
                },
                .two_hop => {
                    pred.*.?.two_hop = true;
                    if (ctx.engine.filtered_plan == null) pred.*.?.limitBridges(n);
                },
                .walk => {},
            }
        }
    }

    if (exact) return .exact;
    if (coll.index.quant.load(.acquire) == null) return .approximate;
    return .{ .quantized = .{
        .use = if (q.params.quantization.ignore orelse false) .ignore else .use,
        .rescore = q.params.quantization.rescore orelse defaultRescore(coll),
        .oversampling = q.params.quantization.oversampling orelse 1.0,
        .rescore_prefetch = ctx.engine.rescore_prefetch,
    } };
}
