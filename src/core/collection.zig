//! §3, the data model, and the in-memory collection.
//!
//!   "**Collection**: name → one dense vector space. Named vectors: support the
//!    empty-name default plus N named spaces (bfb's `--vectors-per-point` > 1
//!    needs this), but optimise the single-space case.
//!    **Vector storage**: one contiguous, aligned array per space.
//!    **Deletes**: tombstone bitmap only, no compaction."
//!
//! §6.4 fixes the layout constants this file implements in memory and
//! `storage.zig` persists:
//!
//!   "**Row stride is padded to 64 B** so no vector straddles a cache line
//!    boundary it doesn't need to. For `d=768` fp32 stride is already 3072; for
//!    odd dims the padding is real and the padding bytes are zeroed (so they
//!    contribute nothing to dot/L2)."
//!
//! That last parenthesis is load-bearing and easy to lose: the kernels in
//! `dist/` read whole rows, so non-zero padding would contribute garbage to
//! every score. `VectorSpace.write` zeroes it explicitly rather than relying on the
//! arena being fresh, because an update-in-place (§2's `--max-id`) writes over
//! a row that already holds another point's data.

const std = @import("std");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const config = @import("config.zig");
const state = @import("collection_state.zig");
const index_build = @import("index_build.zig");
const exact_scan = @import("exact_scan.zig");
const gather = @import("exact_gather.zig");
const vector_space = @import("vector_space.zig");
pub const strideFor = vector_space.strideFor;

pub const Probe = Scoring.Probe;
pub const scoreStored = Scoring.scoreStored;
pub const scorerFor = Scoring.scorerFor;
pub const reclaimRetired = index_build.reclaimRetired;
pub const mapGraph = index_build.mapGraph;
pub const BuildMode = index_build.BuildMode;
pub const Interleave = index_build.Interleave;
pub const buildIndex = index_build.buildIndex;
pub const fullScanThresholdPoints = index_build.fullScanThresholdPoints;
pub const invalidateIndex = index_build.invalidateIndex;
pub const drainTail = index_build.drainTail;
pub const bruteForceRange = exact_scan.bruteForceRange;
pub const bruteForceRangeFiltered = exact_scan.bruteForceRangeFiltered;
pub const max_gather = exact_scan.max_gather;
pub const probeScratchStride = exact_scan.probeScratchStride;
pub const bruteForceRangeMulti = exact_scan.bruteForceRangeMulti;
pub const searchSelected = exact_scan.searchSelected;
pub const bruteForce = exact_scan.bruteForce;
pub const exact_scan_cap = gather.exact_scan_cap;
pub const exactScanCapped = gather.exactScanCapped;
const acquireScanSlot = gather.acquireScanSlot;
const releaseScanSlot = gather.releaseScanSlot;
pub const ExactGather = gather.ExactGather;
/// The process-wide gather (`exact_gather.exact_gather`), a `var` an alias
/// cannot copy.
pub const exact_gather = &gather.exact_gather;

pub const VectorSpace = state.VectorSpace;
pub const max_converted_dim = state.max_converted_dim;
pub const Scoring = state.Scoring;
pub const Metric = state.Metric;
pub const ExternalId = state.ExternalId;
pub const Candidate = state.Candidate;
pub const default_full_scan_threshold_kb = config.default_full_scan_threshold_kb;
pub const Status = config.Status;
pub const IndexState = config.IndexState;
pub const Config = config.Config;
pub const OverwriteLog = state.OverwriteLog;
pub const Error = state.Error;
pub const RowVersions = state.RowVersions;
pub const Collection = state.Collection;
pub const monotonicNs = state.monotonicNs;
pub const SearchGuard = state.SearchGuard;
pub const publishedGraph = state.publishedGraph;
pub const rebuild_ratio = state.rebuild_ratio;
pub const needsRebuild = state.needsRebuild;
pub const vacuumDue = state.vacuumDue;

/// How a query is answered. One closed set, resolved once, instead of the same
/// two booleans re-tested in each search entry point.
///
/// This was `!exact and index_state == .ready` here and
/// `coll.quant != .none and !params.exact` in the RPC handler, two conditions
/// in two files that between them selected one of four behaviours. Nothing
/// named the set, so nothing noticed when the paths diverged: the pending-tail
/// scan below was added to this function and not to the quantized one, and a
/// quantized collection silently stopped returning points written after its
/// last build.
pub const SearchPath = enum {
    /// §2's `params.exact`. Brute force over fp32, always: it is the recall
    /// ground truth (§6.5) and W9's benchmark, so it must never silently take
    /// the approximate path.
    exact,
    /// No graph published yet, so there is nothing to traverse.
    brute,
    /// Graph traversal over fp32, plus the pending tail.
    graph,
    /// §6.7's two-stage path: traverse on codes, rescore in fp32, plus the
    /// pending tail.
    quantized,
};

/// §2's `params.exact`, as a name rather than a bare `true`.
///
/// It travelled as a `bool` next to `ignore_quant`, another `bool`, so
/// `choosePath(coll, false, true)` compiled with either meaning and
/// `search(coll, q, ef, false, scratch, out)` said nothing at all at four of
/// its call sites. Two distinct enums cannot be transposed.
pub const Exactness = enum {
    /// Traverse the graph, or whatever cheaper representation is published.
    approximate,
    /// Brute force over fp32, always: it is the recall ground truth (§6.5) and
    /// W9's benchmark, so it must never silently take the approximate path.
    exact,
};

/// Whether a published quantized store may serve this query: §6.7's
/// `params.quantization.ignore`.
pub const QuantUse = enum {
    /// Take §6.7's two-stage path if a store is published.
    use,
    /// Answer from fp32 even though a store exists. Also what the fp32 entry
    /// point passes to say "not my path".
    ignore,
};

/// Resolve the path for one query.
///
/// `search` answers `.quantized` exactly as it answers `.graph`, because the
/// quantized store changes which *function* serves the query, not what this
/// one does.
pub fn choosePath(coll: *const Collection, exact: Exactness, quant: QuantUse) SearchPath {
    if (exact == .exact) return .exact;
    // Whatever graph is published is served, in every state. A graph built
    // over the first N rows stays correct for those rows when row N+1
    // arrives, and `scanPendingTail` covers the rest exhaustively; the state
    // says whether a *rebuild* is due or running (`status()`), not whether
    // the traversal is sound. Until 2026-08-19 only `.ready` traversed, so
    // stepping aside for a rebuild meant brute-forcing 1.2M rows per query
    // for the whole build: W11's 175x collapse (findings 25). The one hazard,
    // the rebuild replacing the pointer under a reader, is the same one a
    // `.ready` reader always had with a publish, and is closed the same way:
    // the old graph is retired, never freed, while a `SearchGuard` is held.
    if (publishedGraph(coll) == null) return .brute;
    if (coll.quant.load(.seq_cst) != null and quant == .use) return .quantized;
    return .graph;
}

/// Scan the points appended since the graph was built, merging them into `out`.
///
/// Shared by both graph paths rather than written twice. It is the W11 fix, and
/// leaving it out of one path is not a slower answer, it is a wrong one: the
/// tail is invisible to a traversal, so those points are absent from the result
/// set entirely.
///
/// Exhaustive on the tail means recall is *unaffected*: a pending point is
/// compared against the query directly, which is strictly better than what the
/// graph would have done for it. The cost is linear in the tail, which is why
/// the tail is bounded by `rebuild_ratio`.
///
/// Under a filter too: the tail is invisible to a traversal, so a filter
/// applied only there would let unindexed points through unfiltered; this is
/// the fourth place the predicate has to reach.
pub fn scanPendingTail(coll: *const Collection, query: []const f32, covered: u32, filter: ?hnsw.Index.Filter, out: *heap.TopK) void {
    const total: u32 = @intCast(coll.id_space.count());
    // The graph can never cover points that do not exist. If it does,
    // `bruteForceRange` would scan backwards over an empty range and the
    // pending tail would be silently skipped.
    std.debug.assert(covered <= total);
    if (total > covered) bruteForceRangeFiltered(coll, query, covered, total, filter, out);
}

/// The traversal predicate for one query: tombstones, plus whatever the
/// caller's filter admits. Null when neither applies, so the unfiltered
/// path on a collection with no deletes pays nothing.
///
/// `storage` is the caller's, because the composed predicate has to outlive
/// the call that builds it and a `Filter` is two pointers into it.
pub const Admission = struct {
    coll: *const Collection,
    extra: hnsw.Index.Filter,

    pub fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const Admission = @ptrCast(@alignCast(ctx));
        return self.coll.admitted(self.extra, node);
    }

    /// `pred` with no filter beyond the tombstones: `ctx` is the collection.
    fn live(ctx: *const anyopaque, node: u32) bool {
        const coll: *const Collection = @ptrCast(@alignCast(ctx));
        return coll.admitted(null, node);
    }
};

pub fn admission(coll: *const Collection, extra: ?hnsw.Index.Filter, storage_: *Admission) ?hnsw.Index.Filter {
    if (extra) |e| {
        storage_.* = .{ .coll = coll, .extra = e };
        return .{ .pred = Admission.pred, .ctx = storage_, .two_hop = e.two_hop };
    }
    if (coll.deleted.count() > 0) return .{ .pred = Admission.live, .ctx = coll };
    return null;
}

/// Search over fp32, using the graph when one is published and brute force
/// otherwise. `searchQuantized` is the §6.7 counterpart.
pub fn search(
    coll: *const Collection,
    query: []const f32,
    ef: usize,
    exact: Exactness,
    scratch: ?*hnsw.Index.Scratch,
    out: *heap.TopK,
) void {
    searchFiltered(coll, query, ef, exact, scratch, null, out);
}

/// `search` admitting only what `filter` admits: on the graph (as results
/// are admitted, see `hnsw.Index.Filter`), on the pending tail, and on the
/// exact scan. The graph is still traversed through rejected nodes, so a
/// selective filter costs a wider walk rather than a disconnected one.
pub fn searchFiltered(
    coll: *const Collection,
    query: []const f32,
    ef: usize,
    exact: Exactness,
    scratch: ?*hnsw.Index.Scratch,
    extra: ?hnsw.Index.Filter,
    out: *heap.TopK,
) void {
    // Held across the whole search, including the pending-tail scan, because
    // everything inside may read a pointer a rebuild is about to replace.
    const guard = SearchGuard.begin(coll);
    defer guard.end();
    // SAFETY: `admission` fills it whenever the filter it returns points into it.
    var adm: Admission = undefined;
    var filter = admission(coll, extra, &adm);
    // Only the original-vector search can replace a walk with an exact
    // scan. Quantized searches share admission but retain their own plan.
    if (extra) |f| filter.?.bridge_limit = f.bridge_limit;

    switch (choosePath(coll, exact, .ignore)) {
        .exact, .brute => {},
        // `.ignore` above: this path never chooses the quantized store.
        .quantized => unreachable,
        .graph => {
            // One load for the whole query: the traversal and the tail scan
            // must agree on which graph, and therefore which `count`.
            const g = publishedGraph(coll).?;
            // One load of the count, before the traversal, used for both the
            // traversal and the tail scan below.
            //
            // The tail is `[covered, total)`, so the two readings have to come
            // from the same instant or a node can fall between them: linked
            // into the graph after this query traversed, counted before this
            // query scanned the tail, and therefore in neither. Today the
            // count cannot move under a reader — `publishedGraph` is loaded
            // once and a rebuild publishes a whole new graph — so this is a
            // no-op that stops being one the moment anything inserts into a
            // live graph.
            const covered: u32 = @intCast(@atomicLoad(usize, &g.count, .acquire));
            // A query answers from two regions, the traversal and
            // `scanPendingTail` over `[covered, total)`. Once anything inserts
            // into the live graph they can overlap in both directions: a node
            // linked after the traversal and counted before the tail scan is
            // in neither, and one whose edges exist while the snapshot is
            // behind is in both (`heap.TopK.push` does not deduplicate).
            // `Index.bound` puts every node in exactly one region: the walk
            // never scores, routes through or admits a node past `covered`,
            // its entry point included.
            if (scratch) |sc| {
                var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
                const probe = Probe.init(coll, query, &buf);
                const idx = hnsw.Index{ .graph = g, .scorer = .of(&probe), .bound = covered };
                // Tombstones are dropped as results are admitted to `out`, not
                // after it has been truncated to `k`, see `Index.Filter`.
                idx.searchFiltered(ef, sc, out, filter);

                // Points appended since the graph was built are not in it, so
                // scan them exhaustively and let `out` merge the two sets.
                //
                // This is what keeps a write from destroying read performance.
                // The old behaviour dropped the whole graph on any upsert, so a
                // single new point sent every subsequent query through a brute
                // force of the entire collection until a rebuild finished, a
                // 15x collapse in W11 (121 qps against 1,645 for an engine that
                // indexes incrementally). The graph is still correct for the
                // points it covers; only the tail is missing, and the tail is
                // small by construction because `ensureIndexBuilding` starts a
                // rebuild once it grows past `rebuild_ratio`.
                scanPendingTail(coll, query, covered, extra, out);
                return;
            }
        },
    }
    const total: u32 = @intCast(coll.id_space.count());
    const capped = exactScanCapped(@as(usize, total) * coll.space.stride);
    if (capped) acquireScanSlot();
    defer if (capped) releaseScanSlot();
    bruteForceRangeFiltered(coll, query, 0, total, extra, out);
}

pub const makeCollection = @import("collection_testing.zig").makeCollection;
pub const makeCollectionDt = @import("collection_testing.zig").makeCollectionDt;
