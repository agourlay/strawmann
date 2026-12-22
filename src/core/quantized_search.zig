//! §6.7, quantized two-stage search.
//!
//! Split out of `collection.zig`, which had grown to 2200 lines spanning four
//! unrelated concerns: the collection type and its ingest path, §6.5's index
//! construction, this, and §6.4's persistence. They share only the `Collection`
//! type, so keeping them together bought nothing and made the file impossible
//! to hold in one's head.
//!
//! Everything here operates on a `*Collection` rather than being a method on
//! it, which is what makes the split mechanical: no behaviour moved, only text.

const std = @import("std");

const collection = @import("collection.zig");
const Collection = collection.Collection;
const quantized = @import("quantized.zig");
const quant_mod = @import("../quant/quant.zig");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");

// =========================================================================
// §6.7, quantized two-stage search
// =========================================================================

/// What a search is being asked for.
///
/// The four values that describe the *request* travelled as four positional
/// arguments beside three describing the *worker*, in a nine-parameter
/// signature where `ef` and `limit` are both `usize` and adjacent. They are
/// one thing, so they are one type.
pub const Request = struct {
    query: []const f32,
    ef: usize,
    limit: usize,
    quant: QuantParams = .{},
    /// A payload filter, applied where the fp32 path applies it: stage 1's
    /// admission and the pending tail. Stage 2 only reranks stage 1's
    /// survivors, so it needs none.
    filter: ?hnsw.Index.Filter = null,
};

/// The per-worker scratch a search needs, which §6.3 requires be preallocated.
///
/// `api.Workspace` owns these and used to unbundle them at every call site so
/// the callee could rebundle them mentally. `core` cannot name `Workspace`
/// (that would invert the layering), so this is the shape `Workspace` hands
/// over.
pub const Scratch = struct {
    hnsw: *hnsw.Index.Scratch,
    quant: *quantized.QueryScratch,
    /// §6.7's codebook table is built per query and is the one allocation the
    /// quantized path still makes; it is here so the caller decides where it
    /// comes from.
    alloc: std.mem.Allocator,
};

/// §6.7's knobs, resolved from `SearchParams.quantization` per request.
pub const QuantParams = struct {
    /// `params.quantization.ignore`: `.ignore` searches the fp32
    /// representation even though a quantized store exists.
    use: collection.QuantUse = .use,
    /// `params.quantization.rescore`. Absent means "collection default", which
    /// for us is on, §6.7 pairs binary with "oversampling + rescore" and
    /// silently skipping it would report a recall the configuration cannot
    /// actually deliver.
    rescore: bool = true,
    /// `params.quantization.oversampling`.
    oversampling: f64 = 1.0,
    /// Whether stage 2 asks for its fp32 rows ahead (`--rescore-prefetch`).
    /// `whole` is the engine's default since ab-1112 (findings 74,
    /// `api.Engine.rescore_prefetch`); the same default here keeps a direct
    /// caller on the path the server takes.
    rescore_prefetch: RescorePrefetch = .whole,
};

/// How stage 2 asks for the rows it is about to rescore.
pub const RescorePrefetch = enum {
    /// None: each row a demand miss, as before 2026-11-11.
    off,
    /// The traversal's rule (`collection.Probe.prefetch`: whole up to 512
    /// bytes, its first line past it), four candidates ahead.
    first,
    /// The whole next row: stage 2 reads every row it asks for in full.
    whole,

    /// The probe's prefetch call and how many candidates ahead it runs.
    fn plan(self: RescorePrefetch) struct { call: ?*const fn (*const anyopaque, u32) void, distance: usize } {
        return switch (self) {
            .off => .{ .call = null, .distance = 0 },
            .first => .{ .call = collection.Probe.prefetch, .distance = 4 },
            .whole => .{ .call = collection.Probe.prefetchWhole, .distance = 1 },
        };
    }
};

/// Two-stage search: traverse with the quantized representation, then rescore.
///
/// §6.7: "quantized search produces `limit × oversampling` candidates,
/// rescored with the full-precision (or next-tier) representation."
///
/// Read as a floor rather than as the count: with rescore on, stage 2 receives
/// `max(limit × oversampling, ef)` candidates, because the traversal has
/// already scored `ef` of them and discarding the surplus costs recall for
/// nothing saved in stage 1. `oversampling` still asks for more than the walk
/// kept. See the note at the stage-1 heap for what that was measured to be
/// worth at d=1536, and for the cost it trades against.
///
/// Returns the top `limit` by the *rescored* score, so the caller sees scores
/// on the same scale as an unquantized search, which is what makes §7.4's
/// "compare at equal recall" possible without a per-encoding correction.
pub fn searchQuantized(
    coll: *const Collection,
    req: Request,
    scratch: Scratch,
    out: *heap.TopK,
) !void {
    const query = req.query;
    const ef = req.ef;
    const limit = req.limit;
    const qp = req.quant;
    const hnsw_scratch = scratch.hnsw;
    const qscratch = scratch.quant;
    const alloc = scratch.alloc;

    // The quantized store is retired and replaced by a rebuild exactly as the
    // graph is, so this path takes the same guard.
    const guard = collection.SearchGuard.begin(coll);
    defer guard.end();

    // Loaded once, under the guard, and used for the whole query. A store,
    // once published, is only ever retired (never freed) while a guard is
    // held, so it cannot dangle. Re-reading `coll.quant` later could observe a
    // replacement mid-query and score stage 1 against two different codebooks.
    const snapshot = switch (collection.choosePath(coll, .approximate, qp.use)) {
        // `.approximate`: this path never chooses the exact scan.
        .exact => unreachable,
        .quantized => coll.index.quant.load(.seq_cst),
        // Without a graph there is nothing for the quantized traversal to
        // accelerate, and brute-forcing quantized codes then rescoring would
        // be strictly worse than brute-forcing fp32 directly. With no store,
        // or a request that ignores it, the ordinary path.
        .brute, .graph => null,
    } orelse {
        // Also a store unpublished after `choosePath` saw one.
        // The fp32 path answers the same question, with the filter and the
        // exact scan's gate it applies everywhere else.
        collection.searchFiltered(coll, query, ef, .approximate, hnsw_scratch, req.filter, out);
        return;
    };
    const store = &snapshot.store;
    const g = snapshot.graph;
    // Points written since the last build are in neither the graph nor the
    // codes, so they are scanned in fp32 at the end exactly as `search` does.
    //
    // Leaving that out was not a slower answer, it was a wrong one. Since the
    // W11 fix an upsert keeps the graph and leaves the collection `.ready`
    // until the tail passes `rebuild_ratio`, so on a quantized collection every
    // non-exact query silently omitted up to 10% of the most recently written
    // points. The fp32 path scanned them; this one did not; nothing compared
    // the two, and no workload in §4 writes to a quantized collection.
    // One atomic load, as `collection.searchFiltered` reads it: the same
    // quantity, for the same tail boundary, spelled the same way.
    const covered: u32 = @intCast(@atomicLoad(usize, &g.count, .acquire));
    const pending = coll.id_space.count() > covered;

    // A pending tail forces the rescore on.
    //
    // The tail has no codes, so fp32 is the only representation it can be
    // scored in, and with `rescore = false` stage 1's scores are on the
    // quantized scale: for binary that is a popcount similarity, which shares
    // no scale with a dot product. Merging the two would produce a ranking in
    // which the tail either always wins or always loses. Rescoring puts every
    // candidate on the fp32 scale, which is the only way the merge means
    // anything, and it is paid only when a tail exists.
    const rescore = qp.rescore or pending;

    const q = try quantized.prepareQuery(store, coll.config.metric.kernel(), query, qscratch, alloc);

    // Stage 1: traverse using the quantized score.
    //
    // With rescore on, stage 2 sees everything the traversal already scored,
    // not `limit × oversampling` of it. §6.7 words the candidate count as
    // "limit × oversampling", which reads as the whole rule and is not: the
    // walk visits `ef` nodes and scores every one of them, so keeping `limit`
    // throws away work already paid for, and it throws it away *ranked by the
    // quantized score*, which is the ranking rescoring exists to correct.
    //
    // MEASURED, dbpedia-openai-100K (d=1536, cosine), recall@10 at
    // ef=128 against the fp64 oracle:
    //
    //     SQ8, 8 bits/dim, oversampling 1 (pool 10)     0.8062
    //     binary, 1 bit/dim, oversampling 4 (pool 40)   0.9077
    //
    // One bit per dimension beating eight by ten points, on the same graph and
    // the same collection, is not an encoding result: the pool is what differs.
    // At d=128 the quantized top-10 is already the true top-10 (SQ8 there is
    // 0.9624, and Qdrant 0.9627), so nothing was visibly lost and this went
    // unnoticed until a tier with 12x the dimensionality was run.
    //
    // VERIFIED by a bench6 sweep on the same corpus after the change
    // (`recall.py`, 2000 queries against the fp64 oracle), recall@10:
    //
    //     ef          32      64     128     256     512
    //     before  0.7619  0.7924  0.8062  0.8104  0.8145
    //     after   0.8873  0.9450  0.9757  0.9879  0.9954
    //
    // The shape is the confirmation, not the size: before, sixteen times the
    // search bought five points, because the pool was pinned at `limit`
    // whatever the walk found. After, recall tracks `ef` the way it should.
    // MRDE falls from 2.9e-3 to 6.8e-5 across that sweep.
    //
    // The cost is real and is a trade: stage 2 now rescores up to `ef` vectors
    // in fp32 rather than `limit`. It scales with the `ef` the caller chose,
    // who by asking for it has already accepted `ef` nodes of traversal.
    // `oversampling` keeps its meaning for asking for *more* than the walk kept.
    // The conformance harness's single-client rate (a smoke test, not W6)
    // fell 40-51% at fixed `ef`. At *equal recall*, which is the comparison
    // §7.4 makes, it is not a cost at all: 0.8873 now comes at ef=32 and
    // 11,323/s, where the old pool could not reach 0.89 at any `ef` and topped
    // out at 0.8145 and 3,355/s.
    const take = quant_mod.binary.oversampledLimit(limit, qp.oversampling);
    const asked = @max(take, limit);
    const stage1 = @min(if (rescore) @max(asked, ef) else asked, qscratch.candidates.len);

    // Bounded to this reader's snapshot, as the fp32 path is: with live
    // insertion the graph can hold nodes past `covered`, and those belong to
    // the tail scan below, not to the traversal. Without it the quantized path
    // returns a point twice or not at all, which the differential test against
    // the exact scan catches.
    const idx = hnsw.Index{ .graph = g, .scorer = .of(&q), .bound = covered };
    // Stage 1 builds its heap in the *caller's* result buffer, which is the
    // whole backing array rather than `storage[0..limit]`. So the caller's
    // buffer, not `stage1`, is what finally sizes the pool, and a buffer
    // smaller than `ef` silently walks decisions.md §5's `max(asked, ef)` back
    // toward the `limit`-sized pool that section says we do not use.
    //
    // Asserted on the realised size for that reason: the three predicates that
    // used to sit at the sizing line above were algebraic restatements of it
    // and could not fire for any input. This one can, and did: an in-tree
    // caller passed a 64-slot buffer at `ef` 128 and got a pool of 64, which
    // cost recall@10 at ef=256 0.072.
    //
    // In production it holds because `Workspace.max_limit` and `max_ef`
    // (api/workspace.zig) are equal. They are two independent constants, so raising
    // `max_limit` alone would trip this, which is the point of asserting it
    // here rather than trusting the coincidence.
    //
    // What this pool is and is not evidence for: decisions.md §5 keeps the
    // divergence from Qdrant's `limit`-sized pool because rescoring a walk
    // already taken costs nothing, and §7.4 then refuses the quantized rows a
    // ratio on *measured recall inequality*: the pool is the cause of that
    // inequality, not the rule. It is not evidence that Qdrant recalls worse:
    // findings 42 measured `--quantization-oversampling 2` closing the gap to
    // 0.9888 against 0.9891, so what its default costs is a default, not a
    // ceiling.
    const cand_storage = out.items;
    const pool = @min(stage1, cand_storage.len);
    if (rescore) std.debug.assert(pool >= @min(ef, stage1));
    var cand = heap.TopK.init(cand_storage, pool);
    // SAFETY: `admission` fills it whenever the filter it returns points into it.
    var adm: collection.Admission = undefined;
    const filter = collection.admission(coll, req.filter, &adm);
    // Tombstones are dropped as candidates are admitted, so stage 1 yields
    // `stage1` *live* candidates rather than `stage1` minus however many
    // happened to be deleted, otherwise oversampling silently buys less than
    // it claims and the rescore stage has fewer rows to choose from.
    idx.searchFiltered(@max(ef, pool), hnsw_scratch, &cand, filter);
    const found = cand.finish();

    var n: usize = 0;
    for (found) |c| {
        if (n >= qscratch.candidates.len) break;
        qscratch.candidates[n] = c.id;
        n += 1;
    }

    // Stage 2: rescore. §5.3 predicts this term dominates at low `ef` for
    // binary, which is why it is measured separately rather than folded in.
    if (!rescore) {
        // `found` aliases `out.items` (stage 1 built its heap there), so the
        // survivors must be copied out before `out` is rewritten, pushing
        // while reading would overwrite entries not yet consumed.
        var m: usize = 0;
        for (found) |c| {
            if (m >= qscratch.rescored.len) break;
            qscratch.rescored[m] = .{ .id = c.id, .score = c.score };
            m += 1;
        }
        out.reset(limit);
        for (qscratch.rescored[0..m]) |c| out.push(.{ .id = c.id, .score = c.score });
        return;
    }

    // The rescore stage compares against *stored* vectors, so it goes through
    // the same converted probe as every other path. On an fp32 collection this
    // is the previous behaviour exactly; on a f16 or uint8 one it is the
    // difference between rescoring and reading a f16 row as if it were f32.
    var probe_buf: [collection.Probe.max_buffer]u8 align(collection.Probe.buffer_align) = undefined;
    const probe = collection.Probe.init(coll, query, &probe_buf);
    const prefetch = qp.rescore_prefetch.plan();
    const rescorer = quant_mod.binary.Rescorer{
        .ctx = @ptrCast(&probe),
        .prefetch = prefetch.call,
        .prefetch_distance = prefetch.distance,
        .score = struct {
            fn f(ctx: *const anyopaque, node: u32) f32 {
                const pr: *const collection.Probe = @ptrCast(@alignCast(ctx));
                return pr.scoreNode(node);
            }
        }.f,
    };
    const final = rescorer.run(qscratch.candidates[0..n], limit, qscratch.rescored);

    out.reset(limit);
    for (final) |f| out.push(.{ .id = f.id, .score = f.score });

    // Both sets are now fp32 similarities, so `out` can merge them.
    collection.scanPendingTail(coll, query, covered, req.filter, out);
}
