//! The two queries scored over posting lists: `text` (BM25, `text/`) and a
//! sparse vector (`core/sparse.zig`).

const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const text_mod = @import("../text/text.zig");
const msg = @import("../proto/messages.zig");
const predicate_mod = @import("predicate.zig");
const PredicateState = predicate_mod.PredicateState;
const requestFilter = predicate_mod.requestFilter;
const reply_mod = @import("reply.zig");
const Searched = reply_mod.Searched;
const refuse = reply_mod.refuse;
const Context = @import("engine.zig").Context;

fn textRequestError(message: []const u8) Searched {
    return .{ .refused = .{ .status = .invalid_argument, .message = message, .per_query = .bad_request } };
}

/// Qdrant dev's `text` query: BM25 over the text index of the payload field
/// `using` names (decisions.md, 2026-10-07). The checks are Qdrant's
/// (`collection_query.rs`, `check_text_query`), in its order and with its
/// wording where the wording names no field.
pub fn textSearchOne(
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

    // SAFETY: `requestFilter` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    const pred = requestFilter(ctx, coll, &filter_opt, &pred_state);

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

/// A sparse query over the sparse space `using` names (`core/sparse.zig`):
/// exact, as Qdrant's inverted index is, over the points `filter_opt` admits.
pub fn sparseSearchOne(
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
    // SAFETY: `requestFilter` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    const pred = requestFilter(ctx, coll, &filter_opt, &pred_state);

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
