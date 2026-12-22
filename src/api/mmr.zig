//! An `mmr` query's pick among its nearest points.

const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const Column = @import("../core/columns.zig").Column;
const msg = @import("../proto/messages.zig");
const reply_mod = @import("reply.zig");
const Searched = reply_mod.Searched;
const Refusable = reply_mod.Refusable;
const refuse = reply_mod.refuse;
const Context = @import("engine.zig").Context;
const workspace_mod = @import("workspace.zig");
const Workspace = workspace_mod.Workspace;

/// Maximal marginal relevance, as Qdrant's `maximal_marginal_relevance`
/// (lib/shard/src/query/mmr/mod.rs at dee95af44): the `candidates_limit`
/// nearest (the requested page depth by default), then greedily the one with
/// the best `lambda * relevance - (1 - lambda) * max similarity to those
/// already picked`, `lambda = 1 - diversity`. Relevance is each candidate's
/// score against the query and similarity is between stored vectors, both
/// in the metric's internal score. Ties go to the last candidate in
/// Qdrant's order, which moves the last remaining candidate into a picked
/// one's place. Each point keeps its nearest score.
pub const Mmr = struct {
    column: ?*Column,
    sparse: bool,
    lambda: f32,
    /// How many of the nearest points to pick from.
    candidates: usize,

    pub fn init(coll: *core.Collection, q: msg.QueryPoints, m: msg.Mmr, want: usize) Refusable(Mmr) {
        const name = q.using orelse "";
        const space = coll.vectorColumn(name) orelse return no(.invalid_argument, "Wrong input: Not existing vector name");
        const column = if (space == .extra) &coll.extra[space.extra] else null;
        if (space == .dense and coll.multi != null) return no(.unimplemented, "MMR over a multivector");
        if (q.score_threshold != null) return no(.unimplemented, "score_threshold with an MMR query");
        const sparse = space.isSparse(coll);
        if (m.nearest != .id and (m.nearest == .sparse) != sparse) return no(.invalid_argument, "MMR query vector type mismatch");
        const diversity: f32 = m.diversity orelse 0.5;
        if (!(diversity >= 0 and diversity <= 1)) return no(.invalid_argument, "MMR diversity must be in [0, 1]");
        const candidates: usize = if (m.candidates_limit) |limit| limit else want;
        if (candidates > Workspace.max_limit) return no(.invalid_argument, "MMR candidates_limit past the page bound");
        return .{ .ok = .{ .column = column, .sparse = sparse, .lambda = 1.0 - diversity, .candidates = candidates } };
    }

    fn no(status: reply_mod.Status, message: []const u8) Refusable(Mmr) {
        return .{ .refused = .{ .status = status, .message = message } };
    }

    /// Pick `want` of `hits`, the nearest points in rank order.
    pub fn pick(self: *const Mmr, ctx: *Context, coll: *core.Collection, hits: []index.Candidate, want: usize) Searched {
        const column = self.column;
        const sparse = self.sparse;
        const lambda = self.lambda;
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
        if (column != null or sparse) coll.write_lock.lock();
        defer if (column != null or sparse) coll.write_lock.unlock();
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
                const sim = if (sparse)
                    core.sparse.dot(
                        if (column) |col| col.rows[a].sparse else coll.sparse.?.vectors[a],
                        if (column) |col| col.rows[b].sparse else coll.sparse.?.vectors[b],
                    ) orelse 0
                else if (column) |col|
                    col.kind.dense.similarity(col.rows[a].dense, col.rows[b].dense)
                else
                    core.collection.scoreStored(coll, a, b);
                if (picked == 1 or sim > max_sim[c].score) max_sim[c].score = sim;
            }
        }
        return .{ .ok = out[0..picked] };
    }
};
