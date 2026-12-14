//! Neighbour selection: HNSW's heuristic, with Algorithm 4's
//! `keepPrunedConnections`. Split out of `hnsw.zig`.

const std = @import("std");
const heap = @import("../heap.zig");

const Candidate = heap.Candidate;

/// §6.5: "Neighbour selection: heuristic pruning (Qdrant/hnswlib
/// `select_neighbors_heuristic`), since the plain top-M variant produces
/// measurably worse graphs on real data."
///
/// The heuristic keeps a candidate only if it is closer to the query node than
/// to every neighbour already selected. That prunes edges into clusters the
/// graph can already reach, which is what preserves long-range connectivity -
/// plain top-M produces a graph where every node's edges point into the same
/// dense region and the traversal cannot escape local minima.
///
/// `candidates` must be sorted best-first. Returns the number selected, written
/// into `out`.
pub fn selectNeighboursHeuristic(
    candidates: []const Candidate,
    m: usize,
    score_between: *const fn (ctx: *const anyopaque, a: u32, b: u32) f32,
    ctx: *const anyopaque,
    out: []u32,
) usize {
    return selectNeighbours(candidates, m, score_between, ctx, out, keep_pruned_default);
}

/// Algorithm 4's `keepPrunedConnections`, on by default.
///
/// The heuristic drops a candidate whenever an already-selected neighbour is
/// closer to it than the query is — good for diversity, and it typically fills
/// only about half of `m`. Those empty slots are not free: the discarded
/// candidates are the ones whose only route into the graph may have been this
/// edge, and dropping them costs *in-edges* rather than out-edges. A node that
/// nothing points at cannot be found at any `ef`.
///
/// Measured on 20,000 random d=128 points, m0=32, before this existed: mean
/// out-degree 17.66 of 32, 352 nodes with in-degree zero, and 327 nodes
/// unreachable from the entry point. At 50,000 points that was 1,759
/// unreachable — 3.5%, growing with n.
pub const keep_pruned_default = true;

/// Qdrant's `is_redundant` (#10239): strict, except between candidates exactly
/// as close to the base as each other, which a group of byte-identical vectors
/// always is. Strict there, the group never prunes itself, fills every slot and
/// becomes a sink with no edge leaving it.
fn redundant(to_selected: f32, candidate_score: f32, selected_score: f32) bool {
    if (candidate_score == selected_score) return to_selected >= candidate_score;
    return to_selected > candidate_score;
}

/// The widest selection `selectNeighbours` makes: `m0 = 2 * m`, and the API
/// caps `m` at 512 (`api/collections.zig`).
const max_selection = 1024;

pub fn selectNeighbours(
    candidates: []const Candidate,
    m: usize,
    score_between: *const fn (ctx: *const anyopaque, a: u32, b: u32) f32,
    ctx: *const anyopaque,
    out: []u32,
    keep_pruned: bool,
) usize {
    std.debug.assert(m <= max_selection);
    // Each selected neighbour's score against the base, beside `out`, for the
    // tie test in `redundant`.
    var scores: [max_selection]f32 = undefined;
    var n: usize = 0;
    for (candidates) |c| {
        if (n >= m) break;
        var keep = true;
        for (out[0..n], scores[0..n]) |selected, selected_score| {
            // Distance from the candidate to an already-selected neighbour.
            const to_selected = score_between(ctx, c.id, selected);
            // If the candidate is closer to a selected neighbour than to the
            // query node, the selected neighbour already covers that direction.
            if (redundant(to_selected, c.score, selected_score)) {
                keep = false;
                break;
            }
        }
        if (keep) {
            out[n] = c.id;
            scores[n] = c.score;
            n += 1;
        }
    }

    // Algorithm 4's `keepPrunedConnections`: top the list up from the
    // candidates the heuristic discarded, best first. `candidates` arrives
    // sorted, so a second pass in the same order takes the closest of them.
    if (keep_pruned and n < m) {
        for (candidates) |c| {
            if (n >= m) break;
            var already = false;
            for (out[0..n], scores[0..n]) |sel, sel_score| {
                if (sel == c.id) {
                    already = true;
                    break;
                }
                // Not a duplicate of a selected neighbour either: topping up
                // with the exact ties the pass above dropped rebuilds the sink.
                if (c.score == sel_score and score_between(ctx, c.id, sel) >= c.score) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                out[n] = c.id;
                scores[n] = c.score;
                n += 1;
            }
        }
    }
    return n;
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;

test "a group of exact duplicates does not fill every slot with itself" {
    // laion-small-clip holds 57 byte-identical vectors, more than `m0`. Under a
    // strict comparison they never prune each other (each is exactly as close
    // to the base as to the others), so a node in the group linked only into
    // it, and the top-up added the rest back: a sink the descent could enter
    // and not leave. Recall@10 at ef 512 spread 0.9711 to 0.9972 over four
    // level seeds; with this rule, 0.9987 to 0.9989. Qdrant #10239 is the same
    // fix.
    const Ctx = struct {
        // 0, 1, 2: duplicates of the base (and of each other). 3, 4: elsewhere.
        fn between(_: *const anyopaque, a: u32, b: u32) f32 {
            if (a < 3 and b < 3) return 1.0;
            const other = if (a < 3) b else a;
            if (a >= 3 and b >= 3) return 0.1;
            return if (other == 3) 0.8 else 0.7;
        }
    };
    const dummy: u8 = 0;
    const cands = [_]Candidate{
        .{ .id = 0, .score = 1.0 },
        .{ .id = 1, .score = 1.0 },
        .{ .id = 2, .score = 1.0 },
        .{ .id = 3, .score = 0.8 },
        .{ .id = 4, .score = 0.7 },
    };
    var out: [4]u32 = undefined;
    // One duplicate, then the two directions out of the group; the top-up does
    // not bring the other duplicates back into the spare slot.
    const n = selectNeighbours(&cands, 4, Ctx.between, @ptrCast(&dummy), &out, true);
    try testing.expectEqualSlices(u32, &.{ 0, 3, 4 }, out[0..n]);
}

test "keepPrunedConnections fills the spare slots the heuristic left empty" {
    // Algorithm 4's `keepPrunedConnections`. The pruned candidate is not
    // discarded when there is room: it is exactly the node whose only route
    // into the graph may have been this edge, and an empty slot buys nothing.
    const Ctx = struct {
        sim: [3][3]f32,
        fn between(ctx: *const anyopaque, a: u32, b: u32) f32 {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            return self.sim[a][b];
        }
    };
    var ctx = Ctx{ .sim = .{
        .{ 0.0, 0.95, 0.1 },
        .{ 0.95, 0.0, 0.1 },
        .{ 0.1, 0.1, 0.0 },
    } };
    const cands = [_]Candidate{
        .{ .id = 0, .score = 0.9 },
        .{ .id = 1, .score = 0.85 }, // pruned by the heuristic
        .{ .id = 2, .score = 0.5 },
    };

    var out: [3]u32 = undefined;
    const kept = selectNeighbours(&cands, 3, Ctx.between, @ptrCast(&ctx), &out, true);
    try testing.expectEqual(@as(usize, 3), kept);
    // The heuristic's picks keep their order and precedence; the pruned one
    // lands after them rather than displacing anything.
    try testing.expectEqual(@as(u32, 0), out[0]);
    try testing.expectEqual(@as(u32, 2), out[1]);
    try testing.expectEqual(@as(u32, 1), out[2]);

    // It never exceeds `m`, and never duplicates a selection.
    var two: [2]u32 = undefined;
    const capped = selectNeighbours(&cands, 2, Ctx.between, @ptrCast(&ctx), &two, true);
    try testing.expectEqual(@as(usize, 2), capped);
    try testing.expect(two[0] != two[1]);
}

test "heuristic selection prunes a candidate covered by a closer neighbour" {
    // Three candidates on a line. Under the heuristic, a candidate that sits
    // closer to an already-selected neighbour than to the query is dropped,
    // because that direction is already reachable.
    const Ctx = struct {
        // Pairwise similarity (higher = closer), indexed [a][b].
        sim: [3][3]f32,

        fn between(ctx: *const anyopaque, a: u32, b: u32) f32 {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            return self.sim[a][b];
        }
    };

    // Candidates 0 and 1 are near each other; 2 is far from both.
    var ctx = Ctx{ .sim = .{
        .{ 0.0, 0.95, 0.1 },
        .{ 0.95, 0.0, 0.1 },
        .{ 0.1, 0.1, 0.0 },
    } };

    const cands = [_]Candidate{
        .{ .id = 0, .score = 0.9 }, // best
        .{ .id = 1, .score = 0.85 }, // closer to 0 (0.95) than to query (0.85) -> pruned
        .{ .id = 2, .score = 0.5 }, // far from 0 (0.1) -> kept
    };
    var out: [3]u32 = undefined;
    // `keep_pruned = false` isolates the heuristic itself. With it on — the
    // default, and what the builder uses — candidate 1 is added back into the
    // spare slot rather than left empty; see the test below.
    const n = selectNeighbours(&cands, 3, Ctx.between, @ptrCast(&ctx), &out, false);

    try testing.expectEqual(@as(usize, 2), n);
    try testing.expectEqual(@as(u32, 0), out[0]);
    try testing.expectEqual(@as(u32, 2), out[1]);
}

test "heuristic selection respects the m bound" {
    const Ctx = struct {
        fn between(_: *const anyopaque, _: u32, _: u32) f32 {
            // Everything mutually distant, so nothing is ever pruned and only
            // the m bound stops the selection.
            return -1000.0;
        }
    };
    var cands: [20]Candidate = undefined;
    for (&cands, 0..) |*c, i| c.* = .{ .id = @intCast(i), .score = 1.0 - @as(f32, @floatFromInt(i)) * 0.01 };

    var out: [20]u32 = undefined;
    var dummy: u8 = 0;
    const n = selectNeighboursHeuristic(&cands, 6, Ctx.between, @ptrCast(&dummy), &out);
    try testing.expectEqual(@as(usize, 6), n);
    // And it kept the best six, in order.
    for (0..6) |i| try testing.expectEqual(@as(u32, @intCast(i)), out[i]);
}
