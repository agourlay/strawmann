//! Diagnostic and repair: who can the search actually reach? (`build.zig`)

const std = @import("std");
const hnsw = @import("hnsw.zig");

const Graph = hnsw.Graph;
const BuildOptions = @import("builder.zig").BuildOptions;
const empty_neighbour = hnsw.empty_neighbour;

/// Breadth-first over `level`'s out-edges from the nodes already in `queue`:
/// every node reached and not yet `seen` is marked and appended, so `queue`
/// ends as everything reachable from where it started.
pub fn flood(alloc: std.mem.Allocator, g: *const Graph, level: u8, seen: []bool, queue: *std.ArrayList(u32)) !void {
    const n = g.count;
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        for (g.neighbours(queue.items[head], level)) |nb| {
            if (nb == empty_neighbour) break;
            if (nb < n and !seen[nb]) {
                seen[nb] = true;
                try queue.append(alloc, nb);
            }
        }
    }
}

/// Mark, in `seen`, every node the descent can hand level 0, and queue it.
///
/// `descend` starts at the entry point and walks each upper level greedily
/// over that level's edges, so the nodes it can land on at level 0 are those
/// reachable from the entry point over levels `max_level..1`, each level's
/// walk starting from what the level above reached. That is the seed set
/// for any question about level-0 reachability. Both the repair pass and the
/// `reachability` diagnostic used to seed with *every* node of level >= 1
/// instead, which asserts a reachability nobody measured: a level-1 node
/// whose in-edges were all pruned is invisible at any `ef`, was marked seen
/// anyway, was never repaired, and seeded false reachability for its own
/// out-neighbours. At M=16 that exempted a sixteenth of the collection from
/// a pass whose doc promised every unreachable node.
fn descentSeeds(alloc: std.mem.Allocator, g: *const Graph, seen: []bool, queue: *std.ArrayList(u32)) !void {
    const n = g.count;
    if (g.entry_point == empty_neighbour or g.entry_point >= n) return;
    // Reached at the level above, starting from the entry point alone.
    var above = std.ArrayList(u32).empty;
    defer above.deinit(alloc);
    try above.append(alloc, g.entry_point);
    var level: u8 = g.max_level;
    while (level >= 1) : (level -= 1) {
        // Walk this level from everything the level above reached.
        var here = std.ArrayList(u32).empty;
        errdefer here.deinit(alloc);
        const mark = try alloc.alloc(bool, n);
        defer alloc.free(mark);
        @memset(mark, false);
        for (above.items) |s| {
            if (g.node_levels[s] >= level and !mark[s]) {
                mark[s] = true;
                try here.append(alloc, s);
            }
        }
        try flood(alloc, g, level, mark, &here);
        above.deinit(alloc);
        above = here;
        if (level == 1) break;
    }
    for (above.items) |s| {
        if (!seen[s]) {
            seen[s] = true;
            try queue.append(alloc, s);
        }
    }
}

/// Give every unreachable node an in-edge, after the build and before publish.
///
/// A node nothing points at is invisible to search at any `ef`, and
/// `linkBack`'s pruning is what creates them: it re-runs the selection
/// heuristic over a full neighbour list plus the new edge and keeps `m`, so an
/// existing back-edge can be evicted, and if it was a node's only in-edge that
/// node is gone. Which edges get evicted depends on the order the builder's
/// threads arrive in, so the *set* of orphans is a draw: 0 to 16 of 1,100,600
/// across three builds of one SIFT1M collection at the same parameters.
///
/// Not, on that evidence, why those builds' recall differs. findings 34
/// measures that spread at 0.00288 of recall@10 at `ef` 512, and sixteen
/// orphans account for 0.0000145 of it, two hundred times too small. Both
/// numbers move with the thread interleaving; neither causes the other.
///
/// Worth doing anyway, on its own merits. An unreachable node is a *hard*
/// ceiling for the queries whose true neighbour it is rather than a slower
/// answer, and the pass is free: 318.43 rps with the call stubbed out against
/// 318.16 with it, p50 identical, on 100,000 random d=1536 points where it
/// repaired exactly one node.
///
/// The repair is cheap because the population is tiny: walk the graph once,
/// and for each node nothing reached, link it from a node that did. The donor
/// is one of the orphan's own out-neighbours where possible (it is nearby by
/// construction, so the edge is a short one and does not distort the graph),
/// preferring one with a free slot so no *other* edge is evicted to make room.
/// Falling back to the entry point guarantees termination when an orphan has no
/// usable out-edge.
///
/// Deterministic given the graph, so two builds that produced the same graph
/// still produce the same graph. It does not make the *build* deterministic;
/// it removes the consequence that made the nondeterminism matter.
///
/// Returns how many nodes it linked.
pub fn repairUnreachable(alloc: std.mem.Allocator, g: *Graph, opts: BuildOptions) !usize {
    if (g.count == 0 or g.entry_point == empty_neighbour) return 0;

    var r = try Repair.init(alloc, g);
    defer r.deinit();
    // Each round after the first pins at least one node, so this ends.
    while (true) {
        try reflood(alloc, g, r.seen, &r.queue);

        // Only in-edges from reachable nodes count: one from an orphan the
        // pass cannot link would keep nothing reachable.
        countInDegree(g, r.seen, r.in_deg);

        // Orphans are repaired in id order and marked `seen` as they go, so a
        // later orphan may legitimately be donated to by an earlier repaired
        // one.
        for (0..g.count) |i| {
            const orphan: u32 = @intCast(i);
            // Unreachable on purpose: the vacuum left it out.
            if (r.seen[orphan] or opts.leavesOut(orphan)) continue;
            // Unlinked when every candidate's edges are load-bearing.
            if (!try r.link(orphan)) continue;
            r.seen[orphan] = true;
            r.added[orphan] = true;
            r.linked += 1;
        }

        // Evictions are rare, so this is usually the one flood.
        if (r.evictions.items.len == 0 or !try r.undoStranding()) break;
    }
    return r.linked;
}

/// `repairUnreachable`'s state.
const Repair = struct {
    alloc: std.mem.Allocator,
    g: *Graph,
    seen: []bool,
    queue: std.ArrayList(u32) = .empty,
    /// In-degree at level 0, maintained as edges move. The first version
    /// of this pass overwrote the donor's last slot when its list was
    /// full, and that evicts an edge: if the evicted target's only
    /// in-edge was the one just removed, and its id is lower than the
    /// orphan being repaired, the loop has already passed it and it stays
    /// unreachable. One node of 20,000 did exactly that. So an edge may
    /// only be evicted when its target has another, and the count is kept
    /// honest as the pass goes.
    in_deg: []u32,
    /// Nodes this call linked, whose new in-edge is never evicted, so each
    /// eviction can be undone without disturbing another.
    added: []bool,
    /// Targets an eviction once stranded: no edge to them is evicted again.
    pinned: []bool,
    evictions: std.ArrayList(Eviction) = .empty,
    linked: usize = 0,

    const Eviction = struct { donor: u32, slot: u32, target: u32, orphan: u32 };

    fn init(alloc: std.mem.Allocator, g: *Graph) !Repair {
        const seen = try alloc.alloc(bool, g.count);
        errdefer alloc.free(seen);
        const in_deg = try alloc.alloc(u32, g.count);
        errdefer alloc.free(in_deg);
        const added = try alloc.alloc(bool, g.count);
        errdefer alloc.free(added);
        @memset(added, false);
        const pinned = try alloc.alloc(bool, g.count);
        @memset(pinned, false);
        return .{ .alloc = alloc, .g = g, .seen = seen, .in_deg = in_deg, .added = added, .pinned = pinned };
    }

    fn deinit(self: *Repair) void {
        self.alloc.free(self.seen);
        self.queue.deinit(self.alloc);
        self.alloc.free(self.in_deg);
        self.alloc.free(self.added);
        self.alloc.free(self.pinned);
        self.evictions.deinit(self.alloc);
    }

    /// Give `orphan` an in-edge from a reachable node, or return false.
    ///
    /// A donor must itself be reachable, or the edge links one orphan to
    /// another and neither becomes findable. Candidates, nearest first: the
    /// orphan's own out-neighbours are close to it by construction, so the
    /// edge added is a short one. The entry point is the guarantee of
    /// termination: it is always reachable.
    fn link(self: *Repair, orphan: u32) !bool {
        const g = self.g;
        const near: u32 = for (g.level0Slice(orphan)) |nb| {
            if (nb == empty_neighbour) break empty_neighbour;
            if (nb < g.count and self.seen[nb]) break nb;
        } else empty_neighbour;
        for ([_]u32{ near, g.entry_point }) |donor| {
            if (donor == empty_neighbour or donor >= g.count) continue;
            if (try self.linkFrom(donor, orphan)) return true;
        }
        return false;
    }

    fn linkFrom(self: *Repair, donor: u32, orphan: u32) !bool {
        const list = self.g.neighbours(donor, 0);
        // A free slot costs no other node an edge.
        for (list) |*slot| {
            if (slot.* == orphan) return true;
            if (slot.* == empty_neighbour) {
                slot.* = orphan;
                self.in_deg[orphan] += 1;
                return true;
            }
        }
        // Full: evict, but only an edge whose target keeps another,
        // that this call did not add, to a target never stranded.
        for (list, 0..) |*slot, si| {
            const target = slot.*;
            if (target < self.g.count and self.in_deg[target] > 1 and !self.added[target] and !self.pinned[target]) {
                self.in_deg[target] -= 1;
                slot.* = orphan;
                self.in_deg[orphan] += 1;
                try self.evictions.append(self.alloc, .{ .donor = donor, .slot = @intCast(si), .target = target, .orphan = orphan });
                return true;
            }
        }
        return false;
    }

    /// Undo each eviction that stranded its target, and return whether any
    /// did, in which case the pass runs again for what is still unreached.
    ///
    /// The in-degree cannot tell that a target's other in-edge comes from
    /// a node reachable only through the target, so an eviction can still
    /// strand it. Flood once and undo each eviction whose target was lost,
    /// pinning the target. If every evicted target is reached, every node that
    /// was reached still is: along its old path, each edge is intact or was
    /// evicted, and an evicted edge's target is reached some other way.
    fn undoStranding(self: *Repair) !bool {
        try reflood(self.alloc, self.g, self.seen, &self.queue);
        // Every eviction still in place is checked, not only this round's:
        // undoing one can strand the target of one kept earlier.
        var undone = false;
        var k: usize = 0;
        while (k < self.evictions.items.len) {
            const e = self.evictions.items[k];
            if (self.seen[e.target]) {
                k += 1;
                continue;
            }
            const list = self.g.neighbours(e.donor, 0);
            std.debug.assert(list[e.slot] == e.orphan);
            list[e.slot] = e.target;
            self.added[e.orphan] = false;
            self.pinned[e.target] = true;
            self.linked -= 1;
            undone = true;
            _ = self.evictions.swapRemove(k);
        }
        return undone;
    }
};

/// `seen` recomputed from scratch: the descent's seeds and everything they
/// reach at level 0.
fn reflood(alloc: std.mem.Allocator, g: *const Graph, seen: []bool, queue: *std.ArrayList(u32)) !void {
    @memset(seen, false);
    queue.clearRetainingCapacity();
    try descentSeeds(alloc, g, seen, queue);
    try flood(alloc, g, 0, seen, queue);
}

/// Each node's level-0 in-edges, from the nodes in `from` or from all.
fn countInDegree(g: *const Graph, from: ?[]const bool, in_deg: []u32) void {
    @memset(in_deg, 0);
    for (0..g.count) |i| {
        if (from) |f| if (!f[i]) continue;
        for (g.level0Slice(@intCast(i))) |nb| {
            if (nb == empty_neighbour) break;
            if (nb < g.count) in_deg[nb] += 1;
        }
    }
}

/// Which nodes a search can arrive at, one flag per node. Caller frees.
pub fn reached(alloc: std.mem.Allocator, g: *const Graph) ![]bool {
    const seen = try alloc.alloc(bool, g.count);
    errdefer alloc.free(seen);
    var queue = std.ArrayList(u32).empty;
    defer queue.deinit(alloc);
    try reflood(alloc, g, seen, &queue);
    return seen;
}

/// Nodes reachable at level 0, following out-edges, from every node the
/// descent can land on (`descentSeeds`).
///
/// The existing connectivity test asks whether each node has an out-edge,
/// which is not the same question. A node with sixteen out-edges and no
/// in-edges is invisible to search: nothing ever arrives at it. Recall of the
/// whole index is bounded by this set, at any `ef`.
pub fn reachability(alloc: std.mem.Allocator, g: *const Graph) !struct {
    reachable: usize,
    in_degree_zero: usize,
    unreachable_with_out_edges: usize,
} {
    const n = g.count;
    const seen = try reached(alloc, g);
    defer alloc.free(seen);

    var reachable: usize = 0;
    for (seen) |s| reachable += @intFromBool(s);

    // In-degree at level 0, to separate "pruned out of everyone's list" from
    // "reachable but only through a long path".
    const in_deg = try alloc.alloc(u32, n);
    defer alloc.free(in_deg);
    countInDegree(g, null, in_deg);
    var zero: usize = 0;
    var orphan_with_edges: usize = 0;
    for (0..n) |i| {
        if (in_deg[i] == 0) zero += 1;
        if (!seen[i] and g.level0Slice(@intCast(i))[0] != empty_neighbour) orphan_with_edges += 1;
    }
    return .{
        .reachable = reachable,
        .in_degree_zero = zero,
        .unreachable_with_out_edges = orphan_with_edges,
    };
}
