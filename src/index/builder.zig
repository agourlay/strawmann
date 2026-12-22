//! The serial HNSW builder and the scorer it builds through (`build.zig`
//! has the design: two modes, because §8.7 demands both).

const std = @import("std");
const hnsw = @import("hnsw.zig");
const heap = @import("../heap.zig");
const visited = @import("visited.zig");

const Graph = hnsw.Graph;
const Candidate = heap.Candidate;
const empty_neighbour = hnsw.empty_neighbour;

/// How the builder compares points, without owning the vectors.
///
/// One hook, because the builder only ever asks one question. It used to take
/// three: `vector(node)` handed out a node's stored vector so it could be
/// passed to `to_query(vector, other)`, which is `between(node, other)` spelled
/// with an intermediate. That indirection also assumed a stored vector *is* an
/// fp32 slice, which stopped being true the moment a collection could store
/// f16 or u8, and the assumption was invisible until a build panicked.
pub const Scorer = struct {
    ctx: *const anyopaque,
    /// Similarity between two stored points, higher is better.
    between: *const fn (ctx: *const anyopaque, a: u32, b: u32) f32,
    /// A second similarity for choosing which neighbours a node keeps, when
    /// `between` is a cheaper approximation: the construction's searches run
    /// on `between`, their candidates are rescored with this before the
    /// selection heuristic, and back-link pruning uses it throughout. Null:
    /// `between` does both. findings 68: SQ8 codes alone cost 0.0018 of
    /// recall; the stored edges are what a search walks, so they are chosen
    /// on fp32.
    select_ctx: ?*const anyopaque = null,
    select: ?*const fn (ctx: *const anyopaque, a: u32, b: u32) f32 = null,
    /// Ask for `node`'s stored row before `between` reads it, as
    /// `hnsw.Scorer.prefetch` does for a query. Null: the construction's
    /// search scores each neighbour as it reaches it, one cache miss after
    /// another. Set by `--build-prefetch` (findings 8), off until measured.
    prefetch: ?*const fn (ctx: *const anyopaque, node: u32) void = null,

    /// The selection similarity, `between` where none is set.
    pub fn selectBetween(self: Scorer) struct { f: *const fn (ctx: *const anyopaque, a: u32, b: u32) f32, ctx: *const anyopaque } {
        if (self.select) |f| return .{ .f = f, .ctx = self.select_ctx.? };
        return .{ .f = self.between, .ctx = self.ctx };
    }
};

/// The build's scorer adapter for `hnsw.Walk`: scores against the stored
/// point being inserted, with no filter and no bound, and prefetches the next
/// candidate's list only when the row prefetch is on (`--build-prefetch`).
const InsertScore = struct {
    pub const filtered = false;
    pub const bounded = false;
    pub const gate_next_row = true;

    ctx: *const anyopaque,
    between: *const fn (ctx: *const anyopaque, a: u32, b: u32) f32,
    prefetch: ?hnsw.PrefetchFn,
    /// The point being inserted.
    node: u32,

    pub inline fn score(s: InsertScore, n: u32) f32 {
        return s.between(s.ctx, s.node, n);
    }
};

const InsertWalk = hnsw.Walk(InsertScore, visited.Generation);

/// What a build does beyond inserting nodes 0, 1, 2, ... Everything here is
/// borrowed for the build and read by nothing after it.
pub const BuildOptions = struct {
    /// Optional stable key per node for the level draw (`assignLevelKey`).
    ///
    /// Null keeps the node id as the key, which is what every graph built
    /// before this existed used. Set, it makes the level assignment a property
    /// of the *point* rather than of the offset it happened to be given, which
    /// is what stops two uploads of one corpus producing two different graphs.
    level_keys: ?[]const u64 = null,
    /// Set while a build fills its graph, so the collection it is for can
    /// stop it: a dropped collection's build is work nothing will read, and
    /// the drop waits for it. Null for every graph built elsewhere.
    cancel: ?*const std.atomic.Value(bool) = null,

    /// Optional order to *insert* nodes in, as node ids: `insert_order[k]` is
    /// the node the build links k-th. Null inserts 0, 1, 2, ...
    ///
    /// Which is arrival order, because `ids.IdSpace.reserve` hands out offsets
    /// as points arrive. `decisions.md` measures what that costs: eight
    /// concurrent upload streams link the corpus in a different sequence every
    /// pass, which is the whole of findings 34's per-build recall draw, and it
    /// is the *sequence* rather than the level assignment that does it. An
    /// order derived from something stable (the external id) is what puts
    /// every pass back in one regime.
    ///
    /// Covers `[from, count)` at its own indices. The parallel build's only.
    insert_order: ?[]const u32 = null,
    /// Nodes the build leaves unlinked: the collection's tombstones when the
    /// build started, which is Qdrant's vacuum (a segment rebuilt without
    /// its deleted points).
    left_out: ?*const std.bit_set.Dynamic = null,

    /// Whether the build has been asked to stop.
    pub fn cancelled(self: BuildOptions) bool {
        return if (self.cancel) |c| c.load(.acquire) else false;
    }

    /// Whether the build leaves `node` out: no edges from it, none to it, and
    /// never the entry point, so no search reaches it (`left_out`).
    pub fn leavesOut(self: BuildOptions, node: u32) bool {
        const s = self.left_out orelse return false;
        return node < s.bit_length and s.isSet(node);
    }

    /// The node the build links `i`-th (`insert_order`).
    pub fn nodeAt(self: BuildOptions, i: usize) u32 {
        return if (self.insert_order) |o| o[i] else @intCast(i);
    }
};

/// Assign levels to `from..count` and lay out their upper-level CSR offsets.
///
/// `Graph.init` sizes `upper_neighbours` from an *expected* level distribution
/// (`(capacity / 4 + 1) * m * 2`, generous at m=16 where the expected total is
/// `capacity * m / (m - 1)`), so the budget is a heuristic and the layout is
/// what discovers whether it held. That check used to be
/// `std.debug.assert(cursor <= upper_neighbours.len)`, which is nothing at all
/// in ReleaseFast: past the budget, every `upperSlice` on a high node is an
/// out-of-bounds write into the heap. `api/collections.zig` bounds `m` to
/// [4, 512] specifically because of this. This is
/// that guard.
///
/// Returning an error rather than growing the arena: growth mid-build is the
/// allocation policy §3 declines to pay for ("capacity is preallocated... and
/// never grown mid-run"), and a build that cannot lay out its own graph is a
/// refusal the caller can report, not a condition to paper over.
///
/// `cursor` is a `usize` while the offsets it writes are `u32`: the running
/// total is bounded by the check below, but computing it in the narrower type
/// would let it wrap past the comparison that catches it.
pub fn layoutUpperLevels(g: *Graph, from: usize, count: usize, level_keys: ?[]const u64) error{CsrOverflow}!void {
    var cursor: usize = if (from == 0) 0 else g.upper_offsets[from];
    for (from..count) |i| {
        const node: u32 = @intCast(i);
        const lvl = if (level_keys) |k|
            hnsw.assignLevelKey(g.params, k[node])
        else
            hnsw.assignLevel(g.params, node);
        g.node_levels[node] = lvl;
        g.upper_offsets[node] = @intCast(cursor);
        cursor += @as(usize, lvl) * g.params.m;
        if (cursor > g.upper_neighbours.len) return error.CsrOverflow;
    }
    g.upper_offsets[count] = @intCast(cursor);
}

/// Insert one appended point into a graph that is already being searched.
///
/// The rebuild path builds a *separate* graph and publishes it, so no reader
/// ever walks a graph that is being written. This does the opposite, which is
/// what W11 wants: a point appended to a collection joins the live graph
/// instead of waiting in the pending tail for a rebuild that re-does the whole
/// corpus.
///
/// Three properties make it safe, and all three are tested rather than argued:
///
///   * a reader never sees an invalid id. `linkBack` publishes a pruned row as
///     a prefix write then the empties (`Builder.writeList`), so a concurrent
///     reader can observe a *shorter* row and expand fewer neighbours, which
///     costs recall and not correctness ("searches against a graph being
///     mutated see only valid ids").
///   * a node is in exactly one of the two regions a query answers from. The
///     count is published *after* the node is fully linked, and the traversal
///     is bounded by the reader's own snapshot (`hnsw.Index.bound`), so a
///     node is either traversed or scanned in the tail, never both and never
///     neither. The entry point is promoted before the count, so a reader
///     can start on a node past its snapshot; the walk expands it and never
///     admits it (`Walk.searchLayer`).
///   * there is room. The graph is allocated at the collection's capacity
///     rather than at the built count, and the CSR cursor carries forward, so
///     `layoutUpperLevels` extends by one node without a second pass.
///
/// The caller holds the collection's write lock, so there is one writer; the
/// builder therefore runs unsynchronised, as the serial build does.
pub fn insertLive(b: *Builder, node: u32) error{CsrOverflow}!void {
    const g = b.graph;
    // Only ever extends the frontier by one. A graph that is already behind has
    // a pending tail, and filling the gap out of order would leave nodes that
    // neither region covers.
    std.debug.assert(@atomicLoad(usize, &g.count, .acquire) == node);
    try layoutUpperLevels(g, node, node + 1, null);
    b.insertOne(node);
    b.promoteEntry(node);
    // Last, and with release: a reader that sees this count finds the node
    // fully linked, and one that does not scans it in the tail instead.
    @atomicStore(usize, &g.count, @as(usize, node) + 1, .release);
}

pub const Builder = struct {
    graph: *Graph,
    scorer: Scorer,

    scratch_vis: visited.Generation,
    frontier: []Candidate,
    results: []Candidate,
    candidates: []Candidate,
    /// The new node's selection at every level it lives on, `m0` slots per
    /// level (see `selectionAt`). Kept for the whole insertion because the
    /// back-links are created only after every level's list is written.
    selected: []u32,
    /// A *separate* selection buffer for `linkBack`.
    ///
    /// `insertOne` iterates `selected[0..n_sel]` while calling `linkBack`, and
    /// `linkBack`'s pruning path re-runs neighbour selection. Sharing one
    /// buffer meant that as soon as any neighbour's list was full, the
    /// remaining iterations read *that neighbour's* pruned list instead of the
    /// new node's selection: some chosen reverse edges were never created and
    /// spurious ones were. Deterministic, so the checksum-stability and recall
    /// tests stayed green while the graph was quietly worse.
    link_selected: []u32,

    /// Set only by `buildParallel`. When null, `insertOne` runs unsynchronised,
    /// which is both correct and faster for the serial build.
    locks: ?*NodeLocks = null,
    contention: u64 = 0,
    /// Set only by `buildParallel`: the shared `(max_level, entry_point)` pair
    /// as one atomic word, see `Graph.Entry`. When null, `insertOne` reads
    /// the graph's fields directly, which is the serial build.
    entry: ?*const std.atomic.Value(u64) = null,

    pub fn init(alloc: std.mem.Allocator, graph: *Graph, scorer: Scorer) !Builder {
        const p = graph.params;
        const ef = @max(p.ef_construct, p.m0 + 1);
        // Six allocations, so five errdefers: a struct literal would leak
        // everything before the one that failed.
        var scratch_vis = try visited.Generation.init(alloc, graph.capacity);
        errdefer scratch_vis.deinit(alloc);
        const frontier = try alloc.alloc(Candidate, ef * 2);
        errdefer alloc.free(frontier);
        const results = try alloc.alloc(Candidate, ef);
        errdefer alloc.free(results);
        const candidates = try alloc.alloc(Candidate, ef + p.m0 + 1);
        errdefer alloc.free(candidates);
        const selected = try alloc.alloc(u32, p.m0 * (@as(usize, hnsw.level_cap) + 1));
        errdefer alloc.free(selected);
        const link_selected = try alloc.alloc(u32, p.m0);
        return .{
            .graph = graph,
            .scorer = scorer,
            .scratch_vis = scratch_vis,
            .frontier = frontier,
            .results = results,
            .candidates = candidates,
            .selected = selected,
            .link_selected = link_selected,
        };
    }

    pub fn deinit(self: *Builder, alloc: std.mem.Allocator) void {
        self.scratch_vis.deinit(alloc);
        alloc.free(self.frontier);
        alloc.free(self.results);
        alloc.free(self.candidates);
        alloc.free(self.selected);
        alloc.free(self.link_selected);
    }

    /// Insert nodes `0..count` in ascending order.
    ///
    /// §8.7 option (c). Deterministic for a given (seed, dataset): the
    /// insertion order is fixed, the level assignment is a pure function of the
    /// node id, and every tie is broken by the total order of §8.7.
    /// `opts.insert_order` is not read here.
    pub fn buildSerial(self: *Builder, count: usize, opts: BuildOptions) error{ CsrOverflow, Cancelled }!void {
        const g = self.graph;
        g.count = 0;
        g.entry_point = empty_neighbour;
        g.max_level = 0;
        @memset(g.level0, empty_neighbour);
        @memset(g.upper_neighbours, empty_neighbour);

        // Assign levels and lay out the CSR offsets first, so an insertion can
        // write into any node's upper lists without a second allocation pass.
        try layoutUpperLevels(g, 0, count, opts.level_keys);

        for (0..count) |i| {
            if (opts.cancelled()) return error.Cancelled;
            if (!opts.leavesOut(@intCast(i))) {
                self.insertOne(@intCast(i));
                self.promoteEntry(@intCast(i));
            }
            g.count = i + 1;
        }
        // Every node left out: entered at one every search rejects.
        if (count > 0 and g.entry_point == empty_neighbour) g.entry_point = 0;
    }

    pub fn insertOne(self: *Builder, node: u32) void {
        const g = self.graph;
        const node_level = g.node_levels[node];

        // Both halves of the entry point, read together.
        //
        // The parallel build promotes under `entry_lock` by writing
        // `max_level` and then `entry_point`, and an insertion on another
        // thread used to read the two fields separately and unlocked. Between
        // its two loads a promotion could land, leaving it with the *new*
        // `max_level` and the *old* `entry_point`: a descent starting at a
        // level the old entry does not have, indexing a CSR row it does not
        // own. `Graph.Entry` packs the pair into one word so a load is
        // either wholly before or wholly after the promotion. Serial builds
        // have no promotion in flight and read the fields, which keeps the
        // §8.7 checksum test unchanged.
        const snap: Graph.Entry = if (self.entry) |e|
            Graph.Entry.unpack(e.load(.acquire))
        else
            .{ .entry_point = g.entry_point, .max_level = g.max_level };

        if (snap.entry_point == empty_neighbour) {
            g.publishEntry(node, node_level);
            return;
        }

        self.scratch_vis.beginQuery();

        // Phase 1: greedy descent from the entry point down to the level just
        // above this node's own, one node per level, the query path's own
        // descent (`hnsw.Walk.descend`).
        const w = self.walk(node);
        var ep = snap.entry_point;
        var ep_score = self.scorer.between(self.scorer.ctx, node, ep);
        var level = snap.max_level;
        while (level > node_level) : (level -= 1) {
            const best = w.descend(ep, ep_score, level);
            ep = best.id;
            ep_score = best.score;
        }

        // Phase 2: on each level the node belongs to, run an ef_construct
        // search and write the node's own list. Bounded by the *snapshot's*
        // max level: the descent above started there, so `ep` is only known
        // to be reachable from that height.
        //
        // The back-links wait for Phase 3. A node is reachable only through
        // in-edges, and the first in-edge is what a back-link creates, so
        // deferring them keeps the node invisible until *every* level's list
        // is written. Creating them level by level published the node at
        // level l+1 while its level-l list was still empty: another thread
        // descending through it searched level l from a node with no
        // neighbours, came back with a one-element result, and linked its own
        // node to that alone; the write of the real list then dropped that
        // back-link too. 43 of 20,000 nodes unreachable at 8 threads on d=16
        // random points, and 52 level-0 searches returning under five
        // candidates, against 0 and 0 serially. Order does not change the
        // serial graph: lists at different levels are independent.
        const top: u8 = @min(node_level, snap.max_level);
        var n_sel_at: [@as(usize, hnsw.level_cap) + 1]usize = undefined;
        var lvl: i32 = top;
        while (lvl >= 0) : (lvl -= 1) {
            const l: u8 = @intCast(lvl);
            // `m` (Phase 3) is the cap on a *neighbour's* list when a
            // back-link is pruned into it; `m_select` is how many the new node
            // picks for itself. They are not the same number, and using `m0`
            // for both at level 0 was the second half of the connectivity
            // defect.
            //
            // The reference algorithm selects `M` for the new element and uses
            // `Mmax0 = 2M` only as the eviction cap (hnswlib's
            // `mutuallyConnectNewElement`: `getNeighborsByHeuristic2(top, M_)`
            // with `Mcurmax = maxM0_`). Selecting `m0` here doubled the number
            // of back-links every insertion forces, and each back-link into a
            // full list evicts somebody, so twice the eviction pressure on
            // exactly the nodes whose last in-edge was at stake.
            const m_select = g.params.m;

            // Fresh visited epoch per level: a node reachable on level 1 must
            // still be reachable on level 0, and carrying the marks down would
            // silently truncate the level-0 candidate set.
            self.scratch_vis.beginQuery();
            var results = heap.TopK.init(self.results, g.params.ef_construct);
            const entries = [_]Candidate{.{ .id = ep, .score = ep_score }};
            w.searchLayer(self.frontier, &entries, l, &results, {});
            const found = results.finish();
            // `beginQuery` just ran, so `ep` passes `testAndSet` and is always
            // the first result: the search cannot come back empty.
            std.debug.assert(found.len > 0);
            // The next level's search starts here, in the search's own scale.
            const next_ep = found[0];

            // Select this node's neighbours from the search result, rescored
            // first where selection has its own similarity (`Scorer.select`).
            const sel = self.scorer.selectBetween();
            if (self.scorer.select != null) {
                for (found) |*c| c.score = sel.f(sel.ctx, node, c.id);
                std.mem.sort(Candidate, found, {}, Candidate.betterFirst);
            }
            const selected = self.selectionAt(l);
            const n_sel = hnsw.selectNeighboursHeuristic(
                found,
                m_select,
                sel.f,
                sel.ctx,
                selected[0..m_select],
            );
            n_sel_at[l] = n_sel;
            {
                self.lockNode(node);
                defer self.unlockNode(node);
                const list = g.neighbours(node, l);
                // Nothing points at this node yet, so nobody has written here
                // and nobody is reading: the list is still as `buildParallel`
                // cleared it. Written in place, tail last, all the same, so
                // that no list in the graph ever passes through an
                // all-empty state under a reader (see `linkBack`).
                std.debug.assert(list[0] == empty_neighbour);
                writeList(list, selected[0..n_sel]);
            }

            ep = next_ep.id;
            ep_score = next_ep.score;
            if (lvl == 0) break;
        }

        // Phase 3: publish. The reverse edges, re-pruning each affected
        // neighbour; bottom-up, so the level a thread can first reach this
        // node on is one whose lists below are all in place. The selection is
        // read from scratch rather than from the node's own list, which is
        // shared the moment the first back-link lands.
        var pub_lvl: usize = 0;
        while (pub_lvl <= top) : (pub_lvl += 1) {
            const l: u8 = @intCast(pub_lvl);
            const m = if (l == 0) g.params.m0 else g.params.m;
            for (self.selectionAt(l)[0..n_sel_at[l]]) |other| {
                self.linkBack(other, node, l, m);
            }
        }

        // Entry-point promotion is deliberately *not* done here.
        //
        // `buildSerial` performs it below and `buildParallel` performs it under
        // `entry_lock`. Doing it here as well meant the racy write always won
        // the race with the locked one, so the lock was dead code: an
        // interleaving could leave `max_level` raised by one thread and
        // `entry_point` set by another to a node that does not reach that
        // level, after which every descent indexes a CSR row the node does not
        // own.
    }

    /// The `m0`-slot row of `selected` that holds one level's selection.
    fn selectionAt(self: *Builder, level: u8) []u32 {
        const m0 = self.graph.params.m0;
        return self.selected[@as(usize, level) * m0 ..][0..m0];
    }

    /// Promote `node` to the entry point if it out-ranks the current one.
    ///
    /// Serial callers only; `buildParallel` has its own locked version.
    /// Through `publishEntry`, since `insertLive` promotes in a graph that
    /// readers are traversing.
    fn promoteEntry(self: *Builder, node: u32) void {
        const g = self.graph;
        if (g.node_levels[node] > g.max_level) g.publishEntry(node, g.node_levels[node]);
    }

    inline fn lockNode(self: *Builder, node: u32) void {
        if (self.locks) |l| l.lock(node, &self.contention);
    }

    inline fn unlockNode(self: *Builder, node: u32) void {
        if (self.locks) |l| l.unlock(node);
    }

    /// Add `from -> to` on `level`, pruning back to `m` if the list is full.
    ///
    /// The re-pruning is what keeps the graph's degree bounded, and doing it
    /// with the same heuristic as the forward direction is what keeps the graph
    /// navigable, a plain "drop the worst" would accumulate edges into dense
    /// regions exactly as §6.5 warns.
    fn linkBack(self: *Builder, from: u32, to: u32, level: u8, m: usize) void {
        const g = self.graph;
        self.lockNode(from);
        defer self.unlockNode(from);
        const list = g.neighbours(from, level);
        // Before the scan below, which is what consumes the invariant. Placed
        // after the write instead, it could never fire: the prune branch is
        // reached only when the list is entirely full, so its `writeList` makes
        // the property true by construction. A hole punched by another writer
        // reaches *this* scan, which stops at it, fills it with `to` and
        // returns -- leaving the duplicate it was checking for further down
        // the list, which is the failure this exists to catch.
        assertEmptiesAreASuffix(list);

        for (list) |*slot| {
            if (slot.* == to) return; // already linked
            if (slot.* == empty_neighbour) {
                slot.* = to;
                return;
            }
        }

        // Full. Re-run selection over the existing neighbours plus the new one,
        // on the selection similarity: this decides a stored edge.
        const sel = self.scorer.selectBetween();
        var n: usize = 0;
        for (list) |existing| {
            self.candidates[n] = .{
                .id = existing,
                .score = sel.f(sel.ctx, from, existing),
            };
            n += 1;
        }
        self.candidates[n] = .{ .id = to, .score = sel.f(sel.ctx, from, to) };
        n += 1;

        const cands = self.candidates[0..n];
        std.mem.sort(Candidate, cands, {}, Candidate.betterFirst);

        const kept = hnsw.selectNeighboursHeuristic(
            cands,
            m,
            sel.f,
            sel.ctx,
            self.link_selected[0..m],
        );
        // In place, tail last: same invariant as `insertOne`, an unlocked
        // reader sees a stale-but-valid list, never an empty one.
        writeList(list, self.link_selected[0..kept]);
    }

    /// Replace `list` under readers that take no lock: ids first, empties
    /// after, each slot in one store. A `@memset` may write bytes: the
    /// self-hosted Debug backend's does, and a reader found half an id. The
    /// unit tests use LLVM, so the live graph histories are what cover this.
    fn writeList(list: []u32, ids: []const u32) void {
        for (list[0..ids.len], ids) |*slot, id| @atomicStore(u32, slot, id, .monotonic);
        for (list[ids.len..]) |*slot| @atomicStore(u32, slot, empty_neighbour, .monotonic);
    }

    /// Empty slots form a suffix, for a caller holding this node's lock.
    ///
    /// The scan at the top of `linkBack` returns at the *first* empty slot, so
    /// an empty followed by a live neighbour would make it fill the hole and
    /// leave the duplicate it was checking for further down the list.
    ///
    /// Deliberately *not* a claim about what a concurrent reader sees. The
    /// writers publish a new list as a prefix write followed by the empties
    /// (`writeList`), so in between the row genuinely reads
    /// `[new0, new1, empty, old3]`, and the unlocked descents and layer
    /// searches (`hnsw.Walk`) can observe exactly that: they break at the first
    /// empty and expand a shorter row, which is the connectivity loss this
    /// file measures at 8 threads. That is a known cost of lock-free reads,
    /// not something this rules out. The comment at the write site is the
    /// accurate one -- never an empty *list*, since slot 0 always carries a
    /// live id.
    ///
    /// Three writers maintain it, not two: `insertOne`, `linkBack`, and
    /// `repairUnreachable`, which runs after every parallel build. The third
    /// preserves it only incidentally -- its fill loop takes the first empty
    /// and its evict loop runs only on a full row -- and, being outside
    /// `Builder`, cannot call this.
    inline fn assertEmptiesAreASuffix(list: []const u32) void {
        if (!@import("builtin").mode.runtimeSafety()) return;
        var seen_empty = false;
        for (list) |n| {
            if (n == empty_neighbour) {
                seen_empty = true;
            } else {
                std.debug.assert(!seen_empty);
            }
        }
    }

    /// The walk that inserts `node`: the query path's descent and layer
    /// search (`hnsw.Walk`), scoring against `node` itself.
    fn walk(self: *Builder, node: u32) InsertWalk {
        return .{
            .graph = self.graph,
            .vis = &self.scratch_vis,
            .s = .{
                .ctx = self.scorer.ctx,
                .between = self.scorer.between,
                .prefetch = self.scorer.prefetch,
                .node = node,
            },
        };
    }
};

/// A per-node spinlock.
///
/// One byte per node: 1 MB at 1M points, against 128 MB for level 0 itself.
/// A striped lock array would be smaller but would serialise unrelated nodes
/// that happen to share a stripe, and §6.5 asks to "measure lock contention
/// explicitly", striping would make the measurement about the stripe count
/// rather than about the graph.
pub const NodeLocks = struct {
    flags: []std.atomic.Value(u8),

    pub fn init(alloc: std.mem.Allocator, n: usize) !NodeLocks {
        const flags = try alloc.alloc(std.atomic.Value(u8), n);
        for (flags) |*f| f.* = .init(0);
        return .{ .flags = flags };
    }

    pub fn deinit(self: *NodeLocks, alloc: std.mem.Allocator) void {
        alloc.free(self.flags);
    }

    pub fn lock(self: *NodeLocks, node: u32, contention: *u64) void {
        var spins: u32 = 0;
        while (self.flags[node].swap(1, .acquire) != 0) {
            spins += 1;
            std.atomic.spinLoopHint();
            // Yield after a short spin rather than burning a core: neighbour
            // list updates are short but a descheduled lock holder would
            // otherwise pin a spinner for a full timeslice.
            if (spins % 64 == 0) std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
        }
        if (spins > 0) contention.* += 1;
    }

    pub fn unlock(self: *NodeLocks, node: u32) void {
        self.flags[node].store(0, .release);
    }

    // No pair locking: no path holds two node locks at once (`insertOne`
    // releases its node before phase 3, `linkBack` takes only `from`), and
    // a `lockPair` that documented a deadlock the code could not have sat
    // here unused until 2026-09-03.
};
