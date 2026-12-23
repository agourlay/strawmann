//! The scorer a walk calls, and the graph walk shared by the query path
//! (`hnsw.Index`) and the build (`build.Builder`). Split out of `hnsw.zig`.

const std = @import("std");
const heap = @import("../heap.zig");
const graph = @import("graph.zig");

const Candidate = heap.Candidate;
const Graph = graph.Graph;
const empty_neighbour = graph.empty_neighbour;

/// How many of a node's neighbours a two-hop walk scores to cross a
/// stretch of rejected points (`Walk.bridge`). Measured on
/// laion-small-clip's W16, in engine instructions per query at ef 32
/// against the walk without it (1.02M): all 32 neighbours 2.56M, eight
/// 2.32M, four 1.94M, for recall@10 of 0.9733, 0.9719 and 0.9695
/// (2026-11-13, development-grade).
pub const bridge_width = 4;

/// The predicate a filtered walk admits by (`hnsw.Index.Filter`).
///
/// A predicate applied to *results*, never to the traversal.
///
/// §3 keeps deletes as a tombstone bitmap with no compaction, so deleted
/// points remain in the graph and remain load-bearing: skipping them while
/// expanding would disconnect the traversal and collapse recall. They must
/// therefore be dropped on the way out.
///
/// Doing that *after* the caller's heap has already truncated to `k`
/// returns short pages, the graph path returned 8 of a requested 10 at 30%
/// tombstones while the exact path returned 10, so the two disagreed on
/// result *count*, not merely on order. Over-fetching by the expected
/// deleted fraction does not fix it either: the fraction among a query's
/// nearest `k` is a small sample and its variance is what shows up as a
/// short page. Filtering against the `ef`-sized candidate set was
/// closer, and still short whenever `ef == k`; the predicate is now
/// applied as candidates are *admitted* to that set (`searchLayer`), so
/// it holds `ef` live points, and only then truncated to `k`.
pub const Filter = struct {
    pred: *const fn (ctx: *const anyopaque, node: u32) bool,
    ctx: *const anyopaque,
    /// Traverse ACORN-1 style (`searchLayer`): a rejected node is not
    /// scored but hopped through to its neighbours. For a predicate that
    /// is a bit test; one that reads a payload blob would pay it for every
    /// two-hop neighbour, so it stays off there, and for tombstones.
    two_hop: bool = false,
    /// An exact count lets the automatic two-hop plan bound the work it
    /// spends crossing regions without a single admitted neighbour.
    bridge_limit: u32 = std.math.maxInt(u32),

    pub fn limitBridges(self: *Filter, matches: usize) void {
        self.bridge_limit = @intCast(matches / bridge_width);
    }

    pub fn admits(self: Filter, node: u32) bool {
        return self.pred(self.ctx, node);
    }
};

/// How a search scores one candidate. A callback keeps the graph independent
/// of where vectors live, so the same code serves the in-memory collection
/// and the mmap-backed one of §6.4.
///
/// No query parameter: the query belongs to `ctx`, which is prepared once per
/// search and holds it in whatever form the comparison needs. It used to be an
/// argument, and both production scorers ignored it (`fn score(ctx, _: []const
/// f32, node)`) because an fp32 query is the wrong thing to compare against a
/// f16 or uint8 collection. A parameter that every real implementation
/// discards is not an abstraction, it is an invitation to use it and score in
/// the wrong precision.
pub const ScoreFn = *const fn (ctx: *const anyopaque, node: u32) f32;

/// Touch the first line of a node's stored row (`Scorer.prefetch`).
pub const PrefetchFn = *const fn (ctx: *const anyopaque, node: u32) void;

/// A prepared query bound to the function that scores with it.
///
/// The engine has two of these and they are not the same state: `core.Probe`
/// knows what a *stored row* looks like (f32, f16 or u8), `quantized.Query`
/// knows what an *encoding* looks like (SQ8, binary, PQ). Merging them would
/// make a union of two unrelated subsystems. What they genuinely share is this
/// binding, which every call site was spelling out by hand as a `@ptrCast`
/// beside a function name that had to match it. `build.Scorer` is the same
/// idea for the builder; search simply lacked the name.
pub const Scorer = struct {
    ctx: *const anyopaque,
    call: ScoreFn,
    /// Touch the first line of `node`'s stored row so it is on its way
    /// before `call` needs it. Optional: a scorer over a store that has no
    /// row to prefetch (or one too cheap to matter) leaves it null and the
    /// traversal skips the pass.
    prefetch: ?PrefetchFn = null,

    /// Bind a prepared query. `T` must expose
    /// `fn score(ctx: *const anyopaque, node: u32) f32`, and may expose
    /// `fn prefetch(ctx: *const anyopaque, node: u32) void`.
    ///
    /// The pointer and the function come from one place, so they cannot be
    /// paired wrongly: passing one type's context with another's scorer is a
    /// compile error rather than a cast that silently reinterprets memory.
    pub fn of(prepared: anytype) Scorer {
        const T = @typeInfo(@TypeOf(prepared)).pointer.child;
        return .{
            .ctx = @ptrCast(prepared),
            .call = T.score,
            .prefetch = if (@hasDecl(T, "prefetch")) T.prefetch else null,
        };
    }
};

/// The graph walk itself, shared by the query path (`Index`) and the build
/// (`build.Builder`): the greedy descent through the upper levels and the
/// `ef`-bounded best-first search of one layer.
///
/// They were two copies, and the build's lagged behind: it got the query
/// path's prefetch only on 2026-11-12, a year of construction without it,
/// because nobody changing one remembered the other. Everything they differ in
/// is a comptime property of `S`, the scorer adapter, so each instantiation
/// compiles to what its hand-written copy did:
///
/// - `fn score(s: S, node: u32) f32`: the query path scores against its
///   prepared query (`Scorer.call`), the build against the stored point it is
///   inserting (`build.Scorer.between`).
/// - fields `ctx` and `prefetch: ?PrefetchFn`: the row prefetch, which may be
///   absent.
/// - `S.filtered`: whether a `Filter`, and with it the two-hop walk, exists.
///   The build walks unfiltered and the branches fold away.
/// - `S.bounded`: whether ids at or past `s.bound` are skipped (`Index.bound`).
///   The build walks the graph it is itself extending, with no snapshot.
/// - `S.gate_next_row`: whether the next candidate's neighbour list is
///   prefetched only when `prefetch` is set (the build, whose prefetch is a
///   flag, `--build-prefetch`) or always (the query path).
pub fn Walk(comptime S: type, comptime Visited: type) type {
    return struct {
        const Self = @This();

        /// What `searchLayer` takes for a filter: nothing at all for an
        /// unfiltered walk.
        pub const FilterArg = if (S.filtered) ?Filter else void;
        pub const Outcome = if (S.filtered) enum { complete, scan } else void;

        graph: *const Graph,
        vis: *Visited,
        s: S,

        inline fn outOfBound(w: Self, n: u32) bool {
            return if (comptime S.bounded) n >= w.s.bound else false;
        }

        inline fn admits(filter: FilterArg, n: u32) bool {
            if (comptime !S.filtered) return true;
            return filter == null or filter.?.admits(n);
        }

        /// Greedy descent through one upper level: from `entry`, repeatedly
        /// move to the best neighbour until no neighbour improves. Ties go to
        /// the lower id, §8.7's total order (`Candidate.better`), not to
        /// whichever came first in the neighbour list.
        pub fn descend(w: Self, entry: u32, entry_score: f32, level: u8) Candidate {
            var best = Candidate{ .id = entry, .score = entry_score };
            var improved = true;
            while (improved) {
                improved = false;
                // §6.5's prefetch discipline is the scorer's: the arena is
                // behind the `score` callback, so the index cannot issue
                // vector prefetches itself (`Scorer.prefetch`); a named no-op
                // stood here for it.
                const ns = w.graph.neighbours(best.id, level);
                for (ns) |n| {
                    if (n == empty_neighbour) break;
                    if (w.outOfBound(n)) continue;
                    const s = w.s.score(n);
                    const c = Candidate{ .id = n, .score = s };
                    if (c.better(best)) {
                        best = c;
                        improved = true;
                    }
                }
            }
            return best;
        }

        /// The core layer search: best-first traversal bounded by `out.k`.
        ///
        /// Leaves the `out.k` best candidates found in `out`, which the
        /// caller has emptied. `frontier_buf` is the frontier's storage.
        ///
        /// `filter` gates *admission to the result heap*, never expansion: a
        /// node it rejects is still scored, still pushed on the frontier and
        /// still expanded, so tombstones keep bridging the graph (§3 keeps
        /// them in it, uncompacted). What changes is that the heap fills with
        /// `ef` candidates the caller will keep, rather than `ef` candidates
        /// of which the caller then drops some. Filtering after the fact left
        /// the caller short: with `ef == limit` and `d` tombstones among the
        /// nearest, the client got `limit - d` results while live points
        /// existed. The two-hop walk is the exception (`expandTwoHop`).
        pub fn searchLayer(
            w: Self,
            frontier_buf: []Candidate,
            entries: []const Candidate,
            level: u8,
            out: *heap.TopK,
            filter: FilterArg,
        ) Outcome {
            // `isFull` at k == 0 is true at length 0, and `peekWorst` would
            // then read an unwritten slot.
            std.debug.assert(out.k >= 1);
            var frontier = heap.Frontier.init(frontier_buf);
            if (comptime S.filtered) frontier.when_full = .drop_eighth;
            const hop = if (comptime S.filtered) filter != null and filter.?.two_hop else false;
            var bridges: usize = 0;

            // An entry past the bound is still a way in: a live insert
            // promotes the entry point before it publishes the count
            // (`build.insertLive`), so a reader can start on a node its
            // snapshot leaves to the tail scan. It is expanded, never
            // admitted, or the tail scan would return it a second time.
            for (entries) |e| {
                if (!w.vis.testAndSet(e.id)) continue;
                frontier.push(e);
                if (!w.outOfBound(e.id) and admits(filter, e.id)) out.push(e);
            }

            while (frontier.pop()) |current| {
                // §6.5: "Early termination on the standard 'worst candidate
                // is worse than current k-th best' condition."
                if (out.isFull() and current.worse(out.peekWorst())) break;

                const ns = w.graph.neighbours(current.id, level);
                if (comptime S.gate_next_row) {
                    if (w.s.prefetch) |pf| {
                        w.prefetchNextRow(&frontier, level);
                        w.prefetchRows(ns, pf);
                    }
                } else {
                    w.prefetchNextRow(&frontier, level);
                    if (w.s.prefetch) |pf| w.prefetchRows(ns, pf);
                }
                // A filtered walk's payload-block links: none on the upper
                // levels, none for an unfiltered walk (`Graph.payload_offsets`).
                const extra: []const u32 = if (comptime S.filtered)
                    (if (filter != null and level == 0) w.graph.payloadLinks(current.id) else &.{})
                else
                    &.{};
                if (comptime S.filtered) {
                    if (hop) {
                        if (w.noneAdmitted(ns, filter.?) and w.noneAdmitted(extra, filter.?)) {
                            // Each bridge can score bridge_width rejected rows.
                            // Once that budget reaches a scan of all matches,
                            // let the caller discard the partial walk (item 77).
                            if (bridges >= filter.?.bridge_limit) return .scan;
                            bridges += 1;
                            w.bridge(ns, &frontier, out, filter.?);
                        } else {
                            w.expandTwoHop(ns, level, &frontier, out, filter.?);
                            w.expandPayloadLinks(extra, &frontier, out, filter.?);
                        }
                        continue;
                    }
                }
                for (ns) |n| {
                    if (n == empty_neighbour) break;
                    if (w.outOfBound(n)) continue;
                    if (!w.vis.testAndSet(n)) continue;
                    const s = w.s.score(n);
                    const c = Candidate{ .id = n, .score = s };
                    if (!out.isFull() or c.better(out.peekWorst())) {
                        frontier.push(c);
                        if (admits(filter, n)) out.push(c);
                    }
                }
                if (comptime S.filtered) {
                    if (filter) |f| w.expandPayloadLinks(extra, &frontier, out, f);
                }
            }
            if (comptime S.filtered) return .complete;
        }

        /// A node's payload-block links, admitted ones only, as Qdrant's
        /// filtered search takes every link (`FilteredScorer` checks the
        /// filter before it scores). A block links the points of one payload
        /// value to each other, so under a filter on that value the walk
        /// stays inside the matching set instead of crossing rejected points
        /// to reach it.
        fn expandPayloadLinks(
            w: Self,
            extra: []const u32,
            frontier: *heap.Frontier,
            out: *heap.TopK,
            filter: Filter,
        ) void {
            for (extra) |n| {
                if (w.outOfBound(n)) continue;
                if (!filter.admits(n)) continue;
                if (!w.vis.testAndSet(n)) continue;
                w.consider(n, frontier, out);
            }
        }

        /// The *next* candidate's list, while this one's rows are being
        /// fetched. The two-pass prefetch (`prefetchRows`) covers the
        /// neighbours of the node in hand; what it cannot cover is the load
        /// that starts the next iteration, `neighbours(peek().id)`, which is
        /// a random row of a 128 MB array and is the one link of the chain
        /// nothing hides. At `-p 1` there is no other query on the core to
        /// overlap it with, which is where W3 spends 972k cycles per query
        /// against W4's 650k for the same work (profiled: `Probe.prefetch` is
        /// 17.1% of samples at `-p 1` against 9.9% saturated).
        inline fn prefetchNextRow(w: Self, frontier: *const heap.Frontier, level: u8) void {
            if (frontier.peek()) |next| {
                const row = w.graph.neighbours(next.id, level);
                if (row.len > 0) {
                    @prefetch(&row[0], .{ .rw = .read, .locality = 3, .cache = .data });
                }
            }
        }

        /// Two passes over the list, as hnswlib does: first ask for every
        /// neighbour's visited stamp and the first line of its row, then
        /// score. Each neighbour is a random node of the collection, so both
        /// are cache misses, and issued one at a time from the scoring loop
        /// they serialise: at d=4 on 1M points, where a distance is four
        /// multiplies, `searchLayer` was 35% of the server's CPU and the heaps
        /// another 20% (W0, perf). The stamp is prefetched for write, since
        /// `testAndSet` writes it.
        ///
        /// The build had its own copy of this search and never got it until
        /// 2026-11-12. At d=1536 its layer search is 68% of a drained point's
        /// cost (1,065 of 1,564 us, in-process, 2026-11-11). Measured
        /// in-process (micro numbers, not a server run; random unit vectors at
        /// d=1536, 30,000 built on four threads, 2,000 drained by `drainLive`
        /// on one thread, m=16, ef_construct=100, 2026-11-12, interleaved):
        /// 1,517, 1,532 and 1,557 us an insertion without it, 1,399, 1,417 and
        /// 1,418 with, about -8%, and the same drained-graph checksum in all
        /// six. Order and scores are untouched, so the graph is too.
        inline fn prefetchRows(w: Self, ns: []const u32, pf: PrefetchFn) void {
            for (ns) |n| {
                if (n == empty_neighbour) break;
                w.vis.prefetch(n);
                pf(w.s.ctx, n);
            }
        }

        /// One expansion under a selective filter, ACORN-1 (Patel et al.,
        /// SIGMOD 2024): an admitted neighbour is scored as usual; a rejected
        /// one is never scored, and its own neighbours stand in for it,
        /// admitted ones only. So the frontier holds only points the caller
        /// can keep and no distance is spent on one it cannot, except at a
        /// node with no admitted neighbour at all, which `bridge` takes.
        ///
        /// The plain rule scores every neighbour and expands rejected ones
        /// too, which at 10% selectivity is nine distances in ten on points
        /// that can never be returned: W12-sel10's walk at `ef` 32 ran at 284
        /// qps on dbpedia-openai-1m, and Qdrant, which does not score what its
        /// filter rejects, at 2,226.
        ///
        /// Each expansion scores at most the list's width (`m0` at level 0),
        /// as ACORN-1 truncates its compressed neighbourhood to `M`: the
        /// two-hop fan-out is `m0²`, and uncapped at a loose filter it would
        /// score far more per step than the plain walk does. A rejected
        /// neighbour is marked visited only once its hop is taken, so one
        /// skipped for the cap can still be hopped through from another node.
        fn expandTwoHop(
            w: Self,
            ns: []const u32,
            level: u8,
            frontier: *heap.Frontier,
            out: *heap.TopK,
            filter: Filter,
        ) void {
            // First pass: the row of each admitted neighbour, and the
            // neighbour list of each rejected one, which is what the second
            // pass reads.
            if (w.s.prefetch) |pf| {
                for (ns) |n| {
                    if (n == empty_neighbour) break;
                    if (filter.admits(n)) {
                        w.vis.prefetch(n);
                        pf(w.s.ctx, n);
                    } else {
                        const row = w.graph.neighbours(n, level);
                        if (row.len > 0) @prefetch(&row[0], .{ .rw = .read, .locality = 3, .cache = .data });
                    }
                }
            }
            const budget = ns.len;
            var scored: usize = 0;
            for (ns) |n| {
                if (n == empty_neighbour) break;
                if (w.outOfBound(n)) continue;
                if (filter.admits(n)) {
                    if (!w.vis.testAndSet(n)) continue;
                    scored += 1;
                    w.consider(n, frontier, out);
                    continue;
                }
                if (scored >= budget) continue;
                if (!w.vis.testAndSet(n)) continue;
                for (w.graph.neighbours(n, level)) |n2| {
                    if (n2 == empty_neighbour) break;
                    if (scored >= budget) break;
                    if (w.outOfBound(n2)) continue;
                    // Tested before the visited stamp: a rejected two-hop node
                    // is not taken here, and stamping it would stop a later
                    // hop through it.
                    if (!filter.admits(n2)) continue;
                    if (!w.vis.testAndSet(n2)) continue;
                    scored += 1;
                    w.consider(n2, frontier, out);
                }
            }
        }

        /// Whether none of a node's neighbours is admitted.
        fn noneAdmitted(w: Self, ns: []const u32, filter: Filter) bool {
            for (ns) |n| {
                if (n == empty_neighbour) break;
                if (!w.outOfBound(n) and filter.admits(n)) return false;
            }
            return true;
        }

        /// One expansion of a two-hop walk at a node with no admitted
        /// neighbour: its first `bridge_width` unvisited neighbours are
        /// scored and queued, rejected though they are, so the walk can go on
        /// through them.
        ///
        /// `expandTwoHop` queues admitted points only, so an admitted point
        /// more than two rejected hops from every other one is out of its
        /// reach. When the filter follows the vector the admitted points near
        /// a query are exactly those: laion-small-clip's `similarity > x`
        /// ranges admitting 3% to 20% read recall@10 of 0.85 to 0.95 at ef 32
        /// where the plain walk read 0.99 (W16, 2026-11-13). More admitted
        /// seeds, a wider budget and redoing a thinly filled walk all left
        /// that where it was; crossing rejected points is what the plain walk
        /// does and the two-hop walk did not.
        ///
        /// Only at a node with *no* admitted neighbour, and only through a
        /// few: a filter spread evenly over the points leaves about
        /// `(1 - s)^m0` of the nodes that way (4% at W12's 9.6% and m0 = 32),
        /// so the walk that was already good pays little for it (W12-sel10 on
        /// laion: +4% instructions per query at ef 32 and +6% at ef 128,
        /// recall@10 0.9810 to 0.9818 and 0.9973 to 0.9979).
        fn bridge(
            w: Self,
            ns: []const u32,
            frontier: *heap.Frontier,
            out: *heap.TopK,
            filter: Filter,
        ) void {
            var crossed: usize = 0;
            for (ns) |n| {
                if (n == empty_neighbour) break;
                if (w.outOfBound(n)) continue;
                if (crossed >= bridge_width) break;
                if (!w.vis.testAndSet(n)) continue;
                crossed += 1;
                const c = Candidate{ .id = n, .score = w.s.score(n) };
                if (!out.isFull() or c.better(out.peekWorst())) {
                    frontier.push(c);
                    // None is admitted when this is called; asked again so
                    // the heap can never hold a point the filter rejects.
                    if (filter.admits(n)) out.push(c);
                }
            }
        }

        /// Score an admitted node and keep it if it can still matter.
        fn consider(w: Self, n: u32, frontier: *heap.Frontier, out: *heap.TopK) void {
            const c = Candidate{ .id = n, .score = w.s.score(n) };
            if (!out.isFull() or c.better(out.peekWorst())) {
                frontier.push(c);
                out.push(c);
            }
        }
    };
}
