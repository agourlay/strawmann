//! The parallel build, §8.7 option (b), and the live drain (`build.zig`).

const std = @import("std");
const hnsw = @import("hnsw.zig");
const sysinfo = @import("../sysinfo.zig");
const parallel = @import("../parallel.zig");

const Graph = hnsw.Graph;
const empty_neighbour = hnsw.empty_neighbour;
const builder = @import("builder.zig");
const Builder = builder.Builder;
const Scorer = builder.Scorer;
const BuildOptions = builder.BuildOptions;
const layoutUpperLevels = builder.layoutUpperLevels;
const NodeLocks = builder.NodeLocks;
const repairUnreachable = @import("repair.zig").repairUnreachable;

pub const ParallelStats = struct {
    threads: usize,
    /// Nodes that had no in-edge when the threads finished and were given one
    /// before the graph was returned. Nonzero is not an error: it is the
    /// pruning heuristic doing its job and this pass cleaning up after it, and
    /// the count is worth logging because it is the size of the effect
    /// findings 34 is about.
    repaired: usize = 0,
    /// §6.5: "Measure lock contention explicitly; if it shows,
    /// partition-then-merge is the fallback." This is that measurement.
    contended_acquisitions: u64 = 0,
    nodes: usize = 0,
};

/// Parallel bulk build.
///
/// §8.7 option (b): the resulting graph depends on thread count, because
/// neighbour lists are mutated in arrival order. `Graph.checksum` is what makes
/// that testable, the requirement is not that the graph is thread-independent
/// but that it is *reproducible* for a fixed (seed, thread count, dataset).
///
/// Level assignment and the CSR layout are computed serially first, so those at
/// least are thread-independent (see `hnsw.assignLevel`, which is a pure
/// function of the node id for exactly this reason).
pub fn buildParallel(
    alloc: std.mem.Allocator,
    graph: *Graph,
    scorer: Scorer,
    count: usize,
    threads: usize,
    opts: BuildOptions,
) !ParallelStats {
    return extendParallel(alloc, graph, scorer, 0, count, threads, opts);
}

/// Insert `[from, count)` into a graph that already holds `[0, from)`.
///
/// `from == 0` is the bulk build and resets everything, which is what
/// `buildParallel` asks for. Above zero the existing nodes, their edges, the
/// entry point and the CSR cursor are all left alone and only the new range is
/// inserted, which is the same operation HNSW performs anyway, since a bulk
/// build *is* inserting nodes one at a time into a graph that already holds
/// its predecessors.
///
/// This is what makes a rebuild proportional to what arrived rather than to
/// the whole collection. W11 appends 200,000 points to a 1,000,000-point
/// collection and the rebuild it triggers re-inserts all 1,200,000: findings
/// 25 and 31 are the story of what that costs, and the row still reads 0.41x
/// because every query scans the pending tail until the rebuild lands. Six
/// times less work is six times less of the row spent in that window.
///
/// It is not the live insertion findings 31 asks for: readers still traverse
/// the *old* graph throughout, and see the new points only when this one is
/// published. Nothing here mutates a graph a reader can reach, which is the
/// entire reason it is safe to do now.
pub fn extendParallel(
    alloc: std.mem.Allocator,
    graph: *Graph,
    scorer: Scorer,
    from: usize,
    count: usize,
    threads: usize,
    opts: BuildOptions,
) !ParallelStats {
    std.debug.assert(from <= count);
    if (from == 0) {
        graph.count = 0;
        graph.entry_point = empty_neighbour;
        graph.max_level = 0;
        @memset(graph.level0, empty_neighbour);
        @memset(graph.upper_neighbours, empty_neighbour);
    }

    // Levels are a pure function of the node id (`assignLevel`), so the ones
    // already assigned are the ones this would compute; only the new range
    // needs doing, and the CSR cursor picks up where the copy left it.
    try layoutUpperLevels(graph, from, count, opts.level_keys);

    if (count == 0) return .{ .threads = threads, .nodes = 0 };
    if (from >= count) {
        graph.count = count;
        return .{ .threads = threads, .nodes = count };
    }

    var locks = try NodeLocks.init(alloc, count);
    defer locks.deinit(alloc);

    // The node the bulk build seeds the graph with; the workers skip it.
    var seed: u32 = empty_neighbour;
    // Seed the graph with node 0 serially. Every insertion needs an entry
    // point, and racing to create the first one is a special case not worth
    // the concurrency it would buy on one node.
    // Seeded from node 0 on a bulk build; an extension inherits whatever the
    // copied graph already had, which is a real entry point over real edges.
    if (from == 0) {
        // The first node in the *insertion* order, not node 0: a build that
        // links its points in another sequence must seed from the point it
        // links first, or every other insertion descends from a node with no
        // edges yet.
        // The first one the build links: a node it leaves out has no edges
        // to descend from.
        const first: u32 = for (0..count) |k| {
            const node: u32 = opts.nodeAt(k);
            if (!opts.leavesOut(node)) break node;
        } else {
            // Every node left out: a graph of no edges, entered at a node
            // every search rejects, so it finds nothing.
            const any: u32 = opts.nodeAt(0);
            graph.entry_point = any;
            graph.max_level = graph.node_levels[any];
            graph.count = count;
            return .{ .threads = threads, .nodes = count };
        };
        graph.entry_point = first;
        graph.max_level = graph.node_levels[first];
        seed = first;
    }
    graph.count = count; // neighbours() needs the full range addressable

    const Shared = struct {
        graph: *Graph,
        opts: BuildOptions,
        scorer: Scorer,
        locks: *NodeLocks,
        seed: u32,
        next: std.atomic.Value(usize),
        count: usize,
        entry_lock: NodeLocks,
        /// The pair every insertion starts from, readable in one load. The
        /// graph's own two fields are kept in step under `entry_lock` so the
        /// finished graph is what `hnsw.Index` expects; this word is what the
        /// *builders* read.
        entry: std.atomic.Value(u64),
        contention: std.atomic.Value(u64),
        alloc: std.mem.Allocator,
        err: std.atomic.Value(bool),
    };

    var shared = Shared{
        .graph = graph,
        .opts = opts,
        .scorer = scorer,
        .locks = &locks,
        // A bulk build walks the whole order and skips the seed, which is
        // already placed; an extension starts at the first node the copied
        // graph does not have.
        .seed = seed,
        .next = .init(from),
        .count = count,
        .entry_lock = try NodeLocks.init(alloc, 1),
        .entry = .init((Graph.Entry{
            .entry_point = graph.entry_point,
            .max_level = graph.max_level,
        }).pack()),
        .contention = .init(0),
        .alloc = alloc,
        .err = .init(false),
    };
    defer shared.entry_lock.deinit(alloc);

    const Worker = struct {
        fn run(sh: *Shared) void {
            var b = Builder.init(sh.alloc, sh.graph, sh.scorer) catch {
                sh.err.store(true, .release);
                return;
            };
            defer b.deinit(sh.alloc);
            b.locks = sh.locks;
            b.contention = 0;
            b.entry = &sh.entry;

            while (true) {
                if (sh.opts.cancelled()) break;
                const i = sh.next.fetchAdd(1, .monotonic);
                if (i >= sh.count) break;
                const node: u32 = sh.opts.nodeAt(i);
                if (node == sh.seed or sh.opts.leavesOut(node)) continue;
                insert(sh, &b, node);
            }
            _ = sh.contention.fetchAdd(b.contention, .monotonic);
        }

        fn insert(sh: *Shared, b: *Builder, node: u32) void {
            b.insertOne(node);

            // Entry point promotion, under its own lock. The unlocked
            // pre-check reads the packed word, so it is a consistent pair
            // too; the locked re-check is what makes the decision.
            const level = sh.graph.node_levels[node];
            if (level > Graph.Entry.unpack(sh.entry.load(.acquire)).max_level) {
                var c: u64 = 0;
                sh.entry_lock.lock(0, &c);
                if (level > Graph.Entry.unpack(sh.entry.load(.acquire)).max_level) {
                    // Graph fields first, then the word the readers use,
                    // so a reader that observes the new word finds a graph
                    // whose entry already reaches that level.
                    sh.graph.max_level = level;
                    sh.graph.entry_point = node;
                    sh.entry.store((Graph.Entry{ .entry_point = node, .max_level = level }).pack(), .release);
                }
                sh.entry_lock.unlock(0);
            }
        }

        // Match the shared cursor in run(): each lane may own one claimed
        // node. The scheduler decides which insertion and promotion finish
        // next, using the same node locks, entry word and per-lane scratch.
        fn simulate(sh: *Shared, hook: sysinfo.IndexSchedule) !usize {
            var builders: [2]Builder = undefined;
            var initialized: usize = 0;
            defer for (builders[0..initialized]) |*b| b.deinit(sh.alloc);
            for (&builders) |*b| {
                b.* = try Builder.init(sh.alloc, sh.graph, sh.scorer);
                initialized += 1;
                b.locks = sh.locks;
                b.entry = &sh.entry;
                b.contention = 0;
            }
            var pending: [2]?u32 = @splat(null);
            while (!sh.opts.cancelled()) {
                for (&pending) |*slot| {
                    while (slot.* == null and sh.next.load(.monotonic) < sh.count) {
                        const i = sh.next.fetchAdd(1, .monotonic);
                        const node: u32 = sh.opts.nodeAt(i);
                        if (node != sh.seed and !sh.opts.leavesOut(node)) slot.* = node;
                    }
                }
                if (pending[0] == null and pending[1] == null) break;
                const lane = try hook.choose(hook.context, pending);
                insert(sh, &builders[lane], pending[lane].?);
                pending[lane] = null;
            }
            return builders.len;
        }
    };

    const spawned = if (sysinfo.simulation and threads == 2 and sysinfo.IndexSchedule.current != null)
        try Worker.simulate(&shared, sysinfo.IndexSchedule.current.?)
    else
        try parallel.spawnWorkers(alloc, @max(1, threads), Worker.run, .{&shared});
    if (spawned == 0) return error.SpawnFailed;
    // As `drainLive`: a worker that could not allocate leaves its share to
    // the others, and only a node left unlinked makes it an error.
    if (shared.err.load(.acquire) and shared.next.load(.acquire) < count) return error.OutOfMemory;
    // Stopped part-way: the graph is not a graph of `count` nodes, and the
    // caller must not publish it.
    if (opts.cancelled()) return error.Cancelled;

    // Before anything can search it. `linkBack` evicts back-edges as it prunes
    // and the eviction order follows the threads', so a build can leave nodes
    // nothing points at, invisible at any `ef`, and a different set each time
    // (findings 34). One walk and a handful of edges; see `repairUnreachable`.
    // Out of memory fails the build, like the workers' own: it can stop on an
    // eviction it has not yet checked.
    const repaired = try repairUnreachable(alloc, graph, opts);

    return .{
        .threads = spawned,
        .contended_acquisitions = shared.contention.load(.acquire),
        .nodes = count,
        .repaired = repaired,
    };
}

/// Link `[from, to)` into a graph that is being searched, on `threads`
/// threads, and leave `graph.count` at `from` for the caller to publish.
///
/// `insertLive` (`-Dlive-insert`) is this for one node under the collection's
/// write lock, on the upsert's thread: at d=1536 one thread links about 500 points a second
/// against W11-steady's 1,900, and every upsert waits for it. This is the
/// background drainer's form (`index_build.drainChunk`, which publishes `to`), and differs from
/// `extendParallel` in the three ways a live graph needs:
///
///   * the count is not moved. A reader bounds its traversal by the count it
///     loaded (`Index.bound`) and scans the rest as its pending tail, so a
///     node linked here is invisible to it until the caller publishes `to`,
///     and in exactly one of the two regions after;
///   * the entry point is not moved. The builders' own entry word is private
///     to this call, and promoting through it would bypass
///     `Graph.publishEntry`, the one store a reader may race. A node drawn above
///     `max_level` keeps its lists until a whole rebuild promotes it (an
///     extension copies the entry point as it is); at a
///     tail of 10% of the graph, which a rebuild takes over (`rebuild_ratio`),
///     that is a draw of order 1/n per node;
///   * nothing is repaired afterwards. `repairUnreachable` walks the whole
///     graph for a bulk build's evictions; a drain adds a few thousand nodes
///     to a million, and the rebuild that follows repairs them.
///
/// Readers never take the node locks. What they can observe mid-link is what
/// `insertLive` documents: a row being rewritten holds only valid ids, and
/// any of them past the reader's bound is skipped.
pub fn drainLive(
    alloc: std.mem.Allocator,
    graph: *Graph,
    scorer: Scorer,
    from: usize,
    to: usize,
    threads: usize,
    cancel: ?*const std.atomic.Value(bool),
) !void {
    const opts: BuildOptions = .{ .cancel = cancel };
    std.debug.assert(from == graph.count and from > 0 and from <= to);
    if (from == to) return;
    if (graph.entry_point == empty_neighbour) return error.NoEntryPoint;
    try layoutUpperLevels(graph, from, to, null);

    var locks = try NodeLocks.init(alloc, to);
    defer locks.deinit(alloc);

    const Shared = struct {
        graph: *Graph,
        opts: BuildOptions,
        scorer: Scorer,
        locks: *NodeLocks,
        next: std.atomic.Value(usize),
        to: usize,
        entry: std.atomic.Value(u64),
        alloc: std.mem.Allocator,
        err: std.atomic.Value(bool),
    };
    var shared = Shared{
        .graph = graph,
        .opts = opts,
        .scorer = scorer,
        .locks = &locks,
        .next = .init(from),
        .to = to,
        .entry = .init((Graph.Entry{
            .entry_point = graph.entry_point,
            .max_level = graph.max_level,
        }).pack()),
        .alloc = alloc,
        .err = .init(false),
    };

    const Worker = struct {
        fn run(sh: *Shared) void {
            var b = Builder.init(sh.alloc, sh.graph, sh.scorer) catch {
                sh.err.store(true, .release);
                return;
            };
            defer b.deinit(sh.alloc);
            b.locks = sh.locks;
            b.entry = &sh.entry;
            while (true) {
                if (sh.opts.cancelled()) break;
                const i = sh.next.fetchAdd(1, .monotonic);
                if (i >= sh.to) break;
                b.insertOne(@intCast(i));
            }
        }
    };

    const n_threads = @max(1, @min(threads, to - from));
    if (try parallel.spawnWorkers(alloc, n_threads, Worker.run, .{&shared}) == 0) return error.SpawnFailed;
    // A worker that could not allocate leaves its share to the others; only
    // when none ran is a node left unlinked, and `next` is what says so.
    if (shared.err.load(.acquire) and shared.next.load(.acquire) < to) return error.OutOfMemory;
    if (opts.cancelled()) return error.Cancelled;
}
