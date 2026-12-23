//! Why two builds of one collection are two different graphs (findings 34).
//!
//! `buildParallel` inserts concurrently under per-node locks, so which thread
//! reaches a node first decides whose neighbour list fills up and in what order
//! `linkBack` re-prunes. Three builds of one SIFT1M collection at the same
//! parameters spread 0.00288 of recall@10 at `ef` 512, against Qdrant's 0.00009
//! over its own three, which is wider than the gap between the two engines
//! there: a single pass can report either engine ahead at high recall.
//!
//! Unreachable nodes were eliminated as the mechanism (sixteen orphans are
//! worth 0.0000145 of recall, two hundred times too small, and
//! `build.repairUnreachable` now removes them anyway). What is left is *which
//! edges* the pruning race keeps, and nothing measured that. This does.
//!
//! Usage:
//!   graph-diff <vectors.fbin> [--queries <q.fbin>] [flags]
//!
//!   --builds N        graphs to build and compare (default 3)
//!   --threads N       builder threads (default: every core)
//!   --limit N         use only the first N points
//!   --nq N            queries to score recall over (default 1000)
//!   --ef N[,N...]     search widths for the recall scoring (default 512)
//!   --k N             recall@k (default 10, at most 255)
//!   --m N, --ef-construct N, --seed N
//!   --metric euclid|dot
//!   --histogram       per-node edge-difference histogram
//!   --seeds A,B,...   one build per level seed (up to 8), instead of --builds
//!                     builds at --seed: the seed-to-seed comparison of
//!                     findings 34 in one run
//!   --per-query       which queries each build loses, against the best build,
//!                     and whether the builds lose the same ones
//!   --oracle-entry    also search level 0 from each query's true nearest
//!                     neighbour, skipping the descent (implies --per-query)
//!   --shuffle N       a fresh arrival order per build, reordered in batches
//!                     of N (the harness uploads in batches of 100)
//!   --stable-levels   draw each level from the vector, not the node id
//!   --stable-order    link in vector order whatever the arrival order
//!
//! Structure, not timing, so this needs no quiet host: every number below is
//! exact, and a contaminated run is a *better* input, because foreign load
//! widens the draw (roughly half of the originally reported 0.0062 spread was
//! contamination perturbing the interleaving).
//!
//! Read the output in order. Level membership is a pure function of
//! `(seed, node)` (`hnsw.assignLevel`), so two builds of one collection have
//! identical level assignment by construction, and the only things that can
//! move are the entry point, the upper-level edges and the level-0 edges. The
//! first two are hundreds of edges against level 0's tens of millions, so if
//! the good and the bad draw disagree there, the suspect set is small enough to
//! read by hand and nothing below it matters.
//!
//! The control pair is load-bearing. A racy builder churns edges whether or not
//! the churn costs recall, so "the best and worst build differ by X edges" says
//! nothing on its own: what says something is X against the same number for two
//! builds whose recall agrees.
// zlint-disable no-print -- a diagnostic tool prints its report and usage; that output is what it is for.

const std = @import("std");
const Io = std.Io;
const strawmann = @import("strawmann");
const corpus_mod = @import("corpus.zig");
const graph_diff = @import("diff.zig");
const recall_mod = @import("recall.zig");
const cli = @import("args.zig");

const hnsw = strawmann.index.hnsw;
const build_hnsw = strawmann.index.build;
const Graph = hnsw.Graph;
const Corpus = corpus_mod.Corpus;
const View = graph_diff.View;
const diff = graph_diff.diff;
const write = graph_diff.write;
const Loss = recall_mod.Loss;
const groundTruth = recall_mod.groundTruth;
const oracleHits = recall_mod.oracleHits;
const recall = recall_mod.recall;
const worseOverlap = recall_mod.worseOverlap;

// §9: numbers come from ReleaseFast. The root is always built so, and once
// imported an engine module that was not. A test build keeps its assertions.
comptime {
    if (!@import("builtin").is_test and strawmann.optimize_mode != .fast)
        @compileError("the engine module of a bench tool must be ReleaseFast");
}

/// The engine's monotonic clock (`sysinfo.monotonicNs`): the builder threads
/// have no `Io` to thread through.
const nowNs = strawmann.sysinfo.monotonicNs;

/// Which queries each build loses against the best, and whether they are the
/// same queries. With `--oracle-entry`, the same counts with the descent
/// skipped: what comes back there is what the upper levels were costing.
fn writePerQuery(w: *Io.Writer, builds: []const Build, best: usize, k: usize, ef: usize) !void {
    const ref = builds[best].hits.?;
    try w.print("\n=== per query at ef {d}, against build {d} (seed 0x{x})\n\n", .{ ef, best, builds[best].seed });
    try w.print("{s:<7} {s:>12} {s:>10} {s:>7} {s:>7} {s:>8} {s:>8}   {s}\n", .{
        "build", "seed", "imperfect", "worse", "better", "lost", "gained", "worse by 1/2/3/4+",
    });
    for (builds, 0..) |b, i| {
        const l = Loss.of(ref, b.hits.?, k);
        try w.print("{d:<7} {s:>2}{x:>10} {d:>10} {d:>7} {d:>7} {d:>8} {d:>8}   {d}/{d}/{d}/{d}\n", .{
            i,            "0x",         b.seed,       l.imperfect,  l.worse, l.better, l.lost, l.gained,
            l.by_size[0], l.by_size[1], l.by_size[2], l.by_size[3],
        });
    }

    try w.print("\nworse-than-best overlap (1 is the same queries, 0 is disjoint)\n", .{});
    for (builds, 0..) |a, i| {
        if (i == best) continue;
        for (builds[i + 1 ..], i + 1..) |b, j| {
            if (j == best) continue;
            try w.print("  {d} & {d}  {d:.3}\n", .{ i, j, worseOverlap(ref, a.hits.?, b.hits.?) });
        }
    }

    if (builds[best].oracle == null) return;
    try w.print("\nlevel 0 from the true nearest neighbour, descent skipped\n", .{});
    try w.print("{s:<7} {s:>12} {s:>18} {s:>18} {s:>12}\n", .{
        "build", "seed", "missed, descent", "missed, oracle", "recovered",
    });
    for (builds, 0..) |b, i| {
        var desc: usize = 0;
        var orc: usize = 0;
        for (b.hits.?, b.oracle.?) |h, o| {
            desc += k - h;
            orc += k - o;
        }
        const rec: f64 = if (desc == 0) 0 else 100.0 * (@as(f64, @floatFromInt(desc)) -
            @as(f64, @floatFromInt(orc))) / @as(f64, @floatFromInt(desc));
        try w.print("{d:<7} {s:>2}{x:>10} {d:>18} {d:>18} {d:>11.1}%\n", .{ i, "0x", b.seed, desc, orc, rec });
    }
}

const Build = struct {
    graph: *Graph,
    /// The arrival order this build inserted in, and its inverse. Null for the
    /// file-order builds, which share a node space.
    order: ?[]u32 = null,
    inv: ?[]u32 = null,
    seconds: f64,
    repaired: usize,
    checksum: u64,
    seed: u64,
    /// Per-query hits at the last `--ef`, under `--per-query`, and the same
    /// with the descent skipped, under `--oracle-entry`.
    hits: ?[]u8 = null,
    oracle: ?[]u8 = null,
    /// One per `--ef`, in the order given. `rank` is the last, which is the
    /// operating point findings 34 is about.
    recall: [4]f64 = @splat(-1),

    fn rank(self: Build, n_ef: usize) f64 {
        return self.recall[n_ef - 1];
    }

    fn view(self: Build) View {
        return .{ .g = self.graph, .order = self.order, .inv = self.inv };
    }
};

/// A fresh arrival order for build `i`, as a permutation and its inverse.
///
/// `batch` is the granularity the reordering happens at, and it is not a
/// detail. The harness uploads with `-b 100 -t 8 -p 8`: a hundred points go
/// out as one request and eight streams race, so what varies between passes is
/// the order of *batches*, while the points inside one stay contiguous. A
/// per-point shuffle answers a different and easier question ("does arrival
/// order matter at all"), and would overstate what the upload actually does.
///
/// Seeded by the build index rather than by the clock, so a run is
/// reproducible: an unrepeatable answer to this is not worth having.
fn arrivalOrder(
    alloc: std.mem.Allocator,
    n: usize,
    i: usize,
    batch: usize,
) !struct { order: []u32, inv: []u32 } {
    const order = try alloc.alloc(u32, n);
    errdefer alloc.free(order);
    const inv = try alloc.alloc(u32, n);
    errdefer alloc.free(inv);

    const b = @max(batch, 1);
    const n_batches = (n + b - 1) / b;
    const batches = try alloc.alloc(u32, n_batches);
    defer alloc.free(batches);
    for (batches, 0..) |*x, k| x.* = @intCast(k);
    var prng = std.Random.DefaultPrng.init(0x5eed_0000 + i);
    prng.random().shuffle(u32, batches);

    var node: usize = 0;
    for (batches) |bi| {
        const start = @as(usize, bi) * b;
        const end = @min(start + b, n);
        for (start..end) |vec| {
            order[node] = @intCast(vec);
            node += 1;
        }
    }
    std.debug.assert(node == n);
    for (order, 0..) |vec, nd| inv[vec] = @intCast(nd);
    return .{ .order = order, .inv = inv };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    var buf: [1 << 16]u8 = undefined;
    // Streaming: a positional write would overwrite a log shared with stderr.
    var fw: Io.File.Writer = .initStreaming(.stdout(), init.io, &buf);
    const w = &fw.interface;

    const args = cli.parseArgs(argv) catch |err| {
        if (err == error.HelpRequested) {
            try w.writeAll(cli.usage);
            return w.flush();
        }
        std.debug.print("graph-diff: {s}\n\n{s}", .{ @errorName(err), cli.usage });
        return err;
    };

    var gpa_state: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = gpa_state.deinit();
    const alloc = gpa_state.allocator();

    var corpus = try Corpus.open(args.vectors, args.kernel, args.limit);
    defer corpus.close();
    const threads = if (args.threads != 0) args.threads else std.Thread.getCpuCount() catch 1;

    try w.print("corpus   {s}\n", .{args.vectors});
    try w.print("points   {d} x {d}, {s}\n", .{ corpus.count, corpus.flat.dim, @tagName(args.kernel) });
    if (args.shuffle != 0) try w.print("arrival  reordered in batches of {d} " ++
        "(the harness uploads with -b 100 -t 8 -p 8)\n", .{args.shuffle});
    try w.print("params   m={d} ef_construct={d} seed=0x{x} threads={d}{s}{s}{s}\n", .{
        args.m,                                                                         args.ef_construct,                                              args.seed,                                                 threads,
        if (args.shuffle != 0) ", a fresh arrival order per build" else ", file order", if (args.stable_levels) ", levels keyed on the vector" else "", if (args.stable_order) ", linked in vector order" else "",
    });
    try w.flush();

    var queries: ?Corpus = null;
    defer if (queries) |*q| q.close();
    var gt: []u32 = &.{};
    defer if (gt.len != 0) alloc.free(gt);
    var nq: usize = 0;
    if (args.queries.len != 0) {
        queries = try Corpus.open(args.queries, args.kernel, 0);
        if (queries.?.flat.dim != corpus.flat.dim) return error.QueryDimMismatch;
        nq = @min(args.nq, queries.?.count);
        try w.print("queries  {d} of {d}, recall@{d}\n", .{ nq, queries.?.count, args.k });
        try w.flush();
        const t0 = nowNs();
        gt = try groundTruth(alloc, &corpus, &queries.?, nq, args.k, threads);
        try w.print("         exact ground truth in {d:.1}s\n", .{
            @as(f64, @floatFromInt(nowNs() - t0)) / std.time.ns_per_s,
        });
        try w.flush();
    }

    const builds = try alloc.alloc(Build, args.builds);
    defer alloc.free(builds);
    try w.print("\n{s:<7} {s:>12} {s:>9} {s:>9} {s:>20}", .{ "build", "seed", "seconds", "repaired", "checksum" });
    for (args.ef[0..args.n_ef]) |e| try w.print("  {s:>5}{d:<5}", .{ "ef ", e });
    try w.print("\n", .{});
    for (builds, 0..) |*b, i| {
        var order: ?[]u32 = null;
        var inv: ?[]u32 = null;
        if (args.shuffle != 0) {
            const perm = try arrivalOrder(alloc, corpus.count, i, args.shuffle);
            order = perm.order;
            inv = perm.inv;
        }
        // The builder and the recall pass below both read rows through it; the
        // ground truth above was computed in file order and stays that way.
        corpus.flat.order = order;

        const g = try alloc.create(Graph);
        g.* = try Graph.init(alloc, hnsw.Params.fromM(args.m, args.ef_construct, args.seedOf(i)), corpus.count);
        // The level key is the vector id, which is the stand-in here for the
        // external point id the engine would use: both are stable across
        // ingests, and only stability matters to the draw.
        var keys: ?[]u64 = null;
        defer if (keys) |k| alloc.free(k);
        if (args.stable_levels) {
            const k = try alloc.alloc(u64, corpus.count);
            for (k, 0..) |*x, node| x.* = if (order) |o| o[node] else node;
            keys = k;
        }
        // `inv[vector]` is the node holding it, so walking `inv` in vector
        // order links the points in the order the file has them, whatever
        // order they arrived in. With no permutation the two coincide and the
        // graph does not need telling.
        const insert_order = if (args.stable_order) inv else null;
        const t0 = nowNs();
        const stats = try build_hnsw.buildParallel(alloc, g, corpus.scorer(), corpus.count, threads, .{ .level_keys = keys, .insert_order = insert_order });
        const seconds = @as(f64, @floatFromInt(nowNs() - t0)) / std.time.ns_per_s;
        b.* = .{
            .graph = g,
            .order = order,
            .inv = inv,
            .seconds = seconds,
            .repaired = stats.repaired,
            .checksum = g.checksum(),
            .seed = args.seedOf(i),
        };
        if (args.per_query) b.hits = try alloc.alloc(u8, nq);
        try w.print("{d:<7} {s:>2}{x:>10} {d:>9.2} {d:>9} {x:>20}", .{ i, "0x", b.seed, b.seconds, b.repaired, b.checksum });
        for (args.ef[0..args.n_ef], 0..) |e, j| {
            const last = j + 1 == args.n_ef;
            if (nq != 0) b.recall[j] = try recall(alloc, g, &corpus, &queries.?, gt, nq, args.k, e, if (last) b.hits else null);
            try w.print("  {d:>10.5}", .{b.recall[j]});
        }
        if (args.oracle_entry) {
            b.oracle = try alloc.alloc(u8, nq);
            try oracleHits(alloc, g, &corpus, &queries.?, gt, nq, args.k, args.ef[args.n_ef - 1], inv, b.oracle.?);
        }
        try w.print("\n", .{});
        try w.flush();
    }
    corpus.flat.order = null; // everything below is in vector space
    defer for (builds) |b| {
        b.graph.deinit();
        alloc.destroy(b.graph);
        if (b.order) |o| alloc.free(o);
        if (b.inv) |iv| alloc.free(iv);
        if (b.hits) |h| alloc.free(h);
        if (b.oracle) |o| alloc.free(o);
    };

    // Which pair to diff. With recall, the best against the worst is the pair
    // the finding is about, and the two *closest* builds are the control that
    // says whether the churn between best and worst is the churn a racy
    // builder produces anyway. Without recall there is only one pair worth
    // printing.
    var best: usize = 0;
    var worst: usize = 0;
    for (builds, 0..) |b, i| {
        if (b.rank(args.n_ef) > builds[best].rank(args.n_ef)) best = i;
        if (b.rank(args.n_ef) < builds[worst].rank(args.n_ef)) worst = i;
    }
    if (best == worst) {
        best = 0;
        worst = 1;
    }

    if (args.per_query) {
        try writePerQuery(w, builds, best, args.k, args.ef[args.n_ef - 1]);
        try w.flush();
    }

    try w.print("\n=== best (build {d}, {d:.5}) against worst (build {d}, {d:.5}) at ef {d}\n\n", .{
        best, builds[best].rank(args.n_ef), worst, builds[worst].rank(args.n_ef), args.ef[args.n_ef - 1],
    });
    var r = try diff(alloc, builds[best].view(), builds[worst].view(), &corpus);
    defer r.deinit(alloc);
    r.same_seed = builds[best].seed == builds[worst].seed;
    try write(w, r, args.histogram);
    try w.flush();

    if (nq != 0 and args.builds >= 3) {
        // The closest pair by recall, excluding the pair just printed.
        var ca: usize = 0;
        var cb: usize = 1;
        var closest = std.math.inf(f64);
        for (builds, 0..) |x, i| {
            for (builds[i + 1 ..], i + 1..) |y, j| {
                if (i == best and j == worst) continue;
                if (i == worst and j == best) continue;
                const d = @abs(x.rank(args.n_ef) - y.rank(args.n_ef));
                if (d < closest) {
                    closest = d;
                    ca = i;
                    cb = j;
                }
            }
        }
        try w.print("\n=== control: build {d} ({d:.5}) against build {d} ({d:.5}), " ++
            "recall apart by {d:.5}\n\n", .{
            ca, builds[ca].rank(args.n_ef), cb, builds[cb].rank(args.n_ef), closest,
        });
        var cr = try diff(alloc, builds[ca].view(), builds[cb].view(), &corpus);
        defer cr.deinit(alloc);
        cr.same_seed = builds[ca].seed == builds[cb].seed;
        try write(w, cr, args.histogram);
        try w.flush();
    }
}

test {
    _ = corpus_mod;
    _ = graph_diff;
    _ = recall_mod;
    _ = cli;
}

const testing = std.testing;

test "a reordering keeps every point exactly once" {
    // An `order` that dropped or duplicated a point would build a graph over
    // the wrong corpus and score it against ground truth that no longer
    // describes it, which would look like a finding rather than a bug.
    for ([_]usize{ 1, 7, 100, 4096 }) |batch| {
        const n = 1000;
        const perm = try arrivalOrder(testing.allocator, n, 3, batch);
        defer testing.allocator.free(perm.order);
        defer testing.allocator.free(perm.inv);

        const seen = try testing.allocator.alloc(bool, n);
        defer testing.allocator.free(seen);
        @memset(seen, false);
        for (perm.order) |v| {
            try testing.expect(!seen[v]);
            seen[v] = true;
        }
        for (seen) |x| try testing.expect(x);
        // And the inverse really inverts it.
        for (perm.order, 0..) |vec, node| try testing.expectEqual(node, perm.inv[vec]);
    }
}

test "batches survive the reordering intact" {
    // The harness's batches arrive as units: what varies between passes is
    // their order, not the order within one. A shuffle that broke them up
    // would be measuring a rearrangement the upload never performs.
    const n = 1000;
    const batch = 100;
    const perm = try arrivalOrder(testing.allocator, n, 1, batch);
    defer testing.allocator.free(perm.order);
    defer testing.allocator.free(perm.inv);
    var node: usize = 0;
    while (node < n) : (node += batch) {
        for (1..batch) |k| {
            try testing.expectEqual(perm.order[node] + @as(u32, @intCast(k)), perm.order[node + k]);
        }
    }
}
