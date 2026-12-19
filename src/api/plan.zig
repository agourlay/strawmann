//! How a query is planned: whether the graph is worth walking at all, which
//! of the filtered plans answers an indexed filter, and how wide the walk
//! is. Pure arithmetic over counts and the collection's config, so each
//! rule is tested without a socket.

const std = @import("std");
const core = @import("../core/core.zig");
const Workspace = @import("workspace.zig").Workspace;

/// How an indexed filter's query is answered: score the matching set, walk the
/// graph ACORN-1 style (`hnsw.Index.expandTwoHop`), or walk it scoring every
/// neighbour.
pub const FilteredPlan = enum { scan, two_hop, walk };

/// Qdrant 1.19's rule for when a graph is not worth traversing.
///
/// `hnsw/read_view/dispatch.rs`: an unfiltered search is `plain_search` when
/// `exact || is_hnsw_disabled || available_vector_count < full_scan_threshold`,
/// where that last threshold is in *points* and was derived at build time
/// (`hnsw/build.rs`) from the configured one in kilobytes:
/// `full_scan_threshold_kb * 1024 / avg_vector_size`, with
/// `avg_vector_size = size_of_available_vectors_in_bytes / total_vector_count`
/// = `dim * size_of::<T>()` for a dense storage of element `T`; the fallback
/// when that division has nothing to divide is 1. Quantization does not
/// enter: the size is the vector storage's, not the codes'. (VERIFIED at
/// v1.19.0; `DEFAULT_FULL_SCAN_THRESHOLD` is 10_000, `lib/segment/src/types.rs`.)
///
/// So a 1000-point d=128 fp32 collection, 512 KB, is answered exactly by
/// Qdrant at every `ef`, and strawmann accepted `full_scan_threshold` and
/// traversed anyway. Same rule, same integer arithmetic. The one divergence:
/// Qdrant's plain scan on a quantized collection scores the codes and
/// rescores, whereas strawmann's exact path is the fp32 scan (§6.5), which is
/// the answer that scan approximates.
///
/// Live points, as Qdrant's `available_vector_count` is (deleted excluded).
pub fn fullScanPreferred(coll: *const core.Collection) bool {
    return coll.count() < core.collection.fullScanThresholdPoints(coll);
}

/// `filteredPlan` prefers the exact scan for a filter admitting fewer than
/// one point in this many, while the scan costs less than
/// `selective_scan_bias` times the two-hop walk.
const selective_scan_below = 20;
const selective_scan_bias = 3;

/// An explicit ACORN setting limits when a two-hop walk is permitted.
/// It never forces a graph walk when the planner prefers an exact scan.
pub fn requestedPlan(selected: usize, bound: usize, ef: usize, m0: usize, dim: usize, acorn_max: ?f64) FilteredPlan {
    const plan = filteredPlan(selected, bound, ef, m0, dim);
    if (plan != .two_hop) return plan;
    const maximum = acorn_max orelse return plan;
    if (@as(f64, @floatFromInt(selected)) <= maximum * @as(f64, @floatFromInt(bound))) return plan;
    return if (plainFilteredSearch(selected, bound, ef, m0)) .scan else .walk;
}

test "ACORN search options constrain the two-hop plan" {
    try std.testing.expectEqual(FilteredPlan.two_hop, requestedPlan(20_000, 200_000, 128, 32, 1536, 0.1));
    try std.testing.expect(requestedPlan(20_000, 200_000, 128, 32, 1536, 0.09) != .two_hop);
    try std.testing.expect(requestedPlan(20_000, 200_000, 128, 32, 1536, 0) != .two_hop);
}

/// The plan for a filter the index counted exactly.
///
/// The two-hop walk scores only admitted points, so its cost does not grow as
/// the filter tightens the way the plain walk's does (`plainFilteredSearch`).
/// What it needs is enough admitted points within two hops to fill each
/// expansion's `m0`: `m0²` two-hop neighbours at selectivity `s` hold
/// `s · m0²` of them, so below `s = 1 / m0` the expansions run short and the
/// walk strands. Measured in-process on 200,000 dbpedia-openai-1m vectors
/// (m=16, so m0=32), 300 held-out queries:
///
///                      recall@10 at ef 128    ms/query
///     1%, two-hop            0.8877             0.91   (s < 1/m0: strands)
///     1%, scan               1.0000             0.45
///     10%, two-hop           0.9900             1.57
///     10%, plain walk        0.9973             4.32
///     10%, scan              1.0000             4.87
///
/// Above that floor the two-hop walk scored about `1.5 · ef · m0` rows per
/// query (1.57 ms at ef 128 is ~6,500 rows at the scan's 0.24 µs each; 5.2 ms
/// at ef 512 is ~21,600), so the scan wins while the matching set is smaller
/// than that. Below the floor the choice is the one it always was, between
/// the scan and the plain walk.
pub fn filteredPlan(selected: usize, bound: usize, ef: usize, m0: usize, dim: usize) FilteredPlan {
    const reach = std.math.mul(usize, selected, @max(m0, 1)) catch std.math.maxInt(usize);
    if (reach >= bound) {
        // In server cycles per query. Fit to the forced-plan ladders
        // (`planner_ab.py`, W12-sel10 at W4's client, both plans per ef
        // 32..512: sift1m and laion 1112, dbpedia-100K and h-and-m 1103).
        // It picks the faster plan at all twenty points, and at all forty
        // when each is split into the 10- and 9-keyword sizes queries
        // select (bfb draws with replacement: 63% and 31% of queries).
        //
        // - The scan reads every matched row: `scanRowCycles`. Per 64-byte
        //   line that is 16 to 18 cycles everywhere but laion at 25 (item
        //   75), so no constant per value or per line fits all four: 18 per
        //   line scans laion's nine-keyword queries at ef 256, where the
        //   walk is 1.5x faster. The old `selected · dim` did too.
        // - The two-hop walk is 1,000,000 + 580 per `ef · m0`: the least
        //   squares line through all twenty walk points at m0 = 32, 18,600
        //   cycles per unit of ef. It scores only admitted points, and most
        //   of a hop is neighbour lists and the filter, so it does not
        //   follow d: the corpora sit within -30% (dbpedia) and +20% (laion)
        //   of the line from ef 128 up, and up to +67% at ef 32, where the
        //   walk's ~ef^0.8 curve falls below a line.
        //
        // The near-ties: sift1m's 20,000 rows at ef 128 scan (2.90M against
        // 3.38M; measured two-hop 0.93x, and walking them cost the 1109 pair
        // 4.6%); laion's 9,000 at ef 256 walk (7.20M against 5.75M; 1.50x);
        // laion's 10,000 at ef 512 scan (8.00M against 10.5M; 0.86x);
        // dbpedia's 9,000 at ef 512 walk (13.8M against 10.5M; 1.14x). The
        // one wrong pick left is dbpedia's eight-keyword queries at ef 512
        // (6% of them), a 3% tie it walks.
        //
        // The 0929 model priced a walked row at ~4x a d=512 scanned row from
        // ladders run at 2 requests in flight, and so scanned laion from
        // ef 128 (two-hop 2.68x faster) and h-and-m at ef 512 (2.15x): the
        // 1102 pairs' 0.63x and 0.52x.
        const per_walk = std.math.mul(usize, @max(ef, 1), @max(m0, 1)) catch std.math.maxInt(usize);
        const walk_cost = (std.math.mul(usize, per_walk, 580) catch std.math.maxInt(usize)) +| 1_000_000;
        const scan_cost = std.math.mul(usize, selected, scanRowCycles(dim)) catch std.math.maxInt(usize);
        if (scan_cost < walk_cost) return .scan;
        // Recall, which the costs above do not price. A filter that follows
        // the vector leaves its admitted points where a two-hop walk reaches
        // them worst (`hnsw.Index.bridge`), and the tighter the filter the
        // more of the walk is spent crossing rejected points to find them.
        // Under `selective_scan_below` of the collection the scan is taken
        // while it costs less than `selective_scan_bias` walks: it is exact,
        // and on laion-small-clip's W16 it took the walk's instructions per
        // query at ef 32 from 1.94M to 1.36M and recall@10 on the ranges
        // admitting 3.1% to 5% from 0.974 to 1.000 (2026-11-13,
        // development-grade; Qdrant scans those ranges too). The bias is a
        // ceiling, not a fit: at 1M points of d=1536 the scan of 5% is 76M
        // cycles against a 1.6M walk and is never taken.
        const selective = (std.math.mul(usize, selected, selective_scan_below) catch std.math.maxInt(usize)) < bound;
        if (selective and scan_cost < walk_cost *| selective_scan_bias) return .scan;
        return .two_hop;
    }
    return if (plainFilteredSearch(selected, bound, ef, m0)) .scan else .walk;
}

/// The filtered scan's cycles per matched row of `dim` fp32 values: each
/// ladder's scan cycles over its mean selection (n · 9.56%), 145, 800, 1,530
/// and 2,250 at d = 128, 512, 1536, 2048, joined by straight lines and
/// proportional to `dim` outside them. A table, because laion's d=512 row is
/// dear (25 cycles per line against 16 to 18) and that is what puts its
/// nine-keyword queries on the walk at ef 256. If item 75's prefetch makes
/// laion's lines cheaper, this point moves with it.
pub fn scanRowCycles(dim: usize) usize {
    const points = [_][2]usize{ .{ 128, 145 }, .{ 512, 800 }, .{ 1536, 1530 }, .{ 2048, 2250 } };
    const first = points[0];
    const last = points[points.len - 1];
    if (dim <= first[0]) return dim * first[1] / first[0];
    if (dim >= last[0]) return (std.math.mul(usize, dim, last[1]) catch std.math.maxInt(usize)) / last[0];
    var i: usize = 1;
    while (points[i][0] < dim) i += 1;
    const lo = points[i - 1];
    const hi = points[i];
    return lo[1] + (hi[1] - lo[1]) * (dim - lo[0]) / (hi[0] - lo[0]);
}

/// Whether to score a filter's matching set outright instead of traversing
/// the graph under it.
///
/// A filtered traversal admits to the result heap and never prunes the
/// frontier until that heap is *full* (`hnsw.Index.Filter`), so it only stops
/// early once it has met `ef` admitted points, and it meets them at the
/// filter's selectivity. Expected nodes visited is therefore `ef / s` for
/// selectivity `s`, each scoring `m0` neighbours, and below some `s` that
/// exceeds the graph and the walk visits everything.
///
/// Measured, not argued: W12's 200-of-200,000 keyword filter
/// (s = 0.001) ran at 4.5 qps where a *full fp32 scan* of five times the data
/// (W9, 1M points) runs at 192: six million distance computations per query
/// for a set of 200 points the index had already named. The dispatch had
/// compared the matching set against `full_scan_threshold`, which is a
/// statement about unfiltered scans (10 KB is 20 points at d=128) and says
/// nothing about when a filtered traversal stops working.
///
/// So compare the two costs directly, using the *exact* count the index gives
/// rather than Qdrant's estimate:
///
///     plain      = selected
///     traversal  = (ef / (selected / n)) * m0
///
/// and plain wins exactly when `selected² < ef · m0 · n`. At n = 200,000,
/// ef = 128, m0 = 32 the crossover is a matching set of 28,621: W12's 200
/// scores directly, and a filter admitting half the collection still
/// traverses, which is the regime where the heap fills and the traversal is
/// the cheaper answer.
///
/// A filter no posting list answers has no count to compare (`select`
/// returns null) and is evaluated against the blobs during a traversal; a
/// selective one degenerates there exactly as this fixes for the indexed
/// case, which is the cost `docs/spec.md` records for an unindexed filter.
pub fn plainFilteredSearch(selected: usize, bound: usize, ef: usize, m0: usize) bool {
    // Saturating, because all four come from a request or a collection and
    // the products are large: at the clamps `ef · m0 · n` is ~10^12.
    const lhs = std.math.mul(usize, selected, selected) catch return false;
    const rhs = blk: {
        const a = std.math.mul(usize, @max(ef, 1), @max(m0, 1)) catch break :blk std.math.maxInt(usize);
        break :blk std.math.mul(usize, a, @max(bound, 1)) catch std.math.maxInt(usize);
    };
    return lhs < rhs;
}

/// The traversal width for one query: Qdrant's rule, clamped to the scratch.
///
/// `hnsw_ef` absent means the collection's `ef_construct`, then at least
/// `top` (`max(ef, top)` in `graph_layers.rs`), then never more than
/// `Workspace.max_ef` because the heaps are preallocated at that size (§6.3).
/// Split out so the rule is testable without a socket: it used to be inline
/// with a literal 128 in the else-branch, and nothing exercised that branch.
pub fn effectiveEf(requested: ?u64, ef_construct: usize, want: usize) usize {
    const base: usize = if (requested) |e|
        @as(usize, @intCast(@min(e, @as(u64, Workspace.max_ef))))
    else
        @min(ef_construct, Workspace.max_ef);
    return @min(@max(base, want), Workspace.max_ef);
}

const testing = std.testing;

test "a selective filter scores its matching set; a permissive one traverses" {
    // The regime W12 measured: 200 of 200,000 at ef=128, m0=32. It traversed,
    // and the traversal visited the whole graph because the result heap never
    // filled — 4.5 qps against the 192 qps of a full fp32 scan of five times
    // the data.
    try testing.expect(plainFilteredSearch(200, 200_000, 128, 32));
    // The crossover, sqrt(ef*m0*n) = 28,621: either side of it.
    try testing.expect(plainFilteredSearch(28_000, 200_000, 128, 32));
    try testing.expect(!plainFilteredSearch(29_000, 200_000, 128, 32));
    // A permissive filter traverses: the heap fills, and scanning half the
    // collection is the more expensive answer.
    try testing.expect(!plainFilteredSearch(100_000, 200_000, 128, 32));
    // A wider walk is worth more work, so it raises the crossover.
    try testing.expect(plainFilteredSearch(29_000, 200_000, 512, 32));
    // Every filter on a small collection scores directly: at n=600 the
    // crossover (sqrt(600*32*600) = 3,394) is past the collection itself.
    try testing.expect(plainFilteredSearch(590, 600, 600, 32));
    // Degenerate inputs answer rather than divide by zero or overflow.
    try testing.expect(plainFilteredSearch(0, 0, 0, 0));
    try testing.expect(!plainFilteredSearch(std.math.maxInt(usize), 1, 1, 1));
    try testing.expect(plainFilteredSearch(1, std.math.maxInt(usize), std.math.maxInt(usize), 2));
}

test "a filter admitting under one point in twenty is scanned while the scan is within three walks" {
    // laion-small-clip's W16 shape (n = 100,000, m0 = 32, d = 512): the
    // ranges admitting 3.1% to 5% walked two-hop and read recall@10 of 0.85
    // at ef 32. The scan of 4,000 rows is 3.2M cycles against a 1.59M walk.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(4_000, 100_000, 32, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(4_999, 100_000, 32, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(4_999, 100_000, 256, 32, 512));
    // At 5% and above the costs alone decide, as they did: W12's ten
    // keywords admit 9.6% and walk.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(5_000, 100_000, 32, 32, 512));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_600, 100_000, 32, 32, 512));
    // And never at any price: 4% of a million d=1536 points is a 61M-cycle
    // scan against a 1.59M walk, and 4% of bench12 at that width is 12M.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(40_000, 1_000_000, 32, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(8_000, 200_000, 32, 32, 1536));
    // Narrow rows are cheap to scan: 4% of bench12 at d = 128 is 1.16M.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(8_000, 200_000, 32, 32, 128));
}

test "an indexed filter scans below 1/m0, walks two-hop above it, and scans again at a wide ef" {
    // W12's two grades on bench12 (n = 200,000, m0 = 32).
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(2_000, 200_000, 128, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 128, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 256, 32, 1536));
    // At ef 512 too: the walk's cost barely depends on d, and scoring 20,000
    // rows of 1,536 values does.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 512, 32, 1536));
    // At d=128 the same 20,000 rows are cheap to scan, so a wide walk loses.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 512, 32, 128));
    // A permissive filter walks two-hop too; it used to walk scoring everything.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(100_000, 200_000, 128, 32, 1536));
    // The floor is `selected · m0 >= n`: either side of 6,250.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(6_250, 200_000, 32, 32, 1536));
    try testing.expect(filteredPlan(6_249, 200_000, 32, 32, 1536) != .two_hop);
    // Below the floor, the old rule: a large sparse set on a huge collection
    // at a narrow ef still walks rather than scanning millions.
    try testing.expectEqual(FilteredPlan.walk, filteredPlan(100_000, 10_000_000, 16, 32, 1536));
    // A small collection scores every filter directly.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(590, 600, 600, 32, 1536));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(120, 600, 16, 32, 1536));
    // Degenerate inputs answer rather than overflow or divide by zero.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(0, 0, 0, 0, 1536));
    _ = filteredPlan(std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize));
}

test "the scan-or-walk crossover follows the dimension" {
    // The forced-plan ladders (sift1m, laion 1112; dbpedia, h-and-m 1103),
    // W12-sel10 at W4's client, m0 = 32: the faster plan measured at each
    // point, with two-hop's q/s over the scan's. Asserted at the sizes a
    // query selects, not their mean: bfb draws ten keywords with
    // replacement, so 63% of queries match all ten (10% of the corpus) and
    // 31% match nine. The 1109 pair walked sift1m's ten-keyword queries at
    // ef 128 (0.92x, recall 0.9966): W12-sel10 -4.6%.
    // sift1m (d=128, 20,000 or 18,000 of 200,000; 20,423 at +3 sigma): the
    // walk to ef 64, the scan from 128. The model flips at ef 102 / 86.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(18_000, 200_000, 64, 32, 128)); // 1.63
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 64, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(18_000, 200_000, 128, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 128, 32, 128)); // 0.93
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_423, 200_000, 128, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 256, 32, 128)); // 0.52
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 102, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 103, 32, 128));
    // laion (d=512, 10,000 or 9,000 of 100,000): the walk to ef 256, the
    // scan at 512; the model flips at ef 377 / 334. The 0929 model scanned
    // from ef 128, the 1102 pair's W12-sel10 0.63x, and `selected · dim`
    // scanned the nine-keyword queries at ef 256, where the walk is 1.50x.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_000, 100_000, 128, 32, 512)); // 2.68
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_000, 100_000, 256, 32, 512)); // 1.50
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_000, 100_000, 256, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(10_000, 100_000, 512, 32, 512)); // 0.86
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(9_000, 100_000, 512, 32, 512));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_000, 100_000, 377, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(10_000, 100_000, 378, 32, 512));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_000, 100_000, 334, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(9_000, 100_000, 335, 32, 512));
    // dbpedia-100K (d=1536) and h-and-m (d=2048): the walk at every width,
    // ef 512 included, which the 0929 model scanned (h-and-m 1102: 0.52x).
    // The model flips past ef 688 for dbpedia's nine keywords.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_562, 100_000, 512, 32, 1536)); // 1.14
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_000, 100_000, 512, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_049, 105_100, 512, 32, 2048)); // 2.15
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_459, 105_100, 512, 32, 2048));
    // h-and-m's 1% filter still scans, below the two-hop floor.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(1_044, 105_100, 32, 32, 2048));
}

test "the scan's cost per row is the ladders' at their widths, monotone between and beyond" {
    try testing.expectEqual(@as(usize, 145), scanRowCycles(128));
    try testing.expectEqual(@as(usize, 800), scanRowCycles(512));
    try testing.expectEqual(@as(usize, 1530), scanRowCycles(1536));
    try testing.expectEqual(@as(usize, 2250), scanRowCycles(2048));
    // Proportional outside the table: 18 and 17.6 cycles per line.
    try testing.expectEqual(@as(usize, 72), scanRowCycles(64));
    try testing.expectEqual(@as(usize, 4500), scanRowCycles(4096));
    try testing.expectEqual(@as(usize, 0), scanRowCycles(0));
    var prev: usize = 0;
    var d: usize = 1;
    while (d <= 4096) : (d += 1) {
        const c = scanRowCycles(d);
        try testing.expect(c >= prev);
        prev = c;
    }
    _ = scanRowCycles(std.math.maxInt(usize));
}

test "hnsw_ef defaults to the collection's ef_construct, then max(ef, top), then the clamp" {
    // Absent: ef_construct, not a constant. A collection built at
    // ef_construct=64 searched at 64 by default, as Qdrant does; it used to
    // search at 128 whatever the build width was.
    try testing.expectEqual(@as(usize, 64), effectiveEf(null, 64, 10));
    try testing.expectEqual(@as(usize, 100), effectiveEf(null, 100, 10));
    // `max(ef, top)`: a request for more results than ef widens ef.
    try testing.expectEqual(@as(usize, 200), effectiveEf(null, 64, 200));
    try testing.expectEqual(@as(usize, 200), effectiveEf(50, 64, 200));
    // Explicit wins over the default.
    try testing.expectEqual(@as(usize, 300), effectiveEf(300, 64, 10));
    // Both bounded by the preallocated scratch.
    try testing.expectEqual(Workspace.max_ef, effectiveEf(1 << 40, 64, 10));
    try testing.expectEqual(Workspace.max_ef, effectiveEf(null, 1 << 20, 10));
}

test "fullScanPreferred is Qdrant's rule: count below threshold_kb * 1024 / (dim * elem)" {
    // d=256 fp32 is exactly 1 KB per vector, so `full_scan_threshold = 2`
    // means "plain scan below 2 points".
    var c = try core.Collection.init(testing.allocator, "t", .{
        .dim = 256,
        .metric = .dot,
        .capacity = 8,
        .hnsw_full_scan_threshold_kb = 2,
    });
    defer c.deinit();
    var v: [256]f32 = @splat(1.0);
    try testing.expect(fullScanPreferred(&c)); // 0 < 2
    _ = try c.upsert(.{ .num = 0 }, &v);
    try testing.expect(fullScanPreferred(&c)); // 1 < 2
    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expect(!fullScanPreferred(&c)); // 2 < 2 is false
    // Live points, as `available_vector_count` is.
    try testing.expect(c.delete(.{ .num = 1 }));
    try testing.expect(fullScanPreferred(&c));

    // The default: 10 000 KB, so a 1000-point d=128 fp32 collection (512 KB)
    // is scanned, and threshold 0 never scans.
    var d = try core.Collection.init(testing.allocator, "d", .{ .dim = 128, .metric = .dot, .capacity = 8 });
    defer d.deinit();
    try testing.expectEqual(@as(usize, 10_000), d.config.hnsw_full_scan_threshold_kb);
    try testing.expect(fullScanPreferred(&d));
    d.config.hnsw_full_scan_threshold_kb = 0;
    try testing.expect(!fullScanPreferred(&d));
    // A f16 vector is half the bytes, so the same threshold covers twice the
    // points: at threshold 1 KB, d=256 f16 (512 B) scans below 2 points.
    var h = try core.Collection.init(testing.allocator, "h", .{
        .dim = 256,
        .metric = .dot,
        .datatype = .float16,
        .capacity = 8,
        .hnsw_full_scan_threshold_kb = 1,
    });
    defer h.deinit();
    _ = try h.upsert(.{ .num = 0 }, &v);
    try testing.expect(fullScanPreferred(&h));
    _ = try h.upsert(.{ .num = 1 }, &v);
    try testing.expect(!fullScanPreferred(&h));
    // Saturates rather than overflows on an absurd client value.
    h.config.hnsw_full_scan_threshold_kb = std.math.maxInt(usize);
    try testing.expect(fullScanPreferred(&h));
}
