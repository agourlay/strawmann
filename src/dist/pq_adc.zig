//! `pq_adc`, product-quantization asymmetric distance computation.
//!
//! §6.7: "`product-x{4,8,16,32,64}` | PQ, 8 bit/subquantizer | LUT ADC, scalar
//! gather baseline | k-means codebooks trained on a sample" and "PQ4 /
//! FastScan | 4 bit, `vpshufb`-based LUT | in-register table lookup | stretch
//! goal; the version that actually competes".
//!
//! ADC ("asymmetric distance computation") keeps the query in full precision
//! and precomputes, once per query, a table of partial distances from the query
//! subvector to every centroid of every subquantizer. Scoring a database vector
//! is then `m` table lookups and `m` adds, no arithmetic on the vector itself.
//!
//! This is PQ8 (`Pq8Adc`): 8-bit codes, 256-entry f32 tables, one scalar
//! load per subquantizer, the "scalar gather baseline" §6.7 asks for. It is
//! simple, exact, and bounded by L1 load throughput at ~1 lookup/cycle.
//!
//! PQ4 FastScan (4-bit codes, `vpshufb` table lookup over a block-interleaved
//! layout) was built here as a kernel with tests and never wired to a store;
//! it was removed on 2026-12-02 and lives in git history.

const std = @import("std");
const common = @import("common.zig");

// -------------------------------------------------------------------------
// PQ8, the scalar-LUT baseline.
// -------------------------------------------------------------------------

/// 8-bit product quantization ADC.
///
/// `m` is the number of subquantizers, fixed per collection. The lookup table
/// is `m × 256` f32, built once per query.
pub const Pq8Adc = struct {
    pub const centroids = 256;
    pub const bits = 8;

    /// Score one database vector: `Σ_m table[m][code[m]]`.
    ///
    /// `code` is `m` bytes and `table` is `m × C` row-major, where `C` is
    /// **derived from the two lengths** rather than fixed at 256. PQ8 uses
    /// C=256 and PQ4 uses C=16, but a codebook trained with fewer centroids is
    /// a legitimate configuration (and is what keeps tests fast); hardcoding
    /// 256 would turn that into an assertion failure at the call site rather
    /// than a supported case.
    ///
    /// Deliberately left as a plain loop. The dependency is a load whose
    /// address depends on the code byte, which no amount of vectorisation
    /// removes, `vgatherdps` would express it in one instruction but §6.6.2 is
    /// explicit: "**avoid both.** Gather has historically been slower than
    /// scalar loads plus inserts for our access patterns; benchmark it once,
    /// record the result, move on."
    ///
    /// `noinline` and `align(64)`, as `dot_f32.Dot.call` and for its reason
    /// (findings 69): inlined into `quantized.Query.score`, this loop landed
    /// wherever that function's other arms left it. ee3dbcc rewrote those
    /// arms without touching this one and moved the loop off its line, from
    /// 0x...040 to 0x...1d0 in the release binary, with the same instructions,
    /// in the range where laion's W8 fell 6.4% at flat instructions (1111
    /// pair: 18,548 to 17,365 q/s, IPC 4.02 to 3.79). An in-process d=512 x16
    /// search measured 1.041M cycles a query before, 1.054M after, and 1.034M
    /// out of line here.
    pub noinline fn score(table: []const f32, code: []const u8) align(64) f32 {
        std.debug.assert(code.len > 0);
        std.debug.assert(table.len % code.len == 0);
        const c = table.len / code.len;
        // Four accumulators: the adds are a dependent chain otherwise, and at
        // m=96 (d=768, x8) that chain is the whole kernel.
        var a0: f32 = 0;
        var a1: f32 = 0;
        var a2: f32 = 0;
        var a3: f32 = 0;
        var m: usize = 0;
        while (m + 4 <= code.len) : (m += 4) {
            a0 += table[(m + 0) * c + code[m + 0]];
            a1 += table[(m + 1) * c + code[m + 1]];
            a2 += table[(m + 2) * c + code[m + 2]];
            a3 += table[(m + 3) * c + code[m + 3]];
        }
        var s = (a0 + a1) + (a2 + a3);
        while (m < code.len) : (m += 1) s += table[m * c + code[m]];
        return s;
    }

    /// Build the per-query lookup table for a dot-product metric.
    ///
    /// `table[m][c] = dot(query_subvector_m, centroid[m][c])`, so that summing
    /// over `m` reconstructs the full dot product against the quantized vector.
    /// `codebook` is `m × 256 × sub_dim` f32.
    pub fn buildTableDot(table: []f32, query: []const f32, codebook: []const f32, m_count: usize) void {
        const sub_dim = query.len / m_count;
        std.debug.assert(query.len % m_count == 0);
        std.debug.assert(table.len % m_count == 0);
        const nc = table.len / m_count;
        std.debug.assert(codebook.len == m_count * nc * sub_dim);

        for (0..m_count) |m| {
            const qsub = query[m * sub_dim ..][0..sub_dim];
            for (0..nc) |c| {
                const cent = codebook[(m * nc + c) * sub_dim ..][0..sub_dim];
                table[m * nc + c] = dotSmall(qsub, cent);
            }
        }
    }

    /// Build the per-query table for Euclid: `table[m][c] = −Σ(q−centroid)²`.
    ///
    /// Negated, so summing over `m` yields the internal similarity directly and
    /// the caller never has to know which metric produced the table. §8.3's
    /// "higher is better" convention holds through the PQ path unchanged.
    pub fn buildTableEuclid(table: []f32, query: []const f32, codebook: []const f32, m_count: usize) void {
        const sub_dim = query.len / m_count;
        std.debug.assert(query.len % m_count == 0);
        std.debug.assert(table.len % m_count == 0);
        const nc = table.len / m_count;

        for (0..m_count) |m| {
            const qsub = query[m * sub_dim ..][0..sub_dim];
            for (0..nc) |c| {
                const cent = codebook[(m * nc + c) * sub_dim ..][0..sub_dim];
                var acc: f32 = 0;
                for (qsub, cent) |q, x| {
                    const d = q - x;
                    acc += d * d;
                }
                table[m * nc + c] = -acc;
            }
        }
    }
};

/// A small dot product for subvectors, which are typically 4–16 elements.
/// Too short for the blocked kernel in `dot_f32.zig` to pay for itself.
fn dotSmall(a: []const f32, b: []const f32) f32 {
    @setFloatMode(.optimized);
    var s: f32 = 0;
    for (a, b) |x, y| s = common.mulAdd(f32, x, y, s);
    return s;
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

test "PQ8 ADC score matches an explicit sum over subquantizers" {
    var prng = std.Random.DefaultPrng.init(0x9c8);
    const rnd = prng.random();
    const m_count = 96; // d=768 at x8
    const table = try std.testing.allocator.alloc(f32, m_count * 256);
    defer std.testing.allocator.free(table);
    const code = try std.testing.allocator.alloc(u8, m_count);
    defer std.testing.allocator.free(code);
    for (table) |*t| t.* = rnd.floatNorm(f32);
    for (code) |*c| c.* = rnd.int(u8);

    var want: f64 = 0;
    for (0..m_count) |m| want += table[m * 256 + code[m]];

    const got = Pq8Adc.score(table, code);
    try std.testing.expect(@abs(@as(f64, got) - want) < 1e-4);
}

test "the PQ8 ADC kernel starts on a cache line (findings 69)" {
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&Pq8Adc.score) % 64);
}

/// The ADC score of random codes under a table `build` makes for a random
/// query, and `reference` against the vector those codes reconstruct.
fn adcAgainstReconstruction(
    comptime m_count: usize,
    seed: u64,
    build: *const fn ([]f32, []const f32, []const f32, usize) void,
    reference: *const fn ([]const f32, []const f32) f64,
) !struct { adc: f32, direct: f64 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const d = 64;
    const sub_dim = d / m_count;

    const codebook = try std.testing.allocator.alloc(f32, m_count * 256 * sub_dim);
    defer std.testing.allocator.free(codebook);
    for (codebook) |*x| x.* = rnd.floatNorm(f32);

    var query: [d]f32 = undefined;
    for (&query) |*x| x.* = rnd.floatNorm(f32);

    const table = try std.testing.allocator.alloc(f32, m_count * 256);
    defer std.testing.allocator.free(table);
    build(table, &query, codebook, m_count);

    var code: [m_count]u8 = undefined;
    for (&code) |*c| c.* = rnd.int(u8);

    // Reconstruct the vector the codes name.
    var recon: [d]f32 = undefined;
    for (0..m_count) |m| {
        const cent = codebook[(m * 256 + code[m]) * sub_dim ..][0..sub_dim];
        @memcpy(recon[m * sub_dim ..][0..sub_dim], cent);
    }
    return .{ .adc = Pq8Adc.score(table, &code), .direct = reference(&query, &recon) };
}

test "PQ8 dot table reconstructs the dot product against the quantized vector" {
    // The defining property of ADC: summing the table entries for a vector's
    // codes must equal the dot product against that vector's reconstruction.
    const r = try adcAgainstReconstruction(8, 0x5150, Pq8Adc.buildTableDot, @import("reference.zig").dotWide);
    try std.testing.expect(@abs(@as(f64, r.adc) - r.direct) < 1e-4);
}

test "PQ8 euclid table reconstructs the negated squared distance" {
    const r = try adcAgainstReconstruction(16, 0x5151, Pq8Adc.buildTableEuclid, @import("reference.zig").euclidWide);
    try std.testing.expect(@abs(@as(f64, r.adc) - r.direct) < 1e-4);
    // And the sign convention: higher must still be better.
    try std.testing.expect(r.adc <= 0.0);
}
