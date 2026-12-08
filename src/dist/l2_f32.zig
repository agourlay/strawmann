//! `l2_f32`, Euclid and Manhattan internal similarities.
//!
//! §6.6.3 offers "fused sub+fma, or |a|²+|b|²−2ab on normalised data" as the
//! two implementation choices. This file implements the first and *deliberately
//! does not* implement the second on the conformance path. §8.3:
//!
//!   "`(a−b)²` is computed directly, not via the `|a|² + |b|² − 2ab` expansion.
//!    The expansion is tempting because it turns L2 into a dot product with
//!    precomputed norms, but it suffers catastrophic cancellation exactly
//!    where it matters, since the error scales with `|a|²` rather than with the
//!    (small) distance between near neighbours. For close neighbours the
//!    relative error can be several orders of magnitude worse. If strawmann
//!    wants the expansion for speed, it must be a separate, separately-
//!    validated mode with its own tolerance, never silently substituted into
//!    the conformance path."
//!
//! So the expansion is not implemented; `reference.zig`'s test quantifies what
//! it would cost.

const std = @import("std");
const common = @import("common.zig");

/// Euclid internal similarity: `−Σ(aᵢ−bᵢ)²`, computed directly.
pub fn Euclid(comptime L: usize, comptime NACC: usize) type {
    comptime std.debug.assert(std.math.isPowerOfTwo(L));
    comptime std.debug.assert(std.math.isPowerOfTwo(NACC));

    return struct {
        pub const lanes = L;
        pub const accumulators = NACC;

        const V = @Vector(L, f32);

        const Op = struct {
            pub const Total = f32;

            pub inline fn step(_: Op, acc: V, a: *const [L]f32, b: *const [L]f32) V {
                @setFloatMode(.optimized);
                const av: V = a.*;
                const bv: V = b.*;
                const d = av - bv;
                // sub then FMA: two instructions, no cancellation risk.
                return common.mulAdd(V, d, d, acc);
            }

            pub inline fn tail(_: Op, s: f32, x: *const f32, y: *const f32) f32 {
                @setFloatMode(.optimized);
                const d = x.* - y.*;
                return s + d * d;
            }
        };

        /// Aligned and kept out of line for the reasons `dot_f32.Dot.call` is.
        pub noinline fn call(a: []const f32, b: []const f32) align(64) f32 {
            // §8.3: internal similarity is the *negated* squared distance, so
            // that "higher is better" holds uniformly across every metric and
            // the top-k heap never needs to know which metric it is serving.
            return -common.accumulate(L, NACC, V, a, b, Op{});
        }
    };
}

/// Manhattan internal similarity: `−Σ|aᵢ−bᵢ|`.
pub fn Manhattan(comptime L: usize, comptime NACC: usize) type {
    comptime std.debug.assert(std.math.isPowerOfTwo(L));
    comptime std.debug.assert(std.math.isPowerOfTwo(NACC));

    return struct {
        pub const lanes = L;
        pub const accumulators = NACC;

        const V = @Vector(L, f32);

        const Op = struct {
            pub const Total = f32;

            pub inline fn step(_: Op, acc: V, a: *const [L]f32, b: *const [L]f32) V {
                @setFloatMode(.optimized);
                const av: V = a.*;
                const bv: V = b.*;
                // @abs on a float vector lowers to an andps/andpd with the
                // sign-bit mask, one instruction, no branch.
                return acc + @abs(av - bv);
            }

            pub inline fn tail(_: Op, s: f32, x: *const f32, y: *const f32) f32 {
                @setFloatMode(.optimized);
                return s + @abs(x.* - y.*);
            }
        };

        pub fn call(a: []const f32, b: []const f32) f32 {
            return -common.accumulate(L, NACC, V, a, b, Op{});
        }
    };
}

pub const euclid_native = Euclid(common.nativeLanes(f32), common.default_accumulators);
pub const manhattan_native = Manhattan(common.nativeLanes(f32), common.default_accumulators);

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const reference = @import("reference.zig");
const kernel_test = @import("kernel_test.zig");
const Metric = @import("metric.zig").Metric;

test "euclid matches the strict reference across widths, dims, and tails" {
    try kernel_test.expectMatches(
        f32,
        f32,
        .{ Euclid(4, 8), Euclid(8, 8), Euclid(16, 8) },
        reference.euclidWide,
        .{ .scaled = 1e-5 },
        0xe0c11d,
        &.{ 1, 3, 4, 7, 8, 15, 16, 31, 33, 100, 128, 384, 768, 960, 1536 },
        .{},
    );
}

test "manhattan matches the strict reference across widths, dims, and tails" {
    try kernel_test.expectMatches(
        f32,
        f32,
        .{ Manhattan(4, 8), Manhattan(8, 8), Manhattan(16, 8) },
        reference.manhattanWide,
        .{ .scaled = 1e-5 },
        0x11a11a,
        &.{ 1, 3, 7, 8, 15, 16, 33, 128, 384, 768, 1536 },
        .{},
    );
}

test "euclid is exact on integer-valued inputs" {
    const d = 384;
    var a: [d]f32 = undefined;
    var b: [d]f32 = undefined;
    for (0..d) |i| {
        a[i] = @floatFromInt(i % 11);
        b[i] = @floatFromInt(i % 3);
    }
    var expect: f64 = 0;
    for (0..d) |i| {
        const df = @as(f64, a[i]) - @as(f64, b[i]);
        expect += df * df;
    }
    inline for ([_]usize{ 4, 8, 16 }) |L| {
        const got = Euclid(L, 8).call(&a, &b);
        try std.testing.expectEqual(@as(f32, @floatCast(-expect)), got);
    }
}

test "§8.3: the full Euclid pipeline reproduces the documented score" {
    // Internal similarity ranks; postprocess produces the returned score.
    const a = [_]f32{ 0, 0, 0, 0 };
    const b = [_]f32{ 3, 4, 0, 0 };
    const sim = euclid_native.call(&a, &b);
    try std.testing.expectEqual(@as(f32, -25.0), sim);
    try std.testing.expectEqual(@as(f32, 5.0), Metric.euclid.postprocess(sim));
}

test "§8.3: the full Manhattan pipeline reproduces the documented score" {
    const a = [_]f32{ 0, 0, 0, 0 };
    const b = [_]f32{ 3, -4, 1, 0 };
    const sim = manhattan_native.call(&a, &b);
    try std.testing.expectEqual(@as(f32, -8.0), sim);
    try std.testing.expectEqual(@as(f32, 8.0), Metric.manhattan.postprocess(sim));
}

test "self-distance is zero for euclid and manhattan" {
    // §8.6 metamorphic property: score(x, x) is maximal. For the negated
    // distances that maximum is exactly 0.
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    var v: [768]f32 = undefined;
    for (&v) |*x| x.* = rnd.floatNorm(f32);
    try std.testing.expectEqual(@as(f32, 0.0), euclid_native.call(&v, &v));
    try std.testing.expectEqual(@as(f32, 0.0), manhattan_native.call(&v, &v));
}
