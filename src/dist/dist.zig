//! §6.6, SIMD and the distance kernels.
//!
//! "This is a first-class subsystem, not an implementation detail of §6.5. It
//! gets its own directory, its own microbenchmark suite, and its own ISA
//! matrix."
//!
//! The inventory, as built (§6.6.3 proposed most of it):
//!
//! ```
//! dist/
//!   dot_f32.zig        @Vector(L, f32), 8 accumulators, @reduce(.Add)
//!   l2_f32.zig         Euclid as fused sub+fma (never the |a|²+|b|²-2ab
//!                      expansion, §8.3), and Manhattan
//!   dot_f16.zig        f16 rows: widen to f32, accumulate in f32
//!   dot_i8.zig         SQ8 and uint8: vpdpbusd asm on VNNI, portable otherwise
//!   hamming.zig        binary codes: @popCount, vpopcntq where the target has it
//!   pq_adc.zig         8-bit scalar LUT (PQ8 ADC)
//!   simd.zig           vpshufb and vpdpbusd as inline asm
//!   norm.zig           ingest-time cosine normalisation
//!   metric.zig         §8.3's score table: kernel and postprocess per metric
//!   datatype.zig       storage element types and their conversions
//!   reference.zig      §8.2's strict-order scalar oracle
//!   common.zig         the comptime lane and accumulator scaffolding
//!   dispatch.zig       vtable resolved at comptime from -Dforce-isa
//!   kernel_test.zig    every kernel against the reference
//! ```

const std = @import("std");

pub const common = @import("common.zig");
pub const metric = @import("metric.zig");
pub const datatype = @import("datatype.zig");
pub const reference = @import("reference.zig");
pub const dot_f32 = @import("dot_f32.zig");
pub const l2_f32 = @import("l2_f32.zig");
pub const norm = @import("norm.zig");
pub const hamming = @import("hamming.zig");
pub const dot_i8 = @import("dot_i8.zig");
pub const dot_f16 = @import("dot_f16.zig");
pub const pq_adc = @import("pq_adc.zig");
pub const simd = @import("simd.zig");
pub const dispatch = @import("dispatch.zig");

pub const Metric = metric.Metric;
pub const Datatype = datatype.Datatype;
pub const Kernel = metric.Kernel;

/// The native-width instantiations, used by the search path on a
/// `-Dcpu=native` build. §6.6.5: "Primary results come from -Dcpu=native
/// builds, one per target machine. This is a benchmark, not a distributed
/// binary; there is no reason to pay for dispatch on the hot path."
pub const native = struct {
    pub const dot = dot_f32.native.call;
    pub const euclid = l2_f32.euclid_native.call;
    pub const manhattan = l2_f32.manhattan_native.call;

    pub const lanes = dot_f32.native.lanes;
    pub const accumulators = dot_f32.native.accumulators;
};

/// Compute the internal similarity (higher = better) for `k`.
///
/// Note there is no `cosine` arm: §8.3 says Cosine is normalised at ingest and
/// therefore *is* dot on the search path. `Metric.kernel()` performs that
/// collapse; `uint8` cosine, stored raw, divides by the norms in its scorer.
pub inline fn similarity(k: Kernel, a: []const f32, b: []const f32) f32 {
    return switch (k) {
        .dot => native.dot(a, b),
        .euclid => native.euclid(a, b),
        .manhattan => native.manhattan(a, b),
    };
}

test {
    std.testing.refAllDecls(@This());
    _ = common;
    _ = metric;
    _ = datatype;
    _ = reference;
    _ = dot_f32;
    _ = simd;
    _ = l2_f32;
    _ = norm;
    _ = hamming;
    _ = dot_i8;
    _ = dot_f16;
    _ = pq_adc;
    _ = dispatch;
}

test "similarity dispatches to the same kernels the metric table names" {
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    var a: [768]f32 = undefined;
    var b: [768]f32 = undefined;
    for (&a, &b) |*x, *y| {
        x.* = rnd.floatNorm(f32);
        y.* = rnd.floatNorm(f32);
    }

    try std.testing.expectEqual(native.dot(&a, &b), similarity(.dot, &a, &b));
    try std.testing.expectEqual(native.euclid(&a, &b), similarity(.euclid, &a, &b));
    try std.testing.expectEqual(native.manhattan(&a, &b), similarity(.manhattan, &a, &b));

    // Cosine must route to dot, not to a separate cosine kernel.
    try std.testing.expectEqual(Kernel.dot, Metric.cosine.kernel());
}
