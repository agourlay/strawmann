//! The `QuantizationConfig` a create asks for, parsed into what the
//! collection stores. A wire-format concern (what a client may ask for and
//! how a malformed request is refused) whose output is a stored setting,
//! not a query parameter; split out of `collections.zig` so the engine can
//! take a `QuantSpec` without importing the RPC handlers.

const std = @import("std");
const wire = @import("../wire.zig");
const quant = @import("../quant/quant.zig");
const Status = @import("../net/grpc.zig").Status;

/// What a `QuantizationConfig` asked for, in the terms the collection stores.
///
/// `quantile` matters only for `.scalar`; it rides along for the other modes
/// at its default so the struct has one shape.
pub const QuantSpec = struct {
    mode: quant.Mode = .none,
    /// `ScalarQuantization.quantile`. Absent means Qdrant's default, which is
    /// **not** bfb's: Qdrant's `quantile: Option<f32>` is documented "If not
    /// set - use the whole range of values" and `EncodedVectorsU8::encode`
    /// falls through to plain min/max when it is `None` (VERIFIED,
    /// `lib/quantization/src/encoded_vectors_u8.rs`). bfb and the conformance
    /// harness both send 0.99 explicitly, so the default only decides what
    /// a bare `ScalarQuantization { type: Int8 }` builds, and it should build
    /// what Qdrant builds.
    quantile: f32 = 1.0,
    /// The codes' placement as sent: `Memory memory` (0 unset) and the
    /// deprecated `always_ram`, resolved by `quantized.codesPlacement`.
    memory: i32 = 0,
    always_ram: ?bool = null,

    /// Reads `always_ram` or `memory` when `field` is one of the two, at the
    /// numbers this variant gives them. False for any other field.
    fn readPlacement(self: *QuantSpec, r: *wire.Reader, field: u32, always_ram_field: u32, memory_field: u32) !bool {
        if (field == always_ram_field) {
            self.always_ram = try r.boolean();
            return true;
        }
        if (field == memory_field) {
            self.memory = @bitCast(try r.varint32());
            return true;
        }
        return false;
    }
};

pub const QuantParse = union(enum) {
    spec: QuantSpec,
    rejected: struct { status: Status, why: []const u8 },
};

/// Parse `QuantizationConfig { oneof { ScalarQuantization scalar = 1;
///                                      ProductQuantization product = 2;
///                                      BinaryQuantization binary = 3;
///                                      TurboQuantization turbo = 4; } }`.
///
/// `TurboQuantization turbo = 4` too: §6.7 first excluded the `turbo*`
/// variants, and they are in scope since 2026-09-30 (decisions.md).
///
/// Every sub-message field is read rather than skipped, because each one that
/// is skipped is a knob a client can turn without the engine noticing (§1's
/// silent degradation). `always_ram` and `memory` place the codes
/// (`quantized.codesPlacement`).
pub fn parseQuantizationConfig(raw: []const u8) QuantParse {
    var r = wire.Reader.init(raw);
    // A oneof set twice keeps the last variant, as protobuf decodes it and
    // as every other decoder here does.
    var result: QuantParse = .{ .spec = .{} };
    while (!r.atEnd()) {
        const t = r.tag() catch return malformedQuant("malformed quantization_config");
        switch (t.field) {
            1 => {
                // ScalarQuantization { QuantizationType type = 1;
                //                      optional float quantile = 2;
                //                      optional bool always_ram = 3;
                //                      optional Memory memory = 4; }
                var sub = r.nested() catch return malformedQuant("malformed scalar quantization");
                var spec = QuantSpec{ .mode = .scalar };
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return malformedQuant("malformed scalar quantization");
                    if (spec.readPlacement(&sub, st.field, 3, 4) catch return malformedQuant("malformed scalar quantization placement")) continue;
                    switch (st.field) {
                        // `QuantizationType { UnknownQuantization = 0; Int8 = 1; }`:
                        // Int8 is the only member, so nothing to branch on.
                        1 => _ = sub.varint() catch return malformedQuant("malformed scalar quantization type"),
                        2 => {
                            const q = sub.float() catch return malformedQuant("malformed scalar quantization quantile");
                            // Qdrant's `#[validate(range(min = 0.5, max = 1.0))]`
                            // (VERIFIED, `lib/segment/src/types.rs`), and the
                            // same status it answers with. Below 0.5 the two
                            // tails would overlap; above 1 is not a quantile.
                            if (!(q >= 0.5 and q <= 1.0)) {
                                return .{ .rejected = .{ .status = .invalid_argument, .why = "quantization_config.scalar.quantile must be between 0.5 and 1.0" } };
                            }
                            spec.quantile = q;
                        },
                        else => sub.skip(st.wire_type) catch return malformedQuant("malformed scalar quantization"),
                    }
                }
                result = .{ .spec = spec };
            },
            2 => {
                // ProductQuantization { CompressionRatio compression = 1;
                //                       optional bool always_ram = 2;
                //                       optional Memory memory = 3; }
                var sub = r.nested() catch return malformedQuant("malformed product quantization");
                // qdrant's default when the field is absent.
                var ratio: quant.CompressionRatio = .x16;
                var spec = QuantSpec{};
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return malformedQuant("malformed product quantization");
                    if (spec.readPlacement(&sub, st.field, 2, 3) catch return malformedQuant("malformed product quantization placement")) continue;
                    if (st.field == 1) {
                        const v = sub.varint() catch return malformedQuant("malformed compression ratio");
                        ratio = quant.CompressionRatio.fromProto(v) orelse
                            return .{ .rejected = .{ .status = .invalid_argument, .why = "unknown product quantization compression ratio" } };
                    } else sub.skip(st.wire_type) catch return malformedQuant("malformed product quantization");
                }
                spec.mode = .{ .product = ratio };
                result = .{ .spec = spec };
            },
            3 => {
                // BinaryQuantization { optional bool always_ram = 1;
                //                      optional BinaryQuantizationEncoding encoding = 2;
                //                      optional BinaryQuantizationQueryEncoding query_encoding = 3;
                //                      optional Memory memory = 4; }
                //
                // Qdrant 1.19's three storage encodings, one, two and one and
                // a half bits (`quant.binary.Encoding`), which bfb reaches as
                // `--quantization binary`, `binary2bit` and `binary1p5bit`.
                // Its `Scalar4Bits`/`Scalar8Bits` asymmetric query encodings
                // are not implemented, and skipping the field would answer
                // them with a query encoded like the rows and publish a
                // comparison against a path that was never built.
                var sub = r.nested() catch return malformedQuant("malformed binary quantization");
                var encoding: quant.binary.Encoding = .one;
                var spec = QuantSpec{};
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return malformedQuant("malformed binary quantization");
                    if (spec.readPlacement(&sub, st.field, 1, 4) catch return malformedQuant("malformed binary quantization placement")) continue;
                    switch (st.field) {
                        2 => {
                            const v = sub.varint() catch return malformedQuant("malformed binary quantization encoding");
                            encoding = quant.binary.Encoding.fromProto(v) orelse
                                return .{ .rejected = .{ .status = .invalid_argument, .why = "quantization_config.binary.encoding: unknown encoding" } };
                        },
                        3 => {
                            // `BinaryQuantizationQueryEncoding { oneof variant { Setting setting = 4; } }`
                            // `Setting { Default = 0; Binary = 1; Scalar4Bits = 2; Scalar8Bits = 3; }`
                            // Default and Binary both mean "the query is
                            // encoded like the rows", which is what §6.7's
                            // XOR + popcount does; the scalar settings are an
                            // asymmetric path this engine does not have.
                            var qe = sub.nested() catch return malformedQuant("malformed binary quantization query_encoding");
                            while (!qe.atEnd()) {
                                const qt = qe.tag() catch return malformedQuant("malformed binary quantization query_encoding");
                                if (qt.field == 4) {
                                    const v = qe.varint() catch return malformedQuant("malformed binary quantization query_encoding");
                                    if (v > 1) return .{ .rejected = .{ .status = .unimplemented, .why = "quantization_config.binary.query_encoding: only Default/Binary is implemented; Scalar4Bits and Scalar8Bits asymmetric query encodings are not" } };
                                } else qe.skip(qt.wire_type) catch return malformedQuant("malformed binary quantization query_encoding");
                            }
                        },
                        else => sub.skip(st.wire_type) catch return malformedQuant("malformed binary quantization"),
                    }
                }
                spec.mode = .{ .binary = encoding };
                result = .{ .spec = spec };
            },
            4 => {
                // TurboQuantization { optional bool always_ram = 1;
                //                     optional TurboQuantBitSize bits = 2;
                //                     optional Memory memory = 3; }
                // In scope since 2026-09-30 (§6.7, `quant/turbo.zig`). Bits4
                // when absent, as Qdrant's `bits.unwrap_or_default()`.
                var sub = r.nested() catch return malformedQuant("malformed turbo quantization");
                var bits: quant.turbo.Bits = .b4;
                var spec = QuantSpec{};
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return malformedQuant("malformed turbo quantization");
                    if (spec.readPlacement(&sub, st.field, 1, 3) catch return malformedQuant("malformed turbo quantization placement")) continue;
                    if (st.field == 2) {
                        const v = sub.varint() catch return malformedQuant("malformed turbo quantization bits");
                        bits = quant.turbo.Bits.fromProto(v) orelse
                            return .{ .rejected = .{ .status = .invalid_argument, .why = "quantization_config.turbo.bits: unknown bit size" } };
                    } else sub.skip(st.wire_type) catch return malformedQuant("malformed turbo quantization");
                }
                spec.mode = .{ .turbo = bits };
                result = .{ .spec = spec };
            },
            else => r.skip(t.wire_type) catch return malformedQuant("malformed quantization_config"),
        }
    }
    return result;
}

test "a quantization_config set twice keeps the last variant" {
    var buf: [64]u8 = undefined;
    var w = wire.Writer.init(&buf);
    const scalar = try w.beginNested(1, 1);
    try w.writeVarintField(1, 1);
    try w.endNested(scalar);
    const binary = try w.beginNested(3, 1);
    try w.endNested(binary);
    const parsed = parseQuantizationConfig(w.written());
    try std.testing.expect(parsed == .spec);
    try std.testing.expect(parsed.spec.mode == .binary);
}

fn malformedQuant(why: []const u8) QuantParse {
    return .{ .rejected = .{ .status = .invalid_argument, .why = why } };
}
