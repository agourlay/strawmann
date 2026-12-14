//! §6.2 / §12, the hand-written protobuf layer.
//!
//! `wire.zig` is format primitives with no Qdrant knowledge, and the §12
//! message subset sits above it in four files: `messages.zig` (points and
//! queries, re-exporting the rest), `filter.zig` (filters and formulas),
//! `collection_config.zig` (what a create carries) and `decode_error.zig`
//! (the error set and its detail). `wire.zig` sits at `src/` beside this
//! directory, a leaf: `core` encodes its own records with it, and `proto`
//! decodes into `core`'s filter and formula types, so a wire layer under
//! `proto/` made `proto` and `core` import each other.
//!
//! There is deliberately no code generator and no `.proto` compilation step.
//! §11 lists "Zig ecosystem gaps (no mature gRPC, no protobuf codegen worth
//! using...)" as high-certainty but low-severity, with the mitigation "hand-
//! write it; the narrow scope is what makes this tractable". The vendored
//! `.proto` files under `proto/` exist as a reference for humans and for the
//! conformance harness, and are never compiled.

const std = @import("std");

pub const wire = @import("../wire.zig");
pub const messages = @import("messages.zig");
pub const filter = @import("filter.zig");
pub const collection_config = @import("collection_config.zig");
pub const decode_error = @import("decode_error.zig");

pub const Reader = wire.Reader;
pub const Writer = wire.Writer;
pub const WireType = wire.WireType;
pub const DecodeError = messages.DecodeError;

test {
    std.testing.refAllDecls(@This());
    _ = wire;
    _ = messages;
    _ = @import("messages_test.zig");
    _ = filter;
    _ = collection_config;
    _ = decode_error;
}
