//! What a decoder refused and why: the error set every decoder returns, and
//! the detail behind an `Unimplemented` or `InvalidArgument` the API layer
//! puts in the status message. A leaf, so the message files share it.

const wire = @import("../wire.zig");

pub const DecodeError = wire.Error || error{
    /// A field is set that names a feature outside the scope of §1.
    Unimplemented,
    /// A required field is absent or a value is out of range.
    InvalidArgument,
};

/// Names the specific construct that was unimplemented, so the gRPC status
/// message can say which one rather than "unimplemented".
///
/// §2: "Return proper gRPC status codes in trailers, with `grpc-message` set,
/// so failures are legible rather than showing up as timeouts."
pub threadlocal var unimplemented_detail: []const u8 = "";

pub fn unimplemented(what: []const u8) DecodeError {
    unimplemented_detail = what;
    return DecodeError.Unimplemented;
}

/// The one refusal of a shard selector, which every RPC may carry.
pub const sharding_detail = "sharding: strawmann keeps one shard (spec §1 non-goal)";

pub fn sharding() DecodeError {
    return unimplemented(sharding_detail);
}

/// The same for INVALID_ARGUMENT: which field, and why. Empty when the decoder
/// had nothing more specific to say than "missing or invalid field". The API
/// layer reads it once and clears it, so a detail cannot outlive the request
/// that set it and attach itself to a later, unrelated failure.
pub threadlocal var invalid_detail: []const u8 = "";

pub fn invalidArgument(what: []const u8) DecodeError {
    invalid_detail = what;
    return DecodeError.InvalidArgument;
}

/// The detail behind the last `InvalidArgument`, cleared on the way out so a
/// request whose decoder set none cannot be answered with a stale one from
/// an earlier request on the same worker. Every reader goes through here.
pub fn takeInvalidDetail() []const u8 {
    const detail = invalid_detail;
    invalid_detail = "";
    return detail;
}
