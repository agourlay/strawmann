//! The shared plumbing every RPC answers through: a status and message, a
//! body, and the one mapping of a decode error onto a status. A leaf, so the
//! handler files import it rather than each other.

const std = @import("std");
const msg = @import("../proto/messages.zig");
const server = @import("../net/server.zig");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");

pub const Status = @import("../net/grpc.zig").Status;

/// Only failures attributable to a single query during resolution can
/// become BatchResult.error. Validation, execution and strict mode errors
/// still fail the batch, even in FailQuery mode.
pub const QueryFailure = struct {
    status: Status,
    message: []const u8,
    per_query: ?union(enum) { point_not_found: core.ExternalId, not_found, bad_request } = null,
};

pub fn err(req: *const server.Request, status: Status, message: []const u8) server.Completion {
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .result = .{ .failure = .{ .status = status, .message = message } },
    };
}

/// NOT_FOUND for a collection name no collection has, as every handler
/// that acquires one answers it.
pub fn notFound(req: *const server.Request) server.Completion {
    return err(req, .not_found, "collection not found");
}

/// Include worker queue time in the query budget. Check at work boundaries
/// and before returning hits, without a clock read on untimed requests.
pub fn expired(req: *const server.Request, seconds: ?u64) bool {
    const limit = seconds orelse return false;
    const now = @import("../sysinfo.zig").monotonicNs();
    return now -| req.started_ns >= limit *| std.time.ns_per_s;
}

pub fn queryExpired(req: *const server.Request, seconds: ?u64) ?server.Completion {
    if (!expired(req, seconds)) return null;
    return err(req, .deadline_exceeded, "query timeout exceeded");
}

pub fn queryResult(req: *const server.Request, body: []const u8, seconds: ?u64) server.Completion {
    return queryExpired(req, seconds) orelse ok(req, body);
}

pub fn ok(req: *const server.Request, body: []const u8) server.Completion {
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .result = .{ .success = .{ .body = body } },
    };
}

/// Map a decode failure onto a status, preserving the detail the decoder
/// recorded about *which* unsupported construct was present.
pub fn decodeErr(req: *const server.Request, e: anyerror) server.Completion {
    const f = decodeFailure(e, "missing or invalid field", "malformed protobuf");
    return err(req, f.status, f.message);
}

/// The one mapping of a decode error onto a status: the construct the
/// decoder named for `Unimplemented`, its detail (or `invalid` when it had
/// none) for `InvalidArgument`, `malformed` for a wire error. The detail is
/// read once and cleared, so a detail set by this request cannot be
/// reported by a later one on the same worker whose decoder had nothing
/// specific to say.
pub fn decodeFailure(e: anyerror, invalid: []const u8, malformed: []const u8) QueryFailure {
    return switch (e) {
        msg.DecodeError.Unimplemented => .{ .status = .unimplemented, .message = @import("../proto/decode_error.zig").unimplemented_detail },
        msg.DecodeError.InvalidArgument => blk: {
            const detail = msg.takeInvalidDetail();
            break :blk .{ .status = .invalid_argument, .message = if (detail.len > 0) detail else invalid };
        },
        else => .{ .status = .invalid_argument, .message = malformed },
    };
}

/// A key that is not a JSON path, refused as Qdrant's `json_path_from_proto`
/// refuses it ("Invalid json path: '<key>'", INVALID_ARGUMENT), or one past
/// the steps this engine holds, refused by name (`too_long`).
pub fn pathFailure(e: core.payload.PathError, key: []const u8, too_long: []const u8) QueryFailure {
    return switch (e) {
        error.InvalidPath => blk: {
            std.debug.assert(msg.invalidJsonPath(key) == error.InvalidArgument);
            break :blk .{ .status = .invalid_argument, .message = msg.takeInvalidDetail() };
        },
        error.PathTooLong => .{ .status = .unimplemented, .message = too_long },
    };
}

/// A step's answer: its value, or why the request was refused. The one shape
/// every step that can refuse returns, so a caller hands a refusal up as
/// `.{ .refused = f }` whatever the step produced.
pub fn Refusable(comptime T: type) type {
    return union(enum) { ok: T, refused: QueryFailure };
}

/// One query's answer: its ranked candidates, or why it was refused.
pub const Searched = Refusable([]index.Candidate);

pub fn refuse(status: Status, message: []const u8) Searched {
    return .{ .refused = .{ .status = status, .message = message } };
}

test "a decode failure takes its detail once" {
    @import("../proto/decode_error.zig").invalid_detail = "prefetch limit must be at least 1";
    try std.testing.expectEqualStrings("prefetch limit must be at least 1", decodeFailure(msg.DecodeError.InvalidArgument, "x", "y").message);
    try std.testing.expectEqualStrings("x", decodeFailure(msg.DecodeError.InvalidArgument, "x", "y").message);
    try std.testing.expectEqualStrings("y", decodeFailure(msg.DecodeError.InvalidVarint, "x", "y").message);
}

test "simulation query deadline includes the worker queue and expires exactly at the limit" {
    const time = @import("../sysinfo.zig");
    time.VirtualTime.start();
    defer time.VirtualTime.stop();
    var conn: server.Connection = .{};
    const req: server.Request = .{
        .conn = &conn,
        .stream_idx = 0,
        .stream_id = 1,
        .path = "/qdrant.Points/Query",
        .body = "",
        .started_ns = time.monotonicNs(),
    };
    try time.VirtualTime.advance(std.time.ns_per_s - 1);
    try std.testing.expect(queryExpired(&req, 1) == null);
    try time.VirtualTime.advance(1);
    try std.testing.expectEqual(Status.deadline_exceeded, queryExpired(&req, 1).?.result.failure.status);
    try std.testing.expect(queryExpired(&req, null) == null);
    try std.testing.expect(queryExpired(&req, std.math.maxInt(u64)) == null);
}
