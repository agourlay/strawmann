//! One query's ranked candidates as its answer: the score a client sees, the
//! threshold on it, and the encoding.

const std = @import("std");
const core = @import("../core/core.zig");
const dist = @import("../dist/dist.zig");
const index = @import("../index/index.zig");
const msg = @import("../proto/messages.zig");
const wire = @import("../wire.zig");
const output = @import("output.zig");
const reply_mod = @import("reply.zig");
const QueryFailure = reply_mod.QueryFailure;
const workspace_mod = @import("workspace.zig");
const Workspace = workspace_mod.Workspace;

/// What a query's scores are, for what a client sees and how its
/// `score_threshold` reads them.
const ScoreKind = enum {
    /// The vector metric's similarity, postprocessed (Euclid's square root,
    /// Manhattan's sign) and, for those two, smaller better.
    metric,
    /// Larger is better for BM25, sparse dot products and custom scores.
    as_computed,
    /// Fusion and formula rescoring keep scores equal to the threshold.
    rescore,
    /// Every point scores 1 (`sample`, `order_by`) and no threshold applies.
    constant,

    fn of(q: msg.QueryPoints) ScoreKind {
        const query = q.query orelse return .constant;
        return switch (query) {
            .examples => |ex| if (ex.kind == .average) .metric else .as_computed,
            .sample, .order_by => .constant,
            .text => .as_computed,
            .fusion, .formula => .rescore,
            .nearest => |n| if (n == .sparse) .as_computed else .metric,
            .mmr => .metric,
        };
    }
};

test "a score reported as computed is thresholded larger better on any metric" {
    const fusion: msg.QueryPoints = .{ .query = .{ .fusion = .{ .kind = .rrf } }, .score_threshold = 0.5 };
    const sample: msg.QueryPoints = .{ .query = .sample, .score_threshold = 5 };
    try std.testing.expectEqual(ScoreKind.rescore, ScoreKind.of(fusion));
    try std.testing.expectEqual(ScoreKind.constant, ScoreKind.of(sample));
    try std.testing.expectEqual(ScoreKind.constant, ScoreKind.of(.{}));
    var coll: core.Collection = undefined;
    coll.config.metric = .euclid;
    try std.testing.expect(passesThreshold(&coll, fusion, 0.9));
    try std.testing.expect(passesThreshold(&coll, fusion, 0.5));
    var other = fusion;
    other.query = .{ .fusion = .{ .kind = .dbsf } };
    try std.testing.expect(passesThreshold(&coll, other, 0.5));
    other.query = .{ .formula = &.{} };
    try std.testing.expect(passesThreshold(&coll, other, 0.5));
    other.query = .{ .examples = .{ .kind = .best, .raw = &.{} } };
    try std.testing.expect(!passesThreshold(&coll, other, 0.5));
    try std.testing.expect(!passesThreshold(&coll, fusion, 0.1));
    try std.testing.expect(passesThreshold(&coll, sample, 0));
}

fn queryMetric(coll: *const core.Collection, q: msg.QueryPoints) dist.Metric {
    const name = q.using orelse "";
    const space = coll.vectorColumn(name) orelse return coll.config.metric;
    if (space.isSparse(coll)) return .dot;
    return if (space == .extra) coll.extra[space.extra].kind.dense.metric else coll.config.metric;
}

/// The score a client sees.
pub fn reportedScore(coll: *const core.Collection, q: msg.QueryPoints, internal: f32) f32 {
    return switch (ScoreKind.of(q)) {
        .metric => queryMetric(coll, q).postprocess(internal),
        .as_computed, .rescore, .constant => internal,
    };
}

/// Whether a candidate passes the query's `score_threshold`. Qdrant
/// applies none to a sample or an order: every point scores 1.
///
/// The threshold applies to the *returned* score, which for Euclid and
/// Manhattan is order-reversed relative to the internal similarity (§8.3).
/// Comparing the wrong one would silently invert the filter. A score
/// reported as computed is larger better whatever the collection's metric.
///
/// Qdrant's fusion and formula scorers include the threshold itself.
/// Vector searches use Distance.check_threshold, which is strict.
pub fn passesThreshold(coll: *const core.Collection, q: msg.QueryPoints, internal: f32) bool {
    const th = q.score_threshold orelse return true;
    return switch (ScoreKind.of(q)) {
        .constant => true,
        .rescore => internal >= th,
        .as_computed => internal > th,
        .metric => blk: {
            const metric = queryMetric(coll, q);
            const score = metric.postprocess(internal);
            break :blk if (metric.postprocessReversesOrder()) score < th else score > th;
        },
    };
}

/// Encode one query's ranked candidates as its `BatchResult`, applying the
/// query's `offset` and `score_threshold`. Null when it was written, else
/// why it was not.
pub fn encodeOne(
    coll: *core.Collection,
    q: msg.QueryPoints,
    results: []const index.Candidate,
    order_values: []const core.payload.OrderValue,
    w: *wire.Writer,
    resp: *msg.QueryBatchResponseWriter,
) ?QueryFailure {
    const vectors = output.resolve(coll, q.with_vectors) orelse return .{ .status = .invalid_argument, .message = "unknown vector name in with_vectors" };
    const offset: usize = @intCast(q.offset);
    const start = @min(offset, results.len);

    // The response arena is fixed (`Config.response_buffer`, 256 KiB by
    // default) and a batch of large limits can exceed it. Checked before
    // any of this query's points are written, so the answer is the same
    // RESOURCE_EXHAUSTED naming the limit that an oversized request gets,
    // not an INTERNAL "response buffer overflow" that reads as a bug.
    // Payloads are the one part of a point with no fixed bound, so they are
    // summed here rather than priced into `maxEncodedSize`.
    var count: usize = 0;
    var payload_bytes: usize = 0;
    if (q.score_threshold == null and !q.with_payload) {
        count = results.len - start;
    } else {
        for (results[start..]) |c| {
            if (!passesThreshold(coll, q, c.score)) continue;
            count += 1;
            if (q.with_payload and q.payload_selector == null) payload_bytes += msg.payloadEncodedBound(coll.payload.get(c.id));
        }
    }
    if (order_values.len > 0) payload_bytes += count * msg.order_value_max;
    if (!queryBatchFits(w.buf.len - w.pos, count, payload_bytes)) {
        return .{ .status = .resource_exhausted, .message = if (resp.flat) "Query response too large: lower limit or omit payloads" else "QueryBatch response too large: lower limit or batch size, or omit payloads" };
    }

    const overflow = QueryFailure{ .status = .internal, .message = "response buffer overflow" };
    const batch = if (resp.flat) null else resp.beginBatch() catch return overflow;
    for (results[start..], start..) |c, i| {
        // Qdrant applies none to a sample: every point scores 1.
        if (!passesThreshold(coll, q, c.score)) continue;
        output.scored(w, 1, coll, c.id, .{
            .score = reportedScore(coll, q, c.score),
            .with_payload = q.with_payload,
            .order_value = if (order_values.len > 0) order_values[i] else null,
        }, q.payload_selector, vectors) catch
            return .{ .status = .resource_exhausted, .message = "query response exceeds the buffer, lower limit or omit vectors" };
    }
    if (batch) |b| resp.endBatch(b) catch return overflow;
    return null;
}

/// Whether one more `BatchResult` of `points` scored points fits in the
/// `remaining` bytes of the response buffer, at the worst-case encoding.
///
/// Per point: the `BatchResult.result` tag and 3-byte length reservation the
/// writer uses, plus `ScoredPoint.maxEncodedSize` (a UUID id is the widest).
/// Per batch: the `QueryBatchResponse.result` tag and its 4-byte reservation.
/// And the `time` field the I/O thread appends after the handler returns
/// (tag + f64), which the last batch must leave room for.
pub fn queryBatchFits(remaining: usize, points: usize, payload_bytes: usize) bool {
    const per_point = 4 + msg.ScoredPoint.maxEncodedSize();
    const per_batch = 5;
    const time_field = 9;
    const need = std.math.mul(usize, points, per_point) catch return false;
    const with_payload = std.math.add(usize, need, payload_bytes) catch return false;
    return remaining >= per_batch + time_field and with_payload <= remaining - per_batch - time_field;
}

test "queryBatchFits is the worst-case bound: never says yes to what cannot be encoded" {
    // Encode a batch of `n` UUID points, the widest kind, into a buffer
    // exactly as large as the predicate allows, and check it always fits.
    var coll = try core.Collection.init(std.testing.allocator, "wide", .{ .dim = 1, .metric = .dot, .capacity = 1 });
    defer coll.deinit();
    coll.operation_id = std.math.maxInt(u64) - 1;
    var row = [_]f32{1};
    const off = try coll.upsert(.{ .uuid = 1 }, &row);
    const per_point = comptime 4 + msg.ScoredPoint.maxEncodedSize();
    var storage_buf: [100 * per_point + 5 + 9]u8 = undefined;
    for ([_]usize{ 0, 1, 7, 100 }) |n| {
        const buf = storage_buf[0 .. n * per_point + 5 + 9];
        var w = wire.Writer.init(buf);
        var resp = msg.QueryBatchResponseWriter.init(&w);
        try std.testing.expect(queryBatchFits(buf.len, n, 0));
        try std.testing.expect(!queryBatchFits(buf.len - 1, n, 0));
        try std.testing.expect(!queryBatchFits(buf.len, n, 1));
        const b = try resp.beginBatch();
        for (0..n) |_| {
            try output.scored(&w, 1, &coll, off, .{ .score = -1.0e30 }, null, .{});
        }
        try resp.endBatch(b);
        // The `time` double server.zig's finishCompletion appends: 9 bytes.
        try w.writeDoubleField(2, 1.0);
    }
    // 256 KiB, the production default: one page at the largest limit fits,
    // a second one in the same response does not.
    const default_buffer = 256 * 1024;
    try std.testing.expect(queryBatchFits(default_buffer, Workspace.max_limit, 0));
    try std.testing.expect(!queryBatchFits(default_buffer - Workspace.max_limit * per_point, Workspace.max_limit, 0));
    // Overflow of the multiplication is "does not fit", not a panic.
    try std.testing.expect(!queryBatchFits(std.math.maxInt(usize), std.math.maxInt(usize), 0));
    try std.testing.expect(!queryBatchFits(std.math.maxInt(usize), 1, std.math.maxInt(usize)));
}

test "a threshold can remove an entire page before response sizing" {
    var coll = try core.Collection.init(std.testing.allocator, "empty", .{ .dim = 1, .metric = .dot, .capacity = 1 });
    defer coll.deinit();
    var buf: [64]u8 = undefined;
    var w = wire.Writer.init(&buf);
    var resp = msg.QueryBatchResponseWriter.init(&w);
    const hits: [4096]index.Candidate = @splat(.{ .id = 0, .score = 0 });
    const q: msg.QueryPoints = .{ .query = .{ .nearest = .{ .dense = .{ .raw = .{} } } }, .limit = 4096, .score_threshold = 1, .with_payload = true };
    try std.testing.expect(encodeOne(&coll, q, &hits, &.{}, &w, &resp) == null);
}
