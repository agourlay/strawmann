//! §2 / §12, the RPC surface, derived from what `bfb` actually issues.
//!
//! The complete set, from §2's table:
//!
//! | gRPC path | Trigger | Required from day one |
//! |---|---|---|
//! | `/qdrant.Qdrant/HealthCheck` | every client construction | yes |
//! | `/qdrant.Collections/CollectionExists` | `--create-if-missing` | yes |
//! | `/qdrant.Collections/Delete` | collection setup | yes |
//! | `/qdrant.Collections/Create` | collection setup | yes |
//! | `/qdrant.Collections/Get` | `wait_index` polling loop | yes |
//! | `/qdrant.Points/Upsert` | upload phase | yes |
//! | `/qdrant.Points/QueryBatch` | `--search` | yes |
//! | `/qdrant.Points/Scroll` | `--scroll`, UUID pre-fetch | phase 2 |
//! | `/qdrant.Points/SetPayload` | `--set-payload` | phase 2 |
//! | `/qdrant.Points/CreateFieldIndex` | payload flags | phase 3 |
//!
//! §12: "Everything else on `qdrant.Points` and `qdrant.Collections` returns
//! `UNIMPLEMENTED` with a message naming the RPC, so an unexpected bfb flag
//! fails loudly and immediately rather than producing a subtly wrong
//! benchmark."
//!
//! This file is the dispatch. The RPCs live by family: `collections.zig`,
//! `points.zig` (writes and field indexes), `scroll.zig`, `search.zig` (one
//! query, Query, QueryGroups) and `batch.zig` (QueryBatch).

const std = @import("std");
const build_options = @import("build_options");

const proto = @import("../proto/proto.zig");
const net = @import("../net/net.zig");
const collections = @import("collections.zig");
const points = @import("points.zig");
const read = @import("read.zig");
const scroll = @import("scroll.zig");
const search = @import("search.zig");
const batch = @import("batch.zig");
const reply_mod = @import("reply.zig");
const engine = @import("engine.zig");

const wire = proto.wire;
const msg = proto.messages;
const grpc = net.grpc;
const server = net.server;
const Context = engine.Context;
const err = reply_mod.err;
const ok = reply_mod.ok;

/// Dispatch one request. Runs on a worker thread.
pub fn handle(ctx_ptr: *anyopaque, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    const ctx: *Context = @ptrCast(@alignCast(ctx_ptr));
    // A decode detail is this request's or nobody's. Speculative decodes
    // (`runGatheredExact` tries each query and falls back) can set one and
    // then succeed another way, leaving it for the next refusal on this
    // worker that has nothing specific to say.
    proto.decode_error.invalid_detail = "";
    proto.decode_error.unimplemented_detail = "";

    // One query of a fanned-out batch, on this worker's scratch. The
    // completion is the job's to make (`BatchJob`); this call returns
    // detached and writes nothing to `out`.
    if (req.job != null) {
        batch.runBatchSub(ctx, req);
        return .{ .conn = req.conn, .stream_idx = req.stream_idx, .stream_id = req.stream_id, .result = .detached };
    }

    const path = grpc.Path.parse(req.path) orelse
        return err(req, .invalid_argument, "malformed :path");

    const body = grpc.decodeMessage(req.body) catch |e| return switch (e) {
        grpc.Error.CompressionUnsupported => err(req, .unimplemented, "gRPC message compression"),
        else => err(req, .invalid_argument, "malformed gRPC message frame"),
    };

    // No `else`. The enum exists so that adding a member is a compile error
    // here rather than a working endpoint that answers UNIMPLEMENTED forever,
    // and an `else` arm gives exactly that back. `disposition` below spells the
    // same groups for the same reason.
    return switch (Rpc.parse(path)) {
        .health_check => healthCheck(req, out),
        .collections_create => collections.createCollection(ctx, req, body, out),
        .collections_delete => collections.deleteCollection(ctx, req, body, out),
        .collections_exists => collections.collectionExists(ctx, req, body, out),
        .collections_get => collections.getCollectionInfo(ctx, req, body, out),
        .points_upsert => points.upsert(ctx, req, body, out, false),
        .points_update_vectors => points.upsert(ctx, req, body, out, true),
        .points_query_batch => batch.queryBatch(ctx, req, body, out),
        .points_query => search.querySingle(ctx, req, body, out),
        .points_query_groups => search.queryGroups(ctx, req, body, out),
        .points_get => read.handle(.get, ctx, req, body, out),
        .points_count => read.handle(.count, ctx, req, body, out),
        .points_facet => read.handle(.facet, ctx, req, body, out),
        .points_scroll => scroll.scroll(ctx, req, body, out),
        .points_overwrite_payload => points.setPayload(ctx, req, body, out, .replace),
        .points_delete_payload => points.setPayload(ctx, req, body, out, .remove),
        .points_clear_payload => points.setPayload(ctx, req, body, out, .clear),
        .points_delete_field_index => @import("write_batch.zig").dropIndex(ctx, req, body, out),
        .points_update_batch => @import("write_batch.zig").run(ctx, req, body, out),
        .points_set_payload => points.setPayload(ctx, req, body, out, .merge),
        .points_delete => points.deletePoints(ctx, req, body, out, false),
        .points_delete_vectors => points.deletePoints(ctx, req, body, out, true),
        .points_create_field_index => points.createFieldIndex(ctx, req, body, out),

        .collections_list => @import("management.zig").list(ctx, req, out),
        .collections_update => @import("management.zig").update(ctx, req, body, out),
        .points_create_vector_name => @import("management.zig").vector(ctx, req, body, out, true),
        .points_delete_vector_name => @import("management.zig").vector(ctx, req, body, out, false),
        .points_search,
        .points_search_batch,
        .unknown,
        => unimplementedRpc(req, path, out),
    };
}

/// The RPCs §2's compatibility table names, as one closed set.
///
/// This replaces two parallel lists of the same method strings: a dispatch
/// cascade of `std.mem.eql` and a separate `isDeferredToLaterPhase` array used
/// only to phrase the error message. Nothing tied them together, so adding an
/// RPC in one place and forgetting the other produced a working endpoint that
/// still described itself as unimplemented, or worse, a deferred RPC pointing
/// a client at §1's non-goals, which is where a *permanent* refusal lives.
///
/// A closed enum also makes the dispatch switch exhaustive, so a new member
/// cannot be added without the compiler asking what to do with it.
pub const Rpc = enum {
    health_check,
    collections_create,
    collections_delete,
    collections_exists,
    collections_get,
    points_upsert,
    points_delete_vectors,
    points_update_vectors,
    points_query_batch,
    /// `QueryPointGroups`: one query's points grouped by a payload key.
    points_query_groups,
    points_scroll,
    points_get,
    points_count,
    points_facet,
    /// §2 phase 2, `--set-payload`.
    points_overwrite_payload,
    points_delete_payload,
    points_clear_payload,
    points_delete_field_index,
    points_update_batch,
    points_set_payload,
    /// §2 phase 3, "any payload flag without `--skip-field-indices`": the RPC
    /// whose refusal made W12 a row this engine declined.
    points_create_field_index,
    /// Select points by ID list or filter.
    points_delete,

    points_create_vector_name,
    points_delete_vector_name,
    collections_list,
    collections_update,

    // §2: "bfb searches via `QueryBatch`, not `Search`". These two are the
    // legacy spellings of the same thing, not §1 non-goals; a client that
    // reaches one is told where the implemented endpoint is.
    points_search,
    points_search_batch,
    /// One `QueryPoints` outside a batch: bfb sends it for `sample: random`.
    points_query,

    /// Not on §2's table at all.
    unknown,

    pub const Disposition = enum { implemented, legacy_alias, unlisted };

    /// The wire path each member answers to.
    ///
    /// A `switch` rather than a table beside the enum: a table is a second list
    /// of the same members, and forgetting an entry in it compiles into a
    /// member no request can ever reach. This way the compiler asks.
    pub fn method(self: Rpc) ?struct { service: []const u8, method: []const u8 } {
        return switch (self) {
            .health_check => .{ .service = "qdrant.Qdrant", .method = "HealthCheck" },
            .collections_create => .{ .service = "qdrant.Collections", .method = "Create" },
            .collections_delete => .{ .service = "qdrant.Collections", .method = "Delete" },
            .collections_exists => .{ .service = "qdrant.Collections", .method = "CollectionExists" },
            .collections_get => .{ .service = "qdrant.Collections", .method = "Get" },
            .collections_list => .{ .service = "qdrant.Collections", .method = "List" },
            .collections_update => .{ .service = "qdrant.Collections", .method = "Update" },
            .points_update_vectors => .{ .service = "qdrant.Points", .method = "UpdateVectors" },
            .points_delete_vectors => .{ .service = "qdrant.Points", .method = "DeleteVectors" },
            .points_upsert => .{ .service = "qdrant.Points", .method = "Upsert" },
            .points_query_batch => .{ .service = "qdrant.Points", .method = "QueryBatch" },
            .points_scroll => .{ .service = "qdrant.Points", .method = "Scroll" },
            .points_delete => .{ .service = "qdrant.Points", .method = "Delete" },
            .points_count => .{ .service = "qdrant.Points", .method = "Count" },
            .points_facet => .{ .service = "qdrant.Points", .method = "Facet" },
            .points_get => .{ .service = "qdrant.Points", .method = "Get" },
            .points_overwrite_payload => .{ .service = "qdrant.Points", .method = "OverwritePayload" },
            .points_delete_payload => .{ .service = "qdrant.Points", .method = "DeletePayload" },
            .points_clear_payload => .{ .service = "qdrant.Points", .method = "ClearPayload" },
            .points_delete_field_index => .{ .service = "qdrant.Points", .method = "DeleteFieldIndex" },
            .points_create_vector_name => .{ .service = "qdrant.Points", .method = "CreateVectorName" },
            .points_delete_vector_name => .{ .service = "qdrant.Points", .method = "DeleteVectorName" },
            .points_update_batch => .{ .service = "qdrant.Points", .method = "UpdateBatch" },
            .points_set_payload => .{ .service = "qdrant.Points", .method = "SetPayload" },
            .points_create_field_index => .{ .service = "qdrant.Points", .method = "CreateFieldIndex" },
            .points_search => .{ .service = "qdrant.Points", .method = "Search" },
            .points_search_batch => .{ .service = "qdrant.Points", .method = "SearchBatch" },
            .points_query => .{ .service = "qdrant.Points", .method = "Query" },
            .points_query_groups => .{ .service = "qdrant.Points", .method = "QueryGroups" },
            // Not a path; it is what `parse` returns when none matched.
            .unknown => null,
        };
    }

    /// `service/method` to member, built from `method` so the two cannot
    /// disagree.
    const by_path = blk: {
        const all = std.enums.values(Rpc);
        var kvs: [all.len - 1]struct { []const u8, Rpc } = undefined;
        var n: usize = 0;
        for (all) |rpc| if (rpc.method()) |m| {
            kvs[n] = .{ m.service ++ "/" ++ m.method, rpc };
            n += 1;
        };
        break :blk std.StaticStringMap(Rpc).initComptime(kvs[0..n].*);
    };

    pub fn parse(p: grpc.Path) Rpc {
        var buf: [by_path.max_len]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}/{s}", .{ p.service, p.method }) catch return .unknown;
        return by_path.get(key) orelse .unknown;
    }

    test "every path parses to its member, anything else to unknown" {
        for (std.enums.values(Rpc)) |rpc| if (rpc.method()) |m| {
            try std.testing.expectEqual(rpc, parse(.{ .service = m.service, .method = m.method }));
        };
        try std.testing.expectEqual(Rpc.unknown, parse(.{ .service = "qdrant.Points", .method = "Nope" }));
        try std.testing.expectEqual(Rpc.unknown, parse(.{ .service = &@as([200]u8, @splat('x')), .method = "Upsert" }));
    }

    pub fn disposition(self: Rpc) Disposition {
        return switch (self) {
            .health_check,
            .collections_create,
            .collections_delete,
            .collections_exists,
            .collections_get,
            .points_upsert,
            .points_delete_vectors,
            .points_update_vectors,
            .points_query_batch,
            .points_query,
            .points_query_groups,
            .points_get,
            .points_count,
            .points_facet,
            .points_scroll,
            .points_overwrite_payload,
            .points_delete_payload,
            .points_clear_payload,
            .points_delete_field_index,
            .points_update_batch,
            .points_create_vector_name,
            .points_delete_vector_name,
            .collections_list,
            .collections_update,
            .points_set_payload,
            .points_delete,
            .points_create_field_index,
            => .implemented,

            .points_search,
            .points_search_batch,
            => .legacy_alias,

            .unknown => .unlisted,
        };
    }
};

/// §12: UNIMPLEMENTED "with a message naming the RPC".
///
/// The message is written into the response buffer so it names the *actual*
/// path rather than a generic string, §2 wants failures legible, and
/// "unimplemented" with no subject sends the reader back to the client's source
/// to work out which call it was.
fn unimplementedRpc(
    req: *const server.Request,
    path: grpc.Path,
    out: *server.ResponseBuf,
) server.Completion {
    const where = switch (Rpc.parse(path).disposition()) {
        .legacy_alias => "a legacy alias of /qdrant.Points/QueryBatch, which bfb uses (spec §2); deferred",
        .unlisted, .implemented => "see spec §1 non-goals",
    };

    const buf = out.available();
    const msg_text = std.mem.print(
        buf,
        "/{s}/{s} is not implemented by strawmann ({s})",
        .{ path.service, path.method, where },
    ) catch {
        // A buffer too small for the message is not a reason to lose the
        // status; degrade to the generic text rather than to a 500.
        return err(req, .unimplemented, "RPC not implemented by strawmann");
    };
    return err(req, .unimplemented, msg_text);
}

// =========================================================================
// qdrant.Qdrant/HealthCheck
// =========================================================================

/// §2: "**HealthCheck is on the critical path of every connection.**
/// `qdrant-client` builds a client, calls `HealthCheck`, and compares the
/// returned `version` string against its own major/minor. A mismatch is a
/// warning, not an error, but a *failure* to answer is fatal."
fn healthCheck(req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    var w = wire.Writer.init(out.available());
    const reply = msg.HealthCheckReply{
        .title = "strawmann",
        // A build-time knob (§2: "make the version string a config knob so the
        // compatibility check can be silenced for any client version").
        .version = build_options.qdrant_version,
    };
    reply.encode(&w) catch return err(req, .internal, "response buffer overflow");

    var c = ok(req, out.commit(w.pos));
    // `HealthCheckReply` is the one response with no `time` field, its field 2
    // is `version`. Appending a timing here would corrupt the very string
    // `qdrant-client` parses to decide whether it can talk to us at all.
    c.result.success.time_field = null;
    return c;
}

test "a request starts with no decode detail left by an earlier one on the worker" {
    const testing = std.testing;
    var e = engine.Engine.init(testing.allocator);
    defer e.deinit();
    _ = try e.createOrFind("c", .{ .dim = 4, .metric = .dot, .capacity = 8 }, .{});
    var ctx = Context{ .engine = &e, .workspace = try engine.Workspace.init(testing.allocator, 4) };
    defer ctx.workspace.deinit(testing.allocator);

    // UpsertPoints{collection_name: "c", points: [PointStruct{}]}: a point
    // with no id, refused with no detail of its own.
    var body: [64]u8 = undefined;
    var w = wire.Writer.init(body[grpc.prefix_len..]);
    try w.writeStringField(1, "c");
    try w.tag(3, .length_delimited);
    try w.varint(0);
    grpc.writePrefix(body[0..grpc.prefix_len], @intCast(w.pos));

    var conn: server.Connection = .{};
    const req = server.Request{ .conn = &conn, .stream_idx = 0, .stream_id = 1, .path = "/qdrant.Points/Upsert", .body = body[0 .. grpc.prefix_len + w.pos] };
    var arena: [256]u8 = undefined;
    var out = server.ResponseBuf{ .buf = &arena };

    // What an earlier speculative decode on this worker left behind.
    proto.decode_error.invalid_detail = "a stale detail";
    const c = handle(@ptrCast(&ctx), &req, &out);
    try testing.expectEqual(grpc.Status.invalid_argument, c.result.failure.status);
    try testing.expectEqualStrings("missing or invalid field", c.result.failure.message);
}
