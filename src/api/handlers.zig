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
const core = @import("../core/core.zig");
const collections = @import("collections.zig");

const wire = proto.wire;
const msg = proto.messages;
const grpc = net.grpc;
const server = net.server;

const engine_mod = @import("engine.zig");
const reply_mod = @import("reply.zig");
pub const Status = reply_mod.Status;
pub const Engine = engine_mod.Engine;
pub const Workspace = engine_mod.Workspace;
pub const Context = engine_mod.Context;
pub const FilteredPlan = engine_mod.FilteredPlan;
pub const QueryFailure = reply_mod.QueryFailure;
pub const err = reply_mod.err;
pub const notFound = reply_mod.notFound;
pub const ok = reply_mod.ok;
pub const decodeErr = reply_mod.decodeErr;
pub const decodeFailure = reply_mod.decodeFailure;

const points_mod = @import("points.zig");
const scroll_mod = @import("scroll.zig");
const search_mod = @import("search.zig");
const batch_mod = @import("batch.zig");
const createFieldIndex = points_mod.createFieldIndex;
const deletePoints = points_mod.deletePoints;
const queryBatch = batch_mod.queryBatch;
const queryGroups = search_mod.queryGroups;
const querySingle = search_mod.querySingle;
const runBatchSub = batch_mod.runBatchSub;
const scroll = scroll_mod.scroll;
const setPayload = points_mod.setPayload;
const upsert = points_mod.upsert;
pub const batches_fanned_out = &batch_mod.batches_fanned_out;
pub const batches_gathered = &batch_mod.batches_gathered;
pub const exact_queries_gathered = &search_mod.exact_queries_gathered;
pub const dbsfNormaliseForTest = search_mod.dbsfNormaliseForTest;

/// Dispatch one request. Runs on a worker thread.
pub fn handle(ctx_ptr: *anyopaque, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    const ctx: *Context = @ptrCast(@alignCast(ctx_ptr));

    // One query of a fanned-out batch, on this worker's scratch. The
    // completion is the job's to make (`BatchJob`); this call returns
    // detached and writes nothing to `out`.
    if (req.job != null) {
        runBatchSub(ctx, req);
        return .{ .conn = req.conn, .stream_idx = req.stream_idx, .stream_id = req.stream_id, .status = .ok, .detached = true };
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
        .points_upsert => upsert(ctx, req, body, out),
        .points_query_batch => queryBatch(ctx, req, body, out),
        .points_query => querySingle(ctx, req, body, out),
        .points_query_groups => queryGroups(ctx, req, body, out),
        .points_scroll => scroll(ctx, req, body, out),
        .points_set_payload => setPayload(ctx, req, body, out),
        .points_delete => deletePoints(ctx, req, body, out),
        .points_create_field_index => createFieldIndex(ctx, req, body, out),

        .collections_list,
        .collections_update,
        .points_get,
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
    points_query_batch,
    /// `QueryPointGroups`: one query's points grouped by a payload key.
    points_query_groups,
    points_scroll,
    /// §2 phase 2, `--set-payload`.
    points_set_payload,
    /// §2 phase 3, "any payload flag without `--skip-field-indices`": the RPC
    /// whose refusal made W12 a row this engine declined.
    points_create_field_index,
    /// By a list of ids; a filter selector is refused by name.
    points_delete,

    // Listed in §2 against a bfb flag, scheduled for a later phase. These are
    // *deferred*, not refused, and the distinction is what the error message
    // has to convey.
    collections_list,
    collections_update,
    points_get,

    // §2: "bfb searches via `QueryBatch`, not `Search`", and its table maps
    // `/qdrant.Points/Query` batched onto `QueryBatch`. These three are the
    // legacy single-query spellings of the same thing, not §1 non-goals; a
    // client that reaches one is told where the implemented endpoint is.
    points_search,
    points_search_batch,
    points_query,

    /// Not on §2's table at all.
    unknown,

    pub const Disposition = enum { implemented, deferred, legacy_alias, unlisted };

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
            .points_upsert => .{ .service = "qdrant.Points", .method = "Upsert" },
            .points_query_batch => .{ .service = "qdrant.Points", .method = "QueryBatch" },
            .points_scroll => .{ .service = "qdrant.Points", .method = "Scroll" },
            .points_delete => .{ .service = "qdrant.Points", .method = "Delete" },
            .points_get => .{ .service = "qdrant.Points", .method = "Get" },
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
            .points_query_batch,
            .points_query,
            .points_query_groups,
            .points_scroll,
            .points_set_payload,
            .points_delete,
            .points_create_field_index,
            => .implemented,

            .collections_list,
            .collections_update,
            .points_get,
            => .deferred,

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
///
/// It also has to point at the right part of the spec. §2's compatibility table
/// lists RPCs bfb reaches that are deferred to a later phase
/// (`Collections/List`, `Collections/Update`, `Points/Get`; the `deferred`
/// members of `Rpc`), and those are *scheduled*, not refused. §1's non-goals
/// are refused outright. Sending a client chasing "§1 non-goals" for a
/// later-phase RPC is a wrong answer that reads like a right one, and W13
/// (scroll) walked straight into it while Scroll was deferred.
fn unimplementedRpc(
    req: *const server.Request,
    path: grpc.Path,
    out: *server.ResponseBuf,
) server.Completion {
    const where = switch (Rpc.parse(path).disposition()) {
        .deferred => "listed in spec §2 as a later phase",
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
    c.wants_time = false;
    return c;
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;

test "engine create, find and drop" {
    var e = Engine.init(testing.allocator);
    defer e.deinit();

    try testing.expectEqual(@as(?*core.Collection, null), e.find("bench"));
    const c = (try e.createOrFind("bench", .{ .dim = 4, .metric = .dot, .capacity = 16 }, .{})).coll;
    try testing.expectEqual(c, e.find("bench").?);
    try testing.expect(e.drop("bench"));
    try testing.expect(!e.drop("bench"));
    try testing.expectEqual(@as(?*core.Collection, null), e.find("bench"));
}

test "dropping a mapped collection removes its arena file" {
    // dbpedia 0927: dropped collections kept their arenas on disk until the
    // harness wiped the directory at the arm's end.
    const linux = std.os.linux;
    const dir = ".zig-cache/tmp";
    _ = linux.mkdir(dir, 0o755); // EEXIST is fine
    var e = Engine.init(testing.allocator);
    defer e.deinit();
    _ = try e.createOrFind("dropme", .{ .dim = 4, .metric = .dot, .capacity = 16, .placement = .cached, .dir = dir }, .{});
    var pbuf: [512]u8 = undefined;
    const path = core.Collection.arenaPath(&pbuf, dir, "dropme").?;
    var z: [513]u8 = undefined;
    @memcpy(z[0..path.len], path);
    z[path.len] = 0;
    const zpath: [*:0]const u8 = @ptrCast(&z);
    try testing.expectEqual(@as(usize, 0), linux.access(zpath, linux.F_OK));
    try testing.expect(e.drop("dropme"));
    try testing.expect(linux.access(zpath, linux.F_OK) != 0);
}

test "creating an existing collection returns the existing one" {
    var e = Engine.init(testing.allocator);
    defer e.deinit();
    const a = (try e.createOrFind("x", .{ .dim = 4, .metric = .dot, .capacity = 8 }, .{})).coll;
    const b = (try e.createOrFind("x", .{ .dim = 8, .metric = .euclid, .capacity = 8 }, .{})).coll;
    try testing.expectEqual(a, b);
    try testing.expectEqual(@as(usize, 4), b.config.dim);
}

test "a collection held by a request is not freed under it" {
    // `Delete` runs on a worker thread like every other RPC, so a drop can
    // overlap a search. Before `acquire`, the drop freed the arena the search
    // was reading; the failure mode is a use-after-free, not a leak, so no
    // allocator check would have caught it.
    var e = Engine.init(testing.allocator);
    defer e.deinit();
    _ = try e.createOrFind("held", .{ .dim = 4, .metric = .dot, .capacity = 8 }, .{});

    const held = e.acquire("held").?;
    try testing.expectEqual(@as(usize, 1), held.coll.users.load(.acquire));

    // While it is held, a lookup by name still finds it, but the collection is
    // pinned: a `drop` would have to wait.
    try testing.expect(e.find("held") != null);

    // The drop unlinks first, so a second acquire cannot appear mid-flight.
    // Release, then drop, which is the ordering a real request produces.
    held.release();
    try testing.expectEqual(@as(usize, 0), held.coll.users.load(.acquire));
    try testing.expect(e.drop("held"));
    try testing.expect(e.find("held") == null);
}

test "drop waits for a request that is already inside" {
    var e = Engine.init(testing.allocator);
    defer e.deinit();
    _ = try e.createOrFind("busy", .{ .dim = 4, .metric = .dot, .capacity = 8 }, .{});

    const held = e.acquire("busy").?;

    // A drop on another thread must not return until the holder releases.
    const T = struct {
        fn run(engine: *Engine, done: *std.atomic.Value(bool)) void {
            _ = engine.drop("busy");
            done.store(true, .release);
        }
    };
    var done = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, T.run, .{ &e, &done });

    // The collection is already unlinked, so no new acquire can find it, and
    // the dropper is spinning on the reference this test still holds.
    var spins: usize = 0;
    while (spins < 1000 and e.find("busy") != null) : (spins += 1) std.Thread.yield() catch {};
    try testing.expect(!done.load(.acquire));

    held.release();
    t.join();
    try testing.expect(done.load(.acquire));
}

test "a drop stops a build still running on the collection" {
    // 0925: the read-back before `bench1`'s drop started a 240 s build of a
    // collection about to be deleted, and the drop waited in `deinit`'s join
    // for all of it.
    const dim = 16;
    const n = 6000;
    var prng = std.Random.DefaultPrng.init(0xd40b);
    const rnd = prng.random();
    var v: [dim]f32 = undefined;

    // What an uninterrupted build of this collection costs, for scale.
    var e = Engine.init(testing.allocator);
    defer e.deinit();
    const full = (try e.createOrFind("full", .{ .dim = dim, .metric = .dot, .capacity = n }, .{})).coll;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.float(f32);
        _ = try full.upsert(.{ .num = i }, &v);
    }
    const t_full = core.collection.monotonicNs();
    try core.collection.buildIndex(full, .parallel, 2);
    const full_ns = core.collection.monotonicNs() - t_full;

    const c = (try e.createOrFind("doomed", .{ .dim = dim, .metric = .dot, .capacity = n }, .{})).coll;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.float(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    e.build_threads = 2;
    e.ensureIndexBuilding(c);
    try testing.expectEqual(core.collection.IndexState.building, c.index_state.load(.acquire));
    const t_drop = core.collection.monotonicNs();
    try testing.expect(e.drop("doomed"));
    const drop_ns = core.collection.monotonicNs() - t_drop;
    // Stopped at its next node, not finished: a quarter of a full build is
    // a generous bound for a check made once per inserted point.
    try testing.expect(drop_ns * 4 < full_ns);
}

test "a poll on a built collection with a tail starts the drainer, and --no-drain does not" {
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 8;
    var prng = std.Random.DefaultPrng.init(0xD4A3);
    const rnd = prng.random();
    var v: [dim]f32 = undefined;
    for ([_]bool{ true, false }) |drain| {
        var e = Engine.init(testing.allocator);
        defer e.deinit();
        e.build_threads = 2;
        e.drain_tail = drain;
        const c = (try e.createOrFind("c", .{ .dim = dim, .metric = .dot, .capacity = 1200 }, .{})).coll;
        for (0..1000) |i| {
            for (&v) |*x| x.* = rnd.float(f32);
            _ = try c.upsert(.{ .num = i }, &v);
        }
        try core.collection.buildIndex(c, .parallel, 2);
        for (1000..1050) |i| {
            for (&v) |*x| x.* = rnd.float(f32);
            _ = try c.upsert(.{ .num = i }, &v);
        }
        core.collection.invalidateIndex(c);
        e.ensureIndexBuilding(c);
        if (drain) {
            // The drainer runs on its own thread: wait for its publish.
            var spins: usize = 0;
            while (c.graph_count.load(.acquire) < 1050) : (spins += 1) {
                if (spins > 10_000) return error.DrainerNeverPublished;
                const ts: std.os.linux.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
                _ = std.os.linux.nanosleep(&ts, null);
            }
        } else {
            try testing.expect(c.drain_thread == null);
            try testing.expectEqual(@as(usize, 1000), c.graph_count.load(.acquire));
        }
        // Either way the collection stays on the graph it has.
        try testing.expectEqual(core.collection.IndexState.ready, c.index_state.load(.acquire));
    }
}

test "--build-prefetch reaches the scorer the engine's build and drainer use, and only with the flag" {
    // An arm whose flag never reached the build would measure nothing.
    const dim = 8;
    var v: [dim]f32 = undefined;
    for ([_]bool{ true, false }) |pf| {
        var e = Engine.init(testing.allocator);
        defer e.deinit();
        e.build_threads = 2;
        e.build_prefetch = pf;
        const c = (try e.createOrFind("c", .{ .dim = dim, .metric = .dot, .capacity = 300 }, .{})).coll;
        for (0..300) |i| {
            for (&v, 0..) |*x, j| x.* = @floatFromInt((i * 7 + j * 13) % 17);
            _ = try c.upsert(.{ .num = i }, &v);
        }
        e.ensureIndexBuilding(c);
        c.build_thread.?.join();
        c.build_thread = null;
        try testing.expectEqual(core.collection.IndexState.ready, c.index_state.load(.acquire));
        try testing.expectEqual(pf, core.collection.scorerFor(c).prefetch != null);
    }
}

test "concurrent creates of one name: exactly one creates, and the loser touches nothing" {
    // `createCollection` used to check for the name outside the registry
    // lock and then call `create`, which returned the existing collection to
    // the loser, who then wrote its own quantization settings over it while
    // answering `result: true`. `createOrFind` decides under the lock.
    var e = Engine.init(testing.allocator);
    defer e.deinit();

    const threads = 8;
    const Racer = struct {
        fn run(engine: *Engine, dim: usize, created: *std.atomic.Value(usize), winner_dim: *std.atomic.Value(usize), start: *std.atomic.Value(bool)) void {
            while (!start.load(.acquire)) std.atomic.spinLoopHint();
            const made = engine.createOrFind("race", .{ .dim = dim, .metric = .dot, .capacity = 8 }, .{}) catch unreachable;
            if (made.created) {
                _ = created.fetchAdd(1, .monotonic);
                winner_dim.store(dim, .release);
            }
        }
    };
    var created = std.atomic.Value(usize).init(0);
    var winner_dim = std.atomic.Value(usize).init(0);
    var start = std.atomic.Value(bool).init(false);
    var handles: [threads]std.Thread = undefined;
    // Each racer asks for a distinct dimension, so whose config survived is
    // observable.
    for (&handles, 0..) |*h, t| h.* = try std.Thread.spawn(.{}, Racer.run, .{ &e, 4 + t, &created, &winner_dim, &start });
    start.store(true, .release);
    for (handles) |h| h.join();

    try testing.expectEqual(@as(usize, 1), created.load(.acquire));
    try testing.expectEqual(@as(usize, 1), e.collections.items.len);
    try testing.expectEqual(winner_dim.load(.acquire), e.find("race").?.config.dim);

    // The quantization settings travel with the create, under the same lock:
    // set by the caller afterwards they were written without a handle, in
    // the window a concurrent Delete could free the collection.
    const made = try e.createOrFind("quant", .{ .dim = 4, .metric = .dot, .capacity = 8 }, .{ .mode = .scalar, .quantile = 0.5 });
    try testing.expect(made.created);
    try testing.expectEqual(@as(@TypeOf(made.coll.quant_mode), .scalar), made.coll.quant_mode);
    try testing.expectEqual(@as(f32, 0.5), made.coll.quant_quantile);
}

test "ensureIndexBuilding under a storm of polls joins every build it spawns" {
    // Two winners of successive `.absent -> .building` exchanges could
    // interleave their join/store of `build_thread` when a build was fast
    // enough to complete between them, leaving one thread handle overwritten
    // (never joined) and the other joined twice. `build_thread_lock` makes
    // "join what is there, spawn, store" one step. This forces the state
    // back to `.absent` from several threads at once, which is the storm the
    // lock has to survive; nothing here should crash, hang, or leave a build
    // running when the engine is torn down.
    var e = Engine.init(testing.allocator);
    defer e.deinit();
    e.build_mode = .serial;
    const coll = (try e.createOrFind("storm", .{ .dim = 4, .metric = .dot, .capacity = 64 }, .{})).coll;
    var v = [_]f32{ 1, 0, 0, 0 };
    for (0..30) |i| _ = try coll.upsert(.{ .num = i }, &v);

    const Poller = struct {
        fn run(engine: *Engine, c: *core.Collection) void {
            for (0..40) |_| {
                c.index_state.store(.absent, .release);
                engine.ensureIndexBuilding(c);
            }
        }
    };
    var handles: [4]std.Thread = undefined;
    for (&handles) |*h| h.* = try std.Thread.spawn(.{}, Poller.run, .{ &e, coll });
    for (handles) |h| h.join();

    // Whatever is still running is the one build the collection knows about;
    // let it finish and confirm the state machine converged.
    if (coll.build_thread) |t| {
        t.join();
        coll.build_thread = null;
    }
    try testing.expect(coll.index_state.load(.acquire) != .building);
    try testing.expect(coll.graph != null);
}
