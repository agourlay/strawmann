//! `qdrant.Points/QueryBatch`: the gathered exact pass and the fanned-out
//! `BatchJob`. Split out of `handlers.zig`.

const std = @import("std");
const proto = @import("../proto/proto.zig");
const net = @import("../net/net.zig");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const limits = @import("limits.zig");
const dense_search = @import("dense_search.zig");
const wire = proto.wire;
const msg = proto.messages;
const grpc = net.grpc;
const server = net.server;
const engine_mod = @import("engine.zig");
const reply_mod = @import("reply.zig");
const Engine = engine_mod.Engine;
const Workspace = engine_mod.Workspace;
const Context = engine_mod.Context;
const plan_mod = @import("plan.zig");
const fullScanPreferred = plan_mod.fullScanPreferred;
const QueryFailure = reply_mod.QueryFailure;
const err = reply_mod.err;
const notFound = reply_mod.notFound;
const decodeErr = reply_mod.decodeErr;
const workspace_mod = @import("workspace.zig");
const search_mod = @import("search.zig");
const encodeOne = @import("query_response.zig").encodeOne;
const isOrderQuery = @import("order.zig").isOrderQuery;
const max_limit_text = workspace_mod.max_limit_text;
const orderValuesOf = @import("order.zig").orderValuesOf;
const pageWant = workspace_mod.pageWant;
const searchOne = search_mod.searchOne;
const strictRefusal = search_mod.strictRefusal;

// =========================================================================
// qdrant.Points/QueryBatch
// =========================================================================

/// §2: "**`bfb` searches via `QueryBatch`, not `Search`.**"
///
/// Each query is answered by `searchOne`: the graph, the quantized two-stage
/// path, or an exact scan (`exact: true`, or a collection under
/// `full_scan_threshold`). An all-exact batch is gathered into one pass
/// (`runGatheredExact`); any other batch of several is fanned out over the
/// workers when the engine's batch fan-out is on, else answered in order.
pub fn queryBatch(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const qb = msg.QueryBatchPoints.decode(&r) catch |e| return decodeErr(req, e);

    if (reply_mod.queryExpired(req, qb.timeout)) |failure| return failure;
    const held = ctx.engine.acquire(qb.collection_name) orelse return notFound(req);
    const coll = held.coll;
    if (coll.config.strict_enabled == true) {
        var it = qb.queryIterator();
        var count: usize = 0;
        var cost: usize = 0;
        while (it.next() catch |e| {
            held.release();
            return decodeErr(req, e);
        }) |q| {
            if (strictRefusal(coll, q)) |f| {
                held.release();
                return err(req, f.status, f.message);
            }
            count += 1;
            cost += @import("example_inputs.zig").queryCost(coll, q);
        }
        if (limits.exceeds(coll.config.limits.search_max_batchsize, count) or limits.exceeds(coll.config.limits.max_timeout, qb.timeout orelse 0)) {
            held.release();
            return err(req, .invalid_argument, "strict batch limit exceeded");
        }
        if (!limits.rate(coll, false, cost)) {
            held.release();
            return err(req, .resource_exhausted, "read rate limit exceeded");
        }
    }

    // Sized to the collection's preallocated capacity (§3), so it is allocated
    // once per worker and never on the query path thereafter.
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch {
        held.release();
        return err(req, .internal, "workspace allocation failed");
    };

    // Gather before fanning out. For an *exact* batch the two go in opposite
    // directions: fanning K exact queries across workers costs K passes over
    // the same arena, and W9's own numbers say the engine ahead is the one that
    // reads less (findings 45). `runGatheredExact` reads each row once and
    // scores all K against it. It answers only the narrow case it is certain
    // about, all-exact and unfiltered, and returns null for anything else, so
    // the fan-out and the sequential path below are untouched.
    if (runGatheredExact(ctx, req, qb, coll, out, held)) |done| return done;

    // Fan out when there is more than one query and room to hold the
    // results; otherwise the plain sequential path below.
    // A fan-out job records a single refusal for the entire batch.
    // Encode individual errors in order on the sequential path.
    if (qb.on_error == .fail_batch and ctx.engine.batch_fanout) {
        if (BatchJob.plan(req, qb)) |job| return runBatchJob(ctx, req, job, held);
    }
    defer held.release();

    var w = wire.Writer.init(out.available());
    var resp = msg.QueryBatchResponseWriter.init(&w);

    var it = qb.queryIterator();
    while (it.next() catch |e| return decodeErr(req, e)) |q| {
        const want = pageWant(q.limit, q.offset) orelse
            return err(req, .invalid_argument, "limit + offset exceeds this server's maximum of " ++ max_limit_text);
        const results = switch (searchOne(ctx, req, deadline(q, qb), coll, q, want)) {
            .ok => |hits| hits,
            .refused => |f| {
                if (qb.on_error == .fail_batch or f.per_query == null) return err(req, f.status, f.message);
                writeQueryError(&resp, f) catch return err(req, .resource_exhausted, "batch error exceeds response buffer");
                continue;
            },
        };
        if (reply_mod.queryExpired(req, q.timeout)) |failure| return failure;
        if (encodeOne(coll, q, results, orderValuesOf(ctx, q, results), &w, &resp)) |f| return err(req, f.status, f.message);
    }

    // `time` is filled in by the I/O thread from the measured elapsed time
    // (§2: "measured honestly at the RPC boundary"), so the handler writes
    // nothing here. See `finishCompletion` in server.zig.
    return reply_mod.queryResult(req, out.commit(w.pos), qb.timeout);
}

/// The earlier of the query's timeout and the batch's.
fn deadline(q: msg.QueryPoints, qb: msg.QueryBatchPoints) ?u64 {
    const own = q.timeout orelse return qb.timeout;
    return @min(own, qb.timeout orelse own);
}

/// BatchResult.error = 2, QueryBatchError { code = 1, message = 2, point_id = 3 }.
fn writeQueryError(resp: *msg.QueryBatchResponseWriter, failure: QueryFailure) wire.Writer.Error!void {
    const batch = try resp.beginBatch();
    const w = resp.w;
    const detail = try w.beginNested(2, 2);
    switch (failure.per_query.?) {
        .not_found => {
            try w.writeVarintField(1, 2);
            try w.writeStringField(2, failure.message);
        },
        .bad_request => {
            try w.writeVarintField(1, 3);
            try w.writeStringField(2, failure.message);
        },
        .point_not_found => |external| {
            var uuid: [36]u8 = undefined;
            const id = @import("points.zig").toPointId(external, &uuid);
            var buf: [80]u8 = undefined;
            const message = switch (id) {
                .num => |n| std.fmt.bufPrint(&buf, "No point with id {d} found", .{n}),
                .uuid => |s| std.fmt.bufPrint(&buf, "No point with id {s} found", .{s}),
            } catch return error.BufferTooSmall;
            try w.writeVarintField(1, 1);
            try w.writeStringField(2, message);
            const pid = try w.beginNested(3, 1);
            try id.encode(w);
            try w.endNested(pid);
        },
    }
    try w.endNested(detail);
    try resp.endBatch(batch);
}

/// Answer an all-exact, unfiltered `QueryBatch` in one pass of the arena.
///
/// `null` when this batch is not that shape, which leaves every existing path
/// exactly as it was: more queries than `max_gather`, any query that is not
/// exact, any filter, any `offset`/`limit` past the page bound, any of the
/// options `searchOne` refuses by name. The narrowness is the point, since the
/// win is only available where the whole batch scans the same rows.
///
/// Correctness is `collection.bruteForceRangeMulti`'s: the differential test
/// there asserts K gathered queries return the same ids and the same scores as
/// K sequential ones, tombstones and filters included.
fn runGatheredExact(
    ctx: *Context,
    req: *const server.Request,
    qb: msg.QueryBatchPoints,
    coll: *core.Collection,
    out: *server.ResponseBuf,
    held: Engine.Handle,
) ?server.Completion {
    // Only where a scan is what every query would do anyway. `fullScanPreferred`
    // is the other route into the exact path and is a property of the
    // collection, so it applies to the whole batch or to none of it.
    if (coll.config.strict_enabled == true or !coll.config.has_dense or coll.config.dense_name.len != 0 or coll.optional_dense.load(.acquire)) return null;
    const scan_all = fullScanPreferred(coll);

    var n: usize = 0;
    var it = qb.queryIterator();
    while (it.next() catch return null) |q| {
        if (n == core.collection.max_gather) return null;
        if (!(q.params.exact or scan_all)) return null;
        // Anything with a filter, a refused option or a page past the bound
        // goes the ordinary way rather than being half-handled here.
        if (q.filter() catch return null) |_| return null;
        if (q.params.indexed_only or q.params.idf_corpus != null or q.with_vectors != .none) return null;
        if (q.using) |name| if (name.len > 0) return null;
        if (q.prefetch_len > 0 or q.lookup != null) return null;
        if (coll.exceedsQueryLimit(q.limit)) return null;
        const want = pageWant(q.limit, q.offset) orelse return null;
        if (want == 0 or want > Workspace.max_limit) return null;
        const query = q.query orelse return null;
        const dense = switch (query) {
            .nearest => |near| switch (near) {
                .dense => |d| d,
                .none, .id, .sparse, .multi => return null,
            },
            .examples, .text, .fusion, .mmr, .formula, .sample, .order_by => return null,
        };
        if (dense.dim() != coll.config.dim) return null;
        n += 1;
    }
    if (n < 2) return null; // one query is not a gather
    if (@import("builtin").is_test) _ = batches_gathered.fetchAdd(1, .monotonic);

    ctx.workspace.ensureGather(ctx.engine.alloc, coll) catch {
        held.release();
        return err(req, .internal, "workspace allocation failed");
    };

    // Decode and preprocess each query into its own slot, by the same funnel
    // `searchOne` uses: per datatype, not per metric.
    const dim = coll.config.dim;
    var queries: [core.collection.max_gather][]const f32 = undefined;
    var tops: [core.collection.max_gather]index.TopK = undefined;
    var top_ptrs: [core.collection.max_gather]*index.TopK = undefined;
    var wants: [core.collection.max_gather]usize = undefined;
    var i: usize = 0;
    it = qb.queryIterator();
    while (it.next() catch return null) |q| {
        const raw = ctx.workspace.gather_queries[i * dim ..][0..dim];
        const dense = q.query.?.nearest.dense;
        if (dense_search.prepareDense(coll, dense, raw)) |failure| {
            held.release();
            return err(req, failure.status, failure.message);
        }
        queries[i] = raw;
        wants[i] = pageWant(q.limit, q.offset).?;
        tops[i] = index.TopK.init(ctx.workspace.gather_results[i * Workspace.max_limit ..][0..wants[i]], wants[i]);
        top_ptrs[i] = &tops[i];
        i += 1;
    }

    // One pass, under one guard: the arena must not be replaced mid-scan, and
    // taking the guard once is also what makes this cheaper than K searches.
    {
        const guard = core.collection.SearchGuard.begin(coll);
        defer guard.end();
        core.collection.bruteForceRangeMulti(coll, queries[0..n], 0, @intCast(coll.id_space.count()), null, ctx.workspace.gather_probe, top_ptrs[0..n]);
    }
    defer held.release();

    var w = wire.Writer.init(out.available());
    var resp = msg.QueryBatchResponseWriter.init(&w);
    i = 0;
    it = qb.queryIterator();
    while (it.next() catch |e| return decodeErr(req, e)) |q| {
        if (reply_mod.queryExpired(req, q.timeout)) |failure| return failure;
        if (encodeOne(coll, q, tops[i].finish(), &.{}, &w, &resp)) |f| return err(req, f.status, f.message);
        i += 1;
    }
    return reply_mod.queryResult(req, out.commit(w.pos), qb.timeout);
}

/// A `QueryBatch` fanned out across the worker pool.
///
/// One request, one worker was the rule, and for a batch of n queries that
/// is n searches in a row on one core while the other workers idle: the
/// conformance binary's single client sending `QueryBatch` of 32 measured
/// Qdrant faster at every `ef` on a run where bfb, one query per request,
/// measured strawmann at 1.5-1.9x, because Qdrant fans a batch out and this
/// engine did not (`docs/comparison-sift1m.md`). So the worker that
/// dequeues a batch decodes it once, submits every query but the first back
/// onto the same queue as a sub-request (`Request.job`), runs the first
/// itself, and returns a *detached* completion; each sub-request searches
/// on whichever worker dequeued it, into that worker's own scratch, and
/// copies its ranked candidates into this job; the worker that finishes the
/// last query encodes the response in wire order and completes the stream
/// (`server.completeDetached`).
///
/// The job and every query's candidates live in the spare bytes of the
/// stream's request buffer after the body (`server.requestSpare`): free
/// until the stream completes, and the only place §6.3's no-allocation rule
/// leaves for state that outlives the dispatching call. A batch whose
/// candidates would not fit there, or a batch of one, takes the sequential
/// path; nothing is refused for lack of room.
///
/// Semantics are unchanged: results per query are what `searchOne` returns
/// on any worker, the first refusal fails the whole batch as Qdrant's does,
/// `time` still runs from arrival to the last query's end, and the
/// collection handle is held until the finisher releases it.
const BatchJob = struct {
    /// Above this the batch runs sequentially. Qdrant's own clients send
    /// batches of tens to a few hundred; the bound keeps the header a
    /// fixed size rather than a second allocation.
    pub const max_queries = 1024;

    const Slot = struct {
        off: u32,
        want: u32,
        /// Candidates written, valid once the query's worker has finished.
        len: u32 = 0,
    };

    remaining: std.atomic.Value(u32),
    /// The first refusal wins, in two words rather than one.
    ///
    /// `claimed` decides the winner, `failure` is the detail, and `failed` is
    /// what advertises that the detail is there: written in that order, so a
    /// thread that sees `failed` set can read `failure`. One word doing both
    /// jobs cannot have that property, because the winner is only known after
    /// the exchange that sets the flag, so the detail necessarily landed
    /// after it. That was safe only by way of `remaining`: the writer's store
    /// is ordered before its own decrement and `finishBatchJob` reads after
    /// the last one. `runBatchSub` already loads the flag on its own, so the
    /// property the field comment claimed is the one it should have.
    claimed: std.atomic.Value(bool),
    failed: std.atomic.Value(bool),
    failure: QueryFailure,
    /// `failure.message`'s bytes. The refusal may be built in the refusing
    /// worker's thread-local scratch, and `finishBatchJob` runs later, often
    /// on another worker, by when that scratch may hold its next request's.
    failure_text: [grpc.max_message]u8,
    n: u32,
    /// The dispatching worker's handle on the collection, held for the
    /// job's lifetime so no sub-request can find it dropped; the finisher
    /// releases it after completing the stream.
    held: Engine.Handle,
    slots: [max_queries]Slot,
    candidates: []index.Candidate,

    /// Lay a job out in the request's spare bytes, or null when the batch
    /// is a single query or the candidates would not fit. `pageWant`
    /// refusals are left to the sequential path so the message is the same.
    fn plan(req: *const server.Request, qb: msg.QueryBatchPoints) ?*BatchJob {
        const spare = server.requestSpare(req);
        if (spare.len < @sizeOf(BatchJob)) return null;
        const job: *BatchJob = @ptrCast(@alignCast(spare.ptr));
        const cand_bytes = spare[@sizeOf(BatchJob)..];
        const cands: []index.Candidate = @alignCast(std.mem.bytesAsSlice(index.Candidate, cand_bytes[0 .. cand_bytes.len - cand_bytes.len % @sizeOf(index.Candidate)]));

        var it = qb.queryIterator();
        var n: u32 = 0;
        var off: usize = 0;
        while (it.next() catch return null) |q| {
            if (n == max_queries) return null;
            // Its order values live in the searching worker's workspace,
            // which `finishBatchJob` cannot read: sequential.
            if (isOrderQuery(q)) return null;
            const want = pageWant(q.limit, q.offset) orelse return null;
            if (off + want > cands.len) return null;
            job.slots[n] = .{ .off = @intCast(off), .want = @intCast(want) };
            off += want;
            n += 1;
        }
        if (n < 2) return null;
        job.n = n;
        job.remaining = std.atomic.Value(u32).init(n);
        job.claimed = std.atomic.Value(bool).init(false);
        job.failed = std.atomic.Value(bool).init(false);
        job.candidates = cands[0..off];
        return job;
    }

    fn fail(self: *BatchJob, f: QueryFailure) void {
        // First writer wins; later refusals are dropped, as they are on the
        // sequential path where the first one returns.
        if (self.claimed.cmpxchgStrong(false, true, .acq_rel, .acquire) != null) return;
        const n = @min(f.message.len, self.failure_text.len);
        @memcpy(self.failure_text[0..n], f.message[0..n]);
        self.failure = .{ .status = f.status, .message = self.failure_text[0..n] };
        // Release, and after the detail: whoever acquires this flag may read
        // `failure`.
        self.failed.store(true, .release);
    }
};

/// Batches that were fanned out (not those that took the sequential path).
/// A test reads it to prove the parallel path ran; nothing else does.
pub var batches_fanned_out: std.atomic.Value(u64) = .init(0);
/// Batches answered by `runGatheredExact`. A test reads it to prove the
/// gathered path ran; nothing else does.
pub var batches_gathered: std.atomic.Value(u64) = .init(0);
/// The dispatching worker: submit queries 1..n-1, run query 0, detach.
fn runBatchJob(ctx: *Context, req: *const server.Request, job: *BatchJob, held: Engine.Handle) server.Completion {
    // The handle outlives this call; the finisher releases it. Kept in the
    // job so the sub-requests need nothing but the job pointer.
    job.held = held;
    if (@import("builtin").is_test) _ = batches_fanned_out.fetchAdd(1, .monotonic);
    var i: u32 = 1;
    while (i < job.n) : (i += 1) {
        var sub = req.*;
        sub.job = @ptrCast(job);
        sub.sub = i;
        // A full or closed queue does not fail the batch: the piece runs
        // here instead, which is what the sequential path would have done.
        if (!server.submitSub(req, sub)) runBatchSub(ctx, &sub);
    }
    var mine = req.*;
    mine.job = @ptrCast(job);
    mine.sub = 0;
    runBatchSub(ctx, &mine);
    return .{ .conn = req.conn, .stream_idx = req.stream_idx, .stream_id = req.stream_id, .result = .detached };
}

/// One query of a fanned-out batch, on whichever worker dequeued it.
pub fn runBatchSub(ctx: *Context, req: *const server.Request) void {
    const job: *BatchJob = @ptrCast(@alignCast(req.job.?));
    const i = req.sub;
    const slot = &job.slots[i];

    // Everything before the search that could fail is a decode of bytes
    // already validated by `plan`, so these `catch`es name a state that
    // cannot occur; they fail the batch loudly rather than assert, since a
    // wrong answer on the wire is what §1 forbids.
    blk: {
        if (job.failed.load(.acquire)) break :blk; // someone already refused; skip the work
        const body = grpc.decodeMessage(req.body) catch {
            job.fail(.{ .status = .invalid_argument, .message = "malformed gRPC message frame" });
            break :blk;
        };
        var r = wire.Reader.init(body);
        const qb = msg.QueryBatchPoints.decode(&r) catch {
            job.fail(.{ .status = .invalid_argument, .message = "malformed protobuf" });
            break :blk;
        };
        const coll = job.held.coll;
        ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch {
            job.fail(.{ .status = .internal, .message = "workspace allocation failed" });
            break :blk;
        };
        var it = qb.queryIterator();
        it.skip(i) catch {
            job.fail(.{ .status = .invalid_argument, .message = "malformed protobuf" });
            break :blk;
        };
        const q = (it.next() catch null) orelse {
            job.fail(.{ .status = .invalid_argument, .message = "malformed protobuf" });
            break :blk;
        };
        const results = switch (searchOne(ctx, req, deadline(q, qb), coll, q, slot.want)) {
            .ok => |hits| hits,
            .refused => |f| {
                job.fail(f);
                break :blk;
            },
        };
        std.debug.assert(results.len <= slot.want);
        @memcpy(job.candidates[slot.off..][0..results.len], results);
        slot.len = @intCast(results.len);
    }

    // The last worker out finishes the stream. `acq_rel`: this worker's
    // slot write happens-before the finisher's read, and the finisher sees
    // every other worker's slot too.
    if (job.remaining.fetchSub(1, .acq_rel) == 1) finishBatchJob(req, job);
}

/// Encode every query's candidates in wire order and complete the stream.
fn finishBatchJob(req: *const server.Request, job: *BatchJob) void {
    var parent = req.*;
    parent.job = null;
    parent.sub = 0;
    var rb = server.responseArena(&parent);

    const completion: server.Completion = blk: {
        if (job.failed.load(.acquire)) break :blk err(&parent, job.failure.status, job.failure.message);
        const body = grpc.decodeMessage(parent.body) catch break :blk err(&parent, .invalid_argument, "malformed gRPC message frame");
        var r = wire.Reader.init(body);
        const qb = msg.QueryBatchPoints.decode(&r) catch break :blk err(&parent, .invalid_argument, "malformed protobuf");
        const coll = job.held.coll;

        var w = wire.Writer.init(rb.available());
        var resp = msg.QueryBatchResponseWriter.init(&w);
        var it = qb.queryIterator();
        var i: u32 = 0;
        while (it.next() catch null) |q| : (i += 1) {
            std.debug.assert(i < job.n);
            const slot = job.slots[i];
            const results = job.candidates[slot.off..][0..slot.len];
            if (reply_mod.queryExpired(&parent, q.timeout)) |failure| break :blk failure;
            if (encodeOne(coll, q, results, &.{}, &w, &resp)) |f| break :blk err(&parent, f.status, f.message);
        }
        break :blk reply_mod.queryResult(&parent, rb.commit(w.pos), qb.timeout);
    };
    // The dispatching worker's handle, held for the job's lifetime so the
    // collection could not be dropped under a sub-request. Copied out before
    // the completion is handed off: the job lives in the stream's request
    // buffer, which the I/O thread may drain and reuse for the next request
    // the moment it has the completion. Released after, so the collection
    // outlives the encode above.
    const held = job.held;
    server.completeDetached(&parent, &rb, completion);
    held.release();
}

test "a fanned-out batch keeps its refusal's text, not the refusing worker's scratch" {
    var job: BatchJob = undefined;
    job.claimed = .init(false);
    job.failed = .init(false);
    var scratch = "Invalid json path: 'a['".*;
    job.fail(.{ .status = .invalid_argument, .message = &scratch });
    // The refusing worker moves on to its next request before the last
    // sub-query's worker finishes the stream.
    @memset(&scratch, 'x');
    try std.testing.expectEqualStrings("Invalid json path: 'a['", job.failure.message);
}
