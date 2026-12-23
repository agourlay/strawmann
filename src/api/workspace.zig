//! Per-worker scratch, so the query path allocates nothing (§6.3).

const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const msg = @import("../proto/messages.zig");
const sysinfo = @import("../sysinfo.zig");
const text_mod = @import("../text/text.zig");

/// Per-worker scratch, so the query path allocates nothing (§6.3).
pub const Workspace = struct {
    /// Preprocessed query vector (cosine normalisation target).
    query: []f32,
    /// Result heap storage, sized to the largest `limit + offset` we accept.
    results: []index.Candidate,
    /// One `Scroll` page. Preallocated per §6.3 like everything else on the
    /// request path, and it bounds the client's `limit`.
    scroll_ids: []core.ExternalId,
    /// §6.3: "Per-worker preallocated: visited set, candidate heap, result
    /// heap, rescore buffer, distance scratch." Owned per worker so no two
    /// concurrent queries share a visited set.
    hnsw: ?*index.hnsw.Index.Scratch = null,
    hnsw_owned: ?index.hnsw.Index.Scratch = null,
    /// §6.7's two-stage search scratch: the encoded query and the candidate
    /// and rescore buffers.
    qscratch: ?core.quantized.QueryScratch = null,
    /// What the scratch above is currently sized for, so a larger collection
    /// grows it instead of overrunning it.
    hnsw_capacity: usize = 0,
    quant_dim: usize = 0,
    /// One bit per point: the set a payload filter admits, built per query
    /// by `payload.select` from the index (§6.3: preallocated, sized
    /// with the HNSW scratch to the largest collection this worker served).
    /// Three words per 64 points: the second third is `select`'s scratch, the
    /// last `dead_bits`.
    filter_bits: []u64 = &.{},
    /// The rows that were deleted when a filter's preparation began, a part
    /// of `filter_bits`' allocation.
    dead_bits: []u64 = &.{},
    /// A decoded sparse vector (upsert or query), `max_sparse_nnz` long, and
    /// the sparse search's per-point scores.
    sparse_indices: []u32 = &.{},
    sparse_values: []f32 = &.{},
    sparse_scratch: ?core.sparse.Space.Scratch = null,
    /// `ensureFusion`'s buffer.
    fusion: [msg.QueryPoints.max_depth][]index.Candidate = @splat(&.{}),
    /// `ensureMmr`'s buffer.
    mmr: []index.Candidate = &.{},
    /// A decoded multivector (upsert or query), `max_multi_floats` long.
    multi: []f32 = &.{},
    /// `ensureGather`'s buffers, and what they are currently sized for.
    gather_queries: []f32 = &.{},
    gather_results: []index.Candidate = &.{},
    /// Aligned in its type, or `free` passes alignment 1 and the allocator
    /// refuses it (a mismatch the SafeAllocator panics on).
    gather_probe: []align(core.collection.Probe.buffer_align) u8 = &.{},
    gather_dim: usize = 0,
    gather_stride: usize = 0,
    /// The text query's scoring scratch, created on a worker's first text
    /// query and grown with the collections it serves (`ensureText`).
    text_scratch: ?text_mod.index.SearchScratch = null,
    /// `ensureSample`'s picks, its seen table (`core.scroll.sampleRandom`)
    /// and the generator behind both.
    sample_out: []u32 = &.{},
    sample_seen: []u32 = &.{},
    sample_seed: ?u64 = null,
    sample_prng: std.Random.DefaultPrng = .init(0),
    /// A `QueryGroups` request's state, and its round filter while it runs,
    /// which every search of the round ANDs in (`requestPredicate`).
    groups: core.groups.Scratch = .{},
    group_run: ?*const core.groups.Run = null,
    /// Borrowed from collectStages while its prefetch queries run.
    prefetch_filter: ?index.hnsw.Index.Filter = null,
    /// An `order_by`'s rows, and the value of each result it answered
    /// (`ensureOrder`), read by `encodeOne` beside `results`.
    order: core.order.Scratch = .{},
    order_values: []core.payload.OrderValue = &.{},

    pub const max_limit = 4096;
    pub const max_ef = 4096;

    pub fn init(alloc: std.mem.Allocator, max_dim: usize) !Workspace {
        const query = try alloc.alloc(f32, max_dim);
        errdefer alloc.free(query);
        const results = try alloc.alloc(index.Candidate, max_limit);
        errdefer alloc.free(results);
        const scroll_ids = try alloc.alloc(core.ExternalId, max_limit);
        return .{ .query = query, .results = results, .scroll_ids = scroll_ids };
    }

    /// Derive an independent stream for each logical worker. Lazy scratch
    /// allocation must not change the seed or consume scheduling decisions.
    pub fn initSeeded(alloc: std.mem.Allocator, max_dim: usize, seed: u64, worker: usize) !Workspace {
        var workspace = try init(alloc, max_dim);
        workspace.sample_seed = seed +% (0x9e3779b97f4a7c15 *% (@as(u64, worker) +% 1));
        return workspace;
    }

    /// Allocate the HNSW scratch once the collection capacity is known.
    ///
    /// Deferred because the visited set is sized to the point count, and that
    /// is a per-collection number the server does not have at worker startup.
    /// Sized to the *largest* collection this worker has served, not the first.
    ///
    /// An early version returned as soon as the scratch existed, which latched
    /// it to whichever collection the worker happened to see first. A worker
    /// that served a 64-dim collection and then a 1536-dim one would slice a
    /// visited set and a code buffer sized for the smaller, a bounds panic in
    /// safe builds and a heap overwrite in ReleaseFast.
    pub fn ensureHnsw(self: *Workspace, alloc: std.mem.Allocator, capacity: usize) !void {
        if (self.hnsw_capacity >= capacity and self.hnsw_owned != null) return;
        const want_cap = @max(capacity, self.hnsw_capacity);
        var fresh = try index.hnsw.Index.Scratch.init(alloc, want_cap, max_ef);
        errdefer fresh.deinit(alloc);
        // Three times the words: the second third is `select`'s scratch for a
        // full-text match of several terms, the last `dead_bits`.
        const words = (want_cap + 63) / 64;
        const bits = try alloc.alloc(u64, 3 * words);
        errdefer alloc.free(bits);
        if (self.hnsw_owned) |*old| old.deinit(alloc);
        if (self.filter_bits.len > 0) alloc.free(self.filter_bits);
        self.filter_bits = bits;
        self.dead_bits = bits[2 * words ..];
        self.hnsw_owned = fresh;
        self.hnsw = &self.hnsw_owned.?;
        self.hnsw_capacity = want_cap;
    }

    /// Scratch for a gathered exact batch: K query vectors, K probe buffers and
    /// K result heaps, so one pass of the arena can answer K queries.
    ///
    /// Lazily sized like `ensureQuant` and for the same reason: a worker that
    /// never serves an all-exact batch never pays for it, and §6.3's
    /// no-allocation rule is about the *query* path, which this is not on once
    /// it has been sized. Freed and regrown only when a larger collection
    /// arrives, so the steady state is one allocation per worker.
    pub fn ensureGather(self: *Workspace, alloc: std.mem.Allocator, coll: *const core.Collection) !void {
        const stride = core.collection.probeScratchStride(coll);
        const k = core.collection.max_gather;
        if (self.gather_dim >= coll.config.dim and self.gather_stride >= stride) return;

        const queries = try alloc.alloc(f32, k * coll.config.dim);
        errdefer alloc.free(queries);
        const results = try alloc.alloc(index.Candidate, k * max_limit);
        errdefer alloc.free(results);
        const probe = try alloc.alignedAlloc(u8, .fromByteUnits(core.collection.Probe.buffer_align), k * stride);

        if (self.gather_queries.len > 0) alloc.free(self.gather_queries);
        if (self.gather_results.len > 0) alloc.free(self.gather_results);
        if (self.gather_probe.len > 0) alloc.free(self.gather_probe);
        self.gather_queries = queries;
        self.gather_results = results;
        self.gather_probe = probe;
        self.gather_dim = coll.config.dim;
        self.gather_stride = stride;
    }

    /// Every prefetch stage's ranking of a fusion query, side by side.
    pub fn ensureFusion(self: *Workspace, alloc: std.mem.Allocator, depth: usize) ![]index.Candidate {
        if (self.fusion[depth].len == 0) self.fusion[depth] = try alloc.alloc(index.Candidate, msg.max_prefetch * max_limit);
        return self.fusion[depth];
    }

    /// MMR's candidates and their best similarities, `2 * max_limit`. Its
    /// own, not `fusion`'s: an MMR prefetch stage runs while the stages
    /// before it sit in `fusion`.
    pub fn ensureMmr(self: *Workspace, alloc: std.mem.Allocator) ![]index.Candidate {
        if (self.mmr.len == 0) self.mmr = try alloc.alloc(index.Candidate, 2 * max_limit);
        return self.mmr;
    }

    /// A random sample's picks, up to `max_limit`, and its seen table, empty
    /// between queries. The generator is seeded once per worker.
    pub fn ensureSample(self: *Workspace, alloc: std.mem.Allocator) !void {
        if (self.sample_out.len > 0) return;
        const picks = try alloc.alloc(u32, max_limit);
        errdefer alloc.free(picks);
        const seen = try alloc.alloc(u32, 2 * max_limit);
        @memset(seen, core.scroll.sample_empty);
        self.sample_out = picks;
        self.sample_seen = seen;
        self.sample_prng = std.Random.DefaultPrng.init(self.sample_seed orelse (sysinfo.monotonicNs() ^ @intFromPtr(self)));
    }

    /// The order value of each of `results`, for an `order_by` query.
    pub fn ensureOrder(self: *Workspace, alloc: std.mem.Allocator) !void {
        if (self.order_values.len == 0) self.order_values = try alloc.alloc(core.payload.OrderValue, max_limit);
    }

    /// The most dimensions one sparse vector may hold here.
    pub const max_sparse_nnz = 1 << 16;

    /// The most floats one multivector may hold here: 1 MiB, 2,048
    /// sub-vectors at d=128.
    pub const max_multi_floats = 1 << 18;

    pub fn ensureMulti(self: *Workspace, alloc: std.mem.Allocator) ![]f32 {
        if (self.multi.len == 0) self.multi = try alloc.alloc(f32, max_multi_floats);
        return self.multi;
    }

    pub fn ensureSparseBuffers(self: *Workspace, alloc: std.mem.Allocator) !void {
        if (self.sparse_indices.len != 0) return;
        const idx = try alloc.alloc(u32, max_sparse_nnz);
        errdefer alloc.free(idx);
        self.sparse_values = try alloc.alloc(f32, max_sparse_nnz);
        self.sparse_indices = idx;
    }

    /// A score per point of a collection of `capacity`, grown as needed.
    pub fn ensureSparseScratch(self: *Workspace, alloc: std.mem.Allocator, capacity: usize) !*core.sparse.Space.Scratch {
        if (self.sparse_scratch) |*sc| {
            if (sc.scores.len >= capacity) return sc;
            sc.deinit(alloc);
            self.sparse_scratch = null;
        }
        self.sparse_scratch = try core.sparse.Space.Scratch.init(alloc, capacity);
        return &self.sparse_scratch.?;
    }

    /// The text query's scratch. Its buffers grow on first use and with
    /// larger collections, so the steady state allocates nothing (§6.3).
    pub fn ensureText(self: *Workspace, alloc: std.mem.Allocator) !*text_mod.index.SearchScratch {
        if (self.text_scratch == null) self.text_scratch = text_mod.index.SearchScratch.init(alloc);
        return &self.text_scratch.?;
    }

    pub fn ensureQuant(self: *Workspace, alloc: std.mem.Allocator, dim: usize) !void {
        if (self.quant_dim >= dim and self.qscratch != null) return;
        const want = @max(dim, self.quant_dim);
        var fresh = try core.quantized.QueryScratch.init(alloc, want, max_limit);
        errdefer fresh.deinit(alloc);
        if (self.qscratch) |*old| old.deinit(alloc);
        self.qscratch = fresh;
        self.quant_dim = want;
    }

    /// The scratch bundle `core` asks for. `Workspace` owns these; this is the
    /// view of them the search path takes, and it exists so the fields are not
    /// unpacked into a nine-argument call.
    pub fn searchScratch(self: *Workspace, alloc: std.mem.Allocator) core.quantized_search.Scratch {
        return .{
            .hnsw = self.hnsw.?,
            .quant = &self.qscratch.?,
            .alloc = alloc,
        };
    }

    pub fn deinit(self: *Workspace, alloc: std.mem.Allocator) void {
        self.groups.deinit(alloc);
        alloc.free(self.query);
        alloc.free(self.results);
        alloc.free(self.scroll_ids);
        if (self.hnsw_owned) |*s| s.deinit(alloc);
        if (self.qscratch) |*s| s.deinit(alloc);
        if (self.filter_bits.len > 0) alloc.free(self.filter_bits);
        if (self.gather_queries.len > 0) alloc.free(self.gather_queries);
        if (self.gather_results.len > 0) alloc.free(self.gather_results);
        if (self.gather_probe.len > 0) alloc.free(self.gather_probe);
        if (self.text_scratch) |*s| s.deinit();
        alloc.free(self.sparse_indices);
        alloc.free(self.sparse_values);
        if (self.sparse_scratch) |*s| s.deinit(alloc);
        for (self.fusion) |buf| alloc.free(buf);
        alloc.free(self.mmr);
        alloc.free(self.multi);
        alloc.free(self.sample_out);
        alloc.free(self.sample_seen);
        self.order.deinit(alloc);
        alloc.free(self.order_values);
    }
};

pub const max_limit_text = std.fmt.comptimePrint("{d}", .{Workspace.max_limit});

/// `limit + offset` for a QueryBatch page, or null when the preallocated
/// result heap (`Workspace.max_limit`) cannot hold it. Both come off the wire
/// as u64 and are added as u64, so `offset = 2^64-1` is refused rather than
/// wrapped.
pub fn pageWant(limit: u64, offset: u64) ?usize {
    const sum = std.math.add(u64, limit, offset) catch return null;
    if (sum > Workspace.max_limit) return null;
    return @intCast(sum);
}

test "pageWant refuses limit + offset over max_limit, and cannot overflow" {
    const m = Workspace.max_limit;
    try std.testing.expectEqual(@as(?usize, 10), pageWant(10, 0));
    try std.testing.expectEqual(@as(?usize, m), pageWant(m, 0));
    try std.testing.expectEqual(@as(?usize, m), pageWant(m - 100, 100));
    try std.testing.expectEqual(@as(?usize, null), pageWant(m + 1, 0));
    try std.testing.expectEqual(@as(?usize, null), pageWant(0, m + 1));
    try std.testing.expectEqual(@as(?usize, null), pageWant(m, 1));
    try std.testing.expectEqual(@as(?usize, null), pageWant(1, std.math.maxInt(u64)));
    try std.testing.expectEqual(@as(?usize, null), pageWant(std.math.maxInt(u64), std.math.maxInt(u64)));
}

test "simulation sampling depends only on seed and logical worker" {
    const alloc = std.testing.allocator;
    var a = try Workspace.initSeeded(alloc, 3, 42, 0);
    defer a.deinit(alloc);
    var b = try Workspace.initSeeded(alloc, 3, 42, 0);
    defer b.deinit(alloc);
    var other = try Workspace.initSeeded(alloc, 3, 42, 1);
    defer other.deinit(alloc);
    try a.ensureSample(alloc);
    try other.ensureSample(alloc);
    try b.ensureSample(alloc);
    const first = a.sample_prng.random().int(u64);
    try std.testing.expectEqual(first, b.sample_prng.random().int(u64));
    try std.testing.expect(first != other.sample_prng.random().int(u64));
}
