//! §6.7, quantized storage attached to a collection, and the two-stage
//! search it enables.
//!
//! §6.7: "Rescoring: quantized search produces `limit × oversampling`
//! candidates, rescored with the full-precision (or next-tier) representation.
//! Given §5.3, the rescore stage is often the dominant cost at low `ef`, so
//! measure the **combined** curve of (recall, latency) across
//! `(ef, oversampling, rescore-encoding)` rather than tuning stages
//! independently."
//!
//! That sentence is the design. The search is two stages with three knobs, and
//! all three have to be reachable from the request:
//!
//!   `ef`            , how wide the graph traversal goes      (SearchParams.hnsw_ef)
//!   `oversampling`  , how many candidates survive to rescore (QuantizationSearchParams.oversampling)
//!   rescore encoding, what the second stage scores against   (§5.3's suggestion)
//!
//! §5.3's binary row, "~37 µs + ~36 µs", is what makes this worth the
//! complexity: at that point the rescore stage costs as much as the entire
//! graph traversal, so treating it as a fixed postlude rather than a tuned
//! stage would leave half the latency unexamined.

const std = @import("std");
const dist = @import("../dist/dist.zig");
const quant = @import("../quant/quant.zig");
const heap = @import("../heap.zig");
const parallel = @import("../parallel.zig");
const storage = @import("storage.zig");

pub const Mode = quant.Mode;
pub const Candidate = heap.Candidate;

pub const Error = error{ OutOfMemory, UnevenSplit, Unsupported, CodesNotMapped };

/// Quantized codes for one collection, alongside the fp32 arena.
///
/// The fp32 vectors are *not* discarded: §6.7's rescore stage needs them, and
/// §1's non-goals do not include memory efficiency. Quantization here buys
/// traversal speed by shrinking the *hot* working set, which is §5.4's whole
/// argument, "Quantization's real win is not fewer ALU ops and not even fewer
/// bytes, it is **moving the working set up a level of the memory hierarchy**."
pub const Store = union(enum) {
    none,
    scalar: Scalar,
    binary: Binary,
    product: Product,
    turbo: Turbo,

    /// TurboQuant (`quant.turbo`): the trained model, the codes, and each
    /// row's three scalars in arrays of their own.
    pub const Turbo = struct {
        model: quant.turbo.Model,
        /// `capacity × row_bytes`.
        codes: []u8,
        row_bytes: usize,
        scalars: []quant.turbo.Scalars,
        /// `model.scratchLen()` of encoder scratch for `setRow`, which runs
        /// under the collection's write lock and so never shares it. Allocated
        /// with the store: an allocation per overwrite that could fail left
        /// the row's old codes in place with no error.
        write_scratch: []f64,
        /// The mapping `codes` live in, under a mapped `codes_placement`.
        map: ?*storage.Region = null,

        pub fn row(self: *const Turbo, offset: u32) []const u8 {
            return self.codes[@as(usize, offset) * self.row_bytes ..][0..self.row_bytes];
        }

        /// An overwritten row, encoded against the trained model.
        fn setRow(self: *Turbo, offset: u32, vec: []const f32) void {
            const dst = self.codes[@as(usize, offset) * self.row_bytes ..][0..self.row_bytes];
            self.scalars[offset] = self.model.encode(vec, dst, self.write_scratch);
        }
    };

    pub const Scalar = struct {
        params: quant.scalar.Params,
        /// `capacity × dim` codes.
        codes: []u8,
        /// `capacity` per-row sums (`Σcode`, `Σcode²`) for the symmetric
        /// kernels, written by the same call that writes the row's codes.
        stats: []quant.scalar.RowStats,
        dim: usize,
        map: ?*storage.Region = null,

        pub fn row(self: *const Scalar, offset: u32) []const u8 {
            return self.codes[@as(usize, offset) * self.dim ..][0..self.dim];
        }

        fn setRow(self: *Scalar, offset: u32, vec: []const f32) void {
            const codes = self.codes[@as(usize, offset) * self.dim ..][0..self.dim];
            quant.scalar.encode(self.params, codes, vec);
            self.stats[offset] = quant.scalar.RowStats.of(codes);
        }
    };

    pub const Binary = struct {
        codes: quant.binary.Codes,
        dim: usize,
        encoding: quant.binary.Encoding = .one,
        /// Per-dimension mean and deviation, for every encoding but `.one`:
        /// what an overwritten row and every query are encoded against.
        stats: ?quant.binary.Stats = null,
        map: ?*storage.Region = null,

        fn setRow(self: *Binary, offset: u32, vec: []const f32) void {
            quant.binary.encodeWith(self.encoding, if (self.stats) |*st| st else null, self.codes.row(offset), vec);
        }
    };

    pub const Product = struct {
        codebook: quant.pq.Codebook,
        /// `capacity × m` codes.
        codes: []u8,
        map: ?*storage.Region = null,

        pub fn row(self: *const Product, offset: u32) []const u8 {
            return self.codes[@as(usize, offset) * self.codebook.m ..][0..self.codebook.m];
        }
    };

    /// Re-encode one row in place, for a point overwritten after the store
    /// was built (`Collection.noteOverwrite`).
    ///
    /// The store's parameters (SQ8 bounds, PQ codebook) are not retrained: one
    /// row does not move the quantiles, and retraining would re-encode every
    /// row. Called with the collection's write lock held, on a row the store
    /// covers.
    pub fn encodeRow(self: *Store, offset: u32, vec: []const f32) void {
        switch (self.*) {
            .none => {},
            .scalar => |*s| s.setRow(offset, vec),
            .binary => |*b| b.setRow(offset, vec),
            .turbo => |*t| t.setRow(offset, vec),
            .product => |*p| quant.pq.encode(&p.codebook, p.codes[@as(usize, offset) * p.codebook.m ..][0..p.codebook.m], vec),
        }
    }

    pub fn deinit(self: *Store, alloc: std.mem.Allocator) void {
        switch (self.*) {
            .none => {},
            .scalar => |*s| {
                freeCodes(alloc, u8, s.codes, s.map);
                alloc.free(s.stats);
            },
            .binary => |*b| {
                freeCodes(alloc, u64, b.codes.data, b.map);
                if (b.stats) |*st| st.deinit(alloc);
            },
            .product => |*p| {
                p.codebook.deinit(alloc);
                freeCodes(alloc, u8, p.codes, p.map);
            },
            .turbo => |*t| {
                t.model.deinit(alloc);
                freeCodes(alloc, u8, t.codes, t.map);
                alloc.free(t.scalars);
                alloc.free(t.write_scratch);
            },
        }
        self.* = .none;
    }
};

/// Vector accessor the builder needs, kept abstract so this file does not
/// depend on `Collection` (which depends on this one).
pub const Source = struct {
    ctx: *const anyopaque,
    /// Stored fp32 vector for an offset.
    row: *const fn (ctx: *const anyopaque, offset: u32) []const f32,
    /// The same, widening into the caller's `scratch` (of `dim` f32) when
    /// the store is narrower than fp32, so several threads can read rows at
    /// once. Null means `row` is safe to call from any thread as it is
    /// (fp32 storage) or the build is serial.
    row_into: ?*const fn (ctx: *const anyopaque, offset: u32, scratch: []f32) []const f32 = null,
    count: usize,
    dim: usize,
};

/// Sample size for training.
///
/// §6.7 says codebooks are "trained on a sample". 65536 is far more than any
/// quantizer here needs to converge and costs a fraction of a second, while
/// scanning a full 1M-point collection for bounds would add meaningfully to
/// the W2 build-time measurement for no accuracy gain.
pub const train_sample = 65_536;

/// The knobs a `QuantizationConfig` carries beyond the mode.
pub const BuildOptions = struct {
    /// `ScalarQuantization.quantile`: the central fraction of the component
    /// distribution the SQ8 range covers. 1.0 is plain min/max, which is
    /// Qdrant's behaviour when the field is absent; bfb sends 0.99 (§6.7).
    quantile: f32 = quant.scalar.default_quantile,
    /// Threads for the parts of a build that parallelise without changing
    /// the result: PQ codebook training (one subspace per task) and PQ
    /// encoding (rows in ranges). The store is bit-identical for any value.
    threads: usize = 1,
    /// The collection's metric, which TurboQuant's per-vector scalars depend
    /// on (Qdrant keeps Cosine apart from Dot there).
    metric: dist.Metric = .dot,
    /// Where the codes live: Qdrant's quantized `memory` (`codesPlacement`).
    /// A mapped placement maps an unnamed file in `dir`, as a mapped graph
    /// does (`collection.mapGraph`); the per-row scalars, codebooks and
    /// models stay on the heap, as Qdrant's do.
    codes_placement: storage.Placement = .pinned,
    dir: ?[]const u8 = null,
};

/// Where Qdrant puts quantized codes (`QuantizedVectors::memory_placement`):
/// the config's `memory`, else `always_ram: true` as `Pinned`, else the
/// vectors' own: `Cold` beside a cold arena and `Pinned` beside any other.
/// `memory` is a valid `Memory` value or 0 (unset).
pub fn codesPlacement(memory: i32, always_ram: ?bool, vectors: storage.Placement) storage.Placement {
    if (storage.Placement.fromProto(memory)) |m| return m;
    if (always_ram orelse false) return .pinned;
    return if (vectors == .cold) .cold else .pinned;
}

/// `n` zeroed `T`s of codes under `opts.codes_placement`, with the mapping
/// that holds them when it is a mapped one (freed by `freeCodes`).
fn allocCodes(alloc: std.mem.Allocator, comptime T: type, n: usize, opts: BuildOptions) Error!struct { data: []T, map: ?*storage.Region } {
    if (!opts.codes_placement.isMapped()) {
        const data = alloc.alloc(T, n) catch return Error.OutOfMemory;
        @memset(data, std.mem.zeroes(T));
        return .{ .data = data, .map = null };
    }
    const dir = opts.dir orelse return Error.CodesNotMapped;
    const bytes = @max(1, n * @sizeOf(T));
    // A fresh file reads as zeros, so the mapping needs no clearing.
    const fd = storage.openUnnamed(dir, bytes) catch return Error.CodesNotMapped;
    defer storage.closeFd(fd);
    const region = alloc.create(storage.Region) catch return Error.OutOfMemory;
    errdefer alloc.destroy(region);
    region.* = storage.mapRegion(fd, 0, bytes, opts.codes_placement) catch return Error.CodesNotMapped;
    const ptr: [*]T = @ptrCast(@alignCast(region.bytes.ptr));
    return .{ .data = ptr[0..n], .map = region };
}

fn freeCodes(alloc: std.mem.Allocator, comptime T: type, data: []T, map: ?*storage.Region) void {
    if (map) |r| {
        r.deinit();
        alloc.destroy(r);
    } else alloc.free(data);
}

pub fn buildWith(alloc: std.mem.Allocator, mode: Mode, src: Source, capacity: usize, opts: BuildOptions) Error!Store {
    return switch (mode) {
        .none => .none,
        .scalar => try buildScalar(alloc, src, capacity, opts),
        .binary => |enc| try buildBinary(alloc, src, capacity, enc, opts),
        .product => |cr| try buildProduct(alloc, src, capacity, cr, opts),
        .turbo => |bits| try buildTurbo(alloc, src, capacity, bits, opts),
    };
}

fn buildTurbo(alloc: std.mem.Allocator, src: Source, capacity: usize, bits: quant.turbo.Bits, opts: BuildOptions) Error!Store {
    const kind: quant.turbo.Kind = switch (opts.metric) {
        .cosine => .cosine,
        .dot => .dot,
        .euclid => .euclid,
        // Qdrant scores Manhattan by dequantising and inverse-rotating every
        // candidate; the API refuses it before a build gets here.
        .manhattan => return Error.Unsupported,
    };
    // Qdrant samples `sampleSize` vectors for the TQ+ fit; here every
    // `count / R`-th row, so the fit is reproducible.
    const want = @min(bits.sampleSize(), src.count);
    const stride = @max(1, src.count / @max(want, 1));
    const sample_data = alloc.alloc(f32, want * src.dim) catch return Error.OutOfMemory;
    defer alloc.free(sample_data);
    const sample = alloc.alloc([]const f32, want) catch return Error.OutOfMemory;
    defer alloc.free(sample);
    for (0..want) |k| {
        const dst = sample_data[k * src.dim ..][0..src.dim];
        @memcpy(dst, src.row(src.ctx, @intCast(k * stride)));
        sample[k] = dst;
    }
    var model = quant.turbo.train(alloc, bits, kind, src.dim, sample) catch return Error.OutOfMemory;
    errdefer model.deinit(alloc);
    const row_bytes = bits.codeBytes(src.dim);
    // 64 bytes of slack: the integer kernel reads whole 64-byte steps, and
    // the last row's must not run off the allocation (`turbo.dotInt`).
    const codes = try allocCodes(alloc, u8, capacity * row_bytes + 64, opts);
    errdefer freeCodes(alloc, u8, codes.data, codes.map);
    const scalars = alloc.alloc(quant.turbo.Scalars, capacity) catch return Error.OutOfMemory;
    errdefer alloc.free(scalars);
    @memset(scalars, .{ .sf = 0, .l2 = 0, .xm = 0 });
    const write_scratch = alloc.alloc(f64, model.scratchLen()) catch return Error.OutOfMemory;
    errdefer alloc.free(write_scratch);
    var store = Store.Turbo{ .model = model, .codes = codes.data, .map = codes.map, .row_bytes = row_bytes, .scalars = scalars, .write_scratch = write_scratch };
    try encodeAllTurbo(alloc, &store, src, opts.threads);
    return .{ .turbo = store };
}

/// Every row of `src` into `store`, in contiguous ranges over up to `threads`
/// threads: a row's codes are a pure function of it and the model.
fn encodeAllTurbo(alloc: std.mem.Allocator, store: *Store.Turbo, src: Source, threads: usize) Error!void {
    const Task = struct {
        store: *Store.Turbo,
        src: Source,
        widen: []f32,
        scratch: []f64,
        lo: usize,
        hi: usize,

        fn run(self: *@This()) void {
            var n = self.lo;
            while (n < self.hi) : (n += 1) {
                const off: u32 = @intCast(n);
                const v = if (self.src.row_into) |ri| ri(self.src.ctx, off, self.widen) else self.src.row(self.src.ctx, off);
                const dst = self.store.codes[n * self.store.row_bytes ..][0..self.store.row_bytes];
                self.store.scalars[n] = self.store.model.encode(v, dst, self.scratch);
            }
        }
    };
    const t = if (src.row_into == null or src.count < 4_096) 1 else @max(1, @min(threads, 64));
    const sl = store.model.scratchLen();
    const tasks = alloc.alloc(Task, t) catch return Error.OutOfMemory;
    defer alloc.free(tasks);
    const widen = alloc.alloc(f32, t * src.dim) catch return Error.OutOfMemory;
    defer alloc.free(widen);
    const scratch = alloc.alloc(f64, t * sl) catch return Error.OutOfMemory;
    defer alloc.free(scratch);
    const per = (src.count + t - 1) / t;
    for (tasks, 0..) |*task, i| task.* = .{
        .store = store,
        .src = src,
        .widen = widen[i * src.dim ..][0..src.dim],
        .scratch = scratch[i * sl ..][0..sl],
        .lo = @min(i * per, src.count),
        .hi = @min((i + 1) * per, src.count),
    };
    try parallel.runTasks(Task, alloc, tasks, Task.run);
}

fn sampleStride(count: usize) usize {
    return @max(1, count / train_sample);
}

/// Every `sampleStride`-th row of `src`, flat: strided rather than the first
/// N points, because ingest order is often correlated with content and the
/// first N would train on one region of the space. One zero row when `src`
/// has none, so training always has something to fit. The caller frees
/// `data`.
fn stridedSample(alloc: std.mem.Allocator, src: Source) Error!struct { data: []f32, rows: usize } {
    const stride = sampleStride(src.count);
    const rows = @max(1, (src.count + stride - 1) / stride);
    const data = alloc.alloc(f32, rows * src.dim) catch return Error.OutOfMemory;
    if (src.count == 0) {
        @memset(data, 0);
        return .{ .data = data, .rows = rows };
    }
    var i: usize = 0;
    var k: usize = 0;
    while (i < src.count) : (i += stride) {
        @memcpy(data[k * src.dim ..][0..src.dim], src.row(src.ctx, @intCast(i)));
        k += 1;
    }
    std.debug.assert(k == rows);
    return .{ .data = data, .rows = rows };
}

fn buildScalar(alloc: std.mem.Allocator, src: Source, capacity: usize, opts: BuildOptions) Error!Store {
    const quantile = opts.quantile;
    // The quantile bounds come from a strided sample of components.
    const sample = try stridedSample(alloc, src);
    defer alloc.free(sample.data);

    const scratch = alloc.alloc(f32, sample.data.len) catch return Error.OutOfMemory;
    defer alloc.free(scratch);
    // The requested quantile, not the constant: `ScalarQuantization.quantile`
    // used to be read off the wire and then ignored here, so a client asking
    // for 0.9 or 1.0 got 0.99 and a store whose bounds it did not choose.
    const params = quant.scalar.train(sample.data, quantile, src.dim, scratch);

    const codes = try allocCodes(alloc, u8, capacity * src.dim, opts);
    errdefer freeCodes(alloc, u8, codes.data, codes.map);
    const stats = alloc.alloc(quant.scalar.RowStats, capacity) catch return Error.OutOfMemory;
    // Rows the build did not write score as all-zero codes, `Σ = Σ² = 0`,
    // which is what `RowStats.of` says of a zero row.
    @memset(stats, .{ .sum = 0, .sq = 0 });
    var store = Store.Scalar{ .params = params, .codes = codes.data, .map = codes.map, .stats = stats, .dim = src.dim };
    for (0..src.count) |n| store.setRow(@intCast(n), src.row(src.ctx, @intCast(n)));
    return .{ .scalar = store };
}

fn buildBinary(alloc: std.mem.Allocator, src: Source, capacity: usize, enc: quant.binary.Encoding, opts: BuildOptions) Error!Store {
    const words = quant.binary.paddedWordsFor(enc.bits(src.dim));
    const codes = try allocCodes(alloc, u64, words * capacity, opts);
    errdefer freeCodes(alloc, u64, codes.data, codes.map);
    var store = Store.Binary{ .codes = .{ .words = words, .data = codes.data }, .map = codes.map, .dim = src.dim, .encoding = enc };
    if (enc.needsStats()) store.stats = try binaryStats(alloc, src);
    for (0..src.count) |n| store.setRow(@intCast(n), src.row(src.ctx, @intCast(n)));
    return .{ .binary = store };
}

/// Per-dimension mean and sample deviation over every row, Welford in f64,
/// as Qdrant's `VectorStats::build` computes them for the 2-bit and 1.5-bit
/// encodings' zero band.
fn binaryStats(alloc: std.mem.Allocator, src: Source) Error!quant.binary.Stats {
    const d = src.dim;
    const acc = alloc.alloc(f64, 2 * d) catch return Error.OutOfMemory;
    defer alloc.free(acc);
    const mean = acc[0..d];
    const m2 = acc[d..];
    @memset(acc, 0);
    for (0..src.count) |n| {
        const row = src.row(src.ctx, @intCast(n));
        const c: f64 = @floatFromInt(n + 1);
        for (row, mean, m2) |x, *mu, *s2| {
            const v: f64 = x;
            const delta = v - mu.*;
            mu.* += delta / c;
            s2.* += delta * (v - mu.*);
        }
    }
    const out_mean = alloc.alloc(f32, d) catch return Error.OutOfMemory;
    errdefer alloc.free(out_mean);
    const out_sd = alloc.alloc(f32, d) catch return Error.OutOfMemory;
    const count: f64 = @floatFromInt(src.count);
    for (mean, m2, out_mean, out_sd) |mu, s2, *om, *os| {
        om.* = @floatCast(mu);
        os.* = if (src.count > 1) @floatCast(@sqrt(s2 / (count - 1))) else 0;
    }
    return .{ .mean = out_mean, .stddev = out_sd };
}

fn buildProduct(alloc: std.mem.Allocator, src: Source, capacity: usize, cr: quant.CompressionRatio, opts: BuildOptions) Error!Store {
    const threads = opts.threads;
    // PQ needs equal subvectors. Rather than reject a dimension that does not
    // divide evenly, fall back to the largest m that does. The rule lives in
    // `pq.effectiveSubquantizerCount` so `Mode.bytesPerVector` reports the
    // count that is actually built rather than the nominal one.
    const m = quant.pq.effectiveSubquantizerCount(src.dim, cr.ratio());
    if (src.dim % m != 0) return Error.UnevenSplit;

    const sample = try stridedSample(alloc, src);
    defer alloc.free(sample.data);

    var cb = quant.pq.train(alloc, sample.data, .{ .dim = src.dim, .m = m, .centroids = quant.pq.centroids_8bit }, .{ .samples = sample.rows, .iterations = quant.pq.default_iterations, .threads = threads }) catch |e| return switch (e) {
        error.OutOfMemory => Error.OutOfMemory,
        error.UnevenSplit => Error.UnevenSplit,
        error.CentroidsOutOfRange => Error.Unsupported,
    };
    errdefer cb.deinit(alloc);

    const codes = try allocCodes(alloc, u8, capacity * cb.m, opts);
    errdefer freeCodes(alloc, u8, codes.data, codes.map);
    try encodeAllProduct(alloc, &cb, codes.data, src, threads);
    return .{ .product = .{ .codebook = cb, .codes = codes.data, .map = codes.map } };
}

/// Encode every row of `src` into `codes`, over up to `threads` threads when
/// the source can be read from several at once (`Source.row_into`), in
/// contiguous row ranges. Row `n` is encoded from its own vector by a
/// deterministic function, so the codes do not depend on the split.
fn encodeAllProduct(alloc: std.mem.Allocator, cb: *const quant.pq.Codebook, codes: []u8, src: Source, threads: usize) Error!void {
    const Task = struct {
        cb: *const quant.pq.Codebook,
        codes: []u8,
        src: Source,
        scratch: []f32,
        lo: usize,
        hi: usize,

        fn run(self: *@This()) void {
            var n = self.lo;
            while (n < self.hi) : (n += 1) {
                const off: u32 = @intCast(n);
                const v = if (self.src.row_into) |ri| ri(self.src.ctx, off, self.scratch) else self.src.row(self.src.ctx, off);
                quant.pq.encode(self.cb, self.codes[n * self.cb.m ..][0..self.cb.m], v);
            }
        }
    };
    // Rows are cheap enough that under a few tens of thousands one thread is
    // faster than spawning; and without `row_into` the source is not known
    // to be safe to read concurrently.
    const t = if (src.row_into == null or src.count < 32_768) 1 else @max(1, @min(threads, 64));
    if (t == 1) {
        var one = Task{ .cb = cb, .codes = codes, .src = src, .scratch = &.{}, .lo = 0, .hi = src.count };
        if (src.row_into != null) {
            one.scratch = alloc.alloc(f32, src.dim) catch return Error.OutOfMemory;
        }
        defer if (one.scratch.len > 0) alloc.free(one.scratch);
        one.run();
        return;
    }
    const tasks = alloc.alloc(Task, t) catch return Error.OutOfMemory;
    defer alloc.free(tasks);
    const scratch = alloc.alloc(f32, t * src.dim) catch return Error.OutOfMemory;
    defer alloc.free(scratch);
    const per = (src.count + t - 1) / t;
    for (tasks, 0..) |*task, i| {
        task.* = .{
            .cb = cb,
            .codes = codes,
            .src = src,
            .scratch = scratch[i * src.dim ..][0..src.dim],
            .lo = @min(i * per, src.count),
            .hi = @min((i + 1) * per, src.count),
        };
    }
    try parallel.runTasks(Task, alloc, tasks, Task.run);
}

// =========================================================================
// Query-time state
// =========================================================================

/// Per-query encoded form of the query vector, plus whatever the score needs.
///
/// Built once per query and pointed at by the traversal's score callback, so
/// the encoding cost is paid once rather than per distance evaluation.
pub const Query = struct {
    kernel: dist.Kernel,
    /// The fp32 query, kept for the rescore stage.
    fp32: []const f32 = &.{},
    /// The query in the store's encoding, tagged as `Store` is, with the
    /// store's own half alongside so `score` and `prefetch` switch once.
    prepared: Prepared = .none,

    pub const Prepared = union(enum) {
        none,
        // Scalar: the query quantised once (`SymmetricQuery`), so stage 1 is
        // integer throughout.
        scalar: struct { store: *const Store.Scalar, sym: quant.scalar.SymmetricQuery },
        binary: struct { store: *const Store.Binary, codes: []u64 },
        product: struct { store: *const Store.Product, table: *quant.pq.QueryTable },
        // TurboQuant: the rotated, corrected query and its scalars.
        turbo: struct { store: *const Store.Turbo, query: quant.turbo.PreparedQuery },
    };

    /// Score one node with the quantized representation.
    pub fn score(ctx: *const anyopaque, node: u32) f32 {
        const self: *const Query = @ptrCast(@alignCast(ctx));
        return switch (self.prepared) {
            .none => 0,
            .scalar => |*p| switch (self.kernel) {
                .dot => p.sym.dot(p.store.row(node), p.store.stats[node]),
                .euclid => p.sym.euclid(p.store.row(node), p.store.stats[node]),
                // L1, not L2. Sharing the Euclid arm returned a *squared
                // Euclidean* distance to a client that asked for Manhattan -
                // and with `rescore = false` that value goes out on the wire as
                // the score. §8.3 fixes what each metric returns; a quantized
                // path is not licensed to return a different quantity.
                .manhattan => p.sym.manhattan(p.store.row(node)),
            },
            .binary => |p| quant.binary.signDot(p.store.dim, p.codes, p.store.codes.rowConst(node)),
            .product => |p| p.table.score(p.store.row(node)),
            .turbo => |*p| p.store.model.score(&p.query, p.store.row(node), p.store.scalars[node]),
        };
    }

    /// A neighbour's codes, and for SQ8 its `stats` entry, so the traversal
    /// can ask for them before it scores (`hnsw.Scorer.prefetch`), as
    /// `collection.Probe.prefetch` does for fp32 rows.
    ///
    /// Absent until 2026-09-28, so every quantized traversal issued no
    /// prefetch at all: each neighbour's codes and, separately, its stats were
    /// demand misses taken one at a time. sift1m's W6 read 539 KB of DRAM per
    /// query against Qdrant's 117 KB at IPC 0.80 against 1.70, and a profile
    /// put 38% of the demand fills in the SQ8 kernel and 31% in this struct's
    /// `score`, which is the `stats[node]` load.
    ///
    /// How much of the row, swept on dbpedia-100K (d=1536, 2026-09-29): PQ
    /// climbed with the width, 1,509 q/s at one line to 1,724 at its whole
    /// 384-byte row, while SQ8 stayed flat from one line to its whole
    /// 1,536 bytes (3,583 to 3,564), because past the first line the hardware
    /// prefetcher streams the row and SQ8 is bound by its kernel. So PQ and
    /// binary codes, a few lines at most (`dim/4` and `dim/8` bytes), are
    /// asked for whole.
    ///
    /// SQ8 is asked for whole up to `sq8_whole_row_bytes` and for its first
    /// line past it. Swept through the server on 2026-09-30 (W6, pool
    /// oversampling, two or three runs each, the fp32 W4 flat as a control),
    /// the whole row read +24% on sift1m (d=128, 4,697 to 5,835 q/s) and +18%
    /// on laion (d=512, 4,867 to 5,726, demand fills 10,615 to 2,647 per
    /// query), flat at d=1536 as above, and -10% on h-and-m (d=2048, 3,878 to
    /// 3,478): 32 hints per neighbour flood the fill buffers even while fills
    /// drop 3.5x. Capped at 512 bytes, h-and-m still read -1.5%. So the rule is
    /// the measured one, and nothing past d=512 changes.
    pub fn prefetch(ctx: *const anyopaque, node: u32) void {
        const self: *const Query = @ptrCast(@alignCast(ctx));
        const hint: std.lang.PrefetchOptions = .{ .rw = .read, .locality = 3, .cache = .data };
        const pf = dist.common.prefetchRow;
        switch (self.prepared) {
            .none => {},
            .scalar => |*p| {
                const s = p.store;
                const row = s.row(node);
                if (row.len <= sq8_whole_row_bytes) pf(row.ptr, row.len) else @prefetch(row.ptr, hint);
                @prefetch(&s.stats[node], hint);
            },
            .binary => |p| {
                const row = p.store.codes.rowConst(node);
                pf(@ptrCast(row.ptr), row.len * @sizeOf(u64));
            },
            .product => |p| {
                const row = p.store.row(node);
                pf(row.ptr, row.len);
            },
            // Whole: a row is 1,032 bytes at most (4 bits, d=2048).
            .turbo => |*p| {
                const t = p.store;
                const row = t.row(node);
                pf(row.ptr, row.len);
                @prefetch(&t.scalars[node], hint);
            },
        }
    }
};

/// The widest SQ8 code row `Query.prefetch` asks for whole: eight lines.
pub const sq8_whole_row_bytes: usize = 512;

/// Scratch a worker needs to run a quantized query.
pub const QueryScratch = struct {
    bin_codes: []u64,
    /// The scalar query's codes, biased for `vpdpbusd` and plain for L1.
    sq_signed: []i8,
    sq_unsigned: []u8,
    table: ?quant.pq.QueryTable = null,
    /// Candidate ids surviving the first stage.
    candidates: []u32,
    /// Rescored results.
    rescored: []quant.binary.Scored,
    /// TurboQuant: the prepared query and the rotation's scratch.
    tq_query: []f32,
    tq_work: []f64,
    tq_planes: []i8,

    pub fn init(alloc: std.mem.Allocator, max_dim: usize, max_candidates: usize) !QueryScratch {
        // Two bits a component at most (`binary.Encoding.two`).
        const bin_codes = try alloc.alloc(u64, quant.binary.paddedWordsFor(2 * max_dim));
        errdefer alloc.free(bin_codes);
        const sq_signed = try alloc.alloc(i8, max_dim);
        errdefer alloc.free(sq_signed);
        const sq_unsigned = try alloc.alloc(u8, max_dim);
        errdefer alloc.free(sq_unsigned);
        const candidates = try alloc.alloc(u32, max_candidates);
        errdefer alloc.free(candidates);
        const rescored = try alloc.alloc(quant.binary.Scored, max_candidates);
        errdefer alloc.free(rescored);
        // TurboQuant pads to 1.5x at most (`turbo.Bits.b1_5`), plus alignment.
        const tq_len = max_dim * 3 / 2 + 8;
        const tq_query = try alloc.alloc(f32, tq_len);
        errdefer alloc.free(tq_query);
        const tq_work = try alloc.alloc(f64, 2 * tq_len);
        errdefer alloc.free(tq_work);
        const tq_planes = try alloc.alloc(i8, quant.turbo.planeBytes(.b2, tq_len));
        return .{
            .tq_query = tq_query,
            .tq_work = tq_work,
            .tq_planes = tq_planes,
            .bin_codes = bin_codes,
            .sq_signed = sq_signed,
            .sq_unsigned = sq_unsigned,
            .candidates = candidates,
            .rescored = rescored,
        };
    }

    pub fn deinit(self: *QueryScratch, alloc: std.mem.Allocator) void {
        alloc.free(self.bin_codes);
        alloc.free(self.sq_signed);
        alloc.free(self.sq_unsigned);
        if (self.table) |*t| t.deinit(alloc);
        alloc.free(self.candidates);
        alloc.free(self.rescored);
        alloc.free(self.tq_query);
        alloc.free(self.tq_work);
        alloc.free(self.tq_planes);
    }

    pub fn ensureTable(self: *QueryScratch, alloc: std.mem.Allocator, cb: *const quant.pq.Codebook) !*quant.pq.QueryTable {
        if (self.table) |*t| {
            if (t.m == cb.m and t.centroids == cb.centroids) return t;
            t.deinit(alloc);
            self.table = null;
        }
        self.table = try quant.pq.QueryTable.init(alloc, cb);
        return &self.table.?;
    }
};

/// Prepare a `Query` for the given store and query vector.
pub fn prepareQuery(
    store: *const Store,
    kernel: dist.Kernel,
    query: []const f32,
    scratch: *QueryScratch,
    alloc: std.mem.Allocator,
) !Query {
    var q = Query{ .kernel = kernel, .fp32 = query };
    switch (store.*) {
        .none => {},
        .scalar => |*s| q.prepared = .{ .scalar = .{ .store = s, .sym = quant.scalar.SymmetricQuery.init(
            s.params,
            scratch.sq_signed[0..query.len],
            scratch.sq_unsigned[0..query.len],
            query,
        ) } },
        .binary => |*b| {
            // Padded, so the query and the stored rows are the same length and
            // the kernel is fully vectorised on both. Encoded as the rows are
            // (Qdrant's `SameAsStorage`), against the same statistics.
            const words = quant.binary.paddedWordsFor(b.encoding.bits(query.len));
            quant.binary.encodeWith(b.encoding, if (b.stats) |*st| st else null, scratch.bin_codes[0..words], query);
            q.prepared = .{ .binary = .{ .store = b, .codes = scratch.bin_codes[0..words] } };
        },
        .product => |*p| {
            const table = try scratch.ensureTable(alloc, &p.codebook);
            table.build(&p.codebook, kernel, query);
            q.prepared = .{ .product = .{ .store = p, .table = table } };
        },
        .turbo => |*t| {
            q.prepared = .{ .turbo = .{ .store = t, .query = t.model.prepareQuery(query, scratch.tq_query, scratch.tq_work) } };
            quant.turbo.prepareInt(&q.prepared.turbo.query, t.model.bits, scratch.tq_planes);
        },
    }
    return q;
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;

const TestSource = struct {
    data: []f32,
    dim: usize,
    n: usize,

    fn row(ctx: *const anyopaque, offset: u32) []const f32 {
        const self: *const TestSource = @ptrCast(@alignCast(ctx));
        return self.data[@as(usize, offset) * self.dim ..][0..self.dim];
    }

    fn rowInto(ctx: *const anyopaque, offset: u32, scratch: []f32) []const f32 {
        _ = scratch; // fp32 in memory: nothing to widen, the row itself is returned
        return row(ctx, offset);
    }

    fn source(self: *const TestSource) Source {
        return .{ .ctx = @ptrCast(self), .row = row, .row_into = rowInto, .count = self.n, .dim = self.dim };
    }
};

test "a product store is bit-identical whatever the thread count (§8.7)" {
    // Training is one k-means per subspace and encoding is one row at a time
    // from its own vector, so neither may depend on how they were split
    // across threads. 40,000 rows clears `encodeAllProduct`'s serial cutoff.
    // Small subspaces keep the Debug-mode k-means affordable.
    const dim = 8;
    const n = 40_000;
    var src = try makeSource(testing.allocator, n, dim, 0x9e7);
    defer testing.allocator.free(src.data);
    var serial = try buildWith(testing.allocator, .{ .product = .x4 }, src.source(), n, .{ .threads = 1 });
    defer serial.deinit(testing.allocator);
    var threaded = try buildWith(testing.allocator, .{ .product = .x4 }, src.source(), n, .{ .threads = 5 });
    defer threaded.deinit(testing.allocator);
    try testing.expectEqualSlices(f32, serial.product.codebook.data, threaded.product.codebook.data);
    try testing.expectEqualSlices(u8, serial.product.codes, threaded.product.codes);
    // And a thread count above the subspace count is clamped, not an error.
    var many = try buildWith(testing.allocator, .{ .product = .x4 }, src.source(), n, .{ .threads = 64 });
    defer many.deinit(testing.allocator);
    try testing.expectEqualSlices(u8, serial.product.codes, many.product.codes);
}

fn makeSource(alloc: std.mem.Allocator, n: usize, dim: usize, seed: u64) !TestSource {
    const data = try alloc.alloc(f32, n * dim);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (data) |*x| x.* = rnd.floatNorm(f32);
    return .{ .data = data, .dim = dim, .n = n };
}

test "scalar store round-trips and scores close to fp32" {
    const dim = 128;
    const n = 200;
    var src = try makeSource(testing.allocator, n, dim, 2);
    defer testing.allocator.free(src.data);

    var store = try buildWith(testing.allocator, .scalar, src.source(), n, .{});
    defer store.deinit(testing.allocator);

    var scratch = try QueryScratch.init(testing.allocator, dim, 64);
    defer scratch.deinit(testing.allocator);

    const q = src.data[0..dim];
    const query = try prepareQuery(&store, .dot, q, &scratch, testing.allocator);

    // Quantized and exact scores must correlate strongly; a sign flip or a
    // wrong `lo` term would show up as a near-zero or negative correlation.
    var agree: usize = 0;
    for (0..n) |i| {
        for (0..n) |j| {
            if (i >= j) continue;
            const qi = Query.score(@ptrCast(&query), @intCast(i));
            const qj = Query.score(@ptrCast(&query), @intCast(j));
            const ei = dist.native.dot(q, src.data[i * dim ..][0..dim]);
            const ej = dist.native.dot(q, src.data[j * dim ..][0..dim]);
            if ((qi > qj) == (ei > ej)) agree += 1;
        }
    }
    const pairs = n * (n - 1) / 2;
    const concordance = @as(f64, @floatFromInt(agree)) / @as(f64, @floatFromInt(pairs));
    try testing.expect(concordance > 0.95);
}

test "SQ8 rows are prefetched whole up to eight lines, and by their first past it" {
    // The widths the rule was measured at: sift1m's and laion's rows whole,
    // dbpedia's and h-and-m's by their first line, where whole read flat and -10%.
    try testing.expect(128 <= sq8_whole_row_bytes and 512 <= sq8_whole_row_bytes);
    try testing.expect(1536 > sq8_whole_row_bytes and 2048 > sq8_whole_row_bytes);
    // Both branches run over a real store, every row.
    inline for (.{ 128, 1536 }) |dim| {
        const n = 40;
        var src = try makeSource(testing.allocator, n, dim, 3);
        defer testing.allocator.free(src.data);
        var store = try buildWith(testing.allocator, .scalar, src.source(), n, .{});
        defer store.deinit(testing.allocator);
        var scratch = try QueryScratch.init(testing.allocator, dim, 64);
        defer scratch.deinit(testing.allocator);
        const query = try prepareQuery(&store, .dot, src.data[0..dim], &scratch, testing.allocator);
        for (0..n) |i| Query.prefetch(@ptrCast(&query), @intCast(i));
    }
}

test "binary store scores are consistent with the sign dot product" {
    const dim = 256;
    const n = 100;
    var src = try makeSource(testing.allocator, n, dim, 3);
    defer testing.allocator.free(src.data);

    var store = try buildWith(testing.allocator, .{ .binary = .one }, src.source(), n, .{});
    defer store.deinit(testing.allocator);
    var scratch = try QueryScratch.init(testing.allocator, dim, 64);
    defer scratch.deinit(testing.allocator);

    const q = src.data[0..dim];
    const query = try prepareQuery(&store, .dot, q, &scratch, testing.allocator);

    // A vector scored against itself must be the maximum: Hamming 0, which
    // on Qdrant's sign-dot scale (`dim - 2*hamming`, the value that reaches
    // the wire when `rescore = false`) is `dim`, not the old `-hamming` 0.
    const self_score = Query.score(@ptrCast(&query), 0);
    try testing.expectEqual(@as(f32, @floatFromInt(dim)), self_score);
    for (1..n) |i| {
        try testing.expect(Query.score(@ptrCast(&query), @intCast(i)) <= self_score);
    }
}

test "product store builds and scores, falling back to a divisible m" {
    // d=100 with ratio 16 wants m=25, which does divide 100. d=768/x16 wants
    // 192, which divides. Pick a case that does *not* divide to exercise the
    // fallback: d=100, ratio 8 wants m=50 (divides), ratio 64 wants m=6 (does
    // not divide 100) -> falls back to 5.
    const dim = 100;
    const n = 300;
    var src = try makeSource(testing.allocator, n, dim, 4);
    defer testing.allocator.free(src.data);

    var store = try buildWith(testing.allocator, .{ .product = .x64 }, src.source(), n, .{});
    defer store.deinit(testing.allocator);

    const m = store.product.codebook.m;
    try testing.expect(m >= 1);
    try testing.expectEqual(@as(usize, 0), dim % m);

    var scratch = try QueryScratch.init(testing.allocator, dim, 64);
    defer scratch.deinit(testing.allocator);
    const q = src.data[0..dim];
    const query = try prepareQuery(&store, .euclid, q, &scratch, testing.allocator);

    // Euclid scores are negated distances, so all non-positive.
    for (0..n) |i| {
        try testing.expect(Query.score(@ptrCast(&query), @intCast(i)) <= 1e-4);
    }
}

test "the scalar quantile is honoured, not pinned to the constant" {
    // At quantile 1.0 the SQ8 range is the sample's exact min/max, so the
    // extreme value round-trips to the top code; at 0.5 the range covers only
    // the central half and the same value clips. A store that ignored the
    // option would produce identical codes for both.
    const dim = 8;
    const n = 400;
    var src = try makeSource(testing.allocator, n, dim, 7);
    defer testing.allocator.free(src.data);
    // Plant one extreme component so the outlier is unambiguous.
    src.data[0] = 50.0;

    var wide = try buildWith(testing.allocator, .scalar, src.source(), n, .{ .quantile = 1.0 });
    defer wide.deinit(testing.allocator);
    var narrow = try buildWith(testing.allocator, .scalar, src.source(), n, .{ .quantile = 0.5 });
    defer narrow.deinit(testing.allocator);

    // Full range: the outlier maps to the top code and the range is wide.
    try testing.expectEqual(@as(u8, 255), wide.scalar.row(0)[0]);
    // Central half: the range is far narrower, so `alpha` (the step) is
    // smaller, and the outlier still clips to the top code while an ordinary
    // component lands on a *different* code than under the wide range.
    try testing.expect(narrow.scalar.params.alpha < wide.scalar.params.alpha);
    try testing.expectEqual(@as(u8, 255), narrow.scalar.row(0)[0]);
    try testing.expect(!std.mem.eql(u8, wide.scalar.row(1), narrow.scalar.row(1)));
}

test "encodeRow rewrites exactly one row's codes" {
    const dim = 16;
    const n = 64;
    var src = try makeSource(testing.allocator, n, dim, 8);
    defer testing.allocator.free(src.data);

    for ([_]Mode{ .scalar, .{ .binary = .one }, .{ .product = .x4 } }) |m| {
        var store = try buildWith(testing.allocator, m, src.source(), n, .{});
        defer store.deinit(testing.allocator);

        var scratch = try QueryScratch.init(testing.allocator, dim, 16);
        defer scratch.deinit(testing.allocator);

        // Score row 5 against row 7's vector, before and after row 5 is
        // re-encoded as row 7's vector: afterwards it must score as row 7
        // does, and row 6 must be untouched.
        const q = src.data[7 * dim ..][0..dim];
        const query = try prepareQuery(&store, .dot, q, &scratch, testing.allocator);
        const six_before = Query.score(@ptrCast(&query), 6);
        const seven = Query.score(@ptrCast(&query), 7);

        store.encodeRow(5, q);
        try testing.expectEqual(seven, Query.score(@ptrCast(&query), 5));
        try testing.expectEqual(six_before, Query.score(@ptrCast(&query), 6));
    }
}

test "none mode produces an empty store" {
    var src = try makeSource(testing.allocator, 10, 8, 5);
    defer testing.allocator.free(src.data);
    var store = try buildWith(testing.allocator, .none, src.source(), 10, .{});
    defer store.deinit(testing.allocator);
    try testing.expect(store == .none);
}

test "building over an empty collection does not fault" {
    var src = TestSource{ .data = &.{}, .dim = 16, .n = 0 };
    for ([_]Mode{ .scalar, .{ .binary = .one }, .{ .product = .x16 } }) |m| {
        var store = try buildWith(testing.allocator, m, src.source(), 4, .{});
        defer store.deinit(testing.allocator);
    }
}

test "codes follow Qdrant's placement rule: memory, then always_ram, then the vectors" {
    // `memory` wins over everything.
    try testing.expectEqual(storage.Placement.cached, codesPlacement(2, true, .pinned));
    try testing.expectEqual(storage.Placement.cold, codesPlacement(1, null, .pinned));
    // `always_ram: true` pins them, even beside cold vectors.
    try testing.expectEqual(storage.Placement.pinned, codesPlacement(0, true, .cold));
    // Unset, or `always_ram: false`, follows the vectors: cold beside cold,
    // pinned beside cached or pinned.
    try testing.expectEqual(storage.Placement.cold, codesPlacement(0, false, .cold));
    try testing.expectEqual(storage.Placement.cold, codesPlacement(0, null, .cold));
    try testing.expectEqual(storage.Placement.pinned, codesPlacement(0, null, .cached));
    try testing.expectEqual(storage.Placement.pinned, codesPlacement(0, false, .pinned));
}

test "mapped codes are the heap codes, for every quantizer" {
    const dim = 32;
    const n = 300;
    var prng = std.Random.DefaultPrng.init(0xc0de);
    const data = try testing.allocator.alloc(f32, n * dim);
    defer testing.allocator.free(data);
    for (data) |*x| x.* = prng.random().floatNorm(f32);
    const ts = TestSource{ .data = data, .dim = dim, .n = n };
    for ([_]Mode{ .scalar, .{ .binary = .one }, .{ .binary = .two }, .{ .product = .x8 }, .{ .turbo = .b4 } }) |mode| {
        var heap_store = try buildWith(testing.allocator, mode, ts.source(), n, .{ .metric = .cosine });
        defer heap_store.deinit(testing.allocator);
        var mapped = try buildWith(testing.allocator, mode, ts.source(), n, .{ .metric = .cosine, .codes_placement = .cold, .dir = "/tmp" });
        defer mapped.deinit(testing.allocator);
        switch (mapped) {
            .scalar => |s| {
                try testing.expect(s.map != null);
                try testing.expectEqualSlices(u8, heap_store.scalar.codes, s.codes);
            },
            .binary => |b| {
                try testing.expect(b.map != null);
                try testing.expectEqualSlices(u64, heap_store.binary.codes.data, b.codes.data);
            },
            .product => |p| {
                try testing.expect(p.map != null);
                try testing.expectEqualSlices(u8, heap_store.product.codes, p.codes);
            },
            .turbo => |t| {
                try testing.expect(t.map != null);
                try testing.expectEqualSlices(u8, heap_store.turbo.codes, t.codes);
            },
            .none => unreachable,
        }
    }
    // A mapped placement without a directory is an error, not a heap store.
    try testing.expectError(Error.CodesNotMapped, buildWith(testing.allocator, .scalar, ts.source(), n, .{ .codes_placement = .cached }));
}
