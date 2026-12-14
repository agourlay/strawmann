//! One dense vector space, and the queries and builder scorers that read it
//! (split out of `collection.zig`, which re-exports these names).

const std = @import("std");
const builtin = @import("builtin");
const dist = @import("../dist/dist.zig");
const storage = @import("storage.zig");
const build_hnsw = @import("../index/build.zig");
const quantized = @import("quantized.zig");
const quant_mod = @import("../quant/quant.zig");
const collection = @import("collection.zig");

const Collection = collection.Collection;
const max_converted_dim = collection.max_converted_dim;

/// §6.4: row stride padded to a cache line.
pub const row_align = 64;

pub fn strideFor(dim: usize, dt: dist.Datatype) usize {
    return std.mem.alignForward(usize, dim * dt.elemSize(), row_align);
}

/// One dense vector space.
pub const VectorSpace = struct {
    dim: usize,
    stride: usize,
    /// What each element is stored as. The arena is bytes either way; this is
    /// how to read them.
    datatype: dist.Datatype,
    /// Row-major arena, `capacity * stride` bytes, 64-byte aligned.
    arena: []align(row_align) u8,
    /// Where the arena's bytes live. `pinned` is the historical and default
    /// case: the arena is heap memory this process allocated. The other two are
    /// a mapping of `backing`, and `region` owns it.
    placement: storage.Placement = .pinned,
    /// Set exactly when `placement.isMapped()`. `deinit` unmaps rather than
    /// frees, and a `Region` that outlived its fd would be a segfault on first
    /// touch, so the fd is held for the arena's whole life.
    region: ?storage.Region = null,
    backing: ?std.os.linux.fd_t = null,

    pub fn init(alloc: std.mem.Allocator, dim: usize, dt: dist.Datatype, capacity: usize, huge_pages: bool) !VectorSpace {
        const stride = strideFor(dim, dt);
        const bytes = try alloc.alignedAlloc(u8, .@"64", stride * capacity);
        if (huge_pages) adviseHugePages(bytes);
        // Zero the whole arena once so that padding bytes are correct even for
        // rows never written, which matters for a brute-force scan over a
        // partially-filled collection.
        //
        // This must run *after* the madvise: it is the first touch, so it is
        // where the pages are faulted in, and the kernel decides page size at
        // fault time. Zeroing first gives 4 KiB pages that khugepaged may or may
        // not collapse later.
        @memset(bytes, 0);
        return .{ .dim = dim, .stride = stride, .datatype = dt, .arena = bytes };
    }

    /// An arena backed by a file, under `cached` or `cold`.
    ///
    /// The file is created at full capacity with `fallocate` (§6.4: "The arena
    /// is preallocated with `fallocate` at collection creation"), so no write
    /// during the run triggers block allocation. That preallocation is what
    /// keeps this inside §1: the non-goal is *disk-resident (larger-than-RAM)
    /// operation*, meaning an engine that works when the data does not fit.
    /// Here it always fits; the placement decides where the pages live and who
    /// may evict them, not whether the collection is bounded by RAM.
    ///
    /// Deliberately *not* zeroed. `fallocate` mode 0 already gives zeroed
    /// extents, and touching every page here would prefault the whole arena,
    /// which is precisely what `cold` exists not to do — a `@memset` would turn
    /// the cold arm into the cached arm and nothing would fail.
    pub fn initMapped(
        dim: usize,
        dt: dist.Datatype,
        capacity: usize,
        metric: dist.Metric,
        path: []const u8,
        placement: storage.Placement,
    ) !VectorSpace {
        std.debug.assert(placement.isMapped());
        const stride = strideFor(dim, dt);
        const size = stride * capacity;

        // Unlink first, so the arena is guaranteed to start zeroed.
        //
        // `openSized` opens with O_CREAT and no O_TRUNC, and `fallocate` mode 0
        // allocates without zeroing what is already there. Re-creating a
        // collection of the same name in the same `--data-dir` — which is
        // exactly what bfb's Delete-then-Create setup does on every run — would
        // otherwise map the previous run's bytes. The rows themselves are
        // written before they are read, so that would not show up as obvious
        // garbage; the *padding* between `dim * elemSize` and `stride` would be
        // stale, and the padding is what the SIMD kernels read to the end of
        // their vector width. Wrong distances, from a file, on the second run
        // only. `VectorSpace.init` zeroes for the same reason.
        storage.removeFile(path);

        const fd = try storage.openSized(path, storage.header_size + size, true);
        errdefer storage.closeFd(fd);

        var h = storage.Header.init(.vectors, 0, capacity, stride);
        h.dim = dim;
        // The metric, because for a `.vectors` file that is what
        // `kind_field` means (`storage.Header.metricField`). Writing 0 here
        // produced a header that passed every structural check and named a
        // metric that does not exist, which is precisely the "plausible
        // garbage" the kind discriminator exists to prevent.
        h.kind_field = @intCast(metric.toProto());
        h.flags = if (dt.normalisesAtIngest(metric)) storage.Header.Flags.normalised else 0;
        h.datatype = @backingInt(dt);
        try storage.writeHeader(fd, &h);

        const region = try storage.mapRegion(fd, storage.header_size, size, placement);
        // `mapRegion` returns 4 KiB alignment; the arena's contract is 64, and
        // a page boundary satisfies it. The cast is checked here rather than
        // assumed, because every `rowBytes` offset is computed from this base.
        std.debug.assert(@intFromPtr(region.bytes.ptr) % row_align == 0);
        const arena: []align(row_align) u8 = @alignCast(region.bytes[0..size]);

        return .{
            .dim = dim,
            .stride = stride,
            .datatype = dt,
            .arena = arena,
            .placement = placement,
            .region = region,
            .backing = fd,
        };
    }

    /// Ask for 2 MiB pages behind the vector arena (§5.5).
    ///
    /// The arena is the single largest and most randomly-accessed allocation in
    /// the process, which makes it exactly the case transparent huge pages
    /// exist for. At the headline tier it is 6.8 GB, **1.7 million 4 KiB
    /// pages** against an L2 dTLB holding a few thousand entries, so in the
    /// steady state essentially every vector fetch also costs a page walk.
    ///
    /// `storage.zig` already does this for the mmap path; the resident arena
    /// did not, and the resident arena is what every benchmark so far has
    /// actually used. Measured on the running headline collection before the
    /// fix: `AnonHugePages: 0 kB` against 6.9 GB of anonymous memory.
    ///
    /// §5.5's own microbenchmark puts the win at ~16% of access latency for a
    /// ~1000x reduction in dTLB misses. That is a smaller effect than the
    /// page-walk count suggests, because Zen 5 overlaps walks well, which is
    /// why this is advisory and unchecked rather than something to depend on.
    ///
    /// Advisory in the strict sense too: with `/sys/kernel/mm/
    /// transparent_hugepage/enabled` set to `never` this does nothing, and on a
    /// fragmented system the kernel may decline. Nothing here is load-bearing
    /// for correctness, so the return value is deliberately ignored.
    fn adviseHugePages(bytes: []u8) void {
        if (builtin.target.os.tag != .linux) return;
        const two_mib = 2 * 1024 * 1024;
        if (bytes.len < two_mib) return;

        // Advise only the 2 MiB-aligned interior. The kernel can only back
        // naturally-aligned 2 MiB regions with a huge page, so advising the
        // ragged ends achieves nothing and asking about memory the allocator
        // may share with other objects is impolite.
        const start = std.mem.alignForward(usize, @intFromPtr(bytes.ptr), two_mib);
        const end = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr) + bytes.len, two_mib);
        if (end <= start) return;
        _ = std.os.linux.madvise(@ptrFromInt(start), end - start, std.os.linux.MADV.HUGEPAGE);
    }

    pub fn deinit(self: *VectorSpace, alloc: std.mem.Allocator) void {
        if (self.region) |*r| {
            r.deinit();
            if (self.backing) |fd| storage.closeFd(fd);
            self.region = null;
            self.backing = null;
            self.arena = &.{};
            return;
        }
        alloc.free(self.arena);
    }

    /// The raw bytes of one row, without interpreting them.
    ///
    /// §6.4: "Point *n* lives at `base + n × stride`, computed, never looked
    /// up." An out-of-range offset is a silent read of a neighbouring row in
    /// ReleaseFast: plausible data, wrong answer, no crash.
    pub fn rowBytes(self: *const VectorSpace, offset: u32) []const u8 {
        std.debug.assert(@as(usize, offset) * self.stride + self.stride <= self.arena.len);
        const start = @as(usize, offset) * self.stride;
        return self.arena[start..][0 .. self.dim * self.datatype.elemSize()];
    }

    /// §6.4: "Point *n* lives at `base + n × stride`, computed, never looked up."
    ///
    /// fp32 only, and asserted rather than checked: a caller that reaches for
    /// f32 rows on a f16 collection has a type confusion, not a runtime
    /// condition to handle.
    pub fn row(self: *const VectorSpace, offset: u32) []f32 {
        std.debug.assert(self.datatype == .float32);
        std.debug.assert(@as(usize, offset) * self.stride + self.stride <= self.arena.len);
        const start = @as(usize, offset) * self.stride;
        const bytes = self.arena[start..][0 .. self.dim * @sizeOf(f32)];
        return @alignCast(std.mem.bytesAsSlice(f32, bytes));
    }

    pub fn rowF16(self: *const VectorSpace, offset: u32) []const f16 {
        std.debug.assert(self.datatype == .float16);
        return @alignCast(std.mem.bytesAsSlice(f16, self.rowBytes(offset)));
    }

    pub fn rowU8(self: *const VectorSpace, offset: u32) []const u8 {
        std.debug.assert(self.datatype == .uint8);
        return self.rowBytes(offset);
    }

    /// Widen a row into `dst`, whatever it is stored as.
    ///
    /// For the paths that genuinely need fp32 and are not the search path:
    /// persistence, codebook training, and the tests that compare storage
    /// types against each other. It is a conversion, so it is never on the
    /// hot path, and callers that reach for it there are making a mistake this
    /// comment cannot prevent.
    ///
    /// Not covered by `beginInPlace`'s drain: the callers are the build
    /// thread (`buildQuantStore`), which holds no `SearchGuard`, so the first
    /// overwrite can land while this is mid-row with the flag unobserved.
    /// That torn row is harmless here, and only here: it went on
    /// `overwrite_log`, and `buildIndex` re-encodes every logged row from
    /// the arena, under the write lock, before the store is served.
    pub fn readIntoGuarded(self: *const VectorSpace, coll: *const Collection, offset: u32, dst: []f32) []const f32 {
        const Read = struct {
            space: *const VectorSpace,
            offset: u32,
            dst: []f32,
            pub inline fn read(r: @This()) []const f32 {
                return r.space.readInto(r.offset, r.dst);
            }
        };
        return coll.versions.readConsistent(.acquire, .{offset}, Read{ .space = self, .offset = offset, .dst = dst });
    }

    pub fn readInto(self: *const VectorSpace, offset: u32, dst: []f32) []const f32 {
        std.debug.assert(dst.len >= self.dim);
        const out = dst[0..self.dim];
        switch (self.datatype) {
            .float32 => @memcpy(out, self.row(offset)),
            .float16 => for (self.rowF16(offset), out) |x, *d| {
                d.* = @floatCast(x);
            },
            .uint8 => for (self.rowU8(offset), out) |x, *d| {
                d.* = @floatFromInt(x);
            },
        }
        return out;
    }

    /// Copy a vector into its row, converting to the storage type and zeroing
    /// any stride padding.
    ///
    /// The conversions are Qdrant's, verified against their source: f16 is a
    /// round-to-nearest cast, and u8 is a *saturating truncation* rather than
    /// a validated range, so out-of-range components are silently clamped
    /// exactly as the real server clamps them (`dist/datatype.zig`).
    pub fn write(self: *VectorSpace, offset: u32, v: []const f32) void {
        std.debug.assert(v.len == self.dim);
        const start = @as(usize, offset) * self.stride;
        const dst = self.arena[start..][0..self.stride];
        const used = self.dim * self.datatype.elemSize();
        switch (self.datatype) {
            .float32 => @memcpy(dst[0..used], std.mem.sliceAsBytes(v)),
            .float16 => dist.datatype.convertToF16(
                @alignCast(std.mem.bytesAsSlice(f16, dst[0..used])),
                v,
            ),
            .uint8 => dist.datatype.convertToU8(dst[0..used], v),
        }
        // §6.4: padding bytes are zeroed so they contribute nothing to dot/L2.
        // Required on every write, not just the first: an update-in-place lands
        // on a row that may already hold a different point's bytes.
        @memset(dst[used..], 0);
    }
};

/// A query, converted once into the collection's storage type.
///
/// The same shape as `quantized.Query` and for the same reason: a comparison
/// must not convert per candidate. Qdrant converts the query the same way
/// (`metric_query_scorer.rs` calls `slice_from_float_cow` on the preprocessed
/// query), so a f16 collection compares f16 against f16 and a uint8 collection
/// compares bytes against bytes, including the saturating cast. Matching that
/// is what §8.5's T1 tier measures.
///
/// `buf` is caller-owned and lives for the whole search; `Probe` never
/// allocates, per §6.3.
pub const Probe = struct {
    coll: *const Collection,
    kernel: dist.Kernel,
    /// Set for `.uint8` + cosine only: Σq², the query half of the divisor
    /// Qdrant applies at query time. Computed once here rather than per
    /// candidate.
    query_norm2: f32 = 0,
    stored: union(enum) {
        f32: []const f32,
        f16: []const f16,
        u8: []const u8,
        /// A multivector query's sub-vectors, scored by MaxSim against the
        /// collection's (`core/multivector.zig`).
        multi: []const f32,
    },

    /// The stack buffer every search entry point declares.
    ///
    /// `max_converted_dim` elements at the widest converted element (f16), so
    /// one constant covers every datatype and `Collection.init` refuses the
    /// dimensions it would not cover.
    pub const max_buffer = max_converted_dim * @sizeOf(f16);
    /// What `init`'s `@alignCast` to `[]f16` needs of `buf`. Declared on the
    /// buffers rather than trusted: a `[N]u8` local is only guaranteed
    /// byte-aligned, and the cast asserts in Debug and is UB in ReleaseFast.
    /// 64 rather than `@alignOf(f16)` so the converted query starts on a
    /// cache line, the same reason the arena stride is 64 (§6.4).
    pub const buffer_align = 64;

    pub fn init(coll: *const Collection, query: []const f32, buf: []u8) Probe {
        std.debug.assert(@intFromPtr(buf.ptr) % @alignOf(f16) == 0);
        const kernel = coll.config.metric.kernel();
        if (coll.multi != null) {
            std.debug.assert(query.len > 0 and query.len % coll.config.dim == 0);
            return .{ .coll = coll, .kernel = kernel, .stored = .{ .multi = query } };
        }
        std.debug.assert(query.len == coll.config.dim);
        return switch (coll.config.datatype) {
            .float32 => .{ .coll = coll, .kernel = kernel, .stored = .{ .f32 = query } },
            .float16 => blk: {
                const out: []f16 = @alignCast(std.mem.bytesAsSlice(f16, buf[0 .. query.len * 2]));
                dist.datatype.convertToF16(out, query);
                break :blk .{ .coll = coll, .kernel = kernel, .stored = .{ .f16 = out } };
            },
            .uint8 => blk: {
                const out = buf[0..query.len];
                dist.datatype.convertToU8(out, query);
                var n2: u32 = 0;
                if (coll.config.metric == .cosine) {
                    n2 = dist.dot_i8.u8u8_native.call(out, out);
                }
                break :blk .{
                    .coll = coll,
                    .kernel = kernel,
                    .query_norm2 = @floatFromInt(n2),
                    .stored = .{ .u8 = out },
                };
            },
        };
    }

    /// The internal similarity for one candidate. Higher is better, on every
    /// path, which is what lets the result heap stay metric-agnostic.
    ///
    /// Reads the row consistently even while it is being overwritten: see
    /// `RowVersions.readConsistent`. On an append-only collection, which is every
    /// workload except a mixed read/write one, that costs a single predictable
    /// load of a flag that is in L1 by the second candidate.
    pub fn scoreNode(self: *const Probe, node: u32) f32 {
        // seq_cst pairs with `SearchGuard.begin`'s increment against
        // `beginInPlace`'s publish-then-drain; the same instruction as an
        // acquire load on x86 and AArch64, so the hot path pays nothing.
        const Read = struct {
            probe: *const Probe,
            node: u32,
            pub inline fn read(r: @This()) f32 {
                return r.probe.scoreRow(r.node);
            }
        };
        return self.coll.versions.readConsistent(.seq_cst, .{node}, Read{ .probe = self, .node = node });
    }

    fn scoreRow(self: *const Probe, node: u32) f32 {
        const space = &self.coll.space;
        return switch (self.stored) {
            .f32 => |q| dist.similarity(self.kernel, q, space.row(node)),
            .f16 => |q| similarityF16(self.kernel, q, space.rowF16(node)),
            .u8 => |q| similarityU8(self.kernel, self.coll.config.metric == .cosine, q, self.query_norm2, space.rowU8(node)),
            .multi => |q| self.coll.multi.?.maxSim(self.kernel, q, node),
        };
    }

    /// What `hnsw.Scorer.of` binds to. Named `score` on every prepared query
    /// so one constructor serves them all.
    pub fn score(ctx: *const anyopaque, node: u32) f32 {
        const self: *const Probe = @ptrCast(@alignCast(ctx));
        return self.scoreNode(node);
    }

    /// `node`'s row, so the traversal can ask for it before it scores
    /// (`hnsw.Scorer.prefetch`): whole up to `whole_row_bytes`, its first line
    /// past it. At d=1536 a row is 96 lines and a 32-neighbour list would be
    /// 3,000 prefetches for 32 that matter first; the hardware prefetcher
    /// follows the rest of a row once the kernel starts streaming it.
    ///
    /// At d=128 a row is 8 lines, and one of them left the other seven to
    /// demand misses the next hop waited on (findings 67). Whole, on sift1m
    /// through the server (2026-09-30, three runs each, the quiet two quoted):
    /// W3 1,538 and 1,950 to 2,231 and 2,302 q/s with cycles per query down
    /// about 19%, where Qdrant reads 2,008; W4 22,440 and 22,904 to 25,696
    /// and 25,717; demand fills about 12,400 to 3,000 per query. The SQ8 rule
    /// (`quantized.sq8_whole_row_bytes`), measured to the same width.
    pub fn prefetch(ctx: *const anyopaque, node: u32) void {
        const self: *const Probe = @ptrCast(@alignCast(ctx));
        prefetchStored(self.coll, node);
    }

    /// The widest row `prefetch` asks for whole: eight lines, d=128 in fp32.
    pub const whole_row_bytes: usize = 512;

    // A wider prefetch past 512 bytes was swept on 2026-11-11 (ab-1112,
    // `--probe-prefetch-bytes`, since removed) and lost everywhere: laion W4
    // -2.1% at 512 bytes and -10.6% at its whole 2 KiB row, although demand
    // DRAM per query fell 56%; dbpedia W4 -0.9% at 512. The extra hints cost
    // more than the misses they saved, as on h-and-m (decisions.md,
    // 2026-09-29). The rule above stands for every width.

    /// A node's whole stored row, for a reader that will read all of it next:
    /// quantized search's stage 2 (`--rescore-prefetch whole`), not a
    /// traversal, whose neighbours mostly lose after their first lines.
    pub fn prefetchWhole(ctx: *const anyopaque, node: u32) void {
        const self: *const Probe = @ptrCast(@alignCast(ctx));
        const row = self.coll.space.rowBytes(node);
        dist.common.prefetchRow(row.ptr, row.len);
    }
};

/// Compare two stored rows, without converting either.
///
/// The index builder's question, and it never involves an fp32 query: both
/// operands are already in the storage type, so the comparison happens there.
pub fn scoreStored(coll: *const Collection, a: u32, b: u32) f32 {
    // The build runs on its own thread while ingest continues, so both rows can
    // be overwritten underneath it. A torn read here is not a wrong score for
    // one query, it is a wrong edge baked into the graph until the next
    // rebuild, which is the more expensive kind of wrong.
    //
    // Builder threads hold no `SearchGuard`, so `beginInPlace`'s drain does
    // not wait for them: the very first overwrite can tear a row under a
    // builder that read the flag as clear. That is tolerated rather than
    // guarded because the row is on `overwrite_log`, so the graph is
    // published counting it as pending (`overwritten_since_build`) and the
    // codes are re-encoded from the arena at publish; the wrong edge is
    // exactly the one a post-publish overwrite would have left, and the
    // rebuild rule already covers that.
    const Read = struct {
        coll: *const Collection,
        a: u32,
        b: u32,
        pub inline fn read(r: @This()) f32 {
            return scoreStoredRaw(r.coll, r.a, r.b);
        }
    };
    return coll.versions.readConsistent(.acquire, .{ a, b }, Read{ .coll = coll, .a = a, .b = b });
}

fn scoreStoredRaw(coll: *const Collection, a: u32, b: u32) f32 {
    const space = &coll.space;
    const kernel = coll.config.metric.kernel();
    if (coll.multi) |*m| return m.maxSimStored(kernel, a, b);
    return switch (coll.config.datatype) {
        .float32 => dist.similarity(kernel, space.row(a), space.row(b)),
        .float16 => similarityF16(kernel, space.rowF16(a), space.rowF16(b)),
        .uint8 => blk: {
            const ra = space.rowU8(a);
            const cosine = coll.config.metric == .cosine;
            const na: f32 = if (cosine) @floatFromInt(dist.dot_i8.u8u8_native.call(ra, ra)) else 0;
            break :blk similarityU8(kernel, cosine, ra, na, space.rowU8(b));
        },
    };
}

/// One comparison of two f16 rows (a query converted to f16 is one), the
/// query path's and the build's.
inline fn similarityF16(kernel: dist.Kernel, a: []const f16, b: []const f16) f32 {
    return switch (kernel) {
        .dot => dist.dot_f16.dot_native.call(a, b),
        .euclid => dist.dot_f16.euclid_native.call(a, b),
        .manhattan => dist.dot_f16.manhattan_native.call(a, b),
    };
}

/// One comparison of two u8 rows, the query path's and the build's.
/// `a_norm2` is `Σa²`, which a query computes once and the build per pair;
/// only cosine reads it.
///
/// Cosine is the only metric that does not collapse to a kernel here: with
/// no ingest normalisation the divisor has to be computed, so this is
/// Qdrant's `cosine_similarity_bytes` including its zero-norm case, which
/// returns 0 rather than a NaN. `Σb²` is a dot product with itself, so it
/// uses the same vector kernel: it was a scalar loop, on the per-candidate
/// path, immediately below a call that was not.
inline fn similarityU8(kernel: dist.Kernel, cosine: bool, a: []const u8, a_norm2: f32, b: []const u8) f32 {
    if (kernel == .dot and cosine) {
        const d: f32 = @floatFromInt(dist.dot_i8.u8u8_native.call(a, b));
        const b_norm2: f32 = @floatFromInt(dist.dot_i8.u8u8_native.call(b, b));
        if (a_norm2 == 0 or b_norm2 == 0) return 0;
        return d / @sqrt(a_norm2 * b_norm2);
    }
    return switch (kernel) {
        .dot => @floatFromInt(dist.dot_i8.u8u8_native.call(a, b)),
        .euclid => @floatFromInt(dist.dot_i8.euclid_u8_native.call(a, b)),
        .manhattan => @floatFromInt(dist.dot_i8.manhattan_u8_native.call(a, b)),
    };
}

/// `Probe.prefetch`'s rule, for any reader of a stored row in a traversal:
/// whole up to `Probe.whole_row_bytes`, its first line past it. `inline`
/// because `Probe.prefetch` is the query path's per-neighbour hook, where one
/// extra load and branch read as +3% instructions per query (laion 1111), so
/// it must compile to what it was before the rule was shared.
inline fn prefetchStored(coll: *const Collection, node: u32) void {
    const row = coll.space.rowBytes(node);
    if (row.len <= Probe.whole_row_bytes)
        dist.common.prefetchRow(row.ptr, row.len)
    else
        @prefetch(row.ptr, .{ .rw = .read, .locality = 3, .cache = .data });
}

pub fn scorerFor(coll: *const Collection) build_hnsw.Scorer {
    const S = struct {
        fn prefetch(ctx: *const anyopaque, node: u32) void {
            prefetchStored(@ptrCast(@alignCast(ctx)), node);
        }
    };
    return .{
        .ctx = @ptrCast(coll),
        .between = storedBetween,
        .prefetch = if (coll.build_prefetch) S.prefetch else null,
    };
}

/// `scoreStored` as a `build_hnsw.Scorer` callback over a collection: the
/// fp32 build's `between`, and the SQ8 build's `select`.
fn storedBetween(ctx: *const anyopaque, a: u32, b: u32) f32 {
    const c: *const Collection = @ptrCast(@alignCast(ctx));
    return scoreStored(c, a, b);
}

/// The build's `between` over a quantized store's codes: binary (dot,
/// cosine) with the sign dot the traversal uses (`quant.binary.signDot`),
/// and SQ8 (dot, cosine, euclid) searched on its codes with its stored edges
/// chosen on fp32 (`Scorer.select`). Null otherwise, and the build scores
/// fp32 (`scorerFor`).
///
/// Measured through the server on dbpedia-100K (d=1536, two builds each,
/// 2026-09-30), recall@10 at `ef` 128:
///
/// | store  | graph      | build           | recall            |
/// |--------|------------|-----------------|-------------------|
/// | binary | fp32       | 16.4 s          | 0.9655, 0.9678    |
/// | binary | codes      | 3.4 s           | 0.9655, 0.9654    |
/// | SQ8    | fp32       | 16.0, 15.7 s    | 0.9794 to 0.9801  |
/// | SQ8    | codes      | 8.6 s           | 0.9781, 0.9783    |
/// | SQ8    | hybrid     | 9.5, 9.6 s      | 0.9816, 0.9794    |
///
/// SQ8 on codes alone lost 0.0018 beyond a 0.0001 spread, and choosing the
/// edges on fp32 took it back. Binary's selection stays on codes: its
/// recall already sits inside the fp32 graphs' spread.
///
/// SQ8 is reconstructed from the row sums the store keeps (`RowStats`), with
/// `x = lo + α·c` per component: `Σxy = d·lo² + lo·α·(Σa + Σb) + α²·Σab` and
/// `Σ(x − y)² = α²·(Σa² − 2Σab + Σb²)`, `Σab` one `u8 × u8` kernel call.
pub const CodeScorer = struct {
    store: *const quantized.Store,
    euclid: bool,

    pub fn bind(self: *CodeScorer, coll: *const Collection, store: *const quantized.Store) ?build_hnsw.Scorer {
        const kernel = coll.config.metric.kernel();
        if (kernel == .manhattan) return null;
        self.* = .{ .store = store, .euclid = kernel == .euclid };
        return switch (store.*) {
            // Searched on codes, edges chosen on fp32 (`Scorer.select`).
            .scalar => .{ .ctx = @ptrCast(self), .between = sq8, .select_ctx = @ptrCast(coll), .select = storedBetween },
            .binary => if (kernel == .dot) .{ .ctx = @ptrCast(self), .between = binary } else null,
            // TurboQuant builds on fp32 until it has a code-to-code score
            // (Qdrant's symmetric TQ+ form).
            .none, .product, .turbo => null,
        };
    }

    pub fn sq8(ctx: *const anyopaque, a: u32, b: u32) f32 {
        const self: *const CodeScorer = @ptrCast(@alignCast(ctx));
        const s = &self.store.scalar;
        const ab: f32 = @floatFromInt(dist.dot_i8.u8u8_native.call(s.row(a), s.row(b)));
        const sa = s.stats[a];
        const sb = s.stats[b];
        const alpha = s.params.alpha;
        if (self.euclid) {
            const sq: f32 = @as(f32, @floatFromInt(sa.sq)) + @as(f32, @floatFromInt(sb.sq)) - 2 * ab;
            return -(alpha * alpha * sq);
        }
        const lo = s.params.lo;
        const d: f32 = @floatFromInt(s.dim);
        const sums: f32 = @as(f32, @floatFromInt(sa.sum)) + @as(f32, @floatFromInt(sb.sum));
        return d * lo * lo + lo * alpha * sums + alpha * alpha * ab;
    }

    fn binary(ctx: *const anyopaque, a: u32, b: u32) f32 {
        const self: *const CodeScorer = @ptrCast(@alignCast(ctx));
        const bin = &self.store.binary;
        return quant_mod.binary.signDot(bin.dim, bin.codes.rowConst(a), bin.codes.rowConst(b));
    }
};

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const heap = @import("../heap.zig");
const Candidate = heap.Candidate;
const Metric = dist.Metric;
const exact_scan = @import("exact_scan.zig");
const bruteForce = exact_scan.bruteForce;
const index_build = @import("index_build.zig");
const buildIndex = index_build.buildIndex;
const makeCollection = collection.makeCollection;
const makeCollectionDt = collection.makeCollectionDt;
const testing = std.testing;
const tu = @import("../testing_util.zig");

test "§6.4 stride is padded to 64 bytes and padding is zeroed" {
    try testing.expectEqual(@as(usize, 3072), strideFor(768, .float32)); // already aligned
    try testing.expectEqual(@as(usize, 6144), strideFor(1536, .float32));
    try testing.expectEqual(@as(usize, 512), strideFor(128, .float32));
    // d=100 fp32 is 400 bytes -> 448. This is where padding is real.
    try testing.expectEqual(@as(usize, 448), strideFor(100, .float32));

    // A narrower element is a narrower row, which is the entire point of the
    // datatype: the same collection touches half or a quarter of the cache
    // lines per candidate.
    try testing.expectEqual(@as(usize, 1536), strideFor(768, .float16));
    try testing.expectEqual(@as(usize, 768), strideFor(768, .uint8));
    // Padding still applies, and still to 64 bytes rather than to the element.
    try testing.expectEqual(@as(usize, 256), strideFor(100, .float16));
    try testing.expectEqual(@as(usize, 128), strideFor(100, .uint8));

    var c = try makeCollection(100, .dot, 8);
    defer c.deinit();

    var v: [100]f32 = undefined;
    @memset(&v, 1.0);
    _ = try c.upsert(.{ .num = 0 }, &v);

    // Bytes past the vector, within the stride, must be zero, the kernels read
    // whole rows and garbage here would contribute to every score.
    const start = c.space.stride * 0;
    const pad = c.space.arena[start + 400 .. start + 448];
    for (pad) |b| try testing.expectEqual(@as(u8, 0), b);
}

test "padding stays zeroed after an update-in-place overwrites a row" {
    // The case a one-shot @memset at init would miss: row 0 is written twice,
    // and the second vector must not leave the first one's bytes in the pad.
    var c = try makeCollection(100, .dot, 8);
    defer c.deinit();

    var v: [100]f32 = undefined;
    @memset(&v, 3.0);
    _ = try c.upsert(.{ .num = 7 }, &v);
    @memset(&v, 5.0);
    _ = try c.upsert(.{ .num = 7 }, &v);

    const pad = c.space.arena[400..448];
    for (pad) |b| try testing.expectEqual(@as(u8, 0), b);
    try testing.expectEqual(@as(usize, 1), c.count());
}

test "§8.6 metamorphic: score(x,x) is maximal for every metric" {
    for ([_]Metric{ .dot, .cosine, .euclid, .manhattan }) |m| {
        var c = try makeCollection(32, m, 64);
        defer c.deinit();

        var prng = std.Random.DefaultPrng.init(0x5e1f);
        const rnd = prng.random();
        try tu.upsertRandom(&c, rnd, 32, 0, 20);

        // Query with a stored vector; it must come back first.
        const target: u32 = 7;
        var q: [32]f32 = undefined;
        @memcpy(&q, c.space.row(target));

        var top_storage: [5]Candidate = undefined;
        var top = heap.TopK.init(&top_storage, 5);
        // Already in stored form, so no prepareQuery: normalising a normalised
        // vector is a no-op for the short-circuit but this keeps the test exact.
        bruteForce(&c, &q, &top);
        const got = top.finish();
        try testing.expectEqual(target, got[0].id);
    }
}

test "a quantized build searches on codes, SQ8 choosing its edges on fp32, and the SQ8 code score is sound" {
    const dim = 64;
    var prng = std.Random.DefaultPrng.init(0xc0de);
    const rnd = prng.random();
    inline for (.{ quant_mod.Mode{ .binary = .one }, quant_mod.Mode.scalar }) |mode| {
        var c = try makeCollection(dim, .dot, 256);
        defer c.deinit();
        c.quant_mode = mode;
        try tu.upsertRandom(&c, rnd, dim, 0, 200);
        try buildIndex(&c, .serial, 1);
        const store = c.quant.load(.acquire).?;
        var cs: CodeScorer = undefined;
        const bound = cs.bind(&c, store);
        switch (mode) {
            .binary => try testing.expect(bound != null and bound.?.select == null),
            .scalar => {
                // Searched on codes, edges chosen on fp32.
                try testing.expect(bound != null and bound.?.select != null);
                // The kept SQ8 score tracks fp32's dot: rank agreement over
                // pairs against one base row.
                cs = .{ .store = store, .euclid = false };
                var agree: usize = 0;
                var pairs: usize = 0;
                for (1..60) |i| for (i + 1..60) |j| {
                    const qi = CodeScorer.sq8(@ptrCast(&cs), 0, @intCast(i));
                    const qj = CodeScorer.sq8(@ptrCast(&cs), 0, @intCast(j));
                    const ei = scoreStoredRaw(&c, 0, @intCast(i));
                    const ej = scoreStoredRaw(&c, 0, @intCast(j));
                    pairs += 1;
                    if ((qi > qj) == (ei > ej)) agree += 1;
                };
                try testing.expect(@as(f64, @floatFromInt(agree)) / @as(f64, @floatFromInt(pairs)) > 0.95);
            },
            else => unreachable,
        }
    }
    // Euclid has no binary code score.
    var e = try makeCollection(dim, .euclid, 16);
    defer e.deinit();
    e.quant_mode = .{ .binary = .one };
    var v: [dim]f32 = @splat(1);
    for (0..4) |i| _ = try e.upsert(.{ .num = i }, &v);
    try buildIndex(&e, .serial, 1);
    var cs: CodeScorer = undefined;
    try testing.expect(cs.bind(&e, e.quant.load(.acquire).?) == null);
}

test "fp32 rows are prefetched whole up to eight lines, and by their first past it" {
    // sift1m's 512-byte rows whole; laion's 2 KB and wider by their first line.
    try testing.expect(strideFor(128, .float32) <= Probe.whole_row_bytes);
    try testing.expect(strideFor(512, .float32) > Probe.whole_row_bytes);
    inline for (.{ 128, 512 }) |dim| {
        var c = try makeCollection(dim, .euclid, 16);
        defer c.deinit();
        var v: [dim]f32 = @splat(1);
        for (0..8) |i| _ = try c.upsert(.{ .num = i }, &v);
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &v, &buf);
        for (0..8) |i| Probe.prefetch(@ptrCast(&probe), @intCast(i));
    }
}

test "a narrow datatype is a narrower arena, which is the whole point" {
    const dim = 768;
    var wide = try makeCollectionDt(dim, .dot, .float32, 1000);
    defer wide.deinit();
    var half = try makeCollectionDt(dim, .dot, .float16, 1000);
    defer half.deinit();
    var byte = try makeCollectionDt(dim, .dot, .uint8, 1000);
    defer byte.deinit();

    // §5.2's table: 3072 B/vector fp32, 1536 fp16, 768 uint8 at d=768.
    try testing.expectEqual(@as(usize, 3072), wide.space.stride);
    try testing.expectEqual(@as(usize, 1536), half.space.stride);
    try testing.expectEqual(@as(usize, 768), byte.space.stride);
    try testing.expectEqual(wide.space.arena.len / 2, half.space.arena.len);
    try testing.expectEqual(wide.space.arena.len / 4, byte.space.arena.len);
}

test "uint8 cosine scores match qdrant's formula, including its zero-norm case" {
    var c = try makeCollectionDt(4, .cosine, .uint8, 8);
    defer c.deinit();

    var a = [_]f32{ 3, 4, 0, 0 };
    var b = [_]f32{ 6, 8, 0, 0 }; // same direction, twice the length
    var z = [_]f32{ 0, 0, 0, 0 };
    _ = try c.upsert(.{ .num = 1 }, &a);
    const same_dir = try c.upsert(.{ .num = 2 }, &b);
    const zero = try c.upsert(.{ .num = 3 }, &z);

    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const q = [_]f32{ 3, 4, 0, 0 };
    const probe = Probe.init(&c, &q, &buf);

    // Parallel vectors: cosine 1.0 regardless of length, which is the property
    // that would have been destroyed by normalising into bytes.
    try testing.expectApproxEqAbs(@as(f32, 1.0), probe.scoreNode(same_dir), 1e-6);

    // `cosine_similarity_bytes` returns 0.0 for a zero norm rather than a NaN,
    // and a NaN here would poison the result heap's ordering.
    try testing.expectEqual(@as(f32, 0.0), probe.scoreNode(zero));
}

test "uint8 dot, euclid and manhattan are exact integers, not approximations" {
    var prng = std.Random.DefaultPrng.init(0x8b17);
    const rnd = prng.random();
    const dim = 96;

    for ([_]Metric{ .dot, .euclid, .manhattan }) |m| {
        var c = try makeCollectionDt(dim, m, .uint8, 16);
        defer c.deinit();

        var row: [dim]f32 = undefined;
        var qv: [dim]f32 = undefined;
        for (&row, &qv) |*x, *y| {
            x.* = @floatFromInt(rnd.int(u8));
            y.* = @floatFromInt(rnd.int(u8));
        }
        const off = try c.upsert(.{ .num = 1 }, &row);

        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &qv, &buf);

        var want: i32 = 0;
        for (row, qv) |x, y| {
            const a: i32 = @intFromFloat(x);
            const b: i32 = @intFromFloat(y);
            switch (m) {
                .dot => want += a * b,
                .euclid => want -= (a - b) * (a - b),
                .manhattan => want -= @intCast(@abs(a - b)),
                .cosine => unreachable,
            }
        }
        // Integer arithmetic end to end: exact equality, not a tolerance.
        try testing.expectEqual(@as(f32, @floatFromInt(want)), probe.scoreNode(off));
    }
}

test "float16 search finds the same neighbours as fp32 on data f16 can hold" {
    // f16 has an 11-bit significand, so this uses values it represents
    // exactly-ish and asks for the *ranking* to survive, which is what a
    // storage datatype has to promise.
    const dim = 64;
    const n = 300;
    var prng = std.Random.DefaultPrng.init(0x1f16);
    const rnd = prng.random();

    var wide = try makeCollectionDt(dim, .euclid, .float32, 512);
    defer wide.deinit();
    var half = try makeCollectionDt(dim, .euclid, .float16, 512);
    defer half.deinit();

    var vecs: [n][dim]f32 = undefined;
    for (&vecs, 0..) |*v, i| {
        for (v) |*x| x.* = rnd.floatNorm(f32);
        _ = try wide.upsert(.{ .num = i }, v);
        _ = try half.upsert(.{ .num = i }, v);
    }

    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var wb: [8]Candidate = undefined;
    var hb: [8]Candidate = undefined;
    var w_top = heap.TopK.init(&wb, 5);
    var h_top = heap.TopK.init(&hb, 5);
    bruteForce(&wide, &q, &w_top);
    bruteForce(&half, &q, &h_top);

    const wr = w_top.finish();
    const hr = h_top.finish();
    try testing.expectEqual(wr.len, hr.len);
    // The nearest neighbour must survive the storage conversion; the tail of
    // the list may reorder where f16 rounds two candidates together, and
    // pretending otherwise would make this test a lie about precision.
    try testing.expectEqual(wr[0].id, hr[0].id);
    var agree: usize = 0;
    for (hr) |h| {
        for (wr) |w| {
            if (w.id == h.id) agree += 1;
        }
    }
    try testing.expect(agree >= 4);
}
