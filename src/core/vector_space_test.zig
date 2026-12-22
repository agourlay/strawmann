const collection = @import("collection.zig");
const arena = @import("vector_space.zig");
const strideFor = arena.strideFor;
const VectorSpace = arena.VectorSpace;
const storage = @import("storage.zig");
const Probe = collection.Scoring.Probe;
const CodeScorer = collection.Scoring.CodeScorer;
const std = @import("std");
const dist = @import("../dist/dist.zig");
const quant_mod = @import("../quant/quant.zig");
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
        const store = &c.index.quant.load(.acquire).?.store;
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
                    const ei = collection.scoreStored(&c, 0, @intCast(i));
                    const ej = collection.scoreStored(&c, 0, @intCast(j));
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
    try testing.expect(cs.bind(&e, &e.index.quant.load(.acquire).?.store) == null);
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

test "an arena its filesystem cannot hold is refused and leaves no file" {
    // The file kept the blocks a partial `fallocate` got it, on a full disk.
    var pbuf: [128]u8 = undefined;
    const path = try std.mem.print(&pbuf, "/dev/shm/strawmann-{d}-arena.bin", .{std.os.linux.getpid()});
    defer storage.removeFile(path);
    // A host without a writable tmpfs there cannot show the difference.
    storage.closeFd(storage.openSized(path, 4096, true) catch return error.SkipZigTest);
    try testing.expectError(error.WriteFailed, VectorSpace.initMapped(4, .float32, 1 << 44, .dot, path, .cold));
    try testing.expectError(error.FileNotFound, storage.openSized(path, 0, false));
}
