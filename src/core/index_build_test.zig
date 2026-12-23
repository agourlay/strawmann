const std = @import("std");
const storage = @import("storage.zig");
const hnsw = @import("../index/hnsw.zig");
const quant_mod = @import("../quant/quant.zig");
const Collection = collection.Collection;
const publishedGraph = collection.publishedGraph;
const scorerFor = vector_space.scorerFor;
const liveInsert = @import("collection_state.zig").liveInsert;
const rebuild_ratio = @import("published_index.zig").rebuild_ratio;
const needsRebuild = @import("collection_state.zig").needsRebuild;
const vacuumDue = @import("collection_state.zig").vacuumDue;
const build = @import("index_build.zig");
const drain_chunk = build.drain_chunk;
const drainChunk = build.drainChunk;
const collection = @import("collection.zig");
const vector_space = collection.Scoring;
const reclaimRetired = build.reclaimRetired;
const BuildMode = build.BuildMode;
const buildIndex = build.buildIndex;
const invalidateIndex = build.invalidateIndex;
const drainTail = build.drainTail;
const heap = @import("../heap.zig");
const Candidate = heap.Candidate;
const IndexState = collection.IndexState;
const Probe = vector_space.Probe;
const SearchGuard = collection.SearchGuard;
const SearchPath = collection.SearchPath;
const Status = collection.Status;
const exact_scan = @import("exact_scan.zig");
const bruteForce = exact_scan.bruteForce;
const build_options = @import("build_options");
const choosePath = collection.choosePath;
const makeCollection = collection.makeCollection;
const payload_mod = @import("payload.zig");
const search = collection.search;
const searchFiltered = collection.searchFiltered;
const testing = std.testing;
const tu = @import("../testing_util.zig");
const wire = @import("../wire.zig");

test "stepping aside for a rebuild leaves a build that has started alone" {
    var idx = try @import("published_index.zig").Index.init(testing.allocator, 1);
    defer idx.deinit(testing.allocator);
    idx.state.store(.building, .release);
    idx.stepAside();
    try testing.expectEqual(.building, idx.state.load(.acquire));
    idx.state.store(.ready, .release);
    idx.stepAside();
    try testing.expectEqual(.absent, idx.state.load(.acquire));
}

test "a build links payload blocks for an indexed value past the threshold, unless payload_m is 0" {
    const dim = 8;
    const n = 2000;
    var prng = std.Random.DefaultPrng.init(0xb10c);
    const rnd = prng.random();
    for ([_]?usize{ null, 0 }) |pm| {
        var c = try makeCollection(dim, .euclid, n + 16);
        defer c.deinit();
        c.config.hnsw_payload_m = pm;
        // 32 bytes a vector: 1 KB is 32 points. Forty values of 50 points
        // each are blocks, under the percolation cap (`maxPayloadBlock`,
        // about 400 points here); "rare" (8 points) is not.
        c.config.hnsw_full_scan_threshold_kb = 1;
        var ebuf: [64]u8 = undefined;
        var nbuf: [8]u8 = undefined;
        var v: [dim]f32 = undefined;
        for (0..n + 8) |i| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            var w = wire.Writer.init(&ebuf);
            const entry = try w.beginNested(3, 2);
            try w.writeStringField(1, "k");
            const val = try w.beginNested(2, 2);
            const kw = if (i >= n) "rare" else try std.mem.print(&nbuf, "v{d}", .{i % 40});
            try w.writeStringField(payload_mod.value_string, kw);
            try w.endNested(val);
            try w.endNested(entry);
            _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
        }
        try c.createPayloadIndex("k", .keyword);
        // Each block is linked with the payload lock released, so a payload
        // write is not held up for the whole phase.
        const Hook = struct {
            var blocks: usize = 0;
            var held: usize = 0;
            fn f(coll: *Collection) void {
                blocks += 1;
                if (coll.payload.index_lock.readers.load(.acquire) != 0) held += 1;
            }
        };
        Hook.blocks = 0;
        Hook.held = 0;
        c.payload_link_hook = Hook.f;
        try buildIndex(&c, .serial, 1);
        c.payload_link_hook = null;
        try testing.expectEqual(@as(usize, 0), Hook.held);
        const g = publishedGraph(&c).?;
        if (pm == null) {
            try testing.expectEqual(@as(usize, 40), Hook.blocks);
            var links: usize = 0;
            for (0..n) |i| {
                for (g.payloadLinks(@intCast(i))) |l| {
                    // A block's links stay inside its value.
                    try testing.expect(l < n and l % 40 == i % 40);
                    links += 1;
                }
            }
            try testing.expect(links > 0);
            for (n..n + 8) |i| try testing.expectEqual(@as(usize, 0), g.payloadLinks(@intCast(i)).len);
        } else {
            try testing.expectEqual(@as(usize, 0), g.payload_links.len);
        }
    }
}

test "a live insert into an m 0 graph leaves the point to the tail" {
    var c = try makeCollection(8, .euclid, 64);
    defer c.deinit();
    c.config.hnsw_m = 0;
    var prng = std.Random.DefaultPrng.init(0x11fe);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 32);
    try buildIndex(&c, .serial, 1);
    try tu.upsertRandom(&c, rnd, 8, 32, 1);
    liveInsert(&c, 32);
    try testing.expectEqual(@as(usize, 32), c.index.graph_count.load(.acquire));
}

test "m 0 builds no main graph, links each tenant as its own, and a tenant's walk finds its neighbours" {
    const dim = 8;
    const n = 2000;
    const tenants = 4;
    var prng = std.Random.DefaultPrng.init(0x7e4a);
    const rnd = prng.random();
    var c = try makeCollection(dim, .euclid, n);
    defer c.deinit();
    c.config.hnsw_m = 0;
    c.config.hnsw_payload_m = 16;
    c.config.hnsw_full_scan_threshold_kb = 1; // 32 points: every tenant is a block
    var ebuf: [64]u8 = undefined;
    var nbuf: [8]u8 = undefined;
    var v: [dim]f32 = undefined;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        var w = wire.Writer.init(&ebuf);
        const entry = try w.beginNested(3, 2);
        try w.writeStringField(1, "tenant");
        const val = try w.beginNested(2, 2);
        try w.writeStringField(payload_mod.value_string, try std.mem.print(&nbuf, "t{d}", .{i % tenants}));
        try w.endNested(val);
        try w.endNested(entry);
        _ = try c.upsertWithPayload(.{ .num = i }, &v, w.written(), 3);
    }
    try c.createPayloadIndex("tenant", .keyword);
    try buildIndex(&c, .parallel, 2);
    const g = publishedGraph(&c).?;
    try testing.expectEqual(@as(usize, 0), g.level0.len);
    try testing.expectEqual(@as(usize, n), g.count);
    // A tenant of 500 is past the percolation cap a main graph would set
    // (`maxPayloadBlock`), and is linked all the same.
    for (0..n) |i| {
        const links = g.payloadLinks(@intCast(i));
        try testing.expect(links.len > 0);
        for (links) |l| try testing.expectEqual(i % tenants, l % tenants);
    }
    // The drainer links nothing into a graph with no stride, and the build's
    // quality line, which reads level 0, is skipped (it crashed the server).
    try testing.expect(!drainChunk(&c, 1));
    build.logGraphQuality(testing.allocator, g);

    const Tenant = struct {
        t: u32,
        fn pred(ctx: *const anyopaque, node: u32) bool {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            return node % tenants == self.t;
        }
    };
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 64);
    defer scratch.deinit(testing.allocator);
    var hits: usize = 0;
    const queries = 20;
    for (0..queries) |qi| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);
        const t = Tenant{ .t = @intCast(qi % tenants) };
        var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
        const probe = Probe.init(&c, &q, &buf);
        const idx = hnsw.Index{ .graph = g, .scorer = .of(&probe) };
        var got_store: [10]Candidate = undefined;
        var got = heap.TopK.init(&got_store, 10);
        idx.searchFiltered(64, &scratch, &got, .{ .ctx = @ptrCast(&t), .pred = Tenant.pred });
        // An unfiltered walk has nothing to follow: the caller scans.
        var none_store: [10]Candidate = undefined;
        var none = heap.TopK.init(&none_store, 10);
        idx.searchFiltered(64, &scratch, &none, null);
        try testing.expectEqual(@as(usize, 0), none.len);

        var truth_store: [10]Candidate = undefined;
        var truth = heap.TopK.init(&truth_store, 10);
        var node: u32 = t.t;
        while (node < n) : (node += tenants) truth.push(.{ .id = node, .score = idx.scorer.call(idx.scorer.ctx, node) });
        const found = got.finish();
        for (found) |f| try testing.expectEqual(@as(u32, t.t), f.id % tenants);
        for (truth.finish()) |want| {
            for (found) |f| {
                if (f.id == want.id) hits += 1;
            }
        }
    }
    try testing.expect(hits * 100 >= queries * 10 * 95);
}

test "index build flips the collection to Green and search uses the graph" {
    var c = try makeCollection(16, .euclid, 2048);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xbeef11);
    const rnd = prng.random();
    const n = 1000;
    try tu.upsertRandom(&c, rnd, 16, 0, n);

    // Before the build: no graph, count not indexed.
    try testing.expectEqual(IndexState.absent, c.index.state.load(.acquire));
    try testing.expectEqual(@as(usize, 0), c.index.graph_count.load(.acquire));

    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, n), c.index.graph_count.load(.acquire));
    try testing.expect(c.index.graph != null);

    // And the graph path agrees with brute force on most queries.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 2048, 256);
    defer scratch.deinit(testing.allocator);

    var hits: usize = 0;
    const queries = 100;
    const k = 10;
    for (0..queries) |_| {
        var q: [16]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var tb: [k]Candidate = undefined;
        var truth = heap.TopK.init(&tb, k);
        bruteForce(&c, &q, &truth);
        const t = truth.finish();

        var gb: [k]Candidate = undefined;
        var got = heap.TopK.init(&gb, k);
        search(&c, &q, 128, .approximate, &scratch, &got);
        hits += tu.countShared(got.finish(), t);
    }
    const recall = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(queries * k));
    try testing.expect(recall > 0.95);
}

test "a vacuum leaves the deleted points out of the graph, at Qdrant's threshold" {
    var c = try makeCollection(8, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x7ac);
    const rnd = prng.random();
    const n = 2000;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);

    // A tenth deleted: under Qdrant's default 0.2, so no vacuum.
    for (0..n / 10) |i| _ = c.delete(.{ .num = i * 10 });
    try testing.expect(!vacuumDue(&c));
    try testing.expectEqual(Status.green, c.status());
    // Exactly a fifth: Qdrant compares strictly, so not yet.
    for (0..n / 10) |i| _ = c.delete(.{ .num = i * 10 + 1 });
    try testing.expect(!vacuumDue(&c));
    // One more: due, and the collection is Yellow until it has run.
    _ = c.delete(.{ .num = 2 });
    try testing.expect(vacuumDue(&c));
    try testing.expectEqual(Status.yellow, c.status());
    try buildIndex(&c, .parallel, 2);
    try testing.expect(!vacuumDue(&c));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 0), c.index.deleted_since_build.load(.acquire));

    // Nothing links a tombstone, and none is the entry point.
    const g = publishedGraph(&c).?;
    try testing.expect(!c.deleted.isSet(g.entry_point));
    for (0..n) |i| {
        if (c.deleted.isSet(i)) {
            try testing.expect(c.index.unlinked.isSet(i));
            try testing.expectEqual(hnsw.empty_neighbour, g.level0Slice(@intCast(i))[0]);
        }
        for (g.level0Slice(@intCast(i))) |nb| {
            if (nb == hnsw.empty_neighbour) break;
            try testing.expect(!c.deleted.isSet(nb));
        }
    }

    // And every live point is still found: its own vector's top-1.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 64);
    defer scratch.deinit(testing.allocator);
    var buf: [8]f32 = undefined;
    var hits: usize = 0;
    var live: usize = 0;
    for (0..n) |i| {
        if (c.deleted.isSet(i)) continue;
        live += 1;
        var gb: [1]Candidate = undefined;
        var got = heap.TopK.init(&gb, 1);
        search(&c, c.space.readInto(@intCast(i), &buf), 64, .approximate, &scratch, &got);
        if (got.len == 1 and got.items[0].id == i) hits += 1;
    }
    try testing.expect(hits * 100 >= live * 99);
}

test "a zero deleted threshold vacuums after the first deletion, not before" {
    var c = try makeCollection(8, .euclid, 4096);
    defer c.deinit();
    c.config.deleted_threshold = 0;
    c.config.vacuum_min_vector_number = 100;
    var prng = std.Random.DefaultPrng.init(0x7ae);
    try tu.upsertRandom(&c, prng.random(), 8, 0, 112);
    try buildIndex(&c, .parallel, 2);
    try testing.expect(!vacuumDue(&c));
    try testing.expectEqual(Status.green, c.status());
    _ = c.delete(.{ .num = 5 });
    try testing.expect(vacuumDue(&c));
    try buildIndex(&c, .parallel, 2);
    try testing.expect(!vacuumDue(&c));
    try testing.expectEqual(Status.green, c.status());
}

test "a point the vacuum left out comes back at the tail; one deleted since, in place" {
    var c = try makeCollection(8, .euclid, 4096);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7ad);
    const rnd = prng.random();
    const n = 200;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .parallel, 2); // the vacuum
    try testing.expect(c.index.unlinked.isSet(0));

    // Left out: a new offset, the old one stays a tombstone, and it is found.
    var v = [_]f32{ 9, 9, 9, 9, 9, 9, 9, 9 };
    try testing.expectEqual(@as(u32, n), try c.upsert(.{ .num = 0 }, &v));
    try testing.expectEqual(@as(?u32, n), c.id_space.lookup(.{ .num = 0 }));
    try testing.expect(c.deleted.isSet(0));
    try testing.expectEqual(@as(usize, n / 2 + 1), c.count());
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 64);
    defer scratch.deinit(testing.allocator);
    var gb: [1]Candidate = undefined;
    var got = heap.TopK.init(&gb, 1);
    search(&c, &v, 64, .approximate, &scratch, &got);
    try testing.expectEqual(@as(u32, n), got.items[0].id);
    // Deleting it again and upserting once more lands it in place: the
    // tail offset was never left out of a graph.
    try testing.expect(c.delete(.{ .num = 0 }));
    try testing.expectEqual(@as(u32, n), try c.upsert(.{ .num = 0 }, &v));

    // Deleted after the vacuum, so still linked: revived in place.
    try testing.expect(c.delete(.{ .num = n - 1 }));
    try testing.expectEqual(@as(usize, 1), c.index.deleted_since_build.load(.acquire));
    try testing.expectEqual(@as(u32, n - 1), try c.upsert(.{ .num = n - 1 }, &v));
    try testing.expectEqual(@as(usize, 0), c.index.deleted_since_build.load(.acquire));
}

test "a point the vacuum left out is revived in place at full capacity, and the next build links it" {
    const n = 200;
    var c = try makeCollection(8, .euclid, n);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7af);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .parallel, 2); // the vacuum
    try testing.expect(c.index.unlinked.isSet(0));

    // No tail to move to: an update of a known point still succeeds.
    var v = [_]f32{ 9, 9, 9, 9, 9, 9, 9, 9 };
    try testing.expectEqual(@as(u32, 0), try c.upsert(.{ .num = 0 }, &v));
    try testing.expect(!c.deleted.isSet(0));
    try testing.expectEqual(@as(usize, 0), c.index.deleted_since_build.load(.acquire));
    try testing.expectEqual(@as(usize, n / 2 + 1), c.count());
    // No search reaches it, so that build is due now, unless it goes again.
    try testing.expect(needsRebuild(&c));
    try testing.expectEqual(.yellow, c.status());
    try testing.expect(c.delete(.{ .num = 0 }));
    try testing.expectEqual(@as(usize, 0), c.index.revived_unlinked.load(.acquire));
    try testing.expectEqual(@as(u32, 0), try c.upsert(.{ .num = 0 }, &v));

    // The next build is a whole one, links it, and it is no longer unlinked.
    try buildIndex(&c, .parallel, 2);
    try testing.expect(!needsRebuild(&c));
    try testing.expect(!c.index.unlinked.isSet(0));
    try testing.expect(c.index.unlinked.isSet(1));
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 64);
    defer scratch.deinit(testing.allocator);
    var gb: [1]Candidate = undefined;
    var got = heap.TopK.init(&gb, 1);
    search(&c, &v, 64, .approximate, &scratch, &got);
    try testing.expectEqual(@as(u32, 0), got.items[0].id);
}

test "a point left out by a build and revived in place while it runs makes another due" {
    const n = 200;
    var c = try makeCollection(8, .euclid, n);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7b0);
    try tu.upsertRandom(&c, prng.random(), 8, 0, n);
    try buildIndex(&c, .parallel, 2);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    c.build_hook = struct {
        fn revive(coll: *Collection) void {
            var v = [_]f32{ 9, 9, 9, 9, 9, 9, 9, 9 };
            _ = coll.upsert(.{ .num = 0 }, &v) catch unreachable;
        }
    }.revive;
    try buildIndex(&c, .parallel, 2); // the vacuum
    c.build_hook = null;
    try testing.expectEqual(@as(usize, 1), c.index.revived_unlinked.load(.acquire));
    try testing.expect(needsRebuild(&c));
    try buildIndex(&c, .parallel, 2);
    try testing.expect(!needsRebuild(&c));
    try testing.expect(!c.index.unlinked.isSet(0));
}

test "an extension after a vacuum does not count the tombstones the vacuum left out" {
    var c = try makeCollection(8, .euclid, 4096);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(0x7ae);
    const rnd = prng.random();
    const n = 200;
    try tu.upsertRandom(&c, rnd, 8, 0, n);
    try buildIndex(&c, .parallel, 2);
    for (0..n / 2) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .parallel, 2); // the vacuum
    try testing.expectEqual(@as(usize, 0), c.index.deleted_since_build.load(.acquire));

    // New points at the tail: the next build extends the vacuumed graph, and
    // the hundred tombstones it copies are still unlinked, not linked dead.
    try tu.upsertRandom(&c, rnd, 8, n, n);
    try buildIndex(&c, .parallel, 2);
    try testing.expectEqual(@as(usize, 0), c.index.deleted_since_build.load(.acquire));
    try testing.expect(!vacuumDue(&c));

    // Unlinked in the graph too: the repair pass once gave each an in-edge,
    // and the entry point's own list ended up holding nothing else.
    const g = publishedGraph(&c).?;
    try testing.expectEqual(@as(usize, 2 * n), g.count);
    for (0..g.count) |i| {
        for (g.level0Slice(@intCast(i))) |nb| {
            if (nb == hnsw.empty_neighbour) break;
            try testing.expect(!c.deleted.isSet(nb));
        }
    }
}

test "a build asked to stop publishes nothing, on either path" {
    inline for (.{ BuildMode.serial, BuildMode.parallel }) |mode| {
        var c = try makeCollection(4, .dot, 4096);
        defer c.deinit();
        var v = [_]f32{ 1, 0, 0, 0 };
        for (0..2000) |i| _ = try c.upsert(.{ .num = i }, &v);
        c.drop_requested.store(true, .release);
        try testing.expectError(error.Cancelled, buildIndex(&c, mode, 4));
        try testing.expect(publishedGraph(&c) == null);
    }
}

test "the graph is only dropped once the tail is worth rebuilding for" {
    // Pins the flag-off state machine: a write keeps the graph, the tail is
    // scanned, and the graph is dropped once the tail is worth rebuilding for.
    // `-Dlive-insert` deliberately removes the tail, so there is nothing here
    // to observe and the behaviour it would assert is the other arm's.
    if (build_options.live_insert) return error.SkipZigTest;
    var c = try makeCollection(4, .dot, 4096);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    const indexed = 1000;
    for (0..indexed) |i| _ = try c.upsert(.{ .num = i }, &v);
    try buildIndex(&c, .serial, 1);

    // Just under the ratio: keep serving from the graph.
    // `invalidateIndex` is called by the API layer once per batch rather than
    // by `upsert` per point, a 1000-point batch should evaluate the rebuild
    // decision once, not a thousand times.
    const under = @as(usize, @intFromFloat(@as(f64, indexed) * rebuild_ratio)) - 5;
    for (0..under) |i| _ = try c.upsert(.{ .num = indexed + i }, &v);
    invalidateIndex(&c);
    try testing.expect(!needsRebuild(&c));
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));

    // Cross it: now a rebuild is worth the cores, so step aside for one.
    for (0..20) |i| _ = try c.upsert(.{ .num = indexed + under + i }, &v);
    invalidateIndex(&c);
    try testing.expect(needsRebuild(&c));
    try testing.expectEqual(IndexState.absent, c.index.state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());
}

test "points upserted during a build are not stranded outside the index" {
    // Two bugs, one on each side of this test. `invalidateIndex` used to act
    // only on `.ready`, so a point arriving mid-build left no trace: the
    // build published `.ready` with a stale count, `status()` stayed Yellow
    // forever, and `ensureIndexBuilding`'s `.absent -> .building` CAS could
    // never win again. The fix for that was a flag that sent *every* publish
    // with a write behind it to `.absent`, which threw away a correct graph
    // under sustained writes and brute-forced every query until the next
    // build, which the next write invalidated in turn (W11 never reached
    // `.ready`). The property is: the build publishes, the written point is
    // searchable at once through the tail scan, and the ratio decides.
    const dim = 4;
    const n = 400;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x57a1e);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, n);

    // `build_hook` runs on the build thread after the graph is built and
    // before it is published, exactly where an upsert during a build lands.
    const H = struct {
        var target: [dim]f32 = .{ 9, 9, 9, 9 };
        var appended: u32 = 0;
        fn one(coll: *Collection) void {
            appended = coll.upsert(.{ .num = 9999 }, &target) catch unreachable;
        }
    };
    c.build_hook = H.one;
    c.index.state.store(.building, .release);
    try buildIndex(&c, .serial, 1);
    c.build_hook = null;

    // Published, not thrown away: one point is under the ratio.
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    try testing.expectEqual(@as(usize, n), c.index.graph_count.load(.acquire));
    try testing.expectEqual(@as(usize, n + 1), c.count());
    try testing.expect(!needsRebuild(&c));
    // Green with `graph_count < count()`, the same answer as for a write
    // after publish (see "a write keeps the graph...").
    try testing.expectEqual(Status.green, c.status());
    try testing.expect(c.index.graph_count.load(.acquire) < c.count());

    // The point written during the build is found, via the tail scan.
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 1024, 128);
    defer scratch.deinit(testing.allocator);
    var gb: [8]Candidate = undefined;
    var got = heap.TopK.init(&gb, 5);
    search(&c, &H.target, 64, .approximate, &scratch, &got);
    const ranked = got.finish();
    try testing.expect(ranked.len > 0);
    try testing.expectEqual(H.appended, ranked[0].id);
}

test "building an empty collection is Green immediately" {
    var c = try makeCollection(4, .dot, 16);
    defer c.deinit();
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
}

test "an empty build leaves a state the first upsert can build from" {
    // The `n == 0` early return published `.ready` and skipped the rest of
    // the publish path, so a stale flag it never cleared left `.ready` over
    // no graph: Yellow, and no poll could start a build until another upsert
    // happened to invalidate. From `.ready`, the first upsert's
    // `invalidateIndex` must step aside.
    var c = try makeCollection(4, .dot, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };

    c.index.state.store(.building, .release);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));

    // The first upsert after an empty build must trigger a build.
    _ = try c.upsert(.{ .num = 1 }, &v);
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.absent, c.index.state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());
    try testing.expectEqual(@as(?IndexState, null), c.index.state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic));
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 1), c.index.graph_count.load(.acquire));
}

test "a rebuild after an append extends the graph, and an overwrite forces a full one" {
    // The guard that matters is the overwrite one. An extension keeps every
    // edge the published graph had, and a row overwritten in place sits in
    // that graph at the position its *old* vector occupied, so extending
    // over it would carry a wrong neighbour set forward silently, which is
    // the failure mode this whole project is built to refuse.
    var c = try makeCollection(16, .euclid, 4096);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xe5a17);
    const rnd = prng.random();
    var vec: [16]f32 = undefined;
    const put = struct {
        fn one(coll: *Collection, id: u64, v: []f32, r: std.Random) !void {
            for (v) |*x| x.* = r.floatNorm(f32);
            _ = try coll.upsert(.{ .num = id }, v);
        }
    }.one;

    for (0..400) |i| try put(&c, i, &vec, rnd);
    try buildIndex(&c, .parallel, 4);
    const first = publishedGraph(&c).?.count;
    try testing.expectEqual(@as(usize, 400), first);

    // Append: the next build must extend, and must not lose the old nodes.
    for (400..600) |i| try put(&c, i, &vec, rnd);
    try buildIndex(&c, .parallel, 4);
    const g2 = publishedGraph(&c).?;
    try testing.expectEqual(@as(usize, 600), g2.count);
    // Every point, old and new, still answers an exact self-query. A dropped
    // or mislinked prefix shows up here and nowhere else.
    var buf: [1]heap.Candidate = undefined;
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 600, 256);
    defer scratch.deinit(testing.allocator);
    for ([_]u32{ 0, 199, 399, 400, 599 }) |id| {
        var out = heap.TopK.init(&buf, 1);
        search(&c, c.space.row(id), 64, .approximate, &scratch, &out);
        const got = out.finish();
        try testing.expect(got.len == 1);
        try testing.expectEqual(id, got[0].id);
    }

    // Overwrite in place: `overwritten_since_build` is nonzero, so the next
    // build must NOT extend.
    try put(&c, 42, &vec, rnd);
    try testing.expect(c.index.overwritten_since_build.load(.acquire) > 0);
    try buildIndex(&c, .parallel, 4);
    try testing.expectEqual(@as(usize, 600), publishedGraph(&c).?.count);
    try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));
}

test "the previous graph is served while the collection has stepped aside and while it rebuilds" {
    // Pins the flag-off state machine: a write keeps the graph, the tail is
    // scanned, and the graph is dropped once the tail is worth rebuilding for.
    // `-Dlive-insert` deliberately removes the tail, so there is nothing here
    // to observe and the behaviour it would assert is the other arm's.
    if (build_options.live_insert) return error.SkipZigTest;
    // W11's mechanism (findings 25): once the tail crossed `rebuild_ratio`
    // the state left `.ready` and every query brute-forced the whole
    // collection until the rebuild published. The graph it had stepped
    // aside from was still correct for the rows it covered, and the tail is
    // scanned exhaustively on every path, so nothing was gained by not
    // traversing it. Pinned here: `.absent`-with-graph and `.building`
    // traverse, the tail is found, and a rebuild publishing under a reader
    // retires the old graph rather than freeing it.
    const dim = 16;
    const n = 600;
    // Euclid, so a stored vector's nearest neighbour is itself.
    var c = try makeCollection(dim, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5e7e);
    const rnd = prng.random();
    var stored = try testing.allocator.alloc(f32, 2 * n * dim);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    for (0..n) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    const g0 = c.index.graph.?;

    // Append past the ratio: the collection steps aside for a rebuild...
    for (n..2 * n) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.absent, c.index.state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());
    // The rows the graph covers are still indexed, and the count says so
    // rather than dropping to zero.
    try testing.expectEqual(@as(usize, n), c.index.graph_count.load(.acquire));
    // ...and still traverses the graph it had, rather than brute-forcing.
    try testing.expectEqual(SearchPath.graph, choosePath(&c, .approximate, .use));
    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 128);
    defer scratch.deinit(testing.allocator);
    var results: [10]heap.Candidate = undefined;
    const Q = struct {
        fn top1(coll: *Collection, q: []const f32, sc: *hnsw.Index.Scratch, buf: []heap.Candidate) u32 {
            var top = heap.TopK.init(buf, 1);
            search(coll, q, 64, .approximate, sc, &top);
            return top.finish()[0].id;
        }
    };
    // An indexed point and a tail point both lead their own result.
    try testing.expectEqual(c.id_space.lookup(.{ .num = 7 }).?, Q.top1(&c, stored[7 * dim ..][0..dim], &scratch, &results));
    try testing.expectEqual(c.id_space.lookup(.{ .num = n + 5 }).?, Q.top1(&c, stored[(n + 5) * dim ..][0..dim], &scratch, &results));

    // Now a rebuild, held open by the hook while searches run against the
    // old graph from another thread, then released: the publish replaces
    // the pointer under those readers, and the old graph is retired, not
    // freed, for as long as one of them holds it.
    const H = struct {
        var gate = std.atomic.Value(bool).init(false);
        var in_hook = std.atomic.Value(bool).init(false);
        fn hook(_: *Collection) void {
            in_hook.store(true, .release);
            while (!gate.load(.acquire)) std.Thread.yield() catch {};
        }
        fn searcher(coll: *Collection, vecs: []const f32, failures: *std.atomic.Value(u32), stop: *std.atomic.Value(bool)) void {
            var sc = hnsw.Index.Scratch.init(testing.allocator, 4096, 128) catch {
                _ = failures.fetchAdd(1, .monotonic);
                return;
            };
            defer sc.deinit(testing.allocator);
            var buf: [10]heap.Candidate = undefined;
            var i: usize = 0;
            while (!stop.load(.acquire)) : (i += 1) {
                const id = (i * 37) % (2 * n);
                const got = Q.top1(coll, vecs[id * dim ..][0..dim], &sc, &buf);
                if (got != coll.id_space.lookup(.{ .num = id }).?) _ = failures.fetchAdd(1, .monotonic);
            }
        }
    };
    H.gate.store(false, .release);
    H.in_hook.store(false, .release);
    c.build_hook = H.hook;
    var failures = std.atomic.Value(u32).init(0);
    var stop = std.atomic.Value(bool).init(false);
    const t1 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &failures, &stop });
    const t2 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &failures, &stop });
    // The state machine the API layer drives: `.absent -> .building`, build,
    // publish.
    try testing.expect(c.index.state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic) == null);
    const builder = try std.Thread.spawn(.{}, struct {
        fn run(coll: *Collection) void {
            buildIndex(coll, .serial, 1) catch unreachable;
        }
    }.run, .{&c});
    while (!H.in_hook.load(.acquire)) std.Thread.yield() catch {};
    // Mid-build: still the old graph, still traversed.
    try testing.expectEqual(IndexState.building, c.index.state.load(.acquire));
    try testing.expectEqual(SearchPath.graph, choosePath(&c, .approximate, .use));
    try testing.expectEqual(g0, publishedGraph(&c).?);
    // Let it publish under the two readers.
    H.gate.store(true, .release);
    builder.join();
    c.build_hook = null;
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    try testing.expect(publishedGraph(&c).? != g0);
    // Readers keep going against the new graph for a moment, then stop.
    for (0..2000) |_| std.Thread.yield() catch {};
    stop.store(true, .release);
    t1.join();
    t2.join();
    try testing.expectEqual(@as(u32, 0), failures.load(.monotonic));
    try testing.expectEqual(Status.green, c.status());
    try testing.expectEqual(@as(usize, 2 * n), c.index.graph_count.load(.acquire));
    // Nothing holds the old graph now; the next rebuild's reclaim frees it.
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, 0), c.index.retired_graphs.items.len);
}

test "rebuilds do not accumulate retired graphs" {
    // Before reclamation existed this list grew by one graph per rebuild, and
    // at the headline capacity each one is ~181 MB.
    var c = try makeCollection(8, .dot, 4096);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    for (0..500) |i| _ = try c.upsert(.{ .num = i }, &v);

    for (0..5) |_| try buildIndex(&c, .serial, 1);

    // Every rebuild retires its predecessor and then reclaims it, because no
    // search is in flight in this test.
    try testing.expectEqual(@as(usize, 0), c.index.retired_graphs.items.len);
}

test "a graph in use by a search is not reclaimed" {
    var c = try makeCollection(8, .dot, 4096);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    for (0..200) |i| _ = try c.upsert(.{ .num = i }, &v);
    try buildIndex(&c, .serial, 1);

    // Stand in for a search that is inside `search` right now, holding the
    // pointer a rebuild is about to replace.
    const guard = SearchGuard.begin(&c);

    try buildIndex(&c, .serial, 1);
    // The reclaim ran and correctly declined: the old graph is still reachable
    // from the reader that has not returned.
    try testing.expectEqual(@as(usize, 1), c.index.retired_graphs.items.len);
    try testing.expectEqual(@as(usize, 0), reclaimRetired(&c));

    guard.end();
    // Once the reader is out, the same call frees it.
    try testing.expectEqual(@as(usize, 1), reclaimRetired(&c));
    try testing.expectEqual(@as(usize, 0), c.index.retired_graphs.items.len);
}

test "the drainer reclaims a graph the rebuild had to leave retired" {
    if (build_options.live_insert) return error.SkipZigTest;
    var c = try makeCollection(8, .dot, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5108);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 200);
    try buildIndex(&c, .serial, 1);
    const guard = SearchGuard.begin(&c);
    try buildIndex(&c, .serial, 1);
    try tu.upsertRandom(&c, rnd, 8, 200, 4);
    // The search is still inside it.
    try testing.expect(drainChunk(&c, 1));
    try testing.expectEqual(@as(usize, 1), c.index.retired_graphs.items.len);
    guard.end();
    // Nothing left to link, and it goes all the same.
    try testing.expect(!drainChunk(&c, 1));
    try testing.expectEqual(@as(usize, 0), c.index.retired_graphs.items.len);
}

test "a quantized store is reclaimed on the same rule as the graph" {
    var c = try makeCollection(8, .dot, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x5107);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, 8, 0, 300);
    c.quant_mode = .scalar;
    try buildIndex(&c, .serial, 1);
    try buildIndex(&c, .serial, 1);

    // `buildIndex` re-quantizes on every build, so without reclamation this
    // grew a store per rebuild as well as a graph per rebuild.
    try testing.expectEqual(@as(usize, 0), c.index.retired_quant.items.len);
    try testing.expect(c.index.quant.load(.acquire) != null);
}

test "an overwrite in the builder's read-to-publish window lands in the published codes and counter" {
    // `buildIndex` reads the arena, quantizes, then publishes. A row
    // overwritten between the read and the publish used to be re-encoded
    // into the store about to be *retired*, and the pending counter was then
    // reset to zero, so the published store described the old vector and
    // nothing said the graph was out of date. `build_hook` runs exactly in
    // that window, on the build thread, so the race is deterministic.
    const dim = 16;
    const n = 400;
    const H = struct {
        var far: [dim]f32 = @splat(3.0);
        var moved: usize = 0;
        fn hook(c: *Collection) void {
            // Overwrite `moved` rows the builder has already read.
            for (0..moved) |i| _ = c.upsert(.{ .num = i }, &far) catch unreachable;
        }
    };
    for ([_]usize{ 1, @as(usize, @intFromFloat(@as(f64, n) * rebuild_ratio)) + 1 }) |moved| {
        var c = try makeCollection(dim, .dot, 1024);
        defer c.deinit();
        var prng = std.Random.DefaultPrng.init(0x0b5e);
        const rnd = prng.random();
        for (0..n) |i| {
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = rnd.floatNorm(f32) * 0.1;
            _ = try c.upsert(.{ .num = i }, &v);
        }
        c.quant_mode = .scalar;
        try buildIndex(&c, .serial, 1);
        try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));

        H.moved = moved;
        c.build_hook = H.hook;
        try buildIndex(&c, .serial, 1);
        c.build_hook = null;

        // The published store's codes for the moved rows are the codes of
        // the *new* vector.
        const store = &c.index.quant.load(.acquire).?.store;
        var want: [dim]u8 = undefined;
        quant_mod.scalar.encode(store.scalar.params, &want, &H.far);
        for (0..moved) |i| try testing.expectEqualSlices(u8, &want, store.scalar.row(@intCast(i)));
        // And the counter says so, so `needsRebuild` and `status` see it.
        try testing.expectEqual(moved, c.index.overwritten_since_build.load(.acquire));
        try testing.expectEqual(moved > 1, needsRebuild(&c));
        try testing.expectEqual(if (moved > 1) Status.yellow else Status.green, c.status());
        try testing.expectEqual(@as(usize, 0), c.index.overwrite_log.rows.count());
        try testing.expect(!c.index.overwrite_log.active);

        // A build with nothing in the window publishes clean.
        try buildIndex(&c, .serial, 1);
        try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));
        try testing.expectEqual(Status.green, c.status());
    }
}

test "a build that cannot quantize publishes neither the graph nor a store over the old one" {
    // `quantize` inside `buildIndex` was `catch {}`: on OOM the graph went
    // out over the previous build's codes, which are zero for every row
    // appended since, and the collection kept answering as quantized. Sweep
    // the failure point over every allocation of a rebuild: whichever one
    // fails, the collection must still serve exactly the graph and store it
    // served before, and leak nothing (`testing.allocator` underneath).
    const dim = 8;
    var fa = std.testing.FailingAllocator.init(testing.allocator, .{});
    var c = try Collection.init(fa.allocator(), "oom", .{ .dim = dim, .metric = .dot, .capacity = 512 });
    defer {
        fa.fail_index = std.math.maxInt(usize);
        c.deinit();
    }
    c.quant_mode = .scalar;
    var prng = std.Random.DefaultPrng.init(0x00f);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 100);
    try buildIndex(&c, .serial, 1);
    const g0 = c.index.graph.?;
    const s0 = c.index.quant.load(.acquire).?;
    // The one allocation a build is allowed to fail without reporting it:
    // retiring the replaced graph keeps it alive rather than freeing it
    // (bounded, by design). Reserve it so the sweep's leak check is exact.
    try c.index.retired_graphs.ensureUnusedCapacity(c.alloc, 1);

    // Append a tail so the new store's codes would differ from the old.
    for (100..140) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }

    var k: usize = 0;
    var failed_at_least_once = false;
    while (true) : (k += 1) {
        fa.alloc_index = 0;
        fa.fail_index = k;
        fa.has_induced_failure = false;
        if (buildIndex(&c, .serial, 1)) |_| {
            // Success only once no allocation of the build was denied.
            try testing.expect(!fa.has_induced_failure);
            try testing.expect(c.index.graph.? != g0);
            try testing.expect(c.index.quant.load(.acquire).? != s0);
            break;
        } else |e| {
            failed_at_least_once = true;
            try testing.expectEqual(error.OutOfMemory, e);
            try testing.expectEqual(g0, c.index.graph.?);
            try testing.expectEqual(s0, c.index.quant.load(.acquire).?);
            try testing.expect(!c.index.overwrite_log.active);
        }
    }
    try testing.expect(failed_at_least_once);
    try testing.expect(k > 3);
}

test "a build outrun by ingest steps aside on its own, per point and not only per batch" {
    // The API layer's per-batch `invalidateIndex` can run while the build is
    // still `.building`, in which case it records nothing, and no further
    // write need ever arrive. So the build itself must make the rebuild
    // decision after publishing, under the write lock the writes took, or a
    // tail past the ratio sits `.ready`, Yellow, with `ensureIndexBuilding`
    // early-outing on `.ready` and no build ever starting again.
    var c = try makeCollection(4, .dot, 1024);
    defer c.deinit();
    var v = [_]f32{ 1, 0, 0, 0 };
    const n = 200;
    for (0..n) |i| _ = try c.upsert(.{ .num = i }, &v);

    const H = struct {
        var far: [4]f32 = .{ 0, 1, 0, 0 };
        fn many(coll: *Collection) void {
            // Past `rebuild_ratio`, all during the build.
            const extra = @as(usize, @intFromFloat(@as(f64, n) * rebuild_ratio)) + 1;
            for (0..extra) |i| _ = coll.upsert(.{ .num = n + i }, &far) catch unreachable;
        }
    };
    c.build_hook = H.many;
    c.index.state.store(.building, .release);
    try buildIndex(&c, .serial, 1);
    c.build_hook = null;

    // The build published (the graph is there and counted) and then stepped
    // aside for the rebuild the tail warrants, without an `invalidateIndex`
    // from anyone else.
    try testing.expect(c.index.graph != null);
    try testing.expectEqual(@as(usize, n), c.index.graph_count.load(.acquire));
    try testing.expect(needsRebuild(&c));
    try testing.expectEqual(IndexState.absent, c.index.state.load(.acquire));
    try testing.expectEqual(Status.yellow, c.status());

    // So the next poll wins `.absent -> .building` and that build covers
    // every point.
    try testing.expectEqual(@as(?IndexState, null), c.index.state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic));
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    try testing.expectEqual(c.count(), c.index.graph_count.load(.acquire));
    try testing.expectEqual(Status.green, c.status());
}

test "a live insert leaves its point to the tail while a rebuild copies the graph" {
    if (build_options.live_insert) return error.SkipZigTest;
    var c = try makeCollection(4, .euclid, 64);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    try tu.upsertRandom(&c, prng.random(), 4, 0, 40);
    try buildIndex(&c, .serial, 1);
    try tu.upsertRandom(&c, prng.random(), 4, 40, 1);
    // `extendPublished` copies under `writer`.
    c.index.writer.lock();
    liveInsert(&c, 40);
    c.index.writer.unlock();
    try testing.expectEqual(40, c.index.graph.?.count);
    liveInsert(&c, 40);
    try testing.expectEqual(41, c.index.graph.?.count);
    try testing.expect(!c.index.writer.contendedForTest());
    try testing.expect(c.index.writer.tryLock());
}

test "live insertion keeps every appended point findable exactly once" {
    // The whole point of the flag, and the two failures it must not have: a
    // point that is in neither region (invisible) or in both (returned twice).
    // Compiled out unless `-Dlive-insert=true`, because with the flag off the
    // graph never grows under a reader and there is nothing to test.
    if (!build_options.live_insert) return error.SkipZigTest;

    const dim = 8;
    var c = try makeCollection(dim, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x11FE);
    const rnd = prng.random();

    const built = 800;
    try tu.upsertRandom(&c, rnd, dim, 0, built);
    try buildIndex(&c, .serial, 1);
    try testing.expectEqual(@as(usize, built), c.index.graph.?.count);

    // Append past the built graph. With the flag on these join it directly.
    const appended = 400;
    for (built..built + appended) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    // The graph grew with the collection: no pending tail is left.
    try testing.expectEqual(@as(usize, built + appended), c.index.graph.?.count);
    try testing.expectEqual(@as(usize, built + appended), c.count());

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 256);
    defer scratch.deinit(testing.allocator);

    var dupes: usize = 0;
    var missing: usize = 0;
    for (0..60) |_| {
        var q: [dim]f32 = undefined;
        for (&q) |*x| x.* = rnd.floatNorm(f32);

        var store: [24]Candidate = undefined;
        var out = heap.TopK.init(&store, 24);
        search(&c, &q, 256, .approximate, &scratch, &out);

        var seen = std.AutoHashMap(u32, void).init(testing.allocator);
        defer seen.deinit();
        for (out.finish()) |cand| {
            const e = try seen.getOrPut(cand.id);
            if (e.found_existing) dupes += 1;
        }

        // Against the exact answer: an appended point must be reachable, not
        // merely present. The graph is approximate, so compare the top-1, which
        // a 256-wide search over 1200 points must not miss.
        var tb: [1]Candidate = undefined;
        var truth = heap.TopK.init(&tb, 1);
        bruteForce(&c, &q, &truth);
        const want = truth.finish()[0].id;
        var found = false;
        for (out.finish()) |cand| {
            if (cand.id == want) found = true;
        }
        if (!found) missing += 1;
    }
    try testing.expectEqual(@as(usize, 0), dupes);
    try testing.expectEqual(@as(usize, 0), missing);
}

test "live insertion leaves the collection searchable after a rebuild" {
    // The builder follows the published graph. A rebuild swaps that pointer,
    // and the next live insert must extend the new graph rather than the
    // retired one.
    if (!build_options.live_insert) return error.SkipZigTest;

    const dim = 8;
    var c = try makeCollection(dim, .euclid, 4096);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x22FE);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 400);
    try buildIndex(&c, .serial, 1);
    for (400..500) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    // Rebuild over everything, then append again.
    try buildIndex(&c, .serial, 1);
    const g_after = c.index.graph.?;
    for (500..560) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    try testing.expectEqual(g_after, c.index.graph.?);
    try testing.expectEqual(@as(usize, 560), c.index.graph.?.count);

    var scratch = try hnsw.Index.Scratch.init(testing.allocator, 4096, 256);
    defer scratch.deinit(testing.allocator);
    var q: [dim]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);
    var store: [10]Candidate = undefined;
    var out = heap.TopK.init(&store, 10);
    search(&c, &q, 256, .approximate, &scratch, &out);
    try testing.expect(out.finish().len == 10);
}

test "the drainer links the tail while searches run, and every point stays findable once" {
    try drainWhileSearching(false);
}

test "--build-prefetch: the drainer links the tail while searches run, and every point stays findable once" {
    try drainWhileSearching(true);
}

fn drainWhileSearching(build_prefetch: bool) !void {
    // findings 8: every query scans the pending tail, and at d=1536 that is
    // 304 MB a query. `drainTail` links the tail into the graph readers are
    // walking. The two failures it must not have are the two regions
    // disagreeing: a point in neither (invisible) or in both (returned
    // twice). Searchers run throughout, over two chunks.
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 8;
    const built = 12_000;
    const appended = drain_chunk + 100; // two chunks, under `rebuild_ratio`
    const total = built + appended;
    // Euclid, so a stored vector's nearest neighbour is itself.
    var c = try makeCollection(dim, .euclid, total);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xD4A1);
    const rnd = prng.random();
    const stored = try testing.allocator.alloc(f32, total * dim);
    defer testing.allocator.free(stored);
    for (stored) |*x| x.* = rnd.floatNorm(f32);
    for (0..built) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    c.build_prefetch = build_prefetch;
    try buildIndex(&c, .parallel, 4);
    for (built..total) |i| _ = try c.upsert(.{ .num = i }, stored[i * dim ..][0..dim]);
    invalidateIndex(&c);
    try testing.expectEqual(IndexState.ready, c.index.state.load(.acquire));
    try testing.expectEqual(build_prefetch, scorerFor(&c).prefetch != null);
    const g = c.index.graph.?;
    const entry = g.entry_point;
    const max_level = g.max_level;

    const H = struct {
        fn searcher(coll: *Collection, vecs: []const f32, dupes: *std.atomic.Value(u32), missing: *std.atomic.Value(u32), stop: *std.atomic.Value(bool)) void {
            var sc = hnsw.Index.Scratch.init(testing.allocator, total, 128) catch {
                _ = missing.fetchAdd(1, .monotonic);
                return;
            };
            defer sc.deinit(testing.allocator);
            var i: usize = 0;
            while (!stop.load(.acquire)) : (i += 1) {
                // Mostly the tail, where the regions move.
                const id = if (i % 4 == 0) (i * 7919) % built else built + (i * 31) % appended;
                var buf: [16]Candidate = undefined;
                var out = heap.TopK.init(&buf, 16);
                search(coll, vecs[id * dim ..][0..dim], 128, .approximate, &sc, &out);
                const got = out.finish();
                for (got, 0..) |a, j| {
                    for (got[j + 1 ..]) |b| if (a.id == b.id) {
                        _ = dupes.fetchAdd(1, .monotonic);
                    };
                }
                if (got.len == 0 or got[0].id != coll.id_space.lookup(.{ .num = id }).?)
                    _ = missing.fetchAdd(1, .monotonic);
            }
        }
    };
    var dupes = std.atomic.Value(u32).init(0);
    var missing = std.atomic.Value(u32).init(0);
    var stop = std.atomic.Value(bool).init(false);
    const t1 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &dupes, &missing, &stop });
    const t2 = try std.Thread.spawn(.{}, H.searcher, .{ &c, stored, &dupes, &missing, &stop });
    c.lifecycle.drain_running.store(true, .release);
    drainTail(&c, 4);
    stop.store(true, .release);
    t1.join();
    t2.join();

    try testing.expectEqual(@as(u32, 0), dupes.load(.acquire));
    try testing.expectEqual(@as(u32, 0), missing.load(.acquire));
    // Linked in place, and published: the same graph, covering everything,
    // with no tail left, and the entry point where readers left it.
    try testing.expect(c.index.graph.? == g);
    try testing.expectEqual(@as(usize, total), g.count);
    try testing.expectEqual(@as(usize, total), c.index.graph_count.load(.acquire));
    try testing.expectEqual(@as(usize, total), c.index.graph_count.load(.acquire));
    try testing.expectEqual(entry, g.entry_point);
    try testing.expectEqual(max_level, g.max_level);
    try testing.expect(!c.lifecycle.drain_running.load(.acquire));
    try testing.expectEqual(Status.green, c.status());

    // And the drained points are reached through the graph, not the tail:
    // with nothing pending, the tail scan adds nothing.
    var sc = try hnsw.Index.Scratch.init(testing.allocator, total, 128);
    defer sc.deinit(testing.allocator);
    var hits: usize = 0;
    for (built..total) |i| {
        var buf: [1]Candidate = undefined;
        var out = heap.TopK.init(&buf, 1);
        search(&c, stored[i * dim ..][0..dim], 64, .approximate, &sc, &out);
        if (out.finish()[0].id == c.id_space.lookup(.{ .num = i }).?) hits += 1;
    }
    try testing.expectEqual(@as(usize, appended), hits);
}

test "the drainer leaves a tail past the rebuild ratio to the rebuild" {
    // Bulk ingest into a built graph stays on the parallel build: past
    // `rebuild_ratio` the drainer returns without linking anything.
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1000);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xD4A2);
    const rnd = prng.random();
    for (0..600) |i| {
        var v: [dim]f32 = undefined;
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        _ = try c.upsert(.{ .num = i }, &v);
        if (i == 499) try buildIndex(&c, .serial, 1);
    }
    try testing.expect(needsRebuild(&c));
    c.lifecycle.drain_running.store(true, .release);
    drainTail(&c, 2);
    try testing.expectEqual(@as(usize, 500), c.index.graph.?.count);
    try testing.expect(!c.lifecycle.drain_running.load(.acquire));
}

test "needsRebuild never sees a graph ahead of the collection it covers" {
    // An upsert and the drain that links it, over and over, under a reader
    // on another thread, as `status` is. It trapped with the counts loaded
    // in the other order.
    const n = 200_000;
    var c = try makeCollection(1, .dot, n);
    defer c.deinit();
    const Reader = struct {
        fn run(coll: *Collection, stop: *std.atomic.Value(bool)) void {
            while (!stop.load(.acquire)) _ = needsRebuild(coll);
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const reader = try std.Thread.spawn(.{}, Reader.run, .{ &c, &stop });
    defer reader.join();
    defer stop.store(true, .release);
    for (1..n + 1) |i| {
        c.id_space.next.store(i, .release);
        c.index.graph_count.store(i, .release);
    }
}

test "a tail point deleted before the drain links it counts toward the vacuum" {
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 4;
    var c = try makeCollection(dim, .euclid, 256);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0xD4A3);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 100);
    try buildIndex(&c, .serial, 1);
    try tu.upsertRandom(&c, rnd, dim, 100, 8);
    for (102..105) |i| try testing.expect(c.delete(.{ .num = i }));
    try testing.expectEqual(@as(usize, 0), c.index.deleted_since_build.load(.acquire));
    try testing.expect(drainChunk(&c, 1));
    try testing.expectEqual(@as(usize, 3), c.index.deleted_since_build.load(.acquire));
    // Linked now, so an upsert revives it in place and takes it back.
    var v = [_]f32{ 1, 2, 3, 4 };
    try testing.expectEqual(@as(u32, 103), try c.upsert(.{ .num = 103 }, &v));
    try testing.expectEqual(@as(usize, 2), c.index.deleted_since_build.load(.acquire));
}

test "a drain that fails gives its chunk back to the tail" {
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 4;
    var c = try makeCollection(dim, .euclid, 256);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4 };
    for (0..105) |i| {
        v[0] = @floatFromInt(i);
        _ = try c.upsert(.{ .num = i }, &v);
        if (i == 99) try buildIndex(&c, .serial, 1);
    }
    try testing.expect(!needsRebuild(&c));
    // The drain's first allocation fails.
    const real = c.alloc;
    var failing = std.testing.FailingAllocator.init(real, .{ .fail_index = 0 });
    c.alloc = failing.allocator();
    const drained = drainChunk(&c, 1);
    c.alloc = real;
    try testing.expect(!drained);
    try testing.expectEqual(@as(usize, 100), c.index.graph_count.load(.acquire));
    try testing.expectEqual(c.index.graph_count.load(.acquire), c.index.drain_to.load(.acquire));
    // So an overwrite in the chunk it gave up is the tail's business.
    _ = try c.upsert(.{ .num = 102 }, &v);
    try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));
}

test "an overwrite of a row being drained counts against the graph" {
    // The drainer reads a chunk's rows as it links them. A row overwritten
    // in place under it sits in the graph at its old vector's position, which
    // only a rebuild moves, so it must count as the graph's
    // (`overwritten_since_build`) and not vanish as a tail row would.
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 4;
    var c = try makeCollection(dim, .euclid, 64);
    defer c.deinit();
    var v = [_]f32{ 1, 2, 3, 4 };
    for (0..20) |i| {
        v[0] = @floatFromInt(i);
        _ = try c.upsert(.{ .num = i }, &v);
        if (i == 17) try buildIndex(&c, .serial, 1);
    }
    // Row 19 is tail: overwriting it is the tail's business.
    _ = try c.upsert(.{ .num = 19 }, &v);
    try testing.expectEqual(@as(usize, 0), c.index.overwritten_since_build.load(.acquire));
    // With a chunk covering it in flight, it is the graph's.
    c.index.drain_to.store(20, .release);
    _ = try c.upsert(.{ .num = 19 }, &v);
    try testing.expectEqual(@as(usize, 1), c.index.overwritten_since_build.load(.acquire));
}

test "a collection with no main graph (m: 0) builds under a mapped graph placement" {
    var c = try Collection.init(testing.allocator, "test", .{ .dim = 4, .metric = .dot, .capacity = 64, .hnsw_m = 0, .hnsw_payload_m = 16, .graph_placement = .cached, .dir = "/tmp" });
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x3a0);
    try tu.upsertRandom(&c, prng.random(), 4, 0, 20);
    try buildIndex(&c, .parallel, 1);
    try testing.expectEqual(@as(usize, 20), publishedGraph(&c).?.count);
    try testing.expectEqual(.green, c.status());
}

test "a graph built under each placement is the same graph, and a mapped one lives in its file" {
    const dim = 8;
    const n = 800;
    var sums: [3]u64 = undefined;
    var firsts: [3]u32 = undefined;
    for ([_]storage.Placement{ .pinned, .cached, .cold }, 0..) |placement, pi| {
        var prng = std.Random.DefaultPrng.init(0x9a7);
        const rnd = prng.random();
        var c = try Collection.init(testing.allocator, "test", .{ .dim = dim, .metric = .euclid, .capacity = n, .graph_placement = placement, .dir = "/tmp" });
        defer c.deinit();
        var v: [dim]f32 = undefined;
        for (0..n) |i| {
            for (&v) |*x| x.* = rnd.floatNorm(f32);
            _ = try c.upsertWithPayload(.{ .num = i }, &v, &.{}, 0);
        }
        try buildIndex(&c, .serial, 1);
        const g = publishedGraph(&c).?;
        try testing.expectEqual(placement.isMapped(), g.links_owner != null);
        sums[pi] = g.checksum();
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        var scratch = try hnsw.Index.Scratch.init(testing.allocator, n, 32);
        defer scratch.deinit(testing.allocator);
        var store: [1]Candidate = undefined;
        var top = heap.TopK.init(&store, 1);
        searchFiltered(&c, &v, 32, .approximate, &scratch, null, &top);
        firsts[pi] = top.finish()[0].id;
    }
    try testing.expectEqual(sums[0], sums[1]);
    try testing.expectEqual(sums[0], sums[2]);
    try testing.expectEqual(firsts[0], firsts[1]);
    try testing.expectEqual(firsts[0], firsts[2]);
}

test "a drain that makes a vacuum due steps aside for it" {
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 4;
    var c = try makeCollection(dim, .euclid, 2048);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 100;
    var prng = std.Random.DefaultPrng.init(1);
    try tu.upsertRandom(&c, prng.random(), dim, 0, 1000);
    try buildIndex(&c, .parallel, 2);
    for (0..195) |i| _ = c.delete(.{ .num = i });
    try tu.upsertRandom(&c, prng.random(), dim, 1000, 90);
    // Deleted in the tail: counted once the drain has linked them.
    for (1000..1090) |i| _ = c.delete(.{ .num = i });
    invalidateIndex(&c);
    try testing.expectEqual(.ready, c.index.state.load(.acquire));
    drainTail(&c, 1);
    try testing.expectEqual(.absent, c.index.state.load(.acquire));
}

test "a graph with every point left out is neither drained into nor extended" {
    if (build_options.live_insert) return error.SkipZigTest;
    const dim = 4;
    const n = 400;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    c.config.vacuum_min_vector_number = 10;
    var prng = std.Random.DefaultPrng.init(2);
    try tu.upsertRandom(&c, prng.random(), dim, 0, n);
    try buildIndex(&c, .serial, 1);
    for (0..n) |i| _ = c.delete(.{ .num = i });
    try buildIndex(&c, .serial, 1);
    try testing.expect(c.index.unlinked.isSet(0));
    try tu.upsertRandom(&c, prng.random(), dim, n, 20);
    // Too few for a rebuild, which would link them all the same.
    try testing.expect(!needsRebuild(&c));
    try testing.expect(!drainChunk(&c, 1));
    try testing.expectEqual(@as(usize, n), c.index.graph_count.load(.acquire));
    try buildIndex(&c, .parallel, 1);
    const g = publishedGraph(&c).?;
    for (n..n + 20) |i| for (g.level0Slice(@intCast(i))) |nb| {
        if (nb == hnsw.empty_neighbour) break;
        try testing.expect(!c.deleted.isSet(nb));
    };
}

test "a rebuild over a graph of m 0 covers what was appended" {
    var c = try makeCollection(4, .euclid, 1024);
    defer c.deinit();
    c.config.hnsw_m = 0;
    var prng = std.Random.DefaultPrng.init(3);
    try tu.upsertRandom(&c, prng.random(), 4, 0, 20);
    try buildIndex(&c, .parallel, 2);
    try tu.upsertRandom(&c, prng.random(), 4, 20, 5);
    try buildIndex(&c, .parallel, 2);
    try testing.expectEqual(@as(usize, 25), c.index.graph_count.load(.acquire));
}

/// The index's two counters against a recount, and one live row an id.
fn checkCounters(c: *Collection) !void {
    var dead: usize = 0;
    var revived: usize = 0;
    var live: usize = 0;
    const covered = c.index.graph_count.load(.acquire);
    for (0..c.id_space.count()) |i| {
        const deleted = c.deleted.isSet(i);
        const unlinked = c.index.unlinked.isSet(i);
        dead += @intFromBool(deleted and i < covered and !unlinked);
        revived += @intFromBool(!deleted and unlinked);
        if (deleted) continue;
        live += 1;
        try testing.expectEqual(@as(u32, @intCast(i)), c.id_space.lookup(c.id_space.external(@intCast(i))).?);
    }
    try testing.expectEqual(live, c.count());
    if (covered == 0 or c.index.state.load(.acquire) != .ready) return;
    try testing.expectEqual(dead, c.index.deleted_since_build.load(.acquire));
    try testing.expectEqual(revived, c.index.revived_unlinked.load(.acquire));
}

test "random writes, builds, failed builds, drains and reloads keep the index counters" {
    if (build_options.live_insert) return error.SkipZigTest;
    const persist = @import("persist.zig");
    const dim = 4;
    const cap = 400;
    var dir_buf: [128]u8 = undefined;
    const dir = storage.testPath(&dir_buf, "index_counters");
    const Writes = struct {
        var rnd: std.Random = undefined;
        fn one(coll: *Collection) void {
            const id: collection.ExternalId = .{ .num = rnd.uintLessThan(usize, cap) };
            if (rnd.uintLessThan(u8, 10) < 6) {
                var v: [dim]f32 = undefined;
                for (&v) |*x| x.* = rnd.floatNorm(f32);
                // Refused at full capacity, which changes nothing.
                _ = coll.upsert(id, &v) catch {};
            } else _ = coll.delete(id);
            invalidateIndex(coll);
        }
        fn during(coll: *Collection) void {
            for (0..rnd.uintLessThan(usize, 40)) |_| one(coll);
        }
    };
    for (0..12) |seed| {
        errdefer std.debug.print("seed {d}\n", .{seed});
        var c = try makeCollection(dim, .euclid, cap);
        defer c.deinit();
        if (seed % 3 == 1) c.quant_mode = .scalar;
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        Writes.rnd = rnd;
        c.build_hook = Writes.during;
        c.config.vacuum_min_vector_number = 10;
        for (0..60) |_| {
            for (0..rnd.uintLessThan(usize, 30)) |_| Writes.one(&c);
            try checkCounters(&c);
            const state = c.index.state.load(.acquire);
            switch (rnd.uintLessThan(u8, 8)) {
                0, 1 => if (state == .absent) {
                    c.index.state.store(.building, .release);
                    try buildIndex(&c, .parallel, 1);
                },
                2 => if (state == .absent) {
                    c.index.state.store(.building, .release);
                    const real = c.alloc;
                    var failing = testing.FailingAllocator.init(real, .{ .fail_index = rnd.uintLessThan(usize, 25) });
                    c.alloc = failing.allocator();
                    defer c.alloc = real;
                    buildIndex(&c, .parallel, 1) catch |e| c.index.buildFailed(e);
                },
                3, 4 => if (state == .ready) {
                    drainTail(&c, 1);
                    try testing.expect(!needsRebuild(&c) or c.index.state.load(.acquire) != .ready);
                },
                5, 6 => if (state == .ready and c.quant_mode == .none) {
                    // A snapshot keeps no vacuum setting under Qdrant's minimum.
                    c.config.vacuum_min_vector_number = 1000;
                    try persist.save(&c, dir);
                    const restored = try persist.load(testing.allocator, "r", dir, .pinned);
                    c.deinit();
                    c = restored;
                    c.config.vacuum_min_vector_number = 10;
                    c.build_hook = Writes.during;
                    invalidateIndex(&c);
                },
                else => {},
            }
            try checkCounters(&c);
        }
    }
}
