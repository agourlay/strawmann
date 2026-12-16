//! The engine every worker shares (the collection registry and the knobs the
//! CLI sets), and the per-worker `Context` a handler runs with.

const std = @import("std");
const build_options = @import("build_options");
const thread_place = @import("../threads.zig");
const core = @import("../core/core.zig");
const lock = @import("../lock.zig");
const QuantSpec = @import("../proto/collection_config.zig").QuantSpec;
pub const Workspace = @import("workspace.zig").Workspace;
pub const FilteredPlan = @import("plan.zig").FilteredPlan;

/// The shared engine state a handler operates on.
///
/// A single mutex guards the collection registry. §6.3's "no allocation on the
/// query path" is about the *search* path; collection create/delete happen once
/// per benchmark run, so a lock there costs nothing measurable and removes a
/// whole class of race. Search takes a read of the pointer only, the
/// collection itself is immutable during search per §6's diagram ("Storage:
/// ... immutable during search").
pub const Engine = struct {
    alloc: std.mem.Allocator,
    mutex: lock.Mutex = .{},
    collections: std.ArrayList(*core.Collection) = .empty,

    /// §2: "several bfb code paths and human eyeballs read them."
    default_capacity: usize = 1_100_000,
    /// §5.5, 2 MiB pages behind the vector arena. Off only for A/B runs.
    huge_pages: bool = true,
    /// Where a `cached` or `cold` collection's arena file goes. `null` means
    /// the server was started without `--data-dir`, and a request for either
    /// placement is refused naming the flag rather than served from pinned
    /// memory.
    data_dir: ?[]const u8 = null,
    /// The placement for a collection that does not ask for one.
    ///
    /// `pinned` because §5.5 is "everything loaded in memory by default" and
    /// every result row on disk was measured that way. Qdrant's default for
    /// dense vectors is `Cached`, so an unconfigured bfb run puts the two
    /// engines in different placements — that is the §2 semantic gap, and
    /// `--default-placement` exists so the gap can be closed for a run rather
    /// than only described.
    default_placement: core.storage.Placement = .pinned,
    /// Threads to use for the bulk build. §6.5: "Bulk, post-ingest, all cores."
    build_threads: usize = 8,
    /// The cpus a bulk build may use, when `--pin` named a set. Null means
    /// "whatever this process already has", which is right for an unpinned
    /// run and wrong for a pinned one: the build is spawned from a worker
    /// pinned to a single core and would otherwise inherit that pin for its
    /// entire pool, running §6.5's "all cores" on exactly one.
    build_cpus: ?[]const usize = null,
    /// §8.7's option, as asked for by `--build-mode`.
    ///
    /// This said "conformance runs use the deterministic serial build", which
    /// they do not and never did: nothing outside a unit test assigned this
    /// field, so every run — conformance included — built in `parallel`.
    /// `spec.md` §8.7 states the true position ("(c) exists as `buildSerial`
    /// (tested bit-reproducible) but is not selectable at runtime, so
    /// conformance runs against the parallel build"), and the flag is what
    /// makes the second half of that sentence stop being true.
    build_mode: core.collection.BuildMode = .parallel,
    /// Link appends to a built graph in the background (`drainTail`) rather
    /// than leave them in the pending tail every query scans until a rebuild.
    /// `--no-drain` is the arm without it.
    drain_tail: bool = true,
    /// `--filtered-plan`: a plan every counted filter takes, in place of the
    /// one `filteredPlan` picks. A calibration arm, not a tuning knob: the
    /// cost model was fit at 2 requests in flight (0929) and W12 now runs W4's
    /// client, so refitting it needs each plan measured on the same query set.
    /// `null` is the model. `params.exact` still scans either way.
    filtered_plan: ?FilteredPlan = null,
    /// Whether a QueryBatch spreads its queries over the worker queue
    /// (`BatchJob`). `--no-batch-fanout` runs every batch on its dispatching
    /// worker, the A/B arm for laion W5 at 0.86x (1109): under W4's load the
    /// fan-out spreads one batch over every worker's cache, where Qdrant runs
    /// a segment's share of the batch on one thread.
    batch_fanout: bool = true,
    /// `--rescore-prefetch`: how quantized search's stage 2 asks for its fp32
    /// rows (findings 74). `whole` since ab-1112 measured it on dbpedia-100K's
    /// SQ8 ladder: W6 +1.7%, ef256 +2.0%, ef512 +2.1% over `off`, demand DRAM
    /// per query -16 to -18%, in every pass; `first` read about half that.
    rescore_prefetch: core.quantized_search.RescorePrefetch = .whole,
    /// Exact queries from separate requests on a collection past
    /// `exact_scan_large_bytes` share one pass, split across their workers
    /// (`collection.ExactGather`, findings 10). On since ab-1112 measured
    /// dbpedia-1m's W9 at 27 q/s against 12 one pass per query, demand DRAM
    /// per query -31%. `--no-exact-gather` is the A/B arm.
    exact_gather: bool = true,
    /// `--build-prefetch`: the fp32 build's and the drainer's ef_construct
    /// search asks for each neighbour's row before scoring it, as queries do
    /// (`build.Scorer.prefetch`). Findings 8's drainer cost at d=1536, about
    /// -9% an insertion in-process; off until the A/B measures it.
    build_prefetch: bool = false,
    /// Largest vector dimension any worker's scratch can hold.
    ///
    /// §6.3 forbids allocating on the query path, so `Workspace.query` is sized
    /// once at startup. A collection created with a larger dimension would make
    /// every upsert and query write past it, a client-triggerable
    /// out-of-bounds from a well-formed `CreateCollection`. The bound is
    /// enforced where the collection is created, not where the overflow would
    /// happen, so the failure names its cause.
    max_dim: usize = 4096,

    pub fn init(alloc: std.mem.Allocator) Engine {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Engine) void {
        // Ask every build and drain to stop first, as `drop` does: `deinit`
        // joins them, and a SIGTERM during a bulk build otherwise waited for
        // the whole graph (and then for SIGKILL). All flags before any join,
        // so the builds wind down together rather than one after another.
        for (self.collections.items) |c| c.drop_requested.store(true, .release);
        for (self.collections.items) |c| {
            c.deinit();
            self.alloc.destroy(c);
        }
        self.collections.deinit(self.alloc);
    }

    /// Look up by name, without taking a reference.
    ///
    /// For existence checks and for tests, which have no concurrent `Delete`.
    /// A handler that *dereferences* the result must use `acquire` instead:
    /// `Delete` runs on a worker like every other RPC, so a drop can free the
    /// collection while another worker is reading it.
    pub fn find(self: *Engine, name: []const u8) ?*core.Collection {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.findLocked(name);
    }

    /// A collection, held open for as long as the handle lives.
    pub const Handle = struct {
        coll: *core.Collection,

        pub fn release(self: Handle) void {
            _ = self.coll.users.fetchSub(1, .release);
        }
    };

    /// Look up by name and hold it open. The caller must `release`.
    ///
    /// The reference is taken under the registry lock, so it cannot race a
    /// `drop` that has already unlinked the collection: either this finds it
    /// and the drop waits, or the drop unlinked it first and this returns
    /// null.
    pub fn acquire(self: *Engine, name: []const u8) ?Handle {
        self.mutex.lock();
        defer self.mutex.unlock();
        const c = self.findLocked(name) orelse return null;
        _ = c.users.fetchAdd(1, .acquire);
        return .{ .coll = c };
    }

    fn findLocked(self: *Engine, name: []const u8) ?*core.Collection {
        for (self.collections.items) |c| {
            if (std.mem.eql(u8, c.name, name)) return c;
        }
        return null;
    }

    pub const Created = struct {
        coll: *core.Collection,
        /// False when the name was already taken and `coll` is that
        /// collection, untouched.
        created: bool,
    };

    /// Create under the registry lock, or report the existing one, in one
    /// step. `createCollection` needs the distinction: a check-then-create
    /// with two concurrent creates of the same name let both pass the check,
    /// one create the collection, and the other be handed the same pointer
    /// and write its own quantization settings over it while answering
    /// `result: true`.
    pub fn createOrFind(self: *Engine, name: []const u8, config: core.Config, quant: QuantSpec) !Created {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.findLocked(name)) |existing| return .{ .coll = existing, .created = false };

        const c = try self.alloc.create(core.Collection);
        errdefer self.alloc.destroy(c);
        c.* = try core.Collection.init(self.alloc, name, config);
        errdefer c.deinit();
        // Set before the append publishes the pointer. They used to be written
        // by the caller afterwards, without a handle: a `Delete` of the same
        // name in that window freed the collection under the write, and a
        // poll that reached `ensureIndexBuilding` first built an unquantized
        // store for a collection whose info then reported `scalar`.
        c.quant_mode = quant.mode;
        c.quant_quantile = quant.quantile;
        try self.collections.append(self.alloc, c);
        return .{ .coll = c, .created = true };
    }

    /// Start a background build if the collection needs one and none is running.
    ///
    /// The compare-exchange is what makes this safe to call from every poll:
    /// only the thread that wins the transition spawns, so a client polling
    /// once a second does not spawn a build per second.
    pub fn ensureIndexBuilding(self: *Engine, coll: *core.Collection) void {
        // Cheap early out for the steady state (`.ready` or `.building`), so
        // a poll per second or a query per microsecond does not contend on
        // the lock below.
        switch (coll.index_state.load(.acquire)) {
            .ready => return self.ensureTailDraining(coll),
            .building => return,
            .absent => {},
        }

        // The lock covers the compare-exchange *and* the handle bookkeeping,
        // so two winners of successive exchanges cannot interleave their
        // join/store (see `Collection.lifecycle.build_thread_lock`). Nothing inside
        // takes another lock: the join is of a thread that has already
        // flipped the state and is exiting, and the spawn does not block.
        coll.lifecycle.build_thread_lock.lock();
        defer coll.lifecycle.build_thread_lock.unlock();
        if (coll.index_state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic) != null) return;

        const Task = struct {
            fn run(c: *core.Collection, mode: core.collection.BuildMode, threads: usize, cpus: ?[]const usize) void {
                // Widen to the server's whole cpu set before spawning the
                // build pool. This thread was spawned by a worker pinned to
                // one core, and `std.Thread.spawn` children inherit the
                // parent's affinity, so without this every build thread lands
                // on that one core — §6.3 pins a worker to a core, it does not
                // pin the *engine* to one.
                if (cpus) |set| thread_place.pinToCpus(set);
                // Below the search workers, as Qdrant runs its HNSW builds:
                // inherited by every thread the build spawns.
                thread_place.lowerThreadPriority();
                core.collection.buildIndex(c, mode, threads) catch |cause| {
                    c.buildFailed(cause);
                };
            }
        };
        // Reap the previous build before starting another. Winning the
        // cmpxchg above means the prior build reached `ready` or `absent`, so
        // its thread has already exited and the join is immediate.
        if (coll.lifecycle.build_thread) |prev| {
            prev.join();
            coll.lifecycle.build_thread = null;
        }
        coll.build_prefetch = self.build_prefetch;
        const t = std.Thread.spawn(.{}, Task.run, .{ coll, self.build_mode, self.build_threads, self.build_cpus }) catch |cause| {
            coll.buildFailed(cause);
            return;
        };
        coll.lifecycle.build_thread = t;
    }

    /// Start the tail drainer if a built graph has appends past it and none
    /// is running. Two atomic loads on the steady state, since every search
    /// comes through here; the spawn itself takes `build_thread_lock`, as a
    /// build does, so the join-then-store cannot interleave.
    pub fn ensureTailDraining(self: *Engine, coll: *core.Collection) void {
        if (!self.drain_tail or build_options.live_insert) return;
        // Both bounds are physical offsets. Deleting a point in the graph
        // does not shrink the tail or cancel an append.
        if (coll.config.hnsw_m == 0 or coll.graph_count.load(.acquire) >= coll.id_space.count()) return;
        if (coll.lifecycle.drain_running.load(.acquire)) return;
        if (coll.quant.load(.acquire) != null) return;

        coll.lifecycle.build_thread_lock.lock();
        defer coll.lifecycle.build_thread_lock.unlock();
        if (coll.lifecycle.drain_running.cmpxchgStrong(false, true, .acq_rel, .monotonic) != null) return;

        const Task = struct {
            fn run(c: *core.Collection, threads: usize, cpus: ?[]const usize) void {
                // The whole server's cpus, as a build's, and *not* lowered:
                // a drain's work is bounded by the write rate, one insertion
                // per point, while a point left in the tail costs every query
                // that runs until a rebuild. Lowered, a rebuild under search
                // load never published inside W11 (findings 11).
                if (cpus) |set| thread_place.pinToCpus(set);
                core.collection.drainTail(c, threads);
            }
        };
        // `drain_running` false means the previous drainer has returned, or
        // is returning, from `drainTail`: the join is immediate.
        if (coll.lifecycle.drain_thread) |prev| {
            prev.join();
            coll.lifecycle.drain_thread = null;
        }
        coll.lifecycle.drain_thread = std.Thread.spawn(.{}, Task.run, .{ coll, self.build_threads, self.build_cpus }) catch {
            coll.lifecycle.drain_running.store(false, .release);
            return;
        };
    }

    pub fn drop(self: *Engine, name: []const u8) bool {
        // Unlink first, under the lock, so no new request can acquire it.
        self.mutex.lock();
        var doomed: ?*core.Collection = null;
        for (self.collections.items, 0..) |c, i| {
            if (std.mem.eql(u8, c.name, name)) {
                doomed = c;
                _ = self.collections.orderedRemove(i);
                break;
            }
        }
        self.mutex.unlock();

        const c = doomed orelse return false;
        // A build still running on it stops at its next node instead of
        // finishing a graph nothing will read (`Collection.drop_requested`).
        // The build holds no `users` reference; what the drop waited on is
        // `deinit` joining the build thread, 240 s for `bench1` on 0925.
        c.drop_requested.store(true, .release);
        // Then wait out the requests that acquired it before the unlink. The
        // wait is bounded because no new ones can arrive, and it happens
        // outside the registry lock so an in-flight search does not block
        // every other collection's lookups while it finishes.
        //
        // Spin briefly, then sleep. A search drains in microseconds and the
        // spin catches that without a syscall — but a *bulk build* is also a
        // user, and it holds the collection for as long as the build takes:
        // 250-348 s for 990,000 rows at d=1536. `Thread.yield` in a tight loop
        // is a spin, not a wait, so dropping a collection whose build was
        // still running burned a whole core for minutes and took it from the
        // eight threads doing the build. Measured at 568% CPU on a 200,000-row
        // collection that had not finished indexing.
        var spins: usize = 0;
        while (c.users.load(.acquire) != 0) {
            if (spins < 1000) {
                spins += 1;
                std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
            } else {
                // `std.Thread.sleep` moved under the `Io` interface in Zig
                // 0.16 and there is none here; `server.zig` waits the same way.
                var ts = std.os.linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
                _ = std.os.linux.nanosleep(&ts, null);
            }
        }
        // A mapped arena's file goes with the collection. `deinit` unmapped it
        // and left it on disk, so dbpedia 0927 reported 45.7 GB of storage at
        // W13 with bench1's, bench6's, bench7's, bench8's and bench12's dead
        // arenas in it, where Qdrant's figure fell as it dropped the same ones.
        // The path is taken before `deinit` frees the name it is built from.
        var pbuf: [512]u8 = undefined;
        const arena = if (c.config.placement.isMapped() and c.config.dir != null)
            core.Collection.arenaPath(&pbuf, c.config.dir.?, c.name)
        else
            null;
        c.deinit();
        self.alloc.destroy(c);
        if (arena) |path| core.storage.removeFile(path);
        return true;
    }
};

/// Everything a handler needs. One per worker thread.
pub const Context = struct {
    engine: *Engine,
    workspace: Workspace,
};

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

test "deinit during a build stops it rather than waiting for the graph" {
    // The graceful stop (SIGTERM) tears the engine down with `deinit`, which
    // joined a running bulk build without asking it to stop, as `drop` does.
    const dim = 16;
    const n = 6000;
    var prng = std.Random.DefaultPrng.init(0xde17);
    const rnd = prng.random();
    var v: [dim]f32 = undefined;

    var ref = Engine.init(testing.allocator);
    defer ref.deinit();
    const full = (try ref.createOrFind("full", .{ .dim = dim, .metric = .dot, .capacity = n }, .{})).coll;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.float(f32);
        _ = try full.upsert(.{ .num = i }, &v);
    }
    const t_full = core.collection.monotonicNs();
    try core.collection.buildIndex(full, .parallel, 2);
    const full_ns = core.collection.monotonicNs() - t_full;

    var e = Engine.init(testing.allocator);
    e.build_threads = 2;
    const c = (try e.createOrFind("doomed", .{ .dim = dim, .metric = .dot, .capacity = n }, .{})).coll;
    for (0..n) |i| {
        for (&v) |*x| x.* = rnd.float(f32);
        _ = try c.upsert(.{ .num = i }, &v);
    }
    e.ensureIndexBuilding(c);
    try testing.expectEqual(core.collection.IndexState.building, c.index_state.load(.acquire));
    const t_stop = core.collection.monotonicNs();
    e.deinit();
    const stop_ns = core.collection.monotonicNs() - t_stop;
    try testing.expect(stop_ns * 4 < full_ns);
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
        for (0..50) |i| try testing.expect(c.delete(.{ .num = i }));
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
            try testing.expect(c.lifecycle.drain_thread == null);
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
        c.lifecycle.build_thread.?.join();
        c.lifecycle.build_thread = null;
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
    if (coll.lifecycle.build_thread) |t| {
        t.join();
        coll.lifecycle.build_thread = null;
    }
    try testing.expect(coll.index_state.load(.acquire) != .building);
    try testing.expect(coll.graph != null);
}
