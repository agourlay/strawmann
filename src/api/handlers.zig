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

const std = @import("std");
const build_options = @import("build_options");

const proto = @import("../proto/proto.zig");
const net = @import("../net/net.zig");
const core = @import("../core/core.zig");
const text_mod = @import("../text/text.zig");
const collections = @import("collections.zig");
const lock = @import("../lock.zig");
const index = @import("../index/index.zig");
const dist = @import("../dist/dist.zig");
const sysinfo = @import("../sysinfo.zig");

const wire = proto.wire;
const msg = proto.messages;
const grpc = net.grpc;
const server = net.server;

pub const Status = grpc.Status;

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
    pub fn createOrFind(self: *Engine, name: []const u8, config: core.Config, quant: collections.QuantSpec) !Created {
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
        // join/store (see `Collection.build_thread_lock`). Nothing inside
        // takes another lock: the join is of a thread that has already
        // flipped the state and is exiting, and the spawn does not block.
        coll.build_thread_lock.lock();
        defer coll.build_thread_lock.unlock();
        if (coll.index_state.cmpxchgStrong(.absent, .building, .acq_rel, .monotonic) != null) return;

        const Task = struct {
            fn run(c: *core.Collection, mode: core.collection.BuildMode, threads: usize, cpus: ?[]const usize) void {
                // Widen to the server's whole cpu set before spawning the
                // build pool. This thread was spawned by a worker pinned to
                // one core, and `std.Thread.spawn` children inherit the
                // parent's affinity, so without this every build thread lands
                // on that one core — §6.3 pins a worker to a core, it does not
                // pin the *engine* to one.
                if (cpus) |set| net.server.pinToCpus(set);
                // Below the search workers, as Qdrant runs its HNSW builds:
                // inherited by every thread the build spawns.
                net.server.lowerThreadPriority();
                core.collection.buildIndex(c, mode, threads) catch {
                    // A failed build must not leave the collection wedged in
                    // `building` forever; returning it to `absent` lets the
                    // next poll retry. `status()` is derived, so the collection
                    // reports Yellow automatically for as long as it is not
                    // actually indexed.
                    c.index_state.store(.absent, .release);
                };
            }
        };
        // Reap the previous build before starting another. Winning the
        // cmpxchg above means the prior build reached `ready` or `absent`, so
        // its thread has already exited and the join is immediate.
        if (coll.build_thread) |prev| {
            prev.join();
            coll.build_thread = null;
        }
        coll.build_prefetch = self.build_prefetch;
        const t = std.Thread.spawn(.{}, Task.run, .{ coll, self.build_mode, self.build_threads, self.build_cpus }) catch {
            coll.index_state.store(.absent, .release);
            return;
        };
        coll.build_thread = t;
    }

    /// Start the tail drainer if a built graph has appends past it and none
    /// is running. Two atomic loads on the steady state, since every search
    /// comes through here; the spawn itself takes `build_thread_lock`, as a
    /// build does, so the join-then-store cannot interleave.
    pub fn ensureTailDraining(self: *Engine, coll: *core.Collection) void {
        if (!self.drain_tail or build_options.live_insert) return;
        if (coll.graph_count.load(.acquire) >= coll.count()) return;
        if (coll.drain_running.load(.acquire)) return;
        if (coll.quant.load(.acquire) != null) return;

        coll.build_thread_lock.lock();
        defer coll.build_thread_lock.unlock();
        if (coll.drain_running.cmpxchgStrong(false, true, .acq_rel, .monotonic) != null) return;

        const Task = struct {
            fn run(c: *core.Collection, threads: usize, cpus: ?[]const usize) void {
                // The whole server's cpus, as a build's, and *not* lowered:
                // a drain's work is bounded by the write rate, one insertion
                // per point, while a point left in the tail costs every query
                // that runs until a rebuild. Lowered, a rebuild under search
                // load never published inside W11 (findings 11).
                if (cpus) |set| net.server.pinToCpus(set);
                core.collection.drainTail(c, threads);
            }
        };
        // `drain_running` false means the previous drainer has returned, or
        // is returning, from `drainTail`: the join is immediate.
        if (coll.drain_thread) |prev| {
            prev.join();
            coll.drain_thread = null;
        }
        coll.drain_thread = std.Thread.spawn(.{}, Task.run, .{ coll, self.build_threads, self.build_cpus }) catch {
            coll.drain_running.store(false, .release);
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
    /// by `payload.Store.select` from the index (§6.3: preallocated, sized
    /// with the HNSW scratch to the largest collection this worker served).
    /// Two words per 64 points: the second half is `select`'s scratch.
    filter_bits: []u64 = &.{},
    /// A decoded sparse vector (upsert or query), `max_sparse_nnz` long, and
    /// the sparse search's per-point scores.
    sparse_indices: []u32 = &.{},
    sparse_values: []f32 = &.{},
    sparse_scratch: ?core.sparse.Space.Scratch = null,
    /// `ensureFusion`'s buffer.
    fusion: []index.Candidate = &.{},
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
    sample_prng: std.Random.DefaultPrng = .init(0),
    /// A `QueryGroups` request's state, and its round filter while it runs,
    /// which every search of the round ANDs in (`requestPredicate`).
    groups: core.groups.Scratch = .{},
    group_run: ?*const core.groups.Run = null,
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
        // Twice the words: the second half is `select`'s scratch for a
        // full-text match of several terms.
        const bits = try alloc.alloc(u64, 2 * ((want_cap + 63) / 64));
        errdefer alloc.free(bits);
        if (self.hnsw_owned) |*old| old.deinit(alloc);
        if (self.filter_bits.len > 0) alloc.free(self.filter_bits);
        self.filter_bits = bits;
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

    /// The text query's scratch. Its buffers grow on first use and with
    /// larger collections, so the steady state allocates nothing (§6.3).
    /// Every prefetch stage's ranking of a fusion query, side by side.
    pub fn ensureFusion(self: *Workspace, alloc: std.mem.Allocator) ![]index.Candidate {
        if (self.fusion.len == 0) self.fusion = try alloc.alloc(index.Candidate, msg.max_prefetch * max_limit);
        return self.fusion;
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
        self.sample_prng = std.Random.DefaultPrng.init(sysinfo.monotonicNs() ^ @intFromPtr(self));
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
        alloc.free(self.fusion);
        alloc.free(self.multi);
        alloc.free(self.sample_out);
        alloc.free(self.sample_seen);
        self.order.deinit(alloc);
        alloc.free(self.order_values);
    }
};

/// Everything a handler needs. One per worker thread.
pub const Context = struct {
    engine: *Engine,
    workspace: Workspace,
};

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

    pub fn parse(p: grpc.Path) Rpc {
        inline for (comptime std.enums.values(Rpc)) |rpc| {
            if (comptime rpc.method()) |m| {
                if (p.eql(m.service, m.method)) return rpc;
            }
        }
        return .unknown;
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

pub fn err(req: *const server.Request, status: Status, message: []const u8) server.Completion {
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = status,
        .message = message,
    };
}

pub fn ok(req: *const server.Request, body: []const u8) server.Completion {
    std.debug.assert(req.stream_idx < 1024);
    return .{
        .conn = req.conn,
        .stream_idx = req.stream_idx,
        .stream_id = req.stream_id,
        .status = .ok,
        .body = body,
    };
}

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

/// Map a decode failure onto a status, preserving the detail the decoder
/// recorded about *which* unsupported construct was present.
pub fn decodeErr(req: *const server.Request, e: anyerror) server.Completion {
    return switch (e) {
        msg.DecodeError.Unimplemented => err(req, .unimplemented, msg.unimplemented_detail),
        msg.DecodeError.InvalidArgument => blk: {
            // Read once and clear, so a detail set by this request cannot be
            // reported by a later one on the same worker whose decoder had
            // nothing specific to say.
            const detail = msg.takeInvalidDetail();
            break :blk err(req, .invalid_argument, if (detail.len > 0) detail else "missing or invalid field");
        },
        else => err(req, .invalid_argument, "malformed protobuf"),
    };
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

/// Qdrant's default when a request does not say: rescore on, except for
/// TurboQuant at 4 bits (`quantized_vectors.rs:198-203`), whose scores it
/// serves as they are.
fn defaultRescore(coll: *const core.Collection) bool {
    return switch (coll.quant_mode) {
        .turbo => |bits| bits != .b4,
        else => true,
    };
}

// =========================================================================
// qdrant.Points/Upsert
// =========================================================================

/// §6.2: "Upsert decode writes **directly into final storage**, the point's
/// vector lands in `vectors.bin`'s mapped arena, not in an intermediate
/// `Vec<f32>`."
///
/// The one unavoidable copy is the memcpy out of the network frame into the
/// arena row, which `DenseVector.copyInto` performs. There is no intermediate
/// list of points and no per-point allocation.
fn upsert(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const up = msg.UpsertPoints.decode(&r) catch |e| return decodeErr(req, e);

    const held = ctx.engine.acquire(up.collection_name) orelse
        return err(req, .not_found, "collection not found");
    defer held.release();
    const coll = held.coll;

    var it = up.pointIterator();
    var written: usize = 0;
    // Every exit from the loop below must invalidate, not just the successful
    // one. A batch that fails partway, a dimension mismatch, a bad id, or
    // hitting the preallocated capacity, has already written points, and
    // returning without invalidating leaves the collection `.ready` with
    // `indexed_count < count()`. `status()` then reports Yellow forever *and*
    // `ensureIndexBuilding` can never win its compare-exchange, so no rebuild
    // ever runs and the ingested points are permanently unsearchable.
    defer if (written > 0) {
        core.collection.invalidateIndex(coll);
        // Only from `.ready`: `ensureIndexBuilding` would start builds during
        // bulk ingest. Before this the drainer started only from a read, so a
        // write-only stretch left its tail for the next rebuild (findings 8:
        // 179,100 points on sift1m 0930 once W11's search had stopped).
        if (coll.index_state.load(.acquire) == .ready) ctx.engine.ensureTailDraining(coll);
    };

    while (it.next() catch |e| return decodeErr(req, e)) |pt| {
        // The dense vector, unnamed or under the dense space's name, and the
        // sparse one under the sparse space's (`core/sparse.zig`).
        var dense_opt: ?msg.DenseVector = null;
        var multi_opt: ?msg.MultiDenseVector = null;
        var sparse_opt: ?msg.SparseVector = null;
        switch (pt.vectors) {
            .single => |v| switch (v) {
                .dense => |d| dense_opt = d,
                .multi => |m| multi_opt = m,
                .sparse => return err(req, .invalid_argument, "a sparse vector must be sent under its name"),
            },
            .named => |bytes| {
                var nit = msg.NamedVectorIterator.init(bytes);
                while (nit.next() catch |e| return decodeErr(req, e)) |e| {
                    if (coll.sparse) |*sp| if (std.mem.eql(u8, e.name, sp.name)) {
                        if (e.vector != .sparse) return err(req, .invalid_argument, "a dense vector under the sparse vector's name");
                        sparse_opt = e.vector.sparse;
                        continue;
                    };
                    if (!std.mem.eql(u8, e.name, coll.config.dense_name)) {
                        return err(req, .invalid_argument, "Wrong input: Not existing vector name");
                    }
                    switch (e.vector) {
                        .dense => |d| dense_opt = d,
                        .multi => |m| multi_opt = m,
                        .sparse => return err(req, .invalid_argument, "a sparse vector under the dense vector's name"),
                    }
                }
            },
            .none => return err(req, .invalid_argument, "point has no vector"),
        }
        // A multivector, for a multivector collection (`core/multivector.zig`).
        var multi_n: usize = 0;
        if (multi_opt) |mv| {
            if (coll.multi == null) return err(req, .invalid_argument, "Wrong input: a multivector sent to a vector that is not one");
            const buf = ctx.workspace.ensureMulti(ctx.engine.alloc) catch return err(req, .internal, "workspace allocation failed");
            multi_n = mv.copyInto(buf, coll.config.dim) catch |e| return decodeErr(req, e);
            if (!allFinite(buf[0..multi_n])) return err(req, .invalid_argument, "vector contains a NaN or infinite component");
            // The arena row is the first sub-vector; `dense` below stands for it.
            dense_opt = .{ .raw = std.mem.sliceAsBytes(buf[0..coll.config.dim]) };
        }
        // A point holding only some of its named vectors is legal in Qdrant;
        // every point here has a row in the dense arena.
        const dense = dense_opt orelse return err(req, .unimplemented, "a point without the collection's dense vector");
        var sparse_n: usize = 0;
        if (sparse_opt) |sv| {
            ctx.workspace.ensureSparseBuffers(ctx.engine.alloc) catch return err(req, .internal, "workspace allocation failed");
            sparse_n = sv.read(ctx.workspace.sparse_indices, ctx.workspace.sparse_values) catch |e| return decodeErr(req, e);
        }
        if (dense.dim() != coll.config.dim) {
            return err(req, .invalid_argument, "vector dimension does not match collection");
        }

        // Copy out of the frame into the workspace, preprocess, then into the
        // arena. The workspace hop exists because cosine normalisation mutates
        // the vector and the frame buffer is shared, immutable input.
        const scratch = ctx.workspace.query[0..coll.config.dim];
        _ = dense.copyInto(scratch) catch return err(req, .invalid_argument, "vector too large");
        if (!allFinite(scratch)) return err(req, .invalid_argument, "vector contains a NaN or infinite component");

        const external = toExternalId(pt.id) orelse
            return err(req, .invalid_argument, "malformed point id");

        // The payload goes in with the vector (§3: a blob per point), as the
        // wire bytes of its map entries; an upsert without one clears what
        // the point had, which is what Qdrant's does.
        const payload_bytes = pt.payload_raw orelse &.{};
        const upserted = if (multi_opt != null)
            coll.upsertMultiWithPayload(external, ctx.workspace.multi[0..multi_n], payload_bytes, msg.PointStruct.payload_field)
        else
            coll.upsertWithPayload(external, scratch, payload_bytes, msg.PointStruct.payload_field);
        const off = upserted catch |e| return switch (e) {
            core.collection.Error.CapacityExceeded => err(req, .resource_exhausted, "collection at preallocated capacity (§3)"),
            core.collection.Error.DimensionMismatch => err(req, .invalid_argument, "vector dimension does not match collection"),
            core.collection.Error.PayloadRejected => err(req, .invalid_argument, "payload rejected: malformed map entries, or over 16 MiB for one point"),
            else => err(req, .internal, "upsert failed"),
        };
        // An upsert replaces the whole point: one sent without its sparse
        // vector no longer has one.
        if (coll.sparse) |*sp| {
            if (sparse_opt != null) {
                sp.set(off, ctx.workspace.sparse_indices[0..sparse_n], ctx.workspace.sparse_values[0..sparse_n]) catch |e| return switch (e) {
                    error.DuplicateIndex => err(req, .invalid_argument, "sparse vector has a duplicate index"),
                    error.LengthMismatch => err(req, .invalid_argument, "sparse vector indices and values differ in length"),
                    error.NonFinite => err(req, .invalid_argument, "sparse vector contains a NaN or infinite value"),
                    error.OutOfMemory => err(req, .resource_exhausted, "out of memory indexing a sparse vector"),
                };
            } else sp.clear(off);
        } else if (sparse_opt != null) return err(req, .invalid_argument, "Wrong input: Not existing vector name");
        written += 1;
    }

    // §2: "**`wait` on upsert.** `--wait-on-upsert` sets `wait: true`. Honour
    // it as 'visible to subsequent reads', not as 'fsynced'." Writes land in
    // the arena synchronously here, so they are already visible; the flag
    // changes only which status we report.
    const status: msg.UpdateStatus = if (up.wait) .completed else .acknowledged;
    return writeOperationResponse(req, out, coll, status);
}

/// `PointsOperationResponse`, with the collection's next operation id.
fn writeOperationResponse(req: *const server.Request, out: *server.ResponseBuf, coll: *core.Collection, status: msg.UpdateStatus) server.Completion {
    var w = wire.Writer.init(out.available());
    const resp = msg.PointsOperationResponse{
        .operation_id = coll.nextOperationId(),
        .status = status,
        .time = 0,
    };
    resp.encode(&w) catch return err(req, .internal, "response buffer overflow");
    return ok(req, out.commit(w.pos));
}

// =========================================================================
// qdrant.Points/CreateFieldIndex, qdrant.Points/SetPayload
// =========================================================================

/// §2 phase 3: "`/qdrant.Points/CreateFieldIndex` — any payload flag without
/// `--skip-field-indices`." bfb calls it once per `-k` field, before the
/// upload, with `FieldType::Keyword` and `wait: true`, and `unwrap()`s the
/// answer — which is why W12 carried `--skip-field-indices` for as long as
/// this returned UNIMPLEMENTED, and why Qdrant's W12 was a full scan.
///
/// Keyword, integer, float, datetime and text indexes; the rest (`geo`,
/// `bool`, `uuid`) are refused by name. The field name is a JSON path, as
/// Qdrant parses it (`json_path_from_proto`, update_common.rs:723), so a
/// nested path such as `a[].b` indexes the values a condition on it reads.
fn createFieldIndex(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const cf = msg.CreateFieldIndexCollection.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(cf.collection_name) orelse
        return err(req, .not_found, "collection not found");
    defer held.release();
    const coll = held.coll;

    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    _ = core.payload.parsePath(cf.field_name, &steps) catch |e| return switch (e) {
        error.InvalidPath => blk: {
            std.debug.assert(msg.invalidJsonPath(cf.field_name) == error.InvalidArgument);
            break :blk err(req, .invalid_argument, msg.takeInvalidDetail());
        },
        error.PathTooLong => err(req, .unimplemented, "a field index path of more than 32 steps"),
    };
    // Qdrant's `convert_field_type` (update_common.rs at e58b886f3): an
    // absent type is INVALID_ARGUMENT; an unknown one with params is
    // INVALID_ARGUMENT, and without params asks Qdrant to infer the type
    // from the stored payloads, which is not done here; params of another
    // type than `field_type` are INVALID_ARGUMENT.
    const field_type = cf.field_type orelse
        return err(req, .invalid_argument, "cannot convert field_type");
    const variants = msg.CreateFieldIndexCollection.params_variant_of_type;
    if (field_type >= variants.len) {
        if (cf.params_variant != null) return err(req, .invalid_argument, "field type is missing");
        return err(req, .unimplemented, "field index type inference (an unknown field_type without params)");
    }
    if (cf.params_variant) |v| if (v != variants[@intCast(field_type)])
        return err(req, .invalid_argument, "field_type and field_index_params do not match");
    const kind = core.payload.Kind.fromFieldType(field_type) orelse
        return err(req, .unimplemented, "field index types other than keyword, integer, float, datetime and text");
    const built = if (kind == .text) blk: {
        const opts = switch (textIndexOptions(cf.text_params)) {
            .options => |o| o,
            .rejected => |rj| return err(req, rj.status, rj.why),
        };
        break :blk coll.createPayloadTextIndex(cf.field_name, opts);
    } else coll.createPayloadIndex(cf.field_name, kind);
    built catch |e| return switch (e) {
        core.collection.Error.IndexKindMismatch => err(req, .invalid_argument, "field is already indexed as another type"),
        core.collection.Error.OutOfMemory => err(req, .resource_exhausted, "out of memory building the payload index"),
        else => err(req, .internal, "payload index build failed"),
    };

    // Built synchronously, so it is complete whether or not `wait` was
    // asked; the status reports `wait` as upsert's does, which is what
    // Qdrant answers (Acknowledged without it).
    return writeOperationResponse(req, out, coll, if (cf.wait) .completed else .acknowledged);
}

/// `textIndexOptions`'s answer: the options to build, or the refusal.
const TextIndexParse = union(enum) {
    options: text_mod.tokenizer.Options,
    rejected: struct { status: Status, why: []const u8 },
};

fn unsupportedText(why: []const u8) TextIndexParse {
    return .{ .rejected = .{ .status = .unimplemented, .why = why } };
}

/// The text index decisions.md (2026-10-07, 2026-12-12) puts in scope, from
/// Qdrant's `TextIndexParams`: the `word` tokenizer, `lowercase`, English
/// stopwords and the English Snowball stemmer, scored with BM25 or, without
/// `scoring`, serving full-text filters only. No params is Qdrant's default
/// index (`word`, lowercase). `phrase_matching` is kept: without it a
/// `phrase` filter on the field matches nothing, as in Qdrant, whose
/// `scoring` does not turn it on. Everything else that would change what the
/// index computes is refused by name; placement (`on_disk`, `memory`,
/// `enable_hnsw`) changes neither a score nor a match and is accepted.
fn textIndexOptions(params: ?msg.TextIndexParams) TextIndexParse {
    const p = params orelse return .{ .options = .{ .scoring = false } };
    switch (p.tokenizer) {
        .word => {},
        .unknown => return .{ .rejected = .{ .status = .invalid_argument, .why = "unknown tokenizer type" } },
        else => return unsupportedText("text index tokenizers other than `word`"),
    }
    if (p.scoring) |s| if (s != .bm25) return unsupportedText("text index scoring other than BM25");
    if (p.token_len_bounds) return unsupportedText("text index `min_token_len` and `max_token_len`");
    if (p.ascii_folding orelse false) return unsupportedText("text index `ascii_folding`");
    if (p.custom_stopwords) return unsupportedText("custom text index stopwords");
    var english_stopwords = false;
    for (p.stopwordLanguages()) |lang| {
        if (!std.mem.eql(u8, lang, "english")) return unsupportedText("text index stopwords other than `english`");
        english_stopwords = true;
    }
    var english_stemmer = false;
    if (p.snowball_language) |lang| {
        if (!std.mem.eql(u8, lang, "english")) return unsupportedText("text index stemmers other than Snowball `english`");
        english_stemmer = true;
    }
    return .{ .options = .{
        .lowercase = p.lowercase orelse true,
        .english_stopwords = english_stopwords,
        .english_stemmer = english_stemmer,
        .scoring = p.scoring != null,
        .phrase_matching = p.phrase_matching orelse false,
    } };
}

/// `/qdrant.Points/Delete` by a list of ids. A deleted point leaves search at
/// once, and a text index's BM25 statistics with it (`Collection.delete`).
/// An id the collection does not hold is not an error, as in Qdrant.
fn deletePoints(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const dp = msg.DeletePoints.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(dp.collection_name) orelse
        return err(req, .not_found, "collection not found");
    defer held.release();
    const coll = held.coll;

    if (dp.filter_raw != null) return err(req, .unimplemented, "Delete selected by filter (only by id list)");
    if (dp.ids_raw == null) return err(req, .invalid_argument, "points selector is required");

    var it = dp.idIterator();
    // As an upsert does: a delete that makes a vacuum due must take the
    // collection out of `.ready`, or the poll that would start the rebuild
    // (`ensureIndexBuilding`) never does (`core.collection.vacuumDue`).
    var deleted: usize = 0;
    defer if (deleted > 0) core.collection.invalidateIndex(coll);
    while (it.next() catch |e| return decodeErr(req, e)) |pid| {
        const external = toExternalId(pid) orelse
            return err(req, .invalid_argument, "malformed point id");
        if (coll.delete(external)) deleted += 1;
    }
    return writeOperationResponse(req, out, coll, if (dp.wait) .completed else .acknowledged);
}

/// §2 phase 2: `/qdrant.Points/SetPayload`, `--set-payload`. Merges the
/// given keys over each selected point's payload; other keys survive
/// (Qdrant's `set_payload`, as opposed to `overwrite_payload`).
fn setPayload(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const sp = msg.SetPayloadPoints.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(sp.collection_name) orelse
        return err(req, .not_found, "collection not found");
    defer held.release();
    const coll = held.coll;

    if (sp.filter_raw != null) return err(req, .unimplemented, "SetPayload selected by filter (only by id list)");
    if (sp.ids_raw == null) return err(req, .invalid_argument, "points_selector is required");

    // Qdrant's `set_payload` (lib/shard/src/update/payload.rs at e58b886f3)
    // applies the ids in chunks of `PAYLOAD_OP_BATCH_SIZE` = 32, and after a
    // chunk answers `No point with id ... found` (NOT_FOUND) if any of its
    // ids was missing: the chunk's existing points keep the new payload, and
    // later chunks are not applied. Same here.
    const chunk = 32;
    var missing = false;
    var i: usize = 0;
    var it = sp.idIterator();
    while (it.next() catch |e| return decodeErr(req, e)) |pid| : (i += 1) {
        const external = toExternalId(pid) orelse
            return err(req, .invalid_argument, "malformed point id");
        const found = coll.setPayload(external, sp.payload_raw orelse &.{}, msg.SetPayloadPoints.payload_field) catch |e| return switch (e) {
            core.collection.Error.PayloadRejected => err(req, .invalid_argument, "payload rejected: malformed map entries, or over 16 MiB for one point"),
            else => err(req, .internal, "set payload failed"),
        };
        if (!found) missing = true;
        if (missing and i % chunk == chunk - 1) return err(req, .not_found, "point not found");
    }
    if (missing) return err(req, .not_found, "point not found");
    return writeOperationResponse(req, out, coll, if (sp.wait) .completed else .acknowledged);
}

// =========================================================================
// qdrant.Points/Scroll
// =========================================================================

/// §2: `/qdrant.Points/Scroll`, `--scroll`, and UUID pre-fetch for
/// `--uuid-query`. §12 puts it in the phase-2 proto set; W13 is the workload.
///
/// Paging is by point id, which is a different traversal from anything else in
/// the engine: no vector is touched at all. That makes it the one workload that
/// exercises storage and the id map without the distance kernel in the way.
fn scroll(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const sp = msg.ScrollPoints.decode(&r) catch |e| return decodeErr(req, e);

    const held = ctx.engine.acquire(sp.collection_name) orelse
        return err(req, .not_found, "collection not found");
    defer held.release();
    const coll = held.coll;

    // Everything we do not store is refused rather than ignored. Returning a
    // page with the vectors field simply absent would read as "these points
    // have no vectors", which is a different and wrong answer.
    if (sp.with_vectors) return err(req, .unimplemented, "vector retrieval in results (phase 2)");
    if (sp.has_shard_key) return err(req, .unimplemented, "sharding (§1 non-goal)");
    if (sp.order_by) |ob| return scrollOrdered(ctx, req, coll, sp, ob, out);

    const start: ?core.ExternalId = if (sp.offset) |o| toExternalId(o) orelse
        return err(req, .invalid_argument, "malformed point id in offset") else null;

    // A filtered scroll admits the points the filter does, in id order, the
    // same predicate a filtered query uses (`preparePredicate`).
    const filter_opt = sp.filter() catch |e| return decodeErr(req, e);
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (filter_opt) |*f| {
        ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
            return err(req, .internal, "workspace allocation failed");
        pred = preparePredicate(ctx, coll, f, &pred_state).filter;
    }

    // The page is bounded by the per-worker scratch, and a larger `limit` is
    // refused as QueryBatch refuses one: clamping it would answer a short
    // page with a cursor, which a client reads as "fewer than you asked
    // for, more to come" rather than as a refusal.
    if (sp.limit > ctx.workspace.scroll_ids.len)
        return err(req, .invalid_argument, "limit exceeds this server's maximum of " ++ max_limit_text);
    const page = core.scroll.scrollFiltered(coll, start, pred, ctx.workspace.scroll_ids[0..sp.limit]) catch
        return err(req, .internal, "scroll failed");

    var w = wire.Writer.init(out.available());
    var uuid_buf: [36]u8 = undefined;
    if (page.next) |n| {
        const nested = w.beginNested(1, 2) catch return err(req, .internal, "response buffer overflow");
        toPointId(n, &uuid_buf).encode(&w) catch return err(req, .internal, "response buffer overflow");
        w.endNested(nested) catch return err(req, .internal, "response buffer overflow");
    }
    for (page.ids) |id| {
        const blob: []const u8 = if (sp.with_payload) coll.payload.get(coll.id_space.lookup(id).?) else &.{};
        // Payloads are unbounded where ids are not: refuse the page by name
        // rather than failing mid-encode.
        const need = 64 + msg.payloadEncodedBound(blob);
        if (w.buf.len - w.pos < need) return err(req, .resource_exhausted, "Scroll page with payloads would exceed the response buffer; lower limit, or raise the server's response_buffer");
        const nested = w.beginNested(2, if (blob.len > 8000) 3 else 2) catch return err(req, .internal, "response buffer overflow");
        (msg.RetrievedPoint{ .id = toPointId(id, &uuid_buf), .payload = blob }).encode(&w) catch
            return err(req, .internal, "response buffer overflow");
        w.endNested(nested) catch return err(req, .internal, "response buffer overflow");
    }
    // `time` is field 3 here, not the 2 every other response in §12 uses, and
    // the worker appends it after the handler returns.
    var completion = ok(req, out.commit(w.pos));
    completion.time_field = 3;
    return completion;
}

/// A scroll page by `order_by`: the rows `orderedRows` answers, each with
/// its order value, and no next page (Qdrant pages an order by its
/// `start_from` and a filter instead).
fn scrollOrdered(ctx: *Context, req: *const server.Request, coll: *core.Collection, sp: msg.ScrollPoints, ob: msg.OrderBy, out: *server.ResponseBuf) server.Completion {
    // Qdrant's check comes first (`LocalShard::scroll_by`).
    if (sp.offset != null) return err(req, .invalid_argument, "Cannot use an `offset` when using `order_by`. The alternative for paging is to use `order_by.start_from` and a filter to exclude the IDs that you've already seen for the `order_by.start_from` value");
    if (sp.limit > Workspace.max_limit)
        return err(req, .invalid_argument, "limit exceeds this server's maximum of " ++ max_limit_text);
    const filter_opt = sp.filter() catch |e| return decodeErr(req, e);
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const plan = switch (orderPlan(coll, ob, &steps)) {
        .plan => |p| p,
        .refused => |f| return err(req, f.status, f.message),
    };
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");
    const rows = switch (orderedRows(ctx, coll, &plan, &filter_opt, sp.limit)) {
        .rows => |r| r,
        .refused => |f| return err(req, f.status, f.message),
    };
    var w = wire.Writer.init(out.available());
    var uuid_buf: [36]u8 = undefined;
    for (rows) |row| {
        const blob: []const u8 = if (sp.with_payload) coll.payload.get(row.off) else &.{};
        const need = 64 + msg.order_value_max + msg.payloadEncodedBound(blob);
        if (w.buf.len - w.pos < need) return err(req, .resource_exhausted, "Scroll page with payloads would exceed the response buffer; lower limit, or raise the server's response_buffer");
        const nested = w.beginNested(2, if (blob.len > 8000) 3 else 2) catch return err(req, .internal, "response buffer overflow");
        (msg.RetrievedPoint{ .id = toPointId(coll.id_space.external(row.off), &uuid_buf), .payload = blob, .order_value = row.value }).encode(&w) catch
            return err(req, .internal, "response buffer overflow");
        w.endNested(nested) catch return err(req, .internal, "response buffer overflow");
    }
    var completion = ok(req, out.commit(w.pos));
    completion.time_field = 3;
    return completion;
}

/// What an `order_by` orders: its key's path, and what the index there
/// holds.
const OrderPlan = struct { order: core.order.Order, kind: core.order.Kind };

threadlocal var order_detail: [400]u8 = undefined;

/// The plan for `ob`, its path's steps written to `steps`, or Qdrant's
/// refusal: a key that is not a path, or one with no index that orders
/// (`MissingRangeIndexForOrderBy`, a bad request).
fn orderPlan(coll: *const core.Collection, ob: msg.OrderBy, steps: *[core.payload.max_path_steps]core.payload.PathStep) union(enum) { plan: OrderPlan, refused: QueryFailure } {
    const path = core.payload.parsePath(ob.key, steps) catch |e| return .{ .refused = switch (e) {
        error.InvalidPath => blk: {
            std.debug.assert(msg.invalidJsonPath(ob.key) == error.InvalidArgument);
            break :blk .{ .status = .invalid_argument, .message = msg.takeInvalidDetail() };
        },
        error.PathTooLong => .{ .status = .unimplemented, .message = "an order_by path of more than 32 steps" },
    } };
    const order: core.order.Order = .{
        .first = path.first,
        .steps = steps[0..path.steps],
        .dir = if (ob.desc) .desc else .asc,
        .start = ob.start,
    };
    const kind = coll.payload.orderKind(order.first, order.steps) orelse {
        const shown = ob.key[0..@min(ob.key.len, 120)];
        const message = std.fmt.bufPrint(&order_detail, "No range index for `order_by` key: `{s}`. Please create one to use `order_by`. Check https://qdrant.tech/documentation/concepts/indexing/#payload-index to see which payload schemas support Range conditions", .{shown}) catch "No range index for `order_by` key";
        return .{ .refused = .{ .status = .invalid_argument, .message = message } };
    };
    return .{ .plan = .{ .order = order, .kind = kind } };
}

/// The first `want` rows of `plan` among the points `filter_opt` admits, by
/// Qdrant's choice between its two plans (`read_ordered_filtered`): a
/// filter its index selects is read point by point and sorted when
/// streaming the order would check more points than it holds
/// (`should_pre_filter`); anything else streams. `ensureHnsw` must have run.
fn orderedRows(ctx: *Context, coll: *core.Collection, plan: *const OrderPlan, filter_opt: *const ?core.payload.Filter, want: usize) union(enum) { rows: []const core.order.Row, refused: QueryFailure } {
    const ws = &ctx.workspace;
    const oom: QueryFailure = .{ .status = .internal, .message = "workspace allocation failed" };
    // SAFETY: `requestPredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    const prepared = requestPredicate(ctx, coll, filter_opt, &pred_state);
    if (prepared) |p| if (p.selected) |sel| if (preFilterOrder(sel, coll.id_space.count(), want)) {
        ws.order.reset();
        const bits = ws.filter_bits;
        for (bits[0 .. (p.bound + 63) / 64], 0..) |word, wi| {
            var m = word;
            while (m != 0) : (m &= m - 1) {
                const off: u32 = @intCast(wi * 64 + @ctz(m));
                if (off >= p.bound) break;
                core.order.collect(coll, &ws.order, ctx.engine.alloc, &plan.order, plan.kind, null, off) catch return .{ .refused = oom };
            }
        }
        return .{ .rows = core.order.finish(coll, &ws.order, &plan.order, want) };
    };
    const filter: ?index.hnsw.Index.Filter = if (prepared) |p| p.filter else null;
    const rows = core.order.byIndex(coll, &ws.order, ctx.engine.alloc, &plan.order, filter, want) catch |e| return .{
        .refused = switch (e) {
            error.OutOfMemory => oom,
            // An index dropped since `orderPlan` looked.
            error.NoIndex => .{ .status = .invalid_argument, .message = "No range index for `order_by` key" },
        },
    };
    return .{ .rows = rows };
}

/// Qdrant's `should_pre_filter`: reading the `selected` points beats
/// streaming when the stream would check more points than that to find
/// `want` of them.
fn preFilterOrder(selected: usize, points: usize, want: usize) bool {
    const p = (@as(f64, @floatFromInt(selected)) + 1.0) / (@as(f64, @floatFromInt(points)) + 1.0);
    return @as(f64, @floatFromInt(want)) / p > @as(f64, @floatFromInt(selected));
}

/// An `order_by` query (Qdrant's `query_scroll` by field): the first `want`
/// rows, each scored 1, their order values beside them.
fn orderSearchOne(ctx: *Context, coll: *core.Collection, ob: msg.OrderBy, filter_opt: ?core.payload.Filter, want: usize) Searched {
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const plan = switch (orderPlan(coll, ob, &steps)) {
        .plan => |p| p,
        .refused => |f| return .{ .refused = f },
    };
    ctx.workspace.ensureOrder(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const rows = switch (orderedRows(ctx, coll, &plan, &filter_opt, want)) {
        .rows => |r| r,
        .refused => |f| return .{ .refused = f },
    };
    return orderHits(ctx, rows);
}

/// `order_by` over prefetch stages: Qdrant orders the points the stages
/// returned (a scroll by field filtered to their ids).
fn orderOverStages(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, ob: msg.OrderBy, want: usize) Searched {
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const plan = switch (orderPlan(coll, ob, &steps)) {
        .plan => |p| p,
        .refused => |f| return .{ .refused = f },
    };
    const ws = &ctx.workspace;
    ws.ensureOrder(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const buf = ws.ensureFusion(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    var total: usize = 0;
    for (0..q.prefetch_len) |i| {
        const run = switch (runStage(ctx, coll, q, i)) {
            .hits => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        for (run.hits) |c| {
            buf[total] = c;
            total += 1;
        }
    }
    const all = buf[0..total];
    std.mem.sort(index.Candidate, all, {}, struct {
        fn lt(_: void, a: index.Candidate, b: index.Candidate) bool {
            return a.id < b.id;
        }
    }.lt);
    ws.order.reset();
    for (all, 0..) |c, i| {
        if (i > 0 and c.id == all[i - 1].id) continue;
        core.order.collect(coll, &ws.order, ctx.engine.alloc, &plan.order, plan.kind, null, c.id) catch
            return refuse(.internal, "workspace allocation failed");
    }
    return orderHits(ctx, core.order.finish(coll, &ws.order, &plan.order, want));
}

fn orderHits(ctx: *Context, rows: []const core.order.Row) Searched {
    const ws = &ctx.workspace;
    for (rows, ws.results[0..rows.len], ws.order_values[0..rows.len]) |row, *c, *v| {
        c.* = .{ .id = row.off, .score = 1 };
        v.* = row.value;
    }
    return .{ .hits = ws.results[0..rows.len] };
}

/// The order values `encodeOne` writes beside `results`: an `order_by`
/// query's, from this worker's last search, else none.
fn orderValuesOf(ctx: *const Context, q: msg.QueryPoints, results: []const index.Candidate) []const core.payload.OrderValue {
    return if (isOrderQuery(q)) ctx.workspace.order_values[0..results.len] else &.{};
}

/// `ExternalId` -> wire `PointId`.
///
/// UUIDs are stored as a `u128` and go back on the wire as their canonical
/// 36-character text, so `scratch` must outlive the encode. Callers pass a
/// buffer that lives to the end of the response.
fn toPointId(id: core.ExternalId, scratch: *[36]u8) msg.PointId {
    return switch (id) {
        .num => |v| .{ .num = v },
        .uuid => {
            id.formatUuid(scratch);
            return .{ .uuid = scratch };
        },
    };
}

fn toExternalId(id: msg.PointId) ?core.ExternalId {
    return switch (id) {
        .num => |v| core.ExternalId{ .num = v },
        .uuid => |s| parseUuidLenient(s),
    };
}

/// Every textual UUID form Qdrant's `PointId` accepts (it goes through Rust's
/// `Uuid::parse_str`): the canonical hyphenated form, the 32-hex "simple"
/// form, and either of those wrapped as `urn:uuid:...` or `{...}`. Only the
/// canonical form is stored or answered; the rest are rewritten to it here so
/// `ids.parseUuid` stays the single strict parser.
fn parseUuidLenient(text: []const u8) ?core.ExternalId {
    var s = text;
    if (std.ascii.startsWithIgnoreCase(s, "urn:uuid:")) {
        s = s["urn:uuid:".len..];
    } else if (s.len >= 2 and s[0] == '{' and s[s.len - 1] == '}') {
        s = s[1 .. s.len - 1];
    }
    if (s.len == 36) return core.ids.ExternalId.parseUuid(s);
    if (s.len != 32) return null;
    var canon: [36]u8 = undefined;
    var i: usize = 0;
    for (s, 0..) |ch, k| {
        if (k == 8 or k == 12 or k == 16 or k == 20) {
            canon[i] = '-';
            i += 1;
        }
        canon[i] = ch;
        i += 1;
    }
    return core.ids.ExternalId.parseUuid(&canon);
}

test "point ids: every UUID spelling Qdrant accepts maps to the same id" {
    const canon = core.ids.ExternalId.parseUuid("550e8400-e29b-41d4-a716-446655440000").?;
    const forms = [_][]const u8{
        "550e8400-e29b-41d4-a716-446655440000",
        "550E8400-E29B-41D4-A716-446655440000",
        "550e8400e29b41d4a716446655440000",
        "urn:uuid:550e8400-e29b-41d4-a716-446655440000",
        "URN:UUID:550e8400e29b41d4a716446655440000",
        "{550e8400-e29b-41d4-a716-446655440000}",
        "{550e8400e29b41d4a716446655440000}",
    };
    for (forms) |f| {
        const got = toExternalId(.{ .uuid = f }) orelse return error.TestUnexpectedResult;
        try std.testing.expect(canon.eql(got));
    }
    // Still strict about everything else: wrong length, wrong hyphen
    // positions, non-hex, a brace with no partner.
    const bad = [_][]const u8{
        "",
        "550e8400-e29b-41d4-a716-44665544000",
        "550e8400e29b41d4a71644665544000",
        "550e8400e29b41d4a716446655440000zz",
        "550e8400-e29b41d4-a716-446655440000",
        "550e8400e29b41d4a71644665544000g",
        "{550e8400-e29b-41d4-a716-446655440000",
        "urn:uuid:",
    };
    for (bad) |b| try std.testing.expect(toExternalId(.{ .uuid = b }) == null);
}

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
fn queryBatch(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const qb = msg.QueryBatchPoints.decode(&r) catch |e| return decodeErr(req, e);

    const held = ctx.engine.acquire(qb.collection_name) orelse
        return err(req, .not_found, "collection not found");
    const coll = held.coll;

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
    if (ctx.engine.batch_fanout) {
        if (BatchJob.plan(req, qb)) |job| return runBatchJob(ctx, req, job, held);
    }
    defer held.release();

    var w = wire.Writer.init(out.available());
    var resp = msg.QueryBatchResponseWriter.init(&w);

    var it = qb.queryIterator();
    while (it.next() catch |e| return decodeErr(req, e)) |q| {
        const want = pageWant(q.limit, q.offset) orelse
            return err(req, .invalid_argument, "limit + offset exceeds this server's maximum of " ++ max_limit_text);
        const results = switch (searchOne(ctx, coll, q, want)) {
            .hits => |hits| hits,
            .refused => |f| return err(req, f.status, f.message),
        };
        if (encodeOne(coll, q, results, orderValuesOf(ctx, q, results), &w, &resp)) |f| return err(req, f.status, f.message);
    }

    // `time` is filled in by the I/O thread from the measured elapsed time
    // (§2: "measured honestly at the RPC boundary"), so the handler writes
    // nothing here. See `finishCompletion` in server.zig.
    return ok(req, out.commit(w.pos));
}

/// `Query`: one `QueryPoints`, answered as a `QueryBatch` of one is, its
/// points straight in `QueryResponse.result = 1` with no `BatchResult`
/// around them. bfb sends it for `sample: random` (its scroll's `sample`
/// mode, and the start of each `sequential` walk).
fn querySingle(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const q = msg.QueryPoints.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(q.collection_name) orelse
        return err(req, .not_found, "collection not found");
    defer held.release();
    const coll = held.coll;
    ctx.workspace.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");
    const want = pageWant(q.limit, q.offset) orelse
        return err(req, .invalid_argument, "limit + offset exceeds this server's maximum of " ++ max_limit_text);
    const results = switch (searchOne(ctx, coll, q, want)) {
        .hits => |hits| hits,
        .refused => |f| return err(req, f.status, f.message),
    };
    var w = wire.Writer.init(out.available());
    var resp = msg.QueryBatchResponseWriter{ .w = &w, .flat = true };
    if (encodeOne(coll, q, results, orderValuesOf(ctx, q, results), &w, &resp)) |f| return err(req, f.status, f.message);
    return ok(req, out.commit(w.pos));
}

/// `QueryGroups`: the query run in rounds by `core.groups.Run`, as Qdrant's
/// `GroupByDriver` runs it, each round's search with the round's filter
/// ANDed in, then the best groups encoded as `QueryGroupsResponse {
/// GroupsResult result = 1; }`, `GroupsResult { repeated PointGroup groups
/// = 1; }`, `PointGroup { GroupId id = 1; repeated ScoredPoint hits = 2; }`.
fn queryGroups(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const qg = msg.QueryPointGroups.decode(&r) catch |e| return decodeErr(req, e);
    // Every point scores 1 there, so its groups would rank in no order a
    // client could rely on.
    if (isOrderQuery(qg.query)) return err(req, .unimplemented, "order_by in a groups query");
    const held = ctx.engine.acquire(qg.query.collection_name) orelse
        return err(req, .not_found, "collection not found");
    defer held.release();
    const coll = held.coll;
    const ws = &ctx.workspace;
    ws.ensureHnsw(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");

    // Each round asks for `groups x group_size` points, which this
    // engine's result buffers bound as they bound a page.
    const per_round = qg.query.limit *| qg.group_size;
    if (per_round > Workspace.max_limit)
        return err(req, .invalid_argument, "limit x group_size exceeds this server's maximum of " ++ max_limit_text);
    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    const path = core.payload.parsePath(qg.group_by, &steps) catch
        return err(req, .invalid_argument, "group_by is not a valid JSON path");
    ws.groups.reset(ctx.engine.alloc, coll.config.capacity) catch
        return err(req, .internal, "workspace allocation failed");

    var q = qg.query;
    q.limit = per_round;
    q.offset = 0;
    q.prefetch_limit_scale = qg.group_size;
    const with_payload = q.with_payload;
    q.with_payload = false;
    var run = core.groups.Run.init(
        &ws.groups,
        ctx.engine.alloc,
        &coll.payload,
        .{ .key = path.first, .match = .all_empty },
        steps[0..path.steps],
        @intCast(qg.query.limit),
        @intCast(qg.group_size),
        if (isSampleQuery(q)) .none else .by_score,
    );
    ws.group_run = &run;
    defer ws.group_run = null;
    while (run.next() catch return err(req, .internal, "group allocation failed")) {
        const results = switch (searchOne(ctx, coll, q, per_round)) {
            .hits => |hits| hits,
            .refused => |f| return err(req, f.status, f.message),
        };
        var returned: usize = 0;
        for (results) |c| {
            if (!passesThreshold(coll, q, c.score)) continue;
            run.add(c.id, c.score) catch return err(req, .internal, "group allocation failed");
            returned += 1;
        }
        run.roundDone(returned);
    }
    run.distill();

    var points: usize = 0;
    var extra: usize = 0;
    for (0..run.bestCount()) |i| {
        const hits = run.groupHits(i);
        points += hits.len;
        extra += 32 + switch (run.groupKey(i)) {
            .string => |str| str.len,
            .integer => 0,
        };
        if (with_payload) for (hits) |h| {
            extra += msg.payloadEncodedBound(coll.payload.get(h.offset));
        };
    }
    var w = wire.Writer.init(out.available());
    if (!queryBatchFits(w.buf.len, points, extra))
        return err(req, .resource_exhausted, "QueryGroups response would exceed the response buffer; lower limit or group_size, or raise the server's response_buffer");
    encodeGroups(coll, q, &run, with_payload, &w) catch
        return err(req, .internal, "response buffer overflow");
    return ok(req, out.commit(w.pos));
}

fn encodeGroups(coll: *core.Collection, q: msg.QueryPoints, run: *const core.groups.Run, with_payload: bool, w: *wire.Writer) wire.Writer.Error!void {
    const result = try w.beginNested(1, 4);
    var uuid_buf: [36]u8 = undefined;
    for (0..run.bestCount()) |i| {
        const group = try w.beginNested(1, 4);
        const key = run.groupKey(i);
        const id = try w.beginNested(1, if (key == .string and key.string.len > 100) 3 else 1);
        switch (key) {
            // `GroupId { uint64 unsigned_value = 1; int64 integer_value = 2;
            // string string_value = 3; }`: a non-negative integer is
            // Qdrant's `NumberU64`, a negative one `NumberI64`.
            .integer => |n| if (n >= 0)
                try w.writeVarintFieldAlways(1, @intCast(n))
            else
                try w.writeVarintFieldAlways(2, @bitCast(n)),
            // Written even when empty: a oneof member set to "" is set.
            .string => |str| {
                try w.tag(3, .length_delimited);
                try w.varint(str.len);
                try w.raw(str);
            },
        }
        try w.endNested(id);
        for (run.groupHits(i)) |h| {
            const ext = coll.id_space.external(h.offset);
            const p: msg.ScoredPoint = .{
                .id = switch (ext) {
                    .num => |v| .{ .num = v },
                    .uuid => blk: {
                        ext.formatUuid(&uuid_buf);
                        break :blk .{ .uuid = &uuid_buf };
                    },
                },
                .score = reportedScore(coll, q, h.score),
                .version = 0,
                .payload = if (with_payload) coll.payload.get(h.offset) else &.{},
            };
            const n = try w.beginNested(2, if (p.payload.len > 8000) 3 else 2);
            try p.encode(w);
            try w.endNested(n);
        }
        try w.endNested(group);
    }
    try w.endNested(result);
}

/// Why one query of a batch was refused. Qdrant fails a `QueryBatch` as a
/// whole, so the first refusal is the batch's answer whichever query it was.
const QueryFailure = struct {
    status: Status,
    message: []const u8,
};

/// One query's answer: its ranked candidates, or why it was refused.
const Searched = union(enum) {
    hits: []index.Candidate,
    refused: QueryFailure,
};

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
    const scan_all = fullScanPreferred(coll);

    var n: usize = 0;
    var it = qb.queryIterator();
    while (it.next() catch return null) |q| {
        if (n == core.collection.max_gather) return null;
        if (!(q.params.exact or scan_all)) return null;
        // Anything with a filter, a refused option or a page past the bound
        // goes the ordinary way rather than being half-handled here.
        if (q.filter() catch return null) |_| return null;
        if (q.params.indexed_only or q.with_vectors) return null;
        if (q.using) |name| if (name.len > 0) return null;
        if (q.prefetch_len > 0) return null;
        const want = pageWant(q.limit, q.offset) orelse return null;
        if (want == 0 or want > Workspace.max_limit) return null;
        const query = q.query orelse return null;
        const dense = switch (query) {
            .nearest => |near| switch (near) {
                .dense => |d| d,
                .none, .id, .sparse, .multi => return null,
            },
            .text, .fusion, .mmr, .formula, .sample, .order_by => return null,
        };
        if (dense.dim() != coll.config.dim) return null;
        n += 1;
    }
    if (n < 2) return null; // one query is not a gather
    _ = batches_gathered.fetchAdd(1, .monotonic);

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
        _ = dense.copyInto(raw) catch {
            held.release();
            return err(req, .invalid_argument, "query vector too large");
        };
        if (!allFinite(raw)) {
            held.release();
            return err(req, .invalid_argument, "query vector contains a NaN or infinite component");
        }
        if (coll.config.datatype.normalisesAtIngest(coll.config.metric)) {
            _ = dist.norm.preprocessInPlace(coll.config.metric, raw);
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
        if (encodeOne(coll, q, tops[i].finish(), &.{}, &w, &resp)) |f| return err(req, f.status, f.message);
        i += 1;
    }
    return ok(req, out.commit(w.pos));
}

/// Validate one query and search it into this worker's result heap. Returns
/// the ranked candidates, or why the query was refused. Everything about the
/// query but the response encoding, so a fanned-out batch and the sequential
/// path answer a query identically.
///
/// Aligned because the graph walk is inlined here: see `dot_f32.Dot.call`.
fn searchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) align(64) Searched {
    // An *empty* `Filter{}` is a filter with no conditions, which Qdrant
    // answers as no filter at all (`QueryPoints.filter`); a condition this
    // engine cannot evaluate is refused by name at decode.
    const filter_opt = q.filter() catch |e| return switch (e) {
        msg.DecodeError.Unimplemented => refuse(.unimplemented, msg.unimplemented_detail),
        msg.DecodeError.InvalidArgument => blk: {
            const detail = msg.takeInvalidDetail();
            break :blk refuse(.invalid_argument, if (detail.len > 0) detail else "malformed filter");
        },
        else => refuse(.invalid_argument, "malformed filter"),
    };
    // Honouring it would mean skipping the unindexed tail, which this
    // engine has no way to do; ignoring it would return points the client
    // asked not to see. Same rule as `hnsw_config.on_disk`: refused by
    // name rather than silently degraded.
    if (q.params.indexed_only) return refuse(.unimplemented, "params.indexed_only");
    if (q.with_vectors) return refuse(.unimplemented, "vector retrieval in results (phase 2)");

    if (q.prefetch_len > 0) return fusedSearchOne(ctx, coll, q, want);
    const query = q.query orelse return refuse(.invalid_argument, "query is required");
    const nearest = switch (query) {
        .nearest => |near| near,
        .text => |tq| return textSearchOne(ctx, coll, q, tq, filter_opt, want),
        .fusion => return refuse(.invalid_argument, "a fusion query needs prefetch stages to fuse"),
        .mmr => |m| return mmrSearchOne(ctx, coll, q, m, want),
        .formula => return refuse(.invalid_argument, "Validation failed: cannot apply Formula without prefetches"),
        .sample => return sampleSearchOne(ctx, coll, filter_opt, want),
        .order_by => |ob| return orderSearchOne(ctx, coll, ob, filter_opt, want),
    };
    if (nearest == .sparse) return sparseSearchOne(ctx, coll, q, nearest.sparse, filter_opt, want);
    // The dense space by its name, or unnamed; Qdrant's message otherwise.
    if (q.using) |name| {
        if (name.len > 0 and !std.mem.eql(u8, name, coll.config.dense_name)) {
            return refuse(.invalid_argument, "Wrong input: Not existing vector name");
        }
    }
    const raw: []f32 = switch (nearest) {
        .dense => |dense| blk: {
            if (dense.dim() != coll.config.dim) {
                return refuse(.invalid_argument, "query dimension does not match collection");
            }
            const raw = ctx.workspace.query[0..coll.config.dim];
            _ = dense.copyInto(raw) catch return refuse(.invalid_argument, "query vector too large");
            break :blk raw;
        },
        // A dense query against a multivector collection is a set of one,
        // as in Qdrant; a multivector against a dense one is refused.
        .multi => |mv| blk: {
            if (coll.multi == null) return refuse(.invalid_argument, "Wrong input: a multivector query against a vector that is not one");
            const buf = ctx.workspace.ensureMulti(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
            const n = mv.copyInto(buf, coll.config.dim) catch return refuse(.invalid_argument, "malformed multivector query");
            break :blk buf[0..n];
        },
        .sparse => unreachable,
        .id => return refuse(.unimplemented, "query by point id (phase 2)"),
        .none => return refuse(.invalid_argument, "query.nearest.dense is required"),
    };

    // Decode into workspace, then preprocess exactly as ingest did.
    //
    // "Exactly as ingest did" is per *datatype*, not per metric
    // (`dist/datatype.zig`): a uint8 cosine collection stores raw bytes
    // and divides by the norms per comparison, because unit-vector
    // components truncate to 0 or 1 in a byte. Normalising the query
    // here anyway did just that: `Probe.init` converted the unit query to
    // u8, every component but the largest became 0, and every score was 0
    // (or NaN-guarded to 0). `Collection.prepareQuery` is the same funnel
    // for the in-process callers.
    // A NaN score compares false both ways in the heaps (`heap.zig`
    // `better`), so one non-finite component poisons the whole result
    // set. Qdrant refuses these too.
    if (!allFinite(raw)) return refuse(.invalid_argument, "query vector contains a NaN or infinite component");
    if (coll.config.datatype.normalisesAtIngest(coll.config.metric)) {
        // Each sub-vector of a multivector, as ingest did.
        var i: usize = 0;
        while (i < raw.len) : (i += coll.config.dim) _ = dist.norm.preprocessInPlace(coll.config.metric, raw[i .. i + coll.config.dim]);
    }

    // A query is as good a reason to start the build as a poll is. Builds
    // used to start only from `Collections/Get`, because that is what
    // bfb's `wait_index` loop calls; with `--skip-wait-index --search`
    // nothing ever called it, so the collection answered every query by
    // brute force for the whole run and reported Yellow throughout. One
    // atomic load per query when the index is already `.ready` or
    // `.building`, which is the steady state; the spawn happens once.
    //
    // Only for a query that would *use* the graph. An `exact` query never
    // does, and W9 (`--search-exact`) is the bandwidth measurement: a
    // background build it did not ask for, running on `build_threads`
    // cores while it scans, is exactly the confound §7.1 forbids.
    // §2: `params.hnsw_ef` and `params.exact` are the two knobs bfb sets.
    // `exact` forces brute force, it is the recall ground truth (§6.5) and
    // W9's benchmark, so the approximate path must never serve it.
    //
    // Not the only reason for a plain scan: Qdrant 1.19 answers an
    // unfiltered query with a plain scan whenever the collection is
    // smaller than `hnsw_config.full_scan_threshold` (`fullScanPreferred`
    // below), and a comparison of Qdrant-exact against strawmann-
    // approximate on a small collection is not a comparison of engines.
    // `m: 0` has no main graph, so an unfiltered query scans
    // (`hnsw.Index.searchBlocks`), and so does a filter the block walk below
    // cannot start on.
    const no_main_graph = coll.config.hnsw_m == 0;
    var exact = q.params.exact or fullScanPreferred(coll) or (no_main_graph and filter_opt == null);
    // The build trigger keys on the *computed* `exact`, not the flag: a
    // collection under the full-scan threshold would never use the graph
    // either, and spawning a build for it is the same confound.
    if (!exact and coll.count() > 0) ctx.engine.ensureIndexBuilding(coll);
    //
    // `hnsw_ef` is client-controlled and must be clamped to the preallocated
    // scratch. §6.3 forbids allocating on the query path, so the frontier
    // and result heaps are sized once at `Workspace.max_ef`; an unclamped
    // `hnsw_ef` of 10^9 would index past them. §4's sweep tops out at
    // ef=512, so the ceiling is far above any legitimate request.
    //
    // Absent means the collection's `ef_construct`, which is Qdrant's
    // rule (`HnswGraphConfig::new`: `ef: ef_construct`; then
    // `search_with_graph`: `params.hnsw_ef.unwrap_or(self.config.ef)`,
    // then `max(ef, top)`, VERIFIED in `lib/segment/src/index/hnsw_index/`).
    // It was 128 here, so a query with no `hnsw_ef` ran at a width
    // unrelated to how the graph was built and different from what
    // Qdrant would use for the same request, a recall difference with no
    // flag behind it.
    const ef = effectiveEf(q.params.hnsw_ef, coll.config.hnsw_ef_construct, want);
    var top = index.TopK.init(ctx.workspace.results, want);

    // The filter, as the traversal's admission predicate, or, when scoring
    // the matching set outright is cheaper, as the whole search
    // (`filteredPlan`). `select` verified every admitted point against its
    // blob, so the plain path is exact over the set.
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| {
        pred = prepared.filter;
        if (no_main_graph and prepared.selected == null) exact = true;
        if (prepared.selected) |n| {
            const m0 = coll.config.hnsw_m * 2;
            // Without a main graph, only a payload block links the matching
            // set, and a value is a block from `full_scan_threshold` points
            // up: below that Qdrant's own planner scans too.
            const plan: FilteredPlan = if (exact)
                .scan
            else if (no_main_graph)
                (if (n < fullScanThresholdPoints(coll)) .scan else .walk)
            else
                ctx.engine.filtered_plan orelse filteredPlan(n, prepared.bound, ef, m0, coll.config.dim);
            switch (plan) {
                .scan => {
                    core.collection.searchSelected(coll, raw, ctx.workspace.filter_bits, @intCast(prepared.bound), &top);
                    return .{ .hits = top.finish() };
                },
                .two_hop => pred.?.two_hop = true,
                .walk => {},
            }
        }
    }

    // findings 10: concurrent exact scans of a 6 GB arena share no cache
    // lines, so separate requests' queries share one pass instead. Unfiltered
    // only; a filtered exact query scans the ordinary way.
    if (exact and pred == null and ctx.engine.exact_gather and
        core.collection.exact_gather.applies(coll))
    {
        ctx.workspace.ensureGather(ctx.engine.alloc, coll) catch
            return refuse(.internal, "workspace allocation failed");
        const scratch: core.collection.ExactGather.Scratch = .{
            .probe = ctx.workspace.gather_probe,
            .parts = ctx.workspace.gather_results,
        };
        if (core.collection.exact_gather.search(coll, raw, scratch, &top)) |_| {
            _ = exact_queries_gathered.fetchAdd(1, .monotonic);
            return .{ .hits = top.finish() };
        }
    }

    if (coll.quant.load(.acquire) != null and !exact) {
        // §6.7's two-stage path. `rescore` absent means the collection
        // default, which is on: silently skipping it would report a recall
        // the configuration cannot deliver (see the measured frontier in
        // core/collection.zig).
        const qp = core.quantized_search.QuantParams{
            .use = if (q.params.quantization.ignore orelse false) .ignore else .use,
            .rescore = q.params.quantization.rescore orelse defaultRescore(coll),
            .oversampling = q.params.quantization.oversampling orelse 1.0,
            .rescore_prefetch = ctx.engine.rescore_prefetch,
        };
        ctx.workspace.ensureQuant(ctx.engine.alloc, coll.config.dim) catch
            return refuse(.internal, "workspace allocation failed");
        core.quantized_search.searchQuantized(
            coll,
            .{ .query = raw, .ef = ef, .limit = want, .quant = qp, .filter = pred },
            ctx.workspace.searchScratch(ctx.engine.alloc),
            &top,
        ) catch return refuse(.internal, "quantized search failed");
    } else {
        core.collection.searchFiltered(coll, raw, ef, if (exact) .exact else .approximate, ctx.workspace.hnsw, pred, &top);
    }
    return .{ .hits = top.finish() };
}

/// Qdrant dev's `text` query: BM25 over the text index of the payload field
/// `using` names (decisions.md, 2026-10-07). The checks are Qdrant's
/// (`collection_query.rs`, `check_text_query`), in its order and with its
/// wording where the wording names no field.
fn textSearchOne(
    ctx: *Context,
    coll: *core.Collection,
    q: msg.QueryPoints,
    tq: msg.TextQuery,
    filter_opt: ?core.payload.Filter,
    want: usize,
) Searched {
    const field = q.using orelse "";
    if (field.len == 0) return refuse(.invalid_argument, "A text query needs `using` to name the payload field to search");
    const k1 = tq.k orelse text_mod.index.default_k1;
    const b = tq.b orelse text_mod.index.default_b;
    if (!std.math.isFinite(k1) or k1 < 0) return refuse(.invalid_argument, "`k` must be non-negative");
    if (!std.math.isFinite(b) or b < 0 or b > 1) return refuse(.invalid_argument, "`b` must be within [0, 1]");

    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| pred = prepared.filter;

    const scratch = ctx.workspace.ensureText(ctx.engine.alloc) catch
        return refuse(.internal, "workspace allocation failed");
    var top = index.TopK.init(ctx.workspace.results, want);
    coll.textSearch(scratch, field, tq.query, k1, b, pred, &top) catch |e| return switch (e) {
        error.NoTextIndex => refuse(.invalid_argument, "A text query needs a scoring text index on the field `using` names, which has none"),
        error.InvalidUtf8 => refuse(.invalid_argument, "text query is not valid UTF-8"),
        error.OutOfMemory => refuse(.resource_exhausted, "out of memory scoring a text query"),
    };
    return .{ .hits = top.finish() };
}

/// Qdrant's `DEFAULT_RRF_K` (`reciprocal_rank_fusion.rs` at dev 4f4580b8c):
/// 2, not the literature's 60.
const default_rrf_k = 2;

/// RRF's score for rank `pos` (from 0) of a stage weighted `weight`:
/// Qdrant's `position_score`, in f32 as Qdrant computes it.
fn rrfPositionScore(pos: usize, k: u32, weight: f32) f32 {
    if (weight <= 0) return 0;
    return 1.0 / (@as(f32, @floatFromInt(pos + 1)) / weight + @as(f32, @floatFromInt(k)) - 1.0);
}

/// DBSF's normalisation of one stage's scores, in place: Qdrant's
/// `distr_norm` (`score_fusion.rs`). The sample mean and variance by
/// Welford's method, then `(s - min) / (max - min)` over mean ± 3σ; one
/// point, or no spread, scores 0.5.
fn dbsfNormalise(c: []index.Candidate) void {
    if (c.len == 0) return;
    if (c.len == 1) {
        c[0].score = 0.5;
        return;
    }
    var mean: f32 = 0;
    var aggregate: f32 = 0;
    for (c, 1..) |x, k| {
        const old_delta = x.score - mean;
        mean += old_delta / @as(f32, @floatFromInt(k));
        aggregate += old_delta * (x.score - mean);
    }
    const sd = @sqrt(aggregate / @as(f32, @floatFromInt(c.len - 1)));
    const lo = mean - 3.0 * sd;
    const hi = mean + 3.0 * sd;
    for (c) |*x| x.score = if (lo == hi) 0.5 else (x.score - lo) / (hi - lo);
}

pub const dbsfNormaliseForTest = dbsfNormalise;

/// Each prefetch stage searched as a query of its own (`searchOne`), its
/// ranking kept with the scores its client would see, then fused as Qdrant's
/// `fusion_rescore`: RRF by rank, DBSF by normalised score, summed per point.
/// One level of prefetch; the query's filter applies to every stage, as
/// Qdrant merges it into them.
fn fusedSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    const query = q.query orelse return refuse(.unimplemented, "prefetch stages without a query (ordering by id)");
    const fusion = switch (query) {
        .fusion => |f| f,
        .formula => |bytes| return formulaSearchOne(ctx, coll, q, bytes, want),
        .sample => return sampleOverStages(ctx, coll, q, want),
        .order_by => |ob| return orderOverStages(ctx, coll, q, ob, want),
        else => return refuse(.unimplemented, "rescoring prefetched candidates with a vector or text query"),
    };
    const n = q.prefetch_len;
    const k: u32 = fusion.k orelse default_rrf_k;
    if (fusion.kind == .rrf) {
        if (k == 0) return refuse(.invalid_argument, "RRF `k` must be at least 1");
        if (fusion.weightsSlice()) |w| if (w.len != n) {
            return refuse(.invalid_argument, "Number of weights in RRF should match number of pre-fetches");
        };
    }
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    var total: usize = 0;
    for (0..n) |i| {
        var stage = q.prefetchStage(i) catch |e| return switch (e) {
            msg.DecodeError.Unimplemented => refuse(.unimplemented, msg.unimplemented_detail),
            else => refuse(.invalid_argument, "malformed prefetch stage"),
        };
        if (stage.score_threshold != null) return refuse(.unimplemented, "a prefetch stage's score_threshold");
        if (stage.filter_raw != null and q.filter_raw != null) return refuse(.unimplemented, "a filter on both a prefetch stage and its query");
        if (stage.filter_raw == null) stage.filter_raw = q.filter_raw;
        const stage_want = std.math.cast(usize, stage.limit) orelse Workspace.max_limit + 1;
        if (stage_want > Workspace.max_limit) return refuse(.invalid_argument, "prefetch limit past the page bound");
        const hits = switch (searchOne(ctx, coll, stage, stage_want)) {
            .hits => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        const from = total;
        for (hits) |c| {
            buf[total] = .{ .id = c.id, .score = reportedScore(coll, stage, c.score) };
            total += 1;
        }
        const ranked = buf[from..total];
        switch (fusion.kind) {
            .rrf => {
                const weight: f32 = if (fusion.weightsSlice()) |w| w[i] else 1.0;
                for (ranked, 0..) |*c, pos| c.score = rrfPositionScore(pos, k, weight);
            },
            .dbsf => {
                dbsfNormalise(ranked);
                const weight: f32 = if (i < fusion.weights_len) fusion.weights[i] else 1.0;
                for (ranked) |*c| c.score *= weight;
            },
        }
    }
    // Summed per point: sorted by id, each run one point.
    const all = buf[0..total];
    std.mem.sort(index.Candidate, all, {}, struct {
        fn lt(_: void, a: index.Candidate, b: index.Candidate) bool {
            return a.id < b.id;
        }
    }.lt);
    var top = index.TopK.init(ctx.workspace.results, want);
    var i: usize = 0;
    while (i < all.len) {
        var sum = all[i];
        var j = i + 1;
        while (j < all.len and all[j].id == sum.id) : (j += 1) sum.score += all[j].score;
        top.push(sum);
        i = j;
    }
    return .{ .hits = top.finish() };
}

/// One prefetch stage of `q`, run as `fusedSearchOne` runs it: the root
/// filter pushed down, the stage's limit bounded by the page.
fn runStage(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, i: usize) union(enum) { hits: struct { stage: msg.QueryPoints, hits: []index.Candidate }, refused: QueryFailure } {
    var stage = q.prefetchStage(i) catch |e| return .{ .refused = switch (e) {
        msg.DecodeError.Unimplemented => .{ .status = .unimplemented, .message = msg.unimplemented_detail },
        else => .{ .status = .invalid_argument, .message = "malformed prefetch stage" },
    } };
    if (stage.score_threshold != null) return .{ .refused = .{ .status = .unimplemented, .message = "a prefetch stage's score_threshold" } };
    if (stage.filter_raw != null and q.filter_raw != null) return .{ .refused = .{ .status = .unimplemented, .message = "a filter on both a prefetch stage and its query" } };
    if (stage.filter_raw == null) stage.filter_raw = q.filter_raw;
    const stage_want = std.math.cast(usize, stage.limit) orelse Workspace.max_limit + 1;
    if (stage_want > Workspace.max_limit) return .{ .refused = .{ .status = .invalid_argument, .message = "prefetch limit past the page bound" } };
    return switch (searchOne(ctx, coll, stage, stage_want)) {
        .hits => |h| .{ .hits = .{ .stage = stage, .hits = h } },
        .refused => |r| .{ .refused = r },
    };
}

/// Qdrant's `sample: random` (`scroll_randomly`): up to `limit + offset`
/// random live points the filter admits, each scored 1, uniformly
/// (`core.scroll.sampleRandom`). Qdrant applies no `score_threshold` to it.
fn sampleSearchOne(ctx: *Context, coll: *core.Collection, filter_opt: ?core.payload.Filter, want: usize) Searched {
    const ws = &ctx.workspace;
    ws.ensureSample(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| pred = prepared.filter;
    const picks = core.scroll.sampleRandom(coll, ws.sample_prng.random(), pred, ws.sample_seen, ws.sample_out[0..want]);
    for (picks, ws.results[0..picks.len]) |off, *c| c.* = .{ .id = off, .score = 1 };
    return .{ .hits = ws.results[0..picks.len] };
}

/// `sample: random` over prefetch stages: Qdrant samples the points the
/// stages returned (a scroll filtered to their ids), each once, scored 1.
fn sampleOverStages(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, want: usize) Searched {
    const ws = &ctx.workspace;
    ws.ensureSample(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const buf = ws.ensureFusion(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    var total: usize = 0;
    for (0..q.prefetch_len) |i| {
        const run = switch (runStage(ctx, coll, q, i)) {
            .hits => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        for (run.hits) |c| {
            buf[total] = c;
            total += 1;
        }
    }
    const all = buf[0..total];
    std.mem.sort(index.Candidate, all, {}, struct {
        fn lt(_: void, a: index.Candidate, b: index.Candidate) bool {
            return a.id < b.id;
        }
    }.lt);
    var distinct: usize = 0;
    for (all, 0..) |c, i| {
        if (i > 0 and c.id == all[i - 1].id) continue;
        all[distinct] = c;
        distinct += 1;
    }
    // A partial Fisher-Yates shuffle: the first `n` are a uniform sample.
    const rng = ws.sample_prng.random();
    const n = @min(want, distinct);
    for (0..n) |i| {
        const j = i + rng.uintLessThan(usize, distinct - i);
        std.mem.swap(index.Candidate, &all[i], &all[j]);
        ws.results[i] = .{ .id = all[i].id, .score = 1 };
    }
    return .{ .hits = ws.results[0..n] };
}

/// A formula over the points its prefetch stages return
/// (`core/formula.zig`): each point once, scored by the expression over its
/// stage scores (as each stage reports them) and its payload. A point the
/// formula cannot score fails the query, as in Qdrant.
fn formulaSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, bytes: []const u8, want: usize) Searched {
    var f: core.formula.Formula = .{};
    msg.decodeFormula(bytes, &f) catch |e| return switch (e) {
        msg.DecodeError.Unimplemented => refuse(.unimplemented, msg.unimplemented_detail),
        msg.DecodeError.InvalidArgument => blk: {
            const detail = msg.takeInvalidDetail();
            break :blk refuse(.invalid_argument, if (detail.len > 0) detail else "malformed formula");
        },
        else => refuse(.invalid_argument, "malformed formula"),
    };
    if (f.conds.hasText()) coll.payload.bindText(&f.conds);
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    // Each hit's stage in the id's high bits would not fit a u32; the
    // stage rides in the candidate order instead: `stage_of[k]` for `buf[k]`.
    var stage_of: [msg.max_prefetch * Workspace.max_limit]u8 = undefined;
    var total: usize = 0;
    for (0..q.prefetch_len) |i| {
        const run = switch (runStage(ctx, coll, q, i)) {
            .hits => |h| h,
            .refused => |r| return .{ .refused = r },
        };
        for (run.hits) |c| {
            buf[total] = .{ .id = c.id, .score = reportedScore(coll, run.stage, c.score) };
            stage_of[total] = @intCast(i);
            total += 1;
        }
    }
    // Grouped by point; a stable sort keeps each point's stages in order.
    var order: [msg.max_prefetch * Workspace.max_limit]u32 = undefined;
    for (order[0..total], 0..) |*o, k| o.* = @intCast(k);
    std.mem.sort(u32, order[0..total], buf, struct {
        fn lt(b: []index.Candidate, x: u32, y: u32) bool {
            return b[x].id < b[y].id or (b[x].id == b[y].id and x < y);
        }
    }.lt);
    var top = index.TopK.init(ctx.workspace.results, want);
    var i: usize = 0;
    while (i < total) {
        const id = buf[order[i]].id;
        var scores: core.formula.Scores = @splat(null);
        while (i < total and buf[order[i]].id == id) : (i += 1) {
            const k = order[i];
            if (scores[stage_of[k]] == null) scores[stage_of[k]] = buf[k].score;
        }
        var detail: []const u8 = "";
        const s = core.formula.score(&f, .{ .blob = coll.payload.get(id), .scores = &scores }, &detail) catch |e| {
            return refuse(.invalid_argument, formulaFailure(e, detail));
        };
        top.push(.{ .id = id, .score = s });
    }
    return .{ .hits = top.finish() };
}

threadlocal var formula_detail: [256]u8 = undefined;

/// Qdrant's messages for a point the formula cannot score.
fn formulaFailure(e: core.formula.EvalError, detail: []const u8) []const u8 {
    const shown = detail[0..@min(detail.len, 120)];
    return switch (e) {
        error.NoValue => std.fmt.bufPrint(&formula_detail, "Expected number value for {s} in the payload and/or in the formula defaults. Error: No value found in a payload nor defaults", .{shown}),
        error.NotANumber => std.fmt.bufPrint(&formula_detail, "Expected number value for {s} in the payload and/or in the formula defaults. Error: Value is not a number", .{shown}),
        error.NonFinite => std.fmt.bufPrint(&formula_detail, "The expression {s} produced a non-finite number", .{shown}),
    } catch "the formula could not score a point";
}

/// Maximal marginal relevance, as Qdrant's `maximal_marginal_relevance`
/// (lib/shard/src/query/mmr/mod.rs at dee95af44): the `candidates_limit`
/// nearest (the request's `limit` by default), then greedily the one with
/// the best `lambda * relevance - (1 - lambda) * max similarity to those
/// already picked`, `lambda = 1 - diversity`. Relevance is each candidate's
/// score against the query and similarity is between stored vectors, both
/// in the metric's internal score. Ties go to the last candidate in
/// Qdrant's order, which moves the last remaining candidate into a picked
/// one's place. Each point keeps its nearest score.
fn mmrSearchOne(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, m: msg.Mmr, want: usize) Searched {
    if (coll.multi != null) return refuse(.unimplemented, "MMR over a multivector");
    if (q.score_threshold != null) return refuse(.unimplemented, "score_threshold with an MMR query");
    if (m.nearest == .sparse) return refuse(.unimplemented, "MMR over a sparse vector");
    const diversity: f32 = m.diversity orelse 0.5;
    if (!(diversity >= 0 and diversity <= 1)) return refuse(.invalid_argument, "MMR diversity must be in [0, 1]");
    const lambda = 1.0 - diversity;
    const cands_want: usize = m.candidates_limit orelse std.math.cast(u32, q.limit) orelse Workspace.max_limit + 1;
    if (cands_want > Workspace.max_limit) return refuse(.invalid_argument, "MMR candidates_limit past the page bound");
    var stage = q;
    stage.query = .{ .nearest = m.nearest };
    stage.limit = cands_want;
    stage.offset = 0;
    const hits = switch (searchOne(ctx, coll, stage, cands_want)) {
        .hits => |h| h,
        .refused => |r| return .{ .refused = r },
    };
    const n = hits.len;
    if (n < 2 or want == 0) return .{ .hits = hits[0..@min(n, want)] };
    const buf = ctx.workspace.ensureFusion(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    // `buf[0..n]` the candidates, `buf[n..2n]` each one's best similarity
    // to the picks so far, `remaining` Qdrant's index set.
    const cands = buf[0..n];
    @memcpy(cands, hits);
    const max_sim = buf[n .. 2 * n];
    var remaining: [Workspace.max_limit]u16 = undefined;
    for (remaining[0..n], 0..) |*r, k| r.* = @intCast(k);
    var n_rem = n;
    const out = ctx.workspace.results;
    var picked: usize = 0;
    while (picked < want and n_rem > 0) {
        var best_pos: usize = 0;
        var best: f32 = -std.math.inf(f32);
        for (remaining[0..n_rem], 0..) |c, pos| {
            const v = if (picked == 0) cands[c].score else lambda * cands[c].score - (1.0 - lambda) * max_sim[c].score;
            if (v >= best) {
                best = v;
                best_pos = pos;
            }
        }
        const chosen = remaining[best_pos];
        remaining[best_pos] = remaining[n_rem - 1];
        n_rem -= 1;
        out[picked] = cands[chosen];
        picked += 1;
        for (remaining[0..n_rem]) |c| {
            const sim = core.collection.scoreStored(coll, cands[c].id, cands[chosen].id);
            if (picked == 1 or sim > max_sim[c].score) max_sim[c].score = sim;
        }
    }
    return .{ .hits = out[0..picked] };
}

/// A sparse query over the sparse space `using` names (`core/sparse.zig`):
/// exact, as Qdrant's inverted index is, over the points `filter_opt` admits.
fn sparseSearchOne(
    ctx: *Context,
    coll: *core.Collection,
    q: msg.QueryPoints,
    sv: msg.SparseVector,
    filter_opt: ?core.payload.Filter,
    want: usize,
) Searched {
    const sp = if (coll.sparse) |*s| s else return refuse(.invalid_argument, "Wrong input: the collection has no sparse vector");
    if (!std.mem.eql(u8, q.using orelse "", sp.name)) {
        return refuse(.invalid_argument, "Wrong input: a sparse query needs `using` to name the sparse vector");
    }
    // SAFETY: `preparePredicate` fills it whenever the filter it returns points into it.
    var pred_state: PredicateState = undefined;
    var pred: ?index.hnsw.Index.Filter = null;
    if (requestPredicate(ctx, coll, &filter_opt, &pred_state)) |prepared| pred = prepared.filter;

    ctx.workspace.ensureSparseBuffers(ctx.engine.alloc) catch return refuse(.internal, "workspace allocation failed");
    const scratch = ctx.workspace.ensureSparseScratch(ctx.engine.alloc, coll.config.capacity) catch
        return refuse(.internal, "workspace allocation failed");
    const n = sv.read(ctx.workspace.sparse_indices, ctx.workspace.sparse_values) catch
        return refuse(.invalid_argument, "malformed sparse query vector");
    var top = index.TopK.init(ctx.workspace.results, want);
    sp.search(
        ctx.engine.alloc,
        ctx.workspace.sparse_indices[0..n],
        ctx.workspace.sparse_values[0..n],
        if (pred) |p| .{ .pred = p.pred, .ctx = p.ctx } else null,
        scratch,
        &top,
    ) catch |e| return switch (e) {
        error.OutOfMemory => refuse(.resource_exhausted, "out of memory scoring a sparse query"),
        else => refuse(.invalid_argument, "malformed sparse query vector"),
    };
    return .{ .hits = top.finish() };
}

/// Where a query's predicate keeps its context: the two shapes outlive the
/// call that builds them, so the caller owns the storage.
const PredicateState = struct {
    bits: core.payload.BitsCtx,
    eval: core.payload.EvalCtx,
    /// The request's filter with its full-text matches bound to their
    /// fields' tokenizers (`Store.bindText`), when it has any.
    bound: core.payload.Filter,
    gated: GatedCtx,
};

/// The request's predicate ANDed with a group query's round filter
/// (`core.groups.Run.admits`), which `Workspace.group_gate` holds while a
/// `QueryGroups` runs.
const GatedCtx = struct {
    inner: ?index.hnsw.Index.Filter,
    gate: index.hnsw.Index.Filter,

    fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const GatedCtx = @ptrCast(@alignCast(ctx));
        if (self.inner) |f| if (!f.admits(node)) return false;
        return self.gate.admits(node);
    }
};

/// The predicate a query's search takes: its filter's, and a group round's
/// when one is running. Null for neither. Gated, the selection is unknown,
/// so the planner evaluates rather than scans a bitset.
fn requestPredicate(ctx: *Context, coll: *core.Collection, filter_opt: *const ?core.payload.Filter, state: *PredicateState) ?Prepared {
    const base: ?Prepared = if (filter_opt.*) |*f| preparePredicate(ctx, coll, f, state) else null;
    const run = ctx.workspace.group_run orelse return base;
    if (run.round_cands) |cands| {
        // The round's points are listed: those the request's filter admits
        // become the selection, so the planner sees how few they are.
        const ws = &ctx.workspace;
        const bound = coll.id_space.count();
        const kept = &ws.groups.kept;
        kept.clearRetainingCapacity();
        for (cands) |off| {
            if (off >= bound) continue;
            if (base) |b| if (!b.filter.admits(off)) continue;
            kept.appendAssumeCapacity(off);
        }
        const words = (bound + 63) / 64;
        @memset(ws.filter_bits[0..words], 0);
        for (kept.items) |off| ws.filter_bits[off / 64] |= @as(u64, 1) << @intCast(off % 64);
        state.bits = .{ .bits = ws.filter_bits, .bound = bound };
        return .{
            .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits },
            .selected = kept.items.len,
            .bound = bound,
        };
    }
    state.gated = .{ .inner = if (base) |b| b.filter else null, .gate = run.filter() };
    return .{
        .filter = .{ .pred = GatedCtx.pred, .ctx = &state.gated },
        .selected = null,
        .bound = coll.id_space.count(),
    };
}

const Prepared = struct {
    filter: index.hnsw.Index.Filter,
    /// Points the index selected, verified; null when no `must` condition
    /// is indexed and the predicate evaluates blobs directly.
    selected: ?usize,
    /// The point count the selection was built against.
    bound: usize,
};

/// Build the admission predicate for `f`: from the index into this worker's
/// bitset when a `must` condition has one, else by direct evaluation.
/// `ensureHnsw` must have run, so `filter_bits` covers the collection.
fn preparePredicate(ctx: *Context, coll: *core.Collection, request_filter: *const core.payload.Filter, state: *PredicateState) Prepared {
    const f: *const core.payload.Filter = if (request_filter.hasText()) blk: {
        state.bound = request_filter.*;
        coll.payload.bindText(&state.bound);
        break :blk &state.bound;
    } else request_filter;
    const bound = coll.id_space.count();
    std.debug.assert(ctx.workspace.filter_bits.len * 64 >= coll.config.capacity);
    if (coll.payload.select(f, ctx.workspace.filter_bits, bound)) |sel| {
        state.bits = .{ .bits = ctx.workspace.filter_bits, .bound = bound };
        return .{
            .filter = .{ .pred = core.payload.BitsCtx.pred, .ctx = &state.bits },
            .selected = sel.count,
            .bound = bound,
        };
    }
    state.eval = .{ .store = &coll.payload, .filter = f };
    return .{
        .filter = .{ .pred = core.payload.EvalCtx.pred, .ctx = &state.eval },
        .selected = null,
        .bound = bound,
    };
}

fn isTextQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .text else false;
}

fn isSampleQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .sample else false;
}

fn isOrderQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .order_by else false;
}

fn isFusionQuery(q: msg.QueryPoints) bool {
    return if (q.query) |query| query == .fusion or query == .formula else false;
}

/// A sparse dot product is reported as computed, as BM25 is.
fn isSparseQuery(q: msg.QueryPoints) bool {
    const query = q.query orelse return false;
    return query == .nearest and query.nearest == .sparse;
}

/// The score a client sees: a BM25 sum as computed, larger better, or the
/// vector metric's postprocessed similarity.
fn reportedScore(coll: *const core.Collection, q: msg.QueryPoints, internal: f32) f32 {
    return if (isTextQuery(q) or isSparseQuery(q) or isFusionQuery(q) or isSampleQuery(q) or isOrderQuery(q)) internal else coll.config.metric.postprocess(internal);
}

/// Whether a candidate passes the query's `score_threshold`. Qdrant
/// applies none to a sample: every point scores 1.
///
/// The threshold applies to the *returned* score, which for Euclid and
/// Manhattan is order-reversed relative to the internal similarity (§8.3).
/// Comparing the wrong one would silently invert the filter.
///
/// Strict, as Qdrant's is: `Distance::check_threshold` is `score >
/// threshold` for LargeBetter and `score < threshold` for SmallBetter
/// (VERIFIED, `lib/segment/src/types.rs`). A point scoring exactly the
/// threshold is dropped there, and it used to be kept here, so the two
/// engines disagreed on result count for the same request whenever a score
/// landed on the threshold, which for `score_threshold: 0` with
/// integer-valued uint8 dot products is not rare.
fn passesThreshold(coll: *const core.Collection, q: msg.QueryPoints, internal: f32) bool {
    const th = q.score_threshold orelse return true;
    // Every point scores 1 (`query_scroll`), and neither applies one.
    if (isSampleQuery(q) or isOrderQuery(q)) return true;
    const returned = reportedScore(coll, q, internal);
    return if (!isTextQuery(q) and coll.config.metric.postprocessReversesOrder())
        returned < th
    else
        returned > th;
}

pub fn refuse(status: Status, message: []const u8) Searched {
    return .{ .refused = .{ .status = status, .message = message } };
}

/// Encode one query's ranked candidates as its `BatchResult`, applying the
/// query's `offset` and `score_threshold`. Null when it was written, else
/// why it was not.
fn encodeOne(
    coll: *core.Collection,
    q: msg.QueryPoints,
    results: []const index.Candidate,
    order_values: []const core.payload.OrderValue,
    w: *wire.Writer,
    resp: *msg.QueryBatchResponseWriter,
) ?QueryFailure {
    const offset: usize = @intCast(q.offset);
    const start = @min(offset, results.len);

    // The response arena is fixed (`Config.response_buffer`, 256 KiB by
    // default) and a batch of large limits can exceed it. Checked before
    // any of this query's points are written, so the answer is the same
    // RESOURCE_EXHAUSTED naming the limit that an oversized request gets,
    // not an INTERNAL "response buffer overflow" that reads as a bug.
    // Payloads are the one part of a point with no fixed bound, so they are
    // summed here rather than priced into `maxEncodedSize`.
    var payload_bytes: usize = 0;
    if (q.with_payload) {
        for (results[start..]) |c| payload_bytes += msg.payloadEncodedBound(coll.payload.get(c.id));
    }
    // Order values are priced as payloads are, by the query that has them.
    if (order_values.len > 0) payload_bytes += (results.len - start) * msg.order_value_max;
    if (!queryBatchFits(w.buf.len - w.pos, results.len - start, payload_bytes)) {
        return .{ .status = .resource_exhausted, .message = "QueryBatch response would exceed the response buffer; lower limit or batch size, or raise the server's response_buffer" };
    }

    const overflow = QueryFailure{ .status = .internal, .message = "response buffer overflow" };
    const batch = if (resp.flat) null else resp.beginBatch() catch return overflow;
    // Hoisted out of the loop: `ScoredPoint.encode` copies the text into
    // the response buffer, but the slice must still be live at the moment
    // it is read, so it cannot be scoped to the expression that builds it.
    var uuid_buf: [36]u8 = undefined;
    for (results[start..], start..) |c, i| {
        // Qdrant applies none to a sample: every point scores 1.
        if (!passesThreshold(coll, q, c.score)) continue;
        const ext = coll.id_space.external(c.id);
        resp.point(.{
            .id = switch (ext) {
                .num => |v| .{ .num = v },
                .uuid => blk: {
                    ext.formatUuid(&uuid_buf);
                    break :blk .{ .uuid = &uuid_buf };
                },
            },
            .score = reportedScore(coll, q, c.score),
            .version = 0,
            .payload = if (q.with_payload) coll.payload.get(c.id) else &.{},
            .order_value = if (order_values.len > 0) order_values[i] else null,
        }) catch {
            return overflow;
        };
    }
    if (batch) |b| resp.endBatch(b) catch return overflow;
    return null;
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
        self.failure = f;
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
/// Exact queries answered through `collection.exact_gather`, for the tests
/// that pin `--exact-gather` on and off.
pub var exact_queries_gathered: std.atomic.Value(u64) = .init(0);

/// The dispatching worker: submit queries 1..n-1, run query 0, detach.
fn runBatchJob(ctx: *Context, req: *const server.Request, job: *BatchJob, held: Engine.Handle) server.Completion {
    // The handle outlives this call; the finisher releases it. Kept in the
    // job so the sub-requests need nothing but the job pointer.
    job.held = held;
    _ = batches_fanned_out.fetchAdd(1, .monotonic);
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
    return .{ .conn = req.conn, .stream_idx = req.stream_idx, .stream_id = req.stream_id, .status = .ok, .detached = true };
}

/// One query of a fanned-out batch, on whichever worker dequeued it.
fn runBatchSub(ctx: *Context, req: *const server.Request) void {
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
        const results = switch (searchOne(ctx, coll, q, slot.want)) {
            .hits => |hits| hits,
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
            if (encodeOne(coll, q, results, &.{}, &w, &resp)) |f| break :blk err(&parent, f.status, f.message);
        }
        break :blk ok(&parent, rb.commit(w.pos));
    };
    server.completeDetached(&parent, &rb, completion);
    // The dispatching worker's handle, held for the job's lifetime so the
    // collection could not be dropped under a sub-request. Released after
    // the completion is handed off: nothing reads the job past this point,
    // and the request buffer it lives in is the stream's until the I/O
    // thread drains that completion.
    job.held.release();
}

/// True when every component is a number the kernels and heaps can order.
///
/// One pass, but a cheap one: the same cache lines are about to be read again
/// by the preprocessing or the copy into the arena, so it is a bounds check
/// rather than a second sweep of memory.
fn allFinite(v: []const f32) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}

test "allFinite refuses NaN and both infinities, accepts zero and the extremes" {
    try std.testing.expect(allFinite(&.{}));
    try std.testing.expect(allFinite(&.{ 0, -0.0, 1.5, std.math.floatMax(f32), -std.math.floatMax(f32) }));
    try std.testing.expect(!allFinite(&.{ 1, std.math.nan(f32) }));
    try std.testing.expect(!allFinite(&.{ std.math.inf(f32), 1 }));
    try std.testing.expect(!allFinite(&.{ 1, -std.math.inf(f32), 1 }));
}

const max_limit_text = std.fmt.comptimePrint("{d}", .{Workspace.max_limit});

/// `limit + offset` for a QueryBatch page, or null when the preallocated
/// result heap (`Workspace.max_limit`) cannot hold it. Both come off the wire
/// as u64 and are added as u64, so `offset = 2^64-1` is refused rather than
/// wrapped.
fn pageWant(limit: u64, offset: u64) ?usize {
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

/// Whether one more `BatchResult` of `points` scored points fits in the
/// `remaining` bytes of the response buffer, at the worst-case encoding.
///
/// Per point: the `BatchResult.result` tag and 2-byte length reservation the
/// writer uses, plus `ScoredPoint.maxEncodedSize` (a UUID id is the widest).
/// Per batch: the `QueryBatchResponse.result` tag and its 4-byte reservation.
/// And the `time` field the I/O thread appends after the handler returns
/// (tag + f64), which the last batch must leave room for.
fn queryBatchFits(remaining: usize, points: usize, payload_bytes: usize) bool {
    // Four, not three: a point carrying a payload over 8 KiB reserves a
    // third length byte (`QueryBatchResponseWriter.point`).
    const per_point = 4 + msg.ScoredPoint.maxEncodedSize();
    const per_batch = 5;
    const time_field = 9;
    const need = std.math.mul(usize, points, per_point) catch return false;
    const with_payload = std.math.add(usize, need, payload_bytes) catch return false;
    return with_payload + per_batch + time_field <= remaining;
}

test "queryBatchFits is the worst-case bound: never says yes to what cannot be encoded" {
    // Encode a batch of `n` UUID points, the widest kind, into a buffer
    // exactly as large as the predicate allows, and check it always fits.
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
            try resp.point(.{
                .id = .{ .uuid = "550e8400-e29b-41d4-a716-446655440000" },
                .score = -1.0e30,
                .version = std.math.maxInt(u64),
            });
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

/// Qdrant 1.19's rule for when a graph is not worth traversing.
///
/// `hnsw/read_view/dispatch.rs`: an unfiltered search is `plain_search` when
/// `exact || is_hnsw_disabled || available_vector_count < full_scan_threshold`,
/// where that last threshold is in *points* and was derived at build time
/// (`hnsw/build.rs`) from the configured one in kilobytes:
/// `full_scan_threshold_kb * 1024 / avg_vector_size`, with
/// `avg_vector_size = size_of_available_vectors_in_bytes / total_vector_count`
/// = `dim * size_of::<T>()` for a dense storage of element `T`; the fallback
/// when that division has nothing to divide is 1. Quantization does not
/// enter: the size is the vector storage's, not the codes'. (VERIFIED at
/// v1.19.0; `DEFAULT_FULL_SCAN_THRESHOLD` is 10_000, `lib/segment/src/types.rs`.)
///
/// So a 1000-point d=128 fp32 collection, 512 KB, is answered exactly by
/// Qdrant at every `ef`, and strawmann accepted `full_scan_threshold` and
/// traversed anyway. Same rule, same integer arithmetic. The one divergence:
/// Qdrant's plain scan on a quantized collection scores the codes and
/// rescores, whereas strawmann's exact path is the fp32 scan (§6.5), which is
/// the answer that scan approximates.
///
/// Live points, as Qdrant's `available_vector_count` is (deleted excluded).
fn fullScanPreferred(coll: *const core.Collection) bool {
    return coll.count() < fullScanThresholdPoints(coll);
}

/// How an indexed filter's query is answered: score the matching set, walk the
/// graph ACORN-1 style (`hnsw.Index.expandTwoHop`), or walk it scoring every
/// neighbour.
pub const FilteredPlan = enum { scan, two_hop, walk };

/// `filteredPlan` prefers the exact scan for a filter admitting fewer than
/// one point in this many, while the scan costs less than
/// `selective_scan_bias` times the two-hop walk.
const selective_scan_below = 20;
const selective_scan_bias = 3;

/// The plan for a filter the index counted exactly.
///
/// The two-hop walk scores only admitted points, so its cost does not grow as
/// the filter tightens the way the plain walk's does (`plainFilteredSearch`).
/// What it needs is enough admitted points within two hops to fill each
/// expansion's `m0`: `m0²` two-hop neighbours at selectivity `s` hold
/// `s · m0²` of them, so below `s = 1 / m0` the expansions run short and the
/// walk strands. Measured in-process on 200,000 dbpedia-openai-1m vectors
/// (m=16, so m0=32), 300 held-out queries:
///
///                      recall@10 at ef 128    ms/query
///     1%, two-hop            0.8877             0.91   (s < 1/m0: strands)
///     1%, scan               1.0000             0.45
///     10%, two-hop           0.9900             1.57
///     10%, plain walk        0.9973             4.32
///     10%, scan              1.0000             4.87
///
/// Above that floor the two-hop walk scored about `1.5 · ef · m0` rows per
/// query (1.57 ms at ef 128 is ~6,500 rows at the scan's 0.24 µs each; 5.2 ms
/// at ef 512 is ~21,600), so the scan wins while the matching set is smaller
/// than that. Below the floor the choice is the one it always was, between
/// the scan and the plain walk.
///
/// Whether to score a filter's matching set outright instead of traversing
/// the graph under it.
///
/// A filtered traversal admits to the result heap and never prunes the
/// frontier until that heap is *full* (`hnsw.Index.Filter`), so it only stops
/// early once it has met `ef` admitted points, and it meets them at the
/// filter's selectivity. Expected nodes visited is therefore `ef / s` for
/// selectivity `s`, each scoring `m0` neighbours, and below some `s` that
/// exceeds the graph and the walk visits everything.
///
/// Measured, not argued: W12's 200-of-200,000 keyword filter
/// (s = 0.001) ran at 4.5 qps where a *full fp32 scan* of five times the data
/// (W9, 1M points) runs at 192: six million distance computations per query
/// for a set of 200 points the index had already named. The dispatch had
/// compared the matching set against `full_scan_threshold`, which is a
/// statement about unfiltered scans (10 KB is 20 points at d=128) and says
/// nothing about when a filtered traversal stops working.
///
/// So compare the two costs directly, using the *exact* count the index gives
/// rather than Qdrant's estimate:
///
///     plain      = selected
///     traversal  = (ef / (selected / n)) * m0
///
/// and plain wins exactly when `selected² < ef · m0 · n`. At n = 200,000,
/// ef = 128, m0 = 32 the crossover is a matching set of 28,621: W12's 200
/// scores directly, and a filter admitting half the collection still
/// traverses, which is the regime where the heap fills and the traversal is
/// the cheaper answer.
///
/// A filter no posting list answers has no count to compare (`select`
/// returns null) and is evaluated against the blobs during a traversal; a
/// selective one degenerates there exactly as this fixes for the indexed
/// case, which is the cost `docs/spec.md` records for an unindexed filter.
fn filteredPlan(selected: usize, bound: usize, ef: usize, m0: usize, dim: usize) FilteredPlan {
    const reach = std.math.mul(usize, selected, @max(m0, 1)) catch std.math.maxInt(usize);
    if (reach >= bound) {
        // In server cycles per query. Fit to the forced-plan ladders
        // (`planner_ab.py`, W12-sel10 at W4's client, both plans per ef
        // 32..512: sift1m and laion 1112, dbpedia-100K and h-and-m 1103).
        // It picks the faster plan at all twenty points, and at all forty
        // when each is split into the 10- and 9-keyword sizes queries
        // select (bfb draws with replacement: 63% and 31% of queries).
        //
        // - The scan reads every matched row: `scanRowCycles`. Per 64-byte
        //   line that is 16 to 18 cycles everywhere but laion at 25 (item
        //   75), so no constant per value or per line fits all four: 18 per
        //   line scans laion's nine-keyword queries at ef 256, where the
        //   walk is 1.5x faster. The old `selected · dim` did too.
        // - The two-hop walk is 1,000,000 + 580 per `ef · m0`: the least
        //   squares line through all twenty walk points at m0 = 32, 18,600
        //   cycles per unit of ef. It scores only admitted points, and most
        //   of a hop is neighbour lists and the filter, so it does not
        //   follow d: the corpora sit within -30% (dbpedia) and +20% (laion)
        //   of the line from ef 128 up, and up to +67% at ef 32, where the
        //   walk's ~ef^0.8 curve falls below a line.
        //
        // The near-ties: sift1m's 20,000 rows at ef 128 scan (2.90M against
        // 3.38M; measured two-hop 0.93x, and walking them cost the 1109 pair
        // 4.6%); laion's 9,000 at ef 256 walk (7.20M against 5.75M; 1.50x);
        // laion's 10,000 at ef 512 scan (8.00M against 10.5M; 0.86x);
        // dbpedia's 9,000 at ef 512 walk (13.8M against 10.5M; 1.14x). The
        // one wrong pick left is dbpedia's eight-keyword queries at ef 512
        // (6% of them), a 3% tie it walks.
        //
        // The 0929 model priced a walked row at ~4x a d=512 scanned row from
        // ladders run at 2 requests in flight, and so scanned laion from
        // ef 128 (two-hop 2.68x faster) and h-and-m at ef 512 (2.15x): the
        // 1102 pairs' 0.63x and 0.52x.
        const per_walk = std.math.mul(usize, @max(ef, 1), @max(m0, 1)) catch std.math.maxInt(usize);
        const walk_cost = (std.math.mul(usize, per_walk, 580) catch std.math.maxInt(usize)) +| 1_000_000;
        const scan_cost = std.math.mul(usize, selected, scanRowCycles(dim)) catch std.math.maxInt(usize);
        if (scan_cost < walk_cost) return .scan;
        // Recall, which the costs above do not price. A filter that follows
        // the vector leaves its admitted points where a two-hop walk reaches
        // them worst (`hnsw.Index.bridge`), and the tighter the filter the
        // more of the walk is spent crossing rejected points to find them.
        // Under `selective_scan_below` of the collection the scan is taken
        // while it costs less than `selective_scan_bias` walks: it is exact,
        // and on laion-small-clip's W16 it took the walk's instructions per
        // query at ef 32 from 1.94M to 1.36M and recall@10 on the ranges
        // admitting 3.1% to 5% from 0.974 to 1.000 (2026-11-13,
        // development-grade; Qdrant scans those ranges too). The bias is a
        // ceiling, not a fit: at 1M points of d=1536 the scan of 5% is 76M
        // cycles against a 1.6M walk and is never taken.
        const selective = (std.math.mul(usize, selected, selective_scan_below) catch std.math.maxInt(usize)) < bound;
        if (selective and scan_cost < walk_cost *| selective_scan_bias) return .scan;
        return .two_hop;
    }
    return if (plainFilteredSearch(selected, bound, ef, m0)) .scan else .walk;
}

/// The filtered scan's cycles per matched row of `dim` fp32 values: each
/// ladder's scan cycles over its mean selection (n · 9.56%), 145, 800, 1,530
/// and 2,250 at d = 128, 512, 1536, 2048, joined by straight lines and
/// proportional to `dim` outside them. A table, because laion's d=512 row is
/// dear (25 cycles per line against 16 to 18) and that is what puts its
/// nine-keyword queries on the walk at ef 256. If item 75's prefetch makes
/// laion's lines cheaper, this point moves with it.
fn scanRowCycles(dim: usize) usize {
    const points = [_][2]usize{ .{ 128, 145 }, .{ 512, 800 }, .{ 1536, 1530 }, .{ 2048, 2250 } };
    const first = points[0];
    const last = points[points.len - 1];
    if (dim <= first[0]) return dim * first[1] / first[0];
    if (dim >= last[0]) return (std.math.mul(usize, dim, last[1]) catch std.math.maxInt(usize)) / last[0];
    var i: usize = 1;
    while (points[i][0] < dim) i += 1;
    const lo = points[i - 1];
    const hi = points[i];
    return lo[1] + (hi[1] - lo[1]) * (dim - lo[0]) / (hi[0] - lo[0]);
}

fn plainFilteredSearch(selected: usize, bound: usize, ef: usize, m0: usize) bool {
    // Saturating, because all four come from a request or a collection and
    // the products are large: at the clamps `ef · m0 · n` is ~10^12.
    const lhs = std.math.mul(usize, selected, selected) catch return false;
    const rhs = blk: {
        const a = std.math.mul(usize, @max(ef, 1), @max(m0, 1)) catch break :blk std.math.maxInt(usize);
        break :blk std.math.mul(usize, a, @max(bound, 1)) catch std.math.maxInt(usize);
    };
    return lhs < rhs;
}

/// `hnsw_config.full_scan_threshold` in points (`collection.fullScanThresholdPoints`).
fn fullScanThresholdPoints(coll: *const core.Collection) usize {
    return core.collection.fullScanThresholdPoints(coll);
}

/// The traversal width for one query: Qdrant's rule, clamped to the scratch.
///
/// `hnsw_ef` absent means the collection's `ef_construct`, then at least
/// `top` (`max(ef, top)` in `graph_layers.rs`), then never more than
/// `Workspace.max_ef` because the heaps are preallocated at that size (§6.3).
/// Split out so the rule is testable without a socket: it used to be inline
/// with a literal 128 in the else-branch, and nothing exercised that branch.
fn effectiveEf(requested: ?u64, ef_construct: usize, want: usize) usize {
    const base: usize = if (requested) |e|
        @min(@as(usize, @intCast(@min(e, @as(u64, Workspace.max_ef)))), Workspace.max_ef)
    else
        @min(ef_construct, Workspace.max_ef);
    return @min(@max(base, want), Workspace.max_ef);
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;

test "textIndexOptions builds the word/BM25 index and names each refusal with its status" {
    const bm25: msg.TextIndexParams = .{ .tokenizer = .word, .scoring = .bm25 };
    try testing.expectEqual(text_mod.tokenizer.Options{}, textIndexOptions(bm25).options);
    // Without `scoring`, or without params: a filter-only index.
    try testing.expectEqual(text_mod.tokenizer.Options{ .scoring = false }, textIndexOptions(null).options);
    try testing.expectEqual(text_mod.tokenizer.Options{ .scoring = false }, textIndexOptions(.{ .tokenizer = .word }).options);
    // `phrase_matching` is kept, and `scoring` does not imply it.
    try testing.expectEqual(text_mod.tokenizer.Options{ .phrase_matching = true }, textIndexOptions(.{ .tokenizer = .word, .scoring = .bm25, .phrase_matching = true }).options);
    const Case = struct { p: ?msg.TextIndexParams, status: Status, why: []const u8 };
    for ([_]Case{
        .{ .p = .{ .tokenizer = .unknown, .scoring = .bm25 }, .status = .invalid_argument, .why = "unknown tokenizer type" },
        .{ .p = .{ .tokenizer = .whitespace, .scoring = .bm25 }, .status = .unimplemented, .why = "text index tokenizers other than `word`" },
        .{ .p = .{ .tokenizer = .word, .scoring = @fromBackingInt(@intCast(1)) }, .status = .unimplemented, .why = "text index scoring other than BM25" },
    }) |c| {
        const rj = textIndexOptions(c.p).rejected;
        try testing.expectEqual(c.status, rj.status);
        try testing.expectEqualStrings(c.why, rj.why);
    }
}

test "a selective filter scores its matching set; a permissive one traverses" {
    // The regime W12 measured: 200 of 200,000 at ef=128, m0=32. It traversed,
    // and the traversal visited the whole graph because the result heap never
    // filled — 4.5 qps against the 192 qps of a full fp32 scan of five times
    // the data.
    try testing.expect(plainFilteredSearch(200, 200_000, 128, 32));
    // The crossover, sqrt(ef*m0*n) = 28,621: either side of it.
    try testing.expect(plainFilteredSearch(28_000, 200_000, 128, 32));
    try testing.expect(!plainFilteredSearch(29_000, 200_000, 128, 32));
    // A permissive filter traverses: the heap fills, and scanning half the
    // collection is the more expensive answer.
    try testing.expect(!plainFilteredSearch(100_000, 200_000, 128, 32));
    // A wider walk is worth more work, so it raises the crossover.
    try testing.expect(plainFilteredSearch(29_000, 200_000, 512, 32));
    // Every filter on a small collection scores directly: at n=600 the
    // crossover (sqrt(600*32*600) = 3,394) is past the collection itself.
    try testing.expect(plainFilteredSearch(590, 600, 600, 32));
    // Degenerate inputs answer rather than divide by zero or overflow.
    try testing.expect(plainFilteredSearch(0, 0, 0, 0));
    try testing.expect(!plainFilteredSearch(std.math.maxInt(usize), 1, 1, 1));
    try testing.expect(plainFilteredSearch(1, std.math.maxInt(usize), std.math.maxInt(usize), 2));
}

test "a filter admitting under one point in twenty is scanned while the scan is within three walks" {
    // laion-small-clip's W16 shape (n = 100,000, m0 = 32, d = 512): the
    // ranges admitting 3.1% to 5% walked two-hop and read recall@10 of 0.85
    // at ef 32. The scan of 4,000 rows is 3.2M cycles against a 1.59M walk.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(4_000, 100_000, 32, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(4_999, 100_000, 32, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(4_999, 100_000, 256, 32, 512));
    // At 5% and above the costs alone decide, as they did: W12's ten
    // keywords admit 9.6% and walk.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(5_000, 100_000, 32, 32, 512));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_600, 100_000, 32, 32, 512));
    // And never at any price: 4% of a million d=1536 points is a 61M-cycle
    // scan against a 1.59M walk, and 4% of bench12 at that width is 12M.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(40_000, 1_000_000, 32, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(8_000, 200_000, 32, 32, 1536));
    // Narrow rows are cheap to scan: 4% of bench12 at d = 128 is 1.16M.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(8_000, 200_000, 32, 32, 128));
}

test "an indexed filter scans below 1/m0, walks two-hop above it, and scans again at a wide ef" {
    // W12's two grades on bench12 (n = 200,000, m0 = 32).
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(2_000, 200_000, 128, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 128, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 256, 32, 1536));
    // At ef 512 too: the walk's cost barely depends on d, and scoring 20,000
    // rows of 1,536 values does.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 512, 32, 1536));
    // At d=128 the same 20,000 rows are cheap to scan, so a wide walk loses.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 512, 32, 128));
    // A permissive filter walks two-hop too; it used to walk scoring everything.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(100_000, 200_000, 128, 32, 1536));
    // The floor is `selected · m0 >= n`: either side of 6,250.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(6_250, 200_000, 32, 32, 1536));
    try testing.expect(filteredPlan(6_249, 200_000, 32, 32, 1536) != .two_hop);
    // Below the floor, the old rule: a large sparse set on a huge collection
    // at a narrow ef still walks rather than scanning millions.
    try testing.expectEqual(FilteredPlan.walk, filteredPlan(100_000, 10_000_000, 16, 32, 1536));
    // A small collection scores every filter directly.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(590, 600, 600, 32, 1536));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(120, 600, 16, 32, 1536));
    // Degenerate inputs answer rather than overflow or divide by zero.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(0, 0, 0, 0, 1536));
    _ = filteredPlan(std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize));
}

test "the scan-or-walk crossover follows the dimension" {
    // The forced-plan ladders (sift1m, laion 1112; dbpedia, h-and-m 1103),
    // W12-sel10 at W4's client, m0 = 32: the faster plan measured at each
    // point, with two-hop's q/s over the scan's. Asserted at the sizes a
    // query selects, not their mean: bfb draws ten keywords with
    // replacement, so 63% of queries match all ten (10% of the corpus) and
    // 31% match nine. The 1109 pair walked sift1m's ten-keyword queries at
    // ef 128 (0.92x, recall 0.9966): W12-sel10 -4.6%.
    // sift1m (d=128, 20,000 or 18,000 of 200,000; 20,423 at +3 sigma): the
    // walk to ef 64, the scan from 128. The model flips at ef 102 / 86.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(18_000, 200_000, 64, 32, 128)); // 1.63
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 64, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(18_000, 200_000, 128, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 128, 32, 128)); // 0.93
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_423, 200_000, 128, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 256, 32, 128)); // 0.52
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(20_000, 200_000, 102, 32, 128));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(20_000, 200_000, 103, 32, 128));
    // laion (d=512, 10,000 or 9,000 of 100,000): the walk to ef 256, the
    // scan at 512; the model flips at ef 377 / 334. The 0929 model scanned
    // from ef 128, the 1102 pair's W12-sel10 0.63x, and `selected · dim`
    // scanned the nine-keyword queries at ef 256, where the walk is 1.50x.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_000, 100_000, 128, 32, 512)); // 2.68
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_000, 100_000, 256, 32, 512)); // 1.50
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_000, 100_000, 256, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(10_000, 100_000, 512, 32, 512)); // 0.86
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(9_000, 100_000, 512, 32, 512));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_000, 100_000, 377, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(10_000, 100_000, 378, 32, 512));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_000, 100_000, 334, 32, 512));
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(9_000, 100_000, 335, 32, 512));
    // dbpedia-100K (d=1536) and h-and-m (d=2048): the walk at every width,
    // ef 512 included, which the 0929 model scanned (h-and-m 1102: 0.52x).
    // The model flips past ef 688 for dbpedia's nine keywords.
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_562, 100_000, 512, 32, 1536)); // 1.14
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_000, 100_000, 512, 32, 1536));
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(10_049, 105_100, 512, 32, 2048)); // 2.15
    try testing.expectEqual(FilteredPlan.two_hop, filteredPlan(9_459, 105_100, 512, 32, 2048));
    // h-and-m's 1% filter still scans, below the two-hop floor.
    try testing.expectEqual(FilteredPlan.scan, filteredPlan(1_044, 105_100, 32, 32, 2048));
}

test "the scan's cost per row is the ladders' at their widths, monotone between and beyond" {
    try testing.expectEqual(@as(usize, 145), scanRowCycles(128));
    try testing.expectEqual(@as(usize, 800), scanRowCycles(512));
    try testing.expectEqual(@as(usize, 1530), scanRowCycles(1536));
    try testing.expectEqual(@as(usize, 2250), scanRowCycles(2048));
    // Proportional outside the table: 18 and 17.6 cycles per line.
    try testing.expectEqual(@as(usize, 72), scanRowCycles(64));
    try testing.expectEqual(@as(usize, 4500), scanRowCycles(4096));
    try testing.expectEqual(@as(usize, 0), scanRowCycles(0));
    var prev: usize = 0;
    var d: usize = 1;
    while (d <= 4096) : (d += 1) {
        const c = scanRowCycles(d);
        try testing.expect(c >= prev);
        prev = c;
    }
    _ = scanRowCycles(std.math.maxInt(usize));
}

test "hnsw_ef defaults to the collection's ef_construct, then max(ef, top), then the clamp" {
    // Absent: ef_construct, not a constant. A collection built at
    // ef_construct=64 searched at 64 by default, as Qdrant does; it used to
    // search at 128 whatever the build width was.
    try testing.expectEqual(@as(usize, 64), effectiveEf(null, 64, 10));
    try testing.expectEqual(@as(usize, 100), effectiveEf(null, 100, 10));
    // `max(ef, top)`: a request for more results than ef widens ef.
    try testing.expectEqual(@as(usize, 200), effectiveEf(null, 64, 200));
    try testing.expectEqual(@as(usize, 200), effectiveEf(50, 64, 200));
    // Explicit wins over the default.
    try testing.expectEqual(@as(usize, 300), effectiveEf(300, 64, 10));
    // Both bounded by the preallocated scratch.
    try testing.expectEqual(Workspace.max_ef, effectiveEf(1 << 40, 64, 10));
    try testing.expectEqual(Workspace.max_ef, effectiveEf(null, 1 << 20, 10));
}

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

test "fullScanPreferred is Qdrant's rule: count below threshold_kb * 1024 / (dim * elem)" {
    // d=256 fp32 is exactly 1 KB per vector, so `full_scan_threshold = 2`
    // means "plain scan below 2 points".
    var c = try core.Collection.init(testing.allocator, "t", .{
        .dim = 256,
        .metric = .dot,
        .capacity = 8,
        .hnsw_full_scan_threshold_kb = 2,
    });
    defer c.deinit();
    var v: [256]f32 = @splat(1.0);
    try testing.expect(fullScanPreferred(&c)); // 0 < 2
    _ = try c.upsert(.{ .num = 0 }, &v);
    try testing.expect(fullScanPreferred(&c)); // 1 < 2
    _ = try c.upsert(.{ .num = 1 }, &v);
    try testing.expect(!fullScanPreferred(&c)); // 2 < 2 is false
    // Live points, as `available_vector_count` is.
    try testing.expect(c.delete(.{ .num = 1 }));
    try testing.expect(fullScanPreferred(&c));

    // The default: 10 000 KB, so a 1000-point d=128 fp32 collection (512 KB)
    // is scanned, and threshold 0 never scans.
    var d = try core.Collection.init(testing.allocator, "d", .{ .dim = 128, .metric = .dot, .capacity = 8 });
    defer d.deinit();
    try testing.expectEqual(@as(usize, 10_000), d.config.hnsw_full_scan_threshold_kb);
    try testing.expect(fullScanPreferred(&d));
    d.config.hnsw_full_scan_threshold_kb = 0;
    try testing.expect(!fullScanPreferred(&d));
    // A f16 vector is half the bytes, so the same threshold covers twice the
    // points: at threshold 1 KB, d=256 f16 (512 B) scans below 2 points.
    var h = try core.Collection.init(testing.allocator, "h", .{
        .dim = 256,
        .metric = .dot,
        .datatype = .float16,
        .capacity = 8,
        .hnsw_full_scan_threshold_kb = 1,
    });
    defer h.deinit();
    _ = try h.upsert(.{ .num = 0 }, &v);
    try testing.expect(fullScanPreferred(&h));
    _ = try h.upsert(.{ .num = 1 }, &v);
    try testing.expect(!fullScanPreferred(&h));
    // Saturates rather than overflows on an absurd client value.
    h.config.hnsw_full_scan_threshold_kb = std.math.maxInt(usize);
    try testing.expect(fullScanPreferred(&h));
}

test "searchOne starts on a cache line (findings 69)" {
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&searchOne) % 64);
}
