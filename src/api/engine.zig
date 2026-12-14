//! The engine every worker shares (the collection registry and the knobs the
//! CLI sets), and the per-worker `Context` a handler runs with.

const std = @import("std");
const build_options = @import("build_options");
const net = @import("../net/net.zig");
const core = @import("../core/core.zig");
const lock = @import("../lock.zig");
const QuantSpec = @import("quant_config.zig").QuantSpec;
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

/// Everything a handler needs. One per worker thread.
pub const Context = struct {
    engine: *Engine,
    workspace: Workspace,
};
