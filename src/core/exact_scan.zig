//! Exact scans: brute force over a range, a selection or a gathered batch,
//! and the gate and gather that bound them (split out of `collection.zig`,
//! which re-exports these names).

const std = @import("std");
const heap = @import("../heap.zig");
const hnsw = @import("../index/hnsw.zig");
const lock = @import("../lock.zig");
const testing = std.testing;
const collection = @import("collection.zig");
const vector_space = @import("vector_space.zig");

const Candidate = collection.Candidate;
const Collection = collection.Collection;
const SearchGuard = collection.SearchGuard;
const makeCollection = collection.makeCollection;
const monotonicNs = collection.monotonicNs;
const Probe = vector_space.Probe;

/// §6.5: "`exact: true` → brute force with a range-partitioned parallel scan,
/// since it's the recall ground truth and the pure-bandwidth benchmark."
///
/// §4: W9 (`--search-exact`) "is the most SIMD-revealing full-stack workload -
/// a linear scan with perfect hardware prefetching, so the memory system stops
/// hiding the kernel, and it doubles as the recall ground truth."
///
/// The scan is deterministic by construction: it visits offsets in ascending
/// order and the heap's total order (§8.7) breaks ties by id, so the result is
/// independent of how the range is partitioned across threads.
pub fn bruteForceRange(
    coll: *const Collection,
    query: []const f32,
    from: u32,
    to: u32,
    out: *heap.TopK,
) void {
    bruteForceRangeFiltered(coll, query, from, to, null, out);
}

/// `bruteForceRange` admitting only what `filter` admits, beside the
/// tombstone check. The predicate runs before the distance, since a payload
/// test is cheaper than a d=1536 dot product and most points fail it.
pub fn bruteForceRangeFiltered(
    coll: *const Collection,
    query: []const f32,
    from: u32,
    to: u32,
    filter: ?hnsw.Index.Filter,
    out: *heap.TopK,
) void {
    std.debug.assert(from <= to);
    std.debug.assert(to <= coll.id_space.count());
    // The query's shape is `Probe.init`'s to check: `dim`, or a multiple of
    // it for a multivector collection.
    // Converted once for the whole range. A per-row conversion would be a
    // correctness-preserving way to make the narrow datatypes slower than the
    // wide one, which is the opposite of why they exist.
    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const probe = Probe.init(coll, query, &buf);
    var off = from;
    while (off < to) : (off += 1) {
        if (!coll.admitted(filter, off)) continue;
        out.push(.{ .id = off, .score = probe.scoreNode(off) });
    }
}

/// The most queries one pass of the arena may carry.
///
/// A gathered scan reads each row once for K queries instead of K times, so the
/// arena's bytes cross the bus once rather than K times. K is bounded because
/// the probes are per-query state and §6.3 forbids allocating on the query
/// path: the caller hands over scratch, and at d=1536 sixteen probes are 48 KiB
/// of it.
pub const max_gather = 16;

/// Bytes of scratch one probe needs for this collection, at its alignment.
///
/// `Probe.max_buffer` is the worst case over every dimension this server
/// accepts (16,384 elements at f16, so 32 KiB) and is what a *stack* buffer has
/// to declare. A gathered scan sizes from the collection instead, because K of
/// the worst case is not a stack, and at d=128 this is 256 bytes.
pub fn probeScratchStride(coll: *const Collection) usize {
    const bytes = coll.config.dim * @sizeOf(f16);
    return std.mem.alignForward(usize, bytes, Probe.buffer_align);
}

/// `bruteForceRangeFiltered` for several queries in one pass of the arena.
///
/// findings 45: W9 is bandwidth-bound at 85% of the bus, so nothing about the
/// kernel, the ISA or prefetching moves it. The engine ahead is the one that
/// *reads less*, and Qdrant's plain index scores a whole batch per walk
/// (`BatchFilteredSearcher`), which is why it scales 2.22x from `-p 1` to `-p 8`
/// against strawmANN's 1.51x. `api/batch.zig` `BatchJob` established that a request's
/// queries can be fanned across workers; this is the inverse, and for an exact
/// search the inverse is the right direction: fanning K exact queries out costs
/// K passes over the same bytes.
///
/// The row is read once and scored K times, so the tombstone and filter tests
/// are paid once too. `outs[i]` receives query `i`'s candidates; the results are
/// identical to calling `bruteForceRangeFiltered` per query, which is what the
/// differential test asserts.
pub fn bruteForceRangeMulti(
    coll: *const Collection,
    queries: []const []const f32,
    from: u32,
    to: u32,
    filter: ?hnsw.Index.Filter,
    scratch: []u8,
    outs: []*heap.TopK,
) void {
    std.debug.assert(from <= to);
    std.debug.assert(to <= coll.id_space.count());
    std.debug.assert(queries.len == outs.len);
    std.debug.assert(queries.len <= max_gather);
    const stride = probeScratchStride(coll);
    std.debug.assert(scratch.len >= queries.len * stride);
    std.debug.assert(@intFromPtr(scratch.ptr) % Probe.buffer_align == 0);

    // Converted once each, for the whole range, exactly as the single-query
    // scan converts once: a per-row conversion would make the narrow datatypes
    // slower than the wide one, which is the opposite of why they exist.
    var probes: [max_gather]Probe = undefined;
    for (queries, 0..) |q, i| {
        std.debug.assert(q.len == coll.config.dim);
        probes[i] = Probe.init(coll, q, scratch[i * stride ..][0..stride]);
    }

    var off = from;
    while (off < to) : (off += 1) {
        if (!coll.admitted(filter, off)) continue;
        // The row's bytes are in cache now, which is the whole point: every
        // query pays the distance and none of them pays the fetch again.
        for (probes[0..queries.len], outs) |*probe, out| {
            out.push(.{ .id = off, .score = probe.scoreNode(off) });
        }
    }
}

/// Score exactly the points whose bit is set in `bits` (`payload.Store.select`
/// wrote them), skipping tombstones. This is the plain path for a selective
/// filter: when the index says the matching set is small, walking it is both
/// cheaper than a traversal and exact, which is the dispatch Qdrant makes on
/// the same threshold (`decisions.md`, W12).
pub fn searchSelected(
    coll: *const Collection,
    query: []const f32,
    bits: []const u64,
    bound: u32,
    out: *heap.TopK,
) void {
    const guard = SearchGuard.begin(coll);
    defer guard.end();
    std.debug.assert(bound <= coll.id_space.count());
    var buf: [Probe.max_buffer]u8 align(Probe.buffer_align) = undefined;
    const probe = Probe.init(coll, query, &buf);
    const words = (@as(usize, bound) + 63) / 64;
    for (bits[0..words], 0..) |word_in, w| {
        var word = word_in;
        while (word != 0) {
            const bit: u6 = @intCast(@ctz(word));
            word &= word - 1;
            const off: u32 = @intCast(w * 64 + bit);
            if (off >= bound) break;
            if (coll.deleted.isSet(off)) continue;
            out.push(.{ .id = off, .score = probe.scoreNode(off) });
        }
    }
}

/// Single-threaded brute force over the whole collection.
pub fn bruteForce(coll: *const Collection, query: []const f32, out: *heap.TopK) void {
    bruteForceRange(coll, query, 0, @intCast(coll.id_space.count()), out);
}

/// How many exact scans of a very large collection may run at once,
/// process-wide.
///
/// Concurrent scans of a collection far larger than the cache contend for
/// the memory bus, and past some size fewer of them finish sooner: W9 on
/// dbpedia-openai-1m (6.1 GB of fp32 per scan) read 10.98 q/s with four at
/// a time against ~10 with all seven workers scanning, at a sixth of the
/// demand fills (2026-09-29). Below it the cap only costs: at 0.5 to 0.9 GB
/// (sift1m, dbpedia-100K, h-and-m) four at a time read 10 to 26% under seven,
/// because those scans still share lines through the cache. So only scans
/// past `exact_scan_large_bytes` wait for a slot; the threshold sits between
/// the two measured regimes, and nothing between them has been measured.
pub const exact_scan_cap: u32 = 4;
/// The scan size from which `exact_scan_cap` applies.
pub const exact_scan_large_bytes: usize = 4 << 30;
/// The slots, admitted in arrival order.
///
/// Was a compare-exchange on an in-flight count plus a 50 us sleep, which
/// admits whichever waiter wakes first: a scan could lose every race, and on
/// dbpedia 0930 W9's p99 rose to 1,505 ms and its max to 3,292 ms over a
/// 576 ms p50 (findings 60). A ticket is admitted once fewer than `cap`
/// tickets before it are still out, so a scan waits for at most the `cap`
/// ahead of it, and waiters sleep on `served` rather than poll.
pub const ScanGate = struct {
    cap: u32,
    next: std.atomic.Value(u32) = .init(0),
    served: std.atomic.Value(u32) = .init(0),

    pub fn acquire(self: *ScanGate) u32 {
        const ticket = self.next.fetchAdd(1, .acq_rel);
        while (true) {
            const done = self.served.load(.acquire);
            // Wrapping: tickets and releases both count modulo 2^32.
            if (ticket -% done < self.cap) return ticket;
            lock.futexWait(&self.served, done);
        }
    }

    pub fn release(self: *ScanGate) void {
        _ = self.served.fetchAdd(1, .acq_rel);
        // Every sleeper, not one: only the next ticket may enter, and a wake
        // that reaches another leaves it asleep with nothing left to wake it.
        lock.futexWake(&self.served, lock.wake_all);
    }
};

var exact_scan_gate: ScanGate = .{ .cap = exact_scan_cap };

/// Whether an exact scan of `bytes` of vectors waits for one of
/// `exact_scan_cap` slots.
pub fn exactScanCapped(bytes: usize) bool {
    return bytes >= exact_scan_large_bytes;
}

pub fn acquireScanSlot() void {
    _ = exact_scan_gate.acquire();
}

pub fn releaseScanSlot() void {
    exact_scan_gate.release();
}

/// How long the first exact query of a group waits for others to join, at
/// most. Not measured: an upper bound by arithmetic. A scan this applies to
/// reads at least `exact_scan_large_bytes`, and 4 GiB at even 200 GB/s is
/// 20 ms, so a window of 1 ms costs a query that nobody joins at most 5%.
/// The window needs to cover only the request round trip, not the arrival
/// gaps of independent clients: a group's members return together, so their
/// clients' next requests arrive together and re-form it.
pub const exact_gather_window_ns: u64 = std.time.ns_per_ms;

/// Exact queries from separate requests sharing one pass of the arena
/// (`--exact-gather`, findings 10).
///
/// At d=1536 concurrent scans share no cache lines, so seven workers each
/// scanning 6 GB read 9.74 q/s on dbpedia-openai-1m where one pass carrying 8
/// queries read 51.06. The 2026-09 gather (decisions.md, "Gathering exact
/// queries is not the fix for W9, measured") put every gathered query on one
/// worker; here every member worker scans a disjoint slice of the rows for
/// all of the group's queries, so the pass is shared and still parallel.
///
/// A group forms on the first worker to arrive (the leader, whose stack holds
/// the group). Workers arriving for the same collection join it until it
/// closes. The leader closes it once it has `max_gather` members, or once
/// `window_ns` has passed *and* it holds a `gate` slot: the group stays open
/// while it waits for the slot, so the time a scan would spend queued anyway
/// is spent gathering. A group takes one slot, being one pass of the bus.
/// Then each member scans `[total * i / n, total * (i + 1) / n)` into per-query
/// partial heaps, and after a barrier each member merges every member's
/// partial for its own query. The §8.7 total order makes the top-k of the
/// union of slice top-ks the top-k of the whole range, the same argument that
/// makes `bruteForceRange` independent of partitioning, so the answer is the
/// ungathered scan's. A second barrier keeps every partial alive until all
/// merges are done; the leader then waits for every member to leave before its
/// frame (the group) goes away. Every barrier wakes all sleepers: the
/// `ScanGate` hang (dbpedia 1006) was a wake-one reaching the wrong sleeper.
///
/// Unfiltered only: the handler sends a filtered exact query the ordinary way.
/// A member's query is validated before it joins, so nothing a member does
/// after joining can fail.
pub const ExactGather = struct {
    /// The scan size from which queries gather; a parameter so a test can
    /// gather on a small collection.
    threshold_bytes: usize = exact_scan_large_bytes,
    window_ns: u64 = exact_gather_window_ns,
    gate: *ScanGate,
    mutex: lock.Mutex = .{},
    /// The open group, if any. Written under `mutex`.
    forming: ?*Group = null,

    /// A member's scratch: probes for up to `max_gather` queries, and
    /// `max_gather` partial heaps of `parts.len / max_gather` candidates each.
    pub const Scratch = struct {
        probe: []u8,
        parts: []Candidate,
    };

    const Group = struct {
        coll: *const Collection,
        /// Members joined. Written under the mutex; the leader sleeps on it.
        count: std.atomic.Value(u32) = .init(1),
        // SAFETY: slot `i` is written before `count` is released past it.
        queries: [max_gather][]const f32 = undefined,
        // SAFETY: slot `i` is written before `count` is released past it.
        wants: [max_gather]usize = undefined,
        // SAFETY: slot `i` is written before `count` is released past it.
        parts: [max_gather]*[max_gather]heap.TopK = undefined,
        /// Every member's partial for query `q` holds `wants[q]`, so a member
        /// joins only if its heaps fit every query and its query fits every
        /// member's heaps.
        max_want: usize,
        min_cap: usize,
        /// Set by the leader before `phase` is released.
        n: u32 = 0,
        total: u32 = 0,
        /// 0 while open, 1 once closed and `n`, `total` are final.
        phase: std.atomic.Value(u32) = .init(0),
        scanned: std.atomic.Value(u32) = .init(0),
        merged: std.atomic.Value(u32) = .init(0),
        left: std.atomic.Value(u32) = .init(0),
    };

    /// Whether an exact scan of `coll` gathers at all.
    pub fn applies(self: *const ExactGather, coll: *const Collection) bool {
        // Its probes hold one query of `dim` each; a multivector's is longer.
        if (coll.multi != null) return false;
        return @as(usize, coll.id_space.count()) * coll.space.stride >= self.threshold_bytes;
    }

    /// Answer `query` exactly into `out` (capacity `out.k`), sharing the
    /// pass with whatever group it joins or leads. Returns the group's size,
    /// or null without touching `out` when this query does not gather: below
    /// the threshold, or a group is open that it cannot join (another
    /// collection, or heaps that do not fit). The caller then scans the
    /// ordinary way, which is what it would have done without the flag.
    pub fn search(self: *ExactGather, coll: *const Collection, query: []const f32, scratch: Scratch, out: *heap.TopK) ?u32 {
        if (!self.applies(coll)) return null;
        std.debug.assert(query.len == coll.config.dim);
        std.debug.assert(scratch.probe.len >= max_gather * probeScratchStride(coll));
        const cap = scratch.parts.len / max_gather;
        const want = out.k;
        if (want > cap) return null;

        // Before joining: the leader reads `total` under its own guard, and
        // this member scans it under this one.
        const guard = SearchGuard.begin(coll);
        defer guard.end();

        var parts: [max_gather]heap.TopK = undefined;
        // SAFETY: initialised only on the path where this caller leads the group.
        var own: Group = undefined;
        // SAFETY: assigned on every path that reaches its first read.
        var g: *Group = undefined;
        var slot: u32 = 0;
        var full = false;
        self.mutex.lock();
        if (self.forming) |f| {
            if (f.coll != coll or want > f.min_cap or f.max_want > cap) {
                self.mutex.unlock();
                return null;
            }
            slot = f.count.load(.monotonic);
            f.queries[slot] = query;
            f.wants[slot] = want;
            f.parts[slot] = &parts;
            f.max_want = @max(f.max_want, want);
            f.min_cap = @min(f.min_cap, cap);
            f.count.store(slot + 1, .release);
            if (slot + 1 == max_gather) {
                self.forming = null;
                full = true;
            }
            g = f;
        } else {
            own = .{ .coll = coll, .max_want = want, .min_cap = cap };
            own.queries[0] = query;
            own.wants[0] = want;
            own.parts[0] = &parts;
            self.forming = &own;
            g = &own;
        }
        self.mutex.unlock();
        const leader = slot == 0;

        if (leader) {
            const deadline = monotonicNs() + self.window_ns;
            while (true) {
                const seen = g.count.load(.acquire);
                if (seen >= max_gather) break;
                const now = monotonicNs();
                if (now >= deadline) break;
                lock.futexWaitTimeout(&g.count, seen, deadline - now);
            }
            _ = self.gate.acquire();
            self.mutex.lock();
            if (self.forming == g) self.forming = null;
            g.n = g.count.load(.monotonic);
            self.mutex.unlock();
            g.total = @intCast(coll.id_space.count());
            g.phase.store(1, .release);
            lock.futexWake(&g.phase, lock.wake_all);
        } else {
            if (full) lock.futexWake(&g.count, lock.wake_all);
            while (g.phase.load(.acquire) == 0) lock.futexWait(&g.phase, 0);
        }

        const n = g.n;
        const total = g.total;
        if (n == 1) {
            // Nobody joined: today's scan, under the slot it already holds.
            bruteForceRangeFiltered(coll, query, 0, total, null, out);
            self.gate.release();
            return 1;
        }

        var ptrs: [max_gather]*heap.TopK = undefined;
        for (0..n) |q| {
            parts[q] = heap.TopK.init(scratch.parts[q * cap ..][0..g.wants[q]], g.wants[q]);
            ptrs[q] = &parts[q];
        }
        const from: u32 = @intCast(@as(u64, total) * slot / n);
        const to: u32 = @intCast(@as(u64, total) * (slot + 1) / n);
        bruteForceRangeMulti(coll, g.queries[0..n], from, to, null, scratch.probe, ptrs[0..n]);

        arriveAndWait(&g.scanned, n);
        // The pass is over; only merging is left, which reads no arena.
        if (leader) self.gate.release();
        for (g.parts[0..n]) |member| {
            const p = &member[slot];
            for (p.items[0..p.len]) |c| out.push(c);
        }
        arriveAndWait(&g.merged, n);

        if (leader) {
            // `own` is this frame's: every member must be done reading it.
            while (g.left.load(.acquire) < n - 1) std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
        } else {
            // The last touch of the group.
            _ = g.left.fetchAdd(1, .release);
        }
        return n;
    }

    /// A barrier for `n`: the last arrival wakes every sleeper.
    fn arriveAndWait(counter: *std.atomic.Value(u32), n: u32) void {
        if (counter.fetchAdd(1, .acq_rel) + 1 == n) {
            lock.futexWake(counter, lock.wake_all);
            return;
        }
        while (true) {
            const seen = counter.load(.acquire);
            if (seen >= n) return;
            lock.futexWait(counter, seen);
        }
    }
};

/// The process-wide gather, on the process-wide gate.
pub var exact_gather: ExactGather = .{ .gate = &exact_scan_gate };

test "the scan gate admits in ticket order and never more than its cap at once" {
    const G = struct {
        var gate: ScanGate = .{ .cap = 3 };
        var in_flight = std.atomic.Value(u32).init(0);
        var worst = std.atomic.Value(u32).init(0);
        var out_of_order = std.atomic.Value(u32).init(0);
        fn run() void {
            for (0..200) |_| {
                const t = gate.acquire();
                const now = in_flight.fetchAdd(1, .acq_rel) + 1;
                _ = worst.fetchMax(now, .acq_rel);
                // Admitted only once every ticket `cap` or more before it has
                // been released.
                if (t -% gate.served.load(.acquire) >= gate.cap) _ = out_of_order.fetchAdd(1, .monotonic);
                std.atomic.spinLoopHint();
                _ = in_flight.fetchSub(1, .acq_rel);
                gate.release();
            }
        }
    };
    var handles: [8]std.Thread = undefined;
    for (&handles) |*h| h.* = try std.Thread.spawn(.{}, G.run, .{});
    for (handles) |h| h.join();
    try testing.expect(G.worst.load(.acquire) <= 3);
    try testing.expectEqual(@as(u32, 0), G.out_of_order.load(.acquire));
    try testing.expectEqual(@as(u32, 1600), G.gate.served.load(.acquire));
}

fn sleepMs(ms: u32) void {
    var ts = std.os.linux.timespec{ .sec = 0, .nsec = @as(isize, ms) * std.time.ns_per_ms };
    _ = std.os.linux.nanosleep(&ts, null);
}

test "the scan gate wakes the admissible ticket when it is not first in the futex queue" {
    // dbpedia 1006: the differ's closed 32-query exact batch hung for 600 s.
    // `release` woke one sleeper, and when that sleeper was not the next ticket
    // it slept again, stranding the one that was: with no later arrival to
    // release the gate, nothing woke it. Here ticket 2 sleeps before ticket 1,
    // so a wake-one reaches the wrong ticket first.
    const G = struct {
        var gate: ScanGate = .{ .cap = 1 };
        var done = std.atomic.Value(u32).init(0);
        fn run() void {
            _ = gate.acquire();
            gate.release();
            _ = done.fetchAdd(1, .acq_rel);
        }
    };
    try testing.expectEqual(@as(u32, 0), G.gate.acquire());
    G.gate.next.store(2, .release);
    (try std.Thread.spawn(.{}, G.run, .{})).detach(); // ticket 2, asleep first
    sleepMs(50);
    G.gate.next.store(1, .release);
    (try std.Thread.spawn(.{}, G.run, .{})).detach(); // ticket 1, asleep behind it
    sleepMs(50);
    G.gate.release();
    var waited: usize = 0;
    while (G.done.load(.acquire) < 2 and waited < 200) : (waited += 1) {
        sleepMs(10);
    }
    // Detached rather than joined: on a regression ticket 1 never returns.
    try testing.expectEqual(@as(u32, 2), G.done.load(.acquire));
}

/// Per-thread scratch for the gather tests, sized as a worker's would be but
/// with 64-candidate partial heaps.
const GatherTestScratch = struct {
    probe: []align(Probe.buffer_align) u8,
    parts: []Candidate,
    const part_cap = 64;

    fn init(coll: *const Collection) !GatherTestScratch {
        const probe = try testing.allocator.alignedAlloc(u8, .fromByteUnits(Probe.buffer_align), max_gather * probeScratchStride(coll));
        errdefer testing.allocator.free(probe);
        const parts = try testing.allocator.alloc(Candidate, max_gather * part_cap);
        return .{ .probe = probe, .parts = parts };
    }

    fn deinit(self: GatherTestScratch) void {
        testing.allocator.free(self.probe);
        testing.allocator.free(self.parts);
    }

    fn view(self: GatherTestScratch) ExactGather.Scratch {
        return .{ .probe = self.probe, .parts = self.parts };
    }
};

fn makeGatherCollection(dim: usize, n: usize, seed: u64) !Collection {
    var c = try makeCollection(dim, .dot, n + 16);
    errdefer c.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const v = try testing.allocator.alloc(f32, dim);
    defer testing.allocator.free(v);
    for (0..n) |i| {
        // A coarse grid, so equal scores happen and the §8.7 id tie-break
        // decides between members' partials.
        for (v) |*x| x.* = @floatFromInt(rnd.intRangeAtMost(i32, -2, 2));
        _ = try c.upsert(.{ .num = i }, v);
    }
    _ = c.delete(.{ .num = 7 });
    _ = c.delete(.{ .num = n / 2 });
    return c;
}

/// Many threads querying through one gather, each answer checked against the
/// ungathered exact scan. Threads start together so groups form.
const GatherStress = struct {
    coll: *const Collection,
    gather: *ExactGather,
    rounds: usize,
    max_jitter_us: u32,
    go: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(u32) = .init(0),
    mismatches: std.atomic.Value(u32) = .init(0),
    fallbacks: std.atomic.Value(u32) = .init(0),
    largest: std.atomic.Value(u32) = .init(0),

    fn run(self: *GatherStress, t: usize) void {
        defer _ = self.done.fetchAdd(1, .acq_rel);
        const s = GatherTestScratch.init(self.coll) catch {
            _ = self.mismatches.fetchAdd(1, .monotonic);
            return;
        };
        defer s.deinit();
        var prng = std.Random.DefaultPrng.init(0x6a7 + t);
        const rnd = prng.random();
        const dim = self.coll.config.dim;
        var q: [32]f32 = undefined;
        while (self.go.load(.acquire) == 0) std.atomic.spinLoopHint();
        for (0..self.rounds) |_| {
            for (q[0..dim]) |*x| x.* = @floatFromInt(rnd.intRangeAtMost(i32, -2, 2));
            // Limits differ across members of one group.
            const want = rnd.intRangeAtMost(usize, 1, GatherTestScratch.part_cap);
            var got_store: [GatherTestScratch.part_cap]Candidate = undefined;
            var got = heap.TopK.init(&got_store, want);
            if (self.max_jitter_us > 0) {
                var ts = std.os.linux.timespec{ .sec = 0, .nsec = @as(isize, rnd.uintAtMost(u32, self.max_jitter_us)) * std.time.ns_per_us };
                _ = std.os.linux.nanosleep(&ts, null);
            }
            if (self.gather.search(self.coll, q[0..dim], s.view(), &got)) |size| {
                _ = self.largest.fetchMax(size, .monotonic);
            } else {
                _ = self.fallbacks.fetchAdd(1, .monotonic);
                continue;
            }
            var ref_store: [GatherTestScratch.part_cap]Candidate = undefined;
            var ref = heap.TopK.init(&ref_store, want);
            bruteForce(self.coll, q[0..dim], &ref);
            const w = ref.finish();
            const g = got.finish();
            var same = w.len == g.len;
            if (same) for (w, g) |a, b| {
                if (a.id != b.id or a.score != b.score) same = false;
            };
            if (!same) _ = self.mismatches.fetchAdd(1, .monotonic);
        }
    }

    /// Run `threads` workers to completion, or fail after `limit_ms` rather
    /// than hang the suite (detached for that reason).
    fn runAll(self: *GatherStress, threads: usize, limit_ms: u32) !void {
        for (0..threads) |t| (try std.Thread.spawn(.{}, run, .{ self, t })).detach();
        self.go.store(1, .release);
        var waited: u32 = 0;
        while (self.done.load(.acquire) < threads and waited < limit_ms) : (waited += 10) sleepMs(10);
        try testing.expectEqual(@as(u32, @intCast(threads)), self.done.load(.acquire));
    }
};

test "gathered exact queries from many threads each return the ungathered scan's answer" {
    var c = try makeGatherCollection(24, 3000, 0x9a71);
    defer c.deinit();
    var gate: ScanGate = .{ .cap = exact_scan_cap };
    var gather: ExactGather = .{ .threshold_bytes = 0, .window_ns = 2 * std.time.ns_per_ms, .gate = &gate };
    var st: GatherStress = .{ .coll = &c, .gather = &gather, .rounds = 40, .max_jitter_us = 0 };
    try st.runAll(8, 60_000);
    try testing.expectEqual(@as(u32, 0), st.mismatches.load(.acquire));
    try testing.expectEqual(@as(u32, 0), st.fallbacks.load(.acquire));
    // Non-vacuous: groups larger than one formed, so slices were merged.
    try testing.expect(st.largest.load(.acquire) > 1);
    try testing.expect(gather.forming == null);
    try testing.expectEqual(gate.next.load(.acquire), gate.served.load(.acquire));
}

test "gather arrivals jittered around a short window neither hang nor change an answer" {
    // The window edge: a member arriving as the leader closes either joined
    // before the close (and is scanned) or opens the next group, both under
    // the mutex. 20 us windows against 0-60 us jitter put many arrivals there.
    var c = try makeGatherCollection(8, 1500, 0xed6e);
    defer c.deinit();
    var gate: ScanGate = .{ .cap = 2 };
    var gather: ExactGather = .{ .threshold_bytes = 0, .window_ns = 20 * std.time.ns_per_us, .gate = &gate };
    var st: GatherStress = .{ .coll = &c, .gather = &gather, .rounds = 150, .max_jitter_us = 60 };
    try st.runAll(8, 60_000);
    try testing.expectEqual(@as(u32, 0), st.mismatches.load(.acquire));
    try testing.expectEqual(@as(u32, 0), st.fallbacks.load(.acquire));
    try testing.expect(gather.forming == null);
    try testing.expectEqual(gate.next.load(.acquire), gate.served.load(.acquire));
}

test "a gather of one is today's exact scan, under one gate slot" {
    var c = try makeGatherCollection(16, 500, 0x0e1);
    defer c.deinit();
    var gate: ScanGate = .{ .cap = exact_scan_cap };
    var gather: ExactGather = .{ .threshold_bytes = 0, .window_ns = 0, .gate = &gate };
    const s = try GatherTestScratch.init(&c);
    defer s.deinit();
    var q: [16]f32 = undefined;
    for (&q, 0..) |*x, i| x.* = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
    var got_store: [10]Candidate = undefined;
    var got = heap.TopK.init(&got_store, 10);
    try testing.expectEqual(@as(?u32, 1), gather.search(&c, &q, s.view(), &got));
    var ref_store: [10]Candidate = undefined;
    var ref = heap.TopK.init(&ref_store, 10);
    bruteForce(&c, &q, &ref);
    try testing.expectEqualSlices(Candidate, ref.finish(), got.finish());
    try testing.expectEqual(@as(u32, 1), gate.served.load(.acquire));

    // Below the threshold it does nothing at all, which is the caller's cue
    // to scan the ordinary way.
    gather.threshold_bytes = std.math.maxInt(usize);
    var untouched = heap.TopK.init(&got_store, 10);
    try testing.expectEqual(@as(?u32, null), gather.search(&c, &q, s.view(), &untouched));
    try testing.expectEqual(@as(usize, 0), untouched.len);
    try testing.expectEqual(@as(u32, 1), gate.next.load(.acquire));
}

test "a full gather closes without waiting out its window" {
    // A window of 30 s: the group must close on its `max_gather`th member,
    // which wakes the leader, or this test takes the whole window.
    var c = try makeGatherCollection(8, 400, 0xf011);
    defer c.deinit();
    var gate: ScanGate = .{ .cap = 1 };
    var gather: ExactGather = .{ .threshold_bytes = 0, .window_ns = 30 * std.time.ns_per_s, .gate = &gate };
    var st: GatherStress = .{ .coll = &c, .gather = &gather, .rounds = 1, .max_jitter_us = 0 };
    const t0 = monotonicNs();
    try st.runAll(max_gather, 20_000);
    try testing.expect(monotonicNs() - t0 < 10 * std.time.ns_per_s);
    try testing.expectEqual(@as(u32, max_gather), st.largest.load(.acquire));
    try testing.expectEqual(@as(u32, 0), st.mismatches.load(.acquire));
    try testing.expectEqual(@as(u32, 1), gate.served.load(.acquire));
}

test "a gather stays open while its leader waits for a gate slot, and wakes everyone after" {
    var c = try makeGatherCollection(8, 400, 0x6a7e);
    defer c.deinit();
    var gate: ScanGate = .{ .cap = 1 };
    var gather: ExactGather = .{ .threshold_bytes = 0, .window_ns = 0, .gate = &gate };
    _ = gate.acquire(); // another scan holds the only slot
    var st: GatherStress = .{ .coll = &c, .gather = &gather, .rounds = 1, .max_jitter_us = 0 };
    for (0..3) |t| (try std.Thread.spawn(.{}, GatherStress.run, .{ &st, t })).detach();
    st.go.store(1, .release);
    sleepMs(100);
    try testing.expectEqual(@as(u32, 0), st.done.load(.acquire));
    gate.release();
    var waited: u32 = 0;
    while (st.done.load(.acquire) < 3 and waited < 20_000) : (waited += 10) sleepMs(10);
    try testing.expectEqual(@as(u32, 3), st.done.load(.acquire));
    try testing.expectEqual(@as(u32, 3), st.largest.load(.acquire));
    try testing.expectEqual(@as(u32, 0), st.mismatches.load(.acquire));
}

test "a query that cannot join the open group falls through instead of waiting" {
    // Another collection, or a limit past the leader's partial heaps: the
    // caller scans the ordinary way, and the open group is unaffected.
    var a = try makeGatherCollection(8, 300, 0xa);
    defer a.deinit();
    var b = try makeGatherCollection(8, 300, 0xb);
    defer b.deinit();
    var gate: ScanGate = .{ .cap = exact_scan_cap };
    var gather: ExactGather = .{ .threshold_bytes = 0, .window_ns = 400 * std.time.ns_per_ms, .gate = &gate };
    var st: GatherStress = .{ .coll = &a, .gather = &gather, .rounds = 1, .max_jitter_us = 0 };
    (try std.Thread.spawn(.{}, GatherStress.run, .{ &st, 0 })).detach();
    st.go.store(1, .release);
    sleepMs(50); // the leader's window is open

    const s = try GatherTestScratch.init(&a);
    defer s.deinit();
    var q: [8]f32 = .{ 1, 0, -1, 2, 0, 1, -2, 1 };
    var store: [2 * GatherTestScratch.part_cap]Candidate = undefined;
    var other = heap.TopK.init(&store, 5);
    try testing.expectEqual(@as(?u32, null), gather.search(&b, &q, s.view(), &other));
    // Wider than every member's partial heap can hold.
    var wide = heap.TopK.init(&store, GatherTestScratch.part_cap + 1);
    const big = try testing.allocator.alloc(Candidate, max_gather * (GatherTestScratch.part_cap + 1));
    defer testing.allocator.free(big);
    try testing.expectEqual(@as(?u32, null), gather.search(&a, &q, .{ .probe = s.probe, .parts = big }, &wide));
    // A compatible one joins.
    var fits = heap.TopK.init(&store, 5);
    try testing.expectEqual(@as(?u32, 2), gather.search(&a, &q, s.view(), &fits));
    var ref_store: [5]Candidate = undefined;
    var ref = heap.TopK.init(&ref_store, 5);
    bruteForce(&a, &q, &ref);
    try testing.expectEqualSlices(Candidate, ref.finish(), fits.finish());

    var waited: u32 = 0;
    while (st.done.load(.acquire) < 1 and waited < 20_000) : (waited += 10) sleepMs(10);
    try testing.expectEqual(@as(u32, 1), st.done.load(.acquire));
    try testing.expectEqual(@as(u32, 0), st.mismatches.load(.acquire));
    try testing.expectEqual(@as(u32, 2), st.largest.load(.acquire));
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const dist = @import("../dist/dist.zig");
const tu = @import("../testing_util.zig");

test "brute force finds the true nearest neighbours" {
    var c = try makeCollection(8, .euclid, 128);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0xb0f);
    const rnd = prng.random();
    const n = 100;
    try tu.upsertRandom(&c, rnd, 8, 0, n);

    var q: [8]f32 = undefined;
    for (&q) |*x| x.* = rnd.floatNorm(f32);

    var top_storage: [10]Candidate = undefined;
    var top = heap.TopK.init(&top_storage, 10);
    bruteForce(&c, &q, &top);
    const got = top.finish();

    // Cross-check against an independent full scan.
    var all: [n]Candidate = undefined;
    for (0..n) |i| {
        all[i] = .{
            .id = @intCast(i),
            .score = dist.similarity(.euclid, &q, c.space.row(@intCast(i))),
        };
    }
    std.mem.sort(Candidate, &all, {}, Candidate.betterFirst);

    try testing.expectEqual(@as(usize, 10), got.len);
    for (0..10) |i| try testing.expectEqual(all[i].id, got[i].id);
}

test "brute force is invariant to how the range is partitioned" {
    // §6.5 partitions the exact scan across threads. §8.7 requires the result
    // be identical regardless of thread count, which holds because the heap's
    // total order does not depend on arrival order.
    var c = try makeCollection(16, .dot, 256);
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(0x9a97);
    const rnd = prng.random();
    const n = 200;
    for (0..n) |i| {
        var v: [16]f32 = undefined;
        // Deliberately quantised values so ties are common.
        for (&v) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 3));
        _ = try c.upsert(.{ .num = i }, &v);
    }
    var q: [16]f32 = undefined;
    for (&q) |*x| x.* = @floatFromInt(rnd.uintLessThan(u8, 3));

    var s1: [10]Candidate = undefined;
    var whole = heap.TopK.init(&s1, 10);
    bruteForce(&c, &q, &whole);
    const expect = whole.finish();

    // Now the same scan in four ranges, merged.
    for ([_]usize{ 2, 3, 4, 7 }) |parts| {
        var s2: [10]Candidate = undefined;
        var merged = heap.TopK.init(&s2, 10);
        const chunk = (n + parts - 1) / parts;
        var start: u32 = 0;
        while (start < n) : (start += @intCast(chunk)) {
            const end: u32 = @min(@as(u32, n), start + @as(u32, @intCast(chunk)));
            var sub_storage: [10]Candidate = undefined;
            var sub = heap.TopK.init(&sub_storage, 10);
            bruteForceRange(&c, &q, start, end, &sub);
            for (sub.finish()) |cand| merged.push(cand);
        }
        const got = merged.finish();
        for (expect, got) |e, g| {
            try testing.expectEqual(e.id, g.id);
            try testing.expectEqual(e.score, g.score);
        }
    }
}

test "only an exact scan past the cache-sized regime waits for a slot" {
    // dbpedia-openai-1m's 6.1 GB scans are capped; sift1m's 0.5 GB and
    // h-and-m's 0.86 GB are not, where a cap measured slower.
    try testing.expect(exactScanCapped(990_000 * 1536 * 4));
    try testing.expect(!exactScanCapped(1_000_000 * 128 * 4));
    try testing.expect(!exactScanCapped(105_100 * 2048 * 4));
    try testing.expect(!exactScanCapped(0));
}

test "a gathered scan returns exactly what the same queries return one at a time" {
    // The property the gather rests on: reading a row once for K queries must
    // not change any of their answers. Randomised rather than crafted, because
    // the failure mode is an indexing slip that shows on one arrival order.
    const dim = 16;
    var c = try makeCollection(dim, .euclid, 2048);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x9A7E);
    const rnd = prng.random();
    const n = 700;
    try tu.upsertRandom(&c, rnd, dim, 0, n);
    // A tombstone among the data, since the gather skips them once per row and
    // the single-query scan skips them per query: the two must still agree.
    _ = c.delete(.{ .num = 3 });
    _ = c.delete(.{ .num = 404 });

    const stride = probeScratchStride(&c);
    const scratch = try testing.allocator.alignedAlloc(u8, .fromByteUnits(Probe.buffer_align), max_gather * stride);
    defer testing.allocator.free(scratch);

    const k = 10;
    for (1..max_gather + 1) |batch| {
        var qs: [max_gather][dim]f32 = undefined;
        var q_slices: [max_gather][]const f32 = undefined;
        for (0..batch) |i| {
            for (&qs[i]) |*x| x.* = rnd.floatNorm(f32);
            q_slices[i] = &qs[i];
        }

        var gathered_store: [max_gather][k]Candidate = undefined;
        var gathered: [max_gather]heap.TopK = undefined;
        var gathered_ptrs: [max_gather]*heap.TopK = undefined;
        for (0..batch) |i| {
            gathered[i] = heap.TopK.init(&gathered_store[i], k);
            gathered_ptrs[i] = &gathered[i];
        }
        bruteForceRangeMulti(&c, q_slices[0..batch], 0, @intCast(c.id_space.count()), null, scratch, gathered_ptrs[0..batch]);

        for (0..batch) |i| {
            var one_store: [k]Candidate = undefined;
            var one = heap.TopK.init(&one_store, k);
            bruteForce(&c, q_slices[i], &one);
            const want = one.finish();
            const got = gathered[i].finish();
            try testing.expectEqual(want.len, got.len);
            for (want, got) |w, g| {
                try testing.expectEqual(w.id, g.id);
                try testing.expectEqual(w.score, g.score);
            }
        }
    }
}

test "a gathered scan honours a filter the same way one query at a time does" {
    const dim = 8;
    var c = try makeCollection(dim, .euclid, 1024);
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(0x1234);
    const rnd = prng.random();
    try tu.upsertRandom(&c, rnd, dim, 0, 300);

    // Admit the even offsets only, which is the shape a payload index gives.
    const Even = struct {
        fn pred(_: *const anyopaque, id: u32) bool {
            return id % 2 == 0;
        }
    };
    const sentinel: u8 = 0;
    const filter: hnsw.Index.Filter = .{ .ctx = &sentinel, .pred = Even.pred };

    const stride = probeScratchStride(&c);
    const scratch = try testing.allocator.alignedAlloc(u8, .fromByteUnits(Probe.buffer_align), 4 * stride);
    defer testing.allocator.free(scratch);

    var qs: [4][dim]f32 = undefined;
    var q_slices: [4][]const f32 = undefined;
    for (0..4) |i| {
        for (&qs[i]) |*x| x.* = rnd.floatNorm(f32);
        q_slices[i] = &qs[i];
    }
    const k = 5;
    var store: [4][k]Candidate = undefined;
    var tops: [4]heap.TopK = undefined;
    var ptrs: [4]*heap.TopK = undefined;
    for (0..4) |i| {
        tops[i] = heap.TopK.init(&store[i], k);
        ptrs[i] = &tops[i];
    }
    bruteForceRangeMulti(&c, &q_slices, 0, @intCast(c.id_space.count()), filter, scratch, &ptrs);

    for (0..4) |i| {
        var one_store: [k]Candidate = undefined;
        var one = heap.TopK.init(&one_store, k);
        bruteForceRangeFiltered(&c, q_slices[i], 0, @intCast(c.id_space.count()), filter, &one);
        for (one.finish(), tops[i].finish()) |w, g| {
            try testing.expectEqual(w.id, g.id);
            try testing.expectEqual(w.score, g.score);
        }
        // And the filter actually bit.
        for (tops[i].finish()) |g| try testing.expect(g.id % 2 == 0);
    }
}
