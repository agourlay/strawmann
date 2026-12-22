//! §6.5, the HNSW graph: its layout, level assignment, entry point and
//! checksum. Split out of `hnsw.zig`, which keeps the search over it.

const std = @import("std");

/// Neighbour slot meaning "empty". Internal offsets are dense from 0, so
/// `maxInt` can never collide with a real one.
pub const empty_neighbour: u32 = std.math.maxInt(u32);

pub const Params = struct {
    /// Neighbours per node on upper levels.
    m: usize = 16,
    /// Neighbours per node on level 0. §6.5: "stride `M0 = 2×M`".
    m0: usize = 32,
    ef_construct: usize = 100,
    /// §8.7: "Seeded RNG for HNSW level assignment, with the seed recorded in
    /// `meta.json`."
    seed: u64 = 0x517a_7e6d,

    pub fn fromM(m: usize, ef_construct: usize, seed: u64) Params {
        return .{ .m = m, .m0 = 2 * m, .ef_construct = ef_construct, .seed = seed };
    }

    /// §6.5: "Level assignment with the standard exponential decay,
    /// `mL = 1/ln(M)`."
    pub fn levelMultiplier(self: Params) f64 {
        return 1.0 / @log(@as(f64, @floatFromInt(self.m)));
    }
};

/// The graph.
pub const Graph = struct {
    alloc: std.mem.Allocator,
    params: Params,
    capacity: usize,

    /// §6.5: level 0 as one flat array, `capacity * m0` u32s.
    level0: []u32,

    /// Upper levels in CSR form. `upper_offsets[node]` indexes into
    /// `upper_neighbours`; a node's level-`l` list starts at
    /// `upper_offsets[node] + (l - 1) * m`.
    upper_neighbours: []u32,
    upper_offsets: []u32,

    /// Highest level each node participates in. 0 means level 0 only.
    node_levels: []u8,

    /// Optional stable key per node for the level draw (`assignLevelKey`).
    ///
    /// Null keeps the node id as the key, which is what every graph built
    /// before this existed used. Set, it makes the level assignment a property
    /// of the *point* rather than of the offset it happened to be given, which
    /// is what stops two uploads of one corpus producing two different graphs.
    /// Borrowed, not owned: it has to outlive the build, and nothing reads it
    /// afterwards.
    level_keys: ?[]const u64 = null,
    /// Set while a build fills this graph, so the collection it is for can
    /// stop it: a dropped collection's build is work nothing will read, and
    /// the drop waits for it. Borrowed; null for every graph built elsewhere.
    cancel: ?*const std.atomic.Value(bool) = null,

    /// Optional order to *insert* nodes in, as node ids: `insert_order[k]` is
    /// the node the build links k-th. Null inserts 0, 1, 2, ...
    ///
    /// Which is arrival order, because `ids.IdSpace.reserve` hands out offsets
    /// as points arrive. `decisions.md` measures what that costs: eight
    /// concurrent upload streams link the corpus in a different sequence every
    /// pass, which is the whole of findings 34's per-build recall draw, and it
    /// is the *sequence* rather than the level assignment that does it. An
    /// order derived from something stable (the external id) is what puts
    /// every pass back in one regime.
    ///
    /// Borrowed, not owned, and covers `[from, count)` at its own indices.
    insert_order: ?[]const u32 = null,
    /// Nodes the build leaves unlinked: the collection's tombstones when the
    /// build started, which is Qdrant's vacuum (a segment rebuilt without
    /// its deleted points). Borrowed for the build and cleared after it.
    left_out: ?*const std.bit_set.Dynamic = null,

    /// Where a descent starts and from which level. A graph a reader can
    /// reach is promoted only through `publishEntry` and read only through
    /// `loadEntry`, which order the two stores and the two loads so that a
    /// reader never pairs a level with an entry that does not have it.
    entry_point: u32 = empty_neighbour,
    max_level: u8 = 0,
    count: usize = 0,

    /// Qdrant's payload-block links (`payload_m`), as a level-0 CSR beside
    /// the flat array: node `n`'s are `payload_links[payload_offsets[n] ..
    /// payload_offsets[n + 1]]`, for `n < payload_offsets.len - 1`, and none
    /// past that. Built after the main graph by `payload_links.build`, owned
    /// by the graph, empty when no block was built.
    ///
    /// Qdrant appends them to each node's own list (`merge_point_links`),
    /// so every walk reads them. Here only a filtered walk does
    /// (`Walk.expandPayloadLinks`): they link the points of one payload value
    /// to each other, which is what a filter on that value needs and what an
    /// unfiltered query does not, so its stride stays `m0`.
    payload_offsets: []u32 = &.{},
    payload_links: []u32 = &.{},

    /// Who owns `level0` and `upper_neighbours` when the allocator does not:
    /// a file mapping under a placement (`core.collection.mapGraph`), the
    /// links being what Qdrant places (`GraphLinksResidency`). Released by
    /// `deinit`; null means they are the allocator's.
    links_owner: ?LinksOwner = null,

    pub const LinksOwner = struct {
        ctx: *anyopaque,
        release: *const fn (ctx: *anyopaque) void,
    };

    /// The lengths, in `u32`s, of the two link arrays a graph of `capacity`
    /// holds: what a mapping for them must cover.
    pub fn linksLen(params: Params, capacity: usize) struct { level0: usize, upper: usize } {
        // Upper levels hold ~1/M of level 0's edges in expectation. Room for
        // two upper lists on 1/4 of the nodes is generous at M=16 (expected:
        // 1/15 of a list a node) and avoids a second pass to size it.
        // `layoutUpperLevels` refuses a draw that does not fit.
        return .{
            .level0 = capacity * params.m0,
            .upper = @max(params.m * 4, (capacity / 4 + 1) * params.m * 2),
        };
    }

    /// Whether the build filling this graph has been asked to stop.
    pub fn cancelled(self: *const Graph) bool {
        return if (self.cancel) |c| c.load(.acquire) else false;
    }

    /// Whether a build leaves `node` out: no edges from it, none to it, and
    /// never the entry point, so no search reaches it (`left_out`).
    pub fn leavesOut(self: *const Graph, node: u32) bool {
        const s = self.left_out orelse return false;
        return node < s.bit_length and s.isSet(node);
    }

    /// Take `other`'s nodes, edges and entry point as this graph's starting
    /// state, so a build can insert only what `other` does not already have.
    ///
    /// Copies exactly the prefix `other` covers and nothing beyond it: the
    /// remaining slots keep the `empty_neighbour` fill from `init`, which is
    /// what the extension writes into. `upper_offsets` carries one extra entry,
    /// the CSR cursor at `other.count`, because that is where the new
    /// nodes' levels start being laid out.
    ///
    /// Both graphs must have been made with the same `params` and `capacity`;
    /// the caller checks, because at this level the arrays would simply be the
    /// wrong length and the copy would be a silent corruption rather than an
    /// error.
    pub fn copyFrom(self: *Graph, other: *const Graph) void {
        std.debug.assert(self.capacity == other.capacity);
        std.debug.assert(self.params.m0 == other.params.m0);
        const n = other.count;
        @memcpy(self.level0[0 .. n * self.params.m0], other.level0[0 .. n * self.params.m0]);
        @memcpy(self.node_levels[0..n], other.node_levels[0..n]);
        @memcpy(self.upper_offsets[0 .. n + 1], other.upper_offsets[0 .. n + 1]);
        const used = other.upper_offsets[n];
        @memcpy(self.upper_neighbours[0..used], other.upper_neighbours[0..used]);
        self.entry_point = other.entry_point;
        self.max_level = other.max_level;
        self.count = n;
    }

    /// The entry point and its level, always read and promoted as a pair.
    ///
    /// The parallel build shares it between threads as one 64-bit word (`pack`:
    /// `level << 32 | entry`) and promotes it under a lock; its readers do not
    /// take the lock, so the pair has to be readable in one atomic load or a
    /// reader can pair a level with the wrong node. See `Builder.insertOne`.
    pub const Entry = struct {
        entry_point: u32,
        max_level: u8,

        pub fn pack(self: Entry) u64 {
            return (@as(u64, self.max_level) << 32) | @as(u64, self.entry_point);
        }

        pub fn unpack(word: u64) Entry {
            return .{
                .entry_point = @truncate(word),
                .max_level = @intCast(word >> 32),
            };
        }
    };

    /// Promote the entry point of a graph readers may be traversing
    /// (`build.insertLive`). The entry first, the level second, each with
    /// release: a reader that loads the new level (`loadEntry`, level first)
    /// sees the new entry, and one that loads the old level starts from an
    /// entry that has at least that level, old or new.
    pub fn publishEntry(self: *Graph, entry: u32, level: u8) void {
        @atomicStore(u32, &self.entry_point, entry, .release);
        @atomicStore(u8, &self.max_level, level, .release);
    }

    /// The reader's half of `publishEntry`: the level, then the entry.
    pub fn loadEntry(self: *const Graph) Entry {
        const level = @atomicLoad(u8, &self.max_level, .acquire);
        return .{ .entry_point = @atomicLoad(u32, &self.entry_point, .acquire), .max_level = level };
    }

    pub fn init(alloc: std.mem.Allocator, params: Params, capacity: usize) !Graph {
        const len = linksLen(params, capacity);
        const level0 = try alloc.alloc(u32, len.level0);
        errdefer alloc.free(level0);
        const upper_neighbours = try alloc.alloc(u32, len.upper);
        errdefer alloc.free(upper_neighbours);
        return initLinks(alloc, params, capacity, level0, upper_neighbours, null);
    }

    /// `init`, with the link arrays in memory `owner` provides (`linksLen`
    /// long each) and releases at `deinit`. On failure they stay the caller's.
    pub fn initBorrowed(alloc: std.mem.Allocator, params: Params, capacity: usize, level0: []u32, upper_neighbours: []u32, owner: LinksOwner) !Graph {
        return initLinks(alloc, params, capacity, level0, upper_neighbours, owner);
    }

    fn initLinks(alloc: std.mem.Allocator, params: Params, capacity: usize, level0: []u32, upper_neighbours: []u32, owner: ?LinksOwner) !Graph {
        const len = linksLen(params, capacity);
        std.debug.assert(level0.len == len.level0 and upper_neighbours.len == len.upper);
        @memset(level0, empty_neighbour);
        @memset(upper_neighbours, empty_neighbour);

        const node_levels = try alloc.alloc(u8, capacity);
        errdefer alloc.free(node_levels);
        @memset(node_levels, 0);

        const upper_offsets = try alloc.alloc(u32, capacity + 1);
        @memset(upper_offsets, 0);

        return .{
            .alloc = alloc,
            .params = params,
            .capacity = capacity,
            .level0 = level0,
            .upper_neighbours = upper_neighbours,
            .upper_offsets = upper_offsets,
            .node_levels = node_levels,
            .links_owner = owner,
        };
    }

    pub fn deinit(self: *Graph) void {
        if (self.links_owner) |o| o.release(o.ctx) else {
            self.alloc.free(self.level0);
            self.alloc.free(self.upper_neighbours);
        }
        self.alloc.free(self.upper_offsets);
        self.alloc.free(self.node_levels);
        self.alloc.free(self.payload_offsets);
        self.alloc.free(self.payload_links);
    }

    /// `node`'s payload-block links (`payload_offsets`), empty when it has none.
    pub fn payloadLinks(self: *const Graph, node: u32) []const u32 {
        if (@as(usize, node) + 1 >= self.payload_offsets.len) return &.{};
        return self.payload_links[self.payload_offsets[node]..self.payload_offsets[node + 1]];
    }

    /// §6.5: "Point *n* lives at `base + n × stride`, computed, never looked up."
    pub fn level0Slice(self: *const Graph, node: u32) []u32 {
        std.debug.assert(node < self.capacity);
        const start = @as(usize, node) * self.params.m0;
        std.debug.assert(start + self.params.m0 <= self.level0.len);
        return self.level0[start..][0..self.params.m0];
    }

    pub fn upperSlice(self: *const Graph, node: u32, level: u8) []u32 {
        std.debug.assert(level >= 1);
        const base = self.upper_offsets[node];
        const start = @as(usize, base) + (@as(usize, level) - 1) * self.params.m;
        return self.upper_neighbours[start..][0..self.params.m];
    }

    pub fn neighbours(self: *const Graph, node: u32, level: u8) []u32 {
        return if (level == 0) self.level0Slice(node) else self.upperSlice(node, level);
    }

    /// A checksum of the entire graph structure.
    ///
    /// §8.7 option (b): "accept nondeterminism but checksum the resulting graph
    /// and require the checksum to be stable for a given (seed, thread count,
    /// dataset)". This is that checksum. It covers the neighbour lists, the
    /// level assignment, the entry point and the payload-block links (a
    /// filtered walk follows them), everything a search result can depend on.
    pub fn checksum(self: *const Graph) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const mix = struct {
            fn f(acc: *u64, v: u64) void {
                acc.* ^= v;
                acc.* *%= 0x100000001b3;
            }
        }.f;

        mix(&h, self.count);
        mix(&h, self.entry_point);
        mix(&h, self.max_level);
        for (0..self.count) |i| {
            const node: u32 = @intCast(i);
            mix(&h, self.node_levels[node]);
            var lvl: u8 = 0;
            while (lvl <= self.node_levels[node]) : (lvl += 1) {
                for (self.neighbours(node, lvl)) |n| mix(&h, n);
            }
        }
        // Empty link sets can have a zero-filled offset table or no table.
        // Both represent the same graph after a snapshot round trip.
        if (self.payload_links.len == 0) return h;
        for (self.payload_offsets) |o| mix(&h, o);
        for (self.payload_links) |l| mix(&h, l);
        return h;
    }
};

/// Deterministic level assignment.
///
/// Seeded per *node* rather than from a single stream, so the level a node gets
/// does not depend on the order nodes are processed in. A shared RNG stream
/// would make the parallel build's level assignment thread-order-dependent,
/// which would defeat §8.7's checksum stability before the neighbour lists even
/// came into it.
pub fn assignLevel(params: Params, node: u32) u8 {
    return levelFromHash(params, std.hash.Wyhash.hash(params.seed, std.mem.asBytes(&node)));
}

/// The same draw, keyed on something that survives a re-ingest.
///
/// The node id does not. `ids.IdSpace.reserve` hands out internal offsets from
/// a monotone counter as points arrive, so uploading one corpus twice over
/// eight concurrent streams gives the same vector two different node ids and
/// therefore two different levels.
///
/// An instrument, not a fix, and the distinction is measured. A reordered
/// arrival moves both the level assignment and the insertion sequence; this
/// separates them, and `decisions.md` records the answer: over five builds at
/// the same five arrival orders, drawing the level from the point instead of
/// from the slot left the recall spread at 0.00023 against 0.00024 and the
/// mean at 0.99883 against 0.99884. The level draw is not what makes two
/// uploads of one corpus two different graphs; the order the points were
/// linked in is. Nothing in the engine sets `Graph.level_keys`, and keying it
/// on the external id would buy nothing on this evidence.
///
/// Kept because the question recurs: anything that changes the insertion
/// sequence will want this column beside it again.
///
/// **Measured fragile; do not key the engine's levels on it without
/// re-measuring.** In file order at SIFT1M, four seeds of this draw span 0.99726
/// to 0.99958 of recall@10 at `ef` 512, where `assignLevel` over the same four
/// sits within 0.00003 (`graph-diff --seeds`, `decisions.md`, "Closed as a
/// property"). Why is not known.
pub fn assignLevelKey(params: Params, key: u64) u8 {
    return levelFromHash(params, std.hash.Wyhash.hash(params.seed, std.mem.asBytes(&key)));
}

fn levelFromHash(params: Params, h: u64) u8 {
    // Uniform in (0, 1].
    const u = @as(f64, @floatFromInt(h | 1)) / @as(f64, @floatFromInt(std.math.maxInt(u64)));
    const level = -@log(u) * params.levelMultiplier();
    return @intFromFloat(@min(level, @as(f64, level_cap)));
}

/// The highest level `assignLevel` hands out. At mL = 1/ln(16) the
/// probability of exceeding 15 is ~1e-18, and the cap keeps `upper_offsets`
/// arithmetic in a u32. `build.Builder` sizes its per-level selection scratch
/// from it.
pub const level_cap: u8 = 15;

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;

test "a reader of a promoted entry never pairs a level with an entry below it" {
    // `insertLive` promotes while searches descend. Entry `e` stands for a
    // node of level `e % 256`, and promotions only raise the level, so each
    // round climbs 1..255 and is then reset. A reset is no promotion, so it
    // is fenced by `phase` (odd while it runs) and a read across one is not
    // judged.
    // SAFETY: only `entry_point` and `max_level` are read or written.
    var g: Graph = undefined;
    g.entry_point = 0;
    g.max_level = 0;
    var phase = std.atomic.Value(u32).init(0);
    const Writer = struct {
        fn run(gr: *Graph, ph: *std.atomic.Value(u32), stop: *std.atomic.Value(bool)) void {
            var base: u32 = 0;
            while (!stop.load(.acquire)) {
                for (1..256) |l| gr.publishEntry(base + @as(u32, @intCast(l)), @intCast(l));
                base +%= 256;
                _ = ph.fetchAdd(1, .seq_cst);
                @atomicStore(u8, &gr.max_level, 0, .seq_cst);
                @atomicStore(u32, &gr.entry_point, base, .seq_cst);
                _ = ph.fetchAdd(1, .seq_cst);
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const t = try std.Thread.spawn(.{}, Writer.run, .{ &g, &phase, &stop });
    var torn: usize = 0;
    for (0..500_000) |_| {
        const p1 = phase.load(.seq_cst);
        const e = g.loadEntry();
        const p2 = phase.load(.seq_cst);
        if (p1 != p2 or p1 % 2 == 1) continue;
        if (e.entry_point % 256 < e.max_level) torn += 1;
    }
    stop.store(true, .release);
    t.join();
    try std.testing.expectEqual(@as(usize, 0), torn);
}

test "level assignment is deterministic per node and independent of order" {
    const p = Params.fromM(16, 100, 42);
    // Same node, same level, every time.
    for (0..100) |i| {
        const node: u32 = @intCast(i);
        const first = assignLevel(p, node);
        for (0..5) |_| try testing.expectEqual(first, assignLevel(p, node));
    }

    // And it does not depend on how many nodes came before, which is what
    // makes the parallel build's level assignment order-independent.
    const forward = blk: {
        var acc: usize = 0;
        for (0..1000) |i| acc += assignLevel(p, @intCast(i));
        break :blk acc;
    };
    const backward = blk: {
        var acc: usize = 0;
        var i: usize = 1000;
        while (i > 0) {
            i -= 1;
            acc += assignLevel(p, @intCast(i));
        }
        break :blk acc;
    };
    try testing.expectEqual(forward, backward);
}

test "level distribution follows the exponential decay" {
    const p = Params.fromM(16, 100, 7);
    const n = 100_000;
    var counts: [16]usize = @splat(0);
    for (0..n) |i| counts[assignLevel(p, @intCast(i))] += 1;

    // §6.5: "standard exponential decay, mL = 1/ln(M)". At M=16 the expected
    // fraction at level 0 is 1 - 1/16 = 93.75%.
    const level0_frac = @as(f64, @floatFromInt(counts[0])) / n;
    try testing.expect(level0_frac > 0.92 and level0_frac < 0.955);

    // Each successive level should hold roughly 1/M of the previous.
    try testing.expect(counts[1] > 0);
    try testing.expect(counts[1] < counts[0]);
    try testing.expect(counts[2] < counts[1]);
}

test "a different seed produces a different level assignment" {
    // §8.7 records the seed in meta.json precisely because it changes the
    // graph; if it did not, recording it would be pointless.
    const a = Params.fromM(16, 100, 1);
    const b = Params.fromM(16, 100, 2);
    var differences: usize = 0;
    for (0..1000) |i| {
        if (assignLevel(a, @intCast(i)) != assignLevel(b, @intCast(i))) differences += 1;
    }
    try testing.expect(differences > 0);
}

test "a key-drawn level follows the point, not the slot it landed in" {
    // The whole of findings 34. Two uploads of one corpus give a vector two
    // different internal offsets, and a level drawn from the offset therefore
    // moves with the upload; drawn from a stable key it does not.
    const p = Params.fromM(16, 100, 1);
    const key: u64 = 0xdeadbeef;
    try testing.expectEqual(assignLevelKey(p, key), assignLevelKey(p, key));
    // And it is still the same draw: keyed on a node id's own value, the two
    // functions must agree about the *distribution*, not about each point.
    var counts: [level_cap + 1]usize = @splat(0);
    for (0..100_000) |i| counts[assignLevelKey(p, i)] += 1;
    // At mL = 1/ln(16), level 0 takes 15/16 of the points.
    const at0: f64 = @as(f64, @floatFromInt(counts[0])) / 100_000.0;
    try testing.expect(at0 > 0.92 and at0 < 0.96);
    // A different seed is a different assignment, as for `assignLevel`.
    var differences: usize = 0;
    for (0..1000) |i| {
        if (assignLevelKey(p, i) != assignLevelKey(Params.fromM(16, 100, 2), i)) differences += 1;
    }
    try testing.expect(differences > 0);
}

test "level_keys makes the layout independent of the node order" {
    // Two graphs over the same points in two different orders: with the key
    // following the point, every point keeps its level. This is what the
    // engine would get by keying on the external id.
    const n = 2000;
    const p = Params.fromM(16, 100, 7);
    var forward: [n]u64 = undefined;
    var reversed: [n]u64 = undefined;
    for (0..n) |i| {
        forward[i] = i;
        reversed[i] = n - 1 - i;
    }
    for (0..n) |node| {
        // Node `node` holds point `forward[node]` in one and `reversed[node]`
        // in the other; the point's level has to match in both.
        const point = forward[node];
        const other_node = n - 1 - node;
        try testing.expectEqual(reversed[other_node], point);
        try testing.expectEqual(assignLevelKey(p, forward[node]), assignLevelKey(p, reversed[other_node]));
    }
    // Whereas the node id gives them different levels for at least some.
    var moved: usize = 0;
    for (0..n) |node| {
        if (assignLevel(p, @intCast(node)) != assignLevel(p, @intCast(n - 1 - node))) moved += 1;
    }
    try testing.expect(moved > 0);
}

test "graph layout: level 0 stride is 2M and addresses are computed" {
    var g = try Graph.init(testing.allocator, Params.fromM(16, 100, 1), 100);
    defer g.deinit();

    try testing.expectEqual(@as(usize, 32), g.params.m0);
    // §6.5: "For M=16: 128 B/node = exactly two cache lines".
    try testing.expectEqual(@as(usize, 128), g.params.m0 * @sizeOf(u32));

    const a = g.level0Slice(0);
    const b = g.level0Slice(1);
    try testing.expectEqual(@as(usize, 32), a.len);
    // Contiguous and computed, not looked up.
    try testing.expectEqual(@intFromPtr(a.ptr) + 128, @intFromPtr(b.ptr));
}

test "graph starts fully empty" {
    var g = try Graph.init(testing.allocator, Params.fromM(8, 50, 1), 16);
    defer g.deinit();
    for (0..16) |i| {
        for (g.level0Slice(@intCast(i))) |n| {
            try testing.expectEqual(empty_neighbour, n);
        }
    }
    try testing.expectEqual(empty_neighbour, g.entry_point);
}

test "checksum changes when the graph changes and is stable when it does not" {
    var g = try Graph.init(testing.allocator, Params.fromM(4, 20, 1), 8);
    defer g.deinit();
    g.count = 4;
    g.entry_point = 0;

    const before = g.checksum();
    try testing.expectEqual(before, g.checksum()); // stable

    g.level0Slice(1)[0] = 3;
    const after = g.checksum();
    try testing.expect(before != after);

    // The entry point is part of the graph a search depends on.
    g.entry_point = 2;
    try testing.expect(after != g.checksum());

    // So are the payload-block links a filtered walk follows.
    const unlinked = g.checksum();
    var offsets = [_]u32{ 0, 1, 1, 1, 1 };
    var links = [_]u32{2};
    g.payload_offsets = &offsets;
    g.payload_links = &links;
    defer {
        g.payload_offsets = &.{};
        g.payload_links = &.{};
    }
    const linked = g.checksum();
    try testing.expect(unlinked != linked);
    links[0] = 3;
    try testing.expect(linked != g.checksum());
}
