//! Group-by, as Qdrant answers `QueryPointGroups`: its `GroupByDriver` and
//! `GroupsAggregator` (lib/shard/src/grouping) over this engine's searches.
//!
//! Qdrant fills groups by repeating the query. Each round fetches
//! `groups x group_size` candidates that carry the key and were not fetched
//! before. While collecting (at most five rounds) it also skips points of
//! groups already full; once the best `groups` are full it stops, and
//! otherwise it fills (at most five more rounds) asking only for the best
//! groups not yet full. A point counts toward every distinct key it holds; a
//! point with any key that is neither a string nor an integer joins no
//! group, but counts as fetched. The best groups are those whose best hit
//! scores highest, each returning its `group_size` best hits.
//!
//! `Run` keeps that state and is the round's extra filter (`admits`): the
//! caller runs the request's own search once per round with it ANDed in,
//! and feeds back what the round returned.

const std = @import("std");
const payload = @import("payload.zig");

/// Qdrant's per-phase budgets (`MAX_GET_GROUPS_REQUESTS`,
/// `MAX_GROUP_FILLING_REQUESTS`, driver.rs).
pub const collect_rounds = 5;
pub const fill_rounds = 5;

/// How hits compare: by score, higher better (every internal score here),
/// or not at all, as for a random sample, where Qdrant's `Order` is none.
pub const Order = enum { by_score, none };

pub const Key = union(enum) { string: []const u8, integer: i64 };

const no_offset = std.math.maxInt(u32);

const Group = struct {
    /// The key: an integer, or `names[start..][0..len]`.
    key: union(enum) { integer: i64, string: struct { start: u32, len: u32 } },
    count: u32 = 0,
    best: f32 = 0,
    full: bool = false,
    /// One of the best groups not yet full, for this fill round.
    fill: bool = false,
    /// The point last added, so a key repeated in one point counts once.
    last: u32 = no_offset,
    /// Position among the best groups once distilled.
    rank: u32 = no_offset,
};

pub const Hit = struct { group: u32, offset: u32, score: f32, order_value: ?payload.OrderValue = null };

const StrCtx = struct {
    s: *const Scratch,
    pub fn hash(self: StrCtx, g: u32) u64 {
        return std.hash.Wyhash.hash(0, self.s.name(g));
    }
    pub fn eql(self: StrCtx, a: u32, b: u32) bool {
        _ = self;
        return a == b;
    }
};

const StrAdapted = struct {
    s: *const Scratch,
    pub fn hash(self: StrAdapted, key: []const u8) u64 {
        _ = self;
        return std.hash.Wyhash.hash(0, key);
    }
    pub fn eql(self: StrAdapted, key: []const u8, g: u32) bool {
        return std.mem.eql(u8, key, self.s.name(g));
    }
};

/// A worker's group-by state, kept across requests so its lists reach a
/// steady size instead of being allocated per query.
pub const Scratch = struct {
    groups: std.ArrayListUnmanaged(Group) = .empty,
    names: std.ArrayListUnmanaged(u8) = .empty,
    strs: std.HashMapUnmanaged(u32, void, StrCtx, 80) = .empty,
    ints: std.AutoHashMapUnmanaged(i64, u32) = .empty,
    hits: std.ArrayListUnmanaged(Hit) = .empty,
    best: std.ArrayListUnmanaged(u32) = .empty,
    seen_bits: []u64 = &.{},
    seen: std.ArrayListUnmanaged(u32) = .empty,
    /// A fill round's candidates from the key's index, and room for the
    /// caller to keep those its own filter admits (`Run.candidates`).
    cands: std.ArrayListUnmanaged(u32) = .empty,
    kept: std.ArrayListUnmanaged(u32) = .empty,

    pub fn deinit(self: *Scratch, alloc: std.mem.Allocator) void {
        self.groups.deinit(alloc);
        self.names.deinit(alloc);
        self.strs.deinit(alloc);
        self.ints.deinit(alloc);
        self.hits.deinit(alloc);
        self.best.deinit(alloc);
        alloc.free(self.seen_bits);
        self.seen.deinit(alloc);
        self.cands.deinit(alloc);
        self.kept.deinit(alloc);
        self.* = .{};
    }

    /// Ready for a request over a collection of `capacity` offsets.
    pub fn reset(self: *Scratch, alloc: std.mem.Allocator, capacity: usize) !void {
        const words = (capacity + 63) / 64;
        if (self.seen_bits.len < words) {
            alloc.free(self.seen_bits);
            self.seen_bits = &.{};
            self.seen_bits = try alloc.alloc(u64, words);
            @memset(self.seen_bits, 0);
        } else {
            for (self.seen.items) |off| self.seen_bits[off / 64] &= ~(@as(u64, 1) << @intCast(off % 64));
        }
        self.seen.clearRetainingCapacity();
        self.groups.clearRetainingCapacity();
        self.names.clearRetainingCapacity();
        self.strs.clearRetainingCapacity();
        self.ints.clearRetainingCapacity();
        self.hits.clearRetainingCapacity();
        self.best.clearRetainingCapacity();
        self.cands.clearRetainingCapacity();
        self.kept.clearRetainingCapacity();
    }

    fn name(self: *const Scratch, g: u32) []const u8 {
        const k = self.groups.items[g].key.string;
        return self.names.items[k.start..][0..k.len];
    }

    fn isSeen(self: *const Scratch, off: u32) bool {
        return self.seen_bits[off / 64] & (@as(u64, 1) << @intCast(off % 64)) != 0;
    }

    fn lookup(self: *const Scratch, e: payload.KeyElem) ?*const Group {
        const g = switch (e) {
            .string => |str| self.strs.getKeyAdapted(str, StrAdapted{ .s = self }),
            .integer => |n| self.ints.get(n),
            .null, .other => null,
        } orelse return null;
        return &self.groups.items[g];
    }
};

pub const Run = struct {
    s: *Scratch,
    alloc: std.mem.Allocator,
    store: *const payload.Store,
    /// The key's path, as a condition whose `match` is unused.
    key: payload.Condition,
    steps: []const payload.PathStep,
    groups: usize,
    group_size: usize,
    order: Order,
    state: State = .{ .collecting = collect_rounds },
    /// This round's key condition: skip full groups (a collecting round), or
    /// keep only the best ones not yet full (a filling one). Each of the two
    /// key kinds is a condition of its own when the set holds that kind, as
    /// Qdrant splits its `Match::Except` and `Match::Any`
    /// (`values_to_any_variants`).
    on_strings: bool = false,
    on_integers: bool = false,
    /// Which key kinds the key's payload index holds.
    indexed: payload.KeyKinds = .{},
    /// A fill round's admitted points, read from the key's index rather than
    /// found by evaluating every point a search visits: Qdrant's planner
    /// answers the round's `Match::Any` from its index the same way. Null
    /// when the round has no such list (collecting, or a key kind the index
    /// does not hold), and `admits` decides.
    round_cands: ?[]const u32 = null,

    const State = union(enum) { collecting: usize, filling: usize, done };

    pub fn init(s: *Scratch, alloc: std.mem.Allocator, store: *const payload.Store, key: payload.Condition, steps: []const payload.PathStep, groups: usize, group_size: usize, order: Order) Run {
        return .{
            .s = s,
            .alloc = alloc,
            .store = store,
            .key = key,
            .steps = steps,
            .groups = groups,
            .group_size = group_size,
            .order = order,
            .state = if (groups == 0 or group_size == 0) .done else .{ .collecting = collect_rounds },
            .indexed = store.keyIndexKinds(key.key, steps),
        };
    }

    /// Whether to run another round; when so, `admits` (and for a fill
    /// round on an indexed key, `round_cands`) is set up for it.
    pub fn next(self: *Run) !bool {
        while (true) switch (self.state) {
            .collecting => |left| {
                if (left == 0) {
                    self.state = .{ .filling = fill_rounds };
                    continue;
                }
                self.state = .{ .collecting = left - 1 };
                self.round_cands = null;
                self.on_strings = false;
                self.on_integers = false;
                for (self.s.groups.items) |g| if (g.full) {
                    if (g.key == .integer) self.on_integers = true else self.on_strings = true;
                };
                return true;
            },
            .filling => |left| {
                if (left == 0) {
                    self.state = .done;
                    continue;
                }
                self.state = .{ .filling = left - 1 };
                self.on_strings = false;
                self.on_integers = false;
                self.rankBest();
                for (self.s.groups.items) |*g| g.fill = false;
                for (self.s.best.items) |i| {
                    const g = &self.s.groups.items[i];
                    if (g.full) continue;
                    g.fill = true;
                    if (g.key == .integer) self.on_integers = true else self.on_strings = true;
                }
                try self.buildCandidates();
                return true;
            },
            .done => return false,
        };
    }

    /// A fill round's candidates: the postings of the groups it fills, sorted,
    /// distinct, and verified by `admits`, since postings are hints.
    fn buildCandidates(self: *Run) !void {
        self.round_cands = null;
        if (!self.on_strings and !self.on_integers) return;
        if ((self.on_strings and !self.indexed.strings) or (self.on_integers and !self.indexed.integers)) return;
        const s = self.s;
        s.cands.clearRetainingCapacity();
        const Collect = struct {
            run: *Run,
            failed: ?anyerror = null,
            pub fn posting(v: *@This(), off: u32) void {
                if (v.failed != null) return;
                v.run.s.cands.append(v.run.alloc, off) catch |e| {
                    v.failed = e;
                };
            }
        };
        var v = Collect{ .run = self };
        for (s.best.items) |i| {
            const g = s.groups.items[i];
            if (!g.fill) continue;
            const e: payload.KeyElem = switch (g.key) {
                .integer => |n| .{ .integer = n },
                .string => .{ .string = s.name(i) },
            };
            _ = self.store.keyPostings(self.key.key, self.steps, e, &v);
        }
        if (v.failed) |e| return e;
        std.sort.pdq(u32, s.cands.items, {}, std.sort.asc(u32));
        var n: usize = 0;
        for (s.cands.items, 0..) |off, i| {
            if (i > 0 and off == s.cands.items[i - 1]) continue;
            if (!admits(self, off)) continue;
            s.cands.items[n] = off;
            n += 1;
        }
        s.cands.shrinkRetainingCapacity(n);
        try s.kept.ensureTotalCapacity(self.alloc, n);
        self.round_cands = s.cands.items;
    }

    /// The round's filter: not fetched before, a non-empty key, and the
    /// round's key condition.
    pub fn admits(ctx: *const anyopaque, node: u32) bool {
        const self: *const Run = @ptrCast(@alignCast(ctx));
        if (self.s.isSeen(node)) return false;
        const blob = self.store.get(node);
        if (payload.allEmptyAt(blob, self.key, self.steps)) return false;
        if (!self.on_strings and !self.on_integers) return true;
        const Check = struct {
            run: *const Run,
            strings: bool = false,
            integers: bool = false,

            pub fn elem(c: *@This(), e: payload.KeyElem) bool {
                const s = c.run.s;
                if (c.run.state == .filling) {
                    // `Match::Any`: an element of that kind in the set.
                    if (s.lookup(e)) |g| if (g.fill) switch (e) {
                        .string => c.strings = true,
                        .integer => c.integers = true,
                        else => {},
                    };
                } else switch (e) {
                    // `Match::Except`: an element not in the set; one of
                    // the other kind, or neither, passes it; a null fails.
                    .string => {
                        c.integers = true;
                        if (!(if (s.lookup(e)) |g| g.full else false)) c.strings = true;
                    },
                    .integer => {
                        c.strings = true;
                        if (!(if (s.lookup(e)) |g| g.full else false)) c.integers = true;
                    },
                    .other => {
                        c.strings = true;
                        c.integers = true;
                    },
                    .null => {},
                }
                return (c.strings or !c.run.on_strings) and (c.integers or !c.run.on_integers);
            }
        };
        var c = Check{ .run = self };
        return payload.forEachKeyElem(blob, self.key, self.steps, &c);
    }

    pub fn filter(self: *const Run) @import("../index/hnsw.zig").Index.Filter {
        return .{ .pred = admits, .ctx = self };
    }

    /// One point the round returned, in its order.
    pub fn add(self: *Run, offset: u32, score: f32) !void {
        return self.addOrdered(offset, score, null);
    }

    pub fn addOrdered(self: *Run, offset: u32, score: f32, value: ?payload.OrderValue) !void {
        const begin = self.s.hits.items.len;
        defer if (value) |v| {
            for (self.s.hits.items[begin..]) |*h| h.order_value = v;
        };
        const s = self.s;
        if (!s.isSeen(offset)) {
            try s.seen.append(self.alloc, offset);
            s.seen_bits[offset / 64] |= @as(u64, 1) << @intCast(offset % 64);
        }
        const blob = self.store.get(offset);
        // Every key usable, or the point joins no group.
        const Valid = struct {
            bad: bool = false,
            pub fn elem(v: *@This(), e: payload.KeyElem) bool {
                if (e == .null or e == .other) v.bad = true;
                return v.bad;
            }
        };
        var valid = Valid{};
        _ = payload.forEachKeyElem(blob, self.key, self.steps, &valid);
        if (valid.bad) return;
        const Adder = struct {
            run: *Run,
            offset: u32,
            score: f32,
            failed: ?anyerror = null,
            pub fn elem(a: *@This(), e: payload.KeyElem) bool {
                a.run.join(e, a.offset, a.score) catch |err| {
                    a.failed = err;
                    return true;
                };
                return false;
            }
        };
        var adder = Adder{ .run = self, .offset = offset, .score = score };
        _ = payload.forEachKeyElem(blob, self.key, self.steps, &adder);
        if (adder.failed) |err| return err;
    }

    fn join(self: *Run, e: payload.KeyElem, offset: u32, score: f32) !void {
        const s = self.s;
        const next_index: u32 = @intCast(s.groups.items.len);
        const g: u32, const fresh: bool = switch (e) {
            .integer => |n| blk: {
                const gop = try s.ints.getOrPut(self.alloc, n);
                if (!gop.found_existing) {
                    gop.value_ptr.* = next_index;
                    try s.groups.append(self.alloc, .{ .key = .{ .integer = n } });
                }
                break :blk .{ gop.value_ptr.*, !gop.found_existing };
            },
            .string => |str| blk: {
                if (s.strs.getKeyAdapted(str, StrAdapted{ .s = s })) |found| break :blk .{ found, false };
                const start: u32 = @intCast(s.names.items.len);
                try s.names.appendSlice(self.alloc, str);
                try s.groups.append(self.alloc, .{ .key = .{ .string = .{ .start = start, .len = @intCast(str.len) } } });
                try s.strs.putContext(self.alloc, next_index, {}, StrCtx{ .s = s });
                break :blk .{ next_index, true };
            },
            .null, .other => unreachable,
        };
        if (fresh) try s.best.ensureTotalCapacity(self.alloc, s.groups.items.len);
        const grp = &s.groups.items[g];
        if (grp.last == offset) return;
        grp.last = offset;
        try s.hits.append(self.alloc, .{ .group = g, .offset = offset, .score = score });
        grp.count += 1;
        if (grp.count == self.group_size) grp.full = true;
        // Strictly better replaces, so among equal scores the first stays.
        if (fresh) {
            grp.best = score;
        } else if (self.order == .by_score and score > grp.best) {
            grp.best = score;
        }
    }

    /// After a round: whether to go on, as `GroupByDriver::add_points`.
    pub fn roundDone(self: *Run, returned: usize) void {
        self.rankBest();
        var filled: usize = 0;
        for (self.s.best.items) |i| {
            if (self.s.groups.items[i].full) filled += 1;
        }
        const enough = filled >= self.groups;
        switch (self.state) {
            .collecting => {
                if (enough) {
                    self.state = .done;
                } else if (returned == 0) {
                    self.state = .{ .filling = fill_rounds };
                }
            },
            .filling => if (enough or returned == 0) {
                self.state = .done;
            },
            .done => {},
        }
    }

    /// The best `groups` groups, best first: by their best hit, ties in the
    /// order the groups were found; unordered, in that order alone.
    fn rankBest(self: *Run) void {
        const s = self.s;
        s.best.clearRetainingCapacity();
        // `join` keeps a slot per group (`best` grows with `groups`).
        std.debug.assert(s.best.capacity >= s.groups.items.len);
        for (0..s.groups.items.len) |i| s.best.appendAssumeCapacity(@intCast(i));
        if (self.order == .by_score) {
            std.sort.pdq(u32, s.best.items, s, struct {
                fn better(sc: *Scratch, a: u32, b: u32) bool {
                    const ga = sc.groups.items[a].best;
                    const gb = sc.groups.items[b].best;
                    return if (ga != gb) ga > gb else a < b;
                }
            }.better);
        }
        s.best.shrinkRetainingCapacity(@min(s.best.items.len, self.groups));
    }

    /// The best groups, in order, each with its hits sorted best first and
    /// cut to `group_size`: `groupHits(i)` for `i < bestCount()`.
    pub fn distill(self: *Run) void {
        const s = self.s;
        self.rankBest();
        for (s.groups.items) |*g| g.rank = no_offset;
        for (s.best.items, 0..) |g, r| s.groups.items[g].rank = @intCast(r);
        // Insertion order is the tie-break, so a stable sort on rank, then
        // score among ranked groups when ordered.
        const Ctx = struct { s: *const Scratch, by_score: bool };
        std.sort.block(Hit, s.hits.items, Ctx{ .s = s, .by_score = self.order == .by_score }, struct {
            fn lt(c: Ctx, a: Hit, b: Hit) bool {
                const ra = c.s.groups.items[a.group].rank;
                const rb = c.s.groups.items[b.group].rank;
                if (ra != rb) return ra < rb;
                return c.by_score and a.score > b.score;
            }
        }.lt);
    }

    pub fn bestCount(self: *const Run) usize {
        return self.s.best.items.len;
    }

    pub fn groupKey(self: *const Run, i: usize) Key {
        const g = self.s.best.items[i];
        const grp = self.s.groups.items[g];
        return switch (grp.key) {
            .integer => |n| .{ .integer = n },
            .string => .{ .string = self.s.name(g) },
        };
    }

    /// Group `i`'s hits after `distill`.
    pub fn groupHits(self: *const Run, i: usize) []const Hit {
        const g = self.s.best.items[i];
        const hits = self.s.hits.items;
        var start: usize = 0;
        while (start < hits.len and hits[start].group != g) start += 1;
        var end = start;
        while (end < hits.len and hits[end].group == g) end += 1;
        return hits[start..@min(end, start + self.group_size)];
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;
const wire = @import("../wire.zig");

/// `{ k: <value> }` as a stored blob, the value a string, an integer, or a
/// list of them.
const test_values = @import("payload_testing.zig");
const TestValue = test_values.TestValue;
const writeValue = test_values.writeValue;

fn setKey(store: *payload.Store, off: u32, v: ?TestValue) !void {
    var ebuf: [256]u8 = undefined;
    var w = wire.Writer.init(&ebuf);
    try w.writeStringField(1, if (v == null) "other" else "k");
    const val = try w.beginNested(2, 2);
    try writeValue(&w, v orelse .{ .i = 0 });
    try w.endNested(val);
    var mbuf: [300]u8 = undefined;
    var mw = wire.Writer.init(&mbuf);
    const e = try mw.beginNested(3, 2);
    try mw.raw(w.written());
    try mw.endNested(e);
    try store.set(testing.allocator, off, mw.written(), 3);
}

/// Drive a run where each round returns the admitted points best first,
/// `limit` of them, score = -offset (so lower offsets are nearer).
fn drive(run: *Run, n: u32, limit: usize) !usize {
    var rounds: usize = 0;
    while (try run.next()) {
        rounds += 1;
        var got: usize = 0;
        var buf: [256]u32 = undefined;
        var off: u32 = 0;
        while (off < n and got < limit) : (off += 1) {
            if (Run.admits(run, off)) {
                buf[got] = off;
                got += 1;
            }
        }
        for (buf[0..got]) |o| try run.add(o, -@as(f32, @floatFromInt(o)));
        run.roundDone(got);
    }
    return rounds;
}

test "groups: the best groups by their best hit, each its best hits, as Qdrant's driver fills them" {
    var store = try payload.Store.init(testing.allocator, 64);
    defer store.deinit(testing.allocator);
    // Offsets 0..39: key "a" for even ones under 10, else integer off % 7,
    // except 3 (no key) and 5 (a double: joins nothing, still fetched).
    for (0..40) |i| {
        const off: u32 = @intCast(i);
        if (off == 3) try setKey(&store, off, null) else if (off == 5) try setKey(&store, off, .{ .dbl = 1.5 }) else if (off < 10 and off % 2 == 0) try setKey(&store, off, .{ .s = "a" }) else try setKey(&store, off, .{ .i = @intCast(off % 7) });
    }
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    try s.reset(testing.allocator, 64);
    var run = Run.init(&s, testing.allocator, &store, .{ .key = "k", .match = .all_empty }, &.{}, 3, 2, .by_score);
    const rounds = try drive(&run, 40, 6);
    try testing.expect(rounds >= 1);
    run.distill();
    try testing.expectEqual(@as(usize, 3), run.bestCount());
    // Best hits: 0 ("a"), 1 (int 1), then 7 (int 0): 2, 4, 6, 8 are "a".
    try testing.expectEqualStrings("a", run.groupKey(0).string);
    try testing.expectEqual(@as(i64, 1), run.groupKey(1).integer);
    try testing.expectEqual(@as(i64, 0), run.groupKey(2).integer);
    const want = [_][2]u32{ .{ 0, 2 }, .{ 1, 15 }, .{ 7, 14 } };
    for (want, 0..) |pair, i| {
        const hits = run.groupHits(i);
        try testing.expectEqual(@as(usize, 2), hits.len);
        try testing.expectEqual(pair[0], hits[0].offset);
        try testing.expectEqual(pair[1], hits[1].offset);
    }
    // The double and the keyless point never joined a group.
    for (s.hits.items) |h| try testing.expect(h.offset != 3 and h.offset != 5);
}

test "groups: a point counts once per distinct key, and a list puts it in each" {
    var store = try payload.Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try setKey(&store, 0, .{ .list = &.{ .{ .s = "x" }, .{ .s = "y" }, .{ .s = "x" } } });
    try setKey(&store, 1, .{ .s = "y" });
    try setKey(&store, 2, .{ .list = &.{ .{ .s = "x" }, .{ .dbl = 2.5 } } });
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    try s.reset(testing.allocator, 8);
    var run = Run.init(&s, testing.allocator, &store, .{ .key = "k", .match = .all_empty }, &.{}, 5, 3, .by_score);
    _ = try drive(&run, 3, 15);
    run.distill();
    try testing.expectEqual(@as(usize, 2), run.bestCount());
    try testing.expectEqualStrings("x", run.groupKey(0).string);
    try testing.expectEqual(@as(usize, 1), run.groupHits(0).len);
    try testing.expectEqualStrings("y", run.groupKey(1).string);
    try testing.expectEqual(@as(usize, 2), run.groupHits(1).len);
}

test "groups: collecting skips full groups, filling asks only for the best unfilled ones" {
    var store = try payload.Store.init(testing.allocator, 64);
    defer store.deinit(testing.allocator);
    // 0..9 all "a", then "b" and "c" alternate.
    for (0..30) |i| {
        const off: u32 = @intCast(i);
        try setKey(&store, off, .{ .s = if (off < 10) "a" else if (off % 2 == 0) "b" else "c" });
    }
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    try s.reset(testing.allocator, 64);
    var run = Run.init(&s, testing.allocator, &store, .{ .key = "k", .match = .all_empty }, &.{}, 2, 3, .by_score);
    // Round 1 takes 0..5: "a" full. Round 2 skips "a": 10..15, "b" full.
    try testing.expect(try run.next());
    for (0..6) |o| try run.add(@intCast(o), -@as(f32, @floatFromInt(o)));
    run.roundDone(6);
    try testing.expect(try run.next());
    try testing.expect(!Run.admits(&run, 6));
    try testing.expect(Run.admits(&run, 10));
    var off: u32 = 10;
    while (off < 16) : (off += 1) try run.add(off, -@as(f32, @floatFromInt(off)));
    run.roundDone(6);
    try testing.expect(!try run.next());
    // A filling round admits only the best unfilled groups' points.
    var s2 = Scratch{};
    defer s2.deinit(testing.allocator);
    try s2.reset(testing.allocator, 64);
    var run2 = Run.init(&s2, testing.allocator, &store, .{ .key = "k", .match = .all_empty }, &.{}, 2, 3, .by_score);
    run2.state = .{ .filling = 1 };
    try run2.add(10, -10);
    try run2.add(11, -11);
    try testing.expect(try run2.next());
    try testing.expect(Run.admits(&run2, 12));
    try testing.expect(Run.admits(&run2, 13));
    try testing.expect(!Run.admits(&run2, 0));
    try testing.expect(!Run.admits(&run2, 10));
}

test "groups: a fill round on an indexed key lists exactly the points it admits" {
    var store = try payload.Store.init(testing.allocator, 64);
    defer store.deinit(testing.allocator);
    for (0..40) |i| {
        const off: u32 = @intCast(i);
        try setKey(&store, off, if (off % 5 == 4) .{ .list = &.{ .{ .s = "b" }, .{ .s = "z" } } } else .{ .s = if (off % 3 == 0) "a" else if (off % 3 == 1) "b" else "c" });
    }
    try store.createIndex(testing.allocator, "k", .keyword, 40);
    // Overwrite 7 from "b" to "c": its "b" posting goes stale.
    try setKey(&store, 7, .{ .s = "c" });
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    try s.reset(testing.allocator, 64);
    var run = Run.init(&s, testing.allocator, &store, .{ .key = "k", .match = .all_empty }, &.{}, 2, 30, .by_score);
    try testing.expect(run.indexed.strings and !run.indexed.integers);
    try run.add(1, -1); // "b"
    try run.add(0, -0.5); // "a"
    run.state = .{ .filling = 1 };
    try testing.expect(try run.next());
    const cands = run.round_cands.?;
    var admitted: usize = 0;
    for (0..40) |i| {
        const off: u32 = @intCast(i);
        const in = std.mem.indexOfScalar(u32, cands, off) != null;
        try testing.expectEqual(Run.admits(&run, off), in);
        if (in) admitted += 1;
    }
    try testing.expect(admitted > 10);
    try testing.expect(std.mem.indexOfScalar(u32, cands, 7) == null);
    try testing.expect(std.mem.indexOfScalar(u32, cands, 0) == null and std.mem.indexOfScalar(u32, cands, 1) == null);
}

test "groups: a seen table reset clears only what the last request set" {
    var store = try payload.Store.init(testing.allocator, 128);
    defer store.deinit(testing.allocator);
    for (0..100) |i| try setKey(&store, @intCast(i), .{ .i = @intCast(i % 3) });
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    try s.reset(testing.allocator, 128);
    var run = Run.init(&s, testing.allocator, &store, .{ .key = "k", .match = .all_empty }, &.{}, 3, 4, .by_score);
    _ = try drive(&run, 100, 12);
    try testing.expect(s.seen.items.len > 0);
    try s.reset(testing.allocator, 128);
    for (s.seen_bits) |w| try testing.expectEqual(@as(u64, 0), w);
    try testing.expectEqual(@as(usize, 0), s.groups.items.len);
}

test "a failed append does not exclude a point from the next grouping request" {
    var store = try payload.Store.init(testing.allocator, 128);
    defer store.deinit(testing.allocator);
    try setKey(&store, 0, .{ .i = 1 });
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    try s.reset(testing.allocator, 128);
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var run = Run.init(&s, failing.allocator(), &store, .{ .key = "k", .match = .all_empty }, &.{}, 3, 4, .by_score);
    try testing.expectError(error.OutOfMemory, run.add(0, 1));
    try s.reset(testing.allocator, 128);
    try testing.expect(!s.isSeen(0));
}
