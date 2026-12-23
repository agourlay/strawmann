//! `order_by`: points ordered by a payload field's values, as Qdrant answers
//! it (`read_ordered_filtered`, lib/segment/src/segment/read_view/
//! order_by.rs at dee95af44).
//!
//! Only a field whose index orders can be ordered by (`OrderKind`). Each of
//! a point's values there is a row of its own, so a point with two values
//! can come back twice, once per value, as in Qdrant; equal rows of one point
//! come back once. Rows run from `start_from`, inclusive, in the direction
//! asked.
//!
//! Two plans, as Qdrant's: stream the index from the start value, checking
//! each entry's point against the filter (`byIndex`), or read the values of
//! every point the filter admits and sort them (`collect` then `finish`),
//! which is what a selective filter or a set of prefetched points wants. Both
//! answer the same rows. Qdrant orders rows of equal value by its internal
//! offsets, which no client can see or reproduce; here they go by point id
//! in the direction asked, the order Qdrant's own cross-segment merge uses
//! (`(order_value, id)`, collection/point_ops.rs).

const std = @import("std");
const payload = @import("payload.zig");
const cmpIntFloat = @import("value.zig").cmpIntFloat;
const collection = @import("collection.zig");
const scroll = @import("scroll.zig");
const hnsw = @import("../index/hnsw.zig");

const Collection = collection.Collection;

pub const Direction = enum { asc, desc };
pub const Value = payload.OrderValue;
pub const Kind = payload.OrderKind;

pub const Row = struct { value: Value, off: u32 };

pub const Order = struct {
    first: []const u8,
    steps: []const payload.PathStep,
    dir: Direction = .asc,
    /// `start_from`: rows from this value on, inclusive, in `dir`.
    start: ?Value = null,
};

/// Qdrant's `OrderValue` order: exact between an integer and a double
/// (`num_cmp`), and NaN above every value (`OrderedFloat`).
pub fn cmp(a: Value, b: Value) std.math.Order {
    return switch (a) {
        .int => |x| switch (b) {
            .int => |y| std.math.order(x, y),
            .float => |y| cmpIntFloat(x, y),
        },
        .float => |x| switch (b) {
            .int => |y| cmpIntFloat(y, x).invert(),
            .float => |y| payload.orderedCmp(x, y),
        },
    };
}

/// Whether `v` is at or past the order's start.
fn fromStart(order: *const Order, v: Value) bool {
    const s = order.start orelse return true;
    const o = cmp(v, s);
    return if (order.dir == .asc) o != .lt else o != .gt;
}

fn keyValue(comptime K: type, k: K) Value {
    return if (K == f64) .{ .float = k } else .{ .int = k };
}

/// `a` comes before `b`: by value, then by point id, both in the direction.
fn before(coll: *const Collection, dir: Direction, a: Row, b: Row) bool {
    const o = cmp(a.value, b.value);
    if (o != .eq) return if (dir == .asc) o == .lt else o == .gt;
    if (a.off == b.off) return false;
    const ea = coll.id_space.external(a.off);
    const eb = coll.id_space.external(b.off);
    return if (dir == .asc) scroll.idLess(ea, eb) else scroll.idLess(eb, ea);
}

const SortCtx = struct {
    coll: *const Collection,
    dir: Direction,
    fn lt(self: SortCtx, a: Row, b: Row) bool {
        return before(self.coll, self.dir, a, b);
    }
};

/// Sort `rows` and drop repeats of a row (one point's equal values, or an
/// entry left stale by an overwrite to the same value), in place.
fn sortDistinct(coll: *const Collection, dir: Direction, rows: []Row) []Row {
    std.sort.pdq(Row, rows, SortCtx{ .coll = coll, .dir = dir }, SortCtx.lt);
    var n: usize = 0;
    for (rows) |r| {
        if (n > 0 and rows[n - 1].off == r.off and cmp(rows[n - 1].value, r.value) == .eq) continue;
        rows[n] = r;
        n += 1;
    }
    return rows[0..n];
}

pub const Scratch = struct {
    rows: std.ArrayList(Row) = .empty,
    run: std.ArrayList(Row) = .empty,
    tail_f: std.ArrayList(payload.FloatEntry) = .empty,
    tail_m: std.ArrayList(payload.MicrosEntry) = .empty,

    pub fn deinit(self: *Scratch, alloc: std.mem.Allocator) void {
        self.rows.deinit(alloc);
        self.run.deinit(alloc);
        self.tail_f.deinit(alloc);
        self.tail_m.deinit(alloc);
    }

    pub fn reset(self: *Scratch) void {
        self.rows.clearRetainingCapacity();
    }
};

/// Gathers a point's values: every one when `key` is null, else those whose
/// index key is `key`. Only values at or past the start.
const Gather = struct {
    alloc: std.mem.Allocator,
    out: *std.ArrayList(Row),
    order: *const Order,
    off: u32,
    key: ?payload.OrderKey = null,
    err: bool = false,

    pub fn value(self: *Gather, v: Value, k: payload.OrderKey) void {
        if (self.key) |want| {
            const same = switch (want) {
                .float => |x| k == .float and k.float == x,
                .micros => |x| k == .micros and k.micros == x,
            };
            if (!same) return;
        }
        if (!fromStart(self.order, v)) return;
        self.out.append(self.alloc, .{ .value = v, .off = self.off }) catch {
            self.err = true;
        };
    }
};

fn live(coll: *const Collection, filter: ?hnsw.Index.Filter, off: u32, bound: usize) bool {
    return off < bound and coll.admitted(filter, off);
}

/// The pre-filter plan, a point at a time: add `off`'s rows when it is live
/// and admitted. `finish` then orders them.
pub fn collect(coll: *const Collection, s: *Scratch, alloc: std.mem.Allocator, order: *const Order, kind: Kind, filter: ?hnsw.Index.Filter, off: u32) error{OutOfMemory}!void {
    if (!live(coll, filter, off, coll.id_space.count())) return;
    var g = Gather{ .alloc = alloc, .out = &s.rows, .order = order, .off = off };
    payload.forEachOrderValue(coll.payload.get(off), order.first, order.steps, kind, &g);
    if (g.err) return error.OutOfMemory;
}

/// Whether `off` has the value `held` in the field `order` reads.
pub fn holds(coll: *const Collection, order: *const Order, kind: Kind, off: u32, held: Value) bool {
    const Find = struct {
        want: Value,
        found: bool = false,

        pub fn value(self: *@This(), v: Value, _: payload.OrderKey) void {
            if (std.meta.eql(v, self.want)) self.found = true;
        }
    };
    var find = Find{ .want = held };
    payload.forEachOrderValue(coll.payload.get(off), order.first, order.steps, kind, &find);
    return find.found;
}

/// The first `limit` of the rows `collect` gathered, in order.
pub fn finish(coll: *const Collection, s: *Scratch, order: *const Order, limit: usize) []const Row {
    const rows = sortDistinct(coll, order.dir, s.rows.items);
    return rows[0..@min(rows.len, limit)];
}

pub const Error = error{ NoIndex, OutOfMemory };

/// The streaming plan: the first `limit` rows of the live points `filter`
/// admits (every live point when null), read from the index in order. A
/// long unsorted tail is merged afterwards, so the next order streams
/// without sorting it (`payload.Store.settleOrder`).
pub fn byIndex(coll: *Collection, s: *Scratch, alloc: std.mem.Allocator, order: *const Order, filter: ?hnsw.Index.Filter, limit: usize) Error![]const Row {
    s.reset();
    var st = Stream{ .coll = coll, .s = s, .alloc = alloc, .order = order, .filter = filter, .limit = limit, .bound = coll.id_space.count() };
    if (!coll.payload.orderEntries(order.first, order.steps, &st)) return error.NoIndex;
    if (st.tail_len >= payload.order_settle_min) coll.payload.settleOrder(coll.alloc, order.first, order.steps);
    if (st.unordered) {
        for (0..st.bound) |off| try collect(coll, s, alloc, order, st.kind, filter, @intCast(off));
        return finish(coll, s, order, limit);
    }
    if (st.err) return error.OutOfMemory;
    return s.rows.items;
}

const Stream = struct {
    coll: *const Collection,
    s: *Scratch,
    alloc: std.mem.Allocator,
    order: *const Order,
    filter: ?hnsw.Index.Filter,
    limit: usize,
    bound: usize,
    kind: Kind = .integer,
    tail_len: usize = 0,
    err: bool = false,
    unordered: bool = false,

    pub fn entries(self: *Stream, kind: Kind, e: payload.OrderEntries) void {
        self.kind = kind;
        self.tail_len = switch (e) {
            .float => |f| f.tail.len,
            .micros => |m| m.tail.len,
            .unordered => 0,
        };
        switch (e) {
            .float => |f| self.walk(f64, payload.FloatEntry, f.sorted, f.tail, &self.s.tail_f),
            .micros => |m| self.walk(i64, payload.MicrosEntry, m.sorted, m.tail, &self.s.tail_m),
            .unordered => self.unordered = true,
        }
    }

    fn walk(self: *Stream, comptime K: type, comptime E: type, sorted: []const E, tail: []const E, tl: *std.ArrayList(E)) void {
        // An integer field's keys are its values rounded to f64, so a start
        // past 2^53 is rounded alike before it bounds them: compared exactly,
        // it cut the keys rounded below it. `Gather` rechecks each value.
        var bounds = self.order.*;
        if (K == f64) if (bounds.start) |s| switch (s) {
            .int => |x| bounds.start = .{ .float = @floatFromInt(x) },
            .float => {},
        };
        const Cmp = struct {
            fn lt(_: void, a: E, b: E) bool {
                return a.v < b.v;
            }
            fn beforeStart(order: *const Order, e: E) bool {
                return !fromStart(order, keyValue(K, e.v)) and order.dir == .asc;
            }
            fn notPastStart(order: *const Order, e: E) bool {
                return fromStart(order, keyValue(K, e.v)) or order.dir == .asc;
            }
        };
        // The tail's entries from the start on, sorted as the rest.
        tl.clearRetainingCapacity();
        for (tail) |e| {
            if (!fromStart(&bounds, keyValue(K, e.v))) continue;
            tl.append(self.alloc, e) catch {
                self.err = true;
                return;
            };
        }
        std.sort.pdq(E, tl.items, {}, Cmp.lt);
        // The sorted part's entries from the start on: a suffix ascending, a
        // prefix descending, since keys only grow.
        const lo = std.sort.partitionPoint(E, sorted, @as(*const Order, &bounds), Cmp.beforeStart);
        const hi = std.sort.partitionPoint(E, sorted, @as(*const Order, &bounds), Cmp.notPastStart);
        const span = sorted[lo..hi];
        const t = tl.items;
        if (self.order.dir == .asc) {
            var i: usize = 0;
            var j: usize = 0;
            while (self.s.rows.items.len < self.limit and (i < span.len or j < t.len)) {
                const k = if (j == t.len or (i < span.len and span[i].v <= t[j].v)) span[i].v else t[j].v;
                const from_i = i;
                const from_j = j;
                while (i < span.len and span[i].v == k) i += 1;
                while (j < t.len and t[j].v == k) j += 1;
                if (!self.run(K, E, k, span[from_i..i], t[from_j..j])) return;
            }
        } else {
            var i: usize = span.len;
            var j: usize = t.len;
            while (self.s.rows.items.len < self.limit and (i > 0 or j > 0)) {
                const k = if (j == 0 or (i > 0 and span[i - 1].v >= t[j - 1].v)) span[i - 1].v else t[j - 1].v;
                const to_i = i;
                const to_j = j;
                while (i > 0 and span[i - 1].v == k) i -= 1;
                while (j > 0 and t[j - 1].v == k) j -= 1;
                if (!self.run(K, E, k, span[i..to_i], t[j..to_j])) return;
            }
        }
    }

    /// One run of entries under key `k`: each point checked live, admitted
    /// and still holding a value under `k`, then its rows in order. False on
    /// a failed allocation.
    fn run(self: *Stream, comptime K: type, comptime E: type, k: K, a: []const E, b: []const E) bool {
        const out = &self.s.run;
        out.clearRetainingCapacity();
        const key: payload.OrderKey = if (K == f64) .{ .float = k } else .{ .micros = k };
        inline for (.{ a, b }) |part| {
            for (part) |e| {
                if (!live(self.coll, self.filter, e.off, self.bound)) continue;
                var g = Gather{ .alloc = self.alloc, .out = out, .order = self.order, .off = e.off, .key = key };
                payload.forEachOrderValue(self.coll.payload.get(e.off), self.order.first, self.order.steps, self.kind, &g);
                if (g.err) {
                    self.err = true;
                    return false;
                }
            }
        }
        const rows = sortDistinct(self.coll, self.order.dir, out.items);
        const room = self.limit - self.s.rows.items.len;
        self.s.rows.appendSlice(self.alloc, rows[0..@min(room, rows.len)]) catch {
            self.err = true;
            return false;
        };
        return true;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const test_values = @import("payload_testing.zig");
const TestValue = test_values.TestValue;

fn put(c: *Collection, id: u64, v: TestValue) !void {
    var buf: [256]u8 = undefined;
    var vec = [_]f32{ 1, 0, 0, 0 };
    _ = try c.upsertWithPayload(.{ .num = id }, &vec, try test_values.oneEntry(&buf, "k", v), 3);
}

/// Both plans' rows, which must agree, as `(id, value)` pairs.
fn both(c: *Collection, s: *Scratch, order: *const Order, kind: Kind, filter: ?hnsw.Index.Filter, limit: usize, out: [][2]f64) ![][2]f64 {
    const streamed = try byIndex(c, s, testing.allocator, order, filter, limit);
    const n = streamed.len;
    for (streamed, out[0..n]) |r, *o| o.* = .{ @floatFromInt(c.id_space.external(r.off).num), switch (r.value) {
        .int => |x| @floatFromInt(x),
        .float => |x| x,
    } };
    s.reset();
    for (0..c.id_space.count()) |off| try collect(c, s, testing.allocator, order, kind, filter, @intCast(off));
    const gathered = finish(c, s, order, limit);
    try testing.expectEqual(n, gathered.len);
    for (gathered, out[0..n]) |r, o| {
        try testing.expectEqual(o[0], @as(f64, @floatFromInt(c.id_space.external(r.off).num)));
        try testing.expectEqual(o[1], switch (r.value) {
            .int => |x| @as(f64, @floatFromInt(x)),
            .float => |x| x,
        });
    }
    return out[0..n];
}

fn expectRows(got: []const [2]f64, want: []const [2]f64) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expectEqual(w[0], g[0]);
        try testing.expectEqual(w[1], g[1]);
    }
}

test "order: an integer field ascending and descending, a row per value, ties by id" {
    var c = try collection.makeCollection(4, .dot, 64);
    defer c.deinit();
    try put(&c, 10, .{ .i = 5 });
    try put(&c, 11, .{ .list = &.{ .{ .i = 1 }, .{ .i = 9 }, .{ .i = 1 } } });
    try put(&c, 12, .{ .i = 5 });
    try put(&c, 13, .{ .dbl = 2.5 }); // an integer index skips fractions
    try put(&c, 14, .{ .s = "7" });
    try c.createPayloadIndex("k", .integer);
    try put(&c, 15, .{ .i = 3 }); // in the tail
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    var buf: [16][2]f64 = undefined;

    var asc = Order{ .first = "k", .steps = &.{} };
    try expectRows(try both(&c, &s, &asc, .integer, null, 10, &buf), &.{ .{ 11, 1 }, .{ 15, 3 }, .{ 10, 5 }, .{ 12, 5 }, .{ 11, 9 } });
    var desc = Order{ .first = "k", .steps = &.{}, .dir = .desc };
    try expectRows(try both(&c, &s, &desc, .integer, null, 3, &buf), &.{ .{ 11, 9 }, .{ 12, 5 }, .{ 10, 5 } });
    // From 4.5 on, and from 5 down.
    var from = Order{ .first = "k", .steps = &.{}, .start = .{ .float = 4.5 } };
    try expectRows(try both(&c, &s, &from, .integer, null, 10, &buf), &.{ .{ 10, 5 }, .{ 12, 5 }, .{ 11, 9 } });
    var down = Order{ .first = "k", .steps = &.{}, .dir = .desc, .start = .{ .int = 5 } };
    try expectRows(try both(&c, &s, &down, .integer, null, 10, &buf), &.{ .{ 12, 5 }, .{ 10, 5 }, .{ 15, 3 }, .{ 11, 1 } });
}

test "order: a start past 2^53 keeps the rows whose keys round below it" {
    var c = try collection.makeCollection(4, .dot, 64);
    defer c.deinit();
    const base: i64 = 1 << 60;
    try put(&c, 1, .{ .i = base + 1 });
    try put(&c, 2, .{ .i = base + 2 });
    try c.createPayloadIndex("k", .integer);
    try put(&c, 3, .{ .i = base + 3 }); // in the tail
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    var buf: [4][2]f64 = undefined;
    for ([_]Direction{ .asc, .desc }, [_][2]f64{ .{ 2, 3 }, .{ 2, 1 } }) |dir, ids| {
        const order = Order{ .first = "k", .steps = &.{}, .dir = dir, .start = .{ .int = base + 2 } };
        const rows = try both(&c, &s, &order, .integer, null, 4, &buf);
        try testing.expectEqual(2, rows.len);
        for (ids, rows) |id, row| try testing.expectEqual(id, row[0]);
    }
}

test "order: an overwrite's stale entry and a deleted point give no row, a filter is honoured" {
    var c = try collection.makeCollection(4, .dot, 64);
    defer c.deinit();
    for (0..8) |i| try put(&c, i, .{ .i = @intCast(i) });
    try c.createPayloadIndex("k", .integer);
    try put(&c, 2, .{ .i = 100 }); // 2's entry under 2 goes stale
    try put(&c, 3, .{ .i = 3 }); // the same value again: two entries, one row
    _ = c.delete(.{ .num = 4 });
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    var buf: [16][2]f64 = undefined;
    var asc = Order{ .first = "k", .steps = &.{} };
    // What a scroll asks again before it answers a row it chose earlier.
    try testing.expect(!holds(&c, &asc, .integer, 2, .{ .int = 2 }));
    try testing.expect(holds(&c, &asc, .integer, 2, .{ .int = 100 }));
    try expectRows(try both(&c, &s, &asc, .integer, null, 10, &buf), &.{ .{ 0, 0 }, .{ 1, 1 }, .{ 3, 3 }, .{ 5, 5 }, .{ 6, 6 }, .{ 7, 7 }, .{ 2, 100 } });
    const Odd = struct {
        fn pred(_: *const anyopaque, off: u32) bool {
            return off % 2 == 1;
        }
    };
    const odd = hnsw.Index.Filter{ .pred = Odd.pred, .ctx = undefined };
    try expectRows(try both(&c, &s, &asc, .integer, odd, 2, &buf), &.{ .{ 1, 1 }, .{ 3, 3 } });
}

test "order: a float field takes integers too, a datetime field reports microseconds" {
    var c = try collection.makeCollection(4, .dot, 64);
    defer c.deinit();
    try put(&c, 1, .{ .dbl = 1.5 });
    try put(&c, 2, .{ .i = 1 });
    try put(&c, 3, .{ .dbl = -0.5 });
    try c.createPayloadIndex("k", .float);
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    var buf: [16][2]f64 = undefined;
    var asc = Order{ .first = "k", .steps = &.{} };
    try expectRows(try both(&c, &s, &asc, .float, null, 10, &buf), &.{ .{ 3, -0.5 }, .{ 2, 1 }, .{ 1, 1.5 } });
    const rows = try byIndex(&c, &s, testing.allocator, &asc, null, 10);
    try testing.expect(rows[1].value == .float);

    var d = try collection.makeCollection(4, .dot, 64);
    defer d.deinit();
    try put(&d, 1, .{ .s = "2024-01-01T00:00:01Z" });
    try put(&d, 2, .{ .s = "1970-01-01T00:00:00.000002Z" });
    try put(&d, 3, .{ .s = "not a date" });
    try d.createPayloadIndex("k", .datetime);
    var dsc = Order{ .first = "k", .steps = &.{}, .dir = .desc };
    try expectRows(try both(&d, &s, &dsc, .datetime, null, 10, &buf), &.{ .{ 1, 1704067201000000 }, .{ 2, 2 } });
    var no = Order{ .first = "other", .steps = &.{} };
    try testing.expectError(error.NoIndex, byIndex(&d, &s, testing.allocator, &no, null, 10));
}

test "order: a long tail is merged by the order that reads it, and answers the same" {
    var c = try collection.makeCollection(4, .dot, 256);
    defer c.deinit();
    for (0..200) |i| try put(&c, i, .{ .i = @intCast((i * 37) % 50) });
    try c.createPayloadIndex("k", .integer);
    const tail = &c.payload.fields.items[0].index.integer.sorted.tail;
    try testing.expectEqual(@as(usize, 200), tail.items.len);
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    var buf: [16][2]f64 = undefined;
    var first: [16][2]f64 = @splat(.{ 0, 0 });
    var desc = Order{ .first = "k", .steps = &.{}, .dir = .desc };
    @memcpy(first[0..8], try both(&c, &s, &desc, .integer, null, 8, &buf));
    try testing.expectEqual(@as(usize, 0), tail.items.len);
    try expectRows(try both(&c, &s, &desc, .integer, null, 8, &buf), first[0..8]);
    // A short tail is left to the next write's merge.
    for (200..210) |i| try put(&c, i, .{ .i = 49 });
    _ = try byIndex(&c, &s, testing.allocator, &desc, null, 3);
    try testing.expectEqual(@as(usize, 10), tail.items.len);
}

test "order: an integer and a double compare exactly, NaN above all" {
    try testing.expectEqual(std.math.Order.lt, cmp(.{ .int = 2 }, .{ .float = 2.5 }));
    try testing.expectEqual(std.math.Order.eq, cmp(.{ .int = 2 }, .{ .float = 2.0 }));
    try testing.expectEqual(std.math.Order.gt, cmp(.{ .int = -2 }, .{ .float = -2.5 }));
    try testing.expectEqual(std.math.Order.lt, cmp(.{ .int = std.math.maxInt(i64) }, .{ .float = 0x1p63 }));
    try testing.expectEqual(std.math.Order.gt, cmp(.{ .float = std.math.nan(f64) }, .{ .int = std.math.maxInt(i64) }));
    try testing.expectEqual(std.math.Order.eq, cmp(.{ .float = std.math.nan(f64) }, .{ .float = std.math.nan(f64) }));
    try testing.expectEqual(std.math.Order.gt, cmp(.{ .int = 9007199254740993 }, .{ .float = 9007199254740992.0 }));
}

test "order: a leap second goes by its microsecond count, streamed or gathered" {
    var c = try collection.makeCollection(4, .dot, 16);
    defer c.deinit();
    try c.createPayloadIndex("k", .datetime);
    try put(&c, 1, .{ .s = "2016-12-31T23:59:60.5Z" });
    try put(&c, 2, .{ .s = "2017-01-01T00:00:00.2Z" });
    try put(&c, 3, .{ .s = "2016-12-31T23:59:59Z" });
    var s = Scratch{};
    defer s.deinit(testing.allocator);
    var buf: [16][2]f64 = undefined;
    var asc = Order{ .first = "k", .steps = &.{} };
    const rows = try both(&c, &s, &asc, .datetime, null, 10, &buf);
    try testing.expectEqual(3, rows.len);
    for (rows, [_]f64{ 3, 2, 1 }) |r, id| try testing.expectEqual(id, r[0]);
}
