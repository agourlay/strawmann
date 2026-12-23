const std = @import("std");
const select = @import("payload_select.zig").select;
const postingLen = @import("payload_select.zig").postingLen;
const value_mod = @import("value.zig");
const DatetimeRange = value_mod.DatetimeRange;
const Instant = value_mod.Instant;
const Range = value_mod.Range;
const parseDatetime = value_mod.parseDatetime;
const subject = @import("field_index.zig");
const Kind = subject.Kind;
const FloatIndex = subject.FloatIndex;
const FloatEntry = subject.FloatEntry;
const microsKey = subject.microsKey;
const MicrosRange = subject.MicrosRange;
const microsRange = subject.microsRange;
const SortedIndex = subject.SortedIndex;
const Field = subject.Field;

const filter_mod = @import("filter.zig");
const FlatFilter = filter_mod.FlatFilter;
const Match = filter_mod.Match;
const pt = @import("payload_testing.zig");
const Num = pt.Num;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const Vb = pt.Vb;
const checkSelect = pt.checkSelect;
const entryBytes = pt.entryBytes;
const mapBytes = pt.mapBytes;
const new_year = pt.new_year;
const numEntry = pt.numEntry;
const pathShapes = pt.pathShapes;
const rangeFilter = pt.rangeFilter;
const testing = std.testing;
const value_double = value_mod.value_double;
const value_integer = value_mod.value_integer;
const value_string = value_mod.value_string;

test "an indexed integer range skips fractions and accepts whole doubles while a float range keeps both" {
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "n", .integer, 0);
    var e: [64]u8 = undefined;
    var m: [128]u8 = undefined;
    // Compare the postings with the same bound predicate used for rewrites.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "n", value_double, 2.5)}), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e, "n", value_integer, 2)}), 3);
    var bits: [1]u64 = undefined;
    try store.set(testing.allocator, 2, mapBytes(&m, &.{entryBytes(&e, "n", value_double, 3.0)}), 3);
    var f = rangeFilter("n", Range.fromBounds(null, null, 2, null));
    store.bindFlat(&f);
    try testing.expectEqual(2, select(&store, &f, &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b110), bits[0]);
    try testing.expect(!store.matches(0, &f));
    try testing.expect(store.matches(2, &f));
    try testing.expect(store.matches(1, &f));
    // A float field answers it, and ingests both.
    try store.createIndex(testing.allocator, "f", .float, 2);
    try store.set(testing.allocator, 2, mapBytes(&m, &.{entryBytes(&e, "f", value_double, 2.5)}), 3);
    try store.set(testing.allocator, 3, mapBytes(&m, &.{entryBytes(&e, "f", value_integer, 2)}), 3);
    const g = rangeFilter("f", Range.fromBounds(null, null, 2, null));
    try testing.expectEqual(@as(usize, 2), select(&store, &g, &bits, 4).?.count);
    try testing.expectEqual(@as(u64, 0b1100), bits[0]);
    // A match on a float field, or a match-or-range condition, reads no
    // entries either.
    var k = FlatFilter{};
    try k.add(.must, .{ .key = "f", .match = .{ .integer = 2 } });
    try testing.expect(select(&store, &k, &bits, 4) == null);
    var mr = FlatFilter{};
    try mr.add(.must, .{ .key = "f", .match = .{ .integer = 2 }, .or_match = .{ .range = Range{} } });
    try testing.expect(select(&store, &mr, &bits, 4) == null);
    try testing.expectEqual(Kind.float, store.field("f").?.kind());
    try testing.expectEqual(@as(u32, 3), Kind.float.schemaType());
    try testing.expectEqual(Kind.float, Kind.fromFieldType(2).?);
}

test "an integer field answers a range from its sorted values, as the blobs do" {
    const n = 3000;
    var store = try Store.init(testing.allocator, n);
    defer store.deinit(testing.allocator);
    var prng = std.Random.DefaultPrng.init(0x1a7e);
    const rnd = prng.random();
    var e: [64]u8 = undefined;
    var m: [128]u8 = undefined;
    // Half the points before the index (the backfill), half after; some
    // overwritten, so stale entries exist and are verified away.
    for (0..n) |i| {
        if (i == n / 2) try store.createIndex(testing.allocator, "n", .integer, i);
        const v: i64 = rnd.intRangeLessThan(i64, -50, 150);
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "n", value_integer, v)}), 3);
    }
    for (0..200) |_| {
        const i = rnd.uintLessThan(u32, n);
        const v: i64 = rnd.intRangeLessThan(i64, -50, 150);
        try store.set(testing.allocator, i, mapBytes(&m, &.{entryBytes(&e, "n", value_integer, v)}), 3);
    }
    var bits: [(n + 63) / 64]u64 = undefined;
    for (0..50) |_| {
        const lo: f64 = @floatFromInt(rnd.intRangeLessThan(i64, -60, 160));
        const r = if (rnd.boolean())
            Range.fromBounds(null, null, lo, null)
        else
            Range.fromBounds(lo + 20.5, lo, null, null);
        const f = rangeFilter("n", r);
        const sel = select(&store, &f, &bits, n).?;
        var want: usize = 0;
        for (0..n) |i| {
            const in = store.matches(@intCast(i), &f);
            if (in) want += 1;
            try testing.expectEqual(in, bits[i / 64] & (@as(u64, 1) << @intCast(i % 64)) != 0);
        }
        try testing.expectEqual(want, sel.count);
    }
}

/// The float index against two references: a scan of the blobs (what an
/// unindexed filter answers) and a model of each point's current values.
const FloatModel = struct {
    const n = 6000;
    /// Up to three values per point, `lens` of them in use.
    vals: [][3]f64,
    lens: []u8,
    /// Every non-NaN value the index was given, stale ones included.
    entries: std.ArrayList(FloatEntry) = .empty,
    store: Store,
    indexed: bool = false,
    rnd: std.Random,

    fn init(rnd: std.Random) !FloatModel {
        const vals = try testing.allocator.alloc([3]f64, n);
        errdefer testing.allocator.free(vals);
        const lens = try testing.allocator.alloc(u8, n);
        errdefer testing.allocator.free(lens);
        @memset(lens, 0);
        return .{ .vals = vals, .lens = lens, .store = try Store.init(testing.allocator, n), .rnd = rnd };
    }

    fn deinit(self: *FloatModel) void {
        testing.allocator.free(self.vals);
        testing.allocator.free(self.lens);
        self.entries.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
    }

    /// A value from a small domain, so ties, integer/double equality, the
    /// bounds' edges, `-0.0` and NaN all occur.
    fn value(self: *FloatModel) Num {
        const base: i64 = self.rnd.intRangeAtMost(i64, -40, 40);
        return switch (self.rnd.uintLessThan(u8, 10)) {
            0...4 => .{ .int = base },
            5...7 => .{ .dbl = @as(f64, @floatFromInt(base)) + 0.5 },
            8 => .{ .dbl = @floatFromInt(base) },
            else => .{ .dbl = if (base == 0) std.math.nan(f64) else -0.0 },
        };
    }

    fn write(self: *FloatModel, off: u32) !void {
        var nums: [3]Num = undefined;
        const count = self.rnd.uintLessThan(u8, 4);
        var e1: [128]u8 = undefined;
        var e2: [64]u8 = undefined;
        var m: [256]u8 = undefined;
        if (count == 0) {
            // A cleared payload, or one without the field.
            if (self.rnd.boolean()) {
                try self.store.set(testing.allocator, off, &.{}, 3);
            } else {
                try self.store.set(testing.allocator, off, mapBytes(&m, &.{entryBytes(&e2, "s", value_string, "z")}), 3);
            }
            self.lens[off] = 0;
            return;
        }
        for (nums[0..count], 0..) |*x, i| {
            x.* = self.value();
            self.vals[off][i] = switch (x.*) {
                .int => |v| @floatFromInt(v),
                .dbl => |v| v,
            };
            if (self.indexed and !std.math.isNan(self.vals[off][i])) {
                try self.entries.append(testing.allocator, .{ .v = self.vals[off][i], .off = off });
            }
        }
        self.lens[off] = count;
        const as_list = count > 1 or self.rnd.boolean();
        const entry = numEntry(&e1, "x", nums[0..count], as_list);
        try self.store.set(testing.allocator, off, mapBytes(&m, &.{ entryBytes(&e2, "s", value_string, "z"), entry }), 3);
    }

    fn createIndex(self: *FloatModel, written: u32) !void {
        try self.store.createIndex(testing.allocator, "x", .float, written);
        self.indexed = true;
        for (0..written) |off| {
            for (self.vals[off][0..self.lens[off]]) |v| {
                if (!std.math.isNan(v)) try self.entries.append(testing.allocator, .{ .v = v, .off = @intCast(off) });
            }
        }
    }

    pub fn modelMatches(self: *const FloatModel, off: usize, r: Range) bool {
        for (self.vals[off][0..self.lens[off]]) |v| if (r.contains(v)) return true;
        return false;
    }

    fn randomRange(self: *FloatModel) Range {
        var b: [4]?f64 = .{ null, null, null, null };
        for (&b) |*x| {
            if (self.rnd.uintLessThan(u8, 3) == 0) {
                const base: f64 = @floatFromInt(self.rnd.intRangeAtMost(i64, -45, 45));
                x.* = if (self.rnd.boolean()) base else base + 0.5;
            }
        }
        if (self.rnd.uintLessThan(u8, 50) == 0) b[self.rnd.uintLessThan(usize, 4)] = std.math.nan(f64);
        return Range.fromBounds(b[0], b[1], b[2], b[3]);
    }

    fn check(self: *FloatModel, written: u32, queries: usize) !void {
        var bits: [(n + 63) / 64]u64 = undefined;
        const field = self.store.field("x").?;
        const middle = Range.fromBounds(null, null, -10, 10);
        for (0..queries) |q| {
            const r = self.randomRange();
            const bound: usize = if (q % 4 == 0) self.rnd.uintAtMost(usize, written) else written;
            // The planner's count is the index's entries in range.
            var want_entries: usize = 0;
            for (self.entries.items) |e| {
                if (r.contains(e.v)) want_entries += 1;
            }
            try testing.expectEqual(want_entries, postingLen(field, .{ .key = "", .match = .{ .range = r } }).?);
            try checkSelect(self, "x", .{ .range = r }, .{ .range = middle }, r, middle, &bits, bound);
        }
    }
};

test "the float index counts and selects what a blob scan admits, across merges, overwrites and clears" {
    var prng = std.Random.DefaultPrng.init(0xf10a7);
    var model = try FloatModel.init(prng.random());
    defer model.deinit();
    const n = FloatModel.n;
    // A backfilled first part, then appends: past `tail_max` entries, so
    // the tail has been merged at least once and holds the latest writes.
    for (0..1000) |off| try model.write(@intCast(off));
    try model.createIndex(1000);
    for (1000..n) |off| try model.write(@intCast(off));
    const fi = &model.store.field("x").?.index.float;
    try testing.expect(fi.sorted.items.len >= FloatIndex.tail_max);
    try testing.expect(fi.tail.items.len > 0);
    try testing.expect(std.sort.isSorted(FloatEntry, fi.sorted.items, {}, FloatEntry.lessThan));
    try testing.expect(model.store.exact_postings.load(.acquire));
    try model.check(n, 150);
    // Overwrites and clears leave stale entries the verification drops.
    for (0..1500) |_| try model.write(model.rnd.uintLessThan(u32, n));
    try testing.expect(!model.store.exact_postings.load(.acquire));
    try testing.expect(std.sort.isSorted(FloatEntry, fi.sorted.items, {}, FloatEntry.lessThan));
    try model.check(n, 150);
}

test "an index on a nested path holds what a condition on that path reads, and answers only that path" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 64);
    defer store.deinit(testing.allocator);
    const shapes = pathShapes(v);
    for (shapes[0..7], 0..) |p, i| try store.set(testing.allocator, @intCast(i), p, 3);
    try store.createIndex(testing.allocator, "a[].b", .keyword, 7);
    try store.createIndex(testing.allocator, "a[].b[]", .float, 7);
    try store.createIndex(testing.allocator, "\"a\".b", .integer, 7);
    for (shapes[7..], 7..) |p, i| try store.set(testing.allocator, @intCast(i), p, 3);
    // The same path however spelled is one field.
    try store.createIndex(testing.allocator, "\"a\"[].\"b\"", .keyword, 14);
    try testing.expectError(error.InvalidPath, store.createIndex(testing.allocator, "a b", .keyword, 14));
    try testing.expectEqual(@as(usize, 3), store.fields.items.len);
    try testing.expectEqual(Kind.keyword, store.field("a[].\"b\"").?.kind());
    try testing.expect(store.field("a b") == null);

    var bits: [1]u64 = undefined;
    const Sel = struct { path: []const u8, match: Match, indexed: bool };
    const sels = [_]Sel{
        .{ .path = "a[].b", .match = .{ .keyword = "y" }, .indexed = true },
        .{ .path = "a[].b", .match = .{ .keyword = "x" }, .indexed = true },
        .{ .path = "a.b", .match = .{ .keyword = "x" }, .indexed = false },
        .{ .path = "a[]", .match = .{ .keyword = "x" }, .indexed = false },
        .{ .path = "a[].b[]", .match = .{ .range = Range.fromBounds(null, null, 1, null) }, .indexed = true },
        .{ .path = "a.b", .match = .{ .integer = 1 }, .indexed = true },
    };
    for (sels) |s| {
        for (0..2) |pass| {
            var f = FlatFilter{};
            try f.addPath(.must, .{ .key = s.path, .match = s.match });
            // The second pass verifies every entry, the first trusts them.
            if (pass == 1) try f.addPath(.must_not, .{ .key = "o", .match = .{ .integer = 2 } });
            const sel = select(&store, &f, &bits, 14);
            try testing.expectEqual(s.indexed, sel != null);
            if (sel == null) continue;
            var want: u64 = 0;
            for (0..14) |off| {
                if (store.matches(@intCast(off), &f)) want |= @as(u64, 1) << @intCast(off);
            }
            try testing.expectEqual(want, bits[0]);
            try testing.expectEqual(@as(usize, @popCount(want)), sel.?.count);
        }
    }
    try testing.expect(store.exact_postings.load(.acquire));
    // `a[].b[]` reaches the elements of a list under `b` only: 6's `[]`.
    try testing.expectEqual(@as(usize, 0), store.field("a[].b[]").?.points);
}

/// The datetime index against a scan of the blobs and a model of each
/// point's current instants, as `FloatModel` checks the float index.
const DatetimeModel = struct {
    const n = 6000;
    const DtItem = SortedIndex(i64, MicrosRange).Item;
    vals: [][3]Instant,
    lens: []u8,
    /// Every instant the index was given, stale ones included.
    entries: std.ArrayList(DtItem) = .empty,
    store: Store,
    indexed: bool = false,
    /// Whether writes may hold leap seconds.
    leap: bool = false,
    rnd: std.Random,
    arena: std.heap.ArenaAllocator,

    fn init(rnd: std.Random) !DatetimeModel {
        const vals = try testing.allocator.alloc([3]Instant, n);
        errdefer testing.allocator.free(vals);
        const lens = try testing.allocator.alloc(u8, n);
        errdefer testing.allocator.free(lens);
        @memset(lens, 0);
        return .{
            .vals = vals,
            .lens = lens,
            .store = try Store.init(testing.allocator, n),
            .rnd = rnd,
            .arena = std.heap.ArenaAllocator.init(testing.allocator),
        };
    }

    fn deinit(self: *DatetimeModel) void {
        testing.allocator.free(self.vals);
        testing.allocator.free(self.lens);
        self.entries.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.arena.deinit();
    }

    /// An instant in a three-minute window, so ties and the bounds' edges
    /// occur, written in one of the forms `parseDatetime` takes.
    fn datetimeString(self: *DatetimeModel) []const u8 {
        const a = self.arena.allocator();
        const minute = self.rnd.uintLessThan(u32, 3);
        var second = self.rnd.uintLessThan(u32, 60);
        if (self.leap and self.rnd.uintLessThan(u8, 10) == 0) second = 60;
        const micros: u32 = switch (self.rnd.uintLessThan(u8, 4)) {
            0 => 0,
            1 => 500_000,
            2 => 999_999,
            else => self.rnd.uintLessThan(u32, 1_000_000),
        };
        return switch (self.rnd.uintLessThan(u8, 3)) {
            0 => std.fmt.allocPrint(a, "2024-01-01T00:{d:0>2}:{d:0>2}.{d:0>6}Z", .{ minute, second, micros }),
            1 => std.fmt.allocPrint(a, "2024-01-01T01:{d:0>2}:{d:0>2}.{d:0>6}+01:00", .{ minute, second, micros }),
            else => std.fmt.allocPrint(a, "2024-01-01 00:{d:0>2}:{d:0>2}.{d:0>6}", .{ minute, second, micros }),
        } catch @panic("oom");
    }

    fn write(self: *DatetimeModel, off: u32) !void {
        const v = Vb{ .a = self.arena.allocator() };
        const count = self.rnd.uintLessThan(u8, 4);
        if (count == 0) {
            // A cleared payload, or one without the field.
            if (self.rnd.boolean()) {
                try self.store.set(testing.allocator, off, &.{}, 3);
            } else {
                try self.store.set(testing.allocator, off, v.payload(&.{.{ "s", v.str("z") }}), 3);
            }
            self.lens[off] = 0;
            return;
        }
        var elems: [4][]const u8 = undefined;
        for (0..count) |i| {
            const s = self.datetimeString();
            const at = parseDatetime(s).?;
            self.vals[off][i] = at;
            if (self.indexed) try self.entries.append(testing.allocator, .{ .v = microsKey(at), .off = off });
            elems[i] = v.str(s);
        }
        self.lens[off] = count;
        // Beside the instants, a string and a number no range admits.
        var len: usize = count;
        if (self.rnd.uintLessThan(u8, 4) == 0) {
            elems[len] = if (self.rnd.boolean()) v.str("not a date") else v.int(1_704_067_200);
            len += 1;
        }
        const value = if (len == 1 and self.rnd.boolean()) elems[0] else v.list(elems[0..len]);
        try self.store.set(testing.allocator, off, v.payload(&.{ .{ "s", v.str("z") }, .{ "d", value } }), 3);
    }

    fn createIndex(self: *DatetimeModel, written: u32) !void {
        try self.store.createIndex(testing.allocator, "d", .datetime, written);
        self.indexed = true;
        for (0..written) |off| {
            for (self.vals[off][0..self.lens[off]]) |at| {
                try self.entries.append(testing.allocator, .{ .v = microsKey(at), .off = @intCast(off) });
            }
        }
    }

    pub fn modelMatches(self: *const DatetimeModel, off: usize, r: DatetimeRange) bool {
        for (self.vals[off][0..self.lens[off]]) |at| if (r.contains(at)) return true;
        return false;
    }

    /// Bounds in and around the window, some a leap second's.
    fn randomRange(self: *DatetimeModel) DatetimeRange {
        var b: [4]?Instant = .{ null, null, null, null };
        for (&b) |*x| {
            if (self.rnd.uintLessThan(u8, 3) != 0) continue;
            // Often a minute's last second, whose last microsecond shares its
            // key with a leap second.
            const secs = new_year.secs + if (self.rnd.uintLessThan(u8, 3) == 0)
                60 * @as(i64, self.rnd.uintLessThan(u32, 3)) + 59
            else
                @as(i64, self.rnd.uintLessThan(u32, 185)) - 2;
            const micros: u32 = switch (self.rnd.uintLessThan(u8, 5)) {
                0 => 0,
                1 => 500_000,
                2 => 999_999,
                3 => self.rnd.uintLessThan(u32, 1_000_000),
                else => if (@mod(secs, 60) == 59) 1_000_000 + self.rnd.uintLessThan(u32, 1_000_000) else 0,
            };
            x.* = .{ .secs = secs, .micros = micros };
        }
        return DatetimeRange.fromBounds(b[0], b[1], b[2], b[3]);
    }

    fn check(self: *DatetimeModel, written: u32, queries: usize) !void {
        var bits: [(n + 63) / 64]u64 = undefined;
        const field = self.store.field("d").?;
        const middle = DatetimeRange.fromBounds(null, null, .{ .secs = new_year.secs + 60, .micros = 0 }, .{ .secs = new_year.secs + 120, .micros = 0 });
        for (0..queries) |q| {
            const r = self.randomRange();
            const bound: usize = if (q % 4 == 0) self.rnd.uintAtMost(usize, written) else written;
            // The planner's count is the index's entries in range.
            var want_entries: usize = 0;
            const mr = microsRange(r).range;
            for (self.entries.items) |e| {
                if (mr.contains(e.v)) want_entries += 1;
            }
            try testing.expectEqual(want_entries, postingLen(field, .{ .key = "", .match = .{ .datetime = r } }).?);
            try checkSelect(self, "d", .{ .datetime = r }, .{ .datetime = middle }, r, middle, &bits, bound);
        }
    }
};

test "the datetime index counts and selects what a blob scan admits, across merges, overwrites, clears and leap seconds" {
    var prng = std.Random.DefaultPrng.init(0xda7e);
    var model = try DatetimeModel.init(prng.random());
    defer model.deinit();
    const n = DatetimeModel.n;
    for (0..1000) |off| try model.write(@intCast(off));
    try model.createIndex(1000);
    for (1000..n) |off| try model.write(@intCast(off));
    const field = model.store.field("d").?;
    try testing.expectEqual(Kind.datetime, field.kind());
    const di = &field.index.datetime;
    try testing.expect(di.sorted.sorted.items.len >= SortedIndex(i64, MicrosRange).tail_max);
    try testing.expect(di.sorted.tail.items.len > 0);
    try testing.expect(!di.leap);
    // Nothing rewritten and no leap second: the trusted path, exact.
    try testing.expect(model.store.exact_postings.load(.acquire));
    try model.check(n, 150);
    // Overwrites and clears leave stale entries the verification drops.
    for (0..1500) |_| try model.write(model.rnd.uintLessThan(u32, n));
    try testing.expect(!model.store.exact_postings.load(.acquire));
    try model.check(n, 150);
    // Leap seconds: keys tie, so every entry is verified.
    model.leap = true;
    for (0..1500) |_| try model.write(model.rnd.uintLessThan(u32, n));
    try testing.expect(di.leap);
    try testing.expect(std.sort.isSorted(DatetimeModel.DtItem, di.sorted.sorted.items, {}, DatetimeModel.DtItem.lessThan));
    try model.check(n, 150);
}

test "a leap second's key ties with the second's last microsecond, and a range over keys is a superset" {
    const leap = parseDatetime("2016-12-31T23:59:60.25Z").?;
    const last = parseDatetime("2016-12-31T23:59:59.999999Z").?;
    const next = parseDatetime("2017-01-01T00:00:00Z").?;
    try testing.expectEqual(std.math.Order.lt, last.order(leap));
    try testing.expectEqual(std.math.Order.lt, leap.order(next));
    try testing.expectEqual(microsKey(last), microsKey(leap));
    try testing.expectEqual(microsKey(next), microsKey(leap) + 1);
    // `gt: last` excludes `last` and admits `leap`: over keys it is inclusive.
    const r = microsRange(DatetimeRange.fromBounds(null, last, null, null));
    try testing.expect(!r.exact and r.range.contains(microsKey(leap)));
    // `lt: next` excludes neither, and `gt: next` only itself.
    const above = microsRange(DatetimeRange.fromBounds(null, next, null, null));
    try testing.expect(above.exact and !above.range.contains(microsKey(next)));
    const rl = microsRange(DatetimeRange.fromBounds(leap, null, null, null));
    try testing.expect(!rl.exact and rl.range.contains(microsKey(leap)) and rl.range.contains(microsKey(last)));
    const open = microsRange(.{});
    try testing.expect(open.exact and open.range.contains(std.math.minInt(i64)) and open.range.contains(std.math.maxInt(i64)));
    try testing.expectEqual(@as(u32, 7), Kind.datetime.schemaType());
    try testing.expectEqual(Kind.datetime, Kind.fromFieldType(6).?);
}

test "a keyword whose key copy fails leaves no entry behind" {
    var f = try Field.init(testing.allocator, "k", .{ .keyword = .{} }, 16);
    defer f.deinit(testing.allocator);
    // The first allocation is the map's table, the second the key's copy.
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1 });
    var key = [_]u8{ 'a', 'b' };
    try testing.expectError(error.OutOfMemory, f.addKeyword(failing.allocator(), 0, &key));
    try testing.expectEqual(@as(u32, 0), f.index.keyword.count());
    try testing.expectEqual(@as(usize, 0), f.points);
    // The field is still usable, and owns the key it stores.
    try f.addKeyword(testing.allocator, 1, &key);
    key[0] = 'z';
    try testing.expect(f.index.keyword.get("ab") != null);
}

test "an indexed integer range compares integers past 2^53, where several share a key" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "n", .integer, 0);
    var e: [64]u8 = undefined;
    var m: [128]u8 = undefined;
    const big: i64 = 1 << 53;
    const values = [_]i64{ big - 1, big, big + 1, big + 2, -big, -big - 1 };
    for (values, 0..) |v, i| try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "n", value_integer, v)}), 3);
    const b: f64 = @floatFromInt(big);
    // The range, and the values it admits, one bit each.
    const cases = [_]struct { Range, u64 }{
        .{ Range.fromBounds(null, b, null, null), 0b001100 },
        .{ Range.fromBounds(null, null, b, null), 0b001110 },
        .{ Range.fromBounds(b, null, null, null), 0b110001 },
        .{ Range.fromBounds(-b, null, null, null), 0b100000 },
        .{ Range.fromBounds(null, null, null, -b), 0b110000 },
    };
    for (cases) |case| {
        errdefer std.debug.print("{any}\n", .{case[0]});
        var f = rangeFilter("n", case[0]);
        store.bindFlat(&f);
        var bits: [1]u64 = undefined;
        const sel = select(&store, &f, &bits, values.len).?;
        try testing.expectEqual(case[1], bits[0]);
        try testing.expectEqual(@popCount(case[1]), sel.count);
        for (0..values.len) |i| try testing.expectEqual(case[1] >> @intCast(i) & 1 == 1, store.matches(@intCast(i), &f));
    }
}

test "a boolean and a uuid index select what their points match, across overwrites" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = Vb{ .a = arena.allocator() };
    const n = 200;
    var store = try Store.init(testing.allocator, n);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "b", .boolean, 0);
    try store.createIndex(testing.allocator, "u", .uuid, 0);
    const uuids = [_][]const u8{ "550e8400-e29b-41d4-a716-446655440000", "550e8400e29b41d4a716446655440000", "550e8400-e29b-41d4-a716-446655440001", "not one" };
    var prng = std.Random.DefaultPrng.init(0xb001);
    const rnd = prng.random();
    for (0..2 * n) |i| {
        const flag: []const u8 = if (rnd.boolean()) &.{ value_mod.value_bool << 3, 1 } else &.{ value_mod.value_bool << 3, 0 };
        const off: u32 = if (i < n) @intCast(i) else rnd.uintLessThan(u32, n);
        try store.set(testing.allocator, off, v.payload(&.{ .{ "b", flag }, .{ "u", v.str(uuids[rnd.uintLessThan(usize, uuids.len)]) } }), 3);
    }
    var bits: [(n + 63) / 64]u64 = undefined;
    const matches = [_]struct { []const u8, Match }{
        .{ "b", .{ .boolean = true } },
        .{ "b", .{ .boolean = false } },
        .{ "u", .{ .keyword = uuids[0] } },
        // Two spellings of one uuid: its points are counted once.
        .{ "u", .{ .keywords = v.a.dupe(u8, &(.{ 10, 36 } ++ uuids[0][0..36].* ++ .{ 10, 32 } ++ uuids[1][0..32].*)) catch unreachable } },
    };
    for (matches) |case| {
        var f = FlatFilter{};
        try f.add(.must, .{ .key = case[0], .match = case[1] });
        store.bindFlat(&f);
        const sel = select(&store, &f, &bits, n) orelse return error.NoPostings;
        var want: usize = 0;
        for (0..n) |off| {
            const in = store.matches(@intCast(off), &f);
            want += @intFromBool(in);
            try testing.expectEqual(in, bits[off / 64] >> @intCast(off % 64) & 1 == 1);
        }
        try testing.expect(want > 0);
        try testing.expectEqual(want, sel.count);
    }
}
