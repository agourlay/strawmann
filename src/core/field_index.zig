//! The per-field payload indexes: postings, sorted numbers and instants, and
//! what an order reads from them (split out of `payload.zig`, which
//! re-exports these names).

const std = @import("std");
const wire = @import("../wire.zig");
const text = @import("../text/text.zig");
const path_mod = @import("path.zig");
const value_mod = @import("value.zig");

const Bounded = value_mod.Bounded;
const DatetimeRange = value_mod.DatetimeRange;
const Instant = value_mod.Instant;
const PathStep = path_mod.PathStep;
const Range = value_mod.Range;
const Decoded = value_mod.Decoded;
const Scalars = value_mod.Scalars;
const max_path_steps = path_mod.max_path_steps;
const parseDatetime = value_mod.parseDatetime;
const parsePath = path_mod.parsePath;
const visitPath = path_mod.visitPath;

/// What an `order_by` reads, by the index on its key (Qdrant's
/// `numeric_view`, field_index_read_impl.rs): an integer field's integers, a
/// float field's numbers, a datetime field's instants. A keyword or text
/// index orders nothing.
pub const OrderKind = enum { integer, float, datetime };

/// A value's key in the index an order reads: `f64` for an integer or a
/// float field, `microsKey` for a datetime one.
pub const OrderKey = union(enum) { float: f64, micros: i64 };

/// Call `visitor.value(v, key)` for every value an index of `kind` on the
/// path `first` then `rest` takes from `blob`, read as `Field.add` reads
/// them: what an order may report for the point, and the keys its entries
/// are verified against.
pub fn forEachOrderValue(blob: []const u8, first: []const u8, rest: []const PathStep, kind: OrderKind, visitor: anytype) void {
    const Visitor = struct {
        inner: @TypeOf(visitor),
        kind: OrderKind,

        pub fn visit(self: *@This(), value: []const u8) bool {
            // A malformed value gives what it held before the fault, as
            // `Field.add` indexed it; the path's other values still count.
            self.scalars(value) catch return false;
            return false;
        }

        fn scalars(self: *@This(), value: []const u8) wire.Error!void {
            // One level, like `Field.add`.
            var it = try Scalars.init(value);
            while (try it.next()) |d| self.scalar(d);
        }

        fn scalar(self: *@This(), d: Decoded) void {
            switch (d) {
                .integer => |v| switch (self.kind) {
                    .integer => self.inner.value(.{ .int = v }, .{ .float = @floatFromInt(v) }),
                    .float => self.inner.value(.{ .float = @floatFromInt(v) }, .{ .float = @floatFromInt(v) }),
                    .datetime => {},
                },
                .double => |v| if (self.kind == .float and !std.math.isNan(v)) self.inner.value(.{ .float = v }, .{ .float = v }),
                .string => |str| {
                    if (self.kind != .datetime) return;
                    const at = parseDatetime(str) orelse return;
                    // chrono's `timestamp_micros`, which a leap second
                    // carries past its second.
                    self.inner.value(.{ .int = at.secs *% 1_000_000 +% at.micros }, .{ .micros = microsKey(at) });
                },
                else => {},
            }
        }
    };
    var v = Visitor{ .inner = visitor, .kind = kind };
    _ = visitPath(blob, first, rest, &v);
}

/// The entries of the index an order reads, for `Store.orderEntries`:
/// sorted by key, plus the unsorted tail of the writes since the last merge.
/// Hints, as every posting is: an overwrite leaves its old value's entry.
pub const MicrosEntry = SortedIndex(i64, MicrosRange).Item;

/// A tail at least this long is merged by the order that reads it
/// (`Store.settleOrder`).
pub const order_settle_min = 64;

pub fn settle(index: anytype, alloc: std.mem.Allocator) void {
    if (index.tail.items.len < order_settle_min) return;
    // A failed merge leaves both parts as they were, still correct.
    index.merge(alloc) catch return;
}

pub const OrderEntries = union(enum) {
    float: struct { sorted: []const FloatEntry, tail: []const FloatEntry },
    micros: struct { sorted: []const MicrosEntry, tail: []const MicrosEntry },
};

/// `FieldType` values this engine indexes (`FieldTypeKeyword = 0`,
/// `FieldTypeInteger = 1`, `FieldTypeFloat = 2`, `FieldTypeText = 4`,
/// `FieldTypeDatetime = 6`, VERIFIED points.proto:314). Stored as the
/// `PayloadSchemaType` the collection info reports them as (`Keyword = 1`,
/// `Integer = 2`, `Float = 3`, `Text = 5`, `Datetime = 7`,
/// collections.proto:184), which is a different enum with different numbers.
/// Persisted (payload.schema), so a value never changes meaning.
pub const Kind = enum(u8) {
    keyword = 1,
    integer = 2,
    /// A sorted `(value, offset)` array (`FloatIndex`), answering `range`.
    float = 3,
    /// A text index scored with BM25 (`FieldTypeText = 4`, `Text = 5`), the
    /// only text index this engine builds (decisions.md, 2026-10-07).
    text = 5,
    /// A sorted `(microseconds, offset)` array (`DatetimeIndex`), answering
    /// `datetime_range`.
    datetime = 7,

    pub fn fromFieldType(v: u64) ?Kind {
        return switch (v) {
            0 => .keyword,
            1 => .integer,
            2 => .float,
            4 => .text,
            6 => .datetime,
            else => null,
        };
    }

    /// `PayloadSchemaType`.
    pub fn schemaType(self: Kind) u32 {
        return @backingInt(self);
    }

    /// This kind as `Store.createIndex` takes it, or null for text.
    pub fn scalar(self: Kind) ?ScalarKind {
        return if (self == .text) null else @fromBackingInt(@intCast(@backingInt(self)));
    }
};

/// The kinds `Store.createIndex` builds: every one but text, whose index
/// takes its tokenizer's options (`Store.createTextIndex`).
pub const ScalarKind = enum(u8) {
    keyword = @backingInt(Kind.keyword),
    integer = @backingInt(Kind.integer),
    float = @backingInt(Kind.float),
    datetime = @backingInt(Kind.datetime),

    pub fn kind(self: ScalarKind) Kind {
        return @fromBackingInt(@intCast(@backingInt(self)));
    }
};

/// One value's points: the offsets in write order and, once the value is
/// dense enough that a bitset over the store's capacity is no larger than the
/// list, the same points as that bitset. `select` then ORs words in rather
/// than visiting every point: W15-filtered's half-the-corpus `parity` filter
/// visited 261k points per query on Quora to admit a dozen (2026-10-13).
pub const Postings = struct {
    list: std.ArrayList(u32) = .empty,
    /// Empty until the value is dense, then `capacity / 64` words.
    dense: []u64 = &.{},

    fn deinit(self: *Postings, alloc: std.mem.Allocator) void {
        self.list.deinit(alloc);
        alloc.free(self.dense);
    }

    fn append(self: *Postings, alloc: std.mem.Allocator, offset: u32, capacity: usize) !void {
        try self.list.append(alloc, offset);
        if (self.dense.len != 0) {
            self.dense[offset / 64] |= @as(u64, 1) << @intCast(offset % 64);
            return;
        }
        // `capacity / 8` bytes against the list's 4 per entry.
        if (self.list.items.len * 32 < capacity) return;
        const dense = try alloc.alloc(u64, (capacity + 63) / 64);
        @memset(dense, 0);
        for (self.list.items) |o| dense[o / 64] |= @as(u64, 1) << @intCast(o % 64);
        self.dense = dense;
    }
};

/// A float field's index: every numeric value (doubles, and integers as
/// `f64`) with its point's offset, sorted by value, plus an unsorted tail of
/// the writes since the last merge. A range is a binary search into the
/// sorted part and a scan of the tail.
///
/// Entries are hints like the postings (the module doc): an overwrite leaves
/// the old value's entry, and `select` verifies what it admits by the same
/// rules. A NaN value is not stored, since no range admits it.
pub const FloatIndex = SortedIndex(f64, Range);

pub const FloatEntry = FloatIndex.Item;

/// A datetime field's index: `FloatIndex`'s design over each parsed instant
/// as `i64` microseconds since the epoch, Qdrant's own key for it
/// (`NumericIndex<IntPayloadType, DateTimePayloadType>`, `into_inner_value`
/// is `timestamp_micros`, lib/segment/src/index/field_index/numeric_index/
/// value_indexer.rs:87).
///
/// One wrinkle: a leap second's instant sorts before the next second in
/// chrono's order but its microsecond count does not, so the key clamps the
/// sub-second part to 999_999 (`microsKey`). The key is then monotone, never
/// strictly, in the instant: a range over keys admits a superset, exact
/// unless a leap second is stored or bounds the range (`MicrosRange`), and
/// `select` trusts it only when exact.
const DatetimeIndex = struct {
    sorted: SortedIndex(i64, MicrosRange),
    /// A stored instant fell in a leap second, so two instants may share a
    /// key.
    leap: bool = false,
};

pub fn microsKey(i: Instant) i64 {
    return i.secs * 1_000_000 + @min(i.micros, 999_999);
}

/// A `DatetimeRange` over `microsKey`s. Every bound a request can give fits
/// in an `i64` of microseconds (chrono's years, `timestamp_min_secs`), and the
/// absent ends map to the type's.
pub const MicrosRange = Bounded(i64, microsOrder, std.math.minInt(i64), std.math.maxInt(i64));

fn microsOrder(a: i64, b: i64) std.math.Order {
    return std.math.order(a, b);
}

/// `r` as a `MicrosRange`, and whether that is `exact`: it admits exactly
/// the keys of the instants `r` admits when no stored instant is a leap
/// second. A leap-second bound is made inclusive instead, a superset.
pub fn microsRange(r: DatetimeRange) struct { range: MicrosRange, exact: bool } {
    const lo_leap = r.lo.secs != Instant.min.secs and r.lo.micros >= 1_000_000;
    const hi_leap = r.hi.secs != Instant.max.secs and r.hi.micros >= 1_000_000;
    return .{
        .range = .{
            .lo = if (r.lo.secs == Instant.min.secs) std.math.minInt(i64) else microsKey(r.lo),
            .lo_strict = r.lo_strict and !lo_leap,
            .hi = if (r.hi.secs == Instant.max.secs) std.math.maxInt(i64) else microsKey(r.hi),
            .hi_strict = r.hi_strict and !hi_leap,
        },
        .exact = !lo_leap and !hi_leap,
    };
}

/// `(value, offset)` entries sorted by value, plus an unsorted tail of the
/// writes since the last merge, answering a range `R` (one with `aboveLo`,
/// monotone, `belowHi`, antitone, and `contains`).
pub fn SortedIndex(comptime V: type, comptime R: type) type {
    return struct {
        const Self = @This();

        sorted: std.ArrayList(Item) = .empty,
        tail: std.ArrayList(Item) = .empty,

        pub const Item = struct {
            v: V,
            off: u32,

            pub fn lessThan(_: void, a: Item, b: Item) bool {
                return a.v < b.v;
            }
        };

        /// The tail is merged once it reaches this many entries. Every range
        /// query scans the whole tail and every merge moves the whole sorted
        /// part, so the bound trades one against the other: a fixed bound
        /// keeps the per-query scan a constant, the price of the binary
        /// search's neighbourhood rather than of the corpus, and costs one
        /// pass over the sorted part per `tail_max` writes. Proportional to
        /// the sorted part it would make the merges amortized constant but
        /// the scan grow with the corpus, and the scan is on the query path.
        pub const tail_max = 4096;

        fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            self.sorted.deinit(alloc);
            self.tail.deinit(alloc);
        }

        /// Under the index's exclusive lock, which also covers the merge.
        fn add(self: *Self, alloc: std.mem.Allocator, v: V, offset: u32) !void {
            try self.tail.append(alloc, .{ .v = v, .off = offset });
            if (self.tail.items.len >= tail_max) try self.merge(alloc);
        }

        /// Sort the tail and merge it into the sorted part, back to front and
        /// in place. A failure to grow leaves both parts as they were, which
        /// still answers correctly, with a longer tail.
        fn merge(self: *Self, alloc: std.mem.Allocator) !void {
            const t = self.tail.items;
            try self.sorted.ensureUnusedCapacity(alloc, t.len);
            std.mem.sort(Item, t, {}, Item.lessThan);
            var i = self.sorted.items.len;
            var j = t.len;
            self.sorted.items.len += t.len;
            const out = self.sorted.items;
            var k = out.len;
            while (j > 0) {
                k -= 1;
                if (i > 0 and out[i - 1].v > t[j - 1].v) {
                    i -= 1;
                    out[k] = out[i];
                } else {
                    j -= 1;
                    out[k] = t[j];
                }
            }
            self.tail.clearRetainingCapacity();
        }

        /// The sorted entries `r` admits: a contiguous run, since `aboveLo`
        /// and `belowHi` are monotone in the value.
        pub fn span(self: *const Self, r: R) []const Item {
            const items = self.sorted.items;
            const lo = std.sort.partitionPoint(Item, items, r, belowLo);
            const hi = std.sort.partitionPoint(Item, items, r, withinHi);
            return items[lo..@max(lo, hi)];
        }

        fn belowLo(r: R, e: Item) bool {
            return !r.aboveLo(e.v);
        }

        fn withinHi(r: R, e: Item) bool {
            return r.belowHi(e.v);
        }

        /// Entries `r` admits, for the planner. Over-counts as `points`
        /// does: a point with several values in range, or an overwritten
        /// one, counts once per entry.
        pub fn count(self: *const Self, r: R) usize {
            var n = self.span(r).len;
            for (self.tail.items) |e| {
                if (r.contains(e.v)) n += 1;
            }
            return n;
        }
    };
}

pub const Field = struct {
    /// The path as `CreateFieldIndex` named it; `first` and `steps` borrow it.
    name: []u8,
    /// The parsed path whose values the index holds: a nested path indexes
    /// what a condition on that path reads, as Qdrant's indexes ingest
    /// `get_value(field)` (lib/segment/src/index/struct_payload_index/
    /// payload_index.rs:168).
    first: []const u8,
    steps: []PathStep,
    index: Index,
    /// Postings written, which over-counts overwritten points the same way
    /// the postings do. Reported as `PayloadSchemaInfo.points`.
    points: usize = 0,
    /// The store's capacity, which a dense posting's bitset spans.
    capacity: usize = 0,

    /// The one index a field holds, by its kind.
    pub const Index = union(Kind) {
        keyword: std.StringHashMapUnmanaged(Postings),
        integer: IntegerIndex,
        float: FloatIndex,
        /// The BM25 index. Unlike the postings it is exact: a rewrite
        /// replaces the point's document and a delete removes it.
        text: *text.TextIndex,
        datetime: DatetimeIndex,
    };

    /// An integer field's postings, and its range index.
    pub const IntegerIndex = struct {
        postings: std.AutoHashMapUnmanaged(i64, Postings) = .empty,
        /// The values as `f64`, sorted, Qdrant's integer index with
        /// `range: true` (`NumericIndex<IntPayloadType>`). A range compares
        /// an integer as `f64` (`valueMatchesAt`), so the entries are exactly
        /// what a range admits from the field's integers.
        sorted: FloatIndex = .{},
        /// A `double_value` was written on this field. The index holds no
        /// doubles and a range admits them, so from then on a range on the
        /// field is read from the blobs, the index never missing a point.
        has_double: bool = false,
    };

    pub fn kind(self: *const Field) Kind {
        return self.index;
    }

    /// Whether this field indexes the path `first` then `rest`: Qdrant
    /// looks a condition's index up by its whole path
    /// (`field_indexes.get(&field_condition.key)`, query_checker.rs:213), so
    /// an index on `a` answers nothing about `a[]` or `a.b`.
    pub fn hasPath(self: *const Field, first: []const u8, rest: []const PathStep) bool {
        if (!std.mem.eql(u8, self.first, first) or self.steps.len != rest.len) return false;
        for (self.steps, rest) |a, b| if (!a.eql(b)) return false;
        return true;
    }

    /// A field for the path `name`, owning a copy of it, with `index`.
    pub fn init(alloc: std.mem.Allocator, name: []const u8, index: Index, capacity: usize) !Field {
        const owned = try alloc.dupe(u8, name);
        errdefer alloc.free(owned);
        var buf: [max_path_steps]PathStep = undefined;
        const p = try parsePath(owned, &buf);
        const steps = try alloc.dupe(PathStep, buf[0..p.steps]);
        return .{ .name = owned, .first = p.first, .steps = steps, .index = index, .capacity = capacity };
    }

    pub fn deinit(self: *Field, alloc: std.mem.Allocator) void {
        switch (self.index) {
            .keyword => |*m| {
                var ki = m.iterator();
                while (ki.next()) |e| {
                    alloc.free(e.key_ptr.*);
                    e.value_ptr.deinit(alloc);
                }
                m.deinit(alloc);
            },
            .integer => |*ii| {
                var it = ii.postings.iterator();
                while (it.next()) |e| e.value_ptr.deinit(alloc);
                ii.postings.deinit(alloc);
                ii.sorted.deinit(alloc);
            },
            .float => |*fi| fi.deinit(alloc),
            .datetime => |*di| di.sorted.deinit(alloc),
            .text => |ti| {
                ti.deinit();
                alloc.destroy(ti);
            },
        }
        alloc.free(self.steps);
        alloc.free(self.name);
    }

    /// One value's strings (a string, or a list's strings), appended to the
    /// text index's document.
    fn collectStrings(alloc: std.mem.Allocator, values: *std.ArrayList([]const u8), value: []const u8) IndexError!void {
        var it = try Scalars.init(value);
        while (try it.next()) |d| if (d == .string) try values.append(alloc, d.string);
    }

    const IndexError = wire.Error || std.mem.Allocator.Error;

    /// Index one value the field's path reaches.
    fn add(self: *Field, alloc: std.mem.Allocator, offset: u32, value: []const u8) IndexError!void {
        var it = try Scalars.init(value);
        while (try it.next()) |d| switch (d) {
            .string => |s| try self.addString(alloc, offset, s),
            .integer => |v| try self.addNumber(alloc, offset, v),
            .double => |v| try self.addDouble(alloc, offset, v),
            else => {},
        };
    }

    /// Every value this field's path reaches in a framed blob. A text
    /// field's document is replaced, or removed when the path reaches none.
    pub fn addBlob(self: *Field, alloc: std.mem.Allocator, offset: u32, blob: []const u8) !void {
        var strings: std.ArrayList([]const u8) = .empty;
        defer strings.deinit(alloc);
        var v = IndexVisitor{ .f = self, .alloc = alloc, .offset = offset, .strings = if (self.index == .text) &strings else null };
        _ = visitPath(blob, self.first, self.steps, &v);
        if (v.err) |e| return e;
        if (self.index != .text) return;
        if (v.present) return self.index.text.set(offset, strings.items);
        self.index.text.remove(offset);
    }

    const IndexVisitor = struct {
        f: *Field,
        alloc: std.mem.Allocator,
        offset: u32,
        /// A text field's document, gathered over every value.
        strings: ?*std.ArrayList([]const u8),
        present: bool = false,
        err: ?IndexError = null,

        pub fn visit(self: *IndexVisitor, value: []const u8) bool {
            self.present = true;
            const res = if (self.strings) |l|
                collectStrings(self.alloc, l, value)
            else
                self.f.add(self.alloc, self.offset, value);
            res catch |e| {
                self.err = e;
                return true;
            };
            return false;
        }
    };

    /// A string: a keyword's posting, or a datetime field's instant when it
    /// parses as `datetime_range` parses it (Qdrant's datetime index takes
    /// what `DateTimePayloadType::from_str` takes, value_indexer.rs:75).
    fn addString(self: *Field, alloc: std.mem.Allocator, offset: u32, s: []const u8) IndexError!void {
        switch (self.index) {
            .keyword => try self.addKeyword(alloc, offset, s),
            .datetime => |*di| {
                const at = parseDatetime(s) orelse return;
                try di.sorted.add(alloc, microsKey(at), offset);
                if (at.micros >= 1_000_000) di.leap = true;
                self.points += 1;
            },
            else => {},
        }
    }

    pub fn addKeyword(self: *Field, alloc: std.mem.Allocator, offset: u32, s: []const u8) !void {
        const gop = try self.index.keyword.getOrPut(alloc, s);
        if (!gop.found_existing) {
            // The map borrows its key: own it, and repoint the entry at the
            // copy before anything can look it up.
            // A failed copy must not leave the entry behind with a borrowed
            // key and an undefined posting list.
            const owned = alloc.dupe(u8, s) catch |e| {
                self.index.keyword.removeByPtr(gop.key_ptr);
                return e;
            };
            gop.key_ptr.* = owned;
            gop.value_ptr.* = .{};
        }
        try gop.value_ptr.append(alloc, offset, self.capacity);
        self.points += 1;
    }

    /// An integer value: a posting on an integer field, an `f64` entry on a
    /// float field (Qdrant's float index takes integers too, and a range
    /// compares them as `f64`).
    fn addNumber(self: *Field, alloc: std.mem.Allocator, offset: u32, v: i64) !void {
        switch (self.index) {
            .integer => try self.addInteger(alloc, offset, v),
            .float => try self.addFloat(alloc, offset, @floatFromInt(v)),
            else => {},
        }
    }

    /// A `double_value`, which only a float field indexes, so the index
    /// holds what a range admits.
    fn addDouble(self: *Field, alloc: std.mem.Allocator, offset: u32, v: f64) !void {
        if (self.index == .float) try self.addFloat(alloc, offset, v);
        if (self.index == .integer and !std.math.isNan(v)) self.index.integer.has_double = true;
    }

    fn addFloat(self: *Field, alloc: std.mem.Allocator, offset: u32, v: f64) IndexError!void {
        if (std.math.isNan(v)) return;
        try self.index.float.add(alloc, v, offset);
        self.points += 1;
    }

    fn addInteger(self: *Field, alloc: std.mem.Allocator, offset: u32, v: i64) !void {
        const ii = &self.index.integer;
        const gop = try ii.postings.getOrPut(alloc, v);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        try gop.value_ptr.append(alloc, offset, self.capacity);
        try ii.sorted.add(alloc, @floatFromInt(v), offset);
        self.points += 1;
    }
};

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const filter_mod = @import("filter.zig");
const Filter = filter_mod.Filter;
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

test "a range on an integer field holding a double is read from the blobs, and a float field answers it" {
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "n", .integer, 0);
    var e: [64]u8 = undefined;
    var m: [128]u8 = undefined;
    // A double under an integer field has no posting, and a range admits it.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "n", value_double, 2.5)}), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e, "n", value_integer, 2)}), 3);
    var bits: [1]u64 = undefined;
    const f = rangeFilter("n", Range.fromBounds(null, null, 2, null));
    try testing.expect(store.select(&f, &bits, 2) == null);
    try testing.expect(store.matches(0, &f));
    try testing.expect(store.matches(1, &f));
    // A float field answers it, and ingests both.
    try store.createIndex(testing.allocator, "f", .float, 2);
    try store.set(testing.allocator, 2, mapBytes(&m, &.{entryBytes(&e, "f", value_double, 2.5)}), 3);
    try store.set(testing.allocator, 3, mapBytes(&m, &.{entryBytes(&e, "f", value_integer, 2)}), 3);
    const g = rangeFilter("f", Range.fromBounds(null, null, 2, null));
    try testing.expectEqual(@as(usize, 2), store.select(&g, &bits, 4).?.count);
    try testing.expectEqual(@as(u64, 0b1100), bits[0]);
    // A match on a float field, or a match-or-range condition, reads no
    // entries either.
    var k = Filter{};
    try k.add(.must, .{ .key = "f", .match = .{ .integer = 2 } });
    try testing.expect(store.select(&k, &bits, 4) == null);
    var mr = Filter{};
    try mr.add(.must, .{ .key = "f", .match = .{ .integer = 2 }, .or_match = .{ .range = Range{} } });
    try testing.expect(store.select(&mr, &bits, 4) == null);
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
        const sel = store.select(&f, &bits, n).?;
        var want: usize = 0;
        for (0..n) |i| {
            const in = store.matches(@intCast(i), &f);
            if (in) want += 1;
            try testing.expectEqual(in, bits[i / 64] & (@as(u64, 1) << @intCast(i % 64)) != 0);
        }
        try testing.expectEqual(want, sel.count);
    }
    try testing.expect(!store.field("n").?.index.integer.has_double);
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
            try testing.expectEqual(want_entries, Store.postingLen(field, .{ .range = r }).?);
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
    // The same path however spelled is one field; another kind on it is refused.
    try store.createIndex(testing.allocator, "\"a\"[].\"b\"", .keyword, 14);
    try testing.expectError(error.IndexKindMismatch, store.createIndex(testing.allocator, "a[].b", .integer, 14));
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
            var f = Filter{};
            try f.addPath(.must, .{ .key = s.path, .match = s.match });
            // The second pass verifies every entry, the first trusts them.
            if (pass == 1) try f.addPath(.must_not, .{ .key = "o", .match = .{ .integer = 2 } });
            const sel = store.select(&f, &bits, 14);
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
            const secs = new_year.secs - 2 + @as(i64, self.rnd.uintLessThan(u32, 185));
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
            try testing.expectEqual(want_entries, Store.postingLen(field, .{ .datetime = r }).?);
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
    // `gt: last` excludes `last` and admits `leap`; over keys it is made
    // inclusive only when a bound is a leap second.
    const r = microsRange(DatetimeRange.fromBounds(null, last, null, null));
    try testing.expect(r.exact and !r.range.contains(microsKey(last)));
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
