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
            if (self.kind == .integer) {
                const v = value_mod.indexedInteger(d) orelse return;
                return self.inner.value(.{ .int = v }, .{ .float = @floatFromInt(v) });
            }
            switch (d) {
                .integer => |v| if (self.kind == .float) self.inner.value(.{ .float = @floatFromInt(v) }, .{ .float = @floatFromInt(v) }),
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
    /// A datetime field that stores a leap second: its keys do not give
    /// Qdrant's order, which is the plain microsecond count's.
    unordered,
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
    geo = 4,
    /// A text index scored with BM25 (`FieldTypeText = 4`, `Text = 5`), the
    /// only text index this engine builds (decisions.md, 2026-10-07).
    text = 5,
    boolean = 6,
    /// A sorted `(microseconds, offset)` array (`DatetimeIndex`), answering
    /// `datetime_range`.
    datetime = 7,
    uuid = 8,

    pub fn fromFieldType(v: u64) ?Kind {
        return switch (v) {
            0 => .keyword,
            1 => .integer,
            2 => .float,
            3 => .geo,
            4 => .text,
            5 => .boolean,
            6 => .datetime,
            7 => .uuid,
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
    geo = @backingInt(Kind.geo),
    datetime = @backingInt(Kind.datetime),
    boolean = @backingInt(Kind.boolean),
    uuid = @backingInt(Kind.uuid),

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
/// second. A bound whose key a leap second shares is made inclusive instead,
/// a superset: a leap second itself, and as a lower bound the microsecond
/// before it, which excludes that instant and not the leap second.
pub fn microsRange(r: DatetimeRange) struct { range: MicrosRange, exact: bool } {
    const lo_leap = r.lo.secs != Instant.min.secs and r.lo.micros >= 999_999;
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

        /// Entries `r` admits, for the planner. A point with several values in range, or an overwritten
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

/// `r` over an integer field's `f64` keys, and whether that is `exact`. The
/// field's integers are compared exactly (`Range.containsInt`), and from 2^53
/// on several share a key: a bound there is made inclusive, a superset.
pub fn keyRange(r: Range) struct { range: Range, exact: bool } {
    var k = r;
    const lo = shares(r.lo);
    const hi = shares(r.hi);
    if (lo) k.lo_strict = false;
    if (hi) k.hi_strict = false;
    return .{ .range = k, .exact = !lo and !hi };
}

fn shares(bound: f64) bool {
    return std.math.isFinite(bound) and @abs(bound) >= 0x1p53;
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
    nested: bool = false,
    tenant: bool = false,
    /// Distinct live offsets, independent of stale and multi-value postings.
    points: usize = 0,
    members: std.bit_set.Dynamic,
    /// One flag per prepared non-empty scalar blob, in commit order.
    pending: std.ArrayList(bool) = .empty,
    committed: usize = 0,
    matched: bool = false,
    /// The store's capacity, which a dense posting's bitset spans.
    capacity: usize = 0,

    /// The one index a field holds, by its kind.
    pub const Index = union(Kind) {
        keyword: std.StringHashMapUnmanaged(Postings),
        integer: IntegerIndex,
        float: FloatIndex,
        geo: std.ArrayList(struct { off: u32, point: @import("geo.zig").Point }),
        /// The BM25 index. Unlike the postings it is exact: a rewrite
        /// replaces the point's document and a delete removes it.
        text: *text.TextIndex,
        boolean: [2]Postings,
        datetime: DatetimeIndex,
        uuid: std.AutoHashMapUnmanaged(u128, Postings),
    };

    /// An integer field's postings, and its range index.
    pub const IntegerIndex = struct {
        postings: std.AutoHashMapUnmanaged(i64, Postings) = .empty,
        /// The values as `f64`, sorted, Qdrant's integer index with
        /// `range: true` (`NumericIndex<IntPayloadType>`). Integers from 2^53
        /// on share keys, so a range with a bound there is verified
        /// (`keyRange`).
        sorted: FloatIndex = .{},
        mode: value_mod.IntegerMode = .both,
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
        errdefer alloc.free(steps);
        const members = try std.bit_set.Dynamic.initEmpty(alloc, if (index == .text) 0 else capacity);
        return .{ .members = members, .name = owned, .first = p.first, .steps = steps, .index = index, .capacity = capacity };
    }

    pub fn deinit(self: *Field, alloc: std.mem.Allocator) void {
        switch (self.index) {
            .boolean => |*postings| for (postings) |*list| list.deinit(alloc),
            .uuid => |*map| {
                var it = map.valueIterator();
                while (it.next()) |list| list.deinit(alloc);
                map.deinit(alloc);
            },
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
            .geo => |*gi| gi.deinit(alloc),
            .datetime => |*di| di.sorted.deinit(alloc),
            .text => |ti| {
                ti.deinit();
                alloc.destroy(ti);
            },
        }
        self.members.deinit(alloc);
        self.pending.deinit(alloc);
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
            .@"struct" => |raw| if (self.index == .geo) {
                const point = @import("geo.zig").Point.fromPayload(raw) orelse continue;
                try self.index.geo.append(alloc, .{ .off = offset, .point = point });
                self.matched = true;
            },
            .boolean => |b| if (self.index == .boolean) {
                try self.index.boolean[@intFromBool(b)].append(alloc, offset, self.capacity);
                self.matched = true;
            },
            .string => |s| try self.addString(alloc, offset, s),
            .integer => |v| try self.addNumber(alloc, offset, v),
            .double => |v| try self.addDouble(alloc, offset, v),
            else => {},
        };
    }

    /// Scalar postings are verified against the published blob. Text
    /// statistics stay pending until every field can commit.
    pub fn prepareBlob(self: *Field, alloc: std.mem.Allocator, offset: u32, blob: []const u8) !void {
        self.matched = false;
        var strings: std.ArrayList([]const u8) = .empty;
        defer strings.deinit(alloc);
        var v = IndexVisitor{ .f = self, .alloc = alloc, .offset = offset, .strings = if (self.index == .text) &strings else null };
        _ = visitPath(blob, self.first, self.steps, &v);
        if (v.err) |e| return e;
        if (self.index == .text) return self.index.text.prepare(offset, strings.items);
        try self.pending.append(alloc, self.matched);
    }

    pub fn cancelPending(self: *Field) void {
        self.pending.clearRetainingCapacity();
        self.committed = 0;
        if (self.index == .text) self.index.text.cancel();
    }

    /// The index lock spans the batch. Repeated offsets commit in input order.
    pub fn commitBlob(self: *Field, offset: u32, has_blob: bool) void {
        if (self.index == .text) {
            if (has_blob) self.index.text.commit(offset) else self.index.text.remove(offset);
            self.points = self.index.text.documents;
            return;
        }
        const present = if (has_blob) blk: {
            const value = self.pending.items[self.committed];
            self.committed += 1;
            if (self.committed == self.pending.items.len) {
                self.pending.clearRetainingCapacity();
                self.committed = 0;
            }
            break :blk value;
        } else false;
        if (present == self.members.isSet(offset)) return;
        self.members.setValue(offset, present);
        if (present) self.points += 1 else self.points -= 1;
    }

    const IndexVisitor = struct {
        f: *Field,
        alloc: std.mem.Allocator,
        offset: u32,
        /// A text field's document, gathered over every value.
        strings: ?*std.ArrayList([]const u8),

        err: ?IndexError = null,

        pub fn visit(self: *IndexVisitor, value: []const u8) bool {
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
            .uuid => |*map| {
                const id = @import("ids.zig").parseUuidLenient(s) orelse return;
                const e = try map.getOrPut(alloc, id.uuid);
                if (!e.found_existing) e.value_ptr.* = .{};
                try e.value_ptr.append(alloc, offset, self.capacity);
                self.matched = true;
            },
            .keyword => try self.addKeyword(alloc, offset, s),
            .datetime => |*di| {
                const at = parseDatetime(s) orelse return;
                try di.sorted.add(alloc, microsKey(at), offset);
                if (at.micros >= 1_000_000) di.leap = true;
                self.matched = true;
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
        self.matched = true;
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

    /// Integer fields also take doubles that round-trip through i64.
    fn addDouble(self: *Field, alloc: std.mem.Allocator, offset: u32, v: f64) !void {
        if (self.index == .float) try self.addFloat(alloc, offset, v);
        if (self.index == .integer) {
            const n = value_mod.indexedInteger(.{ .double = v }) orelse return;
            try self.addInteger(alloc, offset, n);
        }
    }

    fn addFloat(self: *Field, alloc: std.mem.Allocator, offset: u32, v: f64) IndexError!void {
        if (std.math.isNan(v)) return;
        try self.index.float.add(alloc, v, offset);
        self.matched = true;
    }

    fn addInteger(self: *Field, alloc: std.mem.Allocator, offset: u32, v: i64) !void {
        const ii = &self.index.integer;
        if (ii.mode != .range_only) {
            const gop = try ii.postings.getOrPut(alloc, v);
            if (!gop.found_existing) gop.value_ptr.* = .{};
            try gop.value_ptr.append(alloc, offset, self.capacity);
        }
        if (ii.mode != .lookup_only) try ii.sorted.add(alloc, @floatFromInt(v), offset);
        self.matched = true;
    }
};
