//! A payload `Value` on the wire: its field numbers, the scalars and ranges
//! read from it, the walks over its arms, and how a blob frames its map
//! entries (split out of `payload.zig`, which re-exports these names).

const std = @import("std");
const wire = @import("../wire.zig");

// `qdrant.Value { oneof kind { NullValue null_value = 1; double double_value = 2;
//   int64 integer_value = 3; string string_value = 4; bool bool_value = 5;
//   Struct struct_value = 6; ListValue list_value = 7; } }` (VERIFIED,
// json_with_int.proto in qdrant-client 1.19.0). `ListValue { repeated Value
// values = 1; }`.
pub const value_null: u32 = 1;

pub const value_double: u32 = 2;

pub const value_integer: u32 = 3;

pub const value_string: u32 = 4;

pub const value_bool: u32 = 5;

/// `Struct { map<string, Value> fields = 1; }`, which a path's key steps
/// descend into.
pub const value_struct: u32 = 6;

pub const value_list: u32 = 7;

/// A map entry, on the wire: `key = 1`, `value = 2`.
pub const entry_key: u32 = 1;

pub const entry_value: u32 = 2;

/// `Range { optional double lt = 1; gt = 2; gte = 3; lte = 4; }` (VERIFIED,
/// qdrant_common.proto), normalized to one lower and one upper bound.
///
/// Qdrant compares in `OrderedFloat` (`Range<OrderedFloat<f64>>::check_range`,
/// lib/segment/src/types.rs), a total order with every NaN equal and above
/// every number, and `-0.0 == 0.0`. In that order the bounds a request gives
/// fold exactly into the strictest lower and the strictest upper bound, and
/// the absent ones are the order's ends: `>= -inf` and `<= NaN` hold for
/// every number. So a range with no bounds matches every numeric value, as
/// Qdrant's does, and a NaN bound behaves as Qdrant's does (`lt: NaN` admits
/// every number, `gt: NaN` none). A NaN *value* never matches: Qdrant cannot
/// hold one (`proto_to_json` refuses a NaN `double_value` at upsert,
/// lib/api/src/conversions/json.rs), and the float index does not store it.
pub const Range = Bounded(f64, orderedCmp, -std.math.inf(f64), std.math.nan(f64));

/// A lower and an upper bound over `T` in the total order `order`, each
/// strict or not, the absent ones `lo_end` and `hi_end`. `fromBounds` folds
/// a request's four bounds into the strictest on each side, the strict one
/// winning at an equal bound. A float `T` never admits a NaN value.
pub fn Bounded(comptime T: type, comptime order: fn (T, T) std.math.Order, comptime lo_end: T, comptime hi_end: T) type {
    return struct {
        const Self = @This();

        lo: T = lo_end,
        lo_strict: bool = false,
        hi: T = hi_end,
        hi_strict: bool = false,

        pub fn fromBounds(lt: ?T, gt: ?T, gte: ?T, lte: ?T) Self {
            var r = Self{};
            if (gt) |x| r.tightenLo(x, true);
            if (gte) |x| r.tightenLo(x, false);
            if (lt) |x| r.tightenHi(x, true);
            if (lte) |x| r.tightenHi(x, false);
            return r;
        }

        fn tightenLo(self: *Self, x: T, strict: bool) void {
            switch (order(x, self.lo)) {
                .gt => {
                    self.lo = x;
                    self.lo_strict = strict;
                },
                .eq => self.lo_strict = self.lo_strict or strict,
                .lt => {},
            }
        }

        fn tightenHi(self: *Self, x: T, strict: bool) void {
            switch (order(x, self.hi)) {
                .lt => {
                    self.hi = x;
                    self.hi_strict = strict;
                },
                .eq => self.hi_strict = self.hi_strict or strict,
                .gt => {},
            }
        }

        /// `v` clears the lower bound. Monotone in `v`, which the sorted
        /// indexes' binary search relies on. An integer compares directly:
        /// through `order` LLVM no longer inlines `SortedIndex.span`.
        pub fn aboveLo(self: Self, v: T) bool {
            if (@typeInfo(T) == .int) return v > self.lo or (v == self.lo and !self.lo_strict);
            return switch (order(v, self.lo)) {
                .gt => true,
                .eq => !self.lo_strict,
                .lt => false,
            };
        }

        pub fn belowHi(self: Self, v: T) bool {
            if (@typeInfo(T) == .int) return v < self.hi or (v == self.hi and !self.hi_strict);
            return switch (order(v, self.hi)) {
                .lt => true,
                .eq => !self.hi_strict,
                .gt => false,
            };
        }

        pub fn contains(self: Self, v: T) bool {
            if (@typeInfo(T) == .float and std.math.isNan(v)) return false;
            return self.aboveLo(v) and self.belowHi(v);
        }
    };
}

/// `OrderedFloat`'s order: NaN equal to NaN and above everything else.
fn orderedCmp(a: f64, b: f64) std.math.Order {
    if (std.math.isNan(a)) return if (std.math.isNan(b)) .eq else .gt;
    if (std.math.isNan(b)) return .lt;
    return std.math.order(a, b);
}

/// An order value as Qdrant reports it (`OrderValue`): an integer field's
/// and a datetime field's (microseconds) are integers, a float field's
/// doubles.
pub const OrderValue = union(enum) { int: i64, float: f64 };

/// A UTC instant at Qdrant's precision. Qdrant truncates every datetime it
/// compares to whole microseconds, a payload string and a filter bound alike
/// (`From<DateTime<Utc>> for DateTimeWrapper`, `trunc_subsecs(6)`,
/// lib/segment/src/types.rs). `micros` reaches past 999_999 only for a leap
/// second, which chrono keeps as second 59 with the excess in the fraction,
/// so the pair compares in chrono's order where a single count would not.
pub const Instant = struct {
    secs: i64,
    micros: u32,

    pub const min: Instant = .{ .secs = std.math.minInt(i64), .micros = 0 };
    pub const max: Instant = .{ .secs = std.math.maxInt(i64), .micros = std.math.maxInt(u32) };

    pub fn order(a: Instant, b: Instant) std.math.Order {
        const o = std.math.order(a.secs, b.secs);
        return if (o != .eq) o else std.math.order(a.micros, b.micros);
    }
};

/// `DatetimeRange { optional google.protobuf.Timestamp lt = 1; gt = 2;
/// gte = 3; lte = 4; }` (VERIFIED, qdrant_common.proto), folded as `Range`
/// is. Instants are totally ordered, so the strictest bound on each side
/// is exactly Qdrant's four ANDed comparisons (`Range::check_range`); the
/// absent ends are sentinels no parsed instant reaches.
pub const DatetimeRange = Bounded(Instant, Instant.order, Instant.min, Instant.max);

/// Days from 1970-01-01 to a proleptic Gregorian date (Hinnant's
/// `days_from_civil`), the calendar chrono uses.
pub fn daysFromCivil(year: i64, month: u32, day: u32) i64 {
    const y = if (month <= 2) year - 1 else year;
    const era = @divFloor(y, 400);
    const yoe = y - era * 400;
    const m: i64 = month;
    const doy = @divFloor(153 * (if (m > 2) m - 3 else m + 9) + 2, 5) + day - 1;
    const doe = yoe * 365 + @divFloor(yoe, 4) - @divFloor(yoe, 100) + doy;
    return era * 146097 + doe - 719468;
}

fn daysInMonth(year: i64, month: u32) u32 {
    return switch (month) {
        2 => if (@mod(year, 4) == 0 and (@mod(year, 100) != 0 or @mod(year, 400) == 0)) 29 else 28,
        4, 6, 9, 11 => 30,
        else => 31,
    };
}

/// The seconds a `google.protobuf.Timestamp` bound may hold: chrono's
/// `DateTime::from_timestamp` refuses a date outside `NaiveDate`'s years,
/// `(i32::MIN >> 13) + 1` to `(i32::MAX >> 13) - 1` (chrono 0.4.45,
/// naive/date/mod.rs `MIN_YEAR`/`MAX_YEAR`), and Qdrant answers that
/// `invalid_argument` (`try_date_time_from_proto`, lib/api/src/grpc/conversions.rs).
pub const timestamp_min_secs: i64 = daysFromCivil(-262143, 1, 1) * 86_400;

pub const timestamp_max_secs: i64 = daysFromCivil(262142, 12, 31) * 86_400 + 86_399;

/// A `Timestamp { int64 seconds = 1; int32 nanos = 2; }` bound as Qdrant
/// reads it, or null where Qdrant refuses it. A negative `nanos` is read as
/// 0 (`nanos.try_into().unwrap_or(0)`); `nanos` of a second or more is a leap
/// second, valid only on second 59 of a minute and below two seconds
/// (chrono `NaiveTime::from_num_seconds_from_midnight_opt`).
pub fn instantFromTimestamp(seconds: i64, nanos: i32) ?Instant {
    if (seconds < timestamp_min_secs or seconds > timestamp_max_secs) return null;
    const n: u32 = if (nanos < 0) 0 else @intCast(nanos);
    if (n >= 2_000_000_000) return null;
    if (n >= 1_000_000_000 and @mod(seconds, 60) != 59) return null;
    return .{ .secs = seconds, .micros = n / 1000 };
}

/// A payload string as Qdrant's `DateTimePayloadType::from_str` reads it
/// (lib/segment/src/types.rs), restricted to the forms below, every one of
/// which Qdrant accepts with the same instant:
///
///   `YYYY-MM-DD`                                  midnight UTC
///   `YYYY-MM-DD[T ]HH:MM`                         UTC
///   `YYYY-MM-DD[T ]HH:MM:SS[.f]`                  UTC
///   `YYYY-MM-DD[Tt ]HH:MM:SS[.f](Z|z|+HH:MM|+HHMM)`
///   `YYYY-MM-DD[T ]HH:MM:SS[.f]+HH`
///
/// with `-` for `+` too, any number of fraction digits (beyond six they are
/// truncated away, as Qdrant's microseconds are), second 60 a leap second,
/// and an offset below 24 hours. The first three are its `NaiveDateTime`
/// formats; the rest are `parse_from_rfc3339`, chrono's relaxed `FromStr`
/// and `%Y-%m-%dT%H:%M:%S%.f%#z`. What chrono also takes and this does not
/// (whitespace around the parts, a `UTC` suffix, U+2212 as the minus, a year
/// that is not four digits) is null, so such a value never matches a
/// datetime range here where Qdrant's would.
pub fn parseDatetime(s: []const u8) ?Instant {
    if (s.len < 10 or s[4] != '-' or s[7] != '-') return null;
    const year = digitsAt(s, 0, 4) orelse return null;
    const month = digitsAt(s, 5, 2) orelse return null;
    const day = digitsAt(s, 8, 2) orelse return null;
    if (month < 1 or month > 12 or day < 1 or day > daysInMonth(year, month)) return null;
    var secs: i64 = daysFromCivil(year, month, day) * 86_400;
    if (s.len == 10) return .{ .secs = secs, .micros = 0 };

    const sep = s[10];
    if (sep != 'T' and sep != 't' and sep != ' ') return null;
    if (s.len < 16 or s[13] != ':') return null;
    const hour = digitsAt(s, 11, 2) orelse return null;
    const minute = digitsAt(s, 14, 2) orelse return null;
    if (hour > 23 or minute > 59) return null;
    secs += @as(i64, hour) * 3600 + @as(i64, minute) * 60;
    // `HH:MM` is only a naive format, and a naive format has a literal `T`.
    if (s.len == 16) return if (sep == 't') null else .{ .secs = secs, .micros = 0 };

    if (s.len < 19 or s[16] != ':') return null;
    var second = digitsAt(s, 17, 2) orelse return null;
    if (second > 60) return null;
    var micros: u32 = 0;
    if (second == 60) {
        second = 59;
        micros = 1_000_000;
    }
    secs += second;
    var pos: usize = 19;
    if (pos < s.len and s[pos] == '.') {
        pos += 1;
        const start = pos;
        var frac: u32 = 0;
        while (pos < s.len and std.ascii.isDigit(s[pos])) : (pos += 1) {
            if (pos - start < 6) frac = frac * 10 + (s[pos] - '0');
        }
        if (pos == start) return null;
        var scale = pos - start;
        while (scale < 6) : (scale += 1) frac *= 10;
        micros += frac;
    }
    if (pos == s.len) return if (sep == 't') null else .{ .secs = secs, .micros = micros };

    const rest = s[pos..];
    if (rest.len == 1 and (rest[0] == 'Z' or rest[0] == 'z')) return .{ .secs = secs, .micros = micros };
    if (rest[0] != '+' and rest[0] != '-') return null;
    const oh = digitsAt(rest, 1, 2) orelse return null;
    const om: u32 = switch (rest.len) {
        3 => if (sep == 't') return null else 0,
        5 => digitsAt(rest, 3, 2) orelse return null,
        6 => if (rest[3] != ':') return null else digitsAt(rest, 4, 2) orelse return null,
        else => return null,
    };
    if (oh > 23 or om > 59) return null;
    const offset: i64 = @as(i64, oh) * 3600 + @as(i64, om) * 60;
    return .{ .secs = if (rest[0] == '+') secs - offset else secs + offset, .micros = micros };
}

fn digitsAt(s: []const u8, at: usize, n: usize) ?u32 {
    if (at + n > s.len) return null;
    var v: u32 = 0;
    for (s[at..][0..n]) |c| {
        if (!std.ascii.isDigit(c)) return null;
        v = v * 10 + (c - '0');
    }
    return v;
}

/// What the shape conditions read from a `Value`, as Qdrant's
/// `check_count_from` (types.rs), `check_is_empty` and `check_is_null`
/// (condition_checker.rs) read the JSON it becomes: null counts 0 values
/// and is empty and null; a list counts its elements, is empty when it has
/// none and null when one of them is; anything else (a struct included)
/// counts 1 and is neither. So `[null]` is null but not empty.
const Shape = struct { count: usize, empty: bool, has_null: bool };

/// Null on malformed bytes, which then match no shape condition, as a
/// malformed value matches no value condition in `valueMatchesAt`.
pub fn valueShape(value: []const u8) ?Shape {
    switch (decode(value) catch return null) {
        .null => return .{ .count = 0, .empty = true, .has_null = true },
        .list => |body| {
            var n: usize = 0;
            var has_null = false;
            var it = Elems.init(body);
            while (it.next() catch return null) |elem| {
                n += 1;
                if (!has_null) has_null = (decode(elem) catch return null) == .null;
            }
            return .{ .count = n, .empty = n == 0, .has_null = has_null };
        },
        else => return .{ .count = 1, .empty = false, .has_null = false },
    }
}

/// A `Value` as Qdrant's decoder (prost) reads it: the last oneof member on
/// the wire wins, a member under a wire type its field does not have makes
/// the whole value malformed (`check_wire_type`), and an unknown field is
/// skipped. No member set is JSON null (`proto_to_json`,
/// lib/api/src/conversions/json.rs: no `kind` is `Value::default()`). A
/// struct or a list is its body's bytes. Every reader of a `Value` goes
/// through here, so they all agree on what it holds. Where prost would
/// merge a struct or a list set twice, this keeps the last one.
pub const Decoded = union(enum) {
    null,
    double: f64,
    integer: i64,
    string: []const u8,
    boolean: bool,
    @"struct": []const u8,
    list: []const u8,
};

pub fn decode(value: []const u8) wire.Error!Decoded {
    var r = wire.Reader.init(value);
    var out: Decoded = .null;
    while (!r.atEnd()) {
        const t = try r.tag();
        const want: wire.WireType = switch (t.field) {
            value_null, value_integer, value_bool => .varint,
            value_double => .fixed64,
            value_string, value_struct, value_list => .length_delimited,
            else => {
                try r.skip(t.wire_type);
                continue;
            },
        };
        if (t.wire_type != want) return error.InvalidWireType;
        out = switch (t.field) {
            value_null => blk: {
                _ = try r.varint();
                break :blk .null;
            },
            value_double => .{ .double = try r.double() },
            value_integer => .{ .integer = @bitCast(try r.varint()) },
            value_string => .{ .string = try r.bytes() },
            value_bool => .{ .boolean = try r.boolean() },
            value_struct => .{ .@"struct" = try r.bytes() },
            value_list => .{ .list = try r.bytes() },
            else => unreachable,
        };
    }
    return out;
}

/// The elements of a `ListValue { repeated Value values = 1; }`, or the
/// entries of a `Struct { map<string, Value> fields = 1; }`: every field 1.
/// One rule for every walk, prost's: another field is skipped, and field 1
/// under a wire type other than length-delimited makes the whole value
/// malformed.
pub const Elems = struct {
    r: wire.Reader,

    pub fn init(body: []const u8) Elems {
        return .{ .r = wire.Reader.init(body) };
    }

    pub fn next(self: *Elems) wire.Error!?[]const u8 {
        while (!self.r.atEnd()) {
            const t = try self.r.tag();
            if (t.field != 1) {
                try self.r.skip(t.wire_type);
                continue;
            }
            if (t.wire_type != .length_delimited) return error.InvalidWireType;
            return try self.r.bytes();
        }
        return null;
    }
};

/// One element a group-by path reaches, as Qdrant's `GroupsAggregator`
/// (lib/shard/src/grouping/aggregator.rs) reads it: each value at the path,
/// a list's elements each one. A string or an integer is a group key; a
/// null, and anything else (a double, a bool, a struct, a list in a list),
/// is not, and the candidate filters' except and any arms tell the two
/// apart (`check_match`, condition_checker.rs).
pub const KeyElem = union(enum) { string: []const u8, integer: i64, null, other };

/// A `Value` as a `KeyElem`; malformed is `other`.
pub fn keyElem(value: []const u8) KeyElem {
    return switch (decode(value) catch return .other) {
        .integer => |v| .{ .integer = v },
        .string => |v| .{ .string = v },
        .null => .null,
        else => .other,
    };
}

/// A `Value`'s number, an integer read as `f64` (`as_f64`); null for any
/// other kind, and for a malformed value.
pub fn valueNumber(value: []const u8) ?f64 {
    return switch (decode(value) catch return null) {
        .integer => |v| @floatFromInt(v),
        .double => |v| v,
        else => null,
    };
}

/// The scalars of a `Value`, and of each element of a list it holds: one
/// level, since a list of lists is not a field's values, so a list inside
/// an element is skipped. A struct or a null is yielded for the caller to
/// skip. A malformed element is an error after the elements before it.
pub const Scalars = struct {
    top: ?Decoded,
    list: ?Elems = null,

    pub fn init(value: []const u8) wire.Error!Scalars {
        const d = try decode(value);
        return switch (d) {
            .list => |body| .{ .top = null, .list = Elems.init(body) },
            else => .{ .top = d },
        };
    }

    pub fn next(self: *Scalars) wire.Error!?Decoded {
        if (self.top) |d| {
            self.top = null;
            return d;
        }
        const l = if (self.list) |*l| l else return null;
        while (try l.next()) |elem| {
            const d = try decode(elem);
            if (d != .list) return d;
        }
        return null;
    }
};

/// The strings of a `RepeatedStrings { repeated string strings = 1; }`;
/// other fields are skipped.
pub const RepeatedStrings = struct {
    r: wire.Reader,

    pub fn init(list: []const u8) RepeatedStrings {
        return .{ .r = wire.Reader.init(list) };
    }

    pub fn next(self: *RepeatedStrings) wire.Error!?[]const u8 {
        while (!self.r.atEnd()) {
            const t = try self.r.tag();
            if (t.field == 1 and t.wire_type == .length_delimited) return try self.r.bytes();
            try self.r.skip(t.wire_type);
        }
        return null;
    }
};

/// The integers of a `RepeatedIntegers { repeated int64 integers = 1; }`,
/// packed (proto3's encoding) or not.
///
/// The field is checked *before* the payload is consumed. Reading the nested
/// blob first and testing the field inside it meant a length-delimited field
/// under some other number was parsed as a run of varints, so malformed bytes
/// in a field this has no interest in abandoned the whole condition instead
/// of being skipped.
pub const RepeatedIntegers = struct {
    r: wire.Reader,
    packed_r: ?wire.Reader = null,

    pub fn init(list: []const u8) RepeatedIntegers {
        return .{ .r = wire.Reader.init(list) };
    }

    pub fn next(self: *RepeatedIntegers) wire.Error!?i64 {
        while (true) {
            if (self.packed_r) |*pr| {
                if (!pr.atEnd()) return @as(i64, @bitCast(try pr.varint()));
                self.packed_r = null;
            }
            if (self.r.atEnd()) return null;
            const t = try self.r.tag();
            if (t.field != 1) {
                try self.r.skip(t.wire_type);
                continue;
            }
            switch (t.wire_type) {
                .varint => return @as(i64, @bitCast(try self.r.varint())),
                .length_delimited => self.packed_r = try self.r.nested(),
                else => try self.r.skip(t.wire_type),
            }
        }
    }
};

/// Walks the framed entries of one point's blob.
pub const BlobIterator = struct {
    buf: []const u8,
    pos: usize = 0,

    pub fn init(blob: []const u8) BlobIterator {
        return .{ .buf = blob };
    }

    pub fn next(self: *BlobIterator) ?[]const u8 {
        if (self.pos >= self.buf.len) return null;
        var r = wire.Reader.init(self.buf[self.pos..]);
        const len = r.varint() catch return null;
        const start = self.pos + r.pos;
        const end = start + @as(usize, @intCast(len));
        if (end > self.buf.len) return null;
        self.pos = end;
        return self.buf[start..end];
    }
};

/// Walks the map entries of a `map<string, Value>` field in a request body:
/// every `field`-numbered length-delimited value in `bytes`, in order. The
/// bytes may hold other fields between entries; they are skipped.
pub const WireEntries = struct {
    r: wire.Reader,
    field: u32,

    pub fn init(bytes: []const u8, field: u32) WireEntries {
        return .{ .r = wire.Reader.init(bytes), .field = field };
    }

    pub fn next(self: *WireEntries) wire.Error!?[]const u8 {
        while (!self.r.atEnd()) {
            const t = try self.r.tag();
            if (t.field == self.field and t.wire_type == .length_delimited) return try self.r.bytes();
            try self.r.skip(t.wire_type);
        }
        return null;
    }
};

const Entry = struct { key: []const u8, value: []const u8 };

/// The key and the `Value` bytes of one map entry, or null when it has no key.
pub fn splitEntry(entry: []const u8) ?Entry {
    var r = wire.Reader.init(entry);
    var key: ?[]const u8 = null;
    var value: []const u8 = &.{};
    while (!r.atEnd()) {
        const t = r.tag() catch return null;
        switch (t.field) {
            entry_key => key = r.bytes() catch return null,
            entry_value => value = r.bytes() catch return null,
            else => r.skip(t.wire_type) catch return null,
        }
    }
    return .{ .key = key orelse return null, .value = value };
}

/// `v` as a protobuf varint at the front of `buf`, which the caller sized for
/// it (`wire.varintSize`). Returns the bytes written.
pub fn writeVarint(buf: []u8, v: u64) usize {
    var w = wire.Writer.init(buf);
    w.varint(v) catch @panic("varint exceeds its buffer");
    return w.pos;
}

/// Bytes the framed form of `entry` occupies.
pub fn framedLen(entry: []const u8) usize {
    return wire.varintSize(entry.len) + entry.len;
}

/// The framed size of the map entries in `entries`, refusing what
/// `Store.set` refuses: malformed wire bytes, or a blob past `max_blob`. It
/// touches nothing, so a caller can check a payload before it mutates
/// anything else (`Collection.upsertWithPayload`).
pub fn framedTotal(entries: []const u8, map_field: u32) !usize {
    var total: usize = 0;
    var it = WireEntries.init(entries, map_field);
    while (try it.next()) |e| total += framedLen(e);
    if (total > max_blob) return error.PayloadTooLarge;
    return total;
}

/// Append `entry` in framed form.
pub fn frameInto(out: *std.ArrayList(u8), alloc: std.mem.Allocator, entry: []const u8) !void {
    var lenbuf: [10]u8 = undefined;
    const n = writeVarint(&lenbuf, entry.len);
    try out.appendSlice(alloc, lenbuf[0..n]);
    try out.appendSlice(alloc, entry);
}

/// A slot packs the blob's arena offset and length: 40 bits of offset
/// (1 TiB of arena) and 24 of length (16 MiB per point). Zero is "no
/// payload", so an empty map and an absent one are the same thing, which is
/// what Qdrant returns for both.
pub const len_bits = 24;

pub const len_mask: u64 = (1 << len_bits) - 1;

pub const max_blob = len_mask;

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const filter_mod = @import("filter.zig");
const Filter = filter_mod.Filter;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const pt = @import("payload_testing.zig");
const keywordFilter = pt.keywordFilter;
const mapBytes = pt.mapBytes;
const rangeFilter = pt.rangeFilter;
const rawEntry = pt.rawEntry;
const testing = std.testing;
const value_mod = @import("value.zig");

test "a range folds its bounds into Qdrant's OrderedFloat order" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    // Inclusive and exclusive ends.
    const gt = Range.fromBounds(null, 1, null, null);
    try testing.expect(!gt.contains(1));
    try testing.expect(gt.contains(1.0000001));
    const gte = Range.fromBounds(null, null, 1, null);
    try testing.expect(gte.contains(1));
    try testing.expect(!gte.contains(0.999));
    const lt = Range.fromBounds(2, null, null, null);
    try testing.expect(!lt.contains(2));
    try testing.expect(lt.contains(1.999));
    const lte = Range.fromBounds(null, null, null, 2);
    try testing.expect(lte.contains(2));
    try testing.expect(!lte.contains(2.001));
    // Combined: the strictest of each side holds, whichever order they came.
    const both = Range.fromBounds(5, 1, 1, 6);
    try testing.expect(!both.contains(1));
    try testing.expect(both.contains(4.5));
    try testing.expect(!both.contains(5));
    const looser_strict = Range.fromBounds(null, 0, 1, null);
    try testing.expect(looser_strict.contains(1));
    // An empty interval admits nothing.
    try testing.expect(!Range.fromBounds(1, 2, null, null).contains(1.5));
    // No bounds: every number, infinities included, as `check_range` with
    // every bound `None`.
    const all = Range{};
    try testing.expect(all.contains(-inf));
    try testing.expect(all.contains(inf));
    try testing.expect(all.contains(0));
    // A NaN value never matches; a NaN bound is OrderedFloat's maximum.
    try testing.expect(!all.contains(nan));
    try testing.expect(Range.fromBounds(nan, null, null, null).contains(1e300));
    try testing.expect(!Range.fromBounds(null, nan, null, null).contains(inf));
    try testing.expect(!Range.fromBounds(null, null, nan, null).contains(inf));
    // `-0.0 == 0.0`.
    try testing.expect(!Range.fromBounds(null, 0.0, null, null).contains(-0.0));
    try testing.expect(Range.fromBounds(null, null, -0.0, null).contains(0.0));
}

test "a datetime string parses to Qdrant's instant in the forms it accepts, and to null otherwise" {
    try testing.expectEqual(@as(i64, 0), daysFromCivil(1970, 1, 1));
    try testing.expectEqual(@as(i64, -1), daysFromCivil(1969, 12, 31));
    try testing.expectEqual(@as(i64, 11017), daysFromCivil(2000, 3, 1));
    const midnight: i64 = 1_704_067_200; // 2024-01-01T00:00:00Z
    const Case = struct { s: []const u8, want: ?Instant };
    const at = struct {
        fn f(secs: i64, micros: u32) ?Instant {
            return .{ .secs = secs, .micros = micros };
        }
    }.f;
    const cases = [_]Case{
        // The naive forms are UTC.
        .{ .s = "2024-01-01", .want = at(midnight, 0) },
        .{ .s = "2024-01-01T10:20", .want = at(midnight + 37_200, 0) },
        .{ .s = "2024-01-01 10:20", .want = at(midnight + 37_200, 0) },
        .{ .s = "2024-01-01T10:20:30", .want = at(midnight + 37_230, 0) },
        .{ .s = "2024-01-01 10:20:30.5", .want = at(midnight + 37_230, 500_000) },
        // Fraction digits past six are truncated, not rounded.
        .{ .s = "2024-01-01T10:20:30.1234567", .want = at(midnight + 37_230, 123_456) },
        .{ .s = "2024-01-01T10:20:30.9999999999Z", .want = at(midnight + 37_230, 999_999) },
        // Offsets: the instant is UTC.
        .{ .s = "2024-01-01T10:20:30Z", .want = at(midnight + 37_230, 0) },
        .{ .s = "2024-01-01t10:20:30z", .want = at(midnight + 37_230, 0) },
        .{ .s = "2024-01-01T01:00:00+01:00", .want = at(midnight, 0) },
        .{ .s = "2023-12-31 22:30:00-0130", .want = at(midnight, 0) },
        .{ .s = "2024-01-01T05:00:00+05", .want = at(midnight, 0) },
        .{ .s = "2024-01-01t01:00:00+0100", .want = at(midnight, 0) },
        .{ .s = "2024-01-01T00:00:00+23:59", .want = at(midnight - 86_340, 0) },
        // A leap second sorts after :59.999999 and before the next minute.
        .{ .s = "2016-12-31T23:59:60Z", .want = at(1_483_228_799, 1_000_000) },
        .{ .s = "2016-12-31 23:59:60.25", .want = at(1_483_228_799, 1_250_000) },
        // Calendar checks.
        .{ .s = "2024-02-29", .want = at(daysFromCivil(2024, 2, 29) * 86_400, 0) },
        .{ .s = "2000-02-29", .want = at(daysFromCivil(2000, 2, 29) * 86_400, 0) },
        .{ .s = "2023-02-29", .want = null },
        .{ .s = "1900-02-29", .want = null },
        .{ .s = "2024-04-31", .want = null },
        .{ .s = "2024-13-01", .want = null },
        .{ .s = "2024-00-10", .want = null },
        .{ .s = "2024-01-01T24:00:00", .want = null },
        .{ .s = "2024-01-01T10:60", .want = null },
        .{ .s = "2024-01-01T10:20:61", .want = null },
        // Not forms Qdrant accepts: an offset without seconds, a naive time
        // with a lowercase `t`, `+HH` after a lowercase `t`, an empty
        // fraction, an offset of a day or more, trailing bytes.
        .{ .s = "2024-01-01T10:20Z", .want = null },
        .{ .s = "2024-01-01t10:20:30", .want = null },
        .{ .s = "2024-01-01t10:20:30+01", .want = null },
        .{ .s = "2024-01-01T10:20:30.", .want = null },
        .{ .s = "2024-01-01T10:20:30+24:00", .want = null },
        .{ .s = "2024-01-01T10:20:30+01:60", .want = null },
        .{ .s = "2024-01-01T10:20:30+1", .want = null },
        .{ .s = "2024-01-01T10:20:30Zx", .want = null },
        .{ .s = "2024-01-01x", .want = null },
        // Forms chrono takes that this does not (doc comment): never a match.
        .{ .s = "2024-01-01T10:20:30 Z", .want = null },
        .{ .s = "2024-01-01T10:20:30UTC", .want = null },
        .{ .s = " 2024-01-01", .want = null },
        .{ .s = "+12024-01-01", .want = null },
        .{ .s = "keyword", .want = null },
        .{ .s = "", .want = null },
    };
    for (cases) |c| {
        const got = parseDatetime(c.s);
        testing.expectEqual(c.want, got) catch |e| {
            std.debug.print("parsing \"{s}\"\n", .{c.s});
            return e;
        };
    }
}

test "a Timestamp bound is read as Qdrant reads it: microseconds, leap seconds, chrono's range" {
    try testing.expectEqual(Instant{ .secs = 10, .micros = 123_456 }, instantFromTimestamp(10, 123_456_789).?);
    // A negative `nanos` is 0.
    try testing.expectEqual(Instant{ .secs = 10, .micros = 0 }, instantFromTimestamp(10, -5).?);
    // A leap second only on second 59, and below two seconds.
    try testing.expectEqual(Instant{ .secs = 59, .micros = 1_500_000 }, instantFromTimestamp(59, 1_500_000_000).?);
    try testing.expectEqual(Instant{ .secs = -1, .micros = 1_000_000 }, instantFromTimestamp(-1, 1_000_000_000).?);
    try testing.expect(instantFromTimestamp(58, 1_000_000_000) == null);
    try testing.expect(instantFromTimestamp(59, 2_000_000_000) == null);
    // `NaiveDate::MIN` is -262143-01-01 (chrono's own serde test).
    try testing.expect(instantFromTimestamp(timestamp_min_secs, 0) != null);
    try testing.expect(instantFromTimestamp(timestamp_min_secs - 1, 0) == null);
    try testing.expect(instantFromTimestamp(timestamp_max_secs, 0) != null);
    try testing.expect(instantFromTimestamp(timestamp_max_secs + 1, 0) == null);
    try testing.expectEqual(@as(i64, 86_399), @mod(timestamp_max_secs, 86_400));
}

test "a double under the wrong wire type makes the value malformed for every reader" {
    // Qdrant's decoder refuses `double_value` under any wire type but fixed64
    // (prost `check_wire_type`), so the whole `Value` is malformed: no number,
    // no match on any arm, and an indexed field refuses it.
    var store = try Store.init(testing.allocator, 2);
    defer store.deinit(testing.allocator);
    var vb: [32]u8 = undefined;
    var vw = wire.Writer.init(&vb);
    try vw.tag(value_double, .varint);
    try vw.varint(3);
    try vw.writeStringField(value_string, "a");
    const value = vw.written();
    try testing.expectEqual(@as(?f64, null), valueNumber(value));
    var e: [64]u8 = undefined;
    var ew = wire.Writer.init(&e);
    try ew.writeStringField(entry_key, "x");
    try ew.tag(entry_value, .length_delimited);
    try ew.varint(value.len);
    try ew.raw(value);
    var m: [128]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{ew.written()}), 3);
    try testing.expect(!store.matches(0, &rangeFilter("x", .{})));
    try testing.expect(!store.matches(0, &keywordFilter("x", "a")));
    try store.createIndex(testing.allocator, "y", .float, 1);
    var e2: [64]u8 = undefined;
    var ew2 = wire.Writer.init(&e2);
    try ew2.writeStringField(entry_key, "y");
    try ew2.tag(entry_value, .length_delimited);
    try ew2.varint(value.len);
    try ew2.raw(value);
    try testing.expectError(error.InvalidWireType, store.set(testing.allocator, 1, mapBytes(&m, &.{ew2.written()}), 3));
}

test "an integer, string or bool under the wrong wire type makes the value malformed for every reader" {
    // prost refuses each the way it refuses a double (`check_wire_type`):
    // no number, no key, no match on any arm, and an indexed field refuses it.
    const Case = struct { field: u32, wt: wire.WireType };
    const cases = [_]Case{
        .{ .field = value_integer, .wt = .length_delimited },
        .{ .field = value_string, .wt = .varint },
        .{ .field = value_bool, .wt = .fixed64 },
    };
    for (cases) |cs| {
        var vb: [32]u8 = undefined;
        var vw = wire.Writer.init(&vb);
        try vw.tag(cs.field, cs.wt);
        switch (cs.wt) {
            .varint => try vw.varint(7),
            .fixed64 => try vw.fixed64(7),
            else => try vw.writeStringField(1, "a"),
        }
        try vw.writeStringField(value_string, "a");
        const value = vw.written();
        try testing.expectEqual(@as(?f64, null), valueNumber(value));
        try testing.expect(value_mod.keyElem(value) == .other);
        try testing.expect(value_mod.valueShape(value) == null);

        var store = try Store.init(testing.allocator, 2);
        defer store.deinit(testing.allocator);
        var m: [128]u8 = undefined;
        var e: [64]u8 = undefined;
        try store.set(testing.allocator, 0, mapBytes(&m, &.{rawEntry(&e, "x", value)}), 3);
        try testing.expect(!store.matches(0, &keywordFilter("x", "a")));
        var bf = Filter{};
        try bf.add(.must, .{ .key = "x", .match = .{ .boolean = true } });
        try testing.expect(!store.matches(0, &bf));
        try store.createIndex(testing.allocator, "y", .keyword, 1);
        try testing.expectError(error.InvalidWireType, store.set(testing.allocator, 1, mapBytes(&m, &.{rawEntry(&e, "y", value)}), 3));
    }
}

test "a value setting its oneof twice is its last member for every reader, as prost keeps it" {
    // `string_value: "a"` then `integer_value: 5`: an integer, and only one.
    var vb: [32]u8 = undefined;
    var vw = wire.Writer.init(&vb);
    try vw.writeStringField(value_string, "a");
    try vw.writeVarintFieldAlways(value_integer, 5);
    const value = vw.written();
    try testing.expectEqual(@as(?f64, 5), valueNumber(value));
    try testing.expectEqual(@as(i64, 5), value_mod.keyElem(value).integer);

    var store = try Store.init(testing.allocator, 2);
    defer store.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{rawEntry(&e, "x", value)}), 3);
    try testing.expect(!store.matches(0, &keywordFilter("x", "a")));
    var inf = Filter{};
    try inf.add(.must, .{ .key = "x", .match = .{ .integer = 5 } });
    try testing.expect(store.matches(0, &inf));

    // An index holds the integer alone.
    try store.createIndex(testing.allocator, "y", .keyword, 1);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{rawEntry(&e, "y", value)}), 3);
    try testing.expectEqual(@as(usize, 0), store.field("y").?.index.keyword.count());

    // A list then a string: the string, not the list's elements.
    var lb: [64]u8 = undefined;
    var lw = wire.Writer.init(&lb);
    const list = try lw.beginNested(value_list, 1);
    const el = try lw.beginNested(1, 1);
    try lw.writeStringField(value_string, "b");
    try lw.endNested(el);
    try lw.endNested(list);
    try lw.writeStringField(value_string, "c");
    const lv = lw.written();
    try store.set(testing.allocator, 0, mapBytes(&m, &.{rawEntry(&e, "x", lv)}), 3);
    try testing.expect(!store.matches(0, &keywordFilter("x", "b")));
    try testing.expect(store.matches(0, &keywordFilter("x", "c")));
    try testing.expectEqual(@as(usize, 1), value_mod.valueShape(lv).?.count);
}
