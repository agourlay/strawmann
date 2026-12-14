//! Filters and their conditions, and how a payload blob matches them (split
//! out of `payload.zig`, which re-exports these names).

const std = @import("std");
const text = @import("../text/text.zig");
const path_mod = @import("path.zig");
const value_mod = @import("value.zig");

const DatetimeRange = value_mod.DatetimeRange;
const PathError = path_mod.PathError;
const PathStep = path_mod.PathStep;
const Range = value_mod.Range;
const RepeatedIntegers = value_mod.RepeatedIntegers;
const RepeatedStrings = value_mod.RepeatedStrings;
const Elems = value_mod.Elems;
const Scalars = value_mod.Scalars;
const decode = value_mod.decode;
const keyElem = value_mod.keyElem;
const max_path_steps = path_mod.max_path_steps;
const parseDatetime = value_mod.parseDatetime;
const parsePath = path_mod.parsePath;
const valueNumber = value_mod.valueNumber;
const valueShape = value_mod.valueShape;
const visitPath = path_mod.visitPath;

/// One `Match`, the part of `FieldCondition` this engine evaluates.
///
/// `Match { oneof match_value { string keyword = 1; int64 integer = 2;
/// bool boolean = 3; string text = 4; RepeatedStrings keywords = 5;
/// RepeatedIntegers integers = 6; ... } }` (VERIFIED, points.proto). `text`,
/// `phrase`, `prefix` and the `except_*` forms are refused by name at decode.
pub const Match = union(enum) {
    keyword: []const u8,
    integer: i64,
    boolean: bool,
    /// The bytes of a `RepeatedStrings { repeated string strings = 1; }`:
    /// any one of them matching is a match (`match_any`).
    keywords: []const u8,
    /// The bytes of a `RepeatedIntegers { repeated int64 integers = 1; }`.
    integers: []const u8,
    /// `FieldCondition.range`, which is not a `Match` on the wire but
    /// evaluates like one: per value, any list element matching.
    range: Range,
    /// `FieldCondition.datetime_range`: per value, any list element that is
    /// a string Qdrant parses as a datetime and falls in the range.
    datetime: DatetimeRange,
    /// `FieldCondition.values_count`. This and the two below look at a
    /// value's shape, not at its elements, and decide a missing field too.
    values_count: ValuesCount,
    /// `FieldCondition.is_empty`: any value the path reaches is (or is not)
    /// empty, as `check_field_condition` (query_checker.rs) ORs
    /// `FieldCondition::check` over them.
    is_empty: bool,
    /// `FieldCondition.is_null`, and `Condition.is_null` as `true`: the two
    /// agree, since `check_is_null` (lib/segment/src/common/utils.rs) is an
    /// any-of too.
    is_null: bool,
    /// `Condition.is_empty`: every value the path reaches is empty, none
    /// included (`check_is_empty`, lib/segment/src/common/utils.rs, an
    /// all-of). It differs from `is_empty = true` only where a path reaches
    /// several values, `[1, null]` through `a[]` say.
    all_empty,
    /// `Match.text`, `phrase` and `text_any`: full-text matches on a string
    /// value (`textMatches`).
    text: TextMatch,
};

/// Which full-text match: every query token (`text`), any (`text_any`), or
/// all of them consecutive and in order (`phrase`).
pub const TextKind = enum { all, any, phrase };

/// A full-text match, as Qdrant answers it: the query and the stored string
/// are tokenized alike and their tokens compared. With a text index on the
/// field both go through the index's tokenizer (`Store.bindText`), without
/// one through Qdrant's default, `word` lowercased
/// (`DEFAULT_UNINDEXED_TEXT_TOKENIZER`, condition_checker.rs). A query with
/// no token matches nothing. The `word` tokenizer tokenizes documents,
/// queries and phrases the same way, so one iterator serves all three.
pub const TextMatch = struct {
    query: []const u8,
    kind: TextKind,
    opts: text.tokenizer.Options = .{},
    /// Bound to a text index: as Qdrant's index reads a field, every string
    /// the path reaches is one document (an array's elements together, a
    /// phrase never spanning two), where unindexed each string is matched
    /// alone (`ValueChecker` per element).
    indexed: bool = false,
};

/// The most tokens a full-text match's query may have: they are a bitmask
/// in `TextMatcher`. Refused past this at decode.
pub const max_text_query_tokens = 64;

/// The most bytes of query tokens `TextMatcher` holds.
pub const max_text_query_bytes = 2048;

/// A full-text match fed one string at a time. The tokenizer lowercases and
/// stems into scratch, which a token past 1 KiB spills to the page
/// allocator; otherwise nothing is allocated.
pub const TextMatcher = struct {
    tm: TextMatch,
    // SAFETY: only the bytes behind the first `nq` tokens are read.
    qbuf: [2 * max_text_query_bytes]u8 = undefined,
    // SAFETY: only the first `nq` entries are read.
    qtok: [max_text_query_tokens][]const u8 = undefined,
    nq: usize = 0,
    /// `all`: which query tokens were seen. `phrase`: shift-and, bit j set
    /// when the last j + 1 tokens are the phrase's first j + 1.
    state: u64 = 0,

    /// Tokenize the query. A query with no token, or one that does not fit,
    /// leaves `nq` 0, which matches nothing.
    pub fn init(self: *TextMatcher, tm: TextMatch) void {
        self.* = .{ .tm = tm };
        if (tm.kind == .phrase and tm.indexed and !tm.opts.phrase_matching) return;
        // SAFETY: an allocator's backing store, written before it is read.
        var scratch: [2048]u8 = undefined;
        var bfa = std.heap.BufferFirstAllocator.init(&scratch, std.heap.page_allocator);
        var it = text.tokenizer.TokenIterator.init(bfa.allocator(), tm.opts, tm.query);
        defer it.deinit();
        var used: usize = 0;
        var n: usize = 0;
        while (it.next() catch return) |t| {
            if (n == self.qtok.len or used + t.len > self.qbuf.len) return;
            @memcpy(self.qbuf[used..][0..t.len], t);
            self.qtok[n] = self.qbuf[used..][0..t.len];
            used += t.len;
            n += 1;
        }
        self.nq = n;
    }

    /// Feed one string; true once the match holds.
    pub fn feed(self: *TextMatcher, doc: []const u8) bool {
        const nq = self.nq;
        if (nq == 0) return false;
        const full: u64 = if (nq == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(nq)) - 1;
        const last: u64 = @as(u64, 1) << @intCast(nq - 1);
        // A phrase does not continue across strings.
        if (self.tm.kind == .phrase) self.state = 0;
        // SAFETY: an allocator's backing store, written before it is read.
        var scratch: [2048]u8 = undefined;
        var bfa = std.heap.BufferFirstAllocator.init(&scratch, std.heap.page_allocator);
        var it = text.tokenizer.TokenIterator.init(bfa.allocator(), self.tm.opts, doc);
        defer it.deinit();
        while (it.next() catch return false) |t| {
            var eq: u64 = 0;
            for (self.qtok[0..nq], 0..) |q, j| {
                if (std.mem.eql(u8, q, t)) eq |= @as(u64, 1) << @intCast(j);
            }
            switch (self.tm.kind) {
                .any => if (eq != 0) return true,
                .all => {
                    self.state |= eq;
                    if (self.state == full) return true;
                },
                .phrase => {
                    self.state = ((self.state << 1) | 1) & eq;
                    if (self.state & last != 0) return true;
                },
            }
        }
        return false;
    }
};

/// Whether the string `doc` alone satisfies `tm`.
pub fn textMatches(doc: []const u8, tm: TextMatch) bool {
    // SAFETY: `init` writes every field.
    var m: TextMatcher = undefined;
    m.init(tm);
    return m.feed(doc);
}

/// `ValuesCount { optional uint64 lt = 1; gt = 2; gte = 3; lte = 4; }`
/// (VERIFIED, qdrant_common.proto), folded into `[lo, hi)`. `u65` so that
/// `gt = 2^64 - 1` and `lte = 2^64 - 1` fold without overflow; the count it
/// is compared with is a `usize`, as Qdrant's (`ValuesCount::check_count`,
/// lib/segment/src/types.rs, every bound ANDed).
pub const ValuesCount = struct {
    lo: u65 = 0,
    hi: u65 = std.math.maxInt(u65),

    pub fn fromBounds(lt: ?u64, gt: ?u64, gte: ?u64, lte: ?u64) ValuesCount {
        var v = ValuesCount{};
        if (gt) |x| v.lo = @max(v.lo, @as(u65, x) + 1);
        if (gte) |x| v.lo = @max(v.lo, x);
        if (lt) |x| v.hi = @min(v.hi, x);
        if (lte) |x| v.hi = @min(v.hi, @as(u65, x) + 1);
        return v;
    }

    pub fn contains(self: ValuesCount, n: usize) bool {
        return n >= self.lo and n < self.hi;
    }
};

/// A condition's steps after its first key, as a span of its filter's.
pub const StepSpan = struct { start: u8 = 0, len: u8 = 0 };

pub const Condition = struct {
    /// The top-level key: the path's first key, unquoted, once the filter
    /// holds it (`Filter.addPath`).
    key: []const u8,
    /// The rest of the path, in `Filter.steps`. Empty for a top-level key,
    /// the common case and the fast one.
    rest: StepSpan = .{},
    match: Match,
    /// A `FieldCondition` carrying a `match` and a `range` or a
    /// `datetime_range` too: Qdrant admits a value any of them admits
    /// (`ValueChecker for FieldCondition`, condition_checker.rs, ORs them).
    /// Only a `range` or a `datetime_range`. Rare enough that no index
    /// answers it; `cheapestMust` passes over it and the blobs decide.
    or_match: ?Match = null,
};

/// Conditions per clause. bfb's W12 sends one; the bound exists so a
/// decoded filter is a fixed-size value on the handler's stack (§6.3: no
/// allocation on the query path) rather than a list.
pub const max_conditions = 16;

/// A decoded `Filter { should = 1; must = 2; must_not = 3; }`, borrowed from
/// the request body it was decoded from.
///
/// Semantics are Qdrant's: every `must` holds, no `must_not` holds, and when
/// `should` is non-empty at least one of them holds.
pub const Filter = struct {
    // SAFETY: only the first `must_len` entries are read.
    must: [max_conditions]Condition = undefined,
    must_len: usize = 0,
    // SAFETY: only the first `must_not_len` entries are read.
    must_not: [max_conditions]Condition = undefined,
    must_not_len: usize = 0,
    // SAFETY: only the first `should_len` entries are read.
    should: [max_conditions]Condition = undefined,
    should_len: usize = 0,
    /// Every condition's path steps, each condition's a `StepSpan` of them.
    /// Indexed rather than sliced so the filter stays a value it is safe to
    /// copy.
    // SAFETY: only the first `steps_len` entries are read.
    steps: [max_path_steps]PathStep = undefined,
    steps_len: usize = 0,

    pub const Clause = enum { must, must_not, should };

    pub fn add(self: *Filter, clause: Clause, c: Condition) error{TooManyConditions}!void {
        const arr, const len = switch (clause) {
            .must => .{ &self.must, &self.must_len },
            .must_not => .{ &self.must_not, &self.must_not_len },
            .should => .{ &self.should, &self.should_len },
        };
        if (len.* >= max_conditions) return error.TooManyConditions;
        arr[len.*] = c;
        len.* += 1;
    }

    /// `add`, with `c.key` read as Qdrant reads a condition key: a JSON
    /// path (`json_path_from_proto`, lib/api/src/conversions/json.rs:44),
    /// parsed once here so that no point re-parses it. The steps borrow the
    /// key's bytes.
    pub fn addPath(self: *Filter, clause: Clause, c: Condition) (error{TooManyConditions} || PathError)!void {
        const p = try parsePath(c.key, self.steps[self.steps_len..]);
        var keyed = c;
        keyed.key = p.first;
        keyed.rest = .{ .start = @intCast(self.steps_len), .len = @intCast(p.steps) };
        try self.add(clause, keyed);
        self.steps_len += p.steps;
    }

    /// `c`'s steps after its first key.
    pub fn restOf(self: *const Filter, c: Condition) []const PathStep {
        return self.steps[c.rest.start..][0..c.rest.len];
    }

    /// Whether any condition is a full-text match, which `Store.bindText`
    /// binds to its field's tokenizer.
    pub fn hasText(self: *const Filter) bool {
        for ([_][]const Condition{ self.musts(), self.mustNots(), self.shoulds() }) |cs| {
            for (cs) |c| if (c.match == .text) return true;
        }
        return false;
    }

    pub fn isEmpty(self: *const Filter) bool {
        return self.must_len == 0 and self.must_not_len == 0 and self.should_len == 0;
    }

    pub fn musts(self: *const Filter) []const Condition {
        return self.must[0..self.must_len];
    }
    pub fn mustNots(self: *const Filter) []const Condition {
        return self.must_not[0..self.must_not_len];
    }
    pub fn shoulds(self: *const Filter) []const Condition {
        return self.should[0..self.should_len];
    }

    /// Whether a framed blob satisfies the filter.
    pub fn matchesBlob(self: *const Filter, blob: []const u8) bool {
        for (self.musts()) |c| if (!conditionMatches(blob, c, self.restOf(c))) return false;
        for (self.mustNots()) |c| if (conditionMatches(blob, c, self.restOf(c))) return false;
        if (self.should_len > 0) {
            for (self.shoulds()) |c| if (conditionMatches(blob, c, self.restOf(c))) return true;
            return false;
        }
        return true;
    }
};

/// Whether any value the condition's path reaches in the blob matches
/// `c.match`, as `check_field_condition` (query_checker.rs:203) ORs
/// `FieldCondition::check` over `get_value`'s values.
///
/// A path that reaches no value matches only what `missingMatches` says,
/// which for a value match is nothing: that is what makes `must_not` on an
/// absent key true and `must` on one false, as in Qdrant.
fn conditionMatches(blob: []const u8, c: Condition, rest: []const PathStep) bool {
    if (c.match == .all_empty) {
        // Every value empty: no value is not.
        var v = ConditionVisitor{ .match = .{ .is_empty = false } };
        return !visitPath(blob, c.key, rest, &v);
    }
    if (c.match == .text and c.match.text.indexed) {
        // SAFETY: its one field is `init`ed on the next line.
        var v: IndexedTextVisitor = undefined;
        v.m.init(c.match.text);
        return visitPath(blob, c.key, rest, &v);
    }
    var v = ConditionVisitor{ .match = c.match, .or_match = c.or_match };
    if (visitPath(blob, c.key, rest, &v)) return true;
    return !v.present and missingMatches(c.match);
}

/// An indexed full-text match: every string the path reaches, an array's
/// elements included, fed to one matcher, as Qdrant's index holds them as
/// one document.
const IndexedTextVisitor = struct {
    m: TextMatcher,

    pub fn visit(self: *IndexedTextVisitor, value: []const u8) bool {
        var it = Scalars.init(value) catch return false;
        while (it.next() catch return false) |d| {
            if (d == .string and self.m.feed(d.string)) return true;
        }
        return false;
    }
};

const ConditionVisitor = struct {
    match: Match,
    or_match: ?Match = null,
    present: bool = false,

    pub fn visit(self: *ConditionVisitor, value: []const u8) bool {
        self.present = true;
        if (valueMatches(value, self.match)) return true;
        if (self.or_match) |m| if (valueMatches(value, m)) return true;
        return false;
    }
};

/// A missing field, as Qdrant's `FieldCondition::check_empty`
/// (condition_checker.rs) answers it: zero values, empty, and not null.
fn missingMatches(m: Match) bool {
    return switch (m) {
        .values_count => |vc| vc.contains(0),
        .is_empty => |want| want,
        .is_null => |want| !want,
        else => false,
    };
}

/// Whether one `Value` matches, descending one level into a `ListValue` so a
/// multi-valued keyword field (`["a", "b"]`) matches either. The shape
/// conditions look at the whole value instead: Qdrant's
/// `FieldCondition::check` tests them on the value before (and instead of)
/// the per-element `_check`.
fn valueMatches(value: []const u8, m: Match) bool {
    switch (m) {
        .values_count, .is_empty, .is_null => {
            const s = valueShape(value) orelse return false;
            return switch (m) {
                .values_count => |vc| vc.contains(s.count),
                .is_empty => |want| s.empty == want,
                .is_null => |want| s.has_null == want,
                else => unreachable,
            };
        },
        else => return valueMatchesAt(value, m),
    }
}

/// What a formula reads at a payload path (`FormulaScorer`'s
/// `get_payload_value`): Qdrant collects the values there, a list's
/// elements each one, and takes a single one as the variable; none is
/// missing, and several, or one that is not a number, is not a number.
pub const NumberAt = union(enum) { missing, number: f64, not_number };

pub fn numberAt(blob: []const u8, c: Condition, rest: []const PathStep) NumberAt {
    const Visitor = struct {
        count: usize = 0,
        last: ?f64 = null,

        pub fn visit(self: *@This(), value: []const u8) bool {
            const d = decode(value) catch {
                self.add(null);
                return false;
            };
            if (d != .list) {
                self.add(valueNumber(value));
                return false;
            }
            var it = Elems.init(d.list);
            while (it.next() catch return false) |elem| self.add(valueNumber(elem));
            return false;
        }

        fn add(self: *@This(), n: ?f64) void {
            self.count += 1;
            self.last = n;
        }
    };
    var v = Visitor{};
    _ = visitPath(blob, c.key, rest, &v);
    return switch (v.count) {
        0 => .missing,
        1 => if (v.last) |n| .{ .number = n } else .not_number,
        else => .not_number,
    };
}

/// Which key kinds a payload index holds (`Store.keyIndexKinds`).
pub const KeyKinds = struct { strings: bool = false, integers: bool = false };

/// Call `visitor.elem(e)` for every element `c`'s path reaches in `blob`,
/// until it returns true; true when it did.
pub fn forEachKeyElem(blob: []const u8, c: Condition, rest: []const PathStep, visitor: anytype) bool {
    const Visitor = struct {
        inner: @TypeOf(visitor),

        pub fn visit(self: *@This(), value: []const u8) bool {
            const d = decode(value) catch return self.inner.elem(.other);
            if (d != .list) return self.inner.elem(keyElem(value));
            var it = Elems.init(d.list);
            while (it.next() catch return false) |elem| {
                // A list in a list is no key: `keyElem` reads it as `other`.
                if (self.inner.elem(keyElem(elem))) return true;
            }
            return false;
        }
    };
    var v = Visitor{ .inner = visitor };
    return visitPath(blob, c.key, rest, &v);
}

/// `Condition.is_empty` on `c`'s path: every value it reaches is empty,
/// none included. Group candidates are the points where it does not hold.
pub fn allEmptyAt(blob: []const u8, c: Condition, rest: []const PathStep) bool {
    var empty = c;
    empty.match = .all_empty;
    return conditionMatches(blob, empty, rest);
}

/// Whether `blob` satisfies every condition in `filter.must[start..][0..len]`:
/// one formula condition, which a nested filter may make several.
pub fn mustRangeMatches(blob: []const u8, filter: *const Filter, start: usize, len: usize) bool {
    for (filter.must[start..][0..len]) |c| {
        if (!conditionMatches(blob, c, filter.restOf(c))) return false;
    }
    return true;
}

/// Whether one of a `Value`'s scalars matches, a list's elements each one
/// (`Scalars`), so a multi-valued keyword field (`["a", "b"]`) matches
/// either. A malformed value matches nothing past the fault.
fn valueMatchesAt(value: []const u8, m: Match) bool {
    var it = Scalars.init(value) catch return false;
    while (it.next() catch return false) |d| {
        switch (d) {
            .string => |s| switch (m) {
                .keyword => |k| if (std.mem.eql(u8, s, k)) return true,
                .keywords => |list| if (repeatedStringsContain(list, s)) return true,
                // `Range<DateTimePayloadType>::check_match`: a string
                // that does not parse is no match.
                .datetime => |dr| if (parseDatetime(s)) |v| if (dr.contains(v)) return true,
                .text => |tm| if (textMatches(s, tm)) return true,
                else => {},
            },
            .integer => |v| switch (m) {
                .integer => |i| if (v == i) return true,
                .integers => |list| if (repeatedIntegersContain(list, v)) return true,
                // `as_f64`, as Qdrant compares an integer to a range.
                .range => |rg| if (rg.contains(@floatFromInt(v))) return true,
                else => {},
            },
            .double => |v| switch (m) {
                .range => |rg| if (rg.contains(v)) return true,
                else => {},
            },
            .boolean => |b| switch (m) {
                .boolean => |want| if (b == want) return true,
                else => {},
            },
            else => {},
        }
    }
    return false;
}

fn repeatedStringsContain(list: []const u8, s: []const u8) bool {
    var it = RepeatedStrings.init(list);
    while (it.next() catch return false) |x| if (std.mem.eql(u8, x, s)) return true;
    return false;
}

fn repeatedIntegersContain(list: []const u8, v: i64) bool {
    var it = RepeatedIntegers.init(list);
    while (it.next() catch return false) |x| if (x == v) return true;
    return false;
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const Instant = value_mod.Instant;
const KeyElem = value_mod.KeyElem;
const pt = @import("payload_testing.zig");
const Num = pt.Num;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const entryBytes = pt.entryBytes;
const entry_key = value_mod.entry_key;
const entry_value = value_mod.entry_value;
const keywordFilter = pt.keywordFilter;
const mapBytes = pt.mapBytes;
const rangeFilter = pt.rangeFilter;
const rawEntry = pt.rawEntry;
const testBit = store_mod.testBit;
const testing = std.testing;
const value_bool = value_mod.value_bool;
const value_double = value_mod.value_double;
const value_integer = value_mod.value_integer;
const value_list = value_mod.value_list;
const value_null = value_mod.value_null;
const value_string = value_mod.value_string;
const wire = @import("../wire.zig");
const writeNum = pt.writeNum;

test "must, must_not and should evaluate against the blob with Qdrant's semantics" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var e3: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    const a = entryBytes(&e1, "a", value_string, "red");
    const n = entryBytes(&e2, "n", value_integer, 42);
    const b = entryBytes(&e3, "b", value_bool, true);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{ a, n, b }), 3);

    try testing.expect(store.matches(0, &keywordFilter("a", "red")));
    try testing.expect(!store.matches(0, &keywordFilter("a", "blue")));
    // A key the point does not carry matches nothing.
    try testing.expect(!store.matches(0, &keywordFilter("zzz", "red")));
    // Types do not coerce: the integer 42 is not the keyword "42".
    try testing.expect(!store.matches(0, &keywordFilter("n", "42")));

    var f = Filter{};
    try f.add(.must, .{ .key = "n", .match = .{ .integer = 42 } });
    try f.add(.must, .{ .key = "b", .match = .{ .boolean = true } });
    try testing.expect(store.matches(0, &f));
    try f.add(.must_not, .{ .key = "a", .match = .{ .keyword = "red" } });
    try testing.expect(!store.matches(0, &f));

    // `should`: at least one when any is given.
    var s = Filter{};
    try s.add(.should, .{ .key = "a", .match = .{ .keyword = "blue" } });
    try testing.expect(!store.matches(0, &s));
    try s.add(.should, .{ .key = "a", .match = .{ .keyword = "red" } });
    try testing.expect(store.matches(0, &s));

    // `must_not` alone on an absent key holds; an empty filter admits all.
    var mn = Filter{};
    try mn.add(.must_not, .{ .key = "zzz", .match = .{ .keyword = "x" } });
    try testing.expect(store.matches(0, &mn));
    try testing.expect(store.matches(1, &Filter{}));
    try testing.expect(!store.matches(1, &keywordFilter("a", "red")));
}

test "match_any over a RepeatedStrings and a list-valued field" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    // `{ tags: ["x", "y"] }`: a ListValue of two string Values.
    var ebuf: [128]u8 = undefined;
    var w = wire.Writer.init(&ebuf);
    try w.writeStringField(entry_key, "tags");
    const val = try w.beginNested(entry_value, 2);
    const list = try w.beginNested(value_list, 2);
    for ([_][]const u8{ "x", "y" }) |s| {
        const v = try w.beginNested(1, 2);
        try w.writeStringField(value_string, s);
        try w.endNested(v);
    }
    try w.endNested(list);
    try w.endNested(val);
    var m: [256]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{w.written()}), 3);

    try testing.expect(store.matches(0, &keywordFilter("tags", "y")));
    try testing.expect(!store.matches(0, &keywordFilter("tags", "z")));

    // `RepeatedStrings { strings = ["q", "x"] }`.
    var rs: [32]u8 = undefined;
    var rw = wire.Writer.init(&rs);
    try rw.writeStringField(1, "q");
    try rw.writeStringField(1, "x");
    var f = Filter{};
    try f.add(.must, .{ .key = "tags", .match = .{ .keywords = rw.written() } });
    try testing.expect(store.matches(0, &f));

    // And the index sees both list elements.
    try store.createIndex(testing.allocator, "tags", .keyword, 1);
    var bits: [1]u64 = undefined;
    const sel = store.select(&keywordFilter("tags", "x"), &bits, 1).?;
    try testing.expectEqual(@as(usize, 1), sel.count);
    try testing.expect(testBit(&bits, 0));
    try testing.expectEqual(@as(usize, 1), store.select(&f, &bits, 1).?.count);
}

test "group keys: strings and integers each a key, a list's elements each one, the rest not" {
    // `{ g: ["x", 7, -3, null, 1.5, ["n"]] }` and `{ e: [] }`.
    var ebuf: [256]u8 = undefined;
    var w = wire.Writer.init(&ebuf);
    try w.writeStringField(entry_key, "g");
    const val = try w.beginNested(entry_value, 2);
    const list = try w.beginNested(value_list, 2);
    {
        const v = try w.beginNested(1, 1);
        try w.writeStringField(value_string, "x");
        try w.endNested(v);
    }
    for ([_]i64{ 7, -3 }) |n| {
        const v = try w.beginNested(1, 1);
        try w.writeVarintFieldAlways(value_integer, @bitCast(n));
        try w.endNested(v);
    }
    {
        const v = try w.beginNested(1, 1);
        try w.writeVarintFieldAlways(value_null, 0);
        try w.endNested(v);
    }
    {
        const v = try w.beginNested(1, 1);
        try w.writeDoubleField(value_double, 1.5);
        try w.endNested(v);
    }
    {
        const v = try w.beginNested(1, 1);
        const inner = try w.beginNested(value_list, 1);
        const iv = try w.beginNested(1, 1);
        try w.writeStringField(value_string, "n");
        try w.endNested(iv);
        try w.endNested(inner);
        try w.endNested(v);
    }
    try w.endNested(list);
    try w.endNested(val);
    const g = w.written();
    var ebuf2: [32]u8 = undefined;
    var w2 = wire.Writer.init(&ebuf2);
    try w2.writeStringField(entry_key, "e");
    const val2 = try w2.beginNested(entry_value, 1);
    const empty = try w2.beginNested(value_list, 1);
    try w2.endNested(empty);
    try w2.endNested(val2);
    var m: [512]u8 = undefined;
    var store = try Store.init(testing.allocator, 2);
    defer store.deinit(testing.allocator);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{ g, w2.written() }), 3);
    const blob = store.get(0);

    const Collect = struct {
        got: [8]KeyElem = @splat(.null),
        n: usize = 0,
        pub fn elem(self: *@This(), e: KeyElem) bool {
            self.got[self.n] = e;
            self.n += 1;
            return false;
        }
    };
    var c = Collect{};
    try testing.expect(!forEachKeyElem(blob, .{ .key = "g", .match = .all_empty }, &.{}, &c));
    try testing.expectEqual(@as(usize, 6), c.n);
    try testing.expectEqualStrings("x", c.got[0].string);
    try testing.expectEqual(@as(i64, 7), c.got[1].integer);
    try testing.expectEqual(@as(i64, -3), c.got[2].integer);
    try testing.expect(c.got[3] == .null);
    try testing.expect(c.got[4] == .other);
    try testing.expect(c.got[5] == .other);

    // An empty list and an absent key are empty; a list with elements is not.
    try testing.expect(!allEmptyAt(blob, .{ .key = "g", .match = .all_empty }, &.{}));
    try testing.expect(allEmptyAt(blob, .{ .key = "e", .match = .all_empty }, &.{}));
    try testing.expect(allEmptyAt(blob, .{ .key = "zzz", .match = .all_empty }, &.{}));
}

test "a full-text match: every token, any token, or the phrase in order, as Qdrant's word tokenizer reads them" {
    const doc = "The quick, brown Fox jumps over the lazy dog.";
    const Case = struct { q: []const u8, kind: TextKind, want: bool };
    for ([_]Case{
        // Lowercased, punctuation split away, order free.
        .{ .q = "fox QUICK", .kind = .all, .want = true },
        .{ .q = "fox cat", .kind = .all, .want = false },
        .{ .q = "fox cat", .kind = .any, .want = true },
        .{ .q = "cat bird", .kind = .any, .want = false },
        // A phrase is consecutive and in order.
        .{ .q = "brown fox", .kind = .phrase, .want = true },
        .{ .q = "fox brown", .kind = .phrase, .want = false },
        .{ .q = "quick fox", .kind = .phrase, .want = false },
        .{ .q = "lazy dog", .kind = .phrase, .want = true },
        // A query with no token matches nothing, whatever the kind.
        .{ .q = " ,. ", .kind = .all, .want = false },
        .{ .q = "", .kind = .any, .want = false },
        .{ .q = "", .kind = .phrase, .want = false },
    }) |c| {
        try testing.expectEqual(c.want, textMatches(doc, .{ .query = c.q, .kind = c.kind }));
    }
    // A repeated token: the phrase restarts inside a run of it.
    try testing.expect(textMatches("a a a b", .{ .query = "a a b", .kind = .phrase }));
    try testing.expect(!textMatches("a b a b", .{ .query = "a a b", .kind = .phrase }));
    // Without lowercase the case must agree.
    try testing.expect(!textMatches(doc, .{ .query = "fox", .kind = .all, .opts = .{ .lowercase = false } }));
    try testing.expect(textMatches(doc, .{ .query = "Fox", .kind = .all, .opts = .{ .lowercase = false } }));
}

test "a range matches double and integer payloads, any list element, never a missing field" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [128]u8 = undefined;
    var m: [256]u8 = undefined;
    // 0: double 0.5; 1: integer 3; 2: [string, 10, 0.25]; 3: string "4";
    // 4: no `x`; 5: NaN; 6: bool.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e1, "x", value_double, 0.5)}), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e1, "x", value_integer, 3)}), 3);
    {
        var w = wire.Writer.init(&e2);
        try w.writeStringField(entry_key, "x");
        const val = try w.beginNested(entry_value, 2);
        const list = try w.beginNested(value_list, 2);
        const s = try w.beginNested(1, 2);
        try w.writeStringField(value_string, "7");
        try w.endNested(s);
        for ([_]Num{ .{ .int = 10 }, .{ .dbl = 0.25 } }) |n| {
            const v = try w.beginNested(1, 2);
            writeNum(&w, n);
            try w.endNested(v);
        }
        try w.endNested(list);
        try w.endNested(val);
        try store.set(testing.allocator, 2, mapBytes(&m, &.{w.written()}), 3);
    }
    try store.set(testing.allocator, 3, mapBytes(&m, &.{entryBytes(&e1, "x", value_string, "4")}), 3);
    try store.set(testing.allocator, 4, mapBytes(&m, &.{entryBytes(&e1, "y", value_double, 0.5)}), 3);
    try store.set(testing.allocator, 5, mapBytes(&m, &.{entryBytes(&e1, "x", value_double, std.math.nan(f64))}), 3);
    try store.set(testing.allocator, 6, mapBytes(&m, &.{entryBytes(&e1, "x", value_bool, true)}), 3);

    const Case = struct { r: Range, want: [7]bool };
    const cases = [_]Case{
        // Below 1: the double, and the list's 0.25.
        .{ .r = Range.fromBounds(1, null, null, null), .want = .{ true, false, true, false, false, false, false } },
        // At least 3: the integer, and the list's 10.
        .{ .r = Range.fromBounds(null, null, 3, null), .want = .{ false, true, true, false, false, false, false } },
        .{ .r = Range.fromBounds(null, 3, null, null), .want = .{ false, false, true, false, false, false, false } },
        // `(0.5, 3]`: an integer compared as f64, the double's bound excluded.
        .{ .r = Range.fromBounds(null, 0.5, null, 3), .want = .{ false, true, false, false, false, false, false } },
        // No bounds: every numeric value; a string, a bool, NaN and a missing
        // field are not numbers.
        .{ .r = .{}, .want = .{ true, true, true, false, false, false, false } },
    };
    for (cases) |cs| {
        for (cs.want, 0..) |want, off| {
            try testing.expectEqual(want, store.matches(@intCast(off), &rangeFilter("x", cs.r)));
        }
    }
    // must_not on a range holds for the missing field and the NaN; should
    // ORs a range with a keyword match.
    var mn = Filter{};
    try mn.add(.must_not, .{ .key = "x", .match = .{ .range = .{} } });
    for ([_]bool{ false, false, false, true, true, true, true }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &mn));
    }
    var sh = Filter{};
    try sh.add(.should, .{ .key = "x", .match = .{ .range = Range.fromBounds(null, 5, null, null) } });
    try sh.add(.should, .{ .key = "x", .match = .{ .keyword = "4" } });
    for ([_]bool{ false, false, true, true, false, false, false }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &sh));
    }
    // A FieldCondition with both a match and a range admits either.
    var both = Filter{};
    try both.add(.must, .{ .key = "x", .match = .{ .keyword = "4" }, .or_match = .{ .range = Range.fromBounds(null, null, null, 0.5) } });
    for ([_]bool{ true, false, true, true, false, false, false }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &both));
    }
}

/// Encoded `Value`s, by hand: `null_value = 1` (varint), `integer_value =
/// 3`, `string_value = 4`, `struct_value = 6`, `list_value = 7`, a list's
/// elements at `ListValue.values = 1`.
const shape_values = [_][]const u8{
    "\x08\x00", // null
    "", // no kind set: null to Qdrant
    "\x3a\x00", // []
    "\x3a\x04\x0a\x02\x08\x00", // [null]
    "\x3a\x08\x0a\x02\x18\x01\x0a\x02\x08\x00", // [1, null]
    "\x3a\x08\x0a\x02\x18\x01\x0a\x02\x18\x02", // [1, 2]
    "\x22\x01s", // "s"
    "\x32\x09\x0a\x07\x0a\x01b\x12\x02\x08\x00", // {"b": null}
    "\x18\x00", // 0
    "\x3a\x04\x0a\x02\x3a\x00", // [[]]
    "\x3a\x02\x0a\x00", // [<no kind>]
};

/// A store whose point `i < shape_values.len` holds `t` = `shape_values[i]`
/// beside an unrelated key; the next point has only the unrelated key, and
/// the one after it no payload at all.
fn shapeStore() !Store {
    var store = try Store.init(testing.allocator, 16);
    errdefer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    const other = entryBytes(&e2, "o", value_integer, 1);
    for (shape_values, 0..) |v, i| {
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{ rawEntry(&e1, "t", v), other }), 3);
    }
    try store.set(testing.allocator, shape_values.len, mapBytes(&m, &.{other}), 3);
    return store;
}

fn expectAdmits(store: *const Store, clause: Filter.Clause, c: Condition, want: [shape_values.len + 2]bool) !void {
    var f = Filter{};
    try f.add(clause, c);
    for (want, 0..) |w, off| {
        testing.expectEqual(w, store.matches(@intCast(off), &f)) catch |e| {
            std.log.warn("point {d}", .{off});
            return e;
        };
    }
}

test "is_empty, is_null and values_count read a value as Qdrant's checks do, a missing field included" {
    var store = try shapeStore();
    defer store.deinit(testing.allocator);
    const T = true;
    const F = false;
    // Columns: null, no kind, [], [null], [1, null], [1, 2], "s", {"b": null},
    // 0, [[]], [<no kind>], `t` missing, no payload.
    //
    // `check_is_empty`: null or an empty list; missing is empty (`check_empty`
    // returns `is_empty`). `[null]` has an element, so it is not.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_empty = true } }, .{ T, T, T, F, F, F, F, F, F, F, F, T, T });
    // `is_empty: false` is the complement on a present field, and false on a
    // missing one.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_empty = false } }, .{ F, F, F, T, T, T, T, T, T, T, T, F, F });
    // `check_is_null`: null, or a list holding a null; a struct holding one
    // is an object, and a missing field is not null.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_null = true } }, .{ T, T, F, T, T, F, F, F, F, F, T, F, F });
    // `is_null: false` on a missing field holds (`check_empty` returns
    // `!is_null`).
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .is_null = false } }, .{ F, F, T, F, F, T, T, T, T, T, F, T, T });
    // Counts: 0, 0, 0, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = ValuesCount.fromBounds(1, null, null, null) } }, .{ T, T, T, F, F, F, F, F, F, F, F, T, T });
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 2, null) } }, .{ F, F, F, F, T, T, F, F, F, F, F, F, F });
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = ValuesCount.fromBounds(null, 0, null, 1) } }, .{ F, F, F, T, F, F, T, T, T, T, T, F, F });
    // No bounds: every count, so every point.
    try expectAdmits(&store, .must, .{ .key = "t", .match = .{ .values_count = .{} } }, .{ T, T, T, T, T, T, T, T, T, T, T, T, T });
    // must_not negates per point, missing field and absent payload alike.
    try expectAdmits(&store, .must_not, .{ .key = "t", .match = .{ .is_empty = true } }, .{ F, F, F, T, T, T, T, T, T, T, T, F, F });
    try expectAdmits(&store, .must_not, .{ .key = "t", .match = .{ .is_null = true } }, .{ F, F, T, F, F, T, T, T, T, T, F, T, T });
    // should ORs a shape condition with a value match.
    var sh = Filter{};
    try sh.add(.should, .{ .key = "t", .match = .{ .is_null = true } });
    try sh.add(.should, .{ .key = "t", .match = .{ .keyword = "s" } });
    for ([_]bool{ T, T, F, T, T, F, T, F, F, F, T, F, F }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &sh));
    }
}

test "values_count folds its bounds, the u64 ends included" {
    const max = std.math.maxInt(u64);
    try testing.expect(!ValuesCount.fromBounds(null, 2, null, null).contains(2));
    try testing.expect(ValuesCount.fromBounds(null, 2, null, null).contains(3));
    try testing.expect(ValuesCount.fromBounds(null, null, 2, null).contains(2));
    try testing.expect(!ValuesCount.fromBounds(2, null, null, null).contains(2));
    try testing.expect(ValuesCount.fromBounds(null, null, null, 2).contains(2));
    try testing.expect(!ValuesCount.fromBounds(null, null, null, 2).contains(3));
    // `lt: 0` admits nothing, `gt: max` nothing, `lte: max` everything.
    try testing.expect(!ValuesCount.fromBounds(0, null, null, null).contains(0));
    try testing.expect(!ValuesCount.fromBounds(null, max, null, null).contains(max));
    try testing.expect(ValuesCount.fromBounds(null, null, null, max).contains(max));
    // The strictest of each side.
    const both = ValuesCount.fromBounds(5, 1, 0, 9);
    try testing.expect(!both.contains(1) and both.contains(2) and both.contains(4) and !both.contains(5));
}

test "a datetime range matches parsed strings and any list element, never a number or a missing field" {
    var store = try Store.init(testing.allocator, 16);
    defer store.deinit(testing.allocator);
    var e1: [128]u8 = undefined;
    var m: [256]u8 = undefined;
    const strs = [_][]const u8{
        "2024-01-01T00:00:00Z",
        "2024-01-01T01:00:00+01:00", // the same instant
        "2024-01-01", // the same instant
        "", // replaced by a list below
        "not a date",
        "", // an integer below
        "", // missing below
        "2023-12-31T23:59:59.9999999Z",
    };
    for (strs, 0..) |s, i| {
        const entry = switch (i) {
            // ["garbage", "2024-06-01T12:00:00.500000Z"]
            3 => rawEntry(&e1, "d", "\x3a\x2a\x0a\x09\x22\x07garbage\x0a\x1d\x22\x1b2024-06-01T12:00:00.500000Z"),
            5 => entryBytes(&e1, "d", value_integer, 1_704_067_200),
            6 => entryBytes(&e1, "x", value_string, "2024-01-01"),
            else => entryBytes(&e1, "d", value_string, s),
        };
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entry}), 3);
    }
    const midnight = Instant{ .secs = 1_704_067_200, .micros = 0 };
    const last_micro = Instant{ .secs = 1_704_067_199, .micros = 999_999 };
    const Case = struct { clause: Filter.Clause, r: DatetimeRange, want: [8]bool };
    const cases = [_]Case{
        .{ .clause = .must, .r = DatetimeRange.fromBounds(null, null, midnight, null), .want = .{ true, true, true, true, false, false, false, false } },
        .{ .clause = .must, .r = DatetimeRange.fromBounds(null, midnight, null, null), .want = .{ false, false, false, true, false, false, false, false } },
        .{ .clause = .must, .r = DatetimeRange.fromBounds(midnight, null, null, null), .want = .{ false, false, false, false, false, false, false, true } },
        // The payload's seventh fraction digit is truncated: it equals the
        // bound, which `lt` excludes and `lte` admits.
        .{ .clause = .must, .r = DatetimeRange.fromBounds(last_micro, null, null, null), .want = .{ false, false, false, false, false, false, false, false } },
        .{ .clause = .must, .r = DatetimeRange.fromBounds(null, null, null, last_micro), .want = .{ false, false, false, false, false, false, false, true } },
        // No bounds: every value that parses.
        .{ .clause = .must, .r = .{}, .want = .{ true, true, true, true, false, false, false, true } },
        // must_not: the rest, the unparsable, the number and the missing.
        .{ .clause = .must_not, .r = DatetimeRange.fromBounds(null, null, midnight, null), .want = .{ false, false, false, false, true, true, true, true } },
    };
    for (cases) |cs| {
        var f = Filter{};
        try f.add(cs.clause, .{ .key = "d", .match = .{ .datetime = cs.r } });
        for (cs.want, 0..) |want, off| {
            try testing.expectEqual(want, store.matches(@intCast(off), &f));
        }
    }
    // A match ORed with a datetime range, as one FieldCondition.
    var mo = Filter{};
    try mo.add(.must, .{ .key = "d", .match = .{ .keyword = "not a date" }, .or_match = .{ .datetime = DatetimeRange.fromBounds(null, midnight, null, null) } });
    for ([_]bool{ false, false, false, true, true, false, false, false }, 0..) |want, off| {
        try testing.expectEqual(want, store.matches(@intCast(off), &mo));
    }
    // No index answers a datetime or a shape condition, even on an indexed
    // field: the blobs decide.
    try store.createIndex(testing.allocator, "d", .keyword, 8);
    var bits: [1]u64 = undefined;
    var sel = Filter{};
    try sel.add(.must, .{ .key = "d", .match = .{ .datetime = .{} } });
    try testing.expect(store.select(&sel, &bits, 8) == null);
    var se = Filter{};
    try se.add(.must, .{ .key = "d", .match = .{ .is_empty = false } });
    try testing.expect(store.select(&se, &bits, 8) == null);
}
