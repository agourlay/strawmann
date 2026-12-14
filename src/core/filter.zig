//! Filters and their conditions, and how a payload blob matches them (split
//! out of `payload.zig`, which re-exports these names).

const std = @import("std");
const wire = @import("../wire.zig");
const text = @import("../text/text.zig");
const path_mod = @import("path.zig");
const value_mod = @import("value.zig");

const DatetimeRange = value_mod.DatetimeRange;
const PathError = path_mod.PathError;
const PathStep = path_mod.PathStep;
const Range = value_mod.Range;
const RepeatedIntegers = value_mod.RepeatedIntegers;
const RepeatedStrings = value_mod.RepeatedStrings;
const ValueArms = value_mod.ValueArms;
const keyElem = value_mod.keyElem;
const max_path_steps = path_mod.max_path_steps;
const parseDatetime = value_mod.parseDatetime;
const parsePath = path_mod.parsePath;
const scalarNumber = value_mod.scalarNumber;
const valueKind = value_mod.valueKind;
const valueShape = value_mod.valueShape;
const value_bool = value_mod.value_bool;
const value_double = value_mod.value_double;
const value_integer = value_mod.value_integer;
const value_list = value_mod.value_list;
const value_string = value_mod.value_string;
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
        var arms = ValueArms.init(value);
        while (arms.next() catch return false) |a| {
            if (a.tag.field == value_string) {
                if (self.m.feed(a.r.bytes() catch return false)) return true;
            } else a.r.skip(a.tag.wire_type) catch return false;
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
        else => return valueMatchesAt(value, m, true),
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
            const k = valueKind(value) orelse {
                self.add(null);
                return false;
            };
            if (k.kind != value_list) {
                self.add(scalarNumber(value));
                return false;
            }
            var r = wire.Reader.init(k.body);
            while (!r.atEnd()) {
                const t = r.tag() catch return false;
                if (t.field != 1 or t.wire_type != .length_delimited) {
                    r.skip(t.wire_type) catch return false;
                    continue;
                }
                self.add(scalarNumber(r.bytes() catch return false));
            }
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
            const k = valueKind(value) orelse return self.inner.elem(.other);
            if (k.kind != value_list) return self.inner.elem(keyElem(value));
            var r = wire.Reader.init(k.body);
            while (!r.atEnd()) {
                const t = r.tag() catch return false;
                if (t.field != 1 or t.wire_type != .length_delimited) {
                    r.skip(t.wire_type) catch return false;
                    continue;
                }
                const elem = r.bytes() catch return false;
                const ek = valueKind(elem) orelse return self.inner.elem(.other);
                if (self.inner.elem(if (ek.kind == value_list) .other else keyElem(elem))) return true;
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

/// One walk over a `Value`'s scalar arms, with the list descent as a flag
/// rather than a second copy of the arms: a list of lists is not a keyword
/// field, so the descent stops after one level.
fn valueMatchesAt(value: []const u8, m: Match, descend: bool) bool {
    var r = wire.Reader.init(value);
    while (!r.atEnd()) {
        const t = r.tag() catch return false;
        switch (t.field) {
            value_string => {
                const s = r.bytes() catch return false;
                switch (m) {
                    .keyword => |k| if (std.mem.eql(u8, s, k)) return true,
                    .keywords => |list| if (repeatedStringsContain(list, s)) return true,
                    // `Range<DateTimePayloadType>::check_match`: a string
                    // that does not parse is no match.
                    .datetime => |dr| if (parseDatetime(s)) |v| if (dr.contains(v)) return true,
                    .text => |tm| if (textMatches(s, tm)) return true,
                    else => {},
                }
            },
            value_integer => {
                const v: i64 = @bitCast(r.varint() catch return false);
                switch (m) {
                    .integer => |i| if (v == i) return true,
                    .integers => |list| if (repeatedIntegersContain(list, v)) return true,
                    // `as_f64`, as Qdrant compares an integer to a range.
                    .range => |rg| if (rg.contains(@floatFromInt(v))) return true,
                    else => {},
                }
            },
            value_double => {
                // A double under another wire type makes the `Value`
                // malformed, as for `scalarNumber` and `Field.addDouble`.
                if (t.wire_type != .fixed64) return false;
                const v = r.double() catch return false;
                switch (m) {
                    .range => |rg| if (rg.contains(v)) return true,
                    else => {},
                }
            },
            value_bool => {
                const b = r.boolean() catch return false;
                switch (m) {
                    .boolean => |want| if (b == want) return true,
                    else => {},
                }
            },
            value_list => {
                var list = r.nested() catch return false;
                while (!list.atEnd()) {
                    const lt = list.tag() catch return false;
                    if (lt.field != 1) {
                        list.skip(lt.wire_type) catch return false;
                        continue;
                    }
                    const inner = list.bytes() catch return false;
                    if (descend and valueMatchesAt(inner, m, false)) return true;
                }
            },
            else => r.skip(t.wire_type) catch return false,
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
