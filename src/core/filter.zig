//! Filters and their conditions, and how a payload blob matches them (split
//! out of `payload.zig`, which re-exports these names).

const ids = @import("ids.zig");
const wire = @import("../wire.zig");
const std = @import("std");
const text_match = @import("text_match.zig");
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
const valueShape = value_mod.valueShape;
const visitPath = path_mod.visitPath;
const TextMatcher = text_match.TextMatcher;
const textMatches = text_match.textMatches;
pub const TextKind = text_match.TextKind;
pub const TextMatch = text_match.TextMatch;
pub const max_text_query_tokens = text_match.max_text_query_tokens;
pub const max_text_query_bytes = text_match.max_text_query_bytes;

/// One `Match`, the part of `FieldCondition` this engine evaluates.
///
/// `Match { oneof match_value { string keyword = 1; int64 integer = 2;
/// bool boolean = 3; string text = 4; RepeatedStrings keywords = 5;
/// RepeatedIntegers integers = 6; ... } }` (VERIFIED, points.proto). `text`,
/// `phrase` and `text_any` use the text matcher.
pub const Match = union(enum) {
    substring: []const u8,
    geo: @import("geo.zig").Region,
    prefix: []const u8,
    except_keywords: []const u8,
    except_integers: []const u8,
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

/// How the field's index reads the values a condition compares.
pub const Reads = union(enum) {
    /// As stored: no index, or one that keeps values as they are.
    raw,
    integer: value_mod.IntegerMode,
    /// Strings that are UUIDs compare as such, whatever their spelling. Only
    /// when every string the condition lists is one (`listsUuids`): Qdrant's
    /// uuid index declines any other and the payload answers.
    uuid,
    /// An `except` a keyword index answers: from the strings, all it holds.
    strings,
    /// A full-text match on a field with a text index, tokenized by the
    /// index's options. As Qdrant's index reads a field, every string the
    /// path reaches is one document (an array's elements together, a phrase
    /// never spanning two), where unindexed each string is matched alone
    /// (`ValueChecker` per element).
    text: @import("../text/text.zig").tokenizer.Options,
};

/// Whether `m` compares strings, every one of them a UUID, as Qdrant collects
/// them: an empty list is one its index answers.
pub fn listsUuids(m: Match) bool {
    switch (m) {
        .keyword => |k| return ids.parseUuidLenient(k) != null,
        .keywords, .except_keywords => |list| {
            var it = RepeatedStrings.init(list);
            while (it.next() catch return false) |s| if (ids.parseUuidLenient(s) == null) return false;
            return true;
        },
        else => return false,
    }
}

/// A condition's steps after its first key, as a span of its filter's.
pub const StepSpan = struct { start: u8 = 0, len: u8 = 0 };

pub const Condition = struct {
    /// The top-level key: the path's first key, unquoted, once the filter
    /// holds it (`Paths.keyed`).
    key: []const u8,
    /// The rest of the path, in the filter's `Paths`. Empty for a top-level key,
    /// the common case and the fast one.
    rest: StepSpan = .{},
    match: Match,
    /// The second of a `FieldCondition`'s `match`, geo and range conditions:
    /// Qdrant admits a value any of them admits (`ValueChecker for
    /// FieldCondition`, condition_checker.rs, ORs them). Rare enough that no index
    /// answers it; `cheapestMust` passes over it and the blobs decide.
    or_match: ?Match = null,
    reads: Reads = .raw,

    indexed: bool = false,
    tenant: bool = false,
    /// Answered on each element of the array its nested index covers.
    per_element: bool = false,
    /// In a nested filter no index serves whole, so the payload answers.
    from_payload: bool = false,

    pub fn needsBinding(self: Condition) bool {
        return switch (self.match) {
            // An index answers an `except` from the values it holds alone.
            .except_keywords, .except_integers => true,
            .text, .integer, .integers, .range, .is_empty, .all_empty, .is_null => true,
            // A string that is no UUID reads alike under every index, and
            // most are not: they skip the copy of the filter binding takes.
            .keyword, .keywords => listsUuids(self.match),
            else => self.or_match != null and self.or_match.? == .range,
        };
    }
};

/// Conditions per clause. bfb's W12 sends one; the bound exists so a
/// decoded filter is a fixed-size value on the handler's stack (§6.3: no
/// allocation on the query path) rather than a list.
pub const max_conditions = 16;

/// `SliceCondition`: the points whose id hashes to part `index` of `total`.
pub const Slice = struct {
    total: u32,
    index: u32,

    pub fn contains(self: Slice, id: ids.ExternalId) bool {
        // Qdrant's stable external ID encoding is independent of host byte order.
        var buf: [16]u8 = undefined;
        const len: usize = switch (id) {
            .num => |n| blk: {
                std.mem.writeInt(u64, buf[0..8], n, .little);
                break :blk 8;
            },
            .uuid => |u| blk: {
                std.mem.writeInt(u128, &buf, u, .big);
                break :blk 16;
            },
        };
        const sip = std.crypto.auth.siphash.SipHash64(2, 4);
        return sip.toInt(buf[0..len], &@splat(0)) % self.total == self.index;
    }
};

pub const Clause = enum { must, must_not, should };

/// A filter's path steps, each condition's a `StepSpan` of them. Indexed
/// rather than sliced so the filter stays a value it is safe to copy.
const Paths = struct {
    // SAFETY: only the first `len` entries are read.
    steps: [max_path_steps]PathStep = undefined,
    len: usize = 0,

    /// `c` with its key read as Qdrant reads a condition key: a JSON path
    /// (`json_path_from_proto`, lib/api/src/conversions/json.rs:44), parsed
    /// once here so that no point re-parses it. The steps borrow the key's
    /// bytes.
    fn keyed(self: *Paths, c: Condition) PathError!Condition {
        const p = try parsePath(c.key, self.steps[self.len..]);
        var out = c;
        out.key = p.first;
        out.rest = .{ .start = @intCast(self.len), .len = @intCast(p.steps) };
        self.len += p.steps;
        return out;
    }

    fn restOf(self: *const Paths, c: Condition) []const PathStep {
        return self.steps[c.rest.start..][0..c.rest.len];
    }
};

/// A filter of field conditions alone. It keeps the posting-list fast path
/// (`payload_select.select`), and is what a formula stores its conditions
/// and variables in.
pub const FlatFilter = struct {
    // SAFETY: only the first `must_len` entries are read.
    must: [max_conditions]Condition = undefined,
    must_len: usize = 0,
    // SAFETY: only the first `must_not_len` entries are read.
    must_not: [max_conditions]Condition = undefined,
    must_not_len: usize = 0,
    // SAFETY: only the first `should_len` entries are read.
    should: [max_conditions]Condition = undefined,
    should_len: usize = 0,
    paths: Paths = .{},

    pub fn add(self: *FlatFilter, clause: Clause, c: Condition) error{TooManyConditions}!void {
        const arr, const len = switch (clause) {
            .must => .{ &self.must, &self.must_len },
            .must_not => .{ &self.must_not, &self.must_not_len },
            .should => .{ &self.should, &self.should_len },
        };
        if (len.* >= max_conditions) return error.TooManyConditions;
        arr[len.*] = c;
        len.* += 1;
    }

    /// `add`, with `c.key` read as a JSON path (`Paths.keyed`).
    pub fn addPath(self: *FlatFilter, clause: Clause, c: Condition) (error{TooManyConditions} || PathError)!void {
        try self.add(clause, try self.paths.keyed(c));
    }

    /// `c`'s steps after its first key.
    pub fn restOf(self: *const FlatFilter, c: Condition) []const PathStep {
        return self.paths.restOf(c);
    }

    pub fn musts(self: *const FlatFilter) []const Condition {
        return self.must[0..self.must_len];
    }
    pub fn mustNots(self: *const FlatFilter) []const Condition {
        return self.must_not[0..self.must_not_len];
    }
    pub fn shoulds(self: *const FlatFilter) []const Condition {
        return self.should[0..self.should_len];
    }

    /// Tokenization and numeric conversion depend on the field's index.
    pub fn needsBinding(self: *const FlatFilter) bool {
        return anyNeedsBinding(self.musts()) or anyNeedsBinding(self.mustNots()) or anyNeedsBinding(self.shoulds());
    }

    /// Whether a framed blob satisfies the filter.
    pub fn matchesBlob(self: *const FlatFilter, blob: []const u8) bool {
        for (self.musts()) |c| if (!conditionMatches(blob, c, self.restOf(c))) return false;
        for (self.mustNots()) |c| if (conditionMatches(blob, c, self.restOf(c))) return false;
        if (self.should_len > 0) {
            for (self.shoulds()) |c| if (conditionMatches(blob, c, self.restOf(c))) return true;
            return false;
        }
        return true;
    }
};

fn anyNeedsBinding(cs: []const Condition) bool {
    for (cs) |c| if (c.needsBinding()) return true;
    return false;
}

/// A point as a compound filter's conditions see it beside its payload.
pub const Point = struct {
    id: ids.ExternalId,
    dense: ?[]const u8,
    columns: []const @import("columns.zig").Column = &.{},
    offset: u32 = 0,
    sparse: ?[]const u8,

    fn hasVector(point: Point, name: []const u8) bool {
        if (point.dense) |dense| if (std.mem.eql(u8, name, dense)) return true;
        if (point.sparse) |sparse| if (std.mem.eql(u8, name, sparse)) return true;
        for (point.columns) |*c| if (std.mem.eql(u8, name, c.name)) return c.has(point.offset);
        return false;
    }
};

/// A compound filter: groups, nested objects and conditions on the point
/// itself, its nodes in preorder.
pub const TreeFilter = struct {
    // SAFETY: only the first `node_count` nodes are traversed.
    nodes: [64]Node = undefined,
    node_count: u8 = 0,
    /// The `field` nodes' conditions, and the `nested` nodes' paths.
    // SAFETY: only the first `conditions_len` entries are read.
    conditions: [max_conditions]Condition = undefined,
    conditions_len: u8 = 0,
    paths: Paths = .{},

    pub const Node = struct {
        clause: Clause,
        /// Just past the node's subtree.
        end: u8,
        test_value: union(enum) {
            group,
            minimum: u64,
            /// A slot of `conditions`, as is `nested`.
            field: u8,
            nested: u8,
            ids: []const u8,
            slice: Slice,
            vector: []const u8,
        },
    };

    /// Add a condition, its key read as a JSON path (`Paths.keyed`), and
    /// return its slot.
    pub fn addPath(self: *TreeFilter, c: Condition) (error{TooManyConditions} || PathError)!u8 {
        const keyed = try self.paths.keyed(c);
        if (self.conditions_len >= max_conditions) return error.TooManyConditions;
        self.conditions[self.conditions_len] = keyed;
        self.conditions_len += 1;
        return self.conditions_len - 1;
    }

    /// `addPath` for a nested filter's array. Nested conditions range over
    /// objects one array level down: both "diet" and "diet[]" mean "diet[]".
    pub fn addArray(self: *TreeFilter, key: []const u8) (error{TooManyConditions} || PathError)!u8 {
        const slot = try self.addPath(.{ .key = key, .match = .all_empty });
        const span = &self.conditions[slot].rest;
        const paths = &self.paths;
        if (span.len == 0 or paths.steps[paths.len - 1] != .wildcard) {
            if (paths.len == paths.steps.len) return error.PathTooLong;
            paths.steps[paths.len] = .wildcard;
            paths.len += 1;
            span.len += 1;
        }
        return slot;
    }

    /// `c`'s steps after its first key.
    pub fn restOf(self: *const TreeFilter, c: Condition) []const PathStep {
        return self.paths.restOf(c);
    }

    fn matches(self: *const TreeFilter, blob: []const u8, point: Point) bool {
        return self.group(0, self.node_count, .{ .bytes = blob }, point, null);
    }

    fn group(self: *const TreeFilter, start: u8, end: u8, object: Object, point: Point, minimum: ?u64) bool {
        var i = start;
        var should: u64 = 0;
        var has_should = false;
        while (i < end) {
            const node = self.nodes[i];
            i += 1;
            const matched = switch (node.test_value) {
                .group => self.group(i, node.end, object, point, null),
                .minimum => |min| self.group(i, node.end, object, point, min),
                .slice => |part| !object.nested and part.contains(point.id),
                .ids => |raw| !object.nested and (containsId(raw, point.id) catch false),
                .vector => |name| !object.nested and point.hasVector(name),
                .field => |slot| conditionOn(object, self.conditions[slot], self.restOf(self.conditions[slot])),
                .nested => |slot| blk: {
                    const c = self.conditions[slot];
                    var visitor: Nested = .{ .filter = self, .start = i, .end = node.end, .point = point };
                    break :blk object.visit(c.key, self.restOf(c), &visitor);
                },
            };
            switch (node.clause) {
                .must => if (!matched) return false,
                .must_not => if (matched) return false,
                .should => {
                    has_should = true;
                    should += @intFromBool(matched);
                },
            }
            i = node.end;
        }
        return should >= (minimum orelse @as(u64, @intFromBool(has_should)));
    }

    const Nested = struct {
        filter: *const TreeFilter,
        start: u8,
        end: u8,
        point: Point,
        pub fn visit(self: *Nested, raw: []const u8) bool {
            const item = decode(raw) catch return false;
            return item == .@"struct" and self.filter.group(self.start, self.end, .{ .bytes = item.@"struct", .nested = true }, self.point, null);
        }
    };
};

/// A decoded `Filter { should = 1; must = 2; must_not = 3; }`, borrowed from
/// the request body it was decoded from.
///
/// Semantics are Qdrant's: every `must` holds, no `must_not` holds, and when
/// `should` is non-empty at least one of them holds.
pub const Filter = union(enum) {
    flat: FlatFilter,
    tree: TreeFilter,

    pub fn needsBinding(self: *const Filter) bool {
        return switch (self.*) {
            .flat => |*f| f.needsBinding(),
            .tree => |*t| anyNeedsBinding(t.conditions[0..t.conditions_len]),
        };
    }

    /// The field conditions, a flat filter's by clause.
    pub fn conditionLists(self: *const Filter) [3][]const Condition {
        return switch (self.*) {
            .flat => |*f| .{ f.musts(), f.shoulds(), f.mustNots() },
            .tree => |*t| .{ t.conditions[0..t.conditions_len], &.{}, &.{} },
        };
    }

    pub fn isEmpty(self: *const Filter) bool {
        return switch (self.*) {
            .flat => |*f| f.must_len == 0 and f.must_not_len == 0 and f.should_len == 0,
            .tree => |*t| t.node_count == 0,
        };
    }

    pub fn matchesPoint(self: *const Filter, blob: []const u8, point: Point) bool {
        return switch (self.*) {
            .flat => |*f| f.matchesBlob(blob),
            .tree => |*t| t.matches(blob, point),
        };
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
    return conditionOn(.{ .bytes = blob }, c, rest);
}

const Object = struct {
    bytes: []const u8,
    nested: bool = false,
    fn visit(self: Object, key: []const u8, rest: []const PathStep, visitor: anytype) bool {
        return if (self.nested) path_mod.visitStruct(self.bytes, key, rest, visitor) else visitPath(self.bytes, key, rest, visitor);
    }
};
/// Just past the step into an array of objects, null without one.
fn arrayEnd(rest: []const PathStep) ?usize {
    for (rest, 1..) |step, end| {
        if (step == .wildcard) return if (end < rest.len and rest[end] == .key) end else null;
    }
    return null;
}

fn conditionOn(object: Object, c: Condition, rest: []const PathStep) bool {
    if (c.per_element and !object.nested) if (arrayEnd(rest)) |end| {
        const Element = struct {
            condition: Condition,
            steps: []const PathStep,
            pub fn visit(self: *@This(), raw: []const u8) bool {
                const d = decode(raw) catch return false;
                return d == .@"struct" and conditionOn(.{ .bytes = d.@"struct", .nested = true }, self.condition, self.steps);
            }
        };
        var v = Element{ .condition = c, .steps = rest[end + 1 ..] };
        v.condition.key = rest[end].key;
        v.condition.per_element = false;
        return object.visit(c.key, rest[0..end], &v);
    };
    if (c.match == .all_empty) {
        // Every value empty: no value is not.
        var v = ConditionVisitor{ .match = .{ .is_empty = false } };
        return !object.visit(c.key, rest, &v);
    }
    // Qdrant's null index has one answer for all the values a path reaches,
    // where the payload check admits a point on any one of them.
    if (c.indexed and !c.from_payload) switch (c.match) {
        .is_empty, .is_null => {
            const want = if (c.match == .is_empty) c.match.is_empty else c.match.is_null;
            // One value that is not empty, or one that is null, settles it.
            var v = ConditionVisitor{ .match = if (c.match == .is_empty) .{ .is_empty = false } else .{ .is_null = true } };
            return object.visit(c.key, rest, &v) == ((c.match == .is_null) == want);
        },
        else => {},
    };
    if (c.reads == .text) {
        // SAFETY: its one field is `init`ed on the next line.
        var v: IndexedTextVisitor = undefined;
        v.m.init(c.match.text, c.reads.text);
        if (object.visit(c.key, rest, &v)) return true;
        // The text index holds the strings alone: the other condition reads
        // the values. Neither admits a missing one.
        var other = ConditionVisitor{ .match = c.or_match orelse return false };
        return object.visit(c.key, rest, &other);
    }
    var v = ConditionVisitor{ .match = c.match, .or_match = c.or_match, .reads = c.reads };
    if (object.visit(c.key, rest, &v)) return true;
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
    reads: Reads = .raw,
    present: bool = false,

    pub fn visit(self: *ConditionVisitor, value: []const u8) bool {
        self.present = true;
        if (valueMatches(value, self.match, self.reads)) return true;
        if (self.or_match) |m| if (valueMatches(value, m, self.reads)) return true;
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
fn valueMatches(value: []const u8, m: Match, reads: Reads) bool {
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
        .except_keywords, .except_integers => return exceptMatches(value, m, reads) catch false,
        else => return valueMatchesAt(value, m, reads),
    }
}

/// Whether a value, or an element of a list, is none of the excepted ones: a
/// null is not, and anything of another type is, a list in a list included,
/// unless an index answers: it holds no such value.
fn exceptMatches(value: []const u8, m: Match, reads: Reads) wire.Error!bool {
    const top = try decode(value);
    if (top != .list) return notExcepted(top, m, reads);
    var it = Elems.init(top.list);
    while (try it.next()) |elem| if (notExcepted(try decode(elem), m, reads)) return true;
    return false;
}

fn notExcepted(d: value_mod.Decoded, m: Match, reads: Reads) bool {
    switch (reads) {
        .integer => |mode| if (m == .except_integers and mode != .range_only) {
            const n = value_mod.indexedInteger(d) orelse return false;
            return !repeatedIntegersContain(m.except_integers, n);
        },
        .strings => if (d != .string) return false,
        .uuid => if (d != .string or ids.parseUuidLenient(d.string) == null) return false,
        .raw, .text => {},
    }
    return switch (d) {
        .null => false,
        .string => |s| m != .except_keywords or !repeatedStringsContain(m.except_keywords, s, reads == .uuid),
        .integer => |v| m != .except_integers or !repeatedIntegersContain(m.except_integers, v),
        else => true,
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
pub fn mustRangeMatches(blob: []const u8, filter: *const FlatFilter, start: usize, len: usize) bool {
    for (filter.must[start..][0..len]) |c| {
        if (!conditionMatches(blob, c, filter.restOf(c))) return false;
    }
    return true;
}

/// Whether one of a `Value`'s scalars matches, a list's elements each one
/// (`Scalars`), so a multi-valued keyword field (`["a", "b"]`) matches
/// either. A malformed value matches nothing past the fault.
fn valueMatchesAt(value: []const u8, m: Match, reads: Reads) bool {
    const uuids = reads == .uuid;
    const indexed = if (reads == .integer) switch (m) {
        .integer, .integers => reads.integer != .range_only,
        .range => reads.integer != .lookup_only,
        else => false,
    } else false;
    var it = Scalars.init(value) catch return false;
    while (it.next() catch return false) |item| {
        const d: value_mod.Decoded = if (indexed) .{ .integer = value_mod.indexedInteger(item) orelse continue } else item;
        switch (d) {
            .@"struct" => |raw| if (m == .geo) {
                const point = @import("geo.zig").Point.fromPayload(raw) orelse continue;
                if (m.geo.contains(point)) return true;
            },
            .string => |s| switch (m) {
                .prefix => |part| if (std.mem.startsWith(u8, s, part)) return true,
                .substring => |part| if (std.mem.indexOf(u8, s, part) != null) return true,
                .keyword => |k| if (sameString(k, s, uuids)) return true,
                .keywords => |list| if (repeatedStringsContain(list, s, uuids)) return true,
                // `Range<DateTimePayloadType>::check_match`: a string
                // that does not parse is no match.
                .datetime => |dr| if (parseDatetime(s)) |v| if (dr.contains(v)) return true,
                .text => |tm| if (textMatches(s, tm, null)) return true,
                else => {},
            },
            .integer => |v| switch (m) {
                .integer => |i| if (v == i) return true,
                .integers => |list| if (repeatedIntegersContain(list, v)) return true,
                // `as_f64`, as Qdrant's payload check compares an integer to a
                // range; its index compares integers.
                .range => |rg| if (if (indexed) rg.containsInt(v) else rg.contains(@floatFromInt(v))) return true,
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

fn sameString(a: []const u8, b: []const u8, uuids: bool) bool {
    if (std.mem.eql(u8, a, b)) return true;
    if (!uuids) return false;
    const x = ids.parseUuidLenient(a) orelse return false;
    return x.eql(ids.parseUuidLenient(b) orelse return false);
}

fn repeatedStringsContain(list: []const u8, s: []const u8, uuids: bool) bool {
    var it = RepeatedStrings.init(list);
    while (it.next() catch return false) |x| if (sameString(x, s, uuids)) return true;
    return false;
}

fn repeatedIntegersContain(list: []const u8, v: i64) bool {
    var it = RepeatedIntegers.init(list);
    while (it.next() catch return false) |x| if (x == v) return true;
    return false;
}

// Validate once with a null target at decode time. This keeps ID lists borrowed.
pub fn containsId(raw: []const u8, target: ?ids.ExternalId) !bool {
    var r = wire.Reader.init(raw);
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != 1) {
            try r.skip(t.wire_type);
            continue;
        }
        if (t.wire_type != .length_delimited) return error.InvalidArgument;
        var sub = try r.nested();
        var id: ?ids.ExternalId = null;
        while (!sub.atEnd()) {
            const k = try sub.tag();
            switch (k.field) {
                1 => id = .{ .num = try sub.varint() },
                2 => id = ids.parseUuidLenient(try sub.bytes()) orelse return error.InvalidArgument,
                else => try sub.skip(k.wire_type),
            }
        }
        const parsed = id orelse return error.InvalidArgument;
        if (target) |want| if (parsed.eql(want)) return true;
    }
    return false;
}
