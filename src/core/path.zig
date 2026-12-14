//! JSON paths into a payload, and the walk that reaches their values (split
//! out of `payload.zig`, which re-exports these names).

const std = @import("std");
const value_mod = @import("value.zig");

const BlobIterator = value_mod.BlobIterator;
const splitEntry = value_mod.splitEntry;
const Elems = value_mod.Elems;
const decode = value_mod.decode;

/// One step of a JSON path after its first key: Qdrant's `JsonPathItem`
/// (lib/segment/src/json_path/mod.rs:26), `.key`, `[3]` and `[]`. A key
/// borrows the path's text.
pub const PathStep = union(enum) {
    key: []const u8,
    index: usize,
    wildcard,

    pub fn eql(a: PathStep, b: PathStep) bool {
        return switch (a) {
            .key => |k| b == .key and std.mem.eql(u8, k, b.key),
            .index => |i| b == .index and i == b.index,
            .wildcard => b == .wildcard,
        };
    }
};

/// Steps per filter, over all its conditions, and per indexed field. A
/// bound so that a decoded filter stays a fixed-size value (§6.3); Qdrant
/// has none, and a path past it is refused by name.
pub const max_path_steps = 32;

pub const PathError = error{ InvalidPath, PathTooLong };

pub const ParsedPath = struct {
    /// The top-level key, unquoted.
    first: []const u8,
    /// Steps written to the caller's buffer.
    steps: usize,
};

/// Parse `raw` as Qdrant's `json_path` does (lib/segment/src/json_path/
/// parse.rs:28): a first key, then any run of `.key`, `[digits]` and `[]`,
/// the whole string consumed. A key is either raw, one or more alphanumerics,
/// `_` or `-` (`raw_str`), or quoted, `"` then anything but `"` and `\` then
/// `"` (`quoted_str`, which has no escapes and admits an empty key). An index
/// is a `usize`, leading zeros allowed. So `""` and `a."b.c"[007][]` parse;
/// ``, `a.`, `[0]`, `a[x]`, `a b`, `a..b` and `"a\"b"` do not.
///
/// Where this differs: Rust's `is_alphanumeric` is Unicode's, and without
/// its tables every non-ASCII byte is taken as part of a raw key, so a
/// non-ASCII symbol (`a→b`) parses here where Qdrant refuses it.
pub fn parsePath(raw: []const u8, out: []PathStep) PathError!ParsedPath {
    var pos: usize = 0;
    const first = pathKey(raw, &pos) orelse return error.InvalidPath;
    var n: usize = 0;
    while (pos < raw.len) {
        const step: PathStep = switch (raw[pos]) {
            '.' => blk: {
                pos += 1;
                break :blk .{ .key = pathKey(raw, &pos) orelse return error.InvalidPath };
            },
            '[' => blk: {
                pos += 1;
                const start = pos;
                while (pos < raw.len and std.ascii.isDigit(raw[pos])) pos += 1;
                if (pos == raw.len or raw[pos] != ']') return error.InvalidPath;
                const digits = raw[start..pos];
                pos += 1;
                if (digits.len == 0) break :blk .wildcard;
                // `str::parse::<usize>` refuses an overflow, and so the path.
                break :blk .{ .index = std.fmt.parseInt(usize, digits, 10) catch return error.InvalidPath };
            },
            else => return error.InvalidPath,
        };
        if (n == out.len) return error.PathTooLong;
        out[n] = step;
        n += 1;
    }
    return .{ .first = first, .steps = n };
}

fn pathKey(raw: []const u8, pos: *usize) ?[]const u8 {
    const start = pos.*;
    if (start < raw.len and raw[start] == '"') {
        var i = start + 1;
        while (i < raw.len and raw[i] != '"' and raw[i] != '\\') i += 1;
        if (i == raw.len or raw[i] != '"') return null;
        pos.* = i + 1;
        return raw[start + 1 .. i];
    }
    var i = start;
    while (i < raw.len and (std.ascii.isAlphanumeric(raw[i]) or raw[i] == '_' or raw[i] == '-' or raw[i] >= 0x80)) i += 1;
    if (i == start) return null;
    pos.* = i;
    return raw[start..i];
}

/// Call `visitor.visit(value)` on every `Value` the path `first` then
/// `rest` reaches in a framed blob, as Qdrant's `value_get`
/// (lib/segment/src/json_path/mod.rs:320) collects them: a key step reads a
/// struct's field, an index step one list element and `[]` every element;
/// a step that meets any other kind of value reaches nothing, so `a.b`
/// through a list reaches nothing without `a[].b`. A list at the end of the
/// path is one value, which the conditions then descend into. Stops when
/// `visit` returns true, and returns whether it did.
///
/// No allocation: the recursion is one frame per step.
pub fn visitPath(blob: []const u8, first: []const u8, rest: []const PathStep, visitor: anytype) bool {
    var it = BlobIterator.init(blob);
    while (it.next()) |entry| {
        const kv = splitEntry(entry) orelse continue;
        if (!std.mem.eql(u8, kv.key, first)) continue;
        if (visitSteps(kv.value, rest, visitor)) return true;
    }
    return false;
}

fn visitSteps(value: []const u8, rest: []const PathStep, visitor: anytype) bool {
    if (rest.len == 0) return visitor.visit(value);
    const d = decode(value) catch return false;
    switch (rest[0]) {
        .key => |key| {
            if (d != .@"struct") return false;
            var it = Elems.init(d.@"struct");
            while (it.next() catch return false) |entry| {
                const kv = splitEntry(entry) orelse continue;
                if (std.mem.eql(u8, kv.key, key) and visitSteps(kv.value, rest[1..], visitor)) return true;
            }
        },
        .index, .wildcard => {
            if (d != .list) return false;
            var it = Elems.init(d.list);
            var i: usize = 0;
            while (it.next() catch return false) |elem| : (i += 1) {
                switch (rest[0]) {
                    .index => |want| if (i == want) return visitSteps(elem, rest[1..], visitor),
                    else => if (visitSteps(elem, rest[1..], visitor)) return true,
                }
            }
        },
    }
    return false;
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const DatetimeRange = value_mod.DatetimeRange;
const filter_mod = @import("filter.zig");
const Filter = filter_mod.Filter;
const Match = filter_mod.Match;
const Range = value_mod.Range;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const ValuesCount = filter_mod.ValuesCount;
const pt = @import("payload_testing.zig");
const Vb = pt.Vb;
const new_year = pt.new_year;
const pathShapes = pt.pathShapes;
const testing = std.testing;
const wildcardPath = pt.wildcardPath;

test "a JSON path parses as Qdrant's json_path parses it, and nothing else does" {
    var buf: [max_path_steps]PathStep = undefined;
    const Ok = struct { raw: []const u8, first: []const u8, steps: []const PathStep };
    const oks = [_]Ok{
        .{ .raw = "a", .first = "a", .steps = &.{} },
        .{ .raw = "foo_123-Bar", .first = "foo_123-Bar", .steps = &.{} },
        .{ .raw = "a.b", .first = "a", .steps = &.{.{ .key = "b" }} },
        .{ .raw = "a[]", .first = "a", .steps = &.{.wildcard} },
        .{ .raw = "a[0]", .first = "a", .steps = &.{.{ .index = 0 }} },
        .{ .raw = "a[007]", .first = "a", .steps = &.{.{ .index = 7 }} },
        .{ .raw = "a[].b[2].c", .first = "a", .steps = &.{ .wildcard, .{ .key = "b" }, .{ .index = 2 }, .{ .key = "c" } } },
        // parse.rs's own test case.
        .{ .raw = "foo[1][50].bar-baz[].\"qux[.]quux\"", .first = "foo", .steps = &.{ .{ .index = 1 }, .{ .index = 50 }, .{ .key = "bar-baz" }, .wildcard, .{ .key = "qux[.]quux" } } },
        // Quoted keys, the first one too, and an empty one.
        .{ .raw = "\"a.b\"", .first = "a.b", .steps = &.{} },
        .{ .raw = "\"a\"", .first = "a", .steps = &.{} },
        .{ .raw = "\"\"", .first = "", .steps = &.{} },
        .{ .raw = "a.\"b c\"[]", .first = "a", .steps = &.{ .{ .key = "b c" }, .wildcard } },
        // Non-ASCII alphanumerics are raw key characters.
        .{ .raw = "été.ü", .first = "été", .steps = &.{.{ .key = "ü" }} },
    };
    for (oks) |ok| {
        const p = try parsePath(ok.raw, &buf);
        try testing.expectEqualStrings(ok.first, p.first);
        try testing.expectEqual(ok.steps.len, p.steps);
        for (ok.steps, buf[0..p.steps]) |want, got| try testing.expect(want.eql(got));
    }
    const bad = [_][]const u8{
        "",      ".a",   "a.",   "a..b", "a b",   " a",                      "a ",
        "[0]",   "[]",   "a[",   "a[0",  "a]",    "a[x]",                    "a[-1]",
        "a[ 0]", "a.[]", "a[]b", "\"a",  "a.\"b", "\"a\\\"b\"",              "\"a\\b\"",
        "a.b.",  "a/b",  "a:b",  "a,b",  "a[0]]", "a[99999999999999999999]",
    };
    for (bad) |raw| {
        testing.expectError(error.InvalidPath, parsePath(raw, &buf)) catch |e| {
            std.debug.print("path {s}\n", .{raw});
            return e;
        };
    }
    try testing.expectError(error.PathTooLong, parsePath(&wildcardPath(max_path_steps + 1), &buf));
    _ = try parsePath(&wildcardPath(max_path_steps), &buf);
}

const PathCase = struct {
    path: []const u8,
    clause: Filter.Clause = .must,
    match: Match,
    /// Per point of `pathShapes`, `T` where the filter admits it.
    want: *const [14]u8,
};

/// Each expectation is Qdrant's `value_get` (json_path/mod.rs:320) then
/// `check_field_condition` (query_checker.rs:203) worked by hand: a key step
/// only into an object, `[i]` and `[]` only into a list, any value
/// matching, and `check_empty` when the path reaches none.
const path_cases = [_]PathCase{
    // Columns: 0 {"a":{"b":"x"}}, 1 [{"b":"x"},{"b":"y"}], 2 [{"b":"y"},{"c":1}],
    // 3 {"b":["x","z"]}, 4 {"b":null}, 5 {"c":1}, 6 [{"b":[]},{"b":1}], 7 [1,null],
    // 8 "x", 9 no "a", 10 [[{"b":"x"}]], 11 [{"b":"2024-01-02"},{"b":2.5}],
    // 12 {"a.b":"x"}, 13 {"b":{"c":5}}.
    // `a.b` reads an object's field, a list's element only through `[]`.
    .{ .path = "a.b", .match = .{ .keyword = "x" }, .want = "TFFTFFFFFFFFFF" },
    .{ .path = "a[].b", .match = .{ .keyword = "x" }, .want = "FTFFFFFFFFFFFF" },
    .{ .path = "a[].b", .clause = .must_not, .match = .{ .keyword = "x" }, .want = "TFTTTTTTTTTTTT" },
    .{ .path = "a[].b", .clause = .should, .match = .{ .keyword = "y" }, .want = "FTTFFFFFFFFFFF" },
    .{ .path = "a[0].b", .match = .{ .keyword = "y" }, .want = "FFTFFFFFFFFFFF" },
    .{ .path = "a[1].b", .match = .{ .keyword = "y" }, .want = "FTFFFFFFFFFFFF" },
    .{ .path = "a[5].b", .match = .{ .keyword = "y" }, .want = "FFFFFFFFFFFFFF" },
    .{ .path = "a[].b", .match = .{ .keywords = "\x0a\x01q\x0a\x01y" }, .want = "FTTFFFFFFFFFFF" },
    .{ .path = "a[].c", .match = .{ .integer = 1 }, .want = "FFTFFFFFFFFFFF" },
    .{ .path = "a.b.c", .match = .{ .integers = "\x0a\x02\x05\x06" }, .want = "FFFFFFFFFFFFFT" },
    // A list at the path's end is one value, matched per element.
    .{ .path = "a[]", .match = .{ .integer = 1 }, .want = "FFFFFFFTFFFFFF" },
    .{ .path = "a", .match = .{ .integer = 1 }, .want = "FFFFFFFTFFFFFF" },
    .{ .path = "a[].b", .match = .{ .range = Range.fromBounds(null, null, 1, null) }, .want = "FFFFFFTFFFFTFF" },
    .{ .path = "a[].b", .match = .{ .datetime = DatetimeRange.fromBounds(null, null, new_year, null) }, .want = "FFFFFFFFFFFTFF" },
    // A quoted key is one top-level key.
    .{ .path = "\"a.b\"", .match = .{ .keyword = "x" }, .want = "FFFFFFFFFFFFTF" },
    // values_count: any one value's count in range, 0 when none.
    .{ .path = "a[].b", .match = .{ .values_count = ValuesCount.fromBounds(1, null, null, null) }, .want = "TFFTTTTTTTTFTT" },
    .{ .path = "a[].b", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 2, null) }, .want = "FFFFFFFFFFFFFF" },
    .{ .path = "a.b", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 2, null) }, .want = "FFFTFFFFFFFFFF" },
    .{ .path = "a[]", .match = .{ .values_count = ValuesCount.fromBounds(null, null, 1, 1) }, .want = "FTTFFFTTFFTTFF" },
    // FieldCondition.is_empty: any value empty, or none.
    .{ .path = "a[].b", .match = .{ .is_empty = true }, .want = "TFFTTTTTTTTFTT" },
    .{ .path = "a[].b", .match = .{ .is_empty = false }, .want = "FTTFFFTFFFFTFF" },
    .{ .path = "a[]", .match = .{ .is_empty = true }, .want = "TFFTTTFTTTFFTT" },
    // Condition.is_empty: every value empty, or none.
    .{ .path = "a[].b", .match = .all_empty, .want = "TFFTTTFTTTTFTT" },
    .{ .path = "a[]", .match = .all_empty, .want = "TFFTTTFFTTFFTT" },
    .{ .path = "a[]", .clause = .must_not, .match = .all_empty, .want = "FTTFFFTTFFTTFF" },
    // is_null: any value null or a list holding one; never when none.
    .{ .path = "a.b", .match = .{ .is_null = true }, .want = "FFFFTFFFFFFFFF" },
    .{ .path = "a.b", .match = .{ .is_null = false }, .want = "TTTTFTTTTTTTTT" },
    .{ .path = "a[]", .match = .{ .is_null = true }, .want = "FFFFFFFTFFFFFF" },
    .{ .path = "a", .match = .{ .is_null = true }, .want = "FFFFFFFTFFFFFF" },
};

test "a path resolves over nested objects and lists for every condition, as Qdrant's value_get and checks do" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const v = Vb{ .a = arena.allocator() };
    var store = try Store.init(testing.allocator, 16);
    defer store.deinit(testing.allocator);
    for (pathShapes(v), 0..) |p, i| try store.set(testing.allocator, @intCast(i), p, 3);
    for (path_cases) |cs| {
        var f = Filter{};
        try f.addPath(cs.clause, .{ .key = cs.path, .match = cs.match });
        for (cs.want, 0..) |w, off| {
            testing.expectEqual(w == 'T', store.matches(@intCast(off), &f)) catch |e| {
                std.debug.print("path {s} point {d}\n", .{ cs.path, off });
                return e;
            };
        }
    }
    // A filter holds several paths' steps side by side.
    var f = Filter{};
    try f.addPath(.must, .{ .key = "a[].b", .match = .{ .keyword = "y" } });
    try f.addPath(.must, .{ .key = "a[1].c", .match = .{ .integer = 1 } });
    try f.addPath(.must_not, .{ .key = "a[0].b", .match = .{ .keyword = "x" } });
    for (0..14) |off| try testing.expectEqual(off == 2, store.matches(@intCast(off), &f));
}
