//! JSON paths into a payload, and the walk that reaches their values (split
//! out of `payload.zig`, which re-exports these names).

const std = @import("std");
const wire = @import("../wire.zig");
const value_mod = @import("value.zig");

const BlobIterator = value_mod.BlobIterator;
const splitEntry = value_mod.splitEntry;
const valueKind = value_mod.valueKind;
const value_list = value_mod.value_list;
const value_struct = value_mod.value_struct;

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
    const k = valueKind(value) orelse return false;
    var r = wire.Reader.init(k.body);
    switch (rest[0]) {
        .key => |key| {
            if (k.kind != value_struct) return false;
            // `Struct.fields = 1`, map entries.
            while (!r.atEnd()) {
                const t = r.tag() catch return false;
                if (t.field != 1 or t.wire_type != .length_delimited) {
                    r.skip(t.wire_type) catch return false;
                    continue;
                }
                const kv = splitEntry(r.bytes() catch return false) orelse continue;
                if (std.mem.eql(u8, kv.key, key) and visitSteps(kv.value, rest[1..], visitor)) return true;
            }
        },
        .index, .wildcard => {
            if (k.kind != value_list) return false;
            var i: usize = 0;
            // `ListValue.values = 1`.
            while (!r.atEnd()) {
                const t = r.tag() catch return false;
                if (t.field != 1 or t.wire_type != .length_delimited) {
                    r.skip(t.wire_type) catch return false;
                    continue;
                }
                const elem = r.bytes() catch return false;
                switch (rest[0]) {
                    .index => |want| if (i == want) return visitSteps(elem, rest[1..], visitor),
                    else => if (visitSteps(elem, rest[1..], visitor)) return true,
                }
                i += 1;
            }
        },
    }
    return false;
}
