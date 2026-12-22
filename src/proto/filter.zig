//! §12 phase 2+, `Filter`/`Condition`/`FieldCondition`/`Match`, and the
//! `Formula` expression, decoded into the payload store's and the formula
//! evaluator's own types. Split out of `messages.zig`.

const std = @import("std");
const wire = @import("../wire.zig");
// The two core files a filter decodes into, not the `payload` facade
// (which brings the store, the field indexes and their locks with it).
const value_mod = @import("../core/value.zig");
const Region = @import("../core/geo.zig").Region;
const cfilter = @import("../core/filter.zig");
const formula = @import("../core/formula.zig");
const text_mod = @import("../text/text.zig");
const errs = @import("decode_error.zig");
const Reader = wire.Reader;
const DecodeError = errs.DecodeError;
const unimplemented = errs.unimplemented;
const invalidArgument = errs.invalidArgument;

/// Decode a `Filter { should = 1; must = 2; must_not = 3; MinShould
/// min_should = 4; }` (VERIFIED, points.proto) into the shape the payload
/// store evaluates. Borrows the bytes.
///
/// Keep flat filters on the posting-list path. Compound filters preserve
/// group boundaries so a nested predicate sees a single array element.
pub fn decodeFilter(bytes: []const u8) DecodeError!cfilter.Filter {
    var out = cfilter.Filter{};
    var r = Reader.init(bytes);
    if (try compound(bytes)) try group(&r, &out, null, 0) else try decodeFilterInto(&r, &out, null);
    return out;
}

/// `Formula { Expression expression = 1; map<string, Value> defaults = 2; }`
/// and its `Expression` oneof (VERIFIED, points.proto at dee95af44), into
/// `out`. Geo distances and datetimes are refused by name; past 64 nodes,
/// 16 payload variables or 16 conditions, the formula is refused rather
/// than cut. What Qdrant refuses when it parses a formula is refused here
/// alike: an empty list operation, a decay's midpoint or scale out of
/// range, an expression with no variant.
pub fn decodeFormula(bytes: []const u8, out: *formula.Formula) DecodeError!void {
    out.* = .{};
    var r = Reader.init(bytes);
    var expression: ?[]const u8 = null;
    var defaults: [cfilter.max_conditions + formula.max_scores]struct { key: []const u8, value: []const u8 } = undefined;
    var n_defaults: usize = 0;
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => expression = try r.bytes(),
            2 => {
                var entry = try r.nested();
                var key: []const u8 = &.{};
                var value: []const u8 = &.{};
                while (!entry.atEnd()) {
                    const et = try entry.tag();
                    switch (et.field) {
                        1 => key = try entry.bytes(),
                        2 => value = try entry.bytes(),
                        else => try entry.skip(et.wire_type),
                    }
                }
                if (n_defaults == defaults.len) return unimplemented("more than 24 formula defaults");
                defaults[n_defaults] = .{ .key = key, .value = value };
                n_defaults += 1;
            },
            else => try r.skip(t.wire_type),
        }
    }
    out.root = try decodeExpression(expression orelse return invalidArgument("a formula needs an expression"), out, 0);
    for (defaults[0..n_defaults]) |d| {
        const number = value_mod.valueNumber(d.value);
        if (scoreIndex(d.key)) |i| {
            if (i < formula.max_scores) out.score_defaults[i] = number;
            continue;
        }
        for (out.var_names[0..out.vars.must_len], 0..) |name, i| {
            if (std.mem.eql(u8, name, d.key)) out.var_defaults[i] = if (number) |x| .{ .number = x } else .not_number;
        }
    }
}

/// `$score` is `$score[0]`; `$score[i]` is prefetch `i`. Null for a
/// payload variable.
fn scoreIndex(name: []const u8) ?usize {
    if (std.mem.eql(u8, name, "$score")) return 0;
    if (!std.mem.startsWith(u8, name, "$score[") or !std.mem.endsWith(u8, name, "]")) return null;
    return std.fmt.parseInt(usize, name["$score[".len .. name.len - 1], 10) catch null;
}

fn formulaFull() DecodeError {
    return unimplemented("a formula of more than 64 nodes");
}

/// `depth` counts the enclosing expressions. Each one adds a node, so an
/// expression deeper than `formula.max_nodes` is refused as too large before
/// it recurses: the node cap alone is checked on the way back up, too late
/// for a chain like `neg(neg(...))` a few hundred KB deep.
fn decodeExpression(bytes: []const u8, f: *formula.Formula, depth: usize) DecodeError!u16 {
    if (depth >= formula.max_nodes) return formulaFull();
    var r = Reader.init(bytes);
    var result: ?u16 = null;
    while (!r.atEnd()) {
        const t = try r.tag();
        result = switch (t.field) {
            1 => f.add(.{ .op = .constant, .arg = .{ .constant = try r.float() } }) catch return formulaFull(),
            2 => try decodeVariable(try r.bytes(), f),
            3 => blk: {
                if (f.n_conds == cfilter.max_conditions) return unimplemented("more than 16 conditions in a formula");
                const start = f.conds.must_len;
                var cond = try r.nested();
                if (!try decodeCondition(&cond, &f.conds, .must)) return invalidArgument("a formula condition with no variant");
                f.cond_start[f.n_conds] = @intCast(start);
                f.cond_len[f.n_conds] = @intCast(f.conds.must_len - start);
                f.n_conds += 1;
                break :blk f.add(.{ .op = .condition, .a = f.n_conds - 1 }) catch return formulaFull();
            },
            4 => return unimplemented("geo_distance in a formula"),
            5, 6 => return unimplemented("datetime in a formula"),
            7, 8, 21, 22 => blk: {
                var kids: [formula.max_nodes]u16 = undefined;
                var n: usize = 0;
                var sub = try r.nested();
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    if (st.field != 1) {
                        try sub.skip(st.wire_type);
                        continue;
                    }
                    if (n == kids.len) return formulaFull();
                    kids[n] = try decodeExpression(try sub.bytes(), f, depth + 1);
                    n += 1;
                }
                if (n == 0) return invalidArgument("a formula operation over a list needs at least one operand");
                const start = f.addKids(kids[0..n]) catch return formulaFull();
                const op: formula.Op = switch (t.field) {
                    7 => .mult,
                    8 => .sum,
                    21 => .max,
                    else => .min,
                };
                break :blk f.add(.{ .op = op, .a = start, .b = @intCast(n) }) catch return formulaFull();
            },
            9 => blk: {
                var sub = try r.nested();
                var left: ?u16 = null;
                var right: ?u16 = null;
                var default: ?f32 = null;
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    switch (st.field) {
                        1 => left = try decodeExpression(try sub.bytes(), f, depth + 1),
                        2 => right = try decodeExpression(try sub.bytes(), f, depth + 1),
                        3 => default = try sub.float(),
                        else => try sub.skip(st.wire_type),
                    }
                }
                break :blk f.add(.{
                    .op = .div,
                    .a = left orelse return invalidArgument("a formula's div needs `left`"),
                    .b = right orelse return invalidArgument("a formula's div needs `right`"),
                    .arg = if (default) |d| .{ .div_default = d } else .none,
                }) catch return formulaFull();
            },
            10, 11, 12, 14, 15, 16, 20 => blk: {
                const child = try decodeExpression(try r.bytes(), f, depth + 1);
                const op: formula.Op = switch (t.field) {
                    10 => .neg,
                    11 => .abs,
                    12 => .sqrt,
                    14 => .exp,
                    15 => .log10,
                    16 => .ln,
                    else => .acosh,
                };
                break :blk f.add(.{ .op = op, .a = child }) catch return formulaFull();
            },
            13 => blk: {
                var sub = try r.nested();
                var base: ?u16 = null;
                var exponent: ?u16 = null;
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    switch (st.field) {
                        1 => base = try decodeExpression(try sub.bytes(), f, depth + 1),
                        2 => exponent = try decodeExpression(try sub.bytes(), f, depth + 1),
                        else => try sub.skip(st.wire_type),
                    }
                }
                break :blk f.add(.{
                    .op = .pow,
                    .a = base orelse return invalidArgument("a formula's pow needs `base`"),
                    .b = exponent orelse return invalidArgument("a formula's pow needs `exponent`"),
                }) catch return formulaFull();
            },
            17, 18, 19 => blk: {
                const op: formula.Op = switch (t.field) {
                    17 => .exp_decay,
                    18 => .gauss_decay,
                    else => .lin_decay,
                };
                var sub = try r.nested();
                var x: ?u16 = null;
                var target: ?u16 = null;
                var scale: ?f32 = null;
                var midpoint: ?f32 = null;
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    switch (st.field) {
                        1 => x = try decodeExpression(try sub.bytes(), f, depth + 1),
                        2 => target = try decodeExpression(try sub.bytes(), f, depth + 1),
                        3 => scale = try sub.float(),
                        4 => midpoint = try sub.float(),
                        else => try sub.skip(st.wire_type),
                    }
                }
                const lambda = formula.decayLambda(op, midpoint, scale) catch |e| return switch (e) {
                    error.BadMidpoint => invalidArgument(if (op == .lin_decay)
                        "Linear decay midpoint should be in the range [0.0, 1.0]"
                    else
                        "Decay midpoint should be in the range (0.0, 1.0)"),
                    error.BadScale => invalidArgument("Decay scale should be non-zero positive"),
                };
                break :blk f.add(.{
                    .op = op,
                    .a = x orelse return invalidArgument("a formula's decay needs `x`"),
                    .b = target orelse 0,
                    .arg = .{ .decay = .{ .lambda = lambda, .target = target != null } },
                }) catch return formulaFull();
            },
            else => blk: {
                try r.skip(t.wire_type);
                break :blk result;
            },
        };
    }
    return result orelse invalidArgument("a formula expression with no variant");
}

/// `$score`, `$score[i]`, or a payload key, read as the JSON path a
/// filter's key is.
fn decodeVariable(name: []const u8, f: *formula.Formula) DecodeError!u16 {
    if (scoreIndex(name)) |i| {
        return f.add(.{ .op = .score, .a = std.math.cast(u16, i) orelse std.math.maxInt(u16) }) catch formulaFull();
    }
    if (std.mem.startsWith(u8, name, "$")) return invalidArgument("a formula variable starting with `$` other than `$score`");
    if (f.vars.must_len == cfilter.max_conditions) return unimplemented("more than 16 payload variables in a formula");
    f.var_names[f.vars.must_len] = name;
    try addKeyed(&f.vars, .must, .{ .key = name, .match = .{ .is_null = true } });
    return f.add(.{ .op = .payload, .a = @intCast(f.vars.must_len - 1) }) catch formulaFull();
}

fn compound(bytes: []const u8) DecodeError!bool {
    var r = Reader.init(bytes);
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1, 2, 3 => {
                var cond = try r.nested();
                while (!cond.atEnd()) {
                    const kind = try cond.tag();
                    switch (kind.field) {
                        3, 4, 6, 7, 8 => return true,
                        else => try cond.skip(kind.wire_type),
                    }
                }
            },
            4 => return true,
            else => try r.skip(t.wire_type),
        }
    }
    return false;
}

fn group(r: *Reader, out: *cfilter.Filter, minimum: ?u8, depth: usize) DecodeError!void {
    if (depth > 12) return invalidArgument("filter nesting too deep");
    while (!r.atEnd()) {
        const t = try r.tag();
        if (minimum) |parent| {
            if (t.field == 2) {
                out.nodes[parent].test_value.minimum = try r.varint();
                continue;
            }
            if (t.field != 1) {
                try r.skip(t.wire_type);
                continue;
            }
        }
        const clause: cfilter.Filter.Clause = switch (t.field) {
            1 => .should,
            2, 4 => .must,
            3 => .must_not,
            else => {
                try r.skip(t.wire_type);
                continue;
            },
        };
        var cond = try r.nested();
        // Qdrant drops a condition with no variant (qdrant#5690), and so does
        // the flat path.
        if (t.field != 4 and cond.atEnd()) continue;
        if (out.node_count == out.nodes.len) return unimplemented("more than 64 filter nodes");
        const idx = out.node_count;
        const node = &out.nodes[idx];
        out.node_count += 1;
        node.* = .{ .clause = clause, .end = out.node_count, .test_value = .group };
        if (t.field == 4) {
            node.test_value = .{ .minimum = 0 };
            try group(&cond, out, idx, depth + 1);
        } else {
            const k = try cond.tag();
            switch (k.field) {
                3 => {
                    const raw = try cond.bytes();
                    _ = cfilter.containsId(raw, null) catch return invalidArgument("invalid has_id selector");
                    node.test_value = .{ .ids = raw };
                },
                4 => {
                    var child = try cond.nested();
                    try group(&child, out, null, depth + 1);
                },
                6, 7 => {
                    var inner = try cond.nested();
                    var key: []const u8 = "";
                    var filter: ?[]const u8 = null;
                    while (!inner.atEnd()) {
                        const field = try inner.tag();
                        switch (field.field) {
                            1 => key = try inner.bytes(),
                            2 => filter = try inner.bytes(),
                            else => try inner.skip(field.wire_type),
                        }
                    }
                    if (k.field == 7) {
                        node.test_value = .{ .vector = key };
                    } else {
                        node.test_value = .{ .nested = @intCast(out.must_len) };
                        try addKeyed(out, .must, .{ .key = key, .match = .all_empty });
                        // Nested conditions range over objects one array level
                        // down. Both "diet" and "diet[]" mean "diet[]".
                        const path = &out.must[node.test_value.nested].rest;
                        if (path.len == 0 or out.steps[out.steps_len - 1] != .wildcard) {
                            if (out.steps_len == out.steps.len) return unimplemented("a filter with more than 32 JSON path steps over its conditions");
                            out.steps[out.steps_len] = .wildcard;
                            out.steps_len += 1;
                            path.len += 1;
                        }
                        var child = Reader.init(filter orelse return invalidArgument("missing nested filter"));
                        try group(&child, out, null, depth + 1);
                    }
                },
                8 => {
                    var part = try cond.nested();
                    var slice = cfilter.Slice{ .total = 0, .index = 0 };
                    while (!part.atEnd()) {
                        const field = try part.tag();
                        switch (field.field) {
                            1 => slice.total = std.math.cast(u32, try part.varint()) orelse return invalidArgument("invalid slice total"),
                            2 => slice.index = std.math.cast(u32, try part.varint()) orelse return invalidArgument("invalid slice index"),
                            else => try part.skip(field.wire_type),
                        }
                    }
                    if (slice.index >= slice.total) return invalidArgument("slice index must be less than total");
                    node.test_value = .{ .slice = slice };
                },
                1, 2, 5 => {
                    node.test_value = .{ .field = @intCast(out.must_len) };
                    try fieldCondition(&cond, k.field, out, .must);
                },
                else => return unimplemented("unsupported filter condition"),
            }
            if (!cond.atEnd()) return invalidArgument("multiple variants in condition");
        }
        node.end = out.node_count;
    }
}

fn decodeFilterInto(r: *Reader, out: *cfilter.Filter, forced: ?cfilter.Filter.Clause) DecodeError!void {
    while (!r.atEnd()) {
        const t = try r.tag();
        const clause: cfilter.Filter.Clause = switch (t.field) {
            1 => .should,
            2 => .must,
            3 => .must_not,
            4 => return unimplemented("Filter.min_should"),
            else => {
                try r.skip(t.wire_type);
                continue;
            },
        };
        var cond = try r.nested();
        // A nested `must` inside a `must` is the same clause; anything else
        // would need real boolean composition.
        const target = if (forced) |f| blk: {
            if (clause != .must) return unimplemented("a nested Filter with should/must_not conditions");
            break :blk f;
        } else clause;
        _ = try decodeCondition(&cond, out, target);
    }
}

/// False when the condition holds no variant this build knows. A filter
/// drops such a condition, as Qdrant does; a formula refuses it.
fn decodeCondition(r: *Reader, out: *cfilter.Filter, clause: cfilter.Filter.Clause) DecodeError!bool {
    var seen = false;
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1, 2, 5 => try fieldCondition(r, t.field, out, clause),
            3 => return unimplemented("has_id conditions"),
            4 => {
                if (clause != .must) return unimplemented("a nested Filter under should/must_not");
                var inner = try r.nested();
                try decodeFilterInto(&inner, out, .must);
            },
            6 => return unimplemented("nested (array element) conditions"),
            7 => return unimplemented("has_vector conditions"),
            // Reached from a formula only: `compound` sends a filter's to `group`.
            8 => return unimplemented("slice conditions in a formula"),
            else => {
                try r.skip(t.wire_type);
                continue;
            },
        }
        seen = true;
    }
    return seen;
}

/// `FieldCondition { string key = 1; Match match = 2; Range range = 3;
/// GeoBoundingBox geo_bounding_box = 4; GeoRadius geo_radius = 5;
/// ValuesCount values_count = 6; GeoPolygon geo_polygon = 7;
/// DatetimeRange datetime_range = 8; optional bool is_empty = 9;
/// optional bool is_null = 10; }` (VERIFIED, qdrant_common.proto).
///
/// Which parts count is Qdrant's. The gRPC conversion keeps
/// `datetime_range` only when `range` is absent (`TryFrom<FieldCondition>`,
/// lib/api/src/grpc/conversions.rs: both become the one `range` field).
/// Evaluation then takes `values_count`, else `is_empty`, else `is_null`,
/// alone, for a present field and a missing one (`FieldCondition::check` and
/// `check_empty`, condition_checker.rs); only without any of them are
/// `match` and the range ORed, per element.
fn decodeFieldCondition(r: *Reader) DecodeError!cfilter.Condition {
    var key: ?[]const u8 = null;
    var match: ?cfilter.Match = null;
    // Bounding box, radius and polygon, each its own field.
    var geo: [std.enums.values(Region.Kind).len]?cfilter.Match = @splat(null);
    var range: ?value_mod.Range = null;
    var datetime_raw: ?[]const u8 = null;
    var values_count: ?cfilter.ValuesCount = null;
    var is_empty: ?bool = null;
    var is_null: ?bool = null;
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => key = try r.bytes(),
            2 => {
                var m = try r.nested();
                match = try decodeMatch(&m);
            },
            3 => {
                var rg = try r.nested();
                range = try decodeRange(&rg);
            },
            4, 5, 7 => {
                const kind: Region.Kind = switch (t.field) {
                    4 => .box,
                    5 => .radius,
                    else => .polygon,
                };
                geo[@backingInt(kind)] = .{ .geo = Region.decode(kind, try r.bytes()) catch return invalidArgument("invalid geographic condition") };
            },
            6 => {
                var vc = try r.nested();
                values_count = try decodeValuesCount(&vc);
            },
            8 => datetime_raw = try r.bytes(),
            9 => is_empty = try r.boolean(),
            10 => is_null = try r.boolean(),
            else => try r.skip(t.wire_type),
        }
    }
    const k = key orelse return invalidArgument("FieldCondition without a key");
    // Converted, and so validated, only when there is no `range`.
    var datetime: ?value_mod.DatetimeRange = null;
    if (range == null) {
        if (datetime_raw) |raw| {
            var dr = Reader.init(raw);
            datetime = try decodeDatetimeRange(&dr);
        }
    }
    const shape: ?cfilter.Match = if (values_count) |vc|
        .{ .values_count = vc }
    else if (is_empty) |b|
        .{ .is_empty = b }
    else if (is_null) |b|
        .{ .is_null = b }
    else
        null;
    if (shape) |m| return .{ .key = k, .match = m };
    const ranged: ?cfilter.Match = if (range) |rg|
        .{ .range = rg }
    else if (datetime) |dr|
        .{ .datetime = dr }
    else
        null;
    // Qdrant's validation asks for at least one condition and accepts
    // several, ORed (`ValueChecker for FieldCondition`); `or_match` carries
    // the second, a range when there is one.
    var out: ?cfilter.Condition = null;
    for ([_]?cfilter.Match{ match, geo[0], geo[1], geo[2], ranged }) |part| {
        const m = part orelse continue;
        if (out) |*c| {
            if (c.or_match != null) return unimplemented("a FieldCondition ORing more than two conditions");
            c.or_match = m;
        } else out = .{ .key = k, .match = m };
    }
    return out orelse invalidArgument("FieldCondition without a match or any other condition (at least one must be specified)");
}

/// The key of an `IsEmptyCondition`/`IsNullCondition { string key = 1; }`.
fn decodeConditionKey(r: *Reader) DecodeError![]const u8 {
    var key: []const u8 = &.{};
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field == 1) key = try r.bytes() else try r.skip(t.wire_type);
    }
    return key;
}

/// Add a decoded condition, its key read as the JSON path Qdrant reads it
/// as (`json_path_from_proto`, lib/api/src/conversions/json.rs:44, refusing
/// what does not parse with its message).
fn addKeyed(out: *cfilter.Filter, clause: cfilter.Filter.Clause, c: cfilter.Condition) DecodeError!void {
    out.addPath(clause, c) catch |e| return switch (e) {
        error.TooManyConditions => unimplemented("more than 16 field conditions in one filter clause (a prefetch adds its own to the query's)"),
        error.InvalidPath => invalidJsonPath(c.key),
        error.PathTooLong => unimplemented("a filter with more than 32 JSON path steps over its conditions"),
    };
}

threadlocal var path_detail: [160]u8 = undefined;

/// Qdrant's `Invalid json path: '<key>'`, a long key cut short.
pub fn invalidJsonPath(key: []const u8) DecodeError {
    const shown = key[0..@min(key.len, 120)];
    return invalidArgument(std.fmt.bufPrint(&path_detail, "Invalid json path: '{s}'", .{shown}) catch "Invalid json path");
}

/// The four `optional` bounds `lt = 1; gt = 2; gte = 3; lte = 4;` of a range
/// message, each read by `readOne` given its wire type, folded into `R`. A
/// bound is present when it is on the wire, zero included.
fn decodeBounds(comptime R: type, comptime T: type, r: *Reader, comptime readOne: fn (*Reader, wire.WireType) DecodeError!T) DecodeError!R {
    var b: [4]?T = .{ null, null, null, null };
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field < 1 or t.field > 4) {
            try r.skip(t.wire_type);
            continue;
        }
        b[t.field - 1] = try readOne(r, t.wire_type);
    }
    return R.fromBounds(b[0], b[1], b[2], b[3]);
}

/// `ValuesCount { optional uint64 lt = 1; optional uint64 gt = 2; optional
/// uint64 gte = 3; optional uint64 lte = 4; }` (VERIFIED, qdrant_common.proto).
fn decodeValuesCount(r: *Reader) DecodeError!cfilter.ValuesCount {
    return decodeBounds(cfilter.ValuesCount, u64, r, readCountBound);
}

fn readCountBound(r: *Reader, wt: wire.WireType) DecodeError!u64 {
    if (wt != .varint) return invalidArgument("ValuesCount bound is not a uint64");
    return r.varint();
}

/// `DatetimeRange { optional google.protobuf.Timestamp lt = 1; gt = 2;
/// gte = 3; lte = 4; }` (VERIFIED, qdrant_common.proto), each a
/// `Timestamp { int64 seconds = 1; int32 nanos = 2; }`.
fn decodeDatetimeRange(r: *Reader) DecodeError!value_mod.DatetimeRange {
    return decodeBounds(value_mod.DatetimeRange, value_mod.Instant, r, readTimestampBound);
}

pub fn readTimestampBound(r: *Reader, wt: wire.WireType) DecodeError!value_mod.Instant {
    if (wt != .length_delimited) return invalidArgument("DatetimeRange bound is not a Timestamp");
    var ts = try r.nested();
    var seconds: i64 = 0;
    var nanos: i32 = 0;
    while (!ts.atEnd()) {
        const tt = try ts.tag();
        switch (tt.field) {
            1 => seconds = @bitCast(try ts.varint()),
            2 => nanos = @bitCast(try ts.varint32()),
            else => try ts.skip(tt.wire_type),
        }
    }
    // Qdrant's message (`try_date_time_from_proto`).
    return value_mod.instantFromTimestamp(seconds, nanos) orelse
        invalidArgument("Unable to parse timestamp");
}

/// `Range { optional double lt = 1; optional double gt = 2; optional double
/// gte = 3; optional double lte = 4; }` (VERIFIED, qdrant_common.proto).
fn decodeRange(r: *Reader) DecodeError!value_mod.Range {
    return decodeBounds(value_mod.Range, f64, r, readDoubleBound);
}

fn readDoubleBound(r: *Reader, wt: wire.WireType) DecodeError!f64 {
    if (wt != .fixed64) return invalidArgument("Range bound is not a double");
    return r.double();
}

/// `Match.text`, `phrase` or `text_any`. The query is checked once here
/// rather than per point: valid UTF-8, and within the bounds `textMatches`
/// holds on its stack. The count is the default tokenizer's: which index the
/// field has is not known here, and one that splits further (`code`,
/// `whitespace`, or a `prefix` index's phrase) can pass 64 on a query this
/// admits. Such a query matches nothing (docs/backlog.md).
fn decodeTextMatch(query: []const u8, kind: cfilter.TextKind) DecodeError!cfilter.TextMatch {
    if (!std.unicode.utf8ValidateSlice(query)) return invalidArgument("text match is not valid UTF-8");
    if (query.len > cfilter.max_text_query_bytes)
        return unimplemented("a full-text match longer than 2048 bytes");
    // Counted without lowercasing, which is the only step that allocates:
    // with stopwords off the count is the same, and the decoder stays off
    // the heap (it fell back to `page_allocator` past a 2 KiB scratch).
    var it = text_mod.tokenizer.TokenIterator.init(.failing, .{ .lowercase = false }, query);
    defer it.deinit();
    var n: usize = 0;
    while (it.next() catch return invalidArgument("text match is not valid UTF-8")) |_| n += 1;
    if (n > cfilter.max_text_query_tokens)
        return unimplemented("a full-text match of more than 64 tokens");
    return .{ .query = query, .kind = kind };
}

/// `Match { keyword = 1; integer = 2; boolean = 3; text = 4; keywords = 5;
/// integers = 6; except_integers = 7; except_keywords = 8; phrase = 9;
/// text_any = 10; prefix = 11; }`.
fn decodeMatch(r: *Reader) DecodeError!cfilter.Match {
    var out: ?cfilter.Match = null;
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            2, 3 => if (t.wire_type != .varint) return error.InvalidWireType,
            1, 4...12 => if (t.wire_type != .length_delimited) return error.InvalidWireType,
            else => {},
        }
        out = switch (t.field) {
            1 => .{ .keyword = try r.bytes() },
            2 => .{ .integer = @bitCast(try r.varint()) },
            3 => .{ .boolean = try r.boolean() },
            4 => .{ .text = try decodeTextMatch(try r.bytes(), .all) },
            9 => .{ .text = try decodeTextMatch(try r.bytes(), .phrase) },
            10 => .{ .text = try decodeTextMatch(try r.bytes(), .any) },
            // Validate every member before borrowing the list. In particular,
            // an error during an except match must never widen a write filter.
            5, 8 => blk: {
                const raw = try r.bytes();
                var list = value_mod.RepeatedStrings.init(raw);
                while (try list.next()) |s| if (!std.unicode.utf8ValidateSlice(s)) return invalidArgument("invalid UTF-8 in match list");
                break :blk if (t.field == 5) .{ .keywords = raw } else .{ .except_keywords = raw };
            },
            6, 7 => blk: {
                const raw = try r.bytes();
                var list = value_mod.RepeatedIntegers.init(raw);
                while (try list.next()) |_| {}
                break :blk if (t.field == 6) .{ .integers = raw } else .{ .except_integers = raw };
            },
            11 => .{ .prefix = try r.bytes() },
            12 => .{ .substring = try r.bytes() },
            else => {
                try r.skip(t.wire_type);
                continue;
            },
        };
    }
    return out orelse invalidArgument("Match without a value");
}

test "a text match is counted to its token limit without allocating" {
    // 64 tokens of uppercase non-ASCII pass, a 65th is refused by name; the
    // count never lowercases, so nothing here touches an allocator.
    var buf: [65 * 5]u8 = undefined;
    for (0..65) |i| @memcpy(buf[i * 5 ..][0..5], "ÉÉ ");
    _ = try decodeTextMatch(buf[0 .. 64 * 5], .all);
    try std.testing.expectError(DecodeError.Unimplemented, decodeTextMatch(&buf, .all));
    try std.testing.expectError(DecodeError.InvalidArgument, decodeTextMatch("\xff", .all));
}

fn fieldCondition(r: *Reader, field: u32, out: *cfilter.Filter, clause: cfilter.Filter.Clause) DecodeError!void {
    switch (field) {
        1 => {
            var fc = try r.nested();
            try addKeyed(out, clause, try decodeFieldCondition(&fc));
        },
        // `IsEmptyCondition { string key = 1; }` and `IsNullCondition`,
        // the same shape, which Qdrant checks with `check_is_empty` (every
        // value the path reaches empty) and `check_is_null` (any of them
        // null), lib/segment/src/common/utils.rs:20. The second is the
        // `FieldCondition` form set to `true`; the first is that only
        // where the path reaches one value, so it has its own `Match`.
        2, 5 => {
            var kc = try r.nested();
            const key = try decodeConditionKey(&kc);
            const m: cfilter.Match = if (field == 2) .all_empty else .{ .is_null = true };
            try addKeyed(out, clause, .{ .key = key, .match = m });
        },
        else => unreachable,
    }
}
