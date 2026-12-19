//! A formula variable reads the values exposed by its field index. Only
//! unindexed paths and tokenized text fall back to the original payload.
const std = @import("std");
const value = @import("value.zig");
const path = @import("path.zig");
const ids = @import("ids.zig");
const Field = @import("field_index.zig").Field;

pub const Source = enum {
    payload,
    integer_map,
    integer_range,
    float,
    keyword,
    boolean,
    datetime,
    uuid,

    pub fn fromField(field: *const Field) Source {
        return switch (field.index) {
            .geo, .text => .payload,
            .integer => |*ii| if (ii.mode == .range_only) .integer_range else .integer_map,
            inline else => |_, kind| @field(Source, @tagName(kind)),
        };
    }
};

const Result = union(enum) { missing, number: f64, not_number };

pub fn numberAt(blob: []const u8, first: []const u8, rest: []const path.PathStep, source: Source) Result {
    var visitor: Visitor = .{ .source = source };
    _ = path.visitPath(blob, first, rest, &visitor);
    return visitor.result;
}

const Visitor = struct {
    source: Source,
    result: Result = .missing,
    integer: ?i64 = null,

    pub fn visit(self: *Visitor, raw: []const u8) bool {
        const d = value.decode(raw) catch return self.invalid();
        if (d != .list) return self.add(d);
        var it = value.Elems.init(d.list);
        while (it.next() catch return self.invalid()) |elem| {
            if (self.add(value.decode(elem) catch return self.invalid())) return true;
        }
        return false;
    }

    fn nonNumeric(self: *Visitor, indexed: bool) bool {
        return if (indexed) self.invalid() else false;
    }

    fn invalid(self: *Visitor) bool {
        self.result = .not_number;
        return true;
    }

    fn add(self: *Visitor, d: value.Decoded) bool {
        const number: f64 = switch (self.source) {
            .integer_map, .integer_range => blk: {
                const n = value.indexedInteger(d) orelse return false;
                // The lookup index returns distinct integers. A range-only
                // index retains duplicates, as does a float index.
                if (self.source == .integer_map and self.integer == n) return false;
                self.integer = n;
                break :blk @floatFromInt(n);
            },
            .payload, .float => switch (d) {
                .integer => |v| @floatFromInt(v),
                .double => |v| v,
                else => return self.nonNumeric(self.source == .payload),
            },
            .keyword => return self.nonNumeric(d == .string),
            .boolean => return self.nonNumeric(d == .boolean),
            .datetime => return self.nonNumeric(d == .string and value.parseDatetime(d.string) != null),
            .uuid => return self.nonNumeric(d == .string and ids.parseUuidLenient(d.string) != null),
        };
        if (self.result != .missing) return self.invalid();
        self.result = .{ .number = number };
        return false;
    }
};

test "formula defaults depend on indexed values and integer lookup deduplicates" {
    const pt = @import("payload_testing.zig");
    var entry: [128]u8 = undefined;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.testing.allocator);
    const nums = pt.numEntry(&entry, "n", &.{ .{ .dbl = 2.0 }, .{ .int = 2 }, .{ .dbl = 1.5 } }, true);
    try value.frameInto(&buf, std.testing.allocator, nums);
    const blob = buf.items;
    try std.testing.expectEqual(2.0, numberAt(blob, "n", &.{}, .integer_map).number);
    try std.testing.expect(numberAt(blob, "n", &.{}, .integer_range) == .not_number);
    try std.testing.expect(numberAt(blob, "n", &.{}, .float) == .not_number);
    try std.testing.expect(numberAt(blob, "n", &.{}, .keyword) == .missing);
    buf.clearRetainingCapacity();
    try value.frameInto(&buf, std.testing.allocator, pt.entryBytes(&entry, "n", value.value_string, "text"));
    const text = buf.items;
    try std.testing.expect(numberAt(text, "n", &.{}, .keyword) == .not_number);
    try std.testing.expect(numberAt(text, "n", &.{}, .float) == .missing);
    try std.testing.expect(numberAt(text, "n", &.{}, .payload) == .not_number);
}
