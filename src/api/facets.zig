//! Count each indexed value once per point and break ties in its native order.
const std = @import("std");
const core = @import("../core/core.zig");
const value = @import("../core/value.zig");
const wire = @import("../wire.zig");

const Key = union(enum) {
    boolean: bool,
    integer: i64,
    string: []const u8,
    uuid: u128,

    fn from(kind: core.payload.Kind, item: value.Decoded) ?Key {
        return switch (kind) {
            .boolean => if (item == .boolean) .{ .boolean = item.boolean } else null,
            .integer => .{ .integer = value.indexedInteger(item) orelse return null },
            .keyword => if (item == .string) .{ .string = item.string } else null,
            .uuid => if (item == .string) .{ .uuid = (core.ids.parseUuidLenient(item.string) orelse return null).uuid } else null,
            else => unreachable,
        };
    }
};

pub const Facets = struct {
    alloc: std.mem.Allocator,
    kind: core.payload.Kind,
    uuids: std.AutoHashMapUnmanaged(u128, usize) = .empty,
    offset: u32 = 0,
    strings: std.StringHashMapUnmanaged(usize) = .empty,
    numbers: std.AutoHashMapUnmanaged(i64, usize) = .empty,
    hits: std.ArrayList(Hit) = .empty,

    const Hit = struct {
        key: Key,
        count: usize = 0,
        last: ?u32 = null,
        fn before(_: void, a: Hit, b: Hit) bool {
            if (a.count != b.count) return a.count > b.count;
            return switch (a.key) {
                .boolean => |v| !v and b.key.boolean,
                .integer => |n| n < b.key.integer,
                .string => |s| std.mem.lessThan(u8, s, b.key.string),
                .uuid => |u| u < b.key.uuid,
            };
        }
    };

    pub fn deinit(self: *Facets) void {
        self.uuids.deinit(self.alloc);
        self.strings.deinit(self.alloc);
        self.numbers.deinit(self.alloc);
        self.hits.deinit(self.alloc);
    }

    fn slotFor(self: *Facets, map: anytype, key: anytype) !usize {
        const e = try map.getOrPut(self.alloc, key);
        if (!e.found_existing) e.value_ptr.* = self.hits.items.len;
        return e.value_ptr.*;
    }

    pub fn visit(self: *Facets, raw: []const u8) bool {
        var values = value.Scalars.init(raw) catch return false;
        while (values.next() catch return false) |item| {
            const key = Key.from(self.kind, item) orelse continue;
            const slot = switch (key) {
                .uuid => |u| self.slotFor(&self.uuids, u),
                .string => |str| self.slotFor(&self.strings, str),
                .integer => |n| self.slotFor(&self.numbers, n),
                .boolean => |b| self.slotFor(&self.numbers, @as(i64, @intFromBool(b))),
            } catch return true;
            if (slot == self.hits.items.len) self.hits.append(self.alloc, .{ .key = key }) catch return true;
            const hit = &self.hits.items[slot];
            if (hit.last != self.offset) hit.count += 1;
            hit.last = self.offset;
        }
        return false;
    }

    pub fn encode(self: *Facets, w: *wire.Writer, limit: u64) !void {
        std.mem.sort(Hit, self.hits.items, {}, Hit.before);
        for (self.hits.items[0..@min(limit, self.hits.items.len)]) |hit| {
            const h = try w.beginNested(1, 4);
            const v = try w.beginNested(1, 4);
            switch (hit.key) {
                .boolean => |b| try w.writeVarintFieldAlways(3, @intFromBool(b)),
                .integer => |n| try w.writeVarintFieldAlways(2, @bitCast(n)),
                .uuid => |u| {
                    var uuid: [36]u8 = undefined;
                    (core.ExternalId{ .uuid = u }).formatUuid(&uuid);
                    try w.writeStringField(1, &uuid);
                },
                .string => |str| {
                    try w.tag(1, .length_delimited);
                    try w.varint(str.len);
                    try w.raw(str);
                },
            }
            try w.endNested(v);
            try w.writeVarintField(2, hit.count);
            try w.endNested(h);
        }
    }
};

test "UUID facet ties compare parsed values regardless of spelling" {
    const a = Key.from(.uuid, .{ .string = "a0000000-0000-4000-8000-000000000000" }).?;
    const b = Key.from(.uuid, .{ .string = "B0000000000040008000000000000000" }).?;
    try std.testing.expect(Facets.Hit.before({}, .{ .key = a }, .{ .key = b }));
    try std.testing.expect(!Facets.Hit.before({}, .{ .key = b }, .{ .key = a }));
}
