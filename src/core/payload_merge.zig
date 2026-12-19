//! Merge SetPayload entries at a JSON path, preserving unrelated wire values.
const std = @import("std");
const value = @import("value.zig");
const path = @import("path.zig");
const Steps = []const path.PathStep;
const Buffer = std.ArrayList(u8);
const Error = error{ OutOfMemory, PayloadTooLarge, InvalidPayload };

pub const Patch = struct {
    entries: []const u8 = &.{},
    field: u32 = 3,
    mode: enum { merge, replace, remove } = .merge,
    keys: []const u8 = &.{},
    steps: Steps = &.{},

    pub fn apply(self: Patch, alloc: std.mem.Allocator, blob: []const u8, out: *Buffer) !void {
        const writer: Merge = .{ .patch = self, .alloc = alloc };
        if (self.mode != .remove) return writer.object(out, blob, self.steps, true);
        var next: Buffer = .empty;
        defer next.deinit(alloc);
        var it = value.WireEntries.init(self.keys, self.field);
        var current = blob;
        while (try it.next()) |key| {
            var steps: [path.max_path_steps + 1]path.PathStep = undefined;
            const parsed = try path.parsePath(key, steps[1..]);
            steps[0] = .{ .key = parsed.first };
            // Qdrant allows traversal through an index and clearing an
            // entire array with [], but never shifts individual elements.
            if (steps[parsed.steps] == .index) continue;
            next.clearRetainingCapacity();
            try writer.object(&next, current, steps[0 .. parsed.steps + 1], true);
            std.mem.swap(Buffer, &next, out);
            current = out.items;
        }
        if (current.ptr == blob.ptr) try out.appendSlice(alloc, blob);
    }
};

const Merge = struct {
    patch: Patch,
    alloc: std.mem.Allocator,

    fn append(self: Merge, out: *Buffer, tag: ?u8, raw: []const u8) Error!void {
        if (out.items.len + raw.len > value.max_blob) return error.PayloadTooLarge;
        if (tag) |t| try out.append(self.alloc, t);
        try value.frameInto(out, self.alloc, raw);
    }

    fn replaced(self: Merge, key: []const u8) Error!bool {
        var incoming = value.WireEntries.init(self.patch.entries, self.patch.field);
        while (incoming.next() catch return error.InvalidPayload) |entry| {
            const kv = value.splitEntry(entry) orelse continue;
            if (std.mem.eql(u8, key, kv.key)) return true;
        }
        return false;
    }

    fn object(self: Merge, out: *Buffer, bytes: []const u8, steps: Steps, root: bool) Error!void {
        const source = if (steps.len == 0 and self.patch.mode == .replace) &.{} else bytes;
        var blob = value.BlobIterator.init(source);
        var map = value.Elems.init(source);
        const tag: ?u8 = if (root) null else 10;
        var previous: []const u8 = &.{};
        while (if (root) blob.next() else map.next() catch return error.InvalidPayload) |entry| {
            const kv = value.splitEntry(entry) orelse continue;
            if (steps.len > 0) {
                if (std.mem.eql(u8, steps[0].key, kv.key)) {
                    previous = kv.value;
                    continue;
                }
            } else if (try self.replaced(kv.key)) continue;
            try self.append(out, tag, entry);
        }
        if (steps.len == 0) {
            var incoming = value.WireEntries.init(self.patch.entries, self.patch.field);
            while (incoming.next() catch return error.InvalidPayload) |entry| {
                const kv = value.splitEntry(entry) orelse continue;
                if (self.patch.mode == .replace or (value.decode(kv.value) catch return error.InvalidPayload) != .null) try self.append(out, tag, entry);
            }
            return;
        }
        if (self.patch.mode == .remove and (steps.len == 1 or previous.len == 0)) return;
        var entry: Buffer = .empty;
        defer entry.deinit(self.alloc);
        try self.append(&entry, 10, steps[0].key);
        try self.update(&entry, 18, previous, steps[1..]);
        try self.append(out, tag, entry.items);
    }

    fn update(self: Merge, out: *Buffer, tag: u8, raw: []const u8, steps: Steps) Error!void {
        const old = value.decode(raw) catch return error.InvalidPayload;
        var body: Buffer = .empty;
        defer body.deinit(self.alloc);
        const array = steps.len != 0 and steps[0] != .key;
        if (self.patch.mode == .remove and (if (array) old != .list else old != .@"struct")) return self.append(out, tag, raw);
        if (array) {
            var it = value.Elems.init(if (old == .list) old.list else &.{});
            var i: usize = 0;
            while (it.next() catch return error.InvalidPayload) |elem| : (i += 1) {
                if (steps[0] == .wildcard or steps[0].index == i) {
                    if (self.patch.mode == .remove and steps.len == 1) continue;
                    try self.update(&body, 10, elem, steps[1..]);
                } else try self.append(&body, 10, elem);
            }
        } else try self.object(&body, if (old == .@"struct") old.@"struct" else &.{}, steps, false);
        var encoded: Buffer = .empty;
        defer encoded.deinit(self.alloc);
        try self.append(&encoded, if (array) 58 else 50, body.items);
        try self.append(out, tag, encoded.items);
    }
};

test "deleting an individual array index preserves positions, wildcard clears the list" {
    const blob = "\x12\x0a\x04tags\x12\x0a\x3a\x08\x0a\x02\x18\x01\x0a\x02\x18\x02";
    const alloc = std.testing.allocator;
    var out: Buffer = .empty;
    defer out.deinit(alloc);
    const single = Patch{ .mode = .remove, .keys = "\x1a\x07tags[1]" };
    try single.apply(alloc, blob, &out);
    try std.testing.expectEqualStrings(blob, out.items);
    out.clearRetainingCapacity();
    const all = Patch{ .mode = .remove, .keys = "\x1a\x06tags[]" };
    try all.apply(alloc, blob, &out);
    try std.testing.expectEqualStrings("\x0a\x0a\x04tags\x12\x02\x3a\x00", out.items);
}
