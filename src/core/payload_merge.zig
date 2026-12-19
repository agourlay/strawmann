//! Merge SetPayload entries at a JSON path, preserving unrelated wire values.
const std = @import("std");
const value = @import("value.zig");
const path = @import("path.zig");
const Steps = []const path.PathStep;
const Buffer = std.ArrayList(u8);
const Error = error{ OutOfMemory, PayloadTooLarge, InvalidPayload };

pub const Patch = struct {
    entries: []const u8,
    field: u32,
    steps: Steps = &.{},

    pub fn apply(self: Patch, alloc: std.mem.Allocator, blob: []const u8, out: *Buffer) !void {
        const writer: Merge = .{ .patch = self, .alloc = alloc };
        try writer.object(out, blob, self.steps, true);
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
        var blob = value.BlobIterator.init(bytes);
        var map = value.Elems.init(bytes);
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
                if ((value.decode(kv.value) catch return error.InvalidPayload) != .null) try self.append(out, tag, entry);
            }
            return;
        }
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
        if (array) {
            var it = value.Elems.init(if (old == .list) old.list else &.{});
            var i: usize = 0;
            while (it.next() catch return error.InvalidPayload) |elem| : (i += 1) {
                if (steps[0] == .wildcard or steps[0].index == i) {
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
