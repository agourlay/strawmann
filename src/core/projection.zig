//! Include and exclude selectors over payload map entries and nested Values.
//! Copy whole selected subtrees verbatim. Only rebuild ancestors of selected paths.
const std = @import("std");
const value = @import("value.zig");
const path = @import("path.zig");
const Writer = @import("../wire.zig").Writer;

pub const Selector = struct {
    include: bool,
    paths: []const u8,

    pub fn validate(self: Selector) !void {
        var it = value.RepeatedStrings.init(self.paths);
        var steps: [path.max_path_steps]path.PathStep = undefined;
        while (try it.next()) |name| _ = try path.parsePath(name, &steps);
    }

    const Action = enum { copy, skip, descend };
    fn action(self: Selector, trail: []const path.PathStep) Action {
        var it = value.RepeatedStrings.init(self.paths);
        var steps: [path.max_path_steps]path.PathStep = undefined;
        var prefix = false;
        while (it.next() catch @panic("validated selector changed")) |name| {
            const parsed = path.parsePath(name, &steps) catch @panic("validated selector changed");
            if (!std.mem.eql(u8, parsed.first, trail[0].key) or parsed.steps < trail.len - 1) continue;
            for (trail[1..], steps[0 .. trail.len - 1]) |actual, wanted| {
                if (!wanted.eql(actual)) break;
            } else {
                if (parsed.steps == trail.len - 1) return if (self.include) .copy else .skip;
                prefix = true;
            }
        }
        if (prefix) return .descend;
        return if (self.include) .skip else .copy;
    }

    pub fn write(self: Selector, w: *Writer, blob: []const u8) Writer.Error!void {
        var trail: [path.max_path_steps + 1]path.PathStep = undefined;
        var it = value.BlobIterator.init(blob);
        while (it.next()) |entry| try self.mapEntry(w, 2, entry, &trail, 0);
    }

    fn mapEntry(self: Selector, w: *Writer, field: u32, entry: []const u8, trail: []path.PathStep, depth: usize) Writer.Error!void {
        const kv = value.splitEntry(entry) orelse return;
        trail[depth] = .{ .key = kv.key };
        switch (self.action(trail[0 .. depth + 1])) {
            .skip => return,
            .copy => try copy(w, field, entry),
            .descend => {
                const start = w.pos;
                const m = try w.beginNested(field, 4);
                try w.writeStringField(1, kv.key);
                if (try self.descend(w, 2, kv.value, trail, depth + 1)) try w.endNested(m) else {
                    w.pos = start;
                }
            },
        }
    }

    fn descend(self: Selector, w: *Writer, field: u32, raw: []const u8, trail: []path.PathStep, depth: usize) Writer.Error!bool {
        const decoded = value.decode(raw) catch return false;
        if (decoded != .@"struct" and decoded != .list) {
            // Qdrant keeps a selected scalar even if the path continues.
            try copy(w, field, raw);
            return true;
        }
        const outer = try w.beginNested(field, 4);
        const object = decoded == .@"struct";
        const inner = try w.beginNested(if (object) value.value_struct else value.value_list, 4);
        var it = value.Elems.init(if (object) decoded.@"struct" else decoded.list);
        while (it.next() catch null) |elem| {
            if (object) {
                try self.mapEntry(w, 1, elem, trail, depth);
            } else {
                // Projection walks arrays at [] regardless of position.
                // Numeric indices still apply to filter and update paths.
                trail[depth] = .wildcard;
                switch (self.action(trail[0 .. depth + 1])) {
                    .skip => {},
                    .copy => try copy(w, 1, elem),
                    .descend => _ = try self.descend(w, 1, elem, trail, depth + 1),
                }
            }
        }
        try w.endNested(inner);
        try w.endNested(outer);
        return true;
    }

    fn copy(w: *Writer, field: u32, raw: []const u8) Writer.Error!void {
        try w.tag(field, .length_delimited);
        try w.varint(raw.len);
        try w.raw(raw);
    }
};
