//! Walk the same query inputs for scoring and for prefetch exclusions.
const std = @import("std");
const Reader = @import("../wire.zig").Reader;
const msg = @import("../proto/messages.zig");
const core = @import("../core/core.zig");
const points = @import("points.zig");
const index = @import("../index/index.zig");

pub const Role = enum { target, positive, negative };

fn read(r: *Reader) !msg.VectorInput {
    var sub = try r.nested();
    return msg.VectorInput.decode(&sub);
}

fn context(r: *Reader, visitor: anytype) !void {
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != 1) {
            try r.skip(t.wire_type);
            continue;
        }
        var pair = try r.nested();
        var pos: ?msg.VectorInput = null;
        var neg: ?msg.VectorInput = null;
        while (!pair.atEnd()) {
            const k = try pair.tag();
            switch (k.field) {
                1 => pos = try read(&pair),
                2 => neg = try read(&pair),
                else => try pair.skip(k.wire_type),
            }
        }
        try visitor.accept(.positive, pos orelse return error.InvalidArgument);
        try visitor.accept(.negative, neg orelse return error.InvalidArgument);
    }
}

pub fn visit(query: msg.Query, visitor: anytype) !void {
    const ex = switch (query) {
        .nearest => |input| return visitor.accept(.target, input),
        .mmr => |m| return visitor.accept(.target, m.nearest),
        .examples => |ex| ex,
        .sample, .order_by, .text, .fusion, .formula => return,
    };
    var r = Reader.init(ex.raw);
    if (ex.kind == .context) return context(&r, visitor);
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => try visitor.accept(if (ex.kind == .discover) .target else .positive, try read(&r)),
            2 => if (ex.kind == .discover) {
                var child = try r.nested();
                try context(&child, visitor);
            } else try visitor.accept(.negative, try read(&r)),
            else => try r.skip(t.wire_type),
        }
    }
}

/// All stages must exclude the references of the root and of every other
/// stage before applying their limits. Scoring reports missing references.
pub const Exclusions = struct {
    coll: *const core.Collection,
    alloc: std.mem.Allocator,
    offsets: std.AutoHashMapUnmanaged(u32, void) = .empty,

    pub fn deinit(self: *Exclusions) void {
        self.offsets.deinit(self.alloc);
    }

    pub fn collect(self: *Exclusions, root: msg.QueryPoints, stages: []const msg.QueryPoints) !void {
        if (root.query) |q| try visit(q, self);
        for (stages) |stage| if (stage.query) |q| try visit(q, self);
    }

    fn accept(self: *Exclusions, _: Role, raw: msg.VectorInput) !void {
        if (raw != .id) return;
        const id = points.toExternalId(raw.id) orelse return error.InvalidArgument;
        const off = self.coll.liveOffset(id) orelse return;
        try self.offsets.put(self.alloc, off, {});
    }

    pub fn filter(self: *const Exclusions) ?index.hnsw.Index.Filter {
        if (self.offsets.count() == 0) return null;
        return .{ .ctx = self, .pred = admits };
    }

    fn admits(ctx: *const anyopaque, off: u32) bool {
        const self: *const Exclusions = @ptrCast(@alignCast(ctx));
        return !self.offsets.contains(off);
    }
};
