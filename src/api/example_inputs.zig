//! Walk the same query inputs for scoring and for prefetch exclusions.
const std = @import("std");
const Reader = @import("../wire.zig").Reader;
const msg = @import("../proto/messages.zig");
const core = @import("../core/core.zig");
const limits = @import("limits.zig");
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
        try self.collectQuery(root);
        for (stages) |stage| try self.collectTree(stage);
    }

    fn collectQuery(self: *Exclusions, q: msg.QueryPoints) !void {
        if (q.lookup) |l| if (!std.mem.eql(u8, l.collection, self.coll.name)) return;
        if (q.query) |query| try visit(query, self);
    }

    fn collectTree(self: *Exclusions, q: msg.QueryPoints) !void {
        try self.collectQuery(q);
        for (0..q.prefetch_len) |i| try self.collectTree(try q.prefetchStage(i));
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

/// Resolve multivector lengths under the writer lock. Account for fetching
/// examples by ID and the exclusion filter as well as the actual search.
const Cost = struct {
    coll: *core.Collection,
    name: []const u8,
    vectors: usize = 0,
    ids: usize = 0,
    pub fn accept(self: *Cost, _: Role, input: msg.VectorInput) !void {
        self.vectors += switch (input) {
            .multi => |mv| limits.repeatedCount(mv.raw, 1),
            .id => |pid| blk: {
                self.ids += 1;
                const c = self.coll;
                if (c.multi == null or !std.mem.eql(u8, self.name, c.config.dense_name)) break :blk 1;
                const id = points.toExternalId(pid) orelse return error.InvalidArgument;
                c.write_lock.lock();
                defer c.write_lock.unlock();
                const off = c.liveOffset(id) orelse break :blk 1;
                break :blk c.multi.?.get(off).len / c.config.dim;
            },
            else => 1,
        };
    }
};
pub fn queryCost(coll: *core.Collection, q: msg.QueryPoints) usize {
    if (coll.config.strict_enabled != true or coll.config.limits.read_rate_limit == null) return 1;
    const filter = q.filter() catch return 1;
    const count = limits.conditions(&filter);
    if (q.prefetch_len > 0) {
        var total: usize = 0;
        for (0..q.prefetch_len) |i| total += count + queryCost(coll, q.prefetchStage(i) catch return 1);
        return total;
    }
    var cost = Cost{ .coll = coll, .name = q.using orelse "" };
    if (q.query) |query| visit(query, &cost) catch return 1;
    return @max(1, cost.vectors) + cost.ids + @as(usize, @intFromBool(cost.ids != 0)) + count;
}
