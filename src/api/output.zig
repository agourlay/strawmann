//! Shared vector projections for retrieved and scored points.
const std = @import("std");
const msg = @import("../proto/messages.zig");
const qry = @import("../proto/queries.zig");
const core = @import("../core/core.zig");
const wire = @import("../wire.zig");
const points = @import("points.zig");
const predicate = @import("predicate.zig");
const Writer = wire.Writer;

const selector_mod = @import("vector_selector.zig");
pub const Projection = selector_mod.Projection;
pub const resolve = selector_mod.resolve;

/// `choice` is the filter a scroll picked the point by. A write may have
/// changed the point since, so it is tested again with the row it answers.
pub fn retrieved(w: *Writer, field: u32, coll: *core.Collection, off: u32, with_payload: bool, selector: ?qry.PayloadSelector, vectors: Projection, choice: ?*const core.payload.Filter) Writer.Error!void {
    // A replacement may free sparse storage or overwrite a dense row.
    // Read the payload inside the same critical section as the vectors.
    const locked = vectors.requested or choice != null;
    if (locked) coll.write_lock.lock();
    defer if (locked) coll.write_lock.unlock();
    if (!stands(coll, off, choice)) return;
    try livePoint(w, field, coll, off, with_payload, selector, vectors, null);
}

/// Whether the point is live and `choice` admits it. With a filter the caller
/// holds the writer lock.
pub fn stands(coll: *const core.Collection, off: u32, choice: ?*const core.payload.Filter) bool {
    if (coll.deleted.isSet(off)) return false;
    return if (choice) |f| predicate.matchesPoint(coll, f, off) else true;
}

/// One live point. The caller holds the writer lock if vectors are requested.
pub fn livePoint(w: *Writer, field: u32, coll: *core.Collection, off: u32, with_payload: bool, selector: ?qry.PayloadSelector, vectors: Projection, value: ?core.payload.OrderValue) Writer.Error!void {
    var uuid: [36]u8 = undefined;
    const nested = try w.beginNested(field, 3);
    const point: msg.RetrievedPoint = .{
        .id = points.toPointId(coll.id_space.external(off), &uuid),
        .payload = if (with_payload and selector == null) coll.payload.get(off) else &.{},
        .order_value = value,
    };
    try point.encode(w);
    if (selector) |s| try s.write(w, coll.payload.get(off));
    if (vectors.requested) try writeVectors(w, 4, coll, off, vectors);
    try w.endNested(nested);
}

const Hit = struct {
    score: f32,
    with_payload: bool = false,
    order_value: ?core.payload.OrderValue = null,
};

pub fn scored(w: *Writer, field: u32, coll: *core.Collection, off: u32, hit: Hit, selector: ?qry.PayloadSelector, vectors: Projection) Writer.Error!void {
    const locked = vectors.requested or hit.with_payload or selector != null;
    if (locked) coll.write_lock.lock();
    defer if (locked) coll.write_lock.unlock();
    if (coll.deleted.isSet(off)) return;
    var uuid: [36]u8 = undefined;
    const nested = try w.beginNested(field, 3);
    const point: msg.ScoredPoint = .{
        .id = points.toPointId(coll.id_space.external(off), &uuid),
        .score = hit.score,
        .version = coll.pointVersion(off),
        .payload = if (hit.with_payload and selector == null) coll.payload.get(off) else &.{},
        .order_value = hit.order_value,
    };
    try point.encode(w);
    if (selector) |s| try s.write(w, coll.payload.get(off));
    if (vectors.requested) try writeVectors(w, 6, coll, off, vectors);
    try w.endNested(nested);
}

/// The caller holds the writer lock for this entire point.
fn writeVectors(w: *Writer, field: u32, coll: *core.Collection, off: u32, selection: Projection) Writer.Error!void {
    const dense = selection.mask.dense and coll.hasDense(off);
    const sparse = selection.mask.sparse and coll.hasSparse(off);
    const outer = try w.beginNested(field, 4);
    var extra_count: usize = 0;
    var unnamed: ?[]const f32 = null;
    for (coll.extra, 0..) |*column, i| {
        if (selection.mask.extra & selector_mod.Mask.bit(i) == 0 or !column.has(off)) continue;
        extra_count += 1;
        if (column.name.len == 0) unnamed = column.rows[off].dense;
    }
    if (dense and !sparse and extra_count == 0 and coll.config.dense_name.len == 0) {
        try writeDense(w, 1, coll, off);
    } else if (!dense and !sparse and extra_count == 1 and unnamed != null) {
        try writeFloats(w, 1, unnamed.?);
    } else {
        const named = try w.beginNested(2, 4);
        if (dense) {
            const entry = try w.beginNested(1, 4);
            try w.writeStringField(1, coll.config.dense_name);
            try writeDense(w, 2, coll, off);
            try w.endNested(entry);
        }
        if (sparse) {
            const entry = try w.beginNested(1, 4);
            try w.writeStringField(1, coll.sparse.?.name);
            try writeSparse(w, coll.sparse.?.vectors[off]);
            try w.endNested(entry);
        }
        for (coll.extra, 0..) |*column, i| {
            if (selection.mask.extra & selector_mod.Mask.bit(i) == 0 or !column.has(off)) continue;
            const entry = try w.beginNested(1, 4);
            try w.writeStringField(1, column.name);
            switch (column.rows[off]) {
                .dense => |v| try writeFloats(w, 2, v),
                .sparse => |pairs| try writeSparse(w, pairs),
                .none => unreachable,
            }
            try w.endNested(entry);
        }
        try w.endNested(named);
    }
    try w.endNested(outer);
}

fn writeFloats(w: *Writer, field: u32, v: []const f32) Writer.Error!void {
    const vector = try w.beginNested(field, 4);
    const data = try w.beginNested(101, 4);
    try w.writePackedFloats(1, v);
    try w.endNested(data);
    try w.endNested(vector);
}

fn writeDense(w: *Writer, field: u32, coll: *core.Collection, off: u32) Writer.Error!void {
    const vector = try w.beginNested(field, 4);
    if (coll.multi) |*multi| {
        const list = try w.beginNested(103, 4);
        var rows = std.mem.window(f32, multi.get(off), coll.config.dim, coll.config.dim);
        while (rows.next()) |row| {
            const part = try w.beginNested(1, 4);
            try w.writePackedFloats(1, row);
            try w.endNested(part);
        }
        try w.endNested(list);
    } else {
        const data = try w.beginNested(101, 4);
        switch (coll.config.datatype) {
            .float32 => try w.writePackedFloats(1, coll.space.row(off)),
            .float16 => for (coll.space.rowF16(off)) |x| try w.writeFloatFieldAlways(1, @floatCast(x)),
            .uint8 => for (coll.space.rowU8(off)) |x| try w.writeFloatFieldAlways(1, @floatFromInt(x)),
        }
        try w.endNested(data);
    }
    try w.endNested(vector);
}

fn writeSparse(w: *Writer, items: []const core.sparse.Pair) Writer.Error!void {
    const vector = try w.beginNested(2, 4);
    const pairs = try w.beginNested(102, 4);
    for (items) |pair| {
        try w.writeFloatFieldAlways(1, pair.value);
        try w.writeVarintFieldAlways(2, pair.dim);
    }
    try w.endNested(pairs);
    try w.endNested(vector);
}

test "a point projection waiting on an overwrite reads its new payload and vectors together" {
    const t = std.testing;
    var coll = try core.Collection.init(t.allocator, "projection", .{ .dim = 1, .metric = .dot, .capacity = 1 });
    defer coll.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const vb: @import("../core/payload_testing.zig").Vb = .{ .a = arena.allocator() };
    var first = [_]f32{1};
    const id = core.ExternalId{ .num = 1 };
    const off = try coll.upsertWithPayload(id, &first, vb.payload(&.{.{ "x", vb.int(1) }}), 3);
    const Reader = struct {
        data: [256]u8 = @splat(0),
        len: usize = 0,

        fn run(self: *@This(), collection: *core.Collection, offset: u32) void {
            var w = Writer.init(&self.data);
            retrieved(&w, 1, collection, offset, true, null, resolve(collection, .all).?, null) catch return;
            self.len = w.pos;
        }
    };
    var during: Reader = .{};
    var after: Reader = .{};
    var row = [_]f32{2};
    var prepared: [1]core.Collection.PreparedPoint = undefined;
    {
        var batch = coll.beginWrite(&prepared);
        var thread: ?std.Thread = null;
        defer if (thread) |r| r.join();
        defer batch.end();
        _ = try batch.stage(id, .{ .dense = &row }, null, vb.payload(&.{.{ "x", vb.int(2) }}), 3);
        thread = try std.Thread.spawn(.{}, Reader.run, .{ &during, &coll, off });
        // Wait for the mutex's contended state, so this also exercises a
        // reader that got as far as vector encoding before the commit.
        const start = @import("../sysinfo.zig").monotonicNs();
        while (!coll.write_lock.contendedForTest()) {
            if (@import("../sysinfo.zig").monotonicNs() -| start > 5 * std.time.ns_per_s) return error.ReaderDidNotWait;
            std.Thread.yield() catch {};
        }
        try batch.commit();
    }
    after.run(&coll, off);
    try t.expect(after.len > 0);
    try t.expectEqualSlices(u8, after.data[0..after.len], during.data[0..during.len]);

    // Bound a real scored point with a payload projection and a vector.
    const selector = qry.PayloadSelector{ .include = true, .paths = &.{ 10, 1, 'x' } };
    var w = Writer.init(&after.data);
    const vectors = resolve(&coll, .all).?;
    try scored(&w, 1, &coll, off, .{ .score = 1, .with_payload = true }, selector, vectors);
    var short = Writer.init(during.data[0 .. w.pos - 1]);
    try t.expectError(error.BufferTooSmall, scored(&short, 1, &coll, off, .{ .score = 1, .with_payload = true }, selector, vectors));
}
