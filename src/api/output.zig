//! Shared vector projections for retrieved and scored points.
const std = @import("std");
const msg = @import("../proto/messages.zig");
const qry = @import("../proto/queries.zig");
const core = @import("../core/core.zig");
const wire = @import("../wire.zig");
const points = @import("points.zig");
const Writer = wire.Writer;

const selector_mod = @import("vector_selector.zig");
pub const Projection = selector_mod.Projection;
pub const resolve = selector_mod.resolve;
pub fn retrieved(w: *Writer, field: u32, coll: *core.Collection, off: u32, with_payload: bool, selector: ?qry.PayloadSelector, vectors: Projection, value: ?core.payload.OrderValue) Writer.Error!void {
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

pub fn scored(w: *Writer, field: u32, coll: *core.Collection, off: u32, input: msg.ScoredPoint, selector: ?qry.PayloadSelector, vectors: Projection) Writer.Error!void {
    const nested = try w.beginNested(field, 3);
    var point = input;
    if (selector != null) point.payload = &.{};
    try point.encode(w);
    if (selector) |s| try s.write(w, input.payload);
    if (vectors.requested) try writeVectors(w, 6, coll, off, vectors);
    try w.endNested(nested);
}

fn writeVectors(w: *Writer, field: u32, coll: *core.Collection, off: u32, selection: Projection) Writer.Error!void {
    // A replacement may free sparse storage or overwrite a dense row.
    coll.write_lock.lock();
    defer coll.write_lock.unlock();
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
