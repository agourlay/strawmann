//! Additional named spaces. Each column owns its rows under the collection
//! write lock. Filters need only an atomic presence flag.
const std = @import("std");
const dist = @import("../dist/dist.zig");
pub const SparsePair = struct { dim: u32, value: f32 };
const Allocator = std.mem.Allocator;

pub const Dense = struct {
    dim: usize,
    metric: dist.Metric,
    datatype: dist.Datatype = .float32,

    pub fn prepare(self: Dense, row: []f32) void {
        _ = dist.norm.preprocessInPlace(self.datatype, self.metric, row);
        @import("multivector.zig").convert(self.datatype, row);
    }

    pub fn similarity(self: Dense, a: []const f32, b: []const f32) f32 {
        const s = dist.similarity(self.metric.kernel(), a, b);
        if (self.datatype == .uint8 and self.metric == .cosine and s != 0)
            return s / @sqrt(dist.similarity(.dot, a, a) * dist.similarity(.dot, b, b));
        return s;
    }
};

pub const Spec = struct {
    name: []const u8,
    kind: union(enum) { dense: Dense, sparse },
};

/// Which unnamed vectors a point has, one byte a point: a missing vector is
/// not an all-zero one.
pub const Presence = packed struct(u8) {
    dense: bool = false,
    sparse: bool = false,
    _: u6 = 0,
};

pub const Mask = struct {
    dense: bool = false,
    sparse: bool = false,
    extra: u32 = 0,

    pub fn all() Mask {
        return .{ .dense = true, .sparse = true, .extra = std.math.maxInt(u32) };
    }
    pub fn empty(self: Mask) bool {
        return !self.dense and !self.sparse and self.extra == 0;
    }
    pub fn bit(i: usize) u32 {
        return @as(u32, 1) << @intCast(i);
    }
};

pub const Row = union(enum) {
    none,
    dense: []f32,
    sparse: []SparsePair,

    pub fn free(self: Row, alloc: Allocator) void {
        switch (self) {
            .none => {},
            inline else => |v| alloc.free(v),
        }
    }
};

pub const Column = struct {
    name: []const u8,
    kind: @FieldType(Spec, "kind"),
    rows: []Row,
    present: []bool,

    pub fn initAll(alloc: Allocator, specs: []const Spec, capacity: usize) ![]Column {
        const cols = try alloc.alloc(Column, specs.len);
        var initialized: usize = 0;
        errdefer {
            for (cols[0..initialized]) |*c| c.deinit(alloc);
            alloc.free(cols);
        }
        for (cols, specs) |*c, spec| {
            const name = try alloc.dupe(u8, spec.name);
            errdefer alloc.free(name);
            const rows = try alloc.alloc(Row, capacity);
            errdefer alloc.free(rows);
            const present = try alloc.alloc(bool, capacity);
            @memset(present, false);
            c.* = .{ .name = name, .kind = spec.kind, .rows = rows, .present = present };
            initialized += 1;
        }
        return cols;
    }

    pub fn deinit(self: *Column, alloc: Allocator) void {
        for (self.present, 0..) |has_row, i| if (has_row) self.rows[i].free(alloc);
        alloc.free(self.rows);
        alloc.free(self.present);
        alloc.free(self.name);
    }

    pub fn has(self: *const Column, off: u32) bool {
        return @atomicLoad(bool, &self.present[off], .acquire);
    }

    pub fn replace(self: *Column, alloc: Allocator, off: u32, row: Row) void {
        if (self.has(off)) self.rows[off].free(alloc);
        self.rows[off] = row;
        @atomicStore(bool, &self.present[off], row != .none, .release);
    }
};
