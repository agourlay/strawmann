//! Strict-mode configuration. Optional fields retain presence across partial
//! updates. The two per-vector maps borrow the request until copied by own().
const std = @import("std");
const wire = @import("../wire.zig");
const Allocator = std.mem.Allocator;

pub const Limits = struct {
    max_timeout: ?u64 = null,
    unindexed_filtering_retrieve: ?bool = null,
    unindexed_filtering_update: ?bool = null,
    search_max_hnsw_ef: ?u64 = null,
    search_allow_exact: ?bool = null,
    search_max_oversampling: ?f32 = null,
    upsert_max_batchsize: ?u64 = null,
    max_collection_vector_size_bytes: ?u64 = null,
    read_rate_limit: ?u64 = null,
    write_rate_limit: ?u64 = null,
    max_collection_payload_size_bytes: ?u64 = null,
    filter_max_conditions: ?u64 = null,
    condition_max_size: ?u64 = null,
    multivector_config: ?[]const u8 = null,
    sparse_config: ?[]const u8 = null,
    max_points_count: ?u64 = null,
    max_payload_index_count: ?u64 = null,
    search_max_batchsize: ?u64 = null,
    require_tenant_filter: ?bool = null,

    const fields = .{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23 };

    pub fn read(self: *Limits, field: u32, r: *wire.Reader) !bool {
        inline for (@typeInfo(Limits).@"struct".field_names, fields) |f, id| {
            if (field == id) {
                @field(self, f) = switch (@FieldType(Limits, f)) {
                    ?u64 => blk: {
                        const v = try r.varint();
                        // Qdrant's `range(min = 1)` fields; 0 is a value of the others.
                        const positive = switch (id) {
                            3, 11, 12, 18 => true,
                            else => false,
                        };
                        if (positive and v == 0) return error.InvalidArgument;
                        break :blk v;
                    },
                    ?bool => try r.boolean(),
                    ?f32 => blk: {
                        const v = try r.float();
                        if (!std.math.isFinite(v) or v < 1) return error.InvalidArgument;
                        break :blk v;
                    },
                    ?[]const u8 => blk: {
                        const raw = try r.bytes();
                        _ = try namedLimit(raw, null, if (id == 16) 1 else 10);
                        break :blk raw;
                    },
                    else => unreachable,
                };
                return true;
            }
        }
        return false;
    }

    /// What to say of a value `read` refused as InvalidArgument.
    pub fn refusal(field: u32) []const u8 {
        inline for (@typeInfo(Limits).@"struct".field_names, fields) |f, id| {
            if (field == id) return "invalid strict_mode_config." ++ f;
        }
        return "";
    }

    pub fn write(self: Limits, w: *wire.Writer) wire.Writer.Error!void {
        inline for (@typeInfo(Limits).@"struct".field_names, fields) |f, id| {
            if (@field(self, f)) |v| switch (@FieldType(Limits, f)) {
                ?u64 => try w.writeVarintFieldAlways(id, v),
                ?bool => try w.writeVarintFieldAlways(id, @intFromBool(v)),
                ?f32 => try w.writeFloatFieldAlways(id, v),
                ?[]const u8 => {
                    try w.tag(id, .length_delimited);
                    try w.varint(v.len);
                    try w.raw(v);
                },
                else => unreachable,
            };
        }
    }
    pub fn empty(self: Limits) bool {
        inline for (@typeInfo(Limits).@"struct".field_names) |f| if (@field(self, f) != null) return false;
        return true;
    }
    pub fn merge(self: *Limits, patch: Limits) void {
        inline for (@typeInfo(Limits).@"struct".field_names) |f| if (@field(patch, f)) |v| {
            @field(self, f) = v;
        };
    }
    pub fn own(self: Limits, a: Allocator) !Limits {
        var result = self;
        if (self.multivector_config) |raw| result.multivector_config = try a.dupe(u8, raw);
        errdefer if (result.multivector_config) |raw| a.free(raw);
        if (self.sparse_config) |raw| result.sparse_config = try a.dupe(u8, raw);
        return result;
    }
    pub fn deinit(self: Limits, a: Allocator) void {
        if (self.multivector_config) |raw| a.free(raw);
        if (self.sparse_config) |raw| a.free(raw);
    }
    pub fn tooMany(self: Limits, name: []const u8, count: usize, sparse: bool) bool {
        const raw = (if (sparse) self.sparse_config else self.multivector_config) orelse return false;
        const max = namedLimit(raw, name, if (sparse) 10 else 1) catch return true;
        return count > (max orelse return false);
    }
};

fn namedLimit(raw: []const u8, name: ?[]const u8, field: u32) !?u64 {
    var r = wire.Reader.init(raw);
    var result: ?u64 = null;
    while (!r.atEnd()) {
        const tag = try r.tag();
        if (tag.field != 1) return error.InvalidArgument;
        var entry = try r.nested();
        var key: []const u8 = "";
        var limit: ?u64 = null;
        while (!entry.atEnd()) {
            const t = try entry.tag();
            switch (t.field) {
                1 => key = try entry.bytes(),
                2 => {
                    var row = try entry.nested();
                    while (!row.atEnd()) {
                        const k = try row.tag();
                        if (k.field != field) return error.InvalidArgument;
                        limit = try row.varint();
                        if (limit == 0) return error.InvalidArgument;
                    }
                },
                else => return error.InvalidArgument,
            }
        }
        if (name) |n| if (std.mem.eql(u8, key, n)) {
            result = limit;
        };
    }
    return result;
}

/// Token bucket in units of one minute of nanoseconds per operation.
pub const Rate = struct {
    lock: @import("../lock.zig").Mutex = .{},
    last: u64 = 0,
    credit: u128 = 0,
    pub fn admit(self: *Rate, limit: ?u64, cost: usize) bool {
        const n: u128 = limit orelse return true;
        self.lock.lock();
        defer self.lock.unlock();
        const now = @import("../sysinfo.zig").monotonicNs();
        const minute = std.time.ns_per_min;
        self.credit = if (self.last == 0) n * minute else @min(n * minute, self.credit +| n * (now -| self.last));
        self.last = now;
        const charge = @as(u128, cost) * minute;
        if (charge > self.credit) return false;
        self.credit -= charge;
        return true;
    }
};

test "simulation rate credit refills at exact boundaries and caps at one minute" {
    const clock = @import("../sysinfo.zig").VirtualTime;
    clock.start();
    defer clock.stop();
    var rate: Rate = .{};
    try std.testing.expect(rate.admit(2, 2));
    try std.testing.expect(!rate.admit(2, 1));
    try clock.advance(30 * std.time.ns_per_s - 1);
    try std.testing.expect(!rate.admit(2, 1));
    try clock.advance(1);
    try std.testing.expect(rate.admit(2, 1));
    try clock.advance(10 * std.time.ns_per_min);
    try std.testing.expect(!rate.admit(2, 3));
    try std.testing.expect(rate.admit(2, 2));
    try std.testing.expect(!rate.admit(2, 1));
}
