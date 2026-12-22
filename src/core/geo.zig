//! Geographic payload predicates. Polygon rings borrow their validated wire
//! representation so filter copies stay bounded regardless of vertex count.
const std = @import("std");
const value = @import("value.zig");
const Reader = @import("../wire.zig").Reader;

pub const Point = struct {
    lon: f64 = 0,
    lat: f64 = 0,

    pub fn fromPayload(raw: []const u8) ?Point {
        var elems = value.Elems.init(raw);
        var lon: ?f64 = null;
        var lat: ?f64 = null;
        while (elems.next() catch return null) |item| {
            const kv = value.splitEntry(item) orelse continue;
            const v = value.decode(kv.value) catch return null;
            const n: f64 = switch (v) {
                .integer => |i| @floatFromInt(i),
                .double => |d| d,
                else => continue,
            };
            if (std.mem.eql(u8, kv.key, "lon")) lon = n;
            if (std.mem.eql(u8, kv.key, "lat")) lat = n;
        }
        const p = Point{ .lon = lon orelse return null, .lat = lat orelse return null };
        return if (p.valid()) p else null;
    }
    fn valid(p: Point) bool {
        return @abs(p.lon) <= 180 and @abs(p.lat) <= 90;
    }
    fn decode(r: *Reader) !Point {
        var p: Point = .{};
        var sub = try r.nested();
        while (!sub.atEnd()) {
            const t = try sub.tag();
            switch (t.field) {
                1 => p.lon = try sub.double(),
                2 => p.lat = try sub.double(),
                else => try sub.skip(t.wire_type),
            }
        }
        if (!p.valid()) return error.InvalidArgument;
        return p;
    }
    fn distance(p: Point, q: Point) f64 {
        const rad = std.math.pi / 180.0;
        const x = @sin((p.lat - q.lat) * rad / 2);
        const y = @sin((p.lon - q.lon) * rad / 2);
        const a = x * x + @cos(p.lat * rad) * @cos(q.lat * rad) * y * y;
        return 2 * 6371008.8 * std.math.asin(@sqrt(@min(1, a)));
    }
};

pub const Region = union(enum) {
    box: struct { nw: Point, se: Point },
    radius: struct { center: Point, meters: f32 },
    polygon: []const u8,

    pub const Kind = std.meta.Tag(Region);

    /// A region from its message: `GeoBoundingBox { top_left = 1;
    /// bottom_right = 2; }`, `GeoRadius { center = 1; float radius = 2; }`
    /// or `GeoPolygon { exterior = 1; interiors = 2; }`.
    pub fn decode(kind: Kind, raw: []const u8) !Region {
        if (kind == .polygon) {
            _ = try polygonContains(raw, .{});
            return .{ .polygon = raw };
        }
        var r = Reader.init(raw);
        var start: ?Point = null;
        var end: ?Point = null;
        var radius: f32 = 0;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => start = try Point.decode(&r),
                2 => if (kind == .radius) {
                    radius = try r.float();
                } else {
                    end = try Point.decode(&r);
                },
                else => try r.skip(t.wire_type),
            }
        }
        const p = start orelse return error.InvalidArgument;
        if (kind == .box) return .{ .box = .{ .nw = p, .se = end orelse return error.InvalidArgument } };
        if (!std.math.isFinite(radius) or radius < 0) return error.InvalidArgument;
        return .{ .radius = .{ .center = p, .meters = radius } };
    }
    pub fn contains(self: Region, p: Point) bool {
        return switch (self) {
            .box => |b| p.lat < b.nw.lat and p.lat > b.se.lat and (if (b.nw.lon > b.se.lon) p.lon > b.nw.lon or p.lon < b.se.lon else p.lon > b.nw.lon and p.lon < b.se.lon),
            .radius => |r| p.distance(r.center) < r.meters,
            .polygon => |raw| polygonContains(raw, p) catch false,
        };
    }
};

fn polygonContains(raw: []const u8, p: Point) !bool {
    var r = Reader.init(raw);
    var exterior: ?bool = null;
    var excluded = false;
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field != 1 and t.field != 2) {
            try r.skip(t.wire_type);
            continue;
        }
        var ring = try r.nested();
        var count: usize = 0;
        var first: Point = .{};
        var a: Point = .{};
        var inside = false;
        while (!ring.atEnd()) {
            const k = try ring.tag();
            if (k.field != 1) {
                try ring.skip(k.wire_type);
                continue;
            }
            const b = try Point.decode(&ring);
            if (count == 0) first = b else {
                const cross = (p.lon - a.lon) * (b.lat - a.lat) - (p.lat - a.lat) * (b.lon - a.lon);
                if (cross == 0 and p.lon >= @min(a.lon, b.lon) and p.lon <= @max(a.lon, b.lon) and p.lat >= @min(a.lat, b.lat) and p.lat <= @max(a.lat, b.lat)) excluded = true;
                if ((a.lat > p.lat) != (b.lat > p.lat) and (cross < 0) == (b.lat > a.lat)) inside = !inside;
            }
            a = b;
            count += 1;
        }
        if (count < 4 or a.lat != first.lat or a.lon != first.lon) return error.InvalidArgument;
        if (t.field == 1) exterior = inside else if (inside) {
            excluded = true;
        }
    }
    return (exterior orelse return error.InvalidArgument) and !excluded;
}

test "geographic predicates wrap the date line and reject malformed rings" {
    const box = Region{ .box = .{ .nw = .{ .lon = 170, .lat = 5 }, .se = .{ .lon = -170, .lat = -5 } } };
    try std.testing.expect(box.contains(.{ .lon = 179 }));
    try std.testing.expect(box.contains(.{ .lon = -179 }));
    try std.testing.expect(!box.contains(.{}));
    const radius = Region{ .radius = .{ .center = .{}, .meters = 112000 } };
    try std.testing.expect(radius.contains(.{ .lat = 1 }));
    try std.testing.expect(!radius.contains(.{ .lat = 2 }));
    try std.testing.expectError(error.InvalidArgument, Region.decode(.polygon, "\x0a\x00"));
}
