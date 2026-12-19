//! Validate requested names, including on an empty page or collection.
const core = @import("../core/core.zig");
const wire = @import("../wire.zig");
const qry = @import("../proto/queries.zig");
pub const Mask = @import("../core/columns.zig").Mask;
pub const Projection = struct {
    requested: bool = false,
    mask: Mask = .{},
};

pub fn resolve(coll: *const core.Collection, selector: qry.VectorSelector) ?Projection {
    var selection: Projection = .{ .requested = true };
    switch (selector) {
        .none => return .{},
        .all => return .{ .requested = true, .mask = Mask.all() },
        .include => |fields| {
            var r = wire.Reader.init(fields);
            while (!r.atEnd()) {
                const t = r.tag() catch return null;
                if (t.field != 1) {
                    r.skip(t.wire_type) catch return null;
                    continue;
                }
                const name = r.bytes() catch return null;
                switch (coll.vectorColumn(name) orelse return null) {
                    .dense => selection.mask.dense = true,
                    .sparse => selection.mask.sparse = true,
                    .extra => |i| selection.mask.extra |= Mask.bit(i),
                }
            }
        },
    }
    return selection;
}
