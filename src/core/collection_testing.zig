const std = @import("std");
const testing = std.testing;
const dist = @import("../dist/dist.zig");
const Metric = dist.Metric;
const Collection = @import("collection_state.zig").Collection;
pub fn makeCollection(dim: usize, metric: Metric, cap: usize) !Collection {
    return makeCollectionDt(dim, metric, .float32, cap);
}

pub fn makeCollectionDt(dim: usize, metric: Metric, dt: dist.Datatype, cap: usize) !Collection {
    return Collection.init(testing.allocator, "test", .{
        .dim = dim,
        .metric = metric,
        .datatype = dt,
        .capacity = cap,
    });
}
