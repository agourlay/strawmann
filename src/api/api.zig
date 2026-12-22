//! §2 / §12, the gRPC surface bfb exercises.

const std = @import("std");

pub const checkpoint = @import("checkpoint.zig");
pub const handlers = @import("handlers.zig");
pub const collections = @import("collections.zig");
pub const engine = @import("engine.zig");
pub const workspace = @import("workspace.zig");
pub const reply = @import("reply.zig");
pub const plan = @import("plan.zig");
pub const points = @import("points.zig");
pub const scroll = @import("scroll.zig");
pub const order = @import("order.zig");
pub const search = @import("search.zig");
pub const fusion = @import("fusion.zig");
pub const dense_search = @import("dense_search.zig");
pub const batch = @import("batch.zig");
pub const predicate = @import("predicate.zig");

pub const Engine = engine.Engine;
pub const FilteredPlan = engine.FilteredPlan;
pub const Context = engine.Context;
pub const Workspace = workspace.Workspace;
pub const handle = handlers.handle;

test {
    std.testing.refAllDecls(@This());
    _ = handlers;
}
