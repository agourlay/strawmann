//! §2 / §12, the gRPC surface bfb exercises.

const std = @import("std");

pub const handlers = @import("handlers.zig");
pub const collections = @import("collections.zig");
pub const engine = @import("engine.zig");
pub const workspace = @import("workspace.zig");
pub const reply = @import("reply.zig");
pub const quant_config = @import("quant_config.zig");
pub const plan = @import("plan.zig");
pub const points = @import("points.zig");
pub const scroll = @import("scroll.zig");
pub const search = @import("search.zig");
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
    // Test-only: the end-to-end suite and the client it drives the server
    // with, referenced here so their tests run, not exported.
    _ = @import("e2e.zig");
    _ = @import("e2e_client.zig");
}
