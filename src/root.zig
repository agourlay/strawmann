//! strawmann, a Qdrant-wire-compatible vector search engine in Zig.
//!
//! This is not a product. It is a performance oracle: the output is a set of
//! validated cost models and a demonstration of how close a real server gets to
//! them. See `docs/spec.md`.
//!
//! Everything is exported from here so that the server, the benchmarks and the
//! tests all compile the same code.

const std = @import("std");

/// The mode this module was compiled in, which need not be its root's: the
/// bench tools refuse at comptime an engine that is not ReleaseFast.
pub const optimize_mode = @import("builtin").mode;

pub const lock = @import("lock.zig");
pub const wire = @import("wire.zig");
pub const heap = @import("heap.zig");
pub const dist = @import("dist/dist.zig");
pub const sysinfo = @import("sysinfo.zig");
pub const proto = @import("proto/proto.zig");
pub const net = @import("net/net.zig");
pub const core = @import("core/core.zig");
pub const index = @import("index/index.zig");
pub const api = @import("api/api.zig");
pub const quant = @import("quant/quant.zig");
pub const text = @import("text/text.zig");
pub const parallel = @import("parallel.zig");
pub const threads = @import("threads.zig");

test {
    // Zig 0.16 dropped `refAllDeclsRecursive`; the module tree is walked
    // explicitly so that adding a file without wiring it in here is a visible
    // omission rather than a silently untested module.
    std.testing.refAllDecls(@This());
    _ = lock;
    _ = wire;
    _ = heap;
    _ = dist;
    _ = proto;
    _ = net;
    _ = core;
    _ = index;
    _ = api;
    _ = @import("api/e2e_batches.zig");
    _ = @import("api/e2e_nested.zig");
    _ = @import("api/e2e_rpc.zig");
    _ = @import("api/e2e_storage.zig");
    _ = @import("api/e2e_index.zig");
    _ = @import("api/e2e_payload.zig");
    _ = @import("api/e2e_points.zig");
    _ = @import("api/e2e_transport.zig");
    _ = @import("api/e2e_search.zig");
    _ = @import("api/e2e_extensions.zig");
    _ = @import("api/e2e_text.zig");
    _ = @import("api/e2e_hybrid.zig");
    _ = @import("api/e2e_results.zig");
    _ = quant;
    _ = text;
    _ = parallel;
    _ = threads;
    _ = @import("testing_util.zig");
}
