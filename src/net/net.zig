//! §6.1, the transport.
//!
//! h2c with prior knowledge, no TLS, no compression, server-side only.
//! Hand-written rather than nghttp2-backed: the build host has no nghttp2, so
//! §6.1's "M6: hand-rolled h2" is the only available option rather than an
//! optimisation deferred until profiling justifies it.

const std = @import("std");

pub const hpack = @import("hpack.zig");
pub const h2 = @import("h2.zig");
pub const grpc = @import("grpc.zig");
pub const schedule = @import("schedule.zig");
pub const server = @import("server.zig");

pub const Server = server.Server;
pub const Config = server.Config;
pub const Request = server.Request;
pub const Completion = server.Completion;
pub const ResponseBuf = server.ResponseBuf;
pub const Status = grpc.Status;
pub const Address = server.Address;

test {
    std.testing.refAllDecls(@This());
    _ = hpack;
    _ = h2;
    _ = grpc;
    _ = server;
    // Reached only through `server`: named, or a file nothing in a test build
    // happens to use would drop its tests without a word.
    _ = @import("connection.zig");
    _ = @import("queue.zig");
    _ = @import("server_test.zig");
    _ = @import("signals.zig");
    _ = @import("sockets.zig");
    _ = @import("worker.zig");
    // §8.8's protocol fuzzing: tests only, and the one place `net` reaches
    // `proto` and `core`, so referenced here rather than exported.
    _ = @import("fuzz.zig");
}
