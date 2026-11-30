//! The engine's index log: the `index: ...` lines a run keeps in its
//! `server-*.log` and the findings quote, which `bench/harness` parses
//! (`fullrun._GRAPH_LINE`, `commit_ab._DRAIN`). Raw stderr rather than
//! `std.log`, whose level prefix would change those lines.
// zlint-disable no-print -- this file is the one place the engine writes those stderr lines.

const std = @import("std");

pub fn print(comptime fmt: []const u8, args: anytype) void {
    std.debug.print(fmt, args);
}
