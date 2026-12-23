//! Cooperative checkpoints for the simulator. No lock or borrowed row
//! survives a checkpoint. A collection handle may deliberately stay live.
const simulation = @import("../sysinfo.zig").simulation;
const is_test = @import("builtin").is_test;
const Collection = @import("../core/core.zig").Collection;

pub const Point = enum { read_acquired, read_encoded, write_acquired, write_committed };
pub const Hook = struct {
    context: *anyopaque,
    callback: *const fn (*anyopaque, Point) void,
};
pub threadlocal var current: ?Hook = null;

pub inline fn pause(point: Point) void {
    if (simulation) {
        if (current) |hook| hook.callback(hook.context, point);
    }
}

/// Test hook: called where a request has chosen points and is about to read
/// them again, on its worker, with no lock held.
pub var read_hook: if (is_test) ?*const fn (*Collection) void else void = if (is_test) null else {};

pub inline fn betweenReads(coll: *Collection) void {
    if (is_test) if (read_hook) |hook| hook(coll);
}
