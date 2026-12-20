//! Cooperative checkpoints for the simulator. No lock or borrowed row
//! survives a checkpoint. A collection handle may deliberately stay live.
const simulation = @import("../sysinfo.zig").simulation;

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
