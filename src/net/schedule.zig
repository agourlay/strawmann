//! Cooperative execution of the server queues. Only enabled transitions
//! are selectable. A replay must consume its entire schedule exactly.
const std = @import("std");
const server = @import("server.zig");
const time = @import("../sysinfo.zig");

pub const Event = union(enum) {
    dequeue: u8,
    execute: u8,
    publish: u8,
    drain: void,
};

pub const Worker = union(enum) {
    idle,
    running: server.Request,
    finished: server.Completion,
};

pub const Workers = struct {
    server: *server.Server,
    slots: [2]Worker = @splat(.idle),

    pub fn enabled(self: *Workers, events: anytype) void {
        for (&self.slots, 0..) |*slot, i| {
            const id: u8 = @intCast(i);
            switch (slot.*) {
                .idle => if (self.server.submit.count != 0) {
                    events.add(.{ .dequeue = id });
                },
                .running => events.add(.{ .execute = id }),
                .finished => if (self.server.io[0].completions.count < server.complete_capacity) {
                    events.add(.{ .publish = id });
                },
            }
        }
        if (self.server.io[0].completions.count != 0) events.add(.{ .drain = {} });
    }

    pub fn step(self: *Workers, event: Event) !void {
        const owner = &self.server.io[0];
        switch (event) {
            .dequeue => |id| self.slots[id] = .{ .running = self.server.submit.tryPop().? },
            .execute => |id| {
                const cm = server.executeRequest(self.server, id, self.slots[id].running) orelse return error.UnsupportedDetachedJob;
                self.slots[id] = .{ .finished = cm };
            },
            .publish => |id| {
                if (!owner.completions.push(self.slots[id].finished)) return error.QueueUnavailable;
                self.slots[id] = .idle;
            },
            .drain => server.applyCompletion(owner.completions.tryPop().?),
        }
    }
};

/// Keep only logical event identities in a trace. Queue pointers, memory
/// addresses and PRNG implementation details never participate in replay.
pub fn Scheduler(comptime Action: type) type {
    return struct {
        const Self = @This();
        pub const limit = 4096;
        rng: std.Random.DefaultPrng,
        replay: ?[]const Action,
        log: [limit]Action = undefined,
        count: usize = 0,
        ready: [32]Action = undefined,
        len: usize = 0,

        pub fn init(seed: u64, replay: ?[]const Action) Self {
            return .{ .rng = .init(seed), .replay = replay };
        }

        pub fn add(self: *Self, event: Action) void {
            self.ready[self.len] = event;
            self.len += 1;
        }

        pub fn next(self: *Self) !Action {
            if (self.len == 0) return error.Deadlock;
            if (self.count == limit) return error.StepBudgetExceeded;
            const enabled = self.ready[0..self.len];
            self.len = 0;
            const action = if (self.replay) |trace| blk: {
                if (self.count >= trace.len) return error.IncompleteSchedule;
                for (enabled) |candidate| {
                    if (std.meta.eql(trace[self.count], candidate)) break :blk candidate;
                }
                return error.DisabledEvent;
            } else enabled[self.rng.random().uintLessThan(usize, enabled.len)];
            self.log[self.count] = action;
            self.count += 1;
            try time.VirtualTime.advance(std.time.ns_per_ms);
            return action;
        }

        pub fn finish(self: *Self) ![]const Action {
            if (self.replay) |trace| {
                if (self.count != trace.len) return error.TrailingEvents;
            }
            return self.log[0..self.count];
        }
    };
}

test "simulation scheduler rejects impossible replay, trailing events and deadlock" {
    time.VirtualTime.start();
    defer time.VirtualTime.stop();
    var scheduler = Scheduler(Event).init(9, &.{ .{ .execute = 1 }, .{ .publish = 1 } });
    try std.testing.expectError(error.Deadlock, scheduler.next());
    scheduler.add(.{ .dequeue = 0 });
    try std.testing.expectError(error.DisabledEvent, scheduler.next());
    scheduler.add(.{ .execute = 1 });
    _ = try scheduler.next();
    try std.testing.expectError(error.TrailingEvents, scheduler.finish());
    scheduler.add(.{ .publish = 1 });
    _ = try scheduler.next();
    try std.testing.expectEqual(2, (try scheduler.finish()).len);
    scheduler.add(.{ .drain = {} });
    try std.testing.expectError(error.IncompleteSchedule, scheduler.next());
}
