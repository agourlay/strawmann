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
    slots: [3]Worker = @splat(.idle),
    active: usize = 2,

    /// Single-threaded snapshots are safe between events. Each in-flight
    /// stream has exactly one owner across both queues and the worker slots.
    pub fn verify(self: *Workers) !void {
        const io = &self.server.io[0];
        var total: usize = 0;
        var held = self.server.submit.count + io.completions.count;
        for (self.slots) |slot| {
            if (slot != .idle) held += 1;
        }
        for (io.conns) |*c| {
            const inflight = c.inflight.load(.acquire);
            if (c.state == .free) {
                if (inflight != 0) return error.FreeWithOwners;
                continue;
            }
            if (c.state == .closing and inflight == 0) return error.StrandedClose;
            if (c.out_sent > c.out.len or c.out.len > c.out.buf.len) return error.InvalidFlush;
            var owners: usize = 0;
            for (c.scratch, 0..) |*scratch, i| {
                const stream = &c.h2c.streams[i];
                const parked = scratch.resp.stage != .none;
                if (parked and (stream.state == .idle or stream.state == .orphaned)) return error.InvalidPending;
                var count: usize = 0;
                var batch: Batch = .{};
                inline for (.{ &self.server.submit, &io.completions }) |queue| {
                    for (0..queue.count) |offset| {
                        const item = queue.items[(queue.head + offset) % queue.items.len];
                        if (@TypeOf(item) == server.Request) {
                            count += try batch.track(item, c, i, stream.id);
                        } else count += try owns(item, c, i, stream.id);
                    }
                }
                for (&self.slots) |*slot| {
                    switch (slot.*) {
                        .idle => {},
                        .running => |req| count += try batch.track(req, c, i, stream.id),
                        .finished => |cm| count += try owns(cm, c, i, stream.id),
                    }
                }
                if (batch.count > 0) held -= batch.count - 1;
                if (count > 1) return error.DuplicateOwner;
                if (c.state == .open and (count == 1) != (stream.state.ownedByWorker() and !parked)) return error.StreamOwnership;
                owners += count;
            }
            if (owners != inflight) return error.InflightMismatch;
            total += owners;
        }
        if (total != held) return error.DanglingWork;
    }

    // Detached sub-requests share one parent stream until its last
    // finisher publishes. Each slot must belong to that same job once.
    const Batch = struct {
        job: ?*anyopaque = null,
        seen: std.StaticBitSet(1024) = .empty,
        count: usize = 0,

        fn track(self: *Batch, req: server.Request, c: *server.Connection, i: usize, id: u31) !usize {
            if (try owns(req, c, i, id) == 0) return 0;
            const job = req.job orelse return 1;
            if (self.job != null and self.job != job) return error.DuplicateOwner;
            if (req.sub == 0 or req.sub >= 1024 or self.seen.isSet(req.sub)) return error.DuplicateSubjob;
            self.job = job;
            self.seen.set(req.sub);
            self.count += 1;
            return @intFromBool(self.count == 1);
        }
    };

    fn owns(item: anytype, c: *server.Connection, i: usize, id: u31) !usize {
        if (item.conn != c or item.stream_idx != i) return 0;
        if (item.stream_id != id) return error.ReusedSlot;
        return 1;
    }

    pub fn enabled(self: *Workers, events: anytype) void {
        for (self.slots[0..self.active], 0..) |*slot, i| {
            const id: u8 = @intCast(i);
            switch (slot.*) {
                .idle => if (self.server.submit.count != 0) {
                    events.add(.{ .dequeue = id });
                },
                .running => events.add(.{ .execute = id }),
                .finished => if (self.server.io[0].completions.count < self.server.io[0].completions.limit()) {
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
                const cm = server.executeRequest(self.server.handler, self.server.ctx, id, self.slots[id].running);
                self.slots[id] = if (cm) |done| .{ .finished = done } else .idle;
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
        // Reduction only. An omitted or disabled choice takes the first
        // enabled transition. The resulting full log is replayed strictly.
        prefer: ?[]const ?Action = null,
        deviations: usize = 0,
        log: [limit]Action,
        count: usize = 0,
        ready: [32]Action,
        len: usize = 0,

        pub fn init(seed: u64, replay: ?[]const Action) Self {
            // SAFETY: count and len bound the initialized prefixes.
            return .{ .rng = .init(seed), .replay = replay, .log = undefined, .ready = undefined };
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
            } else if (self.prefer) |choices| blk: {
                if (self.count < choices.len) {
                    if (choices[self.count]) |wanted| {
                        for (enabled) |candidate| {
                            if (std.meta.eql(wanted, candidate)) break :blk candidate;
                        }
                    }
                }
                break :blk enabled[0];
            } else enabled[self.rng.random().uintLessThan(usize, enabled.len)];
            if (!std.meta.eql(action, enabled[0])) self.deviations += 1;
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

test "simulation catches duplicate owners and holds a closing slot through completion" {
    const Handler = struct {
        fn run(_: *anyopaque, _: usize, req: *const server.Request, _: *server.ResponseBuf) server.Completion {
            return .{ .conn = req.conn, .stream_id = req.stream_id, .stream_idx = req.stream_idx, .result = .{ .success = .{} } };
        }
    };
    var context: u8 = 0;
    const srv = try server.Server.init(std.testing.allocator, .{
        .addr = server.Address.init(server.Address.loopback, 0),
        .connections_per_io = 1,
        .streams_per_conn = 1,
    }, Handler.run, &context);
    defer srv.deinit();
    const peer: server.Memory = .{ .server = srv, .slot = 0 };
    try peer.open();
    const c = peer.connection();
    const idx = try c.h2c.openStream(1);
    c.h2c.streams[idx].state = .dispatched;
    c.inflight.store(1, .release);
    const req: server.Request = .{ .conn = c, .stream_idx = idx, .stream_id = 1, .path = "", .body = "" };
    try std.testing.expect(srv.submit.push(req));
    var workers: Workers = .{ .server = srv };
    try workers.verify();
    try workers.step(.{ .dequeue = 0 });
    workers.slots[1] = .{ .running = req };
    try std.testing.expectError(error.DuplicateOwner, workers.verify());
    workers.slots[1] = .idle;
    peer.close();
    try std.testing.expectError(error.SlotBusy, peer.open());
    try workers.verify();
    try workers.step(.{ .execute = 0 });
    try workers.verify();
    try workers.step(.{ .publish = 0 });
    try workers.verify();
    try workers.step(.{ .drain = {} });
    try workers.verify();
    try peer.open();
    peer.close();
}
