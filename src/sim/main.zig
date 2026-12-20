//! Private, single-threaded simulator. No listener, epoll or worker threads.
const std = @import("std");
const straw = @import("strawmann");
const net = straw.net;
const api = straw.api;
const Interleave = straw.core.collection.Interleave;
const schedule = net.schedule;
const wire = @import("peer.zig");
const sys = net.server.sys;

pub const deterministic_simulation = true;

const Action = union(enum) {
    work: schedule.Event,
    receive: u8,
    flush: u8,
    cancel: u8,
    credit: u8,
    resume_index: Interleave.Point,
    build: void,
    drain_tail: void,
};
const Scheduler = schedule.Scheduler(Action);
const Round = struct {
    calls: []const wire.Call,
    replay: ?[]const Action = null,
    prefer: ?[]const ?Action = null,
};
const Plan = struct { seed: u64, rounds: []const Round };

fn handler(ptr: *anyopaque, id: usize, req: *const net.Request, out: *net.ResponseBuf) net.Completion {
    const contexts: *[2]api.Context = @ptrCast(@alignCast(ptr));
    return api.handle(&contexts[id], req, out);
}

fn emit(alloc: std.mem.Allocator, result: anytype) !void {
    var bytes: []const u8 = try std.json.Stringify.valueAlloc(alloc, result, .{ .emit_strings_as_arrays = true });
    while (bytes.len != 0) {
        const n = try sys.write(1, bytes) orelse continue;
        if (n == 0) return error.OutputClosed;
        bytes = bytes[n..];
    }
    while ((try sys.write(1, "\n")) == null) {}
}

const Machine = struct {
    alloc: std.mem.Allocator,
    workers: schedule.Workers,
    engine: *api.Engine,
    scheduler: Scheduler,
    peers: []wire.Peer,
    order: [2]u8 = @splat(0),
    executed: usize = 0,
    paused: ?Interleave.Point = null,
    failure: ?anyerror = null,

    // The index writer is still held on the suspended stack. Exclude all
    // other background jobs until it resumes. Foreground RPCs stay runnable.
    fn pause(ptr: *anyopaque, point: Interleave.Point) void {
        const self: *Machine = @ptrCast(@alignCast(ptr));
        if (self.failure != null) return;
        self.paused = point;
        defer self.paused = null;
        while (self.ready()) {
            const action = self.scheduler.next() catch |err| {
                self.failure = err;
                return;
            };
            if (action == .resume_index) return;
            self.step(action) catch |err| {
                self.failure = err;
                return;
            };
        }
    }

    fn slot(self: *Machine, c: *net.server.Connection) u8 {
        for (self.peers, 0..) |peer, i| {
            if (peer.socket.connection() == c) return @intCast(i);
        }
        unreachable;
    }

    pub fn add(self: *Machine, event: schedule.Event) void {
        if (event == .drain) {
            const queue = &self.workers.server.io[0].completions;
            const peer = self.peers[self.slot(queue.items[queue.head].conn)];
            // Cancellation races execution and publication, but must reach
            // the owner before it has consumed the completion.
            if (peer.call.fault != .none and !peer.faulted) return;
        }
        self.scheduler.add(.{ .work = event });
    }

    fn ready(self: *Machine) bool {
        self.workers.enabled(self);
        if (self.paused) |point| {
            self.scheduler.add(.{ .resume_index = point });
        } else if (self.engine.find("dss")) |coll| {
            if (coll.index_state.load(.acquire) == .building) self.scheduler.add(.{ .build = {} });
            if (coll.lifecycle.drain_running.load(.acquire)) self.scheduler.add(.{ .drain_tail = {} });
        }
        var pending = self.executed != self.peers.len;
        for (self.peers, 0..) |peer, i| {
            const id: u8 = @intCast(i);
            const c = peer.socket.connection();
            if (c.state == .free) continue;
            if (c.inflight.load(.acquire) != 0 or c.state == .closing) pending = true;
            if (c.state != .open) continue;
            if (peer.sent != peer.input.len and !c.paused) self.scheduler.add(.{ .receive = id });
            if (c.out.len > c.out_sent) self.scheduler.add(.{ .flush = id });
            if (peer.sent == peer.input.len and !peer.faulted) {
                if (peer.call.fault != .none) {
                    self.scheduler.add(.{ .cancel = id });
                } else if (peer.call.stall and !peer.credited and c.inflight.load(.acquire) == 0) {
                    self.scheduler.add(.{ .credit = id });
                }
            }
        }
        return pending or self.scheduler.len > 0;
    }

    fn step(self: *Machine, action: Action) !void {
        switch (action) {
            .work => |event| {
                try self.workers.step(event);
                if (event == .execute) {
                    if (self.executed == self.peers.len) return error.DuplicateExecution;
                    const completion = self.workers.slots[event.execute].finished;
                    const slot_id = self.slot(completion.conn);
                    try self.peers[slot_id].record(self.alloc, completion);
                    self.order[self.executed] = slot_id;
                    self.executed += 1;
                }
            },
            .resume_index => unreachable,
            .build => try straw.core.collection.buildIndex(self.engine.find("dss").?, .serial, 1),
            .drain_tail => straw.core.collection.drainTail(self.engine.find("dss").?, 1),
            .receive => |i| try self.peers[i].receive(),
            .flush => |i| try self.peers[i].flush(),
            .cancel => |i| try self.peers[i].control(true),
            .credit => |i| try self.peers[i].control(false),
        }
        if (self.failure) |err| return err;
        try self.workers.verify();
        if (self.engine.find("dss")) |coll| {
            const count = coll.graph_count.load(.acquire);
            if (count > coll.id_space.count()) return error.GraphBeyondRows;
            if (straw.core.collection.publishedGraph(coll)) |graph| {
                if (graph.count != count) return error.GraphCountMismatch;
            } else if (count != 0) return error.MissingGraph;
        }
    }
};

fn runRound(alloc: std.mem.Allocator, srv: *net.Server, engine: *api.Engine, round: Round, seed: u64) !void {
    if (round.calls.len == 0 or round.calls.len > 2) return error.InvalidRound;
    const peers = try alloc.alloc(wire.Peer, round.calls.len);
    for (peers, round.calls, 0..) |*peer, call, i| {
        peer.* = try wire.Peer.init(alloc, .{ .server = srv, .slot = i }, call);
    }
    var machine: Machine = .{
        .alloc = alloc,
        .workers = .{ .server = srv },
        .engine = engine,
        .peers = peers,
        .scheduler = Scheduler.init(seed, round.replay),
    };
    machine.scheduler.prefer = round.prefer;
    Interleave.current = .{ .context = &machine, .callback = Machine.pause };
    defer Interleave.current = null;
    drive(alloc, &machine) catch |err| {
        const scheduler = &machine.scheduler;
        try emit(alloc, .{ .failure = err, .steps = scheduler.log[0..scheduler.count], .deviations = scheduler.deviations });
        return err;
    };
}

fn drive(alloc: std.mem.Allocator, machine: *Machine) !void {
    while (machine.ready()) try machine.step(try machine.scheduler.next());
    const steps = try machine.scheduler.finish();
    // SAFETY: emit only the prefix initialized in the loop below.
    var replies: [2]wire.Reply = undefined;
    for (machine.peers, 0..) |*peer, i| {
        replies[i] = try peer.reply(alloc);
        peer.socket.close();
    }
    try machine.workers.verify();
    try emit(alloc, .{
        .order = machine.order[0..machine.executed],
        .steps = steps,
        .deviations = machine.scheduler.deviations,
        .replies = replies[0..machine.peers.len],
    });
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const input = try alloc.alloc(u8, 4 * 1024 * 1024);
    var n: usize = 0;
    while (n < input.len) {
        const read = try sys.read(0, input[n..]) orelse continue;
        if (read == 0) break;
        n += read;
    }
    if (n == input.len) return error.InputTooLarge;
    const plan = try std.json.parseFromSliceLeaky(Plan, alloc, input[0..n], .{});
    if (plan.rounds.len == 0 or plan.rounds.len > 64) return error.InvalidRoundCount;

    straw.sysinfo.VirtualTime.start();
    defer straw.sysinfo.VirtualTime.stop();
    var engine = api.Engine.init(alloc);
    defer engine.deinit();
    engine.default_capacity = 64;
    engine.max_dim = 8;
    engine.huge_pages = false;
    engine.build_threads = 1;
    engine.build_mode = .serial;
    engine.batch_fanout = false;
    engine.exact_gather = false;
    var contexts: [2]api.Context = undefined;
    for (&contexts, 0..) |*ctx, i| {
        ctx.* = .{ .engine = &engine, .workspace = try api.Workspace.initSeeded(alloc, engine.max_dim, plan.seed, i) };
    }
    defer for (&contexts) |*ctx| ctx.workspace.deinit(alloc);
    const srv = try net.Server.init(alloc, .{
        .addr = net.Address.init(net.Address.loopback, 0),
        .worker_threads = 2,
        .connections_per_io = 2,
        .streams_per_conn = 2,
        .request_buffer = 16384,
        .response_buffer = 32768,
        .read_buffer = 16384,
        .write_buffer = 4096,
    }, handler, &contexts);
    defer srv.deinit();
    for (plan.rounds, 0..) |round, i| {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        try runRound(arena.allocator(), srv, &engine, round, plan.seed +% (i *% 0x9e3779b97f4a7c15));
    }
}
