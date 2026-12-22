//! Private, single-threaded simulator. No listener, epoll or worker threads.
const std = @import("std");
const straw = @import("strawmann");
const net = straw.net;
const api = straw.api;
const Interleave = straw.core.collection.Interleave;
const schedule = net.schedule;
const checks = @import("checks.zig");
const wire = @import("peer.zig");
const sys = net.server.sys;

pub const deterministic_simulation = true;

const Resume = struct { worker: u8, point: api.checkpoint.Point };
const Action = union(enum) {
    insert_node: struct { lane: u8, node: u32 },
    resume_rpc: Resume,
    work: schedule.Event,
    receive: u8,
    flush: u8,
    cancel: u8,
    credit: u8,
    connection_credit: void,
    resume_stream: u8,
    advance_ms: u16,
    resume_index: Interleave.Point,
    build: void,
    drain_tail: void,
};
const Scheduler = schedule.Scheduler(Action);
const Branch = struct { step: usize, action: Action };
const Round = struct {
    parallel: bool = false,
    explore: bool = false,
    calls: []const wire.Call,
    options: wire.Options = .{},
    shared: bool = false,
    replay: ?[]const Action = null,
    prefer: ?[]const ?Action = null,
};
const Plan = struct { seed: u64, workload: ?u64 = null, rounds: []const Round };

fn handler(ptr: *anyopaque, id: usize, req: *const net.Request, out: *net.ResponseBuf) net.Completion {
    const contexts: *[3]api.Context = @ptrCast(@alignCast(ptr));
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
    options: wire.Options,
    allocator: *std.testing.FailingAllocator,
    injected: bool = false,
    explore: bool,
    branches: std.ArrayList(Branch) = .empty,
    fingerprints: std.ArrayList(u64) = .empty,
    workers: schedule.Workers,
    engine: *api.Engine,
    scheduler: Scheduler,
    peers: []wire.Peer,
    order: [3]u8 = @splat(0),
    executed: usize = 0,
    advanced: bool = false,
    replenished: bool = false,
    paused: ?Interleave.Point = null,
    executing: ?u8 = null,
    rpc: ?Resume = null,
    suspended: [3]bool = @splat(false),
    failure: ?anyerror = null,

    fn next(self: *Machine) !Action {
        try self.fingerprints.append(self.alloc, checks.fingerprint(&self.workers, self.engine));
        const step_index = self.scheduler.count;
        const enabled = self.scheduler.ready[0..self.scheduler.len];
        const chosen = try self.scheduler.next();
        if (self.explore and enabled.len > 1) {
            for (enabled) |candidate| {
                if (self.branches.items.len == 64) break;
                if (std.meta.eql(candidate, chosen)) continue;
                // Two competing byte copies have little bearing on a
                // handler race. Keep every other bounded choice.
                if ((candidate == .flush or candidate == .receive) and
                    (chosen == .flush or chosen == .receive)) continue;
                try self.branches.append(self.alloc, .{ .step = step_index, .action = candidate });
            }
        }
        return chosen;
    }

    fn failNextAllocation(self: *Machine) void {
        self.allocator.has_induced_failure = false;
        self.allocator.fail_index = self.allocator.alloc_index + (self.options.fail_after orelse 0);
    }

    fn restore(self: *Machine) void {
        self.allocator.fail_index = std.math.maxInt(usize);
        self.injected = self.allocator.has_induced_failure;
    }

    fn chooseIndex(ptr: *anyopaque, nodes: [2]?u32) !u8 {
        const self: *Machine = @ptrCast(@alignCast(ptr));
        for (nodes, 0..) |maybe, lane| if (maybe) |node| {
            self.scheduler.add(.{ .insert_node = .{ .lane = @intCast(lane), .node = node } });
        };
        return (try self.next()).insert_node.lane;
    }

    fn pendingIndex(self: *Machine, comptime kind: enum { build, drain }) ?*straw.core.Collection {
        // Each read or write targets a single collection. Other jobs have
        // drained before the next round starts.
        for (self.engine.collections.items) |coll| {
            switch (kind) {
                .build => if (coll.index.state.load(.acquire) == .building) return coll,
                .drain => if (coll.lifecycle.drain_running.load(.acquire)) return coll,
            }
        }
        return null;
    }

    fn build(self: *Machine) !void {
        const coll = self.pendingIndex(.build).?;
        const inject = self.options.mode == .build_failure and !self.injected;
        if (inject) self.failNextAllocation();
        defer if (inject) self.restore();
        const parallel = straw.sysinfo.IndexSchedule.current != null;
        straw.core.collection.buildIndex(coll, if (parallel) .parallel else .serial, if (parallel) 2 else 1) catch |err| {
            if (!inject or err != error.OutOfMemory) return err;
            coll.index.buildFailed(err);
            if (coll.status() != .red) return error.UnreportedBuildFailure;
            return;
        };
        if (inject and self.options.fail_after == null) return error.MissedBuildFailure;
    }

    // A nested handler runs to completion on the other logical worker.
    // The suspended handler retains its request and its own workspace.
    fn pauseRpc(ptr: *anyopaque, point: api.checkpoint.Point) void {
        const self: *Machine = @ptrCast(@alignCast(ptr));
        if (self.failure != null or (self.rpc != null and self.peers.len == 2)) return;
        const id = self.executing.?;
        const previous = self.rpc;
        self.rpc = .{ .worker = id, .point = point };
        defer self.rpc = previous;
        self.suspended[id] = true;
        defer self.suspended[id] = false;
        self.pump(.resume_rpc);
    }

    // The index writer is still held on the suspended stack. Exclude all
    // other background jobs until it resumes. Foreground RPCs stay runnable.
    fn pause(ptr: *anyopaque, point: Interleave.Point) void {
        const self: *Machine = @ptrCast(@alignCast(ptr));
        if (self.failure != null) return;
        self.paused = point;
        defer self.paused = null;
        self.pump(.resume_index);
    }

    fn pump(self: *Machine, until: std.meta.Tag(Action)) void {
        while (self.ready()) {
            const action = self.next() catch |err| {
                self.failure = err;
                return;
            };
            if (std.meta.activeTag(action) == until) return;
            self.step(action) catch |err| {
                self.failure = err;
                return;
            };
        }
    }

    fn slot(self: *Machine, item: anytype) u8 {
        for (self.peers, 0..) |peer, i| {
            if (peer.socket.connection() == item.conn and peer.sid == item.stream_id) return @intCast(i);
        }
        unreachable;
    }

    pub fn add(self: *Machine, event: schedule.Event) void {
        if (self.options.mode == .foreground and event == .execute and self.executed == 0) {
            for (self.workers.slots[0..self.workers.active]) |slot_state| if (slot_state == .idle) return;
        }
        if (event == .execute and self.suspended[event.execute]) return;
        if (event == .dequeue and self.options.mode == .saturate) {
            for (self.peers) |*peer| if (peer.sent != peer.input.len) return;
        }
        if (event == .drain) {
            // Keep the first published completion queued until the other
            // worker has finished and is waiting for publication capacity.
            if (self.options.mode == .backpressure and self.executed < self.peers.len) return;
            const queue = &self.workers.server.io[0].completions;
            const peer = self.peers[self.slot(queue.items[queue.head])];
            // With a zero window, cancel only after the owner has drained
            // and emitted a partial reply. Otherwise race the worker.
            if (!peer.call.stall and peer.call.fault != .none and !peer.faulted) return;
        }
        self.scheduler.add(.{ .work = event });
        if (event == .execute and !self.advanced) {
            const req = self.workers.slots[event.execute].running;
            if (self.peers[self.slot(req)].call.method != .timed_query) return;
            // Both the jump and the next execution cost one scheduler tick.
            // Another runnable event can still win after the jump.
            const elapsed = (straw.sysinfo.monotonicNs() - req.started_ns) / std.time.ns_per_ms;
            for (999..1002) |target| {
                if (elapsed + 2 < target) self.scheduler.add(.{ .advance_ms = @intCast(target - elapsed - 2) });
            }
        }
    }

    // One byte stream for the two RPCs. Finish a complete request frame
    // before sending the next one, but let workers race their completions.
    fn sharedReady(self: *Machine) bool {
        const first = &self.peers[0];
        const c = first.socket.connection();
        if (c.state != .open) return true;
        const pending = c.out.len > c.out_sent;
        if (pending) self.scheduler.add(.{ .flush = 0 });
        for (self.peers, 0..) |peer, i| {
            if (peer.sent != peer.input.len) {
                if (!c.paused) self.scheduler.add(.{ .receive = @intCast(i) });
                return true;
            }
        }
        if (c.inflight.load(.acquire) != 0) return true;
        if (!self.replenished) {
            for (self.peers, 0..) |peer, i| {
                if (!peer.credited) self.scheduler.add(.{ .credit = @intCast(i) });
            }
            if (!pending and first.credited and self.peers[1].credited) self.scheduler.add(.{ .connection_credit = {} });
            return true;
        }
        // Both replies have started. Give one stream credit or cancel it
        // while the other is still parked on its own stream window.
        if (!pending) {
            for (self.peers, 0..) |peer, i| {
                if (peer.resumed or peer.faulted) continue;
                if (peer.call.fault == .reset) {
                    self.scheduler.add(.{ .cancel = @intCast(i) });
                } else {
                    self.scheduler.add(.{ .resume_stream = @intCast(i) });
                }
            }
        }
        return self.scheduler.len > 0;
    }

    fn ready(self: *Machine) bool {
        self.workers.enabled(self);
        if (self.rpc) |rpc| {
            self.scheduler.add(.{ .resume_rpc = rpc });
        } else if (self.paused) |point| {
            self.scheduler.add(.{ .resume_index = point });
        } else if (self.options.mode != .foreground or self.executed == self.peers.len) {
            if (self.pendingIndex(.build) != null) self.scheduler.add(.{ .build = {} });
            if (self.pendingIndex(.drain) != null) self.scheduler.add(.{ .drain_tail = {} });
        }
        if (self.peers[0].shared) return self.sharedReady();
        const expected = self.peers.len - @as(usize, @intFromBool(self.options.mode == .saturate));
        var pending = self.executed != expected;
        for (self.peers, 0..) |peer, i| {
            const id: u8 = @intCast(i);
            const c = peer.socket.connection();
            if (c.state == .free) continue;
            if (c.inflight.load(.acquire) != 0 or c.state == .closing) pending = true;
            if (c.state != .open) continue;
            if (peer.sent != peer.input.len and !c.paused) self.scheduler.add(.{ .receive = id });
            if (c.out.len > c.out_sent) self.scheduler.add(.{ .flush = id });
            if (peer.sent == peer.input.len and !peer.faulted) {
                if (peer.call.stall and !peer.credited) {
                    if (c.inflight.load(.acquire) == 0) self.scheduler.add(.{ .credit = id });
                } else if (peer.call.fault != .none and (!peer.call.stall or c.out.len == c.out_sent)) {
                    self.scheduler.add(.{ .cancel = id });
                }
            }
        }
        return pending or self.scheduler.len > 0;
    }

    fn step(self: *Machine, action: Action) !void {
        switch (action) {
            .work => |event| {
                const inject = event == .execute and (self.options.mode == .allocation or (self.options.mode == .model and self.options.fail_after != null)) and !self.injected;
                if (inject) self.failNextAllocation();
                defer if (inject) self.restore();
                const previous = self.executing;
                defer self.executing = previous;
                if (event == .execute and self.workers.slots[event.execute].running.job == null) {
                    if (self.executed == self.peers.len) return error.DuplicateExecution;
                    self.executing = event.execute;
                    self.order[self.executed] = self.slot(self.workers.slots[event.execute].running);
                    self.executed += 1;
                }
                try self.workers.step(event);
                if (event == .execute and self.workers.slots[event.execute] == .finished) {
                    const completion = self.workers.slots[event.execute].finished;
                    try self.peers[self.slot(completion)].record(self.alloc, completion);
                }
            },
            .insert_node, .resume_index, .resume_rpc => unreachable,
            .build => try self.build(),
            .drain_tail => straw.core.collection.drainTail(self.pendingIndex(.drain).?, 1),
            .receive => |i| try self.peers[i].receive(),
            .flush => |i| try self.peers[i].flush(self.alloc, self.scheduler.count - 1),
            .cancel => |i| try self.peers[i].cancel(),
            .credit => |i| try self.peers[i].credit(),
            .connection_credit => {
                try wire.Peer.replenish(self.peers);
                self.replenished = true;
            },
            .resume_stream => |i| try self.peers[i].resumeStream(),
            .advance_ms => |ms| {
                try straw.sysinfo.VirtualTime.advance(@as(u64, ms) * std.time.ns_per_ms);
                self.advanced = true;
            },
        }
        if (self.failure) |err| return err;
        try self.workers.verify();
        for (self.engine.collections.items) |coll| {
            const count = coll.index.graph_count.load(.acquire);
            if (count > coll.id_space.count()) return error.GraphBeyondRows;
            if (straw.core.collection.publishedGraph(coll)) |graph| {
                if (graph.count != count) return error.GraphCountMismatch;
            } else if (count != 0) return error.MissingGraph;
        }
    }
};

fn runRound(alloc: std.mem.Allocator, srv: *net.Server, engine: *api.Engine, round: Round, seed: u64, sessions: *[2]wire.Session, keep: bool, allocator: *std.testing.FailingAllocator) !void {
    if (round.calls.len == 0 or round.calls.len > 3 or (round.calls.len == 3 and round.options.mode != .foreground)) return error.InvalidRound;
    for (round.calls) |call| {
        // A drop must never run on the suspended stack of an index writer.
        if (call.method == .drop and round.calls.len > 1 and round.options.mode != .foreground)
            return error.InvalidDropRound;
    }
    if (round.options.mode == .foreground and round.calls.len < 2) return error.InvalidForegroundRound;
    if (round.shared) {
        if (round.calls.len != 2) return error.InvalidSharedRound;
        if (round.calls[0].fault != .none and round.calls[1].fault != .none)
            return error.InvalidSharedRound;
        for (round.calls) |call| {
            if (!call.stall or call.fault == .disconnect or call.method == .timed_query)
                return error.InvalidSharedRound;
        }
    }
    if (round.options.mode == .persistent and (round.shared or round.calls.len != 2)) return error.InvalidPersistentRound;
    try straw.sysinfo.VirtualTime.advance(@as(u64, round.options.delay_ms) * std.time.ns_per_ms);
    srv.submit.simulation_limit = if (round.options.mode == .saturate) 1 else net.server.submit_capacity;
    srv.io[0].completions.simulation_limit = if (round.options.mode == .backpressure) 1 else net.server.complete_capacity;
    const peers = try alloc.alloc(wire.Peer, round.calls.len);
    for (peers, round.calls, 0..) |*peer, call, i| {
        peer.* = try wire.Peer.init(alloc, .{ .server = srv, .slot = if (round.shared) 0 else i }, call, round.shared, i, round.options, if (round.options.mode == .persistent) &sessions[i] else null);
    }
    var machine: Machine = .{
        .alloc = alloc,
        .explore = round.explore,
        .options = round.options,
        .allocator = allocator,
        .workers = .{ .server = srv, .active = @max(2, round.calls.len) },
        .engine = engine,
        .peers = peers,
        .scheduler = Scheduler.init(seed, round.replay),
    };
    machine.scheduler.prefer = round.prefer;
    if (round.parallel) straw.sysinfo.IndexSchedule.current = .{ .context = &machine, .choose = Machine.chooseIndex };
    defer straw.sysinfo.IndexSchedule.current = null;
    Interleave.current = .{ .context = &machine, .callback = Machine.pause };
    defer Interleave.current = null;
    if (round.options.mode == .foreground) api.checkpoint.current = .{ .context = &machine, .callback = Machine.pauseRpc };
    defer api.checkpoint.current = null;
    drive(alloc, &machine, keep) catch |err| {
        const scheduler = &machine.scheduler;
        try emit(alloc, .{
            .failure = err,
            .steps = scheduler.log[0..scheduler.count],
            .fingerprints = machine.fingerprints.items,
            .deviations = scheduler.deviations,
        });
        return err;
    };
}

fn drive(alloc: std.mem.Allocator, machine: *Machine, keep: bool) !void {
    while (machine.ready()) try machine.step(try machine.next());
    try machine.fingerprints.append(alloc, checks.fingerprint(&machine.workers, machine.engine));
    const steps = try machine.scheduler.finish();
    if ((machine.options.mode == .allocation or machine.options.mode == .build_failure) and !machine.injected and machine.options.fail_after == null)
        return error.MissedFaultInjection;
    if (machine.options.mode == .recovery) {
        const coll = machine.engine.find("dss") orelse return error.MissingCollection;
        if (coll.index.state.load(.acquire) != .ready or coll.index.failure.load(.acquire) != 0)
            return error.UnrecoveredBuild;
    }
    // SAFETY: emit only the prefix initialized in the loop below.
    var replies: [3]wire.Reply = undefined;
    for (machine.peers, 0..) |*peer, i| {
        if (peer.owner) try wire.Peer.decode(alloc, if (peer.shared) machine.peers else machine.peers[i..][0..1]);
        replies[i] = try peer.reply();
    }
    for (machine.peers) |*peer| {
        if (peer.session != null) {
            const c = peer.socket.connection();
            if (c.state != .open or c.h2c.last_stream_id != peer.sid or c.h2c.streams[0].state != .idle or
                c.scratch[0].resp.stage != .none) return error.InvalidPersistentStream;
        }
        if (peer.owner and !keep) peer.socket.close();
    }
    try machine.workers.verify();
    try checks.quiescent(&machine.workers, machine.engine, keep);
    try emit(alloc, .{
        .injected = machine.injected,
        .order = machine.order[0..machine.executed],
        .steps = steps,
        .fingerprints = machine.fingerprints.items,
        .branches = machine.branches.items,
        .deviations = machine.scheduler.deviations,
        .replies = replies[0..machine.peers.len],
        .data = machine.peers[0].transfers.items,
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
    if (plan.rounds.len == 0 or plan.rounds.len > 256) return error.InvalidRoundCount;

    straw.sysinfo.VirtualTime.start();
    defer straw.sysinfo.VirtualTime.stop();
    var allocator = std.testing.FailingAllocator.init(alloc, .{});
    try simulate(alloc, &allocator, plan);
    if (allocator.allocated_bytes != allocator.freed_bytes) return error.LeakedEngineBytes;
}

fn simulate(alloc: std.mem.Allocator, allocator: *std.testing.FailingAllocator, plan: Plan) !void {
    const engine_alloc = allocator.allocator();
    var engine = api.Engine.init(engine_alloc);
    defer engine.deinit();
    engine.default_capacity = 64;
    engine.max_dim = 8;
    engine.huge_pages = false;
    engine.build_threads = 1;
    engine.build_mode = .serial;
    engine.batch_fanout = true;
    engine.exact_gather = false;
    var contexts: [3]api.Context = undefined;
    var initialized: usize = 0;
    defer for (contexts[0..initialized]) |*ctx| ctx.workspace.deinit(engine_alloc);
    for (&contexts, 0..) |*ctx, i| {
        ctx.* = .{ .engine = &engine, .workspace = try api.Workspace.initSeeded(engine_alloc, engine.max_dim, plan.workload orelse plan.seed, i) };
        initialized += 1;
    }
    const srv = try net.Server.init(alloc, .{
        .addr = net.Address.init(net.Address.loopback, 0),
        .worker_threads = 3,
        .connections_per_io = 3,
        .streams_per_conn = 2,
        .request_buffer = 16384,
        .response_buffer = 32768,
        .read_buffer = 16384,
        .write_buffer = 4096,
    }, handler, &contexts);
    defer srv.deinit();
    var sessions: [2]wire.Session = @splat(.{});
    for (plan.rounds, 0..) |round, i| {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const keep = round.options.mode == .persistent and i + 1 < plan.rounds.len and plan.rounds[i + 1].options.mode == .persistent;
        try runRound(arena.allocator(), srv, &engine, round, plan.seed +% (i *% 0x9e3779b97f4a7c15), &sessions, keep, allocator);
        if (!keep) sessions = @splat(.{});
    }
}
