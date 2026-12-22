//! The epoll event loop, connection lifecycle, and worker-pool fan-out.
//!
//! §6.1 states the constraint that shapes this whole file:
//!
//!   "**`-c 1` is the bfb default.** One connection means all concurrency is
//!    multiplexed over a single TCP stream handled by one I/O thread. Therefore
//!    request *execution* must fan out to the worker pool, with completions
//!    routed back to the owning I/O thread via an MPSC queue plus `eventfd`. A
//!    design where the I/O thread executes the query serialises the default
//!    benchmark and would be a self-inflicted wound."
//!
//! So the architecture is not "thread per connection" and not "execute inline".
//! It is §6's diagram:
//!
//! ```
//!   N I/O threads, SO_REUSEPORT, own epoll each
//!     h2c framing · HPACK · gRPC framing · protobuf decode
//!                    │ MPSC submit
//!   Query execution pool, one core per query
//!     planner → index scan → rescore → top-k
//!                    │ MPSC complete + eventfd
//!   Storage: immutable during search
//! ```
//!
//! §6.3: "One I/O thread per core in the I/O set, `SO_REUSEPORT` for
//! connection-level distribution." SO_REUSEPORT does nothing for bfb's default
//! single connection, that is precisely why the worker fan-out has to exist -
//! but it is what lets `-c N` scale without a shared accept lock.

const std = @import("std");
const linux = std.os.linux;

const h2 = @import("h2.zig");
const grpc = @import("grpc.zig");
const connection = @import("connection.zig");
const worker_mod = @import("worker.zig");

pub const Request = connection.Request;
pub const Completion = connection.Completion;
pub const HandlerFn = connection.HandlerFn;
pub const ResponseBuf = connection.ResponseBuf;
pub const Connection = connection.Connection;
pub const IoThread = connection.IoThread;
pub const submit_capacity = connection.submit_capacity;
pub const complete_capacity = connection.complete_capacity;
const StreamScratch = connection.StreamScratch;

pub const executeRequest = worker_mod.executeRequest;
pub const completeDetached = worker_mod.completeDetached;
pub const responseArena = worker_mod.responseArena;
pub const requestSpare = worker_mod.requestSpare;
pub const submitSub = worker_mod.submitSub;
const notify = worker_mod.notify;

const queue_mod = @import("queue.zig");
pub const Queue = queue_mod.Queue;
const sockets_mod = @import("sockets.zig");
pub const StopSignals = @import("signals.zig").StopSignals;
pub const sys = sockets_mod.sys;
pub const Address = sockets_mod.Address;
pub const listenReusePort = sockets_mod.listenReusePort;
pub const boundPort = sockets_mod.boundPort;
pub const setNoDelay = sockets_mod.setNoDelay;
const pinToCpu = @import("../threads.zig").pinToCpu;

// =========================================================================
// The event loop
// =========================================================================

pub const Config = struct {
    addr: Address,
    /// §6.3: "One I/O thread per core in the I/O set."
    io_threads: usize = 1,
    /// §6.3: "Query execution: fixed worker pool, one query per worker."
    worker_threads: usize = 4,
    /// Concurrent streams per connection that are backed by buffers.
    streams_per_conn: usize = 32,
    /// Request body buffer per stream. Sized for an upsert batch: bfb's
    /// default `-b 100` at d=1536 fp32 is ~614 KB.
    request_buffer: usize = 1024 * 1024,
    /// Response arena per stream. A QueryBatch of 16 x limit 100 encodes to
    /// well under 100 KB; 256 KB leaves room for `--search-limit` far higher.
    response_buffer: usize = 256 * 1024,
    /// Socket read buffer per connection.
    read_buffer: usize = 256 * 1024,
    /// Frame output buffer per connection.
    write_buffer: usize = 1024 * 1024,
    /// SO_SNDBUF for the listeners, inherited by accepted sockets. Null keeps
    /// the kernel's autotuned default. A test sets it small so a client that
    /// stops reading pushes back on the write buffer within kilobytes rather
    /// than after the megabytes the kernel would otherwise absorb.
    sndbuf: ?c_int = null,
    /// Connection slots per I/O thread.
    ///
    /// Each slot preallocates `streams_per_conn` request and response buffers
    /// (§6.3 forbids allocation on the request path), so the memory cost is
    ///
    ///     connections_per_io x streams_per_conn x (request_buffer + response_buffer)
    ///
    /// At the defaults, 16 x 32 x 1.25 MB = 640 MB. That is why this is not
    /// simply set large.
    ///
    /// It was 8, which is below what an ordinary benchmark client asks for:
    /// bfb's `-c 8` opens eight connections and its client needs a further one
    /// for the version handshake, so the ninth was refused and the run died
    /// (see `stats.connections_refused`). Sixteen leaves headroom for that without
    /// quadrupling the footprint.
    connections_per_io: usize = 16,
    /// A connection that has not sent the HTTP/2 preface (the magic and its
    /// SETTINGS frame) this long after it was accepted is closed. Without it,
    /// a client that connects and says nothing, or sends the magic and then
    /// nothing, holds one of the `connections_per_io` slots forever, and a
    /// handful of them turn every later client away. 0 disables it.
    preface_timeout_ms: u64 = 30_000,
    /// A connection with no stream open, nothing in flight and nothing left
    /// to write that has sent nothing this long is sent a GOAWAY (NO_ERROR)
    /// and closed. 0, the default, keeps idle connections open, as Qdrant's
    /// tonic server does: a client between benchmark phases may sit quiet
    /// for minutes on a channel it means to reuse.
    idle_timeout_ms: u64 = 0,
    /// CPU indices for I/O threads, then workers. Null disables pinning.
    pin_io: ?[]const usize = null,
    pin_workers: ?[]const usize = null,
};

const response_writer = @import("response.zig");
const queueResponse = response_writer.queueResponse;
const resumePending = response_writer.resumePending;

pub const Server = struct {
    alloc: std.mem.Allocator,
    config: Config,
    handler: HandlerFn,
    ctx: *anyopaque,

    submit: Queue(Request, submit_capacity) = .{},
    running: std.atomic.Value(bool) = .init(true),

    io: []IoThread = &.{},
    io_threads: []std.Thread = &.{},
    workers: []std.Thread = &.{},

    /// Backing allocations, freed in `deinit`.
    scratch: [][]StreamScratch = &.{},
    stream_bufs: [][][]u8 = &.{},

    pub fn init(alloc: std.mem.Allocator, config: Config, handler: HandlerFn, ctx: *anyopaque) !*Server {
        const self = try alloc.create(Server);
        self.* = .{ .alloc = alloc, .config = config, .handler = handler, .ctx = ctx };
        // `deinit` walks these arrays, so every slice it will visit is set to
        // empty *before* the allocation that might fail. `Allocator.free`
        // returns immediately on a zero-length slice, which makes a partially
        // built server safe to tear down and lets one errdefer cover the whole
        // nested construction. Previously the only errdefer freed the `Server`
        // struct itself and every buffer allocated before the failure leaked.
        errdefer self.deinit();

        // Responses advance only while the write buffer has `reserve` free
        // (see `pumpResponse`); a buffer that small could never carry one.
        std.debug.assert(config.write_buffer >= 4 * h2.OutBuf.reserve);
        // The stream receive window is never credited for an accepted body
        // (`creditStreamWindow` runs only for a body being discarded), which
        // is correct only while every accepted body fits under the initial
        // window: a larger request buffer would let a client stall forever on
        // one upload with no error. A runtime refusal, since the shipped
        // build compiles asserts out.
        if (config.request_buffer > h2.Settings.default_window) return error.RequestBufferExceedsWindow;

        const total_conns = config.io_threads * config.connections_per_io;

        self.scratch = try alloc.alloc([]StreamScratch, total_conns);
        @memset(self.scratch, &.{});
        self.stream_bufs = try alloc.alloc([][]u8, total_conns);
        @memset(self.stream_bufs, &.{});
        for (self.scratch, self.stream_bufs) |*sc, *sb| {
            sc.* = try alloc.alloc(StreamScratch, config.streams_per_conn);
            @memset(sc.*, .{});
            sb.* = try alloc.alloc([]u8, config.streams_per_conn);
            @memset(sb.*, &.{});
            for (sc.*, sb.*) |*one, *ptr| {
                one.request = try alloc.alloc(u8, config.request_buffer);
                one.response = try alloc.alloc(u8, config.response_buffer);
                ptr.* = one.request;
            }
        }

        self.io = try alloc.alloc(IoThread, config.io_threads);
        // `index` has no default, so the placeholder names it. Every other
        // field defaults to the empty slice `deinit` can walk.
        @memset(self.io, .{ .index = 0 });
        for (self.io, 0..) |*t, i| {
            t.* = .{ .index = i };
            t.submit = &self.submit;
            t.conns = try alloc.alloc(Connection, config.connections_per_io);
            @memset(t.conns, .{});
            for (t.conns, 0..) |*c, j| {
                const flat = i * config.connections_per_io + j;
                c.* = .{};
                c.in = try alloc.alloc(u8, config.read_buffer);
                c.out_backing = try alloc.alloc(u8, config.write_buffer);
                c.scratch = self.scratch[flat];
                c.stream_bufs = self.stream_bufs[flat];
                c.owner = t;
            }
        }
        return self;
    }

    pub fn deinit(self: *Server) void {
        for (self.io) |*t| {
            for (t.conns) |*c| {
                self.alloc.free(c.in);
                self.alloc.free(c.out_backing);
            }
            self.alloc.free(t.conns);
        }
        self.alloc.free(self.io);
        // Not one loop over both: `init` can fail with only the first made.
        for (self.scratch) |sc| {
            for (sc) |one| {
                self.alloc.free(one.request);
                self.alloc.free(one.response);
            }
            self.alloc.free(sc);
        }
        for (self.stream_bufs) |sb| self.alloc.free(sb);
        self.alloc.free(self.scratch);
        self.alloc.free(self.stream_bufs);
        if (self.io_threads.len > 0) self.alloc.free(self.io_threads);
        if (self.workers.len > 0) self.alloc.free(self.workers);
        self.alloc.destroy(self);
    }

    /// Bind every I/O thread's listener before spawning anything.
    ///
    /// Binding up front means a port conflict is a startup error rather than a
    /// thread that dies silently after `start` has already returned success.
    pub fn bind(self: *Server) !u16 {
        var port = self.config.addr.port;
        if (port != 0) try sockets_mod.requireFreePort(self.config.addr);
        for (self.io) |*t| {
            t.listen_fd = try listenReusePort(Address.init(self.config.addr.ip, port));
            if (self.config.sndbuf) |n| try sys.setsockoptInt(t.listen_fd, linux.SOL.SOCKET, linux.SO.SNDBUF, n);
            if (port == 0) port = try boundPort(t.listen_fd);
            t.event_fd = try sys.eventfd(0, linux.EFD.NONBLOCK | linux.EFD.CLOEXEC);
            t.epfd = try sys.epollCreate();
            try sys.epollAdd(t.epfd, t.listen_fd, linux.EPOLL.IN, tag_listen);
            try sys.epollAdd(t.epfd, t.event_fd, linux.EPOLL.IN, tag_event);
        }
        return port;
    }

    pub fn start(self: *Server) !void {
        // `stop` (and `deinit`) join exactly `self.workers` and
        // `self.io_threads`, so a spawn that fails midway must leave those
        // slices holding only the threads that exist: joining an undefined
        // handle is UB. The slices are grown one spawned thread at a time and
        // a failure stops what was started, in the order `stop` uses.
        const workers = try self.alloc.alloc(std.Thread, self.config.worker_threads);
        errdefer self.alloc.free(workers);
        self.workers = workers[0..0];
        errdefer {
            self.submit.close();
            for (self.workers) |t| t.join();
            self.workers = &.{};
        }
        for (workers, 0..) |*w, i| {
            w.* = try std.Thread.spawn(.{}, workerMain, .{ self, i });
            self.workers = workers[0 .. i + 1];
        }
        const io_threads = try self.alloc.alloc(std.Thread, self.io.len);
        errdefer self.alloc.free(io_threads);
        self.io_threads = io_threads[0..0];
        errdefer {
            self.running.store(false, .release);
            for (self.io) |*t| notify(t.event_fd);
            for (self.io_threads) |t| t.join();
            self.io_threads = &.{};
        }
        for (io_threads, 0..) |*t, i| {
            t.* = try std.Thread.spawn(.{}, ioMain, .{ self, i });
            self.io_threads = io_threads[0 .. i + 1];
        }
    }

    pub fn stop(self: *Server) void {
        // Workers first, with the I/O threads still serving: the queue is
        // drained, each completion is written, and a request arriving after
        // the close is answered UNAVAILABLE by `dispatch` rather than
        // stranded (`Queue.push` refuses once closed). The wait is bounded by
        // the queue depth times one handler; the response's flush is best
        // effort.
        self.submit.close();
        for (self.workers) |t| t.join();
        self.running.store(false, .release);
        // Wake each I/O thread out of epoll_wait so it observes `running`.
        for (self.io) |*t| notify(t.event_fd);
        for (self.io_threads) |t| t.join();
        for (self.io) |*t| {
            for (t.conns) |*c| {
                if (c.state == .free) continue;
                // Say the close is deliberate and which streams were seen,
                // instead of a bare connection reset: a request on a later
                // stream was never read and is safe to retry (RFC 9113
                // §6.8), one at or below it may have run. Best effort: the
                // socket is non-blocking and its buffer may be full.
                //
                // Only when nothing is half-written: a GOAWAY spliced into a
                // partially sent frame is a framing error, and the peer would
                // read that instead of the stream id.
                if (c.out_sent == c.out.len) {
                    var gb: [32]u8 = undefined;
                    var go = h2.OutBuf.init(&gb);
                    c.h2c.sendGoaway(&go, .no_error) catch |e| std.log.debug("GOAWAY on stop: {t}", .{e});
                    _ = sys.write(c.fd, go.written()) catch null;
                }
                sys.close(c.fd);
            }
            sys.close(t.listen_fd);
            sys.close(t.event_fd);
            sys.close(t.epfd);
        }
    }

    pub fn totalStats(self: *const Server) IoThread.Stats {
        var acc: IoThread.Stats = .{};
        for (self.io) |*t| {
            acc.accepted += t.stats.accepted;
            acc.connections_refused += t.stats.connections_refused;
            acc.requests += t.stats.requests;
            acc.bytes_in += t.stats.bytes_in;
            acc.bytes_out += t.stats.bytes_out;
            acc.submit_full += t.stats.submit_full;
            acc.pauses += t.stats.pauses;
        }
        return acc;
    }
};

/// epoll user-data tags. Connections are tagged by index so a wakeup resolves
/// without a lookup.
const tag_listen: u64 = std.math.maxInt(u64);
const tag_event: u64 = std.math.maxInt(u64) - 1;

fn workerMain(server: *Server, index: usize) void {
    std.debug.assert(index < server.config.worker_threads);
    if (server.config.pin_workers) |cpus| {
        if (index < cpus.len) pinToCpu(cpus[index]);
    }
    while (server.submit.pop()) |req| {
        if (executeRequest(server.handler, server.ctx, index, req)) |completion| worker_mod.publish(completion);
    }
}

/// The `SETTINGS_MAX_FRAME_SIZE` a connection advertises: what the read
/// buffer can hold, floored at the RFC's 16384. Split out so the test that
/// pins the invariant exercises this function rather than a copy of its
/// arithmetic, which is what it used to do.
pub fn advertisedMaxFrame(read_buffer: usize) u32 {
    const usable_frame = read_buffer - h2.frame_header_len;
    return @intCast(@max(16384, @min(@as(usize, h2.Settings.default_max_frame), usable_frame)));
}

const nowNs = @import("../sysinfo.zig").monotonicNs;

fn ioMain(server: *Server, index: usize) void {
    const t = &server.io[index];
    if (server.config.pin_io) |cpus| {
        if (index < cpus.len) pinToCpu(cpus[index]);
    }

    var events: [64]linux.epoll_event = undefined;
    while (server.running.load(.acquire)) {
        const n = sys.epollWait(t.epfd, &events, 50);
        for (events[0..n]) |ev| {
            switch (ev.data.u64) {
                tag_listen => acceptLoop(server, t),
                tag_event => {
                    var drain: [8]u8 = undefined;
                    _ = sys.read(t.event_fd, &drain) catch null;
                    drainCompletions(t);
                },
                else => {
                    const ci: usize = @intCast(ev.data.u64);
                    if (ci >= t.conns.len) continue;
                    const c = &t.conns[ci];
                    if (c.state != .open) continue;
                    if (ev.events & (linux.EPOLL.HUP | linux.EPOLL.ERR) != 0) {
                        closeConn(t, c);
                        continue;
                    }
                    if (ev.events & linux.EPOLL.OUT != 0) flushOut(t, c, ci);
                    if (ev.events & linux.EPOLL.IN != 0) readConn(server, t, c, ci);
                },
            }
        }
        // Completions can arrive while we were servicing sockets.
        drainCompletions(t);
        const now = nowNs();
        for (t.conns, 0..) |*c, ci| {
            if (c.state != .open) continue;
            if (c.out.len > c.out_sent) flushOut(t, c, ci);
            // A reader paused on a full write buffer resumes here, after the
            // flush that made room, rather than from inside `flushOut`: the
            // parse ends in a flush of its own, and the two calling each
            // other would recurse once per frame of buffered input. The
            // flush comes first so a flush that emptied the buffer this
            // iteration is acted on now, not one epoll timeout later.
            if (c.state == .open and c.paused and c.out.available() >= h2.OutBuf.control_reserve) {
                c.paused = false;
                parseInput(server, t, c, ci);
            }
            // A live connection always has some epoll interest: unpaused
            // means IN, and paused implies a partial flush left OUT armed.
            std.debug.assert(c.state != .open or !c.paused or c.out.len > c.out_sent);
            // The peer said GOAWAY and everything it was owed is on the wire.
            if (c.state == .open and c.h2c.goaway_received and drained(c)) closeConn(t, c);
            if (c.state == .open and idleExpired(c, now, server.config)) {
                if (c.h2c.preface_seen) {
                    // Best effort: the connection closes either way.
                    c.h2c.sendGoaway(&c.out, .no_error) catch |ge| std.log.debug("GOAWAY before idle close: {t}", .{ge});
                    flushOut(t, c, ci);
                }
                closeConn(t, c);
            }
        }
    }
    // `stop` clears `running` only after the workers are joined, but a
    // completion pushed after this thread's last drain above would be lost
    // when the loop exits on `running`: one more drain and a best-effort
    // flush keep `stop`'s promise that each queued completion is written.
    drainCompletions(t);
    for (t.conns, 0..) |*c, ci| {
        if (c.state == .open and c.out.len > c.out_sent) flushOut(t, c, ci);
    }
}

/// The connection has been quiet past its timeout and may be closed without
/// dropping anything: before the preface there is nothing to drop; after it,
/// it must be `drained`. Asked of `.open` connections only.
fn idleExpired(c: *const Connection, now: u64, config: Config) bool {
    if (!c.h2c.preface_seen or !c.h2c.settings_seen) {
        const since_accept_ms = (now -| c.accepted_ns) / std.time.ns_per_ms;
        return config.preface_timeout_ms != 0 and since_accept_ms >= config.preface_timeout_ms;
    }
    const quiet_ms = (now -| c.last_active_ns) / std.time.ns_per_ms;
    if (config.idle_timeout_ms == 0 or quiet_ms < config.idle_timeout_ms) return false;
    return drained(c);
}

/// Nothing left to receive or deliver: no stream open or half-assembled, no
/// request in flight, no response parked, and the write buffer fully flushed.
/// Only then may a GOAWAY'd connection close: the peer may still be uploading
/// on a stream it opened before the GOAWAY, and expects its response.
fn drained(c: *const Connection) bool {
    if (c.h2c.pending != null) return false;
    for (c.h2c.streams[0..c.h2c.usable_streams]) |*st| {
        if (st.state != .idle) return false;
    }
    if (c.inflight.load(.acquire) != 0) return false;
    if (c.out.len > c.out_sent) return false;
    for (c.scratch[0..c.h2c.usable_streams]) |*sc| {
        if (sc.resp.stage != .none) return false;
    }
    return true;
}

fn acceptLoop(server: *Server, t: *IoThread) void {
    while (true) {
        const maybe_fd = sys.accept4(t.listen_fd, linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC) catch return;
        const fd = maybe_fd orelse return;

        var slot: ?usize = null;
        for (t.conns, 0..) |*c, i| {
            if (c.state == .free) {
                slot = i;
                break;
            }
        }
        const ci = slot orelse {
            // No capacity. Closing immediately is honest; accepting and then
            // stalling would present to the client as a timeout.
            //
            // It is honest but not *legible*, the close lands before the
            // HTTP/2 preface, so there is no stream to carry a status on and
            // the client can only report a transport failure. The counter is
            // the compensation: `refused > 0` in the shutdown stats is the
            // difference between "the server is broken" and "raise
            // --connections".
            t.stats.connections_refused += 1;
            sys.close(fd);
            continue;
        };

        const c = &t.conns[ci];
        setNoDelay(fd);
        c.fd = fd;
        initializeConnection(server, c);
        sys.epollAdd(t.epfd, fd, linux.EPOLL.IN, @intCast(ci)) catch {
            sys.close(fd);
            c.state = .free;
            continue;
        };
        t.stats.accepted += 1;
    }
}

fn initializeConnection(server: *Server, c: *Connection) void {
    c.state = .open;
    c.in_len = 0;
    c.out = h2.OutBuf.init(c.out_backing);
    c.out_sent = 0;
    c.h2c = h2.Connection.init(c.stream_bufs[0..server.config.streams_per_conn]);
    // A frame larger than the read buffer can never be assembled: the read
    // loop fills the buffer, the parser asks for more, and `compact` has
    // nothing to remove, the connection stalls silently and forever.
    // SETTINGS exists to prevent exactly this, so advertise what we can
    // actually hold rather than the protocol maximum.
    //
    // RFC 9113 §6.5.2 floors SETTINGS_MAX_FRAME_SIZE at 16384, so a read
    // buffer smaller than that is a configuration error rather than
    // something to negotiate around.
    c.h2c.local.max_frame_size = advertisedMaxFrame(server.config.read_buffer);
    c.inflight = .{ .raw = 0 };
    c.paused = false;
    c.last_active_ns = nowNs();
    c.accepted_ns = c.last_active_ns;
    for (c.scratch) |*sc| sc.resp = .{};
}

const simulation = @import("../sysinfo.zig").simulation or @import("builtin").is_test;

/// In-memory peer. Parsing, stream ownership, flow control and teardown
/// use the same transitions as epoll. A step copies only its byte budget.
pub const Memory = struct {
    server: *Server,
    slot: usize,

    pub fn connection(self: Memory) *Connection {
        return &self.server.io[0].conns[self.slot];
    }

    pub fn open(self: Memory) !void {
        if (!simulation) @compileError("in-memory connections require a simulation build");
        const c = self.connection();
        if (c.state != .free or c.fd != -1) return error.SlotBusy;
        initializeConnection(self.server, c);
    }

    pub fn close(self: Memory) void {
        const c = self.connection();
        closeConn(c.owner, c);
    }

    pub fn receive(self: Memory, input: []const u8) !void {
        const c = self.connection();
        if (c.state != .open or c.paused or input.len > c.in.len - c.in_len) return error.CannotReceive;
        @memcpy(c.in[c.in_len..][0..input.len], input);
        c.in_len += input.len;
        c.last_active_ns = nowNs();
        c.owner.stats.bytes_in += input.len;
        parseInput(self.server, c.owner, c, self.slot);
    }

    pub fn flush(self: Memory, output: []u8) usize {
        const c = self.connection();
        const n = @min(output.len, c.out.len - c.out_sent);
        @memcpy(output[0..n], c.out.written()[c.out_sent..][0..n]);
        c.out_sent += n;
        c.owner.stats.bytes_out += n;
        if (c.out_sent == c.out.len) {
            resumeOutput(c);
            if (c.paused and c.out.available() >= h2.OutBuf.control_reserve) {
                c.paused = false;
                parseInput(self.server, c.owner, c, self.slot);
            }
        }
        return n;
    }
};

fn closeConn(t: *IoThread, c: *Connection) void {
    if (c.state != .open) return;

    // A worker may still hold pointers into this connection's buffers. Closing
    // underneath it would be a use-after-free, so the socket is dropped from
    // epoll and the slot is marked `closing`; `drainCompletions` performs the
    // real close once the last completion lands.
    //
    // Marking is what makes the deferral safe to *finish*. An earlier version
    // returned early here without recording anything, so a connection closed
    // with work in flight kept its slot and its file descriptor forever, a
    // leak of both, and with `connections_per_io` slots the server eventually
    // stopped accepting.
    if (!simulation or c.fd >= 0) sys.epollDel(t.epfd, c.fd);
    if (c.inflight.load(.acquire) != 0) {
        c.state = .closing;
        return;
    }
    finishClose(c);
}

/// Release the fd and the slot. Only ever called with `inflight == 0`.
fn finishClose(c: *Connection) void {
    if (c.fd >= 0) sys.close(c.fd);
    c.fd = -1;
    c.state = .free;
    c.out.reset();
    c.out_sent = 0;
    c.in_len = 0;
}

fn readConn(server: *Server, t: *IoThread, c: *Connection, ci: usize) void {
    // While paused the kernel keeps the bytes; EPOLLIN interest is off, so
    // this is only reached from a wakeup that also carried EPOLLOUT.
    // A write on the same wakeup can also have closed the connection.
    if (c.state != .open or c.paused) return;
    while (true) {
        if (c.in_len == c.in.len) break; // buffer full; drain by parsing first
        const got = sys.read(c.fd, c.in[c.in_len..]) catch {
            closeConn(t, c);
            return;
        } orelse break;
        if (got == 0) {
            closeConn(t, c);
            return;
        }
        c.in_len += got;
        t.stats.bytes_in += got;
        c.last_active_ns = nowNs();
    }
    parseInput(server, t, c, ci);
}

/// Parse whatever is buffered in `c.in`, dispatching requests and writing
/// control frames. Stops early, leaving the rest buffered and the connection
/// `paused`, when the write buffer can no longer take a control frame.
fn parseInput(server: *Server, t: *IoThread, c: *Connection, ci: usize) void {
    var pos: usize = 0;
    if (!c.h2c.preface_seen) {
        const consumed = c.h2c.consumePreface(c.in[0..c.in_len]) catch {
            closeConn(t, c);
            return;
        } orelse {
            compact(c, 0);
            return;
        };
        pos += consumed;
        // Cannot run out of room: nothing has been written to a connection
        // that has only now sent its preface. Closed rather than ignored if it
        // ever did, as the preface failure above is: a peer that never sees our
        // SETTINGS waits on them, and the connection would hang without a word.
        c.h2c.sendInitialFrames(&c.out) catch {
            closeConn(t, c);
            return;
        };
    }

    while (pos < c.in_len) {
        if (c.out.available() < h2.OutBuf.control_reserve) {
            // Flush and, if that emptied the buffer, keep parsing: leaving it
            // for the end-of-iteration sweep costs an epoll timeout when the
            // sweep has already visited this slot. If the socket is full the
            // flush arms OUT and the sweep resumes us after the write.
            c.paused = true;
            t.stats.pauses += 1;
            compact(c, pos);
            pos = 0;
            resumePending(c);
            flushOut(t, c, ci);
            if (c.state != .open or c.out.len > c.out_sent) return;
            c.paused = false;
            continue;
        }
        const r = c.h2c.readFrame(c.in[pos..c.in_len], &c.out) catch |e| {
            const code = h2.errorCode(e);
            // Best effort: the connection closes on the next line whether or
            // not the peer can be told why.
            c.h2c.sendGoaway(&c.out, code) catch |ge| std.log.debug("GOAWAY before close: {t}", .{ge});
            flushOut(t, c, ci);
            closeConn(t, c);
            return;
        };
        if (r.consumed == 0) break; // need more bytes
        pos += r.consumed;

        switch (r.event) {
            .request => |idx| dispatch(server, t, c, idx),
            .request_too_large => |idx| {
                // Stream-level, so the connection and its other streams survive.
                // gRPC's own name for this is RESOURCE_EXHAUSTED, and the
                // message states the limit so a client can pick a batch size
                // rather than bisect one. Reported on the first frame that
                // overflows, while the client may still be uploading; the
                // stream's slot is freed when the error has been written and
                // the rest of the body is drained by the frame reader.
                const sc = &c.scratch[idx];
                const m = std.mem.print(
                    sc.response,
                    "request body exceeds the {d} KiB per-stream limit; send smaller batches",
                    .{server.config.request_buffer / 1024},
                ) catch "request body too large";
                queueResponse(c, idx, .resource_exhausted, m, "");
            },
            .reset => |idx| {
                // A response in progress for the slot belongs to this thread
                // (its completion has already drained, or it never had one):
                // drop it and free the slot. Otherwise the slot is either
                // held for a completion still to come, which frees it, or
                // was never dispatched and the frame reader freed it.
                if (c.scratch[idx].resp.stage != .none) {
                    c.scratch[idx].resp = .{};
                    c.h2c.closeStream(idx);
                }
            },
            // `.goaway`: RFC 9113 §6.8, the peer still expects responses on
            // the streams it already opened. Closing here dropped every
            // in-flight completion. The frame reader refuses new streams from
            // now on; the connection is closed by `ioMain` once the in-flight
            // requests have completed and their responses have been written
            // (see `drained`). Parsing continues so the WINDOW_UPDATEs those
            // responses may need still arrive.
            //
            // Nothing to do for any of these, and spelled out rather than left
            // to an `else`: `Event` is a closed union declared in this repo, so
            // a new variant should stop the build here and be decided on, not
            // be silently dropped by a connection loop.
            .goaway, .need_more, .progress => {},
        }
    }
    compact(c, pos);
    // A WINDOW_UPDATE may have opened room for a parked body.
    resumePending(c);
    flushOut(t, c, ci);
}

fn compact(c: *Connection, consumed: usize) void {
    if (consumed == 0) return;
    const rest = c.in_len - consumed;
    if (rest > 0) std.mem.copyForwards(u8, c.in[0..rest], c.in[consumed..c.in_len]);
    c.in_len = rest;
}

fn dispatch(server: *Server, t: *IoThread, c: *Connection, stream_idx: usize) void {
    const s = &c.h2c.streams[stream_idx];
    const req = Request{
        .conn = c,
        .stream_idx = stream_idx,
        .stream_id = s.id,
        .path = s.path(),
        .body = s.bodyBytes(),
        // Arrival, for `time`: see `Request.started_ns`.
        .started_ns = nowNs(),
    };

    _ = c.inflight.fetchAdd(1, .acq_rel);
    if (!server.submit.push(req)) {
        // §6.1 requires the I/O thread never execute the query, so a full
        // queue is shed rather than run inline: RESOURCE_EXHAUSTED is a signal
        // the worker pool is the bottleneck, which is a finding. Running it
        // here would serialise the benchmark and hide that.
        _ = c.inflight.fetchSub(1, .acq_rel);
        if (server.submit.isClosed()) {
            // Shutting down: the workers are gone or going. Answer rather
            // than strand the request, which would otherwise sit unanswered
            // and be counted under `last_stream_id` in the GOAWAY.
            queueResponse(c, stream_idx, .unavailable, "server shutting down", "");
            return;
        }
        t.stats.submit_full += 1;
        queueResponse(c, stream_idx, .resource_exhausted, "worker queue full", "");
        return;
    }
    t.stats.requests += 1;
}

fn drainCompletions(t: *IoThread) void {
    while (t.completions.tryPop()) |cm| applyCompletion(cm);
}

/// The I/O owner consumes exactly one published completion.
pub fn applyCompletion(cm: Completion) void {
    const c = cm.conn;
    const remaining = c.inflight.fetchSub(1, .acq_rel) - 1;

    // A close that was deferred because this request was outstanding can
    // now complete. Nothing else revisits that decision, so if this is
    // skipped the slot is never reclaimed.
    if (c.state == .closing) {
        if (remaining == 0) finishClose(c);
        return;
    }
    if (c.state == .free) return;

    // The slot was held for this completion, so it still names this
    // stream, whether or not the peer reset it in the meantime.
    const s = &c.h2c.streams[cm.stream_idx];
    std.debug.assert(s.state.ownedByWorker() and s.id == cm.stream_id);
    if (s.state == .orphaned) {
        // Reset by the peer while the worker ran: the response is
        // dropped and the slot, kept out of reuse until now, is freed.
        c.h2c.closeStream(cm.stream_idx);
        return;
    }
    switch (cm.result) {
        .detached => unreachable,
        .success => |ok| queueResponse(c, cm.stream_idx, .ok, "", ok.body),
        .failure => |f| queueResponse(c, cm.stream_idx, f.status, f.message, ""),
    }
}

/// Flush pending output, tolerating partial writes.
///
/// §6.1: "coalesce all completed responses for a connection into a single
/// `writev` per epoll wakeup." One contiguous buffer written with a single
/// `write` achieves the same syscall count without iovec bookkeeping; the
/// difference would only matter if the response bodies were not already being
/// built in place.
fn flushOut(t: *IoThread, c: *Connection, ci: usize) void {
    if (simulation and c.fd == -1) return;
    while (true) {
        while (c.out_sent < c.out.len) {
            const wrote = sys.write(c.fd, c.out.written()[c.out_sent..]) catch {
                closeConn(t, c);
                return;
            } orelse {
                // Socket buffer full: wait for writability rather than spinning.
                // `epoll_ctl(MOD)` fails only on an fd epoll does not hold, and
                // `c.fd` is registered for as long as `c` is live.
                sys.epollMod(t.epfd, c.fd, wantEvents(c, true), @intCast(ci)) catch |e| std.log.debug("epoll_ctl(MOD): {t}", .{e});
                return;
            };
            c.out_sent += wrote;
            t.stats.bytes_out += wrote;
        }
        resumeOutput(c);
        if (c.out.len == 0) break;
    }
    // As above: `c.fd` is registered while `c` is live.
    sys.epollMod(t.epfd, c.fd, wantEvents(c, false), @intCast(ci)) catch |e| std.log.debug("epoll_ctl(MOD): {t}", .{e});
}

fn resumeOutput(c: *Connection) void {
    c.out.reset();
    c.out_sent = 0;
    // The buffer is empty again: parked responses can make progress.
    // Their frames go out now rather than on the next flush, which for a
    // paused reader with nothing else pending is one epoll timeout away.
    resumePending(c);
}

/// epoll interest for a connection. Reading is suspended while the reader is
/// paused on a full write buffer, otherwise a level-triggered EPOLLIN on the
/// unread bytes would spin the loop.
fn wantEvents(c: *const Connection, want_out: bool) u32 {
    var ev: u32 = 0;
    if (!c.paused) ev |= linux.EPOLL.IN;
    if (want_out) ev |= linux.EPOLL.OUT;
    return ev;
}

// =========================================================================
// Tests
// =========================================================================

const testing = std.testing;
const hpack = @import("hpack.zig");

test "a server whose construction runs out of memory at any point frees what it had" {
    const T = struct {
        fn build(alloc: std.mem.Allocator) !void {
            var dummy: u8 = 0;
            const srv = try Server.init(alloc, .{
                .addr = Address.init(Address.loopback, 0),
                .streams_per_conn = 2,
                .connections_per_io = 2,
                .request_buffer = 16,
                .response_buffer = 16,
                .read_buffer = 16,
            }, emptyOkDispatch, @ptrCast(&dummy));
            srv.deinit();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, T.build, .{});
}

test "a second server on a taken port is refused, not given a share of its connections" {
    const s = try startTestServer(emptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var dummy: u8 = 0;
    const second = try Server.init(testing.allocator, .{
        .addr = Address.init(Address.loopback, s.port),
        .streams_per_conn = 1,
        .connections_per_io = 1,
        .request_buffer = 4096,
        .response_buffer = 4096,
    }, emptyOkDispatch, @ptrCast(&dummy));
    defer second.deinit();
    try testing.expectError(error.AddressInUse, second.bind());
}

// -------------------------------------------------------------------------
// Socket-level tests: a real server on a loopback port and a raw h2 client
// small enough to live here, so connection-lifecycle behaviour is pinned
// next to the code rather than only in the API-level suite.
// -------------------------------------------------------------------------

/// A blocking h2c client that speaks just enough to open a stream and read
/// frames back, with a receive timeout so a server that stops answering is a
/// test failure rather than a hang.
const RawClient = struct {
    fd: linux.fd_t,
    // SAFETY: only the first `len` bytes are read.
    buf: [64 * 1024]u8 = undefined,
    len: usize = 0,
    /// Bytes of the frame handed out by the last `readFrame`, dropped on
    /// the next.
    consumed: usize = 0,

    fn connect(port: u16) !RawClient {
        var c = try connectSilent(port);
        errdefer c.close();
        try c.writeAll(h2.client_preface);
        var ob: [64]u8 = undefined;
        var out = h2.OutBuf.init(&ob);
        try out.frame(.settings, 0, 0, &.{});
        try c.writeAll(out.written());
        return c;
    }

    /// A TCP connection that has sent nothing, not even the preface.
    fn connectSilent(port: u16) !RawClient {
        const fd = try sys.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
        errdefer sys.close(fd);
        var tv = linux.timeval{ .sec = 5, .usec = 0 };
        _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.RCVTIMEO, @ptrCast(&tv), @sizeOf(linux.timeval));
        setNoDelay(fd);
        const sa = Address.init(Address.loopback, port).sockaddrIn();
        if (linux.errno(linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;
        return .{ .fd = fd };
    }

    fn close(self: *RawClient) void {
        sys.close(self.fd);
    }

    fn writeAll(self: *RawClient, bytes: []const u8) !void {
        var sent: usize = 0;
        while (sent < bytes.len) {
            const n = try sys.write(self.fd, bytes[sent..]) orelse continue;
            if (n == 0) return error.Closed;
            sent += n;
        }
    }

    /// HEADERS with END_STREAM: a bodyless request for `path` on `sid`.
    fn sendRequest(self: *RawClient, sid: u31, path: []const u8) !void {
        var hb: [256]u8 = undefined;
        var hn: usize = 0;
        hn += try hpack.Encoder.writeHeader(hb[hn..], ":method", "POST");
        hn += try hpack.Encoder.writeHeader(hb[hn..], ":path", path);
        var ob: [512]u8 = undefined;
        var out = h2.OutBuf.init(&ob);
        try out.frame(.headers, h2.Flags.end_headers | h2.Flags.end_stream, sid, hb[0..hn]);
        try self.writeAll(out.written());
    }

    fn sendGoaway(self: *RawClient, last: u31) !void {
        var p: [8]u8 = undefined;
        std.mem.writeInt(u32, p[0..4], last, .big);
        std.mem.writeInt(u32, p[4..8], @backingInt(h2.ErrorCode.no_error), .big);
        var ob: [64]u8 = undefined;
        var out = h2.OutBuf.init(&ob);
        try out.frame(.goaway, 0, 0, &p);
        try self.writeAll(out.written());
    }

    const Frame = struct { header: h2.FrameHeader, payload: []const u8 };

    /// The next frame, or null on a clean EOF from the server. Errors on the
    /// receive timeout. The returned view into `buf` is valid until the next
    /// call, which is when the frame is compacted away.
    fn readFrame(self: *RawClient) !?Frame {
        if (self.consumed > 0) {
            const rest = self.len - self.consumed;
            std.mem.copyForwards(u8, self.buf[0..rest], self.buf[self.consumed..self.len]);
            self.len = rest;
            self.consumed = 0;
        }
        while (true) {
            if (self.len >= h2.frame_header_len) {
                const hd = h2.FrameHeader.parse(self.buf[0..h2.frame_header_len]);
                const total = h2.frame_header_len + hd.length;
                if (self.len >= total) {
                    self.consumed = total;
                    return .{ .header = hd, .payload = self.buf[h2.frame_header_len..total] };
                }
            }
            const got = sys.read(self.fd, self.buf[self.len..]) catch return error.ReadFailed;
            const n = got orelse return error.Timeout;
            if (n == 0) return null;
            self.len += n;
        }
    }

    /// The next frame on `sid` of the given type, skipping SETTINGS acks,
    /// WINDOW_UPDATEs and anything else on other streams.
    fn expectFrame(self: *RawClient, sid: u31, t: h2.FrameType) !Frame {
        while (true) {
            const f = (try self.readFrame()) orelse return error.UnexpectedEof;
            if (f.header.stream_id == sid and f.header.frame_type == t) return f;
        }
    }
};

/// A handler answering `ok` with an *empty* body, the shape of
/// `CollectionOperationResponse{result=false}` (proto3 omits a false bool).
fn emptyOkDispatch(_: *anyopaque, _: usize, req: *const Request, _: *ResponseBuf) Completion {
    return .{ .conn = req.conn, .stream_idx = req.stream_idx, .stream_id = req.stream_id, .result = .{ .success = .{} } };
}

/// The same after a pause, so a GOAWAY can land while the request is in
/// flight.
fn slowEmptyOkDispatch(ctx: *anyopaque, worker: usize, req: *const Request, out: *ResponseBuf) Completion {
    var ts = linux.timespec{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);
    return emptyOkDispatch(ctx, worker, req, out);
}

const TestServer = struct { srv: *Server, port: u16 };

fn startTestServer(handler: HandlerFn) !TestServer {
    return startTestServerTimeouts(handler, 30_000, 0);
}

fn startTestServerTimeouts(handler: HandlerFn, preface_timeout_ms: u64, idle_timeout_ms: u64) !TestServer {
    var dummy: u8 = 0;
    const srv = try Server.init(testing.allocator, .{
        .addr = Address.init(Address.loopback, 0),
        .io_threads = 1,
        .worker_threads = 1,
        .streams_per_conn = 4,
        .connections_per_io = 2,
        .request_buffer = 4096,
        .response_buffer = 4096,
        .write_buffer = 64 * 1024,
        .preface_timeout_ms = preface_timeout_ms,
        .idle_timeout_ms = idle_timeout_ms,
    }, handler, @ptrCast(&dummy));
    errdefer srv.deinit();
    const port = try srv.bind();
    try srv.start();
    return .{ .srv = srv, .port = port };
}

test "time is appended even when the response body encodes to zero bytes" {
    // `CollectionOperationResponse{result=false}` (a delete of a missing
    // collection) has an empty body, and `time` used to be skipped for it,
    // so the client decoded `time = 0.0`. Qdrant always sends it.
    const s = try startTestServer(emptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    try cl.sendRequest(1, "/qdrant.Collections/Delete");
    _ = try cl.expectFrame(1, .headers);
    const data = try cl.expectFrame(1, .data);
    // 5-byte gRPC prefix, then exactly the `time` field: tag (2 << 3 | 1) and
    // a little-endian f64.
    try testing.expectEqual(@as(usize, grpc.prefix_len + 9), data.payload.len);
    try testing.expectEqual(@as(u8, 0x11), data.payload[grpc.prefix_len]);
    const t: f64 = @bitCast(std.mem.readInt(u64, data.payload[grpc.prefix_len + 1 ..][0..8], .little));
    try testing.expect(t >= 0 and t < 5);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
}

test "a client GOAWAY still gets its in-flight response, and new streams are refused" {
    // RFC 9113 §6.8: the GOAWAY sender expects responses on the streams it
    // already opened. The server used to close the connection on the spot
    // and drop the completion; the client saw EOF and no response.
    const s = try startTestServer(slowEmptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    try cl.sendRequest(1, "/a");
    try cl.sendGoaway(1);
    // A stream opened after our own GOAWAY: refused, not served.
    try cl.sendRequest(3, "/b");

    // Read to EOF: stream 3's RST arrives first (sent while parsing), then
    // stream 1's full response once the worker is done, then the server
    // closes.
    var saw_rst3 = false;
    var frames1: usize = 0;
    var ended1 = false;
    while (try cl.readFrame()) |f| {
        if (f.header.stream_id == 3) {
            try testing.expectEqual(h2.FrameType.rst_stream, f.header.frame_type);
            try testing.expectEqual(@backingInt(h2.ErrorCode.refused_stream), std.mem.readInt(u32, f.payload[0..4], .big));
            saw_rst3 = true;
        } else if (f.header.stream_id == 1) {
            frames1 += 1;
            switch (frames1) {
                1 => try testing.expectEqual(h2.FrameType.headers, f.header.frame_type),
                2 => {
                    try testing.expectEqual(h2.FrameType.data, f.header.frame_type);
                    try testing.expectEqual(@as(usize, grpc.prefix_len + 9), f.payload.len);
                },
                3 => {
                    try testing.expectEqual(h2.FrameType.headers, f.header.frame_type);
                    try testing.expect(f.header.hasFlag(h2.Flags.end_stream));
                    ended1 = true;
                },
                else => return error.TooManyFrames,
            }
        }
    }
    try testing.expect(saw_rst3);
    try testing.expect(ended1);
}

test "a client GOAWAY waits for the body of a stream already open" {
    const s = try startTestServer(emptyOkDispatch);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    var hb: [128]u8 = undefined;
    var ob: [256]u8 = undefined;
    var out = h2.OutBuf.init(&ob);
    const hn = try hpack.Encoder.writeHeader(&hb, ":path", "/a");
    try out.frame(.headers, h2.Flags.end_headers, 1, hb[0..hn]);
    try cl.writeAll(out.written());
    try cl.sendGoaway(1);
    // Longer than the I/O thread's 50 ms wait, so it has looked at the
    // connection at least once with only the open stream left.
    var ts = linux.timespec{ .sec = 0, .nsec = 150 * std.time.ns_per_ms };
    _ = linux.nanosleep(&ts, null);

    out.reset();
    try out.frame(.data, h2.Flags.end_stream, 1, &.{ 0, 0, 0, 0, 0 });
    try cl.writeAll(out.written());
    _ = try cl.expectFrame(1, .headers);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
    // Answered: now the connection closes.
    while (try cl.readFrame()) |_| {}
}

/// Parks its request until `GatedDispatch.open` is set, so a test can order
/// the worker's completion against the I/O thread's exit.
const GatedDispatch = struct {
    var entered: std.atomic.Value(bool) = .init(false);
    var open: std.atomic.Value(bool) = .init(false);

    fn dispatch(ctx: *anyopaque, worker: usize, req: *const Request, out: *ResponseBuf) Completion {
        entered.store(true, .release);
        while (!open.load(.acquire)) {
            var ts = linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
            _ = linux.nanosleep(&ts, null);
        }
        return emptyOkDispatch(ctx, worker, req, out);
    }
};

fn waitFor(flag: *const std.atomic.Value(bool)) !void {
    for (0..5000) |_| {
        if (flag.load(.acquire)) return;
        var ts = linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    }
    return error.Timeout;
}

test "a failed write suppresses a simultaneous read until the final completion frees the slot" {
    const t = try testing.allocator.create(IoThread);
    defer testing.allocator.destroy(t);
    t.* = .{ .index = 0 };
    const server = try testing.allocator.create(Server);
    defer testing.allocator.destroy(server);

    // An eventfd with a pending counter is readable but rejects a one-byte write.
    var input: [16]u8 = undefined;
    var output: [16]u8 = @splat(0);
    var c: Connection = .{
        .fd = try sys.eventfd(1, linux.EFD.NONBLOCK | linux.EFD.CLOEXEC),
        .state = .open,
        .in = &input,
        .out = h2.OutBuf.init(&output),
        .owner = t,
    };
    defer if (c.fd >= 0) sys.close(c.fd);
    c.inflight.store(1, .monotonic);
    c.out.len = 1;
    flushOut(t, &c, 0);
    try testing.expect(c.state == .closing);
    readConn(server, t, &c, 0);
    try testing.expectEqual(0, t.stats.bytes_in);

    try testing.expect(t.completions.push(.{
        .conn = &c,
        .stream_idx = 0,
        .stream_id = 1,
        .result = .{ .success = .{} },
    }));
    drainCompletions(t);
    try testing.expect(c.state == .free);
    try testing.expectEqual(-1, c.fd);
}

test "an I/O thread that stops with a completion queued still writes it" {
    // The window `stop` cannot close on its own: a worker pushes its last
    // completion after the I/O thread's final in-loop drain, and `running`
    // goes false before the loop looks again. Forced here by stopping the
    // I/O thread by hand while the worker is parked, then letting the
    // worker finish, then running `ioMain` once with `running` already
    // false, so only the drain after the loop can deliver the response.
    GatedDispatch.entered.store(false, .release);
    GatedDispatch.open.store(false, .release);
    const s = try startTestServer(GatedDispatch.dispatch);
    const io_threads = s.srv.io_threads;
    defer {
        GatedDispatch.open.store(true, .release);
        s.srv.stop();
        s.srv.io_threads = io_threads;
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();

    try cl.sendRequest(1, "/a");
    try waitFor(&GatedDispatch.entered);

    s.srv.running.store(false, .release);
    notify(s.srv.io[0].event_fd);
    io_threads[0].join();
    // `stop` joins nothing that was joined here.
    s.srv.io_threads = io_threads[0..0];

    const t = &s.srv.io[0];
    const before = t.completions.seq.load(.acquire);
    GatedDispatch.open.store(true, .release);
    for (0..5000) |_| {
        if (t.completions.seq.load(.acquire) != before) break;
        var ts = linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
        _ = linux.nanosleep(&ts, null);
    } else return error.Timeout;

    ioMain(s.srv, 0);
    _ = try cl.expectFrame(1, .headers);
    _ = try cl.expectFrame(1, .data);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
}

fn sleepMs(ms: u64) void {
    var ts = linux.timespec{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * std.time.ns_per_ms) };
    _ = linux.nanosleep(&ts, null);
}

test "virtual time across the preface, active streams and final flush" {
    const ms = std.time.ns_per_ms;
    const config: Config = .{
        .addr = Address.init(Address.loopback, 0),
        .preface_timeout_ms = 10,
        .idle_timeout_ms = 5,
    };
    var scratch: [2]StreamScratch = @splat(.{});
    var buffers = [_][]u8{ &.{}, &.{} };
    var output: [16]u8 = @splat(0);
    var c: Connection = .{
        .state = .open,
        .accepted_ns = 100 * ms,
        .last_active_ns = 100 * ms,
        .h2c = h2.Connection.init(&buffers),
        .out = h2.OutBuf.init(&output),
        .scratch = &scratch,
    };

    // Magic without SETTINGS stays on the accept deadline, even after input.
    c.h2c.preface_seen = true;
    c.last_active_ns = 109 * ms;
    try testing.expect(!idleExpired(&c, 110 * ms - 1, config));
    try testing.expect(idleExpired(&c, 110 * ms, config));

    // Alternative at the same tick: SETTINGS wins the race with the timer.
    c.h2c.settings_seen = true;
    c.last_active_ns = 110 * ms;
    try testing.expect(!idleExpired(&c, 110 * ms, config));
    const first = try c.h2c.openStream(1);
    const second = try c.h2c.openStream(3);
    c.h2c.closeStream(first);
    try testing.expect(!idleExpired(&c, 120 * ms, config));
    c.h2c.closeStream(second);
    c.last_active_ns = 120 * ms;

    // The loop can sample time before a completion updates last_active_ns.
    try testing.expect(!idleExpired(&c, 120 * ms - 1, config));
    try testing.expect(!idleExpired(&c, 125 * ms - 1, config));
    c.out.len = 2;
    c.out_sent = 1;
    try testing.expect(!idleExpired(&c, 125 * ms, config));
    c.out_sent = 2;
    try testing.expect(idleExpired(&c, 125 * ms, config));
}

test "a connection that never sends the preface is closed after the preface timeout" {
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connectSilent(s.port);
    defer cl.close();
    // EOF well inside the client's 5 s receive timeout, with no frame: the
    // server never got far enough to send its SETTINGS.
    try testing.expectEqual(@as(?RawClient.Frame, null), try cl.readFrame());
}

/// Whether the server has closed its end, without blocking: a peek that
/// reads EOF.
fn peerClosed(cl: *RawClient) bool {
    var b: [1]u8 = undefined;
    const rc = linux.recvfrom(cl.fd, &b, 1, linux.MSG.PEEK | linux.MSG.DONTWAIT, null, null);
    return linux.errno(rc) == .SUCCESS and rc == 0;
}

test "the preface timeout counts from accept, so a trickled preface is closed too" {
    // It counted from the last byte: one byte every 29 s held a slot for
    // twelve minutes under the 30 s default.
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connectSilent(s.port);
    defer cl.close();
    // One byte every 40 ms, well inside the timeout each time; the whole
    // preface would take close to a second. Checked before each write, so
    // at most one byte lands on a closed socket (no SIGPIPE).
    var closed = false;
    for (h2.client_preface) |b| {
        if (peerClosed(&cl)) {
            closed = true;
            break;
        }
        try cl.writeAll(&.{b});
        sleepMs(40);
    }
    try testing.expect(closed);
}

test "a connection that sent the preface magic but no SETTINGS is closed after the preface timeout" {
    // The magic alone set `preface_seen`, and with idle off by default the
    // slot was held forever.
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connectSilent(s.port);
    defer cl.close();
    try cl.writeAll(h2.client_preface);
    // The server's SETTINGS, then EOF well inside the client's 5 s receive
    // timeout.
    while (try cl.readFrame()) |_| {}
}

test "the preface timeout does not apply once the preface is in, and idle is off by default" {
    const s = try startTestServerTimeouts(emptyOkDispatch, 100, 0);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();
    sleepMs(300);
    try cl.sendRequest(1, "/a");
    _ = try cl.expectFrame(1, .headers);
    _ = try cl.expectFrame(1, .data);
    const trailers = try cl.expectFrame(1, .headers);
    try testing.expect(trailers.header.hasFlag(h2.Flags.end_stream));
}

/// Answers after 300 ms, three idle timeouts in the test below.
fn slowerEmptyOkDispatch(ctx: *anyopaque, worker: usize, req: *const Request, out: *ResponseBuf) Completion {
    sleepMs(300);
    return emptyOkDispatch(ctx, worker, req, out);
}

test "an idle connection gets a GOAWAY and is closed, but not while a request is in flight" {
    const s = try startTestServerTimeouts(slowerEmptyOkDispatch, 30_000, 100);
    defer {
        s.srv.stop();
        s.srv.deinit();
    }
    var cl = try RawClient.connect(s.port);
    defer cl.close();
    try cl.sendRequest(1, "/a");
    // The request outlives the idle timeout three times over and is still
    // answered in full; only then does the quiet connection get its GOAWAY,
    // a whole idle timeout after the answer rather than with it: quiet
    // counts from the stream's completion, not from the request's last byte.
    var ended_ns: ?u64 = null;
    var goaway: ?u32 = null;
    while (try cl.readFrame()) |f| {
        if (f.header.stream_id == 1 and f.header.frame_type == .headers and f.header.hasFlag(h2.Flags.end_stream)) ended_ns = nowNs();
        if (f.header.frame_type == .goaway) {
            const gap_ms = (nowNs() - ended_ns.?) / std.time.ns_per_ms;
            try testing.expect(gap_ms >= 80);
            goaway = std.mem.readInt(u32, f.payload[4..8], .big);
        }
    }
    try testing.expect(ended_ns != null);
    try testing.expectEqual(@as(?u32, @backingInt(h2.ErrorCode.no_error)), goaway);
}

test "advertised max_frame_size must fit the read buffer, or a legal frame stalls forever" {
    // A frame larger than the connection's read buffer can never be assembled:
    // the read loop fills the buffer, `readFrame` returns `need_more`, and
    // compaction has nothing to remove. The connection then sits idle with
    // bytes pending and no way to make progress, a silent hang from a
    // perfectly legal client.
    //
    // The server therefore lowers `local.max_frame_size` to what its read
    // buffer can hold. This test pins the invariant the two settings must
    // satisfy, and the RFC floor that bounds it.
    // The server's own clamp, not a restatement of its arithmetic: deleting
    // the clamp used to leave this test green.
    const read_buffer: usize = 256 * 1024;
    const usable = read_buffer - h2.frame_header_len;
    const advertised = advertisedMaxFrame(read_buffer);

    try testing.expect(advertised <= usable);
    // RFC 9113 §6.5.2 floors SETTINGS_MAX_FRAME_SIZE at 16384.
    try testing.expect(advertised >= 16384);
    try testing.expectEqual(@as(u32, 16384), advertisedMaxFrame(16384 + h2.frame_header_len));

    // The default protocol maximum does *not* fit the default read buffer,
    // which is exactly the mismatch that made this necessary.
    try testing.expect(h2.Settings.default_max_frame > usable);
}

test "simulation in-memory peer splits a preface and flushes one byte at a time" {
    var context: u8 = 0;
    const srv = try Server.init(testing.allocator, .{
        .addr = Address.init(Address.loopback, 0),
        .connections_per_io = 1,
        .streams_per_conn = 1,
        .request_buffer = 2048,
        .response_buffer = 2048,
    }, emptyOkDispatch, &context);
    defer srv.deinit();
    const peer: Memory = .{ .server = srv, .slot = 0 };
    try peer.open();
    try testing.expectError(error.SlotBusy, peer.open());
    try peer.receive(h2.client_preface[0..5]);
    try testing.expect(!peer.connection().h2c.preface_seen);
    try peer.receive(h2.client_preface[5..]);
    const expected = peer.connection().out.len;
    try testing.expect(expected > 1);
    var byte: [1]u8 = undefined;
    for (0..expected) |_| try testing.expectEqual(1, peer.flush(&byte));
    try testing.expectEqual(0, peer.flush(&byte));
    peer.close();
    try peer.open();
    try testing.expect(!peer.connection().h2c.preface_seen);
    peer.close();
}
