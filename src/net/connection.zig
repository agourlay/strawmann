//! What the I/O threads and the workers share: a connection and its
//! buffers, the request handed over and the completion handed back. They name
//! each other, so they live together; the event loop is `server.zig`'s and
//! the worker's side of a request `worker.zig`'s, and both import this.

const std = @import("std");
const linux = std.os.linux;

const h2 = @import("h2.zig");
const grpc = @import("grpc.zig");
const Queue = @import("queue.zig").Queue;
const PendingResponse = @import("response.zig").PendingResponse;

/// A unit of work handed to the worker pool.
pub const Request = struct {
    conn: *Connection,
    stream_idx: usize,
    stream_id: u31,
    path: []const u8,
    body: []const u8,
    /// `nowNs()` when the I/O thread enqueued the request, which is when the
    /// server *received* it. The reported `time` runs from here.
    ///
    /// It used to be stamped at dequeue, so the reported time was execution
    /// only and excluded whatever the request spent in the worker queue. §2
    /// wants `time` "measured honestly at the RPC boundary", and the boundary
    /// is arrival: a saturated worker pool is server-side latency the client
    /// experiences and Qdrant's `time` (a `Instant::now()` taken in the tonic
    /// handler before the request is dispatched) includes its own queueing.
    /// Reporting execution only made a queue-bound run look faster than it
    /// was, on the one number bfb takes on trust.
    started_ns: u64 = 0,
    /// A sub-request of a fanned-out batch (`api/batch.zig` `BatchJob`): the
    /// handler runs one query of the job and returns a detached completion;
    /// the job's last finisher completes the parent stream. Null for an
    /// ordinary request. Opaque here: the server moves work between workers
    /// and knows nothing about what a batch is.
    job: ?*anyopaque = null,
    sub: u32 = 0,
};

/// A finished request, routed back to the owning I/O thread.
pub const Completion = struct {
    conn: *Connection,
    stream_idx: usize,
    stream_id: u31,
    result: union(enum) {
        /// The last batch worker will post a separate completion.
        detached,
        success: struct {
            body: []const u8 = "",
            // Health has no timing, Scroll uses field 3 and other RPCs use 2.
            time_field: ?u4 = 2,
        },
        failure: struct { status: grpc.Status, message: []const u8 },
    },
};

/// The handler a server is constructed with. Runs on a worker thread;
/// `worker` is that thread's index, below `Config.worker_threads`, so a
/// handler can keep per-worker state without a thread-local.
pub const HandlerFn = *const fn (ctx: *anyopaque, worker: usize, req: *const Request, out: *ResponseBuf) Completion;

/// Scratch space a handler writes its response into.
pub const ResponseBuf = struct {
    buf: []u8,
    len: usize = 0,

    pub fn available(self: *const ResponseBuf) []u8 {
        return self.buf[self.len..];
    }

    pub fn commit(self: *ResponseBuf, n: usize) []const u8 {
        // Committing more than was written hands the caller a slice over
        // whatever the previous response left in the buffer, which goes out on
        // the wire as trailing garbage.
        std.debug.assert(self.len + n <= self.buf.len);
        const s = self.buf[self.len..][0..n];
        self.len += n;
        return s;
    }

    pub fn reset(self: *ResponseBuf) void {
        self.len = 0;
    }
};

pub const submit_capacity = 1024;
pub const complete_capacity = 1024;

/// Per-connection state owned by one I/O thread.
pub const Connection = struct {
    fd: linux.fd_t = -1,
    state: enum { free, open, closing } = .free,

    // SAFETY: set when the slot accepts a connection, valid until the slot is freed.
    h2c: h2.Connection = undefined,

    /// Read buffer, compacted as frames are consumed.
    in: []u8 = &.{},
    in_len: usize = 0,

    /// Output frames, flushed once per epoll wakeup (§6.1's writev batching).
    out_backing: []u8 = &.{},
    // SAFETY: set when the slot accepts a connection, valid until the slot is freed.
    out: h2.OutBuf = undefined,
    /// Bytes already written from `out`, for partial-write resumption.
    out_sent: usize = 0,

    /// Per-stream request and response scratch. Indexed by stream slot, so two
    /// concurrent requests on one connection never share a buffer.
    scratch: []StreamScratch = &.{},
    /// The request halves of `scratch`, in the shape `h2.Connection.init` wants.
    stream_bufs: [][]u8 = &.{},

    /// Requests dispatched but not yet completed. The connection cannot be
    /// closed while this is non-zero, or a worker would write into freed
    /// buffers.
    inflight: std.atomic.Value(u32) = .{ .raw = 0 },
    /// Input parsing is suspended because `out` is down to its control-frame
    /// headroom. Every inbound frame may have to be answered (SETTINGS ack,
    /// PING ack, WINDOW_UPDATE top-up), and an answer that could not be
    /// written used to be mapped to a PROTOCOL_ERROR GOAWAY. Instead the
    /// reader stops, EPOLLIN interest is dropped so the kernel holds the
    /// bytes, and `ioMain` resumes parsing once the buffer has been flushed.
    paused: bool = false,
    /// When the peer last sent a byte or a stream of its completed
    /// (`monotonicNs`), or when the slot accepted it. What `idleExpired`
    /// measures quiet from.
    last_active_ns: u64 = 0,
    /// When the slot accepted the connection. The preface timeout counts
    /// from here, not from the last byte: a peer trickling one byte every
    /// few seconds would otherwise hold the slot for as long as it liked.
    accepted_ns: u64 = 0,

    /// Owning I/O thread's completion queue, so a worker knows where to send
    /// the result back.
    // SAFETY: set when the slot accepts a connection, valid until the slot is freed.
    owner: *IoThread = undefined,
};

/// One I/O thread: an epoll set, its connections, and its completion queue.
pub const IoThread = struct {
    index: usize,
    epfd: linux.fd_t = -1,
    listen_fd: linux.fd_t = -1,
    event_fd: linux.fd_t = -1,

    conns: []Connection = &.{},
    completions: Queue(Completion, complete_capacity) = .{},

    // SAFETY: set by the server before the thread starts.
    submit: *Queue(Request, submit_capacity) = undefined,

    /// Counters for the stats line the server prints as it stops.
    stats: Stats = .{},

    pub const Stats = struct {
        accepted: u64 = 0,
        /// Connections turned away because every slot was busy.
        ///
        /// Counted because the refusal is otherwise invisible: the fd is closed
        /// before the HTTP/2 preface, so the client sees a bare transport error
        /// with no status and no message. W4 failed this way for an entire
        /// benchmark run, `-c 8` against 8 slots, where the client's own
        /// health-check channel needed a ninth, and the only symptom was
        /// `Unknown error transport error MetadataMap {}`.
        connections_refused: u64 = 0,
        requests: u64 = 0,
        bytes_in: u64 = 0,
        bytes_out: u64 = 0,
        /// Requests refused because the submit queue was full. A non-zero value
        /// means the worker pool is the bottleneck, which is a finding rather
        /// than an error.
        submit_full: u64 = 0,
        /// Times a reader was paused on a full write buffer (see
        /// `Connection.paused`). Exposed so a slow-reader test can check the
        /// pause path was actually taken rather than assume it.
        pauses: u64 = 0,
    };
};

/// Per-stream scratch, owned by the connection so a completion's `body` stays
/// valid until the response has been written.
///
/// A shared per-connection or per-worker arena would be a use-after-free the
/// moment two requests are in flight on one connection, which is the *normal*
/// case under `-c 1 -p 64`.
pub const StreamScratch = struct {
    request: []u8 = &.{},
    response: []u8 = &.{},
    /// The response being written for this slot, if any. Owned by the I/O
    /// thread from the moment a completion is drained (or an error is decided
    /// on the I/O thread) until the trailers are out.
    resp: PendingResponse = .{},
};

const testing = std.testing;

test "ResponseBuf hands out non-overlapping regions" {
    var backing: [64]u8 = undefined;
    var rb = ResponseBuf{ .buf = &backing };

    const a = rb.available();
    @memcpy(a[0..3], "abc");
    const first = rb.commit(3);
    try testing.expectEqualStrings("abc", first);

    const b = rb.available();
    @memcpy(b[0..2], "de");
    const second = rb.commit(2);
    try testing.expectEqualStrings("de", second);
    // The first slice must still be intact, a handler holds it until the
    // completion is written.
    try testing.expectEqualStrings("abc", first);
    try testing.expectEqual(@as(usize, 5), rb.len);

    rb.reset();
    try testing.expectEqual(@as(usize, 0), rb.len);
}
