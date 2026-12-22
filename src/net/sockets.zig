const std = @import("std");
const linux = std.os.linux;
/// Thin, checked wrappers over the raw syscalls.
///
/// Zig 0.16 moved the socket API out of `std.posix` and into the `Io`
/// abstraction. This server implements its own event loop by design (§6.1,
/// §6.3), so it talks to the kernel directly rather than adopting a runtime it
/// then has to work around. Each wrapper turns the raw `usize` return into a
/// Zig error, which is the only thing the std layer was providing here.
pub const sys = struct {
    pub const SysError = error{SyscallFailed};

    pub fn check(rc: usize) SysError!usize {
        return switch (linux.errno(rc)) {
            .SUCCESS => rc,
            else => SysError.SyscallFailed,
        };
    }

    pub fn socket(domain: u32, sock_type: u32, protocol: u32) SysError!linux.fd_t {
        return @intCast(try check(linux.socket(domain, sock_type, protocol)));
    }

    /// The refusals an operator can act on, told apart from the rest.
    pub const BindError = SysError || error{ AddressInUse, AddressUnavailable, AccessDenied };

    pub fn bind(fd: linux.fd_t, addr: *const linux.sockaddr, len: linux.socklen_t) BindError!void {
        return switch (linux.errno(linux.bind(fd, addr, len))) {
            .SUCCESS => {},
            .ADDRINUSE => error.AddressInUse,
            .ADDRNOTAVAIL => error.AddressUnavailable,
            .ACCES => error.AccessDenied,
            else => error.SyscallFailed,
        };
    }

    pub fn listen(fd: linux.fd_t, backlog: u32) SysError!void {
        _ = try check(linux.listen(fd, backlog));
    }

    pub fn accept4(fd: linux.fd_t, flags: u32) SysError!?linux.fd_t {
        const rc = linux.accept4(fd, null, null, flags);
        return switch (linux.errno(rc)) {
            .SUCCESS => @as(linux.fd_t, @intCast(rc)),
            // Another I/O thread won the race, or the backlog drained.
            .AGAIN, .CONNABORTED, .INTR => null,
            else => SysError.SyscallFailed,
        };
    }

    pub fn setsockoptInt(fd: linux.fd_t, level: i32, optname: u32, value: c_int) SysError!void {
        var v = value;
        _ = try check(linux.setsockopt(fd, level, optname, @ptrCast(&v), @sizeOf(c_int)));
    }

    pub fn getsockname(fd: linux.fd_t, addr: *linux.sockaddr, len: *linux.socklen_t) SysError!void {
        _ = try check(linux.getsockname(fd, addr, len));
    }

    pub fn close(fd: linux.fd_t) void {
        _ = linux.close(fd);
    }

    pub fn epollCreate() SysError!linux.fd_t {
        return @intCast(try check(linux.epoll_create1(linux.EPOLL.CLOEXEC)));
    }

    pub fn epollAdd(epfd: linux.fd_t, fd: linux.fd_t, events: u32, data: u64) SysError!void {
        var ev: linux.epoll_event = .{ .events = events, .data = .{ .u64 = data } };
        _ = try check(linux.epoll_ctl(epfd, linux.EPOLL.CTL_ADD, fd, &ev));
    }

    pub fn epollMod(epfd: linux.fd_t, fd: linux.fd_t, events: u32, data: u64) SysError!void {
        var ev: linux.epoll_event = .{ .events = events, .data = .{ .u64 = data } };
        _ = try check(linux.epoll_ctl(epfd, linux.EPOLL.CTL_MOD, fd, &ev));
    }

    pub fn epollDel(epfd: linux.fd_t, fd: linux.fd_t) void {
        _ = linux.epoll_ctl(epfd, linux.EPOLL.CTL_DEL, fd, null);
    }

    pub fn epollWait(epfd: linux.fd_t, events: []linux.epoll_event, timeout_ms: i32) usize {
        const rc = linux.epoll_wait(epfd, events.ptr, @intCast(events.len), timeout_ms);
        return switch (linux.errno(rc)) {
            .SUCCESS => rc,
            else => 0,
        };
    }

    pub fn eventfd(initval: u32, flags: u32) SysError!linux.fd_t {
        return @intCast(try check(linux.eventfd(initval, flags)));
    }

    /// Read, returning null on EAGAIN and 0 on clean EOF.
    pub fn read(fd: linux.fd_t, buf: []u8) SysError!?usize {
        const rc = linux.read(fd, buf.ptr, buf.len);
        return switch (linux.errno(rc)) {
            .SUCCESS => rc,
            .AGAIN, .INTR => null,
            else => SysError.SyscallFailed,
        };
    }

    /// Write, returning null on EAGAIN (the socket buffer is full).
    pub fn write(fd: linux.fd_t, buf: []const u8) SysError!?usize {
        const rc = linux.write(fd, buf.ptr, buf.len);
        return switch (linux.errno(rc)) {
            .SUCCESS => rc,
            .AGAIN, .INTR => null,
            else => SysError.SyscallFailed,
        };
    }
};

/// An IPv4 bind address.
///
/// Built here rather than taken from `std.Io.net`, whose address types are
/// shaped around the async runtime this server deliberately does not use. The
/// listener needs a `sockaddr_in` and nothing more.
pub const Address = struct {
    /// Host byte order.
    ip: u32,
    port: u16,

    pub const loopback: u32 = 0x7f000001;
    pub const any: u32 = 0;

    pub fn init(ip: u32, port: u16) Address {
        return .{ .ip = ip, .port = port };
    }

    /// Parse dotted-quad IPv4. Returns null on anything else, the server binds
    /// what an operator configured, and a silently-wrong bind address is worse
    /// than a startup failure.
    pub fn parseIp4(text: []const u8, port: u16) ?Address {
        var octets: [4]u8 = undefined;
        var it = std.mem.splitScalar(u8, text, '.');
        for (&octets) |*o| {
            const part = it.next() orelse return null;
            o.* = std.fmt.parseInt(u8, part, 10) catch return null;
        }
        if (it.next() != null) return null;
        return .{
            .ip = (@as(u32, octets[0]) << 24) | (@as(u32, octets[1]) << 16) |
                (@as(u32, octets[2]) << 8) | octets[3],
            .port = port,
        };
    }

    pub fn sockaddrIn(self: Address) linux.sockaddr.in {
        return .{
            .family = linux.AF.INET,
            .port = std.mem.nativeToBig(u16, self.port),
            .addr = std.mem.nativeToBig(u32, self.ip),
            .zero = @splat(0),
        };
    }
};

/// Bind a listening socket with SO_REUSEPORT.
///
/// §6.3: "One I/O thread per core in the I/O set, `SO_REUSEPORT` for
/// connection-level distribution." Each I/O thread binds its *own* socket to
/// the same port; the kernel hashes incoming connections across them, which
/// avoids the thundering herd and the shared accept lock a single shared
/// listener would need.
pub fn listenReusePort(addr: Address) !linux.fd_t {
    const fd = try sys.socket(
        linux.AF.INET,
        linux.SOCK.STREAM | linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC,
        linux.IPPROTO.TCP,
    );
    errdefer sys.close(fd);

    try sys.setsockoptInt(fd, linux.SOL.SOCKET, linux.SO.REUSEADDR, 1);
    try sys.setsockoptInt(fd, linux.SOL.SOCKET, linux.SO.REUSEPORT, 1);

    const sa = addr.sockaddrIn();
    try sys.bind(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in));
    try sys.listen(fd, 512);
    return fd;
}

/// Fail when something already listens on `addr`.
///
/// `listenReusePort` cannot tell: a second server of the same user also sets
/// SO_REUSEPORT, so its bind succeeds and the kernel gives it a share of the
/// first one's connections. A socket without the option is refused, and
/// SO_REUSEADDR keeps a stopped server's TIME_WAIT connections from counting.
pub fn requireFreePort(addr: Address) !void {
    const fd = try sys.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
    defer sys.close(fd);
    try sys.setsockoptInt(fd, linux.SOL.SOCKET, linux.SO.REUSEADDR, 1);
    const sa = addr.sockaddrIn();
    try sys.bind(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in));
}

/// The port a listening socket actually bound, for tests and for logging when
/// port 0 was requested.
pub fn boundPort(fd: linux.fd_t) !u16 {
    // SAFETY: getsockname writes it before it is read.
    var sa: linux.sockaddr.in = undefined;
    var len: linux.socklen_t = @sizeOf(linux.sockaddr.in);
    try sys.getsockname(fd, @ptrCast(&sa), &len);
    return std.mem.bigToNative(u16, sa.port);
}

/// Disable Nagle.
///
/// gRPC responses are small and latency-sensitive, and a request/response
/// pattern with Nagle on interacts badly with delayed ACK: the response sits in
/// the send buffer waiting for more data that will never come until the client
/// sends the next request. That shows up as a bimodal latency distribution with
/// a ~40 ms mode, which would wreck the p99 numbers §7.4 asks for.
pub fn setNoDelay(fd: linux.fd_t) void {
    // TCP_NODELAY == 1. Fails only on a socket that is not TCP, which an
    // accepted connection always is.
    sys.setsockoptInt(fd, linux.IPPROTO.TCP, 1, 1) catch |e| std.log.debug("TCP_NODELAY: {t}", .{e});
}
