const std = @import("std");
const linux = std.os.linux;
const sys = @import("sockets.zig").sys;

/// SIGTERM and SIGINT, read as data rather than handled: `block` masks them
/// on the calling thread, so every thread it spawns afterwards inherits the
/// mask and none of them is interrupted, and `wait` reads the next one from a
/// signalfd. The caller then stops the server from an ordinary thread, which
/// is what `Server.stop` (it joins threads) needs and a handler cannot give.
pub const StopSignals = struct {
    fd: linux.fd_t,
    old: linux.sigset_t,

    fn set() linux.sigset_t {
        var s = linux.sigemptyset();
        linux.sigaddset(&s, .TERM);
        linux.sigaddset(&s, .INT);
        return s;
    }

    pub fn block() sys.SysError!StopSignals {
        const s = set();
        // SAFETY: written by the sigprocmask call below before any read.
        var old: linux.sigset_t = undefined;
        _ = try sys.check(linux.sigprocmask(linux.SIG.BLOCK, &s, &old));
        errdefer _ = linux.sigprocmask(linux.SIG.SETMASK, &old, null);
        const fd: linux.fd_t = @intCast(try sys.check(linux.signalfd(-1, &s, linux.SFD.CLOEXEC)));
        return .{ .fd = fd, .old = old };
    }

    /// The next stop signal's number, blocking until one arrives.
    pub fn wait(self: StopSignals) sys.SysError!u32 {
        // SAFETY: read only after a read that filled it returned success.
        var info: linux.signalfd_siginfo = undefined;
        while (true) {
            const rc = linux.read(self.fd, @ptrCast(&info), @sizeOf(linux.signalfd_siginfo));
            switch (linux.errno(rc)) {
                .SUCCESS => return info.signo,
                .INTR => continue,
                else => return sys.SysError.SyscallFailed,
            }
        }
    }

    /// Closes the fd and restores the mask `block` found.
    pub fn deinit(self: StopSignals) void {
        sys.close(self.fd);
        _ = linux.sigprocmask(linux.SIG.SETMASK, &self.old, null);
    }
};

test "a stop signal is read, not delivered" {
    const signals = try StopSignals.block();
    defer signals.deinit();
    // To this thread only: blocked, it stays pending until the read takes it.
    _ = linux.tgkill(linux.getpid(), linux.gettid(), .TERM);
    try std.testing.expectEqual(@as(u32, @backingInt(linux.SIG.TERM)), try signals.wait());
}
