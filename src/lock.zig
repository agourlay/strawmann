//! A futex-backed mutex, shared by the transport and the storage layers.
//!
//! Zig 0.16 moved `Mutex`/`Condition` under `std.Io`, where every operation
//! takes an `Io` instance. That is the right shape for code built on the async
//! runtime, but this engine owns its own threads and its own event loop, §6.1
//! and §6.3 specify the threading model down to the CPU pinning, so threading
//! an `Io` through the submit and ingest paths would be plumbing with no
//! payoff. Two futex calls are the whole dependency.
//!
//! It lives at the top of the module rather than inside `net/` because both the
//! I/O layer (the submit queue, the collection registry) and the storage layer
//! (ingest) need it, and `core/` importing `net/` would be a layering
//! inversion.

const std = @import("std");
const linux = std.os.linux;

const wait_op: linux.FUTEX_OP = .{ .cmd = .WAIT, .private = true };
const wake_op: linux.FUTEX_OP = .{ .cmd = .WAKE, .private = true };

/// Sleep until `*addr != expect`. Spurious wakeups are possible and every
/// caller re-checks its predicate in a loop.
pub fn futexWait(addr: *const std.atomic.Value(u32), expect: u32) void {
    _ = linux.futex_4arg(&addr.raw, wait_op, expect, null);
}

/// `futexWait`, giving up after `timeout_ns` (relative). The caller re-checks
/// its predicate and its deadline either way.
pub fn futexWaitTimeout(addr: *const std.atomic.Value(u32), expect: u32, timeout_ns: u64) void {
    const ts: linux.timespec = .{
        .sec = @intCast(timeout_ns / std.time.ns_per_s),
        .nsec = @intCast(timeout_ns % std.time.ns_per_s),
    };
    _ = linux.futex_4arg(&addr.raw, wait_op, expect, &ts);
}

pub fn futexWake(addr: *const std.atomic.Value(u32), n: u32) void {
    _ = linux.futex_3arg(&addr.raw, wake_op, n);
}

/// "Wake every waiter" for `FUTEX_WAKE`.
///
/// **`maxInt(u32)` is wrong here and the mistake is invisible in review.** The
/// kernel reads the count field as a signed `int`, so 0xffffffff arrives as
/// `-1` and wakes one waiter (or none) instead of all. `INT_MAX` is the
/// conventional value and the only portable spelling of "all".
///
/// Found by `strace` on a hung shutdown: `FUTEX_WAKE_PRIVATE, 4294967295`
/// returned 1 with two workers parked, so the queue's `close` released one
/// worker and `Thread.join` blocked forever on the other. Every RPC had already
/// completed correctly, which is why no functional test caught it.
pub const wake_all: u32 = std.math.maxInt(i32);

/// Three-state futex mutex: unlocked / locked / locked-with-waiters.
///
/// The third state is what keeps the uncontended path free of syscalls: an
/// unlock only issues `FUTEX_WAKE` when it knows someone is parked.
pub const Mutex = struct {
    state: std.atomic.Value(u32) = .init(unlocked),

    const unlocked: u32 = 0;
    const locked: u32 = 1;
    const contended: u32 = 2;

    pub fn contendedForTest(self: *const Mutex) bool {
        return self.state.load(.acquire) == contended;
    }

    pub fn lock(self: *Mutex) void {
        if (self.state.cmpxchgWeak(unlocked, locked, .acquire, .monotonic) == null) return;
        while (self.state.swap(contended, .acquire) != unlocked) {
            futexWait(&self.state, contended);
        }
    }

    /// Take the lock if nobody holds it.
    pub fn tryLock(self: *Mutex) bool {
        return self.state.cmpxchgStrong(unlocked, locked, .acquire, .monotonic) == null;
    }

    pub fn unlock(self: *Mutex) void {
        if (self.state.swap(unlocked, .release) == contended) {
            futexWake(&self.state, 1);
        }
    }
};

/// Readers-writer lock, over an index's postings. `std.Io.RwLock` needs an `Io`
/// instance this server does not carry, so this is the project's futex mutex
/// plus a reader count: a reader takes the mutex for one increment, a writer
/// holds it and waits for the count to drain. A reader can be long (a text
/// search, a walk over every payload block), so the writer sleeps on the
/// count's futex rather than spinning, with `waiting` set in it so the last
/// reader out knows to wake it; without a writer no reader pays a syscall.
pub const RwLock = struct {
    mutex: Mutex = .{},
    /// The readers inside, and `waiting` while a writer sleeps on them.
    readers: std.atomic.Value(u32) = .init(0),

    const waiting: u32 = 1 << 31;

    pub fn lockShared(self: *RwLock) void {
        self.mutex.lock();
        _ = self.readers.fetchAdd(1, .acquire);
        self.mutex.unlock();
    }

    pub fn unlockShared(self: *RwLock) void {
        if (self.readers.fetchSub(1, .release) == waiting | 1) futexWake(&self.readers, 1);
    }

    pub fn lock(self: *RwLock) void {
        self.mutex.lock();
        // No reader can come in while the mutex is held, so the count only
        // falls, and once it is zero nothing else writes it.
        var n = self.readers.load(.acquire);
        while (n & ~waiting != 0) {
            if (n & waiting == 0) {
                n = self.readers.cmpxchgWeak(n, n | waiting, .acquire, .acquire) orelse n | waiting;
                continue;
            }
            futexWait(&self.readers, n);
            n = self.readers.load(.acquire);
        }
        if (n != 0) self.readers.store(0, .monotonic);
    }

    pub fn unlock(self: *RwLock) void {
        self.mutex.unlock();
    }
};

const testing = std.testing;

test "mutex serialises concurrent increments" {
    // Non-vacuous: the same loop without the mutex loses updates reliably at
    // this thread count and iteration count.
    const T = struct {
        m: Mutex = .{},
        counter: u64 = 0,

        fn bump(self: *@This(), n: usize) void {
            for (0..n) |_| {
                self.m.lock();
                self.counter += 1;
                self.m.unlock();
            }
        }
    };
    var t = T{};
    const threads = 4;
    const per = 20_000;
    var handles: [threads]std.Thread = undefined;
    for (&handles) |*h| h.* = try std.Thread.spawn(.{}, T.bump, .{ &t, per });
    for (handles) |h| h.join();
    try testing.expectEqual(@as(u64, threads * per), t.counter);
}

test "wake_all is INT_MAX, not maxInt(u32)" {
    // The kernel reads the count as a signed int; 0xffffffff arrives as -1.
    try testing.expectEqual(@as(u32, 0x7fffffff), wake_all);
    try testing.expect(wake_all != std.math.maxInt(u32));
}

test "a writer sleeps until the last reader leaves, and wakes when it does" {
    var l: RwLock = .{};
    l.lockShared();
    l.lockShared();
    var acquired: std.atomic.Value(bool) = .init(false);
    const Writer = struct {
        fn run(lk: *RwLock, done: *std.atomic.Value(bool)) void {
            lk.lock();
            done.store(true, .release);
            lk.unlock();
        }
    };
    const t = try std.Thread.spawn(.{}, Writer.run, .{ &l, &acquired });
    // The writer announces that it sleeps on the count.
    while (l.readers.load(.acquire) & RwLock.waiting == 0) std.Thread.yield() catch {};
    l.unlockShared();
    try testing.expect(!acquired.load(.acquire));
    l.unlockShared();
    t.join();
    try testing.expect(acquired.load(.acquire));
    try testing.expectEqual(@as(u32, 0), l.readers.load(.acquire));
    l.lockShared();
    l.unlockShared();
}
