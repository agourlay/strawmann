const std = @import("std");

const lock = @import("../lock.zig");

const Mutex = lock.Mutex;
const Futex = struct {
    const wait = lock.futexWait;
    const wake = lock.futexWake;
};
const wake_all = lock.wake_all;

/// Bounded MPSC queue.
///
/// Fixed capacity, no allocation. §6.3 forbids allocation on the query path,
/// not locking; the queue is touched twice per request against thousands of
/// distance evaluations, so contention here should not be measurable, and
/// `perf c2c` (§7.3) is how that assumption gets checked rather than assumed. A
/// lock-free ring is the thing to write if it ever shows up in a profile.
pub fn Queue(comptime T: type, comptime capacity: usize) type {
    return struct {
        const Self = @This();
        const simulated = @import("../sysinfo.zig").simulation;

        // SAFETY: only slots between `head` and `tail` are read, each written first.
        items: [capacity]T = undefined,
        head: usize = 0,
        tail: usize = 0,
        count: usize = 0,
        // A simulated worker pool can exercise saturation with two clients.
        simulation_limit: if (simulated) usize else void = if (simulated) capacity else {},

        mutex: Mutex = .{},
        /// Bumped on every push and on close. Consumers park on this value, so
        /// a signal can never be lost between the predicate check and the wait.
        seq: std.atomic.Value(u32) = .init(0),
        closed: std.atomic.Value(bool) = .init(false),

        pub fn limit(self: *const Self) usize {
            return if (simulated) self.simulation_limit else capacity;
        }

        /// Fails when full or closed. `closed` is checked under the mutex
        /// and set under it in `close`, so a push can never land after the
        /// consumers have seen the queue closed and drained: an item pushed
        /// before `close` is visible to `pop`, one after is refused.
        pub fn push(self: *Self, item: T) bool {
            self.mutex.lock();
            if (self.count == self.limit() or self.closed.load(.acquire)) {
                self.mutex.unlock();
                return false;
            }
            self.items[self.tail] = item;
            self.tail = (self.tail + 1) % capacity;
            self.count += 1;
            self.mutex.unlock();

            _ = self.seq.fetchAdd(1, .release);
            Futex.wake(&self.seq, 1);
            return true;
        }

        /// Blocking pop. Returns null once closed and drained.
        pub fn pop(self: *Self) ?T {
            while (true) {
                // Read the sequence *before* checking the queue. If a push
                // lands between the check and the wait, the sequence will have
                // moved and the wait returns immediately instead of sleeping
                // through the item that was just added.
                const observed = self.seq.load(.acquire);

                self.mutex.lock();
                if (self.count > 0) {
                    const item = self.items[self.head];
                    self.head = (self.head + 1) % capacity;
                    self.count -= 1;
                    self.mutex.unlock();
                    return item;
                }
                // Empty and closed must be one observation. A push followed
                // by close between two observations would strand the item.
                const done = self.closed.load(.acquire);
                self.mutex.unlock();
                if (done) return null;
                Futex.wait(&self.seq, observed);
            }
        }

        /// Non-blocking pop, for draining the completion queue on an eventfd
        /// wakeup without ever parking the I/O thread.
        pub fn tryPop(self: *Self) ?T {
            self.mutex.lock();
            defer self.mutex.unlock();
            if (self.count == 0) return null;
            const item = self.items[self.head];
            self.head = (self.head + 1) % capacity;
            self.count -= 1;
            return item;
        }

        pub fn close(self: *Self) void {
            self.mutex.lock();
            self.closed.store(true, .release);
            self.mutex.unlock();
            _ = self.seq.fetchAdd(1, .release);
            // Wake every parked worker, not one: shutdown must release all of
            // them, and each will observe `closed` and return null.
            Futex.wake(&self.seq, wake_all);
        }

        pub fn isClosed(self: *const Self) bool {
            return self.closed.load(.acquire);
        }
    };
}

test "close drains accepted work and refuses later pushes" {
    var q: Queue(u32, 2) = .{};
    try std.testing.expect(q.push(42));
    q.close();
    // Refused, so `dispatch` answers the request instead of stranding it in
    // a queue no worker will drain again.
    try std.testing.expect(!q.push(43));
    try std.testing.expect(q.isClosed());
    try std.testing.expectEqual(@as(?u32, 42), q.pop());
    try std.testing.expect(q.pop() == null);
}
