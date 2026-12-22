//! Thread placement: CPU affinity and the build's lowered priority. A leaf,
//! so the server's threads, the engine's build and drain threads and the
//! microbenchmarks all pin the same way without importing the server.

const std = @import("std");
const linux = std.os.linux;

/// Pin the calling thread to `cpu`.
///
/// §6.3: "Explicit CPU pinning for every thread, configurable, defaulting to a
/// NUMA-local layout." §7.1 additionally requires `isolcpus`/`nohz_full` for
/// server cores, which is a host-level setting `bench/setup.sh` verifies.
pub fn pinToCpu(cpu: usize) void {
    pinToCpus(&.{cpu});
}

/// Pin the calling thread to a *set* of cpus.
///
/// The single-cpu form is right for an I/O thread or a worker, each of which
/// owns one core. It is wrong for anything that then spawns its own pool:
/// `std.Thread.spawn` children inherit the parent's affinity mask, so a bulk
/// index build started from a worker pinned to cpu 10 put all
/// `build_threads` of its workers on cpu 10 as well. Measured:
/// eight build threads, `Cpus_allowed_list: 10` on every one of them, the
/// whole process using 100% of a single core while the banner advertised
/// "bulk parallel build on 8 threads". The build still finished; it took
/// roughly eight times as long, which is how it came to blow through the
/// harness's row timeout and read as a hang.
pub fn pinToCpus(cpus: []const usize) void {
    if (cpus.len == 0) return;
    const set = cpuSet(cpus);
    // Affinity may legitimately be denied in a container; a benchmark run
    // that cannot pin is a §7.1 environment failure to report, not a crash.
    // The report is the harness's: `provenance.affinity` reads every thread's
    // mask back from `/proc`, so a refused pin shows on the row.
    linux.sched_setaffinity(0, &set) catch |e| std.log.debug("pin to CPUs: {t}", .{e});
}

/// The affinity mask of `cpus`, those past the mask's end left out.
pub fn cpuSet(cpus: []const usize) linux.cpu_set_t {
    var set: linux.cpu_set_t = std.mem.zeroes(linux.cpu_set_t);
    const bits_per_elem = @bitSizeOf(@TypeOf(set[0]));
    for (cpus) |cpu| {
        const idx = cpu / bits_per_elem;
        const bit = cpu % bits_per_elem;
        if (idx >= set.len) continue;
        set[idx] |= @as(@TypeOf(set[0]), 1) << @intCast(bit);
    }
    return set;
}

/// The most CPUs an affinity mask can name.
pub const max_cpus = @bitSizeOf(linux.cpu_set_t);

/// The CPUs the calling thread may run on, ascending: neither every CPU of
/// the host (a container, `taskset`, `isolcpus`) nor always 0 to n. Empty
/// when the kernel does not say.
pub fn allowedCpus(out: *[max_cpus]usize) []const usize {
    var set: linux.cpu_set_t = std.mem.zeroes(linux.cpu_set_t);
    if (linux.errno(linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &set)) != .SUCCESS) return out[0..0];
    const bits_per_elem = @bitSizeOf(@TypeOf(set[0]));
    var n: usize = 0;
    for (0..max_cpus) |cpu| {
        if ((set[cpu / bits_per_elem] >> @intCast(cpu % bits_per_elem)) & 1 == 0) continue;
        out[n] = cpu;
        n += 1;
    }
    return out[0..n];
}

test "allowedCpus reads back the mask a thread was pinned to" {
    const Probe = struct {
        buf: [max_cpus]usize = undefined,
        got: []const usize = &.{},
        fn run(self: *@This(), cpu: usize) void {
            pinToCpu(cpu);
            self.got = allowedCpus(&self.buf);
        }
    };
    var buf: [max_cpus]usize = undefined;
    const all = allowedCpus(&buf);
    try std.testing.expect(all.len > 0);
    const last = all[all.len - 1];
    var probe: Probe = .{};
    const t = try std.Thread.spawn(.{}, Probe.run, .{ &probe, last });
    t.join();
    try std.testing.expectEqualSlices(usize, &.{last}, probe.got);
}

/// The nice value an index build runs at: Qdrant's, 9. Its
/// `linux_low_thread_priority` (applied to every HNSW build thread in
/// `hnsw/build.rs`) asks thread-priority 3.1.1 for `Crossplatform(25)`, which
/// maps to `(39 * (1 - 25/99)) as i8 - 20 = 9`; Qdrant's own comment says 10.
pub const build_nice: i32 = 9;

/// Lower the calling thread to `build_nice`. On Linux a nice value belongs to
/// a thread and threads inherit their creator's, so calling this before the
/// build pool spawns covers the whole pool. Search then preempts the build
/// rather than splitting the cores with it: on 0925's W11 the eight build
/// threads ran at the search workers' weight on the same eight CPUs, and the
/// search spent 1,568 s waiting in the run queue. Soft-fails, as Qdrant's
/// does: a build at normal priority is slower search, not a wrong answer.
pub fn lowerThreadPriority() void {
    const PRIO_PROCESS = 0;
    const tid: usize = @intCast(linux.gettid());
    _ = linux.syscall3(.setpriority, PRIO_PROCESS, tid, @as(usize, @bitCast(@as(isize, build_nice))));
}

/// The calling thread's nice value, from `getpriority`, which returns
/// `20 - nice` so that success is never negative.
pub fn threadNice() i32 {
    const PRIO_PROCESS = 0;
    const tid: usize = @intCast(linux.gettid());
    const r = linux.syscall2(.getpriority, PRIO_PROCESS, tid);
    return 20 - @as(i32, @intCast(r));
}

test "a lowered thread and the threads it spawns run at the build nice value" {
    const Probe = struct {
        child_nice: i32 = 0,
        own_nice: i32 = 0,
        fn child(self: *@This()) void {
            self.child_nice = threadNice();
        }
        fn run(self: *@This()) void {
            lowerThreadPriority();
            self.own_nice = threadNice();
            const t = std.Thread.spawn(.{}, child, .{self}) catch return;
            t.join();
        }
    };
    const before = threadNice();
    var probe: Probe = .{};
    const t = try std.Thread.spawn(.{}, Probe.run, .{&probe});
    t.join();
    try std.testing.expectEqual(build_nice, probe.own_nice);
    try std.testing.expectEqual(build_nice, probe.child_nice);
    // Per thread: the one that spawned the build is untouched.
    try std.testing.expectEqual(before, threadNice());
}

test "pinToCpu does not fault on a plausible cpu index" {
    // Behavioural check only: affinity may legitimately be denied in a
    // container, and this must not be fatal there. On a thread of its own:
    // pinning the runner left every later test, and the threads they spawn,
    // on CPU 0.
    const t = try std.Thread.spawn(.{}, pinToCpu, .{0});
    t.join();
}
