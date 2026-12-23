//! Which CPUs `--pin` gives to which thread.

const std = @import("std");
const Io = std.Io;
const strawmann = @import("strawmann");

const options = @import("options.zig");
const Options = options.Options;
const refuse = options.refuse;

/// What a `CpuPlan`'s slices point into.
pub const Buffers = struct {
    // SAFETY: `planCpus` hands out only the part it wrote.
    allowed: [strawmann.threads.max_cpus]usize = undefined,
    // SAFETY: as above.
    online: [strawmann.threads.max_cpus]usize = undefined,
    // SAFETY: as above.
    listed: [strawmann.threads.max_cpus]usize = undefined,
};

/// The CPUs the server was given, and who gets which.
pub const CpuPlan = struct { pool: []const usize, layout: CpuLayout };

/// §6.3 / §7.1: pinning is explicit and declared. Workers take the low
/// CPUs of the pool, one each; I/O threads take the spare ones.
///
/// The budget is the *workers*. I/O threads take spare cores when there are
/// any and otherwise share a worker's, which is a change from requiring one
/// core per thread and is worth a paragraph.
///
/// Requiring `io + workers` cores meant that on an eight-core set the server
/// ran seven workers, and findings 36 measured what that costs: the I/O
/// thread uses about 14% of a core and was holding a whole one, so search
/// ran on seven cores while Qdrant multiplexed its threads across eight. On
/// dbpedia-openai-100K at d=1536, where throughput is very nearly linear in
/// core count, that is the whole of W4's 0.96x.
///
/// Refusing to oversubscribe was still the right instinct: two *busy*
/// threads on one core is exactly the jitter §6.3's pinning exists to
/// remove. The distinction this draws is between a busy thread and an idle
/// one. Workers still get a core each and are still refused if they cannot;
/// the I/O thread, which is measurably not busy, doubles up.
pub fn planCpus(opts: Options, io: Io, bufs: *Buffers, w: *Io.Writer) !CpuPlan {
    const pool = try cpuPool(opts, strawmann.threads.allowedCpus(&bufs.allowed), onlineCpus(io, &bufs.online), &bufs.listed, w);
    // Workers first, one core each. I/O threads take whatever is left over,
    // and wrap onto the workers' cores when nothing is: with `--workers 8
    // --io-threads 1` on eight cores the I/O thread shares the first worker's,
    // which costs that worker its 14% and buys the other seven a full core.
    return .{ .pool = pool, .layout = cpuLayout(pool, opts.workers, opts.io_threads) };
}

/// The CPUs this host has online, or null when the kernel does not say.
fn onlineCpus(io: Io, out: []usize) ?[]const usize {
    var buf: [4096]u8 = undefined;
    const text = Io.Dir.cwd().readFile(io, "/sys/devices/system/cpu/online", &buf) catch return null;
    const n = parseCpuList(std.mem.trim(u8, text, "\n"), out) catch return null;
    return out[0..n];
}

/// The CPUs `--pin` may use: every one `--cpus` lists, or, without it, as many
/// of `allowed` (the process's own affinity) as there are threads. A worker
/// without a CPU of its own is refused, since pinning it to a CPU the host
/// lacks leaves it unpinned under a banner that says otherwise. A listed CPU
/// may be outside `allowed`: an isolated one is.
fn cpuPool(opts: Options, allowed: []const usize, online: ?[]const usize, out: []usize, w: *Io.Writer) ![]const usize {
    const spec = opts.cpus orelse {
        if (allowed.len < opts.workers) {
            try refuse(w, "error: --pin gives each worker a CPU, but this process may run on {d} and --workers is {d}\n", .{ allowed.len, opts.workers });
        }
        return allowed[0..@min(allowed.len, opts.io_threads +| opts.workers)];
    };
    const n = parseCpuList(spec, out) catch {
        try refuse(w, "error: --cpus must be a list like 4-11 or 0,2,4-6, of at most {d} CPUs, got '{s}'\n", .{ out.len, spec });
    };
    for (out[0..n], 0..) |cpu, i| {
        if (cpu >= strawmann.threads.max_cpus) {
            try refuse(w, "error: --cpus names CPU {d}, past the last one a thread can be pinned to ({d})\n", .{ cpu, strawmann.threads.max_cpus - 1 });
        }
        if (std.mem.indexOfScalar(usize, out[0..i], cpu) != null) {
            try refuse(w, "error: --cpus names CPU {d} twice\n", .{cpu});
        }
        if (online) |have| if (std.mem.indexOfScalar(usize, have, cpu) == null) {
            try refuse(w, "error: --cpus names CPU {d}, which this host does not have online\n", .{cpu});
        };
    }
    if (n < opts.workers) {
        try refuse(w, "error: --cpus lists {d} cpu(s) but --workers {d} needs one each\n", .{ n, opts.workers });
    }
    return out[0..n];
}

test "cpuPool keeps all of --cpus, and names no CPU the process may not use" {
    var msg: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&msg);
    var out: [16]usize = undefined;
    const allowed = [_]usize{ 0, 2, 3 };
    const online = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };

    // More CPUs than threads: the build runs on the rest too.
    const listed = try cpuPool(.{ .pin = true, .workers = 2, .cpus = "4-11" }, &allowed, &online, &out, &w);
    try std.testing.expectEqualSlices(usize, &.{ 4, 5, 6, 7, 8, 9, 10, 11 }, listed);
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 2, .cpus = "4" }, &allowed, &online, &out, &w));
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 2, .cpus = "0-16" }, &allowed, &online, &out, &w));
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 1, .cpus = "5000" }, &allowed, &online, &out, &w));
    // A CPU twice is one CPU for two threads; one the host lacks pins nothing.
    for ([_][]const u8{ "3,3", "0-3,2-5", "11,12" }) |cpus| {
        try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 2, .cpus = cpus }, &allowed, &online, &out, &w));
    }
    // Nobody knows which are online: the list stands.
    try std.testing.expectEqualSlices(usize, &.{ 11, 12 }, try cpuPool(.{ .pin = true, .workers = 2, .cpus = "11,12" }, &allowed, null, &out, &w));

    // Without a list: the affinity mask, one per thread, and the I/O thread
    // shares a worker's CPU when none is spare.
    try std.testing.expectEqualSlices(usize, &.{ 0, 2 }, try cpuPool(.{ .pin = true, .workers = 1 }, &allowed, &online, &out, &w));
    const full = try cpuPool(.{ .pin = true, .workers = 3 }, &allowed, &online, &out, &w);
    try std.testing.expectEqualSlices(usize, &allowed, full);
    try std.testing.expect(cpuLayout(full, 3, 1).io_shares);
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 4 }, &allowed, &online, &out, &w));
}

pub const CpuLayout = struct { workers: []const usize, io: []const usize, io_shares: bool };

/// Splits `cpus` (at least `workers` long) between the threads: a CPU per
/// worker first, then the spare CPUs to the I/O threads, or the workers' when
/// too few are spare. With fewer CPUs than I/O threads, `io` is shorter than
/// `io_threads`, and `ioMain` leaves the threads past its end unpinned.
fn cpuLayout(cpus: []const usize, workers: usize, io_threads: usize) CpuLayout {
    const spare = cpus.len - workers;
    if (spare >= io_threads) return .{
        .workers = cpus[0..workers],
        .io = cpus[workers..][0..io_threads],
        .io_shares = false,
    };
    return .{
        .workers = cpus[0..workers],
        .io = cpus[0..@min(io_threads, cpus.len)],
        .io_shares = true,
    };
}

test "cpuLayout gives I/O threads the spare CPUs, else the workers', never past the list" {
    const cpus = [_]usize{ 4, 5, 6 };
    const spare = cpuLayout(&cpus, 2, 1);
    try std.testing.expectEqualSlices(usize, &.{ 4, 5 }, spare.workers);
    try std.testing.expectEqualSlices(usize, &.{6}, spare.io);
    try std.testing.expect(!spare.io_shares);

    const shared = cpuLayout(&cpus, 3, 2);
    try std.testing.expectEqualSlices(usize, &.{ 4, 5 }, shared.io);
    try std.testing.expect(shared.io_shares);

    // `--cpus 4-5 --workers 1 --io-threads 4`: only the two listed CPUs.
    const short = cpuLayout(cpus[0..2], 1, 4);
    try std.testing.expectEqualSlices(usize, &.{ 4, 5 }, short.io);
    try std.testing.expect(short.io_shares);
}

/// Parse a Linux-style CPU list (`4-11`, `0,2,4-6`) into `out`.
///
/// Returns how many CPUs were written; a list `out` cannot hold is an error,
/// since dropping its tail would leave CPUs the operator named unused. The same spelling `isolcpus` and
/// `taskset -c` use, so the server can be given the very string the kernel
/// cmdline was given rather than a translation of it.
fn parseCpuList(spec: []const u8, out: []usize) !usize {
    var n: usize = 0;
    var parts = std.mem.splitScalar(u8, spec, ',');
    while (parts.next()) |part| {
        const p = std.mem.trim(u8, part, " ");
        if (p.len == 0) continue;
        if (std.mem.indexOfScalar(u8, p, '-')) |dash| {
            const lo = try std.fmt.parseInt(usize, p[0..dash], 10);
            const hi = try std.fmt.parseInt(usize, p[dash + 1 ..], 10);
            if (hi < lo) return error.BadRange;
            var c = lo;
            while (c <= hi) : (c += 1) {
                if (n == out.len) return error.TooManyCpus;
                out[n] = c;
                n += 1;
            }
        } else {
            if (n == out.len) return error.TooManyCpus;
            out[n] = try std.fmt.parseInt(usize, p, 10);
            n += 1;
        }
    }
    return n;
}

test "parseCpuList understands the spelling isolcpus uses" {
    var buf: [16]usize = undefined;

    try std.testing.expectEqual(@as(usize, 8), try parseCpuList("4-11", &buf));
    try std.testing.expectEqual(@as(usize, 4), buf[0]);
    try std.testing.expectEqual(@as(usize, 11), buf[7]);

    try std.testing.expectEqual(@as(usize, 5), try parseCpuList("0,2,4-6", &buf));
    try std.testing.expectEqualSlices(usize, &.{ 0, 2, 4, 5, 6 }, buf[0..5]);

    var small: [3]usize = undefined;
    try std.testing.expectError(error.TooManyCpus, parseCpuList("4-11", &small));

    try std.testing.expectError(error.BadRange, parseCpuList("11-4", &buf));
    try std.testing.expectError(error.InvalidCharacter, parseCpuList("a-b", &buf));
}

test "onlineCpus lists the CPU this test runs on" {
    var buf: [strawmann.threads.max_cpus]usize = undefined;
    var allowed: [strawmann.threads.max_cpus]usize = undefined;
    const online = onlineCpus(std.testing.io, &buf) orelse return error.SkipZigTest;
    for (strawmann.threads.allowedCpus(&allowed)) |cpu| {
        try std.testing.expect(std.mem.indexOfScalar(usize, online, cpu) != null);
    }
}
