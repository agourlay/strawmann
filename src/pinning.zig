//! Which CPUs `--pin` gives to which thread.

const std = @import("std");
const Io = std.Io;
const strawmann = @import("strawmann");

const options = @import("options.zig");
const Options = options.Options;
const refuse = options.refuse;

/// The CPUs `--pin` may use: every one `--cpus` lists, or, without it, as many
/// of `allowed` (the process's own affinity) as there are threads. A worker
/// without a CPU of its own is refused, since pinning it to a CPU the host
/// lacks leaves it unpinned under a banner that says otherwise.
pub fn cpuPool(opts: Options, allowed: []const usize, out: []usize, w: *Io.Writer) ![]const usize {
    const spec = opts.cpus orelse {
        if (allowed.len < opts.workers) {
            try refuse(w, "error: --pin gives each worker a CPU, but this process may run on {d} and --workers is {d}\n", .{ allowed.len, opts.workers });
        }
        return allowed[0..@min(allowed.len, opts.io_threads +| opts.workers)];
    };
    const n = parseCpuList(spec, out) catch {
        try refuse(w, "error: --cpus must be a list like 4-11 or 0,2,4-6, of at most {d} CPUs, got '{s}'\n", .{ out.len, spec });
    };
    for (out[0..n]) |cpu| if (cpu >= strawmann.threads.max_cpus) {
        try refuse(w, "error: --cpus names CPU {d}, past the last one a thread can be pinned to ({d})\n", .{ cpu, strawmann.threads.max_cpus - 1 });
    };
    if (n < opts.workers) {
        try refuse(w, "error: --cpus lists {d} cpu(s) but --workers {d} needs one each\n", .{ n, opts.workers });
    }
    return out[0..n];
}

test "cpuPool keeps all of --cpus, and names no CPU the process may not use" {
    var msg: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&msg);
    var out: [16]usize = undefined;
    const allowed = [_]usize{ 0, 2, 3 };

    // More CPUs than threads: the build runs on the rest too.
    const listed = try cpuPool(.{ .pin = true, .workers = 2, .cpus = "4-11" }, &allowed, &out, &w);
    try std.testing.expectEqualSlices(usize, &.{ 4, 5, 6, 7, 8, 9, 10, 11 }, listed);
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 2, .cpus = "4" }, &allowed, &out, &w));
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 2, .cpus = "0-16" }, &allowed, &out, &w));
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 1, .cpus = "5000" }, &allowed, &out, &w));

    // Without a list: the affinity mask, one per thread, and the I/O thread
    // shares a worker's CPU when none is spare.
    try std.testing.expectEqualSlices(usize, &.{ 0, 2 }, try cpuPool(.{ .pin = true, .workers = 1 }, &allowed, &out, &w));
    const full = try cpuPool(.{ .pin = true, .workers = 3 }, &allowed, &out, &w);
    try std.testing.expectEqualSlices(usize, &allowed, full);
    try std.testing.expect(cpuLayout(full, 3, 1).io_shares);
    try std.testing.expectError(error.BadArgument, cpuPool(.{ .pin = true, .workers = 4 }, &allowed, &out, &w));
}

pub const CpuLayout = struct { workers: []const usize, io: []const usize, io_shares: bool };

/// Splits `cpus` (at least `workers` long) between the threads: a CPU per
/// worker first, then the spare CPUs to the I/O threads, or the workers' when
/// too few are spare. With fewer CPUs than I/O threads, `io` is shorter than
/// `io_threads`, and `ioMain` leaves the threads past its end unpinned.
pub fn cpuLayout(cpus: []const usize, workers: usize, io_threads: usize) CpuLayout {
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

/// Parse a Linux-style CPU list — `4-11`, `0,2,4-6` — into `out`.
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
