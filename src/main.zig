//! strawmann server entry point.
//!
//! §6.3: "One I/O thread per core in the I/O set... Query execution: fixed
//! worker pool, one query per worker... Explicit CPU pinning for every thread,
//! configurable, defaulting to a NUMA-local layout."
//!
//! §7.1 requires the environment be *declared* rather than ambient, so every
//! knob that could change a measurement is a flag with its value printed at
//! startup, and the banner is what a result row records.

const std = @import("std");
const Io = std.Io;
const strawmann = @import("strawmann");
const build_options = @import("build_options");

const net = strawmann.net;
const api = strawmann.api;
const core = strawmann.core;
const dist = strawmann.dist;
const sysinfo = strawmann.sysinfo;

const options = @import("options.zig");
const pinning = @import("pinning.zig");
const parseOptions = options.parseOptions;
const serverDefault = options.serverDefault;
const CpuLayout = pinning.CpuLayout;
const Options = options.Options;

test {
    _ = options;
    _ = pinning;
}

test "the banner's build mode keeps the pre-0.17 names" {
    // `provenance.py` reads `build mode : ReleaseFast` and the report refuses
    // any other spelling, so `build.zig` maps 0.17's `.fast` back by hand.
    const want = switch (@import("builtin").mode) {
        .debug => "Debug",
        .safe => "ReleaseSafe",
        .fast => "ReleaseFast",
        .small => "ReleaseSmall",
    };
    try std.testing.expectEqualStrings(want, build_options.optimize_mode);
}

test "a taken port is explained, not named by its error" {
    try std.testing.expectEqualStrings("another process already listens there", listenFailure(error.AddressInUse));
}

test "the server appends to a log that already holds a line" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const log = try tmp.dir.createFile(io, "log", .{});
    defer log.close(io);
    try log.writeStreamingAll(io, "an earlier line\n");
    var child = try std.process.spawn(io, .{
        .argv = &.{ @import("cli_test_options").server, "--help" },
        .stdout = .{ .file = log },
        .stderr = .{ .file = log },
    });
    try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, try child.wait(io));
    var buf: [8192]u8 = undefined;
    const text = try tmp.dir.readFile(io, "log", &buf);
    try std.testing.expectStringStartsWith(text, "an earlier line\nstrawmann, ");
}

/// What this binary was built as, for `--probe` and the startup banner, which
/// must say the same: `provenance.py` reads either, `--probe` when no server
/// log survives. Two binaries that differ only in the visited set answer
/// identically and cost different amounts of memory traffic, so a row has to
/// name it, exactly as it names the ISA arm and the optimize mode.
fn printBuildFacts(w: *Io.Writer, indent: []const u8, vnni_label: []const u8) !void {
    try w.print("{s}build mode             : {s}\n", .{ indent, build_options.optimize_mode });
    try w.print("{s}isa build              : {s}\n", .{ indent, build_options.isa_build_name });
    try w.print("{s}visited set            : {s}\n", .{ indent, @tagName(build_options.visited_set) });
    try w.print("{s}f32 lanes / accumulators: {d} / {d}\n", .{ indent, dist.native.lanes, dist.native.accumulators });
    // The query path scores through `dist.native` (the kernels compiled for
    // this build's target, `isa build` above); `dispatch.active` is the
    // comptime-selected vtable the micro-benchmarks and `-Dforce-isa` drive.
    // This line used to be labelled as the tier the kernels dispatch to,
    // which no served query consults.
    try w.print("{s}dispatch table         : {s} (bench and --probe; queries use the isa build's kernels)\n", .{ indent, dist.dispatch.active.label() });
    try w.print("{s}{s}: {}\n", .{ indent, vnni_label, dist.dot_i8.u8i8_native.uses_vnni });
}

fn printProbe(w: *Io.Writer, gpa: std.mem.Allocator, bandwidth: bool) !void {
    try printBuildFacts(w, "", "compiled vnni (u8xi8)  ");
    try w.print("cores                  : {d}\n", .{std.Thread.getCpuCount() catch 0});
    if (!bandwidth) {
        try w.print("bandwidth              : not probed (--no-bandwidth-probe)\n", .{});
    } else if (sysinfo.probe(gpa)) |bw| {
        try w.print("bandwidth aggregate    : {d:.1} GB/s ({d} threads)\n", .{ bw.aggregate_gbps, bw.threads });
        try w.print("bandwidth single core  : {d:.1} GB/s ({d:.0}% of bus)\n", .{ bw.single_gbps, bw.singleCoreFraction() * 100 });
        try w.print("sweep 1M x 128 fp32    : {d:.1}/s\n", .{bw.sweepsPerSecond(1_000_000, 128)});
        try w.print("sweep 1M x 1536 fp32   : {d:.2}/s\n", .{bw.sweepsPerSecond(1_000_000, 1536)});
    } else {
        try w.print("bandwidth              : probe failed\n", .{});
    }
    try w.flush();
}

/// The startup banner: §7.1's declared environment, which `provenance.py` and
/// `engines.py` parse out of the server's log. `port` is the bound one, which
/// `--port 0` leaves to the kernel.
fn printBanner(w: *Io.Writer, gpa: std.mem.Allocator, opts: Options, engine: *const api.Engine, layout: ?CpuLayout, port: u16) !void {
    try w.print("strawmann listening on {s}:{d}\n", .{ opts.host, port });
    try w.print("  reports qdrant version : {s}\n", .{build_options.qdrant_version});
    try printBuildFacts(w, "  ", "vnni (u8xi8)           ");
    try w.print("  io threads / workers   : {d} / {d}\n", .{ opts.io_threads, opts.workers });
    try w.print("  streams / connections  : {d} per connection / {d} per io thread\n", .{ opts.streams_per_conn, opts.connections_per_io });
    if (opts.idle_timeout_s == 0) {
        try w.print("  timeouts               : preface {d} ms; idle never\n", .{serverDefault(.preface_timeout_ms)});
    } else {
        try w.print("  timeouts               : preface {d} ms; idle {d} s (--idle-timeout)\n", .{ serverDefault(.preface_timeout_ms), opts.idle_timeout_s });
    }
    if (layout) |l| {
        // Whether the I/O thread has a core to itself is a property of the
        // measurement, not a detail: findings 36 is entirely about the
        // difference, so §7.1's "every knob printed at startup" covers it.
        try w.print("  pinning                : io {any}{s} workers {any}\n", .{
            l.io,
            if (l.io_shares) " (shared with a worker)" else "",
            l.workers,
        });
    } else {
        try w.print("  pinning                : false\n", .{});
    }
    try w.print("  preallocated capacity  : {d} points\n", .{opts.capacity});
    // §6.5: the graph is built in bulk after ingest, on `build_threads`
    // cores; brute force serves only until the first build lands and for
    // `params.exact`. The banner said "brute force (M1)" long after that
    // stopped being true, and a banner that misdescribes the index is exactly
    // the kind of context §7.1 wants stated correctly beside every result.
    // The thread count only where it is used: `buildIndex`'s `.serial` arm
    // calls `buildSerial(n)` and never reads `threads`, so "serial build on 3
    // threads" declares a number that did not act on anything, the same fault
    // `--build-threads 0` is refused for.
    switch (engine.build_mode) {
        .parallel => try w.print("  index                  : HNSW, bulk parallel build on {d} threads (brute force until built and for exact)\n", .{engine.build_threads}),
        .serial => try w.print("  index                  : HNSW, bulk serial build, deterministic, one thread (brute force until built and for exact)\n", .{}),
    }
    if (engine.drain_tail) {
        try w.print("  appends                : linked into the built graph in the background on {d} threads, until {d}% pending asks for a rebuild\n", .{ engine.build_threads, @as(u32, @intFromFloat(core.collection.rebuild_ratio * 100)) });
    } else {
        try w.print("  appends                : pending tail until a rebuild (--no-drain)\n", .{});
    }
    if (engine.build_prefetch) {
        try w.print("  build search prefetch  : neighbours' rows, whole up to {d} bytes, first line past it (--build-prefetch)\n", .{core.collection.Probe.whole_row_bytes});
    } else {
        try w.print("  build search prefetch  : none, each row read as it is scored\n", .{});
    }
    if (engine.batch_fanout) {
        try w.print("  batched search         : spread over the worker queue\n", .{});
    } else {
        try w.print("  batched search         : on the dispatching worker (--no-batch-fanout)\n", .{});
    }
    if (engine.exact_gather) {
        try w.print("  exact scans >= 4 GiB   : gathered across requests, one pass split over their workers\n", .{});
    } else {
        try w.print("  exact scans >= 4 GiB   : one pass per query, at most {d} at once (--no-exact-gather)\n", .{core.collection.exact_scan_cap});
    }
    if (engine.filtered_plan) |p| {
        try w.print("  filtered plan          : forced {s} (--filtered-plan), not the cost model\n", .{@tagName(p)});
    } else {
        try w.print("  filtered plan          : cost model (scan, two-hop or walk per query)\n", .{});
    }
    try w.print("  rescore prefetch       : {s} (--rescore-prefetch)\n", .{@tagName(engine.rescore_prefetch)});
    try w.print("  fp32 row prefetch      : whole up to {d} bytes, first line past it\n", .{core.collection.Probe.whole_row_bytes});

    // §7.2: the hardware baseline belongs next to the result, not in a separate
    // document nobody opens. A qps figure without the bandwidth of the machine
    // that produced it cannot be checked against the §5 cost model.
    if (opts.bandwidth_probe) {
        if (sysinfo.probe(gpa)) |bw| {
            try w.print("  memory bandwidth       : {d:.1} GB/s aggregate ({d} threads) · {d:.1} GB/s single core ({d:.0}% of bus)\n", .{
                bw.aggregate_gbps, bw.threads, bw.single_gbps, bw.singleCoreFraction() * 100,
            });
            // Sweeps, not queries: concurrent queries over one collection walk
            // the same bytes and share cache lines, so one sweep serves several
            // of them. A measured qps above `sweeps x concurrency` is the
            // signal worth chasing, since it means the scan skipped data.
            try w.print("  exhaustive sweep rate  : {d:.0}/s over 1M x 128 fp32, {d:.1}/s over 1M x 1536\n", .{
                bw.sweepsPerSecond(1_000_000, 128), bw.sweepsPerSecond(1_000_000, 1536),
            });
        } else {
            try w.print("  memory bandwidth       : probe failed (allocation)\n", .{});
        }
    } else {
        try w.print("  memory bandwidth       : not probed (--no-bandwidth-probe)\n", .{});
    }
    try w.flush();
}

/// Leave with 2 for a command line already explained on stderr.
fn exitRefused(e: anyerror) noreturn {
    switch (e) {
        error.BadArgument, error.MissingValue => {},
        else => std.log.err("{t}", .{e}),
    }
    std.process.exit(2);
}

/// Why the server cannot listen, for an operator rather than as an error name.
fn listenFailure(e: anyerror) []const u8 {
    return switch (e) {
        error.AddressInUse => "another process already listens there",
        error.AddressUnavailable => "no interface of this host has that address",
        error.AccessDenied => "permission denied (ports below 1024 need privileges)",
        else => @errorName(e),
    };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);

    // Both streaming: a harness sends the two to one log, and a positional
    // write would land on what the other had already written.
    var stdout_buffer: [8192]u8 = undefined;
    var fw: Io.File.Writer = .initStreaming(.stdout(), init.io, &stdout_buffer);
    const w = &fw.interface;

    var stderr_buffer: [1024]u8 = undefined;
    var ew: Io.File.Writer = .initStreaming(.stderr(), init.io, &stderr_buffer);
    const err = &ew.interface;

    const opts = (parseOptions(args, w, err) catch |e| exitRefused(e)) orelse return;
    options.checkDataDir(opts, init.io, err) catch |e| exitRefused(e);
    const gpa = init.gpa;

    var engine = api.Engine.init(gpa);
    defer engine.deinit();
    opts.apply(&engine);

    // One context per worker, so the per-query workspace is never shared
    // (§6.3: "Per-worker preallocated: visited set, candidate heap, result
    // heap, rescore buffer, distance scratch").
    const contexts = try gpa.alloc(api.Context, opts.workers);
    defer gpa.free(contexts);

    // One cleanup, covering however many were built. An `errdefer` for the
    // partial case *plus* a `defer` for the complete one would both fire on any
    // later error return, the defers unwind in reverse and free the same
    // workspaces twice.
    var made: usize = 0;
    defer for (contexts[0..made]) |*c| c.workspace.deinit(gpa);
    for (contexts) |*c| {
        c.* = .{ .engine = &engine, .workspace = try api.Workspace.init(gpa, opts.max_dim) };
        made += 1;
    }

    // `--probe` answers "what is this host, and what can it do?" without
    // binding a port or allocating a collection, so `scripts/doctor.py` can ask
    // the real binary rather than reimplementing the capability checks and
    // drifting from them.
    if (opts.probe_only) return printProbe(w, gpa, opts.bandwidth_probe);

    // The buffers outlive the server: `engine.build_cpus` and the threads'
    // pins point into them.
    var cpu_bufs: pinning.Buffers = .{};
    const cpus: ?pinning.CpuPlan = if (opts.pin) pinning.planCpus(opts, init.io, &cpu_bufs, err) catch |e| exitRefused(e) else null;

    // §6.5 builds on "all cores", which means the set this server was given,
    // not the single core of whichever worker happened to handle the upsert
    // that triggered the build. All of `--cpus`, including the CPUs past
    // `io_threads + workers` that no serving thread is pinned to.
    if (cpus) |c| engine.build_cpus = c.pool;

    var srv = try net.server.Server.init(gpa, .{
        .addr = net.server.Address.parseIp4(opts.host, opts.port).?, // checked by `parseOptions`
        .io_threads = opts.io_threads,
        .worker_threads = opts.workers,
        .streams_per_conn = opts.streams_per_conn,
        .connections_per_io = opts.connections_per_io,
        .idle_timeout_ms = @as(u64, opts.idle_timeout_s) * 1000,
        .pin_io = if (cpus) |c| c.layout.io else null,
        .pin_workers = if (cpus) |c| c.layout.workers else null,
    }, dispatchToWorker, @ptrCast(contexts.ptr));
    defer srv.deinit();
    // §7.1: counters an operator can actually read. `connections_refused > 0`
    // is the difference between "the server is broken" and "raise
    // --connections"; without this the counter exists but nothing surfaces it,
    // which is how a whole benchmark run was lost to an opaque transport error.
    defer {
        const st = srv.totalStats();
        var buf: [512]u8 = undefined;
        const line = std.mem.print(
            &buf,
            "\nstats: accepted={d} connections_refused={d} requests={d} submit_full={d} pauses={d} bytes_in={d} bytes_out={d}\n",
            .{ st.accepted, st.connections_refused, st.requests, st.submit_full, st.pauses, st.bytes_in, st.bytes_out },
        ) catch "";
        // A closing stats line on stdout, after the banner; a failed write
        // has nowhere to go.
        w.print("{s}", .{line}) catch {};
        w.flush() catch |e| std.log.debug("flush stats line: {t}", .{e});
    }

    const port = srv.bind() catch |e| {
        // Before any stats or teardown: nothing has been served.
        err.print("error: cannot listen on {s}:{d}: {s}\n", .{ opts.host, opts.port, listenFailure(e) }) catch |we| std.log.debug("write: {t}", .{we});
        err.flush() catch |we| std.log.debug("flush stderr: {t}", .{we});
        std.process.exit(1);
    };

    try printBanner(w, gpa, opts, &engine, if (cpus) |c| c.layout else null, port);

    // Blocked before `start`, so the server's threads inherit the mask and
    // the signal reaches only the read below. Run until SIGTERM or SIGINT,
    // then stop: the queue drains, each client gets a GOAWAY, and the stats
    // line above is printed on the way out (the harness's `terminate`).
    const signals = try net.server.StopSignals.block();
    defer signals.deinit();

    try srv.start();
    const sig = signals.wait() catch |e| blk: {
        std.log.err("reading the stop signal failed ({t}); stopping", .{e});
        break :blk 0;
    };
    w.print("\nstopping on signal {d}\n", .{sig}) catch {};
    srv.stop();
}

/// Route a request to the worker's own context: `ctx` is `contexts.ptr`,
/// one per worker, and the server says which worker this is.
fn dispatchToWorker(ctx: *anyopaque, worker: usize, req: *const net.server.Request, out: *net.server.ResponseBuf) net.server.Completion {
    const contexts: [*]api.Context = @ptrCast(@alignCast(ctx));
    return api.handle(@ptrCast(&contexts[worker]), req, out);
}
