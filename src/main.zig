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

/// Every command-line flag, as one closed set.
///
/// This was eleven chained `std.mem.eql` comparisons. A switch over an enum is
/// exhaustive, so adding a member without handling it is a compile error rather
/// than a flag that parses and does nothing.
const Flag = enum {
    help,
    pin,
    no_huge_pages,
    no_bandwidth_probe,
    probe,
    host,
    port,
    io_threads,
    workers,
    capacity,
    max_dim,
    streams,
    connections,
    idle_timeout,
    data_dir,
    default_placement,
    cpus,
    build_threads,
    build_mode,
    no_drain,
    no_batch_fanout,
    no_exact_gather,
    build_prefetch,
    filtered_plan,
    rescore_prefetch,

    /// The text each flag is spelled with.
    ///
    /// A `switch` rather than a table beside the enum, for the same reason the
    /// dispatch below is a switch: a table is a second list of the same
    /// members, and a member missing from it compiles into a flag nobody can
    /// ever pass. The switch makes that a compile error.
    fn text(self: Flag) []const u8 {
        return switch (self) {
            .help => "--help",
            .pin => "--pin",
            .no_huge_pages => "--no-huge-pages",
            .no_bandwidth_probe => "--no-bandwidth-probe",
            .probe => "--probe",
            .host => "--host",
            .port => "--port",
            .io_threads => "--io-threads",
            .workers => "--workers",
            .capacity => "--capacity",
            .max_dim => "--max-dim",
            .streams => "--streams",
            .connections => "--connections",
            .idle_timeout => "--idle-timeout",
            .data_dir => "--data-dir",
            .default_placement => "--default-placement",
            .cpus => "--cpus",
            .build_threads => "--build-threads",
            .build_mode => "--build-mode",
            .no_drain => "--no-drain",
            .no_batch_fanout => "--no-batch-fanout",
            .no_exact_gather => "--no-exact-gather",
            .build_prefetch => "--build-prefetch",
            .filtered_plan => "--filtered-plan",
            .rescore_prefetch => "--rescore-prefetch",
        };
    }

    fn parse(arg: []const u8) ?Flag {
        inline for (comptime std.enums.values(Flag)) |f| {
            if (std.mem.eql(u8, arg, comptime f.text())) return f;
        }
        return null;
    }
};

test "every flag is reachable from the command line and documented" {
    // Three lists used to say the same thing: the enum, a `specs` table and
    // the `--help` text. Only the first two are now tied together by the
    // compiler, so the help text is checked here instead.
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try usage(&w);
    const help = w.buffered();

    inline for (comptime std.enums.values(Flag)) |f| {
        try std.testing.expectEqual(f, Flag.parse(f.text()).?);
        if (std.mem.indexOf(u8, help, f.text()) == null) {
            std.debug.print("flag {s} is missing from --help\n", .{f.text()});
            return error.FlagNotDocumented;
        }
    }
}

/// The largest `--max-dim` the server accepts.
///
/// The integer kernels accumulate in 32 bits without saturation, so past
/// `dist.dot_i8.max_safe_dim` (33025, `EuclidU8`'s bound) an extreme pair of
/// u8 vectors wraps and the score is silently wrong. The f32 kernels and the
/// heaps carry no such bound, so this is the only one enforced here.
pub const max_dim_limit: usize = dist.dot_i8.max_safe_dim;

/// `--filtered-plan`'s values: `auto`, the cost model, and each plan it can
/// be forced to, which `plan` maps onto the engine's.
const PlanFlag = blk: {
    const plans = std.enums.values(api.FilteredPlan);
    var names: [plans.len + 1][]const u8 = undefined;
    var values: [plans.len + 1]u8 = undefined;
    names[0] = "auto";
    values[0] = 0;
    for (plans, 1..) |p, i| {
        names[i] = @tagName(p);
        values[i] = i;
    }
    break :blk @Enum(u8, .exhaustive, &names, &values);
};

fn planOf(f: PlanFlag) ?api.FilteredPlan {
    if (f == .auto) return null;
    return std.meta.stringToEnum(api.FilteredPlan, @tagName(f)).?;
}

test "--filtered-plan parses auto as the model and refuses an unknown plan" {
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expectEqual(@as(?api.FilteredPlan, null), planOf(try parseEnum(PlanFlag, .filtered_plan, "auto", &w)));
    try std.testing.expectEqual(@as(?api.FilteredPlan, .scan), planOf(try parseEnum(PlanFlag, .filtered_plan, "scan", &w)));
    try std.testing.expectEqual(@as(?api.FilteredPlan, .two_hop), planOf(try parseEnum(PlanFlag, .filtered_plan, "two_hop", &w)));
    try std.testing.expectEqual(@as(?api.FilteredPlan, .walk), planOf(try parseEnum(PlanFlag, .filtered_plan, "walk", &w)));
    try std.testing.expectError(error.BadArgument, parseEnum(PlanFlag, .filtered_plan, "two-hop", &w));
    try std.testing.expectEqualStrings("error: --filtered-plan must be one of auto, scan, two_hop, walk, got 'two-hop'\n", w.buffered());
    // The default is the model: a run that names nothing measures what every
    // run so far measured.
    try std.testing.expectEqual(@as(?api.FilteredPlan, null), (Options{}).filtered_plan);
}

fn validateMaxDim(n: usize) error{ MaxDimTooLarge, ZeroDimension }!void {
    if (n == 0) return error.ZeroDimension;
    if (n > max_dim_limit) return error.MaxDimTooLarge;
}

test "--max-dim refuses a value the integer kernels could overflow at" {
    try std.testing.expectError(error.ZeroDimension, validateMaxDim(0));
    try validateMaxDim(1);
    try validateMaxDim(4096);
    try validateMaxDim(max_dim_limit);
    try std.testing.expectError(error.MaxDimTooLarge, validateMaxDim(max_dim_limit + 1));
    try std.testing.expectError(error.MaxDimTooLarge, validateMaxDim(65536));
    // The default is inside the bound, or the server would refuse to start.
    try validateMaxDim((Options{}).max_dim);
    // And the bound is the kernels' own, not a number written down here.
    try std.testing.expectEqual(dist.dot_i8.max_safe_dim, max_dim_limit);
    // The --help text states the same number.
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try usage(&w);
    var num: [16]u8 = undefined;
    const spelled = try std.mem.print(&num, "at most {d}", .{max_dim_limit});
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), spelled) != null);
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

/// Say why the command line cannot be served, on `w`, and fail with the error
/// `main` turns into exit code 2 without a stack trace.
fn refuse(w: *Io.Writer, comptime fmt: []const u8, args: anytype) (Io.Writer.Error || error{BadArgument}) {
    try w.print(fmt, args);
    try w.flush();
    return error.BadArgument;
}

/// A flag's value, or an error naming the flag when there is none.
fn flagValue(flag: Flag, value: ?[]const u8, w: *Io.Writer) ![]const u8 {
    return value orelse {
        try w.print("error: {s} needs a value\n", .{flag.text()});
        try w.flush();
        return error.MissingValue;
    };
}

/// A flag's numeric value, or an error naming the flag and what it was
/// given, rather than a bare `InvalidCharacter` trace naming neither.
fn parse(comptime T: type, flag: Flag, value: ?[]const u8, w: *Io.Writer) !T {
    const v = try flagValue(flag, value, w);
    return std.fmt.parseInt(T, v, 10) catch {
        return refuse(w, "error: {s} expects a whole number from 0 to {d}, got '{s}'\n", .{ flag.text(), std.math.maxInt(T), v });
    };
}

/// `E`'s member names, comma separated, for a refusal to list.
fn enumChoices(comptime E: type) []const u8 {
    comptime {
        var s: []const u8 = "";
        for (std.enums.values(E), 0..) |v, i| s = s ++ (if (i == 0) "" else ", ") ++ @tagName(v);
        return s;
    }
}

/// An enum flag's value, or an error naming the flag, the choices and what
/// it was given.
fn parseEnum(comptime E: type, flag: Flag, value: ?[]const u8, w: *Io.Writer) !E {
    const v = try flagValue(flag, value, w);
    return std.meta.stringToEnum(E, v) orelse {
        return refuse(w, "error: {s} must be one of {s}, got '{s}'\n", .{ flag.text(), comptime enumChoices(E), v });
    };
}

test "a bad enum value names its flag and the choices" {
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expectEqual(core.collection.BuildMode.serial, try parseEnum(core.collection.BuildMode, .build_mode, "serial", &w));
    try std.testing.expectError(error.BadArgument, parseEnum(core.storage.Placement, .default_placement, "disk", &w));
    try std.testing.expectEqualStrings("error: --default-placement must be one of pinned, cached, cold, got 'disk'\n", w.buffered());
}

test "a bad or missing numeric value names its flag" {
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expectEqual(@as(u16, 6334), try parse(u16, .port, "6334", &w));
    try std.testing.expectError(error.BadArgument, parse(u16, .port, "70000", &w));
    try std.testing.expectEqualStrings("error: --port expects a whole number from 0 to 65535, got '70000'\n", w.buffered());
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.MissingValue, parse(usize, .workers, null, &w));
    try std.testing.expectEqualStrings("error: --workers needs a value\n", w.buffered());
}

/// A `net.Config` field's default. `Config` needs an address, so it cannot be
/// instantiated just to read one off.
fn serverDefault(comptime field: std.meta.FieldEnum(net.Config)) usize {
    return fieldDefault(net.Config, @tagName(field));
}

/// An `api.Engine` field's default, for the same reason `serverDefault` exists:
/// the CLI's default must be the engine's, not a second copy of it that can
/// drift (`--connections` said 8 while the server said 16, and the server won
/// every run).
fn engineDefault(comptime field: std.meta.FieldEnum(api.Engine)) @FieldType(api.Engine, @tagName(field)) {
    return fieldDefault(api.Engine, @tagName(field));
}

/// The declared default of `T.name`, a compile error if it has none.
fn fieldDefault(comptime T: type, comptime name: []const u8) @FieldType(T, name) {
    const info = @typeInfo(T).@"struct";
    const i = std.meta.fieldIndex(T, name).?;
    return info.field_attrs[i].defaultValue(info.field_types[i]).?;
}

const Options = struct {
    host: []const u8 = "127.0.0.1",
    /// bfb's default `--uri http://localhost:6334`.
    port: u16 = 6334,
    io_threads: usize = 1,
    workers: usize = 8,
    /// §3: "Capacity is preallocated: the collection is created with a max
    /// point count derived from the first upsert rate or a config knob."
    capacity: usize = engineDefault(.default_capacity),
    max_dim: usize = engineDefault(.max_dim),
    /// Where a `cached` or `cold` collection's arena file goes. Without it,
    /// those placements are refused rather than silently served from pinned
    /// memory (`collections.createCollection`).
    data_dir: ?[]const u8 = null,
    /// What a collection that states no placement gets. §5.5's default is
    /// `pinned`; Qdrant's is `cached`, so this is the knob that lets one run
    /// put both engines in the same one.
    default_placement: core.storage.Placement = .pinned,
    /// The CPUs `--pin` may use, as a list like `4-11` or `0,2,4-6`.
    ///
    /// Without it, pinning takes the first `io_threads + workers` CPUs the
    /// process may use, which assumes
    /// every core is the same core. On a heterogeneous part it is not: the
    /// development host is 4 Zen5 cores at 5.16 GHz sharing 16 MiB of L3 and 8
    /// Zen5c cores at 3.29 GHz sharing 8 MiB, so `--pin --workers 8` put three
    /// workers on the fast CCX and five on the slow one, with different cache
    /// behind each. Same query, 57% difference in clock, depending on which
    /// worker picked it up.
    ///
    /// It is also what makes `isolcpus` usable: isolating cores 4-11 and then
    /// pinning to 0-8 puts most of the server on the cores that were *not*
    /// isolated, which is worse than not pinning at all.
    cpus: ?[]const u8 = null,
    streams_per_conn: usize = serverDefault(.streams_per_conn),
    /// The server's own default, not a number restated here: the CLI said 8
    /// while the server said 16, and the reason 16 was chosen (bfb `-c 8`
    /// plus its handshake connection refused the ninth) was defeated by the
    /// binary every run actually starts.
    connections_per_io: usize = serverDefault(.connections_per_io),
    /// Seconds a connection with nothing open may stay quiet before it is
    /// closed (`net.Config.idle_timeout_ms`); 0 keeps it open, as Qdrant does.
    idle_timeout_s: u32 = @intCast(serverDefault(.idle_timeout_ms) / 1000),
    /// Threads the bulk build runs on, and which of §8.7's options it uses.
    ///
    /// Both were fields on `api.Engine` that nothing outside a unit test ever
    /// assigned, so every real run built on 8 threads in `parallel` and there
    /// was no way to ask for anything else. §8.7 picks (b) "as the default
    /// with (c) available", and (c) — `buildSerial`, tested bit-reproducible —
    /// was not available: `spec.md` says so plainly ("not selectable at
    /// runtime, so conformance runs against the parallel build") while two
    /// comments in the tree said the opposite. These are what make it
    /// selectable, and §7.1's rule that a knob which can change a measurement
    /// is a flag with its value in the banner is why they are flags.
    ///
    /// The defaults are the previous hard-coded values, so a run that names
    /// neither measures what every run so far measured.
    build_threads: usize = engineDefault(.build_threads),
    build_mode: core.collection.BuildMode = engineDefault(.build_mode),
    drain_tail: bool = engineDefault(.drain_tail),
    batch_fanout: bool = engineDefault(.batch_fanout),
    exact_gather: bool = engineDefault(.exact_gather),
    build_prefetch: bool = engineDefault(.build_prefetch),
    filtered_plan: ?api.FilteredPlan = engineDefault(.filtered_plan),
    rescore_prefetch: core.quantized_search.RescorePrefetch = engineDefault(.rescore_prefetch),
    pin: bool = false,
    /// §5.5. Declared, never ambient, §7.1's rule, so a result row can state
    /// which arm produced it.
    huge_pages: bool = true,
    bandwidth_probe: bool = true,
    probe_only: bool = false,
};

fn usage(w: *Io.Writer) !void {
    const d: Options = .{};
    try w.print(
        \\strawmann, a Qdrant-wire-compatible vector search engine
        \\
        \\  --host <ip>          bind address           (default {s})
        \\  --port <n>           bind port              (default {d})
        \\  --io-threads <n>     I/O threads            (default {d}, at least 1)
        \\  --workers <n>        query workers          (default {d}, at least 1)
        \\  --capacity <n>       preallocated points    (default {d}, at least 1)
        \\  --max-dim <n>        largest accepted dim   (default {d}, at most {d}, minimum 1)
        \\  --streams <n>        streams per connection (default {d}, at most {d})
        \\  --connections <n>    connections per io thr (default {d}, at least 1)
        \\  --idle-timeout <s>   close a connection quiet this long with no
        \\                       stream open (default {d}, 0 never closes)
        \\  --data-dir <path>    where cached/cold arenas are mapped from
        \\  --default-placement  pinned|cached|cold for collections that ask for
        \\                       none (default {s}; qdrant's default is cached)
        \\  --build-threads <n>  threads the bulk build uses
        \\                       (default {d}, at least 1)
        \\  --build-mode         serial|parallel graph build (§8.7; default {s}.
        \\                       serial is deterministic and slow)
        \\  --no-drain           leave appends to a built graph in the pending tail
        \\                       until a rebuild, instead of linking them in the
        \\                       background (the A/B arm for the drainer)
        \\  --no-batch-fanout    run each QueryBatch on its dispatching worker
        \\                       instead of spreading it over the queue
        \\                       (the A/B arm for batched search)
        \\  --no-exact-gather    give every exact query on a collection of 4 GiB
        \\                       or more its own pass, instead of sharing one
        \\                       across requests (the A/B arm, findings 10)
        \\  --build-prefetch     prefetch neighbours' rows in the build's and the
        \\                       drainer's search, as queries do (same graph;
        \\                       an A/B arm, findings 8)
        \\  --filtered-plan      auto|scan|two_hop|walk for a counted filter
        \\                       (default auto, the cost model; the others are
        \\                       calibration arms)
        \\  --rescore-prefetch   off|first|whole: how quantized search asks
        \\                       for the fp32 rows it rescores (default {s};
        \\                       the others are A/B arms)
        \\  --pin                pin threads to cores   (§6.3, §7.1)
        \\  --cpus <list>        which cpus --pin may use, e.g. 4-11 or 0,2,4-6
        \\                       (default the process's own, lowest first;
        \\                       name them on a heterogeneous part)
        \\  --no-huge-pages      disable 2 MiB arena pages (§5.5 A/B arm)
        \\  --no-bandwidth-probe skip the startup memory-bandwidth measurement
        \\  --probe              report host capability and exit, binding no port
        \\  --help
        \\
    , .{
        d.host,               d.port,                 d.io_threads,
        d.workers,            d.capacity,             d.max_dim,
        max_dim_limit,        d.streams_per_conn,     max_streams_limit,
        d.connections_per_io, d.idle_timeout_s,       @tagName(d.default_placement),
        d.build_threads,      @tagName(d.build_mode), @tagName(d.rescore_prefetch),
    });
}

test "--help states the defaults the server runs with, in aligned columns" {
    const d: Options = .{};
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try usage(&w);
    const help = w.buffered();
    var num: [64]u8 = undefined;
    for ([_][]const u8{
        try std.fmt.bufPrint(num[0..32], "(default {d}, at least 1)", .{d.capacity}),
        try std.fmt.bufPrint(num[32..], "(default {d}, at most", .{d.max_dim}),
    }) |want| try std.testing.expect(std.mem.indexOf(u8, help, want) != null);
    try std.testing.expectEqual(api.Engine.init(std.testing.allocator).default_capacity, d.capacity);
    try std.testing.expectEqual(api.Engine.init(std.testing.allocator).max_dim, d.max_dim);
    // Every flag's description starts in the same column, 23.
    var lines = std.mem.splitScalar(u8, help, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "  --") or line.len <= 23) continue;
        try std.testing.expect(line[22] == ' ' and line[23] != ' ');
    }
}

test "the CLI's connection default is the server's" {
    // Both are read from `net.Config`, so this pins the derivation rather
    // than a number, and the --help text prints the same value.
    try std.testing.expectEqual(serverDefault(.connections_per_io), (Options{}).connections_per_io);
    try std.testing.expectEqual(serverDefault(.streams_per_conn), (Options{}).streams_per_conn);
    // The number the server comment argues for: bfb `-c 8` plus a handshake.
    try std.testing.expect((Options{}).connections_per_io >= 9);
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try usage(&w);
    var num: [64]u8 = undefined;
    const spelled = try std.mem.print(&num, "connections per io thr (default {d}, at least 1)", .{serverDefault(.connections_per_io)});
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), spelled) != null);
}

/// The most `--streams` can usefully be: the h2 layer's stream pool is
/// `net.h2.max_streams` wide and any buffers past it are allocated for
/// streams that can never be opened.
pub const max_streams_limit: usize = net.h2.max_streams;

/// The three thread and stream counts a value of zero (or, for streams, an
/// excess) turns into a hang rather than an error: no I/O thread means
/// nothing to `join`, no worker means every request queues forever.
fn validateCounts(io_threads: usize, workers: usize, streams: usize, build_threads: usize, capacity: usize, connections: usize) error{ NoIoThreads, NoWorkers, TooManyStreams, NoBuildThreads, NoCapacity, NoConnections }!void {
    if (io_threads == 0) return error.NoIoThreads;
    if (workers == 0) return error.NoWorkers;
    if (streams == 0 or streams > max_streams_limit) return error.TooManyStreams;
    // No slot to accept into: every client is closed before its preface.
    if (connections == 0) return error.NoConnections;
    // Not because zero hangs — `extendParallel` clamps with `@max(1, threads)`
    // and builds on one. That clamp is the reason to refuse it here: §7.1
    // wants the banner to be what a result row records, and `build_threads=0`
    // printed beside a build that ran on one thread is a declared value that
    // did not happen.
    if (build_threads == 0) return error.NoBuildThreads;
    // A collection with room for no point: every upsert would be refused.
    if (capacity == 0) return error.NoCapacity;
}

test "--io-threads, --workers, --streams and --connections refuse the values that hang or overflow" {
    const d: Options = .{};
    try validateCounts(d.io_threads, d.workers, d.streams_per_conn, d.build_threads, d.capacity, d.connections_per_io);
    try validateCounts(1, 1, 1, 1, 1, 1);
    try validateCounts(1, 1, max_streams_limit, 1, 1, 1);
    try std.testing.expectError(error.NoIoThreads, validateCounts(0, 8, 32, 8, 1, 1));
    try std.testing.expectError(error.NoWorkers, validateCounts(1, 0, 32, 8, 1, 1));
    try std.testing.expectError(error.TooManyStreams, validateCounts(1, 8, 0, 8, 1, 1));
    try std.testing.expectError(error.TooManyStreams, validateCounts(1, 8, max_streams_limit + 1, 8, 1, 1));
    try std.testing.expectError(error.TooManyStreams, validateCounts(1, 8, 4096, 8, 1, 1));
    try std.testing.expectError(error.NoBuildThreads, validateCounts(1, 8, 32, 0, 1, 1));
    try std.testing.expectError(error.NoCapacity, validateCounts(1, 8, 32, 8, 0, 1));
    try std.testing.expectError(error.NoConnections, validateCounts(1, 8, 32, 8, 1, 0));
    // The --help text states the same bound.
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try usage(&w);
    var num: [32]u8 = undefined;
    const spelled = try std.mem.print(&num, "at most {d})", .{max_streams_limit});
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), spelled) != null);
}

/// The options `args` ask for, or null when `--help`, written to `out`, was
/// all they asked. A refusal is explained on `w`.
fn parseOptions(args: []const [:0]const u8, out: *Io.Writer, w: *Io.Writer) !?Options {
    var opts: Options = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const next = struct {
            fn get(argv: []const [:0]const u8, idx: *usize) ?[]const u8 {
                if (idx.* + 1 >= argv.len) return null;
                idx.* += 1;
                return argv[idx.*];
            }
        }.get;

        const flag = Flag.parse(a) orelse {
            return refuse(w, "error: unknown argument '{s}' (--help lists them)\n", .{a});
        };

        switch (flag) {
            .help => {
                try usage(out);
                try out.flush();
                return null;
            },
            .pin => opts.pin = true,
            .no_huge_pages => opts.huge_pages = false,
            .no_drain => opts.drain_tail = false,
            .no_batch_fanout => opts.batch_fanout = false,
            .no_exact_gather => opts.exact_gather = false,
            .build_prefetch => opts.build_prefetch = true,
            .no_bandwidth_probe => opts.bandwidth_probe = false,
            .probe => opts.probe_only = true,
            .host => opts.host = try flagValue(.host, next(args, &i), w),
            .port => opts.port = try parse(u16, .port, next(args, &i), w),
            .io_threads => opts.io_threads = try parse(usize, .io_threads, next(args, &i), w),
            .workers => opts.workers = try parse(usize, .workers, next(args, &i), w),
            .capacity => opts.capacity = try parse(usize, .capacity, next(args, &i), w),
            .max_dim => {
                opts.max_dim = try parse(usize, .max_dim, next(args, &i), w);
                validateMaxDim(opts.max_dim) catch {
                    return refuse(w, "error: --max-dim must be between 1 and {d}, got {d}\n", .{ max_dim_limit, opts.max_dim });
                };
            },
            .streams => opts.streams_per_conn = try parse(usize, .streams, next(args, &i), w),
            .connections => opts.connections_per_io = try parse(usize, .connections, next(args, &i), w),
            .idle_timeout => opts.idle_timeout_s = try parse(u32, .idle_timeout, next(args, &i), w),
            .data_dir => opts.data_dir = try flagValue(.data_dir, next(args, &i), w),
            .cpus => opts.cpus = try flagValue(.cpus, next(args, &i), w),
            .default_placement => opts.default_placement = try parseEnum(core.storage.Placement, .default_placement, next(args, &i), w),
            .build_threads => opts.build_threads = try parse(usize, .build_threads, next(args, &i), w),
            .filtered_plan => opts.filtered_plan = planOf(try parseEnum(PlanFlag, .filtered_plan, next(args, &i), w)),
            .rescore_prefetch => opts.rescore_prefetch = try parseEnum(core.quantized_search.RescorePrefetch, .rescore_prefetch, next(args, &i), w),
            .build_mode => opts.build_mode = try parseEnum(core.collection.BuildMode, .build_mode, next(args, &i), w),
        }
    }

    validateCounts(opts.io_threads, opts.workers, opts.streams_per_conn, opts.build_threads, opts.capacity, opts.connections_per_io) catch |e| {
        switch (e) {
            error.NoIoThreads => try w.print("error: --io-threads must be at least 1\n", .{}),
            error.NoWorkers => try w.print("error: --workers must be at least 1, or no request is ever served\n", .{}),
            error.TooManyStreams => try w.print("error: --streams must be between 1 and {d}, the h2 stream pool size\n", .{max_streams_limit}),
            error.NoBuildThreads => try w.print("error: --build-threads must be at least 1; the build clamps to 1 anyway and the banner would name a thread count that did not run\n", .{}),
            error.NoCapacity => try w.print("error: --capacity must be at least 1, or every upsert is refused\n", .{}),
            error.NoConnections => try w.print("error: --connections must be at least 1, or every client is closed before its preface\n", .{}),
        }
        try w.flush();
        return error.BadArgument;
    };

    if (opts.default_placement.isMapped() and opts.data_dir == null) {
        return refuse(w, "error: --default-placement {s} needs --data-dir <path>\n", .{opts.default_placement.name()});
    }
    if (net.server.Address.parseIp4(opts.host, opts.port) == null) {
        return refuse(w, "error: --host must be a dotted-quad IPv4 address, got '{s}'\n", .{opts.host});
    }
    if (opts.cpus != null and !opts.pin) {
        return refuse(w, "error: --cpus names the CPUs --pin may use; pass --pin with it\n", .{});
    }

    return opts;
}

test "a command line that cannot be served is refused while parsing, naming the flag" {
    const Case = struct { args: []const [:0]const u8, says: []const u8 };
    for ([_]Case{
        .{ .args = &.{ "strawmann", "--host", "localhost" }, .says = "error: --host must be a dotted-quad IPv4 address, got 'localhost'\n" },
        .{ .args = &.{ "strawmann", "--default-placement", "cold" }, .says = "error: --default-placement cold needs --data-dir <path>\n" },
        .{ .args = &.{ "strawmann", "--bogus" }, .says = "error: unknown argument '--bogus' (--help lists them)\n" },
    }) |c| {
        var out_buf: [16]u8 = undefined;
        var out = std.Io.Writer.fixed(&out_buf);
        var buf: [256]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        try std.testing.expectError(error.BadArgument, parseOptions(c.args, &out, &w));
        try std.testing.expectEqualStrings(c.says, w.buffered());
        try std.testing.expectEqual(@as(usize, 0), out.buffered().len);
    }
}

test "a taken port is explained, not named by its error" {
    try std.testing.expectEqualStrings("another process already listens there", listenFailure(error.AddressInUse));
}

test "--cpus without --pin is refused, since it would pin nothing" {
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.BadArgument, parseOptions(&.{ "strawmann", "--cpus", "0-3" }, &w, &w));
    try std.testing.expect((try parseOptions(&.{ "strawmann", "--cpus", "0-3", "--pin" }, &w, &w)).?.pin);
}

fn printProbe(w: *Io.Writer, gpa: std.mem.Allocator, bandwidth: bool) !void {
    try w.print("build mode             : {s}\n", .{build_options.optimize_mode});
    try w.print("isa build              : {s}\n", .{build_options.isa_build_name});
    try w.print("visited set            : {s}\n", .{@tagName(build_options.visited_set)});
    try w.print("f32 lanes / accumulators: {d} / {d}\n", .{ dist.native.lanes, dist.native.accumulators });
    // The query path scores through `dist.native` (the kernels compiled
    // for this build's target, `isa build` above); `dispatch.active` is
    // the comptime-selected vtable the micro-benchmarks and `-Dforce-isa`
    // drive. This line used to be labelled as the tier the kernels
    // dispatch to, which no served query consults. `--probe` is the
    // harness's fallback when no server log survives, so it says the same
    // things the banner does.
    try w.print("dispatch table         : {s} (bench and --probe; queries use the isa build's kernels)\n", .{dist.dispatch.active.label()});
    try w.print("compiled vnni (u8xi8)  : {}\n", .{dist.dot_i8.u8i8_native.uses_vnni});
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

    var stdout_buffer: [8192]u8 = undefined;
    var fw: Io.File.Writer = .init(.stdout(), init.io, &stdout_buffer);
    const w = &fw.interface;

    // Streaming: a harness sends both streams to one log, and a positional
    // write would land on what the other had already written.
    var stderr_buffer: [1024]u8 = undefined;
    var ew: Io.File.Writer = .initStreaming(.stderr(), init.io, &stderr_buffer);
    const err = &ew.interface;

    const opts = (parseOptions(args, w, err) catch |e| exitRefused(e)) orelse return;
    const gpa = init.gpa;

    var engine = api.Engine.init(gpa);
    defer engine.deinit();
    engine.default_capacity = opts.capacity;
    engine.huge_pages = opts.huge_pages;
    engine.data_dir = opts.data_dir;
    engine.default_placement = opts.default_placement;
    engine.build_threads = opts.build_threads;
    engine.build_mode = opts.build_mode;
    engine.drain_tail = opts.drain_tail;
    engine.batch_fanout = opts.batch_fanout;
    engine.exact_gather = opts.exact_gather;
    engine.build_prefetch = opts.build_prefetch;
    engine.filtered_plan = opts.filtered_plan;
    engine.rescore_prefetch = opts.rescore_prefetch;
    // Must match the per-worker scratch below, or a collection could be created
    // that no worker can serve.
    engine.max_dim = opts.max_dim;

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

    // §6.3 / §7.1: pinning is explicit and declared. Workers take the low
    // CPUs of the pool, one each; I/O threads take the spare ones.
    //
    // The budget is the *workers*. I/O threads take spare cores when there are
    // any and otherwise share a worker's, which is a change from requiring one
    // core per thread and is worth a paragraph.
    //
    // Requiring `io + workers` cores meant that on an eight-core set the server
    // ran seven workers, and findings 36 measured what that costs: the I/O
    // thread uses about 14% of a core and was holding a whole one, so search
    // ran on seven cores while Qdrant multiplexed its threads across eight. On
    // dbpedia-openai-100K at d=1536, where throughput is very nearly linear in
    // core count, that is the whole of W4's 0.96x.
    //
    // Refusing to oversubscribe was still the right instinct: two *busy*
    // threads on one core is exactly the jitter §6.3's pinning exists to
    // remove. The distinction this draws is between a busy thread and an idle
    // one. Workers still get a core each and are still refused if they cannot;
    // the I/O thread, which is measurably not busy, doubles up.
    //
    // Both buffers outlive the server: `engine.build_cpus` and the threads'
    // pins point into them.
    var allowed_buf: [strawmann.threads.max_cpus]usize = undefined;
    var cpus_buf: [strawmann.threads.max_cpus]usize = undefined;
    const cpus = if (opts.pin)
        cpuPool(opts, strawmann.threads.allowedCpus(&allowed_buf), &cpus_buf, err) catch |e| exitRefused(e)
    else
        &.{};

    // Workers first, one core each. I/O threads take whatever is left over,
    // and wrap onto the workers' cores when nothing is: with `--workers 8
    // --io-threads 1` on eight cores the I/O thread shares the first worker's,
    // which costs that worker its 14% and buys the other seven a full core.
    const layout: ?CpuLayout = if (opts.pin) cpuLayout(cpus, opts.workers, opts.io_threads) else null;

    // §6.5 builds on "all cores", which means the set this server was given,
    // not the single core of whichever worker happened to handle the upsert
    // that triggered the build. All of `--cpus`, including the CPUs past
    // `io_threads + workers` that no serving thread is pinned to.
    if (opts.pin) engine.build_cpus = cpus;

    var srv = try net.server.Server.init(gpa, .{
        .addr = net.server.Address.parseIp4(opts.host, opts.port).?, // checked by `parseOptions`
        .io_threads = opts.io_threads,
        .worker_threads = opts.workers,
        .streams_per_conn = opts.streams_per_conn,
        .connections_per_io = opts.connections_per_io,
        .idle_timeout_ms = @as(u64, opts.idle_timeout_s) * 1000,
        .pin_io = if (layout) |l| l.io else null,
        .pin_workers = if (layout) |l| l.workers else null,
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
            "\nstats: accepted={d} connections_refused={d} requests={d} submit_full={d}\n",
            .{ st.accepted, st.connections_refused, st.requests, st.submit_full },
        ) catch "";
        // A closing stats line on stdout, after the banner; a failed write
        // has nowhere to go.
        w.print("{s}", .{line}) catch {};
        w.flush() catch |e| std.log.debug("flush stats line: {t}", .{e});
    }

    const port = srv.bind() catch |e| {
        // Before any stats or teardown: nothing has been served.
        err.print("error: cannot listen on {s}:{d}: {s}\n", .{ opts.host, opts.port, listenFailure(e) }) catch {};
        err.flush() catch {};
        std.process.exit(1);
    };

    try w.print("strawmann listening on {s}:{d}\n", .{ opts.host, port });
    try w.print("  reports qdrant version : {s}\n", .{build_options.qdrant_version});
    try w.print("  build mode             : {s}\n", .{build_options.optimize_mode});
    try w.print("  isa build              : {s}\n", .{build_options.isa_build_name});
    // Two binaries that differ only here answer identically and cost different
    // amounts of memory traffic, so a row measured by one may not be read as a
    // row measured by the other. The banner is where the harness learns it,
    // exactly as it learns the ISA arm and the optimize mode.
    try w.print("  visited set            : {s}\n", .{@tagName(build_options.visited_set)});
    try w.print("  f32 lanes / accumulators: {d} / {d}\n", .{ dist.native.lanes, dist.native.accumulators });
    try w.print("  dispatch table         : {s} (bench and --probe; queries use the isa build's kernels)\n", .{dist.dispatch.active.label()});
    try w.print("  vnni (u8xi8)           : {}\n", .{dist.dot_i8.u8i8_native.uses_vnni});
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
    // threads" declares a number that did not act on anything — the same fault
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

/// The CPUs `--pin` may use: every one `--cpus` lists, or, without it, as many
/// of `allowed` (the process's own affinity) as there are threads. A worker
/// without a CPU of its own is refused, since pinning it to a CPU the host
/// lacks leaves it unpinned under a banner that says otherwise.
fn cpuPool(opts: Options, allowed: []const usize, out: []usize, w: *Io.Writer) ![]const usize {
    const spec = opts.cpus orelse {
        if (allowed.len < opts.workers) {
            return refuse(w, "error: --pin gives each worker a CPU, but this process may run on {d} and --workers is {d}\n", .{ allowed.len, opts.workers });
        }
        return allowed[0..@min(allowed.len, opts.io_threads +| opts.workers)];
    };
    const n = parseCpuList(spec, out) catch {
        return refuse(w, "error: --cpus must be a list like 4-11 or 0,2,4-6, of at most {d} CPUs, got '{s}'\n", .{ out.len, spec });
    };
    for (out[0..n]) |cpu| if (cpu >= strawmann.threads.max_cpus) {
        return refuse(w, "error: --cpus names CPU {d}, past the last one a thread can be pinned to ({d})\n", .{ cpu, strawmann.threads.max_cpus - 1 });
    };
    if (n < opts.workers) {
        return refuse(w, "error: --cpus lists {d} cpu(s) but --workers {d} needs one each\n", .{ n, opts.workers });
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

const CpuLayout = struct { workers: []const usize, io: []const usize, io_shares: bool };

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
