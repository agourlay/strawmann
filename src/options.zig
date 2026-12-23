//! The command line: every flag, its default, its parsing and its refusals.
//!
//! §7.1 requires the environment be *declared* rather than ambient, so every
//! knob that could change a measurement is a flag, and `main.zig` prints its
//! value in the startup banner.

const std = @import("std");
const Io = std.Io;
const strawmann = @import("strawmann");

const net = strawmann.net;
const api = strawmann.api;
const core = strawmann.core;
const dist = strawmann.dist;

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
const max_dim_limit: usize = dist.dot_i8.max_safe_dim;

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

/// Say why the command line cannot be served, on `w`, and fail with the error
/// `main` turns into exit code 2 without a stack trace.
pub fn refuse(w: *Io.Writer, comptime fmt: []const u8, args: anytype) !noreturn {
    try w.print(fmt, args);
    try w.flush();
    return error.BadArgument;
}

/// A flag's value, or an error naming the flag when there is none. Another
/// flag is none: `--data-dir --pin` forgot the path.
fn flagValue(flag: Flag, value: ?[]const u8, w: *Io.Writer) ![]const u8 {
    if (value) |v| if (Flag.parse(v) == null) return v;
    try w.print("error: {s} needs a value\n", .{flag.text()});
    try w.flush();
    return error.MissingValue;
}

/// A flag's numeric value, or an error naming the flag and what it was
/// given, rather than a bare `InvalidCharacter` trace naming neither.
fn parse(comptime T: type, flag: Flag, value: ?[]const u8, w: *Io.Writer) !T {
    const v = try flagValue(flag, value, w);
    return std.fmt.parseInt(T, v, 10) catch {
        try refuse(w, "error: {s} expects a whole number from 0 to {d}, got '{s}'\n", .{ flag.text(), std.math.maxInt(T), v });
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
        try refuse(w, "error: {s} must be one of {s}, got '{s}'\n", .{ flag.text(), comptime enumChoices(E), v });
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
pub fn serverDefault(comptime field: std.meta.FieldEnum(net.Config)) usize {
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

pub const Options = struct {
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
    /// with (c) available", and (c), `buildSerial`, tested bit-reproducible,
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

    /// Set on `engine` every flag it has a field for.
    pub fn apply(self: Options, engine: *api.Engine) void {
        engine.default_capacity = self.capacity;
        engine.huge_pages = self.huge_pages;
        engine.data_dir = self.data_dir;
        engine.default_placement = self.default_placement;
        engine.build_threads = self.build_threads;
        engine.build_mode = self.build_mode;
        engine.drain_tail = self.drain_tail;
        engine.batch_fanout = self.batch_fanout;
        engine.exact_gather = self.exact_gather;
        engine.build_prefetch = self.build_prefetch;
        engine.filtered_plan = self.filtered_plan;
        engine.rescore_prefetch = self.rescore_prefetch;
        // Must match the per-worker scratch `main` sizes from it, or a
        // collection could be created that no worker can serve.
        engine.max_dim = self.max_dim;
    }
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
const max_streams_limit: usize = net.h2.max_streams;

/// The counts a value of zero (or, for streams, an excess) turns into a hang
/// rather than an error: no I/O thread means nothing to `join`, no worker
/// means every request queues forever.
fn validateCounts(o: Options) error{ NoIoThreads, NoWorkers, TooManyStreams, NoBuildThreads, NoCapacity, NoConnections }!void {
    if (o.io_threads == 0) return error.NoIoThreads;
    if (o.workers == 0) return error.NoWorkers;
    if (o.streams_per_conn == 0 or o.streams_per_conn > max_streams_limit) return error.TooManyStreams;
    // No slot to accept into: every client is closed before its preface.
    if (o.connections_per_io == 0) return error.NoConnections;
    // Not because zero hangs: `extendParallel` clamps with `@max(1, threads)`
    // and builds on one. That clamp is the reason to refuse it here: §7.1
    // wants the banner to be what a result row records, and `build_threads=0`
    // printed beside a build that ran on one thread is a declared value that
    // did not happen.
    if (o.build_threads == 0) return error.NoBuildThreads;
    // A collection with room for no point: every upsert would be refused.
    if (o.capacity == 0) return error.NoCapacity;
}

test "--io-threads, --workers, --streams and --connections refuse the values that hang or overflow" {
    try validateCounts(.{});
    try validateCounts(.{ .io_threads = 1, .workers = 1, .streams_per_conn = 1, .build_threads = 1, .capacity = 1, .connections_per_io = 1 });
    try validateCounts(.{ .streams_per_conn = max_streams_limit });
    try std.testing.expectError(error.NoIoThreads, validateCounts(.{ .io_threads = 0 }));
    try std.testing.expectError(error.NoWorkers, validateCounts(.{ .workers = 0 }));
    for ([_]usize{ 0, max_streams_limit + 1, 4096 }) |n| {
        try std.testing.expectError(error.TooManyStreams, validateCounts(.{ .streams_per_conn = n }));
    }
    try std.testing.expectError(error.NoBuildThreads, validateCounts(.{ .build_threads = 0 }));
    try std.testing.expectError(error.NoCapacity, validateCounts(.{ .capacity = 0 }));
    try std.testing.expectError(error.NoConnections, validateCounts(.{ .connections_per_io = 0 }));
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
pub fn parseOptions(args: []const [:0]const u8, out: *Io.Writer, w: *Io.Writer) !?Options {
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
            try refuse(w, "error: unknown argument '{s}' (--help lists them)\n", .{a});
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
                    try refuse(w, "error: --max-dim must be between 1 and {d}, got {d}\n", .{ max_dim_limit, opts.max_dim });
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

    validateCounts(opts) catch |e| {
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
        try refuse(w, "error: --default-placement {s} needs --data-dir <path>\n", .{opts.default_placement.name()});
    }
    if (net.server.Address.parseIp4(opts.host, opts.port) == null) {
        try refuse(w, "error: --host must be a dotted-quad IPv4 address, got '{s}'\n", .{opts.host});
    }
    if (opts.cpus != null and !opts.pin) {
        try refuse(w, "error: --cpus names the CPUs --pin may use; pass --pin with it\n", .{});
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

/// Refuse a `--data-dir` no arena file can be made in, before the first
/// create does.
pub fn checkDataDir(opts: Options, io: Io, w: *Io.Writer) !void {
    const path = opts.data_dir orelse return;
    var dir = Io.Dir.cwd().openDir(io, path, .{}) catch |e| {
        try refuse(w, "error: --data-dir '{s}' cannot be opened as a directory ({t})\n", .{ path, e });
    };
    defer dir.close(io);
    dir.access(io, ".", .{ .write = true, .execute = true }) catch |e| {
        try refuse(w, "error: --data-dir '{s}' is not writable ({t})\n", .{ path, e });
    };
}

test "--data-dir must be a path, of a directory that exists" {
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.MissingValue, parseOptions(&.{ "strawmann", "--data-dir", "--pin" }, &w, &w));
    try std.testing.expectEqualStrings("error: --data-dir needs a value\n", w.buffered());
    try std.testing.expectError(error.BadArgument, checkDataDir(.{ .data_dir = "/nonexistent/dir" }, std.testing.io, &w));
    try std.testing.expectError(error.BadArgument, checkDataDir(.{ .data_dir = "/dev/null" }, std.testing.io, &w));
    try checkDataDir(.{ .data_dir = "." }, std.testing.io, &w);
    try checkDataDir(.{}, std.testing.io, &w);
}

test "--cpus without --pin is refused, since it would pin nothing" {
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.BadArgument, parseOptions(&.{ "strawmann", "--cpus", "0-3" }, &w, &w));
    try std.testing.expect((try parseOptions(&.{ "strawmann", "--cpus", "0-3", "--pin" }, &w, &w)).?.pin);
}
