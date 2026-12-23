//! `graph-diff`'s command line.

const std = @import("std");
const strawmann = @import("strawmann");
const dist = strawmann.dist;

pub const Args = struct {
    vectors: []const u8 = "",
    queries: []const u8 = "",
    builds: usize = 3,
    threads: usize = 0,
    limit: usize = 0,
    nq: usize = 1000,
    /// The `ef` ladder to score, comma-separated. findings 34 quotes 128, 256
    /// and 512 over one set of builds, and the builds are what is expensive
    /// here, so one run answers the whole row. Builds are ranked by the *last*
    /// one, which is the operating point the finding is about.
    ef: [4]usize = .{ 512, 0, 0, 0 },
    n_ef: usize = 1,
    k: usize = 10,
    m: usize = 16,
    ef_construct: usize = 100,
    /// `core.Config.seed`'s default, so a build here is the build the engine
    /// makes. Level assignment is a pure function of it, and a different seed
    /// is a different set of upper-level nodes rather than a different draw of
    /// the same experiment.
    seed: u64 = 0x57ea3111,
    kernel: dist.Kernel = .euclid,
    histogram: bool = false,
    /// Insert in a different random order per build, which is what the
    /// harness's concurrent upload does to point ids. Zero is file order;
    /// otherwise the reordering granularity, and 100 is the harness's `-b`.
    shuffle: usize = 0,
    /// Draw each point's level from the *vector* it holds rather than from the
    /// node id it was given (`hnsw.assignLevelKey`).
    ///
    /// With `--shuffle`, this is the experiment that separates the two things
    /// a reordered arrival changes: the level assignment, which decides the
    /// upper levels and the entry point, and the insertion sequence, which
    /// decides what the greedy descent had to work with when each point was
    /// linked. Without it they move together and neither can be blamed.
    stable_levels: bool = false,
    /// Link the points in vector-id order whatever order they arrived in
    /// (`BuildOptions.insert_order`).
    ///
    /// The engine's stand-in for "sorted by external id": the bulk build links
    /// in offset order, which is arrival order, and this is the lever
    /// findings 34 ends at. With `--shuffle`, a spread that survives this is a
    /// spread the insertion sequence does not explain.
    stable_order: bool = false,
    /// One build per seed, in place of `builds` at `seed`.
    seeds: [8]u64 = @splat(0),
    n_seeds: usize = 0,
    per_query: bool = false,
    oracle_entry: bool = false,

    pub fn seedOf(self: Args, i: usize) u64 {
        return if (self.n_seeds != 0) self.seeds[i] else self.seed;
    }
};

/// The flags `parseArgs` takes, as the module doc lists them.
pub const usage =
    \\usage: graph-diff <vectors.fbin> [--queries <q.fbin>] [flags]
    \\  --builds N  --threads N  --limit N  --nq N  --ef N[,N...]  --k N
    \\  --m N  --ef-construct N  --seed N  --metric euclid|dot
    \\  --histogram  --seeds A,B,...  --per-query  --oracle-entry
    \\  --shuffle N  --stable-levels  --stable-order
    \\
;

const Flag = enum {
    @"--help",
    @"-h",
    @"--queries",
    @"--builds",
    @"--threads",
    @"--limit",
    @"--nq",
    @"--ef",
    @"--k",
    @"--m",
    @"--ef-construct",
    @"--seed",
    @"--metric",
    @"--histogram",
    @"--seeds",
    @"--per-query",
    @"--oracle-entry",
    @"--shuffle",
    @"--stable-levels",
    @"--stable-order",
};

/// The arguments not yet read.
const Tokens = struct {
    rest: []const []const u8,

    fn next(self: *Tokens) ?[]const u8 {
        if (self.rest.len == 0) return null;
        defer self.rest = self.rest[1..];
        return self.rest[0];
    }

    fn value(self: *Tokens) ![]const u8 {
        return self.next() orelse error.MissingValue;
    }

    fn count(self: *Tokens) !usize {
        return std.fmt.parseInt(usize, try self.value(), 10);
    }
};

pub fn parseArgs(argv: []const []const u8) !Args {
    var a: Args = .{};
    var toks: Tokens = .{ .rest = argv[@min(1, argv.len)..] };
    while (toks.next()) |arg| {
        const flag = std.meta.stringToEnum(Flag, arg) orelse {
            if (std.mem.startsWith(u8, arg, "-")) return error.UnknownFlag;
            if (a.vectors.len != 0) return error.TooManyPaths;
            a.vectors = arg;
            continue;
        };
        switch (flag) {
            .@"--help", .@"-h" => return error.HelpRequested,
            .@"--queries" => a.queries = try toks.value(),
            .@"--builds" => a.builds = try toks.count(),
            .@"--threads" => a.threads = try toks.count(),
            .@"--limit" => a.limit = try toks.count(),
            .@"--nq" => a.nq = try toks.count(),
            .@"--ef" => {
                var it = std.mem.splitScalar(u8, try toks.value(), ',');
                a.n_ef = 0;
                while (it.next()) |tok| {
                    if (a.n_ef == a.ef.len) return error.TooManyEf;
                    a.ef[a.n_ef] = try std.fmt.parseInt(usize, tok, 10);
                    a.n_ef += 1;
                }
                if (a.n_ef == 0) return error.MissingValue;
            },
            .@"--k" => a.k = try toks.count(),
            .@"--m" => a.m = try toks.count(),
            .@"--ef-construct" => a.ef_construct = try toks.count(),
            .@"--seed" => a.seed = try std.fmt.parseInt(u64, try toks.value(), 0),
            .@"--metric" => a.kernel = switch (std.meta.stringToEnum(enum { dot, euclid }, try toks.value()) orelse
                return error.UnknownMetric) {
                .dot => .dot,
                .euclid => .euclid,
            },
            .@"--histogram" => a.histogram = true,
            .@"--seeds" => {
                var it = std.mem.splitScalar(u8, try toks.value(), ',');
                a.n_seeds = 0;
                while (it.next()) |tok| {
                    if (a.n_seeds == a.seeds.len) return error.TooManySeeds;
                    a.seeds[a.n_seeds] = try std.fmt.parseInt(u64, tok, 0);
                    a.n_seeds += 1;
                }
            },
            .@"--per-query" => a.per_query = true,
            .@"--oracle-entry" => {
                a.oracle_entry = true;
                a.per_query = true;
            },
            .@"--shuffle" => {
                a.shuffle = try toks.count();
                if (a.shuffle == 0) return error.ShuffleBatchZero;
            },
            .@"--stable-levels" => a.stable_levels = true,
            .@"--stable-order" => a.stable_order = true,
        }
    }
    if (a.vectors.len == 0) return error.NeedVectorFile;
    if (a.n_seeds != 0) a.builds = a.n_seeds;
    if (a.builds < 2) return error.NeedTwoBuilds;
    for (a.ef[0..a.n_ef]) |e| if (a.k > e) return error.KAboveEf;
    // A query's hits are counted in a u8, and this is always ReleaseFast.
    if (a.k == 0 or a.k > std.math.maxInt(u8)) return error.KOutOfRange;
    // The API's bounds. `selectNeighbours` keeps 1,024 scores on its stack, and
    // the ground layer selects 2 * m.
    if (a.m < 4 or a.m > 512) return error.MOutOfRange;
    if (a.per_query and a.queries.len == 0) return error.PerQueryNeedsQueries;
    return a;
}

const testing = std.testing;

test "the default seed is the engine's" {
    // Level assignment is a pure function of the seed, so a tool building at
    // another one is building a different experiment: different upper-level
    // membership, a different entry point, a different graph to diff. The
    // literal is duplicated from `core.Config` because a bench root should not
    // widen the engine's API; this is what stops it drifting.
    const info = @typeInfo(strawmann.core.Config).@"struct";
    const i = std.meta.fieldIndex(strawmann.core.Config, "seed").?;
    try testing.expectEqual(info.field_attrs[i].defaultValue(info.field_types[i]).?, (Args{}).seed);
}

test "the argument parser refuses what it cannot measure" {
    // One build is not a comparison, and `k` above `ef` asks the search for
    // more results than it keeps candidates.
    try testing.expectError(error.NeedTwoBuilds, parseArgs(&.{ "g", "v.fbin", "--builds", "1" }));
    try testing.expectError(error.KAboveEf, parseArgs(&.{ "g", "v.fbin", "--k", "10", "--ef", "4" }));
    try testing.expectError(error.KOutOfRange, parseArgs(&.{ "g", "v.fbin", "--k", "256", "--ef", "512" }));
    try testing.expectError(error.KOutOfRange, parseArgs(&.{ "g", "v.fbin", "--k", "0" }));
    try testing.expectError(error.MOutOfRange, parseArgs(&.{ "g", "v.fbin", "--m", "513" }));
    try testing.expectError(error.MOutOfRange, parseArgs(&.{ "g", "v.fbin", "--m", "3" }));
    try testing.expectEqual(@as(usize, 512), (try parseArgs(&.{ "g", "v.fbin", "--m", "512" })).m);
    try testing.expectEqual(@as(usize, 255), (try parseArgs(&.{ "g", "v.fbin", "--k", "255" })).k);
    try testing.expectError(error.PerQueryNeedsQueries, parseArgs(&.{ "g", "v.fbin", "--per-query" }));
    // A ladder is scored over one set of builds, and the last rung ranks them.
    try testing.expectError(error.KAboveEf, parseArgs(&.{ "g", "v.fbin", "--ef", "512,4" }));
    const ladder = try parseArgs(&.{ "g", "v.fbin", "--ef", "128,256,512" });
    try testing.expectEqual(@as(usize, 3), ladder.n_ef);
    try testing.expectEqual(@as(usize, 512), ladder.ef[ladder.n_ef - 1]);
    try testing.expectError(error.HelpRequested, parseArgs(&.{ "g", "--help" }));
    try testing.expectError(error.ShuffleBatchZero, parseArgs(&.{ "g", "v.fbin", "--shuffle", "0" }));
    const stable = try parseArgs(&.{ "g", "v.fbin", "--shuffle", "100", "--stable-levels" });
    try testing.expect(stable.stable_levels and stable.shuffle == 100);
    const ordered = try parseArgs(&.{ "g", "v.fbin", "--shuffle", "100", "--stable-order" });
    try testing.expect(ordered.stable_order and !ordered.stable_levels);
    try testing.expectError(error.NeedVectorFile, parseArgs(&.{ "g", "--builds", "3" }));
    try testing.expectError(error.MissingValue, parseArgs(&.{ "g", "v.fbin", "--limit" }));
    const ok = try parseArgs(&.{ "g", "v.fbin", "--builds", "4", "--metric", "dot" });
    try testing.expectEqual(@as(usize, 4), ok.builds);
    try testing.expectEqual(dist.Kernel.dot, ok.kernel);
}

test "every flag is in the usage text, and an unknown one is refused" {
    inline for (comptime std.enums.values(Flag)) |f| {
        if (f == .@"--help" or f == .@"-h") continue;
        try testing.expect(std.mem.indexOf(u8, usage, @tagName(f)) != null);
    }
    try testing.expectError(error.HelpRequested, parseArgs(&.{ "g", "-h" }));
    try testing.expectError(error.UnknownFlag, parseArgs(&.{ "g", "v.fbin", "--build", "3" }));
    try testing.expectError(error.TooManyPaths, parseArgs(&.{ "g", "v.fbin", "w.fbin" }));
    try testing.expectError(error.UnknownMetric, parseArgs(&.{ "g", "v.fbin", "--metric", "cosine" }));
}

test "--seeds sets one build per seed, and --oracle-entry implies --per-query" {
    const a = try parseArgs(&.{ "g", "v.fbin", "--seeds", "0x57ea3111,1,2,3", "--queries", "q.fbin", "--oracle-entry" });
    try testing.expectEqual(@as(usize, 4), a.builds);
    try testing.expectEqual(@as(u64, 0x57ea3111), a.seedOf(0));
    try testing.expectEqual(@as(u64, 3), a.seedOf(3));
    try testing.expect(a.per_query and a.oracle_entry);
    // Without --seeds every build is at --seed.
    const b = try parseArgs(&.{ "g", "v.fbin", "--seed", "7" });
    try testing.expectEqual(@as(u64, 7), b.seedOf(2));
    try testing.expectError(error.TooManySeeds, parseArgs(&.{ "g", "v.fbin", "--seeds", "1,2,3,4,5,6,7,8,9" }));
}
