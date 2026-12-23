const std = @import("std");

/// §6.6.5, the forced-ISA build matrix.
///
/// "Same source, same everything else, the only variable is the ISA."
///
/// These are *not* runtime-dispatched. Each entry produces a separate binary
/// compiled for exactly that feature set, so a cell of the §7.5 matrix is a
/// whole build rather than a branch. Runtime dispatch exists separately
/// (src/dist/dispatch.zig) and is measured against these to confirm the
/// dispatch overhead is nil.
const IsaTarget = struct {
    name: []const u8,
    /// Baseline CPU model, or null for the generic x86_64 baseline.
    model: ?*const std.Target.Cpu.Model,
    /// Features added on top of the model.
    add: []const std.Target.x86.Feature,
    /// Features subtracted from the model.
    sub: []const std.Target.x86.Feature = &.{},
    doc: []const u8,
};

const isa_matrix = [_]IsaTarget{
    .{
        .name = "baseline",
        .model = &std.Target.x86.cpu.x86_64,
        .add = &.{},
        .doc = "SSE2 only, the scalar/128-bit floor, and the control arm",
    },
    .{
        .name = "avx2",
        .model = &std.Target.x86.cpu.x86_64_v3,
        .add = &.{},
        // v3 is AVX2+FMA+BMI. Explicitly subtract nothing; this is the arm the
        // "AVX2" column of §6.6.2 refers to.
        .doc = "x86_64_v3: AVX2 + FMA + BMI1/2 (no VNNI)",
    },
    .{
        .name = "avx2-vnni",
        .model = &std.Target.x86.cpu.x86_64_v3,
        .add = &.{.avxvnni},
        // §6.6.2: "AVX-VNNI gives 256-bit vpdpbusd on Alder Lake+ and Zen 4+,
        // which narrows this a lot, must be a separate row in the matrix, not
        // folded into AVX2."
        .doc = "x86_64_v3 + AVX-VNNI: 256-bit vpdpbusd, the row that must not be folded into avx2",
    },
    // ---------------------------------------------------------------------
    // A note on `prefer_256_bit`, discovered while wiring this matrix up.
    //
    // LLVM's `x86_64_v4` model sets the `prefer_256_bit` feature. Zig's
    // `std.simd.suggestVectorLength` honours it and returns 8 f32 lanes rather
    // than 16, so a build that looks like "AVX-512" emits 256-bit code with
    // EVEX encodings. Every arm below that intends 512-bit width therefore
    // subtracts it explicitly.
    //
    // This is §11's "LLVM quietly splits 512-bit ops" risk showing up before a
    // single kernel was benchmarked, and it is exactly why §7.3 insists on
    // `fp_arith_inst_retired.512b_packed_single` to confirm the executed width
    // rather than trusting the build flags.
    //
    // The preference is not *wrong*, it is LLVM encoding the §6.6.4 frequency
    // licensing story as a default. That makes it a question to measure, not a
    // setting to override blindly, so `avx512-256` below keeps it and becomes
    // its own row: "AVX-512 instructions at 256-bit width" is a real and often
    // optimal configuration on parts with licensing, and it is precisely the
    // mixed configuration §6.6.5 predicts may win.
    // ---------------------------------------------------------------------
    .{
        .name = "avx512-256",
        .model = &std.Target.x86.cpu.x86_64_v4,
        .add = &.{},
        // Keeps prefer_256_bit: EVEX encodings, 32 registers, mask registers,
        // but 256-bit datapath. What a naive `-Dcpu=x86_64_v4` build gives you.
        .doc = "x86_64_v4 as LLVM defaults it: AVX-512 ISA at 256-bit width (prefer_256_bit kept)",
    },
    .{
        .name = "avx512",
        .model = &std.Target.x86.cpu.x86_64_v4,
        .add = &.{},
        .sub = &.{.prefer_256_bit},
        // v4 is AVX-512 F/BW/DQ/VL/CD. Deliberately *without* VNNI/VPOPCNTDQ so
        // the width effect is separable from the instruction-set effect.
        .doc = "x86_64_v4 at true 512-bit width, width only, no VNNI, no VPOPCNTDQ",
    },
    .{
        .name = "avx512-vnni",
        .model = &std.Target.x86.cpu.x86_64_v4,
        .add = &.{.avx512vnni},
        .sub = &.{.prefer_256_bit},
        .doc = "x86_64_v4 + AVX512_VNNI at 512-bit: vpdpbusd for the SQ8 kernel",
    },
    .{
        .name = "avx512-popcnt",
        .model = &std.Target.x86.cpu.x86_64_v4,
        .add = &.{.avx512vpopcntdq},
        .sub = &.{.prefer_256_bit},
        // §6.6.2 calls vpopcntq "the single biggest ISA gap in the whole engine".
        .doc = "x86_64_v4 + AVX512_VPOPCNTDQ at 512-bit: vpopcntq for the binary kernel",
    },
    .{
        .name = "avx512-full",
        .model = &std.Target.x86.cpu.x86_64_v4,
        .add = &.{ .avx512vnni, .avx512vpopcntdq, .avx512vbmi, .avx512bitalg, .avx512ifma },
        .sub = &.{.prefer_256_bit},
        .doc = "x86_64_v4 + VNNI + VPOPCNTDQ + VBMI + BITALG + IFMA at 512-bit: everything the engine can use",
    },
};

/// `-Dvisited`: `src/index/visited.zig`'s implementations.
const VisitedSet = enum { generation, bitmap };

/// `-Dforce-isa`: `dispatch.Tier`, what the build is for, and `sse2`, the
/// feature's name for the 128-bit tier.
const ForceIsa = enum { auto, scalar, sse, sse2, avx2, avx512 };

/// Every value surfaced into the source as `@import("build_options")`. The
/// native build and the eight ISA arms each get their own module, and the
/// single constructor is what keeps the two option sets from drifting apart.
const BuildOptions = struct {
    qdrant_version: []const u8,
    force_isa: ForceIsa,
    isa_build_name: []const u8,
    visited_set: VisitedSet,
    live_insert: bool,
    optimize: std.lang.Optimize,
};

fn buildOptions(b: *std.Build, o: BuildOptions) *std.Build.Module {
    const opts = b.addOptions();
    opts.addOption([]const u8, "qdrant_version", o.qdrant_version);
    opts.addOption(ForceIsa, "force_isa", o.force_isa);
    opts.addOption([]const u8, "isa_build_name", o.isa_build_name);
    // §11 open question 3, made measurable rather than argued: the visited set
    // is 4 MB per worker at 1M points as a generation-stamped u32 array, and
    // 190 KB as a bitmap plus a dirty list, at the cost of a reset proportional
    // to what the query touched. Which wins is a measurement, and it is worth
    // having: a traffic decomposition of `rel-0921` puts the per-node walk
    // overhead the visited set dominates at 68% of a quantized row's DRAM
    // traffic and 47% of an fp32 one's. Comptime, so the hot path keeps no
    // branch it did not have before.
    opts.addOption(VisitedSet, "visited_set", o.visited_set);
    // Off by default and measured before it is ever on. W11 spends its row
    // scanning the pending tail while a rebuild re-does the whole corpus, and
    // inserting appended points into the live graph is the alternative; what it
    // trades is a transient recall dip while a row is being rewritten under
    // readers, which is a number rather than an argument.
    opts.addOption(bool, "live_insert", o.live_insert);
    // §9: "results are only ever quoted from ReleaseFast." The banner said which
    // ISA a binary carried but never which optimize mode built it, so a Debug
    // binary left at `zig-out/bin/strawmann` served a whole run while every row
    // recorded `isa build: native` and nothing contradicted it: the two were
    // told apart afterwards only by file size. The mode is the single build fact
    // that invalidates a number outright, so it travels with the run.
    // Printed under the pre-0.17 names: Zig 0.17 renamed the modes to
    // `debug`/`safe`/`fast`/`small`, and the harness and every recorded run
    // read this line as `ReleaseFast`.
    opts.addOption([]const u8, "optimize_mode", switch (o.optimize) {
        .debug => "Debug",
        .safe => "ReleaseSafe",
        .fast => "ReleaseFast",
        .small => "ReleaseSmall",
    });
    return opts.createModule();
}

/// The tests of a root of its own (the CLI, `bench/micro/`, `bench/graphdiff/`),
/// which `mod`'s tests never reach: built like `mod`'s, under LLVM and the
/// same `--test-filter`.
const RootTests = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    mod: *std.Build.Module,
    options_mod: *std.Build.Module,
    filters: []const []const u8,

    fn tests(self: RootTests, b: *std.Build, path: []const u8) *std.Build.Step.Compile {
        return b.addTest(.{
            .root_module = b.createModule(.{
                .root_source_file = b.path(path),
                .target = self.target,
                .optimize = self.optimize,
                .imports = &.{
                    .{ .name = "strawmann", .module = self.mod },
                    .{ .name = "build_options", .module = self.options_mod },
                },
            }),
            .use_llvm = true,
            .filters = self.filters,
        });
    }
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // ---------------------------------------------------------------------
    // Build options surfaced into the source as `@import("build_options")`.
    // ---------------------------------------------------------------------
    // §2: "Return { title: strawmann, version: 1.18.0 } and make the version
    // string a config knob so the compatibility check can be silenced for any
    // client version." qdrant-client compares major/minor against its own.
    const qdrant_version = b.option(
        []const u8,
        "qdrant-version",
        "Version string reported by HealthCheck (qdrant-client compares major/minor against its own)",
    ) orelse "1.18.0";

    // §6.6.5: "A per-kernel override knob so a run can force, say, AVX2 hamming
    // with AVX-512 fp32 rescore. Mixed configurations are likely optimal on the
    // parts with frequency licensing."
    const force_isa = b.option(
        ForceIsa,
        "force-isa",
        "Select the dispatch vtable the micro-benchmarks and --probe use instead of the build's widest; the query path scores through the kernels compiled for -Dcpu and is not affected",
    ) orelse .auto;

    // Name of the ISA build arm, recorded in every result row per §7.1 so a
    // number can never be quoted without knowing which binary produced it.
    const isa_build_name = b.option(
        []const u8,
        "isa-build-name",
        "Name of this ISA build arm, recorded in run metadata",
    ) orelse "native";

    const visited_set = b.option(
        VisitedSet,
        "visited",
        "Which visited set the search path uses. §6.5's default is generation, a stamped u32 array at 4 MB/worker per 1M points; bitmap is 1 bit/point plus a dirty list, 21x smaller and paying a reset proportional to what was visited. §11 open question 3 asks where they cross",
    ) orelse .generation;

    const live_insert = b.option(
        bool,
        "live-insert",
        "Insert appended points into the live graph instead of leaving them in the pending tail until a rebuild (default false; W11's lever, and it trades a transient recall dip during writes)",
    ) orelse false;

    const options_mod = buildOptions(b, .{
        .qdrant_version = qdrant_version,
        .force_isa = force_isa,
        .isa_build_name = isa_build_name,
        .visited_set = visited_set,
        .live_insert = live_insert,
        .optimize = optimize,
    });

    // ---------------------------------------------------------------------
    // The library module. Everything lives here so that the server, the
    // benchmarks, and the tests all compile the same code.
    // ---------------------------------------------------------------------
    const mod = b.addModule("strawmann", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = options_mod },
        },
    });

    // ---------------------------------------------------------------------
    // The server.
    // ---------------------------------------------------------------------
    const exe = b.addExecutable(.{
        .name = "strawmann",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "strawmann", .module = mod },
                .{ .name = "build_options", .module = options_mod },
            },
        }),
    });
    const install_server_native = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&install_server_native.step);
    b.step("server", "Build and install only the strawmann server").dependOn(&install_server_native.step);

    const simulator = b.addExecutable(.{
        .name = "strawmann-sim",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/sim/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "strawmann", .module = mod }},
        }),
    });
    const install_sim = b.addInstallArtifact(simulator, .{});
    b.step("simulator", "Build the deterministic model-test executable").dependOn(&install_sim.step);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run the strawmann server");
    run_step.dependOn(&run_cmd.step);

    // ---------------------------------------------------------------------
    // Tests.
    // ---------------------------------------------------------------------
    // `use_llvm = true` is not a performance choice, Debug builds default to
    // Zig's self-hosted x86_64 backend, which rejects LLVM's `v` register
    // constraint and would therefore compile out the `vpdpbusd` path in
    // `dist/dot_i8.zig` entirely. The test that asserts the VNNI and portable
    // paths agree would then pass vacuously, which is the worst outcome
    // available. Forcing LLVM keeps the asm path live under test.
    // `--test-filter` support, so a single failing test can be isolated
    // without waiting for the whole suite, which matters once the end-to-end
    // tests spin up real sockets and threads.
    const test_filters = b.option([]const []const u8, "test-filter", "Only run tests whose name contains this substring") orelse &.{};

    const mod_tests = b.addTest(.{
        .root_module = mod,
        .use_llvm = true,
        .filters = test_filters,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);
    const test_step = b.step("test", "Run all unit tests");
    test_step.dependOn(&run_mod_tests.step);
    const roots = RootTests{ .target = target, .optimize = optimize, .mod = mod, .options_mod = options_mod, .filters = test_filters };

    // `src/main.zig` is a separate root, so `mod_tests` never reached it and
    // the CLI was the one module with no tests at all. It owns the flag table,
    // which is exactly the kind of parallel list that rots quietly.
    // One of its tests runs the server itself.
    const cli_tests = roots.tests(b, "src/main.zig");
    const cli_test_options = b.addOptions();
    cli_test_options.addOptionPath("server", exe.getEmittedBin());
    cli_tests.root_module.addOptions("cli_test_options", cli_test_options);
    test_step.dependOn(&b.addRunArtifact(cli_tests).step);

    // `bench/micro/` is a third root. Its hardware, kernel and perf-counter
    // modules carry tests that were unreachable from `zig build test` until
    // this step existed. Built at `-Doptimize` like the rest, so in the
    // default Debug the assertions inside them are live.
    test_step.dependOn(&b.addRunArtifact(roots.tests(b, "bench/micro/main.zig")).step);

    // ---------------------------------------------------------------------
    // Microbenchmarks (§7.2 layers 1 and 2).
    // ---------------------------------------------------------------------
    // The engine is a module of its own, at the bench's mode: importing `mod`
    // timed Debug kernels whenever the command carried no `-Doptimize`.
    const fast_options_mod = buildOptions(b, .{
        .qdrant_version = qdrant_version,
        .force_isa = force_isa,
        .isa_build_name = isa_build_name,
        .visited_set = visited_set,
        .live_insert = live_insert,
        .optimize = .fast,
    });
    const fast_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .fast,
        .imports = &.{.{ .name = "build_options", .module = fast_options_mod }},
    });
    const bench_micro = b.addExecutable(.{
        .name = "bench-micro",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/micro/main.zig"),
            .target = target,
            // §9: results are only ever quoted from ReleaseFast.
            .optimize = .fast,
            .imports = &.{
                .{ .name = "strawmann", .module = fast_mod },
                .{ .name = "build_options", .module = fast_options_mod },
            },
        }),
    });
    b.installArtifact(bench_micro);

    const run_bench_micro = b.addRunArtifact(bench_micro);
    // Its own install, not the global one: see the note on `graph-diff` below.
    // `zig build bench` with no `-Doptimize` would otherwise leave a Debug
    // server in `zig-out/bin`, which the harness starts by path.
    run_bench_micro.step.dependOn(&b.addInstallArtifact(bench_micro, .{}).step);
    run_bench_micro.addPassthruArgs();
    const bench_step = b.step("bench", "Run the hardware + kernel microbenchmarks");
    bench_step.dependOn(&run_bench_micro.step);

    // ---------------------------------------------------------------------
    // findings 34, `zig build graph-diff` compares two builds of one
    // collection. Structure only, so it needs no quiet host; ReleaseFast
    // because it walks tens of millions of edges and nothing it prints is a
    // timing.
    // ---------------------------------------------------------------------
    const graph_diff_mod = b.createModule(.{
        .root_source_file = b.path("bench/graphdiff/main.zig"),
        .target = target,
        .optimize = .fast,
        .imports = &.{
            .{ .name = "strawmann", .module = fast_mod },
            .{ .name = "build_options", .module = fast_options_mod },
        },
    });
    const graph_diff = b.addExecutable(.{ .name = "graph-diff", .root_module = graph_diff_mod });
    // Its *own* install step, not the global one. `b.getInstallStep()` installs
    // every artifact in the tree at whatever `-Doptimize` the command carried,
    // so a plain `zig build graph-diff` (Debug by default) quietly replaces
    // `zig-out/bin/strawmann` with a Debug server. That cost a measurement: an
    // A/B started the engine by path afterwards and spent a minute building an
    // index in Debug before the banner gave it away. §9 quotes numbers from
    // ReleaseFast only, and a bench step has no business rebuilding the server.
    const install_graph_diff = b.addInstallArtifact(graph_diff, .{});
    // Also part of the default install, so `zig build -Doptimize=ReleaseFast`
    // refreshes `zig-out/bin/graph-diff` along with everything else. Without
    // this it was only ever written by `zig build graph-diff`, and a run that
    // invoked the binary by path got whichever build happened to be there.
    b.installArtifact(graph_diff);

    const run_graph_diff = b.addRunArtifact(graph_diff);
    run_graph_diff.step.dependOn(&install_graph_diff.step);
    run_graph_diff.addPassthruArgs();
    const graph_diff_step = b.step("graph-diff", "Compare N builds of one corpus (findings 34)");
    graph_diff_step.dependOn(&run_graph_diff.step);

    // Its own root, like `bench/micro/`, so its tests need their own step or
    // they are never run. Built at `-Doptimize`, so in the default Debug the
    // diff's assertions are live.
    test_step.dependOn(&b.addRunArtifact(roots.tests(b, "bench/graphdiff/main.zig")).step);

    // ---------------------------------------------------------------------
    // §6.6.5 / §9, `zig build bench-isa` produces the whole matrix from one
    // source tree. Each arm is a separate ReleaseFast binary; the only variable
    // is the ISA.
    // ---------------------------------------------------------------------
    const isa_step = b.step("bench-isa", "Build the forced-ISA benchmark matrix (§7.5)");
    const isa_list_step = b.step("isa-list", "List the ISA build arms and what they isolate");
    // The probes alone, for `dump_asm.py --check`: the gate diffs `docs/asm/`
    // without building eight servers and eight bench drivers.
    const asm_probe_step = b.step("asm-probes", "Build only the per-arm disassembly probes (§6.6.3)");

    for (isa_matrix) |isa| {
        var q: std.Target.Query = .{
            .cpu_arch = .x86_64,
            .os_tag = .linux,
            .abi = .gnu,
        };
        if (isa.model) |m| q.cpu_model = .{ .explicit = m };
        for (isa.add) |f| q.cpu_features_add.addFeature(@backingInt(f));
        for (isa.sub) |f| q.cpu_features_sub.addFeature(@backingInt(f));

        const isa_target = b.resolveTargetQuery(q);

        // Same helper as the native build, so an option added there is
        // defined here too: the arms once lacked `optimize_mode` and every
        // one of them failed to compile the moment `main.zig` read it.
        const isa_options_mod = buildOptions(b, .{
            .qdrant_version = qdrant_version,
            .force_isa = .auto,
            .isa_build_name = isa.name,
            // The ISA arms vary one thing, the instruction set. They take the
            // run's visited set so a kernel matrix is not also a data-structure
            // matrix.
            .visited_set = visited_set,
            .live_insert = live_insert,
            .optimize = .fast,
        });

        const isa_mod = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = isa_target,
            .optimize = .fast,
            .imports = &.{
                .{ .name = "build_options", .module = isa_options_mod },
            },
        });

        const isa_bench = b.addExecutable(.{
            .name = b.fmt("bench-micro-{s}", .{isa.name}),
            .root_module = b.createModule(.{
                .root_source_file = b.path("bench/micro/main.zig"),
                .target = isa_target,
                .optimize = .fast,
                .imports = &.{
                    .{ .name = "strawmann", .module = isa_mod },
                    .{ .name = "build_options", .module = isa_options_mod },
                },
            }),
        });

        const isa_server = b.addExecutable(.{
            .name = b.fmt("strawmann-{s}", .{isa.name}),
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/main.zig"),
                .target = isa_target,
                .optimize = .fast,
                .imports = &.{
                    .{ .name = "strawmann", .module = isa_mod },
                    .{ .name = "build_options", .module = isa_options_mod },
                },
            }),
        });

        // §6.6.3, the disassembly probe, one per arm. Kernels are re-exported
        // as real symbols so `objdump` can find them; without this they inline
        // into their callers and there is nothing to diff.
        const isa_asm = b.addExecutable(.{
            .name = b.fmt("asm-probe-{s}", .{isa.name}),
            .root_module = b.createModule(.{
                .root_source_file = b.path("bench/isa/asm_probe.zig"),
                .target = isa_target,
                .optimize = .fast,
                .imports = &.{
                    .{ .name = "strawmann", .module = isa_mod },
                    .{ .name = "build_options", .module = isa_options_mod },
                },
            }),
        });

        // Install into a per-arm subdirectory so the matrix runner can find
        // them by name and so two arms can never overwrite each other.
        const install_bench = b.addInstallArtifact(isa_bench, .{
            .dest_dir = .{ .override = .{ .custom = b.fmt("isa/{s}", .{isa.name}) } },
        });
        const install_server = b.addInstallArtifact(isa_server, .{
            .dest_dir = .{ .override = .{ .custom = b.fmt("isa/{s}", .{isa.name}) } },
        });
        const install_asm = b.addInstallArtifact(isa_asm, .{
            .dest_dir = .{ .override = .{ .custom = b.fmt("isa/{s}", .{isa.name}) } },
        });
        isa_step.dependOn(&install_bench.step);
        isa_step.dependOn(&install_server.step);
        isa_step.dependOn(&install_asm.step);
        asm_probe_step.dependOn(&install_asm.step);

        const echo = b.addSystemCommand(&.{ "printf", "  %-16s %s\n", isa.name, isa.doc });
        isa_list_step.dependOn(&echo.step);
    }

    // ---------------------------------------------------------------------
    // §6.6.3 / §11, disassembly of every hot loop is checked into docs/asm/
    // and diffed in CI. "A silent change in vectorisation is a regression even
    // if the wall-clock didn't move on the current host."
    // ---------------------------------------------------------------------
    const asm_step = b.step("asm", "Regenerate docs/asm/ disassembly of the hot loops");
    const asm_cmd = b.addSystemCommand(&.{"bench/isa/dump_asm.py"});
    asm_cmd.step.dependOn(asm_probe_step);
    asm_step.dependOn(&asm_cmd.step);
}
