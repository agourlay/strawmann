//! §6.5, bulk HNSW construction, and §8.7's determinism requirement.
//!
//! §6.5: "**Build.** Bulk, post-ingest, all cores. Triggered when a collection
//! transitions out of the ingest phase (status `Yellow` → build → `Green`,
//! which is exactly what bfb's poll loop wants)... Parallel insert with
//! fine-grained per-node locks (or CAS on neighbour arrays). Measure lock
//! contention explicitly; if it shows, partition-then-merge is the fallback."
//!
//! ## Two modes, because §8.7 demands both
//!
//! §8.7 lists three options for reproducible builds and says "Pick (b) as the
//! default with (c) available":
//!
//!   (b) accept nondeterminism but checksum the resulting graph and require the
//!       checksum to be stable for a given (seed, thread count, dataset)
//!   (c) a slow deterministic build mode used only for conformance
//!
//! `buildSerial` is (c). Nodes are inserted in ascending offset order on one
//! thread, so the graph depends only on (seed, dataset), not on thread count,
//! not on scheduling. The conformance harness uses it so that "strawmann
//! disagrees with Qdrant" can never be confused with "strawmann disagrees with
//! itself" (§8.7's opening sentence).
//!
//! `buildParallel` is (b). Insertions run on all cores under per-node locks, so
//! neighbour lists are mutated in arrival order and the graph *is* thread-count
//! dependent. `Graph.checksum` is what turns that from a liability into a
//! testable property.
//!
//! §11 prices this honestly: "Determinism requirement conflicts with the
//! fastest parallel HNSW build, real, and discovered late is expensive...
//! priced into the M3 design." It is priced here: the serial mode is genuinely
//! slower, and the parallel mode genuinely does not reproduce it.

pub const builder = @import("builder.zig");
pub const parallel_build = @import("parallel_build.zig");
pub const repair = @import("repair.zig");

pub const Scorer = builder.Scorer;
pub const Builder = builder.Builder;
pub const BuildOptions = builder.BuildOptions;
pub const insertLive = builder.insertLive;
pub const ParallelStats = parallel_build.ParallelStats;
pub const buildParallel = parallel_build.buildParallel;
pub const extendParallel = parallel_build.extendParallel;
pub const drainLive = parallel_build.drainLive;
pub const repairUnreachable = repair.repairUnreachable;
pub const reachability = repair.reachability;
pub const reached = repair.reached;

test {
    _ = builder;
    _ = parallel_build;
    _ = repair;
    _ = @import("build_test.zig");
}
