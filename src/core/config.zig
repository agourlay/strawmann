//! What a collection is configured as, and the states it reports. A leaf:
//! the collection, its index and its snapshot all read these.

const columns = @import("columns.zig");
const dist = @import("../dist/dist.zig");
const quant_mod = @import("../quant/quant.zig");
const sparse_mod = @import("sparse.zig");
const storage = @import("storage.zig");
const strict = @import("strict.zig");

/// Qdrant's `DEFAULT_FULL_SCAN_THRESHOLD` (`lib/segment/src/types.rs`,
/// VERIFIED at v1.19.0), in KB.
pub const default_full_scan_threshold_kb: usize = 10_000;

/// §2: "**`optimizer_status` must be present and `Ok`** in `CollectionInfo`,
/// and `points_count` / `indexed_vectors_count` should be truthful."
/// No `toProto` here. It returned bare 1/2/3 while `proto/messages.zig` defined
/// `CollectionStatus` with exactly those names and values, two spellings of one
/// wire enum in two files with nothing tying them together. The mapping now
/// lives at the API boundary (`api/collections.zig` `collectionStatus`), which is the layer
/// that may name both types: nothing under `core/` depends on `proto/`.
pub const Status = enum {
    green,
    yellow,
    red,
};

/// §2: "We can accept upserts into a flat unindexed buffer, report `Yellow`,
/// run a fully parallel bulk HNSW build, then flip to `Green`."
pub const IndexState = enum(u8) {
    /// No *fresh* graph, and the collection is Yellow. `indexed_vectors_count`
    /// is what the graph searches traverse still covers: 0 when there is none,
    /// its count when there is. `graph` may still be non-null here, when `invalidateIndex`
    /// stepped aside from a published graph for a rebuild, and searches keep
    /// traversing it (`choosePath`): it is still correct for the rows it
    /// covers, only behind on the tail, which `scanPendingTail` serves. Before
    /// this state brute-forced, and W11 spent its whole row in it
    /// (findings 25).
    absent,
    /// A build is running. Yellow; searches traverse the previous graph if
    /// there is one, brute force if there is not.
    building,
    /// Graph published and current to within `rebuild_ratio`. Green.
    ready,
};

pub const Config = struct {
    has_dense: bool = true,
    extra: []const columns.Spec = &.{},
    dim: usize,
    metric: dist.Metric,
    /// What vectors are stored as. §5.4's working-set argument without a
    /// codebook: f16 halves the arena, u8 quarters it. Qdrant's
    /// `VectorParams.datatype`, with Qdrant's semantics (`dist/datatype.zig`).
    datatype: dist.Datatype = .float32,
    capacity: usize,
    /// §6.5 / §12: `hnsw_config { m, ef_construct, full_scan_threshold }`.
    hnsw_m: usize = 16,
    hnsw_ef_construct: usize = 100,
    /// Create-time collection options, also returned by Collections/Get.
    metadata: []const u8 = &.{},
    rescoring: quant_mod.RescoringStrategy = .auto,
    limits: strict.Limits = .{},
    strict_enabled: ?bool = null,
    max_query_limit: ?u32 = null,
    /// The dense space's name: empty for the unnamed default, or the one
    /// name of a single-entry `params_map`. Borrowed until `init` copies it.
    dense_name: []const u8 = "",
    dense_map: bool = false,
    /// A named sparse space beside the dense one (`core/sparse.zig`), and its
    /// modifier. Borrowed until `init` copies it into the space.
    sparse_name: ?[]const u8 = null,
    sparse_modifier: sparse_mod.Modifier = .none,
    sparse_datatype: dist.Datatype = .float32,
    /// Qdrant's `multivector_config` (comparator MaxSim): the dense space
    /// holds sets of `dim`-float sub-vectors (`core/multivector.zig`), scored
    /// by MaxSim. The arena row holds a point's first sub-vector.
    multivector: bool = false,
    /// Qdrant's `HnswConfigDiff.payload_m`: M of the payload-block links
    /// (`buildPayloadLinks`). Null means `hnsw_m`, 0 builds none.
    hnsw_payload_m: ?usize = null,
    /// Qdrant's `HnswConfigDiff.full_scan_threshold`, in kilobytes of vector
    /// storage: below it Qdrant 1.19 answers unfiltered queries with a plain
    /// scan instead of the graph. Applied at the API layer
    /// (`api/plan.zig` `fullScanPreferred`), where the request that could have
    /// asked for `exact` is; the in-process search entry points ignore it so
    /// a unit test of the graph on a small collection tests the graph.
    hnsw_full_scan_threshold_kb: usize = default_full_scan_threshold_kb,
    /// §8.7: "**Seeded RNG** for HNSW level assignment, with the seed recorded
    /// in `meta.json`."
    seed: u64 = 0x57ea3111,
    /// Where the vector arena's bytes live: Qdrant's `VectorParams.memory`,
    /// with Qdrant's three values and Qdrant's resolution order
    /// (`storage.Placement`).
    ///
    /// `pinned` needs no file and is the default. The other two are a mapping
    /// of `<dir>/<name>.vectors.bin`, so `dir` must be set for them; the API
    /// layer refuses the combination rather than silently downgrading, because
    /// a request for `cold` that quietly ran `pinned` would publish a
    /// cold-cache number taken on a warm cache.
    placement: storage.Placement = .pinned,
    /// Where the graph's links live (`mapGraph`): Qdrant's
    /// `HnswConfig.memory`. A mapped placement maps an unnamed file in `dir`.
    graph_placement: storage.Placement = .pinned,
    /// Qdrant's vacuum (`OptimizersConfigDiff.deleted_threshold` and
    /// `vacuum_min_vector_number`, with Qdrant's defaults): rebuild once this
    /// fraction of a graph of at least that many points has been deleted, and
    /// leave the deleted points out of it (`vacuumDue`).
    deleted_threshold: f64 = 0.2,
    vacuum_min_vector_number: usize = 1000,
    /// Where quantized codes live (`quantized.codesPlacement`): Qdrant's
    /// quantization `memory`. A mapped placement maps an unnamed file in `dir`.
    codes_placement: storage.Placement = .pinned,
    /// Whether the quantization was set on the dense vector's own
    /// `VectorParams` (or its update diff) rather than the collection's:
    /// collection info reports it back where it was set, as Qdrant does.
    quant_on_vector: bool = false,
    /// Where a mapped arena's file goes, as `<dir>/<name>.vectors.bin`.
    /// Ignored when `placement` is `pinned`.
    ///
    /// Borrowed, not owned: `Collection` stores this whole `Config`, so the
    /// slice must outlive the collection. The server passes `argv`, which
    /// outlives everything.
    ///
    /// Note this is *not* `persist`'s layout, which is one directory per
    /// collection containing a bare `vectors.bin`. A live arena is one file per
    /// collection in a shared directory, because the server holds many
    /// collections at once and a snapshot holds one. `persist.load` refuses a
    /// mapped placement rather than pretending the two agree.
    dir: ?[]const u8 = null,
    /// §5.5, back the vector arena with 2 MiB pages.
    ///
    /// Declared rather than ambient: §7.1 requires the environment be stated,
    /// and an env var read deep inside the allocator would be exactly the
    /// hidden variable that makes two result rows incomparable. It is a knob so
    /// the two arms of an A/B can run on one binary against one dataset -
    /// comparing separately-built servers confounds page size with everything
    /// else that differed.
    huge_pages: bool = true,
};
