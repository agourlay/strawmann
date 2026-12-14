//! The collection-config messages of §12: what `CreateCollection` carries
//! (vector, sparse and HNSW parameters) and the status a collection reports.
//! Split out of `messages.zig`, which re-exports every public name here.

const std = @import("std");
const wire = @import("../wire.zig");
const Reader = wire.Reader;
const errs = @import("decode_error.zig");
const DecodeError = errs.DecodeError;
const unimplemented = errs.unimplemented;
const invalidArgument = errs.invalidArgument;

pub const CollectionStatus = enum(u32) {
    unknown = 0,
    /// §2: "After upload, bfb polls `collection_info` once per second and
    /// requires `status == Green` **three consecutive times**."
    green = 1,
    yellow = 2,
    red = 3,
    grey = 4,
};

// There is no `OptimizerStatus` enum here. One was declared, and it was wrong:
// qdrant's `optimizer_status` is a *message*, `{ bool ok = 1; string error = 2; }`,
// which is what `getCollectionInfo` writes. Nothing referenced the enum, so
// nothing ever contradicted it, and a declaration that misdescribes the wire
// format is worse than no declaration at all.

// `ProductQuantization.CompressionRatio` lives in `quant/quant.zig` beside the
// mode it parameterises, with its wire mapping on it, exactly as `Metric` keeps
// `fromProto`/`toProto` in `dist/metric.zig`. Nothing in `quant/` may depend on
// this file.

/// `VectorParams { uint64 size = 1; Distance distance = 2; HnswConfigDiff hnsw_config = 3;
///                 QuantizationConfig quantization_config = 4; bool on_disk = 5 [deprecated];
///                 Datatype datatype = 6; MultiVectorConfig multivector_config = 7;
///                 Memory memory = 8; }`
///
/// Both placement fields are decoded, because Qdrant still accepts both and
/// bfb's client version decides which one it sends. `on_disk` is deprecated
/// upstream in favour of `memory`, and when both arrive `memory` wins
/// (`Memory::resolve`: "the explicit parameter always wins").
///
/// Both cross this boundary as they arrive on the wire, like `Distance`:
/// `storage.Placement.resolve` interprets them, and nothing in `proto/` depends
/// on `core/`.
pub const VectorParams = struct {
    size: u64 = 0,
    distance: i32 = 0,
    /// Deprecated upstream. `null` means the client did not send it, which is
    /// not the same as `false` — absent means "use the default placement",
    /// `false` means "Cached", and collapsing the two would silently move
    /// every collection off the pinned default.
    on_disk: ?bool = null,
    /// `Memory` enum value as received; 0 (`MemoryUnknown`) is treated as
    /// absent, exactly as an unset optional proto field would be.
    memory: i32 = 0,
    datatype: i32 = 0,
    hnsw_m: ?u64 = null,
    hnsw_ef_construct: ?u64 = null,
    hnsw_full_scan_threshold: ?u64 = null,
    hnsw_payload_m: ?u64 = null,
    /// The nested `hnsw_config`'s graph placement, as sent
    /// (`HnswConfigDiff.on_disk` and `.memory`).
    hnsw_on_disk: ?bool = null,
    hnsw_memory: i32 = 0,
    quantization_raw: ?[]const u8 = null,
    /// `MultiVectorConfig { MultiVectorComparator comparator = 1; }`, the
    /// comparator as received (MaxSim is 0), when the field was sent.
    multivector_comparator: ?i32 = null,

    pub fn decode(r: *Reader) DecodeError!VectorParams {
        var out: VectorParams = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.size = try r.varint(),
                2 => out.distance = @bitCast(try r.varint32()),
                3 => {
                    var sub = try r.nested();
                    const h = try HnswConfigDiff.decode(&sub);
                    out.hnsw_m = h.m;
                    out.hnsw_ef_construct = h.ef_construct;
                    out.hnsw_full_scan_threshold = h.full_scan_threshold;
                    out.hnsw_payload_m = h.payload_m;
                    out.hnsw_on_disk = h.on_disk;
                    out.hnsw_memory = h.memory;
                },
                4 => out.quantization_raw = try r.bytes(),
                5 => out.on_disk = try r.boolean(),
                6 => out.datatype = @bitCast(try r.varint32()),
                7 => {
                    var sub = try r.nested();
                    var comparator: i32 = 0;
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        if (st.field == 1) comparator = @bitCast(try sub.varint32()) else try sub.skip(st.wire_type);
                    }
                    out.multivector_comparator = comparator;
                },
                8 => out.memory = @bitCast(try r.varint32()),
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

/// One `SparseVectorConfig.map` entry: `{ string key = 1; SparseVectorParams
/// value = 2; }`, with `SparseVectorParams { optional SparseIndexConfig index
/// = 1; optional Modifier modifier = 2; }` and `SparseIndexConfig {
/// full_scan_threshold = 1; on_disk = 2; datatype = 3; memory = 4; }`
/// (VERIFIED, collections.proto at Qdrant dev 4f4580b8c).
pub const SparseVectorEntry = struct {
    name: []const u8 = &.{},
    modifier: u64 = 0,
    datatype: u64 = 0,
    /// `on_disk: true` or any `memory`: a placement the index does not have.
    placement_requested: bool = false,

    pub fn decode(r: *Reader) DecodeError!SparseVectorEntry {
        var out: SparseVectorEntry = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.name = try r.bytes(),
                2 => {
                    var p = try r.nested();
                    while (!p.atEnd()) {
                        const pt = try p.tag();
                        switch (pt.field) {
                            1 => {
                                var ix = try p.nested();
                                while (!ix.atEnd()) {
                                    const it = try ix.tag();
                                    switch (it.field) {
                                        // `full_scan_threshold`: when Qdrant scans
                                        // instead of using postings, which here
                                        // are always exact and always used.
                                        2 => out.placement_requested = out.placement_requested or try ix.boolean(),
                                        3 => out.datatype = try ix.varint(),
                                        4 => out.placement_requested = out.placement_requested or (try ix.varint()) != 0,
                                        else => try ix.skip(it.wire_type),
                                    }
                                }
                            },
                            2 => out.modifier = try p.varint(),
                            else => try p.skip(pt.wire_type),
                        }
                    }
                },
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

pub const HnswConfigDiff = struct {
    m: ?u64 = null, // 1
    ef_construct: ?u64 = null, // 2
    full_scan_threshold: ?u64 = null, // 3
    /// `optional uint64 payload_m = 6`: M of the payload-block links
    /// (`index/payload_links.zig`); absent means `m`, as in Qdrant.
    payload_m: ?u64 = null, // 6
    /// `bool on_disk = 5 [deprecated]` and `Memory memory = 8`: where the graph
    /// itself lives (`core.collection.Config.graph_placement`). `memory == 0`
    /// is `MemoryUnknown`, which the proto uses for "unset".
    on_disk: ?bool = null, // 5
    memory: i32 = 0, // 8

    pub fn decode(r: *Reader) DecodeError!HnswConfigDiff {
        var out: HnswConfigDiff = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.m = try r.varint(),
                2 => out.ef_construct = try r.varint(),
                3 => out.full_scan_threshold = try r.varint(),
                5 => out.on_disk = try r.boolean(),
                6 => out.payload_m = try r.varint(),
                8 => out.memory = @bitCast(try r.varint32()),
                // Accepted and inert, each for a stated reason rather than by
                // default (§1's rule is that a knob we do not honour must not
                // change the answer):
                //   4 `max_indexing_threads`: how many cores the build uses,
                //     which is `--build-threads` here (a server flag, not a
                //     per-collection one) and does not change what a query
                //     returns;
                //   7 `inline_storage`: whether vectors are stored inline
                //     with the links, a graph layout knob, and §6.5 fixes the
                //     layout.
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

/// `CreateCollection`, decoded: the wire shape and the refusals that are
/// about the shape (a second space, a sharded request, a sparse index option
/// this engine does not have). What the values mean for this server, its
/// limits, placements and the quantization config, is the API layer's
/// (`api.collections.createCollection`).
pub const CreateCollection = struct {
    name: []const u8 = &.{},
    /// The one dense space's parameters, as sent; `vectorParams` merges the
    /// collection-level config under them.
    params: ?VectorParams = null,
    /// One dense space may be named (`params_map` with one entry), and one
    /// sparse space may sit beside it (`core/sparse.zig`). Both borrow the
    /// request frame; `Collection.init` copies them.
    dense_name: []const u8 = "",
    sparse_name: ?[]const u8 = null,
    /// The sparse space's `Modifier`: `Idf` (1) rather than `None` (0).
    sparse_idf: bool = false,
    // The collection-level `hnsw_config` (field 4) and `quantization_config`
    // (field 14). bfb puts *both* here (`from_args.rs`: `.hnsw_config(...)`,
    // `.quantization_config(...)` on the `CreateCollectionBuilder`), and so
    // does the conformance harness; the `VectorParams`-nested copies are what
    // a per-vector override looks like. An earlier version read only the
    // nested ones, so `--quantization scalar` built an fp32 collection and
    // `--hnsw-m 32` built at M=16, and nothing on the wire said so: the create
    // succeeded, the status went Green, and the numbers were for a different
    // configuration than the one on the results row.
    hnsw: ?HnswConfigDiff = null,
    quantization_raw: ?[]const u8 = null,
    deleted_threshold: f64 = 0.2,
    vacuum_min_vector_number: u64 = 1000,

    pub fn decode(r: *Reader) DecodeError!CreateCollection {
        var out: CreateCollection = .{};
        var saw_named_vectors = false;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.name = try r.bytes(),
                // `optional HnswConfigDiff hnsw_config = 4` (VERIFIED,
                // collections.proto).
                4 => {
                    var sub = try r.nested();
                    out.hnsw = try HnswConfigDiff.decode(&sub);
                },
                // `optional OptimizersConfigDiff optimizers_config = 6`. Two of its
                // fields apply: `deleted_threshold = 1` and
                // `vacuum_min_vector_number = 2` (VERIFIED, collections.proto),
                // the vacuum's trigger (`core.collection.vacuumDue`). The rest
                // tune Qdrant's segment optimiser, and strawmann has one segment
                // and no optimiser (§2's declared gap); none changes what a query
                // returns, and refusing them would refuse every bfb run, which
                // sends the message unconditionally.
                6 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const ot = try sub.tag();
                        switch (ot.field) {
                            1 => out.deleted_threshold = try sub.double(),
                            2 => out.vacuum_min_vector_number = try sub.varint(),
                            else => try sub.skip(ot.wire_type),
                        }
                    }
                    if (!(out.deleted_threshold >= 0 and out.deleted_threshold <= 1))
                        return invalidArgument("optimizers_config.deleted_threshold must be in [0, 1]");
                },
                // VERIFIED against the generated qdrant-client: `vectors_config` is
                // field **10** on CreateCollection, not 6. With the wrong number
                // the field is skipped as unknown and every create fails with
                // "vectors_config.params is required", which is at least loud.
                10 => {
                    var sub = try r.nested();
                    // VectorsConfig { oneof { VectorParams params = 1;
                    //                         VectorParamsMap params_map = 2; } }
                    while (!sub.atEnd()) {
                        const vt = try sub.tag();
                        switch (vt.field) {
                            1 => {
                                var p = try sub.nested();
                                out.params = try VectorParams.decode(&p);
                            },
                            2 => {
                                // `VectorParamsMap { map<string, VectorParams> map = 1; }`.
                                // One named dense space is the single space under
                                // a name (bfb's prefetch stages need one); two or
                                // more are refused, as is a second space of any kind.
                                var pm = try sub.nested();
                                while (!pm.atEnd()) {
                                    const et = try pm.tag();
                                    if (et.field != 1) {
                                        try pm.skip(et.wire_type);
                                        continue;
                                    }
                                    if (out.params != null) saw_named_vectors = true;
                                    var entry = try pm.nested();
                                    while (!entry.atEnd()) {
                                        const ft = try entry.tag();
                                        switch (ft.field) {
                                            1 => out.dense_name = try entry.bytes(),
                                            2 => {
                                                var vp = try entry.nested();
                                                out.params = try VectorParams.decode(&vp);
                                            },
                                            else => try entry.skip(ft.wire_type),
                                        }
                                    }
                                }
                            },
                            else => try sub.skip(vt.wire_type),
                        }
                    }
                },
                // §2's deliberate semantic gaps: accepted and ignored, but only at
                // value 1. A sharded or replicated request must not silently run as
                // a single shard. shard_number=7, replication_factor=11.
                7, 11 => {
                    const v = try r.varint();
                    if (v > 1) return unimplemented("sharding and replication (§1 non-goal); only value 1 is supported");
                },
                // `optional QuantizationConfig quantization_config = 14`
                // (VERIFIED, collections.proto).
                14 => out.quantization_raw = try r.bytes(),
                // `optional SparseVectorConfig sparse_vectors_config = 16`
                // (VERIFIED, collections.proto at Qdrant dev 4f4580b8c), whose only
                // field is `map<string, SparseVectorParams> map = 1`. One sparse
                // space (`core/sparse.zig`); a second is refused by name.
                16 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        if (st.field != 1) {
                            try sub.skip(st.wire_type);
                            continue;
                        }
                        if (out.sparse_name != null) return unimplemented("more than one sparse vector space");
                        var entry = try sub.nested();
                        const sp = try SparseVectorEntry.decode(&entry);
                        if (sp.name.len == 0) return invalidArgument("a sparse vector needs a name");
                        if (sp.placement_requested) return unimplemented("sparse index on_disk / memory: the inverted index is always in RAM");
                        if (sp.datatype > 1) return unimplemented("a sparse index datatype other than float32");
                        out.sparse_idf = switch (sp.modifier) {
                            0 => false,
                            1 => true,
                            else => return invalidArgument("unknown sparse modifier"),
                        };
                        out.sparse_name = sp.name;
                    }
                },
                else => try r.skip(t.wire_type),
            }
        }
        if (saw_named_vectors) return unimplemented("more than one dense vector space");
        if (out.sparse_name) |sn| if (std.mem.eql(u8, sn, out.dense_name)) return invalidArgument("a sparse and a dense vector share a name");
        return out;
    }

    /// The dense space's parameters with the collection-level config merged
    /// under them, or null when no `vectors_config.params` was sent.
    ///
    /// Qdrant's precedence (`VectorParams.hnsw_config`: "Configuration of the
    /// HNSW index for this vector; overrides the collection config") is
    /// per-vector over collection, so a nested value wins and the top level
    /// fills in whatever the nested one left unset.
    pub fn vectorParams(self: *const CreateCollection) ?VectorParams {
        var p = self.params orelse return null;
        if (self.hnsw) |h| {
            if (p.hnsw_m == null) p.hnsw_m = h.m;
            if (p.hnsw_ef_construct == null) p.hnsw_ef_construct = h.ef_construct;
            if (p.hnsw_full_scan_threshold == null) p.hnsw_full_scan_threshold = h.full_scan_threshold;
            if (p.hnsw_payload_m == null) p.hnsw_payload_m = h.payload_m;
            // The top-level graph placement, under the nested one as the other
            // knobs are. bfb *always* sends `hnsw_config.on_disk = <--on-disk-index
            // or false>` here (`from_args.rs`:
            // `.on_disk(args.on_disk_index.unwrap_or_default())`), so an explicit
            // `false` is every default run and is read as unstated: the graph
            // stays pinned, strawmANN's default, rather than becoming Qdrant's
            // `Cached` (`Memory::from_on_disk(false)`) under every run on record.
            if (p.hnsw_on_disk == null and p.hnsw_memory == 0) {
                p.hnsw_memory = h.memory;
                if (h.on_disk orelse false) p.hnsw_on_disk = true;
            }
        }
        if (p.quantization_raw == null) p.quantization_raw = self.quantization_raw;
        return p;
    }
};

test "CreateCollection merges the collection-level hnsw config under the per-vector one" {
    var buf: [128]u8 = undefined;
    var w = wire.Writer.init(&buf);
    try w.writeStringField(1, "c");
    const h = try w.beginNested(4, 1);
    try w.writeVarintFieldAlways(1, 32);
    try w.writeVarintFieldAlways(2, 200);
    try w.endNested(h);
    const vc = try w.beginNested(10, 2);
    const p = try w.beginNested(1, 2);
    try w.writeVarintFieldAlways(1, 8);
    const ph = try w.beginNested(3, 1);
    try w.writeVarintFieldAlways(1, 24);
    try w.endNested(ph);
    try w.endNested(p);
    try w.endNested(vc);
    var r = Reader.init(w.written());
    const cc = try CreateCollection.decode(&r);
    try std.testing.expectEqualStrings("c", cc.name);
    const merged = cc.vectorParams().?;
    try std.testing.expectEqual(@as(u64, 8), merged.size);
    try std.testing.expectEqual(@as(?u64, 24), merged.hnsw_m);
    try std.testing.expectEqual(@as(?u64, 200), merged.hnsw_ef_construct);
    try std.testing.expectEqual(@as(?VectorParams, null), (CreateCollection{}).vectorParams());
}
