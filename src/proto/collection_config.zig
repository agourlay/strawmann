//! The collection-config messages of §12: what `CreateCollection` carries
//! (vector, sparse, HNSW and quantization parameters) and the status a
//! collection reports. Split out of `messages.zig`, which re-exports every
//! public name here. Named spaces use the column specs
//! shared with the collection.

const std = @import("std");
const wire = @import("../wire.zig");
const quant = @import("../quant/quant.zig");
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
/// `storage.Placement.resolve` interprets them, and nothing in this file
/// depends on `core/`.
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
    /// Set by `CreateCollection.vectorParams`: the quantization came from
    /// these params, not from the collection-level config merged under them.
    quantization_on_vector: bool = false,
    /// `MultiVectorConfig { MultiVectorComparator comparator = 1; }`, the
    /// comparator as received (MaxSim is 0), when the field was sent.
    multivector_comparator: ?i32 = null,

    fn plain(self: VectorParams) bool {
        return self.multivector_comparator == null and
            self.quantization_raw == null and (self.memory == 3 or (self.memory == 0 and self.on_disk == null)) and
            self.hnsw_m == null and self.hnsw_on_disk == null and self.hnsw_memory == 0 and
            self.hnsw_ef_construct == null and self.hnsw_full_scan_threshold == null and self.hnsw_payload_m == null;
    }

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
    has_modifier: bool = false,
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
                                        2 => out.placement_requested = (try ix.boolean()) or out.placement_requested,
                                        3 => out.datatype = try ix.varint(),
                                        4 => out.placement_requested = (try ix.varint()) != 0 or out.placement_requested,
                                        else => try ix.skip(it.wire_type),
                                    }
                                }
                            },
                            2 => {
                                out.has_modifier = true;
                                out.modifier = try p.varint();
                            },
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
/// about the shape (a sharded request, a sparse index option
/// this engine does not have). What the values mean for this server, its
/// limits, placements and the quantization config, is the API layer's
/// (`api.collections.createCollection`).
pub const CreateCollection = struct {
    name: []const u8 = &.{},
    rescoring: quant.RescoringStrategy = .auto,
    limits: @import("../core/strict.zig").Limits = .{},
    strict_enabled: ?bool = null,
    max_query_limit: ?u32 = null,
    has_metadata: bool = false,

    /// The primary dense space's parameters, as sent; `vectorParams` merges the
    /// collection-level config under them.
    params: ?VectorParams = null,
    // SAFETY: only entries before extra_len are read.
    extra: [32]@import("../core/columns.zig").Spec = undefined,
    extra_len: usize = 0,
    /// The indexed dense and sparse vector names borrow the
    /// request frame; `Collection.init` copies them.
    dense_name: []const u8 = "",
    dense_map: bool = false,
    sparse_name: ?[]const u8 = null,
    /// The sparse space's `Modifier`: `Idf` (1) rather than `None` (0).
    sparse_idf: bool = false,
    sparse_datatype: @import("../dist/dist.zig").Datatype = .float32,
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

    pub const metadata_field = 18;

    pub fn strictMode(self: *CreateCollection, r: *Reader) DecodeError!void {
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => self.strict_enabled = try r.boolean(),
                2 => self.max_query_limit = std.math.cast(u32, try r.varint()) orelse return invalidArgument("max_query_limit exceeds uint32"),
                // Accepting an unknown constraint would promise enforcement.
                else => if (!(try self.limits.read(t.field, r))) return unimplemented("unknown strict_mode_config constraint"),
            }
        }
    }

    fn appendSpace(self: *CreateCollection, spec: @import("../core/columns.zig").Spec) DecodeError!void {
        if (self.extra_len == self.extra.len) return unimplemented("more than 32 additional vector spaces");
        self.extra[self.extra_len] = spec;
        self.extra_len += 1;
    }

    // A protobuf map has no stable order. Reserve the indexed space for
    // the vector needing storage or index options, whichever arrives first.
    fn addDense(self: *CreateCollection, key: []const u8, params: VectorParams) DecodeError!void {
        if (params.size == 0) return invalidArgument("vector size must be non-zero");
        if (self.params) |current| {
            const promote = !params.plain() or (current.plain() and current.datatype <= 1 and params.datatype > 1);
            const extra = if (promote) current else params;
            if (!extra.plain()) return unimplemented("additional dense spaces require in-memory vectors without custom indexes");
            const dtype = @import("../dist/dist.zig").Datatype.fromProto(extra.datatype) orelse return invalidArgument("unknown datatype");
            const metric = @import("../dist/dist.zig").Metric.fromProto(extra.distance) orelse return invalidArgument("invalid distance");
            try self.appendSpace(.{
                .name = if (promote) self.dense_name else key,
                .kind = .{ .dense = .{ .dim = @intCast(extra.size), .metric = metric, .datatype = dtype } },
            });
            if (!promote) return;
        }
        self.dense_name = key;
        self.params = params;
    }

    pub fn decode(r: *Reader) DecodeError!CreateCollection {
        var out: CreateCollection = .{};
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
                                out.dense_map = true;
                                var pm = try sub.nested();
                                while (!pm.atEnd()) {
                                    const et = try pm.tag();
                                    if (et.field != 1) {
                                        try pm.skip(et.wire_type);
                                        continue;
                                    }
                                    var entry = try pm.nested();
                                    var key: []const u8 = "";
                                    var params: ?VectorParams = null;
                                    while (!entry.atEnd()) {
                                        const ft = try entry.tag();
                                        switch (ft.field) {
                                            1 => key = try entry.bytes(),
                                            2 => {
                                                var vp = try entry.nested();
                                                params = try VectorParams.decode(&vp);
                                            },
                                            else => try entry.skip(ft.wire_type),
                                        }
                                    }
                                    const vp = params orelse return invalidArgument("missing vector parameters");
                                    try out.addDense(key, vp);
                                }
                            },
                            else => try sub.skip(vt.wire_type),
                        }
                    }
                },
                // One shard, one replica and one acknowledgement.
                7, 11, 12 => {
                    const v = try r.varint();
                    if (v == 0) return invalidArgument(switch (t.field) {
                        7 => "shard_number must be at least 1",
                        11 => "replication_factor must be at least 1",
                        else => "write_consistency_factor must be at least 1",
                    });
                    if (v > 1) return unimplemented("sharding and replication (§1 non-goal); only value 1 is supported");
                },
                8 => if (try r.boolean()) return unimplemented("on_disk_payload"),
                15 => if (try r.varint() != 0) return unimplemented("custom sharding_method"),
                19, 20 => {
                    var opts = try r.nested();
                    while (!opts.atEnd()) {
                        const field = try opts.tag();
                        if (field.field != 1) {
                            try opts.skip(field.wire_type);
                            continue;
                        }
                        const memory = try opts.varint();
                        if (memory == 0) continue;
                        if (t.field == 19) return unimplemented("payload.memory");
                        if (memory != 3) return unimplemented("id_tracker.memory other than Pinned");
                    }
                },
                21 => out.rescoring = switch (try r.varint()) {
                    0 => .auto,
                    1 => .by_segment,
                    2 => .by_shard,
                    else => return invalidArgument("unknown rescoring_strategy"),
                },
                17 => {
                    var sub = try r.nested();
                    try out.strictMode(&sub);
                },
                metadata_field => {
                    if (t.wire_type != .length_delimited) return invalidArgument("expected a collection metadata entry");
                    _ = try r.bytes();
                    out.has_metadata = true;
                },
                // `optional QuantizationConfig quantization_config = 14`
                // (VERIFIED, collections.proto).
                14 => out.quantization_raw = try r.bytes(),
                // `optional SparseVectorConfig sparse_vectors_config = 16`
                // (VERIFIED, collections.proto at Qdrant dev 4f4580b8c), whose only
                // field is `map<string, SparseVectorParams> map = 1`. The first
                // uses the inverted index. Additional spaces use exact scans.
                16 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        if (st.field != 1) {
                            try sub.skip(st.wire_type);
                            continue;
                        }
                        var entry = try sub.nested();
                        const sp = try SparseVectorEntry.decode(&entry);
                        if (sp.name.len == 0) return invalidArgument("a sparse vector needs a name");
                        if (sp.placement_requested) return unimplemented("sparse index on_disk / memory: the inverted index is always in RAM");
                        if (sp.datatype > 3) return invalidArgument("sparse vectors do not support this datatype");
                        const datatype = @import("../dist/dist.zig").Datatype.fromProto(@intCast(sp.datatype)).?;
                        if (sp.modifier > 1) return invalidArgument("unknown sparse modifier");
                        if (out.sparse_name) |current| {
                            if (sp.modifier == 0 and datatype == .float32) {
                                try out.appendSpace(.{ .name = sp.name, .kind = .sparse });
                                continue;
                            }
                            if (out.sparse_idf or out.sparse_datatype != .float32) return unimplemented("multiple sparse spaces with custom indexing");
                            try out.appendSpace(.{ .name = current, .kind = .sparse });
                        }
                        out.sparse_datatype = datatype;
                        out.sparse_idf = sp.modifier == 1;
                        out.sparse_name = sp.name;
                    }
                },
                else => try r.skip(t.wire_type),
            }
        }
        for (out.extra[0..out.extra_len], 0..) |spec, i| {
            if (std.mem.eql(u8, spec.name, out.dense_name)) return invalidArgument("duplicate vector name");
            if (out.sparse_name) |sn| if (std.mem.eql(u8, spec.name, sn)) return invalidArgument("duplicate vector name");
            for (out.extra[0..i]) |earlier| if (std.mem.eql(u8, spec.name, earlier.name)) return invalidArgument("duplicate vector name");
        }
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
        p.quantization_on_vector = p.quantization_raw != null;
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

/// What a `QuantizationConfig` asked for, in the terms the collection stores.
///
/// `quantile` matters only for `.scalar`; it rides along for the other modes
/// at its default so the struct has one shape.
pub const QuantSpec = struct {
    mode: quant.Mode = .none,
    /// `ScalarQuantization.quantile`. Absent means Qdrant's default, which is
    /// **not** bfb's: Qdrant's `quantile: Option<f32>` is documented "If not
    /// set - use the whole range of values" and `EncodedVectorsU8::encode`
    /// falls through to plain min/max when it is `None` (VERIFIED,
    /// `lib/quantization/src/encoded_vectors_u8.rs`). bfb and the conformance
    /// harness both send 0.99 explicitly, so the default only decides what
    /// a bare `ScalarQuantization { type: Int8 }` builds, and it should build
    /// what Qdrant builds.
    quantile: f32 = 1.0,
    /// The codes' placement as sent: `Memory memory` (0 unset) and the
    /// deprecated `always_ram`, resolved by `quantized.codesPlacement`.
    memory: i32 = 0,
    always_ram: ?bool = null,

    /// Reads `always_ram` or `memory` when `field` is one of the two, at the
    /// numbers this variant gives them. False for any other field.
    fn readPlacement(self: *QuantSpec, r: *Reader, field: u32, always_ram_field: u32, memory_field: u32) !bool {
        if (field == always_ram_field) {
            self.always_ram = try r.boolean();
            return true;
        }
        if (field == memory_field) {
            self.memory = @bitCast(try r.varint32());
            return true;
        }
        return false;
    }
};

/// Parse `QuantizationConfig { oneof { ScalarQuantization scalar = 1;
///                                      ProductQuantization product = 2;
///                                      BinaryQuantization binary = 3;
///                                      TurboQuantization turbo = 4; } }`.
///
/// `TurboQuantization turbo = 4` too: §6.7 first excluded the `turbo*`
/// variants, and they are in scope since 2026-09-30 (decisions.md).
///
/// Every sub-message field is read rather than skipped, because each one that
/// is skipped is a knob a client can turn without the engine noticing (§1's
/// silent degradation). `always_ram` and `memory` place the codes
/// (`quantized.codesPlacement`).
pub fn decodeQuantizationConfig(raw: []const u8) DecodeError!QuantSpec {
    return decodeQuantization(raw, false);
}

pub fn decodeQuantization(raw: []const u8, diff: bool) DecodeError!QuantSpec {
    var r = Reader.init(raw);
    // A oneof set twice keeps the last variant, as protobuf decodes it and
    // as every other decoder here does.
    var result: QuantSpec = .{};
    while (!r.atEnd()) {
        const t = r.tag() catch return invalidArgument("malformed quantization_config");
        if (diff and t.field == 3) {
            _ = try r.bytes();
            result = .{};
            continue;
        }
        switch (if (diff and t.field >= 4) t.field - 1 else t.field) {
            1 => {
                // ScalarQuantization { QuantizationType type = 1;
                //                      optional float quantile = 2;
                //                      optional bool always_ram = 3;
                //                      optional Memory memory = 4; }
                var sub = r.nested() catch return invalidArgument("malformed scalar quantization");
                var spec = QuantSpec{ .mode = .scalar };
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return invalidArgument("malformed scalar quantization");
                    if (spec.readPlacement(&sub, st.field, 3, 4) catch return invalidArgument("malformed scalar quantization placement")) continue;
                    switch (st.field) {
                        // `QuantizationType { UnknownQuantization = 0; Int8 = 1; }`:
                        // Int8 is the only member, so nothing to branch on.
                        1 => _ = sub.varint() catch return invalidArgument("malformed scalar quantization type"),
                        2 => {
                            const q = sub.float() catch return invalidArgument("malformed scalar quantization quantile");
                            // Qdrant's `#[validate(range(min = 0.5, max = 1.0))]`
                            // (VERIFIED, `lib/segment/src/types.rs`), and the
                            // same status it answers with. Below 0.5 the two
                            // tails would overlap; above 1 is not a quantile.
                            if (!(q >= 0.5 and q <= 1.0)) {
                                return invalidArgument("quantization_config.scalar.quantile must be between 0.5 and 1.0");
                            }
                            spec.quantile = q;
                        },
                        else => sub.skip(st.wire_type) catch return invalidArgument("malformed scalar quantization"),
                    }
                }
                result = spec;
            },
            2 => {
                // ProductQuantization { CompressionRatio compression = 1;
                //                       optional bool always_ram = 2;
                //                       optional Memory memory = 3; }
                var sub = r.nested() catch return invalidArgument("malformed product quantization");
                // qdrant's default when the field is absent.
                var ratio: quant.CompressionRatio = .x16;
                var spec = QuantSpec{};
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return invalidArgument("malformed product quantization");
                    if (spec.readPlacement(&sub, st.field, 2, 3) catch return invalidArgument("malformed product quantization placement")) continue;
                    if (st.field == 1) {
                        const v = sub.varint() catch return invalidArgument("malformed compression ratio");
                        ratio = quant.CompressionRatio.fromProto(v) orelse
                            return invalidArgument("unknown product quantization compression ratio");
                    } else sub.skip(st.wire_type) catch return invalidArgument("malformed product quantization");
                }
                spec.mode = .{ .product = ratio };
                result = spec;
            },
            3 => {
                // BinaryQuantization { optional bool always_ram = 1;
                //                      optional BinaryQuantizationEncoding encoding = 2;
                //                      optional BinaryQuantizationQueryEncoding query_encoding = 3;
                //                      optional Memory memory = 4; }
                //
                // Qdrant 1.19's three storage encodings, one, two and one and
                // a half bits (`quant.binary.Encoding`), which bfb reaches as
                // `--quantization binary`, `binary2bit` and `binary1p5bit`.
                // Its `Scalar4Bits`/`Scalar8Bits` asymmetric query encodings
                // are not implemented, and skipping the field would answer
                // them with a query encoded like the rows and publish a
                // comparison against a path that was never built.
                var sub = r.nested() catch return invalidArgument("malformed binary quantization");
                var encoding: quant.binary.Encoding = .one;
                var spec = QuantSpec{};
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return invalidArgument("malformed binary quantization");
                    if (spec.readPlacement(&sub, st.field, 1, 4) catch return invalidArgument("malformed binary quantization placement")) continue;
                    switch (st.field) {
                        2 => {
                            const v = sub.varint() catch return invalidArgument("malformed binary quantization encoding");
                            encoding = quant.binary.Encoding.fromProto(v) orelse
                                return invalidArgument("quantization_config.binary.encoding: unknown encoding");
                        },
                        3 => {
                            // `BinaryQuantizationQueryEncoding { oneof variant { Setting setting = 4; } }`
                            // `Setting { Default = 0; Binary = 1; Scalar4Bits = 2; Scalar8Bits = 3; }`
                            // Default and Binary both mean "the query is
                            // encoded like the rows", which is what §6.7's
                            // XOR + popcount does; the scalar settings are an
                            // asymmetric path this engine does not have.
                            var qe = sub.nested() catch return invalidArgument("malformed binary quantization query_encoding");
                            while (!qe.atEnd()) {
                                const qt = qe.tag() catch return invalidArgument("malformed binary quantization query_encoding");
                                if (qt.field == 4) {
                                    const v = qe.varint() catch return invalidArgument("malformed binary quantization query_encoding");
                                    if (v > 1) return unimplemented("quantization_config.binary.query_encoding: only Default/Binary is implemented; Scalar4Bits and Scalar8Bits asymmetric query encodings are not");
                                } else qe.skip(qt.wire_type) catch return invalidArgument("malformed binary quantization query_encoding");
                            }
                        },
                        else => sub.skip(st.wire_type) catch return invalidArgument("malformed binary quantization"),
                    }
                }
                spec.mode = .{ .binary = encoding };
                result = spec;
            },
            4 => {
                // TurboQuantization { optional bool always_ram = 1;
                //                     optional TurboQuantBitSize bits = 2;
                //                     optional Memory memory = 3; }
                // In scope since 2026-09-30 (§6.7, `quant/turbo.zig`). Bits4
                // when absent, as Qdrant's `bits.unwrap_or_default()`.
                var sub = r.nested() catch return invalidArgument("malformed turbo quantization");
                var bits: quant.turbo.Bits = .b4;
                var spec = QuantSpec{};
                while (!sub.atEnd()) {
                    const st = sub.tag() catch return invalidArgument("malformed turbo quantization");
                    if (spec.readPlacement(&sub, st.field, 1, 3) catch return invalidArgument("malformed turbo quantization placement")) continue;
                    if (st.field == 2) {
                        const v = sub.varint() catch return invalidArgument("malformed turbo quantization bits");
                        bits = quant.turbo.Bits.fromProto(v) orelse
                            return invalidArgument("quantization_config.turbo.bits: unknown bit size");
                    } else sub.skip(st.wire_type) catch return invalidArgument("malformed turbo quantization");
                }
                spec.mode = .{ .turbo = bits };
                result = spec;
            },
            else => r.skip(t.wire_type) catch return invalidArgument("malformed quantization_config"),
        }
    }
    return result;
}

test "a quantization_config set twice keeps the last variant" {
    var buf: [64]u8 = undefined;
    var w = wire.Writer.init(&buf);
    const scalar = try w.beginNested(1, 1);
    try w.writeVarintField(1, 1);
    try w.endNested(scalar);
    const binary = try w.beginNested(3, 1);
    try w.endNested(binary);
    const parsed = try decodeQuantizationConfig(w.written());
    try std.testing.expect(parsed.mode == .binary);
}
