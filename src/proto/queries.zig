const std = @import("std");
const wire = @import("../wire.zig");
const value_mod = @import("../core/value.zig");
const cfilter = @import("../core/filter.zig");
const filter = @import("filter.zig");
const Reader = wire.Reader;
const Writer = wire.Writer;
const errs = @import("decode_error.zig");
const DecodeError = errs.DecodeError;
const unimplemented = errs.unimplemented;
const invalidArgument = errs.invalidArgument;
const vector_mod = @import("vectors.zig");
const packedBytes = vector_mod.packedBytes;
const DenseVector = vector_mod.DenseVector;
const SparseVector = vector_mod.SparseVector;
const MultiDenseVector = vector_mod.MultiDenseVector;
const RepeatedField = vector_mod.RepeatedField;
const decodeFilter = filter.decodeFilter;
const readTimestampBound = filter.readTimestampBound;

/// `PointId { oneof point_id_options { uint64 num = 1; string uuid = 2; } }`
///
/// §2: "**Point IDs** may be `num` (u64) or `uuid` (string), `--uuids`
/// switches. Both must map to a dense internal `u32` offset."
pub const PointId = union(enum) {
    num: u64,
    uuid: []const u8,

    pub fn decode(r: *Reader) DecodeError!PointId {
        var result: ?PointId = null;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => result = .{ .num = try r.varint() },
                2 => result = .{ .uuid = try r.bytes() },
                else => try r.skip(t.wire_type),
            }
        }
        return result orelse DecodeError.InvalidArgument;
    }

    pub fn encode(self: PointId, w: *Writer) Writer.Error!void {
        switch (self) {
            // `Always` because a oneof member at its default value must still
            // be present on the wire, `PointId{num: 0}` is point zero, not an
            // absent ID.
            .num => |v| try w.writeVarintFieldAlways(1, v),
            .uuid => |s| {
                try w.tag(2, .length_delimited);
                try w.varint(s.len);
                try w.raw(s);
            },
        }
    }
};
/// `OrderBy { string key = 1; optional Direction direction = 2; optional
/// StartFrom start_from = 3; }`, `enum Direction { Asc = 0; Desc = 1; }` and
/// `StartFrom { oneof value { double float = 1; int64 integer = 2;
/// google.protobuf.Timestamp timestamp = 3; string datetime = 4; } }`
/// (VERIFIED, points.proto at dee95af44). An unknown direction is ascending,
/// as Qdrant's conversion has it ("Invalid values silently converted to
/// None"). A datetime start is its microseconds, the key Qdrant's datetime
/// index orders by (`DateTimeWrapper::timestamp`). The key is a path, checked
/// where it is used.
pub const OrderBy = struct {
    key: []const u8 = &.{},
    desc: bool = false,
    start: ?value_mod.OrderValue = null,

    pub fn decode(r: *Reader) DecodeError!OrderBy {
        var out: OrderBy = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.key = try r.bytes(),
                2 => out.desc = (try r.varint()) == 1,
                3 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        switch (st.field) {
                            1 => out.start = .{ .float = try sub.double() },
                            2 => out.start = .{ .int = @bitCast(try sub.varint()) },
                            3 => out.start = .{ .int = micros(try readTimestampBound(&sub, st.wire_type)) },
                            4 => {
                                const at = value_mod.parseDatetime(try sub.bytes()) orelse
                                    return invalidArgument("Malformed datetime");
                                out.start = .{ .int = micros(at) };
                            },
                            else => try sub.skip(st.wire_type),
                        }
                    }
                },
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }

    fn micros(at: value_mod.Instant) i64 {
        return at.secs *% 1_000_000 +% at.micros;
    }
};
/// All, majority and quorum coincide for a single replica.
pub fn readConsistency(r: *Reader) DecodeError!void {
    var sub = try r.nested();
    while (!sub.atEnd()) {
        const t = try sub.tag();
        switch (t.field) {
            1 => if (try sub.varint() > 2) return invalidArgument("unknown read_consistency type"),
            // Qdrant clamps a valid factor to the replica count
            // (execute_read_operation.rs). This collection has one.
            2 => if (try sub.varint() == 0) return invalidArgument("read_consistency.factor must be at least 1"),
            else => try sub.skip(t.wire_type),
        }
    }
}

/// Scroll, Count and Get treat zero as an unset timeout.
pub fn readTimeout(r: *Reader) DecodeError!?u64 {
    const seconds = try r.varint();
    return if (seconds == 0) null else seconds;
}

pub fn queryTimeout(r: *Reader) DecodeError!u64 {
    const seconds = try r.varint();
    if (seconds == 0) return invalidArgument("timeout must be at least 1");
    return seconds;
}

fn withPrefetchScores(r: *Reader) DecodeError!bool {
    var sub = try r.nested();
    var enabled = false;
    while (!sub.atEnd()) {
        const t = try sub.tag();
        if (t.field == 1) enabled = try sub.boolean() else try sub.skip(t.wire_type);
    }
    return enabled;
}

/// `SearchParams { uint64 hnsw_ef = 1; bool exact = 2;
///                 QuantizationSearchParams quantization = 3;
///                 bool indexed_only = 4; }`
pub const SearchParams = struct {
    idf_corpus: ?[]const u8 = null,
    hnsw_ef: ?u64 = null,
    exact: bool = false,
    indexed_only: bool = false,
    /// Absent leaves the planner alone. Zero disables its two-hop walk.
    acorn_max_selectivity: ?f64 = null,
    quantization: QuantizationSearchParams = .{},

    pub fn decode(r: *Reader) DecodeError!SearchParams {
        var out: SearchParams = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.hnsw_ef = try r.varint(),
                2 => out.exact = try r.boolean(),
                3 => {
                    var sub = try r.nested();
                    out.quantization = try QuantizationSearchParams.decode(&sub);
                },
                4 => out.indexed_only = try r.boolean(),
                5 => {
                    var acorn = try r.nested();
                    var enable = false;
                    var maximum: f64 = 0.4;
                    while (!acorn.atEnd()) {
                        const field = try acorn.tag();
                        switch (field.field) {
                            1 => enable = try acorn.boolean(),
                            2 => maximum = try acorn.double(),
                            else => try acorn.skip(field.wire_type),
                        }
                    }
                    if (!(maximum >= 0 and maximum <= 1)) return invalidArgument("params.acorn.max_selectivity must be in [0, 1]");
                    out.acorn_max_selectivity = if (enable) maximum else 0;
                },
                6 => {
                    var idf = try r.nested();
                    while (!idf.atEnd()) {
                        const field = try idf.tag();
                        if (field.field == 1) out.idf_corpus = try idf.bytes() else try idf.skip(field.wire_type);
                    }
                },
                7 => return unimplemented("params.max_sparse_dims"),
                else => try r.skip(t.wire_type),
            }
        }
        if (out.hnsw_ef == 0) return invalidArgument("hnsw_ef must be at least 1");
        return out;
    }
};

/// `QuantizationSearchParams { bool ignore = 1; bool rescore = 2;
///                             double oversampling = 3; }`
///
/// Note `rescore` and `oversampling` are proto3 `optional` in Qdrant, so
/// absence is meaningful: absent means "use the collection default", not
/// "false"/"1.0". Collapsing that distinction would silently change what
/// `--quantization-rescore` does.
pub const QuantizationSearchParams = struct {
    ignore: ?bool = null,
    rescore: ?bool = null,
    oversampling: ?f64 = null,

    pub fn decode(r: *Reader) DecodeError!QuantizationSearchParams {
        var out: QuantizationSearchParams = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.ignore = try r.boolean(),
                2 => out.rescore = try r.boolean(),
                3 => {
                    const factor = try r.double();
                    // Written to refuse NaN too.
                    if (!(factor >= 1)) return invalidArgument("quantization oversampling must be at least 1.0");
                    out.oversampling = factor;
                },
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

/// `VectorInput { oneof { PointId id = 1; DenseVector dense = 2;
///                        SparseVector sparse = 3; MultiDenseVector multi_dense = 4;
///                        Document = 5; Image = 6; InferenceObject = 7; } }`
///
/// VERIFIED against the generated client: `id` is 1 and `dense` is **2**. The
/// natural guess, dense first, is wrong, and gets every query rejected as
/// "query.nearest.dense is required" while the vector sits in the frame under
/// a tag the decoder skipped.
pub const VectorInput = union(enum) {
    /// Neither field was sent.
    none,
    dense: DenseVector,
    /// A sparse query, for the sparse space `using` names.
    sparse: SparseVector,
    /// A multivector query, scored by MaxSim.
    multi: MultiDenseVector,
    /// Resolve a live point in the query vector space.
    id: PointId,

    pub fn decode(r: *Reader) DecodeError!VectorInput {
        // A oneof keeps the last of its fields on the wire.
        var out: VectorInput = .none;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => {
                    var sub = try r.nested();
                    out = .{ .id = try PointId.decode(&sub) };
                },
                2 => {
                    var sub = try r.nested();
                    out = .{ .dense = try DenseVector.decode(&sub) };
                },
                3 => {
                    var sub = try r.nested();
                    out = .{ .sparse = try SparseVector.decode(&sub) };
                },
                4 => {
                    var sub = try r.nested();
                    out = .{ .multi = try MultiDenseVector.decode(&sub) };
                },
                5 => return unimplemented("Document inference queries"),
                6 => return unimplemented("Image inference queries"),
                7 => return unimplemented("Object inference queries"),
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

/// `Query { oneof variant { VectorInput nearest = 1; RecommendInput recommend = 2;
///          DiscoverInput discover = 3; ContextInput context = 4;
///          OrderByInput order_by = 5; Fusion fusion = 6; uint32 sample = 7;
///          Formula formula = 8; NearestInputWithMmr nearest_with_mmr = 9; } }`
///
/// §2: "We need `QueryPoints` with `query = Query{ nearest: VectorInput{ dense } }`
/// ... Everything else in the `Query` oneof → `UNIMPLEMENTED`."
/// `TextQuery { string query = 1; oneof scoring { Bm25Params bm25 = 2; } }` and
/// `Bm25Params { optional float k = 1; optional float b = 2; }` (VERIFIED,
/// points.proto at Qdrant 1cb0f1800): BM25 over the text index of the payload
/// field the request's `using` names (decisions.md, 2026-10-07). qdrant#11012
/// nested the scorer's params at field 4 and reserved the flat `k = 2`,
/// `b = 3`; qdrant#11112 then renumbered the oneof to 2, unreleased either way.
/// Field 2 is read only as the message it now is: an old client's flat `k`
/// there is a fixed32 and is skipped, as are `b = 3` and `bm25 = 4`, so a
/// client on either old proto gets the defaults from both engines alike.
pub const TextQuery = struct {
    query: []const u8 = &.{},
    k: ?f32 = null,
    b: ?f32 = null,

    pub fn decode(r: *Reader) DecodeError!TextQuery {
        var out: TextQuery = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.query = try r.bytes(),
                2 => {
                    if (t.wire_type != .length_delimited) {
                        try r.skip(t.wire_type);
                        continue;
                    }
                    // A oneof of one message: the last on the wire wins whole.
                    out.k = null;
                    out.b = null;
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        switch (st.field) {
                            1 => out.k = try sub.float(),
                            2 => out.b = try sub.float(),
                            else => try sub.skip(st.wire_type),
                        }
                    }
                },
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

/// `NearestInputWithMmr { VectorInput nearest = 1; Mmr mmr = 2; }` and
/// `Mmr { optional float diversity = 2; optional uint32 candidates_limit = 3; }`
/// (VERIFIED, points.proto at dee95af44).
pub const Mmr = struct {
    nearest: VectorInput = .none,
    diversity: ?f32 = null,
    candidates_limit: ?u32 = null,

    pub fn decode(r: *Reader) DecodeError!Mmr {
        var out: Mmr = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => {
                    var sub = try r.nested();
                    out.nearest = try VectorInput.decode(&sub);
                },
                2 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        switch (st.field) {
                            2 => out.diversity = try sub.float(),
                            3 => out.candidates_limit = std.math.cast(u32, try sub.varint()) orelse return DecodeError.InvalidVarint,
                            else => try sub.skip(st.wire_type),
                        }
                    }
                },
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

/// The most prefetch stages one query may fuse here. Qdrant sets none; past
/// this a query is refused by name rather than truncated.
pub const max_prefetch = 8;

/// `Query.fusion = 6` (`enum Fusion { RRF = 0; DBSF = 1; }`), `Query.rrf = 10`
/// (`Rrf { optional uint32 k = 1; repeated float weights = 2; }`) and
/// `Query.dbsf = 13` (`Dbsf { repeated float weights = 1; }`), VERIFIED in
/// points.proto at Qdrant dev 4f4580b8c.
pub const Fusion = struct {
    kind: Kind,
    /// RRF's `k`; null is Qdrant's `DEFAULT_RRF_K`.
    k: ?u32 = null,
    weights: [max_prefetch]f32 = @splat(0),
    weights_len: usize = 0,

    pub const Kind = enum { rrf, dbsf };

    fn addWeights(self: *Fusion, r: *Reader, wt: wire.WireType) DecodeError!void {
        if (wt == .fixed32) return self.addWeight(try r.float());
        const raw = try packedBytes(r, wt, "unpacked fusion weights");
        if (raw.len % 4 != 0) return invalidArgument("fusion weights are not whole floats");
        var i: usize = 0;
        while (i < raw.len) : (i += 4) try self.addWeight(@bitCast(std.mem.readInt(u32, raw[i..][0..4], .little)));
    }

    fn addWeight(self: *Fusion, w: f32) DecodeError!void {
        if (self.weights_len == max_prefetch) return unimplemented("more than 8 prefetch stages");
        self.weights[self.weights_len] = w;
        self.weights_len += 1;
    }

    pub fn weightsSlice(self: *const Fusion) ?[]const f32 {
        return if (self.weights_len == 0) null else self.weights[0..self.weights_len];
    }
};

pub const Examples = struct {
    kind: enum { average, best, sum, discover, context },
    raw: []const u8,

    fn decode(field: u32, raw: []const u8) DecodeError!Examples {
        var result: Examples = .{ .raw = raw, .kind = switch (field) {
            2 => .average,
            3 => .discover,
            4 => .context,
            else => unreachable,
        } };
        if (field == 2) {
            var r = Reader.init(raw);
            while (!r.atEnd()) {
                const t = try r.tag();
                if (t.field == 3) {
                    result.kind = switch (try r.varint()) {
                        0 => .average,
                        1 => .best,
                        2 => .sum,
                        else => return invalidArgument("unknown recommendation strategy"),
                    };
                } else try r.skip(t.wire_type);
            }
        }
        return result;
    }
};

pub const Query = union(enum) {
    examples: Examples,
    nearest: VectorInput,
    text: TextQuery,
    fusion: Fusion,
    /// `nearest_with_mmr = 9`.
    mmr: Mmr,
    /// `formula = 8`, the `Formula` message's bytes (`decodeFormula`).
    formula: []const u8,
    /// `sample = 7`, `enum Sample { Random = 0; }`: random points, all scored 1.
    sample,
    /// `order_by = 5`: points by a payload field's values, all scored 1.
    order_by: OrderBy,

    pub fn decode(r: *Reader) DecodeError!Query {
        // A oneof: the last variant on the wire wins, as protobuf has it.
        var out: ?Query = null;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => {
                    var sub = try r.nested();
                    out = .{ .nearest = try VectorInput.decode(&sub) };
                },
                2, 3, 4 => out = .{ .examples = try Examples.decode(t.field, try r.bytes()) },
                5 => {
                    var sub = try r.nested();
                    out = .{ .order_by = try OrderBy.decode(&sub) };
                },
                6 => out = .{ .fusion = .{ .kind = switch (try r.varint()) {
                    0 => .rrf,
                    1 => .dbsf,
                    else => return invalidArgument("unknown fusion"),
                } } },
                // Qdrant: "invalid sample type value {n}".
                7 => out = switch (try r.varint()) {
                    0 => .sample,
                    else => return invalidArgument("invalid sample type value"),
                },
                8 => out = .{ .formula = try r.bytes() },
                9 => {
                    var sub = try r.nested();
                    out = .{ .mmr = try Mmr.decode(&sub) };
                },
                10 => {
                    var sub = try r.nested();
                    var f = Fusion{ .kind = .rrf };
                    while (!sub.atEnd()) {
                        const ft = try sub.tag();
                        switch (ft.field) {
                            1 => f.k = std.math.cast(u32, try sub.varint()) orelse return DecodeError.InvalidVarint,
                            2 => try f.addWeights(&sub, ft.wire_type),
                            else => try sub.skip(ft.wire_type),
                        }
                    }
                    out = .{ .fusion = f };
                },
                11 => return unimplemented("relevance feedback queries"),
                // Qdrant 1.19.3-dev's `TextQuery`, BM25 over a text index.
                12 => {
                    var sub = try r.nested();
                    out = .{ .text = try TextQuery.decode(&sub) };
                },
                13 => {
                    var sub = try r.nested();
                    var f = Fusion{ .kind = .dbsf };
                    while (!sub.atEnd()) {
                        const ft = try sub.tag();
                        switch (ft.field) {
                            1 => try f.addWeights(&sub, ft.wire_type),
                            else => try sub.skip(ft.wire_type),
                        }
                    }
                    out = .{ .fusion = f };
                },
                else => try r.skip(t.wire_type),
            }
        }
        return out orelse DecodeError.InvalidArgument;
    }
};

/// `QueryPoints { string collection_name = 1; repeated PrefetchQuery prefetch = 2;
///                Query query = 3; string using = 4; Filter filter = 5;
///                SearchParams params = 6; float score_threshold = 7; uint64 limit = 8;
///                uint64 offset = 9; WithVectorsSelector with_vectors = 10;
///                WithPayloadSelector with_payload = 11; ... shard_key_selector = 13; }`
/// (VERIFIED, points.proto; the constants below are the source of truth and
/// this comment used to disagree with them.)
pub const QueryPoints = struct {
    pub const max_depth = 4;

    pub const Lookup = struct {
        collection: []const u8 = "",
        vector: ?[]const u8 = null,
        fn decode(r: *Reader) DecodeError!Lookup {
            var sub = try r.nested();
            var out: Lookup = .{};
            while (!sub.atEnd()) {
                const t = try sub.tag();
                switch (t.field) {
                    1 => out.collection = try sub.bytes(),
                    2 => out.vector = try sub.bytes(),
                    3 => return unimplemented("sharding"),
                    else => try sub.skip(t.wire_type),
                }
            }
            if (out.collection.len == 0) return invalidArgument("lookup_from requires a collection");
            return out;
        }
    };
    depth: usize = 0,
    lookup: ?Lookup = null,
    timeout: ?u64 = null,
    collection_name: []const u8 = &.{},
    query: ?Query = null,
    using: ?[]const u8 = null,
    /// Borrowed filter bytes; `filter()` decodes them (§2 phase 3, M7). A
    /// condition the decoder cannot evaluate is refused by name rather than
    /// ignored, because ignoring it would return more results than asked for
    /// and quietly invalidate W12.
    filter_raw: ?[]const u8 = null,
    params: SearchParams = .{},
    limit: u64 = 10,
    offset: u64 = 0,
    with_payload: bool = false,
    payload_selector: ?PayloadSelector = null,
    with_vectors: VectorSelector = .none,
    score_threshold: ?f32 = null,
    /// Each `PrefetchQuery`'s bytes, borrowed; `prefetchStage` decodes one.
    prefetch: [max_prefetch][]const u8 = @splat(&.{}),
    prefetch_len: usize = 0,
    /// Each prefetch stage's limit is multiplied by this: a group query
    /// scales its stages by `group_size` (`increase_limit_for_group`,
    /// lib/shard/src/grouping/mod.rs), so enough candidates survive.
    prefetch_limit_scale: u64 = 1,

    // VERIFIED against the generated client. The numbers are not contiguous
    // and not in the order the message reads: `filter` is 5 (not 2),
    // `score_threshold` is 7, `limit` is 8, `offset` is 9, `with_vectors` is
    // 10 and `with_payload` is 11. Guessing them produced a decoder that
    // accepted every request and silently used a default limit of 10 with no
    // filter, fast, plausible, and wrong.
    const f_collection_name = 1;
    const f_prefetch = 2;
    const f_limit = 8;
    const f_offset = 9;
    const f_with_vectors = 10;
    const f_with_payload = 11;
    const f_shard_key_selector = 13;

    pub fn decode(r: *Reader) DecodeError!QueryPoints {
        var out: QueryPoints = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            if (try out.decodeSearchField(r, t.field, f_prefetch)) continue;
            switch (t.field) {
                f_collection_name => out.collection_name = try r.bytes(),
                f_limit => out.limit = try r.varint(),
                f_offset => out.offset = try r.varint(),
                f_with_vectors => out.with_vectors = try decodeWithVectorsSelector(r),
                f_with_payload => out.with_payload = try decodeWithPayloadSelector(r, &out.payload_selector),
                12 => try readConsistency(r),
                // Refused as `Scroll` refuses it: a query scoped to a shard
                // answered from all data is the silent degradation §1 forbids.
                f_shard_key_selector => return unimplemented("sharding (§1 non-goal)"),
                14 => out.lookup = try Lookup.decode(r),
                15 => out.timeout = try queryTimeout(r),
                16 => if (try withPrefetchScores(r)) return unimplemented("with_prefetch_scores"),
                else => try r.skip(t.wire_type),
            }
        }
        // `limit` is `optional uint64` (VERIFIED in points.proto), so it *has*
        // presence: an absent field is Qdrant's default of 10, but an explicit
        // zero is a value the client sent, and Qdrant validates it with
        // `range(min = 1)` and answers INVALID_ARGUMENT. An earlier version
        // mapped 0 to 10 on the theory that proto3 scalars have no presence,
        // which is true of plain scalars and false of `optional` ones, and it
        // turned a request Qdrant refuses into one that quietly returned ten
        // results.
        if (out.limit == 0) return invalidArgument("limit must be at least 1 (Qdrant validates `range(min = 1)`)");
        return out;
    }

    /// The six fields `QueryPoints`, `QueryPointGroups` and `PrefetchQuery`
    /// number alike from `prefetch_field` on: `prefetch`, `query`, `using`,
    /// `filter`, `params`, `score_threshold`. True when `field` was one.
    fn decodeSearchField(self: *QueryPoints, r: *Reader, field: u32, prefetch_field: u32) DecodeError!bool {
        if (field < prefetch_field or field > prefetch_field + 5) return false;
        switch (field - prefetch_field) {
            0 => {
                if (self.prefetch_len == max_prefetch) return unimplemented("more than 8 prefetch stages");
                self.prefetch[self.prefetch_len] = try r.bytes();
                self.prefetch_len += 1;
            },
            1 => {
                var sub = try r.nested();
                self.query = try Query.decode(&sub);
            },
            2 => self.using = try r.bytes(),
            3 => self.filter_raw = try r.bytes(),
            4 => {
                var sub = try r.nested();
                self.params = try SearchParams.decode(&sub);
            },
            5 => self.score_threshold = try r.float(),
            else => unreachable,
        }
        return true;
    }

    /// Prefetch stage `i` as a query of its own: `PrefetchQuery { repeated
    /// PrefetchQuery prefetch = 1; Query query = 2; string using = 3; Filter
    /// filter = 4; SearchParams params = 5; float score_threshold = 6; uint64
    /// limit = 7; LookupLocation lookup_from = 8; }` (VERIFIED, points.proto
    /// at Qdrant dev 4f4580b8c).
    pub fn prefetchStage(self: QueryPoints, i: usize) DecodeError!QueryPoints {
        var r = Reader.init(self.prefetch[i]);
        if (self.depth >= max_depth) return invalidArgument("prefetch nesting exceeds four levels");
        var out: QueryPoints = .{ .collection_name = self.collection_name, .depth = self.depth + 1, .prefetch_limit_scale = self.prefetch_limit_scale };
        while (!r.atEnd()) {
            const t = try r.tag();
            if (try out.decodeSearchField(&r, t.field, 1)) continue;
            switch (t.field) {
                7 => out.limit = try r.varint(),
                8 => out.lookup = try Lookup.decode(&r),
                else => try r.skip(t.wire_type),
            }
        }
        if (out.limit == 0) return invalidArgument("prefetch limit must be at least 1");
        return out;
    }

    /// The query's filter, or null for none. An empty `Filter{}` is no
    /// filter, as Qdrant reads it, and so is one whose clauses are all empty.
    pub fn filter(self: QueryPoints) DecodeError!?cfilter.Filter {
        const raw = self.filter_raw orelse return null;
        if (raw.len == 0) return null;
        const f = try decodeFilter(raw);
        return if (f.isEmpty()) null else f;
    }
};

/// `WithPayloadSelector { oneof { bool enable = 1; PayloadIncludeSelector include = 2;
///                                PayloadExcludeSelector exclude = 3; } }`
pub const PayloadSelector = @import("../core/projection.zig").Selector;
pub fn decodeWithPayloadSelector(r: *Reader, selector: *?PayloadSelector) DecodeError!bool {
    var sub = try r.nested();
    var enable = false;
    while (!sub.atEnd()) {
        const t = try sub.tag();
        switch (t.field) {
            1 => {
                enable = try sub.boolean();
                selector.* = null;
            },
            2, 3 => {
                enable = true;
                selector.* = .{ .include = t.field == 2, .paths = try sub.bytes() };
                selector.*.?.validate() catch return invalidArgument("invalid payload selector");
            },
            else => try sub.skip(t.wire_type),
        }
    }
    return enable;
}

pub const VectorSelector = union(enum) { none, all, include: []const u8 };

pub fn decodeWithVectorsSelector(r: *Reader) DecodeError!VectorSelector {
    var sub = try r.nested();
    var selector: VectorSelector = .none;
    while (!sub.atEnd()) {
        const t = try sub.tag();
        switch (t.field) {
            1 => selector = if (try sub.boolean()) .all else .none,
            2 => selector = .{ .include = try sub.bytes() },
            else => try sub.skip(t.wire_type),
        }
    }
    return selector;
}

/// `QueryPointGroups { string collection_name = 1; repeated PrefetchQuery
/// prefetch = 2; Query query = 3; string using = 4; Filter filter = 5;
/// SearchParams params = 6; float score_threshold = 7; WithPayloadSelector
/// with_payload = 8; WithVectorsSelector with_vectors = 9; LookupLocation
/// lookup_from = 10; uint64 limit = 11; uint64 group_size = 12; string
/// group_by = 13; ReadConsistency read_consistency = 14; WithLookup
/// with_lookup = 15; uint64 timeout = 16; ShardKeySelector
/// shard_key_selector = 17; }` (VERIFIED, points.proto at dee95af44). The
/// first seven fields are `QueryPoints`'s and land in `query`; its `limit`
/// is the number of groups.
pub const QueryPointGroups = struct {
    pub const WithLookup = struct {
        collection: []const u8 = "",
        payload: bool = true,
        selector: ?PayloadSelector = null,
        vectors: VectorSelector = .none,

        fn decode(r: *Reader) DecodeError!WithLookup {
            var sub = try r.nested();
            var l: WithLookup = .{};
            while (!sub.atEnd()) {
                const t = try sub.tag();
                switch (t.field) {
                    1 => l.collection = try sub.bytes(),
                    2 => l.payload = try decodeWithPayloadSelector(&sub, &l.selector),
                    3 => l.vectors = try decodeWithVectorsSelector(&sub),
                    else => try sub.skip(t.wire_type),
                }
            }
            return l;
        }
    };
    lookup: ?WithLookup = null,
    query: QueryPoints = .{},
    group_by: []const u8 = &.{},
    /// Qdrant's code answers 10 groups of 3 (`DEFAULT_LIMIT`,
    /// `DEFAULT_GROUP_SIZE`, collection_query.rs at 534611115); the comments
    /// in points.proto say the reverse.
    group_size: u64 = 3,

    pub fn decode(r: *Reader) DecodeError!QueryPointGroups {
        var out: QueryPointGroups = .{ .query = .{ .limit = 10 } };
        const q = &out.query;
        while (!r.atEnd()) {
            const t = try r.tag();
            if (try q.decodeSearchField(r, t.field, 2)) continue;
            switch (t.field) {
                1 => q.collection_name = try r.bytes(),
                8 => q.with_payload = try decodeWithPayloadSelector(r, &q.payload_selector),
                9 => q.with_vectors = try decodeWithVectorsSelector(r),
                10 => q.lookup = try QueryPoints.Lookup.decode(r),
                11 => q.limit = try r.varint(),
                12 => out.group_size = try r.varint(),
                13 => out.group_by = try r.bytes(),
                14 => try readConsistency(r),
                15 => out.lookup = try WithLookup.decode(r),
                16 => q.timeout = try queryTimeout(r),
                17 => return unimplemented("sharding (§1 non-goal)"),
                else => try r.skip(t.wire_type),
            }
        }
        // Qdrant's validation (lib/api/build.rs), in its order.
        if (out.group_by.len == 0) return invalidArgument("Validation error in body: [group_by: value must have at least 1 character]");
        if (out.group_size == 0) return invalidArgument("Validation error in body: [group_size: value 0 invalid, must be 1 or larger]");
        if (q.limit == 0) return invalidArgument("Validation error in body: [limit: value 0 invalid, must be 1 or larger]");
        return out;
    }
};

/// `QueryBatchPoints { string collection_name = 1; repeated QueryPoints query_points = 2;
///                     ReadConsistency read_consistency = 3; uint64 timeout = 4; }`
///
/// §2: "**`bfb` searches via `QueryBatch`, not `Search`.**"
pub const QueryBatchPoints = struct {
    pub const ErrorMode = enum { fail_batch, fail_query };
    on_error: ErrorMode = .fail_batch,
    timeout: ?u64 = null,
    collection_name: []const u8 = &.{},
    body: []const u8 = &.{},

    pub fn decode(r: *Reader) DecodeError!QueryBatchPoints {
        var out: QueryBatchPoints = .{};
        out.body = r.buf;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
                3 => try readConsistency(r),
                4 => out.timeout = try queryTimeout(r),
                5 => out.on_error = switch (try r.varint()) {
                    0 => .fail_batch,
                    1 => .fail_query,
                    else => return invalidArgument("unknown QueryBatchPoints.on_error"),
                },
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }

    pub const QueryIterator = struct {
        inner: RepeatedField,

        pub fn next(self: *QueryIterator) DecodeError!?QueryPoints {
            var sub = (try self.inner.nextNested()) orelse return null;
            return try QueryPoints.decode(&sub);
        }

        /// Skip `n` queries without decoding them (`RepeatedField.skip`).
        pub fn skip(self: *QueryIterator, n: usize) DecodeError!void {
            return self.inner.skip(n);
        }
    };

    pub fn queryIterator(self: QueryBatchPoints) QueryIterator {
        return .{ .inner = RepeatedField.init(self.body, 2) };
    }
};
