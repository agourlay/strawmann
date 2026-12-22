//! §12, the minimal Qdrant proto subset, hand-decoded.
//!
//! §6.2: "Hand-written codecs for the ~30 messages actually needed. No generic
//! reflection, no code generator dependency, no `unknown_fields` retention.
//! Zig's comptime makes this pleasant: describe each message as a comptime
//! field table and generate encode/decode functions from it, so the fast path
//! is a switch over field tags with no indirection."
//!
//! Field numbers below are transcribed from the Qdrant 1.19 `.proto` files
//! (read from Qdrant's source, not vendored and not compiled). Getting
//! one wrong is a silent wire incompatibility, so each struct carries the
//! numbers as comments beside the fields and `T0` of §8.5 checks the resulting
//! bytes against a real Qdrant response.
//!
//! ## What "not supported" means here
//!
//! §1's non-goals list is long, and §2 is emphatic about how the gaps behave:
//!
//!   "Anything in this list that `bfb` can be told to emit is handled by
//!    returning a clean `UNIMPLEMENTED`, never by silently degrading."
//!
//! So decoding distinguishes three outcomes, and the type system carries the
//! distinction rather than a comment:
//!
//!  - a field we implement            -> decoded
//!  - a field we do not implement, set -> `error.Unimplemented`, mapped to a
//!                                       gRPC UNIMPLEMENTED naming the field
//!  - a field we have never heard of   -> skipped (forward compatibility)
//!
//! The middle case is the one that matters. Ignoring a `sparse` vector or a
//! `formula` query would produce a fast, wrong benchmark, which §11 calls "the
//! classic way benchmark projects become useless".

const std = @import("std");
const wire = @import("../wire.zig");
// The two core files a filter decodes into, not the `payload` facade
// (which brings the store, the field indexes and their locks with it).
// `OrderValue` is in value.zig too.
const value_mod = @import("../core/value.zig");
const cfilter = @import("../core/filter.zig");
const filter = @import("filter.zig");
const Reader = wire.Reader;
const Writer = wire.Writer;

const errs = @import("decode_error.zig");
pub const DecodeError = errs.DecodeError;
pub const takeInvalidDetail = errs.takeInvalidDetail;
const unimplemented = errs.unimplemented;
const sharding = errs.sharding;
const invalidArgument = errs.invalidArgument;

// =========================================================================
// Health
// =========================================================================

pub const HealthCheckReply = struct {
    title: []const u8, // 1
    version: []const u8, // 2
    // 3, `optional string commit`: never sent.

    pub fn encode(self: HealthCheckReply, w: *Writer) Writer.Error!void {
        try w.writeStringField(1, self.title);
        try w.writeStringField(2, self.version);
    }
};

// =========================================================================
// Point IDs and queries
// =========================================================================

const queries_mod = @import("queries.zig");
pub const PointId = queries_mod.PointId;
pub const OrderBy = queries_mod.OrderBy;
pub const SearchParams = queries_mod.SearchParams;
pub const QuantizationSearchParams = queries_mod.QuantizationSearchParams;
pub const VectorInput = queries_mod.VectorInput;
pub const TextQuery = queries_mod.TextQuery;
pub const Mmr = queries_mod.Mmr;
pub const max_prefetch = queries_mod.max_prefetch;
pub const Fusion = queries_mod.Fusion;
pub const Query = queries_mod.Query;
pub const QueryPoints = queries_mod.QueryPoints;
pub const QueryPointGroups = queries_mod.QueryPointGroups;
pub const QueryBatchPoints = queries_mod.QueryBatchPoints;

// =========================================================================
// Vectors
// =========================================================================

const vector_mod = @import("vectors.zig");
pub const DenseVector = vector_mod.DenseVector;
pub const SparseVector = vector_mod.SparseVector;
pub const MultiDenseVector = vector_mod.MultiDenseVector;
pub const Vector = vector_mod.Vector;
pub const NamedVectorIterator = vector_mod.NamedVectorIterator;
pub const Vectors = vector_mod.Vectors;
pub const RepeatedField = vector_mod.RepeatedField;

// =========================================================================
// Upsert
// =========================================================================

/// Entries are echoed verbatim. Validate even unindexed values before
/// storing them so one malformed entry cannot break every future read.
pub fn validateEntry(entry: []const u8) DecodeError!void {
    try validateEntryAt(entry, 0);
}

fn validateEntryAt(entry: []const u8, depth: usize) DecodeError!void {
    var r = Reader.init(entry);
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            value_mod.entry_key, value_mod.entry_value => {
                if (t.wire_type != .length_delimited) return error.InvalidWireType;
                const bytes = try r.bytes();
                if (t.field == value_mod.entry_key) {
                    if (!std.unicode.utf8ValidateSlice(bytes)) return invalidArgument("map key is not valid UTF-8");
                } else try validateValue(bytes, depth);
            },
            else => try r.skip(t.wire_type),
        }
    }
}

fn validateValue(bytes: []const u8, depth: usize) DecodeError!void {
    if (depth > wire.max_depth) return error.TooDeep;
    switch (try value_mod.decode(bytes)) {
        .string => |s| if (!std.unicode.utf8ValidateSlice(s)) return invalidArgument("string value is not valid UTF-8"),
        .list => |list| {
            var elems = value_mod.Elems.init(list);
            while (try elems.next()) |elem| try validateValue(elem, depth + 1);
        },
        .@"struct" => |obj| {
            var entries = value_mod.Elems.init(obj);
            while (try entries.next()) |entry| try validateEntryAt(entry, depth + 1);
        },
        else => {},
    }
}

/// `PointStruct { PointId id = 1; map<string, Value> payload = 3; Vectors vectors = 4; }`
pub const PointStruct = struct {
    id: PointId,
    vectors: Vectors,
    /// Borrow the span from the first validated payload entry through
    /// the last, tags included, for `payload.WireEntries`.
    payload_raw: ?[]const u8 = null,

    /// `map<string, Value> payload = 3`.
    pub const payload_field: u32 = 3;

    pub fn decode(r: *Reader, target: Target) DecodeError!PointStruct {
        var id: ?PointId = null;
        var vectors: ?Vectors = null;
        var payload_start: ?usize = null;
        var payload_end: usize = 0;

        while (!r.atEnd()) {
            const before = r.pos;
            const t = try r.tag();
            switch (t.field) {
                1 => {
                    var sub = try r.nested();
                    id = try PointId.decode(&sub);
                },
                payload_field => {
                    if (t.wire_type != .length_delimited) return error.InvalidWireType;
                    const item = try r.bytes();
                    try validateEntry(item);
                    if (payload_start == null) payload_start = before;
                    payload_end = r.pos;
                },
                2, 4 => {
                    if ((t.field == 2) != (target == .vectors)) {
                        try r.skip(t.wire_type);
                        continue;
                    }
                    var sub = try r.nested();
                    vectors = try Vectors.decode(&sub);
                },
                else => try r.skip(t.wire_type),
            }
        }
        return .{
            .id = id orelse return DecodeError.InvalidArgument,
            .vectors = vectors orelse return DecodeError.InvalidArgument,
            .payload_raw = if (payload_start) |s| r.buf[s..payload_end] else null,
        };
    }
};

// Filters and formulas: `filter.zig`.
pub const decodeFilter = filter.decodeFilter;
pub const decodeFormula = filter.decodeFormula;
pub const invalidJsonPath = filter.invalidJsonPath;

/// §12 phase 2: `ScrollPoints`.
///
/// Field numbers verified against qdrant-client 1.19's generated `qdrant.rs`
/// rather than recalled, `offset` is **3** and `limit` is **4**, which is one
/// lower than the ordering in the `.proto` text suggests. A wrong number here
/// decodes as an unknown field and is skipped, so the request silently loses
/// its cursor and every page is page one. That failure looks like a working
/// scroll on a small collection.
pub const ScrollPoints = struct {
    collection_name: []const u8 = &.{},
    /// Cursor: start at this id, inclusive. Absent means start at the
    /// beginning.
    offset: ?PointId = null,
    /// `optional uint32 limit = 4`, `#[validate(range(min = 1))]`, and
    /// `ScrollRequestInternal::default_limit` is 10 (VERIFIED, qdrant 1.19
    /// `lib/api/src/grpc/qdrant.rs`, `lib/shard/src/scroll.rs`).
    /// An explicit 0 used to be accepted and answered with an empty page that
    /// still carried `next_page_offset`, which is a pager that never ends.
    limit: u32 = 10,
    /// Borrowed filter bytes; `filter()` decodes them.
    filter_raw: ?[]const u8 = null,
    /// Absent, a scroll returns payloads: Qdrant's default
    /// (`ScrollRequestInternal::default_with_payload`, lib/shard/src/
    /// scroll.rs at dee95af44), where a query's is none.
    with_payload: bool = true,
    payload_selector: ?queries_mod.PayloadSelector = null,
    with_vectors: queries_mod.VectorSelector = .none,
    order_by: ?OrderBy = null,
    has_shard_key: bool = false,
    timeout: ?u64 = null,

    pub fn decode(r: *Reader) DecodeError!ScrollPoints {
        var out: ScrollPoints = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
                2 => out.filter_raw = try r.bytes(),
                3 => {
                    var sub = try r.nested();
                    out.offset = try PointId.decode(&sub);
                },
                4 => {
                    // Range-check *before* narrowing: `@truncate` turned a
                    // varint of 2^32 into exactly the zero the line before
                    // it had just refused.
                    const v = try r.varint();
                    if (v == 0) return invalidArgument("limit must be at least 1 (Qdrant validates `range(min = 1)`)");
                    if (v > std.math.maxInt(u32)) return invalidArgument("limit exceeds uint32");
                    out.limit = @intCast(v);
                },
                6 => out.with_payload = try queries_mod.decodeWithPayloadSelector(r, &out.payload_selector),
                7 => out.with_vectors = try queries_mod.decodeWithVectorsSelector(r),
                9 => {
                    _ = try r.bytes();
                    out.has_shard_key = true;
                },
                10 => {
                    var sub = try r.nested();
                    out.order_by = try OrderBy.decode(&sub);
                },
                8 => try queries_mod.readConsistency(r),
                11 => out.timeout = try queries_mod.readTimeout(r),
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }

    /// As `QueryPoints.filter`.
    pub fn filter(self: ScrollPoints) DecodeError!?cfilter.Filter {
        const raw = self.filter_raw orelse return null;
        if (raw.len == 0) return null;
        const f = try decodeFilter(raw);
        return if (f.isEmpty()) null else f;
    }
};

/// `OrderValue { oneof variant { int64 int = 1; double float = 2; } }` as
/// field `field`. Always written, zero included: it is a oneof.
pub fn writeOrderValue(w: *Writer, field: u32, v: value_mod.OrderValue) Writer.Error!void {
    const n = try w.beginNested(field, 1);
    switch (v) {
        .int => |x| try w.writeVarintFieldAlways(1, @bitCast(x)),
        .float => |x| {
            try w.tag(2, .fixed64);
            try w.fixed64(@bitCast(x));
        },
    }
    try w.endNested(n);
}

/// What `writeOrderValue` writes at most: tag and length, then a tag and a
/// ten-byte varint.
pub const order_value_max = 2 + 11;

/// One row of `ScrollResponse{next_page_offset=1, result=2, time=3}`, §12
/// phase 2.
pub const RetrievedPoint = struct {
    id: PointId,
    /// The point's framed payload blob (`payload.Store.get`), re-tagged as
    /// `map<string, Value> payload = 2`. Empty for none.
    payload: []const u8 = &.{},
    /// `optional OrderValue order_value = 6`: the value an `order_by` page
    /// ordered the point by.
    order_value: ?value_mod.OrderValue = null,

    pub fn encode(self: RetrievedPoint, w: *Writer) Writer.Error!void {
        const n = try w.beginNested(1, 2);
        try self.id.encode(w);
        try w.endNested(n);
        try writePayloadEntries(w, 2, self.payload);
        if (self.order_value) |v| try writeOrderValue(w, 6, v);
    }
};

/// Write a stored blob's entries as the map field `field`: one
/// length-delimited entry per stored entry, bytes as they arrived.
pub fn writePayloadEntries(w: *Writer, field: u32, blob: []const u8) Writer.Error!void {
    var it = value_mod.BlobIterator.init(blob);
    while (it.next()) |entry| {
        try w.tag(field, .length_delimited);
        try w.varint(entry.len);
        try w.raw(entry);
    }
}

/// Upper bound on what `writePayloadEntries` emits for `blob`: each entry's
/// framed length plus one tag byte, and an entry is at least one byte long.
pub fn payloadEncodedBound(blob: []const u8) usize {
    return 2 * blob.len;
}

/// What a write addresses: whole points (`PointStruct`), or named vectors of
/// existing ones (`PointVectors`).
pub const Target = enum { points, vectors };

/// The meaning of field number `field` under `layout`, which lists a
/// message's fields by number: the RPC and the `PointsUpdateOperation` form
/// of a write hold the same fields at different numbers. A number past the
/// layout is an unknown field.
fn fieldAt(layout: anytype, field: u32) @typeInfo(@TypeOf(layout)).pointer.child {
    return if (field < layout.len) layout[field] else .skip;
}

pub const WriteOptions = struct {
    /// `UpdateBatch` charges the write rate for all its operations at once.
    origin: enum { request, batch } = .request,
    wait: bool = false,
    timeout: ?u64 = null,
};

/// `UpsertPoints { string collection_name = 1; bool wait = 2;
///                 repeated PointStruct points = 3; WriteOrdering ordering = 4;
///                 ShardKeySelector shard_key_selector = 5; Filter update_filter = 6;
///                 uint64 timeout = 7; UpdateMode update_mode = 8; }`
///
/// Count point envelopes here to size the batch. The handler decodes
/// each point once and stages new vectors in unpublished arena rows.
pub const UpsertPoints = struct {
    pub const Mode = enum {
        upsert,
        insert_only,
        update_only,

        pub fn decode(r: *Reader) DecodeError!Mode {
            return switch (try r.varint()) {
                0 => .upsert,
                1 => .insert_only,
                2 => .update_only,
                else => DecodeError.InvalidArgument,
            };
        }
    };
    mode: Mode = .upsert,
    update_filter: ?[]const u8 = null,
    point_count: usize = 0,
    collection_name: []const u8 = &.{},
    /// §2: "**`wait` on upsert.** `--wait-on-upsert` sets `wait: true`. Honour
    /// it as 'visible to subsequent reads', not as 'fsynced'."
    options: WriteOptions = .{},
    body: []const u8 = &.{},
    points_field: u32 = 0,

    const Field = enum { skip, collection, wait, points, shard_key, update_filter, timeout, mode };
    /// Field 4 is `WriteOrdering`: accepted, ignored.
    pub const message = [_]Field{ .skip, .collection, .wait, .points, .skip, .shard_key, .update_filter, .timeout, .mode };
    /// `PointsUpdateOperation.PointStructList`, and `UpdateVectors`, which
    /// has no mode.
    pub const operation = [_]Field{ .skip, .points, .shard_key, .update_filter, .mode };

    pub fn decode(r: *Reader) DecodeError!UpsertPoints {
        return decodeAs(r, &message);
    }

    pub fn decodeAs(r: *Reader, layout: []const Field) DecodeError!UpsertPoints {
        var out: UpsertPoints = .{};
        out.body = r.buf;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (fieldAt(layout, t.field)) {
                .collection => out.collection_name = try r.bytes(),
                .wait => out.options.wait = try r.boolean(),
                .points => {
                    try out.countPoint(r, t.wire_type);
                    out.points_field = t.field;
                },
                .shard_key => return sharding(),
                .update_filter => out.update_filter = try r.bytes(),
                .timeout => out.options.timeout = try queries_mod.readTimeout(r),
                .mode => out.mode = try Mode.decode(r),
                .skip => try r.skip(t.wire_type),
            }
        }
        return out;
    }

    /// Pass over one entry of the points field. The count sizes the staging
    /// array, so it must agree with `RepeatedField`, which skips an entry of
    /// any other wire type by that type rather than as bytes.
    fn countPoint(self: *UpsertPoints, r: *Reader, wire_type: wire.WireType) DecodeError!void {
        if (wire_type != .length_delimited) return DecodeError.InvalidArgument;
        // At minimum an id and a vector envelope. Reject short entries
        // before allocating the staging array.
        if ((try r.bytes()).len < 4) return DecodeError.InvalidArgument;
        self.point_count += 1;
    }

    /// Iterate the `points` field without materialising a list.
    pub const PointIterator = struct {
        target: Target,
        inner: RepeatedField,

        pub fn next(self: *PointIterator) DecodeError!?PointStruct {
            var sub = (try self.inner.nextNested()) orelse return null;
            return try PointStruct.decode(&sub, self.target);
        }
    };

    pub fn pointIterator(self: UpsertPoints, target: Target) PointIterator {
        return .{ .target = target, .inner = RepeatedField.init(self.body, self.points_field) };
    }
};

// =========================================================================
// Payload index and SetPayload (§2 phases 2 and 3)
// =========================================================================

/// The variants of `PayloadIndexParams`' oneof, by field number (VERIFIED,
/// collections.proto at Qdrant e58b886f3).
pub const IndexVariant = enum(u32) {
    text = 1,
    integer = 2,
    keyword = 3,
    float = 4,
    geo = 5,
    boolean = 6,
    datetime = 7,
    uuid = 8,

    /// The variant that goes with `FieldType` (Keyword 0 .. Uuid 7), as
    /// Qdrant's `convert_field_type` pairs them. Null for an unknown type.
    pub fn ofFieldType(field_type: u64) ?IndexVariant {
        const by_type = [_]IndexVariant{ .keyword, .integer, .float, .geo, .text, .boolean, .datetime, .uuid };
        return if (field_type < by_type.len) by_type[@intCast(field_type)] else null;
    }

    const Fields = struct {
        /// `optional string nested`.
        nested: u32,
        /// `is_tenant` or `is_principal`, 0 where the variant has neither.
        special: u32 = 0,
    };

    fn fields(self: IndexVariant) Fields {
        return switch (self) {
            .text => .{ .nested = 13 },
            .integer => .{ .nested = 7, .special = 3 },
            .keyword => .{ .nested = 6, .special = 1 },
            .float => .{ .nested = 5, .special = 2 },
            .geo => .{ .nested = 4 },
            .boolean => .{ .nested = 4 },
            .datetime => .{ .nested = 5, .special = 2 },
            .uuid => .{ .nested = 5, .special = 1 },
        };
    }

    pub fn nestedField(self: IndexVariant) u32 {
        return self.fields().nested;
    }

    /// Whether `special` is `is_tenant`: for the others it is
    /// `is_principal`, a layout hint that changes no answer.
    fn hasTenant(self: IndexVariant) bool {
        return self == .keyword or self == .uuid;
    }
};

/// `PayloadIndexParams`: the variant sent, with what this engine reads of it.
pub const IndexParams = union(IndexVariant) {
    text: TextIndexParams,
    integer: Integer,
    keyword: Scope,
    float: Scope,
    geo: Scope,
    boolean: Scope,
    datetime: Scope,
    uuid: Scope,

    /// `nested` is the array whose elements the index is over.
    const Scope = struct { nested: ?[]const u8 = null, tenant: bool = false };
    const Integer = struct { nested: ?[]const u8 = null, mode: value_mod.IntegerMode = .both };

    pub fn nested(self: IndexParams) ?[]const u8 {
        return switch (self) {
            inline else => |p| p.nested,
        };
    }

    pub fn tenant(self: IndexParams) bool {
        return switch (self) {
            .text, .integer => false,
            inline else => |p| p.tenant,
        };
    }

    pub fn integerMode(self: IndexParams) value_mod.IntegerMode {
        return if (self == .integer) self.integer.mode else .both;
    }

    fn decode(r: *Reader, variant: IndexVariant) DecodeError!IndexParams {
        return switch (variant) {
            .text => .{ .text = try TextIndexParams.decode(r) },
            .integer => .{ .integer = try decodeInteger(r) },
            inline else => |v| @unionInit(IndexParams, @tagName(v), try decodeScope(r, v)),
        };
    }

    fn decodeScope(r: *Reader, variant: IndexVariant) DecodeError!Scope {
        var out: Scope = .{};
        var special = false;
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == variant.fields().nested) {
                out.nested = try r.bytes();
            } else if (t.field == variant.fields().special) {
                special = try r.boolean();
            } else try r.skip(t.wire_type);
        }
        if (special and out.nested != null) return nestedSpecial();
        out.tenant = special and variant.hasTenant();
        return out;
    }

    /// `lookup` and `range` both default to true, and one must hold.
    fn decodeInteger(r: *Reader) DecodeError!Integer {
        const variant: IndexVariant = .integer;
        var out: Integer = .{};
        var special = false;
        var lookup = true;
        var range = true;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => lookup = try r.boolean(),
                2 => range = try r.boolean(),
                variant.fields().special => special = try r.boolean(),
                variant.fields().nested => out.nested = try r.bytes(),
                else => try r.skip(t.wire_type),
            }
        }
        if (special and out.nested != null) return nestedSpecial();
        if (!lookup and !range) return invalidArgument("the 'lookup' and 'range' capabilities can't be both disabled");
        out.mode = if (!lookup) .range_only else if (!range) .lookup_only else .both;
        return out;
    }

    fn nestedSpecial() DecodeError {
        return invalidArgument("nested indexes cannot be tenant or principal indexes");
    }
};

/// `CreateFieldIndexCollection { collection_name = 1; wait = 2; field_name = 3;
/// FieldType field_type = 4; PayloadIndexParams field_index_params = 5;
/// ordering = 6; timeout = 7; }` (VERIFIED, points.proto).
pub const CreateFieldIndexCollection = struct {
    collection_name: []const u8 = &.{},
    options: WriteOptions = .{},
    field_name: []const u8 = &.{},
    /// `optional FieldType field_type`: null when absent, which is not
    /// keyword (Keyword is 0 sent explicitly, as bfb does for `-k`).
    field_type: ?u64 = null,
    /// The handler checks its variant against `field_type` as Qdrant does.
    params: ?IndexParams = null,

    pub fn decode(r: *Reader) DecodeError!CreateFieldIndexCollection {
        var out: CreateFieldIndexCollection = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
                2 => out.options.wait = try r.boolean(),
                3 => out.field_name = try r.bytes(),
                4 => out.field_type = try r.varint(),
                // `PayloadIndexParams { oneof index_params { TextIndexParams
                // text_index_params = 1; IntegerIndexParams = 2;
                // KeywordIndexParams = 3; ... } }` (VERIFIED, collections.proto
                // at Qdrant 850859ec9). The text index's parameters decide what
                // it computes. Integer indexes must enable at least one
                // capability. Storage and tuning options are ignored. Every
                // variant's `nested` specifies the element scope.
                5 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const pt = try sub.tag();
                        const variant = std.enums.fromInt(IndexVariant, pt.field) orelse {
                            try sub.skip(pt.wire_type);
                            continue;
                        };
                        var vp = try sub.nested();
                        out.params = try IndexParams.decode(&vp, variant);
                    }
                },
                7 => out.options.timeout = try r.varint(),
                else => try r.skip(t.wire_type),
            }
        }
        if (out.field_name.len == 0) return invalidArgument("field_name is required");
        return out;
    }
};

/// `TextIndexParams { TokenizerType tokenizer = 1; optional bool lowercase = 2;
/// optional uint64 min_token_len = 3; optional uint64 max_token_len = 4;
/// optional bool on_disk = 5; optional StopwordsSet stopwords = 6;
/// optional bool phrase_matching = 7; optional StemmingAlgorithm stemmer = 8;
/// optional bool ascii_folding = 9; optional bool enable_hnsw = 10;
/// optional Memory memory = 11; optional TextScoringParams scoring = 12;
/// optional string nested = 13; }` (VERIFIED, collections.proto at Qdrant
/// 850859ec9; `nested` at e58b886f3). Everything a client
/// sent is recorded, so the handler can refuse what is outside decisions.md's
/// scope by name rather than build a different index.
pub const TextIndexParams = struct {
    nested: ?[]const u8 = null,
    tokenizer: TokenizerType = .unknown,
    lowercase: ?bool = null,
    /// uint64 on the wire: one past u32 bounds no token, so it saturates.
    min_len: u32 = 1,
    max_len: u32 = std.math.maxInt(u32),
    /// `StopwordsSet.languages` (field 1), each a language name.
    // SAFETY: only the first `stopword_language_count` entries are read.
    stopword_languages: [4][]const u8 = undefined,
    stopword_language_count: usize = 0,
    /// `StopwordsSet.custom` (field 2) was non-empty.
    custom_stopwords: []const u8 = "",
    /// `StemmingAlgorithm { oneof { SnowballParams snowball = 1; DisabledStemmer disabled = 2; } }`.
    snowball_language: ?[]const u8 = null,
    ascii_folding: ?bool = null,
    /// `TextScoringParams { TextScoringType type = 1; }`; null when the
    /// index does not score.
    scoring: ?TextScoringType = null,
    /// `phrase_matching = 7`: whether the index keeps token positions.
    phrase_matching: ?bool = null,

    /// `TokenizerType` (VERIFIED, collections.proto; `Code` is newer than
    /// the revision above). Open: a value from a newer client is refused by
    /// the handler, not at decode.
    pub const TokenizerType = enum(u64) {
        unknown = 0,
        prefix = 1,
        whitespace = 2,
        word = 3,
        multilingual = 4,
        code = 5,
        _,
    };

    /// `TextScoringType { Bm25 = 0; }`, open for the same reason.
    pub const TextScoringType = enum(u64) {
        bm25 = 0,
        _,
    };

    pub fn decode(r: *Reader) DecodeError!TextIndexParams {
        var out: TextIndexParams = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.tokenizer = @fromBackingInt(@intCast(try r.varint())),
                2 => out.lowercase = try r.boolean(),
                3 => out.min_len = std.math.lossyCast(u32, try r.varint()),
                4 => out.max_len = std.math.lossyCast(u32, try r.varint()),
                6 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        switch (st.field) {
                            1 => {
                                const lang = try sub.bytes();
                                if (out.stopword_language_count == out.stopword_languages.len) {
                                    return unimplemented("more than four stopword languages");
                                }
                                out.stopword_languages[out.stopword_language_count] = lang;
                                out.stopword_language_count += 1;
                            },
                            2 => {
                                if (!std.unicode.utf8ValidateSlice(try sub.bytes())) return invalidArgument("invalid UTF-8 in custom stopwords");
                                out.custom_stopwords = sub.buf;
                            },
                            else => try sub.skip(st.wire_type),
                        }
                    }
                },
                8 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        switch (st.field) {
                            1 => {
                                var sp = try sub.nested();
                                var lang: []const u8 = &.{};
                                while (!sp.atEnd()) {
                                    const lt = try sp.tag();
                                    if (lt.field == 1) lang = try sp.bytes() else try sp.skip(lt.wire_type);
                                }
                                out.snowball_language = lang;
                            },
                            else => try sub.skip(st.wire_type),
                        }
                    }
                },
                9 => out.ascii_folding = try r.boolean(),
                12 => {
                    var sub = try r.nested();
                    var kind: u64 = 0;
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        if (st.field == 1) kind = try sub.varint() else try sub.skip(st.wire_type);
                    }
                    out.scoring = @fromBackingInt(@intCast(kind));
                },
                13 => out.nested = try r.bytes(),
                7 => out.phrase_matching = try r.boolean(),
                // `on_disk`, `enable_hnsw`, `memory`: placement, which
                // changes neither a score nor a match.
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }

    pub fn stopwordLanguages(self: *const TextIndexParams) []const []const u8 {
        return self.stopword_languages[0..self.stopword_language_count];
    }
};

pub const PointsSelector = union(enum) {
    ids: []const u8,
    filter: []const u8,

    pub fn decode(r: *Reader, previous: ?PointsSelector) DecodeError!PointsSelector {
        var sub = try r.nested();
        var result = previous;
        while (!sub.atEnd()) {
            const tag = try sub.tag();
            if (tag.field != 1 and tag.field != 2) {
                try sub.skip(tag.wire_type);
                continue;
            }
            if (result != null) return invalidArgument("conflicting points selectors");
            const raw = try sub.bytes();
            result = if (tag.field == 1) .{ .ids = raw } else .{ .filter = raw };
        }
        return result orelse invalidArgument("points selector is required");
    }

    /// The ids of a `PointsIdsList` selector.
    pub const IdIterator = struct {
        inner: RepeatedField,

        pub fn next(self: *IdIterator) DecodeError!?PointId {
            var sub = (try self.inner.nextNested()) orelse return null;
            return try PointId.decode(&sub);
        }
    };

    pub fn idIterator(self: PointsSelector) IdIterator {
        return .{ .inner = RepeatedField.init(self.ids, 1) };
    }
};

/// `SetPayloadPoints { collection_name = 1; wait = 2; map<string, Value>
/// payload = 3; PointsSelector points_selector = 5; ordering = 6;
/// shard_key_selector = 7; key = 8; timeout = 9; }` (VERIFIED, points.proto).
/// `PointsSelector { PointsIdsList points = 1; Filter filter = 2; }`,
/// `PointsIdsList { repeated PointId ids = 1; }`.
pub const SetPayloadPoints = struct {
    key: ?[]const u8 = null,
    collection_name: []const u8 = &.{},
    options: WriteOptions = .{},
    /// As `PointStruct.payload_raw`: the span of the map entries.
    payload_raw: ?[]const u8 = null,
    /// The number of the field `payload_raw` repeats.
    payload_field: u32 = 0,
    selector: ?PointsSelector = null,

    const Field = enum { skip, collection, wait, payload, payload_keys, selector, shard_key, key, timeout };
    /// Set and overwrite. Field 6 is `WriteOrdering`, ignored.
    pub const message = [_]Field{ .skip, .collection, .wait, .payload, .skip, .selector, .skip, .shard_key, .key, .timeout };
    /// `DeletePayloadPoints`: the keys to remove rather than entries.
    pub const keys_message = [_]Field{ .skip, .collection, .wait, .payload_keys, .skip, .selector, .skip, .shard_key, .timeout };
    /// `PointsUpdateOperation.SetPayload` and `OverwritePayload`.
    pub const operation = [_]Field{ .skip, .payload, .selector, .shard_key, .key };
    /// `PointsUpdateOperation.DeletePayload`.
    pub const keys_operation = [_]Field{ .skip, .payload_keys, .selector, .shard_key };

    pub fn decode(r: *Reader) DecodeError!SetPayloadPoints {
        return decodeAs(r, &message);
    }

    pub fn decodeAs(r: *Reader, layout: []const Field) DecodeError!SetPayloadPoints {
        var out: SetPayloadPoints = .{};
        var payload_start: ?usize = null;
        var payload_end: usize = 0;
        while (!r.atEnd()) {
            const before = r.pos;
            const t = try r.tag();
            const field = fieldAt(layout, t.field);
            switch (field) {
                .collection => out.collection_name = try r.bytes(),
                .wait => out.options.wait = try r.boolean(),
                .payload, .payload_keys => {
                    if (t.wire_type != .length_delimited) return error.InvalidWireType;
                    const item = try r.bytes();
                    if (field == .payload) try validateEntry(item);
                    if (payload_start == null) payload_start = before;
                    payload_end = r.pos;
                    out.payload_field = t.field;
                },
                .selector => out.selector = try PointsSelector.decode(r, out.selector),
                .shard_key => return sharding(),
                .key => out.key = try r.bytes(),
                .timeout => out.options.timeout = try queries_mod.readTimeout(r),
                .skip => try r.skip(t.wire_type),
            }
        }
        out.payload_raw = if (payload_start) |s| r.buf[s..payload_end] else null;
        return out;
    }
};

/// `DeletePoints { collection_name = 1; wait = 2; PointsSelector points = 3;
/// ordering = 4; shard_key_selector = 5; timeout = 6; }`, `PointsSelector {
/// oneof { PointsIdsList points = 1; Filter filter = 2; } }` (VERIFIED,
/// points.proto at Qdrant 850859ec9).
pub const DeletePoints = struct {
    collection_name: []const u8 = &.{},
    options: WriteOptions = .{},
    selector: ?PointsSelector = null,

    vectors_raw: ?[]const u8 = null,

    const Field = enum { skip, collection, wait, selector, vector_names, shard_key, timeout };
    /// Delete, and `ClearPayloadPoints`. Field 4 is `WriteOrdering`, ignored.
    pub const message = [_]Field{ .skip, .collection, .wait, .selector, .skip, .shard_key, .timeout };
    /// `DeletePointVectors`, whose ordering is field 5.
    pub const vectors_message = [_]Field{ .skip, .collection, .wait, .selector, .vector_names, .skip, .shard_key, .timeout };
    /// `PointsUpdateOperation.DeletePoints` and `ClearPayload`.
    pub const operation = [_]Field{ .skip, .selector, .shard_key };
    /// `PointsUpdateOperation.DeleteVectors`.
    pub const vectors_operation = [_]Field{ .skip, .selector, .vector_names, .shard_key };

    pub fn decode(r: *Reader) DecodeError!DeletePoints {
        return decodeAs(r, &message);
    }

    pub fn decodeAs(r: *Reader, layout: []const Field) DecodeError!DeletePoints {
        var out: DeletePoints = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (fieldAt(layout, t.field)) {
                .collection => out.collection_name = try r.bytes(),
                .wait => out.options.wait = try r.boolean(),
                .selector => out.selector = try PointsSelector.decode(r, out.selector),
                .vector_names => out.vectors_raw = try r.bytes(),
                .shard_key => return sharding(),
                .timeout => out.options.timeout = try queries_mod.readTimeout(r),
                .skip => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

// =========================================================================
// Responses
// =========================================================================

/// `ScoredPoint { PointId id = 1; map<string,Value> payload = 2; float score = 3;
///                uint64 version = 5; Vectors vectors = 6; ... }`
pub const ScoredPoint = struct {
    id: PointId,
    score: f32,
    version: u64 = 0,
    /// As `RetrievedPoint.payload`; `with_payload` fills it.
    payload: []const u8 = &.{},
    /// `optional OrderValue order_value = 8`, an `order_by` query's.
    order_value: ?value_mod.OrderValue = null,

    pub fn encode(self: ScoredPoint, w: *Writer) Writer.Error!void {
        // `maxEncodedSize` is a *promise* the batch sizer in `api/query_response.zig`
        // spends: `queryBatchFits` multiplies it by the point count to decide
        // whether a response can be encoded at all, and answers before a byte
        // is written. If this function ever writes more than the promise, that
        // sizer says yes to what does not fit and the encode fails mid-response
        // (after the headers, where there is no status left to send). The two
        // are hand-kept in different scopes, so the relation is stated here
        // rather than trusted.
        const start = w.pos;
        defer std.debug.assert(w.pos - start <= maxEncodedSize() + payloadEncodedBound(self.payload) + @as(usize, if (self.order_value != null) order_value_max else 0));
        {
            const n = try w.beginNested(1, 2);
            try self.id.encode(w);
            try w.endNested(n);
        }
        try writePayloadEntries(w, 2, self.payload);
        // `Always`: a score of exactly 0.0 is a legitimate result (orthogonal
        // vectors under dot, or an exact match under Euclid), and eliding it
        // would make the client read it as a missing field.
        try w.writeFloatFieldAlways(3, self.score);
        try w.writeVarintField(5, self.version);
        if (self.order_value) |v| try writeOrderValue(w, 8, v);
    }

    /// Upper bound on encoded size, for response buffer sizing. An order
    /// value adds `order_value_max`, which the sizer charges only to a query
    /// that has them, like a payload.
    pub fn maxEncodedSize() usize {
        // tag+len for the nested id (2+2), id payload (1 tag + 10 varint, or a
        // UUID string up to 36 bytes + 2), score (1+4), version (1+10).
        return 4 + 38 + 5 + 11;
    }
};

/// `BatchResult { repeated ScoredPoint result = 1; }`
/// `QueryBatchResponse { repeated BatchResult result = 1; double time = 2; }`
///
/// §2: "the response is `QueryBatchResponse { repeated BatchResult result }`,
/// and `time` (seconds, f64) is read by bfb as the *server-side* timing, it
/// feeds the 'server_timings' histogram, so it must be measured honestly at the
/// RPC boundary."
pub const QueryBatchResponseWriter = struct {
    w: *Writer,
    /// `QueryResponse`'s shape: the points at field 1 with no `BatchResult`.
    flat: bool = false,

    pub fn init(w: *Writer) QueryBatchResponseWriter {
        return .{ .w = w };
    }

    /// Begin one `BatchResult`. A 4-byte length reservation covers up to
    /// 2^28 bytes, far beyond any single batch result.
    pub fn beginBatch(self: *QueryBatchResponseWriter) Writer.Error!Writer.Nested {
        return self.w.beginNested(1, 4);
    }

    pub fn endBatch(self: *QueryBatchResponseWriter, n: Writer.Nested) Writer.Error!void {
        return self.w.endNested(n);
    }
};

/// `UpdateResult { uint64 operation_id = 1; UpdateStatus status = 2; }`
/// `PointsOperationResponse { UpdateResult result = 1; double time = 2; }`
pub const UpdateStatus = enum(u32) {
    unknown = 0,
    acknowledged = 1,
    completed = 2,
    clock_rejected = 3,
    wait_timeout = 4,
};

/// `time` is not written here: the server appends it to every response
/// that has one, measured over the whole handler (`Completion.time_field`).
pub const PointsOperationResponse = struct {
    operation_id: u64,
    status: UpdateStatus,

    pub fn encode(self: PointsOperationResponse, w: *Writer) Writer.Error!void {
        const n = try w.beginNested(1, 2);
        try w.writeVarintField(1, self.operation_id);
        try w.writeVarintField(2, @backingInt(self.status));
        try w.endNested(n);
    }
};

// =========================================================================
// Collections (`collection_config.zig`)
// =========================================================================

const collection_config = @import("collection_config.zig");
pub const CollectionStatus = collection_config.CollectionStatus;
pub const VectorParams = collection_config.VectorParams;
pub const SparseVectorEntry = collection_config.SparseVectorEntry;
pub const HnswConfigDiff = collection_config.HnswConfigDiff;
pub const CreateCollection = collection_config.CreateCollection;
pub const QuantSpec = collection_config.QuantSpec;
pub const decodeQuantizationConfig = collection_config.decodeQuantizationConfig;
