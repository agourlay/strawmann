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
const builtin = @import("builtin");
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
// Point IDs
// =========================================================================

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

// =========================================================================
// Vectors
// =========================================================================

/// `DenseVector { repeated float data = 1; }`
///
/// The fp32 fast path of §6.2: "`DenseVector.data` decode: bounds-check, then
/// one memcpy into the destination slot in the vector arena. Never
/// element-wise." The packed run is "one length-delimited little-endian `f32`
/// run. On x86-64 this is byte-identical to our in-memory layout" (§2), so the
/// decode keeps the bytes and the arena copies them as they are.
pub const DenseVector = struct {
    /// Borrowed raw bytes of the packed float run, still in the frame buffer.
    /// Kept as bytes rather than `[]const f32` because §2 warns the payload is
    /// not guaranteed 4-byte aligned.
    raw: []const u8,

    pub fn decode(r: *Reader) DecodeError!DenseVector {
        // Byte-identical only on a little-endian target: on a big-endian one
        // the copy would silently produce reversed floats, so no error, just
        // wrong vectors and wrong neighbours. Fail the build instead.
        comptime std.debug.assert(builtin.target.cpu.arch.endian() == .little);
        var raw: []const u8 = &.{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => {
                    if (t.wire_type != .length_delimited) {
                        // Unpacked repeated float is legal proto3 but no client
                        // emits it for this field; treat it as malformed rather
                        // than growing a slow path nothing exercises.
                        return DecodeError.InvalidArgument;
                    }
                    raw = try r.bytes();
                    if (raw.len % 4 != 0) return wire.Error.InvalidPackedLength;
                },
                else => try r.skip(t.wire_type),
            }
        }
        return .{ .raw = raw };
    }

    pub fn dim(self: DenseVector) usize {
        return self.raw.len / 4;
    }

    /// Copy into an aligned destination. One memcpy (§6.2).
    pub fn copyInto(self: DenseVector, dst: []f32) DecodeError!usize {
        const count = self.dim();
        if (count > dst.len) return DecodeError.InvalidArgument;
        @memcpy(std.mem.sliceAsBytes(dst[0..count]), self.raw);
        return count;
    }
};

/// `SparseVector { repeated float values = 1; repeated uint32 indices = 2; }`,
/// both packed, borrowed from the frame (VERIFIED, points.proto at Qdrant dev
/// 4f4580b8c). Also the legacy `Vector { data = 1; SparseIndices indices = 2 }`
/// form, whose `SparseIndices { repeated uint32 data = 1; }` holds the indices.
pub const SparseVector = struct {
    /// Packed little-endian `f32`s.
    values: []const u8 = &.{},
    /// Packed varints.
    indices: []const u8 = &.{},

    pub fn decode(r: *Reader) DecodeError!SparseVector {
        var out: SparseVector = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.values = try packedBytes(r, t.wire_type, "SparseVector.values"),
                2 => out.indices = try packedBytes(r, t.wire_type, "SparseVector.indices"),
                else => try r.skip(t.wire_type),
            }
        }
        if (out.values.len % 4 != 0) return wire.Error.InvalidPackedLength;
        return out;
    }

    /// The number of values.
    pub fn len(self: SparseVector) usize {
        return self.values.len / 4;
    }

    /// Decode into `indices` and `values`, returning the count. Qdrant's
    /// validation: as many indices as values (INVALID_ARGUMENT otherwise).
    pub fn read(self: SparseVector, indices: []u32, values: []f32) DecodeError!usize {
        const n = self.len();
        if (n > values.len) return DecodeError.InvalidArgument;
        @memcpy(std.mem.sliceAsBytes(values[0..n]), self.values);
        var ir = Reader.init(self.indices);
        var k: usize = 0;
        while (!ir.atEnd()) : (k += 1) {
            if (k >= n) return invalidArgument("sparse vector has more indices than values");
            const v = try ir.varint();
            if (v > std.math.maxInt(u32)) return invalidArgument("sparse index exceeds u32");
            indices[k] = @intCast(v);
        }
        if (k != n) return invalidArgument("sparse vector has fewer indices than values");
        return n;
    }
};

/// A packed repeated scalar field's bytes. Unpacked (one tag per element) is
/// refused: no current client sends it, and collecting it needs scratch the
/// decoder does not own.
fn packedBytes(r: *Reader, wt: wire.WireType, what: []const u8) DecodeError![]const u8 {
    if (wt != .length_delimited) return unimplemented(what);
    return r.bytes();
}

/// `MultiDenseVector { repeated DenseVector vectors = 1; }`: a multivector's
/// sub-vectors, borrowed from the frame and walked on demand.
pub const MultiDenseVector = struct {
    raw: []const u8,

    /// The sub-vectors, checked: at least one, and every one `dim` floats.
    pub fn decode(r: *Reader) DecodeError!MultiDenseVector {
        const raw = r.buf[r.pos..];
        var it = Reader.init(raw);
        var n: usize = 0;
        while (!it.atEnd()) {
            const t = try it.tag();
            if (t.field != 1) {
                try it.skip(t.wire_type);
                continue;
            }
            var sub = try it.nested();
            _ = try DenseVector.decode(&sub);
            n += 1;
        }
        r.pos = r.buf.len;
        if (n == 0) return invalidArgument("a multivector needs at least one sub-vector");
        return .{ .raw = raw };
    }

    /// Copy every sub-vector into `dst`, consecutively; each must be `dim`
    /// floats. Returns the floats written.
    pub fn copyInto(self: MultiDenseVector, dst: []f32, dim: usize) DecodeError!usize {
        var it = Reader.init(self.raw);
        var at: usize = 0;
        while (!it.atEnd()) {
            const t = try it.tag();
            if (t.field != 1) {
                try it.skip(t.wire_type);
                continue;
            }
            var sub = try it.nested();
            const d = try DenseVector.decode(&sub);
            if (d.dim() != dim) return invalidArgument("multivector sub-vector dimension does not match collection");
            if (at + dim > dst.len) return invalidArgument("multivector too large");
            _ = try d.copyInto(dst[at .. at + dim]);
            at += dim;
        }
        return at;
    }
};

/// `Vector { oneof { DenseVector dense = 101; SparseVector sparse = 102;
///                   MultiDenseVector multi_dense = 103; Document/Image/... } }`
///
/// Dense, sparse (a named sparse space, `core/sparse.zig`) or a multivector
/// (`core/multivector.zig`); the rest are refused by name.
pub const Vector = union(enum) {
    dense: DenseVector,
    sparse: SparseVector,
    multi: MultiDenseVector,

    // Field numbers transcribed from qdrant 1.19's `Vector` message and
    // VERIFIED against the generated `qdrant-client` code, not guessed.
    //
    // The dense variant lives at **101**, not 1. `Vector` carries a legacy
    // `repeated float data = 1` from before the oneof existed, and the modern
    // oneof was given a high tag range to avoid colliding with it. Decoding
    // tag 1 as the dense message, the obvious reading of the .proto, makes
    // every upsert from a current client fail with "vector is required", and
    // decoding tag 101 as unknown makes it fail silently instead. Both were
    // reachable here before the numbers were checked against the client.
    const f_legacy_data = 1;
    const f_legacy_indices = 2;
    const f_legacy_vectors_count = 3;
    const f_dense = 101;
    const f_sparse = 102;
    const f_multi_dense = 103;
    const f_document = 104;
    const f_image = 105;
    const f_object = 106;

    pub fn decode(r: *Reader) DecodeError!Vector {
        var out: ?Vector = null;
        // The legacy form: `data` is a dense vector unless `indices` came
        // with it, which makes the pair a sparse one.
        var legacy_data: ?[]const u8 = null;
        var legacy_indices: ?[]const u8 = null;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                // `repeated float data = 1`. prost packs proto3 repeated
                // scalars, so a client that still sends it sends the
                // length-delimited form; the unpacked form is refused.
                f_legacy_data => switch (t.wire_type) {
                    .length_delimited => {
                        const raw = try r.bytes();
                        if (raw.len % 4 != 0) return wire.Error.InvalidPackedLength;
                        legacy_data = raw;
                    },
                    .fixed32 => return unimplemented("unpacked repeated float in Vector.data"),
                    else => return DecodeError.InvalidArgument,
                },
                f_legacy_indices => {
                    var sub = try r.nested();
                    var idx: []const u8 = &.{};
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        if (st.field == 1) idx = try packedBytes(&sub, st.wire_type, "SparseIndices.data") else try sub.skip(st.wire_type);
                    }
                    legacy_indices = idx;
                },
                f_legacy_vectors_count => try r.skip(t.wire_type),
                f_dense => {
                    var sub = try r.nested();
                    out = .{ .dense = try DenseVector.decode(&sub) };
                },
                f_sparse => {
                    var sub = try r.nested();
                    out = .{ .sparse = try SparseVector.decode(&sub) };
                },
                f_multi_dense => {
                    var sub = try r.nested();
                    out = .{ .multi = try MultiDenseVector.decode(&sub) };
                },
                // §1 non-goals: inference variants.
                f_document => return unimplemented("Document inference vectors"),
                f_image => return unimplemented("Image inference vectors"),
                f_object => return unimplemented("Object inference vectors"),
                else => try r.skip(t.wire_type),
            }
        }
        if (out) |v| return v;
        if (legacy_indices) |idx| return .{ .sparse = .{ .values = legacy_data orelse &.{}, .indices = idx } };
        if (legacy_data) |raw| return .{ .dense = .{ .raw = raw } };
        return DecodeError.InvalidArgument;
    }
};

/// `NamedVectors { map<string, Vector> vectors = 1; }`, walked entry by entry
/// over the borrowed bytes `Vectors.named` holds.
pub const NamedVectorIterator = struct {
    r: Reader,

    pub fn init(named: []const u8) NamedVectorIterator {
        return .{ .r = Reader.init(named) };
    }

    pub const Entry = struct { name: []const u8, vector: Vector };

    pub fn next(self: *NamedVectorIterator) DecodeError!?Entry {
        while (!self.r.atEnd()) {
            const t = try self.r.tag();
            if (t.field != 1) {
                try self.r.skip(t.wire_type);
                continue;
            }
            var e = try self.r.nested();
            var name: []const u8 = &.{};
            var vector: ?Vector = null;
            while (!e.atEnd()) {
                const et = try e.tag();
                switch (et.field) {
                    1 => name = try e.bytes(),
                    2 => {
                        var sub = try e.nested();
                        vector = try Vector.decode(&sub);
                    },
                    else => try e.skip(et.wire_type),
                }
            }
            return .{ .name = name, .vector = vector orelse return invalidArgument("named vector has no value") };
        }
        return null;
    }
};

/// `Vectors { oneof { Vector vector = 1; NamedVectors vectors = 2; } }`
///
/// §3: "Named vectors: support the empty-name default plus N named spaces
/// (bfb's `--vectors-per-point` > 1 needs this), but optimise the single-space
/// case." The single unnamed vector is field 1 and is the fast path; named
/// vectors arrive as a map in field 2, which the upsert handler refuses as
/// unimplemented (phase 2).
///
/// One of the two, or neither. A struct of two optionals let an empty `vectors {}`
/// reach the upsert handler as "named vector spaces (phase 2)", for a point
/// that sent no vector at all; a union gives that case its own arm.
pub const Vectors = union(enum) {
    /// Neither field was sent.
    none,
    /// The unnamed default vector, field 1.
    single: Vector,
    /// Named vectors, field 2, borrowed from the frame.
    named: []const u8,

    pub fn decode(r: *Reader) DecodeError!Vectors {
        // A oneof keeps the last of its fields on the wire.
        var out: Vectors = .none;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => {
                    var sub = try r.nested();
                    out = .{ .single = try Vector.decode(&sub) };
                },
                2 => out = .{ .named = try r.bytes() },
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }
};

// =========================================================================
// Repeated fields
// =========================================================================

/// Walks one repeated, length-delimited field of a message body: the
/// `points` of an upsert, the `query_points` of a batch, the `ids` of a
/// selector. Four iterators and two counters used to be five copies of this
/// loop, differing only in the field number and what they did with the bytes.
pub const RepeatedField = struct {
    r: Reader,
    field: u32,

    pub fn init(body: []const u8, field: u32) RepeatedField {
        return .{ .r = Reader.init(body), .field = field };
    }

    /// The next entry as a nested reader (depth-tracked), or null at the end.
    pub fn nextNested(self: *RepeatedField) DecodeError!?Reader {
        while (!self.r.atEnd()) {
            const t = try self.r.tag();
            if (t.field == self.field and t.wire_type == .length_delimited) return try self.r.nested();
            try self.r.skip(t.wire_type);
        }
        return null;
    }

    /// Pass over `n` entries by their length, without decoding them: reaching
    /// entry `i` costs `i` length reads rather than `i` decodes, which is
    /// what keeps a fanned-out batch linear (`api/batch.zig` `BatchJob`).
    pub fn skip(self: *RepeatedField, n: usize) DecodeError!void {
        var left = n;
        while (left > 0 and !self.r.atEnd()) {
            const t = try self.r.tag();
            if (t.field == self.field and t.wire_type == .length_delimited) {
                _ = try self.r.bytes();
                left -= 1;
                continue;
            }
            try self.r.skip(t.wire_type);
        }
    }
};

// =========================================================================
// Upsert
// =========================================================================

/// `PointStruct { PointId id = 1; map<string, Value> payload = 3; Vectors vectors = 4; }`
pub const PointStruct = struct {
    id: PointId,
    vectors: Vectors,
    /// Borrowed, undecoded: the bytes of the message from the first `payload`
    /// map entry to the end of the last, tags included, so
    /// `payload.WireEntries` can walk them. The store keeps entries as they
    /// arrived (§3: an opaque blob), so nothing here decodes a `Value`. It
    /// used to be `r.bytes()` of *one* entry, which for a two-key payload was
    /// the second key only.
    payload_raw: ?[]const u8 = null,

    /// `map<string, Value> payload = 3`.
    pub const payload_field: u32 = 3;

    pub fn decode(r: *Reader) DecodeError!PointStruct {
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
                    _ = try r.bytes();
                    if (payload_start == null) payload_start = before;
                    payload_end = r.pos;
                },
                4 => {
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
const readTimestampBound = filter.readTimestampBound;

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
    with_vectors: bool = false,
    order_by: ?OrderBy = null,
    has_shard_key: bool = false,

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
                // The same rule as `QueryPoints`: `enable` answers, an
                // include/exclude selector is refused by name rather than
                // answered with every field.
                6 => out.with_payload = try decodeWithPayloadSelector(r),
                7 => out.with_vectors = try decodeWithVectorsSelector(r),
                9 => {
                    _ = try r.bytes();
                    out.has_shard_key = true;
                },
                10 => {
                    var sub = try r.nested();
                    out.order_by = try OrderBy.decode(&sub);
                },
                // 8 read_consistency, 11 timeout: accepted and ignored.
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

/// `UpsertPoints { string collection_name = 1; bool wait = 2;
///                 repeated PointStruct points = 3; WriteOrdering ordering = 4;
///                 ShardKeySelector shard_key_selector = 5; }`
///
/// Points are **not** decoded eagerly into a list. `points_raw` is the
/// remaining frame bytes and the handler iterates them, decoding each point
/// straight into the arena, §6.2: "Upsert decode writes **directly into final
/// storage**, the point's vector lands in `vectors.bin`'s mapped arena, not in
/// an intermediate `Vec<f32>`."
pub const UpsertPoints = struct {
    collection_name: []const u8 = &.{},
    /// §2: "**`wait` on upsert.** `--wait-on-upsert` sets `wait: true`. Honour
    /// it as 'visible to subsequent reads', not as 'fsynced'."
    wait: bool = false,
    body: []const u8 = &.{},

    pub fn decode(r: *Reader) DecodeError!UpsertPoints {
        var out: UpsertPoints = .{};
        out.body = r.buf;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
                2 => out.wait = try r.boolean(),
                3 => try r.skip(t.wire_type), // iterated separately
                4 => try r.skip(t.wire_type), // WriteOrdering: accepted, ignored
                // Fields that change what an upsert *does*, refused by name
                // rather than skipped: `update_mode: update_only` answered
                // with an unconditional upsert and `Completed` inserted the
                // points the client asked not to insert (VERIFIED numbers,
                // points.proto: shard_key_selector = 5, update_filter = 6,
                // update_mode = 8).
                5 => return unimplemented("sharding (§1 non-goal)"),
                6 => return unimplemented("UpsertPoints.update_filter"),
                8 => return unimplemented("UpsertPoints.update_mode"),
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }

    /// Iterate the `points` field without materialising a list.
    pub const PointIterator = struct {
        inner: RepeatedField,

        pub fn next(self: *PointIterator) DecodeError!?PointStruct {
            var sub = (try self.inner.nextNested()) orelse return null;
            return try PointStruct.decode(&sub);
        }
    };

    pub fn pointIterator(self: UpsertPoints) PointIterator {
        return .{ .inner = RepeatedField.init(self.body, 3) };
    }
};

// =========================================================================
// Query
// =========================================================================

/// `SearchParams { uint64 hnsw_ef = 1; bool exact = 2;
///                 QuantizationSearchParams quantization = 3;
///                 bool indexed_only = 4; }`
pub const SearchParams = struct {
    hnsw_ef: ?u64 = null,
    exact: bool = false,
    indexed_only: bool = false,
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
                else => try r.skip(t.wire_type),
            }
        }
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
                3 => out.oversampling = try r.double(),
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
    /// Query-by-existing-point-id. bfb's `--uuid-query` path pre-fetches IDs
    /// via Scroll and then queries by vector, so this is not on the critical
    /// path, but recognising it lets us reject it by name.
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

pub const Query = union(enum) {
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
                2 => return unimplemented("recommend queries"),
                3 => return unimplemented("discover queries"),
                4 => return unimplemented("context queries"),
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
    with_vectors: bool = false,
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
        var saw_limit = false;
        while (!r.atEnd()) {
            const t = try r.tag();
            if (try out.decodeSearchField(r, t.field, f_prefetch)) continue;
            switch (t.field) {
                f_collection_name => out.collection_name = try r.bytes(),
                f_limit => {
                    out.limit = try r.varint();
                    saw_limit = true;
                },
                f_offset => out.offset = try r.varint(),
                f_with_vectors => out.with_vectors = try decodeWithVectorsSelector(r),
                f_with_payload => out.with_payload = try decodeWithPayloadSelector(r),
                // Refused as `Scroll` refuses it: a query scoped to a shard
                // answered from all data is the silent degradation §1 forbids.
                f_shard_key_selector => return unimplemented("sharding (§1 non-goal)"),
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
        if (!saw_limit) out.limit = 10;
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
    /// at Qdrant dev 4f4580b8c). One level only: a nested prefetch is refused.
    pub fn prefetchStage(self: QueryPoints, i: usize) DecodeError!QueryPoints {
        var r = Reader.init(self.prefetch[i]);
        var out: QueryPoints = .{ .collection_name = self.collection_name };
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == 1) return unimplemented("nested prefetch stages");
            if (try out.decodeSearchField(&r, t.field, 1)) continue;
            switch (t.field) {
                7 => out.limit = try r.varint(),
                8 => return unimplemented("prefetch lookup_from"),
                else => try r.skip(t.wire_type),
            }
        }
        if (out.limit == 0) return invalidArgument("prefetch limit must be at least 1");
        out.limit *|= self.prefetch_limit_scale;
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
fn decodeWithPayloadSelector(r: *Reader) DecodeError!bool {
    var sub = try r.nested();
    var enable = false;
    while (!sub.atEnd()) {
        const t = try sub.tag();
        switch (t.field) {
            1 => enable = try sub.boolean(),
            2, 3 => return unimplemented("payload include/exclude selectors"),
            else => try sub.skip(t.wire_type),
        }
    }
    return enable;
}

fn decodeWithVectorsSelector(r: *Reader) DecodeError!bool {
    var sub = try r.nested();
    var enable = false;
    while (!sub.atEnd()) {
        const t = try sub.tag();
        switch (t.field) {
            1 => enable = try sub.boolean(),
            2 => return unimplemented("named vector output selectors"),
            else => try sub.skip(t.wire_type),
        }
    }
    return enable;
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
    query: QueryPoints = .{},
    group_by: []const u8 = &.{},
    group_size: u64 = 10,

    pub fn decode(r: *Reader) DecodeError!QueryPointGroups {
        var out: QueryPointGroups = .{ .query = .{ .limit = 3 } };
        const q = &out.query;
        while (!r.atEnd()) {
            const t = try r.tag();
            if (try q.decodeSearchField(r, t.field, 2)) continue;
            switch (t.field) {
                1 => q.collection_name = try r.bytes(),
                8 => q.with_payload = try decodeWithPayloadSelector(r),
                9 => q.with_vectors = try decodeWithVectorsSelector(r),
                10 => return unimplemented("lookup_from"),
                11 => q.limit = try r.varint(),
                12 => out.group_size = try r.varint(),
                13 => out.group_by = try r.bytes(),
                15 => return unimplemented("with_lookup"),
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
    collection_name: []const u8 = &.{},
    body: []const u8 = &.{},

    pub fn decode(r: *Reader) DecodeError!QueryBatchPoints {
        var out: QueryBatchPoints = .{};
        out.body = r.buf;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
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

// =========================================================================
// Payload index and SetPayload (§2 phases 2 and 3)
// =========================================================================

/// `CreateFieldIndexCollection { collection_name = 1; wait = 2; field_name = 3;
/// FieldType field_type = 4; PayloadIndexParams field_index_params = 5;
/// ordering = 6; timeout = 7; }` (VERIFIED, points.proto).
pub const CreateFieldIndexCollection = struct {
    collection_name: []const u8 = &.{},
    wait: bool = false,
    field_name: []const u8 = &.{},
    /// `optional FieldType field_type`: null when absent, which is not
    /// keyword (Keyword is 0 sent explicitly, as bfb does for `-k`).
    field_type: ?u64 = null,
    /// The `PayloadIndexParams` oneof variant sent, by field number
    /// (text 1, integer 2, keyword 3, ...), so the handler can check it
    /// against `field_type` as Qdrant does.
    params_variant: ?u32 = null,
    /// `PayloadIndexParams.text_index_params` (field 1 of its oneof), when sent.
    text_params: ?TextIndexParams = null,

    pub fn decode(r: *Reader) DecodeError!CreateFieldIndexCollection {
        var out: CreateFieldIndexCollection = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
                2 => out.wait = try r.boolean(),
                3 => out.field_name = try r.bytes(),
                4 => out.field_type = try r.varint(),
                // `PayloadIndexParams { oneof index_params { TextIndexParams
                // text_index_params = 1; IntegerIndexParams = 2;
                // KeywordIndexParams = 3; ... } }` (VERIFIED, collections.proto
                // at Qdrant 850859ec9). The text index's parameters decide what
                // it computes and are read; the keyword and integer ones
                // (`is_tenant, on_disk, enable_hnsw, prefix, memory`) tune an
                // index whose only representation here is a posting list, and
                // are accepted and ignored, like `WriteOrdering`. Every
                // variant's `nested` changes what is indexed, and is refused.
                5 => {
                    var sub = try r.nested();
                    while (!sub.atEnd()) {
                        const pt = try sub.tag();
                        switch (pt.field) {
                            1 => {
                                var tp = try sub.nested();
                                out.text_params = try TextIndexParams.decode(&tp);
                                out.params_variant = 1;
                            },
                            2...8 => {
                                var vp = try sub.nested();
                                try refuseNestedIndex(&vp, nested_field[pt.field]);
                                out.text_params = null;
                                out.params_variant = pt.field;
                            },
                            else => try sub.skip(pt.wire_type),
                        }
                    }
                },
                6, 7 => try r.skip(t.wire_type),
                else => try r.skip(t.wire_type),
            }
        }
        if (out.field_name.len == 0) return invalidArgument("field_name is required");
        return out;
    }

    /// The field number of `optional string nested` in each
    /// `PayloadIndexParams` variant, by the variant's oneof field number:
    /// Integer 7, Keyword 6, Float 5, Geo 4, Bool 4, Datetime 5, Uuid 5
    /// (VERIFIED, collections.proto at Qdrant e58b886f3). Text's is 13, read
    /// by `TextIndexParams`.
    pub const nested_field = [_]u32{ 0, 13, 7, 6, 5, 4, 4, 5, 5 };

    /// The `PayloadIndexParams` variant that goes with each `FieldType`
    /// (Keyword 0 .. Uuid 7), as Qdrant's `convert_field_type` pairs them.
    pub const params_variant_of_type = [_]u32{ 3, 2, 4, 5, 1, 6, 7, 8 };

    /// An array-element (`nested`) index is not built here; refuse it by
    /// name rather than build a flat index over the same path.
    fn refuseNestedIndex(r: *Reader, field: u32) DecodeError!void {
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field == field) return unimplemented("nested (array element) payload indexes");
            try r.skip(t.wire_type);
        }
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
    tokenizer: TokenizerType = .unknown,
    lowercase: ?bool = null,
    token_len_bounds: bool = false,
    /// `StopwordsSet.languages` (field 1), each a language name.
    // SAFETY: only the first `stopword_language_count` entries are read.
    stopword_languages: [4][]const u8 = undefined,
    stopword_language_count: usize = 0,
    /// `StopwordsSet.custom` (field 2) was non-empty.
    custom_stopwords: bool = false,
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
                3, 4 => {
                    _ = try r.varint();
                    out.token_len_bounds = true;
                },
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
                                _ = try sub.bytes();
                                out.custom_stopwords = true;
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
                13 => return unimplemented("nested (array element) payload indexes"),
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

/// `SetPayloadPoints { collection_name = 1; wait = 2; map<string, Value>
/// payload = 3; PointsSelector points_selector = 5; ordering = 6;
/// shard_key_selector = 7; key = 8; timeout = 9; }` (VERIFIED, points.proto).
/// `PointsSelector { PointsIdsList points = 1; Filter filter = 2; }`,
/// `PointsIdsList { repeated PointId ids = 1; }`.
pub const SetPayloadPoints = struct {
    collection_name: []const u8 = &.{},
    wait: bool = false,
    /// As `PointStruct.payload_raw`: the span of the map entries.
    payload_raw: ?[]const u8 = null,
    /// `PointsIdsList` bytes, when the selector is a list of ids.
    ids_raw: ?[]const u8 = null,
    /// `Filter` bytes, when the selector is a filter.
    filter_raw: ?[]const u8 = null,

    pub const payload_field: u32 = 3;

    pub fn decode(r: *Reader) DecodeError!SetPayloadPoints {
        var out: SetPayloadPoints = .{};
        var payload_start: ?usize = null;
        var payload_end: usize = 0;
        while (!r.atEnd()) {
            const before = r.pos;
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
                2 => out.wait = try r.boolean(),
                payload_field => {
                    _ = try r.bytes();
                    if (payload_start == null) payload_start = before;
                    payload_end = r.pos;
                },
                5 => {
                    var sel = try r.nested();
                    while (!sel.atEnd()) {
                        const st = try sel.tag();
                        switch (st.field) {
                            1 => out.ids_raw = try sel.bytes(),
                            2 => out.filter_raw = try sel.bytes(),
                            else => try sel.skip(st.wire_type),
                        }
                    }
                },
                7 => return unimplemented("sharding (§1 non-goal)"),
                // A JSON path into the payload: this store is opaque blobs.
                8 => return unimplemented("SetPayload.key (a nested payload path)"),
                else => try r.skip(t.wire_type),
            }
        }
        out.payload_raw = if (payload_start) |s| r.buf[s..payload_end] else null;
        return out;
    }

    /// The ids of a `PointsIdsList` selector.
    pub const IdIterator = struct {
        inner: RepeatedField,

        pub fn next(self: *IdIterator) DecodeError!?PointId {
            var sub = (try self.inner.nextNested()) orelse return null;
            return try PointId.decode(&sub);
        }
    };

    pub fn idIterator(self: SetPayloadPoints) IdIterator {
        return .{ .inner = RepeatedField.init(self.ids_raw orelse &.{}, 1) };
    }
};

// =========================================================================
// Responses
// =========================================================================

/// `DeletePoints { collection_name = 1; wait = 2; PointsSelector points = 3;
/// ordering = 4; shard_key_selector = 5; timeout = 6; }`, `PointsSelector {
/// oneof { PointsIdsList points = 1; Filter filter = 2; } }` (VERIFIED,
/// points.proto at Qdrant 850859ec9).
pub const DeletePoints = struct {
    collection_name: []const u8 = &.{},
    wait: bool = false,
    ids_raw: ?[]const u8 = null,
    filter_raw: ?[]const u8 = null,

    pub fn decode(r: *Reader) DecodeError!DeletePoints {
        var out: DeletePoints = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => out.collection_name = try r.bytes(),
                2 => out.wait = try r.boolean(),
                3 => {
                    var sel = try r.nested();
                    while (!sel.atEnd()) {
                        const st = try sel.tag();
                        switch (st.field) {
                            1 => out.ids_raw = try sel.bytes(),
                            2 => out.filter_raw = try sel.bytes(),
                            else => try sel.skip(st.wire_type),
                        }
                    }
                },
                5 => return unimplemented("sharding (§1 non-goal)"),
                else => try r.skip(t.wire_type),
            }
        }
        return out;
    }

    pub fn idIterator(self: DeletePoints) SetPayloadPoints.IdIterator {
        return .{ .inner = RepeatedField.init(self.ids_raw orelse &.{}, 1) };
    }
};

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
        // `maxEncodedSize` is a *promise* the batch sizer in `api/search.zig`
        // spends: `queryBatchFits` multiplies it by the point count to decide
        // whether a response can be encoded at all, and answers before a byte
        // is written. If this function ever writes more than the promise, that
        // sizer says yes to what does not fit and the encode fails mid-response
        // — after the headers, where there is no status left to send. The two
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

    pub fn point(self: *QueryBatchResponseWriter, p: ScoredPoint) Writer.Error!void {
        // Two length bytes hold 16 KiB; a payload can be larger, and a body
        // that outgrows its reservation is an encode failure mid-response.
        const n = try self.w.beginNested(1, if (p.payload.len > 8000) 3 else 2);
        try p.encode(self.w);
        try self.w.endNested(n);
    }
};

/// `UpdateResult { uint64 operation_id = 1; UpdateStatus status = 2; }`
/// `PointsOperationResponse { UpdateResult result = 1; double time = 2; }`
pub const UpdateStatus = enum(u32) {
    unknown = 0,
    acknowledged = 1,
    completed = 2,
    clock_rejected = 3,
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
