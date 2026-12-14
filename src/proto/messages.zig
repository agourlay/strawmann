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
const wire = @import("wire.zig");
const payload = @import("../core/payload.zig");
const formula = @import("../core/formula.zig");
const text_mod = @import("../text/text.zig");
const Reader = wire.Reader;
const Writer = wire.Writer;

pub const DecodeError = wire.Error || error{
    /// A field is set that names a feature outside the scope of §1.
    Unimplemented,
    /// A required field is absent or a value is out of range.
    InvalidArgument,
};

/// Names the specific construct that was unimplemented, so the gRPC status
/// message can say which one rather than "unimplemented".
///
/// §2: "Return proper gRPC status codes in trailers, with `grpc-message` set,
/// so failures are legible rather than showing up as timeouts."
pub threadlocal var unimplemented_detail: []const u8 = "";

fn unimplemented(what: []const u8) DecodeError {
    unimplemented_detail = what;
    return DecodeError.Unimplemented;
}

/// The same for INVALID_ARGUMENT: which field, and why. Empty when the decoder
/// had nothing more specific to say than "missing or invalid field". The API
/// layer reads it once and clears it, so a detail cannot outlive the request
/// that set it and attach itself to a later, unrelated failure.
pub threadlocal var invalid_detail: []const u8 = "";

fn invalidArgument(what: []const u8) DecodeError {
    invalid_detail = what;
    return DecodeError.InvalidArgument;
}

/// The detail behind the last `InvalidArgument`, cleared on the way out so a
/// request whose decoder set none cannot be answered with a stale one from
/// an earlier request on the same worker. Every reader goes through here.
pub fn takeInvalidDetail() []const u8 {
    const detail = invalid_detail;
    invalid_detail = "";
    return detail;
}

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

    pub fn eql(a: PointId, b: PointId) bool {
        return switch (a) {
            .num => |x| switch (b) {
                .num => |y| x == y,
                .uuid => false,
            },
            .uuid => |x| switch (b) {
                .num => false,
                .uuid => |y| std.mem.eql(u8, x, y),
            },
        };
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
    /// what keeps a fanned-out batch linear (`api.handlers` `BatchJob`).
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

    /// How many entries there are, without decoding them.
    pub fn count(self: *RepeatedField) DecodeError!usize {
        var n: usize = 0;
        while (!self.r.atEnd()) {
            const t = try self.r.tag();
            if (t.field == self.field and t.wire_type == .length_delimited) {
                _ = try self.r.bytes();
                n += 1;
                continue;
            }
            try self.r.skip(t.wire_type);
        }
        return n;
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

// =========================================================================
// Filters (§12 phase 2+: `Filter`/`Condition`/`FieldCondition`/`Match`)
// =========================================================================

/// Decode a `Filter { should = 1; must = 2; must_not = 3; MinShould
/// min_should = 4; }` (VERIFIED, points.proto) into the shape the payload
/// store evaluates. Borrows the bytes.
///
/// Every construct this engine does not evaluate is refused *by name*
/// rather than ignored: a filter condition the engine skipped would return
/// points the client asked not to see, which is the silent degradation §1
/// forbids. Nested `Filter`s in a
/// `Condition` are flattened one level when they carry only `must`, since
/// `must(must(a), must(b))` is `must(a, b)`.
pub fn decodeFilter(bytes: []const u8) DecodeError!payload.Filter {
    var out = payload.Filter{};
    var r = Reader.init(bytes);
    try decodeFilterInto(&r, &out, null);
    return out;
}

/// `Formula { Expression expression = 1; map<string, Value> defaults = 2; }`
/// and its `Expression` oneof (VERIFIED, points.proto at dee95af44), into
/// `out`. Geo distances and datetimes are refused by name; past 64 nodes,
/// 16 payload variables or 16 conditions, the formula is refused rather
/// than cut. What Qdrant refuses when it parses a formula is refused here
/// alike: an empty list operation, a decay's midpoint or scale out of
/// range, an expression with no variant.
pub fn decodeFormula(bytes: []const u8, out: *formula.Formula) DecodeError!void {
    out.* = .{};
    var r = Reader.init(bytes);
    var expression: ?[]const u8 = null;
    var defaults: [payload.max_conditions + formula.max_scores]struct { key: []const u8, value: []const u8 } = undefined;
    var n_defaults: usize = 0;
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => expression = try r.bytes(),
            2 => {
                var entry = try r.nested();
                var key: []const u8 = &.{};
                var value: []const u8 = &.{};
                while (!entry.atEnd()) {
                    const et = try entry.tag();
                    switch (et.field) {
                        1 => key = try entry.bytes(),
                        2 => value = try entry.bytes(),
                        else => try entry.skip(et.wire_type),
                    }
                }
                if (n_defaults == defaults.len) return unimplemented("more than 24 formula defaults");
                defaults[n_defaults] = .{ .key = key, .value = value };
                n_defaults += 1;
            },
            else => try r.skip(t.wire_type),
        }
    }
    out.root = try decodeExpression(expression orelse return invalidArgument("a formula needs an expression"), out);
    for (defaults[0..n_defaults]) |d| {
        const number = payload.valueNumber(d.value);
        if (scoreIndex(d.key)) |i| {
            if (i < formula.max_scores) out.score_defaults[i] = number;
            continue;
        }
        for (out.var_names[0..out.vars.must_len], 0..) |name, i| {
            if (std.mem.eql(u8, name, d.key)) out.var_defaults[i] = if (number) |x| .{ .number = x } else .not_number;
        }
    }
}

/// `$score` is `$score[0]`; `$score[i]` is prefetch `i`. Null for a
/// payload variable.
fn scoreIndex(name: []const u8) ?usize {
    if (std.mem.eql(u8, name, "$score")) return 0;
    if (!std.mem.startsWith(u8, name, "$score[") or !std.mem.endsWith(u8, name, "]")) return null;
    return std.fmt.parseInt(usize, name["$score[".len .. name.len - 1], 10) catch null;
}

fn formulaFull() DecodeError {
    return unimplemented("a formula of more than 64 nodes");
}

fn decodeExpression(bytes: []const u8, f: *formula.Formula) DecodeError!u16 {
    var r = Reader.init(bytes);
    var result: ?u16 = null;
    while (!r.atEnd()) {
        const t = try r.tag();
        result = switch (t.field) {
            1 => f.add(.{ .op = .constant, .value = try r.float() }) catch return formulaFull(),
            2 => try decodeVariable(try r.bytes(), f),
            3 => blk: {
                if (f.n_conds == payload.max_conditions) return unimplemented("more than 16 conditions in a formula");
                const start = f.conds.must_len;
                var cond = try r.nested();
                try decodeCondition(&cond, &f.conds, .must);
                f.cond_start[f.n_conds] = @intCast(start);
                f.cond_len[f.n_conds] = @intCast(f.conds.must_len - start);
                f.n_conds += 1;
                break :blk f.add(.{ .op = .condition, .a = f.n_conds - 1 }) catch return formulaFull();
            },
            4 => return unimplemented("geo_distance in a formula"),
            5, 6 => return unimplemented("datetime in a formula"),
            7, 8, 21, 22 => blk: {
                var kids: [formula.max_nodes]u16 = undefined;
                var n: usize = 0;
                var sub = try r.nested();
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    if (st.field != 1) {
                        try sub.skip(st.wire_type);
                        continue;
                    }
                    if (n == kids.len) return formulaFull();
                    kids[n] = try decodeExpression(try sub.bytes(), f);
                    n += 1;
                }
                if (n == 0) return invalidArgument("a formula operation over a list needs at least one operand");
                const start = f.addKids(kids[0..n]) catch return formulaFull();
                const op: formula.Op = switch (t.field) {
                    7 => .mult,
                    8 => .sum,
                    21 => .max,
                    else => .min,
                };
                break :blk f.add(.{ .op = op, .a = start, .b = @intCast(n) }) catch return formulaFull();
            },
            9 => blk: {
                var sub = try r.nested();
                var left: ?u16 = null;
                var right: ?u16 = null;
                var default: ?f32 = null;
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    switch (st.field) {
                        1 => left = try decodeExpression(try sub.bytes(), f),
                        2 => right = try decodeExpression(try sub.bytes(), f),
                        3 => default = try sub.float(),
                        else => try sub.skip(st.wire_type),
                    }
                }
                break :blk f.add(.{
                    .op = .div,
                    .a = left orelse return invalidArgument("a formula's div needs `left`"),
                    .b = right orelse return invalidArgument("a formula's div needs `right`"),
                    .extra = default != null,
                    .value = default orelse 0,
                }) catch return formulaFull();
            },
            10, 11, 12, 14, 15, 16, 20 => blk: {
                const child = try decodeExpression(try r.bytes(), f);
                const op: formula.Op = switch (t.field) {
                    10 => .neg,
                    11 => .abs,
                    12 => .sqrt,
                    14 => .exp,
                    15 => .log10,
                    16 => .ln,
                    else => .acosh,
                };
                break :blk f.add(.{ .op = op, .a = child }) catch return formulaFull();
            },
            13 => blk: {
                var sub = try r.nested();
                var base: ?u16 = null;
                var exponent: ?u16 = null;
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    switch (st.field) {
                        1 => base = try decodeExpression(try sub.bytes(), f),
                        2 => exponent = try decodeExpression(try sub.bytes(), f),
                        else => try sub.skip(st.wire_type),
                    }
                }
                break :blk f.add(.{
                    .op = .pow,
                    .a = base orelse return invalidArgument("a formula's pow needs `base`"),
                    .b = exponent orelse return invalidArgument("a formula's pow needs `exponent`"),
                }) catch return formulaFull();
            },
            17, 18, 19 => blk: {
                const op: formula.Op = switch (t.field) {
                    17 => .exp_decay,
                    18 => .gauss_decay,
                    else => .lin_decay,
                };
                var sub = try r.nested();
                var x: ?u16 = null;
                var target: ?u16 = null;
                var scale: ?f32 = null;
                var midpoint: ?f32 = null;
                while (!sub.atEnd()) {
                    const st = try sub.tag();
                    switch (st.field) {
                        1 => x = try decodeExpression(try sub.bytes(), f),
                        2 => target = try decodeExpression(try sub.bytes(), f),
                        3 => scale = try sub.float(),
                        4 => midpoint = try sub.float(),
                        else => try sub.skip(st.wire_type),
                    }
                }
                const lambda = formula.decayLambda(op, midpoint, scale) catch |e| return switch (e) {
                    error.BadMidpoint => invalidArgument(if (op == .lin_decay)
                        "Linear decay midpoint should be in the range [0.0, 1.0]"
                    else
                        "Decay midpoint should be in the range (0.0, 1.0)"),
                    error.BadScale => invalidArgument("Decay scale should be non-zero positive"),
                };
                break :blk f.add(.{
                    .op = op,
                    .a = x orelse return invalidArgument("a formula's decay needs `x`"),
                    .b = target orelse 0,
                    .extra = target != null,
                    .value = lambda,
                }) catch return formulaFull();
            },
            else => blk: {
                try r.skip(t.wire_type);
                break :blk result;
            },
        };
    }
    return result orelse invalidArgument("a formula expression with no variant");
}

/// `$score`, `$score[i]`, or a payload key, read as the JSON path a
/// filter's key is.
fn decodeVariable(name: []const u8, f: *formula.Formula) DecodeError!u16 {
    if (scoreIndex(name)) |i| {
        return f.add(.{ .op = .score, .a = std.math.cast(u16, i) orelse std.math.maxInt(u16) }) catch formulaFull();
    }
    if (std.mem.startsWith(u8, name, "$")) return invalidArgument("a formula variable starting with `$` other than `$score`");
    if (f.vars.must_len == payload.max_conditions) return unimplemented("more than 16 payload variables in a formula");
    f.var_names[f.vars.must_len] = name;
    try addKeyed(&f.vars, .must, .{ .key = name, .match = .{ .is_null = true } });
    return f.add(.{ .op = .payload, .a = @intCast(f.vars.must_len - 1) }) catch formulaFull();
}

fn decodeFilterInto(r: *Reader, out: *payload.Filter, forced: ?payload.Filter.Clause) DecodeError!void {
    while (!r.atEnd()) {
        const t = try r.tag();
        const clause: payload.Filter.Clause = switch (t.field) {
            1 => .should,
            2 => .must,
            3 => .must_not,
            4 => return unimplemented("Filter.min_should"),
            else => {
                try r.skip(t.wire_type);
                continue;
            },
        };
        var cond = try r.nested();
        // A nested `must` inside a `must` is the same clause; anything else
        // would need real boolean composition.
        const target = if (forced) |f| blk: {
            if (clause != .must) return unimplemented("a nested Filter with should/must_not conditions");
            break :blk f;
        } else clause;
        try decodeCondition(&cond, out, target);
    }
}

fn decodeCondition(r: *Reader, out: *payload.Filter, clause: payload.Filter.Clause) DecodeError!void {
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => {
                var fc = try r.nested();
                try addKeyed(out, clause, try decodeFieldCondition(&fc));
            },
            // `IsEmptyCondition { string key = 1; }` and `IsNullCondition`,
            // the same shape, which Qdrant checks with `check_is_empty` (every
            // value the path reaches empty) and `check_is_null` (any of them
            // null), lib/segment/src/common/utils.rs:20. The second is the
            // `FieldCondition` form set to `true`; the first is that only
            // where the path reaches one value, so it has its own `Match`.
            2, 5 => {
                var kc = try r.nested();
                const key = try decodeConditionKey(&kc);
                const m: payload.Match = if (t.field == 2) .all_empty else .{ .is_null = true };
                try addKeyed(out, clause, .{ .key = key, .match = m });
            },
            3 => return unimplemented("has_id conditions"),
            4 => {
                if (clause != .must) return unimplemented("a nested Filter under should/must_not");
                var inner = try r.nested();
                try decodeFilterInto(&inner, out, .must);
            },
            6 => return unimplemented("nested (array element) conditions"),
            7 => return unimplemented("has_vector conditions"),
            8 => return unimplemented("slice conditions"),
            else => try r.skip(t.wire_type),
        }
    }
}

/// `FieldCondition { string key = 1; Match match = 2; Range range = 3;
/// GeoBoundingBox geo_bounding_box = 4; GeoRadius geo_radius = 5;
/// ValuesCount values_count = 6; GeoPolygon geo_polygon = 7;
/// DatetimeRange datetime_range = 8; optional bool is_empty = 9;
/// optional bool is_null = 10; }` (VERIFIED, qdrant_common.proto).
///
/// Which parts count is Qdrant's. The gRPC conversion keeps
/// `datetime_range` only when `range` is absent (`TryFrom<FieldCondition>`,
/// lib/api/src/grpc/conversions.rs: both become the one `range` field).
/// Evaluation then takes `values_count`, else `is_empty`, else `is_null`,
/// alone, for a present field and a missing one (`FieldCondition::check` and
/// `check_empty`, condition_checker.rs); only without any of them are
/// `match` and the range ORed, per element.
fn decodeFieldCondition(r: *Reader) DecodeError!payload.Condition {
    var key: ?[]const u8 = null;
    var match: ?payload.Match = null;
    var range: ?payload.Range = null;
    var datetime_raw: ?[]const u8 = null;
    var values_count: ?payload.ValuesCount = null;
    var is_empty: ?bool = null;
    var is_null: ?bool = null;
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => key = try r.bytes(),
            2 => {
                var m = try r.nested();
                match = try decodeMatch(&m);
            },
            3 => {
                var rg = try r.nested();
                range = try decodeRange(&rg);
            },
            4, 5, 7 => return unimplemented("geo conditions (§1 non-goal)"),
            6 => {
                var vc = try r.nested();
                values_count = try decodeValuesCount(&vc);
            },
            8 => datetime_raw = try r.bytes(),
            9 => is_empty = try r.boolean(),
            10 => is_null = try r.boolean(),
            else => try r.skip(t.wire_type),
        }
    }
    const k = key orelse return invalidArgument("FieldCondition without a key");
    // Converted, and so validated, only when there is no `range`.
    var datetime: ?payload.DatetimeRange = null;
    if (range == null) {
        if (datetime_raw) |raw| {
            var dr = Reader.init(raw);
            datetime = try decodeDatetimeRange(&dr);
        }
    }
    const shape: ?payload.Match = if (values_count) |vc|
        .{ .values_count = vc }
    else if (is_empty) |b|
        .{ .is_empty = b }
    else if (is_null) |b|
        .{ .is_null = b }
    else
        null;
    if (shape) |m| return .{ .key = k, .match = m };
    const ranged: ?payload.Match = if (range) |rg|
        .{ .range = rg }
    else if (datetime) |dr|
        .{ .datetime = dr }
    else
        null;
    // Qdrant's validation asks for at least one condition and accepts
    // several, ORed (`ValueChecker for FieldCondition`); `or_match` carries
    // the second.
    if (match) |m| return .{ .key = k, .match = m, .or_match = ranged };
    if (ranged) |m| return .{ .key = k, .match = m };
    return invalidArgument("FieldCondition without a match or any other condition (at least one must be specified)");
}

/// The key of an `IsEmptyCondition`/`IsNullCondition { string key = 1; }`.
fn decodeConditionKey(r: *Reader) DecodeError![]const u8 {
    var key: []const u8 = &.{};
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field == 1) key = try r.bytes() else try r.skip(t.wire_type);
    }
    return key;
}

/// Add a decoded condition, its key read as the JSON path Qdrant reads it
/// as (`json_path_from_proto`, lib/api/src/conversions/json.rs:44, refusing
/// what does not parse with its message).
fn addKeyed(out: *payload.Filter, clause: payload.Filter.Clause, c: payload.Condition) DecodeError!void {
    out.addPath(clause, c) catch |e| return switch (e) {
        error.TooManyConditions => invalidArgument("more than 16 conditions in one clause"),
        error.InvalidPath => invalidJsonPath(c.key),
        error.PathTooLong => unimplemented("a filter with more than 32 JSON path steps over its conditions"),
    };
}

threadlocal var path_detail: [160]u8 = undefined;

/// Qdrant's `Invalid json path: '<key>'`, a long key cut short.
pub fn invalidJsonPath(key: []const u8) DecodeError {
    const shown = key[0..@min(key.len, 120)];
    return invalidArgument(std.fmt.bufPrint(&path_detail, "Invalid json path: '{s}'", .{shown}) catch "Invalid json path");
}

/// The four `optional` bounds `lt = 1; gt = 2; gte = 3; lte = 4;` of a range
/// message, each read by `readOne` given its wire type, folded into `R`. A
/// bound is present when it is on the wire, zero included.
fn decodeBounds(comptime R: type, comptime T: type, r: *Reader, comptime readOne: fn (*Reader, wire.WireType) DecodeError!T) DecodeError!R {
    var b: [4]?T = .{ null, null, null, null };
    while (!r.atEnd()) {
        const t = try r.tag();
        if (t.field < 1 or t.field > 4) {
            try r.skip(t.wire_type);
            continue;
        }
        b[t.field - 1] = try readOne(r, t.wire_type);
    }
    return R.fromBounds(b[0], b[1], b[2], b[3]);
}

/// `ValuesCount { optional uint64 lt = 1; optional uint64 gt = 2; optional
/// uint64 gte = 3; optional uint64 lte = 4; }` (VERIFIED, qdrant_common.proto).
fn decodeValuesCount(r: *Reader) DecodeError!payload.ValuesCount {
    return decodeBounds(payload.ValuesCount, u64, r, readCountBound);
}

fn readCountBound(r: *Reader, wt: wire.WireType) DecodeError!u64 {
    if (wt != .varint) return invalidArgument("ValuesCount bound is not a uint64");
    return r.varint();
}

/// `DatetimeRange { optional google.protobuf.Timestamp lt = 1; gt = 2;
/// gte = 3; lte = 4; }` (VERIFIED, qdrant_common.proto), each a
/// `Timestamp { int64 seconds = 1; int32 nanos = 2; }`.
fn decodeDatetimeRange(r: *Reader) DecodeError!payload.DatetimeRange {
    return decodeBounds(payload.DatetimeRange, payload.Instant, r, readTimestampBound);
}

fn readTimestampBound(r: *Reader, wt: wire.WireType) DecodeError!payload.Instant {
    if (wt != .length_delimited) return invalidArgument("DatetimeRange bound is not a Timestamp");
    var ts = try r.nested();
    var seconds: i64 = 0;
    var nanos: i32 = 0;
    while (!ts.atEnd()) {
        const tt = try ts.tag();
        switch (tt.field) {
            1 => seconds = @bitCast(try ts.varint()),
            2 => nanos = @bitCast(try ts.varint32()),
            else => try ts.skip(tt.wire_type),
        }
    }
    // Qdrant's message (`try_date_time_from_proto`).
    return payload.instantFromTimestamp(seconds, nanos) orelse
        invalidArgument("Unable to parse timestamp");
}

/// `Range { optional double lt = 1; optional double gt = 2; optional double
/// gte = 3; optional double lte = 4; }` (VERIFIED, qdrant_common.proto).
fn decodeRange(r: *Reader) DecodeError!payload.Range {
    return decodeBounds(payload.Range, f64, r, readDoubleBound);
}

fn readDoubleBound(r: *Reader, wt: wire.WireType) DecodeError!f64 {
    if (wt != .fixed64) return invalidArgument("Range bound is not a double");
    return r.double();
}

/// `Match.text`, `phrase` or `text_any`. The query is checked once here
/// rather than per point: valid UTF-8, and within the bounds `textMatches`
/// holds on its stack. A token count under the default tokenizer bounds it
/// under any index's, since stopwords only drop tokens.
fn decodeTextMatch(query: []const u8, kind: payload.TextKind) DecodeError!payload.TextMatch {
    if (!std.unicode.utf8ValidateSlice(query)) return invalidArgument("text match is not valid UTF-8");
    if (query.len > payload.max_text_query_bytes)
        return unimplemented("a full-text match longer than 2048 bytes");
    // SAFETY: an allocator's backing store, written before it is read.
    var scratch: [2048]u8 = undefined;
    var bfa = std.heap.BufferFirstAllocator.init(&scratch, std.heap.page_allocator);
    var it = text_mod.tokenizer.TokenIterator.init(bfa.allocator(), .{}, query);
    defer it.deinit();
    var n: usize = 0;
    while (it.next() catch return invalidArgument("text match is not valid UTF-8")) |_| n += 1;
    if (n > payload.max_text_query_tokens)
        return unimplemented("a full-text match of more than 64 tokens");
    return .{ .query = query, .kind = kind };
}

/// `Match { keyword = 1; integer = 2; boolean = 3; text = 4; keywords = 5;
/// integers = 6; except_integers = 7; except_keywords = 8; phrase = 9;
/// text_any = 10; prefix = 11; }`.
fn decodeMatch(r: *Reader) DecodeError!payload.Match {
    var out: ?payload.Match = null;
    while (!r.atEnd()) {
        const t = try r.tag();
        out = switch (t.field) {
            1 => .{ .keyword = try r.bytes() },
            2 => .{ .integer = @bitCast(try r.varint()) },
            3 => .{ .boolean = try r.boolean() },
            4 => .{ .text = try decodeTextMatch(try r.bytes(), .all) },
            9 => .{ .text = try decodeTextMatch(try r.bytes(), .phrase) },
            10 => .{ .text = try decodeTextMatch(try r.bytes(), .any) },
            5 => .{ .keywords = try r.bytes() },
            6 => .{ .integers = try r.bytes() },
            7, 8 => return unimplemented("except_* matches"),
            11 => return unimplemented("prefix match"),
            else => {
                try r.skip(t.wire_type);
                continue;
            },
        };
    }
    return out orelse invalidArgument("Match without a value");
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
    pub fn filter(self: ScrollPoints) DecodeError!?payload.Filter {
        const raw = self.filter_raw orelse return null;
        if (raw.len == 0) return null;
        const f = try decodeFilter(raw);
        return if (f.isEmpty()) null else f;
    }
};

/// §12 phase 2: `ScrollResponse{next_page_offset=1, result=2, time=3}`.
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
    start: ?payload.OrderValue = null,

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
                                const at = payload.parseDatetime(try sub.bytes()) orelse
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

    fn micros(at: payload.Instant) i64 {
        return at.secs *% 1_000_000 +% at.micros;
    }
};

/// `OrderValue { oneof variant { int64 int = 1; double float = 2; } }` as
/// field `field`. Always written, zero included: it is a oneof.
pub fn writeOrderValue(w: *Writer, field: u32, v: payload.OrderValue) Writer.Error!void {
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

pub const RetrievedPoint = struct {
    id: PointId,
    /// The point's framed payload blob (`payload.Store.get`), re-tagged as
    /// `map<string, Value> payload = 2`. Empty for none.
    payload: []const u8 = &.{},
    /// `optional OrderValue order_value = 6`: the value an `order_by` page
    /// ordered the point by.
    order_value: ?payload.OrderValue = null,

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
    var it = payload.BlobIterator.init(blob);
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
    const f_query = 3;
    const f_using = 4;
    const f_filter = 5;
    const f_params = 6;
    const f_score_threshold = 7;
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
            switch (t.field) {
                f_collection_name => out.collection_name = try r.bytes(),
                f_prefetch => {
                    if (out.prefetch_len == max_prefetch) return unimplemented("more than 8 prefetch stages");
                    out.prefetch[out.prefetch_len] = try r.bytes();
                    out.prefetch_len += 1;
                },
                f_query => {
                    var sub = try r.nested();
                    out.query = try Query.decode(&sub);
                },
                f_using => out.using = try r.bytes(),
                f_filter => out.filter_raw = try r.bytes(),
                f_params => {
                    var sub = try r.nested();
                    out.params = try SearchParams.decode(&sub);
                },
                f_score_threshold => out.score_threshold = try r.float(),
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
            switch (t.field) {
                1 => return unimplemented("nested prefetch stages"),
                2 => {
                    var sub = try r.nested();
                    out.query = try Query.decode(&sub);
                },
                3 => out.using = try r.bytes(),
                4 => out.filter_raw = try r.bytes(),
                5 => {
                    var sub = try r.nested();
                    out.params = try SearchParams.decode(&sub);
                },
                6 => out.score_threshold = try r.float(),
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
    pub fn filter(self: QueryPoints) DecodeError!?payload.Filter {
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
            switch (t.field) {
                1 => q.collection_name = try r.bytes(),
                2 => {
                    if (q.prefetch_len == max_prefetch) return unimplemented("more than 8 prefetch stages");
                    q.prefetch[q.prefetch_len] = try r.bytes();
                    q.prefetch_len += 1;
                },
                3 => {
                    var sub = try r.nested();
                    q.query = try Query.decode(&sub);
                },
                4 => q.using = try r.bytes(),
                5 => q.filter_raw = try r.bytes(),
                6 => {
                    var sub = try r.nested();
                    q.params = try SearchParams.decode(&sub);
                },
                7 => q.score_threshold = try r.float(),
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

    /// Count the queries without decoding them, so the response buffer can be
    /// pre-sized. §6.2: "pre-size it from `limit × batch_size`."
    pub fn countQueries(self: QueryBatchPoints) DecodeError!usize {
        var it = RepeatedField.init(self.body, 2);
        return it.count();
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
    const nested_field = [_]u32{ 0, 13, 7, 6, 5, 4, 4, 5, 5 };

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
    order_value: ?payload.OrderValue = null,

    pub fn encode(self: ScoredPoint, w: *Writer) Writer.Error!void {
        // `maxEncodedSize` is a *promise* the batch sizer in `handlers.zig`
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

pub const PointsOperationResponse = struct {
    operation_id: u64,
    status: UpdateStatus,
    time: f64,

    pub fn encode(self: PointsOperationResponse, w: *Writer) Writer.Error!void {
        {
            const n = try w.beginNested(1, 2);
            try w.writeVarintField(1, self.operation_id);
            try w.writeVarintField(2, @backingInt(self.status));
            try w.endNested(n);
        }
        try w.writeDoubleField(2, self.time);
    }
};

// =========================================================================
// Collections
// =========================================================================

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

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const testing = std.testing;

test "PointId round-trips both variants including the zero case" {
    var buf: [64]u8 = undefined;

    // num = 0 must survive: it is point zero, not an absent field.
    for ([_]PointId{ .{ .num = 0 }, .{ .num = 1 }, .{ .num = std.math.maxInt(u64) } }) |id| {
        var w = Writer.init(&buf);
        try id.encode(&w);
        var r = Reader.init(w.written());
        const got = try PointId.decode(&r);
        try testing.expect(id.eql(got));
    }

    const uuid = PointId{ .uuid = "550e8400-e29b-41d4-a716-446655440000" };
    var w2 = Writer.init(&buf);
    try uuid.encode(&w2);
    var r2 = Reader.init(w2.written());
    const got2 = try PointId.decode(&r2);
    try testing.expect(uuid.eql(got2));
}

test "DenseVector decodes via one memcpy and reports its dimension" {
    const src = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    try w.writePackedFloats(1, &src);

    var r = Reader.init(w.written());
    const dv = try DenseVector.decode(&r);
    try testing.expectEqual(@as(usize, 5), dv.dim());

    var dst: [8]f32 = undefined;
    const n = try dv.copyInto(&dst);
    try testing.expectEqual(@as(usize, 5), n);
    try testing.expectEqualSlices(f32, &src, dst[0..5]);

    // A vector larger than the collection's dimension must be refused.
    var tiny: [2]f32 = undefined;
    try testing.expectError(DecodeError.InvalidArgument, dv.copyInto(&tiny));
}

test "§1 non-goals produce Unimplemented naming the construct, not silence" {
    // A Vector carrying a Document, an inference variant. VERIFIED: it is
    // field 104 in the `Vector` oneof; the low tags belong to the legacy flat
    // encoding.
    var buf: [64]u8 = undefined;
    var w = Writer.init(&buf);
    const n = try w.beginNested(104, 2);
    try w.writeVarintField(1, 7);
    try w.endNested(n);

    var r = Reader.init(w.written());
    try testing.expectError(DecodeError.Unimplemented, Vector.decode(&r));
    try testing.expectEqualStrings("Document inference vectors", unimplemented_detail);
}

test "a sparse vector decodes in the oneof and the legacy layouts, and its lengths must agree" {
    var buf: [128]u8 = undefined;
    var idx: [4]u32 = undefined;
    var val: [4]f32 = undefined;
    // Oneof: `Vector.sparse = 102 { values = 1 (packed f32); indices = 2 (packed varint) }`.
    {
        var w = Writer.init(&buf);
        const n = try w.beginNested(102, 2);
        try w.tag(1, .length_delimited);
        try w.varint(8);
        try w.raw(std.mem.sliceAsBytes(&[_]f32{ 0.5, 2.0 }));
        try w.tag(2, .length_delimited);
        try w.varint(3);
        try w.varint(7);
        try w.varint(300);
        try w.endNested(n);
        var r = Reader.init(w.written());
        const v = try Vector.decode(&r);
        try testing.expectEqual(@as(usize, 2), try v.sparse.read(&idx, &val));
        try testing.expectEqualSlices(u32, &.{ 7, 300 }, idx[0..2]);
        try testing.expectEqualSlices(f32, &.{ 0.5, 2.0 }, val[0..2]);
    }
    // Legacy: `data = 1` with `indices = 2 { data = 1 }`.
    {
        var w = Writer.init(&buf);
        try w.tag(1, .length_delimited);
        try w.varint(4);
        try w.raw(std.mem.sliceAsBytes(&[_]f32{1.5}));
        const si = try w.beginNested(2, 2);
        try w.tag(1, .length_delimited);
        try w.varint(1);
        try w.varint(9);
        try w.endNested(si);
        var r = Reader.init(w.written());
        const v = try Vector.decode(&r);
        try testing.expectEqual(@as(usize, 1), try v.sparse.read(&idx, &val));
        try testing.expectEqual(@as(u32, 9), idx[0]);
    }
    // Two values, one index.
    {
        const sv = SparseVector{ .values = std.mem.sliceAsBytes(&[_]f32{ 1, 2 }), .indices = &.{1} };
        try testing.expectError(DecodeError.InvalidArgument, sv.read(&idx, &val));
    }
}

test "a nested (array element) field index is refused by name, in every variant" {
    // Each `PayloadIndexParams` variant with its `nested` field set.
    for (1..9) |variant| {
        var buf: [64]u8 = undefined;
        var w = Writer.init(&buf);
        try w.writeStringField(3, "offers");
        const pip = try w.beginNested(5, 2);
        const vp = try w.beginNested(@intCast(variant), 2);
        try w.writeStringField(CreateFieldIndexCollection.nested_field[variant], "offers");
        try w.endNested(vp);
        try w.endNested(pip);
        var r = Reader.init(w.written());
        try testing.expectError(DecodeError.Unimplemented, CreateFieldIndexCollection.decode(&r));
        try testing.expectEqualStrings("nested (array element) payload indexes", unimplemented_detail);
    }
}

test "an MMR query and a formula decode as Qdrant's points.proto lays them out" {
    var buf: [512]u8 = undefined;
    var w = Writer.init(&buf);
    // Query.nearest_with_mmr = 9 { nearest = 1 { dense }, mmr = 2 { diversity = 2, candidates_limit = 3 } }
    const q = try w.beginNested(9, 2);
    const near = try w.beginNested(1, 1);
    const dense = try w.beginNested(2, 1);
    try w.writePackedFloats(1, &.{ 1, 2 });
    try w.endNested(dense);
    try w.endNested(near);
    const mmr = try w.beginNested(2, 1);
    try w.writeFloatField(2, 0.25);
    try w.writeVarintField(3, 40);
    try w.endNested(mmr);
    try w.endNested(q);
    var r = Reader.init(w.written());
    const got = (try Query.decode(&r)).mmr;
    try testing.expectEqual(@as(?f32, 0.25), got.diversity);
    try testing.expectEqual(@as(?u32, 40), got.candidates_limit);
    try testing.expect(got.nearest == .dense);

    // Formula { expression = 1 { sum = 8 { [ variable "$score", div = 9 { left = variable "price", right = constant 0, by_zero_default = 3 } ] } },
    //           defaults = 2 { "price" -> Value { double 2 } } }
    w = Writer.init(&buf);
    const expr = try w.beginNested(1, 1);
    const sum = try w.beginNested(8, 1);
    const e1 = try w.beginNested(1, 1);
    try w.writeStringField(2, "$score");
    try w.endNested(e1);
    const e2 = try w.beginNested(1, 1);
    const div = try w.beginNested(9, 1);
    const left = try w.beginNested(1, 1);
    try w.writeStringField(2, "price");
    try w.endNested(left);
    const right = try w.beginNested(2, 1);
    try w.writeFloatFieldAlways(1, 0);
    try w.endNested(right);
    try w.writeFloatField(3, 3);
    try w.endNested(div);
    try w.endNested(e2);
    try w.endNested(sum);
    try w.endNested(expr);
    const entry = try w.beginNested(2, 1);
    try w.writeStringField(1, "price");
    const value = try w.beginNested(2, 1);
    try w.writeDoubleField(2, 2);
    try w.endNested(value);
    try w.endNested(entry);
    var f: formula.Formula = .{};
    try decodeFormula(w.written(), &f);
    try testing.expectEqual(formula.Op.sum, f.nodes[f.root].op);
    try testing.expectEqual(@as(u16, 1), f.vars.must_len);
    try testing.expectEqualStrings("price", f.var_names[0]);
    try testing.expectEqual(formula.Default{ .number = 2 }, f.var_defaults[0]);
    var scores: formula.Scores = @splat(null);
    scores[0] = 0.5;
    var detail: []const u8 = "";
    // 0.5 + (price / 0 -> 3): the quotient's default, the payload missing.
    try testing.expectEqual(@as(f32, 3.5), try formula.score(&f, .{ .blob = &.{}, .scores = &scores }, &detail));

    // Geo and datetime are refused by name; a decay's midpoint is checked.
    for ([_]struct { u32, []const u8 }{ .{ 4, "geo_distance in a formula" }, .{ 5, "datetime in a formula" } }) |c| {
        w = Writer.init(&buf);
        const e = try w.beginNested(1, 1);
        if (c[0] == 4) {
            const g = try w.beginNested(4, 1);
            try w.writeStringField(2, "loc");
            try w.endNested(g);
        } else try w.writeStringField(5, "2026-12-12");
        try w.endNested(e);
        try testing.expectError(DecodeError.Unimplemented, decodeFormula(w.written(), &f));
        try testing.expectEqualStrings(c[1], unimplemented_detail);
    }
    w = Writer.init(&buf);
    const e = try w.beginNested(1, 1);
    const decay = try w.beginNested(17, 1);
    const x = try w.beginNested(1, 1);
    try w.writeStringField(2, "$score");
    try w.endNested(x);
    try w.writeFloatField(4, 1.0);
    try w.endNested(decay);
    try w.endNested(e);
    try testing.expectError(DecodeError.InvalidArgument, decodeFormula(w.written(), &f));
    try testing.expectEqualStrings("Decay midpoint should be in the range (0.0, 1.0)", takeInvalidDetail());
}

test "every rejected Query variant names itself" {
    const cases = [_]struct { u32, []const u8 }{
        .{ 2, "recommend queries" },
        .{ 3, "discover queries" },
        .{ 4, "context queries" },
        .{ 11, "relevance feedback queries" },
    };
    var buf: [64]u8 = undefined;
    for (cases) |c| {
        var w = Writer.init(&buf);
        const n = try w.beginNested(c[0], 2);
        try w.writeVarintField(1, 1);
        try w.endNested(n);
        var r = Reader.init(w.written());
        try testing.expectError(DecodeError.Unimplemented, Query.decode(&r));
        try testing.expectEqualStrings(c[1], unimplemented_detail);
    }
}

test "order_by decodes its key, direction and each kind of start" {
    var buf: [128]u8 = undefined;
    const Case = struct { field: u32, want: ?payload.OrderValue };
    const cases = [_]Case{
        .{ .field = 0, .want = null },
        .{ .field = 1, .want = .{ .float = 2.5 } },
        .{ .field = 2, .want = .{ .int = -7 } },
        .{ .field = 3, .want = .{ .int = 1_000_000 * 86400 + 5 } },
        .{ .field = 4, .want = .{ .int = 1_000_000 * 86400 + 5 } },
    };
    for (cases) |c| {
        var w = Writer.init(&buf);
        const q = try w.beginNested(5, 1);
        try w.writeStringField(1, "a.b");
        try w.writeVarintFieldAlways(2, 1);
        if (c.field != 0) {
            const st = try w.beginNested(3, 1);
            switch (c.field) {
                1 => try w.writeDoubleField(1, 2.5),
                2 => try w.writeVarintFieldAlways(2, @bitCast(@as(i64, -7))),
                3 => {
                    const ts = try w.beginNested(3, 1);
                    try w.writeVarintField(1, 86400);
                    try w.writeVarintField(2, 5000);
                    try w.endNested(ts);
                },
                else => try w.writeStringField(4, "1970-01-02T00:00:00.000005Z"),
            }
            try w.endNested(st);
        }
        try w.endNested(q);
        var r = Reader.init(w.written());
        const got = (try Query.decode(&r)).order_by;
        try testing.expectEqualStrings("a.b", got.key);
        try testing.expect(got.desc);
        try testing.expectEqual(c.want, got.start);
    }
    // An unknown direction is ascending; a malformed datetime is refused.
    var w = Writer.init(&buf);
    try w.writeVarintFieldAlways(2, 7);
    var r = Reader.init(w.written());
    try testing.expect(!(try OrderBy.decode(&r)).desc);
    var w2 = Writer.init(&buf);
    const st = try w2.beginNested(3, 1);
    try w2.writeStringField(4, "yesterday");
    try w2.endNested(st);
    var r2 = Reader.init(w2.written());
    try testing.expectError(DecodeError.InvalidArgument, OrderBy.decode(&r2));
}

test "an order value is written even when zero" {
    var buf: [32]u8 = undefined;
    var w = Writer.init(&buf);
    try writeOrderValue(&w, 8, .{ .int = 0 });
    try writeOrderValue(&w, 8, .{ .float = 0 });
    try testing.expectEqualSlices(u8, &.{ 0x42, 2, 0x08, 0, 0x42, 9, 0x11, 0, 0, 0, 0, 0, 0, 0, 0 }, w.written());
}

test "sample random decodes, and an unknown sample is refused" {
    var buf: [16]u8 = undefined;
    var w = Writer.init(&buf);
    try w.writeVarintFieldAlways(7, 0);
    var r = Reader.init(w.written());
    try testing.expect((try Query.decode(&r)) == .sample);

    var w2 = Writer.init(&buf);
    try w2.writeVarintFieldAlways(7, 3);
    var r2 = Reader.init(w2.written());
    try testing.expectError(DecodeError.InvalidArgument, Query.decode(&r2));
}

test "a text query decodes its query, and k and b from its BM25 params" {
    var buf: [64]u8 = undefined;
    var w = Writer.init(&buf);
    const n = try w.beginNested(12, 2);
    try w.writeStringField(1, "alpha gamma");
    const p = try w.beginNested(2, 1);
    try w.writeFloatField(1, 1.5);
    try w.endNested(p);
    try w.endNested(n);
    var r = Reader.init(w.written());
    const q = try Query.decode(&r);
    try testing.expectEqualStrings("alpha gamma", q.text.query);
    try testing.expectEqual(@as(?f32, 1.5), q.text.k);
    try testing.expectEqual(@as(?f32, null), q.text.b);
}

test "a text query keeps an explicit b of zero" {
    var buf: [64]u8 = undefined;
    var w = Writer.init(&buf);
    const n = try w.beginNested(12, 2);
    try w.writeStringField(1, "alpha");
    const p = try w.beginNested(2, 1);
    try w.writeFloatFieldAlways(2, 0.0);
    try w.endNested(p);
    try w.endNested(n);
    var r = Reader.init(w.written());
    const q = try Query.decode(&r);
    try testing.expectEqual(@as(?f32, null), q.text.k);
    try testing.expectEqual(@as(?f32, 0.0), q.text.b);
}

test "a text query skips the flat k and b, and the BM25 params at field 4" {
    // The flat `k = 2` and `b = 3` before qdrant#11012, and its `bm25 = 4`
    // before qdrant#11112. Qdrant drops all three as unknown or mistyped, so
    // honouring any here would split the two engines.
    var buf: [64]u8 = undefined;
    var w = Writer.init(&buf);
    const n = try w.beginNested(12, 2);
    try w.writeStringField(1, "alpha");
    try w.writeFloatField(2, 1.5);
    try w.writeFloatField(3, 0.25);
    const p = try w.beginNested(4, 1);
    try w.writeFloatField(1, 0.9);
    try w.endNested(p);
    try w.endNested(n);
    var r = Reader.init(w.written());
    const q = try Query.decode(&r);
    try testing.expectEqual(@as(?f32, null), q.text.k);
    try testing.expectEqual(@as(?f32, null), q.text.b);
}

test "unknown fields are skipped for forward compatibility" {
    // A DenseVector with a field 99 the client invented. Must decode fine.
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    const src = [_]f32{ 1.0, 2.0 };
    try w.writePackedFloats(1, &src);
    try w.writeVarintFieldAlways(99, 12345);
    try w.writeStringField(100, "future");

    var r = Reader.init(w.written());
    const dv = try DenseVector.decode(&r);
    try testing.expectEqual(@as(usize, 2), dv.dim());
}

test "QueryPoints defaults limit to 10 when absent, and refuses an explicit zero" {
    var buf: [128]u8 = undefined;

    var w = Writer.init(&buf);
    try w.writeStringField(1, "bench");
    var r = Reader.init(w.written());
    const q = try QueryPoints.decode(&r);
    try testing.expectEqual(@as(u64, 10), q.limit);
    try testing.expectEqualStrings("bench", q.collection_name);

    // `optional uint64`: an explicit zero is present, and Qdrant's
    // `range(min = 1)` rejects it. It used to be silently mapped to 10.
    var w2 = Writer.init(&buf);
    try w2.writeVarintFieldAlways(8, 0);
    var r2 = Reader.init(w2.written());
    try testing.expectError(DecodeError.InvalidArgument, QueryPoints.decode(&r2));
    try testing.expect(std.mem.indexOf(u8, invalid_detail, "limit") != null);
    invalid_detail = "";

    // An explicit non-zero limit is honoured.
    var w3 = Writer.init(&buf);
    try w3.writeVarintFieldAlways(8, 100);
    var r3 = Reader.init(w3.written());
    const q3 = try QueryPoints.decode(&r3);
    try testing.expectEqual(@as(u64, 100), q3.limit);
}

test "QuantizationSearchParams distinguishes absent from false" {
    var buf: [64]u8 = undefined;

    var w = Writer.init(&buf);
    var r = Reader.init(w.written());
    const empty = try QuantizationSearchParams.decode(&r);
    try testing.expectEqual(@as(?bool, null), empty.rescore);
    try testing.expectEqual(@as(?f64, null), empty.oversampling);

    // rescore = false explicitly set is *not* the same as absent.
    var w2 = Writer.init(&buf);
    try w2.writeVarintFieldAlways(2, 0);
    var r2 = Reader.init(w2.written());
    const explicit = try QuantizationSearchParams.decode(&r2);
    try testing.expectEqual(@as(?bool, false), explicit.rescore);
}

test "SearchParams decodes the flags bfb sets" {
    var buf: [128]u8 = undefined;
    var w = Writer.init(&buf);
    try w.writeVarintField(1, 128); // hnsw_ef
    try w.writeBoolField(2, true); // exact
    try w.writeBoolField(4, true); // indexed_only
    const n = try w.beginNested(3, 2);
    try w.writeBoolField(2, true); // rescore
    try w.writeDoubleField(3, 4.0); // oversampling
    try w.endNested(n);

    var r = Reader.init(w.written());
    const p = try SearchParams.decode(&r);
    try testing.expectEqual(@as(?u64, 128), p.hnsw_ef);
    try testing.expect(p.exact);
    try testing.expect(p.indexed_only);
    try testing.expectEqual(@as(?bool, true), p.quantization.rescore);
    try testing.expectEqual(@as(?f64, 4.0), p.quantization.oversampling);
}

test "ScoredPoint encodes a zero score rather than eliding it" {
    var buf: [128]u8 = undefined;
    var w = Writer.init(&buf);
    const p = ScoredPoint{ .id = .{ .num = 7 }, .score = 0.0, .version = 0 };
    try p.encode(&w);

    var r = Reader.init(w.written());
    var saw_score = false;
    var saw_id = false;
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => {
                var sub = try r.nested();
                const id = try PointId.decode(&sub);
                try testing.expect(id.eql(.{ .num = 7 }));
                saw_id = true;
            },
            3 => {
                try testing.expectEqual(@as(f32, 0.0), try r.float());
                saw_score = true;
            },
            else => try r.skip(t.wire_type),
        }
    }
    try testing.expect(saw_id);
    try testing.expect(saw_score);
}

test "UpsertPoints iterates points without materialising a list" {
    var buf: [1024]u8 = undefined;
    var w = Writer.init(&buf);
    try w.writeStringField(1, "c");
    try w.writeBoolField(2, true);

    const vecs = [_][3]f32{ .{ 1, 2, 3 }, .{ 4, 5, 6 }, .{ 7, 8, 9 } };
    for (vecs, 0..) |v, i| {
        const pt = try w.beginNested(3, 2);
        {
            const idn = try w.beginNested(1, 2);
            try w.writeVarintFieldAlways(1, i);
            try w.endNested(idn);
        }
        {
            const vsn = try w.beginNested(4, 2); // Vectors
            const vn = try w.beginNested(1, 2); // Vectors.vector
            const dn = try w.beginNested(101, 2); // Vector.dense (VERIFIED)
            try w.writePackedFloats(1, &v);
            try w.endNested(dn);
            try w.endNested(vn);
            try w.endNested(vsn);
        }
        try w.endNested(pt);
    }

    var r = Reader.init(w.written());
    const up = try UpsertPoints.decode(&r);
    try testing.expectEqualStrings("c", up.collection_name);
    try testing.expect(up.wait);

    var it = up.pointIterator();
    var count: usize = 0;
    while (try it.next()) |p| {
        try testing.expect(p.id.eql(.{ .num = count }));
        const dv = p.vectors.single.dense;
        try testing.expectEqual(@as(usize, 3), dv.dim());
        var dst: [3]f32 = undefined;
        _ = try dv.copyInto(&dst);
        try testing.expectEqualSlices(f32, &vecs[count], &dst);
        count += 1;
    }
    try testing.expectEqual(@as(usize, 3), count);
}

test "QueryBatchPoints counts and iterates queries" {
    var buf: [1024]u8 = undefined;
    var w = Writer.init(&buf);
    try w.writeStringField(1, "bench");
    for (0..4) |i| {
        const qn = try w.beginNested(2, 2);
        try w.writeVarintFieldAlways(8, 10 + i); // limit (VERIFIED: field 8)
        try w.endNested(qn);
    }

    var r = Reader.init(w.written());
    const qb = try QueryBatchPoints.decode(&r);
    try testing.expectEqualStrings("bench", qb.collection_name);
    try testing.expectEqual(@as(usize, 4), try qb.countQueries());

    var it = qb.queryIterator();
    var i: u64 = 0;
    while (try it.next()) |q| : (i += 1) {
        try testing.expectEqual(10 + i, q.limit);
    }
    try testing.expectEqual(@as(u64, 4), i);
}

test "VectorParams decodes size, distance and hnsw config" {
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    try w.writeVarintField(1, 768);
    try w.writeVarintField(2, 1); // Cosine
    const n = try w.beginNested(3, 2);
    try w.writeVarintField(1, 16); // m
    try w.writeVarintField(2, 100); // ef_construct
    try w.endNested(n);
    try w.writeVarintField(6, 1); // Float32

    var r = Reader.init(w.written());
    const vp = try VectorParams.decode(&r);
    try testing.expectEqual(@as(u64, 768), vp.size);
    try testing.expectEqual(@as(i32, 1), vp.distance);
    try testing.expectEqual(@as(?u64, 16), vp.hnsw_m);
    try testing.expectEqual(@as(?u64, 100), vp.hnsw_ef_construct);
    try testing.expectEqual(@as(i32, 1), vp.datatype); // Float32
}

test "Vectors with neither field is .none, and the last oneof field wins" {
    // An empty `vectors {}` used to read as the named-vectors case and was
    // refused as "named vector spaces (phase 2)".
    var empty = Reader.init(&.{});
    try testing.expect(try Vectors.decode(&empty) == .none);

    var buf: [128]u8 = undefined;
    var w = Writer.init(&buf);
    const named = try w.beginNested(2, 2);
    try w.endNested(named);
    const single = try w.beginNested(1, 2); // Vector
    const dn = try w.beginNested(101, 2); // Vector.dense
    try w.writePackedFloats(1, &[_]f32{ 1.0, 2.0 });
    try w.endNested(dn);
    try w.endNested(single);
    var r = Reader.init(w.written());
    const vs = try Vectors.decode(&r);
    try testing.expectEqual(@as(usize, 2), vs.single.dense.dim());
}

test "VectorInput with neither field is .none, and the last oneof field wins" {
    var empty = Reader.init(&.{});
    try testing.expect(try VectorInput.decode(&empty) == .none);

    var buf: [128]u8 = undefined;
    var w = Writer.init(&buf);
    const dn = try w.beginNested(2, 2); // dense
    try w.writePackedFloats(1, &[_]f32{ 1.0, 2.0 });
    try w.endNested(dn);
    const idn = try w.beginNested(1, 2); // id
    try w.writeVarintFieldAlways(1, 7);
    try w.endNested(idn);
    var r = Reader.init(w.written());
    try testing.expect((try VectorInput.decode(&r)).id.eql(.{ .num = 7 }));

    // And the dense vector, sent after an id, is the query.
    const dn2 = try w.beginNested(2, 2);
    try w.writePackedFloats(1, &[_]f32{3.0});
    try w.endNested(dn2);
    r = Reader.init(w.written());
    try testing.expectEqual(@as(usize, 1), (try VectorInput.decode(&r)).dense.dim());
}

test "Vectors keeps named vectors as the borrowed map" {
    var buf: [512]u8 = undefined;
    var w = Writer.init(&buf);
    // Vectors.vectors = 2 (NamedVectors), whose `vectors` map is field 1.
    const outer = try w.beginNested(2, 2);
    for ([_][]const u8{ "text", "image" }, 0..) |name, i| {
        const entry = try w.beginNested(1, 2);
        try w.writeStringField(1, name);
        const vn = try w.beginNested(2, 2); // map entry value: Vector
        const dn = try w.beginNested(101, 2); // Vector.dense (VERIFIED)
        const data = [_]f32{ @floatFromInt(i), 1.0 };
        try w.writePackedFloats(1, &data);
        try w.endNested(dn);
        try w.endNested(vn);
        try w.endNested(entry);
    }
    try w.endNested(outer);

    var r = Reader.init(w.written());
    const vs = try Vectors.decode(&r);
    try testing.expect(vs == .named);

    // The map's bytes, borrowed as sent: field 2's body ends the message.
    try testing.expect(vs.named.len > 0 and std.mem.endsWith(u8, w.written(), vs.named));
}

test "VERIFIED field numbers: the ones that were wrong before checking" {
    // These four numbers were each guessed wrong on the first pass, and every
    // one of them produces a plausible-looking failure rather than a crash:
    //
    //   Vector.dense         101, not 1   -> "vector is required" on every upsert
    //   VectorInput.dense      2, not 1   -> "query.nearest.dense is required"
    //   QueryPoints.limit      8, not 7   -> silently defaults to 10
    //   QueryPoints.filter     5, not 2   -> a set filter is silently ignored
    //
    // The last two are the dangerous ones: they do not fail, they produce a
    // fast wrong answer. §11 calls that "the classic way benchmark projects
    // become useless". This test pins them against the generated client.
    var buf: [512]u8 = undefined;

    // Vector.dense at 101 decodes; at 1 it does not.
    {
        var w = Writer.init(&buf);
        const vn = try w.beginNested(101, 2);
        try w.writePackedFloats(1, &[_]f32{ 1, 2, 3, 4 });
        try w.endNested(vn);
        var r = Reader.init(w.written());
        const v = try Vector.decode(&r);
        try testing.expectEqual(@as(usize, 4), v.dense.dim());
    }

    // VectorInput: field 1 is the point id, field 2 is the dense vector.
    {
        var w = Writer.init(&buf);
        const dn = try w.beginNested(2, 2);
        try w.writePackedFloats(1, &[_]f32{ 5, 6 });
        try w.endNested(dn);
        var r = Reader.init(w.written());
        const vi = try VectorInput.decode(&r);
        try testing.expectEqual(@as(usize, 2), vi.dense.dim());
    }
    {
        var w = Writer.init(&buf);
        const idn = try w.beginNested(1, 2);
        try w.writeVarintFieldAlways(1, 42);
        try w.endNested(idn);
        var r = Reader.init(w.written());
        const vi = try VectorInput.decode(&r);
        try testing.expect(vi.id.eql(.{ .num = 42 }));
    }

    // QueryPoints: limit at 8, filter at 5, score_threshold at 7, offset at 9.
    {
        var w = Writer.init(&buf);
        try w.writeVarintFieldAlways(8, 25); // limit
        try w.writeVarintFieldAlways(9, 5); // offset
        try w.writeFloatFieldAlways(7, 0.5); // score_threshold
        const f = try w.beginNested(5, 2); // filter
        try w.writeVarintField(1, 1);
        try w.endNested(f);

        var r = Reader.init(w.written());
        const q = try QueryPoints.decode(&r);
        try testing.expectEqual(@as(u64, 25), q.limit);
        try testing.expectEqual(@as(u64, 5), q.offset);
        try testing.expectEqual(@as(?f32, 0.5), q.score_threshold);
        // The filter must be *seen*, so the handler can refuse it. Silently
        // ignoring it would return unfiltered results for a filtered query.
        try testing.expect(q.filter_raw != null);
    }

    // `prefetch` is 2: kept as a stage, whose own `prefetch` (1) is a nested
    // stage, refused by name.
    {
        var w = Writer.init(&buf);
        const pn = try w.beginNested(2, 2);
        try w.writeVarintField(1, 1);
        try w.endNested(pn);
        var r = Reader.init(w.written());
        const q = try QueryPoints.decode(&r);
        try testing.expectEqual(@as(usize, 1), q.prefetch_len);
        try testing.expectError(DecodeError.Unimplemented, q.prefetchStage(0));
        try testing.expectEqualStrings("nested prefetch stages", unimplemented_detail);
    }
}

test "ScrollPoints defaults limit to 10 and payloads on when absent, and refuses an explicit zero" {
    // `optional uint32 limit = 4` with `range(min = 1)`; an explicit 0 used
    // to decode to an empty page that still carried a cursor.
    var buf: [64]u8 = undefined;
    var w = wire.Writer.init(&buf);
    try w.writeStringField(1, "s");
    var r = wire.Reader.init(w.written());
    const sp = try ScrollPoints.decode(&r);
    try testing.expectEqual(@as(u32, 10), sp.limit);
    // And payloads, unless asked not to.
    try testing.expect(sp.with_payload);
    var wp = wire.Writer.init(&buf);
    const sel = try wp.beginNested(6, 1);
    try wp.writeVarintFieldAlways(1, 0);
    try wp.endNested(sel);
    var rp = wire.Reader.init(wp.written());
    try testing.expect(!(try ScrollPoints.decode(&rp)).with_payload);

    var w2 = wire.Writer.init(&buf);
    try w2.writeStringField(1, "s");
    try w2.writeVarintFieldAlways(4, 0);
    var r2 = wire.Reader.init(w2.written());
    try testing.expectError(DecodeError.InvalidArgument, ScrollPoints.decode(&r2));
    try testing.expect(std.mem.indexOf(u8, invalid_detail, "limit") != null);
    invalid_detail = "";

    var w3 = wire.Writer.init(&buf);
    try w3.writeStringField(1, "s");
    try w3.writeVarintFieldAlways(4, 7);
    var r3 = wire.Reader.init(w3.written());
    try testing.expectEqual(@as(u32, 7), (try ScrollPoints.decode(&r3)).limit);
}

test "ScrollPoints refuses a limit above uint32 rather than truncating it to zero" {
    var buf: [64]u8 = undefined;
    var w = wire.Writer.init(&buf);
    try w.writeStringField(1, "s");
    try w.writeVarintFieldAlways(4, 1 << 32);
    var r = wire.Reader.init(w.written());
    try testing.expectError(DecodeError.InvalidArgument, ScrollPoints.decode(&r));
    try testing.expect(std.mem.indexOf(u8, invalid_detail, "limit") != null);
    invalid_detail = "";

    // The last value that fits is still honoured.
    var w2 = wire.Writer.init(&buf);
    try w2.writeStringField(1, "s");
    try w2.writeVarintFieldAlways(4, std.math.maxInt(u32));
    var r2 = wire.Reader.init(w2.written());
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), (try ScrollPoints.decode(&r2)).limit);
}

test "RepeatedField's next, skip and count agree on the same body" {
    // Three entries of field 2 with a field-1 string between them.
    var buf: [128]u8 = undefined;
    var w = Writer.init(&buf);
    try w.writeStringField(1, "name");
    for ([_]u64{ 7, 8, 9 }) |v| {
        const n = try w.beginNested(2, 2);
        try w.writeVarintFieldAlways(1, v);
        try w.endNested(n);
        try w.writeStringField(3, "x");
    }
    var counter = RepeatedField.init(w.written(), 2);
    try testing.expectEqual(@as(usize, 3), try counter.count());
    var it = RepeatedField.init(w.written(), 2);
    try it.skip(2);
    var sub = (try it.nextNested()).?;
    _ = try sub.tag();
    try testing.expectEqual(@as(u64, 9), try sub.varint());
    try testing.expect((try it.nextNested()) == null);
    // A field nobody sent: nothing, not an error.
    var none = RepeatedField.init(w.written(), 5);
    try testing.expectEqual(@as(usize, 0), try none.count());
}

test "an InvalidArgument detail is taken once and does not outlive its request" {
    // `searchOne` read the threadlocal without clearing it, so an upsert with
    // no vectors on the same worker was answered with the previous query's
    // "FieldCondition without a match".
    var buf: [64]u8 = undefined;
    var w = Writer.init(&buf);
    {
        const cond = try w.beginNested(2, 2);
        const fc = try w.beginNested(1, 2);
        try w.writeStringField(1, "k");
        try w.endNested(fc);
        try w.endNested(cond);
    }
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w.written()));
    try testing.expect(std.mem.indexOf(u8, takeInvalidDetail(), "without a match") != null);
    try testing.expectEqualStrings("", takeInvalidDetail());
}

test "a Filter decodes must/should/must_not by field number, and refuses the rest by name" {
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    // must: a = "x"; must_not: n = 3 (integer); should: a in ["p", "q"].
    {
        const cond = try w.beginNested(2, 2);
        const fc = try w.beginNested(1, 2);
        try w.writeStringField(1, "a");
        const m = try w.beginNested(2, 2);
        try w.writeStringField(1, "x");
        try w.endNested(m);
        try w.endNested(fc);
        try w.endNested(cond);
    }
    {
        const cond = try w.beginNested(3, 2);
        const fc = try w.beginNested(1, 2);
        try w.writeStringField(1, "n");
        const m = try w.beginNested(2, 2);
        try w.writeVarintFieldAlways(2, 3);
        try w.endNested(m);
        try w.endNested(fc);
        try w.endNested(cond);
    }
    {
        const cond = try w.beginNested(1, 2);
        const fc = try w.beginNested(1, 2);
        try w.writeStringField(1, "a");
        const m = try w.beginNested(2, 2);
        const rs = try w.beginNested(5, 2);
        try w.writeStringField(1, "p");
        try w.writeStringField(1, "q");
        try w.endNested(rs);
        try w.endNested(m);
        try w.endNested(fc);
        try w.endNested(cond);
    }
    const f = try decodeFilter(w.written());
    try testing.expectEqual(@as(usize, 1), f.must_len);
    try testing.expectEqualStrings("a", f.must[0].key);
    try testing.expectEqualStrings("x", f.must[0].match.keyword);
    try testing.expectEqual(@as(usize, 1), f.must_not_len);
    try testing.expectEqual(@as(i64, 3), f.must_not[0].match.integer);
    try testing.expectEqual(@as(usize, 1), f.should_len);
    try testing.expect(f.should[0].match == .keywords);
    // An empty filter is empty.
    try testing.expect((try decodeFilter(&.{})).isEmpty());

    // `Match.text` (4), `phrase` (9) and `text_any` (10) are full-text
    // matches, each its kind; invalid UTF-8 is INVALID_ARGUMENT.
    const TextCase = struct { field: u32, kind: payload.TextKind };
    for ([_]TextCase{ .{ .field = 4, .kind = .all }, .{ .field = 9, .kind = .phrase }, .{ .field = 10, .kind = .any } }) |tc| {
        var w2 = Writer.init(&buf);
        const cond = try w2.beginNested(2, 2);
        const fc = try w2.beginNested(1, 2);
        try w2.writeStringField(1, "a");
        const m = try w2.beginNested(2, 2);
        try w2.writeStringField(tc.field, "hello world");
        try w2.endNested(m);
        try w2.endNested(fc);
        try w2.endNested(cond);
        const tf = try decodeFilter(w2.written());
        try testing.expectEqual(tc.kind, tf.must[0].match.text.kind);
        try testing.expectEqualStrings("hello world", tf.must[0].match.text.query);
    }
    var wt = Writer.init(&buf);
    {
        const cond = try wt.beginNested(2, 2);
        const fc = try wt.beginNested(1, 2);
        try wt.writeStringField(1, "a");
        const m = try wt.beginNested(2, 2);
        try wt.writeStringField(4, "\xff");
        try wt.endNested(m);
        try wt.endNested(fc);
        try wt.endNested(cond);
    }
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter(wt.written()));
    // `has_id` (Condition = 3).
    var w3 = Writer.init(&buf);
    {
        const cond = try w3.beginNested(2, 2);
        const hi = try w3.beginNested(3, 2);
        try w3.writeVarintField(1, 1);
        try w3.endNested(hi);
        try w3.endNested(cond);
    }
    try testing.expectError(DecodeError.Unimplemented, decodeFilter(w3.written()));
    try testing.expectEqualStrings("has_id conditions", unimplemented_detail);
}

test "PointStruct.payload_raw spans every map entry, not the last one" {
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    {
        const idn = try w.beginNested(1, 2);
        try w.writeVarintFieldAlways(1, 1);
        try w.endNested(idn);
    }
    for ([_][]const u8{ "k1", "k2", "k3" }) |k| {
        const entry = try w.beginNested(3, 2);
        try w.writeStringField(1, k);
        const val = try w.beginNested(2, 2);
        try w.writeStringField(payload.value_string, "v");
        try w.endNested(val);
        try w.endNested(entry);
    }
    {
        const vs = try w.beginNested(4, 3);
        const vec = try w.beginNested(1, 3);
        const dv = try w.beginNested(101, 3);
        try w.writePackedFloats(1, &[_]f32{ 1, 2 });
        try w.endNested(dv);
        try w.endNested(vec);
        try w.endNested(vs);
    }
    var r = Reader.init(w.written());
    const pt = try PointStruct.decode(&r);
    var it = payload.WireEntries.init(pt.payload_raw.?, PointStruct.payload_field);
    var n: usize = 0;
    while (try it.next()) |e| : (n += 1) {
        const kv = payload.splitEntry(e).?;
        const want: []const u8 = switch (n) {
            0 => "k1",
            1 => "k2",
            2 => "k3",
            else => unreachable,
        };
        try testing.expectEqualStrings(want, kv.key);
    }
    try testing.expectEqual(@as(usize, 3), n);
}

/// One `Condition { FieldCondition field = 1 }` under `clause`, keyed `key`,
/// with a `Range` of the given bounds (field number to value) and, when
/// `keyword` is given, a `Match.keyword` beside it.
fn writeRangeCondition(w: *Writer, clause: u32, key: []const u8, bounds: []const struct { u32, f64 }, keyword: ?[]const u8) !void {
    const cond = try w.beginNested(clause, 2);
    const fc = try w.beginNested(1, 2);
    try w.writeStringField(1, key);
    if (keyword) |k| {
        const m = try w.beginNested(2, 2);
        try w.writeStringField(1, k);
        try w.endNested(m);
    }
    const rg = try w.beginNested(3, 2);
    // Written by hand: `writeDoubleField` drops a 0.0, which `optional`
    // makes a bound.
    for (bounds) |b| {
        try w.tag(b[0], .fixed64);
        try w.fixed64(@bitCast(b[1]));
    }
    try w.endNested(rg);
    try w.endNested(fc);
    try w.endNested(cond);
}

test "a Range decodes each bound by field number, in every clause" {
    var buf: [512]u8 = undefined;
    var w = Writer.init(&buf);
    // must: a > 1.5; must_not: b in [0, 2]; should: c < -1, d with no bounds.
    try writeRangeCondition(&w, 2, "a", &.{.{ 2, 1.5 }}, null);
    try writeRangeCondition(&w, 3, "b", &.{ .{ 3, 0.0 }, .{ 4, 2 } }, null);
    try writeRangeCondition(&w, 1, "c", &.{.{ 1, -1 }}, null);
    try writeRangeCondition(&w, 1, "d", &.{}, null);
    const f = try decodeFilter(w.written());
    try testing.expectEqual(@as(usize, 1), f.must_len);
    try testing.expectEqual(@as(usize, 1), f.must_not_len);
    try testing.expectEqual(@as(usize, 2), f.should_len);

    const a = f.must[0].match.range;
    try testing.expectEqual(@as(f64, 1.5), a.lo);
    try testing.expect(a.lo_strict);
    try testing.expect(std.math.isNan(a.hi));
    try testing.expect(!a.contains(1.5) and a.contains(1.6));

    const b = f.must_not[0].match.range;
    try testing.expectEqual(@as(f64, 0), b.lo);
    try testing.expect(!b.lo_strict);
    try testing.expectEqual(@as(f64, 2), b.hi);
    try testing.expect(!b.hi_strict);
    try testing.expect(b.contains(0) and b.contains(2) and !b.contains(-0.1));

    const c = f.should[0].match.range;
    try testing.expectEqual(@as(f64, -1), c.hi);
    try testing.expect(c.hi_strict);
    try testing.expect(!c.contains(-1) and c.contains(-1.5));

    // A range with no bounds admits every number, as Qdrant's.
    const d = f.should[1].match.range;
    try testing.expect(d.lo == -std.math.inf(f64) and !d.lo_strict);
    try testing.expect(std.math.isNan(d.hi) and !d.hi_strict);

    // A nested `must` filter carries its range through.
    var w2 = Writer.init(&buf);
    {
        const cond = try w2.beginNested(2, 2);
        const inner = try w2.beginNested(4, 2);
        try writeRangeCondition(&w2, 2, "a", &.{.{ 4, 3 }}, null);
        try w2.endNested(inner);
        try w2.endNested(cond);
    }
    const nested = try decodeFilter(w2.written());
    try testing.expectEqual(@as(f64, 3), nested.must[0].match.range.hi);
}

test "a FieldCondition with a match and a range keeps both, and a bound must be a double" {
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    try writeRangeCondition(&w, 2, "a", &.{.{ 3, 7 }}, "x");
    const f = try decodeFilter(w.written());
    try testing.expectEqualStrings("x", f.must[0].match.keyword);
    try testing.expectEqual(@as(f64, 7), f.must[0].or_match.?.range.lo);

    // `lt` sent as a varint is not a double.
    var w2 = Writer.init(&buf);
    {
        const cond = try w2.beginNested(2, 2);
        const fc = try w2.beginNested(1, 2);
        try w2.writeStringField(1, "a");
        const rg = try w2.beginNested(3, 2);
        try w2.writeVarintFieldAlways(1, 5);
        try w2.endNested(rg);
        try w2.endNested(fc);
        try w2.endNested(cond);
    }
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w2.written()));
    try testing.expectEqualStrings("Range bound is not a double", takeInvalidDetail());
}

/// The parts of one `FieldCondition` a test sets; each absent part is not
/// written.
const FieldParts = struct {
    keyword: ?[]const u8 = null,
    /// `Range { gte = 1 }` of this value.
    range_gte: ?f64 = null,
    /// `ValuesCount` bounds by field number.
    values_count: ?[]const struct { u32, u64 } = null,
    /// `DatetimeRange` bounds by field number, as `Timestamp { seconds, nanos }`.
    datetime: ?[]const struct { u32, i64, i32 } = null,
    is_empty: ?bool = null,
    is_null: ?bool = null,
};

fn writeFieldCondition(w: *Writer, clause: u32, key: []const u8, p: FieldParts) !void {
    const cond = try w.beginNested(clause, 2);
    const fc = try w.beginNested(1, 2);
    try w.writeStringField(1, key);
    if (p.keyword) |k| {
        const m = try w.beginNested(2, 2);
        try w.writeStringField(1, k);
        try w.endNested(m);
    }
    if (p.range_gte) |x| {
        const rg = try w.beginNested(3, 2);
        try w.tag(3, .fixed64);
        try w.fixed64(@bitCast(x));
        try w.endNested(rg);
    }
    if (p.values_count) |bounds| {
        const vc = try w.beginNested(6, 2);
        for (bounds) |b| try w.writeVarintFieldAlways(b[0], b[1]);
        try w.endNested(vc);
    }
    if (p.datetime) |bounds| {
        const dr = try w.beginNested(8, 2);
        for (bounds) |b| {
            const ts = try w.beginNested(b[0], 2);
            try w.writeVarintFieldAlways(1, @bitCast(b[1]));
            // int32 on the wire: a negative value sign-extends to 64 bits.
            try w.writeVarintFieldAlways(2, @bitCast(@as(i64, b[2])));
            try w.endNested(ts);
        }
        try w.endNested(dr);
    }
    // `optional bool`: present when written, `false` included.
    if (p.is_empty) |b| try w.writeVarintFieldAlways(9, @intFromBool(b));
    if (p.is_null) |b| try w.writeVarintFieldAlways(10, @intFromBool(b));
    try w.endNested(fc);
    try w.endNested(cond);
}

/// `Condition { IsEmptyCondition is_empty = 2 }` or `{ IsNullCondition
/// is_null = 5 }` under `clause`.
fn writeKeyCondition(w: *Writer, clause: u32, which: u32, key: []const u8) !void {
    const cond = try w.beginNested(clause, 2);
    const kc = try w.beginNested(which, 2);
    try w.writeStringField(1, key);
    try w.endNested(kc);
    try w.endNested(cond);
}

test "Condition.is_empty decodes as an all-of, Condition.is_null as the FieldCondition form set to true" {
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    try writeKeyCondition(&w, 2, 2, "a");
    try writeKeyCondition(&w, 3, 5, "b");
    try writeKeyCondition(&w, 1, 2, "c");
    const f = try decodeFilter(w.written());
    try testing.expectEqualStrings("a", f.must[0].key);
    try testing.expect(f.must[0].match == .all_empty);
    try testing.expectEqualStrings("b", f.must_not[0].key);
    try testing.expect(f.must_not[0].match.is_null);
    try testing.expect(f.should[0].match == .all_empty);

    // An empty key is not a JSON path Qdrant parses.
    var w2 = Writer.init(&buf);
    try writeKeyCondition(&w2, 2, 5, "");
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w2.written()));
    try testing.expectEqualStrings("Invalid json path: ''", takeInvalidDetail());
}

test "a condition key decodes as a JSON path, parsed once into the filter's steps" {
    var buf: [512]u8 = undefined;
    var w = Writer.init(&buf);
    try writeKeyCondition(&w, 2, 2, "a.b");
    try writeFieldCondition(&w, 2, "c[]", .{ .keyword = "x" });
    try writeFieldCondition(&w, 3, "\"d.e\"", .{ .values_count = &.{} });
    try writeKeyCondition(&w, 1, 5, "f[2].\"g h\"[]");
    const f = try decodeFilter(w.written());
    try testing.expectEqualStrings("a", f.must[0].key);
    try testing.expectEqual(@as(usize, 1), f.restOf(f.must[0]).len);
    try testing.expectEqualStrings("b", f.restOf(f.must[0])[0].key);
    try testing.expectEqualStrings("c", f.must[1].key);
    try testing.expect(f.restOf(f.must[1])[0] == .wildcard);
    // A quoted key is one top-level key, dot and all.
    try testing.expectEqualStrings("d.e", f.must_not[0].key);
    try testing.expectEqual(@as(usize, 0), f.restOf(f.must_not[0]).len);
    try testing.expectEqualStrings("f", f.should[0].key);
    const rest = f.restOf(f.should[0]);
    try testing.expectEqual(@as(usize, 3), rest.len);
    try testing.expectEqual(@as(usize, 2), rest[0].index);
    try testing.expectEqualStrings("g h", rest[1].key);
    try testing.expect(rest[2] == .wildcard);

    // What Qdrant does not parse is refused with its message.
    for ([_][]const u8{ "a.", "a b", "[0]", "a[x]", "a[-1]" }) |key| {
        var w2 = Writer.init(&buf);
        try writeFieldCondition(&w2, 2, key, .{ .keyword = "x" });
        try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w2.written()));
        var want: [64]u8 = undefined;
        try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "Invalid json path: '{s}'", .{key}), takeInvalidDetail());
    }
    // Past the filter's step bound, refused by name.
    var w3 = Writer.init(&buf);
    try writeFieldCondition(&w3, 2, &payload.wildcardPath(33), .{ .keyword = "x" });
    try testing.expectError(DecodeError.Unimplemented, decodeFilter(w3.written()));
}

test "FieldCondition.is_empty, is_null and values_count decode, and override a match beside them as Qdrant's check does" {
    var buf: [512]u8 = undefined;
    var w = Writer.init(&buf);
    try writeFieldCondition(&w, 2, "a", .{ .is_empty = false });
    try writeFieldCondition(&w, 2, "b", .{ .is_null = true });
    try writeFieldCondition(&w, 3, "c", .{ .values_count = &.{ .{ 2, 1 }, .{ 4, 3 } } });
    // A match and a range beside `is_null` do not count.
    try writeFieldCondition(&w, 1, "d", .{ .keyword = "x", .range_gte = 1, .is_null = false });
    // `values_count` before `is_empty`, `is_empty` before `is_null`.
    try writeFieldCondition(&w, 1, "e", .{ .values_count = &.{.{ 1, 1 }}, .is_empty = true, .is_null = true });
    try writeFieldCondition(&w, 1, "f", .{ .is_empty = true, .is_null = true });
    const f = try decodeFilter(w.written());
    try testing.expectEqual(@as(usize, 2), f.must_len);
    try testing.expect(f.must[0].match == .is_empty and !f.must[0].match.is_empty);
    try testing.expect(f.must[1].match == .is_null and f.must[1].match.is_null);
    // gt 1, lte 3: counts 2 and 3.
    const vc = f.must_not[0].match.values_count;
    try testing.expect(!vc.contains(1) and vc.contains(2) and vc.contains(3) and !vc.contains(4));
    try testing.expect(f.should[0].match == .is_null and !f.should[0].match.is_null);
    try testing.expect(f.should[0].or_match == null);
    // lt 1: a count of 0.
    try testing.expect(f.should[1].match.values_count.contains(0));
    try testing.expect(!f.should[1].match.values_count.contains(1));
    try testing.expect(f.should[2].match == .is_empty);

    // A `ValuesCount` bound must be a varint.
    var w2 = Writer.init(&buf);
    {
        const cond = try w2.beginNested(2, 2);
        const fc = try w2.beginNested(1, 2);
        try w2.writeStringField(1, "a");
        const vcm = try w2.beginNested(6, 2);
        try w2.tag(1, .fixed64);
        try w2.fixed64(1);
        try w2.endNested(vcm);
        try w2.endNested(fc);
        try w2.endNested(cond);
    }
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w2.written()));
    try testing.expectEqualStrings("ValuesCount bound is not a uint64", takeInvalidDetail());
    // A key alone is no condition.
    var w3 = Writer.init(&buf);
    try writeFieldCondition(&w3, 2, "a", .{});
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w3.written()));
    _ = takeInvalidDetail();
    // A path key is read as a path for these too.
    var w4 = Writer.init(&buf);
    try writeFieldCondition(&w4, 3, "a.b", .{ .values_count = &.{} });
    const f4 = try decodeFilter(w4.written());
    try testing.expectEqualStrings("a", f4.must_not[0].key);
    try testing.expectEqualStrings("b", f4.restOf(f4.must_not[0])[0].key);
}

test "FieldCondition.datetime_range decodes its Timestamp bounds, ORs with a match, and yields to a range" {
    const midnight: i64 = 1_704_067_200; // 2024-01-01T00:00:00Z
    var buf: [512]u8 = undefined;
    var w = Writer.init(&buf);
    // gte midnight + 0.5 s, lt one day later (nanos below a microsecond
    // truncated away).
    try writeFieldCondition(&w, 2, "d", .{ .datetime = &.{ .{ 3, midnight, 500_000_999 }, .{ 1, midnight + 86_400, 0 } } });
    // With a match: ORed.
    try writeFieldCondition(&w, 3, "d", .{ .keyword = "x", .datetime = &.{.{ 2, midnight, 0 }} });
    // With a range: the range alone, the datetime not even validated
    // (an out-of-range `seconds`).
    try writeFieldCondition(&w, 1, "d", .{ .range_gte = 1, .datetime = &.{.{ 2, std.math.maxInt(i64), 0 }} });
    const f = try decodeFilter(w.written());
    const dr = f.must[0].match.datetime;
    try testing.expectEqual(payload.Instant{ .secs = midnight, .micros = 500_000 }, dr.lo);
    try testing.expect(!dr.lo_strict);
    try testing.expectEqual(payload.Instant{ .secs = midnight + 86_400, .micros = 0 }, dr.hi);
    try testing.expect(dr.hi_strict);
    try testing.expect(dr.contains(payload.parseDatetime("2024-01-01T00:00:00.5Z").?));
    try testing.expect(!dr.contains(payload.parseDatetime("2024-01-01T00:00:00.499999Z").?));
    try testing.expect(!dr.contains(payload.parseDatetime("2024-01-02").?));
    try testing.expectEqualStrings("x", f.must_not[0].match.keyword);
    try testing.expect(f.must_not[0].or_match.?.datetime.lo_strict);
    try testing.expect(f.should[0].match == .range);
    try testing.expect(f.should[0].or_match == null);

    // Out of chrono's range, or a leap second off second 59: refused with
    // Qdrant's message.
    for ([_]struct { i64, i32 }{ .{ std.math.maxInt(i64), 0 }, .{ midnight, 1_000_000_000 } }) |bad| {
        var w2 = Writer.init(&buf);
        try writeFieldCondition(&w2, 2, "d", .{ .datetime = &.{.{ 4, bad[0], bad[1] }} });
        try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w2.written()));
        try testing.expectEqualStrings("Unable to parse timestamp", takeInvalidDetail());
    }
    // A negative `nanos` reads as 0.
    var w3 = Writer.init(&buf);
    try writeFieldCondition(&w3, 2, "d", .{ .datetime = &.{.{ 4, midnight, -7 }} });
    const g = try decodeFilter(w3.written());
    try testing.expectEqual(payload.Instant{ .secs = midnight, .micros = 0 }, g.must[0].match.datetime.hi);
}

test "fusion decodes as the enum, a parameterised RRF, or a weighted DBSF" {
    var buf: [64]u8 = undefined;
    {
        var w = Writer.init(&buf);
        try w.writeVarintFieldAlways(6, 1);
        var r = Reader.init(w.written());
        const q = try Query.decode(&r);
        try testing.expectEqual(Fusion.Kind.dbsf, q.fusion.kind);
        try testing.expectEqual(@as(?[]const f32, null), q.fusion.weightsSlice());
    }
    {
        var w = Writer.init(&buf);
        const n = try w.beginNested(10, 2);
        try w.writeVarintField(1, 60);
        try w.writePackedFloats(2, &.{ 2.0, 0.5 });
        try w.endNested(n);
        var r = Reader.init(w.written());
        const q = try Query.decode(&r);
        try testing.expectEqual(Fusion.Kind.rrf, q.fusion.kind);
        try testing.expectEqual(@as(?u32, 60), q.fusion.k);
        try testing.expectEqualSlices(f32, &.{ 2.0, 0.5 }, q.fusion.weightsSlice().?);
    }
    {
        var w = Writer.init(&buf);
        const n = try w.beginNested(13, 2);
        try w.writePackedFloats(1, &.{3.0});
        try w.endNested(n);
        var r = Reader.init(w.written());
        const q = try Query.decode(&r);
        try testing.expectEqual(Fusion.Kind.dbsf, q.fusion.kind);
        try testing.expectEqualSlices(f32, &.{3.0}, q.fusion.weightsSlice().?);
    }
    {
        var w = Writer.init(&buf);
        try w.writeVarintFieldAlways(6, 7);
        var r = Reader.init(w.written());
        try testing.expectError(DecodeError.InvalidArgument, Query.decode(&r));
    }
}
