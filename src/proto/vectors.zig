const std = @import("std");
const builtin = @import("builtin");
const wire = @import("../wire.zig");
const Reader = wire.Reader;
const errs = @import("decode_error.zig");
const DecodeError = errs.DecodeError;
const unimplemented = errs.unimplemented;
const invalidArgument = errs.invalidArgument;

// Borrow the single run directly. Only fragmented fields need a second
// pass over their enclosing message. A varint may not cross a run boundary.
const Packed = struct {
    len: usize = 0,
    parts: Parts = .empty,
    const Kind = enum { floats, varints };
    const Parts = union(enum) {
        empty,
        single: []const u8,
        multiple: RepeatedField,
        fn next(self: *Parts) DecodeError!?[]const u8 {
            switch (self.*) {
                .empty => return null,
                .single => |bytes| {
                    self.* = .empty;
                    return bytes;
                },
                .multiple => |*it| return if (try it.nextNested()) |sub| sub.buf else null,
            }
        }
    };

    fn readField(self: *Packed, body: []const u8, r: *Reader, wt: wire.WireType, field: u32, kind: Kind, what: []const u8) DecodeError!void {
        if (wt != .length_delimited) return unimplemented(what);
        try self.append(body, r, field, kind);
    }

    fn append(self: *Packed, body: []const u8, r: *Reader, field: u32, kind: Kind) DecodeError!void {
        const run = try r.bytes();
        if (kind == .floats and run.len % 4 != 0) return wire.Error.InvalidPackedLength;
        self.len += run.len;
        self.parts = if (self.parts == .empty) .{ .single = run } else .{ .multiple = RepeatedField.init(body, field) };
    }

    fn copy(self: Packed, dst: []u8) DecodeError!void {
        var it = self.parts;
        var pos: usize = 0;
        while (try it.next()) |part| {
            @memcpy(dst[pos..][0..part.len], part);
            pos += part.len;
        }
    }
};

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
    raw: Packed,

    pub fn decode(r: *Reader) DecodeError!DenseVector {
        const body = r.buf[r.pos..];
        // Byte-identical only on a little-endian target: on a big-endian one
        // the copy would silently produce reversed floats, so no error, just
        // wrong vectors and wrong neighbours. Fail the build instead.
        comptime std.debug.assert(builtin.target.cpu.arch.endian() == .little);
        var raw: Packed = .{};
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
                    try raw.append(body, r, 1, .floats);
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
        try self.raw.copy(std.mem.sliceAsBytes(dst[0..count]));
        return count;
    }
};

/// `SparseVector { repeated float values = 1; repeated uint32 indices = 2; }`,
/// both packed, borrowed from the frame (VERIFIED, points.proto at Qdrant dev
/// 4f4580b8c). Also the legacy `Vector { data = 1; SparseIndices indices = 2 }`
/// form, whose `SparseIndices { repeated uint32 data = 1; }` holds the indices.
pub const SparseVector = struct {
    /// Packed little-endian `f32`s.
    values: Packed = .{},
    /// Packed varints.
    indices: Packed = .{},

    pub fn decode(r: *Reader) DecodeError!SparseVector {
        const body = r.buf[r.pos..];
        var out: SparseVector = .{};
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => try out.values.readField(body, r, t.wire_type, 1, .floats, "SparseVector.values"),
                2 => try out.indices.readField(body, r, t.wire_type, 2, .varints, "SparseVector.indices"),
                else => try r.skip(t.wire_type),
            }
        }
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
        if (n > values.len or n > indices.len) return DecodeError.InvalidArgument;
        try self.values.copy(std.mem.sliceAsBytes(values[0..n]));
        var parts = self.indices.parts;
        var k: usize = 0;
        while (try parts.next()) |part| {
            var ir = Reader.init(part);
            while (!ir.atEnd()) : (k += 1) {
                if (k >= n) return invalidArgument("sparse vector has more indices than values");
                const v = try ir.varint();
                if (v > std.math.maxInt(u32)) return invalidArgument("sparse index exceeds u32");
                indices[k] = @intCast(v);
            }
        }
        if (k != n) return invalidArgument("sparse vector has fewer indices than values");
        return n;
    }
};

/// A packed repeated scalar field's bytes. Unpacked (one tag per element) is
/// refused: no current client sends it, and collecting it needs scratch the
/// decoder does not own.
pub fn packedBytes(r: *Reader, wt: wire.WireType, what: []const u8) DecodeError![]const u8 {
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
        const body = r.buf[r.pos..];
        var out: ?Vector = null;
        // The legacy form: `data` is a dense vector unless `indices` came
        // with it, which makes the pair a sparse one.
        var legacy_data: Packed = .{};
        var legacy_indices: ?Packed = null;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                // `repeated float data = 1`. prost packs proto3 repeated
                // scalars, so a client that still sends it sends the
                // length-delimited form; the unpacked form is refused.
                f_legacy_data => switch (t.wire_type) {
                    .length_delimited => try legacy_data.append(body, r, 1, .floats),
                    .fixed32 => return unimplemented("unpacked repeated float in Vector.data"),
                    else => return DecodeError.InvalidArgument,
                },
                f_legacy_indices => {
                    var sub = try r.nested();
                    if (legacy_indices != null) return unimplemented("multiple SparseIndices messages");
                    var idx: Packed = .{};
                    while (!sub.atEnd()) {
                        const st = try sub.tag();
                        if (st.field == 1) try idx.readField(sub.buf, &sub, st.wire_type, 1, .varints, "SparseIndices.data") else try sub.skip(st.wire_type);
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
        if (legacy_indices) |idx| return .{ .sparse = .{ .values = legacy_data, .indices = idx } };
        if (legacy_data.parts != .empty) return .{ .dense = .{ .raw = legacy_data } };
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
/// vectors arrive as a map in field 2 and are decoded by NamedVectorIterator.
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
