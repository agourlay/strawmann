//! `messages.zig`'s tests, in their own file so the decoders read without
//! 1,300 lines of fixtures after them. Referenced from `proto.zig`.

const std = @import("std");
const wire = @import("../wire.zig");
const payload = @import("../core/payload.zig");
const formula = @import("../core/formula.zig");
const errs = @import("decode_error.zig");
const messages = @import("messages.zig");
const Reader = wire.Reader;
const Writer = wire.Writer;
const DecodeError = messages.DecodeError;
const CreateFieldIndexCollection = messages.CreateFieldIndexCollection;
const DenseVector = messages.DenseVector;
const Fusion = messages.Fusion;
const OrderBy = messages.OrderBy;
const PointId = messages.PointId;
const PointStruct = messages.PointStruct;
const QuantizationSearchParams = messages.QuantizationSearchParams;
const Query = messages.Query;
const QueryBatchPoints = messages.QueryBatchPoints;
const QueryPoints = messages.QueryPoints;
const RepeatedField = messages.RepeatedField;
const ScoredPoint = messages.ScoredPoint;
const ScrollPoints = messages.ScrollPoints;
const SearchParams = messages.SearchParams;
const SparseVector = messages.SparseVector;
const UpsertPoints = messages.UpsertPoints;
const Vector = messages.Vector;
const VectorInput = messages.VectorInput;
const VectorParams = messages.VectorParams;
const Vectors = messages.Vectors;
const decodeFilter = messages.decodeFilter;
const decodeFormula = messages.decodeFormula;
const takeInvalidDetail = messages.takeInvalidDetail;
const writeOrderValue = messages.writeOrderValue;

const testing = std.testing;

test "PointId round-trips both variants including the zero case" {
    var buf: [64]u8 = undefined;

    // num = 0 must survive: it is point zero, not an absent field.
    for ([_]PointId{ .{ .num = 0 }, .{ .num = 1 }, .{ .num = std.math.maxInt(u64) } }) |id| {
        var w = Writer.init(&buf);
        try id.encode(&w);
        var r = Reader.init(w.written());
        const got = try PointId.decode(&r);
        try testing.expectEqualDeep(id, got);
    }

    const uuid = PointId{ .uuid = "550e8400-e29b-41d4-a716-446655440000" };
    var w2 = Writer.init(&buf);
    try uuid.encode(&w2);
    var r2 = Reader.init(w2.written());
    const got2 = try PointId.decode(&r2);
    try testing.expectEqualDeep(uuid, got2);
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
    try testing.expectEqualStrings("Document inference vectors", errs.unimplemented_detail);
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
        var r = Reader.init(&.{ 10, 8, 0, 0, 0, 0, 0, 0, 0, 0, 18, 1, 1 });
        const sv = try SparseVector.decode(&r);
        try testing.expectError(DecodeError.InvalidArgument, sv.read(&idx, &val));
    }
}

test "a nested field index retains its array path in every variant" {
    // Each `PayloadIndexParams` variant with its `nested` field set.
    for (std.enums.values(messages.IndexVariant)) |variant| {
        var buf: [64]u8 = undefined;
        var w = Writer.init(&buf);
        try w.writeStringField(3, "offers");
        const pip = try w.beginNested(5, 2);
        const vp = try w.beginNested(@backingInt(variant), 2);
        try w.writeStringField(variant.nestedField(), "offers");
        try w.endNested(vp);
        try w.endNested(pip);
        var r = Reader.init(w.written());
        try testing.expectEqualStrings("offers", (try CreateFieldIndexCollection.decode(&r)).params.?.nested().?);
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
        try testing.expectEqualStrings(c[1], errs.unimplemented_detail);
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

test "a formula nested deeper than its node cap is refused before it recurses" {
    // `neg(neg(...(1)))` 200 000 deep, built innermost first from the end of
    // the buffer. Recursing once per level overflowed the stack long before
    // the 64-node cap was checked on the way back up.
    const levels = 200_000;
    const buf = try testing.allocator.alloc(u8, levels * 6 + 16);
    defer testing.allocator.free(buf);
    var pos = buf.len;
    const prefix = struct {
        fn put(b: []u8, p: *usize, field: u8, len: usize) void {
            var tmp: [5]u8 = undefined;
            var n: usize = 0;
            var v = len;
            while (true) {
                tmp[n] = @as(u8, @truncate(v & 0x7f)) | (if (v >= 0x80) @as(u8, 0x80) else 0);
                n += 1;
                v >>= 7;
                if (v == 0) break;
            }
            p.* -= n;
            @memcpy(b[p.* .. p.* + n], tmp[0..n]);
            p.* -= 1;
            b[p.*] = (field << 3) | 2;
        }
    };
    pos -= 5;
    buf[pos] = (1 << 3) | 5; // constant = 1, a fixed32
    std.mem.writeInt(u32, buf[pos + 1 ..][0..4], @bitCast(@as(f32, 1)), .little);
    for (0..levels) |_| prefix.put(buf, &pos, 10, buf.len - pos);
    prefix.put(buf, &pos, 1, buf.len - pos);
    var f: formula.Formula = .{};
    try testing.expectError(DecodeError.Unimplemented, decodeFormula(buf[pos..], &f));
    try testing.expectEqualStrings("a formula of more than 64 nodes", errs.unimplemented_detail);
}

test "every rejected Query variant names itself" {
    const cases = [_]struct { u32, []const u8 }{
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
        try testing.expectEqualStrings(c[1], errs.unimplemented_detail);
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

test "a text query skips the flat b and the BM25 params at field 4, and refuses the flat k" {
    // The flat `k = 2` and `b = 3` before qdrant#11012, and its `bm25 = 4`
    // before qdrant#11112. Qdrant skips the last two as unknown; field 2 is
    // the params message now, and prost refuses it as a fixed32.
    var buf: [64]u8 = undefined;
    var w = Writer.init(&buf);
    const n = try w.beginNested(12, 2);
    try w.writeStringField(1, "alpha");
    try w.writeFloatField(3, 0.25);
    const p = try w.beginNested(4, 1);
    try w.writeFloatField(1, 0.9);
    try w.endNested(p);
    try w.endNested(n);
    var r = Reader.init(w.written());
    const q = try Query.decode(&r);
    try testing.expectEqual(@as(?f32, null), q.text.k);
    try testing.expectEqual(@as(?f32, null), q.text.b);

    var flat = Writer.init(&buf);
    try flat.writeStringField(1, "alpha");
    try flat.writeFloatField(2, 1.5);
    var fr = Reader.init(flat.written());
    try testing.expectError(error.InvalidWireType, messages.TextQuery.decode(&fr));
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
    try testing.expect(std.mem.indexOf(u8, errs.invalid_detail, "limit") != null);
    errs.invalid_detail = "";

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
                try testing.expectEqualDeep(@as(PointId, .{ .num = 7 }), id);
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
    try testing.expect(up.options.wait);

    var it = up.pointIterator(.points);
    var count: usize = 0;
    while (try it.next()) |p| {
        try testing.expectEqualDeep(@as(PointId, .{ .num = count }), p.id);
        const dv = p.vectors.single.dense;
        try testing.expectEqual(@as(usize, 3), dv.dim());
        var dst: [3]f32 = undefined;
        _ = try dv.copyInto(&dst);
        try testing.expectEqualSlices(f32, &vecs[count], &dst);
        count += 1;
    }
    try testing.expectEqual(@as(usize, 3), count);
}

test "QueryBatchPoints iterates queries" {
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
    try testing.expectEqualDeep(@as(PointId, .{ .num = 7 }), (try VectorInput.decode(&r)).id);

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
        try testing.expectEqualDeep(@as(PointId, .{ .num = 42 }), vi.id);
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
    // stage. Its own limit must survive decoding.
    {
        var w = Writer.init(&buf);
        const pn = try w.beginNested(2, 2);
        const inner = try w.beginNested(1, 2);
        try w.writeVarintField(7, 5);
        try w.endNested(inner);
        try w.endNested(pn);
        var r = Reader.init(w.written());
        const q = try QueryPoints.decode(&r);
        try testing.expectEqual(@as(usize, 1), q.prefetch_len);
        const stage = try q.prefetchStage(0);
        try testing.expectEqual(@as(u64, 5), (try stage.prefetchStage(0)).limit);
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
    try testing.expect(std.mem.indexOf(u8, errs.invalid_detail, "limit") != null);
    errs.invalid_detail = "";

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
    try testing.expect(std.mem.indexOf(u8, errs.invalid_detail, "limit") != null);
    errs.invalid_detail = "";

    // The last value that fits is still honoured.
    var w2 = wire.Writer.init(&buf);
    try w2.writeStringField(1, "s");
    try w2.writeVarintFieldAlways(4, std.math.maxInt(u32));
    var r2 = wire.Reader.init(w2.written());
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), (try ScrollPoints.decode(&r2)).limit);
}

test "RepeatedField's next and skip agree on the same body" {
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
    var it = RepeatedField.init(w.written(), 2);
    try it.skip(2);
    var sub = (try it.nextNested()).?;
    _ = try sub.tag();
    try testing.expectEqual(@as(u64, 9), try sub.varint());
    try testing.expect((try it.nextNested()) == null);
    // A field nobody sent: nothing, not an error.
    var none = RepeatedField.init(w.written(), 5);
    try testing.expect((try none.nextNested()) == null);
    // The field as a varint: refused by both, not passed over.
    try w.writeVarintFieldAlways(2, 5);
    it = RepeatedField.init(w.written(), 2);
    try it.skip(3);
    try testing.expectError(error.InvalidWireType, it.nextNested());
    it = RepeatedField.init(w.written(), 2);
    try testing.expectError(error.InvalidWireType, it.skip(4));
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
    try testing.expectEqual(@as(usize, 1), f.flat.must_len);
    try testing.expectEqualStrings("a", f.flat.must[0].key);
    try testing.expectEqualStrings("x", f.flat.must[0].match.keyword);
    try testing.expectEqual(@as(usize, 1), f.flat.must_not_len);
    try testing.expectEqual(@as(i64, 3), f.flat.must_not[0].match.integer);
    try testing.expectEqual(@as(usize, 1), f.flat.should_len);
    try testing.expect(f.flat.should[0].match == .keywords);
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
        try testing.expectEqual(tc.kind, tf.flat.must[0].match.text.kind);
        try testing.expectEqualStrings("hello world", tf.flat.must[0].match.text.query);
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
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter(w3.written()));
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
    const pt = try PointStruct.decode(&r, .points);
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
    try testing.expectEqual(@as(usize, 1), f.flat.must_len);
    try testing.expectEqual(@as(usize, 1), f.flat.must_not_len);
    try testing.expectEqual(@as(usize, 2), f.flat.should_len);

    const a = f.flat.must[0].match.range;
    try testing.expectEqual(@as(f64, 1.5), a.lo);
    try testing.expect(a.lo_strict);
    try testing.expect(std.math.isNan(a.hi));
    try testing.expect(!a.contains(1.5) and a.contains(1.6));

    const b = f.flat.must_not[0].match.range;
    try testing.expectEqual(@as(f64, 0), b.lo);
    try testing.expect(!b.lo_strict);
    try testing.expectEqual(@as(f64, 2), b.hi);
    try testing.expect(!b.hi_strict);
    try testing.expect(b.contains(0) and b.contains(2) and !b.contains(-0.1));

    const c = f.flat.should[0].match.range;
    try testing.expectEqual(@as(f64, -1), c.hi);
    try testing.expect(c.hi_strict);
    try testing.expect(!c.contains(-1) and c.contains(-1.5));

    // A range with no bounds admits every number, as Qdrant's.
    const d = f.flat.should[1].match.range;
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
    try testing.expectEqual(@as(f64, 3), nested.tree.conditions[0].match.range.hi);
}

test "a FieldCondition with a match and a range keeps both, and a bound must be a double" {
    var buf: [256]u8 = undefined;
    var w = Writer.init(&buf);
    try writeRangeCondition(&w, 2, "a", &.{.{ 3, 7 }}, "x");
    const f = try decodeFilter(w.written());
    try testing.expectEqualStrings("x", f.flat.must[0].match.keyword);
    try testing.expectEqual(@as(f64, 7), f.flat.must[0].or_match.?.range.lo);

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
    try testing.expectEqualStrings("a", f.flat.must[0].key);
    try testing.expect(f.flat.must[0].match == .all_empty);
    try testing.expectEqualStrings("b", f.flat.must_not[0].key);
    try testing.expect(f.flat.must_not[0].match.is_null);
    try testing.expect(f.flat.should[0].match == .all_empty);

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
    try testing.expectEqualStrings("a", f.flat.must[0].key);
    try testing.expectEqual(@as(usize, 1), f.flat.restOf(f.flat.must[0]).len);
    try testing.expectEqualStrings("b", f.flat.restOf(f.flat.must[0])[0].key);
    try testing.expectEqualStrings("c", f.flat.must[1].key);
    try testing.expect(f.flat.restOf(f.flat.must[1])[0] == .wildcard);
    // A quoted key is one top-level key, dot and all.
    try testing.expectEqualStrings("d.e", f.flat.must_not[0].key);
    try testing.expectEqual(@as(usize, 0), f.flat.restOf(f.flat.must_not[0]).len);
    try testing.expectEqualStrings("f", f.flat.should[0].key);
    const rest = f.flat.restOf(f.flat.should[0]);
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
    try testing.expectEqual(@as(usize, 2), f.flat.must_len);
    try testing.expect(f.flat.must[0].match == .is_empty and !f.flat.must[0].match.is_empty);
    try testing.expect(f.flat.must[1].match == .is_null and f.flat.must[1].match.is_null);
    // gt 1, lte 3: counts 2 and 3.
    const vc = f.flat.must_not[0].match.values_count;
    try testing.expect(!vc.contains(1) and vc.contains(2) and vc.contains(3) and !vc.contains(4));
    try testing.expect(f.flat.should[0].match == .is_null and !f.flat.should[0].match.is_null);
    try testing.expect(f.flat.should[0].or_match == null);
    // lt 1: a count of 0.
    try testing.expect(f.flat.should[1].match.values_count.contains(0));
    try testing.expect(!f.flat.should[1].match.values_count.contains(1));
    try testing.expect(f.flat.should[2].match == .is_empty);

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
    try testing.expectEqualStrings("a", f4.flat.must_not[0].key);
    try testing.expectEqualStrings("b", f4.flat.restOf(f4.flat.must_not[0])[0].key);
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
    const dr = f.flat.must[0].match.datetime;
    try testing.expectEqual(payload.Instant{ .secs = midnight, .micros = 500_000 }, dr.lo);
    try testing.expect(!dr.lo_strict);
    try testing.expectEqual(payload.Instant{ .secs = midnight + 86_400, .micros = 0 }, dr.hi);
    try testing.expect(dr.hi_strict);
    try testing.expect(dr.contains(payload.parseDatetime("2024-01-01T00:00:00.5Z").?));
    try testing.expect(!dr.contains(payload.parseDatetime("2024-01-01T00:00:00.499999Z").?));
    try testing.expect(!dr.contains(payload.parseDatetime("2024-01-02").?));
    try testing.expectEqualStrings("x", f.flat.must_not[0].match.keyword);
    try testing.expect(f.flat.must_not[0].or_match.?.datetime.lo_strict);
    try testing.expect(f.flat.should[0].match == .range);
    try testing.expect(f.flat.should[0].or_match == null);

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
    try testing.expectEqual(payload.Instant{ .secs = midnight, .micros = 0 }, g.flat.must[0].match.datetime.hi);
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

test "fragmented packed vectors preserve wire order and check both destinations" {
    const data = [_]u8{ 10, 4, 0, 0, 128, 63, 24, 1, 10, 4, 0, 0, 0, 64 };
    var vals: [2]f32 = undefined;
    var ids: [2]u32 = undefined;
    // A caller can already have consumed fields in the reader.
    var direct = Reader.init(&([_]u8{ 10, 4, 0, 0, 0, 0 } ++ data));
    direct.pos = 6;
    _ = try (try @import("vectors.zig").DenseVector.decode(&direct)).copyInto(&vals);
    try testing.expectEqualSlices(f32, &.{ 1, 2 }, &vals);
    var dense = Reader.init(&data);
    _ = try (try Vector.decode(&dense)).dense.copyInto(&vals);
    try testing.expectEqualSlices(f32, &.{ 1, 2 }, &vals);
    var modern = Reader.init(&(data ++ [_]u8{ 18, 1, 3, 18, 1, 4 }));
    var legacy = Reader.init(&(data ++ [_]u8{ 18, 6, 10, 1, 3, 10, 1, 4 }));
    for ([_]SparseVector{ try SparseVector.decode(&modern), (try Vector.decode(&legacy)).sparse }) |sv| {
        try testing.expectError(DecodeError.InvalidArgument, sv.read(ids[0..1], &vals));
        _ = try sv.read(&ids, &vals);
        try testing.expectEqualSlices(u32, &.{ 3, 4 }, &ids);
        try testing.expectEqualSlices(f32, &.{ 1, 2 }, &vals);
    }
}

fn decodeOptions(comptime T: type, bytes: []const u8) DecodeError!T {
    var r = Reader.init(bytes);
    return T.decode(&r);
}

test "query options distinguish absent, disabled, invalid and unsupported" {
    try testing.expect((try decodeOptions(SearchParams, &.{})).hnsw_ef == null);
    try testing.expectError(DecodeError.InvalidArgument, decodeOptions(SearchParams, &.{ 8, 0 }));
    try testing.expectError(DecodeError.InvalidArgument, decodeOptions(QueryPoints, &.{ 0x78, 0 }));
    try testing.expectError(DecodeError.InvalidArgument, decodeOptions(QueryPoints, &.{ 0x72, 0 }));
    _ = try decodeOptions(QueryPoints, &.{ 0x82, 1, 2, 8, 0 });
    try testing.expectError(DecodeError.Unimplemented, decodeOptions(QueryPoints, &.{ 0x82, 1, 2, 8, 1 }));
    try testing.expectEqual(.fail_batch, (try decodeOptions(QueryBatchPoints, &.{ 0x28, 0 })).on_error);
    try testing.expectEqual(.fail_query, (try decodeOptions(QueryBatchPoints, &.{ 0x28, 1 })).on_error);
    try testing.expectError(DecodeError.InvalidArgument, decodeOptions(QueryBatchPoints, &.{ 0x28, 9 }));
}

test "collection options reject zero factors and decode strict timeouts" {
    for ([_]u8{ 7, 11, 12 }) |field| {
        var r = Reader.init(&.{ field << 3, 0 });
        try testing.expectError(DecodeError.InvalidArgument, messages.CreateCollection.decode(&r));
    }
    var r = Reader.init(&.{ 0x8a, 1, 2, 0x18, 5 });
    try testing.expectEqual(5, (try messages.CreateCollection.decode(&r)).strict.limits.max_timeout.?);
}

test "query timeouts, read consistency and ACORN bounds" {
    try testing.expectError(DecodeError.InvalidArgument, decodeOptions(QueryBatchPoints, &.{ 0x20, 0 }));
    try testing.expectError(DecodeError.InvalidArgument, decodeOptions(messages.QueryPointGroups, &.{ 0x80, 1, 0 }));
    try testing.expectEqual(7, (try decodeOptions(QueryPoints, &.{ 0x78, 7 })).timeout.?);
    try testing.expectError(DecodeError.InvalidArgument, decodeOptions(QueryPoints, &.{ 0x62, 2, 0x10, 0 }));
    _ = try decodeOptions(QueryPoints, &.{ 0x62, 2, 0x10, 2 });
    try testing.expectEqual(0.4, (try decodeOptions(SearchParams, &.{ 0x2a, 2, 8, 1 })).acorn_max_selectivity.?);
    try testing.expectEqual(0, (try decodeOptions(SearchParams, &.{ 0x2a, 2, 8, 0 })).acorn_max_selectivity.?);
    try testing.expect((try decodeOptions(SearchParams, &.{ 0x32, 2, 10, 0 })).idf_corpus != null);
    try testing.expectError(DecodeError.Unimplemented, decodeOptions(SearchParams, &.{ 0x38, 1 }));
}

test "wire map validation checks nested values before storage" {
    try messages.validateEntry("\x0a\x01k\x12\x05\x22\x03abc");
    try testing.expectError(error.InvalidWireType, messages.validateEntry("\x12\x06\x3a\x04\x0a\x02\x1a\x00"));
    try testing.expectError(error.InvalidArgument, messages.validateEntry("\x12\x03\x22\x01\xff"));
    try testing.expectError(error.InvalidArgument, messages.validateEntry("\x0a\x01\xff"));
}

test "write timeouts respect each RPC field and zero handling" {
    inline for (.{ messages.UpsertPoints, messages.SetPayloadPoints, messages.DeletePoints }, .{ 7, 9, 6 }) |T, field| {
        try testing.expectEqual(3, (try decodeOptions(T, &.{ field << 3, 3 })).options.timeout.?);
        try testing.expect((try decodeOptions(T, &.{ field << 3, 0 })).options.timeout == null);
    }
    var r = Reader.init(&.{ 56, 4 });
    try testing.expectEqual(4, (try messages.DeletePoints.decodeAs(&r, &messages.DeletePoints.vectors_message)).options.timeout.?);
    try testing.expectEqual(0, (try decodeOptions(CreateFieldIndexCollection, &.{ 26, 1, 'x', 56, 0 })).options.timeout.?);
}

test "point mutations reject conflicting selectors before applying IDs" {
    inline for (.{ messages.SetPayloadPoints, messages.DeletePoints }, .{ 5, 3 }) |T, field| {
        const tag = (field << 3) | 2;
        try testing.expectError(DecodeError.InvalidArgument, decodeOptions(T, &.{ tag, 4, 10, 0, 18, 0 }));
        try testing.expectError(DecodeError.InvalidArgument, decodeOptions(T, &.{ tag, 2, 10, 0, tag, 2, 18, 0 }));
    }
}

test "a token length past u32 is no bound, not its low bits" {
    var buf: [32]u8 = undefined;
    var w = wire.Writer.init(&buf);
    try w.writeVarintField(3, 2);
    try w.writeVarintField(4, (1 << 32) + 1);
    const params = try decodeOptions(messages.TextIndexParams, w.written());
    try testing.expectEqual(2, params.min_len);
    try testing.expectEqual(std.math.maxInt(u32), params.max_len);
}

test "a formula condition of a slice or of no variant is refused, not trapped on" {
    var f: @import("../core/formula.zig").Formula = .{};
    // Formula { expression { condition { slice { total: 2 } } } }, then the
    // same slice inside a nested filter's must, then an empty condition.
    try testing.expectError(DecodeError.Unimplemented, messages.decodeFormula("\x0a\x06\x1a\x04\x42\x02\x08\x02", &f));
    try testing.expectEqualStrings("slice conditions in a formula", @import("decode_error.zig").unimplemented_detail);
    try testing.expectError(DecodeError.Unimplemented, messages.decodeFormula("\x0a\x0a\x1a\x08\x22\x06\x12\x04\x42\x02\x08\x02", &f));
    try testing.expectError(DecodeError.InvalidArgument, messages.decodeFormula("\x0a\x02\x1a\x00", &f));
}

test "QueryGroups defaults to 10 groups of 3, as Qdrant's code and not its proto comments" {
    var r = Reader.init("\x6a\x01a");
    const g = try messages.QueryPointGroups.decode(&r);
    try testing.expectEqual(10, g.query.limit);
    try testing.expectEqual(3, g.group_size);
}

test "a FieldCondition ORs its match and geo conditions rather than keeping the last" {
    var buf: [256]u8 = undefined;
    // GeoRadius { center { lon 1, lat 1 }, radius 1 } as field 5, then the
    // same with a second geo field, a bounding box, which is one too many.
    const point = "\x09\x00\x00\x00\x00\x00\x00\xf0\x3f\x11\x00\x00\x00\x00\x00\x00\xf0\x3f";
    const radius = "\x0a\x12" ++ point ++ "\x15\x00\x00\x80\x3f";
    const box = "\x0a\x12" ++ point ++ "\x12\x12" ++ point;
    for ([_]bool{ false, true }) |three| {
        var w = Writer.init(&buf);
        const cond = try w.beginNested(2, 2);
        const field = try w.beginNested(1, 2);
        try w.writeStringField(1, "loc");
        try w.writeStringField(2, "\x0a\x01x");
        try w.writeStringField(5, radius);
        if (three) try w.writeStringField(4, box);
        try w.endNested(field);
        try w.endNested(cond);
        if (three) {
            try testing.expectError(DecodeError.Unimplemented, decodeFilter(w.written()));
        } else {
            const f = try decodeFilter(w.written());
            try testing.expectEqualStrings("x", f.flat.must[0].match.keyword);
            try testing.expect(f.flat.must[0].or_match.? == .geo);
        }
    }
}

test "an empty condition is dropped from a compound filter as from a flat one" {
    // must [ {} ], min_should { [ {} ], 0 }
    const f = try decodeFilter("\x12\x00\x22\x02\x0a\x00");
    try testing.expectEqual(1, f.tree.node_count);
    try testing.expect((try decodeFilter("\x12\x00")).isEmpty());

    // The same with an unknown variant, field 99, for `{}`.
    const unknown = try decodeFilter("\x12\x03\x98\x06\x01\x22\x05\x0a\x03\x98\x06\x01");
    try testing.expectEqual(1, unknown.tree.node_count);
    try testing.expect((try decodeFilter("\x12\x03\x98\x06\x01")).isEmpty());
    // Beside a variant, a slice { total: 2 }, it is skipped on either side.
    for ([_][]const u8{ "\x12\x07\x98\x06\x01\x42\x02\x08\x02", "\x12\x07\x42\x02\x08\x02\x98\x06\x01" }) |raw| {
        const beside = try decodeFilter(raw);
        try testing.expectEqual(1, beside.tree.node_count);
        try testing.expectEqual(2, beside.tree.nodes[0].test_value.slice.total);
    }
    // Two slices are two variants.
    try testing.expectError(DecodeError.InvalidArgument, decodeFilter("\x12\x08\x42\x02\x08\x02\x42\x02\x08\x02"));
}

test "oversampling below 1 is refused, as Qdrant validates it" {
    inline for (.{ 0.5, std.math.nan(f64), 1.0 }, .{ false, false, true }) |factor, ok| {
        var buf: [16]u8 = undefined;
        var w = Writer.init(&buf);
        try w.writeDoubleField(3, factor);
        var r = Reader.init(w.written());
        const got = messages.QuantizationSearchParams.decode(&r);
        if (ok) try testing.expectEqual(1.0, (try got).oversampling.?) else try testing.expectError(DecodeError.InvalidArgument, got);
    }
}
