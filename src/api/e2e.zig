//! Shared request and response helpers for end-to-end tests.
const std = @import("std");
const linux = std.os.linux;
const proto = @import("../proto/proto.zig");
const core = @import("../core/core.zig");
const sysinfo = @import("../sysinfo.zig");
const wire = proto.wire;
const msg = proto.messages;
const client_mod = @import("e2e_client.zig");
const Client = client_mod.Client;
const buildUpsert = client_mod.buildUpsert;
const writePointId = client_mod.writePointId;
const writePointVector = client_mod.writePointVector;
const Batches = client_mod.Batches;

pub const ScrollPage = struct {
    // SAFETY: only the first `n` entries are read.
    ids: [64]u64 = undefined,
    n: usize = 0,
    next: ?u64 = null,
    /// Which field the `time` double actually arrived in.
    time_field: ?u32 = null,
};

pub fn decodeScroll(body: []const u8) !ScrollPage {
    var p = ScrollPage{};
    var r = wire.Reader.init(body);
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => {
                var sub = try r.nested();
                p.next = (try msg.PointId.decode(&sub)).num;
            },
            2 => {
                var sub = try r.nested();
                while (!sub.atEnd()) {
                    const it = try sub.tag();
                    if (it.field == 1) {
                        var idr = try sub.nested();
                        p.ids[p.n] = (try msg.PointId.decode(&idr)).num;
                        p.n += 1;
                    } else try sub.skip(it.wire_type);
                }
            },
            else => {
                if (t.wire_type == .fixed64) p.time_field = t.field;
                try r.skip(t.wire_type);
            },
        }
    }
    return p;
}

/// A scratch directory for the placement tests, removed on `deinit`.
pub const TmpDir = struct {
    // SAFETY: only the first `len` bytes are read.
    path: [64]u8 = undefined,
    len: usize = 0,

    pub fn make(tag: []const u8) !TmpDir {
        var d = TmpDir{};
        const p = try std.mem.print(&d.path, "/tmp/strawmann-place-{d}-{s}\x00", .{ std.os.linux.getpid(), tag });
        d.len = p.len - 1;
        // The linux syscalls directly, as `storage.zig`'s own tests do: this
        // has to work the same way the code under test opens its files.
        _ = linux.mkdir(@ptrCast(d.path[0..].ptr), 0o755); // EEXIST is fine
        return d;
    }

    pub fn slice(self: *const TmpDir) []const u8 {
        return self.path[0..self.len];
    }

    /// A NUL-terminated path inside this directory.
    pub fn file(self: *const TmpDir, buf: []u8, name: []const u8) [:0]const u8 {
        const p = std.mem.printSentinel(buf, "{s}/{s}", .{ self.slice(), name }, 0) catch @panic("path exceeds its buffer");
        return p;
    }

    /// The size of a file in this directory, or null if it does not exist.
    pub fn sizeOf(self: *const TmpDir, name: []const u8) ?u64 {
        var buf: [256]u8 = undefined;
        const path = self.file(&buf, name);
        // SAFETY: statx writes it before it is read.
        var st: linux.Statx = undefined;
        const rc = linux.statx(linux.AT.FDCWD, path.ptr, 0, .{ .SIZE = true }, &st);
        if (linux.errno(rc) != .SUCCESS) return null;
        return st.size;
    }

    pub fn deinit(self: *TmpDir) void {
        // Only the files these tests create, then the directory itself.
        for ([_][]const u8{
            "warm.vectors.bin",   "chilly.vectors.bin",  "both.vectors.bin",
            "legacy.vectors.bin", "notdisk.vectors.bin", "g.vectors.bin",
        }) |n| {
            var buf: [256]u8 = undefined;
            _ = linux.unlink(self.file(&buf, n).ptr);
        }
        var z: [64]u8 = undefined;
        const p = std.mem.printSentinel(&z, "{s}", .{self.slice()}, 0) catch return;
        _ = linux.rmdir(p.ptr);
    }
};

/// One `QueryPoints` with the knobs these tests turn. `buildQueryBatch` is
/// the minimal request; this is the same message with `params` and
/// `score_threshold` filled.
pub const QueryOpts = struct {
    limit: ?u64 = 10,
    /// Written even when null-equivalent: `writeVarintFieldAlways`, so an
    /// explicit 0 goes on the wire.
    limit_always: bool = false,
    hnsw_ef: ?u64 = null,
    exact: bool = false,
    score_threshold: ?f32 = null,
    /// `QueryPoints.offset`, field 9 (VERIFIED).
    offset: ?u64 = null,
};

pub fn buildQuery(buf: []u8, name: []const u8, q: []const f32, opts: QueryOpts) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    {
        const query = try w.beginNested(3, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(query);
    }
    if (opts.hnsw_ef != null or opts.exact) {
        const params = try w.beginNested(6, 2);
        if (opts.hnsw_ef) |ef| try w.writeVarintField(1, ef);
        try w.writeBoolField(2, opts.exact);
        try w.endNested(params);
    }
    if (opts.score_threshold) |th| try w.writeFloatFieldAlways(7, th);
    if (opts.limit) |l| {
        if (opts.limit_always) try w.writeVarintFieldAlways(8, l) else try w.writeVarintField(8, l);
    }
    if (opts.offset) |o| try w.writeVarintFieldAlways(9, o);
    try w.endNested(qp);
    return w.written();
}

/// Ids and scores of the first `BatchResult`, in order. Returns the count.
pub fn readFirstBatch(body: []const u8, ids: []u64, scores: []f32) !usize {
    var r = Batches.init(body);
    var batch = (try r.next()) orelse return 0;
    var n: usize = 0;
    while (try batch.nextHit()) |hit| : (n += 1) {
        if (n < ids.len) {
            ids[n] = hit.id;
            scores[n] = hit.score;
        }
    }
    return n;
}

/// The bits of `CollectionInfo` these tests read back.
pub const Info = struct {
    status: u64 = 0,
    points: u64 = 0,
    indexed: u64 = 0,
    saw_config: bool = false,
    size: u64 = 0,
    distance: u64 = 0,
    datatype: u64 = 0,
    /// Null when absent: `optional uint64`, and an m of 0 must arrive as 0.
    hnsw_m: ?u64 = null,
    hnsw_ef_construct: u64 = 0,
    /// Null when the field was absent: it is `optional uint64`, and a
    /// threshold of 0 must arrive as 0, not as nothing.
    hnsw_full_scan_threshold: ?u64 = null,
    /// 0 none, 1 scalar, 2 product, 3 binary: the `QuantizationConfig` oneof.
    quant_kind: u64 = 0,
    quantile: f32 = 0,
    /// The same oneof, read from the dense `VectorParams.quantization_config`.
    vector_quant_kind: u64 = 0,
};

pub fn getInfo(c: *Client, name: []const u8, rb: []u8, ob: []u8) !Info {
    var w = wire.Writer.init(rb);
    try w.writeStringField(1, name);
    const resp = try c.call("/qdrant.Collections/Get", w.written(), ob);
    if (resp.status != .ok) return error.GetFailed;
    var info: Info = .{};
    var r = wire.Reader.init(resp.body);
    _ = try r.tag();
    var ci = try r.nested();
    while (!ci.atEnd()) {
        const t = try ci.tag();
        switch (t.field) {
            1 => info.status = try ci.varint(),
            7 => {
                info.saw_config = true;
                var cfg = try ci.nested();
                while (!cfg.atEnd()) {
                    const ct = try cfg.tag();
                    switch (ct.field) {
                        1 => { // CollectionParams
                            var params = try cfg.nested();
                            while (!params.atEnd()) {
                                const pt = try params.tag();
                                if (pt.field != 5) {
                                    try params.skip(pt.wire_type);
                                    continue;
                                }
                                var vc = try params.nested(); // VectorsConfig
                                while (!vc.atEnd()) {
                                    const vt = try vc.tag();
                                    if (vt.field != 1) {
                                        try vc.skip(vt.wire_type);
                                        continue;
                                    }
                                    var vp = try vc.nested(); // VectorParams
                                    while (!vp.atEnd()) {
                                        const ft = try vp.tag();
                                        switch (ft.field) {
                                            1 => info.size = try vp.varint(),
                                            2 => info.distance = try vp.varint(),
                                            4 => {
                                                var qc = try vp.nested();
                                                while (!qc.atEnd()) {
                                                    const qt = try qc.tag();
                                                    info.vector_quant_kind = qt.field;
                                                    try qc.skip(qt.wire_type);
                                                }
                                            },
                                            6 => info.datatype = try vp.varint(),
                                            else => try vp.skip(ft.wire_type),
                                        }
                                    }
                                }
                            }
                        },
                        2 => { // HnswConfigDiff
                            var hc = try cfg.nested();
                            while (!hc.atEnd()) {
                                const ht = try hc.tag();
                                switch (ht.field) {
                                    1 => info.hnsw_m = try hc.varint(),
                                    2 => info.hnsw_ef_construct = try hc.varint(),
                                    3 => info.hnsw_full_scan_threshold = try hc.varint(),
                                    else => try hc.skip(ht.wire_type),
                                }
                            }
                        },
                        5 => { // QuantizationConfig
                            var qc = try cfg.nested();
                            while (!qc.atEnd()) {
                                const qt = try qc.tag();
                                info.quant_kind = qt.field;
                                var inner = try qc.nested();
                                while (!inner.atEnd()) {
                                    const it = try inner.tag();
                                    if (qt.field == 1 and it.field == 2) {
                                        info.quantile = try inner.float();
                                    } else try inner.skip(it.wire_type);
                                }
                            }
                        },
                        else => try cfg.skip(ct.wire_type),
                    }
                }
            },
            9 => info.points = try ci.varint(),
            10 => info.indexed = try ci.varint(),
            else => try ci.skip(t.wire_type),
        }
    }
    return info;
}

/// Poll `Collections/Get` the way bfb's `wait_index` does, until Green three
/// times in a row, for up to two minutes. Returns the number of polls it took.
/// Bounded by time rather than by a count of back-to-back polls: a debug
/// build on a busy CI runner outlasted 3,000 polls (4213459's first run).
pub fn waitGreen(c: *Client, name: []const u8, rb: []u8, ob: []u8) !usize {
    const deadline = sysinfo.monotonicNs() + 120 * std.time.ns_per_s;
    var greens: usize = 0;
    var polls: usize = 0;
    while (greens < 3 and sysinfo.monotonicNs() < deadline) : (polls += 1) {
        const info = try getInfo(c, name, rb, ob);
        if (info.status == 1) greens += 1 else greens = 0;
    }
    if (greens < 3) return error.NeverGreen;
    return polls;
}

pub fn uploadRandom(c: *Client, name: []const u8, dim: usize, stored: []f32, rb: []u8, ob: []u8) !void {
    const n = stored.len / dim;
    var batch_ids: [50]u64 = undefined;
    var batch_vecs: [50][]const f32 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 50) {
        const take = @min(50, n - i);
        for (0..take) |j| {
            batch_ids[j] = i + j;
            batch_vecs[j] = stored[(i + j) * dim ..][0..dim];
        }
        const resp = try c.call("/qdrant.Points/Upsert", try buildUpsert(rb, name, true, batch_ids[0..take], batch_vecs[0..take]), ob);
        if (resp.status != .ok) return error.UpsertFailed;
    }
}

/// A `{ key: Value{ string_value } }` map entry at field 3, inside a point
/// (or a `SetPayloadPoints`, which uses the same field number).
pub fn writePayloadEntry(w: *wire.Writer, key: []const u8, value: []const u8) !void {
    const entry = try w.beginNested(3, 2);
    try w.writeStringField(1, key);
    const val = try w.beginNested(2, 2);
    try w.writeStringField(4, value);
    try w.endNested(val);
    try w.endNested(entry);
}

pub fn writeIntegerPayloadEntry(w: *wire.Writer, key: []const u8, value: i64) !void {
    const entry = try w.beginNested(3, 2);
    try w.writeStringField(1, key);
    const val = try w.beginNested(2, 2);
    try w.writeVarintFieldAlways(3, @bitCast(value));
    try w.endNested(val);
    try w.endNested(entry);
}

/// `buildUpsert` with a keyword payload `a` and an integer payload `n` per
/// point — bfb's `-k` shape plus the integer `tag` docs/workloads.md asks
/// W12 to grow into.
pub fn buildUpsertWithPayload(buf: []u8, name: []const u8, ids: []const u64, vecs: []const []const f32, kws: []const []const u8, ints: []const i64) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    for (ids, vecs, kws, ints) |id, v, kw, n| {
        const pt = try w.beginNested(3, 3);
        try writePointId(&w, id);
        try writePayloadEntry(&w, "a", kw);
        try writeIntegerPayloadEntry(&w, "n", n);
        try writePointVector(&w, v);
        try w.endNested(pt);
    }
    return w.written();
}

pub const FilterSpec = struct {
    /// `must` on `key` matching `keyword`, or on `key` matching `integer`.
    key: []const u8 = "a",
    keyword: ?[]const u8 = null,
    integer: ?i64 = null,
    /// A second `must_not` keyword condition on the same key.
    must_not_keyword: ?[]const u8 = null,
    /// Two `should` keyword conditions on `key`.
    should: ?[2][]const u8 = null,
    /// `must` on `key` with `Range { gt = 2 }`.
    range_gt: ?f64 = null,
    /// `Filter` fields already encoded, written after the rest.
    raw: ?[]const u8 = null,
};

pub const FilteredQueryOpts = struct {
    limit: u64 = 10,
    hnsw_ef: ?u64 = null,
    exact: bool = false,
    with_payload: bool = false,
    filter: ?FilterSpec = null,
};

pub fn writeKeywordCondition(w: *wire.Writer, clause: u32, key: []const u8, keyword: []const u8) !void {
    const cond = try w.beginNested(clause, 2);
    const fc = try w.beginNested(1, 2);
    try w.writeStringField(1, key);
    const m = try w.beginNested(2, 2);
    try w.writeStringField(1, keyword);
    try w.endNested(m);
    try w.endNested(fc);
    try w.endNested(cond);
}

/// A one-query `QueryBatch` in bfb's W12 shape: `Filter.must = 2` holding a
/// `Condition.field = 1` with `FieldCondition { key = 1; match = 2 }` and
/// `Match.keyword = 1` (or `Match.integer = 2`); `with_payload = 11`.
pub fn buildFilteredQuery(buf: []u8, name: []const u8, q: []const f32, opts: FilteredQueryOpts) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    const qp = try w.beginNested(2, 3);
    try w.writeStringField(1, name);
    {
        const query = try w.beginNested(3, 3);
        const nearest = try w.beginNested(1, 3);
        const dv = try w.beginNested(2, 3);
        try w.writePackedFloats(1, q);
        try w.endNested(dv);
        try w.endNested(nearest);
        try w.endNested(query);
    }
    if (opts.filter) |f| {
        const fl = try w.beginNested(5, 2);
        if (f.keyword) |kw| try writeKeywordCondition(&w, 2, f.key, kw);
        if (f.integer) |i| {
            const cond = try w.beginNested(2, 2);
            const fc = try w.beginNested(1, 2);
            try w.writeStringField(1, f.key);
            const m = try w.beginNested(2, 2);
            try w.writeVarintFieldAlways(2, @bitCast(i));
            try w.endNested(m);
            try w.endNested(fc);
            try w.endNested(cond);
        }
        if (f.range_gt) |gt| {
            const cond = try w.beginNested(2, 2);
            const fc = try w.beginNested(1, 2);
            try w.writeStringField(1, f.key);
            const rg = try w.beginNested(3, 2);
            try w.tag(2, .fixed64);
            try w.fixed64(@bitCast(gt));
            try w.endNested(rg);
            try w.endNested(fc);
            try w.endNested(cond);
        }
        if (f.must_not_keyword) |kw| try writeKeywordCondition(&w, 3, f.key, kw);
        if (f.should) |pair| {
            try writeKeywordCondition(&w, 1, f.key, pair[0]);
            try writeKeywordCondition(&w, 1, f.key, pair[1]);
        }
        if (f.raw) |raw| try w.raw(raw);
        try w.endNested(fl);
    }
    if (opts.hnsw_ef != null or opts.exact) {
        const params = try w.beginNested(6, 2);
        if (opts.hnsw_ef) |ef| try w.writeVarintField(1, ef);
        try w.writeBoolField(2, opts.exact);
        try w.endNested(params);
    }
    try w.writeVarintFieldAlways(8, opts.limit);
    if (opts.with_payload) {
        const wp = try w.beginNested(11, 2);
        try w.writeBoolField(1, true);
        try w.endNested(wp);
    }
    try w.endNested(qp);
    return w.written();
}

/// One point of a response with its payload entries kept as bytes.
pub const PointPayload = struct {
    id: u64 = 0,
    score: f32 = 0,
    // SAFETY: only the first `n` entries are read.
    entries: [8][]const u8 = undefined,
    n: usize = 0,

    pub fn keyword(self: *const PointPayload, key: []const u8) ?[]const u8 {
        for (self.entries[0..self.n]) |e| {
            const kv = core.payload.splitEntry(e) orelse continue;
            if (!std.mem.eql(u8, kv.key, key)) continue;
            var r = wire.Reader.init(kv.value);
            while (!r.atEnd()) {
                const t = r.tag() catch return null;
                if (t.field == 4) return r.bytes() catch null;
                r.skip(t.wire_type) catch return null;
            }
        }
        return null;
    }

    pub fn integer(self: *const PointPayload, key: []const u8) ?i64 {
        for (self.entries[0..self.n]) |e| {
            const kv = core.payload.splitEntry(e) orelse continue;
            if (!std.mem.eql(u8, kv.key, key)) continue;
            var r = wire.Reader.init(kv.value);
            while (!r.atEnd()) {
                const t = r.tag() catch return null;
                if (t.field == 3) return @bitCast(r.varint() catch return null);
                r.skip(t.wire_type) catch return null;
            }
        }
        return null;
    }
};

/// The first `BatchResult`'s points with their payloads. Returns the count.
pub fn readFirstBatchPayloads(body: []const u8, pts: []PointPayload) !usize {
    var r = Batches.init(body);
    var batch = (try r.next()) orelse return 0;
    var n: usize = 0;
    while (try batch.next()) |point| : (n += 1) {
        var sp = point;
        var p = PointPayload{};
        while (!sp.atEnd()) {
            const st = try sp.tag();
            switch (st.field) {
                1 => {
                    var idr = try sp.nested();
                    p.id = (try msg.PointId.decode(&idr)).num;
                },
                2 => {
                    const e = try sp.bytes();
                    if (p.n < p.entries.len) {
                        p.entries[p.n] = e;
                        p.n += 1;
                    }
                },
                3 => p.score = try sp.float(),
                else => try sp.skip(st.wire_type),
            }
        }
        if (n < pts.len) pts[n] = p;
    }
    return n;
}

/// `CreateFieldIndexCollection { collection_name = 1; wait = 2; field_name = 3;
/// field_type = 4 }`, the call bfb makes before uploading with `-k`.
pub fn buildCreateFieldIndex(buf: []u8, name: []const u8, field: []const u8, field_type: u64) ![]const u8 {
    var w = wire.Writer.init(buf);
    try w.writeStringField(1, name);
    try w.writeBoolField(2, true);
    try w.writeStringField(3, field);
    try w.writeVarintFieldAlways(4, field_type);
    return w.written();
}
