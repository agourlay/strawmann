//! The point-writing RPCs: Upsert, Delete, SetPayload and CreateFieldIndex
//! (with the text index options), and the point id conversions every RPC
//! shares. Split out of `handlers.zig`.

const std = @import("std");
const proto = @import("../proto/proto.zig");
const net = @import("../net/net.zig");
const core = @import("../core/core.zig");
const text_mod = @import("../text/text.zig");
const wire = proto.wire;
const msg = proto.messages;
const server = net.server;
const engine_mod = @import("engine.zig");
const reply_mod = @import("reply.zig");
const Status = reply_mod.Status;
const Context = engine_mod.Context;
const err = reply_mod.err;
const notFound = reply_mod.notFound;
const ok = reply_mod.ok;
const decodeErr = reply_mod.decodeErr;
const pathFailure = reply_mod.pathFailure;
const testing = std.testing;

// =========================================================================
// qdrant.Points/Upsert
// =========================================================================

/// §6.2: "Upsert decode writes **directly into final storage**, the point's
/// vector lands in `vectors.bin`'s mapped arena, not in an intermediate
/// `Vec<f32>`."
///
/// The one unavoidable copy is the memcpy out of the network frame into the
/// arena row, which `DenseVector.copyInto` performs. There is no intermediate
/// list of points and no per-point allocation.
pub fn upsert(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const up = msg.UpsertPoints.decode(&r) catch |e| return decodeErr(req, e);

    const held = ctx.engine.acquire(up.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    var it = up.pointIterator();
    var written: usize = 0;
    // Every exit from the loop below must invalidate, not just the successful
    // one. A batch that fails partway, a dimension mismatch, a bad id, or
    // hitting the preallocated capacity, has already written points, and
    // returning without invalidating leaves the collection `.ready` with
    // `graph_count < count()`. `status()` then reports Yellow forever *and*
    // `ensureIndexBuilding` can never win its compare-exchange, so no rebuild
    // ever runs and the ingested points are permanently unsearchable.
    defer if (written > 0) {
        core.collection.invalidateIndex(coll);
        // Only from `.ready`: `ensureIndexBuilding` would start builds during
        // bulk ingest. Before this the drainer started only from a read, so a
        // write-only stretch left its tail for the next rebuild (findings 8:
        // 179,100 points on sift1m 0930 once W11's search had stopped).
        if (coll.index_state.load(.acquire) == .ready) ctx.engine.ensureTailDraining(coll);
    };

    while (it.next() catch |e| return decodeErr(req, e)) |pt| {
        // The dense vector, unnamed or under the dense space's name, and the
        // sparse one under the sparse space's (`core/sparse.zig`).
        var dense_opt: ?msg.DenseVector = null;
        var multi_opt: ?msg.MultiDenseVector = null;
        var sparse_opt: ?msg.SparseVector = null;
        switch (pt.vectors) {
            .single => |v| switch (v) {
                .dense => |d| dense_opt = d,
                .multi => |m| multi_opt = m,
                .sparse => return err(req, .invalid_argument, "a sparse vector must be sent under its name"),
            },
            .named => |bytes| {
                var nit = msg.NamedVectorIterator.init(bytes);
                while (nit.next() catch |e| return decodeErr(req, e)) |e| {
                    if (coll.sparse) |*sp| if (std.mem.eql(u8, e.name, sp.name)) {
                        if (e.vector != .sparse) return err(req, .invalid_argument, "a dense vector under the sparse vector's name");
                        sparse_opt = e.vector.sparse;
                        continue;
                    };
                    if (!std.mem.eql(u8, e.name, coll.config.dense_name)) {
                        return err(req, .invalid_argument, "Wrong input: Not existing vector name");
                    }
                    switch (e.vector) {
                        .dense => |d| dense_opt = d,
                        .multi => |m| multi_opt = m,
                        .sparse => return err(req, .invalid_argument, "a sparse vector under the dense vector's name"),
                    }
                }
            },
            .none => return err(req, .invalid_argument, "point has no vector"),
        }
        // A multivector, for a multivector collection (`core/multivector.zig`).
        var multi_n: usize = 0;
        if (multi_opt) |mv| {
            if (coll.multi == null) return err(req, .invalid_argument, "Wrong input: a multivector sent to a vector that is not one");
            const buf = ctx.workspace.ensureMulti(ctx.engine.alloc) catch return err(req, .internal, "workspace allocation failed");
            multi_n = mv.copyInto(buf, coll.config.dim) catch |e| return decodeErr(req, e);
            if (!allFinite(buf[0..multi_n])) return err(req, .invalid_argument, "vector contains a NaN or infinite component");
            // The arena row is the first sub-vector; `dense` below stands for it.
            dense_opt = .{ .raw = std.mem.sliceAsBytes(buf[0..coll.config.dim]) };
        }
        // A point holding only some of its named vectors is legal in Qdrant;
        // every point here has a row in the dense arena.
        const dense = dense_opt orelse return err(req, .unimplemented, "a point without the collection's dense vector");
        var sparse_n: usize = 0;
        if (sparse_opt) |sv| {
            ctx.workspace.ensureSparseBuffers(ctx.engine.alloc) catch return err(req, .internal, "workspace allocation failed");
            sparse_n = sv.read(ctx.workspace.sparse_indices, ctx.workspace.sparse_values) catch |e| return decodeErr(req, e);
            // Refused before anything of the point is written: checked after
            // the dense row went in, a bad sparse vector left the point with
            // the new row and payload and the old sparse vector.
            if (sparseRefusal(ctx.workspace.sparse_indices[0..sparse_n], ctx.workspace.sparse_values[0..sparse_n])) |m|
                return err(req, .invalid_argument, m);
        }
        if (dense.dim() != coll.config.dim) {
            return err(req, .invalid_argument, "vector dimension does not match collection");
        }

        // Copy out of the frame into the workspace, preprocess, then into the
        // arena. The workspace hop exists because cosine normalisation mutates
        // the vector and the frame buffer is shared, immutable input.
        const scratch = ctx.workspace.query[0..coll.config.dim];
        _ = dense.copyInto(scratch) catch return err(req, .invalid_argument, "vector too large");
        if (!allFinite(scratch)) return err(req, .invalid_argument, "vector contains a NaN or infinite component");

        const external = toExternalId(pt.id) orelse
            return err(req, .invalid_argument, "malformed point id");

        // The payload goes in with the vector (§3: a blob per point), as the
        // wire bytes of its map entries; an upsert without one clears what
        // the point had, which is what Qdrant's does.
        const payload_bytes = pt.payload_raw orelse &.{};
        const upserted = if (multi_opt != null)
            coll.upsertMultiWithPayload(external, ctx.workspace.multi[0..multi_n], payload_bytes, msg.PointStruct.payload_field)
        else
            coll.upsertWithPayload(external, scratch, payload_bytes, msg.PointStruct.payload_field);
        const off = upserted catch |e| return switch (e) {
            core.collection.Error.CapacityExceeded => err(req, .resource_exhausted, "collection at preallocated capacity (§3)"),
            core.collection.Error.DimensionMismatch => err(req, .invalid_argument, "vector dimension does not match collection"),
            core.collection.Error.PayloadRejected => err(req, .invalid_argument, "payload rejected: malformed map entries, or over 16 MiB for one point"),
            else => err(req, .internal, "upsert failed"),
        };
        // The dense row is in: the point counts as written whatever follows,
        // so the index is invalidated for it.
        written += 1;
        // An upsert replaces the whole point: one sent without its sparse
        // vector no longer has one. Validated above, so only memory can fail.
        if (coll.sparse) |*sp| {
            if (sparse_opt != null) {
                sp.set(off, ctx.workspace.sparse_indices[0..sparse_n], ctx.workspace.sparse_values[0..sparse_n]) catch |e| return switch (e) {
                    error.OutOfMemory => err(req, .resource_exhausted, "out of memory indexing a sparse vector"),
                    error.DuplicateIndex, error.LengthMismatch, error.NonFinite => unreachable,
                };
            } else sp.clear(off);
        } else std.debug.assert(sparse_opt == null);
    }

    // §2: "**`wait` on upsert.** `--wait-on-upsert` sets `wait: true`. Honour
    // it as 'visible to subsequent reads', not as 'fsynced'." Writes land in
    // the arena synchronously here, so they are already visible; the flag
    // changes only which status we report.
    const status: msg.UpdateStatus = if (up.wait) .completed else .acknowledged;
    return writeOperationResponse(req, out, coll, status);
}

/// Why `sparse.Space.set` would refuse these pairs, or null: a value that is
/// not finite, an index twice. Sorts the pairs by index in place, which
/// `set` does to its own copy anyway.
fn sparseRefusal(indices: []u32, values: []f32) ?[]const u8 {
    std.debug.assert(indices.len == values.len);
    for (values) |v| if (!std.math.isFinite(v)) return "sparse vector contains a NaN or infinite value";
    const Pairs = struct {
        idx: []u32,
        val: []f32,
        pub fn lessThan(self: @This(), a: usize, b: usize) bool {
            return self.idx[a] < self.idx[b];
        }
        pub fn swap(self: @This(), a: usize, b: usize) void {
            std.mem.swap(u32, &self.idx[a], &self.idx[b]);
            std.mem.swap(f32, &self.val[a], &self.val[b]);
        }
    };
    std.sort.pdqContext(0, indices.len, Pairs{ .idx = indices, .val = values });
    for (1..indices.len) |i| if (indices[i] == indices[i - 1]) return "sparse vector has a duplicate index";
    return null;
}

/// `PointsOperationResponse`, with the collection's next operation id.
fn writeOperationResponse(req: *const server.Request, out: *server.ResponseBuf, coll: *core.Collection, status: msg.UpdateStatus) server.Completion {
    var w = wire.Writer.init(out.available());
    const resp = msg.PointsOperationResponse{
        .operation_id = coll.nextOperationId(),
        .status = status,
    };
    resp.encode(&w) catch return err(req, .internal, "response buffer overflow");
    return ok(req, out.commit(w.pos));
}

// =========================================================================
// qdrant.Points/CreateFieldIndex, qdrant.Points/SetPayload
// =========================================================================

/// §2 phase 3: "`/qdrant.Points/CreateFieldIndex` — any payload flag without
/// `--skip-field-indices`." bfb calls it once per `-k` field, before the
/// upload, with `FieldType::Keyword` and `wait: true`, and `unwrap()`s the
/// answer — which is why W12 carried `--skip-field-indices` for as long as
/// this returned UNIMPLEMENTED, and why Qdrant's W12 was a full scan.
///
/// Keyword, integer, float, datetime and text indexes; the rest (`geo`,
/// `bool`, `uuid`) are refused by name. The field name is a JSON path, as
/// Qdrant parses it (`json_path_from_proto`, update_common.rs:723), so a
/// nested path such as `a[].b` indexes the values a condition on it reads.
pub fn createFieldIndex(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const cf = msg.CreateFieldIndexCollection.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(cf.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    var steps: [core.payload.max_path_steps]core.payload.PathStep = undefined;
    _ = core.payload.parsePath(cf.field_name, &steps) catch |e| {
        const f = pathFailure(e, cf.field_name, "a field index path of more than 32 steps");
        return err(req, f.status, f.message);
    };
    // Qdrant's `convert_field_type` (update_common.rs at e58b886f3): an
    // absent type is INVALID_ARGUMENT; an unknown one with params is
    // INVALID_ARGUMENT, and without params asks Qdrant to infer the type
    // from the stored payloads, which is not done here; params of another
    // type than `field_type` are INVALID_ARGUMENT.
    const field_type = cf.field_type orelse
        return err(req, .invalid_argument, "cannot convert field_type");
    const variants = msg.CreateFieldIndexCollection.params_variant_of_type;
    if (field_type >= variants.len) {
        if (cf.params_variant != null) return err(req, .invalid_argument, "field type is missing");
        return err(req, .unimplemented, "field index type inference (an unknown field_type without params)");
    }
    if (cf.params_variant) |v| if (v != variants[@intCast(field_type)])
        return err(req, .invalid_argument, "field_type and field_index_params do not match");
    const kind = core.payload.Kind.fromFieldType(field_type) orelse
        return err(req, .unimplemented, "field index types other than keyword, integer, float, datetime and text");
    const built = if (kind == .text) blk: {
        const opts = switch (textIndexOptions(cf.text_params)) {
            .ok => |o| o,
            .refused => |f| return err(req, f.status, f.message),
        };
        break :blk coll.createPayloadTextIndex(cf.field_name, opts);
    } else coll.createPayloadIndex(cf.field_name, kind.scalar().?);
    built catch |e| return switch (e) {
        core.collection.Error.IndexKindMismatch => err(req, .invalid_argument, "field is already indexed as another type"),
        core.collection.Error.OutOfMemory => err(req, .resource_exhausted, "out of memory building the payload index"),
        else => err(req, .internal, "payload index build failed"),
    };

    // Built synchronously, so it is complete whether or not `wait` was
    // asked; the status reports `wait` as upsert's does, which is what
    // Qdrant answers (Acknowledged without it).
    return writeOperationResponse(req, out, coll, if (cf.wait) .completed else .acknowledged);
}

/// `textIndexOptions`'s answer: the options to build, or the refusal.
const TextIndexParse = reply_mod.Refusable(text_mod.tokenizer.Options);

fn unsupportedText(why: []const u8) TextIndexParse {
    return .{ .refused = .{ .status = .unimplemented, .message = why } };
}

/// The text index decisions.md (2026-10-07, 2026-12-12) puts in scope, from
/// Qdrant's `TextIndexParams`: the `word` tokenizer, `lowercase`, English
/// stopwords and the English Snowball stemmer, scored with BM25 or, without
/// `scoring`, serving full-text filters only. No params is Qdrant's default
/// index (`word`, lowercase). `phrase_matching` is kept: without it a
/// `phrase` filter on the field matches nothing, as in Qdrant, whose
/// `scoring` does not turn it on. Everything else that would change what the
/// index computes is refused by name; placement (`on_disk`, `memory`,
/// `enable_hnsw`) changes neither a score nor a match and is accepted.
fn textIndexOptions(params: ?msg.TextIndexParams) TextIndexParse {
    const p = params orelse return .{ .ok = .{ .scoring = false } };
    switch (p.tokenizer) {
        .word => {},
        .unknown => return .{ .refused = .{ .status = .invalid_argument, .message = "unknown tokenizer type" } },
        else => return unsupportedText("text index tokenizers other than `word`"),
    }
    if (p.scoring) |s| if (s != .bm25) return unsupportedText("text index scoring other than BM25");
    if (p.token_len_bounds) return unsupportedText("text index `min_token_len` and `max_token_len`");
    if (p.ascii_folding orelse false) return unsupportedText("text index `ascii_folding`");
    if (p.custom_stopwords) return unsupportedText("custom text index stopwords");
    var english_stopwords = false;
    for (p.stopwordLanguages()) |lang| {
        if (!std.mem.eql(u8, lang, "english")) return unsupportedText("text index stopwords other than `english`");
        english_stopwords = true;
    }
    var english_stemmer = false;
    if (p.snowball_language) |lang| {
        if (!std.mem.eql(u8, lang, "english")) return unsupportedText("text index stemmers other than Snowball `english`");
        english_stemmer = true;
    }
    return .{ .ok = .{
        .lowercase = p.lowercase orelse true,
        .english_stopwords = english_stopwords,
        .english_stemmer = english_stemmer,
        .scoring = p.scoring != null,
        .phrase_matching = p.phrase_matching orelse false,
    } };
}

/// `/qdrant.Points/Delete` by a list of ids. A deleted point leaves search at
/// once, and a text index's BM25 statistics with it (`Collection.delete`).
/// An id the collection does not hold is not an error, as in Qdrant.
pub fn deletePoints(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const dp = msg.DeletePoints.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(dp.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    if (dp.filter_raw != null) return err(req, .unimplemented, "Delete selected by filter (only by id list)");
    if (dp.ids_raw == null) return err(req, .invalid_argument, "points selector is required");

    var it = dp.idIterator();
    // As an upsert does: a delete that makes a vacuum due must take the
    // collection out of `.ready`, or the poll that would start the rebuild
    // (`ensureIndexBuilding`) never does (`core.collection.vacuumDue`).
    var deleted: usize = 0;
    defer if (deleted > 0) core.collection.invalidateIndex(coll);
    while (it.next() catch |e| return decodeErr(req, e)) |pid| {
        const external = toExternalId(pid) orelse
            return err(req, .invalid_argument, "malformed point id");
        if (coll.delete(external)) deleted += 1;
    }
    return writeOperationResponse(req, out, coll, if (dp.wait) .completed else .acknowledged);
}

/// §2 phase 2: `/qdrant.Points/SetPayload`, `--set-payload`. Merges the
/// given keys over each selected point's payload; other keys survive
/// (Qdrant's `set_payload`, as opposed to `overwrite_payload`).
pub fn setPayload(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const sp = msg.SetPayloadPoints.decode(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(sp.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    if (sp.filter_raw != null) return err(req, .unimplemented, "SetPayload selected by filter (only by id list)");
    if (sp.ids_raw == null) return err(req, .invalid_argument, "points_selector is required");

    // Qdrant's `set_payload` (lib/shard/src/update/payload.rs at e58b886f3)
    // applies the ids in chunks of `PAYLOAD_OP_BATCH_SIZE` = 32, and after a
    // chunk answers `No point with id ... found` (NOT_FOUND) if any of its
    // ids was missing: the chunk's existing points keep the new payload, and
    // later chunks are not applied. Same here.
    const chunk = 32;
    var missing = false;
    var i: usize = 0;
    var it = sp.idIterator();
    while (it.next() catch |e| return decodeErr(req, e)) |pid| : (i += 1) {
        const external = toExternalId(pid) orelse
            return err(req, .invalid_argument, "malformed point id");
        const found = coll.setPayload(external, sp.payload_raw orelse &.{}, msg.SetPayloadPoints.payload_field) catch |e| return switch (e) {
            core.collection.Error.PayloadRejected => err(req, .invalid_argument, "payload rejected: malformed map entries, or over 16 MiB for one point"),
            else => err(req, .internal, "set payload failed"),
        };
        if (!found) missing = true;
        if (missing and i % chunk == chunk - 1) return err(req, .not_found, "point not found");
    }
    if (missing) return err(req, .not_found, "point not found");
    return writeOperationResponse(req, out, coll, if (sp.wait) .completed else .acknowledged);
}

/// `ExternalId` -> wire `PointId`.
///
/// UUIDs are stored as a `u128` and go back on the wire as their canonical
/// 36-character text, so `scratch` must outlive the encode. Callers pass a
/// buffer that lives to the end of the response.
pub fn toPointId(id: core.ExternalId, scratch: *[36]u8) msg.PointId {
    return switch (id) {
        .num => |v| .{ .num = v },
        .uuid => {
            id.formatUuid(scratch);
            return .{ .uuid = scratch };
        },
    };
}

pub fn toExternalId(id: msg.PointId) ?core.ExternalId {
    return switch (id) {
        .num => |v| core.ExternalId{ .num = v },
        .uuid => |s| parseUuidLenient(s),
    };
}

/// Every textual UUID form Qdrant's `PointId` accepts (it goes through Rust's
/// `Uuid::parse_str`): the canonical hyphenated form, the 32-hex "simple"
/// form, and either of those wrapped as `urn:uuid:...` or `{...}`. Only the
/// canonical form is stored or answered; the rest are rewritten to it here so
/// `ids.parseUuid` stays the single strict parser.
fn parseUuidLenient(text: []const u8) ?core.ExternalId {
    var s = text;
    if (std.ascii.startsWithIgnoreCase(s, "urn:uuid:")) {
        s = s["urn:uuid:".len..];
    } else if (s.len >= 2 and s[0] == '{' and s[s.len - 1] == '}') {
        s = s[1 .. s.len - 1];
    }
    if (s.len == 36) return core.ids.ExternalId.parseUuid(s);
    if (s.len != 32) return null;
    var canon: [36]u8 = undefined;
    var i: usize = 0;
    for (s, 0..) |ch, k| {
        if (k == 8 or k == 12 or k == 16 or k == 20) {
            canon[i] = '-';
            i += 1;
        }
        canon[i] = ch;
        i += 1;
    }
    return core.ids.ExternalId.parseUuid(&canon);
}

test "point ids: every UUID spelling Qdrant accepts maps to the same id" {
    const canon = core.ids.ExternalId.parseUuid("550e8400-e29b-41d4-a716-446655440000").?;
    const forms = [_][]const u8{
        "550e8400-e29b-41d4-a716-446655440000",
        "550E8400-E29B-41D4-A716-446655440000",
        "550e8400e29b41d4a716446655440000",
        "urn:uuid:550e8400-e29b-41d4-a716-446655440000",
        "URN:UUID:550e8400e29b41d4a716446655440000",
        "{550e8400-e29b-41d4-a716-446655440000}",
        "{550e8400e29b41d4a716446655440000}",
    };
    for (forms) |f| {
        const got = toExternalId(.{ .uuid = f }) orelse return error.TestUnexpectedResult;
        try std.testing.expect(canon.eql(got));
    }
    // Still strict about everything else: wrong length, wrong hyphen
    // positions, non-hex, a brace with no partner.
    const bad = [_][]const u8{
        "",
        "550e8400-e29b-41d4-a716-44665544000",
        "550e8400e29b41d4a71644665544000",
        "550e8400e29b41d4a716446655440000zz",
        "550e8400-e29b41d4-a716-446655440000",
        "550e8400e29b41d4a71644665544000g",
        "{550e8400-e29b-41d4-a716-446655440000",
        "urn:uuid:",
    };
    for (bad) |b| try std.testing.expect(toExternalId(.{ .uuid = b }) == null);
}

/// True when every component is a number the kernels and heaps can order.
///
/// One pass, but a cheap one: the same cache lines are about to be read again
/// by the preprocessing or the copy into the arena, so it is a bounds check
/// rather than a second sweep of memory.
pub fn allFinite(v: []const f32) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}

test "allFinite refuses NaN and both infinities, accepts zero and the extremes" {
    try std.testing.expect(allFinite(&.{}));
    try std.testing.expect(allFinite(&.{ 0, -0.0, 1.5, std.math.floatMax(f32), -std.math.floatMax(f32) }));
    try std.testing.expect(!allFinite(&.{ 1, std.math.nan(f32) }));
    try std.testing.expect(!allFinite(&.{ std.math.inf(f32), 1 }));
    try std.testing.expect(!allFinite(&.{ 1, -std.math.inf(f32), 1 }));
}

test "textIndexOptions builds the word/BM25 index and names each refusal with its status" {
    const bm25: msg.TextIndexParams = .{ .tokenizer = .word, .scoring = .bm25 };
    try testing.expectEqual(text_mod.tokenizer.Options{}, textIndexOptions(bm25).ok);
    // Without `scoring`, or without params: a filter-only index.
    try testing.expectEqual(text_mod.tokenizer.Options{ .scoring = false }, textIndexOptions(null).ok);
    try testing.expectEqual(text_mod.tokenizer.Options{ .scoring = false }, textIndexOptions(.{ .tokenizer = .word }).ok);
    // `phrase_matching` is kept, and `scoring` does not imply it.
    try testing.expectEqual(text_mod.tokenizer.Options{ .phrase_matching = true }, textIndexOptions(.{ .tokenizer = .word, .scoring = .bm25, .phrase_matching = true }).ok);
    const Case = struct { p: ?msg.TextIndexParams, status: Status, why: []const u8 };
    for ([_]Case{
        .{ .p = .{ .tokenizer = .unknown, .scoring = .bm25 }, .status = .invalid_argument, .why = "unknown tokenizer type" },
        .{ .p = .{ .tokenizer = .whitespace, .scoring = .bm25 }, .status = .unimplemented, .why = "text index tokenizers other than `word`" },
        .{ .p = .{ .tokenizer = .word, .scoring = @fromBackingInt(@intCast(1)) }, .status = .unimplemented, .why = "text index scoring other than BM25" },
    }) |c| {
        const f = textIndexOptions(c.p).refused;
        try testing.expectEqual(c.status, f.status);
        try testing.expectEqualStrings(c.why, f.message);
    }
}
