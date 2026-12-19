//! The point-writing RPCs: Upsert, Delete, SetPayload and CreateFieldIndex
//! (with the text index options), and the point id conversions every RPC
//! shares. Split out of `handlers.zig`.

const predicate = @import("predicate.zig");
const columns = @import("../core/columns.zig");
const selector = @import("vector_selector.zig");
const vector_input = @import("vector_input.zig");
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

/// One batch owns the collection writer lock until it commits or aborts.
/// New dense rows go straight into the unpublished tail (§6.2).
pub fn upsert(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf, vectors_only: bool) server.Completion {
    var r = wire.Reader.init(body);
    const up = msg.UpsertPoints.decode(&r) catch |e| return decodeErr(req, e);

    const held = ctx.engine.acquire(up.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    if (up.point_count == 0) return err(req, .invalid_argument, "Empty update request");
    var one: [1]core.Collection.PreparedPoint = undefined;
    const points = if (up.point_count == 1) &one else ctx.engine.alloc.alloc(core.Collection.PreparedPoint, up.point_count) catch
        return err(req, .resource_exhausted, "out of memory preparing upsert");
    defer if (up.point_count > 1) ctx.engine.alloc.free(points);

    const op = operation: {
        var batch = coll.beginWrite(points);
        defer batch.end();
        var condition = if (up.update_filter) |raw| msg.decodeFilter(raw) catch |e| return decodeErr(req, e) else null;
        if (condition) |*f| if (f.needsBinding()) coll.payload.bindIndexes(f);
        var it = up.pointIterator();
        it.vectors_only = vectors_only;
        while (it.next() catch |e| return decodeErr(req, e)) |pt| {
            const external = toExternalId(pt.id) orelse
                return err(req, .invalid_argument, "malformed point id");

            var input: vector_input.Input = .{};
            if (input.parse(req, coll, pt)) |failure| return failure;
            if (vectors_only and input.changed.empty()) return err(req, .invalid_argument, "must specify vectors to update for point");
            const action = writeAction(coll, external, up.mode, if (condition) |*f| f else null, if (vectors_only) input.changed else null) orelse return err(req, .not_found, "point not found");
            if (input.stage(ctx, req, &batch, pt, external, action)) |failure| return failure;
        }
        batch.commit() catch |e| return vector_input.writeFailure(req, e);
        break :operation coll.operation_id;
    };

    core.collection.invalidateIndex(coll);
    if (coll.index_state.load(.acquire) == .ready) ctx.engine.ensureTailDraining(coll);

    // §2: "**`wait` on upsert.** `--wait-on-upsert` sets `wait: true`. Honour
    // it as 'visible to subsequent reads', not as 'fsynced'." Writes land in
    // the arena synchronously here, so they are already visible; the flag
    // changes only which status we report.
    return writeOperationResponse(req, out, op, up.options);
}

fn writeAction(coll: *core.Collection, id: core.ExternalId, mode: msg.UpsertPoints.Mode, condition: ?*const core.payload.Filter, patch: ?columns.Mask) ?vector_input.Action {
    if (patch == null and mode == .upsert and condition == null) return .replace;
    const off = coll.liveOffset(id) orelse {
        if (patch != null) return null;
        return if (mode == .update_only) .validate_only else .replace;
    };
    if (mode == .insert_only) return .validate_only;
    if (condition) |f| if (!predicate.matchesPoint(coll, f, off)) return .validate_only;
    return if (patch) |mask| .{ .patch = mask } else .replace;
}

/// Expiration changes the acknowledgement, never rolls back a published operation.
fn writeOperationResponse(req: *const server.Request, out: *server.ResponseBuf, op: u64, options: msg.WriteOptions) server.Completion {
    const status: msg.UpdateStatus = if (!options.wait) .acknowledged else if (reply_mod.expired(req, options.timeout)) .wait_timeout else .completed;
    var w = wire.Writer.init(out.available());
    const resp = msg.PointsOperationResponse{
        .operation_id = op,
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
/// Keyword, integer, float, datetime, boolean, UUID and text indexes.
/// The field name is a JSON path, as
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
        return err(req, .unimplemented, "field index types other than keyword, integer, float, datetime, text, boolean and UUID");
    const built = if (kind == .text) blk: {
        const opts = switch (textIndexOptions(cf.text_params)) {
            .ok => |o| o,
            .refused => |f| return err(req, f.status, f.message),
        };
        break :blk coll.createPayloadTextIndex(cf.field_name, opts);
    } else coll.createPayloadIndexWithMode(cf.field_name, kind.scalar().?, cf.integer_mode);
    built catch |e| return switch (e) {
        core.collection.Error.OutOfMemory => err(req, .resource_exhausted, "out of memory building the payload index"),
        else => err(req, .internal, "payload index build failed"),
    };

    return writeOperationResponse(req, out, coll.nextOperationId(), cf.options);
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

const Patch = @import("../core/payload_merge.zig").Patch;
const Mutation = union(enum) { delete, merge: Patch, remove_vectors: columns.Mask };

fn applyPatch(req: *const server.Request, coll: *core.Collection, offsets: []const u32, patch: Patch) ?server.Completion {
    coll.payload.mergeBatch(coll.alloc, offsets, patch) catch |e| return switch (e) {
        error.PayloadTooLarge, error.InvalidPayload => err(req, .invalid_argument, "payload rejected: malformed or over 16 MiB"),
        else => err(req, .resource_exhausted, "payload update failed"),
    };
    return null;
}

fn mutateFiltered(req: *const server.Request, out: *server.ResponseBuf, coll: *core.Collection, raw: []const u8, mutation: Mutation, options: msg.WriteOptions) server.Completion {
    var filter = msg.decodeFilter(raw) catch |e| return decodeErr(req, e);
    var removed = false;
    defer if (removed) core.collection.invalidateIndex(coll);
    const op = operation: {
        coll.write_lock.lock();
        defer coll.write_lock.unlock();
        if (filter.needsBinding()) coll.payload.bindIndexes(&filter);
        var offsets: std.ArrayList(u32) = .empty;
        defer offsets.deinit(coll.alloc);
        for (0..coll.id_space.count()) |i| {
            const off: u32 = @intCast(i);
            if (coll.deleted.isSet(off) or !predicate.matchesPoint(coll, &filter, off)) continue;
            switch (mutation) {
                .delete => removed = coll.deleteLocked(coll.id_space.external(off)) or removed,
                .remove_vectors => |mask| coll.removeVectorsLocked(off, mask),
                .merge => offsets.append(coll.alloc, off) catch return err(req, .resource_exhausted, "selector allocation failed"),
            }
        }
        if (mutation == .merge) {
            if (applyPatch(req, coll, offsets.items, mutation.merge)) |failure| return failure;
        }
        coll.operation_id += 1;
        for (offsets.items) |off| coll.markChanged(off);
        break :operation coll.operation_id;
    };
    return writeOperationResponse(req, out, op, options);
}

fn validateIds(req: *const server.Request, ids: msg.PointsSelector.IdIterator) ?server.Completion {
    var it = ids;
    while (it.next() catch |e| return decodeErr(req, e)) |pid| {
        if (toExternalId(pid) == null) return err(req, .invalid_argument, "malformed point id");
    }
    return null;
}

/// `/qdrant.Points/Delete` by a list of ids. A deleted point leaves search at
/// once, and a text index's BM25 statistics with it (`Collection.delete`).
/// An id the collection does not hold is not an error, as in Qdrant.
pub fn deletePoints(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf, vectors_only: bool) server.Completion {
    var r = wire.Reader.init(body);
    const dp = msg.DeletePoints.decodeWrite(&r, vectors_only) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(dp.collection_name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    const mutation: Mutation = if (vectors_only) blk: {
        const names = dp.vectors_raw orelse return err(req, .invalid_argument, "missing vector names");
        const selected = selector.resolve(coll, .{ .include = names }) orelse return err(req, .invalid_argument, "unknown vector name");
        if (selected.mask.empty()) return err(req, .invalid_argument, "empty vector names");
        break :blk .{ .remove_vectors = selected.mask };
    } else .delete;
    return mutateSelected(req, out, coll, dp.selector, mutation, dp.options);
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

    var path: [core.payload.max_path_steps + 1]core.payload.PathStep = undefined;
    var patch: Patch = .{ .entries = sp.payload_raw orelse &.{}, .field = msg.SetPayloadPoints.payload_field };
    if (sp.key) |key| {
        const parsed = core.payload.parsePath(key, path[1..]) catch return err(req, .invalid_argument, "invalid payload key");
        path[0] = .{ .key = parsed.first };
        patch.steps = path[0 .. parsed.steps + 1];
    }
    return mutateSelected(req, out, coll, sp.selector, .{ .merge = patch }, sp.options);
}

fn mutateSelected(req: *const server.Request, out: *server.ResponseBuf, coll: *core.Collection, selection: ?msg.PointsSelector, mutation: Mutation, options: msg.WriteOptions) server.Completion {
    const selected = selection orelse return err(req, .invalid_argument, "points selector is required");
    if (selected == .filter) return mutateFiltered(req, out, coll, selected.filter, mutation, options);
    var it = selected.idIterator();
    if (validateIds(req, it)) |failure| return failure;
    var removed = false;
    defer if (removed) core.collection.invalidateIndex(coll);
    coll.write_lock.lock();
    defer coll.write_lock.unlock();
    if (mutation == .delete) {
        while (it.next() catch |e| return decodeErr(req, e)) |pid| {
            removed = coll.deleteLocked(toExternalId(pid).?) or removed;
        }
        coll.operation_id += 1;
        return writeOperationResponse(req, out, coll.operation_id, options);
    }

    // SetPayload and DeleteVectors apply the existing IDs in the first
    // chunk containing a missing ID, then stop and return NOT_FOUND.
    // Count input IDs before deduplication to preserve chunk boundaries.
    const chunk = 32;
    var offsets: std.ArrayList(u32) = .empty;
    defer offsets.deinit(coll.alloc);
    var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer seen.deinit(coll.alloc);
    var missing = false;
    var i: usize = 0;
    while (it.next() catch |e| return decodeErr(req, e)) |pid| : (i += 1) {
        if (coll.liveOffset(toExternalId(pid).?)) |off| {
            const entry = seen.getOrPut(coll.alloc, off) catch return err(req, .resource_exhausted, "selection allocation failed");
            if (!entry.found_existing) offsets.append(coll.alloc, off) catch return err(req, .resource_exhausted, "selection allocation failed");
        } else missing = true;
        if (missing and i % chunk == chunk - 1) break;
    }
    switch (mutation) {
        .merge => |patch| if (applyPatch(req, coll, offsets.items, patch)) |failure| return failure,
        .remove_vectors => |mask| for (offsets.items) |off| coll.removeVectorsLocked(off, mask),
        .delete => unreachable,
    }
    coll.operation_id += 1;
    if (mutation == .merge) for (offsets.items) |off| coll.markChanged(off);
    if (missing) return err(req, .not_found, "point not found");
    return writeOperationResponse(req, out, coll.operation_id, options);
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
        .uuid => |s| core.ids.parseUuidLenient(s),
    };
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

pub const allFinite = vector_input.allFinite;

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
