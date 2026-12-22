//! §3's collection lifecycle: create, delete, exists, status, info.
//!
//! Split out of `handlers.zig`: it touches no search path at all (no graph,
//! no scratch, no quantized store at query time). A create's wire decoding
//! is `msg.CreateCollection.decode` (its quantization config
//! `msg.decodeQuantizationConfig`); what is left here is what the values
//! mean for this server.

const std = @import("std");
const core = @import("../core/core.zig");
const msg = @import("../proto/messages.zig");
const wire = @import("../wire.zig");
const server = @import("../net/server.zig");
const storage = core.storage;
const dist = @import("../dist/dist.zig");
const reply = @import("reply.zig");

const Context = @import("engine.zig").Context;
const err = reply.err;
const ok = reply.ok;
const notFound = reply.notFound;
const decodeErr = reply.decodeErr;

/// Why Qdrant would refuse `name` on `CreateCollection`, or null.
/// Qdrant's rules (`common::validation::validate_collection_name` and
/// `length(min = 1, max = 255)` in `lib/api/build.rs`): 1 to 255 bytes, none
/// of `< > : " / \ | ? * NUL 0x1F`, and not a dot segment. The name is a
/// file name under `--data-dir` here as it is a directory name there, so
/// `../x` would otherwise create and later delete a file outside it.
pub fn collectionNameError(name: []const u8) ?[]const u8 {
    // An empty name would create a collection no request can address.
    if (name.len == 0) return "collection_name must not be empty";
    if (name.len > 255) return "collection_name must be at most 255 bytes long";
    return componentError("collection name", name);
}

/// Qdrant's `validate_vector_name`: a collection name's rules at 200 bytes,
/// and the empty name is the unnamed vector.
pub fn vectorNameError(name: []const u8) ?[]const u8 {
    if (name.len > 200) return "vector name must be at most 200 bytes long";
    return componentError("vector name", name);
}

fn componentError(comptime kind: []const u8, name: []const u8) ?[]const u8 {
    const invalid = "<>:\"/\\|?*\x00\x1f";
    inline for (invalid) |c| {
        if (std.mem.indexOfScalar(u8, name, c) != null) {
            return kind ++ " cannot contain \"" ++ (if (c == 0) "\\0" else if (c == 0x1f) "\\u{1f}" else &[_]u8{c}) ++ "\" char";
        }
    }
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) {
        return kind ++ " cannot be a dot segment, it is used as a directory name on disk";
    }
    return null;
}

test "vector names are refused as Qdrant refuses them" {
    for ([_][]const u8{ "", "image", "v1.2", "..dots", &@as([200]u8, @splat('v')) }) |ok_name| try std.testing.expect(vectorNameError(ok_name) == null);
    for ([_][]const u8{ "..", "a/b", "a\x00b", &@as([201]u8, @splat('v')) }) |bad| try std.testing.expect(vectorNameError(bad) != null);
    try std.testing.expectEqualStrings("vector name cannot contain \"/\" char", vectorNameError("a/b").?);
}

/// A mapped arena is the file `<name>.vectors.bin` (`Collection.arenaPath`),
/// so a name Qdrant takes can still be too long for a file name. Said so,
/// rather than failing the open and blaming `--data-dir`.
pub fn arenaNameError(name: []const u8) ?[]const u8 {
    if (name.len + ".vectors.bin".len > std.Io.Dir.max_name_bytes) {
        return "collection_name is too long for a cached or cold placement: its arena file <name>.vectors.bin must fit in 255 bytes";
    }
    return null;
}

test "collection names are refused as Qdrant refuses them" {
    try std.testing.expectEqual(@as(?[]const u8, null), collectionNameError("bench_1.v2"));
    try std.testing.expectEqual(@as(?[]const u8, null), collectionNameError(&@as([255]u8, @splat('a'))));
    try std.testing.expectEqualStrings("collection_name must not be empty", collectionNameError("").?);
    try std.testing.expectEqualStrings("collection_name must be at most 255 bytes long", collectionNameError(&@as([256]u8, @splat('a'))).?);
    try std.testing.expectEqualStrings("collection name cannot contain \"/\" char", collectionNameError("../x").?);
    try std.testing.expectEqualStrings("collection name cannot contain \"\\0\" char", collectionNameError("a\x00").?);
    try std.testing.expectEqualStrings("collection name cannot contain \"*\" char", collectionNameError("no*path").?);
    for ([_][]const u8{ ".", "..", "?", "a\\b", "a\x1f" }) |bad| try std.testing.expect(collectionNameError(bad) != null);
    try std.testing.expectEqual(@as(?[]const u8, null), arenaNameError(&@as([243]u8, @splat('a'))));
    try std.testing.expect(arenaNameError(&@as([244]u8, @splat('a'))) != null);
}

pub fn createCollection(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const cc = msg.CreateCollection.decode(&r) catch |e| return decodeErr(req, e);
    const name = cc.name;
    if (createNamesError(&cc)) |m| return err(req, .invalid_argument, m);
    // A vectorless collection needs only the internal offset and payload
    // stores. Its placeholder row is never exposed or searched.
    const p = cc.vectorParams() orelse msg.VectorParams{ .size = 1, .distance = 3, .hnsw_m = 0 };
    if (p.size == 0) return err(req, .invalid_argument, "vector size must be non-zero");
    if (p.size > ctx.engine.max_dim) {
        return err(req, .invalid_argument, "vector size exceeds this server's --max-dim");
    }
    // SAFETY: resolvePlacement initializes it before returning success.
    var placement: storage.Placement = undefined;
    if (resolvePlacement(ctx, req, name, p, &placement)) |failure| return failure;
    const metric = dist.Metric.fromProto(p.distance) orelse
        return err(req, .invalid_argument, "unknown or unset distance metric");

    // §5.4's working-set argument, as a storage type rather than a codebook.
    // The semantics are Qdrant's and were read from their source rather than
    // inferred; `dist/datatype.zig` carries the table and the two places it
    // surprises, both of which are about uint8.
    const datatype = dist.Datatype.fromProto(p.datatype) orelse
        return err(req, .invalid_argument, "unknown vector datatype");
    if (datatype != .float32 and p.size > core.collection.max_converted_dim) {
        return err(req, .invalid_argument, "float16 and uint8 storage are limited to 16384 dimensions on this server");
    }

    // Creating over an existing name is ALREADY_EXISTS, as it is for Qdrant
    // (`Checker::validate_collection_not_exists` -> `StorageError::
    // AlreadyExists` -> `tonic::Code::AlreadyExists`, VERIFIED in
    // `lib/storage/src/content_manager/collections_ops.rs` and
    // `conversions.rs`). An earlier version silently dropped and recreated,
    // which is a *different* answer to the same request: bfb's setup issues
    // Delete then Create and `--create-if-missing` checks `CollectionExists`
    // first, so neither path ever sees this status, but a client that
    // creates twice would have had its first collection's data thrown away
    // with a `result: true`.
    //
    // Checked early so a request that would fail anyway does not pay for
    // the validation below, but *decided* by `createOrFind` under the
    // registry lock: two concurrent creates both passed this check, and the
    // loser was handed the winner's collection and wrote its own
    // quantization settings over it.
    if (ctx.engine.find(name) != null) {
        return err(req, .already_exists, "collection already exists");
    }

    // §6.7: the quantization mode arrives with the collection.
    const qspec: msg.QuantSpec = if (p.quantization_raw) |raw|
        msg.decodeQuantizationConfig(raw) catch |e| return decodeErr(req, e)
    else
        .{};
    var cfg = configFrom(ctx, &cc, p, .{ .metric = metric, .datatype = datatype, .placement = placement, .quant = qspec });
    if (p.multivector_comparator) |comparator| if (comparator != 0)
        return err(req, .invalid_argument, "unknown multivector comparator; expected MaxSim");
    if (validateConfig(req, &cfg, .{ .quant = qspec, .graph_memory = p.hnsw_memory })) |failure| return failure;
    var metadata: std.ArrayList(u8) = .empty;
    defer metadata.deinit(ctx.engine.alloc);
    const entry_count = if (cc.has_metadata) readMetadata(ctx.engine.alloc, body, &metadata) catch |e| return switch (e) {
        error.OutOfMemory => err(req, .resource_exhausted, "out of memory storing collection metadata"),
        else => decodeErr(req, e),
    } else 0;
    // Budget all names and metadata for Collections/Get. Each extra map
    // entry needs at most 32 bytes beyond its name for framing and params.
    var names_len = cc.dense_name.len + if (cc.sparse_name) |sn| sn.len else 0;
    for (cc.extra[0..cc.extra_len]) |spec| {
        if (spec.kind == .dense and spec.kind.dense.dim > ctx.engine.max_dim) return err(req, .invalid_argument, "vector size exceeds --max-dim");
        names_len += spec.name.len + 32;
    }
    const budget = @min(out.available().len, (1 << 21) - 1);
    if (metadata.items.len + entry_count + names_len + 1024 > budget)
        return err(req, .resource_exhausted, "collection config exceeds the response budget");

    cfg.metadata = metadata.items;
    return publishCollection(ctx, req, out, name, cfg, qspec);
}

/// Why a name in `cc`, the collection's or one of its vectors', is refused.
fn createNamesError(cc: *const msg.CreateCollection) ?[]const u8 {
    if (collectionNameError(cc.name)) |m| return m;
    for ([_][]const u8{ cc.dense_name, cc.sparse_name orelse "" }) |n| {
        if (vectorNameError(n)) |m| return m;
    }
    if (cc.sparse_name) |n| if (n.len == 0) return "sparse vector name cannot be empty";
    for (cc.extra[0..cc.extra_len]) |spec| if (vectorNameError(spec.name)) |m| return m;
    return null;
}

/// The config `cc` asks for, `p` its dense vector's params and `as` what the
/// request's enums resolved to. It borrows `cc`'s names and lists.
fn configFrom(ctx: *const Context, cc: *const msg.CreateCollection, p: msg.VectorParams, as: struct {
    metric: dist.Metric,
    datatype: dist.Datatype,
    placement: storage.Placement,
    quant: msg.QuantSpec,
}) core.Config {
    // Where the codes live, by Qdrant's rule (`quantized.codesPlacement`):
    // beside a cold arena they are cold unless asked otherwise.
    const codes_placement = core.quantized.codesPlacement(as.quant.memory, as.quant.always_ram, as.placement);
    return .{
        .extra = cc.extra[0..cc.extra_len],
        .dim = @intCast(p.size),
        .has_dense = cc.params != null,
        .metric = as.metric,
        .datatype = as.datatype,
        .capacity = ctx.engine.default_capacity,
        .huge_pages = ctx.engine.huge_pages,
        .placement = as.placement,
        // The graph's links, under the same three placements as the arena
        // and Qdrant's `GraphLinksResidency`: `Cold` maps them unpopulated,
        // `Cached` populated, `Pinned` on the heap (`collection.mapGraph`).
        // Unstated is pinned, the engine's default, whatever the vectors'
        // placement.
        .graph_placement = storage.Placement.resolve(p.hnsw_memory, p.hnsw_on_disk) orelse .pinned,
        .codes_placement = codes_placement,
        .quant_on_vector = p.quantization_on_vector,
        .dir = ctx.engine.data_dir,
        // Saturated, so that `validateConfig` refuses what does not fit.
        .hnsw_m = if (p.hnsw_m) |m| std.math.lossyCast(usize, m) else 16,
        .deleted_threshold = cc.deleted_threshold,
        .vacuum_min_vector_number = @intCast(@min(cc.vacuum_min_vector_number, @as(u64, std.math.maxInt(usize)))),
        .hnsw_ef_construct = if (p.hnsw_ef_construct) |e| std.math.lossyCast(usize, e) else 100,
        .hnsw_payload_m = if (p.hnsw_payload_m) |m| std.math.lossyCast(usize, m) else null,
        .rescoring = cc.rescoring,
        .limits = cc.strict.limits,
        .strict_enabled = cc.strict.enabled,
        .max_query_limit = cc.strict.max_query_limit,
        .dense_name = cc.dense_name,
        .dense_map = cc.dense_map,
        .sparse_datatype = cc.sparse_datatype,
        .sparse_name = cc.sparse_name,
        .sparse_modifier = if (cc.sparse_idf) .idf else .none,
        .multivector = p.multivector_comparator != null,
        // Absent means Qdrant's default; a u64 on the wire, saturated rather
        // than trapped on a 32-bit host.
        .hnsw_full_scan_threshold_kb = if (p.hnsw_full_scan_threshold) |t|
            @intCast(@min(t, @as(u64, std.math.maxInt(usize))))
        else
            core.collection.default_full_scan_threshold_kb,
    };
}

/// Collection metadata uses the same map<string, Value> encoding as a
/// point's payload. Keep only the entries, even if other fields separate
/// them, and return how many there are.
fn readMetadata(alloc: std.mem.Allocator, body: []const u8, metadata: *std.ArrayList(u8)) !usize {
    var count: usize = 0;
    var entries = core.payload.WireEntries.init(body, msg.CreateCollection.metadata_field);
    while (try entries.next()) |entry| {
        try msg.validateEntry(entry);
        try core.payload.frameInto(metadata, alloc, entry);
        count += 1;
    }
    return count;
}

fn resolvePlacement(ctx: *Context, req: *const server.Request, name: []const u8, p: msg.VectorParams, result: *storage.Placement) ?server.Completion {
    // §5.5's residency, as Qdrant's `VectorParams.memory` (with the deprecated
    // `on_disk` still honoured behind it). This used to be a flat refusal
    // naming §1, which conflated two different things: §1's non-goal is
    // *disk-resident (larger-than-RAM) operation*, an engine that keeps working
    // when the data does not fit. Choosing where bytes that do fit are held is
    // not that, it is §5.5's subject, and refusing it meant a Qdrant run
    // configured the way Qdrant defaults to configure itself had no strawmANN
    // arm to compare against at all.
    //
    // Unstated stays `pinned`, which is *not* Qdrant's default (`Cached`). See
    // `storage.Placement.resolve` for why that divergence is kept rather than
    // fixed, and `README`'s placement section for how it is reported.
    // A `memory` value we do not recognise is refused rather than falling
    // through to the default. Falling through would answer a request for a
    // placement this build has never heard of by quietly serving the one it
    // likes best, and the client would have no way to tell.
    if (p.memory != 0 and storage.Placement.fromProto(p.memory) == null) {
        return err(req, .invalid_argument, "unknown vectors_config.memory value; expected Cold, Cached or Pinned");
    }
    const placement = storage.Placement.resolve(p.memory, p.on_disk) orelse
        ctx.engine.default_placement;
    if (placement.isMapped() and ctx.engine.data_dir == null) {
        return err(req, .failed_precondition, "cached and cold placement need a file to map; start the server with --data-dir <path>");
    }
    if (placement.isMapped()) if (arenaNameError(name)) |m| return err(req, .invalid_argument, m);

    result.* = placement;
    return null;
}

/// What Create and Update both refuse, checked on the config either would
/// store. `sent` is what the config does not keep: the quantization asked
/// for, none when the request leaves it alone, and the graph's `Memory`.
pub fn validateConfig(req: *const server.Request, cfg: *const core.Config, sent: struct { quant: msg.QuantSpec = .{}, graph_memory: i32 = 0 }) ?server.Completion {
    const qspec = sent.quant;
    // Qdrant scores TurboQuant's Manhattan by dequantising and inverse-
    // rotating every candidate; that path is not implemented, and accepting
    // the collection would leave a build that fails on every attempt.
    if (qspec.mode == .turbo and cfg.metric == .manhattan) {
        return err(req, .unimplemented, "quantization_config.turbo with Manhattan distance is not implemented");
    }
    if (qspec.memory != 0 and storage.Placement.fromProto(qspec.memory) == null) {
        return err(req, .invalid_argument, "unknown quantization_config memory value; expected Cold, Cached or Pinned");
    }
    if (qspec.mode != .none and cfg.codes_placement.isMapped() and cfg.dir == null) {
        return err(req, .failed_precondition, "cached or cold quantized codes (quantization_config memory) need a file to map; start the server with --data-dir <path>");
    }

    if (sent.graph_memory != 0 and storage.Placement.fromProto(sent.graph_memory) == null) {
        return err(req, .invalid_argument, "unknown hnsw_config.memory value; expected Cold, Cached or Pinned");
    }
    if (cfg.graph_placement.isMapped() and cfg.dir == null) {
        return err(req, .failed_precondition, "a cached or cold graph (hnsw_config.memory / on_disk) needs a file to map; start the server with --data-dir <path>");
    }

    // MaxSim stores datatype-rounded sub-vectors in a resident arena.
    if (cfg.multivector) {
        if (qspec.mode != .none) return err(req, .unimplemented, "quantization of multivectors");
        if (cfg.placement == .cold) return err(req, .unimplemented, "multivector placement cold: the sub-vectors are always in RAM");
    }

    // §6.5 builds the graph with `M` neighbours per upper level and `2M` on
    // level 0, and sizes the CSR arena from an expected-level distribution that
    // assumes M is comfortably above 1. At M=1 the level multiplier is
    // `1/ln(1) = inf` and every node is assigned the maximum level, blowing the
    // arena; at M=2 the expected upper-level usage exceeds what is allocated.
    // Both are reachable from a client-supplied `hnsw_config`, and the only
    // guard downstream fails the build (`builder.layoutUpperLevels`).
    // 0 builds no main graph, Qdrant's multitenant setting: the payload
    // blocks (`payload_m`) are the only links.
    const m = cfg.hnsw_m;
    if (m != 0 and (m < 4 or m > 512)) {
        return err(req, .invalid_argument, "hnsw_config.m must be 0 or between 4 and 512");
    }
    // `payload_m` 0 builds no block (Qdrant's rule); otherwise the bounds
    // of `m`, for the same arena reason.
    if (cfg.hnsw_payload_m) |pm| {
        if (pm != 0 and (pm < 4 or pm > 512)) {
            return err(req, .invalid_argument, "hnsw_config.payload_m must be 0 or between 4 and 512");
        }
    }
    if (cfg.hnsw_ef_construct == 0 or cfg.hnsw_ef_construct > 65536) {
        return err(req, .invalid_argument, "hnsw_config.ef_construct must be between 1 and 65536");
    }

    return null;
}

fn publishCollection(ctx: *Context, req: *const server.Request, out: *server.ResponseBuf, name: []const u8, cfg: core.Config, qspec: msg.QuantSpec) server.Completion {
    // The placement failures are separated from a plain allocation failure
    // because they are the client's to fix and the message says how. A mapped
    // placement that fell back to pinned would answer the request and measure
    // something else.
    const made = ctx.engine.createOrFind(name, cfg, qspec) catch |e| switch (e) {
        error.PlacementNeedsDirectory => return err(req, .failed_precondition, "cached and cold placement need a file to map; start the server with --data-dir <path>"),
        error.PlacementUnavailable => return err(req, .internal, "could not create or map the arena file for this placement; check --data-dir is writable and has room for the preallocated arena"),
        else => return err(req, .internal, "collection allocation failed"),
    };
    if (!made.created) return err(req, .already_exists, "collection already exists");
    return writeBoolResult(req, out, true);
}

/// `CollectionOperationResponse { bool result = 1; double time = 2; }`
pub fn writeBoolResult(req: *const server.Request, out: *server.ResponseBuf, value: bool) server.Completion {
    var w = wire.Writer.init(out.available());
    w.writeBoolField(1, value) catch return err(req, .internal, "response buffer overflow");
    return ok(req, out.commit(w.pos));
}

/// Field 1, the collection name, of a request that carries nothing else
/// read: empty when absent, the last one when repeated.
pub fn readNameOnly(r: *wire.Reader) wire.Error![]const u8 {
    var name: []const u8 = &.{};
    while (!r.atEnd()) {
        const t = try r.tag();
        switch (t.field) {
            1 => name = try r.bytes(),
            else => try r.skip(t.wire_type),
        }
    }
    return name;
}

pub fn deleteCollection(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const name = readNameOnly(&r) catch |e| return decodeErr(req, e);
    // Deleting a nonexistent collection is not an error for Qdrant, but it
    // is not a `true` either: `TableOfContent::delete_collection` returns
    // `Ok(false)` when nothing was loaded under that name (VERIFIED,
    // `lib/storage/src/content_manager/toc/collection_meta_ops.rs`), and
    // `result` carries that straight to the client. bfb prints the outcome
    // and moves on either way, so this changes only what it prints, but a
    // client that keys off `result` was being told it deleted something.
    const existed = ctx.engine.drop(name);
    return writeBoolResult(req, out, existed);
}

/// `CollectionExistsResponse { CollectionExists result = 1; double time = 2; }`
/// `CollectionExists { bool exists = 1; }`
pub fn collectionExists(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const name = readNameOnly(&r) catch |e| return decodeErr(req, e);
    const exists = ctx.engine.find(name) != null;

    var w = wire.Writer.init(out.available());
    const n = w.beginNested(1, 2) catch return err(req, .internal, "response buffer overflow");
    w.writeBoolField(1, exists) catch return err(req, .internal, "response buffer overflow");
    w.endNested(n) catch return err(req, .internal, "response buffer overflow");
    return ok(req, out.commit(w.pos));
}

/// The collection's §2 status as the wire enum.
///
/// Exhaustive on our side and named on qdrant's, so the two cannot drift: a new
/// internal status is a compile error here, and the values come from
/// `msg.CollectionStatus` rather than being written out again as integers.
fn collectionStatus(s: core.collection.Status) msg.CollectionStatus {
    return switch (s) {
        .green => .green,
        .yellow => .yellow,
        .red => .red,
    };
}

/// Derive both fields from one observation, including during build retries.
fn writeHealth(w: *wire.Writer, health: core.Collection.Health) wire.Writer.Error!void {
    try w.writeVarintField(1, @backingInt(collectionStatus(std.meta.activeTag(health))));
    const os = try w.beginNested(2, 2);
    switch (health) {
        .red => |cause| try w.writeStringField(2, @errorName(cause)),
        .green, .yellow => try w.writeBoolField(1, true),
    }
    try w.endNested(os);
}

test "a failed build reports red and the optimizer error on the wire" {
    var buf: [128]u8 = undefined;
    var w = wire.Writer.init(&buf);
    try writeHealth(&w, .{ .red = error.OutOfMemory });
    var r = wire.Reader.init(w.written());
    try std.testing.expectEqual(1, (try r.tag()).field);
    try std.testing.expectEqual(@as(u64, @backingInt(msg.CollectionStatus.red)), try r.varint());
    try std.testing.expectEqual(2, (try r.tag()).field);
    var opt = try r.nested();
    try std.testing.expectEqual(2, (try opt.tag()).field);
    try std.testing.expectEqualStrings("OutOfMemory", try opt.bytes());
    try std.testing.expect(opt.atEnd());
}

const TextOptions = @import("../text/tokenizer.zig").Options;

fn writeTextOptions(w: *wire.Writer, opts: TextOptions) wire.Writer.Error!void {
    const kind: msg.TextIndexParams.TokenizerType = switch (opts.kind) {
        inline else => |k| @field(msg.TextIndexParams.TokenizerType, @tagName(k)),
    };
    try w.writeVarintField(1, @backingInt(kind));
    try w.writeVarintFieldAlways(2, @intFromBool(opts.lowercase));
    try w.writeVarintField(3, opts.min_len);
    if (opts.max_len != std.math.maxInt(u32)) try w.writeVarintField(4, opts.max_len);
    // Custom words retain the complete validated StopwordsSet, including
    // any language fields, in collection-owned storage.
    if (opts.custom.len > 0) try w.writeStringField(6, opts.custom) else if (opts.english_stopwords) {
        const sw = try w.beginNested(6, 1);
        try w.writeStringField(1, "english");
        try w.endNested(sw);
    }
    try w.writeBoolField(7, opts.phrase_matching);
    if (opts.english_stemmer) {
        const st = try w.beginNested(8, 1);
        const sb = try w.beginNested(1, 1);
        try w.writeStringField(1, "english");
        try w.endNested(sb);
        try w.endNested(st);
    }
    if (opts.scoring) try w.endNested(try w.beginNested(12, 1));
}

test "text schema reports the effective tokenizer, constraints, stopwords and scoring" {
    const opts = TextOptions{ .kind = .prefix, .min_len = 2, .max_len = 5, .lowercase = false, .english_stopwords = true, .custom = "\x0a\x07english\x12\x03end", .phrase_matching = true, .english_stemmer = true };
    var bytes: [128]u8 = undefined;
    var w = wire.Writer.init(&bytes);
    try writeTextOptions(&w, opts);
    var r = wire.Reader.init(w.written());
    const got = try msg.TextIndexParams.decode(&r);
    try std.testing.expectEqual(.prefix, got.tokenizer);
    try std.testing.expectEqual(false, got.lowercase.?);
    try std.testing.expectEqual(2, got.min_len);
    try std.testing.expectEqual(5, got.max_len);
    try std.testing.expectEqualStrings(opts.custom, got.custom_stopwords);
    try std.testing.expectEqual(1, got.stopword_language_count);
    try std.testing.expectEqualStrings("english", got.snowball_language.?);
    try std.testing.expectEqual(true, got.phrase_matching.?);
    try std.testing.expectEqual(.bm25, got.scoring.?);
}

/// The `payload_schema` entries of a `CollectionInfo` (field 8), one per
/// field index.
fn writePayloadSchema(w: *wire.Writer, coll: *core.Collection) wire.Writer.Error!void {
    coll.payload.lockFields();
    defer coll.payload.unlockFields();
    for (coll.payload.fields.items) |f| {
        const entry = try w.beginNested(8, 3);
        try w.writeStringField(1, f.name);
        const info = try w.beginNested(2, 3);
        try w.writeVarintField(1, f.kind().schemaType());
        if (f.nested or f.tenant or f.index == .text or (f.index == .integer and f.index.integer.mode != .both)) {
            const variant = msg.IndexVariant.ofFieldType(f.kind().schemaType() - 1).?;
            const params = try w.beginNested(2, 3);
            const inner = try w.beginNested(@backingInt(variant), 3);
            switch (f.index) {
                .integer => |ix| {
                    try w.writeVarintFieldAlways(1, @intFromBool(ix.mode != .range_only));
                    try w.writeVarintFieldAlways(2, @intFromBool(ix.mode != .lookup_only));
                },
                .text => |ti| try writeTextOptions(w, ti.opts),
                else => if (f.tenant) try w.writeBoolField(1, true),
            }
            if (f.nested) if (std.mem.indexOf(u8, f.name, "[]")) |pos| {
                try w.writeStringField(variant.nestedField(), f.name[0 .. pos + 2]);
            };
            try w.endNested(inner);
            try w.endNested(params);
        }
        try w.writeVarintFieldAlways(3, f.points); // `optional uint64 points`
        try w.endNested(info);
        try w.endNested(entry);
    }
}

/// §2: "**`optimizer_status` must be present and `Ok`** in `CollectionInfo`,
/// and `points_count` / `indexed_vectors_count` should be truthful, several
/// bfb code paths and human eyeballs read them."
///
/// `CollectionInfo { CollectionStatus status = 1; OptimizerStatus optimizer_status = 2;
///                   uint64 segments_count = 4; CollectionConfig config = 7;
///                   map payload_schema = 8; optional uint64 points_count = 9;
///                   optional uint64 indexed_vectors_count = 10; }` (3, 5 and 6
/// reserved; collections.proto at Qdrant e58b886f3).
pub fn getCollectionInfo(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const name = readNameOnly(&r) catch |e| return decodeErr(req, e);
    const held = ctx.engine.acquire(name) orelse return notFound(req);
    defer held.release();
    const coll = held.coll;

    // §2: "`wait_index` drives indexing semantics. After upload, bfb polls
    // `collection_info` once per second and requires `status == Green` three
    // consecutive times. This is a gift: it means we do not need
    // concurrent-with-ingest index construction. We can accept upserts into a
    // flat unindexed buffer, report `Yellow`, run a fully parallel bulk HNSW
    // build, then flip to `Green`."
    //
    // The build runs on its own thread so this RPC returns immediately with
    // Yellow. Reporting Green before the graph exists would make bfb start
    // searching an unindexed collection, and §2 is explicit that if
    // `--skip-wait-index` is used "we must report `Green` only when actually
    // indexed or the comparison is meaningless."
    ctx.engine.ensureIndexBuilding(coll);

    var w = wire.Writer.init(out.available());
    const outer = w.beginNested(1, 3) catch return err(req, .internal, "response buffer overflow");

    writeHealth(&w, coll.health()) catch return err(req, .internal, "response buffer overflow");
    // §2's semantic gap: "single segment vs Qdrant's multi-segment
    // (`--segments 1` on the Qdrant side for the first comparisons)".
    w.writeVarintField(4, 1) catch return err(req, .internal, "response buffer overflow");
    // VERIFIED: points_count is 9 and indexed_vectors_count is 10 in qdrant
    // 1.19. Writing them at 3 and 7/8 (the older layout) makes bfb's poll loop
    // read zero for both while status says Green, §2 calls truthful counts a
    // requirement precisely because several code paths read them.
    // `CollectionConfig config = 7` (VERIFIED: 7, not the 5 the older layout
    // used). The *effective* configuration, so a client can read back what the
    // create actually built rather than trusting that its request was
    // honoured. This is how the create-path regression tests, and a human
    // with `qdrant-client`, check that a top-level `hnsw_config` or
    // `quantization_config` took effect: without it the only evidence was the
    // recall number, which is exactly the kind of "measured against a
    // configuration other than the one written on the results row" that §7
    // is built to prevent.
    writeCollectionConfig(&w, coll) catch return err(req, .internal, "response buffer overflow");
    // `map<string, PayloadSchemaInfo> payload_schema = 8` (VERIFIED, 1.19):
    // one entry per field index, `PayloadSchemaInfo { PayloadSchemaType
    // data_type = 1; PayloadIndexParams params = 2; uint64 points = 3; }`.
    // This is what the harness reads back (`collection-info`'s
    // `payload_indexes`, docs/workloads.md W12 point 1) to decide whether an
    // engine *says* it built the index a filtered row depends on.
    writePayloadSchema(&w, coll) catch return err(req, .internal, "response buffer overflow");
    // Both `optional uint64` (VERIFIED, collections.proto): Qdrant's prost
    // always emits `Some(0)`, and the zero-eliding writer made an empty or
    // unindexed collection report them *absent*, which a client reads as
    // None, not 0. §2 calls these counts a requirement because bfb's poll
    // loop reads them.
    w.writeVarintFieldAlways(9, coll.count()) catch return err(req, .internal, "response buffer overflow");
    if (coll.created_at > 0) {
        const timestamp = w.beginNested(13, 1) catch return err(req, .internal, "response buffer overflow");
        w.writeVarintField(1, coll.created_at) catch return err(req, .internal, "response buffer overflow");
        w.endNested(timestamp) catch return err(req, .internal, "response buffer overflow");
    }
    w.writeVarintFieldAlways(10, coll.index.graph_count.load(.acquire)) catch return err(req, .internal, "response buffer overflow");

    w.endNested(outer) catch return err(req, .internal, "response buffer overflow");
    return ok(req, out.commit(w.pos));
}

/// `CollectionConfig { CollectionParams params = 1; HnswConfigDiff hnsw_config = 2;
///                     OptimizersConfigDiff optimizer_config = 3; WalConfigDiff wal_config = 4;
///                     optional QuantizationConfig quantization_config = 5; ... }`
/// `CollectionParams { uint32 shard_number = 3; optional VectorsConfig vectors_config = 5;
///                     optional uint32 replication_factor = 6; ... }`
///
/// Field numbers VERIFIED against qdrant-client 1.19's `collections.proto`:
/// `vectors_config` is **5** inside `CollectionParams` (1 and 2 are reserved)
/// and `quantization_config` is **5** inside `CollectionConfig`, neither of
/// which is where a first guess puts them. `optimizer_config` and `wal_config`
/// are omitted: they describe machinery strawmann does not have, and an empty
/// message would read as "configured to all defaults", which is a claim.
fn writeCollectionConfig(w: *wire.Writer, coll: *const core.Collection) wire.Writer.Error!void {
    const cfg = try w.beginNested(7, 3);
    {
        const params = try w.beginNested(1, 3);
        // §2's declared gaps, reported as what they are: one shard, one
        // replica.
        try w.writeVarintField(3, 1);
        {
            // `VectorsConfig { oneof { VectorParams params = 1;
            // VectorParamsMap params_map = 2; } }`: a named dense space
            // comes back under its name, as Qdrant answers it, not as the
            // unnamed default a client would then query without a `using`.
            const vc = try w.beginNested(5, 3);
            if (coll.config.has_dense and !coll.config.dense_map and coll.config.dense_name.len == 0) {
                try writeVectorParams(w, coll, 1);
            } else {
                const pm = try w.beginNested(2, 3);
                if (coll.config.has_dense) {
                    const entry = try w.beginNested(1, 3); // map<string, VectorParams> map = 1
                    try w.writeStringField(1, coll.config.dense_name);
                    try writeVectorParams(w, coll, 2);
                    try w.endNested(entry);
                }
                for (coll.extra) |column| if (column.kind == .dense) {
                    const item = try w.beginNested(1, 3);
                    try w.writeStringField(1, column.name);
                    const params_msg = try w.beginNested(2, 3);
                    try w.writeVarintField(1, column.kind.dense.dim);
                    try w.writeVarintField(2, @intCast(column.kind.dense.metric.toProto()));
                    try w.writeVarintField(6, @intCast(column.kind.dense.datatype.toProto()));
                    try w.endNested(params_msg);
                    try w.endNested(item);
                };
                try w.endNested(pm);
            }
            try w.endNested(vc);
        }
        try w.writeVarintField(6, 1);
        try w.writeVarintField(7, 1);
        // `SparseVectorConfig sparse_vectors_config = 10`: `map<string,
        // SparseVectorParams> map = 1`, `SparseVectorParams { optional
        // SparseIndexConfig index = 1; optional Modifier modifier = 2; }`.
        const has_sparse = for (coll.extra) |col| {
            if (col.kind == .sparse) break true;
        } else coll.sparse != null;
        if (has_sparse) {
            const svc = try w.beginNested(10, 3);
            if (coll.sparse) |*sp| {
                const entry = try w.beginNested(1, 3);
                try w.writeStringField(1, sp.name);
                const spp = try w.beginNested(2, 3);
                if (coll.config.sparse_datatype != .float32) {
                    const ix = try w.beginNested(1, 1);
                    try w.writeVarintField(3, @intCast(coll.config.sparse_datatype.toProto()));
                    try w.endNested(ix);
                }
                if (sp.modifier == .idf) try w.writeVarintField(2, 1); // Modifier::Idf
                try w.endNested(spp);
                try w.endNested(entry);
            }
            for (coll.extra) |column| if (column.kind == .sparse) {
                const item = try w.beginNested(1, 3);
                try w.writeStringField(1, column.name);
                try w.endNested(try w.beginNested(2, 1));
                try w.endNested(item);
            };
            try w.endNested(svc);
        }
        try w.endNested(params);
    }
    {
        // What the graph is (or will be) built with. §6.5's `m` and
        // `ef_construct`, which are the two knobs bfb sets and the two that
        // change recall.
        const hc = try w.beginNested(2, 2);
        // `optional uint64` (collections.proto): an m of 0 is a collection
        // built without a graph, and Qdrant reads it back as 0, not absent.
        try w.writeVarintFieldAlways(1, coll.config.hnsw_m);
        try w.writeVarintField(2, coll.config.hnsw_ef_construct);
        // `full_scan_threshold = 3`: the third knob, and the one that decides
        // whether the graph is consulted at all (`fullScanPreferred`).
        // `optional uint64` (VERIFIED, collections.proto): explicit presence,
        // so a threshold of 0 is written rather than elided.
        try w.writeVarintFieldAlways(3, coll.config.hnsw_full_scan_threshold_kb);
        // `Memory memory = 8`: where the links are, as the arena's is
        // reported, so a run reads back the placement it asked for.
        try w.writeVarintField(8, @intCast(coll.config.graph_placement.toProto()));
        // `optional uint64 payload_m = 6`, when the create set it.
        if (coll.config.hnsw_payload_m) |pm| try w.writeVarintFieldAlways(6, pm);
        try w.endNested(hc);
    }
    // The quantization the collection is *configured* for. `quant_mode`
    // rather than `quant`: Qdrant reports config, not build state, and a
    // collection that asked for scalar and has not been indexed yet is still
    // a scalar collection.
    if (!coll.config.quant_on_vector) try writeQuantization(w, coll, 5);
    if (coll.config.strict_enabled != null or coll.config.max_query_limit != null or !coll.config.limits.empty()) {
        const strict = try w.beginNested(6, 3);
        try coll.config.limits.write(w);
        if (coll.config.strict_enabled) |enabled| try w.writeVarintFieldAlways(1, @intFromBool(enabled));
        if (coll.config.max_query_limit) |limit| try w.writeVarintFieldAlways(2, limit);
        try w.endNested(strict);
    }
    try msg.writePayloadEntries(w, 7, coll.config.metadata);
    try w.writeVarintField(8, @backingInt(coll.config.rescoring));
    try w.endNested(cfg);
}

/// The configured quantization as a `QuantizationConfig` at `field`:
/// `CollectionConfig` 5, or `VectorParams` 4 when it was set on the vector.
fn writeQuantization(w: *wire.Writer, coll: *const core.Collection, field: u32) wire.Writer.Error!void {
    switch (coll.quant_mode) {
        .none => {},
        .scalar => {
            const qc = try w.beginNested(field, 2);
            const sq = try w.beginNested(1, 2);
            try w.writeVarintField(1, 1); // QuantizationType::Int8
            try w.writeFloatField(2, coll.quant_quantile);
            try writeCodesPlacement(w, coll, 3, 4);
            try w.endNested(sq);
            try w.endNested(qc);
        },
        .product => |cr| {
            const qc = try w.beginNested(field, 2);
            const pq = try w.beginNested(2, 2);
            try w.writeVarintField(1, cr.toProto());
            try writeCodesPlacement(w, coll, 2, 3);
            try w.endNested(pq);
            try w.endNested(qc);
        },
        .binary => |enc| {
            const qc = try w.beginNested(field, 2);
            const bq = try w.beginNested(3, 2);
            try writeCodesPlacement(w, coll, 1, 4);
            try w.writeVarintField(2, enc.toProto());
            try w.endNested(bq);
            try w.endNested(qc);
        },
        .turbo => |bits| {
            const qc = try w.beginNested(field, 2);
            // `TurboQuantization { always_ram = 1; bits = 2; memory = 3; }`
            // at oneof field 4.
            const tq = try w.beginNested(4, 2);
            try writeCodesPlacement(w, coll, 1, 3);
            try w.writeVarintFieldAlways(2, bits.toProto());
            try w.endNested(tq);
            try w.endNested(qc);
        },
    }
}

/// The dense space's `VectorParams` at `field`.
fn writeVectorParams(w: *wire.Writer, coll: *const core.Collection, field: u32) wire.Writer.Error!void {
    const vp = try w.beginNested(field, 2);
    try w.writeVarintField(1, coll.config.dim);
    try w.writeVarintField(2, @intCast(coll.config.metric.toProto()));
    try w.writeVarintField(6, @intCast(coll.config.datatype.toProto()));
    // `MultiVectorConfig multivector_config = 7`, comparator MaxSim (0, so
    // the message is empty but present).
    if (coll.config.multivector) {
        const mc = try w.beginNested(7, 2);
        try w.endNested(mc);
    }
    // The placement the arena actually has, in the field the client used to
    // ask for it (`Memory memory = 8`; the deprecated `on_disk` is not
    // echoed).
    try w.writeVarintField(8, @intCast(coll.config.placement.toProto()));
    if (coll.config.quant_on_vector) try writeQuantization(w, coll, 4);
    try w.endNested(vp);
}

/// Where the codes live, at the variant's `always_ram` and `memory` numbers:
/// `always_ram` true exactly when they are pinned, and the placement itself.
fn writeCodesPlacement(w: *wire.Writer, coll: *const core.Collection, always_ram_field: u32, memory_field: u32) wire.Writer.Error!void {
    const pl = coll.config.codes_placement;
    try w.writeBoolField(always_ram_field, pl == .pinned);
    try w.writeVarintField(memory_field, @intCast(pl.toProto()));
}
