//! §6.4, persistence.
//!
//! Split out of `collection.zig` for the reason given in `quantized_search.zig`:
//! one 2200-line file held four concerns that share only a type. Save/load is
//! the most self-contained of them, it touches `storage`, which nothing else
//! in the collection path does.

const std = @import("std");
const tokenizer = @import("../text/tokenizer.zig");
const testing = std.testing;

const collection = @import("collection.zig");
const Collection = collection.Collection;
const storage = @import("storage.zig");
const ids = @import("ids.zig");
const hnsw = @import("../index/hnsw.zig");
const dist = @import("../dist/dist.zig");
const payload_mod = @import("payload.zig");
const Field = @import("field_index.zig").Field;

/// A field's first byte in `payload.schema`. `kind` alone is the original
/// tag, which the default integer index keeps; a reader older than a flag
/// rejects the tag instead of silently enabling a capability.
const FieldTag = packed struct(u8) {
    kind: u4,
    tenant: bool = false,
    nested: bool = false,
    lookup_only: bool = false,
    range_only: bool = false,

    fn of(f: *const Field) FieldTag {
        const mode: payload_mod.IntegerMode = if (f.index == .integer) f.index.integer.mode else .both;
        return .{
            .kind = @intCast(@backingInt(f.kind())),
            .tenant = f.tenant,
            .nested = f.nested,
            .lookup_only = mode == .lookup_only,
            .range_only = mode == .range_only,
        };
    }

    const Decoded = struct { kind: payload_mod.Kind, mode: payload_mod.IntegerMode };

    fn decode(self: FieldTag) error{BadPayloadIndexKind}!Decoded {
        const kind = std.enums.fromInt(payload_mod.Kind, self.kind) orelse return error.BadPayloadIndexKind;
        if (!self.lookup_only and !self.range_only) return .{ .kind = kind, .mode = .both };
        // Only an integer index is limited, and to one of the two.
        if (kind != .integer or (self.lookup_only and self.range_only)) return error.BadPayloadIndexKind;
        return .{ .kind = kind, .mode = if (self.lookup_only) .lookup_only else .range_only };
    }
};

/// A text field's option byte, after its name.
const TextFlags = packed struct(u8) {
    lowercase: bool,
    english_stopwords: bool,
    english_stemmer: bool,
    /// No `scoring`: stored inverted, so a file from before it reads as the
    /// scoring index it was.
    filter_only: bool,
    phrase_matching: bool,
    /// The tokenizer byte, the lengths and the custom stopwords follow.
    extended: bool,
    unknown: u2 = 0,
};

comptime {
    // The bytes on disk.
    std.debug.assert(@as(u8, @bitCast(FieldTag{ .kind = 2, .lookup_only = true })) == 0x42);
    std.debug.assert(@as(u8, @bitCast(FieldTag{ .kind = 2, .range_only = true })) == 0x82);
    std.debug.assert(@as(u8, @bitCast(FieldTag{ .kind = 1, .tenant = true, .nested = true })) == 0x31);
    std.debug.assert(@as(u8, @bitCast(TextFlags{ .lowercase = true, .english_stopwords = false, .english_stemmer = true, .filter_only = true, .phrase_matching = false, .extended = true })) == 0b101101);
}

// =========================================================================
// §6.4, persistence
// =========================================================================

/// §6.4: "Recovery is `open` + `mmap`/`pread`. There is no parse step, no WAL
/// replay, no index rebuild. Startup time for a 3 GB collection should be
/// bounded by sequential read bandwidth."
///
/// So `load` reads the arenas straight into memory and reconstructs only what
/// §6.4 marks rebuildable, the open-addressed id map, which holds no
/// information `ids.bin` does not.
pub const Persistence = struct {
    /// `error.PathTooLong` rather than `unreachable`, because `dir` is
    /// `--data-dir` and its length is the operator's, not this file's. The
    /// bound is 512 bytes and Linux allows 4096, so a legal path overflows it;
    /// asserting made that illegal behaviour in ReleaseFast, which is the mode
    /// §9 quotes numbers from. `ensureDir` five lines down already returns this
    /// error for the same buffer, and `Collection.init` returns one for the
    /// same `mem.print` — this was the only one of the three that asserted.
    fn path(buf: []u8, dir: []const u8, name: []const u8) ![]const u8 {
        return std.mem.printSentinel(buf, "{s}/{s}", .{ dir, name }, 0) catch
            error.PathTooLong;
    }

    /// Create the directory if absent.
    fn ensureDir(dir: []const u8) !void {
        var buf: [512]u8 = undefined;
        const rc = std.os.linux.mkdir(storage.pathZ(&buf, dir) orelse return error.PathTooLong, 0o755);
        switch (std.os.linux.errno(rc)) {
            .SUCCESS, .EXIST => {},
            else => return error.MkdirFailed,
        }
    }
};

/// Bytes per record in `ids.bin`: a tag byte followed by a 16-byte
/// little-endian payload (`num` zero-extended). An explicit encoding rather
/// than the bytes of `ExternalId` itself, whose layout as a Zig tagged union
/// (tag placement, padding) is the compiler's to choose and not part of any
/// format.
const id_record_size = 1 + @sizeOf(u128);

/// A record's tag byte.
const IdTag = enum(u8) { num = 0, uuid = 1 };

fn encodeId(id: ids.ExternalId, out: *[id_record_size]u8) void {
    switch (id) {
        .num => |v| {
            out[0] = @backingInt(IdTag.num);
            std.mem.writeInt(u128, out[1..], v, .little);
        },
        .uuid => |v| {
            out[0] = @backingInt(IdTag.uuid);
            std.mem.writeInt(u128, out[1..], v, .little);
        },
    }
}

fn decodeId(in: *const [id_record_size]u8) !ids.ExternalId {
    const payload = std.mem.readInt(u128, in[1..], .little);
    return switch (std.enums.fromInt(IdTag, in[0]) orelse return error.BadId) {
        .num => .{ .num = std.math.cast(u64, payload) orelse return error.BadId },
        .uuid => .{ .uuid = payload },
    };
}

/// Publish a complete snapshot with one directory rename. Callers serialize
/// save and load per directory. This does not guarantee power-loss durability.
///
/// Refuses a quantized collection. Nothing here writes the codes or the
/// codebook, and a load that came back fp32 with no error was exactly the
/// silent degradation §1 forbids: a collection that told its client it was
/// quantized would answer every query from a store it no longer had.
/// `persist` is exercised by its own tests and by nothing else, so refusing
/// costs no caller anything and keeps the round-trip honest.
///
/// The same rule for everything else nothing here writes: a sparse space,
/// multivectors, the payload-block links, and the configuration the header
/// does not carry. Each would reload as its absence or its default.
pub fn save(coll: *const Collection, dir: []const u8) !void {
    if (coll.quant_mode != .none or coll.index.quant.load(.acquire) != null) return error.QuantizedNotPersisted;
    try refuseUnpersisted(coll);
    var target_buf: [512]u8 = undefined;
    const target = try snapshotDir(&target_buf, dir);
    // The staged name can be shorter than the published one. Even optional
    // files need a valid path because load probes for them.
    var path_buf: [512]u8 = undefined;
    for (snapshot_files) |file| _ = try Persistence.path(&path_buf, target, file);
    try Persistence.ensureDir(dir);
    var buf: [512]u8 = undefined;
    const stage = std.mem.printSentinel(&buf, "{s}/.strawmann-{d}-{d}", .{ dir, linux.getpid(), sequence.fetchAdd(1, .monotonic) }, 0) catch return error.PathTooLong;
    if (linux.errno(linux.mkdir(stage, 0o700)) != .SUCCESS) return error.MkdirFailed;
    defer discard(stage);
    try writeSnapshot(coll, stage);
    const flags: linux.RENAME = if (try exists(target)) .{ .EXCHANGE = true } else .{ .NOREPLACE = true };
    if (linux.errno(linux.renameat2(linux.AT.FDCWD, stage, linux.AT.FDCWD, target, flags)) != .SUCCESS) return error.PublishFailed;
}

const linux = std.os.linux;
const snapshot_files = [_][]const u8{ "vectors.bin", "ids.bin", "deleted.bits", "payload.bin", "payload.schema", "graph.bin" };
var sequence: std.atomic.Value(usize) = .init(0);

fn snapshotDir(buf: []u8, dir: []const u8) ![:0]const u8 {
    return std.mem.printSentinel(buf, "{s}/.strawmann-snapshot", .{dir}, 0) catch error.PathTooLong;
}

fn exists(dir: [:0]const u8) !bool {
    const rc = linux.open(dir, .{ .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, 0);
    switch (linux.errno(rc)) {
        .NOENT => return false,
        .SUCCESS => {
            storage.closeFd(@intCast(rc));
            return true;
        },
        else => return error.OpenFailed,
    }
}

// After exchange, stage names the previous generation. Never recurse
// into the caller's directory or remove files outside the snapshot format.
fn discard(stage: [:0]const u8) void {
    for (snapshot_files) |file| {
        var buf: [512]u8 = undefined;
        storage.removeFile(Persistence.path(&buf, stage, file) catch continue);
    }
    _ = linux.rmdir(stage);
}

fn writeSnapshot(coll: *const Collection, dir: []const u8) !void {
    const n = coll.id_space.count();
    // Every arena write below is `n * stride` bytes out of a buffer sized for
    // `capacity * stride`, so a count past capacity would read past the arena.
    // The id space and the vector space are grown together and this says so.
    std.debug.assert(n <= coll.config.capacity);
    std.debug.assert(coll.space.stride > 0);
    var pbuf: [512]u8 = undefined;

    // --- vectors.bin ---
    {
        const p = try Persistence.path(&pbuf, dir, "vectors.bin");
        const size = storage.arenaFileSize(coll.config.capacity, coll.space.stride);
        const fd = try storage.openSized(p, size, true);
        defer storage.closeFd(fd);
        var h = storage.Header{
            .magic = 0,
            .format_version = 0,
            .kind = .vectors,
            .dim = coll.config.dim,
            .count = n,
            .capacity = coll.config.capacity,
            .stride = coll.space.stride,
            .kind_field = @intCast(coll.config.metric.toProto()),
            // §6.4: "Cosine is normalised at ingest and stored normalised...
            // Record this in the header." A reader must know whether the bytes
            // are pre-normalised or it will normalise them a second time.
            .flags = if (coll.config.datatype.normalisesAtIngest(coll.config.metric))
                storage.Header.Flags.normalised
            else
                0,
            .datatype = @backingInt(coll.config.datatype),
            .seed = coll.config.seed,
            .graph_checksum = if (coll.index.graph) |g| g.checksum() else 0,
            .hnsw_m = @intCast(coll.config.hnsw_m),
            .hnsw_ef_construct = @intCast(coll.config.hnsw_ef_construct),
            .header_crc = 0,
        };
        try storage.writeHeader(fd, &h);
        try storage.writeData(fd, coll.space.arena[0 .. n * coll.space.stride]);
    }

    try writeIds(coll, dir, n);
    try writeDeleted(coll, dir);
    try writePayload(coll, dir, n);
    try writeSchema(coll, dir);
    try writeGraph(coll, dir);
}

/// What `save` would drop: refused, as a quantized collection is.
fn refuseUnpersisted(coll: *const Collection) !void {
    if (coll.sparse != null) return error.SparseNotPersisted;
    if (coll.multi != null) return error.MultivectorNotPersisted;
    if (coll.index.graph) |g| if (g.payload_links.len > 0) return error.PayloadLinksNotPersisted;
    const c = coll.config;
    const d: collection.Config = .{ .dim = c.dim, .metric = c.metric, .capacity = c.capacity };
    if (!c.has_dense or coll.optional_dense.load(.acquire) or c.dense_name.len > 0 or c.metadata.len > 0 or
        c.dense_map or coll.extra.len != 0 or c.rescoring != .auto or
        c.strict_enabled != null or !c.limits.empty() or c.max_query_limit != null or
        c.hnsw_payload_m != d.hnsw_payload_m or
        c.hnsw_full_scan_threshold_kb != d.hnsw_full_scan_threshold_kb or
        c.deleted_threshold != d.deleted_threshold or
        c.vacuum_min_vector_number != d.vacuum_min_vector_number or
        // `load` maps everything pinned, with huge pages.
        c.placement != d.placement or
        c.graph_placement != d.graph_placement or
        c.huge_pages != d.huge_pages)
        return error.ConfigNotPersisted;
}

/// One file written by `save` other than `vectors.bin` (whose size is the
/// arena's capacity, not its contents): `header` then `bytes`, in a file sized
/// to hold exactly those.
fn writeSideFile(dir: []const u8, name: []const u8, header: storage.Header, bytes: []const u8) !void {
    var pbuf: [512]u8 = undefined;
    const p = try Persistence.path(&pbuf, dir, name);
    const fd = try storage.openSized(p, storage.header_size + bytes.len, true);
    defer storage.closeFd(fd);
    var h = header;
    try storage.writeHeader(fd, &h);
    try storage.writeData(fd, bytes);
}

/// Everything after the header of a file whose records carry their own
/// lengths (`payload.bin`, `payload.schema`), so the file's size is the only
/// byte count there is. The caller owns the returned slice.
fn readBody(alloc: std.mem.Allocator, fd: std.os.linux.fd_t) ![]u8 {
    const size = try storage.fileSize(fd);
    if (size < storage.header_size) return error.ShortFile;
    const bytes: usize = @intCast(size - storage.header_size);
    const buf = try alloc.alloc(u8, bytes);
    errdefer alloc.free(buf);
    const read = try storage.readData(fd, buf);
    if (read < bytes) return error.ShortFile;
    return buf;
}

/// A file the format allows to be missing: null when it is, and an error when
/// it is there and cannot be opened, which is a loss and not an empty section.
fn openOptional(path: []const u8) !?std.os.linux.fd_t {
    return storage.openSized(path, 0, false) catch |e| switch (e) {
        error.FileNotFound => null,
        else => e,
    };
}

fn writeIds(coll: *const Collection, dir: []const u8, n: usize) !void {
    const buf = try coll.alloc.alloc(u8, n * id_record_size);
    defer coll.alloc.free(buf);
    for (coll.id_space.table.ids[0..n], 0..) |id, i| encodeId(id, buf[i * id_record_size ..][0..id_record_size]);
    try writeSideFile(dir, "ids.bin", .init(.ids, n, coll.config.capacity, id_record_size), buf);
}

fn readIds(coll: *Collection, dir: []const u8, vh: storage.Header) !void {
    const n: usize = @intCast(vh.count);
    var pbuf: [512]u8 = undefined;
    const ip = try Persistence.path(&pbuf, dir, "ids.bin");
    const ifd = try storage.openSized(ip, 0, false);
    defer storage.closeFd(ifd);
    const ih = try storage.readHeader(ifd, .ids);
    if (ih.count != vh.count) return error.Mismatch;

    if (ih.stride != id_record_size) return error.StrideMismatch;
    const bytes = n * id_record_size;
    const buf = try coll.alloc.alloc(u8, bytes);
    defer coll.alloc.free(buf);
    const read = try storage.readData(ifd, buf);
    if (read < bytes) return error.ShortFile;
    for (coll.id_space.table.ids[0..n], 0..) |*id, i| {
        id.* = try decodeId(buf[i * id_record_size ..][0..id_record_size]);
    }
    @memset(coll.presence[0..n], .{ .dense = true });
    @memset(coll.point_versions[0..n], 0);
    coll.id_space.table.len = n;
    coll.id_space.next.store(n, .release);

    // §6.4 calls idmap.bin "rebuildable"; rebuilding is cheaper than
    // validating a persisted open-addressed table, and it cannot be stale.
    // In offset order and the later offset wins: a point a vacuum left
    // out and that was upserted again is in the table twice, its old
    // offset a tombstone and its new one live (`Index.unlinked`).
    coll.id_space.map.clear();
    for (0..n) |i| {
        try coll.id_space.map.put(coll.id_space.table.ids[i], @intCast(i));
    }
}

fn writeDeleted(coll: *const Collection, dir: []const u8) !void {
    const words = (coll.config.capacity + 63) / 64;
    // Serialise the bitmap word by word rather than casting the bit set's
    // internals, whose representation is not part of its API.
    const tmp = try coll.alloc.alloc(u64, words);
    defer coll.alloc.free(tmp);
    @memset(tmp, 0);
    var i: usize = 0;
    while (i < coll.config.capacity) : (i += 1) {
        if (coll.deleted.isSet(i)) tmp[i / 64] |= @as(u64, 1) << @intCast(i % 64);
    }
    try writeSideFile(dir, "deleted.bits", .init(.deleted, coll.deleted.count(), coll.config.capacity, 8), std.mem.sliceAsBytes(tmp));
}

fn readDeleted(coll: *Collection, dir: []const u8, vh: storage.Header, legacy: bool) !void {
    const n: usize = @intCast(vh.count);
    var pbuf: [512]u8 = undefined;
    const dp = try Persistence.path(&pbuf, dir, "deleted.bits");
    if (try openOptional(dp)) |dfd| {
        defer storage.closeFd(dfd);
        const dh = try storage.readHeader(dfd, .deleted);
        if (dh.capacity != vh.capacity or dh.count > n) return error.Mismatch;
        if (dh.stride != @sizeOf(u64)) return error.StrideMismatch;
        const words = (coll.config.capacity + 63) / 64;
        const tmp = try coll.alloc.alloc(u64, words);
        defer coll.alloc.free(tmp);
        // A short bitmap is a refusal, like every other file here: it
        // used to be read into uninitialised words with the byte count
        // ignored, so a truncated file resurrected or tombstoned points
        // at random, with no error.
        const bytes = std.mem.sliceAsBytes(tmp);
        const read = try storage.readData(dfd, bytes);
        if (read < bytes.len) return error.ShortFile;
        var i: usize = 0;
        while (i < coll.config.capacity) : (i += 1) {
            if (tmp[i / 64] & (@as(u64, 1) << @intCast(i % 64)) != 0) {
                // A tombstone past the points there are counts a delete
                // of nothing, and `count()` would underflow on it.
                if (i >= n) return error.Mismatch;
                coll.deleted.set(i);
            }
        }
        if (coll.deleted.count() != dh.count) return error.Mismatch;
    } else if (!legacy) {
        // Every generation written by save includes the deletion bitmap.
        return error.FileNotFound;
    }
}

/// §6.4 designed `payload.bin` plus a `payload.idx` offset table. Built
/// without the table: each record carries its length, and the count in the
/// header is the point count, so a load walks the records in offset order
/// and needs nothing else. Written whenever any point has a payload.
fn writePayload(coll: *const Collection, dir: []const u8, n: usize) !void {
    if (coll.payload.with_payload > 0) {
        var total: usize = 0;
        for (0..n) |i| total += 4 + coll.payload.get(@intCast(i)).len;
        const buf = try coll.alloc.alloc(u8, total);
        defer coll.alloc.free(buf);
        var w: usize = 0;
        for (0..n) |i| {
            const blob = coll.payload.get(@intCast(i));
            std.mem.writeInt(u32, buf[w..][0..4], @intCast(blob.len), .little);
            w += 4;
            @memcpy(buf[w..][0..blob.len], blob);
            w += blob.len;
        }
        std.debug.assert(w == total);
        try writeSideFile(dir, "payload.bin", .init(.payload, n, coll.config.capacity, 0), buf);
    }
}

fn readPayload(coll: *Collection, dir: []const u8, vh: storage.Header) !void {
    const n: usize = @intCast(vh.count);
    var pbuf: [512]u8 = undefined;
    const pp = try Persistence.path(&pbuf, dir, "payload.bin");
    if (try openOptional(pp)) |pfd| {
        defer storage.closeFd(pfd);
        const ph = try storage.readHeader(pfd, .payload);
        if (ph.count != vh.count) return error.Mismatch;
        const buf = try readBody(coll.alloc, pfd);
        defer coll.alloc.free(buf);
        const bytes = buf.len;
        var r: usize = 0;
        for (0..n) |i| {
            if (r + 4 > bytes) return error.ShortFile;
            const len = std.mem.readInt(u32, buf[r..][0..4], .little);
            r += 4;
            if (r + len > bytes) return error.ShortFile;
            if (len > 0) try coll.payload.setFramed(coll.alloc, @intCast(i), buf[r..][0..len]);
            r += len;
        }
    }
}

/// The postings are rebuilt from the blobs on load (§6.4 calls the id map
/// "rebuildable" for the same reason), so only the schema is written:
/// per field, `[FieldTag][u16 name_len][name]`, and for a text field a
/// `TextFlags`, a tokenizer byte, min and max lengths, and length-prefixed
/// custom stopwords, the three lengths little-endian u32 values. A file from
/// before text fields, or before their extension, reads as it always did.
fn writeSchema(coll: *const Collection, dir: []const u8) !void {
    if (coll.payload.fields.items.len > 0) {
        var total: usize = 0;
        for (coll.payload.fields.items) |f| total += 3 + f.name.len + if (f.index == .text) 14 + f.index.text.opts.custom.len else @as(usize, 0);
        const buf = try coll.alloc.alloc(u8, total);
        defer coll.alloc.free(buf);
        var w: usize = 0;
        for (coll.payload.fields.items) |f| {
            buf[w] = @bitCast(FieldTag.of(&f));
            std.mem.writeInt(u16, buf[w + 1 ..][0..2], @intCast(f.name.len), .little);
            @memcpy(buf[w + 3 ..][0..f.name.len], f.name);
            w += 3 + f.name.len;
            if (f.index == .text) {
                const ti = f.index.text;
                buf[w] = @bitCast(TextFlags{
                    .lowercase = ti.opts.lowercase,
                    .english_stopwords = ti.opts.english_stopwords,
                    .english_stemmer = ti.opts.english_stemmer,
                    .filter_only = !ti.opts.scoring,
                    .phrase_matching = ti.opts.phrase_matching,
                    .extended = true,
                });
                w += 1;
                buf[w] = @backingInt(ti.opts.kind);
                w += 1;
                for ([_]u32{ ti.opts.min_len, ti.opts.max_len, @intCast(ti.opts.custom.len) }) |nbytes| {
                    std.mem.writeInt(u32, buf[w..][0..4], nbytes, .little);
                    w += 4;
                }
                @memcpy(buf[w..][0..ti.opts.custom.len], ti.opts.custom);
                w += ti.opts.custom.len;
            }
        }
        try writeSideFile(dir, "payload.schema", .init(.payload_schema, coll.payload.fields.items.len, coll.config.capacity, 0), buf);
    }
}

fn readSchema(coll: *Collection, dir: []const u8, n: usize) !void {
    var pbuf: [512]u8 = undefined;
    const sp = try Persistence.path(&pbuf, dir, "payload.schema");
    if (try openOptional(sp)) |sfd| {
        defer storage.closeFd(sfd);
        const sh = try storage.readHeader(sfd, .payload_schema);
        const buf = try readBody(coll.alloc, sfd);
        defer coll.alloc.free(buf);
        const bytes = buf.len;
        var r: usize = 0;
        for (0..@intCast(sh.count)) |_| {
            if (r + 3 > bytes) return error.ShortFile;
            const tag: FieldTag = @bitCast(buf[r]);
            const field = try tag.decode();
            const name_len = std.mem.readInt(u16, buf[r + 1 ..][0..2], .little);
            r += 3;
            if (r + name_len > bytes) return error.ShortFile;
            const field_name = buf[r..][0..name_len];
            r += name_len;
            if (field.kind == .text) {
                if (r + 1 > bytes) return error.ShortFile;
                const flags: TextFlags = @bitCast(buf[r]);
                r += 1;
                if (flags.unknown != 0) return error.BadPayloadIndexKind;
                var opts: tokenizer.Options = .{
                    .lowercase = flags.lowercase,
                    .english_stopwords = flags.english_stopwords,
                    .english_stemmer = flags.english_stemmer,
                    .scoring = !flags.filter_only,
                    .phrase_matching = flags.phrase_matching,
                };
                if (flags.extended) {
                    if (r + 13 > bytes) return error.ShortFile;
                    opts.kind = std.enums.fromInt(tokenizer.Kind, buf[r]) orelse return error.BadPayloadIndexKind;
                    opts.min_len = std.mem.readInt(u32, buf[r + 1 ..][0..4], .little);
                    opts.max_len = std.mem.readInt(u32, buf[r + 5 ..][0..4], .little);
                    const size = std.mem.readInt(u32, buf[r + 9 ..][0..4], .little);
                    r += 13;
                    if (opts.min_len == 0 or opts.min_len > opts.max_len) return error.BadPayloadIndexKind;
                    if (r + size > bytes) return error.ShortFile;
                    if (size != 0) opts.custom = buf[r..][0..size];
                    r += size;
                }
                opts.nested = tag.nested;
                try coll.payload.createTextIndex(coll.alloc, field_name, opts, n, &coll.deleted.bits);
            } else {
                try coll.payload.createScopedIndex(coll.alloc, field_name, .{ .kind = field.kind.scalar().?, .mode = field.mode, .nested = tag.nested, .tenant = tag.tenant }, n, &coll.deleted.bits);
            }
        }
    }
}

fn writeGraph(coll: *const Collection, dir: []const u8) !void {
    if (coll.index.graph) |g| {
        const l0 = std.mem.sliceAsBytes(g.level0);
        const upper = std.mem.sliceAsBytes(g.upper_neighbours);
        const offs = std.mem.sliceAsBytes(g.upper_offsets);
        const levels = g.node_levels;
        const total = l0.len + upper.len + offs.len + levels.len;

        const h = storage.Header{
            .magic = 0,
            .format_version = 0,
            .kind = .graph,
            .dim = g.params.m,
            .count = g.count,
            .capacity = g.capacity,
            .stride = g.params.m0,
            .kind_field = @intCast(g.entry_point),
            .flags = g.max_level,
            .seed = g.params.seed,
            .graph_checksum = g.checksum(),
            .header_crc = 0,
        };
        // Concatenated in a fixed order; the header's counts are what let the
        // reader split them again without a manifest.
        // `total` is computed from the four lengths above and the four
        // `@memcpy`s below consume exactly it. Stated because the reader
        // splits this blob back apart using the *header's* counts, not the
        // file's length: a `total` that drifted from the writes would produce
        // a file that loads without error and hands back a graph whose upper
        // levels are somebody else's bytes. §6.4's "no parse step" is what
        // makes the concatenation load-bearing.
        std.debug.assert(total == l0.len + upper.len + offs.len + levels.len);
        const buf = try coll.alloc.alloc(u8, total);
        defer coll.alloc.free(buf);
        var w: usize = 0;
        @memcpy(buf[w..][0..l0.len], l0);
        w += l0.len;
        @memcpy(buf[w..][0..upper.len], upper);
        w += upper.len;
        @memcpy(buf[w..][0..offs.len], offs);
        w += offs.len;
        @memcpy(buf[w..][0..levels.len], levels);
        std.debug.assert(w + levels.len == total);
        try writeSideFile(dir, "graph.bin", h, buf);
    }
}

/// Structural validation of a graph read from `graph.bin`, before anything
/// indexes with it.
///
/// The header CRC covers the header only (`storage.Header.crcRegion`), so the
/// body arrives unvalidated -- and the first thing that touches it is
/// `Graph.checksum`, which walks `neighbours(node, lvl)` for every `lvl` up to
/// `node_levels[node]`. `upperSlice` computes
/// `upper_neighbours[upper_offsets[node] + (lvl - 1) * m ..][0..m]` with no
/// bounds check of its own, so a truncated or corrupted file reached that walk
/// unvalidated and the checksum meant to catch it was itself the out-of-bounds
/// read: a panic in a safe build, a wild read in ReleaseFast. The same shape as
/// the `count`-past-`capacity` header above, one file over.
///
/// What is checked here is the layout invariant the writer maintains
/// (`index/build.zig`: a running cursor of `level * m` per node, laid out in
/// node order) plus the range of every id a traversal can dereference.
/// Everything else about the graph is the checksum's job, which is sound once
/// this has run.
fn validateGraph(g: *const hnsw.Graph) !void {
    if (g.count > g.capacity) return error.GraphCorrupt;
    if (g.max_level > hnsw.level_cap) return error.GraphCorrupt;
    if (g.count == 0) {
        if (g.entry_point != hnsw.empty_neighbour) return error.GraphCorrupt;
    } else {
        // `Index.search` descends from the entry point through every level
        // down to 1, so the entry must own the levels `max_level` claims.
        if (g.entry_point >= g.count) return error.GraphCorrupt;
        if (g.node_levels[g.entry_point] < g.max_level) return error.GraphCorrupt;
    }

    // `usize` rather than the `u32` the file holds: the accumulator is derived
    // from bytes that may be anything, and `level_cap * m * capacity` overflows
    // a u32 long before the comparison that would have caught it.
    var cursor: usize = 0;
    for (g.node_levels[0..g.count], 0..) |lvl, i| {
        if (lvl > hnsw.level_cap) return error.GraphCorrupt;
        if (g.upper_offsets[i] != cursor) return error.GraphCorrupt;
        const start = cursor;
        cursor += @as(usize, lvl) * g.params.m;
        if (cursor > g.upper_neighbours.len) return error.GraphCorrupt;
        for (g.level0[i * g.params.m0 ..][0..g.params.m0]) |nb| {
            if (nb != hnsw.empty_neighbour and nb >= g.count) return error.GraphCorrupt;
        }
        for (g.upper_neighbours[start..cursor]) |nb| {
            if (nb != hnsw.empty_neighbour and nb >= g.count) return error.GraphCorrupt;
        }
    }
    if (g.upper_offsets[g.count] != cursor) return error.GraphCorrupt;
}

fn readGraph(coll: *Collection, dir: []const u8, vh: storage.Header) !void {
    var pbuf: [512]u8 = undefined;
    const gp = try Persistence.path(&pbuf, dir, "graph.bin");
    if (try openOptional(gp)) |gfd| {
        defer storage.closeFd(gfd);
        const gh = try storage.readHeader(gfd, .graph);
        // The graph's `m` (its header's `dim`) is the collection's: a
        // graph of another shape is not this collection's graph.
        if (gh.dim != coll.config.hnsw_m) return error.Mismatch;
        // A graph cannot cover more points than exist, or than it has
        // room for; `needsRebuild` asserts the first on the next upsert.
        if (gh.count > gh.capacity or gh.count > vh.count) return error.Mismatch;
        // `gh.capacity` sizes every array below, and the extend-build path
        // (`Graph.copyFrom`) asserts the two graphs' capacities are equal:
        // an assert that vanishes in ReleaseFast and would then memcpy one
        // graph's CSR into the other's shorter arena.
        if (gh.capacity != coll.config.capacity) return error.Mismatch;
        // Level 0's stride, as `vh.stride` is the arena's. A file whose
        // level-0 rows are a different width is read here at *our* width,
        // so every section after it is offset; the checksum would catch
        // that, but as a mismatch rather than as the shape error it is.
        if (gh.stride != 2 * gh.dim) return error.StrideMismatch;

        const g = try coll.alloc.create(hnsw.Graph);
        errdefer coll.alloc.destroy(g);
        g.* = try hnsw.Graph.init(coll.alloc, hnsw.Params.fromM(
            @intCast(gh.dim),
            coll.config.hnsw_ef_construct,
            gh.seed,
        ), @intCast(gh.capacity));
        errdefer g.deinit();

        const l0 = std.mem.sliceAsBytes(g.level0);
        const upper = std.mem.sliceAsBytes(g.upper_neighbours);
        const offs = std.mem.sliceAsBytes(g.upper_offsets);
        const total = l0.len + upper.len + offs.len + g.node_levels.len;
        const buf = try coll.alloc.alloc(u8, total);
        defer coll.alloc.free(buf);
        const read = try storage.readData(gfd, buf);
        if (read < total) return error.ShortFile;

        var r: usize = 0;
        @memcpy(l0, buf[r..][0..l0.len]);
        r += l0.len;
        @memcpy(upper, buf[r..][0..upper.len]);
        r += upper.len;
        @memcpy(offs, buf[r..][0..offs.len]);
        r += offs.len;
        @memcpy(g.node_levels, buf[r..][0..g.node_levels.len]);

        g.count = @intCast(gh.count);
        g.entry_point = @intCast(gh.entryPointField());
        // Range-checked before the narrowing cast, for the same reason
        // `ScrollPoints.limit` is: `@intCast` of a u32 past 255 is a panic
        // in a safe build and a truncation in ReleaseFast, and a truncated
        // level is a plausible one.
        if (gh.flags > hnsw.level_cap) return error.GraphCorrupt;
        g.max_level = @intCast(gh.flags);

        // Before the checksum, because the checksum is what would index
        // with these bytes. See `validateGraph`.
        try validateGraph(g);
        // §8.7 option (b) put to work: the checksum recorded at save time
        // must match what was read back, or the graph is not the one the
        // results were measured against.
        if (g.checksum() != gh.graph_checksum) return error.GraphChecksumMismatch;

        coll.index.restore(g);
    }
}

/// Reopen a collection from `root`.
///
/// §6.4: "no index rebuild", the graph is read back rather than reconstructed,
/// and its checksum is verified against the one recorded at save time so a
/// truncated or mismatched graph fails loudly instead of degrading recall.
pub fn load(alloc: std.mem.Allocator, name: []const u8, root: []const u8, placement: storage.Placement) !Collection {
    var target_buf: [512]u8 = undefined;
    const target = try snapshotDir(&target_buf, root);
    // Older snapshots stored their files directly in the requested directory.
    const legacy = !try exists(target);
    const dir = if (legacy) root else target;
    var pbuf: [512]u8 = undefined;

    const vp = try Persistence.path(&pbuf, dir, "vectors.bin");
    const vfd = try storage.openSized(vp, 0, false);
    defer storage.closeFd(vfd);
    const vh = try storage.readHeader(vfd, .vectors);

    const metric = dist.Metric.fromProto(@intCast(vh.metricField())) orelse return error.BadMetric;
    // The header decides how to read every byte of the arena, so an
    // unrecognised value is a refusal rather than a fallback to fp32: reading
    // a f16 arena as f32 produces a full result set of plausible nonsense.
    const dt = std.enums.fromInt(dist.Datatype, vh.datatype) orelse return error.BadDatatype;

    // A mapped placement would have `Collection.init` create and map
    // `<dir>/<name>.vectors.bin` — a *different* file from the `vectors.bin`
    // being loaded here, and an empty one. The load would then skip the pread
    // (the bytes are supposedly already mapped) and return a collection
    // reporting `count` rows of zeros: a successful load of nothing.
    //
    // The two layouts differ for a reason — a snapshot is one directory per
    // collection, a live server is one file per collection in a shared
    // directory — so this refuses rather than guessing which one the caller
    // meant. Nothing calls `load` with a placement yet; the server does not
    // persist (see README, "What it does not protect you from").
    if (placement.isMapped()) return error.PlacementNotSupportedOnLoad;

    var coll = try Collection.init(alloc, name, .{
        .dim = @intCast(vh.dim),
        .metric = metric,
        .datatype = dt,
        .capacity = @intCast(vh.capacity),
        .hnsw_m = vh.hnsw_m,
        .hnsw_ef_construct = vh.hnsw_ef_construct,
        .seed = vh.seed,
        .placement = .pinned,
    });
    errdefer coll.deinit();

    // The header's stride is how the file was *written*; `coll.space.stride`
    // is how this build lays rows out. They agree unless `row_align` or a
    // datatype's element size changed between the writer and the reader, and
    // then reading `n * stride` bytes straight into the arena would land every
    // row after the first at the wrong offset, quietly. Refuse instead.
    if (vh.stride != collection.strideFor(@intCast(vh.dim), dt) or vh.stride != coll.space.stride) {
        return error.StrideMismatch;
    }

    const n: usize = @intCast(vh.count);
    // `save` asserts `count <= capacity`; `load` re-derives both from the same
    // header and used to validate neither against the other, so a header with
    // a count past its capacity (and a repaired CRC) sliced past the arena.
    if (n > coll.config.capacity) return error.Mismatch;
    // §6.4's "startup time bounded by sequential read bandwidth" is paid here.
    const want = n * coll.space.stride;
    const got = try storage.readData(vfd, coll.space.arena[0..want]);
    if (got < want) return error.ShortFile;

    try readIds(&coll, dir, vh);
    try readDeleted(&coll, dir, vh, legacy);
    coll.deleted.publish(n);
    try readPayload(&coll, dir, vh);
    try readSchema(&coll, dir, n);
    try readGraph(&coll, dir, vh);
    coll.index.restoreUnlinked(&coll.deleted, n);
    return coll;
}

test "an id record's tag byte is 0 for a number and 1 for a UUID, and any other is refused" {
    var rec: [id_record_size]u8 = undefined;
    encodeId(.{ .num = 42 }, &rec);
    try testing.expectEqual(@as(u8, 0), rec[0]);
    try testing.expect((try decodeId(&rec)).eql(.{ .num = 42 }));
    encodeId(.{ .uuid = 7 }, &rec);
    try testing.expectEqual(@as(u8, 1), rec[0]);
    try testing.expect((try decodeId(&rec)).eql(.{ .uuid = 7 }));
    rec[0] = 2;
    try testing.expectError(error.BadId, decodeId(&rec));
}

test "a data dir longer than the path buffer is an error, not illegal behaviour" {
    // `dir` is `--data-dir`, so its length is the operator's. The buffer is
    // 512 bytes and Linux allows 4096, so a perfectly legal path overflows it.
    // This used to be `catch unreachable`: a clean error in Debug and illegal
    // behaviour in ReleaseFast, which is the mode §9 quotes numbers from.
    var buf: [512]u8 = undefined;
    const long = &@as([600]u8, @splat('/'));
    try std.testing.expectError(error.PathTooLong, Persistence.path(&buf, long, "vectors.bin"));

    // And the ordinary case still produces the path it always did.
    const ok = try Persistence.path(&buf, "/tmp/x", "vectors.bin");
    try std.testing.expectEqualStrings("/tmp/x/vectors.bin", ok);
}
