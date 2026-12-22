//! Schema mutations run with the registry locked and all readers gone.
//! Never wait under the registry lock, neither for a handle (its owner might
//! be acquiring a second collection to resolve lookup_from) nor for a build
//! (every request on every collection takes that lock). `whenIdle` waits.
const std = @import("std");
const core = @import("../core/core.zig");
const columns = @import("../core/columns.zig");
const dist = @import("../dist/dist.zig");
const msg = @import("../proto/messages.zig");
const config = @import("../proto/collection_config.zig");
const queries = @import("../proto/queries.zig");
const wire = @import("../wire.zig");
const server = @import("../net/server.zig");
const reply = @import("reply.zig");
const collections = @import("collections.zig");
const Context = @import("engine.zig").Context;
const Handle = @import("engine.zig").Engine.Handle;
const sysinfo = @import("../sysinfo.zig");
const err = reply.err;
const invalid = @import("../proto/decode_error.zig").invalidArgument;
const unsupported = @import("../proto/decode_error.zig").unimplemented;
const Placement = core.storage.Placement;

pub fn list(ctx: *Context, req: *const server.Request, out: *server.ResponseBuf) server.Completion {
    ctx.engine.mutex.lock();
    defer ctx.engine.mutex.unlock();
    var w = wire.Writer.init(out.available());
    for (ctx.engine.collections.items) |c| {
        const item = w.beginNested(1, 3) catch return overflow(req);
        w.writeStringField(1, c.name) catch return overflow(req);
        w.endNested(item) catch return overflow(req);
    }
    return reply.ok(req, out.commit(w.pos));
}
fn overflow(req: *const server.Request) server.Completion {
    return err(req, .resource_exhausted, "collection response exceeds buffer");
}

/// Set by an attempt that found the collection building or draining: a
/// handle that keeps it alive while `whenIdle` waits, and the request's
/// timeout. The completion returned with it is dropped.
const Busy = struct { held: Handle, timeout: ?u64 };

/// Run `attempt` under the registry lock, again after each build or drain
/// it finds in its way. The wait holds a handle, not the lock, so the other
/// collections keep serving, and a second schema change on this one is
/// answered ABORTED rather than parking another worker.
fn whenIdle(ctx: *Context, req: *const server.Request, attempt: anytype, args: anytype) server.Completion {
    while (true) {
        var busy: ?Busy = null;
        {
            ctx.engine.mutex.lock();
            defer ctx.engine.mutex.unlock();
            const done = @call(.auto, attempt, .{ ctx, req } ++ args ++ .{&busy});
            if (busy == null) return done;
        }
        const wait = busy.?;
        defer wait.held.release();
        // Then let the requests that came meanwhile finish, a status poll
        // say, up to a second: under a steady stream of them the next
        // attempt answers ABORTED, as the first would have.
        var grace: usize = 1000;
        while (!idle(wait.held.coll) or (wait.held.coll.users.load(.acquire) > 2 and grace > 0)) {
            if (idle(wait.held.coll)) grace -= 1;
            if (reply.queryExpired(req, wait.timeout)) |failure| return failure;
            var ts = std.os.linux.timespec{ .sec = 0, .nsec = std.time.ns_per_ms };
            _ = std.os.linux.nanosleep(&ts, null);
        }
    }
}

/// Whether joining the lifecycle threads would return at once. The simulator
/// has no threads: there `.building` is a queued job, and nothing to wait for.
fn idle(c: *const core.Collection) bool {
    return sysinfo.simulation or
        (c.index_state.load(.acquire) != .building and !c.lifecycle.drain_running.load(.acquire));
}

fn exclusive(c: *core.Collection, req: *const server.Request, timeout: ?u64, busy: *?Busy) ?server.Completion {
    const refused = err(req, .aborted, "collection busy, retry schema update");
    if (c.users.load(.acquire) != 1) return refused;
    // Only the holder of a handle starts a build or a drain, and there is
    // none, so an idle collection stays idle until the registry unlocks.
    if (!idle(c)) {
        _ = c.users.fetchAdd(1, .acquire);
        busy.* = .{ .held = .{ .coll = c }, .timeout = timeout };
        return refused;
    }
    c.lifecycle.join();
    return reply.queryExpired(req, timeout);
}

pub const VectorChange = enum { create, delete };

const Change = struct {
    opts: msg.WriteOptions = .{},
    collection: []const u8 = "",
    name: []const u8 = "",
    kind: ?@FieldType(columns.Spec, "kind") = null,
    datatype: dist.Datatype = .float32,
    modifier: core.sparse.Modifier = .none,

    fn decode(body: []const u8, change: VectorChange, max_dim: usize) !Change {
        const timeout_field: u32 = if (change == .create) 6 else 4;
        var result: Change = .{};
        var r = wire.Reader.init(body);
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => result.collection = try r.bytes(),
                2 => result.opts.wait = try r.boolean(),
                3 => result.name = try r.bytes(),
                4, 5, 6, 7 => {
                    if (t.field == timeout_field) {
                        result.opts.timeout = try r.varint();
                    } else if (t.field == timeout_field + 1) {
                        var order = try r.nested();
                        while (!order.atEnd()) {
                            if ((try order.tag()).field != 1 or try order.varint() > 2) return invalid("unknown write ordering");
                        }
                    } else if (change == .create and t.field <= 5) try result.params(try r.nested(), t.field == 5) else return unsupported("unknown vector name option");
                },
                else => return unsupported("unknown vector name option"),
            }
        }
        if (result.name.len == 0) return invalid("vector name must not be empty");
        if (collections.vectorNameError(result.name)) |m| return invalid(m);
        if (change == .create and result.kind == null) return invalid("missing vector configuration");
        if (result.kind) |k| if (k == .dense and (k.dense.dim == 0 or k.dense.dim > max_dim)) return invalid("invalid vector size");
        return result;
    }

    fn params(self: *Change, raw: wire.Reader, sparse: bool) !void {
        var r = raw;
        var size: usize = 0;
        var metric: ?dist.Metric = null;
        self.datatype = .float32;
        self.modifier = .none;
        while (!r.atEnd()) {
            const t = try r.tag();
            if (sparse) switch (t.field) {
                1 => self.modifier = switch (try r.varint()) {
                    0 => .none,
                    1 => .idf,
                    else => return invalid("invalid modifier"),
                },
                2 => self.datatype = dist.Datatype.fromProto(@bitCast(try r.varint32())) orelse return invalid("invalid datatype"),
                else => return unsupported("unknown sparse configuration"),
            } else switch (t.field) {
                1 => size = std.math.cast(usize, try r.varint()) orelse return invalid("invalid size"),
                2 => metric = dist.Metric.fromProto(@bitCast(try r.varint32())) orelse return invalid("invalid distance"),
                3 => return unsupported("additional multivector column"),
                4 => self.datatype = dist.Datatype.fromProto(@bitCast(try r.varint32())) orelse return invalid("invalid datatype"),
                else => return unsupported("unknown dense configuration"),
            }
        }
        self.kind = if (sparse) .sparse else .{ .dense = .{ .dim = size, .datatype = self.datatype, .metric = metric orelse return invalid("missing distance") } };
    }
};

pub fn vector(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf, kind: VectorChange) server.Completion {
    const change = Change.decode(body, kind, ctx.engine.max_dim) catch |e| return reply.decodeErr(req, e);
    return whenIdle(ctx, req, changeVector, .{ change, out });
}
fn changeVector(ctx: *Context, req: *const server.Request, change: Change, out: *server.ResponseBuf, busy: *?Busy) server.Completion {
    const c = ctx.engine.findLocked(change.collection) orelse return reply.notFound(req);
    if (exclusive(c, req, change.opts.timeout, busy)) |failure| return failure;
    const column = c.vectorColumn(change.name);
    // `decode` gives a create a kind and a delete none.
    const create = change.kind != null;
    if (create and column != null) return err(req, .already_exists, "vector already exists");
    if (!create and column == null) return err(req, .not_found, "unknown vector name");
    if (create and c.config.has_dense and !c.config.dense_map and change.kind.? == .dense) return err(req, .invalid_argument, "collection uses an unnamed vector");
    if (change.kind) |kind| {
        if (kind == .sparse and c.sparse == null) {
            c.sparse = core.sparse.Space.init(c.alloc, change.name, change.modifier, c.config.capacity) catch return err(req, .resource_exhausted, "cannot allocate sparse column");
            c.config.sparse_name = c.sparse.?.name;
            c.config.sparse_modifier = change.modifier;
            c.config.sparse_datatype = change.datatype;
        } else {
            if (c.extra.len >= 32) return err(req, .resource_exhausted, "too many vector names");
            if (kind == .sparse and (change.modifier != .none or change.datatype != .float32)) return err(req, .unimplemented, "additional sparse columns require float32 and no modifier");
            addColumn(c, .{ .name = change.name, .kind = kind }) catch return err(req, .resource_exhausted, "cannot allocate vector column");
        }
    } else switch (column.?) {
        .extra => |i| dropColumn(c, i) catch return err(req, .resource_exhausted, "cannot resize vector columns"),
        .dense, .sparse => {
            const dense = column.? == .dense;
            for (0..c.id_space.count()) |i| c.removeVectorsLocked(@intCast(i), .{ .dense = dense, .sparse = !dense });
            if (dense) {
                c.resetIndex();
                c.config.has_dense = false;
                c.quant_mode = .none;
                if (c.multi) |*multi| multi.deinit();
                c.multi = null;
                c.config.multivector = false;
            } else {
                c.sparse.?.deinit();
                c.sparse = null;
                c.config.sparse_name = null;
                c.config.sparse_modifier = .none;
                c.config.sparse_datatype = .float32;
            }
        },
    }
    return @import("points.zig").writeOperationResponse(req, out, c.nextOperationId(), change.opts);
}
fn addColumn(c: *core.Collection, spec: columns.Spec) !void {
    const next = try c.alloc.alloc(columns.Column, c.extra.len + 1);
    errdefer c.alloc.free(next);
    const one = try columns.Column.initAll(c.alloc, &.{spec}, c.config.capacity);
    defer c.alloc.free(one);
    @memcpy(next[0..c.extra.len], c.extra);
    next[c.extra.len] = one[0];
    c.alloc.free(c.extra);
    c.extra = next;
}
fn dropColumn(c: *core.Collection, i: usize) !void {
    const next = try c.alloc.alloc(columns.Column, c.extra.len - 1);
    @memcpy(next[0..i], c.extra[0..i]);
    @memcpy(next[i..], c.extra[i + 1 ..]);
    c.extra[i].deinit(c.alloc);
    c.alloc.free(c.extra);
    c.extra = next;
}

const Patch = struct {
    cfg: core.Config,
    quant: ?msg.QuantSpec = null,
    strict: msg.CreateCollection = .{},
    timeout: ?u64 = null,
    metadata: bool = false,
    rebuild: bool = false,

    fn decode(self: *Patch, body: []const u8) !void {
        var r = wire.Reader.init(body);
        var vectors: ?[]const u8 = null;
        while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => _ = try r.bytes(),
                2 => {
                    var opt = try r.nested();
                    while (!opt.atEnd()) switch ((try opt.tag()).field) {
                        1 => {
                            const threshold = try opt.double();
                            if (!(threshold >= 0 and threshold <= 1)) return invalid("deleted_threshold must be between zero and one");
                            self.cfg.deleted_threshold = threshold;
                        },
                        2 => self.cfg.vacuum_min_vector_number = std.math.cast(usize, try opt.varint()) orelse return invalid("vacuum_min_vector_number too large"),
                        // `default_segment_number = 3` and `indexing_threshold = 6`
                        // tune Qdrant's segment optimiser. Strawmann has one
                        // segment, and neither changes what a read returns, so
                        // Update accepts them as Create does (the model tester's
                        // Optimize sends both).
                        3, 6 => _ = try opt.varint(),
                        else => return unsupported("unsupported optimizer setting"),
                    };
                },
                3 => self.timeout = try queries.queryTimeout(&r),
                4 => {
                    var p = try r.nested();
                    while (!p.atEnd()) switch ((try p.tag()).field) {
                        1, 2 => switch (try p.varint()) {
                            0 => return invalid("replica count cannot be zero"),
                            1 => {},
                            else => return unsupported("multiple replicas"),
                        },
                        3 => if (try p.boolean()) {
                            return unsupported("on-disk payloads");
                        },
                        else => return unsupported("unsupported collection parameter"),
                    };
                },
                5 => try self.graph(try r.nested()),
                6 => vectors = try r.bytes(),
                7 => {
                    self.quant = try config.decodeQuantization(try r.bytes(), true);
                    self.cfg.quant_on_vector = false;
                },
                8 => {
                    var map = try r.nested();
                    while (!map.atEnd()) {
                        if ((try map.tag()).field != 1) return invalid("invalid sparse map");
                        var entry = try map.nested();
                        const sp = try config.SparseVectorEntry.decode(&entry);
                        if (!std.mem.eql(u8, self.cfg.sparse_name orelse return invalid("unknown sparse vector"), sp.name)) return invalid("unknown sparse vector");
                        if (sp.placement_requested) return unsupported("sparse storage migration");
                        if (sp.datatype != 0 and sp.datatype != self.cfg.sparse_datatype.toProto()) return invalid("cannot change sparse datatype");
                        if (sp.has_modifier) self.cfg.sparse_modifier = switch (sp.modifier) {
                            0 => .none,
                            1 => .idf,
                            else => return invalid("unknown modifier"),
                        };
                    }
                },
                9 => {
                    var strict = try r.nested();
                    try self.strict.strictMode(&strict);
                    self.cfg.limits.merge(self.strict.limits);
                    if (self.strict.strict_enabled) |enabled| self.cfg.strict_enabled = enabled;
                    if (self.strict.max_query_limit) |limit| self.cfg.max_query_limit = limit;
                },
                10 => {
                    if (t.wire_type != .length_delimited) return error.InvalidWireType;
                    try msg.validateEntry(try r.bytes());
                    self.metadata = true;
                },
                11 => self.cfg.rescoring = switch (try r.varint()) {
                    0 => .auto,
                    1 => .by_segment,
                    2 => .by_shard,
                    else => return invalid("unknown rescoring strategy"),
                },
                else => return unsupported("unknown collection update"),
            }
        }
        if (vectors) |raw| {
            var v = wire.Reader.init(raw);
            while (!v.atEnd()) switch ((try v.tag()).field) {
                1 => try self.vectorDiff("", try v.bytes()),
                2 => {
                    var map = try v.nested();
                    while (!map.atEnd()) {
                        if ((try map.tag()).field != 1) return invalid("invalid vector map");
                        var item = try map.nested();
                        var name: []const u8 = "";
                        var diff: []const u8 = "";
                        while (!item.atEnd()) switch ((try item.tag()).field) {
                            1 => name = try item.bytes(),
                            2 => diff = try item.bytes(),
                            else => return invalid("invalid map entry"),
                        };
                        try self.vectorDiff(name, diff);
                    }
                },
                else => return invalid("invalid vector update"),
            };
        }
        if (self.quant) |q| {
            if (q.mode == .turbo and self.cfg.metric == .manhattan) return unsupported("TurboQuant with Manhattan distance");
            if (q.memory != 0 and Placement.fromProto(q.memory) == null) return invalid("invalid quantization memory");
            self.cfg.codes_placement = core.quantized.codesPlacement(q.memory, q.always_ram, self.cfg.placement);
            if (q.mode != .none and self.cfg.codes_placement.isMapped() and self.cfg.dir == null) return unsupported("mapped quantization requires --data-dir");
            self.rebuild = true;
        }
    }

    fn graph(self: *Patch, raw: wire.Reader) !void {
        var r = raw;
        const h = try msg.HnswConfigDiff.decode(&r);
        if (h.memory != 0 and Placement.fromProto(h.memory) == null) return invalid("invalid graph memory");
        if (Placement.resolve(h.memory, h.on_disk)) |p| {
            if (p.isMapped() and self.cfg.dir == null) return unsupported("mapped graph requires --data-dir");
            self.cfg.graph_placement = p;
        }
        if (h.m) |m| self.cfg.hnsw_m = std.math.cast(usize, m) orelse return invalid("invalid m");
        if (h.ef_construct) |ef| self.cfg.hnsw_ef_construct = std.math.cast(usize, ef) orelse return invalid("invalid ef_construct");
        if (h.payload_m) |m| self.cfg.hnsw_payload_m = std.math.cast(usize, m) orelse return invalid("invalid payload_m");
        if (h.full_scan_threshold) |n| {
            if (n < 10) return invalid("full_scan_threshold must be 10 or larger on update");
            self.cfg.hnsw_full_scan_threshold_kb = std.math.cast(usize, n) orelse return invalid("invalid full_scan_threshold");
        }
        self.rebuild = true;
    }
    fn vectorDiff(self: *Patch, name: []const u8, raw: []const u8) !void {
        if (!self.cfg.has_dense or !std.mem.eql(u8, name, self.cfg.dense_name)) return invalid("unknown indexed dense vector");
        var diff = wire.Reader.init(raw);
        var disk: ?bool = null;
        var memory: i32 = 0;
        while (!diff.atEnd()) switch ((try diff.tag()).field) {
            1 => try self.graph(try diff.nested()),
            2 => {
                self.quant = try config.decodeQuantization(try diff.bytes(), true);
                self.cfg.quant_on_vector = true;
            },
            3 => disk = try diff.boolean(),
            4 => memory = @bitCast(try diff.varint32()),
            else => return unsupported("unknown vector update"),
        };
        if (memory != 0 and Placement.fromProto(memory) == null) return invalid("invalid vector memory");
        if (Placement.resolve(memory, disk)) |p| if (p != self.cfg.placement) return unsupported("live vector storage migration");
    }
};

pub fn update(ctx: *Context, req: *const server.Request, body: []const u8, out: *server.ResponseBuf) server.Completion {
    var r = wire.Reader.init(body);
    const name = collections.readNameOnly(&r) catch |e| return reply.decodeErr(req, e);
    return whenIdle(ctx, req, applyPatch, .{ name, body, out });
}
fn applyPatch(ctx: *Context, req: *const server.Request, name: []const u8, body: []const u8, out: *server.ResponseBuf, busy: *?Busy) server.Completion {
    const c = ctx.engine.findLocked(name) orelse return reply.notFound(req);
    var patch = Patch{ .cfg = c.config };
    patch.decode(body) catch |e| return reply.decodeErr(req, e);
    const cfg = &patch.cfg;
    if (collections.validateIndex(req, .{
        .hnsw_m = cfg.hnsw_m,
        .hnsw_ef_construct = cfg.hnsw_ef_construct,
        .hnsw_payload_m = cfg.hnsw_payload_m,
        .multivector_comparator = if (cfg.multivector) 0 else null,
    }, patch.quant orelse .{}, cfg.placement)) |failure| return failure;
    if (exclusive(c, req, patch.timeout, busy)) |failure| return failure;
    var meta: std.ArrayList(u8) = .empty;
    defer meta.deinit(c.alloc);
    if (patch.metadata) {
        const merge = @import("../core/payload_merge.zig").Patch{ .entries = body, .field = 10 };
        merge.apply(c.alloc, c.config.metadata, &meta) catch return overflow(req);
        if (meta.items.len + 1024 > @min(out.available().len, (1 << 21) - 1)) return overflow(req);
    }
    cfg.limits = cfg.limits.own(c.alloc) catch return overflow(req);
    if (patch.metadata) {
        cfg.metadata = meta.toOwnedSlice(c.alloc) catch {
            cfg.limits.deinit(c.alloc);
            return overflow(req);
        };
        c.alloc.free(c.config.metadata);
    }
    if (c.config.limits.read_rate_limit != cfg.limits.read_rate_limit) c.reads = .{};
    if (c.config.limits.write_rate_limit != cfg.limits.write_rate_limit) c.writes = .{};
    c.config.limits.deinit(c.alloc);
    c.config = cfg.*;
    if (c.sparse) |*sp| sp.modifier = cfg.sparse_modifier;
    if (patch.rebuild) c.resetIndex();
    // A lower vacuum threshold can make a rebuild due with no write to
    // notice it: step aside here as a write would, so the next status poll
    // starts the build instead of reporting Yellow until the next write.
    core.collection.invalidateIndex(c);
    if (patch.quant) |q| {
        c.quant_mode = q.mode;
        c.quant_quantile = q.quantile;
    }
    return collections.writeBoolResult(req, out, true);
}
