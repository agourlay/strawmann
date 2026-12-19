//! Resolve point references once, then score the live candidates or a prefetch set.
const Column = @import("../core/columns.zig").Column;
const dist = @import("../dist/dist.zig");
const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const wire = @import("../wire.zig");
const msg = @import("../proto/messages.zig");
const Context = @import("engine.zig").Context;
const predicate = @import("predicate.zig");
const points = @import("points.zig");
const dense = @import("dense_search.zig");
const reply = @import("reply.zig");
const Pair = core.sparse.Pair;
const Reader = wire.Reader;
const Allocator = std.mem.Allocator;

const Strategy = enum { nearest, average, best, sum, discover, context };
const Input = union(enum) { row: []const f32, pairs: []const Pair };
const Scorer = union(enum) {
    probe: core.collection.Probe,
    row: []const f32,
    pairs: []const Pair,

    fn score(self: *const Scorer, plan: *const Plan, off: u32) ?f32 {
        switch (self.*) {
            .row => |v| return dist.similarity(plan.column.?.kind.dense.metric.kernel(), v, plan.column.?.rows[off].dense),
            .probe => |*probe| return probe.scoreNode(off),
            .pairs => |pairs| {
                const stored = if (plan.column) |c| c.rows[off].sparse else plan.coll.sparse.?.vectors[off];
                var j: usize = 0;
                var total: f32 = 0;
                var overlap = false;
                for (pairs) |pair| {
                    while (j < stored.len and stored[j].dim < pair.dim) j += 1;
                    if (j == stored.len) break;
                    if (stored[j].dim == pair.dim) {
                        total += stored[j].value * pair.value;
                        overlap = true;
                    }
                }
                return if (overlap) total else null;
            },
        }
    }
};

const Plan = struct {
    coll: *core.Collection,
    alloc: Allocator,
    sparse: bool,
    column: ?*const Column,
    dim: usize,
    kind: Strategy = .nearest,
    excluded: std.AutoHashMapUnmanaged(u32, void) = .empty,
    missing: ?core.ExternalId = null,
    positive: std.ArrayList(Input) = .empty,
    negative: std.ArrayList(Input) = .empty,
    target: ?Scorer = null,
    pos: []Scorer = &.{},
    neg: []Scorer = &.{},

    fn resolve(self: *Plan, input: msg.VectorInput) !Input {
        const coll = self.coll;
        const dim = self.dim;
        switch (input) {
            .id => |pid| {
                const id = points.toExternalId(pid) orelse return error.InvalidArgument;
                const off = coll.liveOffset(id) orelse {
                    self.missing = id;
                    return error.Missing;
                };
                try self.excluded.put(self.alloc, off, {});
                if (self.column) |c| {
                    if (!c.has(off)) return error.VectorMissing;
                    return switch (c.rows[off]) {
                        .dense => |v| .{ .row = v },
                        .sparse => |v| .{ .pairs = v },
                        .none => unreachable,
                    };
                }
                if (self.sparse) {
                    if (!coll.hasSparse(off)) return error.VectorMissing;
                    return .{ .pairs = coll.sparse.?.vectors[off] };
                }
                if (!coll.hasDense(off)) return error.VectorMissing;
                if (coll.multi) |*multi| return .{ .row = multi.get(off) };
                return .{ .row = coll.space.readInto(off, try self.alloc.alloc(f32, dim)) };
            },
            .dense => |d| {
                if (self.sparse or d.dim() != dim) return error.InvalidArgument;
                const row = try self.alloc.alloc(f32, dim);
                _ = try d.copyInto(row);
                return .{ .row = row };
            },
            .multi => |m| {
                if (self.column != null or self.sparse or coll.multi == null) return error.InvalidArgument;
                const buf = try self.alloc.alloc(f32, m.raw.len / 4);
                const n = try m.copyInto(buf, dim);
                return .{ .row = buf[0..n] };
            },
            .sparse => |s| {
                if (!self.sparse) return error.InvalidArgument;
                const indices = try self.alloc.alloc(u32, s.len());
                const values = try self.alloc.alloc(f32, s.len());
                _ = try s.read(indices, values);
                const v: core.sparse.Space.Input = .{ .indices = indices, .values = values };
                return .{ .pairs = try v.toPairs(self.alloc) };
            },
            .none => return error.InvalidArgument,
        }
    }

    fn scorer(self: *Plan, input: Input) !Scorer {
        switch (input) {
            .row => |v| {
                const row = try self.alloc.dupe(f32, v);
                if (self.column) |c| {
                    if (!points.allFinite(row)) return error.InvalidArgument;
                    _ = dist.norm.preprocessInPlace(.float32, c.kind.dense.metric, row);
                    return .{ .row = row };
                }
                if (dense.preprocess(self.coll, row) != null) return error.InvalidArgument;
                const scratch = try self.alloc.alloc(u16, self.coll.config.dim);
                return .{ .probe = core.collection.Probe.init(self.coll, row, std.mem.sliceAsBytes(scratch)) };
            },
            .pairs => |pairs| {
                if (self.column != null) return .{ .pairs = pairs };
                const sp = &self.coll.sparse.?;
                if (sp.modifier == .none) return .{ .pairs = pairs };
                const weighted = try self.alloc.dupe(Pair, pairs);
                for (weighted) |*p| {
                    const d = sp.dimensions.get(p.dim) orelse continue;
                    p.value *= core.sparse.Space.idf(sp.holders, d.df);
                }
                return .{ .pairs = weighted };
            },
        }
    }

    fn read(self: *Plan, r: *Reader) !Input {
        var sub = try r.nested();
        return self.resolve(try msg.VectorInput.decode(&sub));
    }

    fn context(self: *Plan, r: *Reader) !void {
        while (!r.atEnd()) {
            const t = try r.tag();
            if (t.field != 1) {
                try r.skip(t.wire_type);
                continue;
            }
            var pair = try r.nested();
            var pos: ?Input = null;
            var neg: ?Input = null;
            while (!pair.atEnd()) {
                const k = try pair.tag();
                switch (k.field) {
                    1 => pos = try self.read(&pair),
                    2 => neg = try self.read(&pair),
                    else => try pair.skip(k.wire_type),
                }
            }
            try self.positive.append(self.alloc, pos orelse return error.InvalidArgument);
            try self.negative.append(self.alloc, neg orelse return error.InvalidArgument);
        }
    }

    fn prepare(self: *Plan, query: msg.Query) !void {
        if (query == .nearest) {
            self.target = try self.scorer(try self.resolve(query.nearest));
            return;
        }
        const ex = query.examples;
        self.kind = switch (ex.kind) {
            inline else => |kind| @field(Strategy, @tagName(kind)),
        };
        var r = Reader.init(ex.raw);
        if (self.kind == .context) {
            try self.context(&r);
        } else while (!r.atEnd()) {
            const t = try r.tag();
            switch (t.field) {
                1 => if (self.kind == .discover) {
                    self.target = try self.scorer(try self.read(&r));
                } else try self.positive.append(self.alloc, try self.read(&r)),
                2 => if (self.kind == .discover) {
                    var child = try r.nested();
                    try self.context(&child);
                } else try self.negative.append(self.alloc, try self.read(&r)),
                else => try r.skip(t.wire_type),
            }
        }
        if (self.kind == .discover and self.target == null) return error.InvalidArgument;
        if (self.kind == .average) {
            if (self.positive.items.len == 0) return error.InvalidArgument;
            self.target = try self.scorer(try self.average());
            return;
        }
        if (self.target == null and self.positive.items.len + self.negative.items.len == 0) return error.InvalidArgument;
        self.pos = try self.scorers(self.positive.items);
        self.neg = try self.scorers(self.negative.items);
    }

    fn scorers(self: *Plan, inputs: []const Input) ![]Scorer {
        const out = try self.alloc.alloc(Scorer, inputs.len);
        for (inputs, out) |v, *dest| dest.* = try self.scorer(v);
        return out;
    }

    fn average(self: *Plan) !Input {
        const groups = [2][]const Input{ self.positive.items, self.negative.items };
        if (self.column == null and self.coll.multi != null and !self.sparse) {
            var rows: std.ArrayList(f32) = .empty;
            for (groups, 0..) |inputs, i| for (inputs) |v| {
                for (v.row) |x| try rows.append(self.alloc, if (i == 0) x else -x);
            };
            return .{ .row = rows.items };
        }
        const dim = self.dim;
        const row = try self.alloc.alloc(f32, dim);
        @memset(row, 0);
        var weights: std.AutoHashMapUnmanaged(u32, f32) = .empty;
        for (groups, 0..) |inputs, i| {
            if (inputs.len == 0) continue;
            const factor: f32 = if (i == 1) -1 else if (groups[1].len == 0) 1 else 2;
            const scale = factor / @as(f32, @floatFromInt(inputs.len));
            for (inputs) |input| switch (input) {
                .row => |v| for (row, v) |*y, x| {
                    y.* += scale * x;
                },
                .pairs => |pairs| for (pairs) |pair| {
                    const e = try weights.getOrPut(self.alloc, pair.dim);
                    if (!e.found_existing) e.value_ptr.* = 0;
                    e.value_ptr.* += scale * pair.value;
                },
            };
        }
        if (!self.sparse) return .{ .row = row };
        const pairs = try self.alloc.alloc(Pair, weights.count());
        var it = weights.iterator();
        for (pairs) |*p| {
            const entry = it.next().?;
            p.* = .{ .dim = entry.key_ptr.*, .value = entry.value_ptr.* };
        }
        std.mem.sort(Pair, pairs, {}, struct {
            fn less(_: void, a: Pair, b: Pair) bool {
                return a.dim < b.dim;
            }
        }.less);
        return .{ .pairs = pairs };
    }

    fn score(self: *const Plan, off: u32) ?f32 {
        if (self.excluded.contains(off)) return null;
        const coll = self.coll;
        if (if (self.column) |c| !c.has(off) else if (self.sparse) !coll.hasSparse(off) else !coll.hasDense(off)) return null;
        switch (self.kind) {
            .nearest, .average => return self.target.?.score(self, off),
            .best, .sum => {
                var values: [2]f32 = @splat(if (self.kind == .best) -std.math.inf(f32) else 0);
                for ([2][]const Scorer{ self.pos, self.neg }, &values) |scorers_list, *v| {
                    for (scorers_list) |*probe| {
                        const s = probe.score(self, off) orelse 0;
                        v.* = if (self.kind == .best) @max(v.*, s) else v.* + s;
                    }
                }
                if (self.kind == .sum) return values[0] - values[1];
                return if (values[0] > values[1]) scaled(values[0]) else -scaled(values[1]);
            },
            .discover, .context => {
                var rank: f32 = 0;
                for (self.pos, self.neg) |*p, *n| {
                    const a = p.score(self, off) orelse 0;
                    const b = n.score(self, off) orelse 0;
                    if (self.kind == .context) {
                        rank += sigmoid(@min(0, a - b - std.math.floatEps(f32)));
                    } else rank += if (a > b) @as(f32, 1) else if (a < b) @as(f32, -1) else 0;
                }
                if (self.target) |*target| rank += scaled(target.score(self, off) orelse 0);
                return rank;
            },
        }
    }
};

fn sigmoid(x: f32) f32 {
    return x / (1 + @abs(x));
}
fn scaled(x: f32) f32 {
    return 0.5 * (1 + sigmoid(x));
}

threadlocal var missing_vector: [512]u8 = undefined;
pub fn run(ctx: *Context, coll: *core.Collection, q: msg.QueryPoints, filter: ?core.payload.Filter, want: usize, candidates: ?[]const index.Candidate) reply.Searched {
    const name = q.using orelse "";
    const column = if (coll.extraIndex(name)) |i| &coll.extra[i] else null;
    const sparse = if (column) |c| c.kind == .sparse else coll.sparse != null and std.mem.eql(u8, name, coll.sparse.?.name);
    if (column == null and !sparse and (!coll.config.has_dense or !std.mem.eql(u8, name, coll.config.dense_name))) return reply.refuse(.invalid_argument, "Wrong input: Not existing vector name");
    var arena = std.heap.ArenaAllocator.init(ctx.engine.alloc);
    defer arena.deinit();
    var plan: Plan = .{ .coll = coll, .alloc = arena.allocator(), .sparse = sparse, .column = column, .dim = if (column != null and !sparse) column.?.kind.dense.dim else coll.config.dim };
    // SAFETY: only prepared predicates read their initialized state.
    var state: predicate.PredicateState = undefined;
    const prepared = predicate.requestPredicate(ctx, coll, &filter, &state);
    const pred = if (prepared) |p| p.filter else null;
    // Dense examples are copied before scanning. Sparse postings borrow
    // mutable storage, so keep the writer lock for sparse scoring.
    coll.write_lock.lock();
    var locked = true;
    defer if (locked) coll.write_lock.unlock();
    plan.prepare(q.query.?) catch |e| return switch (e) {
        error.Missing => .{ .refused = .{ .status = .not_found, .message = "referenced point not found", .per_query = .{ .point_not_found = plan.missing.? } } },
        error.VectorMissing => .{ .refused = .{ .status = .not_found, .message = std.fmt.bufPrint(&missing_vector, "Vector with name \"{s}\" for point not found", .{name}) catch "vector not found", .per_query = .not_found } },
        error.OutOfMemory => reply.refuse(.resource_exhausted, "example allocation failed"),
        else => reply.refuse(.invalid_argument, "invalid example or vector dimension"),
    };
    // Register the scan before releasing the lock. The first dense
    // overwrite must drain readers that may still skip row versions.
    const guard = core.collection.SearchGuard.begin(coll);
    defer guard.end();
    if (!sparse and column == null) {
        coll.write_lock.unlock();
        locked = false;
    }
    var top = index.TopK.init(ctx.workspace.results, want);
    const n = if (candidates) |hits| hits.len else coll.id_space.count();
    for (0..n) |i| {
        const off = if (candidates) |hits| hits[i].id else @as(u32, @intCast(i));
        if (!coll.admitted(pred, off)) continue;
        if (plan.score(off)) |score| top.push(.{ .id = off, .score = score });
    }
    return .{ .ok = top.finish() };
}
