//! Resolve point references once, then score the live candidates or a prefetch set.
const Column = @import("../core/columns.zig").Column;
const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const msg = @import("../proto/messages.zig");
const Context = @import("engine.zig").Context;
const predicate = @import("predicate.zig");
const points = @import("points.zig");
const dense = @import("dense_search.zig");
const reply = @import("reply.zig");
const Pair = core.sparse.Pair;
const Allocator = std.mem.Allocator;

const Strategy = enum { nearest, average, best, sum, discover, context };
const example_inputs = @import("example_inputs.zig");
const Input = union(enum) { row: []const f32, multi: []const f32, pairs: []const Pair };
const Scorer = union(enum) {
    probe: core.collection.Probe,
    row: []const f32,
    pairs: []const Pair,

    fn score(self: *const Scorer, plan: *const Plan, off: u32) ?f32 {
        switch (self.*) {
            .row => |v| return plan.column.?.kind.dense.similarity(v, plan.column.?.rows[off].dense),
            .probe => |*probe| return probe.scoreNode(off),
            .pairs => |pairs| {
                const stored = if (plan.column) |c| c.rows[off].sparse else plan.coll.sparse.?.vectors[off];
                return core.sparse.dot(pairs, stored);
            },
        }
    }
};

const Plan = struct {
    coll: *core.Collection,
    source: *core.Collection,
    source_name: []const u8,
    alloc: Allocator,
    sparse: bool,
    column: ?*const Column,
    dim: usize,
    corpus: ?std.bit_set.Dynamic = null,
    corpus_size: usize = 0,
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
                const source = self.source;
                const off = source.liveOffset(id) orelse {
                    self.missing = id;
                    return error.Missing;
                };
                if (source == coll) try self.excluded.put(self.alloc, off, {});
                const space = source.vectorColumn(self.source_name) orelse return error.InvalidArgument;
                if (space.isSparse(source) != self.sparse) return error.InvalidArgument;
                switch (space) {
                    .extra => |i| {
                        const c = &source.extra[i];
                        if (!c.has(off)) return error.VectorMissing;
                        return switch (c.rows[off]) {
                            .dense => |v| if (v.len == dim) .{ .row = v } else error.InvalidArgument,
                            .sparse => |v| .{ .pairs = v },
                            .none => unreachable,
                        };
                    },
                    .sparse => {
                        if (!source.hasSparse(off)) return error.VectorMissing;
                        return .{ .pairs = source.sparse.?.vectors[off] };
                    },
                    .dense => {
                        if (!source.hasDense(off)) return error.VectorMissing;
                        if (source.config.dim != dim) return error.InvalidArgument;
                        if (source.multi) |*multi| {
                            if (self.column != null or coll.multi == null) return error.InvalidArgument;
                            return .{ .multi = multi.get(off) };
                        }
                        return .{ .row = source.space.readInto(off, try self.alloc.alloc(f32, dim)) };
                    },
                }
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
                return .{ .multi = buf[0..n] };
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
            .row, .multi => |v| {
                const row = try self.alloc.dupe(f32, v);
                if (self.column) |c| {
                    if (!points.allFinite(row)) return error.InvalidArgument;
                    c.kind.dense.prepare(row);
                    return .{ .row = row };
                }
                if (dense.preprocess(self.coll, row) != null) return error.InvalidArgument;
                const scratch = try self.alloc.alloc(u16, self.coll.config.dim);
                return .{ .probe = core.collection.Probe.init(self.coll, row, std.mem.sliceAsBytes(scratch)) };
            },
            .pairs => |pairs| {
                if (self.column != null) return .{ .pairs = try self.alloc.dupe(Pair, pairs) };
                const sp = &self.coll.sparse.?;
                if (sp.modifier == .none) return .{ .pairs = try self.alloc.dupe(Pair, pairs) };
                const weighted = try self.alloc.dupe(Pair, pairs);
                for (weighted) |*p| {
                    const d = sp.dimensions.get(p.dim) orelse continue;
                    if (self.corpus) |mask| {
                        var df: usize = 0;
                        for (d.rows.list.items) |posting| {
                            if (sp.gens[posting.point] == posting.gen and mask.isSet(posting.point)) df += 1;
                        }
                        p.value *= core.sparse.Space.idf(self.corpus_size, df);
                    } else p.value *= core.sparse.Space.idf(sp.holders, d.df);
                }
                return .{ .pairs = weighted };
            },
        }
    }

    pub fn accept(self: *Plan, role: example_inputs.Role, raw: msg.VectorInput) !void {
        const input = try self.resolve(raw);
        switch (role) {
            .target => self.target = try self.scorer(input),
            .positive => try self.positive.append(self.alloc, input),
            .negative => try self.negative.append(self.alloc, input),
        }
    }

    fn prepare(self: *Plan, query: msg.Query) !void {
        if (query == .examples) self.kind = switch (query.examples.kind) {
            inline else => |kind| @field(Strategy, @tagName(kind)),
        };
        try example_inputs.visit(query, self);
        if (self.kind == .nearest) return;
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
        // A MaxSim collection can also be queried with dense examples.
        // Only actual multivectors concatenate, including single-row ones.
        const kind = std.meta.activeTag(groups[0][0]);
        for (groups) |group| for (group) |v| {
            if (std.meta.activeTag(v) != kind) return error.InvalidArgument;
        };
        if (kind == .multi) {
            var rows: std.ArrayList(f32) = .empty;
            for (groups, 0..) |inputs, i| for (inputs) |v| {
                for (v.multi) |x| try rows.append(self.alloc, if (i == 0) x else -x);
            };
            return .{ .multi = rows.items };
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
                .multi => unreachable,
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
    const space = coll.vectorColumn(name) orelse return reply.refuse(.invalid_argument, "Wrong input: Not existing vector name");
    const column = if (space == .extra) &coll.extra[space.extra] else null;
    const sparse = space.isSparse(coll);
    var arena = std.heap.ArenaAllocator.init(ctx.engine.alloc);
    defer arena.deinit();
    const held = if (q.lookup) |l| ctx.engine.acquire(l.collection) orelse return reply.refuse(.not_found, "lookup collection not found") else null;
    defer if (held) |h| h.release();
    const source = if (held) |h| h.coll else coll;
    const source_name = if (q.lookup) |l| l.vector orelse "" else name;
    var plan: Plan = .{ .source = source, .source_name = source_name, .coll = coll, .alloc = arena.allocator(), .sparse = sparse, .column = column, .dim = if (column != null and !sparse) column.?.kind.dense.dim else coll.config.dim };
    // SAFETY: only prepared predicates read their initialized state.
    var state: predicate.PredicateState = undefined;
    const prepared = predicate.requestPredicate(ctx, coll, &filter, &state);
    const pred = if (prepared) |p| p.filter else null;
    // Dense examples are copied before scanning. Sparse postings borrow
    // mutable storage, so keep the writer lock for sparse scoring.
    // Opposite-direction lookups must acquire the same pair in the same order.
    if (@intFromPtr(source) < @intFromPtr(coll)) source.write_lock.lock();
    coll.write_lock.lock();
    if (@intFromPtr(source) > @intFromPtr(coll)) source.write_lock.lock();
    var source_locked = source != coll;
    defer if (source_locked) source.write_lock.unlock();
    var locked = true;
    defer if (locked) coll.write_lock.unlock();
    if (q.params.idf_corpus) |raw| {
        if (!sparse or column != null or coll.sparse.?.modifier != .idf) return reply.refuse(.invalid_argument, "IDF corpus requires an IDF sparse index");
        var corpus = msg.decodeFilter(raw) catch return reply.refuse(.invalid_argument, "invalid IDF corpus");
        if (corpus.needsBinding()) coll.payload.bindIndexes(&corpus);
        var mask = std.bit_set.Dynamic.initEmpty(plan.alloc, coll.config.capacity) catch return reply.refuse(.resource_exhausted, "IDF corpus allocation failed");
        for (0..coll.id_space.count()) |i| {
            const off: u32 = @intCast(i);
            if (!coll.deleted.isSet(off) and coll.hasSparse(off) and predicate.matchesPoint(coll, &corpus, off)) mask.set(off);
        }
        plan.corpus = mask;
        plan.corpus_size = mask.count();
    }
    plan.prepare(q.query.?) catch |e| return switch (e) {
        error.Missing => .{ .refused = .{ .status = .not_found, .message = "referenced point not found", .per_query = .{ .point_not_found = plan.missing.? } } },
        error.VectorMissing => .{ .refused = .{ .status = .not_found, .message = std.fmt.bufPrint(&missing_vector, "Vector with name \"{s}\" for point not found", .{source_name}) catch "vector not found", .per_query = .not_found } },
        error.OutOfMemory => reply.refuse(.resource_exhausted, "example allocation failed"),
        else => reply.refuse(.invalid_argument, "invalid example or vector dimension"),
    };
    if (source_locked) {
        source.write_lock.unlock();
        source_locked = false;
    }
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
