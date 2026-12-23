//! Strict-mode checks shared by the standalone, batch and prefetch paths.
const core = @import("../core/core.zig");
const value = @import("../core/value.zig");
const msg = @import("../proto/messages.zig");
const std = @import("std");
const Collection = core.Collection;
const Filter = core.payload.Filter;

pub fn exceeds(limit: ?u64, n: u64) bool {
    return n > (limit orelse return false);
}

pub fn rate(c: *Collection, write: bool, cost: usize) bool {
    if (c.config.strict_enabled != true) return true;
    const limits = c.config.limits;
    return if (write) c.writes.admit(limits.write_rate_limit, cost) else c.reads.admit(limits.read_rate_limit, cost);
}

/// What a filter chooses points for: a request that reads them, a prefetch
/// stage, whose query answers for the tenant, or a write.
pub const Scope = enum { read, stage, write };

/// `q` and its filter `f` as the client sent them, before a stage takes on
/// the filter of its query.
pub fn query(c: *Collection, q: msg.QueryPoints, f: *const ?Filter) ?[]const u8 {
    if (c.config.strict_enabled != true) return null;
    const l = c.config.limits;
    if (exceeds(l.search_max_hnsw_ef, q.params.hnsw_ef orelse 0)) return "search_max_hnsw_ef exceeded";
    if (l.search_allow_exact == false) {
        if (q.params.exact) return "exact search disabled";
        if (q.prefetch_len == 0 and c.config.hnsw_m == 0 and c.config.has_dense and std.mem.eql(u8, c.config.dense_name, q.using orelse "")) {
            if (q.query) |mode| switch (mode) {
                .nearest, .mmr, .examples => {
                    var bound = f.* orelse return "full scan disabled";
                    if ((c.config.hnsw_payload_m orelse 0) == 0) return "full scan disabled";
                    c.payload.bindIndexes(&bound);
                    if (!restricted(&bound)) return "full scan disabled";
                },
                else => {},
            };
        }
    }
    if (l.search_max_oversampling) |max| if ((q.params.quantization.oversampling orelse 1) > max) return "search_max_oversampling exceeded";
    if (q.params.idf_corpus) |raw| {
        const corpus: ?Filter = msg.decodeFilter(raw) catch return "invalid IDF corpus";
        if (check(c, null, &corpus, .stage)) |reason| return reason;
    }
    return check(c, q.timeout, f, if (q.depth == 0) .read else .stage);
}

fn conditionSize(m: core.payload.Match) usize {
    var n: usize = 0;
    switch (m) {
        .integers, .except_integers => |list| {
            var it = value.RepeatedIntegers.init(list);
            while (it.next() catch return std.math.maxInt(usize)) |_| n += 1;
        },
        .keywords, .except_keywords => |list| {
            var it = value.RepeatedStrings.init(list);
            while (it.next() catch return std.math.maxInt(usize)) |_| n += 1;
        },
        else => {},
    }
    return n;
}

pub fn check(c: *Collection, timeout: ?u64, filter: *const ?Filter, scope: Scope) ?[]const u8 {
    if (c.config.strict_enabled != true) return null;
    const l = c.config.limits;
    if (exceeds(l.max_timeout, timeout orelse 0)) return "max_timeout exceeded";
    const indexed = (if (scope == .write) l.unindexed_filtering_update else l.unindexed_filtering_retrieve) == false;
    var tenant = false;
    if (l.require_tenant_filter == true and scope == .read) {
        c.payload.lockFields();
        defer c.payload.unlockFields();
        for (c.payload.fields.items) |field| if (field.tenant) {
            tenant = true;
            break;
        };
    }
    const restriction = "query is not restricted to tenants";
    var f = filter.* orelse return if (tenant) restriction else null;
    if (exceeds(l.filter_max_conditions, conditions(filter))) return "filter_max_conditions exceeded";
    if (tenant or indexed) c.payload.bindIndexes(&f);
    if (f == .tree) {
        const t = &f.tree;
        for (t.nodes[0..t.node_count]) |node| switch (node.test_value) {
            .nested => |slot| t.conditions[slot].indexed = true,
            .ids => |raw| {
                var it = msg.RepeatedField.init(raw, 1);
                var count: usize = 0;
                while (it.nextNested() catch return "invalid has_id") |_| count += 1;
                if (exceeds(l.condition_max_size, count)) return "condition_max_size exceeded";
            },
            else => {},
        };
    }
    for (f.conditionLists()) |clause| {
        for (clause) |cond| {
            // As Qdrant: no index bounds it, each distinct value is read.
            if (cond.match == .substring) return "substring matching is not allowed";
            if (indexed and !cond.indexed) return "filter requires a compatible payload index";
            if (exceeds(l.condition_max_size, conditionSize(cond.match))) return "condition_max_size exceeded";
        }
    }
    if (tenant and !restricted(&f)) return restriction;
    return null;
}

fn restricted(f: *const Filter) bool {
    switch (f.*) {
        .tree => |*t| {
            var i: usize = 0;
            while (i < t.node_count) {
                const node = t.nodes[i];
                if (node.clause == .must and node.test_value == .field and isTenant(t.conditions[node.test_value.field])) return true;
                i = node.end;
            }
        },
        .flat => |*flat| for (flat.musts()) |cond| if (isTenant(cond)) return true,
    }
    return false;
}

fn isTenant(c: core.payload.Condition) bool {
    return c.tenant and switch (c.match) {
        .keyword, .keywords, .integer, .integers => true,
        else => false,
    };
}

/// Check current live usage under the writer lock. Qdrant likewise checks
/// storage thresholds before an operation, not halfway through its batch.
pub fn storage(c: *Collection, operation: enum { upsert, payload }) ?[]const u8 {
    if (c.config.strict_enabled != true) return null;
    var l = c.config.limits;
    if (operation == .payload) {
        l.max_points_count = null;
        l.max_collection_vector_size_bytes = null;
    }
    if (l.max_points_count) |max| if (c.count() >= max) return "max_points_count reached";
    if (l.max_collection_vector_size_bytes == null and l.max_collection_payload_size_bytes == null) return null;
    var payload: usize = 0;
    var vectors: usize = 0;
    for (0..c.id_space.count()) |i| {
        const off: u32 = @intCast(i);
        if (c.deleted.isSet(off)) continue;
        if (l.max_collection_payload_size_bytes != null) payload += c.payload.get(off).len;
        if (l.max_collection_vector_size_bytes == null) continue;
        if (c.hasDense(off)) vectors += (if (c.multi) |*multi| multi.get(off).len else c.config.dim) * c.config.datatype.elemSize();
        if (c.hasSparse(off)) vectors += c.sparse.?.vectors[i].len * 8;
        for (c.extra) |*col| if (col.has(off)) {
            vectors += switch (col.rows[i]) {
                .dense => |v| v.len * col.kind.dense.datatype.elemSize(),
                .sparse => |v| v.len * 8,
                .none => 0,
            };
        };
    }
    if (l.max_collection_vector_size_bytes) |max| if (vectors >= max) return "max vector storage size reached";
    if (l.max_collection_payload_size_bytes) |max| if (payload >= max) return "max payload storage size reached";
    return null;
}

/// Qdrant's `total_conditions_count`: a group and a nested filter count as
/// what they hold.
pub fn conditions(filter: *const ?Filter) usize {
    const f = if (filter.*) |*f| f else return 0;
    return switch (f.*) {
        .tree => |*t| {
            var n: usize = 0;
            for (t.nodes[0..t.node_count]) |node| switch (node.test_value) {
                .group, .minimum, .nested => {},
                .field, .ids, .slice, .vector => n += 1,
            };
            return n;
        },
        .flat => |*flat| flat.must_len + flat.must_not_len + flat.should_len,
    };
}

/// Filtered writes use an estimated cardinality. A flat unindexed condition
/// has no statistics, so charge half the live collection as Qdrant does.
pub fn writeCost(c: *Collection, sel: ?msg.PointsSelector) usize {
    if (c.config.strict_enabled != true or c.config.limits.write_rate_limit == null) return 1;
    const selected = sel orelse return 1;
    switch (selected) {
        .ids => |raw| return @max(1, repeatedCount(raw, 1)),
        .filter => |raw| {
            const f = msg.decodeFilter(raw) catch return 1;
            if (f == .flat and f.flat.must_len > 0) {
                c.payload.lockFields();
                defer c.payload.unlockFields();
                const cond = f.flat.must[0];
                if (c.payload.fieldAt(cond.key, f.flat.restOf(cond))) |field| {
                    if (core.payload.postingLen(field, cond.match)) |n| return @max(1, n);
                }
            }
            return @max(1, if (raw.len == 0) c.count() else (c.count() + 1) / 2);
        },
    }
}

pub fn repeatedCount(raw: []const u8, field: u32) usize {
    var it = msg.RepeatedField.init(raw, field);
    var n: usize = 0;
    while (it.nextNested() catch return n) |_| n += 1;
    return n;
}
