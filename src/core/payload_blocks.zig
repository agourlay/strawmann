//! The payload blocks of a store: the point sets a build links beside the
//! main graph (`index/payload_links.zig`).

const std = @import("std");
const Field = @import("field_index.zig").Field;
const FloatEntry = @import("field_index.zig").FloatEntry;
const filter_mod = @import("filter.zig");
const Condition = filter_mod.Condition;
const FlatFilter = filter_mod.FlatFilter;
const Match = filter_mod.Match;
const Range = @import("value.zig").Range;
const Store = @import("store.zig").Store;

/// What `Graph.payload_blocks` holds for a block of the value `c` asks for,
/// or null when `c` is not a condition one such block answers whole.
pub fn blockKey(c: Condition) ?u64 {
    if (c.rest.len != 0 or c.or_match != null) return null;
    var h = std.hash.Wyhash.init(@backingInt(std.meta.activeTag(c.match)));
    h.update(std.mem.asBytes(&c.key.len));
    h.update(c.key);
    switch (c.match) {
        .keyword => |k| h.update(k),
        .integer => |i| h.update(std.mem.asBytes(&i)),
        else => return null,
    }
    return h.final();
}

/// Hand `sink.block(c, points)` the points of every payload block and the
/// condition they answer, Qdrant's
/// rule (`payload_blocks.rs`, `for_each_payload_block` at dev 4f4580b8c):
///
/// - fields in name order, keyword, integer and float ones whose path has
///   no steps (Qdrant blocks datetime and geo too; nothing here measures
///   them);
/// - a keyword or integer value whose postings reach `threshold` points
///   is a block (the map index's blocks);
/// - a float field's values, sorted, cut into runs of `threshold / 2`,
///   and each pair of neighbouring runs is a block (`numeric_index/
///   query.rs`: histogram ranges of `threshold / 2`, overlapping), or one
///   block of all of them when they fit in one run;
/// - a block over `max_size` postings is skipped before it is read
///   (`BlockFilter::fits`), and one left with `threshold / 4` points or
///   fewer once verified is dropped (`DELETED_POINTS_FACTOR`).
///
/// Each point is verified against its blob, since postings are hints
/// (module doc), and given once, ascending. `points` is only valid
/// during the call. Under the shared lock (`lockFields`). Qdrant also
/// skips a later field's block that the graph already connects well
/// (`BlockSkip::IfConnected`); every block that fits is built here.
pub fn forEachPayloadBlock(
    store: *const Store,
    alloc: std.mem.Allocator,
    threshold: usize,
    max_size: usize,
    sink: anytype,
) !void {
    const t = @max(threshold, 1);
    var order: std.ArrayList(*const Field) = .empty;
    defer order.deinit(alloc);
    for (store.fields.items) |*f| {
        if (f.steps.len != 0) continue;
        switch (f.index) {
            .keyword, .integer, .float => try order.append(alloc, f),
            .geo, .boolean, .uuid, .text, .datetime => {},
        }
    }
    std.mem.sort(*const Field, order.items, {}, struct {
        fn lt(_: void, a: *const Field, b: *const Field) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);

    var points: std.ArrayList(u32) = .empty;
    defer points.deinit(alloc);
    for (order.items) |f| switch (f.index) {
        // A key's postings, matched as that key: the `Match` arm of
        // the same name.
        inline .keyword, .integer => |*ix, kind| {
            const map = if (kind == .integer) &ix.postings else ix;
            var it = map.iterator();
            while (it.next()) |e| {
                const list = e.value_ptr.list.items;
                if (list.len < t or list.len > max_size) continue;
                const match = @unionInit(Match, @tagName(kind), e.key_ptr.*);
                try emitBlock(store, alloc, &points, list, .{ .key = f.first, .match = match, .reads = if (kind == .integer) .{ .integer = ix.mode } else .raw }, t, sink);
            }
        },
        .float => |*fi| {
            var all: std.ArrayList(FloatEntry) = .empty;
            defer all.deinit(alloc);
            try all.appendSlice(alloc, fi.sorted.items);
            try all.appendSlice(alloc, fi.tail.items);
            std.mem.sort(FloatEntry, all.items, {}, FloatEntry.lessThan);
            const items = all.items;
            const run = @max(t / 2, 1);
            var offs: std.ArrayList(u32) = .empty;
            defer offs.deinit(alloc);
            var start: usize = 0;
            while (true) {
                const end = @min(start + 2 * run, items.len);
                const span = items[start..end];
                if (span.len > 0 and span.len <= max_size) {
                    offs.clearRetainingCapacity();
                    for (span) |e| try offs.append(alloc, e.off);
                    const r = Range.fromBounds(null, null, span[0].v, span[span.len - 1].v);
                    try emitBlock(store, alloc, &points, offs.items, .{ .key = f.first, .match = .{ .range = r } }, t, sink);
                }
                if (end >= items.len) break;
                start += run;
            }
        },
        .geo, .boolean, .uuid, .text, .datetime => unreachable,
    };
}

/// One block of `forEachPayloadBlock`: `candidates` verified against
/// `c`, deduplicated, ascending, and handed on unless too few are left.
fn emitBlock(
    store: *const Store,
    alloc: std.mem.Allocator,
    points: *std.ArrayList(u32),
    candidates: []const u32,
    c: Condition,
    threshold: usize,
    sink: anytype,
) !void {
    var filter = FlatFilter{};
    try filter.add(.must, c);
    points.clearRetainingCapacity();
    for (candidates) |off| {
        if (off < store.slots.len and store.matches(off, &filter)) try points.append(alloc, off);
    }
    const items = points.items;
    std.mem.sort(u32, items, {}, std.sort.asc(u32));
    var n: usize = 0;
    for (items) |p| {
        if (n > 0 and items[n - 1] == p) continue;
        items[n] = p;
        n += 1;
    }
    if (n <= threshold / 4) return;
    try sink.block(c, items[0..n]);
}
