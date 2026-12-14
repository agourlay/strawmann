//! The payload store: framed blobs in an append-only arena, the field
//! indexes over them, and the selections a filter makes (split out of
//! `payload.zig`, which re-exports these names).

const std = @import("std");
const futex_lock = @import("../lock.zig");
const text = @import("../text/text.zig");
const field_index_mod = @import("field_index.zig");
const filter_mod = @import("filter.zig");
const path_mod = @import("path.zig");
const value_mod = @import("value.zig");

const BlobIterator = value_mod.BlobIterator;
const Condition = filter_mod.Condition;
const Field = field_index_mod.Field;
const Filter = filter_mod.Filter;
const FloatEntry = field_index_mod.FloatEntry;
const KeyElem = value_mod.KeyElem;
const KeyKinds = filter_mod.KeyKinds;
const Kind = field_index_mod.Kind;
const Match = filter_mod.Match;
const OrderKind = field_index_mod.OrderKind;
const PathError = path_mod.PathError;
const PathStep = path_mod.PathStep;
const Postings = field_index_mod.Postings;
const Range = value_mod.Range;
const ScalarKind = field_index_mod.ScalarKind;
const RepeatedIntegers = value_mod.RepeatedIntegers;
const RepeatedStrings = value_mod.RepeatedStrings;
const TextMatch = filter_mod.TextMatch;
const WireEntries = value_mod.WireEntries;
const frameInto = value_mod.frameInto;
const framedTotal = value_mod.framedTotal;
const len_bits = value_mod.len_bits;
const len_mask = value_mod.len_mask;
const max_blob = value_mod.max_blob;
const max_path_steps = path_mod.max_path_steps;
const max_text_query_tokens = filter_mod.max_text_query_tokens;
const microsRange = field_index_mod.microsRange;
const parsePath = path_mod.parsePath;
const settle = field_index_mod.settle;
const splitEntry = value_mod.splitEntry;
const writeVarint = value_mod.writeVarint;

/// 16 MiB chunks: two of them hold a million bfb keyword payloads.
pub const chunk_size: usize = 1 << 24;

/// Never moved, so a reader's slice stays valid; bounded so the pointer table
/// is a fixed array the reader indexes without a lock.
pub const max_chunks = 4096;

/// Readers-writer lock over the postings. `std.Io.RwLock` needs an `Io`
/// instance this server does not carry, so this is the project's futex mutex
/// plus a reader count: a reader takes the mutex for one increment, a writer
/// holds it and waits for the count to drain. A reader can be long (a text
/// search, a walk over every payload block), so the writer sleeps on the
/// count's futex rather than spinning, with `waiting` set in it so the last
/// reader out knows to wake it; without a writer no reader pays a syscall.
pub const RwLock = struct {
    mutex: futex_lock.Mutex = .{},
    /// The readers inside, and `waiting` while a writer sleeps on them.
    readers: std.atomic.Value(u32) = .init(0),

    const waiting: u32 = 1 << 31;

    pub fn lockShared(self: *RwLock) void {
        self.mutex.lock();
        _ = self.readers.fetchAdd(1, .acquire);
        self.mutex.unlock();
    }

    pub fn unlockShared(self: *RwLock) void {
        if (self.readers.fetchSub(1, .release) == waiting | 1) futex_lock.futexWake(&self.readers, 1);
    }

    pub fn lock(self: *RwLock) void {
        self.mutex.lock();
        // No reader can come in while the mutex is held, so the count only
        // falls, and once it is zero nothing else writes it.
        var n = self.readers.load(.acquire);
        while (n & ~waiting != 0) {
            if (n & waiting == 0) {
                n = self.readers.cmpxchgWeak(n, n | waiting, .acquire, .acquire) orelse n | waiting;
                continue;
            }
            futex_lock.futexWait(&self.readers, n);
            n = self.readers.load(.acquire);
        }
        if (n != 0) self.readers.store(0, .monotonic);
    }

    pub fn unlock(self: *RwLock) void {
        self.mutex.unlock();
    }
};

test "a writer sleeps until the last reader leaves, and wakes when it does" {
    var l: RwLock = .{};
    l.lockShared();
    l.lockShared();
    var acquired: std.atomic.Value(bool) = .init(false);
    const Writer = struct {
        fn run(lk: *RwLock, done: *std.atomic.Value(bool)) void {
            lk.lock();
            done.store(true, .release);
            lk.unlock();
        }
    };
    const t = try std.Thread.spawn(.{}, Writer.run, .{ &l, &acquired });
    // The writer announces that it sleeps on the count.
    while (l.readers.load(.acquire) & RwLock.waiting == 0) std.Thread.yield() catch {};
    l.unlockShared();
    try std.testing.expect(!acquired.load(.acquire));
    l.unlockShared();
    t.join();
    try std.testing.expect(acquired.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), l.readers.load(.acquire));
    l.lockShared();
    l.unlockShared();
}

pub const Selection = struct {
    /// Points the filter admits, verified against their blobs.
    count: usize,
};

pub const Store = struct {
    slots: []std.atomic.Value(u64),
    chunks: []std.atomic.Value(?[*]u8),
    chunk_count: usize = 0,
    /// Bytes used in the last chunk.
    used: usize = 0,
    /// Points whose slot is non-zero.
    with_payload: usize = 0,
    fields: std.ArrayList(Field) = .empty,
    index_lock: RwLock = .{},
    /// Whether every posting still names a point whose published blob holds
    /// that value. True until a payload is rewritten (overwrite, merge, clear)
    /// or an index insert fails part-way, since either leaves a posting the
    /// blob no longer backs. While it holds, `select` can admit a
    /// single-condition filter's postings without re-reading the blobs.
    exact_postings: std.atomic.Value(bool) = .init(true),
    /// Bit `offset` set while `slots[offset]` is non-zero, written after the
    /// slot with release ordering, so a reader that sees the bit sees the
    /// blob. It is `has` a word at a time, which a dense posting needs.
    published: []std.atomic.Value(u64),

    pub fn init(alloc: std.mem.Allocator, capacity: usize) !Store {
        const slots = try alloc.alloc(std.atomic.Value(u64), capacity);
        errdefer alloc.free(slots);
        for (slots) |*s| s.* = .init(0);
        const published = try alloc.alloc(std.atomic.Value(u64), (capacity + 63) / 64);
        errdefer alloc.free(published);
        for (published) |*w| w.* = .init(0);
        const chunks = try alloc.alloc(std.atomic.Value(?[*]u8), max_chunks);
        for (chunks) |*c| c.* = .init(null);
        return .{ .slots = slots, .chunks = chunks, .published = published };
    }

    pub fn deinit(self: *Store, alloc: std.mem.Allocator) void {
        for (self.chunks[0..self.chunk_count]) |*c| {
            if (c.load(.monotonic)) |p| {
                const whole: []u8 = p[0..chunk_size];
                alloc.free(whole);
            }
        }
        alloc.free(self.chunks);
        alloc.free(self.slots);
        alloc.free(self.published);
        for (self.fields.items) |*f| f.deinit(alloc);
        self.fields.deinit(alloc);
    }

    /// The framed blob of `offset`, empty when it has none. Lock-free.
    pub fn get(self: *const Store, offset: u32) []const u8 {
        const slot = self.slots[offset].load(.acquire);
        if (slot == 0) return &.{};
        const len: usize = @intCast(slot & len_mask);
        const off: usize = @intCast(slot >> len_bits);
        const chunk = self.chunks[off / chunk_size].load(.acquire) orelse return &.{};
        return chunk[off % chunk_size ..][0..len];
    }

    pub fn has(self: *const Store, offset: u32) bool {
        return self.slots[offset].load(.acquire) != 0;
    }

    /// Point each full-text match in `filter` at its field's text index
    /// options, as Qdrant tokenizes a match on an indexed field with the
    /// index's tokenizer. A field without one keeps the default.
    pub fn bindText(self: *const Store, filter: *Filter) void {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
        defer rw.unlockShared();
        for ([_]struct { []Condition, usize }{
            .{ &filter.must, filter.must_len },
            .{ &filter.must_not, filter.must_not_len },
            .{ &filter.should, filter.should_len },
        }) |arr| {
            for (arr[0][0..arr[1]]) |*c| {
                if (c.match != .text) continue;
                const f = self.fieldAt(c.key, filter.restOf(c.*)) orelse continue;
                if (f.index == .text) {
                    c.match.text.opts = f.index.text.opts;
                    c.match.text.indexed = true;
                }
            }
        }
    }

    /// Whether `offset`'s payload satisfies `filter`. Lock-free.
    pub fn matches(self: *const Store, offset: u32, filter: *const Filter) bool {
        return filter.matchesBlob(self.get(offset));
    }

    /// Replace `offset`'s payload with the map entries in `entries` (wire
    /// bytes holding repeated `field`-numbered entries). Under the
    /// collection's write lock. Empty entries clear the payload, which is what
    /// an upsert without one means.
    pub fn set(self: *Store, alloc: std.mem.Allocator, offset: u32, entries: []const u8, map_field: u32) !void {
        const total = try framedTotal(entries, map_field);
        // After the refusal above: a refused write rewrites nothing.
        self.noteRewrite(offset);
        if (total == 0) {
            self.forgetPoint(offset);
            self.publish(offset, 0);
            return;
        }
        const dst = try self.reserve(alloc, total);
        var pos: usize = 0;
        var it = WireEntries.init(entries, map_field);
        while (try it.next()) |e| {
            pos += writeVarint(dst.bytes[pos..], e.len);
            @memcpy(dst.bytes[pos..][0..e.len], e);
            pos += e.len;
        }
        std.debug.assert(pos == total);
        // Index first, publish second: a slot published before its posting
        // left a point the bitset path could not find if the insert then
        // failed, and nothing repaired it.
        try self.indexBlob(alloc, offset, dst.bytes);
        self.publish(offset, (@as(u64, dst.offset) << len_bits) | @as(u64, total));
    }

    /// `SetPayload`: merge the entries in `entries` over the existing payload,
    /// replacing values under the same key and keeping the rest.
    pub fn merge(self: *Store, alloc: std.mem.Allocator, offset: u32, entries: []const u8, map_field: u32) !void {
        var framed: std.ArrayList(u8) = .empty;
        defer framed.deinit(alloc);
        // Existing entries whose key is not being set.
        var old = BlobIterator.init(self.get(offset));
        while (old.next()) |entry| {
            const kv = splitEntry(entry) orelse continue;
            var replaced = false;
            var it = WireEntries.init(entries, map_field);
            while (try it.next()) |e| {
                const nkv = splitEntry(e) orelse continue;
                if (std.mem.eql(u8, nkv.key, kv.key)) {
                    replaced = true;
                    break;
                }
            }
            if (!replaced) try frameInto(&framed, alloc, entry);
        }
        var it = WireEntries.init(entries, map_field);
        while (try it.next()) |e| try frameInto(&framed, alloc, e);
        try self.setFramed(alloc, offset, framed.items);
    }

    /// Replace `offset`'s payload with an already framed blob.
    pub fn setFramed(self: *Store, alloc: std.mem.Allocator, offset: u32, framed: []const u8) !void {
        if (framed.len > max_blob) return error.PayloadTooLarge;
        self.noteRewrite(offset);
        if (framed.len == 0) {
            self.forgetPoint(offset);
            self.publish(offset, 0);
            return;
        }
        const dst = try self.reserve(alloc, framed.len);
        @memcpy(dst.bytes, framed);
        try self.indexBlob(alloc, offset, dst.bytes);
        self.publish(offset, (@as(u64, dst.offset) << len_bits) | @as(u64, framed.len));
    }

    const Reserved = struct { bytes: []u8, offset: u64 };

    fn reserve(self: *Store, alloc: std.mem.Allocator, n: usize) !Reserved {
        std.debug.assert(n <= chunk_size);
        if (self.chunk_count == 0 or self.used + n > chunk_size) {
            if (self.chunk_count >= max_chunks) return error.PayloadArenaFull;
            const chunk = try alloc.alloc(u8, chunk_size);
            self.chunks[self.chunk_count].store(chunk.ptr, .release);
            self.chunk_count += 1;
            self.used = 0;
        }
        const chunk = self.chunks[self.chunk_count - 1].load(.monotonic).?;
        const start = self.used;
        self.used += n;
        return .{
            .bytes = chunk[start..][0..n],
            .offset = @as(u64, (self.chunk_count - 1)) * chunk_size + start,
        };
    }

    /// A write to `offset` that replaces a published blob leaves the old
    /// value's postings behind (the module doc), so the postings stop being
    /// exact. Called before the new postings go in: a `select` between the
    /// index insert and the publish would otherwise trust a posting for a
    /// value the published blob does not yet hold.
    fn noteRewrite(self: *Store, offset: u32) void {
        if (self.slots[offset].load(.monotonic) != 0) self.exact_postings.store(false, .release);
    }

    fn publish(self: *Store, offset: u32, slot: u64) void {
        const had = self.slots[offset].load(.monotonic) != 0;
        self.slots[offset].store(slot, .release);
        const bit = @as(u64, 1) << @intCast(offset % 64);
        if (slot != 0) {
            _ = self.published[offset / 64].fetchOr(bit, .release);
        } else {
            _ = self.published[offset / 64].fetchAnd(~bit, .release);
        }
        if (had and slot == 0) self.with_payload -= 1;
        if (!had and slot != 0) self.with_payload += 1;
    }

    /// Add a blob's values to every indexed field. Under the exclusive lock
    /// for the whole blob: `fields.items` is read here and appended to by
    /// `createIndex`, and the postings behind it are rehashed as they grow.
    pub fn indexBlob(self: *Store, alloc: std.mem.Allocator, offset: u32, blob: []const u8) !void {
        if (self.fields.items.len == 0) return;
        self.index_lock.lock();
        defer self.index_lock.unlock();
        // A failure part-way leaves postings for a blob that is never
        // published, and a later write to the offset will not remove them.
        errdefer self.exact_postings.store(false, .release);
        for (self.fields.items) |*f| try f.addBlob(alloc, offset, blob);
    }

    /// Drop `offset`'s documents from every text index: its payload was
    /// cleared, or the point deleted. The keyword and integer postings are
    /// hints and keep theirs (the module doc); BM25's statistics cannot.
    pub fn forgetPoint(self: *Store, offset: u32) void {
        if (self.fields.items.len == 0) return;
        self.index_lock.lock();
        defer self.index_lock.unlock();
        for (self.fields.items) |*f| if (f.index == .text) f.index.text.remove(offset);
    }

    /// `CreateFieldIndex` for a BM25 text field: tokenized with `opts`, over
    /// the `count` points stored so far that `deleted` does not hold, and
    /// every point written from now on.
    pub fn createTextIndex(
        self: *Store,
        alloc: std.mem.Allocator,
        name: []const u8,
        opts: text.tokenizer.Options,
        count: usize,
        deleted: *const std.bit_set.Dynamic,
    ) !void {
        if (try self.fieldPath(name)) |f| {
            if (f.index != .text) return error.IndexKindMismatch;
            if (!std.meta.eql(f.index.text.opts, opts)) return error.IndexKindMismatch;
            return;
        }
        const ti = try alloc.create(text.TextIndex);
        ti.* = text.TextIndex.init(alloc, opts);
        var f = Field.init(alloc, name, .{ .text = ti }, self.slots.len) catch |e| {
            ti.deinit();
            alloc.destroy(ti);
            return e;
        };
        errdefer f.deinit(alloc);
        try self.backfillAndPublish(alloc, &f, count, deleted);
    }

    /// Index the `count` points stored so far into `f` (but those `deleted`
    /// holds), then publish it. Populate first, publish second. The field is
    /// private until it is appended, so the backfill needs no lock;
    /// appending it under the exclusive half is what makes it visible to
    /// `select`, which walks `fields.items`. Published before its postings
    /// existed, a concurrent filtered query found the new field, saw a
    /// partial posting list, chose it as cheapest and answered a short page
    /// from it.
    fn backfillAndPublish(self: *Store, alloc: std.mem.Allocator, f: *Field, count: usize, deleted: ?*const std.bit_set.Dynamic) !void {
        var off: u32 = 0;
        while (off < count) : (off += 1) {
            if (deleted) |d| if (d.isSet(off)) continue;
            const blob = self.get(off);
            if (blob.len == 0) continue;
            try f.addBlob(alloc, off, blob);
        }
        self.index_lock.lock();
        defer self.index_lock.unlock();
        try self.fields.append(alloc, f.*);
    }

    /// Hold the shared lock while reading `fields.items` from outside:
    /// `createIndex` appends under the exclusive half.
    pub fn lockFields(self: *const Store) void {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
    }

    pub fn unlockFields(self: *const Store) void {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.unlockShared();
    }

    /// The field indexing the path `name`, or null, including when `name`
    /// is no path.
    pub fn field(self: *const Store, name: []const u8) ?*const Field {
        return self.fieldPath(name) catch null;
    }

    /// The field indexing the path `name`, however it is spelled: `"a"` and
    /// `a` are one path.
    fn fieldPath(self: *const Store, name: []const u8) PathError!?*const Field {
        var buf: [max_path_steps]PathStep = undefined;
        const p = try parsePath(name, &buf);
        return self.fieldAt(p.first, buf[0..p.steps]);
    }

    fn fieldAt(self: *const Store, first: []const u8, rest: []const PathStep) ?*const Field {
        for (self.fields.items) |*f| if (f.hasPath(first, rest)) return f;
        return null;
    }

    /// Which key kinds an index on the path `first` then `rest` holds: a
    /// keyword index the strings, an integer index the integers.
    pub fn keyIndexKinds(self: *const Store, first: []const u8, rest: []const PathStep) KeyKinds {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
        defer rw.unlockShared();
        const f = self.fieldAt(first, rest) orelse return .{ .strings = false, .integers = false };
        return .{ .strings = f.index == .keyword, .integers = f.index == .integer };
    }

    /// Call `visitor.posting(offset)` for each offset the index on the path
    /// holds under key `e`. Postings are hints (an overwrite leaves the old
    /// value's), so the visitor verifies. False when no index of that
    /// key's kind is on the path.
    pub fn keyPostings(self: *const Store, first: []const u8, rest: []const PathStep, e: KeyElem, visitor: anytype) bool {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
        defer rw.unlockShared();
        const f = self.fieldAt(first, rest) orelse return false;
        const postings = switch (e) {
            .string => |str| switch (f.index) {
                .keyword => |*m| m.getPtr(str),
                else => return false,
            },
            .integer => |n| switch (f.index) {
                .integer => |*ii| ii.postings.getPtr(n),
                else => return false,
            },
            .null, .other => return false,
        } orelse return true;
        for (postings.list.items) |off| visitor.posting(off);
        return true;
    }

    /// What an order on the path `first` then `rest` reads, null when no
    /// index there orders (`OrderKind`).
    pub fn orderKind(self: *const Store, first: []const u8, rest: []const PathStep) ?OrderKind {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
        defer rw.unlockShared();
        const f = self.fieldAt(first, rest) orelse return null;
        return switch (f.index) {
            .integer => .integer,
            .float => .float,
            .datetime => .datetime,
            .keyword, .text => null,
        };
    }

    /// Call `visitor.entries(kind, entries)` with the entries of the index an
    /// order on the path reads, under the shared index lock, so writes wait
    /// until it returns. False when no index there orders.
    pub fn orderEntries(self: *const Store, first: []const u8, rest: []const PathStep, visitor: anytype) bool {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
        defer rw.unlockShared();
        const f = self.fieldAt(first, rest) orelse return false;
        switch (f.index) {
            .integer => |*ii| visitor.entries(.integer, .{ .float = .{ .sorted = ii.sorted.sorted.items, .tail = ii.sorted.tail.items } }),
            .float => |*fi| visitor.entries(.float, .{ .float = .{ .sorted = fi.sorted.items, .tail = fi.tail.items } }),
            .datetime => |*di| visitor.entries(.datetime, .{ .micros = .{ .sorted = di.sorted.sorted.items, .tail = di.sorted.tail.items } }),
            .keyword, .text => return false,
        }
        return true;
    }

    /// Merge the tail of the index an order on the path reads, once it holds
    /// `order_settle_min` entries, under the exclusive lock as a write does.
    /// An order sorts the tail on every read where a range only scans it, so
    /// the first order to find it long merges it and the next ones stream
    /// the sorted part alone. `alloc` is the one the index was built with.
    pub fn settleOrder(self: *Store, alloc: std.mem.Allocator, first: []const u8, rest: []const PathStep) void {
        self.index_lock.lock();
        defer self.index_lock.unlock();
        for (self.fields.items) |*f| {
            if (!f.hasPath(first, rest)) continue;
            switch (f.index) {
                .integer => |*ii| settle(&ii.sorted, alloc),
                .float => |*fi| settle(fi, alloc),
                .datetime => |*di| settle(&di.sorted, alloc),
                .keyword, .text => {},
            }
            return;
        }
    }

    /// `CreateFieldIndex`: index `name` as `kind` over the `count` points
    /// stored so far, and every point written from now on. Idempotent for the
    /// same kind; a different kind on an existing name is refused.
    pub fn createIndex(self: *Store, alloc: std.mem.Allocator, name: []const u8, kind: ScalarKind, count: usize) !void {
        if (try self.fieldPath(name)) |f| {
            if (f.kind() != kind.kind()) return error.IndexKindMismatch;
            return;
        }
        const index: Field.Index = switch (kind) {
            .keyword => .{ .keyword = .empty },
            .integer => .{ .integer = .{} },
            .float => .{ .float = .{} },
            .datetime => .{ .datetime = .{ .sorted = .{} } },
        };
        var f = try Field.init(alloc, name, index, self.slots.len);
        errdefer f.deinit(alloc);
        try self.backfillAndPublish(alloc, &f, count, null);
    }

    /// Hand `sink.block(points)` the points of every payload block, Qdrant's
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
        self: *const Store,
        alloc: std.mem.Allocator,
        threshold: usize,
        max_size: usize,
        sink: anytype,
    ) !void {
        const t = @max(threshold, 1);
        var order: std.ArrayList(*const Field) = .empty;
        defer order.deinit(alloc);
        for (self.fields.items) |*f| {
            if (f.steps.len != 0) continue;
            switch (f.index) {
                .keyword, .integer, .float => try order.append(alloc, f),
                .text, .datetime => {},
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
                    try self.emitBlock(alloc, &points, list, .{ .key = f.first, .match = match }, t, sink);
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
                        try self.emitBlock(alloc, &points, offs.items, .{ .key = f.first, .match = .{ .range = r } }, t, sink);
                    }
                    if (end >= items.len) break;
                    start += run;
                }
            },
            .text, .datetime => unreachable,
        };
    }

    /// One block of `forEachPayloadBlock`: `candidates` verified against
    /// `c`, deduplicated, ascending, and handed on unless too few are left.
    fn emitBlock(
        self: *const Store,
        alloc: std.mem.Allocator,
        points: *std.ArrayList(u32),
        candidates: []const u32,
        c: Condition,
        threshold: usize,
        sink: anytype,
    ) !void {
        var filter = Filter{};
        try filter.add(.must, c);
        points.clearRetainingCapacity();
        for (candidates) |off| {
            if (off < self.slots.len and self.matches(off, &filter)) try points.append(alloc, off);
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
        try sink.block(items[0..n]);
    }

    const Pick = struct { f: *const Field, c: Condition };

    /// The indexed `must` condition with the shortest posting list, if any.
    /// Under the shared lock.
    fn cheapestMust(self: *const Store, filter: *const Filter) ?Pick {
        var best: ?Pick = null;
        var best_len: usize = std.math.maxInt(usize);
        for (filter.musts()) |c| {
            if (c.or_match != null) continue;
            const f = self.fieldAt(c.key, filter.restOf(c)) orelse continue;
            const n = postingLen(f, c.match) orelse continue;
            if (n < best_len) {
                best_len = n;
                best = .{ .f = f, .c = c };
            }
        }
        return best;
    }

    /// What a full-text match reads from `ti`, its query tokenized as the
    /// index tokenizes: the query's term ids, and the posting lists to walk,
    /// for `all` and `phrase` only the shortest term's (every match holds
    /// it), for `any` every term's. No list when the query has no token, or
    /// for `all` and `phrase` a token no document holds: nothing matches.
    const TextLists = struct {
        // SAFETY: only the first `n_terms` entries are read.
        terms: [max_text_query_tokens]u32 = undefined,
        n_terms: usize = 0,
        // SAFETY: only the first `n_lists` entries are read.
        lists: [max_text_query_tokens][]const text.index.Posting = undefined,
        n_lists: usize = 0,

        fn init(self: *TextLists, ti: *const text.TextIndex, tm: TextMatch) void {
            self.* = .{};
            // SAFETY: an allocator's backing store, written before it is read.
            var scratch: [2048]u8 = undefined;
            var bfa = std.heap.BufferFirstAllocator.init(&scratch, std.heap.page_allocator);
            var it = text.tokenizer.TokenIterator.init(bfa.allocator(), ti.opts, tm.query);
            defer it.deinit();
            var unseen = false;
            while (it.next() catch return) |t| {
                if (self.n_terms == self.terms.len) return;
                const id = ti.lookup(t) orelse {
                    unseen = true;
                    continue;
                };
                self.terms[self.n_terms] = id;
                self.n_terms += 1;
            }
            if (self.n_terms == 0 or (unseen and tm.kind != .any)) return;
            // An index without positions has no phrase to find (`TextMatcher`).
            if (tm.kind == .phrase and !ti.opts.phrase_matching) return;
            if (tm.kind == .any) {
                for (self.terms[0..self.n_terms], 0..) |id, i| self.lists[i] = ti.postingsOf(id);
                self.n_lists = self.n_terms;
                return;
            }
            var best = ti.postingsOf(self.terms[0]);
            for (self.terms[1..self.n_terms]) |id| {
                const l = ti.postingsOf(id);
                if (l.len < best.len) best = l;
            }
            self.lists[0] = best;
            self.n_lists = 1;
        }
    };

    pub fn postingLen(f: *const Field, m: Match) ?usize {
        switch (m) {
            .text => |tm| {
                if (f.index != .text) return null;
                // SAFETY: `init` writes every field.
                var tl: TextLists = undefined;
                tl.init(f.index.text, tm);
                var n: usize = 0;
                for (tl.lists[0..tl.n_lists]) |l| n += l.len;
                return n;
            },
            .keyword => |k| {
                if (f.index != .keyword) return null;
                return if (f.index.keyword.get(k)) |p| p.list.items.len else 0;
            },
            .integer => |i| {
                if (f.index != .integer) return null;
                return if (f.index.integer.postings.get(i)) |p| p.list.items.len else 0;
            },
            .keywords => |list| {
                if (f.index != .keyword) return null;
                var n: usize = 0;
                var it = RepeatedStrings.init(list);
                while (it.next() catch return null) |s| {
                    if (f.index.keyword.get(s)) |p| n += p.list.items.len;
                }
                return n;
            },
            .integers => |list| {
                if (f.index != .integer) return null;
                var n: usize = 0;
                var it = RepeatedIntegers.init(list);
                while (it.next() catch return null) |v| {
                    if (f.index.integer.postings.get(v)) |p| n += p.list.items.len;
                }
                return n;
            },
            // A float field answers a range, and an integer field from its
            // sorted copy until a `double_value` reaches it: that index holds
            // no doubles, which a range admits, so reading a range from it
            // then could miss points (the module doc: the index may
            // over-approximate, never miss); the blobs decide.
            .range => |r| switch (f.index) {
                .float => |*fi| return fi.count(r),
                .integer => |*ii| return if (ii.has_double) null else ii.sorted.count(r),
                else => return null,
            },
            .datetime => |r| {
                if (f.index != .datetime) return null;
                return f.index.datetime.sorted.count(microsRange(r).range);
            },
            // No index holds what these ask: the blobs decide, as for an
            // unindexed field.
            .boolean, .values_count, .is_empty, .is_null, .all_empty => return null,
        }
    }

    /// Build the set of points `filter` admits, from the index.
    ///
    /// `bits` is the caller's scratch, one bit per offset up to `bound`
    /// (`Collection.id_space.count()` at the moment of the query -- the
    /// published offset count, *not* `Collection.count()`, which subtracts
    /// tombstones and would exclude the last live offsets: a posting may name
    /// an offset whose row is written but not yet published, and nothing may
    /// score that). Every offset a posting yields is verified against the
    /// point's blob and the whole filter, so the result is exact whatever the
    /// postings have accumulated, except where `exact_postings` makes the
    /// check redundant: a single-condition filter over postings no rewrite
    /// has made stale. Returns null when no `must` condition is
    /// indexed, in which case the caller evaluates blobs directly.
    pub fn select(self: *const Store, filter: *const Filter, bits: []u64, bound: usize) ?Selection {
        // The lock is the one thing a *reader* mutates, like `SearchGuard`.
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
        defer rw.unlockShared();
        const pick = self.cheapestMust(filter) orelse return null;
        // When the picked condition is the whole filter and no posting is
        // stale, a posting *is* the answer: re-reading each blob to confirm it
        // cost as much as scoring the vectors on W12-sel1 at d=1536 (32% of
        // the engine's samples in `splitEntry`, `mem.eql` and
        // `valueMatchesAt`, against 47% in the distance kernel). `has` still
        // runs, so a point whose postings went in before its blob was
        // published is not admitted early.
        const trusted = filter.must_len == 1 and filter.must_not_len == 0 and
            filter.should_len == 0 and self.exact_postings.load(.acquire);
        const words = (bound + 63) / 64;
        std.debug.assert(words <= bits.len);
        @memset(bits[0..words], 0);
        switch (pick.f.index) {
            .float => |*fi| self.admitRange(fi, pick.c.match.range, filter, bits, bound, trusted),
            .integer => |*ii| if (pick.c.match == .range) self.admitRange(&ii.sorted, pick.c.match.range, filter, bits, bound, trusted),
            .datetime => |*di| {
                // Keys stand for instants exactly only without a leap second
                // (`DatetimeIndex`); otherwise every entry is verified.
                const m = microsRange(pick.c.match.datetime);
                self.admitRange(&di.sorted, m.range, filter, bits, bound, trusted and m.exact and !di.leap);
            },
            // A trusted `all` or `any` is decided by the index, as Qdrant's
            // is: a current posting is the point's document, and `all` asks
            // it for every term. A phrase needs the order, which the index
            // does not keep, so it is read from the stored text, as is
            // anything untrusted.
            .text => |ti| {
                const tm = pick.c.match.text;
                // SAFETY: `init` writes every field.
                var tl: TextLists = undefined;
                tl.init(ti, tm);
                const decide = trusted and tm.kind != .phrase;
                // A trusted `all` with scratch for a second set is each
                // term's holders ANDed, masked to the published points.
                // Walking the rarest list and asking `hasAll` of each entry
                // read a document per entry: 4.7 ms a query for two words of
                // sixteen at 100,000 points (W24-wide-sat, 1212).
                if (decide and tm.kind == .all and tl.n_lists == 1 and bits.len >= 2 * words) {
                    const scratch = bits[words .. 2 * words];
                    for (tl.terms[0..tl.n_terms], 0..) |id, i| {
                        if (std.mem.indexOfScalar(u32, tl.terms[0..i], id) != null) continue;
                        const out = if (i == 0) bits[0..words] else scratch;
                        if (i != 0) @memset(scratch, 0);
                        ti.markHolders(id, out, bound);
                        if (i != 0) for (bits[0..words], scratch) |*w, x| {
                            w.* &= x;
                        };
                    }
                    for (bits[0..words], self.published[0..words]) |*w, *pw| w.* &= pw.load(.acquire);
                } else for (tl.lists[0..tl.n_lists]) |l| {
                    for (l) |p| {
                        if (decide) {
                            if (!ti.current(p)) continue;
                            if (tm.kind == .all and !ti.hasAll(p.point, tl.terms[0..tl.n_terms])) continue;
                        }
                        self.admit(filter, bits, bound, decide, p.point);
                    }
                }
            },
            else => {},
        }
        var lists = PostingLists.init(pick.f, pick.c.match);
        while (lists.next()) |p| {
            // A trusted dense posting is its own answer, masked to the
            // published points as `has` masks a list's.
            if (trusted and p.dense.len != 0) {
                for (bits[0..words], p.dense[0..words], self.published[0..words]) |*w, d, *pw| {
                    w.* |= d & pw.load(.acquire);
                }
                continue;
            }
            for (p.list.items) |off| self.admit(filter, bits, bound, trusted, off);
        }
        // The words cover `bound` rounded up: nothing past it is admitted.
        if (bound % 64 != 0) bits[words - 1] &= (@as(u64, 1) << @intCast(bound % 64)) - 1;
        var count: usize = 0;
        for (bits[0..words]) |w| count += @popCount(w);
        return .{ .count = count };
    }

    /// Set the bit of every entry of the sorted index `index` that `r`
    /// admits, through `admit`.
    fn admitRange(self: *const Store, index: anytype, r: anytype, filter: *const Filter, bits: []u64, bound: usize, trusted: bool) void {
        for (index.span(r)) |e| self.admit(filter, bits, bound, trusted, e.off);
        for (index.tail.items) |e| {
            if (r.contains(e.v)) self.admit(filter, bits, bound, trusted, e.off);
        }
    }

    /// Set `off`'s bit if the filter admits it: a trusted index entry needs
    /// only a published blob, any other is verified against the blob.
    inline fn admit(self: *const Store, filter: *const Filter, bits: []u64, bound: usize, trusted: bool, off: u32) void {
        if (off >= bound) return;
        const w = off / 64;
        const m = @as(u64, 1) << @intCast(off % 64);
        if (bits[w] & m != 0) return;
        if (trusted) {
            if (!self.has(off)) return;
        } else if (!self.matches(off, filter)) return;
        bits[w] |= m;
    }

    /// The posting lists one `Match` reads: one for a scalar, several for a
    /// `keywords`/`integers` list.
    const PostingLists = struct {
        f: *const Field,
        m: Match,
        strings: RepeatedStrings,
        integers: RepeatedIntegers,
        done: bool = false,

        /// `postingLen` picked `f` for `m`, so its index is of `m`'s kind.
        fn init(f: *const Field, m: Match) PostingLists {
            const raw: []const u8 = switch (m) {
                .keywords, .integers => |l| l,
                else => &.{},
            };
            return .{ .f = f, .m = m, .strings = RepeatedStrings.init(raw), .integers = RepeatedIntegers.init(raw) };
        }

        fn next(self: *PostingLists) ?*const Postings {
            switch (self.m) {
                .keyword => |k| {
                    if (self.done) return null;
                    self.done = true;
                    return if (self.f.index.keyword.getPtr(k)) |p| p else null;
                },
                .integer => |i| {
                    if (self.done) return null;
                    self.done = true;
                    return if (self.f.index.integer.postings.getPtr(i)) |p| p else null;
                },
                // A float or datetime field's entries are not postings;
                // `select` reads them before this runs.
                // A text field's entries are not postings either.
                .boolean, .range, .datetime, .values_count, .is_empty, .is_null, .all_empty, .text => return null,
                .keywords => {
                    while (self.strings.next() catch return null) |s| {
                        if (self.f.index.keyword.getPtr(s)) |p| return p;
                    }
                    return null;
                },
                .integers => {
                    while (self.integers.next() catch return null) |v| {
                        if (self.f.index.integer.postings.getPtr(v)) |p| return p;
                    }
                    return null;
                },
            }
        }
    };
};

/// A selection bitset: admits the offsets whose bit is set, below `bound`.
///
/// `bound` is the published offset count (`id_space.count()`) the selection
/// was built against. A point published after that (W11 writes during
/// searches) has no bit, and the word it would land in may hold a stale one
/// from an earlier query, so anything past the bound is refused rather than
/// read.
pub const BitsCtx = struct {
    bits: []const u64,
    bound: usize,

    pub fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const BitsCtx = @ptrCast(@alignCast(ctx));
        return node < self.bound and testBit(self.bits, node);
    }
};

pub fn testBit(bits: []const u64, node: u32) bool {
    return bits[node / 64] & (@as(u64, 1) << @intCast(node % 64)) != 0;
}

/// Direct evaluation against the blob, for a filter no posting list answers.
pub const EvalCtx = struct {
    store: *const Store,
    filter: *const Filter,

    pub fn pred(ctx: *const anyopaque, node: u32) bool {
        const self: *const EvalCtx = @ptrCast(@alignCast(ctx));
        return self.store.matches(node, self.filter);
    }
};

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

const pt = @import("payload_testing.zig");
const boundText = pt.boundText;
const entryBytes = pt.entryBytes;
const entry_key = value_mod.entry_key;
const entry_value = value_mod.entry_value;
const keywordFilter = pt.keywordFilter;
const mapBytes = pt.mapBytes;
const testing = std.testing;
const textFilter = pt.textFilter;
const value_double = value_mod.value_double;
const value_integer = value_mod.value_integer;
const value_list = value_mod.value_list;
const value_string = value_mod.value_string;
const wire = @import("../wire.zig");

test "a payload round-trips as the bytes it arrived as, and a bare upsert clears it" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    const a = entryBytes(&e1, "a", value_string, "keyword_7");
    const b = entryBytes(&e2, "n", value_integer, -3);
    try store.set(testing.allocator, 2, mapBytes(&m, &.{ a, b }), 3);
    try testing.expect(store.has(2));
    try testing.expect(!store.has(1));
    try testing.expectEqual(@as(usize, 1), store.with_payload);

    var it = BlobIterator.init(store.get(2));
    try testing.expectEqualSlices(u8, a, it.next().?);
    try testing.expectEqualSlices(u8, b, it.next().?);
    try testing.expect(it.next() == null);

    // Overwrite with nothing: gone, as a Qdrant upsert without a payload does.
    try store.set(testing.allocator, 2, &.{}, 3);
    try testing.expect(!store.has(2));
    try testing.expectEqual(@as(usize, 0), store.with_payload);
    try testing.expectEqual(@as(usize, 0), store.get(2).len);
}

test "payload blocks: values reaching the threshold, verified, and overlapping float runs" {
    const n = 40;
    var store = try Store.init(testing.allocator, n);
    defer store.deinit(testing.allocator);
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    var m: [256]u8 = undefined;
    // `k`: "big" on 30 points, "mid" on 8, "tiny" on 2. `x`: the offset.
    for (0..n) |i| {
        const kw: []const u8 = if (i < 30) "big" else if (i < 38) "mid" else "tiny";
        const a = entryBytes(&e1, "k", value_string, kw);
        const b = entryBytes(&e2, "x", value_double, @as(f64, @floatFromInt(i)));
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{ a, b }), 3);
    }
    try store.createIndex(testing.allocator, "k", .keyword, n);
    // A stale posting: point 0 is "mid" now, so "big"'s block drops it and
    // "mid"'s takes it.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{
        entryBytes(&e1, "k", value_string, "mid"),
        entryBytes(&e2, "x", value_double, @as(f64, 0)),
    }), 3);
    try store.createIndex(testing.allocator, "x", .float, n);

    const Sink = struct {
        got: std.ArrayList([]u32) = .empty,
        pub fn block(self: *@This(), points: []const u32) !void {
            try self.got.append(testing.allocator, try testing.allocator.dupe(u32, points));
        }
    };
    var sink: Sink = .{};
    defer {
        for (sink.got.items) |b| testing.allocator.free(b);
        sink.got.deinit(testing.allocator);
    }
    // Threshold 8, at most 30 postings a block.
    try store.forEachPayloadBlock(testing.allocator, 8, 30, &sink);
    const got = sink.got.items;
    // `k` first, by name: "big" (30 postings, 29 verified) and "mid" (9).
    // "tiny" is under the threshold.
    // The two values come in the map's order.
    try testing.expect(got.len >= 2);
    const big = if (got[0].len == 29) got[0] else got[1];
    const mid = if (got[0].len == 29) got[1] else got[0];
    try testing.expectEqual(@as(usize, 29), big.len);
    try testing.expectEqual(@as(u32, 1), big[0]);
    try testing.expectEqual(@as(usize, 9), mid.len);
    try testing.expectEqual(@as(u32, 0), mid[0]);
    try testing.expectEqual(@as(u32, 30), mid[1]);
    // Then `x`: runs of 4 over 40 values, each block two runs, overlapping.
    const floats = got[2..];
    try testing.expectEqual(@as(usize, 9), floats.len);
    for (floats, 0..) |b, k| {
        try testing.expectEqual(@as(usize, 8), b.len);
        try testing.expectEqual(@as(u32, @intCast(4 * k)), b[0]);
    }
}

test "the index selects exactly the matching points, whether built before or after the writes" {
    var store = try Store.init(testing.allocator, 128);
    defer store.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    var nbuf: [16]u8 = undefined;
    // 64 points, keyword `a` = "k<i % 4>", indexed after the first half.
    for (0..64) |i| {
        if (i == 32) try store.createIndex(testing.allocator, "a", .keyword, 32);
        const s = try std.mem.print(&nbuf, "k{d}", .{i % 4});
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "a", value_string, s)}), 3);
    }
    var bits: [2]u64 = undefined;
    const sel = store.select(&keywordFilter("a", "k1"), &bits, 64).?;
    try testing.expectEqual(@as(usize, 16), sel.count);
    for (0..64) |i| try testing.expectEqual(i % 4 == 1, testBit(&bits, @intCast(i)));

    // A value nobody has: an empty selection, not null.
    try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "k9"), &bits, 64).?.count);
    // An unindexed key: null, so the caller evaluates blobs.
    try testing.expect(store.select(&keywordFilter("zzz", "k1"), &bits, 64) == null);
    // A bound below the postings: offsets past it are not admitted.
    try testing.expectEqual(@as(usize, 4), store.select(&keywordFilter("a", "k1"), &bits, 16).?.count);

    // The same kind again is a no-op; another kind on the name is refused.
    try store.createIndex(testing.allocator, "a", .keyword, 64);
    try testing.expectError(error.IndexKindMismatch, store.createIndex(testing.allocator, "a", .integer, 64));
    try testing.expectEqual(@as(usize, 1), store.fields.items.len);
}

test "a text field and a keyword field refuse each other's name, and a text field selects nothing" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [64]u8 = undefined;
    var e: [32]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "k1")}), 3);
    try store.createTextIndex(testing.allocator, "t", .{}, 1, &deleted);
    try store.createIndex(testing.allocator, "a", .keyword, 1);
    try testing.expectError(error.IndexKindMismatch, store.createIndex(testing.allocator, "t", .keyword, 1));
    try testing.expectError(error.IndexKindMismatch, store.createTextIndex(testing.allocator, "a", .{}, 1, &deleted));
    try testing.expectEqual(Kind.text, store.field("t").?.kind());
    try testing.expectEqual(Kind.keyword, store.field("a").?.kind());
    // A keyword match on the text field has no posting list to read.
    var bits: [1]u64 = undefined;
    try testing.expect(store.select(&keywordFilter("t", "k1"), &bits, 1) == null);
}

test "a full-text match reads an indexed field with the index's tokenizer, and the index selects its candidates" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [96]u8 = undefined;
    const docs = [_][]const u8{ "the runners running", "a quiet morning run", "nothing here", "running late again" };
    for (docs, 0..) |d, i| try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "t", value_string, d)}), 3);
    for (docs, 0..) |d, i| try store.set(testing.allocator, @intCast(i + 4), mapBytes(&m, &.{entryBytes(&e, "u", value_string, d)}), 3);
    var bits: [1]u64 = undefined;

    // Unindexed: the default tokenizer, no stemming, read from the blobs.
    var unindexed = textFilter("t", "running", .all);
    store.bindText(&unindexed);
    try testing.expect(store.select(&unindexed, &bits, 8) == null);
    try testing.expect(store.matches(0, &unindexed));
    try testing.expect(!store.matches(1, &unindexed));
    try testing.expect(store.matches(3, &unindexed));

    // Indexed with the English stemmer: "running" is "run", in both sides.
    try store.createTextIndex(testing.allocator, "t", .{ .english_stemmer = true, .scoring = false, .phrase_matching = true }, 8, &deleted);
    var stemmed = textFilter("t", "running", .all);
    store.bindText(&stemmed);
    try testing.expect(stemmed.must[0].match.text.opts.english_stemmer);
    const sel = store.select(&stemmed, &bits, 8).?;
    try testing.expectEqual(@as(usize, 3), sel.count);
    for (0..8) |i| try testing.expectEqual(i == 0 or i == 1 or i == 3, testBit(&bits, @intCast(i)));
    // The field `u` is not indexed: the condition binds nothing there.
    var other = textFilter("u", "running", .all);
    store.bindText(&other);
    try testing.expect(!other.must[0].match.text.opts.english_stemmer);

    // `any` reads every token's postings, a phrase the rarest token's, and
    // each candidate is decided on its text.
    try testing.expectEqual(@as(usize, 2), store.select(&boundText(&store, "t", "late quiet", .any), &bits, 8).?.count);
    try testing.expectEqual(@as(usize, 1), store.select(&boundText(&store, "t", "running late", .phrase), &bits, 8).?.count);
    try testing.expectEqual(@as(usize, 0), store.select(&boundText(&store, "t", "late running", .phrase), &bits, 8).?.count);
    // A token the index has never seen: an empty selection.
    try testing.expectEqual(@as(usize, 0), store.select(&boundText(&store, "t", "running zebra", .all), &bits, 8).?.count);

    // A rewrite: the old document's tokens no longer match it.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "walking")}), 3);
    try testing.expectEqual(@as(usize, 2), store.select(&stemmed, &bits, 8).?.count);
    try testing.expect(!testBit(&bits, 0));
}

/// `{ key: [s, ...] }`.
fn stringsEntry(buf: []u8, key: []const u8, strings: []const []const u8) []const u8 {
    var w = wire.Writer.init(buf);
    w.writeStringField(entry_key, key) catch @panic("test entry exceeds its buffer");
    const val = w.beginNested(entry_value, 2) catch @panic("test entry exceeds its buffer");
    const list = w.beginNested(value_list, 2) catch @panic("test entry exceeds its buffer");
    for (strings) |str| {
        const v = w.beginNested(1, 2) catch @panic("test entry exceeds its buffer");
        w.writeStringField(value_string, str) catch @panic("test entry exceeds its buffer");
        w.endNested(v) catch @panic("test entry exceeds its buffer");
    }
    w.endNested(list) catch @panic("test entry exceeds its buffer");
    w.endNested(val) catch @panic("test entry exceeds its buffer");
    return w.written();
}

test "an array of strings: one string at a time unindexed, one document indexed, as Qdrant reads each" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [256]u8 = undefined;
    var e: [192]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{stringsEntry(&e, "t", &.{ "red apple", "green pear" })}), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{stringsEntry(&e, "t", &.{"red pear"})}), 3);
    var bits: [1]u64 = undefined;

    // Unindexed (`ValueChecker` per element): "apple pear" is in no one string.
    try testing.expect(!store.matches(0, &boundText(&store, "t", "apple pear", .all)));
    try testing.expect(store.matches(0, &boundText(&store, "t", "green pear", .phrase)));

    try store.createTextIndex(testing.allocator, "t", .{ .scoring = false, .phrase_matching = true }, 2, &deleted);
    // Indexed: the array is one document, so "apple pear" holds across its
    // elements, but a phrase does not run from one into the next.
    const all = boundText(&store, "t", "apple pear", .all);
    try testing.expect(store.matches(0, &all));
    try testing.expect(!store.matches(1, &all));
    try testing.expect(!store.matches(0, &boundText(&store, "t", "apple green", .phrase)));
    // The index decides it alike (nothing rewritten, so trusted) ...
    try testing.expect(store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 1), store.select(&all, &bits, 2).?.count);
    try testing.expect(testBit(&bits, 0));
    try testing.expectEqual(@as(usize, 2), store.select(&boundText(&store, "t", "apple pear", .any), &bits, 2).?.count);
    try testing.expectEqual(@as(usize, 0), store.select(&boundText(&store, "t", "apple green", .phrase), &bits, 2).?.count);
    // ... and once a rewrite makes it untrusted, from the stored text.
    try store.set(testing.allocator, 1, mapBytes(&m, &.{stringsEntry(&e, "t", &.{ "pear", "apple" })}), 3);
    try testing.expect(!store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 2), store.select(&all, &bits, 2).?.count);
}

test "a phrase on a text index without positions matches nothing, as in Qdrant" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 8);
    defer deleted.deinit(testing.allocator);
    var m: [128]u8 = undefined;
    var e: [96]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "t", value_string, "green pear")}), 3);
    var bits: [1]u64 = undefined;
    try testing.expect(store.matches(0, &boundText(&store, "t", "green pear", .phrase)));
    // `phrase_matching` off, as Qdrant's default and its BM25 index leave it.
    try store.createTextIndex(testing.allocator, "t", .{}, 1, &deleted);
    const phrase = boundText(&store, "t", "green pear", .phrase);
    try testing.expect(!store.matches(0, &phrase));
    try testing.expectEqual(@as(usize, 0), store.select(&phrase, &bits, 1).?.count);
    // `all` and `any` need no positions.
    try testing.expectEqual(@as(usize, 1), store.select(&boundText(&store, "t", "pear green", .all), &bits, 1).?.count);
}

test "an overwrite leaves a stale posting that verification drops" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "old")}), 3);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "new")}), 3);
    var bits: [1]u64 = undefined;
    // The "old" posting still names offset 0; the blob says otherwise.
    try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "old"), &bits, 1).?.count);
    try testing.expectEqual(@as(usize, 1), store.select(&keywordFilter("a", "new"), &bits, 1).?.count);
    // A point whose payload was cleared drops out of every selection.
    try store.set(testing.allocator, 0, &.{}, 3);
    try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "new"), &bits, 1).?.count);
}

test "postings stay exact until a payload is rewritten, and select trusts them only then" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    try store.createIndex(testing.allocator, "b", .keyword, 0);
    var m: [128]u8 = undefined;
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    // Append-only: 0 is (x, y), 1 is (x, z), 2 has no payload.
    try store.set(testing.allocator, 0, mapBytes(&m, &.{
        entryBytes(&e1, "a", value_string, "x"), entryBytes(&e2, "b", value_string, "y"),
    }), 3);
    try store.set(testing.allocator, 1, mapBytes(&m, &.{
        entryBytes(&e1, "a", value_string, "x"), entryBytes(&e2, "b", value_string, "z"),
    }), 3);
    try store.set(testing.allocator, 2, &.{}, 3);
    try testing.expect(store.exact_postings.load(.acquire));
    var bits: [1]u64 = undefined;
    try testing.expectEqual(@as(usize, 2), store.select(&keywordFilter("a", "x"), &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b11), bits[0]);
    // Two conditions: the postings answer one of them, so the blobs still
    // decide, and only point 0 satisfies both.
    var both = keywordFilter("a", "x");
    try both.add(.must, .{ .key = "b", .match = .{ .keyword = "y" } });
    try testing.expectEqual(@as(usize, 1), store.select(&both, &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b01), bits[0]);
    // A must_not is not answered by a posting either.
    var not_y = keywordFilter("a", "x");
    try not_y.add(.must_not, .{ .key = "b", .match = .{ .keyword = "y" } });
    try testing.expectEqual(@as(usize, 1), store.select(&not_y, &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b10), bits[0]);

    // Rewriting 1 leaves its "x" posting stale: from here the blobs decide.
    try store.set(testing.allocator, 1, mapBytes(&m, &.{entryBytes(&e1, "a", value_string, "w")}), 3);
    try testing.expect(!store.exact_postings.load(.acquire));
    try testing.expectEqual(@as(usize, 1), store.select(&keywordFilter("a", "x"), &bits, 3).?.count);
    try testing.expectEqual(@as(u64, 0b01), bits[0]);
}

test "a dense posting answers as its list does, and only for published points" {
    var store = try Store.init(testing.allocator, 4096);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    var m: [64]u8 = undefined;
    var e: [32]u8 = undefined;
    // 200 points of "dense", past capacity / 32, and 4 of "sparse".
    var off: u32 = 0;
    while (off < 204) : (off += 1) {
        const v = if (off < 200) "dense" else "sparse";
        try store.set(testing.allocator, off, mapBytes(&m, &.{entryBytes(&e, "a", value_string, v)}), 3);
    }
    const field = &store.fields.items[0];
    try testing.expect(field.index.keyword.get("dense").?.dense.len != 0);
    try testing.expectEqual(@as(usize, 0), field.index.keyword.get("sparse").?.dense.len);
    var bits: [64]u64 = undefined;
    try testing.expectEqual(@as(usize, 200), store.select(&keywordFilter("a", "dense"), &bits, 204).?.count);
    try testing.expectEqual(~@as(u64, 0), bits[0]);
    try testing.expectEqual(@as(u64, 0xff), bits[3]);
    try testing.expectEqual(@as(usize, 4), store.select(&keywordFilter("a", "sparse"), &bits, 204).?.count);
    // Indexed but not yet published: the dense answer leaves it out, as
    // `has` leaves a list's out.
    const blob = mapBytes(&m, &.{entryBytes(&e, "a", value_string, "dense")});
    var framed: [64]u8 = undefined;
    const n = writeVarint(&framed, blob.len);
    @memcpy(framed[n..][0..blob.len], blob);
    try store.indexBlob(testing.allocator, 300, framed[0 .. n + blob.len]);
    try testing.expectEqual(@as(usize, 200), store.select(&keywordFilter("a", "dense"), &bits, 301).?.count);
    // A bound below the points cuts the answer at the bound.
    try testing.expectEqual(@as(usize, 70), store.select(&keywordFilter("a", "dense"), &bits, 70).?.count);
    try testing.expectEqual(@as(u64, 0x3f), bits[1]);
}

test "a first payload keeps the postings exact; a clear or a merge does not" {
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    // Clearing a published payload.
    {
        var store = try Store.init(testing.allocator, 4);
        defer store.deinit(testing.allocator);
        try store.createIndex(testing.allocator, "a", .keyword, 0);
        try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "x")}), 3);
        try testing.expect(store.exact_postings.load(.acquire));
        try store.set(testing.allocator, 0, &.{}, 3);
        try testing.expect(!store.exact_postings.load(.acquire));
        var bits: [1]u64 = undefined;
        try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "x"), &bits, 1).?.count);
    }
    // Merging over a published payload.
    {
        var store = try Store.init(testing.allocator, 4);
        defer store.deinit(testing.allocator);
        try store.createIndex(testing.allocator, "a", .keyword, 0);
        try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "x")}), 3);
        try store.merge(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "y")}), 3);
        try testing.expect(!store.exact_postings.load(.acquire));
        var bits: [1]u64 = undefined;
        try testing.expectEqual(@as(usize, 0), store.select(&keywordFilter("a", "x"), &bits, 1).?.count);
        try testing.expectEqual(@as(usize, 1), store.select(&keywordFilter("a", "y"), &bits, 1).?.count);
    }
}

test "a refused oversized payload leaves the postings exact, by set or by merge" {
    var m: [128]u8 = undefined;
    var e: [64]u8 = undefined;
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "a", .keyword, 0);
    try store.set(testing.allocator, 0, mapBytes(&m, &.{entryBytes(&e, "a", value_string, "x")}), 3);
    // One entry of `max_blob` bytes, past it once framed. Its contents are
    // never read: the size alone refuses it.
    const big = try testing.allocator.alloc(u8, max_blob + 8);
    defer testing.allocator.free(big);
    @memset(big, 0);
    var w = wire.Writer.init(big);
    try w.tag(3, .length_delimited);
    try w.varint(max_blob);
    const entries = big[0 .. w.pos + max_blob];
    try testing.expectError(error.PayloadTooLarge, store.set(testing.allocator, 0, entries, 3));
    try testing.expectError(error.PayloadTooLarge, store.merge(testing.allocator, 0, entries, 3));
    try testing.expect(store.exact_postings.load(.acquire));
}

test "SetPayload merges by key and indexes the merged values" {
    var store = try Store.init(testing.allocator, 8);
    defer store.deinit(testing.allocator);
    try store.createIndex(testing.allocator, "n", .integer, 0);
    var m: [256]u8 = undefined;
    var e1: [64]u8 = undefined;
    var e2: [64]u8 = undefined;
    try store.set(testing.allocator, 3, mapBytes(&m, &.{
        entryBytes(&e1, "a", value_string, "red"),
        entryBytes(&e2, "n", value_integer, 1),
    }), 3);
    // Set `n` to 2 and add `c`: `a` survives, `n` is replaced, `c` appended.
    var e3: [64]u8 = undefined;
    var e4: [64]u8 = undefined;
    try store.merge(testing.allocator, 3, mapBytes(&m, &.{
        entryBytes(&e3, "n", value_integer, 2),
        entryBytes(&e4, "c", value_string, "z"),
    }), 3);
    try testing.expect(store.matches(3, &keywordFilter("a", "red")));
    try testing.expect(store.matches(3, &keywordFilter("c", "z")));
    var f1 = Filter{};
    try f1.add(.must, .{ .key = "n", .match = .{ .integer = 1 } });
    var f2 = Filter{};
    try f2.add(.must, .{ .key = "n", .match = .{ .integer = 2 } });
    try testing.expect(!store.matches(3, &f1));
    try testing.expect(store.matches(3, &f2));
    var bits: [1]u64 = undefined;
    try testing.expectEqual(@as(usize, 1), store.select(&f2, &bits, 4).?.count);
    try testing.expectEqual(@as(usize, 0), store.select(&f1, &bits, 4).?.count);
    // Exactly three entries, `a` first as it was stored.
    var it = BlobIterator.init(store.get(3));
    var n: usize = 0;
    while (it.next()) |entry| : (n += 1) {
        const kv = splitEntry(entry).?;
        const want: []const u8 = switch (n) {
            0 => "a",
            1 => "n",
            2 => "c",
            else => unreachable,
        };
        try testing.expectEqualStrings(want, kv.key);
    }
    try testing.expectEqual(@as(usize, 3), n);
}

test "blobs cross chunk boundaries without moving what readers hold" {
    var store = try Store.init(testing.allocator, 4);
    defer store.deinit(testing.allocator);
    // One entry of ~half a chunk, written three times: the third opens a
    // second chunk, and the first two stay readable where they were.
    const big = try testing.allocator.alloc(u8, chunk_size / 2 - 64);
    defer testing.allocator.free(big);
    @memset(big, 'x');
    const ebuf = try testing.allocator.alloc(u8, big.len + 64);
    defer testing.allocator.free(ebuf);
    var w = wire.Writer.init(ebuf);
    try w.writeStringField(entry_key, "blob");
    const val = try w.beginNested(entry_value, 4);
    try w.writeStringField(value_string, big);
    try w.endNested(val);
    const entry = w.written();
    const mbuf = try testing.allocator.alloc(u8, entry.len + 16);
    defer testing.allocator.free(mbuf);
    const map = mapBytes(mbuf, &.{entry});
    try store.set(testing.allocator, 0, map, 3);
    const first = store.get(0);
    try store.set(testing.allocator, 1, map, 3);
    try store.set(testing.allocator, 2, map, 3);
    try testing.expectEqual(@as(usize, 2), store.chunk_count);
    try testing.expectEqual(first.ptr, store.get(0).ptr);
    var it = BlobIterator.init(store.get(2));
    try testing.expectEqualSlices(u8, entry, it.next().?);
}

test "a trusted all match ANDs its terms' holders when given scratch, and selects what the per-entry check selects" {
    var store = try Store.init(testing.allocator, 200);
    defer store.deinit(testing.allocator);
    var deleted = try std.bit_set.Dynamic.initEmpty(testing.allocator, 200);
    defer deleted.deinit(testing.allocator);
    var m: [256]u8 = undefined;
    var e: [200]u8 = undefined;
    var doc: [96]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    try store.createTextIndex(testing.allocator, "t", .{}, 200, &deleted);
    for (0..130) |i| {
        var len: usize = 0;
        for (0..4) |_| len += (try std.fmt.bufPrint(doc[len..], "w_{d} ", .{rnd.uintLessThan(u32, 4)})).len;
        try store.set(testing.allocator, @intCast(i), mapBytes(&m, &.{entryBytes(&e, "t", value_string, doc[0..len])}), 3);
    }
    // SAFETY: `select` clears the words it reads.
    var two: [8]u64 = undefined;
    // SAFETY: as above.
    var one: [3]u64 = undefined;
    const queries = [_][]const u8{ "w_1 w_2", "w_2", "w_1 w_1 w_3", "w_0 w_1 w_2 w_3", "w_9", "w_1 w_9" };
    for (0..2) |round| {
        for (queries) |q| {
            const f = boundText(&store, "t", q, .all);
            const a = store.select(&f, &one, 130).?;
            const b = store.select(&f, &two, 130).?;
            try testing.expectEqual(a.count, b.count);
            try testing.expectEqualSlices(u64, one[0..3], two[0..3]);
            if (round == 0 and std.mem.eql(u8, q, "w_2")) try testing.expect(a.count > 0);
        }
        // A cleared payload leaves its postings behind while they stay
        // trusted, so the holders must skip the stale ones.
        if (round == 0) for (0..40) |i| store.forgetPoint(@intCast(i * 3));
        try testing.expect(store.exact_postings.load(.acquire));
        try testing.expect(store.field("t").?.index.text.stale_postings > 0);
    }
}
