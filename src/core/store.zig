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

const Condition = filter_mod.Condition;
const Field = field_index_mod.Field;
const Filter = filter_mod.Filter;
const FloatEntry = field_index_mod.FloatEntry;
const KeyElem = value_mod.KeyElem;
const KeyKinds = filter_mod.KeyKinds;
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
const framedTotal = value_mod.framedTotal;
const len_bits = value_mod.len_bits;
const len_mask = value_mod.len_mask;
const max_blob = value_mod.max_blob;
const max_path_steps = path_mod.max_path_steps;
const max_text_query_tokens = filter_mod.max_text_query_tokens;
const microsRange = field_index_mod.microsRange;
const parsePath = path_mod.parsePath;
const settle = field_index_mod.settle;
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
    // Bound filters outlive the index lock. Keep interned stopword sets
    // valid until the last collection reader releases its handle.
    stopwords: std.StringHashMapUnmanaged(void) = .empty,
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
        var it = self.stopwords.keyIterator();
        while (it.next()) |key| alloc.free(key.*);
        self.stopwords.deinit(alloc);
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

    /// Bind index-specific tokenization and numeric conversions once per filter.
    pub fn bindIndexes(self: *const Store, filter: *Filter) void {
        const rw: *RwLock = @constCast(&self.index_lock);
        rw.lockShared();
        defer rw.unlockShared();
        if (filter.node_count != 0) {
            var steps: [max_path_steps + 1]PathStep = undefined;
            self.bindGroup(filter, 0, filter.node_count, &steps, 0);
            return;
        }
        for ([_]struct { []Condition, usize }{
            .{ &filter.must, filter.must_len },
            .{ &filter.must_not, filter.must_not_len },
            .{ &filter.should, filter.should_len },
        }) |arr| {
            for (arr[0][0..arr[1]]) |*c| {
                self.bindField(c, c.key, filter.restOf(c.*));
            }
        }
    }

    fn bindField(self: *const Store, c: *Condition, first: []const u8, rest: []const PathStep) void {
        const f = self.fieldAt(first, rest) orelse return;
        c.per_element = f.nested;
        c.tenant = f.tenant;
        c.indexed = switch (c.match) {
            .keyword, .keywords, .prefix, .except_keywords => f.index == .keyword or f.index == .uuid,
            .integer, .integers, .except_integers => f.index == .integer and f.index.integer.mode != .range_only,
            .range => f.index == .float or (f.index == .integer and f.index.integer.mode != .lookup_only),
            .text => |tm| f.index == .text and (tm.kind != .phrase or f.index.text.opts.phrase_matching),
            .boolean => f.index == .boolean,
            .geo => f.index == .geo,
            .datetime => f.index == .datetime,
            .substring => false,
            else => true,
        };
        if (f.index == .integer) c.integer_mode = f.index.integer.mode;
        if (f.index == .text and c.match == .text) {
            c.match.text.opts = f.index.text.opts;
            c.match.text.indexed = true;
        }
    }

    // Nested predicates evaluate relative paths, but their indexes
    // are registered on the full path, including every enclosing array.
    fn bindGroup(self: *const Store, filter: *Filter, start: u8, end: u8, steps: []PathStep, depth: usize) void {
        var i = start;
        while (i < end) {
            const node = filter.nodes[i];
            defer i = node.end;
            switch (node.test_value) {
                .group, .minimum => self.bindGroup(filter, i + 1, node.end, steps, depth),
                .ids, .vector, .slice => {},
                .nested, .field => |slot| {
                    const c = &filter.must[slot];
                    const rest = filter.restOf(c.*);
                    const len = depth + 1 + rest.len;
                    if (len > steps.len) continue; // too deep to have an index
                    steps[depth] = .{ .key = c.key };
                    @memcpy(steps[depth + 1 .. len], rest);
                    if (node.test_value == .nested) {
                        self.bindGroup(filter, i + 1, node.end, steps, len);
                    } else self.bindField(c, steps[0].key, steps[1..len]);
                },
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
        const mark = self.checkpoint();
        errdefer self.rewind(alloc, mark);
        const dst = try self.stage(alloc, entries, map_field);
        try self.commitBlob(alloc, offset, dst);
    }

    /// Only the writer can reach bytes beyond this cursor until publication.
    pub const Checkpoint = struct { chunks: usize, used: usize };

    pub fn checkpoint(self: *const Store) Checkpoint {
        return .{ .chunks = self.chunk_count, .used = self.used };
    }

    pub fn rewind(self: *Store, alloc: std.mem.Allocator, mark: Checkpoint) void {
        for (self.chunks[mark.chunks..self.chunk_count]) |*chunk| {
            const base = chunk.swap(null, .monotonic).?;
            alloc.free(base[0..chunk_size]);
        }
        self.chunk_count = mark.chunks;
        self.used = mark.used;
    }

    pub fn stage(self: *Store, alloc: std.mem.Allocator, entries: []const u8, map_field: u32) !Reserved {
        const total = try framedTotal(entries, map_field);
        if (total == 0) return .{};
        const dst = try self.reserve(alloc, total);
        var pos: usize = 0;
        var it = WireEntries.init(entries, map_field);
        while (try it.next()) |e| {
            pos += writeVarint(dst.bytes[pos..], e.len);
            @memcpy(dst.bytes[pos..][0..e.len], e);
            pos += e.len;
        }
        std.debug.assert(pos == total);
        return dst;
    }

    /// `SetPayload`: merge the entries in `entries` over the existing payload,
    /// replacing values under the same key and keeping the rest.
    pub fn merge(self: *Store, alloc: std.mem.Allocator, offset: u32, entries: []const u8, map_field: u32) !void {
        try self.mergeBatch(alloc, &.{offset}, .{ .entries = entries, .field = map_field });
    }

    /// Prepare all new blobs before publishing any replacements. The caller
    /// serializes writers from selection through publication.
    pub fn mergeBatch(self: *Store, alloc: std.mem.Allocator, offsets: []const u32, patch: @import("payload_merge.zig").Patch) !void {
        _ = try framedTotal(patch.entries, patch.field);
        var one: [1]Reserved = undefined;
        const staged = if (offsets.len == 1) &one else try alloc.alloc(Reserved, offsets.len);
        defer if (offsets.len != 1) alloc.free(staged);
        const mark = self.checkpoint();
        errdefer self.rewind(alloc, mark);
        for (offsets, staged) |off, *dest| dest.* = try self.stageMerge(alloc, off, patch);
        const indexed = self.fields.items.len != 0;
        if (indexed) self.index_lock.lock();
        defer if (indexed) self.index_lock.unlock();
        if (indexed) for (offsets, staged) |off, item| try self.prepareIndexes(alloc, off, item.bytes);
        for (offsets, staged) |off, item| self.commitReplacement(off, item);
    }

    fn stageMerge(self: *Store, alloc: std.mem.Allocator, offset: u32, patch: @import("payload_merge.zig").Patch) !Reserved {
        var framed: std.ArrayList(u8) = .empty;
        defer framed.deinit(alloc);
        try patch.apply(alloc, self.get(offset), &framed);
        if (framed.items.len > max_blob) return error.PayloadTooLarge;
        if (framed.items.len == 0) return .{};
        const dst = try self.reserve(alloc, framed.items.len);
        @memcpy(dst.bytes, framed.items);
        return dst;
    }

    /// Replace `offset`'s payload with an already framed blob.
    pub fn setFramed(self: *Store, alloc: std.mem.Allocator, offset: u32, framed: []const u8) !void {
        if (framed.len > max_blob) return error.PayloadTooLarge;
        const mark = self.checkpoint();
        errdefer self.rewind(alloc, mark);
        const dst = if (framed.len == 0) Reserved{} else try self.reserve(alloc, framed.len);
        @memcpy(dst.bytes, framed);
        try self.commitBlob(alloc, offset, dst);
    }

    fn commitBlob(self: *Store, alloc: std.mem.Allocator, offset: u32, dst: Reserved) !void {
        const indexed = self.fields.items.len != 0;
        if (indexed) self.index_lock.lock();
        defer if (indexed) self.index_lock.unlock();
        if (indexed) try self.prepareIndexes(alloc, offset, dst.bytes);
        self.commitReplacement(offset, dst);
    }

    pub const Reserved = struct { bytes: []u8 = &.{}, offset: u64 = 0 };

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
    /// exact. The index lock excludes readers until publication.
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

    /// Hold index_lock exclusively from the first preparation through
    /// the last commit. Scalar postings are hints. If preparation fails
    /// they must be checked against the unchanged blobs. Text statistics
    /// are exact, so cancel every pending document across all fields.
    pub fn prepareIndexes(self: *Store, alloc: std.mem.Allocator, offset: u32, blob: []const u8) !void {
        if (blob.len == 0) return;
        errdefer self.exact_postings.store(false, .release);
        errdefer for (self.fields.items) |*f| f.cancelPending();
        for (self.fields.items) |*f| try f.prepareBlob(alloc, offset, blob);
    }

    pub fn commitReplacement(self: *Store, offset: u32, dst: Reserved) void {
        self.noteRewrite(offset);
        for (self.fields.items) |*f| f.commitBlob(offset, dst.bytes.len != 0);
        self.publish(offset, (dst.offset << len_bits) | @as(u64, dst.bytes.len));
    }

    /// Drop `offset`'s documents from every text index: its payload was
    /// cleared, or the point deleted. The keyword and integer postings are
    /// hints and keep theirs (the module doc); BM25's statistics cannot.
    pub fn forgetPoint(self: *Store, offset: u32) void {
        if (self.fields.items.len == 0) return;
        self.index_lock.lock();
        defer self.index_lock.unlock();
        for (self.fields.items) |*f| f.commitBlob(offset, false);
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
            if (f.index == .text and f.index.text.opts.eql(opts)) return;
        }
        var owned = opts;
        if (opts.custom.len > 0) {
            if (self.stopwords.getKey(opts.custom)) |key| owned.custom = key else {
                const copy = try alloc.dupe(u8, opts.custom);
                errdefer alloc.free(copy);
                try self.stopwords.put(alloc, copy, {});
                owned.custom = copy;
            }
        }
        const ti = try alloc.create(text.TextIndex);
        ti.* = text.TextIndex.init(alloc, owned);
        var f = Field.init(alloc, name, .{ .text = ti }, self.slots.len) catch |e| {
            ti.deinit();
            alloc.destroy(ti);
            return e;
        };
        f.nested = opts.nested;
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
            try f.prepareBlob(alloc, off, blob);
            f.commitBlob(off, true);
        }
        self.index_lock.lock();
        defer self.index_lock.unlock();
        // Replace only after a successful backfill. Readers keep the old
        // index until this exclusive lock has drained all outstanding uses.
        for (self.fields.items) |*old| {
            if (!old.hasPath(f.first, f.steps)) continue;
            old.deinit(alloc);
            old.* = f.*;
            return;
        }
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

    /// The caller holds the writer lock. Drain readers before freeing postings.
    pub fn dropField(self: *Store, alloc: std.mem.Allocator, name: []const u8) PathError!void {
        var buf: [max_path_steps]PathStep = undefined;
        const p = try parsePath(name, &buf);
        self.index_lock.lock();
        defer self.index_lock.unlock();
        for (self.fields.items, 0..) |*f, i| {
            if (f.hasPath(p.first, buf[0..p.steps])) {
                var old = self.fields.orderedRemove(i);
                old.deinit(alloc);
                return;
            }
        }
    }

    fn fieldPath(self: *const Store, name: []const u8) PathError!?*const Field {
        var buf: [max_path_steps]PathStep = undefined;
        const p = try parsePath(name, &buf);
        return self.fieldAt(p.first, buf[0..p.steps]);
    }

    pub fn fieldAt(self: *const Store, first: []const u8, rest: []const PathStep) ?*const Field {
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
        return .{ .strings = f.index == .keyword, .integers = f.index == .integer and f.index.integer.mode != .range_only };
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
                .integer => |*ii| if (ii.mode == .range_only) return false else ii.postings.getPtr(n),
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
            .integer => |*ii| if (ii.mode == .lookup_only) null else .integer,
            .float => .float,
            .datetime => .datetime,
            .geo, .keyword, .uuid, .boolean, .text => null,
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
            .integer => |*ii| if (ii.mode == .lookup_only) return false else visitor.entries(.integer, .{ .float = .{ .sorted = ii.sorted.sorted.items, .tail = ii.sorted.tail.items } }),
            .float => |*fi| visitor.entries(.float, .{ .float = .{ .sorted = fi.sorted.items, .tail = fi.tail.items } }),
            .datetime => |*di| visitor.entries(.datetime, .{ .micros = .{ .sorted = di.sorted.sorted.items, .tail = di.sorted.tail.items } }),
            .geo, .keyword, .uuid, .boolean, .text => return false,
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
                .geo, .keyword, .uuid, .boolean, .text => {},
            }
            return;
        }
    }

    /// `CreateFieldIndex`: index `name` as `kind` over the `count` points
    /// stored so far, and every point written from now on. Idempotent for the
    /// same type and options. A changed definition rebuilds the field.
    pub fn createIndex(self: *Store, alloc: std.mem.Allocator, name: []const u8, kind: ScalarKind, count: usize) !void {
        return self.createIndexWithMode(alloc, name, kind, count, .both, null);
    }

    pub fn createIndexWithMode(self: *Store, alloc: std.mem.Allocator, name: []const u8, kind: ScalarKind, count: usize, mode: value_mod.IntegerMode, deleted: ?*const std.bit_set.Dynamic) !void {
        return self.createScopedIndex(alloc, name, kind, count, mode, deleted, false, false);
    }

    pub fn createScopedIndex(self: *Store, alloc: std.mem.Allocator, name: []const u8, kind: ScalarKind, count: usize, mode: value_mod.IntegerMode, deleted: ?*const std.bit_set.Dynamic, nested: bool, tenant: bool) !void {
        if (try self.fieldPath(name)) |f| {
            if (f.tenant == tenant and f.nested == nested and f.kind() == kind.kind() and (f.index != .integer or f.index.integer.mode == mode)) return;
        }
        const index: Field.Index = switch (kind) {
            .boolean => .{ .boolean = .{ .{}, .{} } },
            .geo => .{ .geo = .empty },
            .uuid => .{ .uuid = .empty },
            .keyword => .{ .keyword = .empty },
            .integer => .{ .integer = .{ .mode = mode } },
            .float => .{ .float = .{} },
            .datetime => .{ .datetime = .{ .sorted = .{} } },
        };
        var f = try Field.init(alloc, name, index, self.slots.len);
        f.nested = nested;
        f.tenant = tenant;
        errdefer f.deinit(alloc);
        try self.backfillAndPublish(alloc, &f, count, deleted);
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
                    try self.emitBlock(alloc, &points, list, .{ .key = f.first, .match = match, .integer_mode = if (kind == .integer) ix.mode else null }, t, sink);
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
            .geo, .boolean, .uuid, .text, .datetime => unreachable,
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
            it.mode = if (tm.kind == .phrase) .phrase else .query;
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
                if (f.index != .integer or f.index.integer.mode == .range_only) return null;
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
                if (f.index != .integer or f.index.integer.mode == .range_only) return null;
                var n: usize = 0;
                var it = RepeatedIntegers.init(list);
                while (it.next() catch return null) |v| {
                    if (f.index.integer.postings.get(v)) |p| n += p.list.items.len;
                }
                return n;
            },
            .range => |r| switch (f.index) {
                .float => |*fi| return fi.count(r),
                .integer => |*ii| return if (ii.mode == .lookup_only) null else ii.sorted.count(r),
                else => return null,
            },
            .datetime => |r| {
                if (f.index != .datetime) return null;
                return f.index.datetime.sorted.count(microsRange(r).range);
            },
            // No index holds what these ask: the blobs decide, as for an
            // unindexed field.
            .geo => return if (f.index == .geo) f.index.geo.items.len else null,
            .prefix, .except_keywords, .except_integers, .substring, .boolean, .values_count, .is_empty, .is_null, .all_empty => return null,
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
            .geo => |gi| for (gi.items) |entry| {
                if (pick.c.match.geo.contains(entry.point)) self.admit(filter, bits, bound, trusted, entry.off);
            },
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
                const decide = trusted and !pick.f.nested and tm.kind != .phrase;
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
                .geo, .prefix, .except_keywords, .except_integers, .substring, .boolean, .range, .datetime, .values_count, .is_empty, .is_null, .all_empty, .text => return null,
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
