//! The payload store: framed blobs in an append-only arena, the field
//! indexes over them, and the selections a filter makes (split out of
//! `payload.zig`, which re-exports these names).

const std = @import("std");
const RwLock = @import("../lock.zig").RwLock;
const text = @import("../text/text.zig");
const field_index_mod = @import("field_index.zig");
const filter_mod = @import("filter.zig");
const path_mod = @import("path.zig");
const value_mod = @import("value.zig");

const Condition = filter_mod.Condition;
const Field = field_index_mod.Field;
const Filter = filter_mod.Filter;
const FlatFilter = filter_mod.FlatFilter;
const TreeFilter = filter_mod.TreeFilter;
const KeyElem = value_mod.KeyElem;
const KeyKinds = filter_mod.KeyKinds;
const OrderKind = field_index_mod.OrderKind;
const PathError = path_mod.PathError;
const PathStep = path_mod.PathStep;
const ScalarKind = field_index_mod.ScalarKind;
const WireEntries = value_mod.WireEntries;
const framedTotal = value_mod.framedTotal;
const len_bits = value_mod.len_bits;
const len_mask = value_mod.len_mask;
const max_blob = value_mod.max_blob;
const max_path_steps = path_mod.max_path_steps;
const parsePath = path_mod.parsePath;
const settle = field_index_mod.settle;
const writeVarint = value_mod.writeVarint;

/// 16 MiB chunks: two of them hold a million bfb keyword payloads.
pub const chunk_size: usize = 1 << 24;

/// Never moved, so a reader's slice stays valid; bounded so the pointer table
/// is a fixed array the reader indexes without a lock.
pub const max_chunks = 4096;

/// What `CreateFieldIndex` asks of a scalar field.
pub const IndexSpec = struct {
    kind: ScalarKind,
    /// Read for an integer index only.
    mode: value_mod.IntegerMode = .both,
    nested: bool = false,
    tenant: bool = false,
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
        switch (filter.*) {
            .flat => |*f| self.bindFlat(f),
            .tree => |*t| {
                self.lockFields();
                defer self.unlockFields();
                var steps: [max_path_steps + 1]PathStep = undefined;
                self.bindGroup(t, 0, t.node_count, &steps, 0, .indexes);
            },
        }
    }

    pub fn bindFlat(self: *const Store, filter: *FlatFilter) void {
        self.lockFields();
        defer self.unlockFields();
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
        // Qdrant's nested index answers a condition on each element, but no
        // index counts values: those are read from the payload as unindexed.
        c.per_element = f.nested and c.match != .values_count;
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
        c.reads = switch (f.index) {
            .integer => |ix| .{ .integer = ix.mode },
            .uuid => if (filter_mod.listsUuids(c.match)) .uuid else .raw,
            .keyword => if (c.match == .except_keywords) .strings else .raw,
            .text => |ti| if (c.match == .text) .{ .text = ti.opts } else .raw,
            else => .raw,
        };
    }

    /// What answers a condition: the index on its field, or the payload even
    /// when there is one.
    const Source = enum { indexes, payload };

    /// Whether Qdrant answers a whole nested filter from its indexes: each
    /// condition needs one of the elements of this array (`element_filter`,
    /// struct_payload_index/read_view/nested.rs). No index counts values.
    fn servesElements(self: *const Store, filter: *const TreeFilter, start: u8, end: u8, steps: []PathStep, depth: usize) bool {
        for (steps[1 .. depth - 1]) |step| if (step != .key) return false; // one array level
        for (filter.nodes[start..end]) |node| switch (node.test_value) {
            .group, .minimum, .ids, .vector, .slice => {},
            .nested => return false,
            .field => |slot| {
                var c = filter.conditions[slot];
                const rest = filter.restOf(c);
                const len = depth + 1 + rest.len;
                if (len > steps.len) return false;
                steps[depth] = .{ .key = c.key };
                @memcpy(steps[depth + 1 .. len], rest);
                self.bindField(&c, steps[0].key, steps[1..len]);
                // A keyword index does look for a part of a string.
                if (!c.per_element) return false;
                const index = self.fieldAt(steps[0].key, steps[1..len]).?.index;
                if (!c.indexed and !(c.match == .substring and index == .keyword)) return false;
                // Nor does a uuid index answer for a string that is no UUID.
                switch (c.match) {
                    .keyword, .keywords, .prefix, .except_keywords => if (index == .uuid and !filter_mod.listsUuids(c.match)) return false,
                    else => {},
                }
            },
        };
        return true;
    }

    // Nested predicates evaluate relative paths, but their indexes
    // are registered on the full path, including every enclosing array.
    fn bindGroup(self: *const Store, filter: *TreeFilter, start: u8, end: u8, steps: []PathStep, depth: usize, source: Source) void {
        var i = start;
        while (i < end) {
            const node = filter.nodes[i];
            defer i = node.end;
            switch (node.test_value) {
                .group, .minimum => self.bindGroup(filter, i + 1, node.end, steps, depth, source),
                .ids, .vector, .slice => {},
                .nested, .field => |slot| {
                    const c = &filter.conditions[slot];
                    const rest = filter.restOf(c.*);
                    const len = depth + 1 + rest.len;
                    if (len > steps.len) continue; // too deep to have an index
                    steps[depth] = .{ .key = c.key };
                    @memcpy(steps[depth + 1 .. len], rest);
                    if (node.test_value == .nested) {
                        const whole = depth == 0 and self.servesElements(filter, i + 1, node.end, steps, len);
                        self.bindGroup(filter, i + 1, node.end, steps, len, if (whole) .indexes else .payload);
                        continue;
                    }
                    self.bindField(c, steps[0].key, steps[1..len]);
                    if (source == .payload) {
                        c.from_payload = true;
                        // A text index tokenizes what the payload holds, too.
                        if (c.reads != .text) c.reads = .raw;
                    }
                },
            }
        }
    }

    /// Whether `offset`'s payload satisfies `filter`. Lock-free.
    pub fn matches(self: *const Store, offset: u32, filter: *const FlatFilter) bool {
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
        self.lockFields();
        defer self.unlockFields();
        const f = self.fieldAt(first, rest) orelse return .{ .strings = false, .integers = false };
        return .{ .strings = f.index == .keyword, .integers = f.index == .integer and f.index.integer.mode != .range_only };
    }

    /// Call `visitor.posting(offset)` for each offset the index on the path
    /// holds under key `e`. Postings are hints (an overwrite leaves the old
    /// value's), so the visitor verifies. False when no index of that
    /// key's kind is on the path.
    pub fn keyPostings(self: *const Store, first: []const u8, rest: []const PathStep, e: KeyElem, visitor: anytype) bool {
        self.lockFields();
        defer self.unlockFields();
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
        self.lockFields();
        defer self.unlockFields();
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
        self.lockFields();
        defer self.unlockFields();
        const f = self.fieldAt(first, rest) orelse return false;
        switch (f.index) {
            .integer => |*ii| if (ii.mode == .lookup_only) return false else visitor.entries(.integer, .{ .float = .{ .sorted = ii.sorted.sorted.items, .tail = ii.sorted.tail.items } }),
            .float => |*fi| visitor.entries(.float, .{ .float = .{ .sorted = fi.sorted.items, .tail = fi.tail.items } }),
            .datetime => |*di| visitor.entries(.datetime, if (di.leap) .unordered else .{ .micros = .{ .sorted = di.sorted.sorted.items, .tail = di.sorted.tail.items } }),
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
        return self.createScopedIndex(alloc, name, .{ .kind = kind }, count, null);
    }

    pub fn createScopedIndex(self: *Store, alloc: std.mem.Allocator, name: []const u8, spec: IndexSpec, count: usize, deleted: ?*const std.bit_set.Dynamic) !void {
        if (try self.fieldPath(name)) |f| {
            if (f.tenant == spec.tenant and f.nested == spec.nested and f.kind() == spec.kind.kind() and (f.index != .integer or f.index.integer.mode == spec.mode)) return;
        }
        const index: Field.Index = switch (spec.kind) {
            .boolean => .{ .boolean = .{ .{}, .{} } },
            .geo => .{ .geo = .empty },
            .uuid => .{ .uuid = .empty },
            .keyword => .{ .keyword = .empty },
            .integer => .{ .integer = .{ .mode = spec.mode } },
            .float => .{ .float = .{} },
            .datetime => .{ .datetime = .{ .sorted = .{} } },
        };
        var f = try Field.init(alloc, name, index, self.slots.len);
        f.nested = spec.nested;
        f.tenant = spec.tenant;
        errdefer f.deinit(alloc);
        try self.backfillAndPublish(alloc, &f, count, deleted);
    }
};
