//! The points a filter admits, read from the field indexes of a payload
//! store, and the predicates a search asks of the answer.

const std = @import("std");
const text = @import("../text/text.zig");
const Field = @import("field_index.zig").Field;
const Postings = @import("field_index.zig").Postings;
const microsRange = @import("field_index.zig").microsRange;
const filter_mod = @import("filter.zig");
const Condition = filter_mod.Condition;
const Filter = filter_mod.Filter;
const Match = filter_mod.Match;
const TextMatch = filter_mod.TextMatch;
const max_text_query_tokens = filter_mod.max_text_query_tokens;
const RepeatedIntegers = @import("value.zig").RepeatedIntegers;
const RepeatedStrings = @import("value.zig").RepeatedStrings;
const Store = @import("store.zig").Store;

pub const Selection = struct {
    /// Points the filter admits, verified against their blobs.
    count: usize,
};

const Pick = struct { f: *const Field, c: Condition };

/// The indexed `must` condition with the shortest posting list, if any.
/// Under the shared lock.
fn cheapestMust(store: *const Store, filter: *const Filter) ?Pick {
    var best: ?Pick = null;
    var best_len: usize = std.math.maxInt(usize);
    for (filter.musts()) |c| {
        if (c.or_match != null) continue;
        const f = store.fieldAt(c.key, filter.restOf(c)) orelse continue;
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
pub fn select(store: *const Store, filter: *const Filter, bits: []u64, bound: usize) ?Selection {
    // The lock is the one thing a *reader* mutates, like `SearchGuard`.
    store.lockFields();
    defer store.unlockFields();
    const pick = cheapestMust(store, filter) orelse return null;
    // When the picked condition is the whole filter and no posting is
    // stale, a posting *is* the answer: re-reading each blob to confirm it
    // cost as much as scoring the vectors on W12-sel1 at d=1536 (32% of
    // the engine's samples in `splitEntry`, `mem.eql` and
    // `valueMatchesAt`, against 47% in the distance kernel). `has` still
    // runs, so a point whose postings went in before its blob was
    // published is not admitted early.
    const trusted = filter.must_len == 1 and filter.must_not_len == 0 and
        filter.should_len == 0 and store.exact_postings.load(.acquire);
    const words = (bound + 63) / 64;
    std.debug.assert(words <= bits.len);
    @memset(bits[0..words], 0);
    switch (pick.f.index) {
        .geo => |gi| for (gi.items) |entry| {
            if (pick.c.match.geo.contains(entry.point)) admit(store, filter, bits, bound, trusted, entry.off);
        },
        .float => |*fi| admitRange(store, fi, pick.c.match.range, filter, bits, bound, trusted),
        .integer => |*ii| if (pick.c.match == .range) admitRange(store, &ii.sorted, pick.c.match.range, filter, bits, bound, trusted),
        .datetime => |*di| {
            // Keys stand for instants exactly only without a leap second
            // (`DatetimeIndex`); otherwise every entry is verified.
            const m = microsRange(pick.c.match.datetime);
            admitRange(store, &di.sorted, m.range, filter, bits, bound, trusted and m.exact and !di.leap);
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
                for (bits[0..words], store.published[0..words]) |*w, *pw| w.* &= pw.load(.acquire);
            } else for (tl.lists[0..tl.n_lists]) |l| {
                for (l) |p| {
                    if (decide) {
                        if (!ti.current(p)) continue;
                        if (tm.kind == .all and !ti.hasAll(p.point, tl.terms[0..tl.n_terms])) continue;
                    }
                    admit(store, filter, bits, bound, decide, p.point);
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
            for (bits[0..words], p.dense[0..words], store.published[0..words]) |*w, d, *pw| {
                w.* |= d & pw.load(.acquire);
            }
            continue;
        }
        for (p.list.items) |off| admit(store, filter, bits, bound, trusted, off);
    }
    // The words cover `bound` rounded up: nothing past it is admitted.
    if (bound % 64 != 0) bits[words - 1] &= (@as(u64, 1) << @intCast(bound % 64)) - 1;
    var count: usize = 0;
    for (bits[0..words]) |w| count += @popCount(w);
    return .{ .count = count };
}

/// Set the bit of every entry of the sorted index `index` that `r`
/// admits, through `admit`.
fn admitRange(store: *const Store, index: anytype, r: anytype, filter: *const Filter, bits: []u64, bound: usize, trusted: bool) void {
    for (index.span(r)) |e| admit(store, filter, bits, bound, trusted, e.off);
    for (index.tail.items) |e| {
        if (r.contains(e.v)) admit(store, filter, bits, bound, trusted, e.off);
    }
}

/// Set `off`'s bit if the filter admits it: a trusted index entry needs
/// only a published blob, any other is verified against the blob.
inline fn admit(store: *const Store, filter: *const Filter, bits: []u64, bound: usize, trusted: bool, off: u32) void {
    if (off >= bound) return;
    const w = off / 64;
    const m = @as(u64, 1) << @intCast(off % 64);
    if (bits[w] & m != 0) return;
    if (trusted) {
        if (!store.has(off)) return;
    } else if (!store.matches(off, filter)) return;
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
