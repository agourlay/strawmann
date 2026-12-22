//! A text index scored with BM25, Qdrant dev's `scoring` text index
//! (decisions.md, 2026-10-07). One per indexed text field.
//!
//! ## Exact statistics
//!
//! BM25 reads `N` (documents), `df` (documents per term), each document's
//! length and `avgdl`, and all four stay exact under overwrite and delete: a
//! point's term counts are kept, so rewriting or deleting it subtracts what it
//! added. This is where strawmANN departs from Qdrant on purpose: Qdrant's
//! immutable and on-disk indexes keep deleted points in their postings until a
//! rebuild, so its `df` over-counts (decisions.md, the deletions gap).
//!
//! Postings are not rewritten on delete: an entry carries the generation of
//! the document it came from, and one whose point has since moved on is
//! skipped. The statistics never read the postings, so stale entries cost a
//! skip at query time and nothing in a score.
//!
//! An entry also carries its document's length, so scoring reads the postings
//! and the accumulator only. The per-point table is consulted for staleness
//! alone, and only while some entry may be stale: on a corpus larger than the
//! cache, that random read was a DRAM miss per posting (Quora, 2026-10-13).
//!
//! ## Qdrant's semantics, mirrored
//!
//! - A point is a document when its values yield a token; its values' tokens
//!   concatenate. An array of values that yields none is not one, as in
//!   Qdrant since 8cec8ad (qdrant/qdrant#11016, fixing #11010).
//! - The score is Lucene's BM25 over the query's distinct terms, in `f32` in
//!   the order Qdrant computes it (`bm25/mod.rs`), with `idf` clamped at 0.
//! - A point is a candidate when it holds any query term (OR).

const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const heap = @import("../heap.zig");

pub const default_k1: f32 = 1.2;
pub const default_b: f32 = 0.75;

pub const Posting = struct { point: u32, tf: u32, gen: u32, len: u32 };

const PostingList = @import("../reserved_list.zig").ReservedList(Posting);
const TermCount = struct { term: u32, tf: u32 };

const Doc = struct {
    /// Bumped whenever the point's document changes, so its old postings are
    /// recognisable as stale.
    gen: u32 = 0,
    live: bool = false,
    len: u32 = 0,
    terms: []TermCount = &.{},
};

/// A query worker's reusable state for `TextIndex.search`, so that a search
/// allocates nothing once its buffers have grown to the collection (§6.3).
pub const SearchScratch = struct {
    gpa: std.mem.Allocator,
    /// Per point, the score accumulated so far. `search` skips a term whose
    /// idf is zero (in f32 it is once `df == N` above about 8.4M points), so
    /// every contribution is above zero (`k1 >= 0`): zero means untouched,
    /// and every touched entry is zeroed again after.
    acc: []f32 = &.{},
    touched: std.ArrayList(u32) = .empty,
    terms: std.ArrayList(u32) = .empty,
    lowered: std.ArrayList(u8) = .empty,
    stemmed: std.ArrayList(u8) = .empty,

    pub fn init(gpa: std.mem.Allocator) SearchScratch {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *SearchScratch) void {
        self.gpa.free(self.acc);
        self.touched.deinit(self.gpa);
        self.terms.deinit(self.gpa);
        self.lowered.deinit(self.gpa);
        self.stemmed.deinit(self.gpa);
    }

    fn cover(self: *SearchScratch, points: usize) !void {
        if (self.acc.len >= points) return;
        const grown = try self.gpa.alloc(f32, @max(points, self.acc.len * 2));
        @memset(grown, 0);
        self.gpa.free(self.acc);
        self.acc = grown;
    }
};

pub const TextIndex = struct {
    gpa: std.mem.Allocator,
    opts: tokenizer.Options,
    term_ids: std.StringHashMapUnmanaged(u32) = .empty,
    postings: std.ArrayList(PostingList) = .empty,
    df: std.ArrayList(u32) = .empty,
    docs: std.ArrayList(Doc) = .empty,
    pending: std.ArrayList(Doc) = .empty,
    committed: usize = 0,
    documents: u32 = 0,
    total_tokens: u64 = 0,
    /// Entries left behind by `remove`, never decreasing: postings are not
    /// rewritten, so a stale entry stays until the index is rebuilt.
    stale_postings: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, opts: tokenizer.Options) TextIndex {
        return .{ .gpa = gpa, .opts = opts };
    }

    pub fn deinit(self: *TextIndex) void {
        self.cancel();
        self.pending.deinit(self.gpa);
        var it = self.term_ids.keyIterator();
        while (it.next()) |k| self.gpa.free(k.*);
        self.term_ids.deinit(self.gpa);
        for (self.postings.items) |*p| p.list.deinit(self.gpa);
        self.postings.deinit(self.gpa);
        self.df.deinit(self.gpa);
        for (self.docs.items) |d| self.gpa.free(d.terms);
        self.docs.deinit(self.gpa);
    }

    fn termId(self: *TextIndex, token: []const u8) !u32 {
        const gop = try self.term_ids.getOrPut(self.gpa, token);
        if (gop.found_existing) return gop.value_ptr.*;
        errdefer self.term_ids.removeByPtr(gop.key_ptr);
        const id: u32 = @intCast(self.postings.items.len);
        try self.postings.append(self.gpa, .{});
        errdefer _ = self.postings.pop();
        try self.df.append(self.gpa, 0);
        errdefer _ = self.df.pop();
        // The map borrows the key: own it before anything can look it up.
        gop.key_ptr.* = try self.gpa.dupe(u8, token);
        gop.value_ptr.* = id;
        return id;
    }

    /// Drop `point`'s document from the statistics, if it has one.
    pub fn remove(self: *TextIndex, point: u32) void {
        if (point >= self.docs.items.len) return;
        const d = &self.docs.items[point];
        if (!d.live) return;
        for (d.terms) |tc| self.df.items[tc.term] -= 1;
        self.stale_postings += d.terms.len;
        self.documents -= 1;
        self.total_tokens -= d.len;
        self.gpa.free(d.terms);
        d.* = .{ .gen = d.gen +% 1 };
    }

    /// Replace `point`'s document with the tokens of `values`: one string, an
    /// array's elements, or none.
    pub fn set(self: *TextIndex, point: u32, values: []const []const u8) !void {
        try self.prepare(point, values);
        self.commit(point);
    }

    /// Documents are committed in preparation order under the index lock.
    pub fn prepare(self: *TextIndex, point: u32, values: []const []const u8) !void {
        try self.pending.ensureUnusedCapacity(self.gpa, 1);
        if (point >= self.docs.items.len) {
            try self.docs.appendNTimes(self.gpa, .{}, point + 1 - self.docs.items.len);
        }
        var counts: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty;
        defer counts.deinit(self.gpa);
        var len: u32 = 0;
        for (values) |value| {
            var it = tokenizer.TokenIterator.init(self.gpa, self.opts, value);
            defer it.deinit();
            while (try it.next()) |token| {
                const id = try self.termId(token);
                const gop = try counts.getOrPut(self.gpa, id);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                len += 1;
            }
        }
        if (len == 0) {
            self.pending.appendAssumeCapacity(.{});
            return;
        }
        const terms = try self.gpa.alloc(TermCount, counts.count());
        errdefer self.gpa.free(terms);
        var reserved: usize = 0;
        errdefer for (terms[0..reserved]) |tc| self.postings.items[tc.term].cancel();
        for (counts.keys(), counts.values(), 0..) |term, tf, i| {
            terms[i] = .{ .term = term, .tf = tf };
            try self.postings.items[term].reserve(self.gpa);
            reserved += 1;
        }
        self.pending.appendAssumeCapacity(.{ .live = true, .len = len, .terms = terms });
    }

    pub fn cancel(self: *TextIndex) void {
        for (self.pending.items[self.committed..]) |d| {
            for (d.terms) |tc| self.postings.items[tc.term].cancel();
            self.gpa.free(d.terms);
        }
        self.pending.clearRetainingCapacity();
        self.committed = 0;
    }

    pub fn commit(self: *TextIndex, point: u32) void {
        const pending = self.pending.items[self.committed];
        self.committed += 1;
        if (self.committed == self.pending.items.len) {
            self.pending.clearRetainingCapacity();
            self.committed = 0;
        }
        self.remove(point);
        if (!pending.live) return;
        const d = &self.docs.items[point];
        const gen = d.gen;
        d.* = pending;
        d.gen = gen;
        for (d.terms) |tc| {
            self.postings.items[tc.term].commit(.{ .point = point, .tf = tc.tf, .gen = d.gen, .len = d.len });
            self.df.items[tc.term] += 1;
        }
        self.documents += 1;
        self.total_tokens += d.len;
    }

    /// `token`'s term id, null for a token no document has held.
    pub fn lookup(self: *const TextIndex, token: []const u8) ?u32 {
        return self.term_ids.get(token);
    }

    /// `term`'s postings, stale entries included (`current`).
    pub fn postingsOf(self: *const TextIndex, term: u32) []const Posting {
        return self.postings.items[term].list.items;
    }

    /// Whether `p` belongs to its point's live document, not one a rewrite
    /// or a delete replaced.
    pub fn current(self: *const TextIndex, p: Posting) bool {
        const d = self.docs.items[p.point];
        return d.live and d.gen == p.gen;
    }

    /// Set the bit of every point below `bound` whose live document holds
    /// `term`. Reads the postings in order and no document unless an entry
    /// may be stale, so a frequent term costs its list and not a random read
    /// per entry, as `hasAll` does.
    pub fn markHolders(self: *const TextIndex, term: u32, out: []u64, bound: usize) void {
        const may_be_stale = self.stale_postings > 0;
        for (self.postingsOf(term)) |p| {
            if (p.point >= bound) continue;
            if (may_be_stale and !self.current(p)) continue;
            out[p.point / 64] |= @as(u64, 1) << @intCast(p.point % 64);
        }
    }

    /// Whether `point`'s live document holds every term in `terms`.
    pub fn hasAll(self: *const TextIndex, point: u32, terms: []const u32) bool {
        const d = self.docs.items[point];
        for (terms) |t| {
            for (d.terms) |tc| {
                if (tc.term == t) break;
            } else return false;
        }
        return true;
    }

    pub fn avgdl(self: *const TextIndex) ?f32 {
        if (self.documents == 0) return null;
        return @as(f32, @floatFromInt(self.total_tokens)) / @as(f32, @floatFromInt(self.documents));
    }

    fn idf(self: *const TextIndex, term: u32) f32 {
        const n: f32 = @floatFromInt(self.documents);
        const df: f32 = @floatFromInt(self.df.items[term]);
        return @max(@log((n - df + 0.5) / (df + 0.5) + 1.0), 0.0);
    }

    /// The best points for `query` into `top`, which orders them by score and
    /// then by point. A point counts only if `allowed` admits it (when given);
    /// the statistics stay the whole index's.
    pub fn search(
        self: *const TextIndex,
        scratch: *SearchScratch,
        query: []const u8,
        k1: f32,
        b: f32,
        top: *heap.TopK,
        allowed: anytype,
    ) !void {
        // The query's distinct terms the index holds; the others score nothing.
        scratch.terms.clearRetainingCapacity();
        {
            var it = tokenizer.TokenIterator.init(scratch.gpa, self.opts, query);
            it.mode = .ranking;
            defer it.scratch.deinit(scratch.gpa);
            it.lowered = scratch.lowered;
            it.stemmed = scratch.stemmed;
            defer {
                scratch.lowered = it.lowered;
                scratch.stemmed = it.stemmed;
            }
            while (try it.next()) |token| {
                const id = self.term_ids.get(token) orelse continue;
                if (std.mem.indexOfScalar(u32, scratch.terms.items, id) == null) {
                    try scratch.terms.append(scratch.gpa, id);
                }
            }
        }
        const avg = self.avgdl() orelse return;
        try scratch.cover(self.docs.items.len);
        scratch.touched.clearRetainingCapacity();
        // Every posting writes its point past the end of `touched` and keeps
        // it only if new, which mispredicts far less than a branch where most
        // postings are a new point. A point is new at most once, and the write
        // lands at most at the postings walked so far, hence the capacity.
        var postings: usize = 0;
        for (scratch.terms.items) |term| postings += self.postings.items[term].list.items.len;
        try scratch.touched.ensureTotalCapacity(scratch.gpa, @min(postings, self.docs.items.len + 1));
        const may_be_stale = self.stale_postings > 0;
        for (scratch.terms.items) |term| {
            const term_idf = self.idf(term);
            // A zero contribution would leave the point looking untouched, and
            // the next term would append it to `touched` a second time.
            if (term_idf == 0) continue;
            for (self.postings.items[term].list.items) |p| {
                if (may_be_stale) {
                    const d = self.docs.items[p.point];
                    if (!d.live or d.gen != p.gen) continue;
                }
                const tf: f32 = @floatFromInt(p.tf);
                const len: f32 = @floatFromInt(p.len);
                const norm = if (b > 0) k1 * (1 - b + b * len / avg) else k1;
                const s = term_idf * tf * (k1 + 1) / (tf + norm);
                const fresh = scratch.acc[p.point] == 0;
                scratch.touched.items.ptr[scratch.touched.items.len] = p.point;
                scratch.touched.items.len += @intFromBool(fresh);
                scratch.acc[p.point] += s;
            }
        }
        // Most touched points lose to the worst survivor, so they are turned
        // away before `push`. A tie still goes in: a smaller id displaces it.
        // The filter is asked here, of the survivors only, and not per
        // posting: a score does not depend on it, and `worst` moves only on
        // admitted pushes, so the result is the same. Per posting, a filter
        // keeping half the points mispredicted on every one (Qdrant filters
        // late too, `top_k.rs`), which made 1109's ArguAna W15-filtered 0.67x.
        var worst = -std.math.inf(f32);
        for (scratch.touched.items) |point| {
            const score = scratch.acc[point];
            scratch.acc[point] = 0;
            if (score < worst) continue;
            if (@TypeOf(allowed) != @TypeOf(null) and !allowed.admits(point)) continue;
            top.push(.{ .id = point, .score = score });
            if (top.isFull() and top.len > 0) worst = top.peekWorst().score;
        }
    }
};

const testing = std.testing;

fn texts(comptime xs: []const []const u8) []const []const u8 {
    return xs;
}

var test_results: [16]heap.Candidate = undefined;

/// `search` at the defaults into a fresh heap of ten.
fn testSearch(idx: *const TextIndex, query: []const u8, allowed: anytype) ![]heap.Candidate {
    var scratch = SearchScratch.init(testing.allocator);
    defer scratch.deinit();
    var top = heap.TopK.init(&test_results, 10);
    try idx.search(&scratch, query, default_k1, default_b, &top, allowed);
    return top.finish();
}

test "statistics are exact through overwrite and delete" {
    var idx = TextIndex.init(testing.allocator, .{});
    defer idx.deinit();
    try idx.set(0, texts(&.{"alpha beta"}));
    try idx.set(1, texts(&.{"alpha alpha gamma delta"}));
    try idx.set(2, texts(&.{ "beta", "gamma gamma" }));
    try testing.expectEqual(@as(u32, 3), idx.documents);
    try testing.expectEqual(@as(?f32, 3.0), idx.avgdl());
    // Overwrite: point 1 now holds one token.
    try idx.set(1, texts(&.{"delta"}));
    try testing.expectEqual(@as(u32, 3), idx.documents);
    try testing.expectEqual(@as(u64, 2 + 1 + 3), idx.total_tokens);
    try testing.expectEqual(@as(u32, 1), idx.df.items[idx.term_ids.get("alpha").?]);
    // Delete: point 0 leaves N, df and the total.
    idx.remove(0);
    try testing.expectEqual(@as(u32, 2), idx.documents);
    try testing.expectEqual(@as(u32, 0), idx.df.items[idx.term_ids.get("alpha").?]);
    // Its stale postings never come back.
    try testing.expectEqual(@as(usize, 0), (try testSearch(&idx, "alpha", null)).len);
}

test "a term whose idf rounds to zero does not count a point twice" {
    var idx = TextIndex.init(testing.allocator, .{});
    defer idx.deinit();
    try idx.set(0, texts(&.{"alpha beta"}));
    try idx.set(1, texts(&.{"alpha"}));
    // `df == N` above about 8.4M points makes the idf exactly zero in f32.
    idx.documents = 1 << 24;
    idx.df.items[idx.term_ids.get("alpha").?] = 1 << 24;
    const hits = try testSearch(&idx, "alpha beta", null);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectEqual(@as(u32, 0), hits[0].id);
    try testing.expect(hits[0].score > 0);
}

test "an array of values without tokens is not a document, as in Qdrant since 8cec8ad" {
    var idx = TextIndex.init(testing.allocator, .{ .english_stopwords = true });
    defer idx.deinit();
    try idx.set(0, texts(&.{"alpha"}));
    try idx.set(1, texts(&.{ "", "the" }));
    try idx.set(2, texts(&.{"the"}));
    try idx.set(3, texts(&.{""}));
    try testing.expectEqual(@as(u32, 1), idx.documents);
    try testing.expectEqual(@as(?f32, 1.0), idx.avgdl());
}

test "scores are Lucene BM25, and a filter narrows without moving statistics" {
    var idx = TextIndex.init(testing.allocator, .{});
    defer idx.deinit();
    try idx.set(0, texts(&.{"alpha beta"}));
    try idx.set(1, texts(&.{"gamma"}));
    // Qdrant scores "alpha" on this corpus at 0.609970 (qdrant/qdrant#11010).
    const hits = try testSearch(&idx, "alpha alpha", null);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectApproxEqRel(@as(f32, 0.609970), hits[0].score, 1e-5);
    const score = hits[0].score;
    const Only = struct {
        p: u32,
        fn admits(self: @This(), point: u32) bool {
            return point == self.p;
        }
    };
    try testing.expectEqual(@as(usize, 0), (try testSearch(&idx, "alpha", Only{ .p = 1 })).len);
    const kept = try testSearch(&idx, "alpha", Only{ .p = 0 });
    try testing.expectEqual(score, kept[0].score);
}

test "an overwritten point scores once, at its new length, as a fresh index scores it" {
    var idx = TextIndex.init(testing.allocator, .{});
    defer idx.deinit();
    try idx.set(0, texts(&.{"alpha beta beta"}));
    try idx.set(1, texts(&.{"gamma"}));
    try testing.expectEqual(@as(u64, 0), idx.stale_postings);
    try idx.set(0, texts(&.{"alpha"}));
    try testing.expectEqual(@as(u64, 2), idx.stale_postings);
    const hits = try testSearch(&idx, "alpha", null);
    try testing.expectEqual(@as(usize, 1), hits.len);
    const score = hits[0].score;

    var fresh = TextIndex.init(testing.allocator, .{});
    defer fresh.deinit();
    try fresh.set(0, texts(&.{"alpha"}));
    try fresh.set(1, texts(&.{"gamma"}));
    try testing.expectEqual(score, (try testSearch(&fresh, "alpha", null))[0].score);
}

test "a set that fails part-way leaves no posting a search scores" {
    // Every allocation of the overwrite fails in turn. Whatever postings went
    // in first, the point is absent until set again, then scores once, as an
    // index that never failed scores it.
    var want = TextIndex.init(testing.allocator, .{});
    defer want.deinit();
    try want.set(0, texts(&.{"alpha beta gamma delta"}));
    try want.set(1, texts(&.{"alpha"}));
    try want.set(0, texts(&.{"eps zeta eta theta"}));
    const score = (try testSearch(&want, "eps zeta eta theta", null))[0].score;

    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(testing.allocator, .{});
        var idx = TextIndex.init(fa.allocator(), .{});
        defer idx.deinit();
        try idx.set(0, texts(&.{"alpha beta gamma delta"}));
        try idx.set(1, texts(&.{"alpha"}));
        fa.fail_index = fa.alloc_index + fail_index;
        idx.set(1, texts(&.{"eps zeta eta theta"})) catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            fa.fail_index = std.math.maxInt(usize);
            try testing.expectEqual(@as(usize, 0), (try testSearch(&idx, "eps zeta eta theta", null)).len);
            try idx.set(0, texts(&.{"eps zeta eta theta"}));
            const hits = try testSearch(&idx, "eps zeta eta theta", null);
            try testing.expectEqual(@as(usize, 1), hits.len);
            try testing.expectEqual(score, hits[0].score);
            continue;
        };
        break;
    }
    try testing.expect(fail_index > 0);
}

test "a failed replacement keeps the old document and publishes no postings" {
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(testing.allocator, .{});
        var idx = TextIndex.init(fa.allocator(), .{});
        defer idx.deinit();
        try idx.set(1, texts(&.{"alpha"}));
        try testing.expectEqual(@as(u64, 0), idx.stale_postings);
        fa.fail_index = fa.alloc_index + fail_index;
        idx.set(1, texts(&.{"eps zeta eta theta"})) catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            fa.fail_index = std.math.maxInt(usize);
            // Counted from the lists, not `stale_postings`, which is under test.
            var postings: usize = 0;
            for (idx.postings.items) |term| postings += term.list.items.len;
            try testing.expectEqual(1, postings);
            try testing.expectEqual(1, (try testSearch(&idx, "alpha", null)).len);
            try testing.expectEqual(0, idx.stale_postings);
            try testing.expectEqual(@as(usize, 0), (try testSearch(&idx, "eps zeta eta theta", null)).len);
            continue;
        };
        break;
    }
    try testing.expect(fail_index > 0);
}

test "past the heap's fill, a tie with a smaller id still displaces the worst" {
    var idx = TextIndex.init(testing.allocator, .{});
    defer idx.deinit();
    // Touched in set order: 5 fills a heap of one, then 2 ties it.
    try idx.set(5, texts(&.{"alpha beta"}));
    try idx.set(2, texts(&.{"alpha beta"}));
    try idx.set(7, texts(&.{"alpha gamma"}));
    try idx.set(1, texts(&.{"delta"}));
    var scratch = SearchScratch.init(testing.allocator);
    defer scratch.deinit();
    var top = heap.TopK.init(&test_results, 1);
    try idx.search(&scratch, "alpha beta", default_k1, default_b, &top, null);
    const hits = top.finish();
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectEqual(@as(u32, 2), hits[0].id);
    // Every touched score was cleared, so the next search starts clean.
    for (scratch.acc) |a| try testing.expectEqual(@as(f32, 0), a);
    // A heap of none takes nothing and never reads a worst survivor.
    top = heap.TopK.init(&test_results, 0);
    try idx.search(&scratch, "alpha beta", default_k1, default_b, &top, null);
    try testing.expectEqual(@as(usize, 0), top.finish().len);
}

test "a filtered top k is the unfiltered ranking with the filter applied after" {
    // `search` checks the filter only on points that beat the worst survivor
    // (Qdrant's late filter), not per posting: on 1109's ArguAna a 50/50
    // filter mispredicted on every posting, 0.67x. Both orders must agree
    // exactly, ties, overwrites and stale postings included.
    var idx = TextIndex.init(testing.allocator, .{});
    defer idx.deinit();
    var prng = std.Random.DefaultPrng.init(0x1109);
    const rnd = prng.random();
    const words = [_][]const u8{ "alpha", "beta", "gamma", "delta", "eps" };
    const n_docs = 200;
    var buf: [64]u8 = undefined;
    for (0..n_docs + 60) |step| {
        // The first pass sets every point; the rest overwrite or delete some.
        const point: u32 = if (step < n_docs) @intCast(step) else rnd.uintLessThan(u32, n_docs);
        if (step >= n_docs and rnd.boolean()) {
            idx.remove(point);
            continue;
        }
        var len: usize = 0;
        for (0..1 + rnd.uintLessThan(usize, 5)) |_| {
            const w = words[rnd.uintLessThan(usize, words.len)];
            @memcpy(buf[len..][0..w.len], w);
            buf[len + w.len] = ' ';
            len += w.len + 1;
        }
        try idx.set(point, &.{buf[0..len]});
    }
    try testing.expect(idx.stale_postings > 0);
    const Mask = struct {
        bits: *const [n_docs]bool,
        fn admits(self: @This(), point: u32) bool {
            return self.bits[point];
        }
    };
    var scratch = SearchScratch.init(testing.allocator);
    defer scratch.deinit();
    var full_storage: [n_docs]heap.Candidate = undefined;
    var want: [10]heap.Candidate = undefined;
    for (0..50) |_| {
        var bits: [n_docs]bool = undefined;
        for (&bits) |*x| x.* = rnd.boolean();
        const query = words[rnd.uintLessThan(usize, words.len)];
        const query2 = words[rnd.uintLessThan(usize, words.len)];
        var q: [16]u8 = undefined;
        const text = try std.mem.print(&q, "{s} {s}", .{ query, query2 });
        var full = heap.TopK.init(&full_storage, n_docs);
        try idx.search(&scratch, text, default_k1, default_b, &full, null);
        var n: usize = 0;
        for (full.finish()) |c| {
            if (n == want.len) break;
            if (bits[c.id]) {
                want[n] = c;
                n += 1;
            }
        }
        var top = heap.TopK.init(&test_results, 10);
        try idx.search(&scratch, text, default_k1, default_b, &top, Mask{ .bits = &bits });
        try testing.expectEqualSlices(heap.Candidate, want[0..n], top.finish());
    }
}

test "a top k below the touched points is the head of the full ranking" {
    var idx = TextIndex.init(testing.allocator, .{});
    defer idx.deinit();
    // Points match one or both terms, at varied tf and length, with ties.
    const docs = [_][]const u8{
        "alpha",             "beta beta",        "alpha beta", "gamma alpha alpha",
        "beta",              "alpha beta beta",  "alpha",      "gamma gamma beta",
        "alpha alpha alpha", "beta gamma gamma", "alpha beta", "gamma",
    };
    for (docs, 0..) |d, i| try idx.set(@intCast(i), &.{d});
    var full_storage: [16]heap.Candidate = undefined;
    var full = heap.TopK.init(&full_storage, 16);
    var scratch = SearchScratch.init(testing.allocator);
    defer scratch.deinit();
    try idx.search(&scratch, "alpha beta", default_k1, default_b, &full, null);
    const ranking = full.finish();
    try testing.expectEqual(@as(usize, 11), ranking.len);
    for (1..ranking.len) |k| {
        var top = heap.TopK.init(&test_results, k);
        try idx.search(&scratch, "alpha beta", default_k1, default_b, &top, null);
        try testing.expectEqualSlices(heap.Candidate, ranking[0..k], top.finish());
    }
}
