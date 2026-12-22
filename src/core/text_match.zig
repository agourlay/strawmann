//! Full-text matches of a filter (`Match.text`, `phrase`, `text_any`): how
//! one string of a payload is matched, without an index's postings.

const std = @import("std");
const text = @import("../text/text.zig");

/// Which full-text match: every query token (`text`), any (`text_any`), or
/// all of them consecutive and in order (`phrase`).
pub const TextKind = enum { all, any, phrase };

/// A full-text match, as Qdrant answers it: the query and the stored string
/// are tokenized alike and their tokens compared. With a text index on the
/// field both go through the index's tokenizer (`Reads.text`), without
/// one through Qdrant's default, `word` lowercased
/// (`DEFAULT_UNINDEXED_TEXT_TOKENIZER`, condition_checker.rs). A query with
/// no token matches nothing. The `word` tokenizer tokenizes documents,
/// queries and phrases the same way, so one iterator serves all three.
pub const TextMatch = struct {
    query: []const u8,
    kind: TextKind,

    /// The query's tokens as a field tokenizing by `opts` is asked for them:
    /// a phrase is split as a document is, the rest as a filter's query.
    pub fn queryTokens(self: TextMatch, gpa: std.mem.Allocator, opts: text.tokenizer.Options) text.tokenizer.TokenIterator {
        var it = text.tokenizer.TokenIterator.init(gpa, opts, self.query);
        it.mode = if (self.kind == .phrase) .phrase else .query;
        return it;
    }
};

/// The most tokens a full-text match's query may have: they are a bitmask
/// in `TextMatcher`. Refused past this at decode.
pub const max_text_query_tokens = 64;

/// The most bytes of query tokens `TextMatcher` holds.
pub const max_text_query_bytes = 2048;

/// A full-text match fed one string at a time. The tokenizer lowercases and
/// stems into scratch, which a token past 1 KiB spills to the page
/// allocator; otherwise nothing is allocated.
pub const TextMatcher = struct {
    kind: TextKind,
    opts: text.tokenizer.Options,
    // SAFETY: only the bytes behind the first `nq` tokens are read.
    qbuf: [2 * max_text_query_bytes]u8 = undefined,
    // SAFETY: only the first `nq` entries are read.
    qtok: [max_text_query_tokens][]const u8 = undefined,
    nq: usize = 0,
    /// `all`: which query tokens were seen. `phrase`: shift-and, bit j set
    /// when the last j + 1 tokens are the phrase's first j + 1.
    state: u64 = 0,

    /// Tokenize the query by `index`, the options of the field's text index,
    /// or by the default ones without an index. A query with no token, or
    /// one that does not fit, leaves `nq` 0, which matches nothing, as does
    /// a phrase asked of an index that keeps no positions.
    pub fn init(self: *TextMatcher, tm: TextMatch, index: ?text.tokenizer.Options) void {
        self.* = .{ .kind = tm.kind, .opts = index orelse .{} };
        if (index) |opts| if (tm.kind == .phrase and !opts.phrase_matching) return;
        // SAFETY: an allocator's backing store, written before it is read.
        var scratch: [2048]u8 = undefined;
        var bfa = std.heap.BufferFirstAllocator.init(&scratch, std.heap.page_allocator);
        var it = tm.queryTokens(bfa.allocator(), self.opts);
        defer it.deinit();
        var used: usize = 0;
        var n: usize = 0;
        while (it.next() catch return) |t| {
            if (n == self.qtok.len or used + t.len > self.qbuf.len) return;
            @memcpy(self.qbuf[used..][0..t.len], t);
            self.qtok[n] = self.qbuf[used..][0..t.len];
            used += t.len;
            n += 1;
        }
        self.nq = n;
    }

    /// Feed one string; true once the match holds.
    pub fn feed(self: *TextMatcher, doc: []const u8) bool {
        const nq = self.nq;
        if (nq == 0) return false;
        const full: u64 = if (nq == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(nq)) - 1;
        const last: u64 = @as(u64, 1) << @intCast(nq - 1);
        // A phrase does not continue across strings.
        if (self.kind == .phrase) self.state = 0;
        // SAFETY: an allocator's backing store, written before it is read.
        var scratch: [2048]u8 = undefined;
        var bfa = std.heap.BufferFirstAllocator.init(&scratch, std.heap.page_allocator);
        var it = text.tokenizer.TokenIterator.init(bfa.allocator(), self.opts, doc);
        defer it.deinit();
        while (it.next() catch return false) |t| {
            var eq: u64 = 0;
            for (self.qtok[0..nq], 0..) |q, j| {
                if (std.mem.eql(u8, q, t)) eq |= @as(u64, 1) << @intCast(j);
            }
            switch (self.kind) {
                .any => if (eq != 0) return true,
                .all => {
                    self.state |= eq;
                    if (self.state == full) return true;
                },
                .phrase => {
                    if (it.detached()) self.state = 0;
                    self.state = ((self.state << 1) | 1) & eq;
                    if (self.state & last != 0) return true;
                },
            }
        }
        return false;
    }
};

/// Whether the string `doc` alone satisfies `tm`, tokenized as
/// `TextMatcher.init` says.
pub fn textMatches(doc: []const u8, tm: TextMatch, index: ?text.tokenizer.Options) bool {
    // SAFETY: `init` writes every field.
    var m: TextMatcher = undefined;
    m.init(tm, index);
    return m.feed(doc);
}

const testing = std.testing;

test "a full-text match: every token, any token, or the phrase in order, as Qdrant's word tokenizer reads them" {
    const doc = "The quick, brown Fox jumps over the lazy dog.";
    const Case = struct { q: []const u8, kind: TextKind, want: bool };
    for ([_]Case{
        // Lowercased, punctuation split away, order free.
        .{ .q = "fox QUICK", .kind = .all, .want = true },
        .{ .q = "fox cat", .kind = .all, .want = false },
        .{ .q = "fox cat", .kind = .any, .want = true },
        .{ .q = "cat bird", .kind = .any, .want = false },
        // A phrase is consecutive and in order.
        .{ .q = "brown fox", .kind = .phrase, .want = true },
        .{ .q = "fox brown", .kind = .phrase, .want = false },
        .{ .q = "quick fox", .kind = .phrase, .want = false },
        .{ .q = "lazy dog", .kind = .phrase, .want = true },
        // A query with no token matches nothing, whatever the kind.
        .{ .q = " ,. ", .kind = .all, .want = false },
        .{ .q = "", .kind = .any, .want = false },
        .{ .q = "", .kind = .phrase, .want = false },
    }) |c| {
        try testing.expectEqual(c.want, textMatches(doc, .{ .query = c.q, .kind = c.kind }, null));
    }
    // A repeated token: the phrase restarts inside a run of it.
    try testing.expect(textMatches("a a a b", .{ .query = "a a b", .kind = .phrase }, null));
    try testing.expect(!textMatches("a b a b", .{ .query = "a a b", .kind = .phrase }, null));
    const code = text.tokenizer.Options{ .kind = .code, .phrase_matching = true };
    // The `code` tokenizer's joined identifiers are next to no other token.
    for ([_][]const u8{ "http server id", "getusername", "httpserverid" }) |q| {
        try testing.expect(textMatches("httpServer_id getUserName", .{ .query = q, .kind = .phrase }, code));
    }
    try testing.expect(!textMatches("httpServer_id getUserName", .{ .query = "httpserverid getusername", .kind = .phrase }, code));
    try testing.expect(!textMatches("httpServer_id getUserName", .{ .query = "name httpserver", .kind = .phrase }, code));
    // Without lowercase the case must agree.
    try testing.expect(!textMatches(doc, .{ .query = "fox", .kind = .all }, .{ .lowercase = false }));
    try testing.expect(textMatches(doc, .{ .query = "Fox", .kind = .all }, .{ .lowercase = false }));
}
