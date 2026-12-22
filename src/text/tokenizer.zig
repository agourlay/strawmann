//! Qdrant text indexing and query tokenization. Word, prefix, code and
//! whitespace tokens share case conversion, stopword removal and stemming.
//!
//! "Alphanumeric" and "lowercase" are Rust's (`char::is_alphanumeric`,
//! `str::to_lowercase`, final sigma included), from `chars.zig`.

const std = @import("std");
const chars = @import("chars.zig");
const Splitter = @import("splitter.zig").Splitter;
const stopwords_english = @import("stopwords_english.zig");
const snowball = @import("snowball.zig");
const stem_english = @import("stem_english.zig");

/// Qdrant cuts every token to this many characters before it does anything
/// else with it (`MAX_TOKEN_CHARS`, tokens_processor.rs).
pub const max_token_chars = 1024;

pub const Kind = enum(u8) { word, whitespace, prefix, code };
pub const Options = struct {
    nested: bool = false,
    kind: Kind = .word,
    min_len: u32 = 1,
    max_len: u32 = std.math.maxInt(u32),
    custom: []const u8 = "",

    /// Qdrant's default is on.
    lowercase: bool = true,
    english_stopwords: bool = false,
    english_stemmer: bool = false,
    /// Not the tokenizer's: whether the index answers BM25 `text` queries
    /// (Qdrant's `scoring`) or only full-text filters. Carried here because
    /// these are the index's options, compared and persisted together.
    scoring: bool = true,
    /// Not the tokenizer's either: whether the index keeps positions
    /// (Qdrant's `phrase_matching`). Without them Qdrant's index answers a
    /// `phrase` filter with no point (`get_document` is None), and so does
    /// this one.
    phrase_matching: bool = false,
    pub fn eql(a: Options, b: Options) bool {
        var l = a;
        var r = b;
        l.custom = "";
        r.custom = "";
        return std.meta.eql(l, r) and std.mem.eql(u8, a.custom, b.custom);
    }
};

const stopword_set = std.StaticStringMap(void).initComptime(blk: {
    @setEvalBranchQuota(100_000);
    var kvs: [stopwords_english.english.len]struct { []const u8 } = undefined;
    for (stopwords_english.english, 0..) |w, i| {
        // Qdrant lowercases the list for a lowercasing index; it is lowercase
        // already, so one set serves both.
        for (w) |ch| std.debug.assert(!std.ascii.isUpper(ch));
        kvs[i] = .{w};
    }
    break :blk kvs;
});

/// What the text is, which `prefix` and `code` split differently: a document,
/// a filter's query, a ranking query or a phrase (`TokenizerTextKind`).
pub const Mode = enum { document, query, ranking, phrase };

/// The tokens of one text value, in order and with repeats, each valid until
/// the next call to `next`.
pub const TokenIterator = struct {
    gpa: std.mem.Allocator,
    opts: Options,
    pieces: Splitter,
    mode: Mode = .document,
    prefix: []const u8 = "",
    prefix_end: usize = 0,
    prefix_len: usize = 0,
    /// A piece without its `_`, then a lowercased stopword: the piece is in
    /// `lowered` by then.
    scratch: std.ArrayList(u8) = .empty,
    lowered: std.ArrayList(u8) = .empty,
    stemmed: std.ArrayList(u8) = .empty,

    pub fn init(gpa: std.mem.Allocator, opts: Options, text: []const u8) TokenIterator {
        return .{ .gpa = gpa, .opts = opts, .pieces = switch (opts.kind) {
            .word, .prefix => .{ .word = .{ .text = text } },
            .whitespace => .{ .field = .{ .text = text } },
            .code => .{ .code = .{ .identifiers = .{ .text = text } } },
        } };
    }

    pub fn deinit(self: *TokenIterator) void {
        self.scratch.deinit(self.gpa);
        self.lowered.deinit(self.gpa);
        self.stemmed.deinit(self.gpa);
    }

    /// Whether the last token is one the `code` tokenizer joined: not part of
    /// the text's sequence, so in a phrase it is next to no other. Those come
    /// after every other token.
    pub fn detached(self: *const TokenIterator) bool {
        return self.pieces == .code and self.pieces.code.joining;
    }

    fn stopped(self: *TokenIterator, token: []const u8) !bool {
        if (self.opts.english_stopwords and stopword_set.has(token)) return true;
        var r = @import("../wire.zig").Reader.init(self.opts.custom);
        while (!r.atEnd()) {
            const t = r.tag() catch return false;
            if (t.field == 2) {
                const word = r.bytes() catch return false;
                if (try self.sameStopword(word, token)) return true;
            } else r.skip(t.wire_type) catch return false;
        }
        return false;
    }

    /// Qdrant lowercases the list for a lowercasing index, as it does tokens.
    fn sameStopword(self: *TokenIterator, word: []const u8, token: []const u8) !bool {
        if (!self.opts.lowercase) return std.mem.eql(u8, word, token);
        if (std.ascii.eqlIgnoreCase(word, token)) return true;
        for (word) |b| {
            if (b >= 0x80) break;
        } else return false;
        self.scratch.clearRetainingCapacity();
        try chars.appendLowercase(self.gpa, &self.scratch, word);
        return std.mem.eql(u8, self.scratch.items, token);
    }

    fn nextPrefix(self: *TokenIterator) ?[]const u8 {
        while (self.prefix_end < self.prefix.len and self.prefix_len < self.opts.max_len) {
            self.prefix_end += std.unicode.utf8ByteSequenceLength(self.prefix[self.prefix_end]) catch return null;
            self.prefix_len += 1;
            if (self.prefix_len >= self.opts.min_len) return self.prefix[0..self.prefix_end];
        }
        return null;
    }

    pub fn next(self: *TokenIterator) !?[]const u8 {
        if (self.nextPrefix()) |part| return part;
        // A prefix query is a word perhaps not typed out yet, so it is never
        // a stopword, and it asks for its longest indexed prefix alone.
        const partial = self.opts.kind == .prefix and (self.mode == .query or self.mode == .ranking);
        const join = self.opts.lowercase and (self.mode == .document or self.mode == .ranking);
        while (try self.pieces.next(self.gpa, &self.scratch, join)) |piece| {
            var token = chars.firstChars(piece, max_token_chars);
            if (self.opts.lowercase) {
                self.lowered.clearRetainingCapacity();
                try chars.appendLowercase(self.gpa, &self.lowered, token);
                token = self.lowered.items;
            }
            if (!partial and try self.stopped(token)) continue;
            if (self.opts.english_stemmer) {
                try self.stemmed.resize(self.gpa, token.len + snowball.capacity_slack);
                token = stemEnglish(self.stemmed.items, token);
            }
            // The bounds are on the token the index holds, after stemming.
            if (self.opts.min_len > 1 or self.opts.max_len != std.math.maxInt(u32)) {
                const len = try std.unicode.utf8CountCodepoints(token);
                if (len < self.opts.min_len) continue;
                if (len > self.opts.max_len and self.opts.kind != .prefix) continue;
            }
            if (self.opts.kind != .prefix) return token;
            if (partial) return chars.firstChars(token, self.opts.max_len);
            self.prefix = token;
            self.prefix_len = 0;
            self.prefix_end = 0;
            if (self.nextPrefix()) |part| return part;
        }
        return null;
    }
};

/// `word` stemmed with the English Snowball stemmer, as Qdrant's
/// `qdrant-rust-stemmers` 1.3.0 stems it, in `buf`, which must hold
/// `word.len + snowball.capacity_slack` bytes. The input is expected
/// lowercase, as Qdrant's text index lowercases before it stems.
pub fn stemEnglish(buf: []u8, word: []const u8) []const u8 {
    var env = snowball.Env.init(buf, word);
    _ = stem_english.stem(&env);
    return env.current();
}

const testing = std.testing;

fn expectTokens(opts: Options, text: []const u8, want: []const []const u8) !void {
    var it = TokenIterator.init(testing.allocator, opts, text);
    defer it.deinit();
    var i: usize = 0;
    while (try it.next()) |t| : (i += 1) {
        try testing.expect(i < want.len);
        try testing.expectEqualStrings(want[i], t);
    }
    try testing.expectEqual(want.len, i);
}

test "the word tokenizer splits on anything not alphanumeric" {
    try expectTokens(.{}, "Hello, World! foo_bar x42 -- naïve café", &.{
        "hello", "world", "foo", "bar", "x42",
        "naïve",
        "café",
    });
    try expectTokens(.{}, "日本語 Ⅻ", &.{ "日本語", "ⅻ" });
    try expectTokens(.{ .lowercase = false }, "Hello hello", &.{ "Hello", "hello" });
    try expectTokens(.{}, "", &.{});
    try expectTokens(.{}, " ,;- ", &.{});
}

test "lowercasing is Rust's, final sigma and expanding mappings included" {
    // Σ is final after a cased letter with none following, as `str::to_lowercase` has it.
    try expectTokens(.{}, "ΑΣ ΑΣΑ Σ", &.{ "ας", "ασα", "σ" });
    // İ lowercases to two code points.
    try expectTokens(.{}, "İ", &.{"i\u{307}"});
}

test "stopwords are dropped before stemming" {
    try expectTokens(.{ .english_stopwords = true, .english_stemmer = true }, "The runners were running to THE dogs", &.{
        "runner", "run", "dog",
    });
}

/// Text values with the oracle's tokens for them (`conformance token-sample`,
/// lowercase only): `testdata/token_edge.txt`'s edge cases, then 600 values
/// of scifact and fiqa that hold a non-ASCII character, cut at 240 characters.
const token_sample = @embedFile("testdata/token_sample.jsonl");

/// Every line of `sample` the tokenizer splits or lowercases differently.
fn tokenMismatches(gpa: std.mem.Allocator, opts: Options, sample: []const u8) !usize {
    const Line = struct { text: []const u8, tokens: []const []const u8 };
    var mismatches: usize = 0;
    var lines = std.mem.splitScalar(u8, sample, '\n');
    while (lines.next()) |raw| {
        if (raw.len == 0) continue;
        const parsed = try std.json.parseFromSlice(Line, gpa, raw, .{});
        defer parsed.deinit();
        var it = TokenIterator.init(gpa, opts, parsed.value.text);
        defer it.deinit();
        var i: usize = 0;
        var same = true;
        while (try it.next()) |tok| : (i += 1) {
            if (i >= parsed.value.tokens.len or !std.mem.eql(u8, tok, parsed.value.tokens[i])) same = false;
        }
        if (i != parsed.value.tokens.len) same = false;
        if (!same) {
            if (mismatches < 10) std.log.warn("tokens differ for {s}", .{parsed.value.text});
            mismatches += 1;
        }
    }
    return mismatches;
}

test "the tokenizer agrees with the oracle on Unicode text" {
    try testing.expectEqual(@as(usize, 0), try tokenMismatches(testing.allocator, .{}, token_sample));
}

test "tokenizers apply prefix lengths to code points and keep identifier parts" {
    try expectTokens(.{ .kind = .prefix, .min_len = 2, .max_len = 3 }, "Élan x", &.{ "él", "éla" });
    try expectTokens(.{ .kind = .code }, "httpServer_id", &.{ "http", "server", "id", "httpserver", "httpserverid" });
    try expectTokens(.{ .kind = .whitespace, .custom = "\x12\x03THE" }, "The cat-dog\tsat.", &.{ "cat-dog", "sat." });
    try expectTokens(.{ .min_len = 2, .max_len = 3 }, "a Åb abcd", &.{"åb"});
}

/// Tokens of Qdrant's own tokenizers, one line per tokenizer, options, text
/// and kind of text: its `tokenizers/` at 534611115 compiled as they are but
/// for the multilingual one, printing what `tokenize` hands back.
const tokenizer_sample = @embedFile("testdata/tokenizers.jsonl");

test "every tokenizer agrees with Qdrant's, with every option, for documents and queries" {
    const Line = struct {
        kind: Kind,
        mode: Mode,
        lowercase: bool,
        stem: bool,
        stopwords: []const []const u8,
        min: u32,
        max: u32,
        text: []const u8,
        tokens: []const []const u8,
        detached: usize,
    };
    var lines = std.mem.tokenizeScalar(u8, tokenizer_sample, '\n');
    var seen: usize = 0;
    while (lines.next()) |raw| : (seen += 1) {
        const parsed = try std.json.parseFromSlice(Line, testing.allocator, raw, .{});
        defer parsed.deinit();
        const line = parsed.value;
        var custom: [64]u8 = undefined;
        var w = @import("../wire.zig").Writer.init(&custom);
        for (line.stopwords) |word| try w.writeStringField(2, word);
        var it = TokenIterator.init(testing.allocator, .{
            .kind = line.kind,
            .min_len = line.min,
            .max_len = line.max,
            .custom = w.written(),
            .lowercase = line.lowercase,
            .english_stemmer = line.stem,
        }, line.text);
        defer it.deinit();
        it.mode = line.mode;
        errdefer std.log.warn("{s}", .{raw});
        var detached: usize = 0;
        for (line.tokens) |want| {
            try testing.expectEqualStrings(want, (try it.next()) orelse return error.MissingToken);
            detached += @intFromBool(it.detached());
        }
        try testing.expectEqual(null, try it.next());
        if (line.mode == .document) try testing.expectEqual(line.detached, detached);
    }
    try testing.expect(seen > 400);
}
