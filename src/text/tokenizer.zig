//! Qdrant text indexing and query tokenization. Word, prefix, code and
//! whitespace tokens share case conversion, stopword removal and stemming.
//!
//! "Alphanumeric" and "lowercase" are Rust's (`char::is_alphanumeric`,
//! `str::to_lowercase`, final sigma included), from `unicode_tables.zig`,
//! generated from the standard library of the rustc that builds the Qdrant
//! under comparison.

const std = @import("std");
const tables = @import("unicode_tables.zig");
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

fn inRanges(ranges: []const [2]u21, cp: u21) bool {
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (cp < ranges[mid][0]) {
            hi = mid;
        } else if (cp > ranges[mid][1]) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

/// `char::is_alphanumeric`.
pub fn isAlphanumeric(cp: u21) bool {
    if (cp < 0x80) return std.ascii.isAlphanumeric(@intCast(cp));
    return inRanges(&tables.alphanumeric, cp);
}

fn lowerOf(cp: u21) ?tables.Lower {
    var lo: usize = 0;
    var hi: usize = tables.lowercase.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const e = tables.lowercase[mid];
        if (cp < e.cp) {
            hi = mid;
        } else if (cp > e.cp) {
            lo = mid + 1;
        } else {
            return e;
        }
    }
    return null;
}

/// The code point that ends at byte `end` of `s`, and where it starts.
fn decodeBefore(s: []const u8, end: usize) struct { cp: u21, start: usize } {
    var start = end - 1;
    while (start > 0 and (s[start] & 0xC0) == 0x80) start -= 1;
    return .{ .cp = std.unicode.utf8Decode(s[start..end]) catch 0xFFFD, .start = start };
}

/// Rust's `case_ignorable_then_cased`: skip what final sigma skips, then is
/// the next character cased? `backward` walks from `at` to the start of `s`.
fn ignorableThenCased(s: []const u8, at: usize, backward: bool) bool {
    var i = at;
    while (true) {
        // SAFETY: both branches below assign it before it is read.
        var cp: u21 = undefined;
        if (backward) {
            if (i == 0) return false;
            const d = decodeBefore(s, i);
            cp = d.cp;
            i = d.start;
        } else {
            if (i >= s.len) return false;
            const n = std.unicode.utf8ByteSequenceLength(s[i]) catch return false;
            cp = std.unicode.utf8Decode(s[i..][0..n]) catch return false;
            i += n;
        }
        if (inRanges(&tables.sigma_skip, cp)) continue;
        return inRanges(&tables.sigma_cased, cp);
    }
}

/// `str::to_lowercase` of `s` (valid UTF-8), appended to `out`.
pub fn appendLowercase(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            try out.append(gpa, std.ascii.toLower(b));
            i += 1;
            continue;
        }
        const n = try std.unicode.utf8ByteSequenceLength(b);
        const cp = try std.unicode.utf8Decode(s[i..][0..n]);
        if (cp == 0x3A3) {
            // `map_uppercase_sigma`: final when a cased character precedes it
            // and none follows, across what final sigma skips.
            const final = ignorableThenCased(s, i, true) and !ignorableThenCased(s, i + n, false);
            try appendCodePoint(gpa, out, if (final) 0x3C2 else 0x3C3);
        } else if (lowerOf(cp)) |e| {
            for (e.to[0..e.len]) |t| try appendCodePoint(gpa, out, t);
        } else {
            try out.appendSlice(gpa, s[i..][0..n]);
        }
        i += n;
    }
}

fn appendCodePoint(gpa: std.mem.Allocator, out: *std.ArrayList(u8), cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = try std.unicode.utf8Encode(cp, &buf);
    try out.appendSlice(gpa, buf[0..n]);
}

/// What the text is, which `prefix` and `code` split differently: a document,
/// a filter's query, a ranking query or a phrase (`TokenizerTextKind`).
pub const Mode = enum { document, query, ranking, phrase };

/// The tokens of one text value, in order and with repeats, each valid until
/// the next call to `next`.
pub const TokenIterator = struct {
    gpa: std.mem.Allocator,
    opts: Options,
    text: []const u8,
    pos: usize = 0,
    mode: Mode = .document,
    prefix: []const u8 = "",
    prefix_end: usize = 0,
    prefix_len: usize = 0,
    /// The `code` tokenizer's current identifier, how much of it is read and,
    /// joining, how many parts between `_` it has so far.
    identifier: []const u8 = "",
    identifier_at: usize = 0,
    identifier_parts: usize = 0,
    /// The last token is one the `code` tokenizer joined: not part of the
    /// text's sequence, so in a phrase it is next to no other. Those come
    /// after every other token.
    detached: bool = false,
    /// A piece without its `_`, then a lowercased stopword: the piece is in
    /// `lowered` by then.
    scratch: std.ArrayList(u8) = .empty,
    lowered: std.ArrayList(u8) = .empty,
    stemmed: std.ArrayList(u8) = .empty,

    pub fn init(gpa: std.mem.Allocator, opts: Options, text: []const u8) TokenIterator {
        return .{ .gpa = gpa, .opts = opts, .text = text };
    }

    pub fn deinit(self: *TokenIterator) void {
        self.scratch.deinit(self.gpa);
        self.lowered.deinit(self.gpa);
        self.stemmed.deinit(self.gpa);
    }

    /// The next stretch of text to make a token of, before any processing.
    fn nextPiece(self: *TokenIterator) !?[]const u8 {
        return switch (self.opts.kind) {
            .word, .prefix => self.nextRun(.word),
            .whitespace => self.nextRun(.field),
            .code => self.nextCodePiece(),
        };
    }

    /// What a run is made of: alphanumeric characters, those and `_`, or
    /// anything but white space.
    const Run = enum { word, identifier, field };

    /// The next maximal run, as bytes of `text`.
    fn nextRun(self: *TokenIterator, comptime run: Run) !?[]const u8 {
        const s = self.text;
        while (self.pos < s.len) {
            const n, const in = try charAt(run, s, self.pos);
            if (in) break;
            self.pos += n;
        }
        if (self.pos >= s.len) return null;
        const start = self.pos;
        while (self.pos < s.len) {
            const n, const in = try charAt(run, s, self.pos);
            if (!in) break;
            self.pos += n;
        }
        return s[start..self.pos];
    }

    /// The length of the character at `i` and whether it belongs to a run.
    /// ASCII skips the decode and the tables: `char::is_alphanumeric` of an
    /// ASCII character is `[A-Za-z0-9]`. A full-text filter tokenizes every
    /// candidate's text, and the tables were 70% of its time.
    inline fn charAt(comptime run: Run, s: []const u8, i: usize) !struct { usize, bool } {
        const b = s[i];
        if (b < 0x80) return .{ 1, switch (run) {
            .word => std.ascii.isAlphanumeric(b),
            .identifier => std.ascii.isAlphanumeric(b) or b == '_',
            .field => !std.ascii.isWhitespace(b),
        } };
        const n = try std.unicode.utf8ByteSequenceLength(b);
        if (i + n > s.len) return error.Utf8InvalidStartByte;
        const cp = try std.unicode.utf8Decode(s[i..][0..n]);
        return .{ n, switch (run) {
            .word, .identifier => isAlphanumeric(cp),
            .field => !inRanges(&tables.white_space, cp),
        } };
    }

    /// Qdrant's `CodeTokenizer` (tokenizers/code.rs): every identifier's
    /// subwords in text order, then, in a document or a ranking query, the
    /// identifiers joined again. Joined ones are lowercase or absent: a query
    /// word with case changes is split, so it could not match one that kept
    /// them.
    fn nextCodePiece(self: *TokenIterator) !?[]const u8 {
        while (true) {
            if (self.detached) {
                if (try self.nextJoined()) |piece| return piece;
            } else if (try self.nextSubword()) |piece| return piece;
            if (try self.nextRun(.identifier)) |word| {
                self.identifier = word;
            } else {
                if (self.detached or !self.opts.lowercase or self.mode == .query or self.mode == .phrase) return null;
                self.detached = true;
                self.identifier = "";
                self.pos = 0;
            }
            self.identifier_at = 0;
            self.identifier_parts = 0;
        }
    }

    fn nextSubword(self: *TokenIterator) !?[]const u8 {
        const word = self.identifier;
        const at = &self.identifier_at;
        if (at.* == 0 and isNumber(word)) {
            at.* = word.len;
            return try self.withoutUnderscores(word);
        }
        while (at.* < word.len and word[at.*] == '_') at.* += 1;
        if (at.* == word.len) return null;
        const start = at.*;
        while (at.* < word.len and word[at.*] != '_') {
            if (at.* > start and startsSubword(word, at.*)) break;
            at.* += charLen(word, at.*);
        }
        return word[start..at.*];
    }

    /// The identifier's next part between `_` that case splits, whole, and
    /// after them the identifier without its `_` if it has several parts.
    fn nextJoined(self: *TokenIterator) !?[]const u8 {
        const word = self.identifier;
        const at = &self.identifier_at;
        if (isNumber(word)) return null;
        while (at.* < word.len) {
            if (word[at.*] == '_') {
                at.* += 1;
                continue;
            }
            const start = at.*;
            var split = false;
            while (at.* < word.len and word[at.*] != '_') : (at.* += charLen(word, at.*)) {
                if (at.* > start and startsSubword(word, at.*)) split = true;
            }
            self.identifier_parts += 1;
            if (split) return word[start..at.*];
        }
        if (self.identifier_parts < 2) return null;
        self.identifier_parts = 0;
        return try self.withoutUnderscores(word);
    }

    fn withoutUnderscores(self: *TokenIterator, word: []const u8) ![]const u8 {
        self.scratch.clearRetainingCapacity();
        for (word) |b| if (b != '_') try self.scratch.append(self.gpa, b);
        return self.scratch.items;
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
        try appendLowercase(self.gpa, &self.scratch, word);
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
        while (try self.nextPiece()) |piece| {
            var token = firstChars(piece, max_token_chars);
            if (self.opts.lowercase) {
                self.lowered.clearRetainingCapacity();
                try appendLowercase(self.gpa, &self.lowered, token);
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
            if (partial) return firstChars(token, self.opts.max_len);
            self.prefix = token;
            self.prefix_len = 0;
            self.prefix_end = 0;
            if (self.nextPrefix()) |part| return part;
        }
        return null;
    }
};

/// The first `n` characters of `s`, valid UTF-8.
fn firstChars(s: []const u8, n: usize) []const u8 {
    if (s.len <= n) return s; // a character is a byte at least
    var end: usize = 0;
    var count: usize = 0;
    while (end < s.len and count < n) : (count += 1) end += charLen(s, end);
    return s[0..end];
}

/// The bytes of the character at `i` of valid UTF-8.
fn charLen(s: []const u8, i: usize) usize {
    return std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
}

/// A number literal, which `code` keeps whole but for its `_`.
fn isNumber(word: []const u8) bool {
    return word.len > 0 and std.ascii.isDigit(word[0]);
}

/// `CharClass` of tokenizers/code.rs, `_` aside: caseless letters are lower.
const CharClass = enum { upper, lower, digit };

fn classOf(cp: u21) CharClass {
    if (cp < 0x80) {
        const b: u8 = @intCast(cp);
        return if (std.ascii.isUpper(b)) .upper else if (std.ascii.isDigit(b)) .digit else .lower;
    }
    return if (inRanges(&tables.uppercase, cp)) .upper else if (inRanges(&tables.numeric, cp)) .digit else .lower;
}

/// Whether `word` has a lowercase (or caseless) letter at `i`.
fn lowerAt(word: []const u8, i: usize) bool {
    if (i >= word.len or word[i] == '_') return false;
    return classOf(std.unicode.utf8Decode(word[i..][0..charLen(word, i)]) catch return false) == .lower;
}

/// Whether a subword starts at `i`, a character after another that is not
/// `_`: an uppercase letter after a lowercase one or a digit (`camelCase`),
/// or the last of several before a lowercase one (`HTTPServer`), unless that
/// is a plural `s` (`getURLs`).
fn startsSubword(word: []const u8, i: usize) bool {
    const n = charLen(word, i);
    if (classOf(std.unicode.utf8Decode(word[i..][0..n]) catch return false) != .upper) return false;
    if (classOf(decodeBefore(word, i).cp) != .upper) return true;
    const after = i + n;
    return lowerAt(word, after) and !(word[after] == 's' and !lowerAt(word, after + 1));
}

/// `word` stemmed with the English Snowball stemmer, as Qdrant's
/// `qdrant-rust-stemmers` 1.2.2 stems it, in `buf`, which must hold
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

test "the ASCII fast path agrees with the tables on every ASCII character" {
    for (0..0x80) |c| {
        const s = [_]u8{@intCast(c)};
        const n, const alnum = try TokenIterator.charAt(.word, &s, 0);
        try testing.expectEqual(@as(usize, 1), n);
        try testing.expectEqual(isAlphanumeric(@intCast(c)), alnum);
    }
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
            detached += @intFromBool(it.detached);
        }
        try testing.expectEqual(null, try it.next());
        if (line.mode == .document) try testing.expectEqual(line.detached, detached);
    }
    try testing.expect(seen > 400);
}
