//! How each tokenizer cuts a text into pieces, before a piece is made a
//! token of (`tokenizer.zig`).

const std = @import("std");
const chars = @import("chars.zig");
const tables = @import("unicode_tables.zig");

/// The pieces of one text, in order, as its tokenizer cuts them.
pub const Splitter = union(enum) {
    word: Runs(.word),
    field: Runs(.field),
    code: Code,

    /// The next piece, valid until the next call. `join` and `scratch` are
    /// `Code.next`'s.
    pub fn next(self: *Splitter, gpa: std.mem.Allocator, scratch: *std.ArrayList(u8), join: bool) !?[]const u8 {
        return switch (self.*) {
            .word => |*r| r.next(),
            .field => |*r| r.next(),
            .code => |*c| c.next(gpa, scratch, join),
        };
    }
};

/// What a run is made of: alphanumeric characters, those and `_`, or
/// anything but white space.
const Run = enum { word, identifier, field };

/// The maximal runs of a text.
fn Runs(comptime run: Run) type {
    return struct {
        const Self = @This();
        text: []const u8,
        pos: usize = 0,

        /// The next maximal run, as bytes of `text`.
        pub fn next(self: *Self) !?[]const u8 {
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
    };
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
        .word, .identifier => chars.isAlphanumeric(cp),
        .field => !chars.inRanges(&tables.white_space, cp),
    } };
}

/// Qdrant's `CodeTokenizer` (tokenizers/code.rs): every identifier's
/// subwords in text order, then, in a document or a ranking query, the
/// identifiers joined again (`join`).
const Code = struct {
    identifiers: Runs(.identifier),
    /// The current identifier, how much of it is read and, joining, how many
    /// parts between `_` it has so far.
    word: []const u8 = "",
    at: usize = 0,
    parts: usize = 0,
    /// Past the last subword, on to the joined identifiers.
    joining: bool = false,

    /// Joined identifiers are lowercase or absent: a query word with case
    /// changes is split, so it could not match one that kept them. `scratch`
    /// holds a piece whose `_` were dropped.
    pub fn next(self: *Code, gpa: std.mem.Allocator, scratch: *std.ArrayList(u8), join: bool) !?[]const u8 {
        while (true) {
            if (self.joining) {
                if (try self.nextJoined(gpa, scratch)) |piece| return piece;
            } else if (try self.nextSubword(gpa, scratch)) |piece| return piece;
            if (try self.identifiers.next()) |word| {
                self.word = word;
            } else {
                if (self.joining or !join) return null;
                self.joining = true;
                self.word = "";
                self.identifiers.pos = 0;
            }
            self.at = 0;
            self.parts = 0;
        }
    }

    fn nextSubword(self: *Code, gpa: std.mem.Allocator, scratch: *std.ArrayList(u8)) !?[]const u8 {
        const word = self.word;
        const at = &self.at;
        if (at.* == 0 and isNumber(word)) {
            at.* = word.len;
            return try withoutUnderscores(gpa, scratch, word);
        }
        while (at.* < word.len and word[at.*] == '_') at.* += 1;
        if (at.* == word.len) return null;
        const start = at.*;
        while (at.* < word.len and word[at.*] != '_') {
            if (at.* > start and startsSubword(word, at.*)) break;
            at.* += chars.charLen(word, at.*);
        }
        return word[start..at.*];
    }

    /// The identifier's next part between `_` that case splits, whole, and
    /// after them the identifier without its `_` if it has several parts.
    fn nextJoined(self: *Code, gpa: std.mem.Allocator, scratch: *std.ArrayList(u8)) !?[]const u8 {
        const word = self.word;
        const at = &self.at;
        if (isNumber(word)) return null;
        while (at.* < word.len) {
            if (word[at.*] == '_') {
                at.* += 1;
                continue;
            }
            const start = at.*;
            var split = false;
            while (at.* < word.len and word[at.*] != '_') : (at.* += chars.charLen(word, at.*)) {
                if (at.* > start and startsSubword(word, at.*)) split = true;
            }
            self.parts += 1;
            if (split) return word[start..at.*];
        }
        if (self.parts < 2) return null;
        self.parts = 0;
        return try withoutUnderscores(gpa, scratch, word);
    }

    fn withoutUnderscores(gpa: std.mem.Allocator, scratch: *std.ArrayList(u8), word: []const u8) ![]const u8 {
        scratch.clearRetainingCapacity();
        for (word) |b| if (b != '_') try scratch.append(gpa, b);
        return scratch.items;
    }
};

/// A number literal, which `code` keeps whole but for its `_`.
fn isNumber(word: []const u8) bool {
    return word.len > 0 and std.ascii.isDigit(word[0]);
}

/// Whether `word` has a lowercase (or caseless) letter at `i`.
fn lowerAt(word: []const u8, i: usize) bool {
    if (i >= word.len or word[i] == '_') return false;
    return chars.classOf(std.unicode.utf8Decode(word[i..][0..chars.charLen(word, i)]) catch return false) == .lower;
}

/// Whether a subword starts at `i`, a character after another that is not
/// `_`: an uppercase letter after a lowercase one or a digit (`camelCase`),
/// or the last of several before a lowercase one (`HTTPServer`), unless that
/// is a plural `s` (`getURLs`).
fn startsSubword(word: []const u8, i: usize) bool {
    const n = chars.charLen(word, i);
    if (chars.classOf(std.unicode.utf8Decode(word[i..][0..n]) catch return false) != .upper) return false;
    if (chars.classOf(chars.decodeBefore(word, i).cp) != .upper) return true;
    const after = i + n;
    return lowerAt(word, after) and !(word[after] == 's' and !lowerAt(word, after + 1));
}

test "the ASCII fast path agrees with the tables on every ASCII character" {
    for (0..0x80) |c| {
        const s = [_]u8{@intCast(c)};
        const n, const alnum = try charAt(.word, &s, 0);
        try std.testing.expectEqual(@as(usize, 1), n);
        try std.testing.expectEqual(chars.isAlphanumeric(@intCast(c)), alnum);
    }
}
