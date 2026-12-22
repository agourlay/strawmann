//! Rust's view of characters: what is alphanumeric, white space or a case,
//! and how a string is lowercased. From `unicode_tables.zig`, generated from
//! the standard library of the rustc that builds the Qdrant under comparison.

const std = @import("std");
const tables = @import("unicode_tables.zig");

pub fn inRanges(ranges: []const [2]u21, cp: u21) bool {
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
pub fn decodeBefore(s: []const u8, end: usize) struct { cp: u21, start: usize } {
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

/// The first `n` characters of `s`, valid UTF-8.
pub fn firstChars(s: []const u8, n: usize) []const u8 {
    if (s.len <= n) return s; // a character is a byte at least
    var end: usize = 0;
    var count: usize = 0;
    while (end < s.len and count < n) : (count += 1) end += charLen(s, end);
    return s[0..end];
}

/// The bytes of the character at `i` of valid UTF-8.
pub fn charLen(s: []const u8, i: usize) usize {
    return std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
}

/// `CharClass` of tokenizers/code.rs, `_` aside: caseless letters are lower.
pub const CharClass = enum { upper, lower, digit };

pub fn classOf(cp: u21) CharClass {
    if (cp < 0x80) {
        const b: u8 = @intCast(cp);
        return if (std.ascii.isUpper(b)) .upper else if (std.ascii.isDigit(b)) .digit else .lower;
    }
    return if (inRanges(&tables.uppercase, cp)) .upper else if (inRanges(&tables.numeric, cp)) .digit else .lower;
}
