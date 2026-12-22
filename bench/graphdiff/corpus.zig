//! The `.fbin` corpus `graph-diff` builds over, and its queries.

const std = @import("std");
const strawmann = @import("strawmann");

const build_hnsw = strawmann.index.build;
const Flat = strawmann.index.flat.Flat;
const dist = strawmann.dist;

/// A `.fbin`: `u32 count`, `u32 dim`, then `count * dim` little-endian f32.
///
/// Mapped rather than read, so two runs over SIFT1M share one page cache copy
/// and the 512 MB does not land in this process's heap.
pub const Corpus = struct {
    /// The rows. `flat.order[node]` is the vector node `node` holds, or
    /// identity when null.
    ///
    /// The harness does not upload SIFT1M in file order: bfb sends batches over
    /// several connections and the server assigns each point the next offset as
    /// it arrives, so which vector becomes node 7 is decided by arrival. That
    /// matters more than it sounds, because `hnsw.assignLevel` is a pure
    /// function of the *node id*: a different arrival order is a different set
    /// of upper-level nodes and a different entry point, not merely a different
    /// interleaving of the same build.
    flat: Flat,
    count: usize,
    map: []align(4096) const u8,

    pub fn open(path: []const u8, kernel: dist.Kernel, limit: usize) !Corpus {
        const fd = std.os.linux.open(
            try nullTerm(path),
            .{ .ACCMODE = .RDONLY },
            0,
        );
        if (std.os.linux.errno(fd) != .SUCCESS) return error.OpenFailed;
        const fdi: i32 = @intCast(fd);
        defer _ = std.os.linux.close(fdi);

        const end = std.os.linux.lseek(fdi, 0, std.os.linux.SEEK.END);
        if (std.os.linux.errno(end) != .SUCCESS) return error.StatFailed;
        const size: usize = end;
        if (size < 8) return error.ShortFile;

        const rc = std.os.linux.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fdi, 0);
        if (std.os.linux.errno(rc) != .SUCCESS) return error.MapFailed;
        const ptr: [*]align(4096) const u8 = @ptrFromInt(rc);
        const map = ptr[0..size];

        const count: usize = std.mem.readInt(u32, map[0..4], .little);
        const dim: usize = std.mem.readInt(u32, map[4..8], .little);
        if (dim == 0 or count == 0) return error.EmptyCorpus;
        if (8 + count * dim * 4 > size) return error.ShortFile;

        const n = if (limit == 0) count else @min(limit, count);
        const floats: [*]const f32 = @ptrCast(@alignCast(map.ptr + 8));
        return .{
            .flat = .{ .dim = dim, .vectors = floats[0 .. n * dim], .kernel = kernel },
            .count = n,
            .map = map,
        };
    }

    pub fn close(self: *Corpus) void {
        _ = std.os.linux.munmap(self.map.ptr, self.map.len);
    }

    /// The vector node `node` holds.
    pub fn vectorOf(self: *const Corpus, node: u32) u32 {
        return self.flat.vectorOf(node);
    }

    pub fn row(self: *const Corpus, node: u32) []const f32 {
        return self.flat.row(node);
    }

    /// The row of a *vector*, which is what ground truth and the diff speak in.
    pub fn vectorRow(self: *const Corpus, vec: u32) []const f32 {
        return self.flat.vectorRow(vec);
    }

    pub fn scorer(self: *const Corpus) build_hnsw.Scorer {
        return .{ .ctx = @ptrCast(&self.flat), .between = Flat.between };
    }

    /// A query bound to the corpus, the shape `hnsw.Index` scores against.
    pub fn probe(self: *const Corpus, query: []const f32) Flat.Probe {
        return self.flat.probe(query);
    }
};

var path_buf: [4096]u8 = undefined;

fn nullTerm(path: []const u8) ![*:0]const u8 {
    if (path.len + 1 > path_buf.len) return error.PathTooLong;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    return @ptrCast(&path_buf);
}
