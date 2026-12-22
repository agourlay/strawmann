//! The readers inside a collection: who is searching or scrolling now, and
//! so when what a writer replaced is unreachable.

const std = @import("std");
const RowVersions = @import("row_versions.zig").RowVersions;

pub const Readers = struct {
    /// Searches currently inside `search` or `searchQuantized`.
    ///
    /// The reclamation rule in one sentence: a search increments this *before*
    /// reading `graph` or `quant`, so once the counter reaches zero after a
    /// replacement has been published, every search that could still be
    /// holding the old pointer has finished and it can be freed.
    ///
    /// This is quiescent-state reclamation with a single counter rather than
    /// epochs or hazard pointers. It is enough here because there is exactly
    /// one writer (the build thread), replacements are rare, and the readers
    /// are short: the longest is W9's exact scan at ~28 ms.
    ///
    /// On a cache line of its own (the alignment pads the struct to one):
    /// every search writes it, and what the collection keeps beside it, the
    /// row versions, is read per scored node.
    active: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),
    /// The searches among `active` that began before
    /// `versions.in_place` was set (`SearchGuard.before_in_place`).
    before_in_place: std.atomic.Value(usize) = .init(0),

    /// Announce that rows are no longer write-once, before the first one is.
    ///
    /// The order matters and the other one has a hole in it. Setting the flag
    /// *after* the first in-place write leaves every reader already inside a score
    /// unguarded for exactly the write that needs guarding. Setting it first and
    /// then draining the searches that are already running closes it: after this
    /// returns, every search that starts will check the version, and every search
    /// that could have skipped the check has finished.
    ///
    /// The drain costs one wait, once per collection, on the first update. Called
    /// with the write lock held, so only one thread can be here.
    ///
    /// The flag and the counter are a store-buffering pair (Dekker): this thread
    /// publishes the flag then reads the counter, a search increments the counter
    /// (`SearchGuard.begin`) then reads the flag (`Probe.scoreNode`). With a
    /// release store here and an acquire load there, x86 may let this thread's
    /// store sit in its store buffer past its own load, so both sides read the
    /// old value: the drain sees zero while a search that will never check the
    /// version is inside. So the publish is a seq_cst read-modify-write and the
    /// counter read after it is seq_cst, and the reader's two accesses are
    /// seq_cst as well, which is the four-way ordering the store-buffering
    /// litmus test needs. Zig has no `@fence` (0.16, 0.17); a seq_cst RMW is the
    /// portable spelling of the full barrier, and on x86 the reader's cost is
    /// nil (a locked RMW already is one, a seq_cst load is a plain load).
    ///
    /// It drains `before_in_place`, not `active`: only the
    /// searches that began before the flag can skip the check, and under a
    /// saturating search load the total never reads zero, so waiting for it
    /// held the first overwrite (and the write lock) for as long as the load ran.
    pub fn beginInPlace(self: *Readers, versions: *RowVersions) void {
        if (versions.in_place.load(.monotonic)) return;
        _ = versions.in_place.swap(true, .seq_cst);
        while (self.before_in_place.load(.seq_cst) != 0) std.Thread.yield() catch |e| std.log.debug("yield: {t}", .{e});
    }
};

/// Marks a search as in flight, so a rebuild knows when its predecessor's
/// graph is unreachable.
///
/// Acquired *before* the collection's `graph` or `quant` pointer is read and
/// released after the last use of either. Both orderings matter: the acquire
/// on entry pairs with the release on exit so the reclaiming thread cannot
/// observe zero while a reader is still inside.
pub const SearchGuard = struct {
    readers: *Readers,
    /// Counted in `Readers.before_in_place`: begun while rows were still
    /// write-once, so a first overwrite must wait for it (`beginInPlace`).
    before_in_place: bool = false,

    /// `coll` is a `*const Collection`, untyped so that this file is a leaf
    /// the collection can hold its counters from.
    pub fn begin(coll: anytype) SearchGuard {
        // Cast away const: the counter is the one part of a collection that a
        // *reader* mutates, which is what makes an otherwise immutable-during-
        // search structure reclaimable at all.
        const readers: *Readers = @constCast(&coll.readers);
        // seq_cst, not acquire, and the same is required of what it pairs
        // with. Three reclamation rules have this shape: a reader bumps this
        // counter and *then* loads a pointer the writer may be replacing,
        // while the writer replaces the pointer and *then* reads this counter
        // to decide the old one is unreachable. That is store buffering, and
        // acquire/release does not forbid the outcome that breaks it -- the
        // reader seeing the old pointer while the writer sees a zero count,
        // and freeing it underneath. Only seq_cst on all four accesses does,
        // so `publishedGraph`, `Index.quant`, `Scroll.published` and the
        // two counter loads (`reclaimRetired`, `Scroll.retire`) are seq_cst
        // as well. On x86 every one of them is the instruction it already
        // was, a locked RMW or a plain mov; the guarantee is for the weaker
        // models the source is written against, not for this host.
        //
        // The fourth instance is `beginInPlace`'s, whose other half is the
        // load of `versions.in_place` in `Probe.scoreNode`.
        _ = readers.active.fetchAdd(1, .seq_cst);
        // Once rows are overwritten in place every search checks versions,
        // and nothing waits for it. Before that, the same store-buffering
        // pair as above: count first, then read the flag, and stand down if
        // it was already set.
        if (coll.versions.in_place.load(.monotonic)) return .{ .readers = readers };
        _ = readers.before_in_place.fetchAdd(1, .seq_cst);
        if (coll.versions.in_place.load(.seq_cst)) {
            _ = readers.before_in_place.fetchSub(1, .release);
            return .{ .readers = readers };
        }
        return .{ .readers = readers, .before_in_place = true };
    }

    pub fn end(self: SearchGuard) void {
        if (self.before_in_place) _ = self.readers.before_in_place.fetchSub(1, .release);
        _ = self.readers.active.fetchSub(1, .release);
    }
};
