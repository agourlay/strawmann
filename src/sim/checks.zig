//! Pointer-free diagnostics for exact replay of the simulated collections.
const std = @import("std");
const straw = @import("strawmann");
const Workers = straw.net.schedule.Workers;
const Engine = straw.api.Engine;

fn add(h: *std.hash.Wyhash, value: anytype) void {
    std.hash.autoHash(h, value);
}

pub fn fingerprint(workers: *Workers, engine: *Engine) u64 {
    var h = std.hash.Wyhash.init(0);
    add(&h, straw.sysinfo.monotonicNs());
    const io = &workers.server.io[0];
    add(&h, workers.server.submit.count);
    add(&h, io.completions.count);
    for (workers.slots[0..workers.active]) |slot| add(&h, std.meta.activeTag(slot));
    for (io.conns[0..workers.active]) |*c| {
        add(&h, c.state);
        if (c.state == .free) continue;
        add(&h, c.inflight.load(.acquire));
        add(&h, c.h2c.send_window);
        add(&h, c.in_len);
        add(&h, c.out.len - c.out_sent);
        for (c.scratch, 0..) |*sc, i| {
            const stream = &c.h2c.streams[i];
            add(&h, stream.state);
            add(&h, stream.id);
            add(&h, stream.window);
            add(&h, sc.resp.stage);
            add(&h, sc.resp.off);
        }
    }
    for (engine.collections.items) |coll| {
        const primary = std.mem.eql(u8, coll.name, "dss");
        if (!primary) {
            h.update(coll.name);
            add(&h, coll.payload.fields.items.len);
            if (coll.sparse) |sp| {
                add(&h, sp.holders);
                add(&h, sp.stale);
            }
            for (coll.extra) |col| h.update(col.name);
        }
        add(&h, coll.operation_id);
        add(&h, coll.users.load(.acquire));
        add(&h, coll.index.state.load(.acquire));
        add(&h, coll.index.graph_count.load(.acquire));
        add(&h, coll.lifecycle.drain_running.load(.acquire));
        add(&h, coll.writes.credit);
        if (straw.core.collection.publishedGraph(coll)) |graph| add(&h, graph.checksum());
        for (0..coll.id_space.count()) |i| {
            const off: u32 = @intCast(i);
            add(&h, coll.id_space.external(off).hash());
            add(&h, coll.deleted.isSet(off));
            add(&h, coll.pointVersion(off));
            if (!coll.deleted.isSet(off)) {
                if (!primary) add(&h, coll.hasDense(off));
                if (coll.sparse) |sp| {
                    add(&h, coll.hasSparse(off));
                    add(&h, sp.gens[off]);
                    h.update(std.mem.sliceAsBytes(sp.vectors[off]));
                }
                if (coll.hasDense(off)) {
                    if (coll.multi) |*multi| {
                        h.update(std.mem.sliceAsBytes(multi.get(off)));
                    } else h.update(coll.space.rowBytes(off));
                }
                for (coll.extra) |col| {
                    add(&h, col.has(off));
                    if (col.has(off)) switch (col.rows[off]) {
                        .none => unreachable,
                        .sparse => |pairs| h.update(std.mem.sliceAsBytes(pairs)),
                        .dense => |v| h.update(std.mem.sliceAsBytes(v)),
                    };
                }
                h.update(coll.payload.get(off));
            }
        }
    }
    return h.final();
}

/// The published graph and codes against the rows they stand for. A search
/// mostly hides what is wrong here: a tombstone still linked costs time, and
/// a stale code only changes which candidates are rescored. `writing`: an
/// index job is suspended between its own steps.
pub fn published(coll: *straw.core.Collection, writing: bool) !void {
    const index = &coll.index;
    const count = index.graph_count.load(.acquire);
    if (count > coll.id_space.count()) return error.GraphBeyondRows;
    const graph = straw.core.collection.publishedGraph(coll) orelse {
        return if (count != 0) error.MissingGraph else {};
    };
    if (graph.count != count) return error.GraphCountMismatch;
    // A build records what it leaves out before it publishes the graph
    // without it, and a failed one leaves that record behind.
    if (writing or index.state.load(.acquire) == .building or index.failure.load(.acquire) != 0) return;

    var dead: usize = 0;
    var revived: usize = 0;
    for (0..coll.id_space.count()) |i| {
        const deleted = coll.deleted.isSet(@intCast(i));
        if (index.unlinked.isSet(i)) {
            revived += @intFromBool(!deleted);
        } else if (i < count) dead += @intFromBool(deleted);
    }
    if (index.deleted_since_build.load(.acquire) != dead) return error.MiscountedTombstones;
    if (index.revived_unlinked.load(.acquire) != revived) return error.MiscountedRevivals;

    if (graph.params.m0 != 0) for (0..count) |i| {
        for (0..@as(usize, graph.node_levels[i]) + 1) |level| {
            for (graph.neighbours(@intCast(i), @intCast(level))) |to| {
                if (to == straw.index.hnsw.empty_neighbour) break;
                if (to >= count) return error.LinkBeyondGraph;
                if (index.unlinked.isSet(to)) return error.VacuumedPointLinked;
            }
        }
    };

    // Search scans when the graph gives it too little, so an unreachable row
    // shows in no answer. A drain does not repair what its pruning evicts, but
    // the simulated collections are too small for that to have cut a row off.
    // Not the engine's allocator, which can be failing.
    if (graph.params.m0 != 0 and count != 0) {
        const alloc = std.heap.smp_allocator;
        const seen = try straw.index.build.reached(alloc, graph);
        defer alloc.free(seen);
        for (seen, 0..) |arrived, i| if (!arrived and !index.unlinked.isSet(i)) return error.UnreachableRow;
    }

    // Unlike the main links, a block's may reach a point revived since.
    const offsets = graph.payload_offsets;
    if (offsets.len > 0) {
        if (offsets.len > count + 1 or offsets[0] != 0 or offsets[offsets.len - 1] != graph.payload_links.len) return error.PayloadLinkTable;
        for (offsets[1..], offsets[0 .. offsets.len - 1]) |next, at| if (next < at) return error.PayloadLinkTable;
        for (0..offsets.len - 1) |i| for (graph.payloadLinks(@intCast(i))) |to| {
            if (to >= count) return error.PayloadLinkBeyondGraph;
            if (to == i) return error.PayloadSelfLink;
        };
    }

    const quant = index.quant.load(.acquire) orelse return;
    if (quant.store != .scalar) return;
    const scalar = &quant.store.scalar;
    // SAFETY: only the first `dim` entries are used, each written before it is read.
    var row: [8]f32 = undefined;
    var codes: [8]u8 = undefined;
    const dim = scalar.dim;
    if (dim > row.len) return error.WideSimulatedVector;
    for (0..count) |i| {
        const off: u32 = @intCast(i);
        if (!coll.hasDense(off)) continue;
        straw.quant.scalar.encode(scalar.params, codes[0..dim], coll.space.readInto(off, row[0..dim]));
        if (!std.mem.eql(u8, codes[0..dim], scalar.row(off))) return error.StaleCodes;
    }
}

pub fn quiescent(workers: *Workers, engine: *Engine, keep: bool) !void {
    const io = &workers.server.io[0];
    if (workers.server.submit.count != 0 or io.completions.count != 0) return error.StrandedQueue;
    for (workers.slots) |slot| if (slot != .idle) return error.StrandedWorker;
    for (io.conns, 0..) |*c, index| {
        if (c.inflight.load(.acquire) != 0) return error.StrandedRequest;
        if (!keep or index >= workers.active) {
            if (c.state != .free) return error.StrandedConnection;
            continue;
        }
        if (c.state != .open or c.in_len != 0 or c.out.len != c.out_sent or c.paused) return error.DirtyConnection;
        for (c.scratch, 0..) |*sc, i| {
            if (sc.resp.stage != .none or c.h2c.streams[i].state != .idle) return error.StrandedStream;
        }
    }
    for (engine.collections.items) |coll| {
        if (coll.users.load(.acquire) != 1 or coll.readers.active.load(.acquire) != 0 or
            coll.readers.before_in_place.load(.acquire) != 0) return error.LeakedHandle;
        if (coll.index.state.load(.acquire) == .building or coll.lifecycle.drain_running.load(.acquire) or
            coll.index.overwrite_log.active) return error.StrandedBackgroundWork;
        var live: usize = 0;
        for (0..coll.id_space.count()) |i| {
            const off: u32 = @intCast(i);
            if (coll.deleted.isSet(off)) continue;
            if (coll.liveOffset(coll.id_space.external(off)) != off) return error.InconsistentIdMap;
            live += 1;
        }
        if (live != coll.count()) return error.InconsistentLiveCount;
    }
}
