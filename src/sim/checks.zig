//! Pointer-free diagnostics for exact replay of the small dense workload.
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
    for (workers.slots) |slot| add(&h, std.meta.activeTag(slot));
    for (io.conns) |*c| {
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
    if (engine.find("dss")) |coll| {
        add(&h, coll.operation_id);
        add(&h, coll.users.load(.acquire));
        add(&h, coll.index_state.load(.acquire));
        add(&h, coll.graph_count.load(.acquire));
        add(&h, coll.lifecycle.drain_running.load(.acquire));
        add(&h, coll.writes.credit);
        if (straw.core.collection.publishedGraph(coll)) |graph| add(&h, graph.checksum());
        for (0..coll.id_space.count()) |i| {
            const off: u32 = @intCast(i);
            add(&h, coll.id_space.external(off).hash());
            add(&h, coll.deleted.isSet(off));
            add(&h, coll.pointVersion(off));
            if (!coll.deleted.isSet(off)) {
                h.update(coll.space.rowBytes(off));
                h.update(coll.payload.get(off));
            }
        }
    }
    return h.final();
}

pub fn quiescent(workers: *Workers, engine: *Engine, keep: bool) !void {
    const io = &workers.server.io[0];
    if (workers.server.submit.count != 0 or io.completions.count != 0) return error.StrandedQueue;
    for (workers.slots) |slot| if (slot != .idle) return error.StrandedWorker;
    for (io.conns) |*c| {
        if (c.inflight.load(.acquire) != 0) return error.StrandedRequest;
        if (!keep) {
            if (c.state != .free) return error.StrandedConnection;
            continue;
        }
        if (c.state != .open or c.in_len != 0 or c.out.len != c.out_sent or c.paused) return error.DirtyConnection;
        for (c.scratch, 0..) |*sc, i| {
            if (sc.resp.stage != .none or c.h2c.streams[i].state != .idle) return error.StrandedStream;
        }
    }
    if (engine.find("dss")) |coll| {
        if (coll.users.load(.acquire) != 1 or coll.active_searches.load(.acquire) != 0 or
            coll.searches_before_in_place.load(.acquire) != 0) return error.LeakedHandle;
        if (coll.index_state.load(.acquire) == .building or coll.lifecycle.drain_running.load(.acquire) or
            coll.overwrite_log.active) return error.StrandedBackgroundWork;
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
