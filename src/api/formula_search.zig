//! A `formula` query over the points its prefetch stages return; the
//! expression itself is `core/formula.zig`.

const std = @import("std");
const core = @import("../core/core.zig");
const index = @import("../index/index.zig");
const msg = @import("../proto/messages.zig");
const reply_mod = @import("reply.zig");
const QueryFailure = reply_mod.QueryFailure;
const Searched = reply_mod.Searched;
const decodeFailure = reply_mod.decodeFailure;
const refuse = reply_mod.refuse;
const Context = @import("engine.zig").Context;
const workspace_mod = @import("workspace.zig");
const Workspace = workspace_mod.Workspace;
const fusion_mod = @import("fusion.zig");
const Stages = fusion_mod.Stages;

/// Decode a formula and bind its conditions and variables to the
/// collection's payload indexes. Why it was refused, or null.
pub fn prepareFormula(coll: *core.Collection, bytes: []const u8, f: *core.formula.Formula) ?QueryFailure {
    msg.decodeFormula(bytes, f) catch |e| return decodeFailure(e, "malformed formula", "malformed formula");
    if (f.conds.needsBinding()) coll.payload.bindFlat(&f.conds);
    if (f.vars.must_len != 0) {
        coll.payload.lockFields();
        defer coll.payload.unlockFields();
        for (f.var_names[0..f.vars.must_len], 0..) |name, i| {
            const field = coll.payload.field(name) orelse {
                if (coll.config.strict_enabled == true and coll.config.limits.unindexed_filtering_retrieve == false) return .{ .status = .invalid_argument, .message = "formula expression requires an indexed field" };
                continue;
            };
            f.var_sources[i] = core.formula.Source.fromField(field);
        }
    }
    return null;
}

/// A formula over the points its prefetch stages return
/// (`core/formula.zig`): each point once, scored by the expression over its
/// stage scores (as each stage reports them) and its payload. A point the
/// formula cannot score fails the query, as in Qdrant.
pub fn formulaOverStages(ctx: *Context, coll: *core.Collection, f: *const core.formula.Formula, stages: *const Stages, want: usize) Searched {
    const buf = stages.hits;
    const total = buf.len;
    var stage_of: [msg.max_prefetch * Workspace.max_limit]u8 = undefined;
    for (0..stages.len) |i| @memset(stage_of[stages.starts[i]..stages.starts[i + 1]], @intCast(i));
    // Grouped by point; a stable sort keeps each point's stages in order.
    var order: [msg.max_prefetch * Workspace.max_limit]u32 = undefined;
    for (order[0..total], 0..) |*o, k| o.* = @intCast(k);
    std.mem.sort(u32, order[0..total], buf, struct {
        fn lt(b: []index.Candidate, x: u32, y: u32) bool {
            return b[x].id < b[y].id or (b[x].id == b[y].id and x < y);
        }
    }.lt);
    var top = index.TopK.init(ctx.workspace.results, want);
    var i: usize = 0;
    while (i < total) {
        const id = buf[order[i]].id;
        var scores: core.formula.Scores = @splat(null);
        while (i < total and buf[order[i]].id == id) : (i += 1) {
            const k = order[i];
            if (scores[stage_of[k]] == null) scores[stage_of[k]] = buf[k].score;
        }
        var detail: []const u8 = "";
        const s = core.formula.score(f, .{ .blob = coll.payload.get(id), .scores = &scores }, &detail) catch |e| {
            return refuse(.invalid_argument, formulaFailure(e, detail));
        };
        top.push(.{ .id = id, .score = s });
    }
    return .{ .ok = top.finish() };
}

threadlocal var formula_detail: [256]u8 = undefined;

/// Qdrant's messages for a point the formula cannot score.
fn formulaFailure(e: core.formula.EvalError, detail: []const u8) []const u8 {
    const shown = detail[0..@min(detail.len, 120)];
    return switch (e) {
        error.NoValue => std.fmt.bufPrint(&formula_detail, "Expected number value for {s} in the payload and/or in the formula defaults. Error: No value found in a payload nor defaults", .{shown}),
        error.NotANumber => std.fmt.bufPrint(&formula_detail, "Expected number value for {s} in the payload and/or in the formula defaults. Error: Value is not a number", .{shown}),
        error.NonFinite => std.fmt.bufPrint(&formula_detail, "The expression {s} produced a non-finite number", .{shown}),
    } catch "the formula could not score a point";
}
