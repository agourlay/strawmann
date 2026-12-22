//! A formula query's expression, as decoded (`proto/filter.zig`,
//! `decodeFormula`) and evaluated (`formula_eval.zig`): a fixed array of
//! nodes, decoded once per query, so a query allocates nothing (§6.3). The
//! semantics are in `formula.zig`'s doc.

const filter = @import("filter.zig");

pub const max_nodes = 64;
/// `$score[i]` past this matches no prefetch: `QueryPoints` holds at most
/// eight stages (`messages.max_prefetch`).
pub const max_scores = 8;

pub const Op = enum(u8) {
    constant,
    score,
    payload,
    condition,
    sum,
    mult,
    max,
    min,
    neg,
    abs,
    sqrt,
    exp,
    ln,
    log10,
    acosh,
    div,
    pow,
    exp_decay,
    gauss_decay,
    lin_decay,
};

pub const Node = struct {
    op: Op,
    /// The child, the first of a list's children in `kids`, a variable,
    /// a condition, or a prefetch index.
    a: u16 = 0,
    /// The second child (a decay's target), or a list's length.
    b: u16 = 0,
    /// What the op carries beyond its children.
    arg: Arg = .none,
};

/// A node's own operand, per op.
pub const Arg = union(enum) {
    none,
    /// A constant's value.
    constant: f64,
    /// A quotient's value when its divisor is zero; without one, the
    /// quotient fails.
    div_default: f64,
    /// A decay's lambda, and whether `b` is its target (else 0).
    decay: struct { lambda: f64, target: bool },
};

/// A default for a payload variable: a number, or a value that is not one.
pub const Default = union(enum) { none, number: f64, not_number };

pub const Formula = struct {
    // SAFETY: only the first `n_nodes` entries are read.
    nodes: [max_nodes]Node = undefined,
    n_nodes: u16 = 0,
    // SAFETY: only the first `n_kids` entries are read.
    kids: [max_nodes]u16 = undefined,
    n_kids: u16 = 0,
    root: u16 = 0,
    /// Payload variables, variable `i` the path of `vars.must[i]`.
    vars: filter.FlatFilter = .{},
    // SAFETY: only the first `vars.must_len` entries are read.
    var_names: [filter.max_conditions][]const u8 = undefined,
    var_sources: [filter.max_conditions]@import("formula_value.zig").Source = @splat(.payload),
    var_defaults: [filter.max_conditions]Default = @splat(.none),
    /// Conditions, condition `i` all of `conds.must[cond_start[i]..][0..cond_len[i]]`.
    conds: filter.FlatFilter = .{},
    cond_start: [filter.max_conditions]u8 = @splat(0),
    cond_len: [filter.max_conditions]u8 = @splat(0),
    n_conds: u16 = 0,
    /// A default for `$score[i]`, when it is a number.
    score_defaults: [max_scores]?f64 = @splat(null),

    pub fn add(self: *Formula, n: Node) error{TooManyNodes}!u16 {
        if (self.n_nodes == max_nodes) return error.TooManyNodes;
        self.nodes[self.n_nodes] = n;
        self.n_nodes += 1;
        return self.n_nodes - 1;
    }

    pub fn addKids(self: *Formula, kids: []const u16) error{TooManyNodes}!u16 {
        if (self.n_kids + kids.len > max_nodes) return error.TooManyNodes;
        const start = self.n_kids;
        @memcpy(self.kids[start..][0..kids.len], kids);
        self.n_kids += @intCast(kids.len);
        return start;
    }
};

/// A decay's `lambda` from its midpoint and scale, Qdrant's
/// `decay_params_to_lambda`: both are `f32` on the wire and widened first.
pub fn decayLambda(op: Op, midpoint: ?f32, scale: ?f32) error{ BadMidpoint, BadScale }!f64 {
    const m: f64 = midpoint orelse 0.5;
    const s: f64 = scale orelse 1.0;
    if (op == .lin_decay) {
        if (!(m >= 0 and m <= 1)) return error.BadMidpoint;
    } else if (!(m > 0 and m < 1)) return error.BadMidpoint;
    if (!(s > 0)) return error.BadScale;
    return switch (op) {
        .lin_decay => (1.0 - m) / s,
        .exp_decay => @log(m) / s,
        else => @log(m) / (s * s),
    };
}
