//! Formula queries: a prefetch's points rescored by an expression over their
//! prefetch scores and payload (decisions.md, 2026-12-12).
//!
//! Qdrant's evaluation, reproduced (`FormulaScorer`,
//! lib/segment/src/index/query_optimization/rescore_formula/formula_scorer.rs
//! at dee95af44): in `f64`, left to right. A product stops at its first zero
//! and a quotient at a zero numerator, so what follows is not evaluated and
//! cannot fail. `$score[i]` is the point's score in prefetch `i`, else the
//! default given for it, else 0. A payload variable is the one number at its
//! path, else its default; none at all, several, or one that is not a number
//! fails the query, as does a non-finite square root, power, exponential,
//! logarithm, `acosh` or quotient, and a final score that is not finite as
//! `f32`. A condition is 1 when the point matches it, else 0.
//!
//! The expression is held as a fixed array of nodes, decoded once per query
//! (`messages.decodeFormula`), so a query allocates nothing (§6.3).

const std = @import("std");
const payload = @import("payload.zig");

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
    vars: payload.Filter = .{},
    // SAFETY: only the first `vars.must_len` entries are read.
    var_names: [payload.max_conditions][]const u8 = undefined,
    var_defaults: [payload.max_conditions]Default = @splat(.none),
    /// Conditions, condition `i` all of `conds.must[cond_start[i]..][0..cond_len[i]]`.
    conds: payload.Filter = .{},
    cond_start: [payload.max_conditions]u8 = @splat(0),
    cond_len: [payload.max_conditions]u8 = @splat(0),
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

/// Why a point could not be scored, which fails the query. `detail` names
/// the variable or the operation.
pub const EvalError = error{ NoValue, NotANumber, NonFinite };

/// The prefetch scores of one point: `scores[i]` its score in prefetch `i`,
/// null when that prefetch did not return it.
pub const Scores = [max_scores]?f32;

pub const Point = struct {
    blob: []const u8,
    scores: *const Scores,
};

/// The point's score under `f`, or why it has none. The failing variable
/// or operation is left in `detail`.
pub fn score(f: *const Formula, p: Point, detail: *[]const u8) EvalError!f32 {
    const v = try eval(f, f.root, p, detail);
    const out: f32 = @floatCast(v);
    if (!std.math.isFinite(out)) {
        detail.* = "the formula's score";
        return error.NonFinite;
    }
    return out;
}

fn eval(f: *const Formula, i: u16, p: Point, detail: *[]const u8) EvalError!f64 {
    const n = f.nodes[i];
    switch (n.op) {
        .constant => return n.arg.constant,
        .score => {
            if (n.a < max_scores) if (p.scores[n.a]) |s| return s;
            return if (n.a < max_scores) f.score_defaults[n.a] orelse 0 else 0;
        },
        .payload => {
            const c = f.vars.must[n.a];
            detail.* = f.var_names[n.a];
            return switch (payload.numberAt(p.blob, c, f.vars.restOf(c))) {
                .number => |x| x,
                .not_number => error.NotANumber,
                .missing => switch (f.var_defaults[n.a]) {
                    .number => |x| x,
                    .not_number => error.NotANumber,
                    .none => error.NoValue,
                },
            };
        },
        .condition => return if (payload.mustRangeMatches(p.blob, &f.conds, f.cond_start[n.a], f.cond_len[n.a])) 1 else 0,
        .sum => {
            var acc: f64 = 0;
            for (f.kids[n.a..][0..n.b]) |k| acc += try eval(f, k, p, detail);
            return acc;
        },
        .mult => {
            var acc: f64 = 1;
            for (f.kids[n.a..][0..n.b]) |k| {
                const x = try eval(f, k, p, detail);
                if (x == 0) return 0;
                acc *= x;
            }
            return acc;
        },
        .max => {
            var acc = -std.math.inf(f64);
            for (f.kids[n.a..][0..n.b]) |k| acc = @max(acc, try eval(f, k, p, detail));
            return acc;
        },
        .min => {
            var acc = std.math.inf(f64);
            for (f.kids[n.a..][0..n.b]) |k| acc = @min(acc, try eval(f, k, p, detail));
            return acc;
        },
        .neg => return -(try eval(f, n.a, p, detail)),
        .abs => return @abs(try eval(f, n.a, p, detail)),
        .sqrt => return finite(@sqrt(try eval(f, n.a, p, detail)), "sqrt", detail),
        .exp => return finite(@exp(try eval(f, n.a, p, detail)), "exp", detail),
        .ln => return finite(@log(try eval(f, n.a, p, detail)), "ln", detail),
        .log10 => return finite(@log10(try eval(f, n.a, p, detail)), "log10", detail),
        .acosh => return finite(std.math.acosh(try eval(f, n.a, p, detail)), "acosh", detail),
        .div => {
            const left = try eval(f, n.a, p, detail);
            if (left == 0) return 0;
            const right = try eval(f, n.b, p, detail);
            if (right == 0) switch (n.arg) {
                .div_default => |d| return d,
                else => {},
            };
            return finite(left / right, "div", detail);
        },
        .pow => {
            const base = try eval(f, n.a, p, detail);
            const exponent = try eval(f, n.b, p, detail);
            return finite(std.math.pow(f64, base, exponent), "pow", detail);
        },
        .exp_decay, .gauss_decay, .lin_decay => {
            const decay = n.arg.decay;
            const x = try eval(f, n.a, p, detail);
            const target: f64 = if (decay.target) try eval(f, n.b, p, detail) else 0;
            const d = x - target;
            return switch (n.op) {
                .exp_decay => @exp(decay.lambda * @abs(d)),
                .gauss_decay => @exp(decay.lambda * d * d),
                else => @max(-decay.lambda * @abs(d) + 1.0, 0.0),
            };
        },
    }
}

fn finite(x: f64, op: []const u8, detail: *[]const u8) EvalError!f64 {
    if (std.math.isFinite(x)) return x;
    detail.* = op;
    return error.NonFinite;
}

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

// =========================================================================
// Tests
// =========================================================================

const testing = std.testing;

fn node(f: *Formula, n: Node) !u16 {
    return f.add(n);
}

fn list(f: *Formula, op: Op, kids: []const u16) !u16 {
    const start = try f.addKids(kids);
    return node(f, .{ .op = op, .a = start, .b = @intCast(kids.len) });
}

test "a formula evaluates as Qdrant's scorer does: scores, defaults, shortcuts and decays" {
    var f = Formula{};
    const no_scores: Scores = @splat(null);
    var scores: Scores = @splat(null);
    scores[0] = 0.5;
    const p = Point{ .blob = &.{}, .scores = &scores };
    var detail: []const u8 = "";

    // $score + 2 * $score[1], the second prefetch's default 3.
    f.score_defaults[1] = 3;
    const s0 = try node(&f, .{ .op = .score, .a = 0 });
    const s1 = try node(&f, .{ .op = .score, .a = 1 });
    const two = try node(&f, .{ .op = .constant, .arg = .{ .constant = 2 } });
    f.root = try list(&f, .sum, &.{ s0, try list(&f, .mult, &.{ two, s1 }) });
    try testing.expectEqual(@as(f32, 6.5), try score(&f, p, &detail));
    // No score and no default: 0.
    try testing.expectEqual(@as(f32, 6), try score(&f, .{ .blob = &.{}, .scores = &no_scores }, &detail));

    // A product stops at a zero: ln(0) after it is never evaluated.
    const zero = try node(&f, .{ .op = .constant, .arg = .{ .constant = 0 } });
    const ln0 = try node(&f, .{ .op = .ln, .a = zero });
    f.root = try list(&f, .mult, &.{ zero, ln0 });
    try testing.expectEqual(@as(f32, 0), try score(&f, p, &detail));
    f.root = ln0;
    try testing.expectError(error.NonFinite, score(&f, p, &detail));
    try testing.expectEqualStrings("ln", detail);
    // A quotient by zero takes its default, a zero numerator is 0.
    f.root = try node(&f, .{ .op = .div, .a = two, .b = zero, .arg = .{ .div_default = 7 } });
    try testing.expectEqual(@as(f32, 7), try score(&f, p, &detail));
    f.root = try node(&f, .{ .op = .div, .a = two, .b = zero });
    try testing.expectError(error.NonFinite, score(&f, p, &detail));

    // Each decay is worth its midpoint at `scale` from the target.
    const x = try node(&f, .{ .op = .constant, .arg = .{ .constant = 13 } });
    const target = try node(&f, .{ .op = .constant, .arg = .{ .constant = 3 } });
    for ([_]Op{ .exp_decay, .gauss_decay, .lin_decay }) |op| {
        f.root = try node(&f, .{ .op = op, .a = x, .b = target, .arg = .{ .decay = .{ .lambda = try decayLambda(op, 0.25, 10), .target = true } } });
        try testing.expectApproxEqAbs(@as(f32, 0.25), try score(&f, p, &detail), 1e-6);
    }
    try testing.expectError(error.BadMidpoint, decayLambda(.exp_decay, 1, null));
    _ = try decayLambda(.lin_decay, 1, null);
    try testing.expectError(error.BadScale, decayLambda(.gauss_decay, null, 0));
}
