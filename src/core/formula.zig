//! Formula queries: a prefetch's points rescored by an expression over their
//! prefetch scores and payload (decisions.md, 2026-12-12).
//!
//! Qdrant's evaluation, reproduced (`FormulaScorer`,
//! lib/segment/src/index/query_optimization/rescore_formula/formula_scorer.rs
//! at dee95af44): in `f64`, left to right. A product stops at its first zero
//! and a quotient at a zero numerator, so what follows is not evaluated and
//! cannot fail. `$score[i]` is the point's score in prefetch `i`, else the
//! default given for it, else 0. Payload variables read the field index
//! when available and use their defaults for missing values. Multiple
//! values or a non-number fail the query, as does a non-finite square root, power, exponential,
//! logarithm, `acosh` or quotient, and a final score that is not finite as
//! `f32`. A condition is 1 when the point matches it, else 0.
//!
//! The expression is held as a fixed array of nodes, decoded once per query
//! (`decodeFormula`, proto/filter.zig), so a query allocates nothing (§6.3).
//! The expression is `formula_ast.zig`, its evaluation `formula_eval.zig`.

const std = @import("std");
const ast = @import("formula_ast.zig");
const eval_mod = @import("formula_eval.zig");

pub const max_nodes = ast.max_nodes;
pub const max_scores = ast.max_scores;
pub const Op = ast.Op;
pub const Node = ast.Node;
pub const Arg = ast.Arg;
pub const Default = ast.Default;
pub const Formula = ast.Formula;
pub const Source = @import("formula_value.zig").Source;
pub const decayLambda = ast.decayLambda;
pub const EvalError = eval_mod.EvalError;
pub const Scores = eval_mod.Scores;
pub const Point = eval_mod.Point;
pub const score = eval_mod.score;

test {
    std.testing.refAllDecls(@This());
    _ = ast;
    _ = eval_mod;
}
