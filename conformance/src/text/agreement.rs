//! `text-relevance`'s measure: one engine's results against the truth.

use super::{Bm25Index, Bm25Truth};
use std::collections::HashSet;

/// How one engine's `text` results agree with the oracle, over a query set.
#[derive(Debug, Default, serde::Serialize)]
pub struct TextAgreement {
    pub queries: usize,
    pub limit: usize,
    /// Mean recall@`limit` against the oracle's top `limit`, tie-aware: a
    /// returned point outside the truth counts when the oracle scores it within
    /// `tie_epsilon` (relative) of the truth's last score.
    pub recall: f64,
    pub tie_epsilon: f64,
    /// Queries whose ids came back in exactly the oracle's order.
    pub exact_order: usize,
    /// Queries answered with fewer points than the truth holds.
    pub short_lists: usize,
    /// Returned points holding none of the query's terms: impossible for a
    /// correct engine, whatever its statistics.
    pub non_matching: usize,
    /// Returned points that hold a query term and are missing from a truth
    /// that names every point that could match: the filter excludes them.
    pub excess: usize,
    /// `|engine score - oracle score|` over every returned point.
    pub max_abs_delta: f64,
    pub p99_abs_delta: f64,
    pub max_rel_delta: f64,
    pub p99_rel_delta: f64,
    pub scored_points: usize,
    /// nDCG@10 and MRR@10 of the engine's results against the qrels, and of
    /// the oracle's own ranking: BM25's semantic relevance on this corpus,
    /// which the engine should reproduce. Absent without qrels.
    pub semantic: Option<crate::relevance::Semantic>,
    pub oracle_semantic: Option<crate::relevance::Semantic>,
}

/// Compare `returned[q]` with the truth for each query. `index` recomputes the
/// oracle's score of any point an engine returns, inside the truth or not.
/// `allowed` is the filter the queries carried: a point it excludes is a miss,
/// whatever its score.
pub fn agreement(
    index: &Bm25Index,
    truth: &Bm25Truth,
    queries: &[String],
    returned: &[crate::score::Returned],
    limit: usize,
    tie_epsilon: f64,
    allowed: Option<&dyn Fn(usize) -> bool>,
) -> TextAgreement {
    let mut out = TextAgreement {
        queries: queries.len(),
        limit,
        tie_epsilon,
        ..TextAgreement::default()
    };
    let mut abs = Vec::new();
    let mut oracles = Vec::new();
    let mut recall_sum = 0.0;
    let mut counted = 0usize;
    for (q, query) in queries.iter().enumerate() {
        let terms = index.tokenizer.query_terms(query);
        let want: &[(u32, f64)] = &truth.hits[q][..truth.hits[q].len().min(limit)];
        let got = &returned[q];
        if got.ids.len() < want.len() {
            out.short_lists += 1;
        }
        if got.ids.iter().copied().eq(want.iter().map(|h| h.0)) {
            out.exact_order += 1;
        }
        let kth = want.last().map(|h| h.1);
        let in_truth: HashSet<u32> = want.iter().map(|h| h.0).collect();
        let mut hits = 0usize;
        // A point returned twice is one hit, as in `relevance::evaluate`.
        let mut seen: HashSet<u32> = HashSet::with_capacity(got.ids.len());
        for (id, score, oracle) in index.rescore(&terms, got, truth.k1, truth.b) {
            let Some(oracle) = oracle else {
                out.non_matching += 1;
                continue;
            };
            abs.push((score - oracle).abs());
            oracles.push(oracle);
            out.excess += usize::from(want.len() < limit && !in_truth.contains(&id));
            // Relative to the k-th: BM25 scores have no fixed scale.
            let hit = in_truth.contains(&id)
                || kth.is_some_and(|k| {
                    want.len() == limit
                        && crate::oracle::ties_at_cut(oracle, k, k.abs() * tie_epsilon)
                });
            if hit && allowed.is_none_or(|f| f(id as usize)) && seen.insert(id) {
                hits += 1;
            }
        }
        if !want.is_empty() {
            recall_sum += hits.min(want.len()) as f64 / want.len() as f64;
            counted += 1;
        }
    }
    // Nothing to recall is no measurement, not a perfect one: NaN, as
    // `relevance::evaluate` returns for a query with no available truth.
    out.recall = if counted > 0 {
        recall_sum / counted as f64
    } else {
        f64::NAN
    };
    // Relative to the oracle's score, or absolute where that is not positive:
    // the rule `check_ranking` applies to the same deltas.
    // Not the vector `max_relative`, which reads below magnitude 1 as
    // absolute, and BM25 scores sit there.
    use crate::score::tolerance::Distribution;
    let rel: Vec<f64> = abs
        .iter()
        .zip(&oracles)
        .map(|(d, o)| if *o > 0.0 { d / o } else { *d })
        .collect();
    let ones = vec![1.0; rel.len()];
    let r = Distribution::from_samples(rel, &ones);
    let d = Distribution::from_samples(abs, &oracles);
    out.scored_points = d.count;
    out.max_abs_delta = d.max;
    out.max_rel_delta = r.max;
    out.p99_abs_delta = d.p99;
    out.p99_rel_delta = r.p99;
    out
}
