//! `dataset-truth-check`: the shipped neighbours against our own filtered fp64
//! top-k.

use super::*;

/// One query's verdict in `dataset-truth-check`.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// The shipped id set is ours.
    Exact,
    /// Different ids, every difference a tie with our k-th within ε (§4.3).
    EqualUnderTies,
    Mismatch,
}

#[derive(Clone, Debug)]
pub struct QueryCheck {
    pub query: usize,
    pub line: usize,
    pub verdict: Verdict,
    /// Our k-th score, what the tie clause is read at.
    pub kth: f64,
    /// Shipped ids we do not hold and that do not tie: `(id, our score)`.
    pub extra: Vec<(u32, f64)>,
    /// Shipped ids that fail the query's own condition.
    pub violating: Vec<u32>,
    /// Ours that the shipped set lacks: `(id, our score)`.
    pub missing: Vec<(u32, f64)>,
    /// Largest `|shipped score - our fp64 score|` over the shipped ids.
    pub score_delta: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TruthCheck {
    pub checked: usize,
    pub conditioned: usize,
    pub exact: usize,
    pub equal_under_ties: usize,
    pub mismatched: usize,
    pub max_score_delta: f64,
    /// Every non-matching query, in query order.
    pub mismatches: Vec<QueryCheck>,
}

/// Check each record's shipped ids against our filtered fp64 top-k.
///
/// `base_pre` is the corpus after `oracle::preprocess`; `payloads[i]` is row
/// `i`'s payload. The depth is the file's, its longest `closest_ids`: a record
/// shorter than that is right only when its condition matches no more points,
/// and read at its own length a truncated list was graded exact.
pub fn check_truth(
    metric: Metric,
    base_pre: &[f32],
    n_base: usize,
    dim: usize,
    payloads: &[Value],
    records: &[TestRecord],
    eps: &Epsilon,
) -> TruthCheck {
    let k = records.iter().map(|r| r.closest_ids.len()).max();
    let k = k.unwrap_or(0);
    let corpus = Corpus {
        metric,
        data: base_pre,
        n: n_base,
        dim,
    };
    let per: Vec<QueryCheck> = records
        .par_iter()
        .enumerate()
        .map_init(Vec::new, |scratch: &mut Vec<Neighbour>, (qi, r)| {
            let q = oracle::preprocess(metric, &r.query);
            let ours = match &r.conditions {
                None => oracle::top_k_into(&corpus, &q, k, scratch),
                Some(c) => {
                    let ids: Vec<u32> = (0..n_base as u32)
                        .filter(|&i| payloads.get(i as usize).is_some_and(|p| c.matches(p)))
                        .collect();
                    oracle::top_k_of_into(&corpus, &q, &ids, k, scratch)
                }
            };
            judge(&corpus, payloads, r, qi, &q, &ours, eps)
        })
        .collect();
    let mut out = TruthCheck {
        checked: records.len(),
        conditioned: records.iter().filter(|r| r.conditions.is_some()).count(),
        ..Default::default()
    };
    for c in per {
        out.max_score_delta = out.max_score_delta.max(c.score_delta);
        match c.verdict {
            Verdict::Exact => out.exact += 1,
            Verdict::EqualUnderTies => out.equal_under_ties += 1,
            Verdict::Mismatch => {
                out.mismatched += 1;
                out.mismatches.push(c);
            }
        }
    }
    out
}

/// One record's shipped ids against `ours`; `corpus` is preprocessed.
fn judge(
    corpus: &Corpus,
    payloads: &[Value],
    r: &TestRecord,
    qi: usize,
    q: &[f32],
    ours: &[Neighbour],
    eps: &Epsilon,
) -> QueryCheck {
    let score_of = |id: u32| -> Option<f64> {
        let i = id as usize;
        (i < corpus.n).then(|| corpus.score(q, i))
    };
    let kth = ours.last().map_or(f64::NAN, |n| n.score);
    let tol = eps.absolute_at(kth);
    let our_ids: std::collections::HashSet<u32> = ours.iter().map(|n| n.id).collect();
    let shipped: std::collections::HashSet<u32> = r.closest_ids.iter().copied().collect();
    let mut extra = Vec::new();
    let mut violating = Vec::new();
    let mut score_delta = 0.0f64;
    let mut ties = 0usize;
    for (j, &id) in r.closest_ids.iter().enumerate() {
        let Some(s) = score_of(id) else {
            extra.push((id, f64::NAN));
            continue;
        };
        score_delta = score_delta.max((s - r.closest_scores[j]).abs());
        if let Some(c) = &r.conditions
            && !payloads.get(id as usize).is_some_and(|p| c.matches(p))
        {
            violating.push(id);
            continue;
        }
        if our_ids.contains(&id) {
            continue;
        }
        if oracle::ties_at_cut(s, kth, tol) {
            ties += 1;
        } else {
            extra.push((id, s));
        }
    }
    let missing: Vec<(u32, f64)> = ours
        .iter()
        .filter(|n| !shipped.contains(&n.id))
        .map(|n| (n.id, n.score))
        .collect();
    let verdict = if !extra.is_empty() || !violating.is_empty() || shipped.len() != our_ids.len() {
        Verdict::Mismatch
    } else if ties == 0 {
        Verdict::Exact
    } else {
        Verdict::EqualUnderTies
    };
    QueryCheck {
        query: qi,
        line: r.line,
        verdict,
        kth,
        extra,
        violating,
        missing,
        score_delta,
    }
}
