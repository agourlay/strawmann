//! The fp64 exhaustive scan: top-k over the whole corpus or a filtered subset.

use super::*;
use rayon::prelude::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Neighbour {
    /// Row index in the base file. §4.3: "Ground truth indexes into base-file
    /// row order, so point ID must equal row index."
    pub id: u32,
    pub score: f64,
}

/// What is scanned: `n` rows of `dim` values, scored under `metric`.
#[derive(Clone, Copy)]
pub struct Corpus<'a> {
    pub metric: Metric,
    pub data: &'a [f32],
    pub n: usize,
    pub dim: usize,
}

impl Corpus<'_> {
    /// Row `i` scored against an already preprocessed `query`.
    pub fn score(&self, query: &[f32], i: usize) -> f64 {
        let row = &self.data[i * self.dim..(i + 1) * self.dim];
        score(self.metric, query, row)
    }
}

/// Exact top-k for one query, by exhaustive scan.
///
/// The tie-break is **lowest id wins**, matching §8.7's total order. Without a
/// deterministic tie-break the ground truth itself would vary between runs on
/// any dataset containing duplicate vectors, which §4.3 notes is "most real
/// ones".
/// The allocating form, for the tests; `compute` goes through `top_k_into`
/// so the buffer is reused.
#[cfg(test)]
pub fn top_k(
    metric: Metric,
    base: &[f32],
    n: usize,
    dim: usize,
    query: &[f32],
    k: usize,
) -> Vec<Neighbour> {
    let corpus = Corpus {
        metric,
        data: base,
        n,
        dim,
    };
    top_k_into(&corpus, query, k, &mut Vec::new())
}

/// `top_k`, reusing the caller's scratch buffer.
///
/// The buffer holds one `Neighbour` per base vector (16 MB at SIFT1M, 190 MB
/// at the headline tier), and `top_k` allocated, filled, and freed one per
/// query on every thread. At 10,000 queries that is 10,000 allocations of 16 MB
/// each and the matching page faults, for a function whose actual work is
/// supposed to be the distance computation. Reusing it across the queries a
/// thread owns costs one allocation per thread instead.
///
/// The output is unchanged: the buffer is truncated and refilled, never read
/// across calls.
pub fn top_k_into(
    corpus: &Corpus,
    query: &[f32],
    k: usize,
    all: &mut Vec<Neighbour>,
) -> Vec<Neighbour> {
    all.clear();
    all.reserve(corpus.n);
    for i in 0..corpus.n {
        all.push(Neighbour {
            id: i as u32,
            score: corpus.score(query, i),
        });
    }

    take_k(corpus.metric, k, all)
}

/// `top_k_into` over an explicit id set instead of `0..n`.
///
/// §4.3's cached ground truth is *unfiltered*, and the neighbours of `q` among
/// all points are not its neighbours among the points matching a condition
/// (docs/workloads.md, W12 point 3), so a filtered query scored against the
/// unfiltered list is scored against both the wrong ids and the wrong k-th
/// distance. This is the restricted scan that makes the right one computable.
///
/// Ids at or beyond the corpus are skipped rather than panicking: the id set
/// comes from what the engine says it holds, and a condition naming a point
/// the corpus does not have should cost that point, not the run.
pub fn top_k_of_into(
    corpus: &Corpus,
    query: &[f32],
    ids: &[u32],
    k: usize,
    all: &mut Vec<Neighbour>,
) -> Vec<Neighbour> {
    all.clear();
    all.reserve(ids.len());
    for &id in ids {
        let i = id as usize;
        if i >= corpus.n {
            continue;
        }
        all.push(Neighbour {
            id,
            score: corpus.score(query, i),
        });
    }
    take_k(corpus.metric, k, all)
}

/// The k smallest (or largest) of `all` under §8.7's total order.
///
/// One definition, shared by the full and the restricted scan: the order and
/// the partition are what make a ground truth reproducible, and two copies of
/// them are two things that can drift.
pub(super) fn take_k(metric: Metric, k: usize, all: &mut Vec<Neighbour>) -> Vec<Neighbour> {
    let lower_better = metric.lower_is_better();
    // §8.7's total order: score first, then id. Comparing ids rather than
    // relying on sort stability is what makes the result independent of the
    // sort algorithm, which is exactly what lets the partial sort below be
    // substituted for a full one without changing a single output byte.
    //
    // `total_cmp`, so a NaN score still yields a total order (it was
    // `partial_cmp(..).unwrap_or(Equal)`, which is not transitive around a
    // NaN). `+ 0.0` turns -0.0 into +0.0 first, so the two zeros still tie
    // and fall to the id, as they did under `partial_cmp`.
    let key = |n: &Neighbour| n.score + 0.0;
    let cmp = |a: &Neighbour, b: &Neighbour| {
        let ord = if lower_better {
            key(a).total_cmp(&key(b))
        } else {
            key(b).total_cmp(&key(a))
        };
        ord.then(a.id.cmp(&b.id))
    };

    // Partition at k rather than sorting all of `n`.
    //
    // The full sort is O(n log n) *per query*, and at SIFT1M's scale that is
    // ~2×10¹¹ comparisons across the query set. That is hours, and it dominates the
    // distance computation it was supposed to be a footnote to. Partitioning is
    // O(n), leaving only k elements to order.
    //
    // Because `cmp` is a total order this selects the same k elements and puts
    // them in the same sequence as the full sort; `select_nth_unstable_by`
    // being unstable cannot matter when no two elements compare equal.
    if k < all.len() {
        all.select_nth_unstable_by(k, cmp);
        all.truncate(k);
    }
    all.sort_unstable_by(cmp);
    // Only the k survivors are copied out; the scratch keeps its capacity.
    all.clone()
}

/// Compute ground truth for every query.
pub fn compute(
    metric: Metric,
    base: &[f32],
    n_base: usize,
    queries: &[f32],
    n_queries: usize,
    dim: usize,
    k: usize,
) -> GroundTruth {
    let corpus = Corpus {
        metric,
        data: base,
        n: n_base,
        dim,
    };
    compute_over(&corpus, queries, n_queries, k, None)
}

/// `compute`, restricted to the points satisfying a condition.
///
/// docs/workloads.md, W12 point 3: "the neighbours of `q` among all points are
/// not the neighbours of `q` among the points matching `tag in S`". `matching`
/// is that id set, as the engine reports holding it; `condition` is the label
/// the cache and the row are keyed by.
///
/// The truth's `n_base` stays the corpus size, because the ids index into the corpus. What
/// the condition selected is `n_matching`.
pub fn compute_filtered(
    corpus: &Corpus,
    queries: &[f32],
    n_queries: usize,
    k: usize,
    condition: &str,
    matching: &[u32],
) -> GroundTruth {
    let mut gt = compute_over(corpus, queries, n_queries, k, Some(matching));
    gt.condition = Some(condition.to_string());
    gt.n_matching = Some(
        matching
            .iter()
            .filter(|&&i| (i as usize) < corpus.n)
            .count(),
    );
    gt
}

fn compute_over(
    corpus: &Corpus,
    queries: &[f32],
    n_queries: usize,
    k: usize,
    matching: Option<&[u32]>,
) -> GroundTruth {
    let Corpus {
        metric,
        data: base,
        n: n_base,
        dim,
    } = *corpus;
    // §4.3: preprocessing must match what ingest does, or the ground truth is
    // for a different collection than the one under test.
    // Borrowed when no preprocessing is needed, which is three metrics out of
    // four. `base.to_vec()` copied the whole corpus to produce something
    // identical to its input: 0.5 GB at SIFT1M and 6 GB at the headline tier,
    // doubling peak memory for a run whose oracle is already the memory-hungry
    // part.
    let base_pre: std::borrow::Cow<'_, [f32]> = if metric.normalises_at_ingest() {
        let mut out = Vec::with_capacity(base.len());
        for i in 0..n_base {
            out.extend_from_slice(&preprocess(metric, &base[i * dim..(i + 1) * dim]));
        }
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Borrowed(base)
    };

    let scanned = Corpus {
        data: &base_pre,
        ..*corpus
    };

    // Parallel across queries, which is the one axis where it is free: each
    // query reads the shared `base_pre` and writes only its own row, so there
    // is no reduction to order and no accumulation to reassociate. The fp64
    // sums inside `score` stay strictly sequential, which is what §8.2's tier-1
    // oracle requires: parallelising *within* a distance would change the
    // summation order and therefore the answer.
    //
    // `map_init` + `collect` over an indexed parallel iterator preserves order,
    // so the output is identical to the serial loop regardless of thread count.
    // `map_init`'s per-thread state is only the scratch buffer, which is
    // cleared at the top of every call and never read across queries. It
    // cannot carry information from one query into another.
    // `parallel_ground_truth_matches_a_serial_computation` holds this down.
    let rows: Vec<(Vec<u32>, Vec<f64>)> = (0..n_queries)
        .into_par_iter()
        .map_init(Vec::new, |scratch: &mut Vec<Neighbour>, qi| {
            let q = preprocess(metric, &queries[qi * dim..(qi + 1) * dim]);
            let top = match matching {
                None => top_k_into(&scanned, &q, k, scratch),
                Some(ids) => top_k_of_into(&scanned, &q, ids, k, scratch),
            };
            let mut row_ids = Vec::with_capacity(k);
            let mut row_scores = Vec::with_capacity(k);
            for nb in &top {
                row_ids.push(nb.id);
                row_scores.push(nb.score);
            }
            // A base set smaller than k would otherwise produce ragged rows.
            for _ in top.len()..k {
                row_ids.push(u32::MAX);
                row_scores.push(f64::NAN);
            }
            (row_ids, row_scores)
        })
        .collect();

    let mut ids = Vec::with_capacity(n_queries * k);
    let mut scores = Vec::with_capacity(n_queries * k);
    for (row_ids, row_scores) in rows {
        ids.extend_from_slice(&row_ids);
        scores.extend_from_slice(&row_scores);
    }

    GroundTruth {
        metric,
        n_base,
        n_queries,
        dim,
        k,
        ids,
        scores,
        base_checksum: checksum_f32(base),
        query_checksum: checksum_f32(queries),
        condition: None,
        n_matching: None,
    }
}
