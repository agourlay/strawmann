//! A ground truth: what it holds, how a returned point is judged against it,
//! and how it is cached, saved and loaded.

use super::*;
use std::path::Path;

/// Ground truth for a whole query set.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GroundTruth {
    pub metric: Metric,
    pub n_base: usize,
    pub n_queries: usize,
    pub dim: usize,
    pub k: usize,
    /// `n_queries × k` neighbour ids, row-major.
    pub ids: Vec<u32>,
    /// `n_queries × k` scores, row-major.
    ///
    /// A base set smaller than `k` pads with `NaN` (see `compute`). JSON has
    /// no NaN: serde writes it as `null` and then refuses to read `null` back
    /// into an `f64`, so such a file could be saved and never loaded. The pad
    /// round-trips as `null` explicitly.
    #[serde(with = "nan_as_null")]
    pub scores: Vec<f64>,
    /// §4.3: "Checksums of base, query, and GT files are recorded in every
    /// result row." Recorded here so a result row can carry them.
    pub base_checksum: u64,
    pub query_checksum: u64,
    /// The filter condition this truth is restricted to, `None` for §4.3's
    /// unfiltered cache.
    ///
    /// Recorded so the two cannot be confused by a consumer: a filtered truth
    /// and an unfiltered one have the same shape and describe different
    /// questions, and W12's whole defect was scoring one against the other.
    /// `serde(default)` because every ground truth already on disk predates
    /// the field and must keep loading.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// How many points satisfied `condition`: "how many could have" from
    /// docs/workloads.md W12 point 4, and the denominator a filtered recall is
    /// scored against as `min(k, n_matching)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_matching: Option<usize>,
}

impl GroundTruth {
    pub fn neighbours(&self, query: usize) -> &[u32] {
        &self.ids[query * self.k..(query + 1) * self.k]
    }

    pub fn scores_for(&self, query: usize) -> &[f64] {
        &self.scores[query * self.k..(query + 1) * self.k]
    }

    /// How deep `query`'s truth really is: its scores up to the first `NaN`
    /// pad. `k` for a full row; less where the corpus, or the query's own
    /// condition, holds fewer than `k` points.
    pub fn depth(&self, query: usize) -> usize {
        self.scores_for(query)
            .iter()
            .take_while(|s| !s.is_nan())
            .count()
    }

    /// `query`'s neighbours when they are every point that could match, `None`
    /// when the truth was cut at `k` and more may follow.
    pub fn exhaustive(&self, query: usize) -> Option<&[u32]> {
        let depth = self.depth(query);
        (depth < self.k || self.n_matching.is_some_and(|n| depth >= n))
            .then(|| &self.neighbours(query)[..depth])
    }

    /// §4.3's boundary-tie rule, against the **top-`k` prefix** of the truth
    /// rather than the whole cached list.
    ///
    /// > "Count a returned point as correct if its distance is within ε of the
    /// > k-th ground-truth neighbour's distance, per the ann-benchmarks
    /// > convention. Strict ID matching understates recall on any dataset
    /// > containing duplicate or near-duplicate vectors, which is most real
    /// > ones."
    ///
    /// So a returned id counts if it is in the truth prefix **or** its score
    /// ties the k-th truth score within ε. The second clause is what stops a
    /// duplicate vector from being scored as a miss purely because the oracle
    /// happened to list its twin. `epsilon` is an **absolute** score distance;
    /// callers holding a relative tolerance must scale it first
    /// (`Epsilon::absolute_at`).
    ///
    /// There was a `is_correct` beside this that tested against the whole
    /// cached list. It is gone rather than kept for symmetry: it is the lenient
    /// reading that made `recall@10` accept anything in the true top 100, and
    /// leaving a footgun in the API because it has no callers today is how it
    /// acquires one tomorrow.
    ///
    /// Ground truth is cached at one k (100 here) and reused for every recall
    /// depth. Testing membership against the full list therefore makes
    /// `recall@10` accept anything in the true top *100*, and ties against the
    /// *100th* score rather than the 10th. Both are far too lenient: a
    /// competent index returns its 11th-nearest inside the top 100 essentially
    /// always, so `recall@10` reads 1.0000 regardless of `ef` and the whole
    /// recall-vs-`ef` curve (the deliverable of W10 and T3) flattens to a
    /// constant.
    ///
    /// Measured on SIFT1M at 50k: `recall@10` reported 1.0000 at `ef` 16, 64
    /// and 256 while MRDE, which compares distances positionally and so was
    /// unaffected, moved 0.00464 → 0.00076 → 0.00050. Two numbers from the same
    /// results disagreeing about whether `ef` matters is what exposed it.
    /// The verdict on one returned `(id, score)` at depth `k`, with the tie
    /// clause judged on a score the engine did not get to choose.
    ///
    /// The tie clause compared the k-th truth score against the score *the
    /// engine reported* for the returned id. That trusts the thing under
    /// test: an engine that returns a wrong point with a flattering score
    /// gets it counted as correct. Two defences:
    ///
    /// - `oracle_score`, when the caller can supply it, is the fp64 score of
    ///   the returned point recomputed from the base vectors (`Rescorer`);
    ///   the tie test uses that and the reported score is ignored.
    /// - without it, a reported score *better* than the k-th truth by more
    ///   than ε for a point that is not in the truth is impossible (the
    ///   oracle would have listed it) and is judged `ImpossibleScore`: a miss,
    ///   and a violation the caller reports rather than folds into recall.
    ///   With the oracle score the same test applies to it, and then names a
    ///   ground-truth defect rather than an engine one.
    pub fn judge_at(
        &self,
        query: usize,
        k: usize,
        id: u32,
        returned_score: f64,
        oracle_score: Option<f64>,
        epsilon: f64,
    ) -> Judgement {
        let k = k.min(self.k);
        if k == 0 {
            return Judgement::Miss;
        }
        let truth = &self.neighbours(query)[..k];
        if truth.contains(&id) {
            return Judgement::Correct;
        }
        // §8.6's tie clause, against the k-th score *of this prefix*: a vector
        // exactly as far away as the k-th true neighbour is a correct answer,
        // because which of them the engine returns is arbitrary.
        let kth = self.scores_for(query)[k - 1];
        let score = oracle_score.unwrap_or(returned_score);
        if !kth.is_finite() || !score.is_finite() {
            return Judgement::Miss;
        }
        if ties_at_cut(score, kth, epsilon) {
            return Judgement::Correct;
        }
        // Strictly better than the k-th truth, by more than the tie width, for
        // a point the truth does not hold: the exhaustive scan would have
        // ranked it inside the top k. Either the score is not this point's,
        // or the id is not this point's: both are engine defects, never a
        // near miss.
        let better = if self.metric.lower_is_better() {
            score < kth - epsilon
        } else {
            score > kth + epsilon
        };
        if better {
            Judgement::ImpossibleScore
        } else {
            Judgement::Miss
        }
    }
}

/// §4.3's boundary clause, the one rule recall, the shipped-truth check and
/// the text agreement apply to a point the truth does not list: it counts when
/// its score is within `tol` (absolute) of the truth's k-th. Which of two
/// equidistant points makes the list is arbitrary.
pub fn ties_at_cut(score: f64, kth: f64, tol: f64) -> bool {
    kth.is_finite() && score.is_finite() && (score - kth).abs() <= tol
}

/// The verdict on one returned `(id, score)` at depth `k`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Judgement {
    Correct,
    Miss,
    /// A non-member whose score beats the k-th truth: see `judge_at`.
    ImpossibleScore,
}

/// Recomputes, in fp64 from the base vectors, the score of any returned point,
/// so the tie clause in `judge_at` can be judged on the oracle's arithmetic
/// instead of the engine's word.
///
/// Both sides go through `preprocess`, as `compute` does; a cosine collection
/// stores the normalised vector and the score must be of that. The base is
/// borrowed and a row is normalised when it is scored: a rescore touches `k`
/// rows per query, and normalising the whole corpus up front copied it:
/// 5.7 GiB at the headline tier, held beside the raw data for the whole
/// sweep, on the host decisions.md item 7 records being OOM-killed.
pub struct Rescorer<'a> {
    metric: Metric,
    dim: usize,
    n_base: usize,
    base: &'a [f32],
    queries: Vec<f32>,
}

impl<'a> Rescorer<'a> {
    pub fn new(
        metric: Metric,
        base: &'a [f32],
        n_base: usize,
        queries: &[f32],
        n_queries: usize,
        dim: usize,
    ) -> Self {
        let mut q_pre = Vec::with_capacity(queries.len());
        for i in 0..n_queries {
            q_pre.extend_from_slice(&preprocess(metric, &queries[i * dim..(i + 1) * dim]));
        }
        Rescorer {
            metric,
            dim,
            n_base,
            base,
            queries: q_pre,
        }
    }

    /// `None` when the id is not a row of the base file: §4.3 requires ids to
    /// be row indices, so that is itself a finding for the caller.
    pub fn score(&self, query: usize, id: u32) -> Option<f64> {
        let id = id as usize;
        if id >= self.n_base || (query + 1) * self.dim > self.queries.len() {
            return None;
        }
        let q = &self.queries[query * self.dim..(query + 1) * self.dim];
        let raw = &self.base[id * self.dim..(id + 1) * self.dim];
        if self.metric.normalises_at_ingest() {
            let v = preprocess(self.metric, raw);
            Some(score(self.metric, q, &v))
        } else {
            Some(score(self.metric, q, raw))
        }
    }
}

#[cfg(test)]
mod rescorer_tests {
    use super::*;

    #[test]
    fn a_cosine_rescorer_scores_the_normalised_row_without_copying_the_corpus() {
        // Two rows, one query; the score must be of the normalised row, as
        // `compute` scores it, and the base stays a borrow.
        let dim = 4;
        let base = vec![3.0f32, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0];
        let q = vec![1.0f32, 1.0, 0.0, 0.0];
        let r = Rescorer::new(Metric::Cosine, &base, 2, &q, 1, dim);
        assert_eq!(r.base.as_ptr(), base.as_ptr());
        let want0 = score(
            Metric::Cosine,
            &preprocess(Metric::Cosine, &q),
            &preprocess(Metric::Cosine, &base[..4]),
        );
        let want1 = score(
            Metric::Cosine,
            &preprocess(Metric::Cosine, &q),
            &preprocess(Metric::Cosine, &base[4..]),
        );
        assert_eq!(r.score(0, 0), Some(want0));
        assert_eq!(r.score(0, 1), Some(want1));
        assert_eq!(r.score(0, 2), None);
        // Against the ground truth the oracle computes for the same data.
        let gt = compute(Metric::Cosine, &base, 2, &q, 1, dim, 2);
        let top = gt.neighbours(0)[0];
        assert_eq!(r.score(0, top), Some(gt.scores_for(0)[0]));
    }
}

/// `Vec<f64>` with NaN written as JSON `null` and read back as NaN.
mod nan_as_null {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let opt: Vec<Option<f64>> = v
            .iter()
            .map(|&x| if x.is_nan() { None } else { Some(x) })
            .collect();
        opt.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let opt: Vec<Option<f64>> = Vec::deserialize(d)?;
        Ok(opt.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
    }
}

/// A `field in {values}` condition as a filtered truth records it and a
/// filtered sweep asks for it: compared as strings, so spelled once, values in
/// order.
pub fn condition_in(field: &str, values: &[String]) -> String {
    let mut v = values.to_vec();
    v.sort();
    format!("{field} in {{{}}}", v.join(","))
}

/// §4.3: "Ground truth is cached per `(dataset, subset size, metric)` and
/// recomputed when any of those change."
pub fn cache_key(dataset: &str, subset: usize, metric: Metric, k: usize) -> String {
    cache_key_for(dataset, subset, metric, k, None)
}

/// `cache_key`, keyed by the condition as well.
///
/// docs/workloads.md, W12 point 3 asks for a cache keyed by "(dataset, metric,
/// k, condition) rather than by (dataset, metric, k)": without the condition
/// two different filters share a file and the second silently reads the first's
/// answer. The condition is hashed rather than spelled out because it is a
/// filter expression and file names are not: `a=keyword_7` is fine and
/// `a in {keyword_7, ...}` at ten values is not.
pub fn cache_key_for(
    dataset: &str,
    subset: usize,
    metric: Metric,
    k: usize,
    condition: Option<&str>,
) -> String {
    match condition {
        None => format!("{dataset}.n{subset}.{}.k{k}.gt.json", metric.as_str()),
        Some(c) => format!(
            "{dataset}.n{subset}.{}.k{k}.cond-{:016x}.gt.json",
            metric.as_str(),
            condition_hash(c)
        ),
    }
}

/// `cache_key_for` with the condition, keyed by the matching id set as well.
///
/// The condition names the question and the engine decides who answers it:
/// `filtered-truth` asks the collection which ids match, so one condition over
/// a collection built from different payloads is a different truth under the
/// same condition key. Each pass of a night run rebuilt the same two filtered
/// truths from scratch (12 times on dbpedia-openai-1m 0930) because nothing
/// could tell an identical id set from a different one.
pub fn filtered_cache_key(
    dataset: &str,
    subset: usize,
    metric: Metric,
    k: usize,
    condition: &str,
    matching: &[u32],
) -> String {
    let key = cache_key_for(dataset, subset, metric, k, Some(condition));
    let stem = key.strip_suffix(".gt.json").unwrap_or(&key);
    format!("{stem}.ids-{:016x}.gt.json", checksum_ids(matching))
}

/// What a filtered truth must have been computed from to stand in for a fresh
/// one; see `GroundTruth::reuse_refusal`.
pub struct FilteredRequest<'a> {
    pub metric: Metric,
    pub n_base: usize,
    pub n_queries: usize,
    pub dim: usize,
    pub k: usize,
    pub base_checksum: u64,
    pub query_checksum: u64,
    pub condition: &'a str,
    pub n_matching: usize,
}

impl GroundTruth {
    /// Why this cached filtered truth cannot answer `want`, `None` when it can.
    ///
    /// The file name carries the condition and the matching ids; everything
    /// else the truth depends on is checked here, so a cache file left by a
    /// different corpus, query set or `k` is recomputed rather than read.
    pub fn reuse_refusal(&self, want: &FilteredRequest) -> Option<String> {
        let checks = [
            ("metric", self.metric == want.metric),
            ("base size", self.n_base == want.n_base),
            ("query count", self.n_queries == want.n_queries),
            ("dimension", self.dim == want.dim),
            ("k", self.k == want.k),
            ("base checksum", self.base_checksum == want.base_checksum),
            ("query checksum", self.query_checksum == want.query_checksum),
            (
                "condition",
                self.condition.as_deref() == Some(want.condition),
            ),
            ("matching count", self.n_matching == Some(want.n_matching)),
        ];
        let differ: Vec<&str> = checks
            .iter()
            .filter(|(_, ok)| !ok)
            .map(|(n, _)| *n)
            .collect();
        (!differ.is_empty()).then(|| format!("{} differ", differ.join(", ")))
    }
}

/// Streamed, so not through `common::write_file`, which takes the whole
/// contents; like it, creates the directory first.
pub fn save(gt: &GroundTruth, path: &Path) -> anyhow::Result<()> {
    use anyhow::Context;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let f = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = std::io::BufWriter::new(f);
    serde_json::to_writer(&mut w, gt)?;
    std::io::Write::flush(&mut w).with_context(|| format!("writing {}", path.display()))
}

impl GroundTruth {
    /// §4.3: a ground truth is keyed to the exact base file, query file and
    /// metric it was computed from. A mismatch on any of the three produces
    /// recall numbers that are wrong in a way nothing downstream can detect,
    /// so it is an error, not a warning. The one copy of the check: the
    /// differ and the relevance run each had their own, and one of them
    /// compared the base file only.
    pub fn check_inputs(
        &self,
        base: &[f32],
        queries: &[f32],
        metric: Metric,
    ) -> anyhow::Result<()> {
        let (base_sum, query_sum) = (checksum_f32(base), checksum_f32(queries));
        anyhow::ensure!(
            self.base_checksum == base_sum,
            "ground truth was computed for a different base file (checksum {:x} vs {:x}) (§4.3)",
            self.base_checksum,
            base_sum,
        );
        anyhow::ensure!(
            self.query_checksum == query_sum,
            "ground truth was computed for a different query file (checksum {:x} vs {:x}) (§4.3)",
            self.query_checksum,
            query_sum,
        );
        anyhow::ensure!(
            self.metric == metric,
            "ground truth was computed for {} but --metric is {} (§4.3)",
            self.metric.as_str(),
            metric.as_str()
        );
        Ok(())
    }
}

pub fn load(path: &Path) -> anyhow::Result<GroundTruth> {
    use anyhow::Context;
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    serde_json::from_reader(std::io::BufReader::new(f))
        .with_context(|| format!("{}: not a ground truth", path.display()))
}
