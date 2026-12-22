//! The BM25 index the oracle scores from: its statistics, the exact search, and
//! the check of one engine's ranking against it.

use super::{TextParams, Tokenizer};
use std::collections::{HashMap, HashSet};

/// Corpus statistics and per-document term counts over one collection.
///
/// Terms are interned to `u32` ids and a document holds its `(term, tf)`
/// pairs sorted by term, with a posting list per term so a search visits the
/// points that hold a query term rather than every point: the 1M-document
/// synthetic corpus needs about a gigabyte this way where one map per document
/// needed eighteen. The arithmetic is unchanged.
pub struct Bm25Index {
    pub(super) tokenizer: Tokenizer,
    term_ids: HashMap<String, u32>,
    df: Vec<u32>,
    /// Points holding each term, ascending.
    postings: Vec<Vec<u32>>,
    /// Indexed by point id; empty for a point with no tokens.
    tf: Vec<Box<[(u32, u32)]>>,
    doc_len: Vec<u32>,
    documents: u32,
    total_tokens: u64,
}

impl Bm25Index {
    /// `docs[i]` holds point `i`'s values of the field: one string, or an
    /// array's elements, or none.
    pub fn build(params: TextParams, docs: &[Vec<String>]) -> Self {
        let tokenizer = Tokenizer::new(params);
        let mut term_ids: HashMap<String, u32> = HashMap::new();
        let mut df: Vec<u32> = Vec::new();
        let mut postings: Vec<Vec<u32>> = Vec::new();
        let mut tf = Vec::with_capacity(docs.len());
        let mut doc_len = Vec::with_capacity(docs.len());
        let mut documents = 0u32;
        let mut total_tokens = 0u64;
        for (point, values) in docs.iter().enumerate() {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            let mut len = 0u32;
            for value in values {
                tokenizer.each_token(value, |token| {
                    let id = match term_ids.get(token) {
                        Some(&id) => id,
                        None => {
                            let id = u32::try_from(term_ids.len()).expect("fewer than 2^32 terms");
                            term_ids.insert(token.to_string(), id);
                            df.push(0);
                            postings.push(Vec::new());
                            id
                        }
                    };
                    *counts.entry(id).or_default() += 1;
                    len += 1;
                });
            }
            let mut pairs: Vec<(u32, u32)> = counts.into_iter().collect();
            pairs.sort_unstable();
            if len > 0 {
                documents += 1;
                total_tokens += u64::from(len);
                let p = u32::try_from(point).expect("point ids are u32 row indices (§4.3)");
                for &(term, _) in &pairs {
                    df[term as usize] += 1;
                    postings[term as usize].push(p);
                }
            }
            tf.push(pairs.into_boxed_slice());
            doc_len.push(len);
        }
        Self {
            tokenizer,
            term_ids,
            df,
            postings,
            tf,
            doc_len,
            documents,
            total_tokens,
        }
    }

    pub fn documents(&self) -> u32 {
        self.documents
    }

    pub fn avgdl(&self) -> Option<f64> {
        (self.documents > 0).then(|| self.total_tokens as f64 / f64::from(self.documents))
    }

    pub fn idf(&self, term: &str) -> f64 {
        let n = f64::from(self.documents);
        let df = f64::from(
            self.term_ids
                .get(term)
                .map_or(0, |&id| self.df[id as usize]),
        );
        ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0)
    }

    /// `term`'s frequency in `point`, if it holds it.
    fn tf_of(&self, point: usize, term: &str) -> Option<u32> {
        let id = *self.term_ids.get(term)?;
        let pairs = self.tf.get(point)?;
        pairs
            .binary_search_by_key(&id, |&(t, _)| t)
            .ok()
            .map(|i| pairs[i].1)
    }

    /// Whether `point` holds any of `terms`.
    fn holds_any(&self, point: usize, terms: &[String]) -> bool {
        terms.iter().any(|t| self.tf_of(point, t).is_some())
    }

    /// BM25 of `point` for already-deduplicated `terms`.
    pub fn score(&self, point: usize, terms: &[String], k1: f64, b: f64) -> f64 {
        let Some(avgdl) = self.avgdl() else {
            return 0.0;
        };
        let len = f64::from(self.doc_len[point]);
        let norm = if b > 0.0 {
            k1 * (1.0 - b + b * len / avgdl)
        } else {
            k1
        };
        terms
            .iter()
            .map(|term| match self.tf_of(point, term) {
                Some(tf) => {
                    let tf = f64::from(tf);
                    self.idf(term) * tf * (k1 + 1.0) / (tf + norm)
                }
                None => 0.0,
            })
            .sum()
    }

    /// The exact top `limit` for `query`: every point holding a query term,
    /// optionally restricted by `allowed`, by score descending and point id
    /// ascending among equal scores.
    pub fn search(
        &self,
        query: &str,
        k1: f64,
        b: f64,
        limit: usize,
        allowed: Option<&dyn Fn(usize) -> bool>,
    ) -> Vec<(u32, f64)> {
        let terms = self.tokenizer.query_terms(query);
        let mut candidates: Vec<u32> = terms
            .iter()
            .filter_map(|t| self.term_ids.get(t))
            .flat_map(|&id| self.postings[id as usize].iter().copied())
            .collect();
        candidates.sort_unstable();
        candidates.dedup();
        let mut hits: Vec<(u32, f64)> = candidates
            .into_iter()
            .filter(|&p| allowed.is_none_or(|f| f(p as usize)))
            .map(|p| (p, self.score(p as usize, &terms, k1, b)))
            .collect();
        hits.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        hits.truncate(limit);
        // A common term holds most of the corpus, and `truncate` keeps the
        // capacity: a thousand truths kept 16 GB of it on the 1M corpus.
        hits.shrink_to_fit();
        hits
    }
}

/// What a ranking was asked under, and how closely it must follow the oracle's.
#[derive(Clone, Copy)]
pub struct RankingRule<'a> {
    pub k1: f64,
    pub b: f64,
    pub limit: usize,
    /// Scores this close (relative) are a tie.
    pub tie_epsilon: f64,
    /// The points the queries' filter keeps; `None` without one.
    pub allowed: Option<&'a dyn Fn(usize) -> bool>,
}

/// One engine's ranking for one query against the oracle's.
#[derive(Debug, Default, Clone, Copy)]
pub struct RankCheck {
    /// Largest `|engine score - oracle score| / oracle score` over the points
    /// it returned (T1).
    pub max_rel_delta: f64,
    /// The returned points, read through the oracle's scores, are not the
    /// truth's score sequence within `tie_epsilon`: a point missing, an extra
    /// one, a repeated or filtered-out one, or an order that is not a tie
    /// reshuffled (T2).
    pub rank_mismatch: bool,
    /// A returned point holding none of the query's terms.
    pub non_matching: bool,
}

impl Bm25Index {
    /// Each point of `got` with the score the engine gave it and the oracle's
    /// score of it for `terms` under `k1` and `b`: `None` for a point that
    /// holds none of the terms, or is not a row of the corpus at all.
    pub(super) fn rescore<'a>(
        &'a self,
        terms: &'a [String],
        got: &'a crate::score::Returned,
        k1: f64,
        b: f64,
    ) -> impl Iterator<Item = (u32, f64, Option<f64>)> + 'a {
        got.ids.iter().zip(&got.scores).map(move |(&id, &score)| {
            let point = id as usize;
            let held = point < self.tf.len() && self.holds_any(point, terms);
            (id, score, held.then(|| self.score(point, terms, k1, b)))
        })
    }

    /// Check `got` against `want`, the oracle's top list for `query` under the
    /// same `rule`. Equal scores may come back in any
    /// order and either of two tied points may take the last place: what must
    /// hold is that the oracle's score of the i-th returned point is the i-th
    /// truth score. That alone passes a tied point returned twice, or one the
    /// filter `allowed` excludes, so both are checked beside it.
    pub fn check_ranking(
        &self,
        query: &str,
        want: &[(u32, f64)],
        got: &crate::score::Returned,
        rule: &RankingRule,
    ) -> RankCheck {
        let RankingRule {
            k1,
            b,
            tie_epsilon,
            allowed,
            ..
        } = *rule;
        let terms = self.tokenizer.query_terms(query);
        let mut out = RankCheck::default();
        if got.ids.len() != want.len() {
            out.rank_mismatch = true;
        }
        let mut seen: HashSet<u32> = HashSet::with_capacity(got.ids.len());
        for (i, (id, score, oracle)) in self.rescore(&terms, got, k1, b).enumerate() {
            if !seen.insert(id) || allowed.is_some_and(|f| !f(id as usize)) {
                out.rank_mismatch = true;
            }
            let Some(oracle) = oracle else {
                out.non_matching = true;
                out.rank_mismatch = true;
                continue;
            };
            let rel = if oracle > 0.0 {
                (score - oracle).abs() / oracle
            } else {
                (score - oracle).abs()
            };
            out.max_rel_delta = out.max_rel_delta.max(rel);
            match want.get(i) {
                Some(&(_, w))
                    if (oracle - w).abs() <= tie_epsilon * w.abs().max(f64::MIN_POSITIVE) => {}
                _ => out.rank_mismatch = true,
            }
        }
        out
    }
}
