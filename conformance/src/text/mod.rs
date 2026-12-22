//! The BM25 oracle: §8.2's tier 1 for the `text` query (decisions.md, 2026-10-07).
//!
//! Qdrant `dev` at 850859ec9 ranks points by BM25 over a payload field's text
//! index (`lib/segment/.../full_text_index/inverted_index/bm25`). This is the
//! same ranking written the obvious way, in `f64`, as `oracle` is for vectors:
//! tokenize every document, count, score every candidate, sort. No pruning, no
//! segments, no `f32`.
//!
//! What it reproduces, and from where:
//!
//! - **Tokens.** Qdrant's `word` tokenizer splits on `!char::is_alphanumeric`
//!   and runs each piece through `TokensProcessor::process_token_cow`: lowercase,
//!   then the stopword check (on the lowercased token, before stemming), then
//!   the Snowball stemmer. The stemmer is the same crate and version Qdrant
//!   links, and the stopword list is Qdrant's, copied verbatim. ASCII folding,
//!   token length bounds and every other tokenizer are outside decisions.md's
//!   scope and have no constructor here.
//! - **Documents.** A point is a document when its field yields at least one
//!   token; the tokens of an array's values are concatenated (Qdrant counts
//!   points, not array elements, since 0a0fd8790). Qdrant counted an array of
//!   two or more values as a document even with no tokens, through its phrase
//!   boundary token, until 8cec8ad (qdrant/qdrant#11016, fixing #11010); the
//!   oracle mirrored that under revision 2 (decisions.md, 2026-10-07).
//! - **Statistics.** `N` documents, `df` per term, `avgdl` = total tokens / `N`,
//!   over the whole collection. Qdrant gathers them per shard; the comparison
//!   runs it on one, where the two are the same.
//! - **Score.** Lucene's BM25 summed over the query's *distinct* terms:
//!   `idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avgdl))`, with
//!   `idf = ln(1 + (N - df + 0.5) / (df + 0.5))` clamped at 0, as Qdrant clamps
//!   it. Without deletions `df <= N`, and the clamp never fires.
//! - **Candidates.** A point that holds any query term (OR), restricted by an
//!   optional filter that does not change the statistics.
//!
//! Ties: the oracle orders equal scores by point id. Qdrant's order among equal
//! scores is undefined, which is what the differ's tie-aware tiers are for.

mod stopwords_english;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::Context;
use rayon::prelude::*;

/// Which rules a truth was computed under. A truth from another revision is
/// refused rather than compared: the ids would look right and the statistics
/// would not be. 2: an array of two or more values was a document (Qdrant's
/// boundary token). 3: only a point with a token is, as in Qdrant since
/// 8cec8ad (qdrant/qdrant#11016).
pub const ORACLE_REVISION: u32 = 3;

/// Qdrant's BM25 defaults (`Bm25Params`, `bm25/mod.rs`).
pub const DEFAULT_K1: f64 = 1.2;
pub const DEFAULT_B: f64 = 0.75;

pub use crate::text_inputs::{TextParams, parity_of};

pub struct Tokenizer {
    lowercase: bool,
    stopwords: HashSet<String>,
    stemmer: Option<rust_stemmers::Stemmer>,
}

impl Tokenizer {
    pub fn new(params: TextParams) -> Self {
        // Qdrant lowercases the list when the index lowercases tokens
        // (`StopwordsFilter::add_stopword`), so a capitalised entry still matches.
        let stopwords = if params.english_stopwords {
            stopwords_english::ENGLISH_STOPWORDS
                .iter()
                .map(|w| {
                    if params.lowercase {
                        w.to_lowercase()
                    } else {
                        (*w).to_string()
                    }
                })
                .collect()
        } else {
            HashSet::new()
        };
        Self {
            lowercase: params.lowercase,
            stopwords,
            stemmer: params
                .english_stemmer
                .then(|| rust_stemmers::Stemmer::create(rust_stemmers::Algorithm::English)),
        }
    }

    /// Every token of `text`, in order, repeats kept: `tf` and document length
    /// count them.
    pub fn tokens(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        self.each_token(text, |t| out.push(t.to_string()));
        out
    }

    /// `tokens`, handed to `f` one at a time instead of collected, so a large
    /// corpus is not a `String` per token at once.
    pub fn each_token(&self, text: &str, mut f: impl FnMut(&str)) {
        for piece in text.split(|c: char| !c.is_alphanumeric()) {
            if piece.is_empty() {
                continue;
            }
            let token = if self.lowercase {
                piece.to_lowercase()
            } else {
                piece.to_string()
            };
            if self.stopwords.contains(&token) {
                continue;
            }
            match &self.stemmer {
                Some(stemmer) => f(&stemmer.stem(&token)),
                None => f(&token),
            }
        }
    }

    /// A query's distinct terms. Qdrant scores each once, with no query-term
    /// frequency (`bm25/mod.rs`).
    pub fn query_terms(&self, text: &str) -> Vec<String> {
        let mut seen = HashSet::new();
        self.tokens(text)
            .into_iter()
            .filter(|t| seen.insert(t.clone()))
            .collect()
    }
}

/// Corpus statistics and per-document term counts over one collection.
///
/// Terms are interned to `u32` ids and a document holds its `(term, tf)`
/// pairs sorted by term, with a posting list per term so a search visits the
/// points that hold a query term rather than every point: the 1M-document
/// synthetic corpus needs about a gigabyte this way where one map per document
/// needed eighteen. The arithmetic is unchanged.
pub struct Bm25Index {
    tokenizer: Tokenizer,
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

/// FNV-1a 64 over a file's bytes, the hash `oracle::checksum_f32` uses: a
/// truth names the exact corpus and query files it was computed from (§4.3).
pub fn checksum_bytes(data: &[u8]) -> u64 {
    let mut h = crate::oracle::Fnv1a::new();
    h.write(data);
    h.finish()
}

/// One line of `corpus.jsonl`: a point's field values. The line number is the
/// point id (§4.3: ids are row indices); the line's source `id` is for people.
#[derive(serde::Deserialize)]
struct CorpusLine {
    values: Vec<String>,
}

/// `corpus.jsonl`, in row order, and its checksum.
pub fn read_corpus(path: &Path) -> anyhow::Result<(Vec<Vec<String>>, u64)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text =
        std::str::from_utf8(&bytes).with_context(|| format!("{} is not UTF-8", path.display()))?;
    let docs = text
        .lines()
        .enumerate()
        .map(|(row, line)| {
            serde_json::from_str::<CorpusLine>(line)
                .map(|l| l.values)
                .with_context(|| format!("{}: line {}", path.display(), row + 1))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok((docs, checksum_bytes(&bytes)))
}

/// `queries.txt`, one query per line, every line kept (a blank one is a query
/// that matches nothing), and its checksum. A file with no line is refused:
/// every check over no query passes.
pub fn read_queries(path: &Path) -> anyhow::Result<(Vec<String>, u64)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text =
        std::str::from_utf8(&bytes).with_context(|| format!("{} is not UTF-8", path.display()))?;
    anyhow::ensure!(!text.is_empty(), "{} holds no query", path.display());
    Ok((
        text.lines().map(str::to_string).collect(),
        checksum_bytes(&bytes),
    ))
}

/// `qrels.tsv` (`query row, point row, grade` per line, `convert-beir`'s
/// layout), and its checksum.
pub fn read_qrels(path: &Path) -> anyhow::Result<(Vec<crate::relevance::Qrel>, u64)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text =
        std::str::from_utf8(&bytes).with_context(|| format!("{} is not UTF-8", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(
            cols.len() == 3,
            "{}: line {} is not query\tpoint\tgrade",
            path.display(),
            i + 1
        );
        let parse = || -> anyhow::Result<crate::relevance::Qrel> {
            Ok(crate::relevance::Qrel {
                query: cols[0].parse()?,
                doc: cols[1].parse()?,
                grade: cols[2].parse()?,
            })
        };
        out.push(parse().with_context(|| format!("{}: line {}", path.display(), i + 1))?);
    }
    Ok((out, checksum_bytes(&bytes)))
}

/// What a BM25 truth was computed under: the tokenizer, `k1`, `b` and depth.
#[derive(Clone, Copy, Debug)]
pub struct Bm25Settings {
    pub params: TextParams,
    pub k1: f64,
    pub b: f64,
    pub limit: usize,
}

/// Exact BM25 top-k for every query, and everything it was computed from.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Bm25Truth {
    /// `ORACLE_REVISION` when computed; absent in a file from before it existed.
    #[serde(default)]
    pub revision: u32,
    pub corpus_checksum: String,
    pub query_checksum: String,
    pub lowercase: bool,
    pub english_stopwords: bool,
    pub english_stemmer: bool,
    pub k1: f64,
    pub b: f64,
    pub limit: usize,
    pub documents: u32,
    pub avgdl: Option<f64>,
    /// Per query: `(point id, score)`, best first.
    pub hits: Vec<Vec<(u32, f64)>>,
}

impl Bm25Truth {
    pub fn compute(
        settings: Bm25Settings,
        docs: &[Vec<String>],
        corpus_checksum: u64,
        queries: &[String],
        query_checksum: u64,
    ) -> Self {
        let index = Bm25Index::build(settings.params, docs);
        Self::from_index(
            &index,
            settings,
            corpus_checksum,
            queries,
            query_checksum,
            None,
        )
    }

    /// The truth over an index already built, restricted to the points
    /// `allowed` keeps: a filter narrows the candidates and leaves the
    /// statistics whole, as the engines' filters do.
    pub fn from_index(
        index: &Bm25Index,
        settings: Bm25Settings,
        corpus_checksum: u64,
        queries: &[String],
        query_checksum: u64,
        allowed: Option<&(dyn Fn(usize) -> bool + Sync)>,
    ) -> Self {
        let Bm25Settings {
            params,
            k1,
            b,
            limit,
        } = settings;
        let hits = queries
            .par_iter()
            .map(|q| {
                index.search(
                    q,
                    k1,
                    b,
                    limit,
                    allowed.map(|f| f as &dyn Fn(usize) -> bool),
                )
            })
            .collect();
        Self {
            revision: ORACLE_REVISION,
            corpus_checksum: format!("{corpus_checksum:x}"),
            query_checksum: format!("{query_checksum:x}"),
            lowercase: params.lowercase,
            english_stopwords: params.english_stopwords,
            english_stemmer: params.english_stemmer,
            k1,
            b,
            limit,
            documents: index.documents(),
            avgdl: index.avgdl(),
            hits,
        }
    }
}

/// One tier's outcome in a text conformance run, as `text-differ` reports it.
#[derive(Clone, Debug)]
pub struct TierOutcome {
    pub tier: &'static str,
    pub engine: TierEngine,
    pub outcome: Outcome,
    pub detail: String,
}

/// Which engine a text tier judged, from its `EngineKind` rather than the
/// label it was connected under, or both at once (T0's statuses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierEngine {
    Strawmann,
    Qdrant,
    Both,
}

impl TierEngine {
    /// The spelling the row, the console and the hash use.
    pub fn as_str(self) -> &'static str {
        match self {
            TierEngine::Strawmann => "strawmann",
            TierEngine::Qdrant => "qdrant",
            TierEngine::Both => "both",
        }
    }

    /// Whether the tier counts for strawmANN's licence.
    pub fn includes_strawmann(self) -> bool {
        matches!(self, TierEngine::Strawmann | TierEngine::Both)
    }
}

/// How a text tier came out. Two booleans spelled four states, one of which
/// (passed and only reported) no tier produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Pass,
    Fail,
    /// Run and recorded, gating nothing: a finding about Qdrant.
    Reported,
}

impl Outcome {
    pub fn of(pass: bool) -> Outcome {
        if pass { Outcome::Pass } else { Outcome::Fail }
    }

    /// The row's `(passed, skipped)`, which `compare.py`, the report and the
    /// row hash read.
    pub fn wire(self) -> (bool, bool) {
        match self {
            Outcome::Pass => (true, false),
            Outcome::Fail => (false, false),
            Outcome::Reported => (false, true),
        }
    }
}

impl serde::Serialize for TierOutcome {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        /// `passed` as the vector differ's tiers spell it.
        #[derive(serde::Serialize)]
        struct Wire<'a> {
            tier: &'a str,
            engine: &'a str,
            passed: bool,
            skipped: bool,
            detail: &'a str,
        }
        let (passed, skipped) = self.outcome.wire();
        Wire {
            tier: self.tier,
            engine: self.engine.as_str(),
            passed,
            skipped,
            detail: &self.detail,
        }
        .serialize(s)
    }
}

/// Whether the text tiers license a comparison: every one passed or was only
/// reported.
pub fn text_licenses(tiers: &[TierOutcome]) -> bool {
    tiers.iter().all(|t| t.outcome != Outcome::Fail)
}

/// The tiers that license strawmANN's text rows, in order: T1 is the one §8.5
/// names, exact value equality against the oracle, and T0 comes before it.
pub const LICENSING_TIERS: [&str; 3] =
    ["T0 refusal statuses", "T1 score value", "T2 tie-aware rank"];

/// What a text conformance run was, for `results.py`'s conformance table:
/// the vector differ's `ConformanceRow` for the `text` query.
pub struct TextConformanceRow<'a> {
    pub dataset: &'a str,
    pub params: TextParams,
    pub k1: f64,
    pub b: f64,
    pub limit: usize,
    pub value_epsilon: f64,
    pub tie_epsilon: f64,
    pub qdrant_version: &'a str,
    pub strawmann_commit: &'a str,
    pub isa_build: &'a str,
    pub corpus_checksum: u64,
    pub query_checksum: u64,
    pub tiers: &'a [TierOutcome],
}

impl TextConformanceRow<'_> {
    /// The last of `LICENSING_TIERS` strawmANN passed with every one before it
    /// passed too. A tier run for both engines at once counts for strawmANN.
    pub fn tier_reached(&self) -> Option<&'static str> {
        let mut reached = None;
        for name in LICENSING_TIERS {
            let mut ran = self
                .tiers
                .iter()
                .filter(|t| {
                    t.tier == name
                        && t.outcome != Outcome::Reported
                        && t.engine.includes_strawmann()
                })
                .peekable();
            if ran.peek().is_none() || !ran.all(|t| t.outcome == Outcome::Pass) {
                break;
            }
            reached = Some(name);
        }
        reached
    }

    /// Whether the row licenses a performance claim: T1 reached, and builds
    /// that are named (`build::identity_known`).
    pub fn licenses_perf(&self) -> bool {
        let t1 = LICENSING_TIERS
            .iter()
            .position(|t| Some(*t) == self.tier_reached());
        t1.is_some_and(|i| i >= 1)
            && crate::build::identity_known(
                self.strawmann_commit,
                self.qdrant_version,
                self.isa_build,
            )
    }

    /// Whether the row licenses a strawmANN-vs-Qdrant comparison: every tier
    /// passed or was only reported, and builds that are named, the condition
    /// `ConformanceRow::licenses_comparative_claim` puts on the vector row.
    pub fn licenses_comparative(&self) -> bool {
        text_licenses(self.tiers)
            && crate::build::identity_known(
                self.strawmann_commit,
                self.qdrant_version,
                self.isa_build,
            )
    }

    /// FNV-1a 64 over everything the row is, as `ConformanceRow::hash` is for
    /// vectors: the corpus, the tokenizer and query settings, both builds, the
    /// checksums, and every tier's name, engine and outcome.
    pub fn hash(&self) -> u64 {
        let mut h = crate::oracle::Fnv1a::new();
        h.write(b"text");
        h.write_str(self.dataset);
        h.write(&ORACLE_REVISION.to_le_bytes());
        h.write(&[
            u8::from(self.params.lowercase),
            u8::from(self.params.english_stopwords),
            u8::from(self.params.english_stemmer),
        ]);
        for x in [self.k1, self.b, self.value_epsilon, self.tie_epsilon] {
            h.write(&x.to_le_bytes());
        }
        h.write(&(self.limit as u64).to_le_bytes());
        crate::build::hash_builds(
            &mut h,
            self.qdrant_version,
            self.strawmann_commit,
            self.isa_build,
        );
        h.write(&self.corpus_checksum.to_le_bytes());
        h.write(&self.query_checksum.to_le_bytes());
        h.write(&(self.tiers.len() as u64).to_le_bytes());
        for t in self.tiers {
            h.write_str(t.tier);
            h.write_str(t.engine.as_str());
            let (passed, skipped) = t.outcome.wire();
            h.write(&[u8::from(passed), u8::from(skipped)]);
        }
        h.finish()
    }
}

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
    fn rescore<'a>(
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
    /// same `k1`, `b` and candidate set. Equal scores may come back in any
    /// order and either of two tied points may take the last place: what must
    /// hold is that the oracle's score of the i-th returned point is the i-th
    /// truth score. That alone passes a tied point returned twice, or one the
    /// filter `allowed` excludes, so both are checked beside it.
    #[allow(clippy::too_many_arguments)]
    pub fn check_ranking(
        &self,
        query: &str,
        want: &[(u32, f64)],
        got: &crate::score::Returned,
        k1: f64,
        b: f64,
        tie_epsilon: f64,
        allowed: Option<&dyn Fn(usize) -> bool>,
    ) -> RankCheck {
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

#[cfg(test)]
mod tests;
