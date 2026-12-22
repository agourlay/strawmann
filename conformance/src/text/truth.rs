//! The exact BM25 top-k of a query set, and what it was computed from.

use super::{Bm25Index, ORACLE_REVISION, TextParams};
use rayon::prelude::*;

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
