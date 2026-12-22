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

mod agreement;
mod files;
mod index;
mod row;
mod stopwords_english;
mod truth;

pub use agreement::agreement;
pub use files::{read_corpus, read_qrels, read_queries};
pub use index::{Bm25Index, RankingRule};
pub use row::{Outcome, TextConformanceRow, TextTier, TierEngine, TierOutcome, text_licenses};
pub use truth::{Bm25Settings, Bm25Truth};

use std::collections::HashSet;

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

/// Qdrant cuts every token to this many characters before anything else is
/// done with it (`MAX_TOKEN_CHARS`, tokens_processor.rs).
const MAX_TOKEN_CHARS: usize = 1024;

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
            let piece = match piece.char_indices().nth(MAX_TOKEN_CHARS) {
                Some((end, _)) => &piece[..end],
                None => piece,
            };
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

#[cfg(test)]
mod tests;
