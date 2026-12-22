//! The BM25 oracle's truth (decisions.md, 2026-10-07) and one engine against
//! it, with the arguments and the loading `text-differ` shares.

use crate::common::{write_file, write_json};
use crate::{engine, relevance, text};
use std::path::{Path, PathBuf};

/// The corpus, the queries and the BM25 settings every text command takes.
///
/// `--limit` stays with each command: its default is 100 for `bm25-truth` and
/// 10 for the two that query an engine.
#[derive(clap::Args)]
pub struct TextArgs {
    #[arg(long)]
    pub corpus: PathBuf,
    #[arg(long)]
    pub queries: PathBuf,
    /// Lowercase tokens: the text index's `lowercase`, on by default in Qdrant.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub lowercase: bool,
    /// Drop English stopwords: the index's `stopwords: english`.
    #[arg(long)]
    pub english_stopwords: bool,
    /// Stem with the English Snowball stemmer: the index's `stemmer: english`.
    #[arg(long)]
    pub english_stemmer: bool,
    #[arg(long, default_value_t = text::DEFAULT_K1)]
    pub k1: f64,
    #[arg(long, default_value_t = text::DEFAULT_B)]
    pub b: f64,
}

impl TextArgs {
    pub fn params(&self) -> text::TextParams {
        text::TextParams {
            lowercase: self.lowercase,
            english_stopwords: self.english_stopwords,
            english_stemmer: self.english_stemmer,
        }
    }

    pub fn settings(&self, limit: usize) -> text::Bm25Settings {
        text::Bm25Settings {
            params: self.params(),
            k1: self.k1,
            b: self.b,
            limit,
        }
    }
}

/// `bm25-truth`'s arguments.
#[derive(clap::Args)]
pub struct Bm25TruthRun {
    #[command(flatten)]
    pub text: TextArgs,
    #[arg(long, default_value_t = 100)]
    pub limit: usize,
    #[arg(long)]
    pub out: PathBuf,
}

/// `text-relevance`'s arguments.
#[derive(clap::Args)]
pub struct TextRelevanceRun {
    #[arg(long, default_value = "http://localhost:6334")]
    pub engine: String,
    #[arg(long, default_value = "engine")]
    pub label: String,
    #[arg(long, default_value = "text_relevance")]
    pub collection: String,
    /// The payload field the corpus is stored under and the text index is on.
    #[arg(long, default_value = "body")]
    pub field: String,
    #[command(flatten)]
    pub text: TextArgs,
    /// `bm25-truth`'s output for the same corpus, queries and settings.
    /// Absent, the truth is computed here, from the index this command builds
    /// anyway to score what the engine returns.
    #[arg(long, conflicts_with = "parity")]
    pub truth: Option<PathBuf>,
    /// Query with the filter `parity == <value>` (`keyword_0` keeps the even
    /// rows, `keyword_1` the odd), against a truth over those rows alone.
    #[arg(long, value_parser = ["keyword_0", "keyword_1"])]
    pub parity: Option<String>,
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// Relative score difference within which a point outside the truth
    /// still counts as a hit: a tie at the cut, in `f32`.
    #[arg(long, default_value_t = 1e-5)]
    pub tie_epsilon: f64,
    /// Query the collection as it is, without recreating it.
    #[arg(long)]
    pub skip_upload: bool,
    /// `qrels.tsv` in row space: report nDCG@10 and MRR@10 beside recall.
    #[arg(long)]
    pub qrels: Option<PathBuf>,
    #[arg(long)]
    pub json: Option<PathBuf>,
}

/// BM25's parameter ranges. Every command that takes `--k1` and `--b` asks:
/// the truth command alone used to, so the two engine-facing ones sent values
/// it would have refused.
fn check_bm25_params(k1: f64, b: f64) -> anyhow::Result<()> {
    anyhow::ensure!(k1.is_finite() && k1 >= 0.0, "--k1 must be >= 0, got {k1}");
    anyhow::ensure!(
        (0.0..=1.0).contains(&b),
        "--b must be within [0, 1], got {b}"
    );
    Ok(())
}

/// A collection `--skip-upload` may score against the whole corpus's truth:
/// one holding every document. A previous `text-differ` ends with "M delete
/// then compare", which leaves a tenth of the points gone, and a second run
/// over that collection judged it against a truth that still had them.
pub(super) fn check_reusable(label: &str, held: u64, docs: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        held == docs as u64,
        "[{label}] --skip-upload: the collection holds {held} points, the corpus {docs} \
         (a previous text-differ deletes a tenth); reload it without --skip-upload"
    );
    Ok(())
}

/// The qrels at `path`, refused when they judge a query the set does not hold:
/// the qrels of another split score every query as irrelevant.
pub(super) fn read_judgements(
    path: &Path,
    queries: usize,
    queries_path: &Path,
) -> anyhow::Result<Vec<relevance::Qrel>> {
    let (qrels, _) = text::read_qrels(path)?;
    anyhow::ensure!(
        qrels.iter().all(|q| q.query < queries),
        "{}: judges a query past the {queries} in {}",
        path.display(),
        queries_path.display()
    );
    Ok(qrels)
}

/// The parity filter of a text collection: `parity == value`
/// (`engine::TEXT_PARITY_KEY`).
pub(super) fn parity_filter(value: &str) -> qdrant_client::qdrant::Filter {
    qdrant_client::qdrant::Filter::must([qdrant_client::qdrant::Condition::matches(
        engine::TEXT_PARITY_KEY,
        value.to_string(),
    )])
}

/// What every engine-facing text command reads and builds before it connects.
pub(super) struct TextInputs {
    pub(super) docs: Vec<Vec<String>>,
    pub(super) corpus_checksum: u64,
    pub(super) queries: Vec<String>,
    pub(super) query_checksum: u64,
    pub(super) index: text::Bm25Index,
    pub(super) truth: text::Bm25Truth,
}

/// The corpus, the queries, the oracle's index over them, and the truth:
/// `truth_path` when given (refused when it was computed for anything else),
/// else from the index over the points `allowed` keeps.
pub(super) fn load_text_inputs(
    t: &TextArgs,
    truth_path: Option<&Path>,
    limit: usize,
    allowed: Option<&(dyn Fn(usize) -> bool + Sync)>,
) -> anyhow::Result<TextInputs> {
    check_bm25_params(t.k1, t.b)?;
    anyhow::ensure!(limit > 0, "--limit 0 compares nothing");
    let params = t.params();
    let (docs, corpus_checksum) = text::read_corpus(&t.corpus)?;
    let (queries, query_checksum) = text::read_queries(&t.queries)?;
    let index = text::Bm25Index::build(params, &docs);
    let truth = match truth_path {
        Some(path) => load_bm25_truth(
            path,
            params,
            t.k1,
            t.b,
            limit,
            corpus_checksum,
            query_checksum,
        )?,
        None => text::Bm25Truth::from_index(
            &index,
            t.settings(limit),
            corpus_checksum,
            &queries,
            query_checksum,
            allowed,
        ),
    };
    Ok(TextInputs {
        docs,
        corpus_checksum,
        queries,
        query_checksum,
        index,
        truth,
    })
}

/// Recreate `collection` as a text collection on `eng`, load `docs` into it
/// and wait for green.
pub(super) async fn load_text_collection(
    eng: &engine::Engine,
    collection: &str,
    field: &str,
    params: text::TextParams,
    docs: &[Vec<String>],
    timeout_secs: u64,
) -> anyhow::Result<()> {
    eprintln!(
        "[{}] loading {} documents into {}",
        eng.label,
        docs.len(),
        collection
    );
    eng.recreate_text_collection(collection, field, params, docs.len() as u64)
        .await?;
    eng.upsert_text(collection, field, docs).await?;
    eng.finish_index(collection).await?;
    eng.wait_green(collection, timeout_secs).await
}

pub fn run_bm25_truth(a: Bm25TruthRun) -> anyhow::Result<()> {
    let t = &a.text;
    check_bm25_params(t.k1, t.b)?;
    let settings = t.settings(a.limit);
    let (docs, corpus_checksum) = text::read_corpus(&t.corpus)?;
    let (queries, query_checksum) = text::read_queries(&t.queries)?;
    let truth =
        text::Bm25Truth::compute(settings, &docs, corpus_checksum, &queries, query_checksum);
    write_file(&a.out, serde_json::to_string(&truth)?)?;
    eprintln!(
        "wrote {}: {} queries over {} documents (avgdl {}), k1 {} b {}",
        a.out.display(),
        queries.len(),
        truth.documents,
        truth
            .avgdl
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
        t.k1,
        t.b
    );
    Ok(())
}

/// A `bm25-truth` file, refused when it was computed for anything other than
/// this run's corpus, queries, tokenizer, `k1`/`b` and at least its depth
/// (§4.3: a truth speaks for what it was computed from and nothing else).
#[allow(clippy::too_many_arguments)]
fn load_bm25_truth(
    path: &std::path::Path,
    params: text::TextParams,
    k1: f64,
    b: f64,
    limit: usize,
    corpus_checksum: u64,
    query_checksum: u64,
) -> anyhow::Result<text::Bm25Truth> {
    let truth: text::Bm25Truth = serde_json::from_slice(
        &std::fs::read(path).map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?,
    )
    .map_err(|e| anyhow::anyhow!("{} is not a bm25-truth file: {e}", path.display()))?;
    let mismatch = [
        (truth.revision != text::ORACLE_REVISION, "oracle revision"),
        (
            truth.corpus_checksum != format!("{corpus_checksum:x}"),
            "corpus",
        ),
        (
            truth.query_checksum != format!("{query_checksum:x}"),
            "queries",
        ),
        (
            (
                truth.lowercase,
                truth.english_stopwords,
                truth.english_stemmer,
            ) != (
                params.lowercase,
                params.english_stopwords,
                params.english_stemmer,
            ),
            "tokenizer",
        ),
        (truth.k1 != k1 || truth.b != b, "k1/b"),
        (truth.limit < limit, "depth"),
    ];
    if let Some((_, what)) = mismatch.iter().find(|m| m.0) {
        anyhow::bail!(
            "{}: computed for another {what} than this run's (§4.3)",
            path.display()
        );
    }
    Ok(truth)
}

#[tokio::main(flavor = "multi_thread")]
pub async fn run_text_relevance(a: TextRelevanceRun) -> anyhow::Result<()> {
    let parity = a.parity.clone();
    let allowed = move |p: usize| parity.as_deref() == Some(text::parity_of(p));
    let allowed: Option<&(dyn Fn(usize) -> bool + Sync)> = a.parity.as_ref().map(|_| &allowed as _);
    let TextInputs {
        docs,
        corpus_checksum,
        queries,
        query_checksum,
        index,
        truth,
    } = load_text_inputs(&a.text, a.truth.as_deref(), a.limit, allowed)?;
    let filter = a.parity.as_deref().map(parity_filter);
    let eng = engine::Engine::connect_quiet(&a.label, &a.engine)?;
    if a.skip_upload {
        let held = eng.count(&a.collection).await?;
        check_reusable(&eng.label, held, docs.len())?;
    } else {
        load_text_collection(&eng, &a.collection, &a.field, a.text.params(), &docs, 600).await?;
    }
    #[allow(clippy::cast_possible_truncation)]
    let returned = eng
        .query_text_filtered(
            &a.collection,
            &a.field,
            &queries,
            a.limit as u64,
            a.text.k1 as f32,
            a.text.b as f32,
            filter.as_ref(),
        )
        .await?;
    let mut agreement = text::agreement(
        &index,
        &truth,
        &queries,
        &returned,
        a.limit,
        a.tie_epsilon,
        allowed.map(|f| f as &dyn Fn(usize) -> bool),
    );
    if let Some(path) = &a.qrels {
        let qrels = read_judgements(path, queries.len(), &a.text.queries)?;
        let oracle: Vec<relevance::Returned> = truth
            .hits
            .iter()
            .map(|h| relevance::Returned {
                ids: h.iter().map(|x| x.0).collect(),
                scores: h.iter().map(|x| x.1).collect(),
            })
            .collect();
        agreement.semantic = Some(relevance::evaluate_semantic(
            &qrels,
            &returned,
            queries.len(),
        ));
        agreement.oracle_semantic =
            Some(relevance::evaluate_semantic(&qrels, &oracle, queries.len()));
    }
    println!(
        "[{}] text recall@{} {:.4} | exact order {}/{} | short lists {} | non-matching {} | \
         |Δscore| max {:.3e} p99 {:.3e} (rel max {:.3e} p99 {:.3e}) over {} points",
        a.label,
        a.limit,
        agreement.recall,
        agreement.exact_order,
        agreement.queries,
        agreement.short_lists,
        agreement.non_matching,
        agreement.max_abs_delta,
        agreement.p99_abs_delta,
        agreement.max_rel_delta,
        agreement.p99_rel_delta,
        agreement.scored_points
    );
    if let (Some(s), Some(o)) = (&agreement.semantic, &agreement.oracle_semantic) {
        println!(
            "[{}] nDCG@10 {:.4} MRR@10 {:.4} over {} judged queries (oracle BM25: nDCG@10 {:.4} MRR@10 {:.4})",
            a.label, s.ndcg_at_10, s.mrr_at_10, s.queries, o.ndcg_at_10, o.mrr_at_10
        );
    }
    if let Some(path) = &a.json {
        // What was searched beside how it agreed, so a reader joins a row
        // only to the variant it ran.
        let mut row = serde_json::to_value(&agreement)?;
        row["collection"] = a.collection.clone().into();
        row["k1"] = a.text.k1.into();
        row["b"] = a.text.b.into();
        row["parity"] = a.parity.clone().into();
        row["corpus_checksum"] = format!("{corpus_checksum:016x}").into();
        row["query_checksum"] = format!("{query_checksum:016x}").into();
        write_json(path, &row)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_params_are_range_checked() {
        assert!(check_bm25_params(1.2, 0.75).is_ok());
        assert!(check_bm25_params(0.0, 0.0).is_ok());
        assert!(check_bm25_params(-0.1, 0.75).is_err());
        assert!(check_bm25_params(f64::NAN, 0.75).is_err());
        assert!(check_bm25_params(1.2, 1.5).is_err());
    }

    #[test]
    fn qrels_of_another_split_are_refused() {
        let path = std::env::temp_dir().join(format!("qrels-split-{}.tsv", std::process::id()));
        std::fs::write(&path, "0\t7\t1\n2\t3\t1\n").unwrap();
        let read = |n| read_judgements(&path, n, Path::new("queries.txt"));
        assert_eq!(read(3).unwrap().len(), 2);
        let e = read(2).unwrap_err().to_string();
        assert!(e.contains("past the 2 in queries.txt"), "{e}");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_collection_left_short_by_the_delete_property_is_not_reused() {
        assert!(check_reusable("qdrant", 1000, 1000).is_ok());
        let e = check_reusable("qdrant", 900, 1000).unwrap_err().to_string();
        assert!(e.contains("900") && e.contains("1000"), "{e}");
    }
}
