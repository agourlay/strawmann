//! §8.5 — the conformance driver.
//!
//! One client, both engines. Every subcommand corresponds to something the spec
//! asks for by name:
//!
//! - `oracle`     — §8.2 tier 1: compute and cache fp64 ground truth (M-1)
//! - `gt-diff`    — §4.3: diff our recomputed GT against a published one
//! - `differ`     — §8.5: run T0–T4 against both engines
//! - `calibrate`  — §8.4: derive ε from measured cross-ISA spread
//! - `relevance`  — §4.4: recall@k, MRDE, nDCG@10 from held-out queries
//! - `dump-scores`, `scroll-check`, `collection-info`, `drop-collections`,
//!   `convert-*`, `datasets` — the tooling around them
//!
//! §8.6's metamorphic properties are not a subcommand: `differ` runs them.
//!
//! §8.9's CI split: "metamorphic + T0 + T1 on a 100k slice per commit; full
//! T0–T4 against the pinned Qdrant container nightly on the full dataset; the
//! fuzz corpus continuously."

mod common;
mod dataset_tests;
mod datasets;
mod differ;
mod engine;
#[cfg(test)]
mod fixtures;
mod metamorphic;
mod oracle;
mod relevance;
mod text;

use clap::{Parser, Subcommand};
use common::{create_parent, parse_metric, read_pair, read_vectors, write_json};
use differ::calibrate::{CalibrateRun, DumpRun, run_calibrate, run_dump_scores};
use differ::run::{DifferRun, run_differ};
use engine::{Filters, SearchOpts};
use std::path::{Path, PathBuf};
use text::run::{
    Bm25TruthRun, StemVocabularyRun, TextDifferRun, TextRelevanceRun, TokenSampleRun,
    UnicodeTablesRun, run_bm25_truth, run_stem_vocabulary, run_text_differ, run_text_relevance,
    run_token_sample, run_unicode_tables,
};

#[derive(Parser)]
#[command(
    name = "conformance",
    about = "strawmann conformance and relevance harness (spec §8)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// `oracle`'s arguments.
///
/// A `clap::Args` struct rather than fields inline on the variant, so the arm
/// is a delegation and the body lives in a named function. Same flags, same
/// help: clap derives both from these fields either way.
#[derive(clap::Args)]
struct OracleRun {
    #[arg(long)]
    base: PathBuf,
    #[arg(long)]
    queries: PathBuf,
    #[arg(long, default_value = "euclid")]
    metric: String,
    #[arg(long, default_value_t = 100)]
    k: usize,
    /// §4.3: GT is cached per (dataset, subset size, metric).
    #[arg(long)]
    limit: Option<usize>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "unnamed")]
    dataset: String,
}

/// `gt-diff`'s arguments.
#[derive(clap::Args)]
struct GtDiffRun {
    #[arg(long)]
    ours: PathBuf,
    #[arg(long)]
    published: PathBuf,
}

/// `filtered-truth`'s arguments.
///
/// docs/workloads.md W12 point 3: "Ground truth is recomputed per condition."
/// The condition's *members* are not derivable here -- bfb assigns keyword
/// payloads from an unseeded RNG, so which point carries which keyword is only
/// knowable by asking the engine that holds them. This scrolls for that, then
/// computes the restricted fp64 truth and caches it under a condition-keyed
/// name.
#[derive(clap::Args)]
struct FilteredTruthRun {
    #[arg(long, default_value = "http://localhost:6334")]
    engine: String,
    /// The loaded collection whose payloads decide who matches.
    #[arg(long)]
    collection: String,
    /// The payload field the condition is on. bfb's first keyword field is `a`.
    #[arg(long, default_value = "a")]
    field: String,
    /// The values the condition accepts, comma-separated. With bfb's `-k V`
    /// each value is ~1/V of the collection, so one value and ten values are
    /// the two selectivity grades W12 point 2 asks for.
    #[arg(long, num_args = 1.., value_delimiter = ',')]
    values: Vec<String>,
    #[arg(long)]
    base: PathBuf,
    #[arg(long)]
    queries: PathBuf,
    #[arg(long, default_value = "euclid")]
    metric: String,
    #[arg(long, default_value_t = 10)]
    k: usize,
    /// Cap base vectors, to match a collection holding a prefix of the corpus.
    #[arg(long)]
    limit: Option<usize>,
    #[arg(long, default_value_t = 4096)]
    page: u32,
    #[arg(long)]
    out: PathBuf,
    /// Where a truth is kept between runs, under `oracle::filtered_cache_key`,
    /// and read back when everything it was computed from still holds.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
}

// There is deliberately no `--limit-queries` here. `relevance` compares a
// ground truth's `query_checksum` against the *whole* query file and applies
// its own cap afterwards, so a truth computed over a truncated query set is
// refused by §4.3 no matter how right it is otherwise — measured, as
// `checksum e25ac9eaf10f1b80 vs 1eb61b7e8c2a5b46`. `run_oracle` caps nothing
// either; a truth is over the query file, and how many of it a sweep reads is
// the sweep's business.

/// `convert-vecs`'s arguments.
#[derive(clap::Args)]
struct ConvertVecsRun {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    limit: Option<usize>,
}

/// `convert-npy`'s arguments.
#[derive(clap::Args)]
struct ConvertNpyRun {
    /// The extracted bundle directory, holding `vectors.npy` and `tests.jsonl`.
    #[arg(long)]
    in_dir: PathBuf,
    #[arg(long)]
    out_base: PathBuf,
    #[arg(long)]
    out_queries: PathBuf,
}

/// `convert-parquet`'s arguments.
#[derive(clap::Args)]
struct ConvertParquetRun {
    /// Directory of `.parquet` shards.
    #[arg(long)]
    in_dir: PathBuf,
    #[arg(long, default_value = "openai")]
    column: String,
    #[arg(long)]
    out_base: PathBuf,
    #[arg(long)]
    out_queries: PathBuf,
    /// Rows taken from the tail as the held-out query set (§4.2).
    #[arg(long, default_value_t = 10_000)]
    n_queries: usize,
    /// Cap total rows read, for a quick subset.
    #[arg(long)]
    limit: Option<usize>,
}

#[derive(Subcommand)]
enum Command {
    /// §8.2 tier 1 / M-1: compute fp64 ground truth and cache it.
    Oracle(OracleRun),

    /// §4.3: diff recomputed ground truth against a published `.ivecs`.
    GtDiff(GtDiffRun),

    /// §8.5: run the differ tiers against both engines.
    Differ(DifferRun),

    /// §8.4's input: dump exact-search scores from one engine build to JSON.
    ///
    /// `calibrate` derives ε from how much an engine already disagrees with
    /// *itself* across ISA arms. That needs one score file per arm, and nothing
    /// produced them — which is why every differ run so far fell back to the ε
    /// floor and printed a note saying so.
    ///
    /// Exact search only: the point is to isolate fp32 summation-order
    /// differences in the kernel, and an approximate traversal would mix graph
    /// non-determinism into the measurement.
    DumpScores(DumpRun),

    /// §8.4: derive ε from measured cross-ISA spread and write docs/tolerance.md.
    Calibrate(CalibrateRun),

    /// §8.4 / W12 point 3: fp64 ground truth restricted to the points matching
    /// a payload condition, cached per condition.
    ///
    /// §4.3's cached truth is unfiltered and does not score a filtered query:
    /// the neighbours of `q` among all points are not its neighbours among the
    /// points the filter keeps, and the k-th distance recall is measured
    /// against moves with the condition.
    FilteredTruth(FilteredTruthRun),

    /// BM25 ground truth for the `text` query (decisions.md, 2026-10-07): exact
    /// top-k over a text corpus, in `f64`, from `text::Bm25Index`.
    ///
    /// `corpus.jsonl` holds one point per line in row order (`{"id", "values"}`)
    /// and `queries.txt` one query per line. The truth records both files'
    /// checksums and every parameter it was computed under, so a sweep can refuse
    /// one computed for another corpus, tokenizer or `k1`/`b`.
    Bm25Truth(Bm25TruthRun),

    /// The `text` query on one engine against `bm25-truth`: loads the corpus
    /// into a collection with a scoring text index, sends every query, and
    /// reports recall, exact-order agreement and score deltas against the
    /// oracle. What `relevance` is for vectors.
    TextRelevance(TextRelevanceRun),

    /// §8.5 for the `text` query: both engines against the BM25 oracle and
    /// each other. T0 refusal statuses, T1 score values, T2 tie-aware ranks,
    /// the metamorphic properties, and nDCG@10 with qrels. Writes the text
    /// conformance row a W15 comparison is licensed by.
    TextDiffer(TextDifferRun),

    /// Every distinct word of the given corpora and word lists, with its
    /// English stem from `qdrant-rust-stemmers` 1.2.2, one `word\tstem` per
    /// line: what strawmANN's port of the stemmer is checked against.
    StemVocabulary(StemVocabularyRun),

    /// strawmANN's Unicode tables for the `word` tokenizer, as Zig source, from
    /// this Rust standard library: what Qdrant's `char::is_alphanumeric` and
    /// `str::to_lowercase` mean, final sigma included, for the rustc that
    /// builds the Qdrant under comparison.
    UnicodeTables(UnicodeTablesRun),

    /// Text values with the oracle's tokens for them, one JSON object per line
    /// (`{"text", "tokens"}`): what strawmANN's tokenizer is checked against.
    TokenSample(TokenSampleRun),

    /// §8.6 / W10: measure recall against our fp64 ground truth on **one**
    /// engine, over an `ef` sweep.
    ///
    /// The differ needs both engines; this needs one, which is what W10's
    /// harness side is (§4.1: bfb reports latency, this reports recall, joined
    /// on `ef`). It is also the only way to test the engine end-to-end at
    /// dataset scale without a Qdrant instance to compare against.
    Relevance(RelevanceRun),

    /// Findings 55: check a vector-db-benchmark bundle's shipped
    /// `closest_ids` against our own filtered fp64 top-k, as `ground-truth.md`
    /// §6 did for the unconditional sets. Offline: reads `vectors.npy`,
    /// `payloads.jsonl` and `tests.jsonl` from `--dataset-dir`, evaluates each
    /// test's conditions on the payloads, and judges each shipped set with the
    /// §4.3 tie rule. `relevance --dataset-tests` scores against those ids, so
    /// this is what says they are the right ones.
    DatasetTruthCheck(DatasetTruthCheckRun),

    /// §9: convert `fvecs`/`ivecs`-era files to `fbin`.
    ///
    /// §4.3 makes `fbin` canonical and bfb's dataset path only reads `fbin`
    /// (§4.1) — but SIFT1M ships as `fvecs`, so W1 cannot load the same corpus
    /// the fp64 oracle read without this step. Using a different corpus path
    /// for load than for ground truth is exactly the discrepancy §4.1 warns
    /// about.
    ConvertVecs(ConvertVecsRun),

    /// §9: convert a vector-db-benchmark bundle (`vectors.npy` +
    /// `tests.jsonl`) to `fbin`.
    ///
    /// bfb reads that layout natively, so this is not needed to *load* one of
    /// §4.2's `tar` entries — but the oracle, the differ and `relevance` all
    /// read `fbin`, so without it such a dataset can be searched and never
    /// scored, and §7.4 forbids a qps number without its recall.
    ///
    /// Unlike `convert-parquet` there is no query split to hold out: the
    /// queries arrive in their own file and were never part of `vectors.npy`.
    ConvertNpy(ConvertNpyRun),

    /// §9: convert parquet shards to `fbin`, holding out a query split.
    ConvertParquet(ConvertParquetRun),

    /// §12 phase 2 / W13: page a collection with `Scroll` through the real
    /// client, checking that **prost** decodes what we emit.
    ///
    /// The e2e tests drive scroll over a real socket but with our own decoder.
    /// This is the compatibility question that actually matters: a wrong field
    /// number produces bytes our decoder tolerates and qdrant-client rejects.
    ScrollCheck {
        #[arg(long, default_value = "http://localhost:6334")]
        engine: String,
        #[arg(long)]
        collection: String,
        #[arg(long, default_value_t = 1000)]
        page: u32,
        /// Stop after this many points; 0 walks the whole collection.
        #[arg(long, default_value_t = 0)]
        max_points: usize,
    },

    /// Capture what a collection **is**, from the engine, rather than what it
    /// was asked to be.
    ///
    /// §4 stamps the settings the harness sent and §8.9 pins the image; neither
    /// reads anything back. `--segments 1` sets Qdrant's
    /// `default_segment_number`, a target its optimizer may miss, and the
    /// segment count is the largest confound in the `ef` comparison
    /// (`docs/comparison.md` §2). One client, both engines, per §8.5.
    CollectionInfo {
        #[arg(long, default_value = "http://localhost:6334")]
        engine: String,
        #[arg(long, default_value = "engine")]
        label: String,
        /// Comma-separated. Missing collections are reported, not fatal: a run
        /// that skipped a workload has no collection for it.
        #[arg(long, default_value = "bench0,bench2,bench6,bench7,bench8")]
        collections: String,
        #[arg(long)]
        json: PathBuf,
    },

    /// Delete collections a run has finished with, while the engine is up.
    ///
    /// strawmANN holds every collection resident: one arena of
    /// `capacity x dim x 4` bytes per collection, first-touched at create, so
    /// a collection costs its full capacity from the moment it exists until
    /// the process exits. Nothing dropped them, because until a tier arrived
    /// where they did not all fit, nothing had to. dbpedia-openai-1m did:
    /// five 1536-dimension collections at 7.08 GiB each is 35.4 GiB before a
    /// quantized store or a graph, and the arm was OOM-killed at 45.6 GiB.
    ///
    /// `bench1` is the clearest case — W1 measures ingest into it and nothing
    /// reads it again, so it holds 7.08 GiB from the first row to the last for
    /// a measurement that has already finished.
    DropCollections {
        #[arg(long, default_value = "http://localhost:6334")]
        engine: String,
        /// Comma-separated. A collection that is already absent is not an
        /// error: this runs after phases that may have been skipped.
        #[arg(long)]
        collections: String,
    },

    /// List the §4.2 dataset tiers.
    Datasets,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Relevance(a) => run_relevance(a),

        Command::DatasetTruthCheck(a) => run_dataset_truth_check(a),

        Command::ConvertVecs(a) => run_convert_vecs(a),

        Command::ConvertNpy(a) => run_convert_npy(a),

        Command::ConvertParquet(a) => run_convert_parquet(a),

        Command::ScrollCheck {
            engine,
            collection,
            page,
            max_points,
        } => run_scroll_check(&engine, &collection, page, max_points),

        Command::CollectionInfo {
            engine,
            label,
            collections,
            json,
        } => run_collection_info(&engine, &label, &collections, &json),

        Command::DropCollections {
            engine,
            collections,
        } => run_drop_collections(&engine, &collections),

        Command::Datasets => {
            run_datasets();
            Ok(())
        }

        Command::Oracle(a) => run_oracle(a),

        Command::GtDiff(a) => run_gt_diff(a),

        Command::DumpScores(a) => run_dump_scores(a),

        Command::Calibrate(a) => run_calibrate(a),

        Command::FilteredTruth(a) => run_filtered_truth(a),

        Command::Bm25Truth(a) => run_bm25_truth(a),

        Command::TextRelevance(a) => run_text_relevance(a),

        Command::TextDiffer(a) => run_text_differ(a),

        Command::StemVocabulary(a) => run_stem_vocabulary(a),

        Command::UnicodeTables(a) => run_unicode_tables(&a),

        Command::TokenSample(a) => run_token_sample(a),

        Command::Differ(a) => run_differ(a),
    }
}

/// §4.2: parquet shards to fbin, base and held-out queries.
fn run_convert_parquet(a: ConvertParquetRun) -> anyhow::Result<()> {
    let ConvertParquetRun {
        in_dir,
        column,
        out_base,
        out_queries,
        n_queries,
        limit,
    } = a;

    let c = datasets::parquet_convert::convert(
        &in_dir,
        &column,
        &out_base,
        &out_queries,
        n_queries,
        limit,
    )?;
    println!("{}", c.describe());
    println!("  base    {}", c.base_path.display());
    println!("  queries {}", c.queries_path.display());
    println!();
    println!("§4.2 marks this tier's ground truth 'recompute'; the query split is");
    println!("held out of the base set, so no query is its own nearest neighbour.");
    Ok(())
}

/// §4.2: a .npy corpus to fbin, base and queries.
fn run_convert_npy(a: ConvertNpyRun) -> anyhow::Result<()> {
    let ConvertNpyRun {
        in_dir,
        out_base,
        out_queries,
    } = a;

    let c = datasets::npy_convert::convert(&in_dir, &out_base, &out_queries)?;
    println!("{}", c.describe());
    println!("  base    {}", c.base_path.display());
    println!("  queries {}", c.queries_path.display());
    println!();
    println!("§4.2 marks these entries' shipped neighbours filtered or k<100, so the");
    println!("ground truth is the fp64 oracle's: run `oracle` against these two files.");
    Ok(())
}

/// §4.3: fvecs or fbin to fbin, with its checksum.
fn run_convert_vecs(a: ConvertVecsRun) -> anyhow::Result<()> {
    let ConvertVecsRun { input, out, limit } = a;

    let v = read_vectors(&input, limit)?;
    datasets::write_fbin(&out, &v)?;
    println!(
        "wrote {} x {} to {} (checksum {:x})",
        v.n,
        v.dim,
        out.display(),
        oracle::checksum_f32(&v.data)
    );
    Ok(())
}

/// §4.3: recomputed ground truth against a published `.ivecs`.
fn run_gt_diff(a: GtDiffRun) -> anyhow::Result<()> {
    let GtDiffRun { ours, published } = a;

    let gt = oracle::load(&ours)?;
    let (n, k, ids) = datasets::read_ivecs(&published)?;
    anyhow::ensure!(
        n >= gt.n_queries && k >= gt.k,
        "published GT is {n}x{k}, ours is {}x{} — cannot compare",
        gt.n_queries,
        gt.k
    );
    // Reshape the published rows to our k.
    let mut trimmed = Vec::with_capacity(gt.n_queries * gt.k);
    for qi in 0..gt.n_queries {
        trimmed.extend_from_slice(&ids[qi * k..qi * k + gt.k]);
    }
    let d = oracle::diff_against_published(&gt, &trimmed);
    println!("{}", d.describe());
    println!();
    println!("§4.3: \"Several published GTs were computed in fp32 and have genuine");
    println!("disagreements near the k-th boundary. Use ours, publish the diff once,");
    println!("and note that a disagreement with the shipped GT is expected rather");
    println!("than alarming.\"");
    if d.interior > 0 {
        println!();
        println!(
            "NOTE: {} queries differ in the interior, not just at the boundary. That is",
            d.interior
        );
        println!("not the expected fp32-rounding pattern and is worth investigating.");
    }
    Ok(())
}

/// §4.2's tiers, and the sets pinned alongside them.
fn run_datasets() {
    println!(
        "conformance/datasets/datasets.json: §4.2's tiers, and the sets \
                 pinned alongside them:\n"
    );
    // Widened to the longest name rather than pinned at 20: the
    // filtered-benchmark entries run past it, and a row whose first
    // column overflows shifts every column after it on that row alone.
    let w = datasets::DATASETS
        .iter()
        .map(|d| d.name.len())
        .max()
        .unwrap_or(20)
        .max(20);
    println!(
        "{:<w$} {:<10} {:>11} {:>6} {:>9} {:>10} {:>9}  role",
        "name", "status", "n", "dim", "queries", "metric", "gt"
    );
    for d in datasets::DATASETS.iter() {
        println!(
            "{:<w$} {:<10} {:>11} {:>6} {:>9} {:>10} {:>9}  {}",
            d.name,
            d.status,
            d.n,
            d.dim,
            d.n_queries,
            d.metric.map_or("-", |m| m.as_str()),
            if d.gt_shipped { "shipped" } else { "recompute" },
            d.role
        );
    }
    let declared = datasets::DATASETS.len() - datasets::available().count();
    if declared > 0 {
        println!(
            "\n{declared} dataset(s) are `declared`: §4.2 names them but no files \
                     are pinned yet."
        );
        println!("Pin them with `conformance/datasets/datasets.py add`.");
    }
}

/// §8.2 tier 1 / M-1: fp64 ground truth for one corpus, cached.
fn run_oracle(a: OracleRun) -> anyhow::Result<()> {
    let OracleRun {
        base,
        queries,
        metric,
        k,
        limit,
        out,
        dataset,
    } = a;

    let m = parse_metric(&metric)?;
    let (b, q) = read_pair(&base, limit, &queries, None)?;

    eprintln!(
        "computing fp64 ground truth: {} base x {} queries, d={}, {}, k={} ({} comparisons)",
        b.n,
        q.n,
        b.dim,
        m.as_str(),
        k,
        b.n * q.n
    );
    let gt = oracle::compute(m, &b.data, b.n, &q.data, q.n, b.dim, k);
    oracle::save(&gt, &out)?;
    println!(
        "wrote {} ({}), base checksum {:016x}, query checksum {:016x}",
        out.display(),
        oracle::cache_key(&dataset, b.n, m, k),
        gt.base_checksum,
        gt.query_checksum
    );
    Ok(())
}

/// Whether one point's payload satisfies the condition.
///
/// Both shapes bfb can write are accepted: a bare string when `--max-keywords`
/// is 1, and a list when it is more. Anything else -- a missing field, a number
/// -- is a point the condition does not keep, which is not an error: a
/// collection may legitimately hold points the filter excludes.
fn payload_matches(
    payload: &std::collections::HashMap<String, qdrant_client::qdrant::Value>,
    field: &str,
    wanted: &std::collections::HashSet<String>,
) -> bool {
    use qdrant_client::qdrant::value::Kind;
    let Some(v) = payload.get(field) else {
        return false;
    };
    match v.kind.as_ref() {
        Some(Kind::StringValue(s)) => wanted.contains(s),
        Some(Kind::ListValue(l)) => l.values.iter().any(|x| match x.kind.as_ref() {
            Some(Kind::StringValue(s)) => wanted.contains(s),
            _ => false,
        }),
        _ => false,
    }
}

/// W12 point 3, as a command: which ids the condition keeps, then the fp64
/// truth over exactly those.
#[tokio::main(flavor = "multi_thread")]
async fn run_filtered_truth(a: FilteredTruthRun) -> anyhow::Result<()> {
    anyhow::ensure!(!a.values.is_empty(), "--values needs at least one value");
    let m = parse_metric(&a.metric)?;
    let wanted: std::collections::HashSet<String> = a.values.iter().cloned().collect();
    let condition = format!("{} in {{{}}}", a.field, {
        let mut v = a.values.clone();
        v.sort();
        v.join(",")
    });

    let eng = engine::Engine::connect_quiet("strawmann", &a.engine)?;
    let mut matching: Vec<u32> = Vec::new();
    let mut scanned: usize = 0;
    let t = std::time::Instant::now();
    eng.scroll_each(
        &a.collection,
        a.page,
        // The vectors are the corpus and are already on disk here; asking
        // for 200k of them back would dominate the request for no use.
        |b| b.with_payload(true).with_vectors(false),
        |points| {
            for pt in points {
                let id = engine::numeric_id(pt.id.as_ref())
                    .ok_or_else(|| anyhow::anyhow!("non-numeric point id"))?;
                scanned += 1;
                if payload_matches(&pt.payload, &a.field, &wanted) {
                    matching.push(u32::try_from(id)?);
                }
            }
            Ok(true)
        },
    )
    .await?;
    // Ascending, so the restricted scan reads the corpus in order and the
    // condition's id set is comparable between runs.
    matching.sort_unstable();
    anyhow::ensure!(
        !matching.is_empty(),
        "no point in `{}` matches {condition}: the condition would score every \
         query against an empty truth, which is not a recall of 0 but an absence \
         of a measurement",
        a.collection
    );
    eprintln!(
        "condition {condition}: {} of {scanned} points ({:.2}%) in {:.1}s",
        matching.len(),
        100.0 * matching.len() as f64 / scanned.max(1) as f64,
        t.elapsed().as_secs_f64()
    );

    let (b, q) = read_pair(&a.base, a.limit, &a.queries, None)?;
    let cached = a.cache_dir.as_ref().map(|d| {
        d.join(oracle::filtered_cache_key(
            &a.collection,
            b.n,
            m,
            a.k,
            &condition,
            &matching,
        ))
    });
    if let Some(p) = cached.as_ref().filter(|p| p.exists()) {
        let want = oracle::FilteredRequest {
            metric: m,
            n_base: b.n,
            n_queries: q.n,
            dim: b.dim,
            k: a.k,
            base_checksum: oracle::checksum_f32(&b.data),
            query_checksum: oracle::checksum_f32(&q.data),
            condition: &condition,
            n_matching: matching.iter().filter(|&&i| (i as usize) < b.n).count(),
        };
        match oracle::load(p).map(|gt| (gt.reuse_refusal(&want), gt)) {
            Ok((None, gt)) => {
                oracle::save(&gt, &a.out)?;
                println!(
                    "wrote {} (reused {}), {} matching, base checksum {:016x}, \
                     query checksum {:016x}",
                    a.out.display(),
                    p.display(),
                    gt.n_matching.unwrap_or(0),
                    gt.base_checksum,
                    gt.query_checksum
                );
                return Ok(());
            }
            Ok((Some(why), _)) => eprintln!("cached {} not reused: {why}", p.display()),
            Err(e) => eprintln!("cached {} not reused: {e}", p.display()),
        }
    }
    eprintln!(
        "computing fp64 ground truth over the condition: {} of {} base x {} queries, \
         d={}, {}, k={}",
        matching.len(),
        b.n,
        q.n,
        b.dim,
        m.as_str(),
        a.k
    );
    let gt = oracle::compute_filtered(
        m, &b.data, b.n, &q.data, q.n, b.dim, a.k, &condition, &matching,
    );
    oracle::save(&gt, &a.out)?;
    if let Some(p) = &cached {
        create_parent(p)?;
        oracle::save(&gt, p)?;
    }
    println!(
        "wrote {} ({}), {} matching, base checksum {:016x}, query checksum {:016x}",
        a.out.display(),
        oracle::cache_key_for(&a.collection, b.n, m, a.k, Some(&condition)),
        gt.n_matching.unwrap_or(0),
        gt.base_checksum,
        gt.query_checksum
    );
    Ok(())
}

/// A `--collections` list: comma-separated, each name trimmed, empty ones
/// skipped.
fn collection_names(list: &str) -> impl Iterator<Item = &str> {
    list.split(',').map(str::trim).filter(|s| !s.is_empty())
}

/// §8.9's argument, applied to the collection: a pin nobody reads back is not
/// a pin.
///
/// The harness stamps what it *sent* — `--segments 1`, `indexing_threshold`,
/// the quantization it asked for — and nothing has ever checked what the engine
/// built. For Qdrant `--segments` sets `default_segment_number`, which its
/// optimizer treats as a target; `docs/comparison.md` §2 records a run where it
/// produced eight, and eight segments searched at the requested `ef` is roughly
/// eight times the traversal of one. That is the difference between a
/// comparable knob and an incomparable one, and it was invisible.
// `multi_thread`, as every other subcommand here: the client keeps background
// tasks alive and a current-thread runtime simply never returns from the first
// call. Measured, not guessed — the smoke test timed out at 120 s.
#[tokio::main(flavor = "multi_thread")]
async fn run_collection_info(
    url: &str,
    label: &str,
    collections: &str,
    out: &Path,
) -> anyhow::Result<()> {
    let eng = engine::Engine::connect_quiet(label, url)?;
    let mut got = Vec::new();
    for name in collection_names(collections) {
        match eng.collection_config(name).await {
            Ok(v) => {
                println!("  {name}: {v}");
                got.push(v);
            }
            // A collection a run never created is absent, not a failure: the
            // row that would have built it may simply not have run.
            Err(e) => println!("  {name}: absent ({e})"),
        }
    }
    let doc = serde_json::json!({ "label": label, "engine": url, "collections": got });
    std::fs::write(out, serde_json::to_string_pretty(&doc)? + "\n")?;
    println!("wrote {}", out.display());
    Ok(())
}

/// Delete each named collection, reporting what went and what was already gone.
#[tokio::main(flavor = "multi_thread")]
async fn run_drop_collections(url: &str, collections: &str) -> anyhow::Result<()> {
    let eng = engine::Engine::connect_quiet("drop", url)?;
    for name in collection_names(collections) {
        let before = eng.count(name).await.ok();
        eng.delete_collection(name).await;
        match before {
            Some(n) => println!("  dropped {name} ({n} points)"),
            None => println!("  {name}: absent"),
        }
    }
    Ok(())
}

#[tokio::main(flavor = "multi_thread")]
async fn run_scroll_check(
    url: &str,
    collection: &str,
    page: u32,
    max_points: usize,
) -> anyhow::Result<()> {
    let eng = engine::Engine::connect_quiet("strawmann", url)?;
    let mut seen: usize = 0;
    let mut pages: usize = 0;
    let mut last: Option<u64> = None;
    let t = std::time::Instant::now();

    // prost decodes each response inside `scroll_each`. A `time` double
    // written at field 2 instead of 3 lands inside the repeated `result` list
    // and the call fails rather than returning a short page.
    let stopped = eng
        .scroll_each(
            collection,
            page,
            |b| b,
            |points| {
                pages += 1;
                for p in points {
                    let id = engine::numeric_id(p.id.as_ref())
                        .ok_or_else(|| anyhow::anyhow!("non-numeric point id"))?;
                    // Ids must come back strictly ascending, or pagination is
                    // repeating or skipping points.
                    if let Some(prev) = last {
                        anyhow::ensure!(id > prev, "scroll went backwards: {prev} then {id}");
                    }
                    last = Some(id);
                    seen += 1;
                }
                Ok(!(max_points > 0 && seen >= max_points))
            },
        )
        .await?;
    if stopped {
        println!("stopping early at {seen} points");
    }

    let secs = t.elapsed().as_secs_f64();
    println!(
        "scrolled {seen} points in {pages} pages ({page}/page) in {secs:.2}s = {:.0} points/s",
        seen as f64 / secs
    );
    println!("ids strictly ascending, prost decoded every page");
    Ok(())
}

/// §8.6 / W10's harness side — recall on one engine over an `ef` sweep.
#[derive(clap::Args)]
struct RelevanceRun {
    #[arg(long, default_value = "http://localhost:6334")]
    engine: String,
    #[arg(long, default_value = "strawmann")]
    label: String,
    /// The corpus (`fbin`, `fvecs` or `npy`). Under `--dataset-tests` it
    /// defaults to the `vectors.npy` beside the tests file.
    #[arg(long, required_unless_present = "dataset_tests")]
    base: Option<PathBuf>,
    #[arg(long, required_unless_present = "dataset_tests")]
    queries: Option<PathBuf>,
    #[arg(long, required_unless_present = "dataset_tests")]
    ground_truth: Option<PathBuf>,
    /// Findings 55: a vector-db-benchmark `tests.jsonl` in place of
    /// `--queries`, `--ground-truth` and `--filter-values`. Each record's
    /// query is sent under its own `conditions` and scored against its own
    /// `closest_ids` / `closest_scores` at depth `--limit`, with the §4.3 tie
    /// rule. The payload is not uploaded from here, so the collection must
    /// already hold it (`--skip-upload`; bfb's dataset upload loads it).
    #[arg(
        long,
        group = "filtered",
        conflicts_with_all = ["queries", "ground_truth", "filter_field"]
    )]
    dataset_tests: Option<PathBuf>,
    #[arg(long, default_value = "euclid")]
    metric: String,
    #[arg(long, default_value_t = 10)]
    limit: u64,
    /// `ef` values to sweep. `0` means "let the server choose".
    #[arg(long, num_args = 1.., default_values_t = [32u64, 64, 128, 256, 512])]
    ef: Vec<u64>,
    /// Cap base vectors, for a smaller run.
    #[arg(long)]
    limit_base: Option<usize>,
    /// Cap query count.
    #[arg(long)]
    limit_queries: Option<usize>,
    /// Skip create+upload; the collection is already loaded.
    #[arg(long, default_value_t = false)]
    skip_upload: bool,
    #[arg(long, default_value = "relevance")]
    collection: String,
    /// ε for §8.6's tie-aware recall.
    ///
    /// Defaults to the calibrated value for this `(metric, dim)` from
    /// `docs/tolerance.md` when one exists, else the §8.4 floor — the same
    /// rule `differ` uses. It defaulted to `1e-5`, ~24× the calibrated
    /// cosine/1536 ε, so the tie clause accepted returned points far
    /// outside any measured kernel noise as "correct".
    #[arg(long)]
    epsilon: Option<f64>,
    /// Control run: `exact: true`, bypassing the graph. Recall below 1.0
    /// here is a harness or tie problem, never an index one.
    #[arg(long, default_value_t = false)]
    exact: bool,
    /// §6.5 `m`, sent at collection creation.
    #[arg(long)]
    hnsw_m: Option<u64>,
    /// §6.5 `ef_construct`, sent at collection creation.
    #[arg(long)]
    hnsw_ef_construct: Option<u64>,
    /// `quantization.oversampling` on every query, as bfb's
    /// `--quantization-oversampling` sends it. W7 searches at 4 with
    /// rescore; a sweep of its collection that sent neither measured a
    /// different search, and the harness used to join it anyway.
    /// Requires `--quantization-rescore`, so the request states both.
    #[arg(long, requires = "quantization_rescore")]
    quantization_oversampling: Option<f64>,
    /// `quantization.rescore` on every query (bfb's `--quantization-rescore`).
    #[arg(long)]
    quantization_rescore: Option<bool>,
    /// Write the sweep as JSON, for the harness to join onto W10's
    /// latency rows.
    ///
    /// §4.1 splits the two measurements deliberately: bfb reports
    /// latency, this reports recall, and they meet on `ef`. Printing a
    /// table and nothing else made that join a human transcription step,
    /// which is how a qps number ends up published without the recall it
    /// was measured at, the thing §7.4 forbids.
    #[arg(long)]
    json: Option<PathBuf>,
    /// One JSON line per ef and query: `{"ef", "query", "recall_at_10",
    /// "returned"}`. For finding which queries an engine answers worst;
    /// nothing reads it back.
    #[arg(long)]
    per_query: Option<PathBuf>,
    /// The payload field a filtered sweep conditions on (bfb's first keyword
    /// field is `a`). Only read when `--filter-values` is given.
    #[arg(long, default_value = "a")]
    filter_field: String,
    /// W12: search under `field in {values}`, the condition the ground truth
    /// must have been restricted to.
    ///
    /// A sweep speaks for a row only if it searched the way the row did, and
    /// for a filtered row that includes the filter: an unfiltered search
    /// scored against a restricted truth is not an approximation of the right
    /// answer, it is a different question. Both halves are refused separately
    /// below -- values without a restricted truth, and a restricted truth
    /// without values.
    #[arg(long, num_args = 1.., value_delimiter = ',', group = "filtered")]
    filter_values: Vec<String>,
    /// W12: `params.acorn.enable` on every filtered query, as bfb's `--acorn`
    /// sends it with Qdrant's default `max_selectivity`.
    ///
    /// The W12 rows search with ACORN and the sweep searched without it, so
    /// laion 1007 published the recall of one search (Qdrant 0.09 at `ef` 32)
    /// beside the throughput of another (0.96 with ACORN). ACORN is a filtered
    /// path, so it needs `--filter-values` or `--dataset-tests`; under the
    /// latter only the conditioned queries carry it.
    #[arg(long, default_value_t = false, requires = "filtered")]
    acorn: bool,
}

impl RelevanceRun {
    /// The `(ignore, rescore)` pair `Engine::query_quant_oversampled` takes,
    /// or `None` when the sweep sends no quantization params at all.
    fn quant(&self) -> Option<(bool, bool)> {
        self.quantization_rescore.map(|rescore| (false, rescore))
    }

    /// The condition this sweep searches under, spelled exactly the way
    /// `oracle::compute_filtered` spells it so the two can be compared.
    fn condition(&self) -> Option<String> {
        if self.filter_values.is_empty() {
            return None;
        }
        let mut v = self.filter_values.clone();
        v.sort();
        Some(format!("{} in {{{}}}", self.filter_field, v.join(",")))
    }

    /// The filter the search carries, or `None` for an unfiltered sweep.
    fn filter(&self) -> Option<qdrant_client::qdrant::Filter> {
        if self.filter_values.is_empty() {
            return None;
        }
        Some(qdrant_client::qdrant::Filter::must([
            qdrant_client::qdrant::Condition::matches(
                self.filter_field.clone(),
                self.filter_values.clone(),
            ),
        ]))
    }
}

/// One `ef` of the sweep, as the harness consumes it.
#[derive(serde::Serialize)]
struct RecallPoint {
    ef: Option<u64>,
    exact: bool,
    recall_at_1: f64,
    recall_at_10: f64,
    recall_at_100: f64,
    recall_at_10_ci95_low: f64,
    recall_at_10_ci95_high: f64,
    mean_relative_distance_error: f64,
    queries: usize,
    /// Queries the engine answered with fewer than `limit` results; their
    /// empty slots are misses.
    short_lists: usize,
    /// Returned points whose reported score beats the k-th truth without
    /// being in it: impossible for a correct engine, counted as misses.
    impossible_scores: usize,
    /// Returned ids that are not rows of the base file at all (§4.3). Printed
    /// since the counter existed and written here since 2026-09-01: a sweep
    /// run non-interactively is read from this file, and a counter that only
    /// reaches stdout is a counter no reader of the join can act on.
    unknown_ids: usize,
    /// A smoke-test rate from a batching client, kept so that a reader who
    /// sees it in the file knows it is not the benchmark's qps (§7.4).
    smoke_qps: f64,
    /// W12 point 4: how many points came back, and how many could have. A
    /// filtered page shorter than `k` is ambiguous between an index that
    /// searched too narrowly and a filter matching fewer than `k` points, and
    /// recall alone cannot separate them.
    returned: usize,
    asked: usize,
    /// How many points the condition matched. `null` on an unfiltered sweep,
    /// where it is the whole collection.
    n_matching: Option<usize>,
}

#[derive(serde::Serialize)]
struct RecallSweep {
    label: String,
    collection: String,
    metric: String,
    limit: u64,
    epsilon: f64,
    epsilon_relative: bool,
    /// "flag", "calibrated" or "floor" — where ε came from.
    epsilon_source: String,
    /// The filter condition every query carried, `null` for an unfiltered
    /// sweep. Part of the join key: a filtered recall describes a different
    /// question from an unfiltered one on the same collection and `ef`, so a
    /// reader that joined on (dataset, collection, ef) alone would mix them.
    condition: Option<String>,
    queries: usize,
    ground_truth: String,
    base_checksum: String,
    /// The quantization search parameters every query sent, part of the
    /// join key beside collection and dataset: `null` means none sent.
    quantization_oversampling: Option<f64>,
    quantization_rescore: Option<bool>,
    /// Whether every query asked for ACORN, part of the join key beside the
    /// condition: a W12 row run with `--acorn` is a different search from
    /// one without it, at the same `ef` and filter.
    acorn: bool,
    /// Findings 55: the vector-db-benchmark `tests.jsonl` every query, its
    /// condition and its truth came from (`condition` is then
    /// `"dataset-tests"`). Absent on every other sweep, so their files are
    /// unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset_tests: Option<String>,
    /// How many of those queries carried a condition, and how many were sent
    /// unfiltered: laion's tests mix the two, and one recall over both says
    /// nothing about either without the split.
    #[serde(skip_serializing_if = "Option::is_none")]
    conditioned_queries: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unconditioned_queries: Option<usize>,
    points: Vec<RecallPoint>,
}

/// `v` to `prec` places, or `n/a` when it was not measured: recall@100 at
/// `limit` 10 is NaN, and the table printed `NaN` on every sweep line (1102),
/// where the differ already says `recall@100=n/a`.
fn fixed_or_na(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        "n/a".to_string()
    }
}

/// The `--queries` / `--ground-truth` path: an oracle truth and the query file
/// it was computed from, checked against each other and against the sweep's
/// condition. Returns the truth, the (capped) queries and the condition.
fn load_file_truth(
    r: &RelevanceRun,
    gt_path: &Path,
    q_path: &Path,
    m: oracle::Metric,
    b: &datasets::Vectors,
) -> anyhow::Result<(oracle::GroundTruth, datasets::Vectors, Option<String>)> {
    let gt = oracle::load(gt_path)?;
    // The whole query file, so its checksum can be compared against
    // the ground truth's; the cap is applied afterwards.
    let q_full = read_vectors(q_path, None)?;

    gt.check_inputs(&b.data, &q_full.data, m)?;
    // Under the same condition, in both directions. Either mismatch produces a
    // number that looks like an engine result and is not one: an unfiltered
    // search judged against a restricted truth misses every neighbour the
    // filter removed, and a filtered search judged against §4.3's cache misses
    // every neighbour the filter kept out of the top k.
    // docs/workloads.md W12 point 3.
    let condition = r.condition();
    relevance::validate_condition(
        condition.as_deref(),
        gt.condition.as_deref(),
        r.quant().is_some(),
    )
    .map_err(|e| anyhow::anyhow!("{e} (ground truth: {})", gt_path.display()))?;
    let q = match r.limit_queries {
        Some(cap) if cap < q_full.n => datasets::Vectors {
            n: cap,
            dim: q_full.dim,
            data: q_full.data[..cap * q_full.dim].to_vec(),
        },
        _ => q_full,
    };
    Ok((gt, q, condition))
}

/// The `--dataset-tests` path (findings 55): queries, conditions and truth
/// from one vector-db-benchmark `tests.jsonl`.
fn load_dataset_truth(
    r: &RelevanceRun,
    path: &Path,
    m: oracle::Metric,
    b: &datasets::Vectors,
) -> anyhow::Result<(
    oracle::GroundTruth,
    datasets::Vectors,
    Vec<dataset_tests::TestRecord>,
)> {
    // The payload the conditions read lives in `payloads.jsonl`, with the
    // field indexes bfb's dataset upload declares. `upsert` writes `{"i": id}`
    // alone, so every condition would match nothing and the sweep would score
    // empty pages as the engine's recall.
    anyhow::ensure!(
        r.skip_upload,
        "--dataset-tests needs --skip-upload: the conditions read the payload in \
         payloads.jsonl, which this tool does not upload. Load the collection with \
         bfb's dataset upload first."
    );
    // The single-condition path's quantization refusal holds for these too:
    // the truth is fp32 and what a rescore pool holds under a filter is a
    // second question.
    let c = dataset_tests::DATASET_CONDITION;
    relevance::validate_condition(Some(c), Some(c), r.quant().is_some())
        .map_err(anyhow::Error::msg)?;
    let recs = dataset_tests::read_tests(path, r.limit_queries)?;
    let gt = dataset_tests::truth_from_tests(
        &recs,
        r.limit as usize,
        m,
        b.n,
        oracle::checksum_f32(&b.data),
    )
    .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    let q = datasets::Vectors {
        n: recs.len(),
        dim: gt.dim,
        data: recs.iter().flat_map(|x| x.query.iter().copied()).collect(),
    };
    Ok((gt, q, recs))
}

#[tokio::main(flavor = "multi_thread")]
async fn run_relevance(r: RelevanceRun) -> anyhow::Result<()> {
    let m = parse_metric(&r.metric)?;
    let base_path = match (&r.base, &r.dataset_tests) {
        (Some(b), _) => b.clone(),
        (None, Some(t)) => t.with_file_name("vectors.npy"),
        (None, None) => anyhow::bail!("--base is required without --dataset-tests"),
    };
    let b = read_vectors(&base_path, r.limit_base)?;
    let (gt, q, condition, ground_truth_name, tests) = match &r.dataset_tests {
        Some(path) => {
            let (gt, q, recs) = load_dataset_truth(&r, path, m, &b)?;
            (
                gt,
                q,
                Some(dataset_tests::DATASET_CONDITION.to_string()),
                path.display().to_string(),
                Some(recs),
            )
        }
        None => {
            let (Some(gt_path), Some(q_path)) = (&r.ground_truth, &r.queries) else {
                anyhow::bail!("--queries and --ground-truth are required without --dataset-tests");
            };
            let (gt, q, condition) = load_file_truth(&r, gt_path, q_path, m, &b)?;
            (gt, q, condition, gt_path.display().to_string(), None)
        }
    };
    let filter = r.filter();
    anyhow::ensure!(
        gt.dim == b.dim && b.dim == q.dim,
        "dimension mismatch: gt={} r.base={} r.queries={}",
        gt.dim,
        b.dim,
        q.dim
    );
    // Per query under `--dataset-tests`, `None` where a record carries no
    // condition; `filter` above is the single-condition path's.
    let per_query: Option<Vec<Option<qdrant_client::qdrant::Filter>>> = tests.as_ref().map(|t| {
        t.iter()
            .map(|x| x.conditions.as_ref().map(|c| c.to_filter()))
            .collect()
    });

    let eng = engine::Engine::connect_quiet(&r.label, &r.engine)?;
    let n_q = q.n.min(gt.n_queries);

    // §4.3: the ground truth indexes into base-file row order, so it
    // describes a corpus of exactly `gt.n_base` points. A collection
    // holding a different number is a different corpus, and recall
    // against it is meaningless rather than merely approximate.
    //
    // This is not hypothetical. A smoke run uploaded the first 50,000
    // SIFT vectors and swept against the 1M ground truth: almost every
    // query's true neighbour was not in the collection at all, and the
    // harness reported recall@10 = 0.1132, flat across every `ef`, with
    // MRDE 0.996. Plausible-looking numbers for a collection that
    // simply did not contain the answers. §4.3 is explicit that such a
    // run is "rejected by the harness rather than silently producing
    // meaningless recall".
    if r.skip_upload {
        let have = eng.count(&r.collection).await?;
        if have != gt.n_base as u64 {
            anyhow::bail!(
                "collection {} holds {} points but the ground truth describes {} \
(§4.3: ground truth indexes into base-file row order). Recall against a different \
corpus is meaningless, not approximate. Rebuild the ground truth for this size with \
`oracle --limit {}`, or point --collection at the full corpus.",
                r.collection,
                have,
                gt.n_base,
                have
            );
        }
    }

    if !r.skip_upload {
        eprintln!(
            "creating {} ({} x {}, {})",
            r.collection, b.n, b.dim, r.metric
        );
        let spec = engine::CollectionSpec {
            hnsw_m: r.hnsw_m,
            hnsw_ef_construct: r.hnsw_ef_construct,
            ..engine::CollectionSpec::new(b.dim as u64, m, b.n as u64)
        };
        let t = eng.load(&r.collection, &b, spec, None, 3600).await?;
        eprintln!("uploaded {} points in {:.1}s", b.n, t.upsert.as_secs_f64());
        eprintln!("green in {:.1}s", t.green.as_secs_f64());
    }

    // §4.3's tie clause needs to know whether `--epsilon` is a ratio or
    // a distance, which is a property of the metric (§8.4): cosine
    // scores live in [-1, 1] so an absolute bound is meaningful, while
    // dot, euclid and manhattan scale with vector magnitude. Passing the
    // bare f64 through made it absolute for all four, so on euclid the
    // tie clause never fired.
    let (eps, eps_source) = differ::tolerance::resolve_epsilon(m, b.dim, r.epsilon);
    eprintln!(
        "tie tolerance: {} [{}]",
        eps.describe(),
        match eps_source {
            differ::tolerance::EpsilonSource::Flag => "from --epsilon",
            differ::tolerance::EpsilonSource::Calibrated => "calibrated, docs/tolerance.md",
            differ::tolerance::EpsilonSource::Floor =>
                "§8.4 floor: no calibrated cell for this (metric, dim); run `calibrate`",
        }
    );
    // §4.3's tie clause judged on the oracle's own fp64 score of each
    // returned point, not on the score the engine reported for it.
    let rescorer = oracle::Rescorer::new(m, &b.data, b.n, &q.data, n_q, b.dim);
    if let Some(recs) = &tests {
        dataset_tests::check_shipped_scores(recs, r.limit as usize, |qi, id| {
            rescorer.score(qi, id)
        })
        .map_err(|e| anyhow::anyhow!("{ground_truth_name}: {e}"))?;
        let conditioned = recs.iter().filter(|x| x.conditions.is_some()).count();
        eprintln!(
            "{ground_truth_name}: {conditioned} conditioned and {} unconditioned queries, \
             truth at depth {}",
            recs.len() - conditioned,
            r.limit
        );
    }

    println!(
        "{:>6}  {:>10}  {:>10}  {:>10}  {:>10}  recall@10 CI95",
        "ef", "recall@1", "recall@10", "recall@100", "mrde"
    );
    let mut points: Vec<RecallPoint> = Vec::new();
    for &e in &r.ef {
        let hnsw_ef = if e == 0 { None } else { Some(e) };
        let t = std::time::Instant::now();
        // A quantized sweep carries no filter; a per-query list wins over one
        // shared filter.
        let quant = r.quant();
        let filters = match (quant, per_query.as_deref(), filter.as_ref()) {
            (Some(_), _, _) => None,
            (None, Some(each), _) => Some(Filters::Each(each)),
            (None, None, one) => one.map(Filters::One),
        };
        let opts = SearchOpts {
            exact: r.exact,
            hnsw_ef,
            quant,
            oversampling: quant.and(r.quantization_oversampling),
            filter: filters,
            acorn: r.acorn,
            ..Default::default()
        };
        let res = eng
            .query(&r.collection, &q.data, n_q, q.dim, r.limit, opts)
            .await?;
        let elapsed = t.elapsed().as_secs_f64();
        let g = relevance::evaluate(&gt, &res, &eps, r.limit as usize, Some(&rescorer));
        if let Some(path) = &r.per_query {
            use std::io::Write as _;
            let each = relevance::recall_at_10_per_query(
                &gt,
                &res,
                &eps,
                r.limit as usize,
                Some(&rescorer),
            );
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            for (qi, v) in each.iter().enumerate() {
                let recall = if v.is_nan() {
                    serde_json::Value::Null
                } else {
                    serde_json::json!(v)
                };
                writeln!(
                    f,
                    "{}",
                    serde_json::json!({"ef": e, "query": qi, "recall_at_10": recall,
                                       "returned": res[qi].ids.len()})
                )?;
            }
        }
        println!(
            "{:>6}  {:>10.4}  {:>10.4}  {:>10}  {:>10.5}  [{:.4}, {:.4}]   {:.1} q/s{}{}{}",
            if r.exact {
                "exact".to_string()
            } else {
                e.to_string()
            },
            g.recall_at_1,
            g.recall_at_10,
            fixed_or_na(g.recall_at_100, 4),
            g.mean_relative_distance_error,
            g.recall_at_10_ci95.low,
            g.recall_at_10_ci95.high,
            n_q as f64 / elapsed,
            if g.short_lists > 0 {
                format!(
                    "  short_lists={} (fewer than {} results; empty slots are misses)",
                    g.short_lists, r.limit
                )
            } else {
                String::new()
            },
            if g.impossible_scores > 0 {
                format!(
                    "  IMPOSSIBLE_SCORES={} (non-neighbours reported better than the k-th truth)",
                    g.impossible_scores
                )
            } else {
                String::new()
            },
            if g.unknown_ids > 0 {
                format!(
                    "  UNKNOWN_IDS={} (ids that are not base rows, §4.3)",
                    g.unknown_ids
                )
            } else {
                String::new()
            },
        );
        points.push(RecallPoint {
            ef: if r.exact || e == 0 { None } else { Some(e) },
            exact: r.exact,
            recall_at_1: g.recall_at_1,
            recall_at_10: g.recall_at_10,
            recall_at_100: g.recall_at_100,
            recall_at_10_ci95_low: g.recall_at_10_ci95.low,
            recall_at_10_ci95_high: g.recall_at_10_ci95.high,
            mean_relative_distance_error: g.mean_relative_distance_error,
            // The count the recalls were averaged over, not the count
            // asked for: an engine answering 50 of 100 queries had its
            // recall averaged over 50 while the file said 100.
            queries: g.queries,
            short_lists: g.short_lists,
            impossible_scores: g.impossible_scores,
            unknown_ids: g.unknown_ids,
            smoke_qps: g.queries as f64 / elapsed,
            returned: g.returned,
            asked: g.asked,
            n_matching: g.n_matching,
        });
    }

    if let Some(path) = &r.json {
        let sweep = RecallSweep {
            label: r.label.clone(),
            collection: r.collection.clone(),
            metric: r.metric.clone(),
            limit: r.limit,
            epsilon: eps.value,
            epsilon_relative: eps.relative,
            epsilon_source: eps_source.as_str().to_string(),
            condition: condition.clone(),
            queries: n_q,
            ground_truth: ground_truth_name.clone(),
            // §4.3: the corpus this recall was measured against, so a
            // joined table cannot pair recall from one base file with
            // latency from another.
            base_checksum: format!("{:x}", gt.base_checksum),
            quantization_oversampling: r.quantization_oversampling,
            quantization_rescore: r.quantization_rescore,
            acorn: r.acorn,
            dataset_tests: r.dataset_tests.as_ref().map(|p| p.display().to_string()),
            conditioned_queries: tests
                .as_ref()
                .map(|t| t.iter().filter(|x| x.conditions.is_some()).count()),
            unconditioned_queries: tests
                .as_ref()
                .map(|t| t.iter().filter(|x| x.conditions.is_none()).count()),
            points,
        };
        write_json(path, &sweep)?;
        eprintln!("wrote {}", path.display());
    }
    println!();
    println!("§7.4: these q/s figures are a smoke-test rate from a batching client,");
    println!("not a W3/W4 latency measurement. Use bfb for load; this reports recall.");
    Ok(())
}

#[derive(clap::Args)]
struct DatasetTruthCheckRun {
    /// The extracted bundle: `vectors.npy`, `payloads.jsonl`, `tests.jsonl`.
    #[arg(long)]
    dataset_dir: PathBuf,
    /// Check the first N tests only.
    #[arg(long)]
    limit_queries: Option<usize>,
    #[arg(long, default_value = "cosine")]
    metric: String,
}

fn run_dataset_truth_check(a: DatasetTruthCheckRun) -> anyhow::Result<()> {
    let m = parse_metric(&a.metric)?;
    let (base, _) = datasets::npy_convert::read_npy(&a.dataset_dir.join("vectors.npy"))?;
    let payloads = dataset_tests::read_payloads(&a.dataset_dir.join("payloads.jsonl"))?;
    // §4.3: ids are row indices, so payload row i is point i's. A payload
    // file of another length pairs conditions with the wrong points.
    anyhow::ensure!(
        payloads.len() == base.n,
        "{} payloads for {} vectors: row i must be point i's payload (§4.3)",
        payloads.len(),
        base.n
    );
    let tests_path = a.dataset_dir.join("tests.jsonl");
    let recs = dataset_tests::read_tests(&tests_path, a.limit_queries)?;
    anyhow::ensure!(
        recs[0].query.len() == base.dim,
        "{}: queries are {}-dimensional and the corpus is {}",
        tests_path.display(),
        recs[0].query.len(),
        base.dim
    );
    let (eps, src) = differ::tolerance::default_epsilon(m, base.dim);
    eprintln!("tie tolerance: {} [{src:?}]", eps.describe());
    let mut base_pre = base.data;
    if m.normalises_at_ingest() {
        for row in base_pre.chunks_mut(base.dim) {
            row.copy_from_slice(&oracle::preprocess(m, row));
        }
    }
    let t = std::time::Instant::now();
    let c = dataset_tests::check_truth(m, &base_pre, base.n, base.dim, &payloads, &recs, &eps);
    println!(
        "{}: {} tests ({} conditioned): {} exact, {} equal under ties, {} mismatched; \
         max |shipped score - fp64 score| = {:.3e} ({:.1}s)",
        tests_path.display(),
        c.checked,
        c.conditioned,
        c.exact,
        c.equal_under_ties,
        c.mismatched,
        c.max_score_delta,
        t.elapsed().as_secs_f64()
    );
    for q in c.mismatches.iter().take(10) {
        println!(
            "  query {} (line {}): k-th {:.7}; shipped not ours {:?}; failing its condition {:?}; \
             ours not shipped {:?}",
            q.query, q.line, q.kth, q.extra, q.violating, q.missing
        );
    }
    anyhow::ensure!(
        c.mismatched == 0,
        "{} of {} shipped neighbour sets are not the filtered top-k",
        c.mismatched,
        c.checked
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_commands_share_their_flags_and_keep_their_own_limit() {
        let text = [
            "--corpus",
            "c.jsonl",
            "--queries",
            "q.txt",
            "--lowercase",
            "false",
            "--english-stemmer",
            "--k1",
            "0.9",
            "--b",
            "0.4",
        ];
        let parse = |cmd: &str, extra: &[&str]| {
            Cli::try_parse_from(["conformance", cmd].iter().chain(&text).chain(extra))
                .unwrap()
                .command
        };
        let Command::Bm25Truth(t) = parse("bm25-truth", &["--out", "o"]) else {
            panic!("parsed as another command")
        };
        assert_eq!(t.limit, 100);
        let want = text::TextParams {
            lowercase: false,
            english_stopwords: false,
            english_stemmer: true,
        };
        assert_eq!(t.text.params(), want);
        let s = t.text.settings(t.limit);
        assert_eq!((s.k1, s.b, s.limit), (0.9, 0.4, 100));
        let Command::TextRelevance(r) = parse("text-relevance", &[]) else {
            panic!("parsed as another command")
        };
        assert_eq!((r.limit, r.text.params()), (10, want));
        let Command::TextDiffer(d) = parse("text-differ", &[]) else {
            panic!("parsed as another command")
        };
        assert_eq!((d.limit, d.text.k1, d.text.b), (10, 0.9, 0.4));
    }

    #[test]
    fn an_unmeasured_recall_prints_as_not_applicable() {
        assert_eq!(fixed_or_na(f64::NAN, 4), "n/a");
        assert_eq!(fixed_or_na(0.98765, 4), "0.9877");
    }

    /// The harness reads a sweep from `--json`, never from stdout, so every
    /// violation counter the console prints has to survive serialisation.
    /// `unknown_ids` did not: it was printed beside `short_lists` and
    /// `impossible_scores` and then dropped on the way into `RecallPoint`, so
    /// a sweep whose engine returned ids that are not rows of the base file
    /// reached `recall.py` looking clean.
    #[test]
    fn the_sweep_json_carries_every_violation_counter_the_console_prints() {
        let pt = RecallPoint {
            ef: Some(128),
            exact: false,
            recall_at_1: 1.0,
            recall_at_10: 1.0,
            recall_at_100: 1.0,
            recall_at_10_ci95_low: 1.0,
            recall_at_10_ci95_high: 1.0,
            mean_relative_distance_error: 0.0,
            queries: 1,
            short_lists: 1,
            impossible_scores: 2,
            unknown_ids: 3,
            smoke_qps: 1.0,
            returned: 7,
            asked: 10,
            n_matching: Some(6),
        };
        let v = serde_json::to_value(&pt).unwrap();
        assert_eq!(v["short_lists"], 1);
        assert_eq!(v["impossible_scores"], 2);
        assert_eq!(v["unknown_ids"], 3);
        // W12 point 4, by the same argument the rest of this test makes: the
        // harness reads the file, so a figure that only reaches stdout is a
        // figure no reader of the join can act on.
        assert_eq!(v["returned"], 7);
        assert_eq!(v["asked"], 10);
        assert_eq!(v["n_matching"], 6);
    }

    /// `relevance` on the file path (`--base`, `--queries`, `--ground-truth`)
    /// with `extra` after it.
    fn parse_relevance(extra: &[&str]) -> Result<Cli, clap::Error> {
        let base = [
            "conformance",
            "relevance",
            "--base",
            "b",
            "--queries",
            "q",
            "--ground-truth",
            "g",
        ];
        Cli::try_parse_from(base.iter().chain(extra))
    }

    #[test]
    fn relevance_acorn_needs_a_filter() {
        // W12's join: the rows send ACORN, so the sweep has to be able to.
        let parse = parse_relevance;
        let Command::Relevance(r) = parse(&["--filter-values", "1,2", "--acorn"])
            .unwrap()
            .command
        else {
            panic!("parsed as another command")
        };
        assert!(r.acorn);
        let Command::Relevance(r) = parse(&["--filter-values", "1"]).unwrap().command else {
            panic!("parsed as another command")
        };
        assert!(!r.acorn);
        // An unfiltered search never takes ACORN, so asking for it there would
        // record a search the engine did not run.
        assert!(parse(&["--acorn"]).is_err());
    }

    #[test]
    fn relevance_dataset_tests_replaces_the_query_truth_and_filter_flags() {
        let parse =
            |extra: &[&str]| Cli::try_parse_from(["conformance", "relevance"].iter().chain(extra));
        let Command::Relevance(r) = parse(&["--dataset-tests", "t.jsonl", "--acorn"])
            .unwrap()
            .command
        else {
            panic!("parsed as another command")
        };
        // No --base: the loader takes the bundle's vectors.npy.
        assert!(r.acorn && r.base.is_none() && r.queries.is_none());
        assert_eq!(r.dataset_tests.as_deref(), Some(Path::new("t.jsonl")));
        assert!(parse(&["--dataset-tests", "t", "--base", "b.fbin"]).is_ok());
        // Each replaced flag is refused beside it, rather than one silently
        // winning over the other.
        for extra in [
            ["--queries", "q"],
            ["--ground-truth", "g"],
            ["--filter-values", "x"],
            ["--filter-field", "a"],
        ] {
            let args = [&["--dataset-tests", "t"][..], &extra[..]].concat();
            assert!(parse(&args).is_err(), "{extra:?}");
        }
        // And without it the file path's flags are still required.
        assert!(parse(&["--base", "b", "--queries", "q"]).is_err());
    }

    #[test]
    fn relevance_passes_quantization_params_through() {
        // W7's join: the sweep has to send what the row sent, and say so.
        let cli = parse_relevance(&[
            "--quantization-oversampling",
            "4",
            "--quantization-rescore",
            "true",
        ])
        .unwrap();
        let Command::Relevance(r) = cli.command else {
            panic!("parsed as another command")
        };
        let (quantization_oversampling, quantization_rescore) =
            (r.quantization_oversampling, r.quantization_rescore);
        assert_eq!(quantization_oversampling, Some(4.0));
        assert_eq!(quantization_rescore, Some(true));
        // Neither given: no quantization params are sent, and none recorded.
        let cli = parse_relevance(&[]).unwrap();
        let Command::Relevance(r) = cli.command else {
            panic!("parsed as another command")
        };
        let (quantization_oversampling, quantization_rescore) =
            (r.quantization_oversampling, r.quantization_rescore);
        assert_eq!(quantization_oversampling, None);
        assert_eq!(quantization_rescore, None);
        // Oversampling without rescore is refused rather than defaulted:
        // the request must state both, or the sweep's record names a search
        // the engine's default may or may not have run.
        assert!(parse_relevance(&["--quantization-oversampling", "4"]).is_err());
    }
}
