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

mod build;
mod collections;
mod commands;
mod common;
mod dataset_tests;
mod datasets;
mod differ;
mod engine;
#[cfg(test)]
mod fixtures;
mod hash;
mod metamorphic;
mod model;
mod oracle;
mod relevance;
mod report;
mod score;
mod text;
mod text_inputs;

use clap::{Parser, Subcommand};
use collections::{run_collection_info, run_drop_collections, run_scroll_check};
use commands::calibrate::{CalibrateRun, DumpRun, run_calibrate, run_dump_scores};
use commands::dataset_tests::{DatasetTruthCheckRun, run_dataset_truth_check};
use commands::datasets::{
    ConvertNpyRun, ConvertParquetRun, ConvertVecsRun, run_convert_npy, run_convert_parquet,
    run_convert_vecs, run_datasets,
};
use commands::differ::{DifferRun, run_differ};
use commands::oracle::{
    FilteredTruthRun, GtDiffRun, OracleRun, run_filtered_truth, run_gt_diff, run_oracle,
};
use commands::relevance::{RelevanceRun, run_relevance};
use commands::text::{Bm25TruthRun, TextRelevanceRun, run_bm25_truth, run_text_relevance};
use commands::text_differ::{TextDifferRun, run_text_differ};
use commands::text_fixtures::{
    StemVocabularyRun, TokenSampleRun, UnicodeTablesRun, run_stem_vocabulary, run_token_sample,
    run_unicode_tables,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "conformance",
    about = "strawmann conformance and relevance harness (spec §8)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check generated or replayed operation sequences against a state model.
    Model(model::Args),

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
    /// English stem from `qdrant-rust-stemmers` 1.3.0, one `word\tstem` per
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
        Command::Model(a) => model::run(a),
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
        let Command::TextDiffer(d) = parse("text-differ", &["--dataset", "scifact"]) else {
            panic!("parsed as another command")
        };
        assert_eq!((d.limit, d.text.k1, d.text.b), (10, 0.9, 0.4));
        // A text row is bound to its corpus by name, and nothing infers it.
        assert!(Cli::try_parse_from(["conformance", "text-differ"].iter().chain(&text)).is_err());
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
        assert_eq!(
            r.dataset_tests.as_deref(),
            Some(std::path::Path::new("t.jsonl"))
        );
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

    #[test]
    fn the_comparisons_default_to_two_engines_on_two_ports() {
        let req = ["--corpus", "c", "--queries", "q", "--dataset", "scifact"];
        let Command::TextDiffer(t) =
            Cli::try_parse_from(["conformance", "text-differ"].iter().chain(&req))
                .unwrap()
                .command
        else {
            panic!("parsed as another command")
        };
        let files = ["--base", "b", "--queries", "q", "--ground-truth", "g"];
        let Command::Differ(d) =
            Cli::try_parse_from(["conformance", "differ"].iter().chain(&files))
                .unwrap()
                .command
        else {
            panic!("parsed as another command")
        };
        assert_ne!(d.strawmann, d.qdrant);
        assert_eq!((&d.strawmann, &d.qdrant), (&t.strawmann, &t.qdrant));
    }

    #[test]
    fn metric_and_max_tier_are_closed_sets_checked_by_the_parser() {
        let differ = |extra: &[&str]| {
            let files = ["--base", "b", "--queries", "q", "--ground-truth", "g"];
            Cli::try_parse_from(["conformance", "differ"].iter().chain(&files).chain(extra))
        };
        let Command::Differ(d) = differ(&[]).unwrap().command else {
            panic!("parsed as another command")
        };
        // No --metric: the ground truth's. T4 unless told otherwise.
        assert_eq!((d.metric, d.max_tier), (None, differ::MaxTier::T4));
        let Command::Differ(d) = differ(&["--metric", "l2", "--max-tier", "T2"])
            .unwrap()
            .command
        else {
            panic!("parsed as another command")
        };
        assert_eq!(d.metric, Some(oracle::Metric::Euclid));
        assert!(d.max_tier < differ::MaxTier::T3);
        // Unknown names used to run every tier but T4, silently.
        for bad in [
            ["--max-tier", "T9"],
            ["--max-tier", "t1"],
            ["--metric", "hamming"],
        ] {
            assert!(differ(&bad).is_err(), "{bad:?}");
        }
        // The descriptor reads the same table.
        assert_eq!(
            oracle::Metric::parse("euclidean"),
            Some(oracle::Metric::Euclid)
        );
        assert_eq!(oracle::Metric::parse("l1"), Some(oracle::Metric::Manhattan));
        assert_eq!(oracle::Metric::parse("Euclid"), None);
    }

    #[test]
    fn a_command_with_no_truth_or_descriptor_requires_metric() {
        let parse = |args: &[&str]| Cli::try_parse_from(["conformance"].iter().chain(args));
        let without = [
            &["dump-scores", "--base", "b", "--queries", "q", "--out", "o"][..],
            &["calibrate", "--dim", "8", "--out", "o"],
            &["dataset-truth-check", "--dataset-dir", "d"],
            &[
                "filtered-truth",
                "--collection",
                "c",
                "--values",
                "x",
                "--base",
                "b",
                "--queries",
                "q",
                "--out",
                "o",
            ],
        ];
        for args in without {
            let e = parse(args)
                .err()
                .expect("parsed without --metric")
                .to_string();
            assert!(e.contains("--metric"), "{args:?}: {e}");
            let with: Vec<&str> = args.iter().copied().chain(["--metric", "dot"]).collect();
            assert!(parse(&with).is_ok(), "{with:?}");
        }
        // `oracle` may take it from `--dataset`'s descriptor instead, at run time.
        let Command::Oracle(o) = parse(&["oracle", "--base", "b", "--queries", "q", "--out", "o"])
            .unwrap()
            .command
        else {
            panic!("parsed as another command")
        };
        assert_eq!(o.metric, None);
    }
}
