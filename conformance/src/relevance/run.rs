//! `relevance`: §8.6 / W10's harness side, recall on one engine over an
//! `ef` sweep.

use crate::common::{parse_metric, read_vectors, write_json};
use crate::engine::{self, Filters, SearchOpts};
use crate::{dataset_tests, datasets, differ, oracle, relevance};
use std::path::{Path, PathBuf};

/// §8.6 / W10's harness side — recall on one engine over an `ef` sweep.
#[derive(clap::Args)]
pub struct RelevanceRun {
    #[arg(long, default_value = "http://localhost:6334")]
    pub engine: String,
    #[arg(long, default_value = "strawmann")]
    pub label: String,
    /// The corpus (`fbin`, `fvecs` or `npy`). Under `--dataset-tests` it
    /// defaults to the `vectors.npy` beside the tests file.
    #[arg(long, required_unless_present = "dataset_tests")]
    pub base: Option<PathBuf>,
    #[arg(long, required_unless_present = "dataset_tests")]
    pub queries: Option<PathBuf>,
    #[arg(long, required_unless_present = "dataset_tests")]
    pub ground_truth: Option<PathBuf>,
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
    pub dataset_tests: Option<PathBuf>,
    #[arg(long, default_value = "euclid")]
    pub metric: String,
    #[arg(long, default_value_t = 10)]
    pub limit: u64,
    /// `ef` values to sweep. `0` means "let the server choose".
    #[arg(long, num_args = 1.., default_values_t = [32u64, 64, 128, 256, 512])]
    pub ef: Vec<u64>,
    /// Cap base vectors, for a smaller run.
    #[arg(long)]
    pub limit_base: Option<usize>,
    /// Cap query count.
    #[arg(long)]
    pub limit_queries: Option<usize>,
    /// Skip create+upload; the collection is already loaded.
    #[arg(long, default_value_t = false)]
    pub skip_upload: bool,
    #[arg(long, default_value = "relevance")]
    pub collection: String,
    /// ε for §8.6's tie-aware recall.
    ///
    /// Defaults to the calibrated value for this `(metric, dim)` from
    /// `docs/tolerance.md` when one exists, else the §8.4 floor — the same
    /// rule `differ` uses. It defaulted to `1e-5`, ~24× the calibrated
    /// cosine/1536 ε, so the tie clause accepted returned points far
    /// outside any measured kernel noise as "correct".
    #[arg(long)]
    pub epsilon: Option<f64>,
    /// Control run: `exact: true`, bypassing the graph. Recall below 1.0
    /// here is a harness or tie problem, never an index one.
    #[arg(long, default_value_t = false)]
    pub exact: bool,
    /// §6.5 `m`, sent at collection creation.
    #[arg(long)]
    pub hnsw_m: Option<u64>,
    /// §6.5 `ef_construct`, sent at collection creation.
    #[arg(long)]
    pub hnsw_ef_construct: Option<u64>,
    /// `quantization.oversampling` on every query, as bfb's
    /// `--quantization-oversampling` sends it. W7 searches at 4 with
    /// rescore; a sweep of its collection that sent neither measured a
    /// different search, and the harness used to join it anyway.
    /// Requires `--quantization-rescore`, so the request states both.
    #[arg(long, requires = "quantization_rescore")]
    pub quantization_oversampling: Option<f64>,
    /// `quantization.rescore` on every query (bfb's `--quantization-rescore`).
    #[arg(long)]
    pub quantization_rescore: Option<bool>,
    /// Write the sweep as JSON, for the harness to join onto W10's
    /// latency rows.
    ///
    /// §4.1 splits the two measurements deliberately: bfb reports
    /// latency, this reports recall, and they meet on `ef`. Printing a
    /// table and nothing else made that join a human transcription step,
    /// which is how a qps number ends up published without the recall it
    /// was measured at, the thing §7.4 forbids.
    #[arg(long)]
    pub json: Option<PathBuf>,
    /// One JSON line per ef and query: `{"ef", "query", "recall_at_10",
    /// "returned"}`. For finding which queries an engine answers worst;
    /// nothing reads it back.
    #[arg(long)]
    pub per_query: Option<PathBuf>,
    /// The payload field a filtered sweep conditions on (bfb's first keyword
    /// field is `a`). Only read when `--filter-values` is given.
    #[arg(long, default_value = "a")]
    pub filter_field: String,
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
    pub filter_values: Vec<String>,
    /// W12: `params.acorn.enable` on every filtered query, as bfb's `--acorn`
    /// sends it with Qdrant's default `max_selectivity`.
    ///
    /// The W12 rows search with ACORN and the sweep searched without it, so
    /// laion 1007 published the recall of one search (Qdrant 0.09 at `ef` 32)
    /// beside the throughput of another (0.96 with ACORN). ACORN is a filtered
    /// path, so it needs `--filter-values` or `--dataset-tests`; under the
    /// latter only the conditioned queries carry it.
    #[arg(long, default_value_t = false, requires = "filtered")]
    pub acorn: bool,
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
pub async fn run_relevance(r: RelevanceRun) -> anyhow::Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
