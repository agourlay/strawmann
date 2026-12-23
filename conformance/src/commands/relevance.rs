//! `relevance`: §8.6 / W10's harness side, recall on one engine over an
//! `ef` sweep.

use crate::common::{read_vectors, resolve_metric, write_json};
use crate::engine::{self, Filters, SearchOpts};
use crate::{dataset_tests, datasets, oracle, relevance};
use anyhow::Context;
use std::path::{Path, PathBuf};

/// §8.6 / W10's harness side: recall on one engine over an `ef` sweep.
#[derive(clap::Args)]
pub struct RelevanceRun {
    #[arg(long, default_value = "http://localhost:6334")]
    pub engine: String,
    /// What to call the engine; strawmANN and Qdrant both serve on 6334, so
    /// nothing is assumed.
    #[arg(long, default_value = "engine")]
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
    /// The ground truth's metric when absent; when given, it must agree.
    /// Required with `--dataset-tests`, whose `tests.jsonl` names none.
    #[arg(long, value_enum)]
    pub metric: Option<oracle::Metric>,
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..))]
    pub limit: u64,
    /// `ef` values to sweep. `0` means "let the server choose".
    #[arg(long, num_args = 1.., default_values_t = [32u64, 64, 128, 256, 512])]
    pub ef: Vec<u64>,
    /// Cap base vectors, for a smaller run.
    #[arg(long)]
    pub limit_base: Option<usize>,
    /// Cap query count.
    #[arg(long, value_parser = at_least_one)]
    pub limit_queries: Option<usize>,
    /// Skip create+upload; the collection is already loaded.
    #[arg(long, default_value_t = false)]
    pub skip_upload: bool,
    #[arg(long, default_value = "relevance")]
    pub collection: String,
    /// ε for §8.6's tie-aware recall.
    ///
    /// Defaults to the calibrated value for this `(metric, dim)` from
    /// `docs/tolerance.md` when one exists, else the §8.4 floor, the same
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
    #[arg(long, conflicts_with = "skip_upload")]
    pub hnsw_m: Option<u64>,
    /// §6.5 `ef_construct`, sent at collection creation.
    #[arg(long, conflicts_with = "skip_upload")]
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

/// A count of at least 1: `clap`'s ranges do not cover `usize`.
fn at_least_one(s: &str) -> Result<usize, String> {
    match s.parse() {
        Ok(0) => Err("0 measures nothing".to_string()),
        Ok(n) => Ok(n),
        Err(e) => Err(e.to_string()),
    }
}

impl RelevanceRun {
    /// The quantization params every query sends, `None` when the sweep
    /// sends none at all.
    fn quant(&self) -> Option<engine::QuantSearch> {
        self.quantization_rescore
            .map(|rescore| engine::QuantSearch::Quantized { rescore })
    }

    /// The condition this sweep searches under, `None` when it sends none.
    fn condition(&self) -> Option<String> {
        if self.filter_values.is_empty() {
            return None;
        }
        Some(oracle::condition_in(
            &self.filter_field,
            &self.filter_values,
        ))
    }

    /// The `ef` values to sweep. `--exact` never reads one, so it is one scan
    /// and one point, not the same scan once per default.
    fn sweep_ef(&self) -> &[u64] {
        if self.exact { &[0] } else { &self.ef }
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
    /// Answers that name a point twice, or whose ids and scores do not pair
    /// up: `Geometric::invalid` refuses them, so the file says it too.
    malformed_lists: usize,
    /// Returned points that an exhaustive truth does not list: the condition
    /// excludes them (`Geometric::excess`).
    excess: usize,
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

impl RecallPoint {
    fn new(ef: Option<u64>, exact: bool, g: &relevance::Geometric, elapsed: f64) -> Self {
        RecallPoint {
            ef: ef.filter(|_| !exact),
            exact,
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
            malformed_lists: g.malformed_lists,
            excess: g.excess,
            smoke_qps: g.queries as f64 / elapsed,
            returned: g.returned,
            asked: g.asked,
            n_matching: g.n_matching,
        }
    }
}

#[derive(serde::Serialize)]
struct RecallSweep {
    label: String,
    collection: String,
    metric: String,
    limit: u64,
    epsilon: f64,
    epsilon_relative: bool,
    /// "flag", "calibrated" or "floor": where ε came from.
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

/// A sweep line's recall@1, @10, @100, MRDE and recall@10 CI, each `n/a`
/// when it was not measured: recall@1 and @10 printed `NaN` for a sweep with
/// no query carrying a truth, where recall@100 already said `n/a`.
fn recall_cells(recall: [f64; 3], mrde: f64, ci: (f64, f64)) -> String {
    format!(
        "{:>10}  {:>10}  {:>10}  {:>10}  [{}, {}]",
        fixed_or_na(recall[0], 4),
        fixed_or_na(recall[1], 4),
        fixed_or_na(recall[2], 4),
        fixed_or_na(mrde, 5),
        fixed_or_na(ci.0, 4),
        fixed_or_na(ci.1, 4),
    )
}

/// One `ef` of the sweep as printed: the recalls, the smoke rate and a note
/// for each kind of defect that occurred.
fn sweep_line(row: &str, g: &relevance::Geometric, limit: u64, qps: f64) -> String {
    let fewer = format!("fewer than {limit} results; empty slots are misses");
    let notes = [
        ("short_lists", g.short_lists, fewer.as_str()),
        (
            "IMPOSSIBLE_SCORES",
            g.impossible_scores,
            "non-neighbours reported better than the k-th truth",
        ),
        (
            "UNKNOWN_IDS",
            g.unknown_ids,
            "ids that are not base rows, §4.3",
        ),
        (
            "MALFORMED_LISTS",
            g.malformed_lists,
            "a repeated id, or ids and scores that do not pair up",
        ),
        (
            "EXCESS",
            g.excess,
            "points the condition excludes, by an exhaustive truth",
        ),
    ];
    let notes = notes.iter().filter(|(_, n, _)| *n > 0);
    let notes: String = notes
        .map(|(name, n, meaning)| format!("  {name}={n} ({meaning})"))
        .collect();
    let recalls = recall_cells(
        [g.recall_at_1, g.recall_at_10, g.recall_at_100],
        g.mean_relative_distance_error,
        (g.recall_at_10_ci95.low, g.recall_at_10_ci95.high),
    );
    format!("{row:>6}  {recalls}   {qps:.1} q/s{notes}")
}

/// The `--queries` / `--ground-truth` path: an oracle truth and the query file
/// it was computed from, checked against each other and against the sweep's
/// condition. Returns the truth, the (capped) queries and the condition.
fn load_file_truth(
    r: &RelevanceRun,
    gt_path: &Path,
    q_path: &Path,
    b: &datasets::Vectors,
) -> anyhow::Result<(oracle::GroundTruth, datasets::Vectors, Option<String>)> {
    let gt = oracle::load(gt_path)?;
    let m = resolve_metric(r.metric, gt.metric)
        .map_err(|e| anyhow::anyhow!("{e} ({})", gt_path.display()))?;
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
        Some(cap) if cap < q_full.n => q_full.prefix(cap),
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
    let base_path = match (&r.base, &r.dataset_tests) {
        (Some(b), _) => b.clone(),
        (None, Some(t)) => t.with_file_name("vectors.npy"),
        (None, None) => anyhow::bail!("--base is required without --dataset-tests"),
    };
    let b = read_vectors(&base_path, r.limit_base)?;
    let (gt, q, condition, ground_truth_name, tests) = match &r.dataset_tests {
        Some(path) => {
            let m = r.metric.ok_or_else(|| {
                anyhow::anyhow!("--metric is required with --dataset-tests: tests.jsonl names none")
            })?;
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
            let (gt, q, condition) = load_file_truth(&r, gt_path, q_path, &b)?;
            (gt, q, condition, gt_path.display().to_string(), None)
        }
    };
    // Either branch settled it against the truth.
    let m = gt.metric;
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
            r.collection,
            b.n,
            b.dim,
            m.as_str()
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
    let (eps, eps_source) = crate::score::tolerance::resolve_epsilon(m, b.dim, r.epsilon);
    eprintln!("tie tolerance: {}", eps_source.line(&eps));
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
    for (ei, &e) in r.sweep_ef().iter().enumerate() {
        let hnsw_ef = if e == 0 { None } else { Some(e) };
        let t = std::time::Instant::now();
        // A per-query list wins over one shared filter. A quantized sweep
        // has neither: `validate_condition` refused one with a condition.
        let quant = r.quant();
        let filters = match (per_query.as_deref(), filter.as_ref()) {
            (Some(each), _) => Some(Filters::Each(each)),
            (None, one) => one.map(Filters::One),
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
            let each = relevance::recall_at_10_per_query(
                &gt,
                &res,
                &eps,
                r.limit as usize,
                Some(&rescorer),
            );
            let returned: Vec<usize> = res.iter().map(|x| x.ids.len()).collect();
            // The first `ef` starts the file: appending from the first line
            // mixed this run's lines with every earlier run's.
            write_per_query(path, ei == 0, e, &each, &returned)?;
        }
        let row = if r.exact {
            "exact".to_string()
        } else {
            e.to_string()
        };
        println!("{}", sweep_line(&row, &g, r.limit, n_q as f64 / elapsed));
        points.push(RecallPoint::new(hnsw_ef, r.exact, &g, elapsed));
    }

    if let Some(path) = &r.json {
        let sweep = RecallSweep {
            label: r.label.clone(),
            collection: r.collection.clone(),
            metric: m.as_str().to_string(),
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

/// `--per-query`'s lines for one `ef`, after the file's earlier lines unless
/// `fresh`.
fn write_per_query(
    path: &Path,
    fresh: bool,
    ef: u64,
    each: &[f64],
    returned: &[usize],
) -> anyhow::Result<()> {
    use std::io::Write as _;
    crate::common::create_parent(path)?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(!fresh)
        .truncate(fresh)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    for (qi, (v, n)) in each.iter().zip(returned).enumerate() {
        let recall = if v.is_nan() {
            serde_json::Value::Null
        } else {
            serde_json::json!(v)
        };
        writeln!(
            f,
            "{}",
            serde_json::json!({"ef": ef, "query": qi, "recall_at_10": recall, "returned": n})
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(extra: &[&str]) -> Result<RelevanceRun, clap::Error> {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            run: RelevanceRun,
        }
        let argv = ["t", "--base", "b", "--queries", "q", "--ground-truth", "g"];
        <Cli as clap::Parser>::try_parse_from(argv.iter().chain(extra)).map(|c| c.run)
    }

    fn run(extra: &[&str]) -> RelevanceRun {
        parse(extra).unwrap()
    }

    #[test]
    fn a_flag_that_would_do_nothing_is_refused() {
        for flag in ["--hnsw-m", "--hnsw-ef-construct"] {
            assert!(parse(&[flag, "32"]).is_ok());
            assert!(parse(&[flag, "32", "--skip-upload"]).is_err(), "{flag}");
        }
        assert!(parse(&["--limit", "0"]).is_err());
        assert!(parse(&["--limit-queries", "0"]).is_err());
        assert_eq!(run(&["--limit-queries", "5"]).limit_queries, Some(5));
    }

    #[test]
    fn an_exact_control_is_one_scan() {
        assert_eq!(run(&[]).sweep_ef(), [32, 64, 128, 256, 512]);
        assert_eq!(run(&["--exact"]).sweep_ef(), [0]);
    }

    #[test]
    fn a_sweep_and_its_truth_spell_a_condition_alike() {
        let r = run(&["--filter-field", "k", "--filter-values", "b,a"]);
        assert_eq!(r.condition().as_deref(), Some("k in {a,b}"));
        let swapped = ["a".to_string(), "b".to_string()];
        assert_eq!(r.condition(), Some(oracle::condition_in("k", &swapped)));
    }

    #[test]
    fn a_sweep_line_notes_only_the_defects_that_occurred() {
        let mut g = relevance::Geometric {
            recall_at_1: 1.0,
            recall_at_10: 0.95,
            recall_at_100: f64::NAN,
            mean_relative_distance_error: 0.001,
            ..Default::default()
        };
        g.recall_at_10_ci95.low = 0.9;
        g.recall_at_10_ci95.high = 1.0;
        let clean =
            "    64      1.0000      0.9500         n/a     0.00100  [0.9000, 1.0000]   12.5 q/s";
        assert_eq!(sweep_line("64", &g, 10, 12.5), clean);
        g.short_lists = 2;
        g.excess = 3;
        let noted = format!(
            "{clean}  short_lists=2 (fewer than 10 results; empty slots are misses)  \
             EXCESS=3 (points the condition excludes, by an exhaustive truth)"
        );
        assert_eq!(sweep_line("64", &g, 10, 12.5), noted);
        (g.impossible_scores, g.unknown_ids, g.malformed_lists) = (1, 1, 1);
        let all = sweep_line("64", &g, 10, 12.5);
        let names = [
            "short_lists",
            "IMPOSSIBLE_SCORES",
            "UNKNOWN_IDS",
            "MALFORMED_LISTS",
            "EXCESS",
        ];
        let at: Vec<_> = names.iter().map(|n| all.find(n).unwrap()).collect();
        assert!(at.is_sorted(), "{all}");
    }

    #[test]
    fn an_unmeasured_recall_prints_as_not_applicable() {
        assert_eq!(fixed_or_na(f64::NAN, 4), "n/a");
        assert_eq!(fixed_or_na(0.98765, 4), "0.9877");
    }

    #[test]
    fn a_sweep_line_says_n_a_for_every_recall_it_did_not_measure() {
        let nan = f64::NAN;
        let line = recall_cells([nan, nan, nan], nan, (nan, nan));
        assert!(!line.contains("NaN"), "{line}");
        assert_eq!(line.matches("n/a").count(), 6, "{line}");
        let line = recall_cells([1.0, 0.95, nan], 0.001, (0.9, 1.0));
        assert_eq!(
            line,
            "    1.0000      0.9500         n/a     0.00100  [0.9000, 1.0000]"
        );
    }

    #[test]
    fn a_per_query_file_holds_one_run_not_every_run() {
        let dir = std::env::temp_dir().join(format!("per-query-{}", std::process::id()));
        let path = dir.join("pq.jsonl");
        let lines = || std::fs::read_to_string(&path).unwrap().lines().count();
        for _run in 0..2 {
            write_per_query(&path, true, 64, &[1.0, f64::NAN], &[10, 10]).unwrap();
            write_per_query(&path, false, 128, &[1.0, 0.5], &[10, 10]).unwrap();
            assert_eq!(lines(), 4);
        }
        let first = std::fs::read_to_string(&path).unwrap();
        assert!(first.starts_with(r#"{"ef":64,"query":0,"#), "{first}");
        assert!(first.contains(r#""recall_at_10":null"#), "{first}");
        std::fs::remove_dir_all(dir).unwrap();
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
            malformed_lists: 4,
            excess: 5,
            smoke_qps: 1.0,
            returned: 7,
            asked: 10,
            n_matching: Some(6),
        };
        let v = serde_json::to_value(&pt).unwrap();
        assert_eq!(v["short_lists"], 1);
        assert_eq!(v["impossible_scores"], 2);
        assert_eq!(v["unknown_ids"], 3);
        assert_eq!(v["malformed_lists"], 4);
        assert_eq!(v["excess"], 5);
        // W12 point 4, by the same argument the rest of this test makes: the
        // harness reads the file, so a figure that only reaches stdout is a
        // figure no reader of the join can act on.
        assert_eq!(v["returned"], 7);
        assert_eq!(v["asked"], 10);
        assert_eq!(v["n_matching"], 6);
    }
}
