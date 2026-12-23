//! `differ`: §8.5's tiers, both engines through the same operations.

use crate::common::{dataset_name, read_vectors, resolve_metric, write_json};
use crate::differ::MaxTier;
use crate::engine::{self, QuantSearch, SearchOpts};
use crate::report::{connect_both, differ_row_json, differ_verdict_lines, query_first, report};
use crate::{differ, metamorphic, oracle, relevance};
use std::path::PathBuf;

/// `differ`'s arguments.
///
/// A `clap::Args` struct rather than eleven fields on the variant feeding
/// eleven positional parameters. The arm destructured the variant and rebuilt
/// the same values in the same order as `&strawmann, &qdrant, &base,
/// &queries, &ground_truth, ...`: five `&Path`s and three `&str`s among them,
/// any adjacent pair of which could be swapped without the compiler noticing.
#[derive(clap::Args)]
pub struct DifferRun {
    /// strawmANN's port in a comparison, `fullrun.STRAWMANN_CONF_PORT`, beside
    /// Qdrant's default: both on 6334 diffed one engine against itself.
    #[arg(long, default_value = "http://localhost:6344")]
    pub strawmann: String,
    /// Qdrant's **gRPC** port, not its REST one.
    ///
    /// Defaulted to 6333 (the REST port), which cannot answer a
    /// `qdrant-client` call: the run reaches "[qdrant] recreating
    /// collection" and dies with `h2 protocol error`, which reads like a
    /// transport fault rather than a port number. Qdrant serves REST on
    /// 6333 and gRPC on 6334, and this binary only ever speaks gRPC.
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant: String,
    #[arg(long)]
    pub base: PathBuf,
    #[arg(long)]
    pub queries: PathBuf,
    #[arg(long)]
    pub ground_truth: PathBuf,
    /// The ground truth's metric when absent; when given, it must agree.
    #[arg(long, value_enum)]
    pub metric: Option<oracle::Metric>,
    /// §4.3: the corpus this row is about, by name.
    ///
    /// Defaulted empty and inferred from the base file's stem, which is
    /// what this always did, and which is right only when the fbin
    /// happens to be named after its dataset. `sift1m.fbin` is; `base.fbin`
    /// is not, and `dbpedia-openai-1m` and `dbpedia-openai-100K-1536-angular`
    /// both convert to that name, so both rows called themselves "base".
    #[arg(long, default_value = "")]
    pub dataset: String,
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// §8.5's tiers are cumulative; this is the highest to attempt.
    #[arg(long, value_enum, default_value_t = MaxTier::T4)]
    pub max_tier: MaxTier,
    /// ε from a `calibrate` run (§8.4). Without it the differ falls back to
    /// the derived floor, which is tighter than the physical noise at high
    /// dimension and reports a divergence the hardware guarantees. The value
    /// keeps the metric's tolerance kind: relative for dot, euclid and
    /// manhattan, absolute for cosine (`tolerance_kind`).
    #[arg(long)]
    pub epsilon: Option<f64>,
    /// Write the conformance row as JSON, for `results.py` to record.
    ///
    /// §8's gate is "no performance number is publishable unless the same
    /// build, on the same data, has a green conformance row", and the sink
    /// enforces it by refusing rows whose hash it has never seen. The row
    /// was built here and printed, so the hash existed only on a terminal
    /// and the gate could never actually be satisfied.
    #[arg(long)]
    pub json: Option<PathBuf>,
}

/// §8.5: drive both engines through identical operation sequences.
#[tokio::main(flavor = "multi_thread")]
pub async fn run_differ(a: DifferRun) -> anyhow::Result<()> {
    // Destructured with the names the body already uses, so the body is
    // untouched: the point of the struct is that the *call* cannot transpose
    // two of eleven arguments, not that this function reads differently.
    let DifferRun {
        strawmann: strawmann_url,
        qdrant: qdrant_url,
        base: base_path,
        queries: query_path,
        ground_truth: gt_path,
        metric,
        dataset,
        limit,
        max_tier,
        epsilon: epsilon_override,
        json: json_out,
    } = a;
    let (strawmann_url, qdrant_url) = (strawmann_url.as_str(), qdrant_url.as_str());
    let (base_path, query_path, gt_path) =
        (base_path.as_path(), query_path.as_path(), gt_path.as_path());
    let dataset = dataset.as_str();
    let json_out = json_out.as_deref();
    check_limit(limit, max_tier)?;
    let base = read_vectors(base_path, None)?;
    let queries = read_vectors(query_path, None)?;
    let gt = oracle::load(gt_path)?;
    check_truth_depth(&gt, limit)?;
    let m = resolve_metric(metric, gt.metric)?;

    // §4.3: a stale ground truth is caught here, before it can quietly
    // produce meaningless recall.
    gt.check_inputs(&base.data, &queries.data, m)?;
    if let Some(w) = few_queries_warning(queries.n, max_tier) {
        eprintln!("{w}");
    }

    let engines = connect_both(strawmann_url, qdrant_url).await?;

    // §8.4: ε is derived, not chosen. The calibrated cell from
    // `docs/tolerance.md` when there is one for this (metric, dim); else the
    // floor from the expected summation error, and the run says so rather
    // than a round number being invented.
    let (eps, eps_source) = crate::score::tolerance::resolve_epsilon(m, base.dim, epsilon_override);
    eprintln!("{}", eps_source.line(&eps));
    let mut scratch = super::scratch::Scratch::new(&engines);
    let result = run_tiers(
        &mut scratch,
        Inputs {
            base: &base,
            queries: &queries,
            gt: &gt,
            m,
            limit,
            max_tier,
            eps: &eps,
        },
    )
    .await;
    scratch.cleanup().await;
    let tiers = result?;

    // The build identity §8 binds the row to. These default to "unknown", and
    // for a long time nothing set them, so the gate bound the dataset, the
    // checksums and the outcomes, but not the build under test, which is the
    // one thing "the same build, on the same data" names first. `fullrun.py`
    // sets all three; a run that does not is warned about rather than left to
    // produce a confidently anonymous row.
    let build = crate::build::BuildIdentity::from_env();
    if let Some(w) = build.warning() {
        eprintln!("{w}");
    }
    let crate::build::BuildIdentity {
        qdrant_version,
        strawmann_commit,
        isa_build,
    } = build;

    let row = differ::ConformanceRow {
        // The name, not the path: the hash is an identity that has to survive
        // being computed on another machine.
        dataset: dataset_name(dataset, base_path),
        metric: m,
        dim: base.dim,
        qdrant_version,
        strawmann_commit,
        isa_build,
        tiers,
        base_checksum: gt.base_checksum,
        query_checksum: gt.query_checksum,
        epsilon: eps.value,
        epsilon_relative: eps.relative,
        limit,
    };

    if let Some(path) = json_out {
        let out = differ_row_json(&row, eps_source, base_path);
        write_json(path, &out)?;
        eprintln!("wrote {}", path.display());
    }

    for line in differ_verdict_lines(&row) {
        println!("{line}");
    }
    Ok(())
}

/// `--limit` against what the tiers read: T3 and T4 compare recall@10, which a
/// shorter list cannot give. Said before the upload: it used to surface after
/// it, as a T3 whose recalls "do not overlap" and a T4 that ended the run.
fn check_limit(limit: usize, max_tier: MaxTier) -> anyhow::Result<()> {
    anyhow::ensure!(limit > 0, "--limit 0 compares nothing");
    anyhow::ensure!(
        limit >= 10 || max_tier < MaxTier::T3,
        "--limit {limit} cannot measure recall@10, which T3 and T4 compare; \
         use --limit 10 or more, or --max-tier T2"
    );
    Ok(())
}

/// Said before the upload: over this few queries T3 is advisory, so the run
/// cannot license a comparison however it comes out. Not refused: a short query
/// file is how a development run stays quick.
fn few_queries_warning(queries: usize, max_tier: MaxTier) -> Option<String> {
    let min = differ::T3_MIN_QUERIES;
    (max_tier >= MaxTier::T3 && queries < min).then(|| {
        format!(
            "WARNING: {queries} queries, and T3 needs {min} to license a comparison; \
             it will be advisory in this run"
        )
    })
}

/// Green does not say that the graph covers the corpus: an optimizer that has
/// not started yet is green too, and T3 would then measure a scan.
fn unindexed_warning(indexed: Option<u64>, points: usize) -> Option<String> {
    let indexed = indexed.unwrap_or(0);
    (indexed < points as u64).then(|| {
        format!(
            "WARNING: {indexed} of {points} vectors are indexed after load; T3 reads the rest \
             by a scan, whose recall is not the graph's"
        )
    })
}

/// The truth must reach as deep as the lists T1 judges: past its last rank the
/// oracle has no verdict, and T1 accepted any score there.
fn check_truth_depth(gt: &oracle::GroundTruth, limit: usize) -> anyhow::Result<()> {
    let need = limit.min(gt.n_base);
    anyhow::ensure!(
        gt.k >= need,
        "the ground truth holds {} neighbours per query and --limit {limit} compares {need}; \
         rebuild it with `oracle --k {need}`, or lower --limit",
        gt.k
    );
    Ok(())
}

/// §8.6's dominance over a rescored sweep, `(oversampling, evaluation)`. An
/// answer that cannot be scored (a repeated id, an impossible score) violates
/// it by name rather than ending the run with every tier before it unwritten.
fn rescore_dominance(sweep: &[(f64, relevance::Geometric)]) -> metamorphic::PropertyResult {
    let curve: Vec<(f64, f64)> = sweep.iter().map(|(ov, g)| (*ov, g.recall_at_10)).collect();
    let mut p = metamorphic::quantization_dominance(&curve);
    if let Some((ov, g)) = sweep.iter().find(|(_, g)| g.invalid()) {
        p.held = false;
        p.detail = format!("invalid rescore at {ov}x: {}", g.describe());
    }
    p
}

struct Inputs<'a> {
    base: &'a crate::datasets::Vectors,
    queries: &'a crate::datasets::Vectors,
    gt: &'a oracle::GroundTruth,
    m: oracle::Metric,
    limit: usize,
    max_tier: MaxTier,
    eps: &'a crate::score::tolerance::Epsilon,
}

async fn run_tiers(
    scratch: &mut super::scratch::Scratch<'_>,
    inputs: Inputs<'_>,
) -> anyhow::Result<Vec<differ::TierResult>> {
    let Inputs {
        base,
        queries,
        gt,
        m,
        limit,
        max_tier,
        eps,
    } = inputs;
    let engines = scratch.engines;
    let collection = super::scratch::run_name();
    let collection = collection.as_str();
    for e in engines {
        eprintln!("[{}] creating {collection}", e.label);
        eprintln!("[{}] upserting {} points", e.label, base.n);
        let spec = engine::CollectionSpec::new(base.dim as u64, m, base.n as u64);
        scratch.load(e, collection, base, spec, None, 600).await?;
        // The pin, read back. T3 compares recall at a nominal `ef`, and an
        // engine searching several graphs at that `ef` reports a higher one
        // without being more accurate -- which is how the
        // dbpedia-openai-1m run failed T3 and lost its comparative licence.
        // Said, not asserted. An empty appendable is a segment and not a
        // graph, so the populated count decides where telemetry gives one.
        match e.segments_count(collection).await {
            Ok(1) => {}
            Ok(n) => match e.populated_segments(collection).await {
                Some(p) if p <= 1 => {}
                Some(p) => eprintln!(
                    "[{}] WARNING: {} segments after load, {} of them populated, not 1; \
                     T3 compares recall at a nominal ef and more graphs raise it \
                     without more accuracy.",
                    e.label, n, p
                ),
                None => eprintln!(
                    "[{}] WARNING: {} segments after load, not 1; T3 compares recall \
                     at a nominal ef and more graphs raise it without more accuracy. \
                     One may be an empty appendable, so this is an upper bound.",
                    e.label, n
                ),
            },
            Err(err) => eprintln!("[{}] could not read segment count back: {err}", e.label),
        }
        match e.collection_config(collection).await {
            Ok(c) => {
                if let Some(w) = unindexed_warning(c["indexed_vectors_count"].as_u64(), base.n) {
                    eprintln!("[{}] {w}", e.label);
                }
            }
            Err(err) => eprintln!("[{}] could not read the config back: {err}", e.label),
        }
    }

    let mut tiers: Vec<differ::TierResult> = Vec::new();

    // --- T0: wire conformance ---
    {
        let a = engines[0]
            .wire_probes(collection, &queries.data[..queries.dim], limit as u64)
            .await?;
        let b = engines[1]
            .wire_probes(collection, &queries.data[..queries.dim], limit as u64)
            .await?;
        report(&mut tiers, differ::compare_probes(&a, &b));
    }

    // --- T1: exact-search value equality ---
    // §8.5: "**This is the tier that licenses the performance claim.**"
    // Only when T1 is asked for: `--max-tier T0` used to run T1 anyway and
    // emit a row whose tier set (T0+T1, no metamorphic) was a combination
    // nothing else produces, bound into the hash as a distinct identity.
    let (ours_exact, theirs_exact) = if max_tier >= MaxTier::T1 {
        (
            query_first(
                &engines[0],
                collection,
                queries,
                queries.n,
                limit,
                SearchOpts::exact(),
            )
            .await?,
            query_first(
                &engines[1],
                collection,
                queries,
                queries.n,
                limit,
                SearchOpts::exact(),
            )
            .await?,
        )
    } else {
        (Vec::new(), Vec::new())
    };

    println!("{}", differ::claims_banner());
    println!();

    // §4.3's tie clause judged on the oracle's own fp64 score for each
    // returned point (T3 and T4 go through `relevance::evaluate`).
    let rescorer = oracle::Rescorer::new(m, &base.data, base.n, &queries.data, queries.n, base.dim);

    if max_tier >= MaxTier::T1 {
        report(
            &mut tiers,
            differ::compare_exact(&ours_exact, &theirs_exact, gt, eps, limit, Some(&rescorer)),
        );
    }

    if max_tier >= MaxTier::T2 {
        // --- T2: rank agreement under ties ---
        report(
            &mut tiers,
            differ::compare_ranks(&ours_exact, &theirs_exact, eps),
        );
    }

    if max_tier >= MaxTier::T3 {
        // --- T3: ANN statistical equivalence ---
        let first_ef = differ::T3_EF_LADDER[0];
        let ours_ann = query_first(
            &engines[0],
            collection,
            queries,
            queries.n,
            limit,
            SearchOpts::ann(first_ef),
        )
        .await?;
        let theirs_ann = query_first(
            &engines[1],
            collection,
            queries,
            queries.n,
            limit,
            SearchOpts::ann(first_ef),
        )
        .await?;
        // Matched recall, not equal ef (§8.5): start at the ladder's shared
        // first rung, then raise the less accurate engine (`differ::t3_next`).
        let eval =
            |r: &[relevance::Returned]| relevance::evaluate(gt, r, eps, limit, Some(&rescorer));
        let mut steps = vec![differ::T3Step {
            ef_ours: first_ef,
            ef_theirs: first_ef,
            ours: eval(&ours_ann),
            theirs: eval(&theirs_ann),
        }];
        while let Some((ef_ours, ef_theirs)) = differ::t3_next(&steps) {
            let last = steps.last().expect("T3 steps start with one");
            let (mut ours, mut theirs) = (last.ours.clone(), last.theirs.clone());
            for (i, (ef, prev)) in [(ef_ours, last.ef_ours), (ef_theirs, last.ef_theirs)]
                .into_iter()
                .enumerate()
            {
                if ef == prev {
                    continue;
                }
                let got = query_first(
                    &engines[i],
                    collection,
                    queries,
                    queries.n,
                    limit,
                    SearchOpts::ann(ef),
                )
                .await?;
                if i == 0 {
                    ours = eval(&got);
                } else {
                    theirs = eval(&got);
                }
            }
            steps.push(differ::T3Step {
                ef_ours,
                ef_theirs,
                ours,
                theirs,
            });
        }
        report(&mut tiers, differ::t3_verdict(&steps));
    }

    // §8.9: "metamorphic + T0 + T1 on a 100k slice per commit", so the
    // properties run whenever T1 does, and their verdict enters the row.
    // After T3 rather than before it: the idempotent-upsert check re-sends
    // points, and re-optimising the collection under T3's ANN queries would
    // measure a different index than the one that went green.
    if max_tier >= MaxTier::T1 {
        let r =
            super::metamorphic::run_metamorphic(engines, collection, base, queries, limit, m, eps)
                .await?;
        report(&mut tiers, r);
    }

    if max_tier >= MaxTier::T4 {
        quantization_tier(scratch, collection, inputs, &rescorer, &mut tiers).await?;
    }
    Ok(tiers)
}

/// T4 compares quantized and fp32 scores on a separate SQ8 collection.
async fn quantization_tier(
    scratch: &mut super::scratch::Scratch<'_>,
    collection: &str,
    inputs: Inputs<'_>,
    rescorer: &oracle::Rescorer<'_>,
    tiers: &mut Vec<differ::TierResult>,
) -> anyhow::Result<()> {
    let Inputs {
        base,
        queries,
        gt,
        m,
        limit,
        eps,
        ..
    } = inputs;
    let engines = scratch.engines;
    let qcoll = format!("{collection}_sq8");
    let spec = engine::CollectionSpec {
        sq8: true,
        ..engine::CollectionSpec::new(base.dim as u64, m, base.n as u64)
    };
    for e in engines {
        scratch.load(e, &qcoll, base, spec, None, 3600).await?;
    }
    for (i, e) in engines.iter().enumerate() {
        let label = e.label.as_str();
        let encoding = format!("sq8/{label}");
        // Qdrant's fidelity is a finding about Qdrant, reported in the
        // row; strawmann's is the tier of the row under test
        // (`TierResult::advisory`).
        let advisory = i != 0;
        let config = e.collection_config(&qcoll).await?;
        if let Some(r) = differ::unquantized(&encoding, "scalar", config["quantization"].as_str()) {
            report(tiers, differ::TierResult { advisory, ..r });
            continue;
        }
        // Quantized scores, then the same queries forced onto the fp32 path
        // via `ignore`. Rescore stays off: with it on we would measure the
        // rescorer, not the encoding.
        let q = query_first(
            e,
            &qcoll,
            queries,
            queries.n,
            limit,
            SearchOpts {
                quant: Some(QuantSearch::Quantized { rescore: false }),
                ..SearchOpts::ann(128)
            },
        )
        .await?;
        let f = query_first(
            e,
            &qcoll,
            queries,
            queries.n,
            limit,
            SearchOpts {
                quant: Some(QuantSearch::Fp32),
                ..SearchOpts::ann(128)
            },
        )
        .await?;

        // §8.6: "Quantization dominance: with `rescore = true` and
        // oversampling `n`, recall is monotonically non-decreasing in `n`."
        //
        // This is the property that catches a quantizer sold as a speedup
        // because it searches less, and it needs a *sweep* rather than a
        // single point, which is why it sits here beside T4 rather than in
        // `run_metamorphic`. README finding 6 records the case it is
        // watching for: oversampling without rescore is inert, and recall@10
        // stayed flat from 1x to 16x.
        let mut sweep: Vec<(f64, relevance::Geometric)> = Vec::new();
        for ov in [1.0f64, 2.0, 4.0, 8.0] {
            let r = query_first(
                e,
                &qcoll,
                queries,
                queries.n,
                limit,
                SearchOpts {
                    quant: Some(QuantSearch::Quantized { rescore: true }),
                    oversampling: Some(ov),
                    ..SearchOpts::ann(128)
                },
            )
            .await?;
            sweep.push((ov, relevance::evaluate(gt, &r, eps, limit, Some(rescorer))));
        }
        let p = rescore_dominance(&sweep);
        println!(
            "  §8.6 quantization_dominance/{label}: {}, recall@10 {}",
            if p.held { "holds" } else { "VIOLATED" },
            sweep
                .iter()
                .map(|(o, g)| format!("{o:.0}x={:.4}", g.recall_at_10))
                .collect::<Vec<_>>()
                .join(" "),
        );
        if !p.held {
            println!("    {}", p.detail);
        }

        // The tier's verdict is the fidelity numbers *and* the dominance
        // property together; see `quantization_fidelity`.
        let r = differ::quantization_fidelity(&q, &f, gt, &encoding, &p);
        report(tiers, differ::TierResult { advisory, ..r });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{abs_eps, gt, ret};

    #[test]
    fn a_limit_the_tiers_cannot_read_is_refused_before_the_run() {
        assert!(check_limit(10, MaxTier::T4).is_ok());
        assert!(check_limit(1, MaxTier::T2).is_ok());
        assert!(check_limit(0, MaxTier::T0).is_err());
        for t in [MaxTier::T3, MaxTier::T4] {
            let e = check_limit(9, t).unwrap_err().to_string();
            assert!(e.contains("--max-tier T2"), "{e}");
        }
    }

    #[test]
    fn a_short_query_file_is_announced_when_t3_will_run() {
        let min = differ::T3_MIN_QUERIES;
        assert!(few_queries_warning(min - 1, MaxTier::T4).is_some());
        assert_eq!(few_queries_warning(min, MaxTier::T4), None);
        assert_eq!(few_queries_warning(1, MaxTier::T2), None);
    }

    #[test]
    fn a_collection_green_before_its_graph_is_announced() {
        assert_eq!(unindexed_warning(Some(100), 100), None);
        // Qdrant's count can run ahead of the points while it optimizes.
        assert_eq!(unindexed_warning(Some(120), 100), None);
        assert!(
            unindexed_warning(Some(40), 100)
                .unwrap()
                .contains("40 of 100")
        );
        assert!(unindexed_warning(None, 100).is_some());
    }

    #[test]
    fn a_truth_shallower_than_the_lists_is_refused_before_the_run() {
        let truth = |n_base| {
            gt(
                oracle::Metric::Euclid,
                n_base,
                2,
                vec![0, 1],
                vec![0.0, 1.0],
            )
        };
        assert!(check_truth_depth(&truth(100), 2).is_ok());
        let e = check_truth_depth(&truth(100), 4).unwrap_err().to_string();
        assert!(e.contains("holds 2") && e.contains("oracle --k 4"), "{e}");
        assert!(
            check_truth_depth(&truth(2), 4).is_ok(),
            "a corpus of 2 has no deeper truth"
        );
    }

    #[test]
    fn an_unscorable_rescore_violates_dominance_and_keeps_the_run() {
        let truth = gt(
            oracle::Metric::Euclid,
            100,
            10,
            (0..10).collect(),
            (0..10).map(f64::from).collect(),
        );
        let ids: Vec<u32> = (0..10).collect();
        let scores: Vec<f64> = (0..10).map(f64::from).collect();
        let eval = |ids: &[u32]| {
            relevance::evaluate(&truth, &[ret(ids, &scores)], &abs_eps(1e-9), 10, None)
        };
        let good = eval(&ids);
        assert!(rescore_dominance(&[(1.0, good.clone()), (2.0, good.clone())]).held);
        let mut twice = ids.clone();
        twice[9] = 8;
        let p = rescore_dominance(&[(1.0, good), (2.0, eval(&twice))]);
        assert!(
            !p.held && p.detail.contains("invalid rescore at 2x"),
            "{}",
            p.detail
        );
    }
}
