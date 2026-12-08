//! `differ`: §8.5's tiers, both engines through the same operations.

use crate::common::{parse_max_tier, parse_metric, read_vectors, write_json};
use crate::engine::{self, SearchOpts};
use crate::{differ, metamorphic, oracle, relevance};
use std::path::{Path, PathBuf};

/// `differ`'s arguments.
///
/// A `clap::Args` struct rather than eleven fields on the variant feeding
/// eleven positional parameters. The arm destructured the variant and rebuilt
/// the same values in the same order as `&strawmann, &qdrant, &base,
/// &queries, &ground_truth, ...` — five `&Path`s and three `&str`s among them,
/// any adjacent pair of which could be swapped without the compiler noticing.
#[derive(clap::Args)]
pub struct DifferRun {
    #[arg(long, default_value = "http://localhost:6334")]
    pub strawmann: String,
    /// Qdrant's **gRPC** port, not its REST one.
    ///
    /// Defaulted to 6333 — the REST port — which cannot answer a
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
    #[arg(long, default_value = "euclid")]
    pub metric: String,
    /// §4.3: the corpus this row is about, by name.
    ///
    /// Defaulted empty and inferred from the base file's stem, which is
    /// what this always did — and which is right only when the fbin
    /// happens to be named after its dataset. `sift1m.fbin` is; `base.fbin`
    /// is not, and `dbpedia-openai-1m` and `dbpedia-openai-100K-1536-angular`
    /// both convert to that name, so both rows called themselves "base".
    #[arg(long, default_value = "")]
    pub dataset: String,
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// §8.5's tiers are cumulative; this is the highest to attempt.
    #[arg(long, default_value = "T4")]
    pub max_tier: String,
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

/// The corpus name for a conformance row: what the caller said, or the base
/// file's stem when it said nothing.
///
/// The stem alone was the rule until a dataset arrived whose fbin is not named
/// after it. §4.3 binds a conformance row to a corpus, and `base.fbin` names
/// two different ones — `dbpedia-openai-1m` and `dbpedia-openai-100K-1536-angular`
/// both convert to it — so a row identified by stem could not tell them apart.
/// The checksums still could, which is why this was wrong without being unsafe.
///
/// The fallback stays, because `differ` is runnable by hand and a name inferred
/// from the file is better than an empty one.
fn dataset_name(explicit: &str, base_path: &Path) -> String {
    if !explicit.is_empty() {
        return explicit.to_string();
    }
    base_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| base_path.display().to_string())
}

/// Print one tier's line and add it to the row.
fn report(tiers: &mut Vec<differ::TierResult>, r: differ::TierResult) {
    println!(
        "{}: {} - {}",
        r.tier.as_str(),
        if r.passed { "PASS" } else { "FAIL" },
        r.detail
    );
    tiers.push(r);
}

/// §8.5 — drive both engines through identical operation sequences.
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
        metric: metric_name,
        dataset,
        limit,
        max_tier,
        epsilon: epsilon_override,
        json: json_out,
    } = a;
    let (strawmann_url, qdrant_url) = (strawmann_url.as_str(), qdrant_url.as_str());
    let (base_path, query_path, gt_path) =
        (base_path.as_path(), query_path.as_path(), gt_path.as_path());
    let (metric_name, max_tier) = (metric_name.as_str(), max_tier.as_str());
    let dataset = dataset.as_str();
    let json_out = json_out.as_deref();
    let m = parse_metric(metric_name)?;
    let max_tier = parse_max_tier(max_tier)?;
    let base = read_vectors(base_path, None)?;
    let queries = read_vectors(query_path, None)?;
    let gt = oracle::load(gt_path)?;

    // §4.3: a stale ground truth is caught here, before it can quietly
    // produce meaningless recall.
    gt.check_inputs(&base.data, &queries.data, m)?;

    let engines = [
        engine::Engine::connect("strawmann", strawmann_url)?,
        engine::Engine::connect("qdrant", qdrant_url)?,
    ];

    let collection = "conformance";
    for e in &engines {
        eprintln!("[{}] recreating collection", e.label);
        eprintln!("[{}] upserting {} points", e.label, base.n);
        let spec = engine::CollectionSpec::new(base.dim as u64, m, base.n as u64);
        e.load(collection, &base, spec, None, 600).await?;
        // The pin, read back. T3 compares recall at a nominal `ef`, and an
        // engine searching several graphs at that `ef` reports a higher one
        // without being more accurate -- which is how the
        // dbpedia-openai-1m run failed T3 and lost its comparative licence.
        // Said, not asserted. An empty appendable is a segment and not a
        // graph, so the populated count decides where telemetry gives one.
        match e.segments_count(collection).await {
            Ok(1) => {}
            Ok(n) => match e.populated_segments(collection) {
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
    }

    let mut tiers: Vec<differ::TierResult> = Vec::new();

    // --- T0: wire conformance ---
    {
        let a = engines[0]
            .wire_shape(collection, &queries.data[..queries.dim], limit as u64)
            .await?;
        let b = engines[1]
            .wire_shape(collection, &queries.data[..queries.dim], limit as u64)
            .await?;
        report(&mut tiers, differ::compare_shape(&a, &b));
    }

    // --- T1: exact-search value equality ---
    // §8.5: "**This is the tier that licenses the performance claim.**"
    // Only when T1 is asked for: `--max-tier T0` used to run T1 anyway and
    // emit a row whose tier set (T0+T1, no metamorphic) was a combination
    // nothing else produces, bound into the hash as a distinct identity.
    let (ours_exact, theirs_exact) = if max_tier >= 1 {
        (
            engines[0]
                .query(
                    collection,
                    &queries.data,
                    queries.n,
                    queries.dim,
                    limit as u64,
                    SearchOpts::exact(),
                )
                .await?,
            engines[1]
                .query(
                    collection,
                    &queries.data,
                    queries.n,
                    queries.dim,
                    limit as u64,
                    SearchOpts::exact(),
                )
                .await?,
        )
    } else {
        (Vec::new(), Vec::new())
    };

    println!("{}", differ::claims_banner());
    println!();

    // §8.4: ε is derived, not chosen. The calibrated cell from
    // `docs/tolerance.md` when there is one for this (metric, dim); else the
    // floor from the expected summation error, and the run says so rather
    // than a round number being invented.
    let (eps, eps_source) = differ::tolerance::resolve_epsilon(m, base.dim, epsilon_override);
    match eps_source {
        differ::tolerance::EpsilonSource::Flag => {
            eprintln!("using epsilon from --epsilon: {:.3e} (§8.4)", eps.value);
        }
        differ::tolerance::EpsilonSource::Calibrated => eprintln!(
            "using the calibrated epsilon from docs/tolerance.md: {} (§8.4)",
            eps.describe()
        ),
        differ::tolerance::EpsilonSource::Floor => eprintln!(
            "NOTE: using the §8.4 floor for epsilon ({}); run `calibrate` with per-ISA score dumps to derive it properly",
            eps.describe()
        ),
    }
    // §4.3's tie clause judged on the oracle's own fp64 score for each
    // returned point (T3 and T4 go through `relevance::evaluate`).
    let rescorer = oracle::Rescorer::new(m, &base.data, base.n, &queries.data, queries.n, base.dim);

    if max_tier >= 1 {
        report(
            &mut tiers,
            differ::compare_exact(&ours_exact, &theirs_exact, &gt, &eps, limit),
        );
    }

    if max_tier >= 2 {
        // --- T2: rank agreement under ties ---
        report(
            &mut tiers,
            differ::compare_ranks(&ours_exact, &theirs_exact, &eps),
        );
    }

    if max_tier >= 3 {
        // --- T3: ANN statistical equivalence ---
        let ours_ann = engines[0]
            .query(
                collection,
                &queries.data,
                queries.n,
                queries.dim,
                limit as u64,
                SearchOpts::ann(128),
            )
            .await?;
        let theirs_ann = engines[1]
            .query(
                collection,
                &queries.data,
                queries.n,
                queries.dim,
                limit as u64,
                SearchOpts::ann(128),
            )
            .await?;
        // Matched recall, not equal ef (§8.5): start at the shared 128, then
        // raise the less accurate engine (`differ::t3_next`).
        let eval =
            |r: &[relevance::Returned]| relevance::evaluate(&gt, r, &eps, limit, Some(&rescorer));
        let mut steps = vec![differ::T3Step {
            ef_ours: differ::T3_EF_LADDER[0],
            ef_theirs: differ::T3_EF_LADDER[0],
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
                let got = engines[i]
                    .query(
                        collection,
                        &queries.data,
                        queries.n,
                        queries.dim,
                        limit as u64,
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

    // §8.9: "metamorphic + T0 + T1 on a 100k slice per commit" — so the
    // properties run whenever T1 does, and their verdict enters the row.
    // After T3 rather than before it: the idempotent-upsert check re-sends
    // points, and re-optimising the collection under T3's ANN queries would
    // measure a different index than the one that went green.
    if max_tier >= 1 {
        let r = metamorphic::run::run_metamorphic(
            &engines, collection, &base, &queries, limit, m, &eps,
        )
        .await?;
        report(&mut tiers, r);
    }

    // --- T4: quantization fidelity ---
    //
    // §8.5 calls this "the tier that catches the most seductive class of bug".
    // It was implemented and unit-tested but never invoked from a run, so
    // `--max-tier T4` silently topped out at T3 and the whole §6.7 quantization
    // axis went unchecked against Qdrant.
    //
    // It needs its own collection: the same points with SQ8 configured, so the
    // *only* difference between the two score sets is the encoding.
    if max_tier >= 4 {
        let qcoll = format!("{collection}_sq8");
        let spec = engine::CollectionSpec {
            sq8: true,
            ..engine::CollectionSpec::new(base.dim as u64, m, base.n as u64)
        };
        for e in &engines {
            e.load(&qcoll, &base, spec, None, 3600).await?;
        }
        for (i, e) in engines.iter().enumerate() {
            // Quantized scores, then the same queries forced onto the fp32 path
            // via `ignore`. Rescore stays off: with it on we would measure the
            // rescorer, not the encoding.
            let q = e
                .query(
                    &qcoll,
                    &queries.data,
                    queries.n,
                    queries.dim,
                    limit as u64,
                    SearchOpts {
                        quant: Some((false, false)),
                        ..SearchOpts::ann(128)
                    },
                )
                .await?;
            let f = e
                .query(
                    &qcoll,
                    &queries.data,
                    queries.n,
                    queries.dim,
                    limit as u64,
                    SearchOpts {
                        quant: Some((true, false)),
                        ..SearchOpts::ann(128)
                    },
                )
                .await?;
            let label = if i == 0 { "strawmann" } else { "qdrant" };

            // §8.6: "Quantization dominance: with `rescore = true` and
            // oversampling `n`, recall is monotonically non-decreasing in `n`."
            //
            // This is the property that catches a quantizer sold as a speedup
            // because it searches less, and it needs a *sweep* rather than a
            // single point, which is why it sits here beside T4 rather than in
            // `run_metamorphic`. README finding 6 records the case it is
            // watching for: oversampling without rescore is inert, and recall@10
            // stayed flat from 1x to 16x.
            let mut curve: Vec<(f64, f64)> = Vec::new();
            for ov in [1.0f64, 2.0, 4.0, 8.0] {
                let r = e
                    .query(
                        &qcoll,
                        &queries.data,
                        queries.n,
                        queries.dim,
                        limit as u64,
                        SearchOpts {
                            quant: Some((false, true)),
                            oversampling: Some(ov),
                            ..SearchOpts::ann(128)
                        },
                    )
                    .await?;
                curve.push((
                    ov,
                    relevance::evaluate(&gt, &r, &eps, limit, Some(&rescorer)).recall_at_10,
                ));
            }
            let p = metamorphic::quantization_dominance(&curve);
            println!(
                "  §8.6 quantization_dominance/{label}: {} — recall@10 {}",
                if p.held { "holds" } else { "VIOLATED" },
                curve
                    .iter()
                    .map(|(o, r)| format!("{o:.0}x={r:.4}"))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            if !p.held {
                println!("    {}", p.detail);
            }

            // The tier's verdict is the fidelity numbers *and* the dominance
            // property together; see `quantization_fidelity`.
            let mut r = differ::quantization_fidelity(&q, &f, &gt, &format!("sq8/{label}"), &p);
            // Qdrant's fidelity is a finding about Qdrant, reported in the
            // row; strawmann's is the tier of the row under test
            // (`TierResult::advisory`).
            r.advisory = i != 0;
            report(&mut tiers, r);
        }
    }

    // The scratch collections are this run's and stay resident otherwise:
    // two full-capacity collections per engine at the headline tier, on the
    // host decisions.md item 7 records being OOM-killed.
    for e in &engines {
        e.delete_collection(collection).await;
        if max_tier >= 4 {
            e.delete_collection(&format!("{collection}_sq8")).await;
        }
    }

    // The build identity §8 binds the row to. These default to "unknown", and
    // for a long time nothing set them — so the gate bound the dataset, the
    // checksums and the outcomes, but not the build under test, which is the
    // one thing "the same build, on the same data" names first. `fullrun.py`
    // sets all three; a run that does not is warned about rather than left to
    // produce a confidently anonymous row.
    let differ::BuildIdentity {
        qdrant_version,
        strawmann_commit,
        isa_build,
    } = differ::BuildIdentity::from_env();
    // The same rule the licence bit uses, so the warning and the bit cannot
    // disagree. It used to test two of the three variables it asks for.
    if !differ::identity_known(&strawmann_commit, &qdrant_version, &isa_build) {
        eprintln!(
            "WARNING: this row identifies its builds as strawmann={strawmann_commit} \
qdrant={qdrant_version} isa={isa_build}. §8 binds a perf row to 'the same build'; set STRAWMANN_COMMIT, \
STRAWMANN_ISA_BUILD and QDRANT_VERSION (fullrun.py does). The hash is still printed, but \
the row licenses no claim (`ConformanceRow::build_identity_known`)."
        );
    }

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
        // The shape `results.py` records. Written from the row that was just
        // built rather than restated, so the hash in the file is the hash the
        // gate will check against.
        let t1 = row
            .tiers
            .iter()
            .find(|t| matches!(t.tier, differ::Tier::T1ExactValue));
        let out = serde_json::json!({
            "hash": format!("{:016x}", row.hash()),
            // The *name*, not the path it happened to be read from: a row that
            // records `/home/someone/.cache/...` cannot be matched against a
            // perf row measured on another machine, and publishes a home
            // directory while failing to identify the corpus.
            "dataset": row.dataset,
            "dataset_path": base_path.display().to_string(),
            "metric": format!("{:?}", row.metric),
            "dim": row.dim,
            "qdrant_version": row.qdrant_version,
            "strawmann_commit": row.strawmann_commit,
            "isa_build": row.isa_build,
            "tier_reached": row.tier_reached().map(|t| t.as_str().to_string()),
            "licenses_perf": row.licenses_performance_claim(),
            "licenses_comparative": row.licenses_comparative_claim(),
            "epsilon": row.epsilon,
            "epsilon_relative": row.epsilon_relative,
            "epsilon_source": eps_source.as_str(),
            "limit": row.limit,
            "base_checksum": format!("{:016x}", row.base_checksum),
            "query_checksum": format!("{:016x}", row.query_checksum),
            "detail": t1.map(|t| t.detail.clone()).unwrap_or_default(),
            // §8.9 names `max|Δscore|` and `p99|Δscore|` as row fields, and
            // §8.4 says the point of measuring the distribution rather than a
            // pass/fail bit is that "a run that passes with a max delta 10x
            // worse than yesterday's is a regression". Both were computed,
            // rendered into T1's `detail` sentence by `Distribution::describe`,
            // and then dropped: `results.py` reads these two keys straight into
            // the columns that hold them and found nothing, so the sink's
            // `max_delta` and `p99_delta` were null for every row ever
            // ingested. A number that only exists inside a formatted string is
            // a number nothing downstream can compare against yesterday's.
            "max_delta": t1.and_then(|t| t.distribution.as_ref()).map(|d| d.max),
            "p99_delta": t1.and_then(|t| t.distribution.as_ref()).map(|d| d.p99),
            "tiers": row.tiers.iter().map(|t| serde_json::json!({
                "tier": t.tier.as_str(),
                "passed": t.passed,
                "detail": t.detail,
                // The whole distribution, so the relative pair §8.4 wants for
                // the magnitude-scaling metrics is there beside the absolute
                // one rather than only in the prose.
                "distribution": t.distribution,
            })).collect::<Vec<_>>(),
        });
        write_json(path, &out)?;
        eprintln!("wrote {}", path.display());
    }

    println!();
    println!(
        "conformance tier reached: {}",
        differ::Tier::reached_label(row.tier_reached())
    );
    println!("conformance hash: {:016x}", row.hash());
    if row.licenses_performance_claim() {
        println!("§8: LICENSES single-engine performance rows (kernels, cost model, ISA");
        println!("     matrix). They must carry the hash above.");
    } else if !row.build_identity_known() {
        println!("§8: does NOT license any performance number - the build under test is");
        println!(
            "     not identified (strawmann={}, qdrant={}).",
            row.strawmann_commit, row.qdrant_version
        );
    } else {
        println!("§8: does NOT license any performance number - T1 did not pass.");
    }
    if row.licenses_comparative_claim() {
        println!("§7.4: LICENSES a strawmann-vs-Qdrant throughput or latency comparison:");
        println!("      T3 passed, so the two engines are at equal recall.");
    } else {
        println!("§7.4: does NOT license a strawmann-vs-Qdrant throughput or latency");
        println!("      comparison - T3 did not pass, so the engines are at unequal recall");
        println!("      and the faster one may simply be searching less.");
    }
    Ok(())
}

#[cfg(test)]
mod dataset_name_tests {
    use super::*;

    #[test]
    fn an_explicit_name_wins_over_the_filename() {
        let p = Path::new("/d/dbpedia-openai-100K-1536-angular/base.fbin");
        assert_eq!(
            dataset_name("dbpedia-openai-100K-1536-angular", p),
            "dbpedia-openai-100K-1536-angular"
        );
    }

    #[test]
    fn the_stem_is_the_fallback_and_is_why_this_exists() {
        let p = Path::new("/d/dbpedia-openai-100K-1536-angular/base.fbin");
        assert_eq!(
            dataset_name("", p),
            "base",
            "the old behaviour, kept for hand runs"
        );
        // SIFT1M is the case where the two agree, which is why the stem rule
        // survived as long as it did.
        assert_eq!(
            dataset_name("", Path::new("/d/sift1m/sift1m.fbin")),
            "sift1m"
        );
    }
}
