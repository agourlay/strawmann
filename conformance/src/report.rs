//! The scaffolding the drivers share: connecting both engines, sending a query
//! set, and turning tier verdicts into the console lines and the JSON rows the
//! harness reads (`results.py`, `compare.py`). The assembly is pure, so it is
//! tested here without an engine.

use crate::differ;
use crate::engine::{self, SearchOpts};
use crate::score::Returned;
use crate::score::tolerance::EpsilonSource;
use crate::{datasets, text};
use std::path::Path;

/// The two engines a comparison drives, strawmANN first: every tier and row
/// reads index 0 as strawmANN's side. Each side is asked what it is, so two
/// URLs reaching one engine (or swapped ones) stop here instead of diffing an
/// engine against itself, green.
pub async fn connect_both(strawmann: &str, qdrant: &str) -> anyhow::Result<[engine::Engine; 2]> {
    let engines = [
        engine::Engine::connect("strawmann", strawmann)?,
        engine::Engine::connect("qdrant", qdrant)?,
    ];
    check_sides(
        [engines[0].kind().await?, engines[1].kind().await?],
        [strawmann, qdrant],
    )?;
    Ok(engines)
}

/// strawmANN at `urls[0]` and Qdrant at `urls[1]`, as `connect_both` needs.
fn check_sides(kinds: [engine::EngineKind; 2], urls: [&str; 2]) -> anyhow::Result<()> {
    use engine::EngineKind::{Qdrant, Strawmann};
    anyhow::ensure!(
        kinds == [Strawmann, Qdrant],
        "--strawmann {} answers as {:?} and --qdrant {} as {:?}; \
         a comparison needs strawmANN then Qdrant",
        urls[0],
        kinds[0],
        urls[1],
        kinds[1]
    );
    Ok(())
}

/// The first `n` queries of `q` against `collection`, `limit` deep.
pub async fn query_first(
    e: &engine::Engine,
    collection: &str,
    q: &datasets::Vectors,
    n: usize,
    limit: usize,
    opts: SearchOpts<'_>,
) -> anyhow::Result<Vec<Returned>> {
    e.query(collection, &q.data, n, q.dim, limit as u64, opts)
        .await
}

/// One vector tier's console line.
pub fn tier_line(r: &differ::TierResult) -> String {
    format!(
        "{}: {} - {}",
        r.tier.as_str(),
        match (r.passed, r.advisory) {
            (true, _) => "PASS",
            (false, false) => "FAIL",
            (false, true) => "NOT MET (advisory)",
        },
        r.detail
    )
}

/// Print one tier's line and add it to the row.
pub fn report(tiers: &mut Vec<differ::TierResult>, r: differ::TierResult) {
    println!("{}", tier_line(&r));
    tiers.push(r);
}

/// The vector conformance row in the shape `results.py` records. Built from
/// the row itself rather than restated, so the hash in the file is the hash
/// the gate will check against.
pub fn differ_row_json(
    row: &differ::ConformanceRow,
    eps_source: EpsilonSource,
    base_path: &Path,
) -> serde_json::Value {
    let t1 = row
        .tiers
        .iter()
        .find(|t| matches!(t.tier, differ::Tier::T1ExactValue));
    serde_json::json!({
        "hash": format!("{:016x}", row.hash()),
        // The *name*, not the path it happened to be read from: a row that
        // records `/home/someone/.cache/...` cannot be matched against a
        // perf row measured on another machine, and publishes a home
        // directory while failing to identify the corpus.
        "dataset": row.dataset,
        "dataset_path": base_path.display().to_string(),
        // The spelling `--metric` takes and the cache keys use, not `Debug`'s.
        "metric": row.metric.as_str(),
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
            // Qdrant's T4 fidelity rides in the row as a finding, not a
            // tier of it: a reader that only saw `passed` rendered it FAIL.
            "advisory": t.advisory,
            "detail": t.detail,
            // The whole distribution, so the relative pair §8.4 wants for
            // the magnitude-scaling metrics is there beside the absolute
            // one rather than only in the prose.
            "distribution": t.distribution,
        })).collect::<Vec<_>>(),
    })
}

/// What the vector row reached and what it licenses, as the differ ends its
/// output.
pub fn differ_verdict_lines(row: &differ::ConformanceRow) -> Vec<String> {
    let mut out = vec![
        String::new(),
        format!(
            "conformance tier reached: {}",
            differ::Tier::reached_label(row.tier_reached())
        ),
        format!("conformance hash: {:016x}", row.hash()),
    ];
    match row.performance_refusal() {
        None => {
            out.push(
                "§8: LICENSES single-engine performance rows (kernels, cost model, ISA".to_string(),
            );
            out.push("     matrix). They must carry the hash above.".to_string());
        }
        Some(why) => out.push(format!(
            "§8: does NOT license any performance number: {why}."
        )),
    }
    match row.comparative_refusal() {
        None => {
            out.push(
                "§7.4: LICENSES a strawmann-vs-Qdrant throughput or latency comparison:"
                    .to_string(),
            );
            out.push("      T3 passed, so the two engines are at equal recall.".to_string());
        }
        Some(why) => out.push(format!(
            "§7.4: does NOT license a strawmann-vs-Qdrant throughput or latency comparison: {why}."
        )),
    }
    out
}

/// One text tier's console line.
pub fn text_tier_line(t: &text::TierOutcome) -> String {
    format!(
        "{} {:<36} {:<9} {}",
        match t.outcome {
            text::Outcome::Reported => "NOTE",
            text::Outcome::Pass => "PASS",
            text::Outcome::Fail => "FAIL",
        },
        t.tier.as_str(),
        t.engine.as_str(),
        t.detail
    )
}

/// What the text row reached and what it licenses, as `differ_verdict_lines`
/// says it for vectors: the row's own licence, which needs named builds beside
/// the tiers, and not the tiers alone.
pub fn text_verdict_lines(conf: &text::TextConformanceRow) -> Vec<String> {
    let failed: Vec<String> = conf
        .tiers
        .iter()
        .filter(|t| t.outcome == text::Outcome::Fail)
        .map(|t| format!("{} failed on {}", t.tier.as_str(), t.engine.as_str()))
        .collect();
    let unset =
        crate::build::unset_builds(conf.strawmann_commit, conf.qdrant_version, conf.isa_build);
    let claim = "a strawmann-vs-Qdrant comparison of the text query";
    vec![
        format!(
            "conformance tier reached: {}",
            conf.tier_reached().map_or("none", text::TextTier::as_str)
        ),
        format!("conformance hash: {:016x}", conf.hash()),
        if conf.licenses_comparative() {
            format!("§7.4: LICENSES {claim}")
        } else if unset.is_empty() {
            format!("§7.4: does NOT license {claim}: {}", failed.join(", "))
        } else {
            format!(
                "§7.4: does NOT license {claim}: {}",
                differ::Refusal::BuildUnknown(unset)
            )
        },
    ]
}

/// The text conformance row `--json` writes. The fields `results.py` records,
/// as the vector differ writes them: the sink licenses a text row from its
/// strawmANN T1.
pub fn text_row_json(
    conf: &text::TextConformanceRow,
    strawmann_max_rel: f64,
    same_order: usize,
    queries: usize,
    semantic: &[serde_json::Value],
) -> serde_json::Value {
    let t1 = conf
        .tiers
        .iter()
        .find(|t| t.tier == text::TextTier::ScoreValue && t.engine == text::TierEngine::Strawmann);
    let params = conf.params;
    serde_json::json!({
        "hash": format!("{:016x}", conf.hash()),
        "dataset": conf.dataset,
        "metric": "BM25",
        "dim": 0,
        "qdrant_version": conf.qdrant_version,
        "strawmann_commit": conf.strawmann_commit,
        "isa_build": conf.isa_build,
        "tier_reached": conf.tier_reached().map(text::TextTier::as_str),
        "licenses_perf": conf.licenses_perf(),
        "base_checksum": format!("{:016x}", conf.corpus_checksum),
        "detail": t1.map(|t| t.detail.clone()).unwrap_or_default(),
        "max_delta": strawmann_max_rel,
        // T1's tolerance, in the vector row's fields, so the report states
        // the delta against it; `text-t1` tells it which sentence to use.
        "epsilon": conf.value_epsilon,
        "epsilon_relative": true,
        "epsilon_source": "text-t1",
        "oracle_revision": text::ORACLE_REVISION,
        "corpus_checksum": format!("{:016x}", conf.corpus_checksum),
        "query_checksum": format!("{:016x}", conf.query_checksum),
        "lowercase": params.lowercase,
        "english_stopwords": params.english_stopwords,
        "english_stemmer": params.english_stemmer,
        "k1": conf.k1, "b": conf.b, "limit": conf.limit,
        "value_epsilon": conf.value_epsilon, "tie_epsilon": conf.tie_epsilon,
        "tiers": conf.tiers,
        "same_order": same_order, "queries": queries,
        "semantic": semantic,
        "licenses_comparative": conf.licenses_comparative(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_comparison_refuses_one_engine_on_both_sides() {
        use engine::EngineKind::{Qdrant, Strawmann};
        let urls = ["http://localhost:6344", "http://localhost:6334"];
        assert!(check_sides([Strawmann, Qdrant], urls).is_ok());
        assert!(check_sides([Qdrant, Qdrant], urls).is_err());
        assert!(check_sides([Strawmann, Strawmann], urls).is_err());
        assert!(check_sides([Qdrant, Strawmann], urls).is_err());
    }

    fn tier(t: differ::Tier, passed: bool, detail: &str) -> differ::TierResult {
        differ::TierResult {
            tier: t,
            passed,
            detail: detail.to_string(),
            distribution: None,
            advisory: false,
        }
    }

    fn row(tiers: Vec<differ::TierResult>, commit: &str) -> differ::ConformanceRow {
        differ::ConformanceRow {
            dataset: "sift1m".to_string(),
            metric: crate::oracle::Metric::Euclid,
            dim: 128,
            qdrant_version: "v1".to_string(),
            strawmann_commit: commit.to_string(),
            isa_build: "avx2".to_string(),
            tiers,
            base_checksum: 0xab,
            query_checksum: 0xcd,
            epsilon: 1e-6,
            epsilon_relative: true,
            limit: 10,
        }
    }

    fn outcome(
        tier: text::TextTier,
        engine: text::TierEngine,
        o: text::Outcome,
    ) -> text::TierOutcome {
        text::TierOutcome {
            tier,
            engine,
            outcome: o,
            detail: format!("{} on {}", tier.as_str(), engine.as_str()),
        }
    }

    #[test]
    fn a_vector_tier_line_names_the_tier_and_its_verdict() {
        let pass = tier(differ::Tier::T0Wire, true, "same shape");
        assert_eq!(tier_line(&pass), "T0 wire conformance: PASS - same shape");
        let fail = tier(differ::Tier::T2RankTies, false, "3 off");
        assert_eq!(
            tier_line(&fail),
            "T2 rank agreement under ties: FAIL - 3 off"
        );
        let advisory = differ::TierResult {
            advisory: true,
            ..fail
        };
        assert!(tier_line(&advisory).contains(": NOT MET (advisory) - "));
    }

    #[test]
    fn report_keeps_the_tiers_in_the_order_they_ran() {
        let mut tiers = Vec::new();
        report(&mut tiers, tier(differ::Tier::T0Wire, true, ""));
        report(&mut tiers, tier(differ::Tier::T1ExactValue, false, ""));
        let got: Vec<_> = tiers.iter().map(|t| (t.tier, t.passed)).collect();
        assert_eq!(
            got,
            [
                (differ::Tier::T0Wire, true),
                (differ::Tier::T1ExactValue, false)
            ]
        );
    }

    #[test]
    fn the_differ_row_carries_the_hash_and_t1s_distribution() {
        let mut t1 = tier(differ::Tier::T1ExactValue, true, "max 1e-7");
        let d = crate::score::tolerance::Distribution::from_samples(vec![1e-7, 2e-7], &[1.0, 1.0]);
        t1.distribution = Some(d.clone());
        let r = row(
            vec![tier(differ::Tier::T0Wire, true, "shape"), t1],
            "abc123",
        );
        let v = differ_row_json(&r, EpsilonSource::Floor, Path::new("/d/sift1m.fbin"));
        assert_eq!(v["hash"], format!("{:016x}", r.hash()));
        assert_eq!(v["dataset"], "sift1m");
        assert_eq!(v["dataset_path"], "/d/sift1m.fbin");
        assert_eq!(v["metric"], "euclid");
        assert_eq!(v["epsilon_source"], EpsilonSource::Floor.as_str());
        assert_eq!(v["base_checksum"], "00000000000000ab");
        assert_eq!(v["detail"], "max 1e-7");
        assert_eq!(v["max_delta"], d.max);
        assert_eq!(v["p99_delta"], d.p99);
        assert_eq!(v["licenses_perf"], r.licenses_performance_claim());
        assert_eq!(v["licenses_comparative"], false);
        assert_eq!(v["tiers"][0]["tier"], "T0 wire conformance");
        assert_eq!(v["tiers"][1]["passed"], true);
        assert!(v["tiers"][0]["distribution"].is_null());
        assert_eq!(v["tiers"][0]["advisory"], false);
    }

    #[test]
    fn a_row_with_no_tier_reached_writes_null_and_licenses_nothing() {
        // `results.py` records the null as `none`, an unlicensed row: the
        // column is NOT NULL, and the null once crashed ingest.
        let r = row(vec![tier(differ::Tier::T0Wire, false, "refusal")], "abc123");
        let v = differ_row_json(&r, EpsilonSource::Flag, Path::new("b.fbin"));
        assert!(v["tier_reached"].is_null());
        assert_eq!(
            (
                v["licenses_perf"].as_bool(),
                v["licenses_comparative"].as_bool()
            ),
            (Some(false), Some(false))
        );
    }

    #[test]
    fn the_differ_row_marks_an_advisory_tier() {
        let mut qd = tier(differ::Tier::T4QuantFidelity, false, "sq8/qdrant");
        qd.advisory = true;
        let r = row(
            vec![tier(differ::Tier::T4QuantFidelity, true, ""), qd],
            "abc",
        );
        let v = differ_row_json(&r, EpsilonSource::Flag, Path::new("b.fbin"));
        assert_eq!(v["tiers"][0]["advisory"], false);
        assert_eq!(v["tiers"][1]["advisory"], true);
    }

    #[test]
    fn a_differ_row_without_t1_has_no_delta() {
        let r = row(vec![tier(differ::Tier::T0Wire, true, "")], "abc123");
        let v = differ_row_json(&r, EpsilonSource::Flag, Path::new("b.fbin"));
        assert_eq!(v["detail"], "");
        assert!(v["max_delta"].is_null() && v["p99_delta"].is_null());
    }

    #[test]
    fn the_differ_verdict_says_why_nothing_is_licensed() {
        use differ::Tier;
        // `failed` fails, every tier before it passes, none after it ran.
        let through = |failed: Option<Tier>| {
            let mut tiers = Vec::new();
            for t in [
                Tier::T0Wire,
                Tier::T1ExactValue,
                Tier::Metamorphic,
                Tier::T2RankTies,
                Tier::T3AnnStatistical,
            ] {
                tiers.push(tier(t, Some(t) != failed, ""));
                if Some(t) == failed {
                    break;
                }
            }
            row(tiers, "abc123")
        };
        let said = |r: &differ::ConformanceRow| differ_verdict_lines(r)[3..].join("\n");
        let r = through(Some(Tier::T0Wire));
        let lines = differ_verdict_lines(&r);
        assert_eq!(lines[0], "");
        assert_eq!(lines[1], "conformance tier reached: none");
        assert_eq!(lines[2], format!("conformance hash: {:016x}", r.hash()));
        // T0 failed: neither T1 nor recall is what refused it.
        let s = said(&r);
        assert_eq!(
            s.matches("T0 wire conformance did not pass").count(),
            2,
            "{s}"
        );
        assert!(!s.contains("T1") && !s.contains("recall"), "{s}");
        let s = said(&through(Some(Tier::T2RankTies)));
        assert!(s.contains("§8: LICENSES"), "{s}");
        assert!(
            s.contains("T2 rank agreement under ties did not pass"),
            "{s}"
        );
        assert!(!s.contains("recall"), "{s}");
        let s = said(&through(Some(Tier::T3AnnStatistical)));
        assert!(s.contains("not shown to be at equal recall"), "{s}");
        // `--max-tier T1`: T2 did not fail, it never ran.
        let mut r = through(None);
        r.tiers.truncate(3);
        assert!(said(&r).contains("T2 rank agreement under ties was not run"));
        // An unnamed build is the reason, by the variable that is missing,
        // when every tier passed.
        let mut r = through(None);
        assert!(!said(&r).contains("does NOT"));
        r.isa_build = crate::build::ISA_UNSET.to_string();
        let s = said(&r);
        assert_eq!(s.matches("(STRAWMANN_ISA_BUILD unset)").count(), 2, "{s}");
        assert!(!s.contains("recall"), "{s}");
    }

    #[test]
    fn a_text_tier_line_marks_reported_tiers_as_notes() {
        let line = text_tier_line(&outcome(
            text::TextTier::ScoreValue,
            text::TierEngine::Qdrant,
            text::Outcome::Reported,
        ));
        assert!(line.starts_with("NOTE T1 score value "));
        assert!(line.ends_with("qdrant    T1 score value on qdrant"));
        assert!(
            text_tier_line(&outcome(
                text::TextTier::RefusalStatuses,
                text::TierEngine::Both,
                text::Outcome::Pass
            ))
            .starts_with("PASS ")
        );
        assert!(
            text_tier_line(&outcome(
                text::TextTier::RefusalStatuses,
                text::TierEngine::Both,
                text::Outcome::Fail
            ))
            .starts_with("FAIL ")
        );
    }

    #[test]
    fn a_text_tier_keeps_its_passed_and_skipped_keys() {
        let v = |o| {
            serde_json::to_value(outcome(
                text::TextTier::ScoreValue,
                text::TierEngine::Qdrant,
                o,
            ))
            .unwrap()
        };
        let keys = |o| (v(o)["passed"].clone(), v(o)["skipped"].clone());
        assert_eq!(keys(text::Outcome::Pass), (true.into(), false.into()));
        assert_eq!(keys(text::Outcome::Fail), (false.into(), false.into()));
        assert_eq!(keys(text::Outcome::Reported), (false.into(), true.into()));
        assert_eq!(v(text::Outcome::Pass)["detail"], "T1 score value on qdrant");
    }

    #[test]
    fn a_reported_text_tier_does_not_block_the_licence() {
        let reported = outcome(
            text::TextTier::DeleteThenCompare,
            text::TierEngine::Qdrant,
            text::Outcome::Reported,
        );
        let passed = outcome(
            text::TextTier::ScoreValue,
            text::TierEngine::Strawmann,
            text::Outcome::Pass,
        );
        assert!(text::text_licenses(&[passed.clone(), reported]));
        let failed = outcome(
            text::TextTier::TieAwareRank,
            text::TierEngine::Strawmann,
            text::Outcome::Fail,
        );
        assert!(!text::text_licenses(&[passed, failed]));
    }

    #[test]
    fn the_text_row_reads_strawmanns_t1_and_names_its_tolerance() {
        let tiers = [
            outcome(
                text::TextTier::ScoreValue,
                text::TierEngine::Qdrant,
                text::Outcome::Pass,
            ),
            outcome(
                text::TextTier::ScoreValue,
                text::TierEngine::Strawmann,
                text::Outcome::Pass,
            ),
        ];
        let conf = text::TextConformanceRow {
            dataset: "scifact",
            params: text::TextParams::default(),
            k1: 1.2,
            b: 0.75,
            limit: 10,
            value_epsilon: 1e-5,
            tie_epsilon: 1e-5,
            qdrant_version: "v1",
            strawmann_commit: "abc",
            isa_build: "avx2",
            corpus_checksum: 0x1,
            query_checksum: 0x2,
            tiers: &tiers,
        };
        let semantic = [serde_json::json!({"engine": "qdrant"})];
        let v = text_row_json(&conf, 3e-7, 9, 10, &semantic);
        assert_eq!(v["hash"], format!("{:016x}", conf.hash()));
        assert_eq!(v["dataset"], "scifact");
        assert_eq!(
            (v["metric"].as_str(), v["dim"].as_u64()),
            (Some("BM25"), Some(0))
        );
        assert_eq!(v["detail"], "T1 score value on strawmann");
        assert_eq!(v["max_delta"], 3e-7);
        assert_eq!(v["epsilon"], 1e-5);
        assert_eq!(v["epsilon_source"], "text-t1");
        assert_eq!(v["base_checksum"], "0000000000000001");
        assert_eq!(v["query_checksum"], "0000000000000002");
        assert_eq!(v["tiers"][1]["passed"], true);
        assert_eq!(
            (v["same_order"].as_u64(), v["queries"].as_u64()),
            (Some(9), Some(10))
        );
        assert_eq!(v["semantic"][0]["engine"], "qdrant");
        assert_eq!(v["licenses_comparative"], true);
        // Unnamed builds license nothing, as on the vector row.
        let anonymous = text::TextConformanceRow {
            strawmann_commit: crate::build::COMMIT_UNSET,
            ..conf
        };
        let v = text_row_json(&anonymous, 3e-7, 9, 10, &semantic);
        assert_eq!(v["licenses_comparative"], false);
        // And the console says what the row says.
        let last = |c: &text::TextConformanceRow| text_verdict_lines(c).pop().unwrap();
        let s = last(&anonymous);
        assert!(
            s.contains("does NOT license") && s.contains("STRAWMANN_COMMIT unset"),
            "{s}"
        );
        let named = text::TextConformanceRow {
            strawmann_commit: "abc",
            ..anonymous
        };
        assert!(last(&named).contains("§7.4: LICENSES"));
        let failed = [outcome(
            text::TextTier::TieAwareRank,
            text::TierEngine::Qdrant,
            text::Outcome::Fail,
        )];
        let refused = text::TextConformanceRow {
            tiers: &failed,
            ..named
        };
        assert!(last(&refused).ends_with("T2 tie-aware rank failed on qdrant"));
    }
}
