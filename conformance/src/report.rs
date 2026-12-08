//! The scaffolding the drivers share: connecting both engines, sending a query
//! set, and turning tier verdicts into the console lines and the JSON rows the
//! harness reads (`results.py`, `compare.py`). The assembly is pure, so it is
//! tested here without an engine.

use crate::differ::{self, tolerance::EpsilonSource};
use crate::engine::{self, SearchOpts};
use crate::relevance::Returned;
use crate::{datasets, metamorphic, text};
use std::path::Path;

/// The two engines a comparison drives, strawmANN first: every tier and row
/// reads index 0 as strawmANN's side.
pub fn connect_both(strawmann: &str, qdrant: &str) -> anyhow::Result<[engine::Engine; 2]> {
    Ok([
        engine::Engine::connect("strawmann", strawmann)?,
        engine::Engine::connect("qdrant", qdrant)?,
    ])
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
        if r.passed { "PASS" } else { "FAIL" },
        r.detail
    )
}

/// Print one tier's line and add it to the row.
pub fn report(tiers: &mut Vec<differ::TierResult>, r: differ::TierResult) {
    println!("{}", tier_line(&r));
    tiers.push(r);
}

/// §8.6's verdict as a tier, from each engine's properties in the same order,
/// with the console lines that explain it. `passed` is strawmANN's side: a
/// property Qdrant fails is a finding, in the detail.
pub fn metamorphic_tier(
    strawmann: &[metamorphic::PropertyResult],
    qdrant: &[metamorphic::PropertyResult],
) -> (Vec<String>, differ::TierResult) {
    let mut console: Vec<String> = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut strawmann_failed: Vec<String> = Vec::new();
    for (i, p) in strawmann.iter().enumerate() {
        let q = &qdrant[i];
        let c = metamorphic::Comparison {
            property: p.name,
            strawmann: p.held,
            qdrant: q.held,
        };
        console.push(format!("  {}", c.describe()));
        if !p.held {
            console.push(format!("    strawmann: {}", p.detail));
            strawmann_failed.push(format!("{}: {}", p.name, p.detail));
        }
        if !q.held {
            console.push(format!("    qdrant:    {}", q.detail));
        }
        lines.push(format!(
            "{}={}/{}",
            p.name,
            if p.held { "ok" } else { "FAIL" },
            if q.held { "ok" } else { "FAIL" }
        ));
    }
    let tier = differ::TierResult {
        advisory: false,
        tier: differ::Tier::Metamorphic,
        passed: strawmann_failed.is_empty(),
        detail: format!(
            "{} properties (strawmann/qdrant): {}{}",
            strawmann.len(),
            lines.join(", "),
            if strawmann_failed.is_empty() {
                String::new()
            } else {
                format!(" — strawmann violated: {}", strawmann_failed.join("; "))
            }
        ),
        distribution: None,
    };
    (console, tier)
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
    if row.licenses_performance_claim() {
        out.push(
            "§8: LICENSES single-engine performance rows (kernels, cost model, ISA".to_string(),
        );
        out.push("     matrix). They must carry the hash above.".to_string());
    } else if !row.build_identity_known() {
        out.push(
            "§8: does NOT license any performance number - the build under test is".to_string(),
        );
        out.push(format!(
            "     not identified (strawmann={}, qdrant={}).",
            row.strawmann_commit, row.qdrant_version
        ));
    } else {
        out.push("§8: does NOT license any performance number - T1 did not pass.".to_string());
    }
    if row.licenses_comparative_claim() {
        out.push(
            "§7.4: LICENSES a strawmann-vs-Qdrant throughput or latency comparison:".to_string(),
        );
        out.push("      T3 passed, so the two engines are at equal recall.".to_string());
    } else {
        out.push("§7.4: does NOT license a strawmann-vs-Qdrant throughput or latency".to_string());
        out.push(
            "      comparison - T3 did not pass, so the engines are at unequal recall".to_string(),
        );
        out.push("      and the faster one may simply be searching less.".to_string());
    }
    out
}

/// One text tier's console line.
pub fn text_tier_line(t: &text::TierOutcome) -> String {
    format!(
        "{} {:<36} {:<9} {}",
        if t.skipped {
            "NOTE"
        } else if t.pass {
            "PASS"
        } else {
            "FAIL"
        },
        t.tier,
        t.engine,
        t.detail
    )
}

/// Whether the text tiers license a comparison: every one passed or was only
/// reported.
pub fn text_licenses(tiers: &[text::TierOutcome]) -> bool {
    tiers.iter().all(|t| t.pass || t.skipped)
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
    licenses: bool,
) -> serde_json::Value {
    let t1 = conf
        .tiers
        .iter()
        .find(|t| t.tier == "T1 score value" && t.engine == "strawmann");
    let params = conf.params;
    serde_json::json!({
        "hash": format!("{:016x}", conf.hash()),
        "dataset": conf.dataset,
        "metric": "BM25",
        "dim": 0,
        "qdrant_version": conf.qdrant_version,
        "strawmann_commit": conf.strawmann_commit,
        "isa_build": conf.isa_build,
        "tier_reached": conf.tier_reached(),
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
        "licenses_comparative": licenses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn prop(name: &'static str, held: bool) -> metamorphic::PropertyResult {
        metamorphic::PropertyResult {
            name,
            held,
            detail: format!("{name} detail"),
        }
    }

    fn outcome(tier: &'static str, engine: &str, pass: bool, skipped: bool) -> text::TierOutcome {
        text::TierOutcome {
            tier,
            engine: engine.to_string(),
            pass,
            skipped,
            detail: format!("{tier} on {engine}"),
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
    fn the_metamorphic_tier_passes_on_strawmann_alone() {
        // Qdrant failing a property is a finding, not a failure of the row.
        let (console, t) = metamorphic_tier(
            &[prop("a", true), prop("b", true)],
            &[prop("a", true), prop("b", false)],
        );
        assert!(t.passed);
        assert_eq!(t.tier, differ::Tier::Metamorphic);
        assert!(!t.advisory && t.distribution.is_none());
        assert_eq!(
            t.detail,
            "2 properties (strawmann/qdrant): a=ok/ok, b=ok/FAIL"
        );
        assert_eq!(console.len(), 3);
        assert_eq!(console[2], "    qdrant:    b detail");
    }

    #[test]
    fn a_strawmann_violation_fails_the_metamorphic_tier_and_says_which() {
        let (console, t) = metamorphic_tier(&[prop("a", false)], &[prop("a", true)]);
        assert!(!t.passed);
        assert_eq!(
            t.detail,
            "1 properties (strawmann/qdrant): a=FAIL/ok — strawmann violated: a: a detail"
        );
        assert_eq!(console[1], "    strawmann: a detail");
    }

    #[test]
    fn the_differ_row_carries_the_hash_and_t1s_distribution() {
        let mut t1 = tier(differ::Tier::T1ExactValue, true, "max 1e-7");
        let d = differ::tolerance::Distribution::from_samples(vec![1e-7, 2e-7], &[1.0, 1.0]);
        t1.distribution = Some(d.clone());
        let r = row(
            vec![tier(differ::Tier::T0Wire, true, "shape"), t1],
            "abc123",
        );
        let v = differ_row_json(&r, EpsilonSource::Floor, Path::new("/d/sift1m.fbin"));
        assert_eq!(v["hash"], format!("{:016x}", r.hash()));
        assert_eq!(v["dataset"], "sift1m");
        assert_eq!(v["dataset_path"], "/d/sift1m.fbin");
        assert_eq!(v["metric"], "Euclid");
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
        let r = row(vec![tier(differ::Tier::T1ExactValue, false, "")], "abc123");
        let lines = differ_verdict_lines(&r);
        assert_eq!(lines[0], "");
        assert_eq!(lines[2], format!("conformance hash: {:016x}", r.hash()));
        assert!(lines.contains(
            &"§8: does NOT license any performance number - T1 did not pass.".to_string()
        ));
        assert!(lines.iter().any(|l| l.contains("T3 did not pass")));
        // An unidentified build is named as the reason before T1 is.
        let anon = row(vec![], "unknown");
        let lines = differ_verdict_lines(&anon);
        assert_eq!(lines[1], "conformance tier reached: none");
        assert!(
            lines
                .iter()
                .any(|l| l.contains("not identified (strawmann=unknown"))
        );
    }

    #[test]
    fn a_text_tier_line_marks_reported_tiers_as_notes() {
        let line = text_tier_line(&outcome("T1 score value", "qdrant", true, true));
        assert!(line.starts_with("NOTE T1 score value "));
        assert!(line.ends_with("qdrant    T1 score value on qdrant"));
        assert!(text_tier_line(&outcome("T0", "both", true, false)).starts_with("PASS "));
        assert!(text_tier_line(&outcome("T0", "both", false, false)).starts_with("FAIL "));
    }

    #[test]
    fn a_reported_text_tier_does_not_block_the_licence() {
        let reported = outcome("M delete then compare", "qdrant", false, true);
        let passed = outcome("T1 score value", "strawmann", true, false);
        assert!(text_licenses(&[passed.clone(), reported]));
        let failed = outcome("T2 tie-aware rank", "strawmann", false, false);
        assert!(!text_licenses(&[passed, failed]));
    }

    #[test]
    fn the_text_row_reads_strawmanns_t1_and_names_its_tolerance() {
        let tiers = [
            outcome("T1 score value", "qdrant", true, false),
            outcome("T1 score value", "strawmann", true, false),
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
        let v = text_row_json(&conf, 3e-7, 9, 10, &semantic, true);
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
    }
}
