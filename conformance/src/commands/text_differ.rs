//! `text-differ`: both engines' `text` queries against the BM25 oracle and each
//! other.

use super::text::{
    TextArgs, TextInputs, check_reusable, load_text_collection, load_text_inputs, parity_filter,
    read_judgements,
};
use crate::common::write_json;
use crate::report::{connect_both, text_row_json, text_tier_line, text_verdict_lines};
use crate::{relevance, text};
use std::path::PathBuf;
use text::{Outcome, TextTier, TierEngine, TierOutcome, text_licenses};

/// `text-differ`'s arguments.
#[derive(clap::Args)]
pub struct TextDifferRun {
    #[arg(long, default_value = "http://localhost:6344")]
    pub strawmann: String,
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant: String,
    #[arg(long, default_value = "text_differ")]
    pub collection: String,
    #[arg(long, default_value = "body")]
    pub field: String,
    #[command(flatten)]
    pub text: TextArgs,
    /// `bm25-truth`'s output; absent, computed here from the oracle's index.
    #[arg(long)]
    pub truth: Option<PathBuf>,
    #[arg(long)]
    pub qrels: Option<PathBuf>,
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// T1: the largest relative difference from the oracle a score may show.
    /// `f32` summation over a few terms sits near 1e-7.
    #[arg(long, default_value_t = 1e-5)]
    pub value_epsilon: f64,
    /// T2: scores this close (relative) are a tie, free to come back in
    /// either order.
    #[arg(long, default_value_t = 1e-5)]
    pub tie_epsilon: f64,
    /// Queries the metamorphic properties run over, from the start.
    #[arg(long, default_value_t = 100)]
    pub metamorphic_queries: usize,
    #[arg(long)]
    pub skip_upload: bool,
    /// The corpus's name, which the row the sink records is bound to.
    /// Required: no file here is named after the corpus (`corpus.jsonl`), so
    /// there is nothing to infer it from, and an "unknown" row binds nothing.
    #[arg(long)]
    pub dataset: String,
    #[arg(long)]
    pub json: Option<PathBuf>,
}

/// One engine's rankings over a query set against the truth's.
#[derive(Debug, Default)]
struct RankingCheck {
    max_rel: f64,
    rank_mismatches: usize,
    non_matching: usize,
    /// Points returned and compared. With none, every other field is a clean
    /// zero, so no verdict passes on it.
    scored: usize,
}

impl RankingCheck {
    /// T1: every returned point holds a query term and scores the oracle's.
    fn values_hold(&self, value_epsilon: f64) -> bool {
        self.scored > 0 && self.max_rel <= value_epsilon && self.non_matching == 0
    }

    /// T2: every query's points are the truth's, ties apart.
    fn ranks_hold(&self) -> bool {
        self.scored > 0 && self.rank_mismatches == 0
    }

    fn holds(&self, value_epsilon: f64) -> bool {
        self.values_hold(value_epsilon) && self.ranks_hold()
    }

    /// What a verdict's detail adds when there was nothing to judge.
    fn nothing_note(&self) -> &'static str {
        if self.scored == 0 {
            "; no point was returned, so nothing was compared"
        } else {
            ""
        }
    }
}

/// T1 and T2 of one engine's rankings over `queries` against `want`, both
/// under the filter `allowed`.
#[allow(clippy::too_many_arguments)]
fn text_tiers(
    index: &text::Bm25Index,
    queries: &[String],
    want: &[Vec<(u32, f64)>],
    got: &[relevance::Returned],
    k1: f64,
    b: f64,
    allowed: Option<&dyn Fn(usize) -> bool>,
    a: &TextDifferRun,
) -> RankingCheck {
    let mut out = RankingCheck::default();
    for (q, query) in queries.iter().enumerate() {
        let w = &want[q][..want[q].len().min(a.limit)];
        let c = index.check_ranking(query, w, &got[q], k1, b, a.tie_epsilon, allowed);
        out.max_rel = out.max_rel.max(c.max_rel_delta);
        out.rank_mismatches += usize::from(c.rank_mismatch);
        out.non_matching += usize::from(c.non_matching);
        out.scored += got[q].ids.len();
    }
    out
}

#[tokio::main(flavor = "multi_thread")]
pub async fn run_text_differ(a: TextDifferRun) -> anyhow::Result<()> {
    anyhow::ensure!(
        a.metamorphic_queries > 0,
        "--metamorphic-queries 0 would pass the metamorphic tiers on nothing"
    );
    let TextInputs {
        docs,
        corpus_checksum,
        queries,
        query_checksum,
        index,
        truth,
    } = load_text_inputs(&a.text, a.truth.as_deref(), a.limit, None)?;
    let params = a.text.params();
    // Before the upload, which a bad file would otherwise waste.
    let qrels = match &a.qrels {
        Some(p) => Some(read_judgements(p, queries.len(), &a.text.queries)?),
        None => None,
    };
    let engines = connect_both(&a.strawmann, &a.qdrant).await?;
    for eng in &engines {
        if a.skip_upload {
            let held = eng.count(&a.collection).await?;
            check_reusable(&eng.label, held, docs.len())?;
        } else {
            load_text_collection(eng, &a.collection, &a.field, params, &docs, 900).await?;
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let (k1, b) = (a.text.k1 as f32, a.text.b as f32);
    let mut tiers: Vec<TierOutcome> = Vec::new();

    // T0: the two refusals a text query has, answered with the same status.
    let probe = queries.first().map_or("alpha", String::as_str);
    let mut statuses = Vec::new();
    for eng in &engines {
        statuses.push((
            eng.text_query_status(&a.collection, None, probe).await,
            eng.text_query_status(&a.collection, Some("no_such_field"), probe)
                .await,
        ));
    }
    tiers.push(TierOutcome {
        tier: TextTier::RefusalStatuses,
        engine: TierEngine::Both,
        outcome: Outcome::of(statuses[0] == statuses[1] && statuses[0].0 != 0 && statuses[0].1 != 0),
        detail: format!(
            "no `using`: strawmann {} qdrant {}; field without a text index: strawmann {} qdrant {}",
            statuses[0].0, statuses[1].0, statuses[0].1, statuses[1].1
        ),
    });

    // T1 and T2 over the whole query set.
    let mut results = Vec::new();
    let mut strawmann_max_rel = 0.0f64;
    for eng in &engines {
        let got = eng
            .query_text(&a.collection, &a.field, &queries, a.limit as u64, k1, b)
            .await?;
        let c = text_tiers(
            &index,
            &queries,
            &truth.hits,
            &got,
            a.text.k1,
            a.text.b,
            None,
            &a,
        );
        let side = TierEngine::from(eng.kind().await?);
        if side == TierEngine::Strawmann {
            strawmann_max_rel = c.max_rel;
        }
        tiers.push(TierOutcome {
            tier: TextTier::ScoreValue,
            engine: side,
            outcome: Outcome::of(c.values_hold(a.value_epsilon)),
            detail: format!(
                "max relative |Δscore| {:.3e} (ε {:.0e}); {} points hold no query term{}",
                c.max_rel,
                a.value_epsilon,
                c.non_matching,
                c.nothing_note()
            ),
        });
        tiers.push(TierOutcome {
            tier: TextTier::TieAwareRank,
            engine: side,
            outcome: Outcome::of(c.ranks_hold()),
            detail: format!(
                "{} of {} queries outside the truth's score sequence{}",
                c.rank_mismatches,
                queries.len(),
                c.nothing_note()
            ),
        });
        results.push(got);
    }
    let same_order = results[0]
        .iter()
        .zip(&results[1])
        .filter(|(x, y)| x.ids == y.ids)
        .count();

    // Metamorphic, over the first queries: each against the oracle under the
    // same change.
    let mq: Vec<String> = queries
        .iter()
        .take(a.metamorphic_queries)
        .cloned()
        .collect();
    let doubled: Vec<String> = mq.iter().map(|q| format!("{q} {q}")).collect();
    let even = parity_filter("keyword_0");
    let even_only = |p: usize| p.is_multiple_of(2);
    let oracle =
        |k: f64, bb: f64, allowed: Option<&dyn Fn(usize) -> bool>| -> Vec<Vec<(u32, f64)>> {
            mq.iter()
                .map(|q| index.search(q, k, bb, a.limit, allowed))
                .collect()
        };
    let unfiltered = oracle(a.text.k1, a.text.b, None);
    let kept: Option<&dyn Fn(usize) -> bool> = Some(&even_only);
    let filtered = oracle(a.text.k1, a.text.b, kept);
    let b0 = oracle(2.0, 0.0, None);
    let k0 = oracle(0.0, a.text.b, None);
    for eng in &engines {
        let side = TierEngine::from(eng.kind().await?);
        let lim = a.limit as u64;
        let runs = [
            (
                TextTier::DuplicateTerms,
                eng.query_text(&a.collection, &a.field, &doubled, lim, k1, b)
                    .await?,
                &unfiltered,
                a.text.k1,
                a.text.b,
                None,
            ),
            (
                TextTier::FilterNarrows,
                eng.query_text_filtered(&a.collection, &a.field, &mq, lim, k1, b, Some(&even))
                    .await?,
                &filtered,
                a.text.k1,
                a.text.b,
                kept,
            ),
            (
                TextTier::LengthIgnored,
                eng.query_text(&a.collection, &a.field, &mq, lim, 2.0, 0.0)
                    .await?,
                &b0,
                2.0,
                0.0,
                None,
            ),
            (
                TextTier::IdfAlone,
                eng.query_text(&a.collection, &a.field, &mq, lim, 0.0, b)
                    .await?,
                &k0,
                0.0,
                a.text.b,
                None,
            ),
        ];
        for (name, got, want, kk, bb, allowed) in runs {
            let c = text_tiers(&index, &mq, want, &got, kk, bb, allowed, &a);
            tiers.push(TierOutcome {
                tier: name,
                engine: side,
                outcome: Outcome::of(c.holds(a.value_epsilon)),
                detail: format!(
                    "{} of {} queries off, max relative |Δscore| {:.3e}{}",
                    c.rank_mismatches,
                    mq.len(),
                    c.max_rel,
                    c.nothing_note()
                ),
            });
        }
    }
    // Delete then compare, last: it changes both collections. Every tenth
    // point goes; the oracle is rebuilt without them, rows unchanged.
    // strawmANN keeps exact statistics and is held to it; Qdrant's immutable
    // index keeps a deleted point's df until a rebuild (decisions.md), so its
    // line is reported and gates nothing.
    let gone: Vec<u64> = (0..docs.len() as u64).step_by(10).collect();
    let mut kept_docs = docs.clone();
    for &g in &gone {
        kept_docs[g as usize].clear();
    }
    let after = text::Bm25Index::build(params, &kept_docs);
    let after_truth: Vec<Vec<(u32, f64)>> = mq
        .iter()
        .map(|q| after.search(q, a.text.k1, a.text.b, a.limit, None))
        .collect();
    for eng in &engines {
        eng.delete_points(&a.collection, &gone).await?;
        let got = eng
            .query_text(&a.collection, &a.field, &mq, a.limit as u64, k1, b)
            .await?;
        let c = text_tiers(
            &after,
            &mq,
            &after_truth,
            &got,
            a.text.k1,
            a.text.b,
            None,
            &a,
        );
        let pass = c.holds(a.value_epsilon);
        let side = TierEngine::from(eng.kind().await?);
        let reported = side == TierEngine::Qdrant;
        tiers.push(TierOutcome {
            tier: TextTier::DeleteThenCompare,
            engine: side,
            outcome: if reported {
                Outcome::Reported
            } else {
                Outcome::of(pass)
            },
            detail: format!(
                "{} of {} points deleted; {} of {} queries off, max relative |Δscore| {:.3e}{}{}",
                gone.len(),
                docs.len(),
                c.rank_mismatches,
                mq.len(),
                c.max_rel,
                c.nothing_note(),
                match (reported, pass) {
                    (true, true) => "; agreed, reported only: Qdrant's immutable segments keep a deleted point's df until a rebuild",
                    (true, false) => "; reported only: Qdrant's immutable segments keep a deleted point's df until a rebuild",
                    _ => "",
                }
            ),
        });
    }

    // Semantic relevance, reported, not gated: two tied points may differ in
    // judgement, so a legitimate tie swap can move nDCG.
    let mut semantic = Vec::new();
    if let Some(qrels) = &qrels {
        for (eng, got) in engines.iter().zip(&results) {
            let s = relevance::evaluate_semantic(qrels, got, queries.len());
            semantic.push(serde_json::json!({ "engine": eng.label, "ndcg_at_10": s.ndcg_at_10, "mrr_at_10": s.mrr_at_10 }));
        }
    }

    let licenses = text_licenses(&tiers);
    for t in &tiers {
        println!("{}", text_tier_line(t));
    }
    println!(
        "engines agree on the exact order of {same_order}/{} queries (ties may differ)",
        queries.len()
    );
    for s in &semantic {
        println!("semantic: {s}");
    }
    // The build identity, as the vector differ reads it (`fullrun.py` sets all
    // three).
    let build = crate::build::BuildIdentity::from_env();
    if let Some(w) = build.warning() {
        eprintln!("{w}");
    }
    let conf = text::TextConformanceRow {
        dataset: &a.dataset,
        params,
        k1: a.text.k1,
        b: a.text.b,
        limit: a.limit,
        value_epsilon: a.value_epsilon,
        tie_epsilon: a.tie_epsilon,
        qdrant_version: &build.qdrant_version,
        strawmann_commit: &build.strawmann_commit,
        isa_build: &build.isa_build,
        corpus_checksum,
        query_checksum,
        tiers: &tiers,
    };
    for line in text_verdict_lines(&conf) {
        println!("{line}");
    }
    if let Some(path) = &a.json {
        let row = text_row_json(
            &conf,
            strawmann_max_rel,
            same_order,
            queries.len(),
            &semantic,
        );
        write_json(path, &row)?;
    }
    anyhow::ensure!(licenses, "text conformance failed");
    Ok(())
}

impl From<crate::engine::EngineKind> for TierEngine {
    fn from(k: crate::engine::EngineKind) -> TierEngine {
        match k {
            crate::engine::EngineKind::Strawmann => TierEngine::Strawmann,
            crate::engine::EngineKind::Qdrant => TierEngine::Qdrant,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `TextDifferRun` as the command line would give it.
    fn differ_run(extra: &[&str]) -> TextDifferRun {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            run: TextDifferRun,
        }
        let argv = ["t", "--corpus", "c", "--queries", "q", "--dataset", "d"];
        <Cli as clap::Parser>::try_parse_from(argv.iter().chain(extra))
            .unwrap()
            .run
    }

    #[test]
    fn a_query_set_that_returns_nothing_passes_no_text_tier() {
        let a = differ_run(&[]);
        let index = text::Bm25Index::build(a.text.params(), &[vec!["alpha beta".to_string()]]);
        let run = |queries: &[&str], got: &[relevance::Returned]| {
            let queries: Vec<String> = queries.iter().map(|q| (*q).to_string()).collect();
            let want: Vec<_> = queries
                .iter()
                .map(|q| index.search(q, 1.2, 0.75, 10, None))
                .collect();
            text_tiers(&index, &queries, &want, got, 1.2, 0.75, None, &a)
        };
        let none = relevance::Returned {
            ids: vec![],
            scores: vec![],
        };
        for c in [run(&[], &[]), run(&["zeta"], &[none])] {
            assert!(!c.values_hold(1e-5) && !c.ranks_hold() && !c.holds(1e-5));
            assert!(c.nothing_note().contains("nothing was compared"));
        }
        let hit = index.search("alpha", 1.2, 0.75, 10, None);
        let c = run(
            &["alpha"],
            &[relevance::Returned {
                ids: vec![0],
                scores: vec![hit[0].1],
            }],
        );
        assert!(c.holds(1e-5) && c.nothing_note().is_empty(), "{c:?}");
    }

    #[test]
    fn a_text_differ_over_no_query_or_no_depth_is_refused() {
        let dir = std::env::temp_dir().join(format!("text-differ-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (corpus, queries) = (dir.join("corpus.jsonl"), dir.join("queries.txt"));
        std::fs::write(&corpus, "{\"id\":\"a\",\"values\":[\"alpha\"]}\n").unwrap();
        let mut a = differ_run(&[]);
        a.text.corpus = corpus;
        a.text.queries = queries.clone();
        let load = |limit| {
            load_text_inputs(&a.text, None, limit, None)
                .err()
                .map(|e| e.to_string())
        };
        std::fs::write(&queries, "").unwrap();
        assert!(load(10).unwrap().contains("holds no query"));
        std::fs::write(&queries, "alpha\n").unwrap();
        assert!(load(0).unwrap().contains("--limit 0"));
        assert_eq!(load(10), None);
        let e = run_text_differ(differ_run(&["--metamorphic-queries", "0"])).unwrap_err();
        assert!(e.to_string().contains("--metamorphic-queries 0"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
