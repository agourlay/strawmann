//! `text-differ`: both engines' `text` queries against the BM25 oracle and each
//! other.

use super::scratch::{Scratch, run_name};
use super::text::{
    TextArgs, TextInputs, check_reusable, load_text_collection, load_text_inputs, parity_filter,
    read_judgements,
};
use crate::common::write_json;
use crate::engine::Engine;
use crate::report::{connect_both, text_row_json, text_tier_line, text_verdict_lines};
use crate::{relevance, text};
use qdrant_client::qdrant::Filter;
use std::path::PathBuf;
use text::{Outcome, RankingRule, TextTier, TierEngine, TierOutcome, text_licenses};

/// `text-differ`'s arguments.
#[derive(clap::Args)]
pub struct TextDifferRun {
    #[arg(long, default_value = "http://localhost:6344")]
    pub strawmann: String,
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant: String,
    /// The loaded collection `--skip-upload` queries. Without that flag the
    /// run loads collections of its own and removes them.
    #[arg(long, requires = "skip_upload")]
    pub collection: Option<String>,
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
    /// Query `--collection` as it is. The delete property removes a tenth of it.
    #[arg(long, requires = "collection")]
    pub skip_upload: bool,
    /// The corpus's name, which the row the sink records is bound to.
    /// Required: no file here is named after the corpus (`corpus.jsonl`), so
    /// there is nothing to infer it from, and an "unknown" row binds nothing.
    #[arg(long)]
    pub dataset: String,
    #[arg(long)]
    pub json: Option<PathBuf>,
}

impl TextDifferRun {
    /// The rule of the run's own queries. The metamorphic tiers change it.
    fn rule(&self) -> RankingRule<'static> {
        RankingRule {
            k1: self.text.k1,
            b: self.text.b,
            limit: self.limit,
            tie_epsilon: self.tie_epsilon,
            allowed: None,
        }
    }
}

/// One engine's rankings over a query set against the truth's.
#[derive(Debug, Default)]
struct RankingCheck {
    max_rel: f64,
    rank_mismatches: usize,
    non_matching: usize,
    /// Queries answered with fewer or more points than the truth holds: T1
    /// fails on them, as the vector T1 does.
    wrong_lengths: usize,
    /// Points returned and compared. With none, every other field is a clean
    /// zero, so no verdict passes on it.
    scored: usize,
}

impl RankingCheck {
    /// T1: every point asked for came back, holds a query term and scores the
    /// oracle's.
    fn values_hold(&self, value_epsilon: f64) -> bool {
        self.scored > 0
            && self.max_rel <= value_epsilon
            && self.non_matching == 0
            && self.wrong_lengths == 0
    }

    /// T2: every query's points are the truth's, ties apart.
    fn ranks_hold(&self) -> bool {
        self.scored > 0 && self.rank_mismatches == 0
    }

    fn holds(&self, value_epsilon: f64) -> bool {
        self.values_hold(value_epsilon) && self.ranks_hold()
    }

    /// The detail of a tier that judges both values and ranks at once.
    fn off_detail(&self, queries: usize) -> String {
        format!(
            "{} of {queries} queries off, max relative |Δscore| {:.3e}{}",
            self.rank_mismatches,
            self.max_rel,
            self.nothing_note()
        )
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
/// under `rule`.
fn text_tiers(
    index: &text::Bm25Index,
    queries: &[String],
    want: &[Vec<(u32, f64)>],
    got: &[relevance::Returned],
    rule: &RankingRule,
) -> RankingCheck {
    let mut out = RankingCheck::default();
    for (q, query) in queries.iter().enumerate() {
        let w = &want[q][..want[q].len().min(rule.limit)];
        let c = index.check_ranking(query, w, &got[q], rule);
        out.max_rel = out.max_rel.max(c.max_rel_delta);
        out.rank_mismatches += usize::from(c.rank_mismatch);
        out.non_matching += usize::from(c.non_matching);
        out.wrong_lengths += usize::from(got[q].ids.len() != w.len());
        out.scored += got[q].ids.len();
    }
    out
}

/// What the tiers of one run read.
struct TextDiffer<'a> {
    run: &'a TextDifferRun,
    collection: &'a str,
    engines: &'a [Engine; 2],
    inputs: &'a TextInputs,
}

/// The tiers run, with T1 and T2's rankings in `connect_both`'s order.
struct ScoredRun {
    tiers: Vec<TierOutcome>,
    results: Vec<Vec<relevance::Returned>>,
    strawmann_max_rel: f64,
}

/// One metamorphic property: the queries sent, the rule and filter they go
/// under, and the oracle's answer to the unchanged queries under that rule.
struct Metamorphic<'a> {
    tier: TextTier,
    sent: &'a [String],
    rule: RankingRule<'a>,
    filter: Option<&'a Filter>,
}

impl TextDiffer<'_> {
    /// The first queries, which the metamorphic tiers run over.
    fn metamorphic_queries(&self) -> &[String] {
        let queries = &self.inputs.queries;
        &queries[..queries.len().min(self.run.metamorphic_queries)]
    }

    /// `queries` on `eng` under `rule`, with `filter` the engine-side form of
    /// `rule.allowed`.
    #[allow(clippy::cast_possible_truncation)]
    async fn ask(
        &self,
        eng: &Engine,
        queries: &[String],
        rule: &RankingRule<'_>,
        filter: Option<&Filter>,
    ) -> anyhow::Result<Vec<relevance::Returned>> {
        eng.query_text_filtered(
            self.collection,
            &self.run.field,
            queries,
            rule.limit as u64,
            rule.k1 as f32,
            rule.b as f32,
            filter,
        )
        .await
    }

    /// T0: the two refusals a text query has, answered with the same status.
    async fn refusal_statuses(&self) -> anyhow::Result<TierOutcome> {
        let probe = self.inputs.queries.first().map_or("alpha", String::as_str);
        let collection = self.collection;
        let mut statuses = Vec::new();
        for eng in self.engines {
            statuses.push((
                eng.text_query_status(collection, None, probe).await?,
                eng.text_query_status(collection, Some("no_such_field"), probe)
                    .await?,
            ));
        }
        Ok(TierOutcome {
            tier: TextTier::RefusalStatuses,
            engine: TierEngine::Both,
            outcome: Outcome::of(
                statuses[0] == statuses[1] && statuses[0].0 != 0 && statuses[0].1 != 0,
            ),
            detail: format!(
                "no `using`: strawmann {} qdrant {}; field without a text index: strawmann {} qdrant {}",
                statuses[0].0, statuses[1].0, statuses[0].1, statuses[1].1
            ),
        })
    }

    /// T1 and T2 over the whole query set.
    async fn score_and_rank(&self) -> anyhow::Result<ScoredRun> {
        let TextInputs {
            queries,
            index,
            truth,
            ..
        } = self.inputs;
        let value_epsilon = self.run.value_epsilon;
        let rule = self.run.rule();
        let mut out = ScoredRun {
            tiers: Vec::new(),
            results: Vec::new(),
            strawmann_max_rel: 0.0,
        };
        for eng in self.engines {
            let got = self.ask(eng, queries, &rule, None).await?;
            let c = text_tiers(index, queries, &truth.hits, &got, &rule);
            let engine = TierEngine::from(eng.kind().await?);
            if engine == TierEngine::Strawmann {
                out.strawmann_max_rel = c.max_rel;
            }
            out.tiers.push(TierOutcome {
                tier: TextTier::ScoreValue,
                engine,
                outcome: Outcome::of(c.values_hold(value_epsilon)),
                detail: format!(
                    "max relative |Δscore| {:.3e} (ε {:.0e}); {} points hold no query term; {} lists of the wrong length{}",
                    c.max_rel,
                    value_epsilon,
                    c.non_matching,
                    c.wrong_lengths,
                    c.nothing_note()
                ),
            });
            out.tiers.push(TierOutcome {
                tier: TextTier::TieAwareRank,
                engine,
                outcome: Outcome::of(c.ranks_hold()),
                detail: format!(
                    "{} of {} queries outside the truth's score sequence{}",
                    c.rank_mismatches,
                    queries.len(),
                    c.nothing_note()
                ),
            });
            out.results.push(got);
        }
        Ok(out)
    }

    /// Each metamorphic property against the oracle under the same change.
    async fn metamorphic(&self) -> anyhow::Result<Vec<TierOutcome>> {
        let index = &self.inputs.index;
        let queries = self.metamorphic_queries();
        let doubled: Vec<String> = queries.iter().map(|q| format!("{q} {q}")).collect();
        let even = parity_filter("keyword_0");
        let even_only = |p: usize| p.is_multiple_of(2);
        let rule = self.run.rule();
        let plain = |tier, rule| Metamorphic {
            tier,
            sent: queries,
            rule,
            filter: None,
        };
        let properties = [
            Metamorphic {
                sent: &doubled,
                ..plain(TextTier::DuplicateTerms, rule)
            },
            Metamorphic {
                filter: Some(&even),
                ..plain(
                    TextTier::FilterNarrows,
                    RankingRule {
                        allowed: Some(&even_only),
                        ..rule
                    },
                )
            },
            plain(
                TextTier::LengthIgnored,
                RankingRule {
                    k1: 2.0,
                    b: 0.0,
                    ..rule
                },
            ),
            plain(TextTier::IdfAlone, RankingRule { k1: 0.0, ..rule }),
        ];
        let wants = properties
            .each_ref()
            .map(|p| oracle_rankings(index, queries, &p.rule));
        let mut tiers = Vec::new();
        for eng in self.engines {
            let engine = TierEngine::from(eng.kind().await?);
            for (p, want) in properties.iter().zip(&wants) {
                let got = self.ask(eng, p.sent, &p.rule, p.filter).await?;
                let c = text_tiers(index, queries, want, &got, &p.rule);
                tiers.push(TierOutcome {
                    tier: p.tier,
                    engine,
                    outcome: Outcome::of(c.holds(self.run.value_epsilon)),
                    detail: c.off_detail(queries.len()),
                });
            }
        }
        Ok(tiers)
    }

    /// Delete then compare, last: it changes both collections. Every tenth
    /// point goes; the oracle is rebuilt without them, rows unchanged.
    /// strawmANN keeps exact statistics and is held to it; Qdrant's immutable
    /// index keeps a deleted point's df until a rebuild (decisions.md), so its
    /// line is reported and gates nothing.
    async fn delete_then_compare(&self) -> anyhow::Result<Vec<TierOutcome>> {
        let docs = &self.inputs.docs;
        let queries = self.metamorphic_queries();
        let rule = self.run.rule();
        let gone: Vec<u64> = (0..docs.len() as u64).step_by(10).collect();
        let mut kept_docs = docs.clone();
        for &g in &gone {
            kept_docs[g as usize].clear();
        }
        let after = text::Bm25Index::build(self.run.text.params(), &kept_docs);
        let want = oracle_rankings(&after, queries, &rule);
        let mut tiers = Vec::new();
        for eng in self.engines {
            eng.delete_points(self.collection, &gone).await?;
            let got = self.ask(eng, queries, &rule, None).await?;
            let c = text_tiers(&after, queries, &want, &got, &rule);
            let pass = c.holds(self.run.value_epsilon);
            let engine = TierEngine::from(eng.kind().await?);
            let reported = engine == TierEngine::Qdrant;
            tiers.push(TierOutcome {
                tier: TextTier::DeleteThenCompare,
                engine,
                outcome: if reported {
                    Outcome::Reported
                } else {
                    Outcome::of(pass)
                },
                detail: format!(
                    "{} of {} points deleted; {}{}",
                    gone.len(),
                    docs.len(),
                    c.off_detail(queries.len()),
                    match (reported, pass) {
                        (true, true) => "; agreed, reported only: Qdrant's immutable segments keep a deleted point's df until a rebuild",
                        (true, false) => "; reported only: Qdrant's immutable segments keep a deleted point's df until a rebuild",
                        _ => "",
                    }
                ),
            });
        }
        Ok(tiers)
    }
}

/// Every tier in order, over collections `scratch` owns unless the run names a
/// loaded one.
async fn run_text_tiers(
    scratch: &mut Scratch<'_>,
    a: &TextDifferRun,
    inputs: &TextInputs,
) -> anyhow::Result<ScoredRun> {
    let engines = scratch.engines;
    let collection = a.collection.clone().unwrap_or_else(run_name);
    for eng in engines {
        if a.skip_upload {
            let held = eng.count(&collection).await?;
            check_reusable(&eng.label, held, inputs.docs.len())?;
        } else {
            scratch.own(eng, &collection);
            let params = a.text.params();
            load_text_collection(eng, &collection, &a.field, params, &inputs.docs, 900).await?;
        }
    }
    let differ = TextDiffer {
        run: a,
        collection: &collection,
        engines,
        inputs,
    };
    let mut tiers = vec![differ.refusal_statuses().await?];
    let mut scored = differ.score_and_rank().await?;
    tiers.append(&mut scored.tiers);
    tiers.extend(differ.metamorphic().await?);
    tiers.extend(differ.delete_then_compare().await?);
    Ok(ScoredRun { tiers, ..scored })
}

/// The oracle's ranking of each query under `rule`.
fn oracle_rankings(
    index: &text::Bm25Index,
    queries: &[String],
    rule: &RankingRule,
) -> Vec<Vec<(u32, f64)>> {
    queries
        .iter()
        .map(|q| index.search(q, rule.k1, rule.b, rule.limit, rule.allowed))
        .collect()
}

#[tokio::main(flavor = "multi_thread")]
pub async fn run_text_differ(a: TextDifferRun) -> anyhow::Result<()> {
    anyhow::ensure!(
        a.metamorphic_queries > 0,
        "--metamorphic-queries 0 would pass the metamorphic tiers on nothing"
    );
    let inputs = load_text_inputs(&a.text, a.truth.as_deref(), a.limit, None)?;
    let queries = inputs.queries.len();
    let params = a.text.params();
    // Before the upload, which a bad file would otherwise waste.
    let qrels = match &a.qrels {
        Some(p) => Some(read_judgements(p, queries, &a.text.queries)?),
        None => None,
    };
    let engines = connect_both(&a.strawmann, &a.qdrant).await?;
    let mut scratch = Scratch::new(&engines);
    let ran = run_text_tiers(&mut scratch, &a, &inputs).await;
    scratch.cleanup().await;
    let scored = ran?;
    let tiers = &scored.tiers;
    let same_order = scored.results[0]
        .iter()
        .zip(&scored.results[1])
        .filter(|(x, y)| x.ids == y.ids)
        .count();

    // Semantic relevance, reported, not gated: two tied points may differ in
    // judgement, so a legitimate tie swap can move nDCG.
    let mut semantic = Vec::new();
    if let Some(qrels) = &qrels {
        for (eng, got) in engines.iter().zip(&scored.results) {
            let s = relevance::evaluate_semantic(qrels, got, queries);
            semantic.push(serde_json::json!({ "engine": eng.label, "ndcg_at_10": s.ndcg_at_10, "mrr_at_10": s.mrr_at_10 }));
        }
    }

    let licenses = text_licenses(tiers);
    for t in tiers {
        println!("{}", text_tier_line(t));
    }
    println!(
        "engines agree on the exact order of {same_order}/{queries} queries (ties may differ)"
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
        corpus_checksum: inputs.corpus_checksum,
        query_checksum: inputs.query_checksum,
        tiers,
    };
    for line in text_verdict_lines(&conf) {
        println!("{line}");
    }
    if let Some(path) = &a.json {
        let row = text_row_json(
            &conf,
            scored.strawmann_max_rel,
            same_order,
            queries,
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
    fn try_differ_run(extra: &[&str]) -> Result<TextDifferRun, clap::Error> {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            run: TextDifferRun,
        }
        let argv = ["t", "--corpus", "c", "--queries", "q", "--dataset", "d"];
        <Cli as clap::Parser>::try_parse_from(argv.iter().chain(extra)).map(|c| c.run)
    }

    fn differ_run(extra: &[&str]) -> TextDifferRun {
        try_differ_run(extra).unwrap()
    }

    #[test]
    fn a_query_set_that_returns_nothing_passes_no_text_tier() {
        let a = differ_run(&[]);
        let rule = a.rule();
        let index = text::Bm25Index::build(a.text.params(), &[vec!["alpha beta".to_string()]]);
        let run = |queries: &[&str], got: &[relevance::Returned]| {
            let queries: Vec<String> = queries.iter().map(|q| (*q).to_string()).collect();
            let want: Vec<_> = queries
                .iter()
                .map(|q| index.search(q, 1.2, 0.75, 10, None))
                .collect();
            text_tiers(&index, &queries, &want, got, &rule)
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
    fn a_run_names_a_collection_only_to_reuse_it() {
        // Anything else is the run's own, under `run_name`, and is removed.
        assert_eq!(differ_run(&[]).collection, None);
        let kept = differ_run(&["--skip-upload", "--collection", "bench15"]);
        assert_eq!(kept.collection.as_deref(), Some("bench15"));
        for alone in [&["--skip-upload"][..], &["--collection", "bench15"]] {
            assert!(try_differ_run(alone).is_err(), "{alone:?}");
        }
    }

    #[test]
    fn a_list_of_the_wrong_length_fails_the_value_tier() {
        let a = differ_run(&[]);
        let docs = vec![vec!["alpha".to_string()]; 3];
        let index = text::Bm25Index::build(a.text.params(), &docs);
        let queries = ["alpha".to_string()];
        let want = vec![index.search("alpha", 1.2, 0.75, 10, None)];
        let run = |n: usize| {
            let got = relevance::Returned {
                ids: want[0][..n].iter().map(|h| h.0).collect(),
                scores: want[0][..n].iter().map(|h| h.1).collect(),
            };
            text_tiers(&index, &queries, &want, &[got], &a.rule())
        };
        assert!(run(3).values_hold(1e-5));
        let c = run(1);
        assert!(!c.values_hold(1e-5) && c.wrong_lengths == 1, "{c:?}");
        // A point more than the truth holds, with the oracle's own score.
        let mut long = want.clone();
        let extra = long[0].pop().unwrap();
        let got = relevance::Returned {
            ids: want[0].iter().map(|h| h.0).collect(),
            scores: want[0].iter().map(|h| h.1).collect(),
        };
        let c = text_tiers(&index, &queries, &long, &[got], &a.rule());
        assert_eq!((c.max_rel, c.non_matching), (0.0, 0), "{extra:?}");
        assert!(!c.values_hold(1e-5) && c.wrong_lengths == 1, "{c:?}");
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
