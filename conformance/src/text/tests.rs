use super::files::checksum_bytes;
use super::*;

fn outcome(tier: TextTier, engine: TierEngine, pass: bool) -> TierOutcome {
    TierOutcome {
        tier,
        engine,
        outcome: Outcome::of(pass),
        detail: String::new(),
    }
}

fn row(tiers: &[TierOutcome]) -> TextConformanceRow<'_> {
    TextConformanceRow {
        dataset: "scifact",
        params: all_on(),
        k1: DEFAULT_K1,
        b: DEFAULT_B,
        limit: 10,
        value_epsilon: 1e-5,
        tie_epsilon: 1e-5,
        qdrant_version: "1.19.3-dev",
        strawmann_commit: "99e284a",
        isa_build: "native",
        corpus_checksum: 1,
        query_checksum: 2,
        tiers,
    }
}

#[test]
fn a_text_row_licenses_perf_from_strawmanns_t1_and_named_builds() {
    let full = [
        outcome(TextTier::RefusalStatuses, TierEngine::Both, true),
        outcome(TextTier::ScoreValue, TierEngine::Strawmann, true),
        outcome(TextTier::TieAwareRank, TierEngine::Strawmann, true),
        outcome(TextTier::ScoreValue, TierEngine::Qdrant, false),
    ];
    let r = row(&full);
    assert_eq!(r.tier_reached(), Some(TextTier::TieAwareRank));
    assert!(
        r.licenses_perf(),
        "Qdrant's own tiers license nothing about strawmANN"
    );

    let t2_failed = [
        outcome(TextTier::RefusalStatuses, TierEngine::Both, true),
        outcome(TextTier::ScoreValue, TierEngine::Strawmann, true),
        outcome(TextTier::TieAwareRank, TierEngine::Strawmann, false),
    ];
    assert_eq!(row(&t2_failed).tier_reached(), Some(TextTier::ScoreValue));
    assert!(row(&t2_failed).licenses_perf());

    let t1_failed = [
        outcome(TextTier::RefusalStatuses, TierEngine::Both, true),
        outcome(TextTier::ScoreValue, TierEngine::Strawmann, false),
        outcome(TextTier::TieAwareRank, TierEngine::Strawmann, true),
    ];
    assert_eq!(
        row(&t1_failed).tier_reached(),
        Some(TextTier::RefusalStatuses)
    );
    assert!(!row(&t1_failed).licenses_perf());

    let mut anonymous = row(&full);
    anonymous.strawmann_commit = crate::build::COMMIT_UNSET;
    assert!(!anonymous.licenses_perf());
}

#[test]
fn a_text_rows_hash_moves_with_every_outcome_and_build() {
    let pass = [outcome(TextTier::ScoreValue, TierEngine::Strawmann, true)];
    let fail = [outcome(TextTier::ScoreValue, TierEngine::Strawmann, false)];
    let base = row(&pass).hash();
    // The value itself: rows already published carry it. Rows before
    // 2026-12-14 carry 0xc275_a308_e400_f11b, from before the strings
    // were length-prefixed (`Fnv1a::write_str`).
    assert_eq!(base, 0x9f63_eacb_455d_fb16);
    assert_eq!(base, row(&pass).hash());
    assert_ne!(base, row(&fail).hash());
    let mut other = row(&pass);
    other.qdrant_version = "1.19.4";
    assert_ne!(base, other.hash());
    let mut other = row(&pass);
    other.b = 0.0;
    assert_ne!(base, other.hash());
}

#[test]
fn parity_alternates_from_keyword_0() {
    assert_eq!(
        (parity_of(0), parity_of(1), parity_of(2)),
        ("keyword_0", "keyword_1", "keyword_0")
    );
}

#[test]
fn a_filtered_truth_keeps_the_whole_corpus_statistics() {
    let docs: Vec<Vec<String>> = ["apple pie", "apple", "apple tart", "banana"]
        .iter()
        .map(|s| vec![(*s).to_string()])
        .collect();
    let settings = Bm25Settings {
        params: TextParams::default(),
        k1: DEFAULT_K1,
        b: DEFAULT_B,
        limit: 10,
    };
    let index = Bm25Index::build(settings.params, &docs);
    let queries = vec!["apple".to_string()];
    let even = |p: usize| parity_of(p) == "keyword_0";
    let t = Bm25Truth::from_index(&index, settings, 0, &queries, 0, Some(&even));
    let ids: Vec<u32> = t.hits[0].iter().map(|h| h.0).collect();
    assert_eq!(ids, [0, 2]);
    let whole = Bm25Truth::from_index(&index, settings, 0, &queries, 0, None);
    let score_of = |id| whole.hits[0].iter().find(|h| h.0 == id).unwrap().1;
    assert_eq!(t.hits[0][0].1, score_of(0));
}

fn all_on() -> TextParams {
    TextParams {
        lowercase: true,
        english_stopwords: true,
        english_stemmer: true,
    }
}

#[test]
fn the_word_tokenizer_splits_on_anything_not_alphanumeric() {
    let t = Tokenizer::new(TextParams::default());
    assert_eq!(
        t.tokens("Hello, World! foo_bar x42 -- naïve café"),
        ["hello", "world", "foo", "bar", "x42", "naïve", "café"]
    );
    // Unicode alphanumerics stay whole, as `char::is_alphanumeric` keeps them.
    assert_eq!(t.tokens("日本語 Ⅻ"), ["日本語", "ⅻ"]);
    let cased = Tokenizer::new(TextParams {
        lowercase: false,
        ..TextParams::default()
    });
    assert_eq!(cased.tokens("Hello hello"), ["Hello", "hello"]);
}

#[test]
fn a_token_is_cut_to_1024_characters() {
    let t = Tokenizer::new(TextParams {
        english_stopwords: false,
        english_stemmer: false,
        ..all_on()
    });
    let long = "É".repeat(MAX_TOKEN_CHARS + 1);
    assert_eq!(
        t.tokens(&format!("{long} tail")),
        ["é".repeat(MAX_TOKEN_CHARS), "tail".to_string()]
    );
}

#[test]
fn stopwords_are_dropped_before_stemming() {
    let t = Tokenizer::new(all_on());
    assert_eq!(
        t.tokens("The runners were running to THE dogs"),
        ["runner", "run", "dog"]
    );
    // "being" is a stopword and is dropped; "beings" is not, so it is stemmed,
    // and its stem may be one: the check came first, as in Qdrant.
    let beings = t.tokens("beings being");
    assert_eq!(beings.len(), 1, "{beings:?}");
    assert_eq!(
        beings[0],
        rust_stemmers::Stemmer::create(rust_stemmers::Algorithm::English).stem("beings")
    );
}

#[test]
fn a_query_counts_each_term_once() {
    let t = Tokenizer::new(all_on());
    assert_eq!(t.query_terms("dog dogs Dog cat"), ["dog", "cat"]);
}

fn corpus() -> Bm25Index {
    let docs = vec![
        vec!["alpha beta".to_string()],
        vec!["alpha alpha gamma delta".to_string()],
        vec![],
        vec!["beta".to_string(), "gamma gamma".to_string()],
        vec!["the and of".to_string()],
    ];
    Bm25Index::build(all_on(), &docs)
}

#[test]
fn an_array_of_values_without_tokens_is_not_a_document() {
    let docs = vec![
        vec!["alpha".to_string()],
        vec![String::new(), "the".to_string()],
        vec!["the".to_string()],
        vec![String::new()],
    ];
    let idx = Bm25Index::build(all_on(), &docs);
    // Points 1 to 3 tokenize to nothing, an array of two values (point 1)
    // included, as in Qdrant since 8cec8ad (qdrant/qdrant#11016).
    assert_eq!(idx.documents(), 1);
    assert_eq!(idx.avgdl(), Some(1.0));
}

#[test]
fn statistics_count_documents_with_tokens_and_concatenate_arrays() {
    let idx = corpus();
    // Point 2 has no values, and point 4 only stopwords: neither is a document.
    assert_eq!(idx.documents(), 3);
    // 2 + 4 + 3 tokens over 3 documents; point 3's array is one document of 3.
    assert_eq!(idx.avgdl(), Some(3.0));
    let n = 3.0_f64;
    assert!((idx.idf("alpha") - ((n - 2.0 + 0.5) / 2.5 + 1.0).ln()).abs() < 1e-15);
    assert!((idx.idf("delta") - ((n - 1.0 + 0.5) / 1.5 + 1.0).ln()).abs() < 1e-15);
}

#[test]
fn scores_are_lucene_bm25_by_hand() {
    let idx = corpus();
    let (k1, b) = (DEFAULT_K1, DEFAULT_B);
    let terms = idx.tokenizer.query_terms("alpha gamma");
    // Point 1: tf(alpha) = 2, tf(gamma) = 1, len 4, avgdl 3.
    let norm = k1 * (1.0 - b + b * 4.0 / 3.0);
    let want = idx.idf("alpha") * 2.0 * (k1 + 1.0) / (2.0 + norm)
        + idx.idf("gamma") * 1.0 * (k1 + 1.0) / (1.0 + norm);
    assert!((idx.score(1, &terms, k1, b) - want).abs() < 1e-12);
    // b = 0 ignores length, and k1 = 0 leaves the idf alone.
    let flat = idx.idf("alpha") * 2.0 * (k1 + 1.0) / (2.0 + k1)
        + idx.idf("gamma") * (k1 + 1.0) / (1.0 + k1);
    assert!((idx.score(1, &terms, k1, 0.0) - flat).abs() < 1e-12);
    assert!((idx.score(1, &terms, 0.0, b) - (idx.idf("alpha") + idx.idf("gamma"))).abs() < 1e-12);
}

#[test]
fn search_is_or_exact_and_filtered_without_moving_statistics() {
    let idx = corpus();
    let got = idx.search("gamma delta", DEFAULT_K1, DEFAULT_B, 10, None);
    let ids: Vec<u32> = got.iter().map(|h| h.0).collect();
    // Points holding either term, best first; point 0 holds neither.
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&1) && ids.contains(&3));
    assert!(got[0].1 >= got[1].1);
    // A filter narrows the candidates; the survivors' scores do not move.
    let only_three = |p: usize| p == 3;
    let filtered = idx.search("gamma delta", DEFAULT_K1, DEFAULT_B, 10, Some(&only_three));
    let three = got.iter().find(|h| h.0 == 3).unwrap();
    assert_eq!(filtered, vec![*three]);
    // A duplicated query term scores as one.
    assert_eq!(
        idx.search("gamma gamma delta", DEFAULT_K1, DEFAULT_B, 10, None),
        got
    );
    // An all-stopword query matches nothing.
    assert!(
        idx.search("the of", DEFAULT_K1, DEFAULT_B, 10, None)
            .is_empty()
    );
}

#[test]
fn agreement_scores_every_returned_point_against_the_oracle() {
    use crate::score::Returned;
    let docs: Vec<Vec<String>> = ["a b", "a a c", "b c", "c", "d"]
        .iter()
        .map(|s| vec![(*s).to_string()])
        .collect();
    let settings = Bm25Settings {
        params: TextParams::default(),
        k1: DEFAULT_K1,
        b: DEFAULT_B,
        limit: 2,
    };
    let qs = vec!["a c".to_string()];
    let truth = Bm25Truth::compute(settings, &docs, 0, &qs, 0);
    let index = Bm25Index::build(TextParams::default(), &docs);
    let want = &truth.hits[0];
    // An engine that returns the truth, in f32: exact order, deltas at f32.
    let exact = Returned {
        ids: want.iter().map(|h| h.0).collect(),
        scores: want.iter().map(|h| f64::from(h.1 as f32)).collect(),
    };
    let a = agreement(&index, &truth, &qs, &[exact], 2, 1e-6, None);
    assert_eq!((a.exact_order, a.short_lists, a.non_matching), (1, 0, 0));
    assert!((a.recall - 1.0).abs() < 1e-12);
    assert!(a.max_rel_delta < 1e-6 && a.max_rel_delta > 0.0);
    // The delta statistics: max and nearest-rank p99 of |Δ| and of
    // |Δ| / oracle, over the scored points.
    let off = Returned {
        ids: want.iter().map(|h| h.0).collect(),
        scores: want
            .iter()
            .enumerate()
            .map(|(i, h)| h.1 + 0.01 * (i + 1) as f64)
            .collect(),
    };
    let abs: Vec<f64> = off
        .scores
        .iter()
        .zip(want)
        .map(|(s, h)| (s - h.1).abs())
        .collect();
    let rel: Vec<f64> = abs.iter().zip(want).map(|(d, h)| d / h.1).collect();
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let a = agreement(&index, &truth, &qs, &[off], 2, 1e-6, None);
    assert_eq!(a.scored_points, 2);
    assert_eq!((a.max_abs_delta, a.p99_abs_delta), (max(&abs), max(&abs)));
    assert_eq!((a.max_rel_delta, a.p99_rel_delta), (max(&rel), max(&rel)));
    let empty = Returned {
        ids: Vec::new(),
        scores: Vec::new(),
    };
    let none = agreement(&index, &truth, &qs, &[empty], 2, 1e-6, None);
    assert_eq!(
        (none.scored_points, none.max_abs_delta, none.p99_rel_delta),
        (0, 0.0, 0.0)
    );
    // One wrong point, one that holds no query term, and a short list.
    let wrong = Returned {
        ids: vec![want[0].0, 4],
        scores: vec![want[0].1, 1.0],
    };
    let a = agreement(&index, &truth, &qs, &[wrong], 2, 1e-6, None);
    assert_eq!((a.exact_order, a.non_matching), (0, 1));
    assert!((a.recall - 0.5).abs() < 1e-12);
    let short = Returned {
        ids: vec![want[0].0],
        scores: vec![want[0].1],
    };
    assert_eq!(
        agreement(&index, &truth, &qs, &[short], 2, 1e-6, None).short_lists,
        1
    );
    // The truth's first point returned twice is one hit of two, not two.
    let twice = Returned {
        ids: vec![want[0].0, want[0].0],
        scores: vec![want[0].1, want[0].1],
    };
    let a = agreement(&index, &truth, &qs, &[twice], 2, 1e-6, None);
    assert!((a.recall - 0.5).abs() < 1e-12, "{}", a.recall);
    // No query with a truth to recall is no measurement, not recall 1.
    assert!(
        agreement(&index, &truth, &[], &[], 2, 1e-6, None)
            .recall
            .is_nan()
    );
}

fn rule(allowed: Option<&dyn Fn(usize) -> bool>) -> RankingRule<'_> {
    RankingRule {
        k1: DEFAULT_K1,
        b: DEFAULT_B,
        limit: 10,
        tie_epsilon: 1e-9,
        allowed,
    }
}

#[test]
fn a_ranking_check_accepts_ties_reordered_and_nothing_else() {
    use crate::score::Returned;
    // Points 0 and 1 tie, point 2 scores lower.
    let docs: Vec<Vec<String>> = ["a b", "a c", "a d d d"]
        .iter()
        .map(|s| vec![(*s).to_string()])
        .collect();
    let idx = Bm25Index::build(TextParams::default(), &docs);
    let want = idx.search("a", DEFAULT_K1, DEFAULT_B, 3, None);
    let as_ret = |ids: &[u32]| Returned {
        ids: ids.to_vec(),
        scores: ids
            .iter()
            .map(|&i| idx.score(i as usize, &["a".to_string()], DEFAULT_K1, DEFAULT_B))
            .collect(),
    };
    let check = |ids: &[u32]| idx.check_ranking("a", &want, &as_ret(ids), &rule(None));
    assert!(!check(&[0, 1, 2]).rank_mismatch);
    assert!(
        !check(&[1, 0, 2]).rank_mismatch,
        "a tie may come back either way"
    );
    assert!(check(&[2, 0, 1]).rank_mismatch, "not a tie");
    assert!(check(&[0, 1]).rank_mismatch, "a point missing");
    let off = Returned {
        ids: vec![0, 1, 2],
        scores: as_ret(&[0, 1, 2]).scores.iter().map(|s| s * 1.01).collect(),
    };
    let c = idx.check_ranking("a", &want, &off, &rule(None));
    assert!(!c.rank_mismatch && (c.max_rel_delta - 0.01).abs() < 1e-9);
    // Point 0 twice carries the truth's scores and is not its points.
    assert!(check(&[0, 0, 2]).rank_mismatch, "a point returned twice");
}

#[test]
fn a_filtered_out_point_that_ties_is_no_answer() {
    // Every document ties, and the filter keeps the even rows.
    let docs = vec![vec!["a".to_string()]; 4];
    let idx = Bm25Index::build(TextParams::default(), &docs);
    let even = |p: usize| p.is_multiple_of(2);
    let settings = Bm25Settings {
        params: TextParams::default(),
        k1: DEFAULT_K1,
        b: DEFAULT_B,
        limit: 2,
    };
    let qs = vec!["a".to_string()];
    let truth = Bm25Truth::from_index(&idx, settings, 0, &qs, 0, Some(&even));
    let score = truth.hits[0][0].1;
    let run = |ids: &[u32]| {
        let got = crate::score::Returned {
            ids: ids.to_vec(),
            scores: vec![score; ids.len()],
        };
        let c = idx.check_ranking("a", &truth.hits[0], &got, &rule(Some(&even)));
        let a = agreement(&idx, &truth, &qs, &[got], 2, 1e-6, Some(&even));
        (c.rank_mismatch, a.recall)
    };
    assert_eq!(run(&[2, 0]), (false, 1.0));
    assert_eq!(run(&[0, 1]), (true, 0.5));
}

#[test]
fn a_point_past_a_filters_whole_truth_is_counted() {
    // Two of four documents pass the filter, so a page of three holds one
    // that does not, and recall reads 1.
    let docs = vec![vec!["a".to_string()]; 4];
    let idx = Bm25Index::build(TextParams::default(), &docs);
    let even = |p: usize| p.is_multiple_of(2);
    let settings = Bm25Settings {
        params: TextParams::default(),
        k1: DEFAULT_K1,
        b: DEFAULT_B,
        limit: 3,
    };
    let qs = vec!["a".to_string()];
    let truth = Bm25Truth::from_index(&idx, settings, 0, &qs, 0, Some(&even));
    let score = truth.hits[0][0].1;
    let run = |ids: &[u32]| {
        let got = crate::score::Returned {
            ids: ids.to_vec(),
            scores: vec![score; ids.len()],
        };
        let a = agreement(&idx, &truth, &qs, &[got], 3, 1e-6, Some(&even));
        (a.recall, a.excess)
    };
    assert_eq!(run(&[0, 2]), (1.0, 0));
    assert_eq!(run(&[0, 2, 1]), (1.0, 1));
}

#[test]
fn qrels_read_in_row_space_and_a_bad_line_is_named() {
    let dir = std::env::temp_dir().join(format!("bm25-qrels-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("qrels.tsv");
    std::fs::write(&path, "0\t7\t1\n1\t2\t2\n").unwrap();
    let (q, _) = read_qrels(&path).unwrap();
    assert_eq!(
        q.iter()
            .map(|x| (x.query, x.doc, x.grade))
            .collect::<Vec<_>>(),
        [(0, 7, 1), (1, 2, 2)]
    );
    std::fs::write(&path, "0\t7\t1\n0\tseven\t1\n").unwrap();
    let err = read_qrels(&path).err().unwrap();
    assert!(format!("{err:#}").contains("line 2"), "{err:#}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_truth_reads_its_files_in_row_order_and_names_them() {
    let dir = std::env::temp_dir().join(format!("bm25-truth-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.jsonl");
    std::fs::write(
        &corpus,
        "{\"id\": \"d7\", \"values\": [\"Alpha\", \"beta beta\"]}\n\
         {\"id\": 3, \"values\": []}\n\
         {\"id\": \"d9\", \"values\": [\"beta gamma\"]}\n",
    )
    .unwrap();
    let queries = dir.join("queries.txt");
    std::fs::write(&queries, "beta\n\nalpha gamma\n").unwrap();
    let (docs, cc) = read_corpus(&corpus).unwrap();
    let (qs, qc) = read_queries(&queries).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(qs, ["beta", "", "alpha gamma"]);
    let settings = Bm25Settings {
        params: TextParams::default(),
        k1: DEFAULT_K1,
        b: DEFAULT_B,
        limit: 10,
    };
    let truth = Bm25Truth::compute(settings, &docs, cc, &qs, qc);
    assert_eq!(truth.documents, 2);
    assert_eq!(
        truth.hits[0].iter().map(|h| h.0).collect::<Vec<_>>(),
        [0, 2]
    );
    assert!(truth.hits[1].is_empty());
    assert_eq!(truth.hits[2].len(), 2);
    let bytes = std::fs::read(&corpus).unwrap();
    assert_eq!(
        truth.corpus_checksum,
        format!("{:x}", checksum_bytes(&bytes))
    );
    // A malformed line is named, not skipped.
    std::fs::write(&corpus, "{\"id\": 1, \"values\": [\"a\"]}\nnot json\n").unwrap();
    let err = read_corpus(&corpus).err().unwrap();
    assert!(format!("{err:#}").contains("line 2"), "{err:#}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every recorded row is bound to its tiers' names, so a respelt one would make
/// an old row's hash unreproducible.
#[test]
fn the_tier_names_and_the_row_hash_are_the_recorded_ones() {
    let names = [
        (TextTier::RefusalStatuses, "T0 refusal statuses"),
        (TextTier::ScoreValue, "T1 score value"),
        (TextTier::TieAwareRank, "T2 tie-aware rank"),
        (TextTier::DuplicateTerms, "M duplicate query terms"),
        (TextTier::FilterNarrows, "M filter narrows, statistics stay"),
        (TextTier::LengthIgnored, "M b = 0 ignores length"),
        (TextTier::IdfAlone, "M k1 = 0 is idf alone"),
        (TextTier::DeleteThenCompare, "M delete then compare"),
    ];
    for (tier, name) in names {
        assert_eq!(tier.as_str(), name);
    }
    let tiers = names.map(|(t, _)| outcome(t, TierEngine::Both, true));
    assert_eq!(row(&tiers).hash(), 2_684_904_294_089_927_940);
}
