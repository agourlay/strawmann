use super::*;
use crate::oracle::Judgement;
use crate::relevance::evaluate;
use crate::score::Returned;
use serde_json::json;

fn parse(v: Value) -> Result<Option<Conditions>, String> {
    parse_conditions(Some(&v))
}

#[test]
fn payloads_refuse_a_blank_line_between_rows() {
    let dir = std::env::temp_dir().join(format!("payloads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("payloads.jsonl");
    std::fs::write(&p, "{\"a\":0}\n{\"a\":1}\n\n").unwrap();
    assert_eq!(read_payloads(&p).unwrap().len(), 2);
    std::fs::write(&p, "{\"a\":0}\n\n{\"a\":1}\n").unwrap();
    let e = read_payloads(&p).unwrap_err().to_string();
    assert!(
        e.ends_with("payloads.jsonl:2: a blank line between rows would shift every later row's id"),
        "{e}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

fn eps() -> Epsilon {
    crate::score::tolerance::default_epsilon(Metric::Cosine, 2).0
}

#[test]
fn an_absent_or_empty_condition_is_an_unfiltered_query() {
    assert_eq!(parse_conditions(None), Ok(None));
    assert_eq!(parse(Value::Null), Ok(None));
    assert_eq!(parse(json!({})), Ok(None));
    assert_eq!(parse(json!({"and": []})), Ok(None));
}

#[test]
fn match_values_keep_their_type_and_whitespace_stays_a_keyword() {
    let c = parse(json!({"and": [
        {"colour": {"match": {"value": "Light Orange"}}},
        {"n": {"match": {"value": 87}}},
        {"b": {"match": {"value": true}}},
    ]}))
    .unwrap()
    .unwrap();
    assert_eq!(
        c.to_filter(),
        Filter {
            must: vec![
                Condition::matches("colour", MatchValue::Keyword("Light Orange".into())),
                Condition::matches("n", MatchValue::Integer(87)),
                Condition::matches("b", MatchValue::Boolean(true)),
            ],
            ..Default::default()
        }
    );
    // The trap the explicit `Keyword` avoids: the client's own conversion
    // makes the same string a full-text match.
    assert_eq!(
        MatchValue::from("Light Orange".to_string()),
        MatchValue::Text("Light Orange".into())
    );
}

#[test]
fn match_any_and_range_map_and_or_becomes_should() {
    let c = parse(json!({
        "and": [{"t": {"match_any": {"any": ["x", "y z"]}}}],
        "or": [
            {"i": {"match_any": {"any": [1, 2]}}},
            {"s": {"range": {"gt": 0.25, "lte": 1, "lt": null}}},
        ],
    }))
    .unwrap()
    .unwrap();
    assert_eq!(
        c.to_filter(),
        Filter {
            must: vec![Condition::matches(
                "t",
                vec!["x".to_string(), "y z".to_string()]
            )],
            should: vec![
                Condition::matches("i", vec![1i64, 2]),
                Condition::range(
                    "s",
                    Range {
                        gt: Some(0.25),
                        lte: Some(1.0),
                        ..Default::default()
                    }
                ),
            ],
            ..Default::default()
        }
    );
}

#[test]
fn what_cannot_be_sent_as_the_dataset_means_it_is_refused() {
    for (v, says) in [
        (
            json!({"and": [{"d": {"match_text": {"text": "a b"}}}]}),
            "match_text",
        ),
        (
            json!({"and": [{"t": {"range": {"gt": "2020-01-01"}}}]}),
            "datetime",
        ),
        (
            json!({"and": [{"g": {"geo": {"lat": 1, "lon": 2, "radius": 3}}}]}),
            "geo",
        ),
        (json!({"and": [{"f": {"match": {"value": 0.5}}}]}), "float"),
        (
            json!({"and": [{"m": {"match_any": {"any": ["a", 1]}}}]}),
            "mix",
        ),
        (json!({"and": [{"x": {"wat": {}}}]}), "unknown"),
        (
            json!({"and": [{"r": {"range": {"between": 1}}}]}),
            "unknown",
        ),
        (json!({"not": []}), "not part of the grammar"),
        (json!({"and": {}}), "not an array"),
    ] {
        let e = parse(v.clone()).expect_err(&v.to_string());
        assert!(e.contains(says), "{v}: {e}");
    }
}

#[test]
fn the_oracle_reads_conditions_as_qdrant_does() {
    let c = parse(json!({"and": [
        {"tag": {"match": {"value": "a"}}},
        {"s": {"range": {"gt": 0.3}}},
    ]}))
    .unwrap()
    .unwrap();
    assert!(c.matches(&json!({"tag": "a", "s": 0.31})));
    // Arrays match when any element does.
    assert!(c.matches(&json!({"tag": ["b", "a"], "s": [0.1, 0.5]})));
    assert!(!c.matches(&json!({"tag": "a", "s": 0.3})), "gt is strict");
    assert!(
        !c.matches(&json!({"tag": "a"})),
        "a missing key never matches"
    );
    assert!(
        !c.matches(&json!({"tag": "A", "s": 1})),
        "keywords are exact"
    );
    let i = parse(json!({"and": [{"n": {"match": {"value": 3}}}]}))
        .unwrap()
        .unwrap();
    assert!(i.matches(&json!({"n": 3})));
    assert!(!i.matches(&json!({"n": "3"})));
    assert!(!i.matches(&json!({"n": 3.5})));
    let or = parse(json!({"or": [
        {"a": {"match": {"value": 1}}},
        {"b": {"match_any": {"any": ["x"]}}},
    ]}))
    .unwrap()
    .unwrap();
    assert!(or.matches(&json!({"b": "x"})));
    assert!(!or.matches(&json!({"a": 2, "b": "y"})));
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("strawmann-dstests-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_tests_file_becomes_a_truth_and_refuses_a_shallow_one() {
    let d = scratch("truth");
    let p = d.join("tests.jsonl");
    let lines = [
        r#"{"query":[1,0],"conditions":{"and":[{"s":{"range":{"gt":0.5}}}]},"closest_ids":[2,0,1],"closest_scores":[0.9,0.8,0.7]}"#,
        "",
        r#"{"query":[0,1],"conditions":{},"closest_ids":[1,2],"closest_scores":[0.6,0.5]}"#,
        r#"{"query":[0,1],"conditions":{"and":[{"x":{"geo":{}}}]},"closest_ids":[],"closest_scores":[]}"#,
    ];
    std::fs::write(&p, lines.join("\n")).unwrap();
    // The limit stops before the geo record, so it is never read.
    let recs = read_tests(&p, Some(2)).unwrap();
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[1].line, 3);
    assert!(recs[0].conditions.is_some() && recs[1].conditions.is_none());
    let gt = truth_from_tests(&recs, 2, Metric::Cosine, 3, 7).unwrap();
    assert_eq!(gt.ids, vec![2, 0, 1, 2]);
    assert_eq!(gt.scores, vec![0.9, 0.8, 0.6, 0.5]);
    assert_eq!(gt.condition.as_deref(), Some(DATASET_CONDITION));
    assert_eq!((gt.dim, gt.k, gt.n_queries, gt.base_checksum), (2, 2, 2, 7));
    let e = truth_from_tests(&recs, 3, Metric::Cosine, 3, 7).unwrap_err();
    assert!(e.contains("query 1 (line 3) ships 2"), "{e}");
    // Past the longest list a pad would call every answer below it `excess`.
    let conditioned = &recs[..1];
    assert!(truth_from_tests(conditioned, 3, Metric::Cosine, 3, 7).is_ok());
    let e = truth_from_tests(conditioned, 4, Metric::Cosine, 3, 7).unwrap_err();
    assert!(e.contains("more than 3 closest_ids"), "{e}");
    let e = truth_from_tests(&recs, 2, Metric::Cosine, 2, 7).unwrap_err();
    assert!(e.contains("past the corpus"), "{e}");
    // Read in full, the refusal names the query that carries it.
    let e = read_tests(&p, None).unwrap_err().to_string();
    assert!(e.contains(":4 (query 2)") && e.contains("geo"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn a_condition_matching_fewer_than_k_points_is_scored_at_its_own_depth() {
    // h-and-m: 676 of 10,000 tests ship fewer than 10 neighbours because
    // their condition matches fewer points. The sweep refused the file.
    let cond = Some(Conditions {
        must: vec![],
        should: vec![],
    });
    let rec = |ids: Vec<u32>, conditions| TestRecord {
        line: 1,
        query: vec![1.0, 0.0],
        conditions,
        closest_scores: ids.iter().map(|&i| 0.9 - f64::from(i) * 0.01).collect(),
        closest_ids: ids,
    };
    let recs = [
        rec(vec![4, 5, 6], cond.clone()),
        rec((0..10).collect(), None),
    ];
    let gt = truth_from_tests(&recs, 10, Metric::Cosine, 12, 0).unwrap();
    assert_eq!((gt.depth(0), gt.depth(1)), (3, 10));
    assert!(gt.scores_for(0)[3].is_nan());
    // All three returned is recall 1.0 and not a short list; two is 2/3.
    let all = Returned {
        ids: vec![4, 5, 6],
        scores: vec![0.86, 0.85, 0.84],
    };
    let two = Returned {
        ids: vec![4, 5],
        scores: vec![0.86, 0.85],
    };
    let full = Returned {
        ids: (0..10).collect(),
        scores: (0..10).map(|i| 0.9 - f64::from(i) * 0.01).collect(),
    };
    let e = eps();
    let g = crate::relevance::evaluate(&gt, &[all, full.clone()], &e, 10, None);
    assert_eq!(
        (g.recall_at_10, g.short_lists, g.asked, g.returned),
        (1.0, 0, 13, 13)
    );
    let g = crate::relevance::evaluate(&gt, &[two, full], &e, 10, None);
    assert!((g.recall_at_10 - (2.0 / 3.0 + 1.0) / 2.0).abs() < 1e-12);
    assert_eq!(g.short_lists, 1);
    // Unconditioned and short is still a malformed record.
    let e = truth_from_tests(
        &[rec(vec![1, 2], None), recs[1].clone()],
        10,
        Metric::Cosine,
        12,
        0,
    )
    .unwrap_err();
    assert!(e.contains("ships 2"), "{e}");
}

#[test]
fn a_shipped_list_cut_short_of_what_its_condition_matches_is_a_mismatch() {
    let c = |v: i64| {
        parse(json!({"and": [{"s": {"match": {"value": v}}}]}))
            .unwrap()
            .unwrap()
    };
    let base = [1.0f32, 0.0, 0.9, 0.1, 0.8, 0.2, 0.7, 0.3];
    // Three rows hold s = 1, one holds s = 2.
    let payloads = [
        json!({"s":1}),
        json!({"s":1}),
        json!({"s":1}),
        json!({"s":2}),
    ];
    let rec = |ids: &[u32], v| TestRecord {
        line: 1,
        query: vec![1.0, 0.0],
        conditions: Some(c(v)),
        closest_ids: ids.to_vec(),
        closest_scores: ids
            .iter()
            .map(|&i| f64::from(base[i as usize * 2]))
            .collect(),
    };
    let check = |recs: &[TestRecord]| {
        let t = check_truth(Metric::Dot, &base, 4, 2, &payloads, recs, &eps());
        (t.exact, t.mismatched)
    };
    // A condition matching one point ships one id.
    assert_eq!(check(&[rec(&[0, 1], 1), rec(&[3], 2)]), (2, 0));
    // One matching three ships one, or none.
    assert_eq!(check(&[rec(&[0, 1], 1), rec(&[0], 1), rec(&[], 1)]), (1, 2));
}

#[test]
fn shipped_scores_in_another_convention_are_refused() {
    let r = TestRecord {
        line: 1,
        query: vec![1.0, 0.0],
        conditions: None,
        closest_ids: vec![0],
        closest_scores: vec![0.9],
    };
    let ok = check_shipped_scores(std::slice::from_ref(&r), 1, |_, _| Some(0.9 + 1e-6));
    assert!(ok.is_ok());
    // A distance `1 - cos` where a similarity was expected.
    let e = check_shipped_scores(&[r], 1, |_, _| Some(0.1)).unwrap_err();
    assert!(e.contains("not this metric's"), "{e}");
}

#[test]
fn a_tie_at_the_kth_boundary_counts_and_a_near_miss_does_not() {
    // Shipped truth at k=10: ids 0..10, the 10th scored 0.5. Id 10 is not
    // in it; returned at the 10th score plus half of ε it is a tie, at
    // 1e-3 below it a miss.
    let e = eps();
    let mut scores = vec![0.9];
    scores.extend([0.8; 8]);
    scores.push(0.5);
    let rec = TestRecord {
        line: 1,
        query: vec![1.0, 0.0],
        conditions: None,
        closest_ids: (0..10).collect(),
        closest_scores: scores.clone(),
    };
    let gt = truth_from_tests(&[rec], 10, Metric::Cosine, 12, 0).unwrap();
    let mut ids: Vec<u32> = (0..9).collect();
    ids.push(10);
    let at = |last: f64| {
        let mut s = scores.clone();
        s[9] = last;
        Returned {
            ids: ids.clone(),
            scores: s,
        }
    };
    let tie = 0.5 + e.value / 2.0;
    let g = evaluate(&gt, &[at(tie)], &e, 10, None);
    assert_eq!(g.recall_at_10, 1.0);
    assert_eq!(evaluate(&gt, &[at(0.499)], &e, 10, None).recall_at_10, 0.9);
    // Judged on the oracle's score when one is supplied, not the engine's.
    let tol = e.absolute_at(0.5);
    assert_eq!(
        gt.judge_at(0, 10, 10, 0.0, Some(tie), tol),
        Judgement::Correct
    );
    assert_eq!(
        gt.judge_at(0, 10, 10, tie, Some(0.499), tol),
        Judgement::Miss
    );
}

#[test]
fn the_truth_check_finds_the_one_deliberate_mismatch() {
    // Six 2-d rows, cosine, query (1, 0). `s > 0.5` keeps every row but 4.
    let base: Vec<f32> = vec![
        1.0, 0.0, // 0: the nearest
        0.9, 0.1, // 1
        0.0, 1.0, // 2
        0.9, 0.1, // 3: the twin of 1, a tie at k=2
        1.0, 0.01, // 4: second nearest, filtered out
        -1.0, 0.0, // 5
    ];
    let base_pre: Vec<f32> = base
        .chunks(2)
        .flat_map(|r| oracle::preprocess(Metric::Cosine, r))
        .collect();
    let payloads: Vec<Value> = [0.9, 0.8, 0.7, 0.6, 0.1, 0.9]
        .iter()
        .map(|s| json!({"s": s}))
        .collect();
    let cond = parse(json!({"and": [{"s": {"range": {"gt": 0.5}}}]})).unwrap();
    let q = oracle::preprocess(Metric::Cosine, &[1.0, 0.0]);
    let rec = |ids: Vec<u32>, conditions: Option<Conditions>| TestRecord {
        line: 1,
        query: vec![1.0, 0.0],
        conditions,
        closest_scores: ids
            .iter()
            .map(|&i| {
                let i = i as usize;
                oracle::score(Metric::Cosine, &q, &base_pre[i * 2..i * 2 + 2])
            })
            .collect(),
        closest_ids: ids,
    };
    let recs = vec![
        rec(vec![0, 1], cond.clone()),
        rec(vec![0, 3], cond.clone()),
        // The deliberate mismatch: the unfiltered neighbour shipped as a
        // filtered one.
        rec(vec![0, 4], cond.clone()),
        rec(vec![0, 4], None),
    ];
    let c = check_truth(Metric::Cosine, &base_pre, 6, 2, &payloads, &recs, &eps());
    assert_eq!(
        (
            c.checked,
            c.conditioned,
            c.exact,
            c.equal_under_ties,
            c.mismatched
        ),
        (4, 3, 2, 1, 1)
    );
    let m = &c.mismatches[0];
    assert_eq!((m.query, &m.verdict), (2, &Verdict::Mismatch));
    assert_eq!(m.violating, vec![4]);
    assert_eq!(m.missing.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1]);
    assert_eq!(c.max_score_delta, 0.0);
}
