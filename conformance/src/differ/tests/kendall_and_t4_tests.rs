use super::*;
use crate::fixtures::{abs_eps, gt, ret, row_with};

fn gt_of(ids: &[u32], scores: &[f64]) -> GroundTruth {
    gt(
        Metric::Euclid,
        100,
        ids.len(),
        ids.to_vec(),
        scores.to_vec(),
    )
}

fn held() -> crate::metamorphic::PropertyResult {
    crate::metamorphic::quantization_dominance(&[(1.0, 0.9), (2.0, 0.95)])
}

// (a) τ with 0 and 1 common ids is no evidence: neither agreement nor
// disagreement, and excluded from the averages rather than averaged in.
#[test]
fn kendall_tau_with_fewer_than_two_common_ids_is_no_evidence() {
    assert_eq!(kendall_tau(&[1, 2, 3], &[7, 8, 9]), None);
    assert_eq!(kendall_tau(&[1, 2, 3], &[7, 2, 9]), None);
    assert_eq!(kendall_tau(&[], &[]), None);
    assert_eq!(kendall_tau(&[1], &[1]), None);
    // T2 at `--limit 1`: every query is excluded, the average is n/a,
    // and the report says how many were excluded.
    let e = abs_eps(1e-6);
    let one = |id: u32| ret(&[id], &[1.0]);
    let t2 = compare_ranks(&[one(1), one(2)], &[one(1), one(2)], &e);
    assert!(t2.passed, "{}", t2.detail);
    assert!(
        t2.detail
            .contains("τ=n/a over 0 queries (2 with <2 common ids excluded)"),
        "{}",
        t2.detail
    );
    // Mixed: the query with evidence sets the average, the other is counted.
    let two = ret(&[1, 2], &[1.0, 2.0]);
    let t2 = compare_ranks(&[two.clone(), one(3)], &[two.clone(), one(3)], &e);
    assert!(
        t2.detail
            .contains("τ=1.0000 over 1 queries (1 with <2 common ids excluded)"),
        "{}",
        t2.detail
    );
}

// (b) identical, reversed, and a hand-computed partial overlap.
#[test]
fn kendall_tau_hand_computed_values() {
    assert!((kendall_tau(&[1, 2, 3, 4, 5], &[1, 2, 3, 4, 5]).unwrap() - 1.0).abs() < 1e-12);
    assert!((kendall_tau(&[1, 2, 3, 4, 5], &[5, 4, 3, 2, 1]).unwrap() + 1.0).abs() < 1e-12);
    // Common ids 1, 2, 3 at positions (0,1), (1,2), (2,0):
    //   (1,2): concordant; (1,3): discordant; (2,3): discordant → -1/3.
    let t = kendall_tau(&[1, 2, 3, 4, 5], &[3, 1, 2, 9, 8]).unwrap();
    assert!((t + 1.0 / 3.0).abs() < 1e-12, "got {t}");
    // Two common ids in the same order: exactly one concordant pair.
    assert!((kendall_tau(&[1, 2, 3], &[9, 1, 2]).unwrap() - 1.0).abs() < 1e-12);
    // And in the opposite order.
    assert!((kendall_tau(&[1, 2, 3], &[2, 9, 1]).unwrap() + 1.0).abs() < 1e-12);
    // Symmetric.
    assert_eq!(
        kendall_tau(&[1, 2, 3, 4, 5], &[3, 1, 2, 9, 8]),
        kendall_tau(&[3, 1, 2, 9, 8], &[1, 2, 3, 4, 5])
    );
}

// (c) a quantizer returning disjoint points fails T4; a faithful one passes.
#[test]
fn t4_fails_a_quantizer_returning_entirely_wrong_points() {
    let truth = gt_of(&[1, 2, 3], &[1.0, 2.0, 3.0]);
    let f = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];
    let disjoint = vec![ret(&[7, 8, 9], &[1.0, 2.0, 3.0])];
    let t = quantization_fidelity(&disjoint, &f, &truth, "pq", &held());
    assert!(!t.passed, "{}", t.detail);
    assert!(
        t.detail.contains("no evidence of rank agreement"),
        "{}",
        t.detail
    );
    assert!(
        t.detail.contains("(1 with <2 common ids excluded)"),
        "{}",
        t.detail
    );

    // One right point among wrong ones is no better.
    let one = vec![ret(&[7, 2, 9], &[1.0, 2.0, 3.0])];
    assert!(!quantization_fidelity(&one, &f, &truth, "pq", &held()).passed);
    // Two wrong-order points among wrong ones: evidence, and it is bad.
    let rev = vec![ret(&[3, 8, 1], &[1.0, 2.0, 3.0])];
    let t = quantization_fidelity(&rev, &f, &truth, "pq", &held());
    assert!(!t.passed, "{}", t.detail);
    assert!(t.detail.contains("floor"), "{}", t.detail);

    // Faithful: same points, near scores.
    let q = vec![ret(&[1, 2, 3], &[1.05, 2.05, 3.05])];
    let t = quantization_fidelity(&q, &f, &truth, "pq", &held());
    assert!(t.passed, "{}", t.detail);
    // Faithful in a different in-tie order still passes: τ over the ids
    // is 1/3 for one swap of three... so use four with one adjacent swap:
    // 5 concordant of 6 → τ = 2/3 ≥ 0.5.
    let truth4 = gt_of(&[1, 2, 3, 4], &[1.0, 2.0, 3.0, 4.0]);
    let f4 = vec![ret(&[1, 2, 3, 4], &[1.0, 2.0, 3.0, 4.0])];
    let q4 = vec![ret(&[1, 3, 2, 4], &[1.0, 3.0, 2.0, 4.0])];
    assert!(quantization_fidelity(&q4, &f4, &truth4, "pq", &held()).passed);
}

#[test]
fn t4_fails_a_quantizer_whose_right_points_are_a_minority() {
    let truth = gt_of(&[1, 2, 3, 4, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let f = vec![ret(&[1, 2, 3, 4, 5], &[1.0, 2.0, 3.0, 4.0, 5.0])];
    // τ = 1 over the two ids it shares with the oracle.
    let q = vec![ret(&[1, 2, 7, 8, 9], &[1.0, 2.0, 3.0, 4.0, 5.0])];
    let t = quantization_fidelity(&q, &f, &truth, "pq", &held());
    assert!(!t.passed, "{}", t.detail);
    assert!(
        t.detail.contains("0.40 of the ids are common"),
        "{}",
        t.detail
    );
    let q = vec![ret(&[1, 2, 3, 8, 9], &[1.0, 2.0, 3.0, 4.0, 5.0])];
    assert!(quantization_fidelity(&q, &f, &truth, "pq", &held()).passed);
}

#[test]
fn t4_with_no_query_carrying_rank_evidence_fails_and_says_so() {
    // `--limit 1`: every list holds one id, so no query has two ids in
    // common with the oracle and τ is undefined everywhere. That is not
    // a τ of 0 (which failed T4 unconditionally at limit 1) and not a
    // pass by default: the verdict is failure with the "no evidence"
    // reason, and the excluded count is reported.
    let truth = gt_of(&[1], &[1.0]);
    let f = vec![ret(&[1], &[1.0])];
    let q = vec![ret(&[1], &[1.01])];
    let t = quantization_fidelity(&q, &f, &truth, "pq", &held());
    assert!(!t.passed, "{}", t.detail);
    assert!(
        t.detail.contains("no evidence of rank agreement"),
        "{}",
        t.detail
    );
    assert!(
        t.detail.contains("(1 with <2 common ids excluded)"),
        "{}",
        t.detail
    );
    assert!(
        !t.detail.contains("floor"),
        "not the floor reason: {}",
        t.detail
    );
    // With evidence in one query and none in another, the one with
    // evidence decides and the other is counted, not averaged in as 0.
    let truth2 = gt(
        Metric::Euclid,
        100,
        2,
        vec![1, 2, 3, 4],
        vec![1.0, 2.0, 1.0, 2.0],
    );
    let f2 = vec![ret(&[1, 2], &[1.0, 2.0]), ret(&[3, 4], &[1.0, 2.0])];
    let q2 = vec![ret(&[1, 2], &[1.0, 2.0]), ret(&[9, 4], &[1.0, 2.0])];
    let t = quantization_fidelity(&q2, &f2, &truth2, "pq", &held());
    assert!(t.passed, "{}", t.detail);
    assert!(
        t.detail
            .contains("= 1.0000 over 1 queries (1 with <2 common ids excluded)"),
        "{}",
        t.detail
    );
}

// (d) the fidelity delta over disjoint lists is empty and says how many
// ids were not common, rather than a spurious distribution.
#[test]
fn t4_fidelity_delta_is_over_common_ids_only() {
    let truth = gt_of(&[1, 2, 3], &[1.0, 2.0, 3.0]);
    let f = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];

    let disjoint = vec![ret(&[7, 8, 9], &[1.0, 2.0, 3.0])];
    let t = quantization_fidelity(&disjoint, &f, &truth, "pq", &held());
    let d = t.distribution.clone().unwrap();
    assert_eq!(d.count, 0, "no common id, no delta: {}", t.detail);
    assert_eq!(d.max, 0.0);
    assert!(t.detail.contains("6 ids not common"), "{}", t.detail);

    // Positional comparison would have reported |Δ| = 0 everywhere here
    // (same scores at every position); matched by id there is one common
    // point with a real delta, and four ids not common.
    let partial = vec![ret(&[9, 1, 8], &[1.0, 2.5, 3.0])];
    let t = quantization_fidelity(&partial, &f, &truth, "pq", &held());
    let d = t.distribution.clone().unwrap();
    assert_eq!(d.count, 1, "{}", t.detail);
    assert!((d.max - 1.5).abs() < 1e-12, "{}", t.detail);
    assert!(t.detail.contains("4 ids not common"), "{}", t.detail);

    // Same points in a different order: every delta matched by id.
    let reordered = vec![ret(&[3, 1, 2], &[3.1, 1.1, 2.1])];
    let t = quantization_fidelity(&reordered, &f, &truth, "pq", &held());
    let d = t.distribution.clone().unwrap();
    assert_eq!(d.count, 3);
    assert!((d.max - 0.1).abs() < 1e-9, "{}", t.detail);
    assert!(t.detail.contains("0 ids not common"), "{}", t.detail);
}

#[test]
fn identical_rows_hash_identically_and_limit_or_epsilon_change_it() {
    let build = || {
        let mut row = row_with(&[(Tier::T0Wire, true), (Tier::T1ExactValue, true)]);
        row.epsilon_relative = true;
        row.tiers[0].detail = "x".into();
        row.tiers[1].detail = "y".into();
        row
    };
    let a = build();
    let b = build();
    assert_eq!(a.hash(), b.hash());
    // The detail text is not part of the identity.
    let mut c = build();
    c.tiers[0].detail = "something else".into();
    assert_eq!(a.hash(), c.hash());

    let mut l = build();
    l.limit = 11;
    assert_ne!(a.hash(), l.hash());
    let mut e = build();
    e.epsilon = 2e-6;
    assert_ne!(a.hash(), e.hash());
    let mut rel = build();
    rel.epsilon_relative = false;
    assert_ne!(a.hash(), rel.hash());
    assert_ne!(l.hash(), e.hash());
}
