use super::*;
use crate::fixtures::row_with;

#[test]
fn the_hash_binds_the_tolerance_the_tiers_were_judged_under() {
    // §8.4 makes ε the parameter that decides every verdict, so a gate that
    // did not bind it would accept a green row produced with --epsilon 1.0
    // as interchangeable with a calibrated one.
    let a = row_with(&[(Tier::T0Wire, true), (Tier::T1ExactValue, true)]);
    let mut b = row_with(&[(Tier::T0Wire, true), (Tier::T1ExactValue, true)]);
    assert_eq!(a.hash(), b.hash(), "identical rows must agree");

    b.epsilon = 1.0;
    assert_ne!(
        a.hash(),
        b.hash(),
        "a different ε is a different conformance run"
    );

    let mut c = row_with(&[(Tier::T0Wire, true), (Tier::T1ExactValue, true)]);
    c.epsilon_relative = true;
    assert_ne!(
        a.hash(),
        c.hash(),
        "absolute and relative ε are not the same tolerance"
    );
}

#[test]
fn the_hash_binds_the_builds_under_test() {
    let a = row_with(&[(Tier::T1ExactValue, true)]);
    let mut b = row_with(&[(Tier::T1ExactValue, true)]);
    b.strawmann_commit = "another".into();
    assert_ne!(
        a.hash(),
        b.hash(),
        "§8 binds a perf row to 'the same build'"
    );
}

#[test]
fn the_hash_keeps_the_boundary_between_two_builds() {
    let mut a = row_with(&[(Tier::T1ExactValue, true)]);
    let mut b = a.clone();
    (a.strawmann_commit, a.isa_build) = ("abc1".into(), "23".into());
    (b.strawmann_commit, b.isa_build) = ("abc".into(), "123".into());
    assert_ne!(a.hash(), b.hash());
}

/// The exact shape of the SIFT1M run: wire and value equality hold, ranks
/// agree, but the two engines are at materially different recall. A
/// single-engine cycle count is still meaningful; a QPS *comparison* is not.
#[test]
fn t3_failure_blocks_a_comparative_claim_but_not_a_single_engine_one() {
    let r = row_with(&[
        (Tier::T0Wire, true),
        (Tier::T1ExactValue, true),
        (Tier::Metamorphic, true),
        (Tier::T2RankTies, true),
        (Tier::T3AnnStatistical, false),
    ]);
    assert!(
        r.licenses_performance_claim(),
        "T1 passed: kernel numbers are valid"
    );
    assert!(
        !r.licenses_comparative_claim(),
        "T3 failed: the engines are at unequal recall, so QPS is not comparable"
    );
}

/// A row that does not know which build it judged licenses nothing: the
/// hash would bind a perf row to "the same build" without naming one.
#[test]
fn an_unknown_build_identity_licenses_nothing() {
    let green = vec![
        (Tier::T0Wire, true),
        (Tier::T1ExactValue, true),
        (Tier::Metamorphic, true),
        (Tier::T2RankTies, true),
        (Tier::T3AnnStatistical, true),
    ];
    let mut r = row_with(&green);
    r.strawmann_commit = "unknown".into();
    assert!(!r.licenses_performance_claim());
    assert!(!r.licenses_comparative_claim());
    let mut r = row_with(&green);
    r.qdrant_version = "unpinned".into();
    assert!(!r.licenses_performance_claim());
    assert!(!r.licenses_comparative_claim());
    // Uncommitted changes are a known build, flagged in the string.
    r.qdrant_version = "1.19.0".into();
    r.strawmann_commit = "abc-dirty".into();
    assert!(r.licenses_performance_claim());
}

#[test]
fn t3_pass_licenses_both() {
    let r = row_with(&[
        (Tier::T0Wire, true),
        (Tier::T1ExactValue, true),
        (Tier::Metamorphic, true),
        (Tier::T2RankTies, true),
        (Tier::T3AnnStatistical, true),
    ]);
    assert!(r.licenses_performance_claim());
    assert!(r.licenses_comparative_claim());
}

#[test]
fn a_t1_failure_blocks_everything() {
    let r = row_with(&[(Tier::T0Wire, true), (Tier::T1ExactValue, false)]);
    assert!(!r.licenses_performance_claim());
    assert!(!r.licenses_comparative_claim());
}

#[test]
fn comparative_claim_requires_exactly_one_pass_for_each_mandatory_tier() {
    let mut row = row_with(&[(Tier::T0Wire, true), (Tier::T3AnnStatistical, true)]);
    assert!(!row.licenses_comparative_claim());
    row.tiers
        .extend(row_with(&[(Tier::T1ExactValue, true), (Tier::T2RankTies, true)]).tiers);
    assert!(!row.licenses_comparative_claim());
    row.tiers
        .extend(row_with(&[(Tier::Metamorphic, true)]).tiers);
    assert!(row.licenses_comparative_claim());
    row.tiers
        .extend(row_with(&[(Tier::T2RankTies, false)]).tiers);
    assert!(!row.licenses_comparative_claim());
}
