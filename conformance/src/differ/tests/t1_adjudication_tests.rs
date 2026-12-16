use super::*;
use crate::fixtures::{abs_eps, gt, ret};

fn gt_one(scores: &[f64]) -> GroundTruth {
    gt(
        Metric::Cosine,
        100,
        scores.len(),
        (0..scores.len() as u32).collect(),
        scores.to_vec(),
    )
}

/// The headline case, reduced: the two engines disagree by more than ε, and
/// the oracle says **we** are the accurate one. Failing here would mean
/// failing a conformance tier for being more correct, and the only remedy
/// would be to reproduce Qdrant's rounding error on purpose.
#[test]
fn we_pass_when_qdrant_is_the_one_that_drifted() {
    let truth = gt_one(&[0.9059384]);
    let ours = vec![ret(&[0], &[0.9059384])]; // exact
    let theirs = vec![ret(&[0], &[0.9059391])]; // 7e-7 off
    let r = compare_exact(&ours, &theirs, &truth, &abs_eps(1e-7), 1, None);
    assert!(r.passed, "detail: {}", r.detail);
    assert!(r.detail.contains("ACCEPTED"), "{}", r.detail);
    assert!(r.detail.contains("QDRANT is further off"), "{}", r.detail);
    // The figure the decision used, the overshoot against 1.0, not the
    // deviation beside a relative ε it was never compared with.
    assert!(
        r.detail.contains("at most 0.000 of what ε permits"),
        "{}",
        r.detail
    );
}

/// The tier must still catch a genuine defect: if we are the ones further
/// from truth, no amount of "Qdrant also differs" excuses it.
#[test]
fn we_fail_when_we_are_the_one_that_drifted() {
    let truth = gt_one(&[0.9059384]);
    let ours = vec![ret(&[0], &[0.9059500])]; // way off
    let theirs = vec![ret(&[0], &[0.9059385])]; // nearly exact
    let r = compare_exact(&ours, &theirs, &truth, &abs_eps(1e-7), 1, None);
    assert!(!r.passed, "detail: {}", r.detail);
    assert!(r.detail.contains("WE are further off"), "{}", r.detail);
}

/// Both drifting badly is a failure even if we happen to be marginally
/// closer — accuracy is graded against ε, not against a race to the bottom.
#[test]
fn both_inaccurate_still_fails() {
    let truth = gt_one(&[0.9059384]);
    let ours = vec![ret(&[0], &[0.9070000])];
    let theirs = vec![ret(&[0], &[0.9080000])];
    let r = compare_exact(&ours, &theirs, &truth, &abs_eps(1e-7), 1, None);
    assert!(
        !r.passed,
        "we are closer but nowhere near the truth: {}",
        r.detail
    );
}

/// Agreement within ε short-circuits the whole question.
#[test]
fn agreement_within_epsilon_passes_without_arbitration() {
    let truth = gt_one(&[0.5]);
    let ours = vec![ret(&[0], &[0.5])];
    let theirs = vec![ret(&[0], &[0.5])];
    let r = compare_exact(&ours, &theirs, &truth, &abs_eps(1e-7), 1, None);
    assert!(r.passed);
    assert!(
        !r.detail.contains("ACCEPTED"),
        "nothing to arbitrate: {}",
        r.detail
    );
}

/// Both engines returning the *same* wrong last point used to pass: the
/// last returned id trivially tied its own cut, so the oracle id check
/// excused it whatever its score, and the score deviation is only
/// consulted when the engines disagree. Agreement between the engines is
/// not agreement with the truth.
#[test]
fn t1_fails_when_both_engines_agree_on_a_wrong_last_id() {
    let truth = gt(Metric::Cosine, 100, 3, vec![1, 2, 3], vec![1.0, 2.0, 3.0]);
    let ours = vec![ret(&[1, 2, 99], &[1.0, 2.0, 50.0])];
    let theirs = vec![ret(&[1, 2, 99], &[1.0, 2.0, 50.0])];
    let r = compare_exact(&ours, &theirs, &truth, &abs_eps(1e-7), 3, None);
    assert!(
        !r.passed,
        "id 99 is not an oracle neighbour and 3 is missing: {}",
        r.detail
    );
    assert!(
        r.detail.contains("ids the fp64 oracle does not"),
        "{}",
        r.detail
    );
}

/// The two-sided rule still excuses a genuine boundary tie: the returned
/// cut and the truth's cut carry the same score, and which of the tied
/// points made the list is arbitrary.
#[test]
fn t1_still_excuses_a_genuinely_tied_oracle_cut() {
    let truth = gt(Metric::Cosine, 100, 3, vec![1, 2, 3], vec![1.0, 2.0, 3.0]);
    let ours = vec![ret(&[1, 2, 99], &[1.0, 2.0, 3.0])];
    let theirs = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];
    let r = compare_exact(&ours, &theirs, &truth, &abs_eps(1e-7), 3, None);
    assert!(r.passed, "99 ties 3 at the cut on both sides: {}", r.detail);
}

/// A structural divergence is never excused by accuracy.
#[test]
fn a_result_count_mismatch_still_fails() {
    let truth = gt_one(&[0.5, 0.4]);
    let ours = vec![ret(&[0, 1], &[0.5, 0.4])];
    let theirs = vec![ret(&[0], &[0.5])];
    let r = compare_exact(&ours, &theirs, &truth, &abs_eps(1e-7), 2, None);
    assert!(!r.passed, "{}", r.detail);
}

// =====================================================================
// The relative/absolute ε confusion, pinned so it cannot return
// =====================================================================

#[test]
fn t1_accepts_us_when_the_oracle_says_qdrant_drifted_on_a_relative_metric() {
    // SIFT1M's metric and dimension, with the ε the differ derives when no
    // calibration run is supplied.
    let e = crate::score::tolerance::calibrate(
        Metric::Euclid,
        128,
        Distribution::default(),
        Distribution::default(),
        crate::score::tolerance::DEFAULT_MULTIPLE,
    );
    assert!(e.relative, "euclid's tolerance is relative (§8.4)");

    // A euclid distance of 300, typical for SIFT descriptors. We are one
    // fp32 ulp off the fp64 truth; Qdrant is a hundred times further.
    let truth = 300.0f64;
    let gt = gt(Metric::Euclid, 1, 1, vec![7], vec![truth]);
    let ours = vec![ret(&[7], &[truth + 3.0e-5])];
    let theirs = vec![ret(&[7], &[truth + 3.0e-3])];

    let r = compare_exact(&ours, &theirs, &gt, &e, 1, None);
    assert!(
        r.passed,
        "we are 100x closer to the fp64 oracle than Qdrant and T1 failed: {}",
        r.detail
    );
    assert!(
        r.detail.contains("ACCEPTED"),
        "the verdict must say why: {}",
        r.detail
    );
}

#[test]
fn t1_still_fails_when_we_are_the_engine_that_drifted() {
    // The other direction, so the fix above is not simply "always pass".
    let e = crate::score::tolerance::calibrate(
        Metric::Euclid,
        128,
        Distribution::default(),
        Distribution::default(),
        crate::score::tolerance::DEFAULT_MULTIPLE,
    );
    let truth = 300.0f64;
    let gt = gt(Metric::Euclid, 1, 1, vec![7], vec![truth]);
    let ours = vec![ret(&[7], &[truth + 3.0e-3])];
    let theirs = vec![ret(&[7], &[truth + 3.0e-5])];

    let r = compare_exact(&ours, &theirs, &gt, &e, 1, None);
    assert!(
        !r.passed,
        "we drifted further than Qdrant; that is a real defect"
    );
}

#[test]
fn a_differing_query_count_is_structural_and_never_silently_truncated() {
    let e = abs_eps(1e-6);
    let gt = gt(Metric::Euclid, 4, 1, vec![0, 1], vec![1.0, 1.0]);
    // Identical where they overlap, but one engine answered half the queries.
    let ours = vec![ret(&[0], &[1.0]), ret(&[1], &[1.0])];
    let theirs = vec![ret(&[0], &[1.0])];

    let r = compare_exact(&ours, &theirs, &gt, &e, 1, None);
    assert!(
        !r.passed,
        "answering fewer queries is a compatibility defect"
    );
    assert!(
        r.detail.contains("2 vs 1 queries"),
        "and it must say so: {}",
        r.detail
    );
}
