#[test]
fn a_reached_tier_prints_as_its_label_not_its_debug_form() {
    assert_eq!(
        Tier::reached_label(Some(Tier::T4QuantFidelity)),
        "T4 quantization fidelity"
    );
    assert_eq!(Tier::reached_label(None), "none");
}

#[test]
fn identity_needs_all_three_builds() {
    // `isa_build` is hashed into the row's identity and named in `main`'s
    // warning, and was left out of the check: a run without
    // STRAWMANN_ISA_BUILD licensed performance claims while the same run
    // without STRAWMANN_COMMIT was refused. T1, the tier this gates, is
    // the single-engine case: an ISA-matrix cell that cannot say which
    // ISA it was built for is where the omission matters most.
    assert!(identity_known("abc", "1.19.0", "avx512"));
    assert!(!identity_known(
        crate::build::COMMIT_UNSET,
        "1.19.0",
        "avx512"
    ));
    assert!(!identity_known("abc", crate::build::QDRANT_UNSET, "avx512"));
    assert!(!identity_known("abc", "1.19.0", crate::build::ISA_UNSET));
}
use super::*;
use crate::fixtures::{abs_eps, gt, ret, row_with, tier};

fn eps(metric: Metric, value: f64) -> Epsilon {
    Epsilon {
        metric,
        ..abs_eps(value)
    }
}

fn gt3() -> GroundTruth {
    GroundTruth {
        base_checksum: 7,
        query_checksum: 9,
        ..gt(Metric::Euclid, 100, 3, vec![1, 2, 3], vec![1.0, 2.0, 3.0])
    }
}

#[test]
fn t0_ignores_timings_but_catches_shape_differences() {
    let a = WireShape {
        result_count: 10,
        id_variant: IdVariant::Num,
        has_time: true,
        has_payload: false,
        status_code: 0,
    };
    assert!(compare_shape(&a, &a).passed);

    let mut b = a.clone();
    b.id_variant = IdVariant::Uuid;
    let r = compare_shape(&a, &b);
    assert!(!r.passed);
    assert!(r.detail.contains("id variant"));

    // §8.5 T0: "unsupported operations must produce the same gRPC status
    // code as Qdrant".
    let mut c = a.clone();
    c.status_code = 12;
    assert!(!compare_shape(&a, &c).passed);
}

#[test]
fn t0_compares_the_refusals_as_well_as_the_answer() {
    let ok = WireShape {
        result_count: 10,
        id_variant: IdVariant::Num,
        has_time: true,
        has_payload: true,
        status_code: 0,
    };
    let refused = |code| WireShape {
        result_count: 0,
        id_variant: IdVariant::Absent,
        has_time: false,
        has_payload: false,
        status_code: code,
    };
    let qdrant = [ok.clone(), refused(3), refused(5)];
    assert!(compare_probes(&qdrant, &qdrant).passed);
    // A wrong-dimension query answered rather than refused.
    let r = compare_probes(&[ok.clone(), ok.clone(), refused(5)], &qdrant);
    assert!(!r.passed);
    assert!(r.detail.starts_with("wrong dimension: "), "{}", r.detail);
    // A probe left out is a failure, not a shorter comparison.
    assert!(!compare_probes(&qdrant[..1], &qdrant[..1]).passed);
    // Both answering a refusal probe agree, and are both wrong.
    let both_ok = [ok.clone(), ok.clone(), refused(5)];
    let r = compare_probes(&both_ok, &both_ok);
    assert!(!r.passed);
    assert_eq!(
        r.detail,
        "wrong dimension: answered by both engines, not refused"
    );
    // So do both refusing the valid query, or answering it with nothing.
    let bare = |result_count, id_variant, has_payload| WireShape {
        result_count,
        id_variant,
        has_payload,
        ..ok.clone()
    };
    for (first, why) in [
        (refused(13), "refused by both"),
        (bare(0, IdVariant::Absent, false), "no point"),
        (bare(10, IdVariant::Mixed, true), "without numeric ids"),
        (bare(10, IdVariant::Num, false), "numeric ids or payloads"),
    ] {
        let both = [first, refused(3), refused(5)];
        let r = compare_probes(&both, &both);
        assert!(!r.passed && r.detail.starts_with("valid query: "));
        assert!(r.detail.contains(why), "{}", r.detail);
    }
}

#[test]
fn t0_catches_a_missing_time_field() {
    // §2: bfb reads `time` as the server-side timing. Absent means the
    // histogram silently records zero.
    let a = WireShape {
        result_count: 1,
        id_variant: IdVariant::Num,
        has_time: true,
        has_payload: false,
        status_code: 0,
    };
    let mut b = a.clone();
    b.has_time = false;
    let r = compare_shape(&a, &b);
    assert!(!r.passed);
    assert!(r.detail.contains("time"));
}

#[test]
fn t1_passes_within_epsilon_and_reports_the_distribution() {
    let ours = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];
    let theirs = vec![ret(&[1, 2, 3], &[1.0 + 1e-7, 2.0, 3.0])];
    let r = compare_exact(&ours, &theirs, &gt3(), &eps(Metric::Euclid, 1e-6), 3, None);
    assert!(r.passed);
    // §8.4: never a bare pass/fail.
    let d = r.distribution.unwrap();
    assert_eq!(d.count, 3);
    assert!(d.max > 0.0 && d.max < 1e-6);
}

#[test]
fn t1_fails_beyond_epsilon_and_names_the_oracle_verdict() {
    let ours = vec![ret(&[1, 2, 3], &[1.5, 2.0, 3.0])];
    let theirs = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];
    let r = compare_exact(&ours, &theirs, &gt3(), &eps(Metric::Euclid, 1e-6), 3, None);
    assert!(!r.passed);
    // §8.2: the arbiter says who is wrong, not just that someone is.
    assert!(r.detail.contains("oracle"));
    assert!(r.detail.contains("WE are further off"));
}

#[test]
fn t2_treats_tied_scores_as_an_unordered_class() {
    // §8.5 T2: "their ordering is arbitrary in both engines".
    let ours = vec![ret(&[1, 2, 3], &[5.0, 5.0, 9.0])];
    let theirs = vec![ret(&[2, 1, 3], &[5.0, 5.0, 9.0])];
    let r = compare_ranks(&ours, &theirs, &eps(Metric::Dot, 1e-6));
    assert!(r.passed);
    assert!(
        r.detail.contains("0/"),
        "no class should differ: {}",
        r.detail
    );
}

#[test]
fn kendall_tau_is_one_for_identical_and_negative_for_reversed() {
    assert!((kendall_tau(&[1, 2, 3, 4], &[1, 2, 3, 4]).unwrap() - 1.0).abs() < 1e-12);
    assert!((kendall_tau(&[1, 2, 3, 4], &[4, 3, 2, 1]).unwrap() + 1.0).abs() < 1e-12);
    // Disjoint lists have no common elements to compare: no evidence.
    assert_eq!(kendall_tau(&[1, 2], &[8, 9]), None);
}

#[test]
fn rbo_is_one_for_identical_lists_and_zero_for_disjoint_ones() {
    // The normalisation exists so this reads as agreement. Un-normalised,
    // identical length-10 lists at p=0.9 score 0.651, which alongside a
    // Kendall tau of 1.0 looks like a contradiction.
    let same = rank_biased_overlap(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        0.9,
    );
    assert!((same - 1.0).abs() < 1e-12, "identical lists scored {same}");

    let disjoint = rank_biased_overlap(&[1, 2, 3], &[7, 8, 9], 0.9);
    assert!(disjoint.abs() < 1e-12, "disjoint lists scored {disjoint}");
}

#[test]
fn rbo_is_higher_for_lists_agreeing_at_the_top() {
    let top_agrees = rank_biased_overlap(&[1, 2, 3, 4], &[1, 2, 9, 8], 0.9);
    let top_differs = rank_biased_overlap(&[1, 2, 3, 4], &[9, 8, 3, 4], 0.9);
    assert!(top_agrees > top_differs, "{top_agrees} vs {top_differs}");
}

/// T3 at the shared ef alone: one step, its verdict, and both recalls.
fn t3_once(
    ours: &[Returned],
    theirs: &[Returned],
    gt: &GroundTruth,
    limit: usize,
) -> (TierResult, Geometric, Geometric) {
    let e = eps(Metric::Euclid, 1e-9);
    let step = T3Step {
        ef_ours: T3_EF_LADDER[0],
        ef_theirs: T3_EF_LADDER[0],
        ours: relevance::evaluate(gt, ours, &e, limit, None),
        theirs: relevance::evaluate(gt, theirs, &e, limit, None),
    };
    let (a, b) = (step.ours.clone(), step.theirs.clone());
    (t3_verdict(&[step]), a, b)
}

fn at(recall: f64, low: f64, high: f64) -> Geometric {
    Geometric {
        queries: 10_000,
        recall_at_10: recall,
        recall_at_10_ci95: relevance::Ci95 { low, high },
        ..Geometric::default()
    }
}

fn step(ef_ours: u64, ef_theirs: u64, ours: Geometric, theirs: Geometric) -> T3Step {
    T3Step {
        ef_ours,
        ef_theirs,
        ours,
        theirs,
    }
}

#[test]
fn invalid_ann_results_cannot_be_hidden_by_overlap_or_retry() {
    for bad in [
        Geometric {
            unknown_ids: 1,
            ..at(0.9, 0.8, 1.)
        },
        Geometric {
            impossible_scores: 1,
            ..at(0.9, 0.8, 1.)
        },
    ] {
        let first = step(128, 128, bad, at(0.9, 0.8, 1.));
        assert_eq!(t3_next(std::slice::from_ref(&first)), None);
        let r = t3_verdict(&[first, step(256, 128, at(0.9, 0.8, 1.), at(0.9, 0.8, 1.))]);
        assert!(!r.passed && r.detail.contains("invalid ANN"));
    }
}
#[test]
fn t3_matches_at_the_shared_ef_when_it_can() {
    let s = [step(
        128,
        128,
        at(0.9988, 0.9979, 0.9993),
        at(0.9980, 0.9970, 0.9988),
    )];
    assert_eq!(t3_next(&s), None);
    let r = t3_verdict(&s);
    assert!(r.passed, "{}", r.detail);
    assert!(!r.detail.contains("shared ef"), "{}", r.detail);
}

#[test]
fn t3_raises_the_less_accurate_engine_until_the_intervals_meet() {
    // h-and-m 1009: strawmANN 0.9988 [0.9979,0.9993], Qdrant 0.9967
    // [0.9954,0.9976] at ef 128. Qdrant is raised, strawmANN stays at 128.
    let base = step(
        128,
        128,
        at(0.9988, 0.9979, 0.9993),
        at(0.9967, 0.9954, 0.9976),
    );
    assert_eq!(t3_next(std::slice::from_ref(&base)), Some((128, 256)));
    let raised = step(
        128,
        256,
        at(0.9988, 0.9979, 0.9993),
        at(0.9984, 0.9975, 0.9990),
    );
    let steps = [base.clone(), raised];
    assert_eq!(t3_next(&steps), None);
    let r = t3_verdict(&steps);
    assert!(r.passed, "{}", r.detail);
    assert!(
        r.detail.contains("strawmann ef 128") && r.detail.contains("qdrant ef 256"),
        "{}",
        r.detail
    );
    assert!(
        r.detail
            .contains("at the shared ef 128 they did not overlap"),
        "{}",
        r.detail
    );
    // The symmetric case raises strawmANN.
    let flipped = step(
        128,
        128,
        at(0.9967, 0.9954, 0.9976),
        at(0.9988, 0.9979, 0.9993),
    );
    assert_eq!(t3_next(&[flipped]), Some((256, 128)));
}

#[test]
fn t3_fails_when_the_raised_engine_overtakes_or_the_ladder_ends() {
    let base = step(
        128,
        128,
        at(0.9988, 0.9979, 0.9993),
        at(0.9967, 0.9954, 0.9976),
    );
    // Raised past the other without the intervals ever meeting.
    let over = step(
        128,
        256,
        at(0.9988, 0.9979, 0.9993),
        at(0.9999, 0.9996, 1.0),
    );
    assert_eq!(t3_next(&[base.clone(), over.clone()]), None);
    assert!(!t3_verdict(&[base.clone(), over]).passed);
    // Still short at the top of the ladder.
    let top = step(
        128,
        512,
        at(0.9988, 0.9979, 0.9993),
        at(0.9970, 0.9957, 0.9978),
    );
    assert_eq!(t3_next(&[base.clone(), top.clone()]), None);
    let r = t3_verdict(&[base, top]);
    assert!(
        !r.passed && r.detail.contains("at any ef tried"),
        "{}",
        r.detail
    );
    // An unmeasurable recall never matches and is never raised.
    let nan = step(
        128,
        128,
        at(f64::NAN, f64::NAN, f64::NAN),
        at(0.99, 0.98, 1.0),
    );
    assert_eq!(t3_next(std::slice::from_ref(&nan)), None);
    assert!(!t3_verdict(&[nan]).passed);
}

#[test]
fn t3_over_too_few_queries_is_advisory_and_licenses_nothing() {
    // One query: recall 0 against recall 1, whose intervals still overlap.
    let few = |mut g: Geometric, queries| {
        g.queries = queries;
        g
    };
    let (none, all) = (at(0.0, 0.0, 0.79), at(1.0, 0.21, 1.0));
    let r = t3_verdict(&[step(128, 128, few(none, 1), few(all, 1))]);
    assert!(!r.passed && r.advisory, "{}", r.detail);
    assert!(
        r.detail.contains("1 queries, and T3 needs 1000"),
        "{}",
        r.detail
    );
    assert!(!r.detail.contains("QPS is comparable"), "{}", r.detail);
    let mut row = row_with(&[
        (Tier::T0Wire, true),
        (Tier::T1ExactValue, true),
        (Tier::Metamorphic, true),
        (Tier::T2RankTies, true),
    ]);
    row.tiers.push(r);
    assert_eq!(
        row.comparative_refusal(),
        Some(Refusal::TierAdvisory(Tier::T3AnnStatistical))
    );
    assert_eq!(row.tier_reached(), Some(Tier::T2RankTies));

    // The floor itself, counted on the side that answered fewer.
    let same = at(0.9, 0.8, 1.0);
    let run = |a, b| t3_verdict(&[step(128, 128, few(same.clone(), a), few(same.clone(), b))]);
    assert!(run(T3_MIN_QUERIES, T3_MIN_QUERIES).passed);
    assert!(!run(T3_MIN_QUERIES, T3_MIN_QUERIES - 1).passed);
}

#[test]
fn t3_flags_unequal_recall_rather_than_comparing_qps_anyway() {
    // §7.4: "Compare at equal recall."
    //
    // k must be at least 10 and each result list at least 10 long, or
    // recall@10 is not measurable and the harness correctly refuses to
    // call it matched.
    let k = 10;
    let nq = 4;
    let ids: Vec<u32> = (0..nq)
        .flat_map(|_| (1..=k as u32).collect::<Vec<_>>())
        .collect();
    let scores: Vec<f64> = (0..nq)
        .flat_map(|_| (1..=k).map(|i| i as f64).collect::<Vec<_>>())
        .collect();
    let gt = gt(Metric::Euclid, 100, k, ids, scores);

    let good: Vec<Returned> = (0..nq)
        .map(|_| Returned {
            ids: (1..=k as u32).collect(),
            scores: (1..=k).map(|i| i as f64).collect(),
        })
        .collect();
    let bad: Vec<Returned> = (0..nq)
        .map(|_| Returned {
            ids: (90..90 + k as u32).collect(),
            scores: (0..k).map(|_| 999.0).collect(),
        })
        .collect();

    let (r, a, b) = t3_once(&good, &bad, &gt, k);
    assert!(!r.passed);
    assert!(r.detail.contains("DO NOT overlap"));
    assert!(
        (a.recall_at_10 - 1.0).abs() < 1e-12,
        "got {}",
        a.recall_at_10
    );
    assert!(b.recall_at_10.abs() < 1e-12, "got {}", b.recall_at_10);
}

#[test]
fn recall_is_not_reported_when_the_request_could_not_produce_it() {
    // A run with limit=3 mechanically caps recall@10 at 0.3. Reporting
    // that number would present a request parameter as a quality result.
    let gt = gt(
        Metric::Euclid,
        100,
        100,
        (0..100).collect(),
        (0..100).map(f64::from).collect(),
    );
    let short = vec![ret(&[0, 1, 2], &[0.0, 1.0, 2.0])];
    let g = relevance::evaluate(&gt, &short, &eps(Metric::Euclid, 1e-9), 3, None);

    assert!(!g.recall_at_1.is_nan());
    assert!(
        g.recall_at_10.is_nan(),
        "recall@10 should be unmeasurable at limit 3"
    );
    assert!(g.recall_at_100.is_nan());
    // And an unmeasurable recall can never be "matched".
    assert!(!relevance::recall_is_matched(&g, &g));
}

/// README: none of the tiers passes on nothing. T3 used to: two empty
/// runs both evaluated to recall 0 with a (0, 0) interval, which overlaps.
#[test]
fn t3_does_not_pass_on_nothing() {
    let gt = gt(Metric::Euclid, 100, 10, vec![], vec![]);
    let (r, _, _) = t3_once(&[], &[], &gt, 10);
    assert!(!r.passed, "{}", r.detail);
    assert!(r.detail.contains("n=0"), "{}", r.detail);
}

#[test]
fn t4_fails_a_collection_that_was_never_quantized() {
    assert!(unquantized("sq8/strawmann", "scalar", Some("scalar")).is_none());
    for (got, says) in [(None, "`none`"), (Some("binary"), "`binary`")] {
        let r = unquantized("sq8/strawmann", "scalar", got).unwrap();
        assert!(!r.passed && r.tier == Tier::T4QuantFidelity);
        assert!(r.detail.contains(says), "{}", r.detail);
    }
}

#[test]
fn t4_reports_the_distribution_and_gates_on_dominance_and_rank_correlation() {
    let q = vec![ret(&[1, 2, 3], &[1.1, 2.1, 3.1])];
    let f = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];
    let held = crate::metamorphic::quantization_dominance(&[(1.0, 0.9), (2.0, 0.95)]);
    let r = quantization_fidelity(&q, &f, &gt3(), "binary", &held);
    assert!(r.passed, "{}", r.detail);
    assert!(r.detail.contains("binary"));
    assert!(r.detail.contains("Kendall"));
    assert!(r.distribution.unwrap().max > 0.0);

    // §8.6: recall falling with oversampling under rescore is the failure
    // T4 exists to surface, and it must fail the tier, not decorate it.
    let fell = crate::metamorphic::quantization_dominance(&[(1.0, 0.9), (2.0, 0.5)]);
    let r = quantization_fidelity(&q, &f, &gt3(), "binary", &fell);
    assert!(!r.passed);
    assert!(r.detail.contains("VIOLATED"), "{}", r.detail);

    // An encoding that returns the oracle's neighbours in reverse order
    // has broken the ranking, and τ says so.
    let reversed = vec![ret(&[3, 2, 1], &[3.1, 2.1, 1.1])];
    let r = quantization_fidelity(&reversed, &f, &gt3(), "binary", &held);
    assert!(!r.passed);
    assert!(r.detail.contains("floor"), "{}", r.detail);

    // And nothing scored is not fidelity.
    let r = quantization_fidelity(&[], &[], &gt3(), "binary", &held);
    assert!(!r.passed);
}

#[test]
fn t1_fails_when_ids_disagree_even_though_every_score_matches() {
    // §8.3: "A divergence in the *ids* ... is never excused." Same scores
    // at every position; one point swapped for another outside any tie.
    // Before ids were compared this passed T1, the tier that licenses the
    // performance claim, with an id-mapping bug.
    let gt = gt(Metric::Euclid, 100, 3, vec![1, 2, 3], vec![1.0, 2.0, 3.0]);
    let ours = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];
    let theirs = vec![ret(&[1, 9, 3], &[1.0, 2.0, 3.0])];
    let e = eps(Metric::Euclid, 1e-6);
    let r = compare_exact(&ours, &theirs, &gt, &e, 3, None);
    assert!(!r.passed, "{}", r.detail);
    assert!(r.detail.contains("id sets differ"), "{}", r.detail);

    // Same multiset, but an id moved across a non-tie: still a defect.
    let swapped = vec![ret(&[2, 1, 3], &[1.0, 2.0, 3.0])];
    let r = compare_exact(&ours, &swapped, &gt, &e, 3, None);
    assert!(!r.passed, "{}", r.detail);
    assert!(
        r.detail.contains("across a gap wider than ε"),
        "{}",
        r.detail
    );

    // Our own ids disagreeing with the oracle fails regardless of Qdrant.
    let both_wrong = vec![ret(&[1, 9, 3], &[1.0, 2.0, 3.0])];
    let r = compare_exact(&both_wrong, &both_wrong, &gt, &e, 3, None);
    assert!(!r.passed, "{}", r.detail);
    assert!(r.detail.contains("oracle does not"), "{}", r.detail);
}

#[test]
fn t1_judges_an_unlisted_id_at_the_cut_on_its_own_score() {
    // Row 3 is far from the query (true score 0.1) but both engines
    // return it at rank 2 with the boundary's score 2.0. Taken at their
    // word, it ties the cut and the missing neighbour 1 lost a coin toss.
    let base = [1.0f32, 2.0, 3.0, 0.1];
    let q = [1.0f32];
    let rs = Rescorer::new(Metric::Dot, &base, 4, &q, 1, 1);
    let truth = GroundTruth {
        dim: 1,
        ..gt(Metric::Dot, 4, 2, vec![2, 1], vec![3.0, 2.0])
    };
    let e = eps(Metric::Dot, 1e-6);
    let wrong = vec![ret(&[2, 3], &[3.0, 2.0])];
    assert!(compare_exact(&wrong, &wrong, &truth, &e, 2, None).passed);
    let r = compare_exact(&wrong, &wrong, &truth, &e, 2, Some(&rs));
    assert!(!r.passed, "{}", r.detail);
    assert!(r.detail.contains("oracle does not"), "{}", r.detail);
    // The right answer still passes with the rescorer.
    let right = vec![ret(&[2, 1], &[3.0, 2.0])];
    assert!(compare_exact(&right, &right, &truth, &e, 2, Some(&rs)).passed);
}

#[test]
fn t1_accepts_ids_permuted_within_an_exact_tie() {
    // §8.5 T2: "their ordering is arbitrary in both engines", so a tie
    // broken the other way is not an id divergence.
    let gt = gt(Metric::Euclid, 100, 3, vec![1, 2, 3], vec![1.0, 1.0, 3.0]);
    let ours = vec![ret(&[1, 2, 3], &[1.0, 1.0, 3.0])];
    let theirs = vec![ret(&[2, 1, 3], &[1.0, 1.0, 3.0])];
    let r = compare_exact(&ours, &theirs, &gt, &eps(Metric::Euclid, 1e-6), 3, None);
    assert!(r.passed, "{}", r.detail);

    // And a tie at the oracle's cut may be resolved either way: id 4 is
    // not in the truth's top 3 but sits exactly at the 3rd score.
    let cut = vec![ret(&[1, 2, 4], &[1.0, 1.0, 3.0])];
    let r = compare_exact(&cut, &cut, &gt, &eps(Metric::Euclid, 1e-6), 3, None);
    assert!(r.passed, "{}", r.detail);
}

#[test]
fn t2_does_not_pass_on_nothing() {
    let e = eps(Metric::Euclid, 1e-6);
    assert!(!compare_ranks(&[], &[], &e).passed);
    // Every query answered empty by both engines: no segment, τ None,
    // RBO 1.0 -- and it used to pass.
    let empty = vec![ret(&[], &[]); 3];
    let r = compare_ranks(&empty, &empty, &e);
    assert!(!r.passed, "{}", r.detail);
    assert!(r.detail.contains("answered empty by both"), "{}", r.detail);
    // One real query among empties is enough to judge.
    let mut mixed = empty.clone();
    mixed[0] = ret(&[1, 2], &[2.0, 1.0]);
    let r = compare_ranks(&mixed, &mixed, &e);
    assert!(r.passed);
    // And the empties are not averaged in as an overlap of 0.
    assert!(r.detail.contains("RBO=1.0000"), "{}", r.detail);
}

#[test]
fn t1_counts_every_bad_query_past_the_quoted_ones() {
    let n = 9u32;
    let gt = gt(
        Metric::Euclid,
        100,
        2,
        (0..n * 2).collect(),
        (0..n * 2).map(|i| f64::from(i % 2) + 1.0).collect(),
    );
    let e = eps(Metric::Euclid, 1e-6);
    let good: Vec<_> = (0..n)
        .map(|q| ret(&[2 * q, 2 * q + 1], &[1.0, 2.0]))
        .collect();
    let wrong_ids: Vec<_> = (0..n)
        .map(|q| ret(&[2 * q + 50, 2 * q + 1], &[1.0, 2.0]))
        .collect();
    let r = compare_exact(&good, &wrong_ids, &gt, &e, 2, None);
    assert!(!r.passed);
    assert!(
        r.detail.contains("9 queries with id disagreements"),
        "{}",
        r.detail
    );
    // The scores are the truth's on both sides, so neither engine is blamed.
    assert!(
        r.detail.contains("neither further off") && !r.detail.contains("QDRANT"),
        "{}",
        r.detail
    );

    // Short lists are quoted three times and then counted.
    let short: Vec<_> = (0..n).map(|q| ret(&[2 * q], &[1.0])).collect();
    let r = compare_exact(&good, &short, &gt, &e, 2, None);
    assert!(!r.passed);
    assert_eq!(r.detail.matches("got ours").count(), 3, "{}", r.detail);
    assert!(
        r.detail.contains("9 queries returned other than 2 results"),
        "{}",
        r.detail
    );
}

#[test]
fn a_duplicated_id_is_a_divergence_not_a_tie() {
    let e = eps(Metric::Euclid, 1e-6);
    let a = ret(&[1, 2, 3], &[5.0, 5.0, 5.0]);
    let b = ret(&[1, 1, 3], &[5.0, 5.0, 5.0]);
    let err = ids_agree_up_to_ties(&a, &b, &e).unwrap_err();
    assert!(err.contains("more than once"), "{err}");
}

#[test]
fn t1_does_not_pass_on_nothing() {
    // An empty comparison has an empty distribution and no violations,
    // and used to be a green T1 licensing a performance claim.
    let r = compare_exact(&[], &[], &gt3(), &eps(Metric::Euclid, 1e-6), 3, None);
    assert!(!r.passed);
    assert!(r.detail.contains("no queries compared"), "{}", r.detail);

    // Lists shorter than the limit, when the collection could fill it,
    // are a structural failure even when the two engines agree.
    let short = vec![ret(&[1], &[1.0])];
    let r = compare_exact(&short, &short, &gt3(), &eps(Metric::Euclid, 1e-6), 3, None);
    assert!(!r.passed, "{}", r.detail);
    assert!(r.detail.contains("expected 3 results"), "{}", r.detail);

    // But a collection smaller than the limit legitimately fills less.
    let mut small = gt3();
    small.n_base = 1;
    small.k = 1;
    small.ids = vec![1];
    small.scores = vec![1.0];
    let r = compare_exact(&short, &short, &small, &eps(Metric::Euclid, 1e-6), 3, None);
    assert!(r.passed, "{}", r.detail);
}

#[test]
fn t2_fails_when_the_tie_multisets_differ_and_passes_across_a_shifted_class_cut() {
    let e = eps(Metric::Dot, 1e-6);
    // Different points inside the first tie class.
    let ours = vec![ret(&[1, 2, 3], &[5.0, 5.0, 9.0])];
    let theirs = vec![ret(&[1, 7, 3], &[5.0, 5.0, 9.0])];
    let r = compare_ranks(&ours, &theirs, &e);
    assert!(!r.passed, "{}", r.detail);
    assert!(r.detail.contains("1/"), "{}", r.detail);

    // The lists agree everywhere to within ε but draw a class boundary one
    // apart (0.9ε vs 1.1ε gaps). Class-by-class zip called that a
    // mismatch; cutting only where both cut does not.
    let a = vec![ret(&[1, 2, 3], &[1.0, 1.0 + 0.9e-6, 2.0])];
    let b = vec![ret(&[1, 2, 3], &[1.0, 1.0 + 1.1e-6, 2.0])];
    let r = compare_ranks(&a, &b, &e);
    assert!(r.passed, "{}", r.detail);

    // Nothing compared is not agreement.
    assert!(!compare_ranks(&[], &[], &e).passed);
}

#[test]
fn the_hash_binds_the_limit_and_the_tier_identities() {
    let base = row_with(&[(Tier::T0Wire, true), (Tier::T1ExactValue, true)]);
    let h = base.hash();

    let mut l = base.clone();
    l.limit = 100;
    assert_ne!(
        h,
        l.hash(),
        "T1 at limit 100 is different evidence from T1 at limit 10"
    );

    // Two passes are not the same two passes: T0+T2 must not hash like T0+T1.
    let mut t = base.clone();
    t.tiers[1].tier = Tier::T2RankTies;
    assert_ne!(h, t.hash());

    // And a row that never ran T1 is not a row that ran it.
    let mut fewer = base.clone();
    fewer.tiers.pop();
    assert_ne!(h, fewer.hash());

    let mut m = base.clone();
    m.metric = Metric::Dot;
    assert_ne!(h, m.hash());
}

#[test]
fn an_advisory_result_does_not_decide_the_tier_reached() {
    // Qdrant's T4 is pushed beside strawmann's. A stable sort kept
    // strawmann's first, so its pass was the tier reached whatever
    // Qdrant's said -- and the reverse order would have filed Qdrant's
    // failure as the row's. Advisory results are reported, not counted.
    let mut row = row_with(&[
        (Tier::T0Wire, true),
        (Tier::T1ExactValue, true),
        (Tier::Metamorphic, true),
        (Tier::T2RankTies, true),
        (Tier::T3AnnStatistical, true),
        (Tier::T4QuantFidelity, true),
    ]);
    row.tiers.push(TierResult {
        advisory: true,
        detail: "qdrant".into(),
        ..tier(Tier::T4QuantFidelity, false)
    });
    assert_eq!(row.tier_reached(), Some(Tier::T4QuantFidelity));
    // And strawmann's own failing T4 still stops it.
    row.tiers[5].passed = false;
    assert_eq!(row.tier_reached(), Some(Tier::T3AnnStatistical));
}

#[test]
fn tier_reached_stops_at_the_first_failure() {
    let row = row_with(&[
        (Tier::T0Wire, true),
        (Tier::T1ExactValue, false),
        // A later tier passing must not raise the reached level past
        // the failure below it.
        (Tier::T3AnnStatistical, true),
    ]);
    assert_eq!(row.tier_reached(), Some(Tier::T0Wire));
    assert!(!row.licenses_performance_claim());
}

#[test]
fn t1_is_the_tier_that_licenses_a_performance_claim() {
    let mut row = row_with(&[(Tier::T0Wire, true), (Tier::T1ExactValue, true)]);
    assert!(row.licenses_performance_claim());

    // And T0 alone does not license anything.
    row.tiers[1].passed = false;
    assert!(!row.licenses_performance_claim());
}

#[test]
fn the_conformance_hash_changes_with_every_input_that_matters() {
    let base = row_with(&[(Tier::T1ExactValue, true)]);
    let h = base.hash();
    // The value itself: rows already published carry it. Rows before
    // 2026-12-14 carry 0x8c62_87d3_7c8c_94aa, from before the strings
    // were length-prefixed (`Fnv1a::write_str`).
    assert_eq!(h, 0xb9f1_653e_98f2_ada9);

    // §8.9: "The Qdrant version is pinned and recorded per row."
    let mut v = base.clone();
    v.qdrant_version = "1.20.0".into();
    assert_ne!(h, v.hash());

    // §7.1: results from different ISA builds never share a row.
    let mut i = base.clone();
    i.isa_build = "avx2".into();
    assert_ne!(h, i.hash());

    // §4.3: dataset checksums are part of the identity.
    let mut c = base.clone();
    c.base_checksum = 99;
    assert_ne!(h, c.hash());
}

#[test]
fn section_8_1_claims_are_encoded_honestly() {
    // "Anything promising ID-level equality for HNSW results is promising
    // something false. The spec does not."
    assert!(!Claim::BitExact.achievable(Scope::ExactSearch));
    assert!(!Claim::BitExact.achievable(Scope::AnnSearch));
    assert!(Claim::ValueWithinEpsilon.achievable(Scope::ExactSearch));
    assert!(!Claim::ValueWithinEpsilon.achievable(Scope::AnnSearch));
    assert!(Claim::StatisticalEquivalence.achievable(Scope::AnnSearch));
}

#[test]
fn malformed_quantized_results_cannot_pass_on_correct_ranks() {
    let reference = [ret(&[1, 2, 3], &[1., 2., 3.])];
    let held = crate::metamorphic::quantization_dominance(&[(1.0, 0.9), (2.0, 0.95)]);
    for scores in [
        vec![f64::NAN, 2., 3.],
        vec![1., 2., f64::INFINITY],
        vec![1., 2.],
    ] {
        let q = [ret(&[1, 2, 3], &scores)];
        assert!(!quantization_fidelity(&q, &reference, &gt3(), "sq8", &held).passed);
    }
    assert!(!quantization_fidelity(&[], &reference, &gt3(), "sq8", &held).passed);
}
