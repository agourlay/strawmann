//! The differ's tests, one module per concern.

use super::*;

mod tier_tests {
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
        // the single-engine case — an ISA-matrix cell that cannot say which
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
    use crate::engine::IdVariant;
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
                ids: (900..900 + k as u32).collect(),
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
        // §8.5 T2: "their ordering is arbitrary in both engines" — a tie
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
        assert!(compare_ranks(&mixed, &mixed, &e).passed);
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
}

mod licensing_tests {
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
}

mod t1_adjudication_tests {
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
        let e = tolerance::calibrate(
            Metric::Euclid,
            128,
            Distribution::default(),
            Distribution::default(),
            tolerance::DEFAULT_MULTIPLE,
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
        let e = tolerance::calibrate(
            Metric::Euclid,
            128,
            Distribution::default(),
            Distribution::default(),
            tolerance::DEFAULT_MULTIPLE,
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
}

/// The boundary-tie exemption: an id at the k-th/(k+1)-th tie is a coin toss
/// in both engines, and must not be a T1 or T2 red. Everything else stays a
/// violation.
mod boundary_tie_tests {
    use super::*;
    use crate::fixtures::{abs_eps, gt, ret as r};
    use rand::{RngExt, SeedableRng};

    const EPS: f64 = 1e-6;

    fn e() -> Epsilon {
        abs_eps(EPS)
    }

    // (a) identical except the last id, both last scores equal.
    #[test]
    fn a_boundary_tie_broken_differently_is_excused() {
        let a = r(&[1, 2, 3], &[1.0, 2.0, 3.0]);
        let b = r(&[1, 2, 4], &[1.0, 2.0, 3.0]);
        assert!(ids_agree_up_to_ties(&a, &b, &e()).is_ok());
        assert!(ids_agree_up_to_ties(&b, &a, &e()).is_ok());
    }

    // (b) the two last scores differ by ε/2: still a tie.
    #[test]
    fn a_boundary_tie_within_half_epsilon_is_excused() {
        let a = r(&[1, 2, 3], &[1.0, 2.0, 3.0]);
        let b = r(&[1, 2, 4], &[1.0, 2.0, 3.0 + EPS / 2.0]);
        assert!(ids_agree_up_to_ties(&a, &b, &e()).is_ok());
        assert!(ids_agree_up_to_ties(&b, &a, &e()).is_ok());
        let c = r(&[1, 2, 4], &[1.0, 2.0, 3.0 - EPS / 2.0]);
        assert!(ids_agree_up_to_ties(&a, &c, &e()).is_ok());
    }

    // (c) the two last scores differ by 2ε: not a tie, a different point.
    #[test]
    fn a_last_id_two_epsilon_past_the_other_cut_is_a_violation() {
        let a = r(&[1, 2, 3], &[1.0, 2.0, 3.0]);
        let b = r(&[1, 2, 4], &[1.0, 2.0, 3.0 + 2.0 * EPS]);
        let err = ids_agree_up_to_ties(&a, &b, &e()).unwrap_err();
        assert!(err.contains("id sets differ"), "{err}");
        assert!(err.contains("[3]") && err.contains("[4]"), "{err}");
        assert!(ids_agree_up_to_ties(&b, &a, &e()).is_err());
        let c = r(&[1, 2, 4], &[1.0, 2.0, 3.0 - 2.0 * EPS]);
        assert!(ids_agree_up_to_ties(&a, &c, &e()).is_err());
    }

    // (d) an interior swap outside a tie.
    #[test]
    fn an_interior_swap_across_a_gap_is_a_violation_even_with_a_boundary_tie() {
        // Same multiset, ids 1 and 2 swapped across a real gap; the cut ties.
        let a = r(&[1, 2, 3, 4], &[1.0, 2.0, 3.0, 3.0]);
        let b = r(&[2, 1, 4, 3], &[1.0, 2.0, 3.0, 3.0]);
        let err = ids_agree_up_to_ties(&a, &b, &e()).unwrap_err();
        assert!(err.contains("across a gap wider than ε"), "{err}");
        // The boundary swap alone is fine.
        let c = r(&[1, 2, 4, 3], &[1.0, 2.0, 3.0, 3.0]);
        assert!(ids_agree_up_to_ties(&a, &c, &e()).is_ok());
    }

    // (e) an id missing from the interior even though the cut ties.
    #[test]
    fn a_missing_interior_id_is_a_violation_even_when_the_cut_ties() {
        let a = r(&[1, 2, 3, 4], &[1.0, 2.0, 3.0, 3.0]);
        let b = r(&[1, 9, 3, 5], &[1.0, 2.0, 3.0, 3.0]);
        let err = ids_agree_up_to_ties(&a, &b, &e()).unwrap_err();
        assert!(err.contains("id sets differ"), "{err}");
        assert!(err.contains("[2]"), "the interior id is named: {err}");
        assert!(err.contains("[9]"), "{err}");
        // With the interior restored, only the boundary differs: excused.
        let c = r(&[1, 2, 3, 5], &[1.0, 2.0, 3.0, 3.0]);
        assert!(ids_agree_up_to_ties(&a, &c, &e()).is_ok());
        // An interior id at the *score* of the cut but not present in the
        // other list at all, where the other list holds an id the first does
        // not at an interior score: still a violation.
        let d = r(&[1, 8, 3, 4], &[1.0, 3.0, 3.0, 3.0]);
        assert!(ids_agree_up_to_ties(&a, &d, &e()).is_err());
    }

    // (f) a 3-wide boundary class, each engine returns a different 2 of 3.
    #[test]
    fn a_three_wide_boundary_class_cut_two_ways_is_excused() {
        let a = r(&[1, 2, 10, 11], &[1.0, 2.0, 5.0, 5.0]);
        let b = r(&[1, 2, 11, 12], &[1.0, 2.0, 5.0, 5.0]);
        let c = r(&[1, 2, 12, 10], &[1.0, 2.0, 5.0, 5.0]);
        for (x, y) in [(&a, &b), (&b, &a), (&a, &c), (&c, &a), (&b, &c), (&c, &b)] {
            assert!(
                ids_agree_up_to_ties(x, y, &e()).is_ok(),
                "{:?} vs {:?}",
                x.ids,
                y.ids
            );
            assert!(compare_ranks(std::slice::from_ref(x), std::slice::from_ref(y), &e()).passed);
        }
        // But a member of the class that has *left* the tie is not excused.
        let d = r(&[1, 2, 11, 12], &[1.0, 2.0, 5.0, 5.0 + 3.0 * EPS]);
        assert!(ids_agree_up_to_ties(&a, &d, &e()).is_err());
    }

    // (f') an id excused at the cut on one side sits in a non-final ε-class
    // on that side only: the anchor-based cuts put a's id 2 (5+0.9ε) in the
    // first class and id 3 (5+1.1ε) in the second, while b holds 3 in its
    // first class. T1 passes (2 and 7 are boundary-tie members the other side
    // cut); T2 must not report segment 0..2 as [1] vs [1,3].
    #[test]
    fn t2_merges_segments_from_the_first_excused_id_so_t1_pass_implies_t2_pass() {
        let a = r(&[1, 2, 3], &[5.0, 5.0 + 0.9 * EPS, 5.0 + 1.1 * EPS]);
        let b = r(&[1, 3, 7], &[5.0, 5.0 + 0.9 * EPS, 5.0 + 1.1 * EPS]);
        assert!(ids_agree_up_to_ties(&a, &b, &e()).is_ok());
        assert!(ids_agree_up_to_ties(&b, &a, &e()).is_ok());
        let t2 = compare_ranks(std::slice::from_ref(&a), std::slice::from_ref(&b), &e());
        assert!(t2.passed, "T1 passed, T2 did not: {}", t2.detail);
        let t2 = compare_ranks(std::slice::from_ref(&b), std::slice::from_ref(&a), &e());
        assert!(t2.passed, "T1 passed, T2 did not (reversed): {}", t2.detail);
        // The merge does not excuse an interior difference before it: id 9
        // for id 1, at the same score, is still a mismatch.
        let c = r(&[9, 3, 7], &[5.0, 5.0 + 0.9 * EPS, 5.0 + 1.1 * EPS]);
        assert!(!compare_ranks(std::slice::from_ref(&a), std::slice::from_ref(&c), &e()).passed);
        // Nor one well before the excused class.
        let d = r(&[1, 2, 5, 6], &[1.0, 2.0, 5.0 + 0.9 * EPS, 5.0 + 1.1 * EPS]);
        let f = r(&[1, 8, 6, 7], &[1.0, 2.0, 5.0 + 0.9 * EPS, 5.0 + 1.1 * EPS]);
        assert!(!compare_ranks(std::slice::from_ref(&d), std::slice::from_ref(&f), &e()).passed);
    }

    #[test]
    fn a_length_mismatch_is_never_excused_by_the_cut() {
        let a = r(&[1, 2, 3], &[1.0, 2.0, 3.0]);
        let b = r(&[1, 2], &[1.0, 2.0]);
        assert!(ids_agree_up_to_ties(&a, &b, &e()).is_err());
        assert!(ids_agree_up_to_ties(&b, &a, &e()).is_err());
        // Even where the extra id ties the shorter list's cut.
        let c = r(&[1, 2, 3], &[1.0, 2.0, 2.0]);
        assert!(ids_agree_up_to_ties(&c, &b, &e()).is_err());
    }

    #[test]
    fn excused_at_cut_needs_both_cuts_to_tie() {
        let a = r(&[1, 2, 3], &[1.0, 2.0, 3.0]);
        let same = r(&[1, 2, 4], &[1.0, 2.0, 3.0]);
        let far = r(&[1, 2, 4], &[1.0, 2.0, 3.0 + 2.0 * EPS]);
        assert!(excused_at_cut(&a, 2, &same, &e()));
        assert!(!excused_at_cut(&a, 2, &far, &e()));
        // An interior position never is, however the cuts stand.
        assert!(!excused_at_cut(&a, 1, &same, &e()));
        // Empty lists have no cut.
        let empty = r(&[], &[]);
        assert!(!excused_at_cut(&a, 2, &empty, &e()));
    }

    /// A random pair of lists that differ only by (i) order within ε-tie
    /// classes and (ii) which members of the boundary class made the cut.
    /// `interior` is the number of positions before the boundary class.
    struct Pair {
        a: Returned,
        b: Returned,
        interior: usize,
        next_id: u32,
    }

    fn gen_pair(seed: u64) -> Pair {
        gen_pair_gap(seed, 3.0)
    }

    /// `gap` is the least distance, in ε, between one class's base score and
    /// the next's.
    fn gen_pair_gap(seed: u64, gap: f64) -> Pair {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let n_classes = rng.random_range(2..=5);
        let mut next_id: u32 = 100;
        let mut base = 1.0f64;
        let mut a_ids = Vec::new();
        let mut a_scores = Vec::new();
        let mut b_ids = Vec::new();
        let mut b_scores = Vec::new();
        let mut interior = 0;
        for c in 0..n_classes {
            let size = rng.random_range(1..=3usize);
            let boundary = c + 1 == n_classes;
            // The boundary class draws from a pool up to two wider than the
            // number of slots left; the two lists cut it independently.
            let pool_size = if boundary {
                size + rng.random_range(0..=2usize)
            } else {
                size
            };
            let pool: Vec<(u32, f64)> = (0..pool_size)
                .map(|_| {
                    let id = next_id;
                    next_id += 1;
                    (id, base + rng.random::<f64>() * EPS / 2.0)
                })
                .collect();
            let pick = |rng: &mut rand_chacha::ChaCha8Rng| -> Vec<(u32, f64)> {
                let mut p = pool.clone();
                // Fisher-Yates, then take `size`: a random subset in random order.
                for i in (1..p.len()).rev() {
                    let j = rng.random_range(0..=i);
                    p.swap(i, j);
                }
                p.truncate(size);
                p
            };
            for (id, s) in pick(&mut rng) {
                a_ids.push(id);
                a_scores.push(s);
            }
            for (id, s) in pick(&mut rng) {
                b_ids.push(id);
                // Each engine's own arithmetic: perturbed by < ε/8.
                b_scores.push(s + (rng.random::<f64>() - 0.5) * EPS / 4.0);
            }
            if !boundary {
                interior += size;
            }
            base += gap * EPS + rng.random::<f64>();
        }
        Pair {
            a: Returned {
                ids: a_ids,
                scores: a_scores,
            },
            b: Returned {
                ids: b_ids,
                scores: b_scores,
            },
            interior,
            next_id,
        }
    }

    // (g) the property, ~1000 seeds each way.
    #[test]
    fn property_tie_permutations_and_boundary_cuts_always_pass() {
        let e = e();
        for seed in 0..1000u64 {
            let p = gen_pair(seed);
            assert!(
                ids_agree_up_to_ties(&p.a, &p.b, &e).is_ok(),
                "seed {seed}: {:?}/{:?} vs {:?}/{:?}: {:?}",
                p.a.ids,
                p.a.scores,
                p.b.ids,
                p.b.scores,
                ids_agree_up_to_ties(&p.a, &p.b, &e)
            );
            assert!(
                ids_agree_up_to_ties(&p.b, &p.a, &e).is_ok(),
                "seed {seed} (reversed)"
            );
            let t2 = compare_ranks(std::slice::from_ref(&p.a), std::slice::from_ref(&p.b), &e);
            assert!(t2.passed, "seed {seed}: T2 {}", t2.detail);
            assert!(
                crate::metamorphic::permutation_invariance(
                    std::slice::from_ref(&p.a),
                    std::slice::from_ref(&p.b),
                    &e
                )
                .held,
                "seed {seed}: permutation invariance"
            );
        }
    }

    // (g') the same property with the classes closer together, down to 1.5ε
    // between class bases (members spread over ε/2, perturbed by ε/8): the
    // anchor-based cuts can then differ between the sides. Wherever T1
    // passes, T2 must.
    #[test]
    fn property_t1_pass_implies_t2_pass_with_class_gaps_down_to_1_5_eps() {
        let e = e();
        for gap in [1.5f64, 2.0, 2.5] {
            let mut t1_passed = 0usize;
            for seed in 0..1000u64 {
                let p = gen_pair_gap(seed, gap);
                let ab = ids_agree_up_to_ties(&p.a, &p.b, &e).is_ok();
                let ba = ids_agree_up_to_ties(&p.b, &p.a, &e).is_ok();
                if !(ab && ba) {
                    continue;
                }
                t1_passed += 1;
                let t2 = compare_ranks(std::slice::from_ref(&p.a), std::slice::from_ref(&p.b), &e);
                assert!(
                    t2.passed,
                    "gap {gap}ε seed {seed}: T1 passed, T2 {}: {:?}/{:?} vs {:?}/{:?}",
                    t2.detail, p.a.ids, p.a.scores, p.b.ids, p.b.scores
                );
                let t2 = compare_ranks(std::slice::from_ref(&p.b), std::slice::from_ref(&p.a), &e);
                assert!(
                    t2.passed,
                    "gap {gap}ε seed {seed} (reversed): T2 {}",
                    t2.detail
                );
            }
            assert!(
                t1_passed > 500,
                "gap {gap}ε: only {t1_passed}/1000 pairs passed T1"
            );
        }
    }

    #[test]
    fn property_one_perturbed_interior_id_always_fails() {
        let e = e();
        for seed in 0..1000u64 {
            let mut p = gen_pair(seed);
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ 0xdead_beef);
            let victim = rng.random_range(0..p.interior);
            // Replace one non-tied id in `b` by a point neither list holds,
            // at the very same score: only the identity changes.
            p.b.ids[victim] = p.next_id;
            assert!(
                ids_agree_up_to_ties(&p.a, &p.b, &e).is_err(),
                "seed {seed}: pos {victim} of {:?} replaced and T1 still passed",
                p.a.ids
            );
            assert!(
                ids_agree_up_to_ties(&p.b, &p.a, &e).is_err(),
                "seed {seed} (reversed)"
            );
            let t2 = compare_ranks(&[p.a.clone()], &[p.b.clone()], &e);
            assert!(!t2.passed, "seed {seed}: T2 {}", t2.detail);
            assert!(
                !crate::metamorphic::permutation_invariance(&[p.a.clone()], &[p.b.clone()], &e)
                    .held
            );
        }
    }

    #[test]
    fn property_one_interior_id_moved_across_a_gap_always_fails() {
        let e = e();
        for seed in 0..1000u64 {
            let mut p = gen_pair(seed);
            // Move the first id (lowest score, its own class or the head of
            // it) to the cut, shifting the rest up: the multiset is intact
            // but that id crossed at least 3ε.
            let first = p.b.ids.remove(0);
            p.b.ids.push(first);
            assert!(
                ids_agree_up_to_ties(&p.a, &p.b, &e).is_err(),
                "seed {seed}: {:?} rotated to {:?} passed",
                p.a.ids,
                p.b.ids
            );
            assert!(
                !compare_ranks(&[p.a.clone()], &[p.b.clone()], &e).passed,
                "seed {seed}"
            );
        }
    }

    // (h) T2's last class compares minus the boundary members the other side cut.
    #[test]
    fn t2_excuses_the_boundary_tie_and_nothing_else() {
        let e = e();
        let a = vec![r(&[1, 2, 3], &[5.0, 7.0, 9.0])];
        let b = vec![r(&[1, 2, 4], &[5.0, 7.0, 9.0])];
        let t = compare_ranks(&a, &b, &e);
        assert!(t.passed, "{}", t.detail);
        assert!(t.detail.contains("0/"), "{}", t.detail);

        // 2ε apart at the cut: different points.
        let far = vec![r(&[1, 2, 4], &[5.0, 7.0, 9.0 + 2.0 * EPS])];
        let t = compare_ranks(&a, &far, &e);
        assert!(!t.passed, "{}", t.detail);
        assert!(t.detail.contains("1/"), "{}", t.detail);

        // A wider boundary class, cut differently, with the class shuffled.
        let a = vec![r(&[1, 2, 3, 4], &[5.0, 7.0, 7.0, 7.0])];
        let b = vec![r(&[1, 4, 5, 2], &[5.0, 7.0, 7.0, 7.0])];
        assert!(compare_ranks(&a, &b, &e).passed);

        // Two of the three boundary members replaced: the pool behind the
        // cut is five wide, each engine returned three of it. Still excused.
        let c = vec![r(&[1, 9, 3, 5], &[5.0, 7.0, 7.0, 7.0])];
        assert!(compare_ranks(&a, &c, &e).passed);
        // An id *outside* the boundary class swapped for another is a T2
        // mismatch even when the cut is also broken differently.
        let d = vec![r(&[9, 2, 3, 5], &[5.0, 7.0, 7.0, 7.0])];
        let t = compare_ranks(&a, &d, &e);
        assert!(!t.passed, "{}", t.detail);
        assert!(t.detail.contains("1/"), "{}", t.detail);
    }

    // (j) the recorded situation: bit-identical scores, a few queries with the
    // boundary broken differently.
    #[test]
    fn t1_and_t2_pass_on_the_recorded_sift_boundary_ties() {
        let e = e();
        let n = 50usize;
        let k = 10usize;
        // Every query: neighbours 1..=10 at distances 1..=10; a hidden id 11
        // also at distance 10 ties the cut. The oracle lists 1..=10.
        let gt = gt(
            Metric::Euclid,
            1000,
            k,
            (0..n).flat_map(|_| 1..=k as u32).collect(),
            (0..n).flat_map(|_| (1..=k).map(|i| i as f64)).collect(),
        );
        let ours: Vec<Returned> = (0..n)
            .map(|_| Returned {
                ids: (1..=k as u32).collect(),
                scores: (1..=k).map(|i| i as f64).collect(),
            })
            .collect();
        let mut theirs = ours.clone();
        for qi in [3usize, 17, 29, 44] {
            theirs[qi].ids[k - 1] = 11; // same score, the other coin toss
        }
        let t1 = compare_exact(&ours, &theirs, &gt, &e, k, None);
        assert!(t1.passed, "T1: {}", t1.detail);
        assert!(!t1.detail.contains("id sets differ"), "{}", t1.detail);
        let t2 = compare_ranks(&ours, &theirs, &e);
        assert!(t2.passed, "T2: {}", t2.detail);
        assert!(
            t2.detail.contains("0/"),
            "no equivalence class differs: {}",
            t2.detail
        );
        // Kendall τ is unaffected by the boundary swap (τ is over common ids)
        // and RBO barely.
        assert!(t2.detail.contains("τ=1.0000"), "{}", t2.detail);

        // The same four queries with the *ninth* id swapped are a real
        // divergence, and both tiers say so.
        let mut wrong = ours.clone();
        for qi in [3usize, 17, 29, 44] {
            wrong[qi].ids[k - 2] = 11;
        }
        let t1 = compare_exact(&ours, &wrong, &gt, &e, k, None);
        assert!(!t1.passed, "T1: {}", t1.detail);
        assert!(t1.detail.contains("id sets differ"), "{}", t1.detail);
        assert!(
            t1.detail
                .contains("only in ours: [9], only in theirs: [11]"),
            "{}",
            t1.detail
        );
        assert!(!compare_ranks(&ours, &wrong, &e).passed);
    }
}

mod kendall_and_t4_tests {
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
}

mod metamorphic_tier_tests {
    use super::*;
    use crate::metamorphic;

    fn prop(name: &'static str, held: bool) -> metamorphic::PropertyResult {
        metamorphic::PropertyResult {
            name,
            held,
            detail: format!("{name} detail"),
        }
    }

    #[test]
    fn the_metamorphic_tier_passes_on_strawmann_alone() {
        // Qdrant failing a property is a finding, not a failure of the row.
        let (console, t) = metamorphic_tier(
            &[prop("a", true), prop("b", true)],
            &[prop("a", true), prop("b", false)],
        );
        assert!(t.passed);
        assert_eq!(t.tier, Tier::Metamorphic);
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
            "1 properties (strawmann/qdrant): a=FAIL/ok; strawmann violated: a: a detail"
        );
        assert_eq!(console[1], "    strawmann: a detail");
    }
}
