//! The oracle's tests, one module per concern.

use super::*;

mod oracle_tests {
    use super::*;
    use crate::fixtures::gt;

    #[test]
    fn euclid_returns_the_distance_not_its_square() {
        // §8.3 trap 1, in the oracle.
        let a = [0.0f32, 0.0, 0.0];
        let b = [3.0f32, 4.0, 0.0];
        assert_eq!(score(Metric::Euclid, &a, &b), 5.0);
        assert!(Metric::Euclid.lower_is_better());
    }

    #[test]
    fn manhattan_returns_the_l1_distance() {
        let a = [0.0f32, 0.0, 0.0];
        let b = [3.0f32, -4.0, 1.0];
        assert_eq!(score(Metric::Manhattan, &a, &b), 8.0);
    }

    #[test]
    fn dot_keeps_its_sign() {
        let a = [1.0f32, 0.0];
        let b = [-1.0f32, 0.0];
        assert_eq!(score(Metric::Dot, &a, &b), -1.0);
        assert!(!Metric::Dot.lower_is_better());
    }

    #[test]
    fn cosine_preserves_direction_when_the_squared_length_overflows() {
        for dim in [2, 16, 63] {
            let mut input = vec![0.0; dim];
            input[..2].copy_from_slice(&[3e37, -4e37]);
            let normalized = cosine_preprocess(&input);
            assert!((normalized[0] - 0.6).abs() < 1e-6);
            assert!((normalized[1] + 0.8).abs() < 1e-6);
        }
    }

    #[test]
    fn cosine_short_circuit_matches_qdrant() {
        // §8.3 trap 3. A vector already within 1e-6 of unit *squared* length is
        // returned untouched.
        let v = vec![1.0f32, 0.0, 0.0, 0.0];
        assert_eq!(cosine_preprocess(&v), v);

        // 3-4-5 triangle: squared length 25, well outside the window.
        let v = vec![3.0f32, 4.0, 0.0, 0.0];
        let out = cosine_preprocess(&v);
        assert!((out[0] - 0.6).abs() < 1e-6);
        assert!((out[1] - 0.8).abs() < 1e-6);

        // A zero vector must not divide by zero.
        let v = vec![0.0f32; 8];
        assert_eq!(cosine_preprocess(&v), v);
    }

    #[test]
    fn the_length_is_summed_in_qdrants_avx_order_not_left_to_right() {
        // `norm.zig`'s vector: 1e4 then ones. ulp(1e8) is 8, so a strict f32
        // sum stays at 1e8, while the 31 AVX lanes that never see the 1e8 term
        // keep their 32 ones each: 1e8 + 31 * 32, exactly representable.
        let mut v = vec![1.0f32; 1024];
        v[0] = 1.0e4;
        assert_eq!(squared_length_scalar(&v), 1.0e8);
        assert_eq!(squared_length_avx(&v), 100_000_992.0);
        assert_eq!(squared_length(&v), squared_length_avx(&v));
        let out = cosine_preprocess(&v);
        assert_eq!(out[1], 1.0 / 100_000_992.0f32.sqrt());
        // Below d=32 Qdrant takes the SSE order, below d=16 the scalar one.
        assert_eq!(squared_length(&v[..20]), squared_length_sse(&v[..20]));
        assert_eq!(squared_length(&v[..8]), squared_length_scalar(&v[..8]));
    }

    #[test]
    fn take_k_orders_totally_even_with_nan_and_signed_zeros() {
        let n = |id: u32, score: f64| Neighbour { id, score };
        let all = vec![
            n(0, 1.0),
            n(1, f64::NAN),
            n(2, 0.0),
            n(3, -0.0),
            n(4, 2.0),
            n(5, f64::NAN),
        ];
        // Partitioned at every k, the result is the prefix of the full order.
        let full = take_k(Metric::Euclid, all.len(), &mut all.clone());
        let ids: Vec<u32> = full.iter().map(|x| x.id).collect();
        // The zeros tie and fall to the id; NaN sorts after every number.
        assert_eq!(ids, vec![2, 3, 0, 4, 1, 5]);
        for k in 1..all.len() {
            let got: Vec<u32> = take_k(Metric::Euclid, k, &mut all.clone())
                .iter()
                .map(|x| x.id)
                .collect();
            assert_eq!(got, ids[..k], "k={k}");
        }
    }

    #[test]
    fn the_sse_lanes_are_reduced_in_hsum128_order() {
        // `hsum128_ps_sse` adds lanes 0+2 and 1+3 first. Squared lanes
        // [2^24, 1, 0, 1]: (2^24 + 0) + (1 + 1) is exact, while
        // (2^24 + 1) + (0 + 1) loses both ones to round-half-even.
        let mut v = vec![0.0f32; 16];
        v[0] = 4096.0;
        v[1] = 1.0;
        v[3] = 1.0;
        assert_eq!(squared_length_sse(&v), 16_777_218.0);
    }

    #[test]
    fn cosine_scales_by_the_reciprocal_from_d32_and_divides_below() {
        // The pinned Qdrant multiplies by `1 / sqrt(len)` on its AVX path
        // (#8650) and divides on SSE and scalar. The two round differently on
        // some components, so pin each side bit for bit and check the
        // vectors were ones where the choice shows.
        let mut state = 0x2545_f491u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 8.0 - 4.0
        };
        let mut differs = 0;
        for dim in [20usize, 1536] {
            for _ in 0..8 {
                let v: Vec<f32> = (0..dim).map(|_| next()).collect();
                let len = squared_length(&v).sqrt();
                let out = cosine_preprocess(&v);
                for (x, o) in v.iter().zip(&out) {
                    let want = if dim >= 32 { x * (1.0 / len) } else { x / len };
                    assert_eq!(o.to_bits(), want.to_bits());
                    differs += usize::from((x * (1.0 / len)).to_bits() != (x / len).to_bits());
                }
            }
        }
        assert!(differs > 0);
    }

    #[test]
    fn cosine_length_test_is_on_the_squared_length() {
        // Squared length 1.0000005 is inside the window; its square root is
        // 1.00000025, so a root-based test would accept a wider band. Pin the
        // squared form.
        let mut v = vec![0.0f32; 2];
        v[0] = (1.0000005f32).sqrt();
        let before = v.clone();
        assert_eq!(cosine_preprocess(&v), before);
    }

    #[test]
    fn top_k_breaks_ties_by_lowest_id() {
        // Three identical vectors: the oracle must be deterministic about which
        // it lists, or the ground truth varies run to run.
        let dim = 2;
        let base: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let q = [1.0f32, 0.0];
        let top = top_k(Metric::Dot, &base, 3, dim, &q, 2);
        assert_eq!(top[0].id, 0);
        assert_eq!(top[1].id, 1);
    }

    #[test]
    fn top_k_orders_euclid_by_increasing_distance() {
        let dim = 2;
        let base: Vec<f32> = vec![10.0, 0.0, 1.0, 0.0, 5.0, 0.0];
        let q = [0.0f32, 0.0];
        let top = top_k(Metric::Euclid, &base, 3, dim, &q, 3);
        assert_eq!(top[0].id, 1); // distance 1
        assert_eq!(top[1].id, 2); // distance 5
        assert_eq!(top[2].id, 0); // distance 10
        assert_eq!(top[0].score, 1.0);
    }

    #[test]
    fn ground_truth_round_trips_and_is_deterministic() {
        let dim = 8;
        let n = 50;
        let nq = 5;
        let base: Vec<f32> = (0..n * dim)
            .map(|i| ((i * 37 % 101) as f32) / 101.0)
            .collect();
        let queries: Vec<f32> = (0..nq * dim)
            .map(|i| ((i * 53 % 97) as f32) / 97.0)
            .collect();

        let a = compute(Metric::Euclid, &base, n, &queries, nq, dim, 10);
        let b = compute(Metric::Euclid, &base, n, &queries, nq, dim, 10);
        assert_eq!(a.ids, b.ids);
        assert_eq!(a.base_checksum, b.base_checksum);
        assert_eq!(a.ids.len(), nq * 10);
    }

    #[test]
    fn fnv1a_and_the_checksums_over_it_keep_their_published_values() {
        // The standard FNV-1a 64 test vectors.
        let of = |b: &[u8]| {
            let mut h = Fnv1a::new();
            h.write(b);
            h.finish()
        };
        assert_eq!(of(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(of(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(of(b"foobar"), 0x8594_4171_f739_67e8);
        // Split writes are one stream.
        let mut h = Fnv1a::new();
        h.write(b"foo");
        h.write(b"bar");
        assert_eq!(h.finish(), of(b"foobar"));
        // Little-endian element bytes, in order.
        assert_eq!(checksum_f32(&[1.0, -2.5]), 0x09e6_29ee_2dfd_b3f8);
        assert_eq!(checksum_ids(&[0x006f_6f66, 0x0072_6162]), of(b"foo\0bar\0"));
        assert_eq!(condition_hash("foobar"), of(b"foobar"));
    }

    #[test]
    fn a_point_ties_the_cut_within_tol_either_side_and_never_on_nan() {
        assert!(ties_at_cut(2.0, 2.0, 0.0));
        assert!(ties_at_cut(2.05, 2.0, 0.1) && ties_at_cut(1.95, 2.0, 0.1));
        // Beating the k-th by more than the width is not a tie.
        assert!(!ties_at_cut(2.2, 2.0, 0.1) && !ties_at_cut(1.8, 2.0, 0.1));
        assert!(!ties_at_cut(f64::NAN, 2.0, 1.0) && !ties_at_cut(2.0, f64::NAN, 1.0));
    }

    #[test]
    fn a_written_str_keeps_its_boundary() {
        let of = |parts: &[&str]| {
            let mut h = Fnv1a::new();
            for p in parts {
                h.write_str(p);
            }
            h.finish()
        };
        assert_ne!(of(&["ab", "c"]), of(&["a", "bc"]));
        assert_ne!(of(&["", "x"]), of(&["x", ""]));
    }

    #[test]
    fn check_inputs_refuses_another_base_query_or_metric() {
        let (base, queries) = (vec![1.0f32, 2.0, 3.0, 4.0], vec![0.5f32, 0.5]);
        let gt = compute(Metric::Euclid, &base, 2, &queries, 1, 2, 1);
        gt.check_inputs(&base, &queries, Metric::Euclid).unwrap();
        let other = vec![9.0f32, 2.0, 3.0, 4.0];
        let err = |r: anyhow::Result<()>| r.unwrap_err().to_string();
        assert!(err(gt.check_inputs(&other, &queries, Metric::Euclid)).contains("base file"));
        assert!(err(gt.check_inputs(&base, &other[..2], Metric::Euclid)).contains("query file"));
        assert!(err(gt.check_inputs(&base, &queries, Metric::Cosine)).contains("--metric"));
    }

    #[test]
    fn judge_at_accepts_a_tie_at_the_boundary() {
        // §4.3: "Strict ID matching understates recall on any dataset
        // containing duplicate or near-duplicate vectors."
        let gt = gt(Metric::Euclid, 100, 3, vec![1, 2, 3], vec![0.5, 0.7, 0.9]);
        // An id in the list is correct regardless of score.
        assert_eq!(gt.judge_at(0, 3, 2, 0.7, None, 1e-6), Judgement::Correct);
        // An id not in the list, but tying the k-th score, is also correct.
        assert_eq!(
            gt.judge_at(0, 3, 99, 0.9 + 1e-9, None, 1e-6),
            Judgement::Correct
        );
        // An id not in the list and clearly worse is not.
        assert_eq!(gt.judge_at(0, 3, 99, 2.0, None, 1e-6), Judgement::Miss);
    }

    #[test]
    fn gt_diff_separates_boundary_from_interior_disagreement() {
        let gt = gt(
            Metric::Euclid,
            10,
            10,
            (0..30).map(|i| (i % 10) as u32).collect(),
            vec![0.0; 30],
        );
        let mut published: Vec<u32> = gt.ids.clone();
        // Query 0 identical; query 1 differs at the last position; query 2
        // differs at position 0.
        published[19] = 99;
        published[20] = 99;

        let d = diff_against_published(&gt, &published);
        assert_eq!(d.queries, 3);
        assert_eq!(d.identical, 1);
        assert_eq!(d.boundary_only, 1);
        assert_eq!(d.interior, 1);
    }

    #[test]
    fn a_ground_truth_padded_past_the_base_size_round_trips_through_json() {
        // n_base=2 < k=4: `compute` pads with NaN, and serde_json wrote it as
        // null and then failed to read the file it had just written.
        let base = vec![0.0f32, 0.0, 1.0, 0.0];
        let q = vec![0.0f32, 0.0];
        let gt = compute(Metric::Euclid, &base, 2, &q, 1, 2, 4);
        assert!(gt.scores[2].is_nan() && gt.scores[3].is_nan());
        assert_eq!(gt.ids[2], u32::MAX);
        let json = serde_json::to_string(&gt).unwrap();
        assert!(json.contains("null"));
        let back: GroundTruth = serde_json::from_str(&json).unwrap();
        assert_eq!(back.ids, gt.ids);
        assert_eq!(back.scores[0], 0.0);
        assert_eq!(back.scores[1], 1.0);
        assert!(back.scores[2].is_nan() && back.scores[3].is_nan());
    }

    #[test]
    fn a_non_member_that_claims_to_beat_the_kth_truth_is_impossible_not_correct() {
        let gt = gt(Metric::Euclid, 100, 3, vec![1, 2, 3], vec![0.5, 0.7, 0.9]);
        // Reported score 0.1 for id 99: closer than the true nearest, and not
        // in the truth. The exhaustive scan would have listed it; the engine
        // is lying about the id or the score.
        assert_eq!(
            gt.judge_at(0, 3, 99, 0.1, None, 1e-6),
            Judgement::ImpossibleScore
        );
        // A boundary tie is still correct, and a plain miss a plain miss.
        assert_eq!(gt.judge_at(0, 3, 99, 0.9, None, 1e-6), Judgement::Correct);
        assert_eq!(gt.judge_at(0, 3, 99, 2.0, None, 1e-6), Judgement::Miss);
        // Members are correct whatever they report.
        assert_eq!(gt.judge_at(0, 3, 2, 0.1, None, 1e-6), Judgement::Correct);

        // With the oracle's own score for the point, the reported one is
        // ignored: an engine claiming 0.9 (a tie) for a point that is really
        // at 2.0 gets a miss.
        assert_eq!(gt.judge_at(0, 3, 99, 0.9, Some(2.0), 1e-6), Judgement::Miss);
        // And a claimed 5.0 for a point really at 0.9 is a tie, hence correct.
        assert_eq!(
            gt.judge_at(0, 3, 99, 5.0, Some(0.9), 1e-6),
            Judgement::Correct
        );

        // Similarity metrics flip "better".
        let sim = GroundTruth {
            metric: Metric::Dot,
            scores: vec![0.9, 0.7, 0.5],
            ..gt.clone()
        };
        assert_eq!(
            sim.judge_at(0, 3, 99, 0.99, None, 1e-6),
            Judgement::ImpossibleScore
        );
        assert_eq!(sim.judge_at(0, 3, 99, 0.1, None, 1e-6), Judgement::Miss);
    }

    #[test]
    fn the_rescorer_reproduces_the_oracle_score_for_any_id() {
        let dim = 2;
        let base = vec![0.0f32, 0.0, 3.0, 4.0, 1.0, 1.0];
        let q = vec![0.0f32, 0.0];
        let r = Rescorer::new(Metric::Euclid, &base, 3, &q, 1, dim);
        assert_eq!(r.score(0, 1), Some(5.0));
        assert_eq!(r.score(0, 0), Some(0.0));
        // Not a base row: §4.3 says ids are row indices, so this is a finding.
        assert_eq!(r.score(0, 7), None);
        // Cosine goes through the same preprocessing as ingest.
        let c = Rescorer::new(Metric::Cosine, &base, 3, &[3.0f32, 4.0], 1, dim);
        assert!((c.score(0, 1).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cache_key_changes_with_every_invalidating_input() {
        // §4.3: "Ground truth is cached per `(dataset, subset size, metric)`
        // and recomputed when any of those change."
        let a = cache_key("sift1m", 1_000_000, Metric::Euclid, 100);
        assert_ne!(a, cache_key("sift1m", 500_000, Metric::Euclid, 100));
        assert_ne!(a, cache_key("sift1m", 1_000_000, Metric::Dot, 100));
        assert_ne!(a, cache_key("gist1m", 1_000_000, Metric::Euclid, 100));
        assert_ne!(a, cache_key("sift1m", 1_000_000, Metric::Euclid, 10));
    }

    #[test]
    fn a_condition_gets_its_own_cache_file() {
        // docs/workloads.md W12 point 3: keyed by "(dataset, metric, k,
        // condition) rather than by (dataset, metric, k)". Without the
        // condition two filters share a file and the second reads the first's
        // answer.
        let plain = cache_key("sift1m", 200_000, Metric::Euclid, 10);
        assert_eq!(
            cache_key_for("sift1m", 200_000, Metric::Euclid, 10, None),
            plain,
            "the unfiltered name is unchanged, so no cached truth is orphaned"
        );
        let a = cache_key_for("sift1m", 200_000, Metric::Euclid, 10, Some("a=keyword_7"));
        let b = cache_key_for("sift1m", 200_000, Metric::Euclid, 10, Some("a=keyword_8"));
        assert_ne!(a, b);
        assert_ne!(a, plain);
        assert_eq!(condition_hash("a=keyword_7"), condition_hash("a=keyword_7"));
        assert_ne!(condition_hash("a=keyword_7"), condition_hash("a=keyword_8"));
    }

    #[test]
    fn a_filtered_cache_file_is_keyed_by_its_matching_ids() {
        // The engine decides who matches, so one condition over two id sets
        // is two truths and must be two files.
        let c = "a in {keyword_0}";
        let k1 = filtered_cache_key("bench12", 200_000, Metric::Cosine, 100, c, &[1, 5, 9]);
        assert_eq!(
            k1,
            filtered_cache_key("bench12", 200_000, Metric::Cosine, 100, c, &[1, 5, 9])
        );
        assert_ne!(
            k1,
            filtered_cache_key("bench12", 200_000, Metric::Cosine, 100, c, &[1, 5, 10])
        );
        assert_ne!(
            k1,
            filtered_cache_key(
                "bench12",
                200_000,
                Metric::Cosine,
                100,
                "a in {keyword_1}",
                &[1, 5, 9]
            )
        );
        assert!(k1.ends_with(".gt.json"), "{k1}");
    }

    #[test]
    fn a_cached_filtered_truth_is_reused_only_for_its_own_inputs() {
        let (dim, n, k) = (4usize, 40usize, 5usize);
        let base: Vec<f32> = (0..n * dim).map(|i| (i as f32 * 0.37).sin()).collect();
        let queries: Vec<f32> = (0..3 * dim).map(|i| (i as f32 * 0.11).cos()).collect();
        let matching: Vec<u32> = (0..n as u32).step_by(3).collect();
        let c = "a in {keyword_0}";
        let gt = compute_filtered(Metric::Euclid, &base, n, &queries, 3, dim, k, c, &matching);
        let want = FilteredRequest {
            metric: Metric::Euclid,
            n_base: n,
            n_queries: 3,
            dim,
            k,
            base_checksum: checksum_f32(&base),
            query_checksum: checksum_f32(&queries),
            condition: c,
            n_matching: matching.len(),
        };
        assert_eq!(gt.reuse_refusal(&want), None);

        let other_base: Vec<f32> = base.iter().map(|x| x + 1.0).collect();
        let refused = gt.reuse_refusal(&FilteredRequest {
            base_checksum: checksum_f32(&other_base),
            k: 10,
            ..want
        });
        assert_eq!(refused.as_deref(), Some("k, base checksum differ"));

        // An unfiltered truth never stands in for a filtered one.
        let plain = compute(Metric::Euclid, &base, n, &queries, 3, dim, k);
        assert_eq!(
            plain
                .reuse_refusal(&FilteredRequest {
                    n_matching: n,
                    ..want
                })
                .as_deref(),
            Some("condition, matching count differ")
        );
    }

    #[test]
    fn restricting_to_every_id_is_the_unfiltered_computation() {
        // The restricted scan has to be the *same* computation over a subset,
        // not a second implementation of it.
        let (dim, n, k) = (4usize, 40usize, 5usize);
        let base: Vec<f32> = (0..n * dim).map(|i| (i % 17) as f32 * 0.5).collect();
        let queries: Vec<f32> = (0..3 * dim).map(|i| (i % 7) as f32).collect();
        let all: Vec<u32> = (0..n as u32).collect();
        let plain = compute(Metric::Euclid, &base, n, &queries, 3, dim, k);
        let filtered = compute_filtered(Metric::Euclid, &base, n, &queries, 3, dim, k, "all", &all);
        assert_eq!(plain.ids, filtered.ids);
        assert_eq!(plain.scores, filtered.scores);
        assert_eq!(filtered.n_matching, Some(n));
        assert_eq!(filtered.condition.as_deref(), Some("all"));
        assert!(plain.condition.is_none(), "the §4.3 cache stays unmarked");
    }

    #[test]
    fn a_filtered_truth_moves_both_the_ids_and_the_kth_distance() {
        // W12 point 3, as a case rather than a sentence: points on a line at
        // x = 0, 1, 2, ..., the query at the origin, and a condition keeping
        // every tenth. The unfiltered answer is 0,1,2 and the filtered one is
        // 9,19,29 -- and the k-th distance, which recall is scored against,
        // is not the same number.
        let (dim, n, k) = (2usize, 50usize, 3usize);
        let base: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0]).collect();
        let queries = [0.0f32, 0.0];
        let matching: Vec<u32> = (0..n as u32).filter(|i| i % 10 == 9).collect();
        let gt = compute_filtered(
            Metric::Euclid,
            &base,
            n,
            &queries,
            1,
            dim,
            k,
            "i%10==9",
            &matching,
        );
        assert_eq!(gt.neighbours(0), &[9, 19, 29]);
        assert_eq!(gt.n_matching, Some(5));
        let plain = compute(Metric::Euclid, &base, n, &queries, 1, dim, k);
        assert_eq!(plain.neighbours(0), &[0, 1, 2]);
        assert_ne!(plain.scores_for(0)[k - 1], gt.scores_for(0)[k - 1]);
    }

    #[test]
    fn a_condition_matching_fewer_than_k_says_how_many_it_had() {
        // W12 point 4: an engine returning all 2 matching points is exactly
        // right, and scores 0.2 at k=10 unless the denominator is
        // `min(k, n_matching)`. The truth carries the number that makes that
        // denominator computable.
        let (dim, n, k) = (2usize, 20usize, 5usize);
        let base: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0]).collect();
        let queries = [0.0f32, 0.0];
        let gt = compute_filtered(
            Metric::Euclid,
            &base,
            n,
            &queries,
            1,
            dim,
            k,
            "two",
            &[3u32, 7],
        );
        assert_eq!(gt.n_matching, Some(2));
        assert_eq!(&gt.neighbours(0)[..2], &[3, 7]);
        assert!(gt.neighbours(0)[2..].iter().all(|&i| i == u32::MAX));
    }

    #[test]
    fn an_id_the_corpus_does_not_hold_costs_that_point_not_the_run() {
        // The id set comes from what the engine says it holds; a point the
        // corpus lacks is skipped, and counted out of `n_matching`.
        let (dim, n, k) = (2usize, 10usize, 3usize);
        let base: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0]).collect();
        let queries = [0.0f32, 0.0];
        let gt = compute_filtered(
            Metric::Euclid,
            &base,
            n,
            &queries,
            1,
            dim,
            k,
            "oob",
            &[1u32, 99, 2],
        );
        assert_eq!(gt.n_matching, Some(2));
        assert_eq!(&gt.neighbours(0)[..2], &[1, 2]);
    }

    #[test]
    fn an_unfiltered_truth_writes_no_condition_and_old_files_still_load() {
        // 24 MiB of sift1m ground truth is already on disk without these
        // fields; a schema change that stopped reading it would recompute
        // every corpus.
        let gt = compute(
            Metric::Euclid,
            &[0.0, 0.0, 1.0, 1.0],
            2,
            &[0.0, 0.0],
            1,
            2,
            1,
        );
        let json = serde_json::to_string(&gt).expect("serialises");
        assert!(
            !json.contains("condition"),
            "no condition on an unfiltered truth"
        );
        assert!(!json.contains("n_matching"));
        let back: GroundTruth = serde_json::from_str(&json).expect("round-trips");
        assert!(back.condition.is_none() && back.n_matching.is_none());
    }
}

mod perf_equivalence_tests {
    use super::*;

    /// The partial sort must select the same k, in the same order, as the full
    /// sort it replaced. Both optimisations in this module are performance-only
    /// and this is what makes that claim checkable rather than asserted.
    fn top_k_reference(
        metric: Metric,
        base: &[f32],
        n: usize,
        dim: usize,
        query: &[f32],
        k: usize,
    ) -> Vec<Neighbour> {
        let mut all: Vec<Neighbour> = (0..n)
            .map(|i| Neighbour {
                id: i as u32,
                score: score(metric, query, &base[i * dim..(i + 1) * dim]),
            })
            .collect();
        let lower_better = metric.lower_is_better();
        all.sort_by(|a, b| {
            let ord = if lower_better {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            } else {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            };
            ord.then(a.id.cmp(&b.id))
        });
        all.truncate(k);
        all
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }

    #[test]
    fn partial_sort_matches_full_sort_bit_for_bit() {
        let dim = 16;
        let n = 2000;
        let mut st = 0x1234_5678u64;
        let base: Vec<f32> = (0..n * dim).map(|_| lcg(&mut st)).collect();

        for metric in [
            Metric::Euclid,
            Metric::Dot,
            Metric::Cosine,
            Metric::Manhattan,
        ] {
            for k in [1usize, 10, 100, 999] {
                let q: Vec<f32> = (0..dim).map(|_| lcg(&mut st)).collect();
                let got = top_k(metric, &base, n, dim, &q, k);
                let want = top_k_reference(metric, &base, n, dim, &q, k);
                assert_eq!(got.len(), want.len(), "{metric:?} k={k}");
                for (g, w) in got.iter().zip(want.iter()) {
                    assert_eq!(g.id, w.id, "{metric:?} k={k}");
                    // Bit-for-bit, not approximately: the same f64 additions in
                    // the same order must produce the same bits.
                    assert_eq!(g.score.to_bits(), w.score.to_bits(), "{metric:?} k={k}");
                }
            }
        }
    }

    /// Heavy ties are where an unstable partial sort would diverge from a
    /// stable full sort if the comparator were not a total order.
    #[test]
    fn partial_sort_is_deterministic_under_massive_ties() {
        let dim = 4;
        let n = 500;
        // Only 5 distinct vectors, so every score has ~100 exact ties.
        let base: Vec<f32> = (0..n)
            .flat_map(|i| {
                let v = (i % 5) as f32;
                vec![v, v + 1.0, v + 2.0, v + 3.0]
            })
            .collect();
        let q = [1.0f32, 2.0, 3.0, 4.0];
        let first = top_k(Metric::Euclid, &base, n, dim, &q, 50);
        let want = top_k_reference(Metric::Euclid, &base, n, dim, &q, 50);
        assert_eq!(
            first.iter().map(|n| n.id).collect::<Vec<_>>(),
            want.iter().map(|n| n.id).collect::<Vec<_>>(),
        );
        // And repeated runs agree with each other.
        for _ in 0..8 {
            let again = top_k(Metric::Euclid, &base, n, dim, &q, 50);
            assert_eq!(
                again.iter().map(|n| n.id).collect::<Vec<_>>(),
                first.iter().map(|n| n.id).collect::<Vec<_>>()
            );
        }
    }

    /// `compute` parallelises across queries; the ground truth must not depend
    /// on how many threads rayon happened to use.
    #[test]
    fn compute_is_independent_of_thread_count() {
        let dim = 8;
        let n = 400;
        let nq = 40;
        let mut st = 0xfeed_beefu64;
        let base: Vec<f32> = (0..n * dim).map(|_| lcg(&mut st)).collect();
        let queries: Vec<f32> = (0..nq * dim).map(|_| lcg(&mut st)).collect();

        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| compute(Metric::Cosine, &base, n, &queries, nq, dim, 10))
        };
        let a = run(1);
        let b = run(7);
        assert_eq!(a.ids, b.ids);
        assert_eq!(
            a.scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            b.scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        );
    }
}

mod gt_diff_tests {
    use super::*;

    fn gt(k: usize, rows: &[&[u32]]) -> GroundTruth {
        let ids: Vec<u32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        let scores = vec![0.0; ids.len()];
        crate::fixtures::gt(Metric::Euclid, 1000, k, ids, scores)
    }

    /// The distinction the whole diff turns on: a permuted tie run is not a
    /// disagreement about which vectors are nearest, and must not be counted as
    /// one. Without this the SIFT1M diff reports a convention mismatch as a
    /// correctness failure.
    #[test]
    fn reordered_ties_are_not_counted_as_interior_disagreements() {
        let ours = gt(4, &[&[10, 11, 12, 13]]);
        // Same four ids, first two swapped — a tie broken the other way.
        let published = [11u32, 10, 12, 13];
        let d = diff_against_published(&ours, &published);
        assert_eq!(d.identical, 0);
        assert_eq!(d.same_set_different_order, 1);
        assert_eq!(
            d.interior, 0,
            "a permutation is not an interior disagreement"
        );
        assert_eq!(d.id_overlap, 4);
        assert_eq!(d.overlap_fraction(), 1.0);
    }

    #[test]
    fn a_genuinely_different_neighbour_is_still_flagged() {
        let ours = gt(4, &[&[10, 11, 12, 13]]);
        // Position 0 holds a vector we do not consider a neighbour at all.
        let published = [99u32, 11, 12, 13];
        let d = diff_against_published(&ours, &published);
        assert_eq!(d.same_set_different_order, 0);
        assert_eq!(d.interior, 1);
        assert_eq!(d.id_overlap, 3);
    }

    #[test]
    fn identical_lists_report_perfect_overlap() {
        let ours = gt(3, &[&[1, 2, 3], &[4, 5, 6]]);
        let published = [1u32, 2, 3, 4, 5, 6];
        let d = diff_against_published(&ours, &published);
        assert_eq!(d.identical, 2);
        assert_eq!(d.total_position_mismatches, 0);
        assert_eq!(d.overlap_fraction(), 1.0);
    }

    #[test]
    fn the_boundary_is_the_kth_rank_only() {
        // docs/ground-truth.md: "differ only at the k-th boundary". At k=100
        // the old band was 11 ranks wide, so a set difference at rank 90 was
        // filed as boundary. It is interior.
        let ids: Vec<u32> = (0..100).collect();
        let ours = gt(100, &[&ids]);
        let mut published = ids.clone();
        published[90] = 999;
        let d = diff_against_published(&ours, &published);
        assert_eq!(d.interior, 1);
        assert_eq!(d.boundary_only, 0);

        let mut published = ids.clone();
        published[99] = 999;
        let d = diff_against_published(&ours, &published);
        assert_eq!(d.boundary_only, 1);
        assert_eq!(d.interior, 0);
    }

    #[test]
    fn boundary_disagreement_is_separated_from_interior() {
        // k=10, so the boundary is the last position.
        let ours = gt(10, &[&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]);
        let published = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 99];
        let d = diff_against_published(&ours, &published);
        assert_eq!(d.boundary_only, 1);
        assert_eq!(d.interior, 0);
        assert_eq!(d.id_overlap, 9);
    }
}

mod gt_diff_classification_tests {
    use super::*;
    use crate::fixtures::gt;

    fn gt_row(k: usize, row: &[u32]) -> GroundTruth {
        gt(Metric::Euclid, 1000, k, row.to_vec(), vec![0.0; k])
    }

    /// The SIFT1M pattern, reduced: tied neighbours permuted early, plus one
    /// genuine set difference at the very last rank because the k-th distance
    /// was tied and one of the two had to be cut.
    ///
    /// Keyed on first *positional* mismatch this reports `interior` — the
    /// alarming bucket — when nothing interior disagrees at all. On the real
    /// dataset that mislabelled 63 of 10000 queries.
    #[test]
    fn early_tie_permutation_plus_boundary_cut_is_a_boundary_disagreement() {
        let k = 10;
        //  ours:      0 1 2 3 4 5 6 7 8 9
        //  published: 1 0 2 3 4 5 6 7 8 99   <- swap at rank 0, real diff at rank 9
        let ours = gt_row(k, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let published = [1u32, 0, 2, 3, 4, 5, 6, 7, 8, 99];

        let d = diff_against_published(&ours, &published);
        assert_eq!(d.interior, 0, "the only set difference is at the last rank");
        assert_eq!(d.boundary_only, 1);
        assert_eq!(d.id_overlap, 9);
    }

    /// The converse must still be caught: a set difference genuinely early is
    /// an interior disagreement even if everything after it lines up.
    #[test]
    fn an_early_set_difference_is_still_interior() {
        let k = 10;
        let ours = gt_row(k, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        // Rank 1 holds a vector we do not consider a neighbour at all.
        let published = [0u32, 77, 2, 3, 4, 5, 6, 7, 8, 9];
        let d = diff_against_published(&ours, &published);
        assert_eq!(d.interior, 1);
        assert_eq!(d.boundary_only, 0);
    }

    #[test]
    fn parallel_ground_truth_matches_a_serial_computation() {
        // The oracle is the arbiter, so its answer must not depend on how many
        // threads happened to be available — and it now carries a reused
        // per-thread buffer, which is exactly the kind of state that could make
        // it. Compared against a straightforward serial loop rather than
        // against itself.
        let n = 400usize;
        let dim = 8usize;
        let nq = 32usize;
        let mut base = Vec::with_capacity(n * dim);
        for i in 0..n * dim {
            base.push(((i * 37 % 211) as f32) / 211.0 - 0.5);
        }
        let mut queries = Vec::with_capacity(nq * dim);
        for i in 0..nq * dim {
            queries.push(((i * 53 % 197) as f32) / 197.0 - 0.5);
        }

        for metric in [
            Metric::Euclid,
            Metric::Dot,
            Metric::Cosine,
            Metric::Manhattan,
        ] {
            let gt = compute(metric, &base, n, &queries, nq, dim, 10);

            let base_pre: Vec<f32> = if metric.normalises_at_ingest() {
                let mut out = Vec::with_capacity(base.len());
                for i in 0..n {
                    out.extend_from_slice(&preprocess(metric, &base[i * dim..(i + 1) * dim]));
                }
                out
            } else {
                base.clone()
            };
            for qi in 0..nq {
                let q = preprocess(metric, &queries[qi * dim..(qi + 1) * dim]);
                let want = top_k(metric, &base_pre, n, dim, &q, 10);
                let got_ids = gt.neighbours(qi);
                let got_scores = gt.scores_for(qi);
                for i in 0..10 {
                    assert_eq!(want[i].id, got_ids[i], "{metric:?} query {qi} position {i}");
                    assert_eq!(
                        want[i].score, got_scores[i],
                        "{metric:?} query {qi} position {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_reused_scratch_buffer_gives_the_same_answer_as_a_fresh_one() {
        let n = 200usize;
        let dim = 4usize;
        let base: Vec<f32> = (0..n * dim).map(|i| (i % 91) as f32).collect();
        let q: Vec<f32> = (0..dim).map(|i| (i * 7) as f32).collect();

        let mut scratch = Vec::new();
        // Run several unrelated queries through the same buffer first, so it
        // holds another query's scores when the one under test starts.
        for j in 0..5 {
            let other: Vec<f32> = (0..dim).map(|i| ((i + j) * 13) as f32).collect();
            let _ = top_k_into(Metric::Euclid, &base, n, dim, &other, 7, &mut scratch);
        }
        let reused = top_k_into(Metric::Euclid, &base, n, dim, &q, 7, &mut scratch);
        let fresh = top_k(Metric::Euclid, &base, n, dim, &q, 7);
        assert_eq!(reused, fresh);
    }
}
