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
            !crate::metamorphic::permutation_invariance(&[p.a.clone()], &[p.b.clone()], &e).held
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
