//! §8.6: metamorphic properties.
//!
//! > "Invariants that need no oracle at all, cheap enough to run on every
//! > commit, and historically very good at finding real bugs:
//! >
//! > - `score(x, x)` is maximal, and exact top-1 for an indexed vector as query
//! >   is that vector itself (under ANN this becomes a recall canary rather than
//! >   an assertion).
//! > - **Permutation invariance:** insertion order must not change exact-search
//! >   results.
//! > - **Prefix property:** `top_k` is a prefix of `top_(k+1)`.
//! > - **Offset consistency:** `query(limit=L, offset=O)` equals
//! >   `query(limit=L+O)[O..]`.
//! > - **Idempotent upsert:** re-upserting identical points changes nothing
//! >   observable.
//! > - **Filter subsetting:** filtered results ⊆ unfiltered results ∩ points
//! >   matching the filter (phase 3).
//! > - **Quantization dominance:** with `rescore = true` and oversampling `n`,
//! >   recall is monotonically non-decreasing in `n`.
//! >
//! > Each is asserted against strawmann alone, and the interesting ones against
//! > Qdrant too, a property that holds for one engine and not the other is a
//! > finding."
//!
//! The checks here take *results*, not a client, so the same code runs against
//! either engine and the "holds for one but not the other" comparison is a
//! matter of calling them twice.

use crate::oracle::{Metric, preprocess};
use crate::score::Returned;
use crate::score::tolerance::Epsilon;

#[derive(Clone, Debug, serde::Serialize)]
pub struct PropertyResult {
    pub name: &'static str,
    pub held: bool,
    pub detail: String,
}

fn ok(name: &'static str) -> PropertyResult {
    PropertyResult {
        name,
        held: true,
        detail: "holds".into(),
    }
}

fn fail(name: &'static str, detail: String) -> PropertyResult {
    PropertyResult {
        name,
        held: false,
        detail,
    }
}

/// A property with nothing to check has not held. Every check here used to
/// return `ok` on empty input, so an engine that answered no queries (or a
/// harness that forgot to ask any) reported six invariants "holding".
fn nothing_to_check(name: &'static str) -> PropertyResult {
    fail(name, "nothing to check: no results were compared".into())
}

/// The skeleton every per-query property shares: nothing to check over zero
/// queries, else the first query `check` refuses, with its detail, or `ok`.
fn each_query(
    name: &'static str,
    n: usize,
    mut check: impl FnMut(usize) -> Result<(), String>,
) -> PropertyResult {
    if n == 0 {
        return nothing_to_check(name);
    }
    for qi in 0..n {
        if let Err(detail) = check(qi) {
            return fail(name, detail);
        }
    }
    ok(name)
}

/// `a[qi]` and `b[qi]` hold the same ids up to ε-ties (T1's rule) for every
/// query both answered; a query that does not reads "query {qi}: {what}: why".
fn each_query_agrees(
    name: &'static str,
    a: &[Returned],
    b: &[Returned],
    eps: &Epsilon,
    what: &str,
) -> PropertyResult {
    each_query(name, a.len().min(b.len()), |qi| {
        crate::score::ids_agree_up_to_ties(&a[qi], &b[qi], eps)
            .map_err(|why| format!("query {qi}: {what}: {why}"))
    })
}

/// §8.6: "`score(x, x)` is maximal, and exact top-1 for an indexed vector as
/// query is that vector itself (under ANN this becomes a recall canary rather
/// than an assertion)."
///
/// `exact` selects which reading applies: an assertion for exact search, a rate
/// for ANN. Conflating them would either produce spurious failures on ANN or
/// let a genuine exact-search bug through.
///
/// `same_vector(a, b)` says whether points `a` and `b` hold identical vectors.
/// A duplicate of the query is at the same distance as the query itself, and
/// §8.7's tie-break then returns the lower id, legitimately, and possibly not
/// the expected one. Such a top-1 is a hit; anything else at the top is not.
pub fn self_retrieval(
    results: &[Returned],
    expected_ids: &[u32],
    exact: bool,
    same_vector: &dyn Fn(u32, u32) -> bool,
) -> PropertyResult {
    let n = results.len().min(expected_ids.len());
    if n == 0 {
        return nothing_to_check(if exact {
            "self_retrieval(exact)"
        } else {
            "self_retrieval(ann canary)"
        });
    }
    let mut hits = 0usize;
    let mut first_miss: Option<(usize, u32, Option<u32>)> = None;
    for i in 0..n {
        let got = results[i].ids.first().copied();
        if got == Some(expected_ids[i]) || got.is_some_and(|g| same_vector(g, expected_ids[i])) {
            hits += 1;
        } else if first_miss.is_none() {
            first_miss = Some((i, expected_ids[i], got));
        }
    }
    let rate = hits as f64 / n as f64;

    if exact {
        if hits == n {
            ok("self_retrieval(exact)")
        } else {
            let (i, want, got) = first_miss.unwrap();
            fail(
                "self_retrieval(exact)",
                format!("query {i}: expected top-1 {want}, got {got:?} ({hits}/{n})"),
            )
        }
    } else {
        // A canary, per §8.6. 0.99 is a threshold on a stochastic structure,
        // not a correctness bound.
        PropertyResult {
            name: "self_retrieval(ann canary)",
            held: rate >= 0.99,
            detail: format!("{hits}/{n} = {rate:.4}"),
        }
    }
}

/// Whether exact self-retrieval is a property of `m` at all. Under
/// unnormalised Dot it is not: for any `y` with `y.x > x.x` (a longer row in
/// roughly the same direction), a correct engine returns `y` above `x` itself.
pub fn self_retrieval_applies(m: Metric) -> bool {
    m != Metric::Dot
}

/// Whether rows `a` and `b` are the same *stored* vector under `m`, the
/// `same_vector` of `self_retrieval`. Cosine normalises at ingest, so two
/// parallel rows can become one stored vector and either is a correct top-1.
pub fn same_stored_vector(m: Metric, a: &[f32], b: &[f32]) -> bool {
    a == b || (m.normalises_at_ingest() && preprocess(m, a) == preprocess(m, b))
}

/// §8.6: "**Permutation invariance:** insertion order must not change
/// exact-search results."
///
/// `a` and `b` are the same exact queries against two collections holding the
/// same points inserted in different orders. This is the property that would
/// catch a search whose output depends on arena order rather than on the data,
/// and it is why §8.7 requires a total order on results in the first place.
///
/// Compared up to ε-ties, not positionally: §8.7's total order breaks ties on
/// *internal* id, which is insertion order, so two equidistant points may
/// legitimately swap. The points and their scores must not change; the order
/// within a tie may.
pub fn permutation_invariance(a: &[Returned], b: &[Returned], eps: &Epsilon) -> PropertyResult {
    each_query("permutation_invariance", a.len().min(b.len()), |qi| {
        if a[qi].ids.len() != b[qi].ids.len() {
            return Err(format!(
                "query {qi}: insertion order changed the result count ({} vs {})",
                a[qi].ids.len(),
                b[qi].ids.len()
            ));
        }
        crate::score::ids_agree_up_to_ties(&a[qi], &b[qi], eps)
            .map_err(|why| format!("query {qi}: insertion order changed the result list: {why}"))?;
        for i in 0..a[qi].ids.len() {
            let (x, y) = (a[qi].scores[i], b[qi].scores[i]);
            if !eps.holds((x - y).abs(), x) {
                return Err(format!(
                    "query {qi} pos {i}: insertion order changed the score ({x:.9} vs {y:.9})"
                ));
            }
        }
        Ok(())
    })
}

/// The order queries are *asked* in must not change exact-search results.
///
/// This is not §8.6's permutation invariance, which is about insertion order
/// and is `permutation_invariance` above; it was labelled as such for a while,
/// which overstated what had been checked. It is still worth asserting (a
/// batch handler that leaked state between queries would fail it), and it is
/// free, so it stays under its own name.
///
/// `a` and `b` are the same queries answered in two different batch orders,
/// already put back into the same order by the caller.
///
/// Compared up to ε-ties, like every other positional property here: on a
/// dataset with duplicate vectors Qdrant's order within a tie is not
/// deterministic between two requests, and an exact `ids ==` recorded that
/// as a finding against a property it does not violate.
pub fn query_order_invariance(a: &[Returned], b: &[Returned], eps: &Epsilon) -> PropertyResult {
    each_query_agrees(
        "query_order_invariance",
        a,
        b,
        eps,
        "batch order changed the result list",
    )
}

/// §8.6: "**Prefix property:** `top_k` is a prefix of `top_(k+1)`."
///
/// A prefix up to ε-ties: the longer list cut at `k` is compared with the
/// shorter one under the same rule T1 applies between the engines, so two
/// equidistant points swapped between the requests, or exchanged across the
/// `k` cut, are not a violation. On SIFT's duplicate vectors Qdrant orders
/// ties differently from one request to the next, and the exact comparison
/// recorded that as a Qdrant finding.
pub fn prefix_property(small: &[Returned], large: &[Returned], eps: &Epsilon) -> PropertyResult {
    each_query("prefix_property", small.len().min(large.len()), |qi| {
        let k = small[qi].ids.len();
        if k > large[qi].ids.len() {
            return Err(format!(
                "query {qi}: smaller limit returned more results ({k} > {})",
                large[qi].ids.len()
            ));
        }
        let head = Returned {
            ids: large[qi].ids[..k].to_vec(),
            scores: large[qi].scores[..k].to_vec(),
        };
        crate::score::ids_agree_up_to_ties(&small[qi], &head, eps).map_err(|why| {
            format!(
                "query {qi}: top_{k} is not a prefix of the longer list ({:?} vs {:?}): {why}",
                small[qi].ids,
                &large[qi].ids[..k]
            )
        })
    })
}

/// §8.6: "**Offset consistency:** `query(limit=L, offset=O)` equals
/// `query(limit=L+O)[O..]`."
///
/// `with_offset` is the answer to `(limit=L, offset=O)`; `without` to
/// `(limit=L+O, offset=0)`. The slice must be equal in *length* as well as
/// content: comparing only the common prefix let an engine that ignored
/// `offset` and returned nothing (or returned the first `L` again, when `L`
/// happened to be a prefix of the tail) pass. It was also called with `O=0`
/// on two lists that were both offset-free, which checked nothing at all.
///
/// The tail and the offset list are compared up to ε-ties (T1's rule), so a
/// tie reordered between the two requests is not a violation. A tie that
/// straddles the *offset* itself (rank `O-1` and rank `O` equidistant, cut
/// differently by the two requests) is not excused: the helper excuses the
/// far cut only. It has not been observed; it would show as an id present in
/// one list only, at position 0.
///
/// `full_len` is how long each `without` list must be, `min(L + O, points)`:
/// an engine that caps its lists at `O` returns an empty tail both ways.
pub fn offset_consistency(
    with_offset: &[Returned],
    without: &[Returned],
    offset: usize,
    full_len: usize,
    eps: &Epsilon,
) -> PropertyResult {
    let n = with_offset.len().min(without.len());
    each_query("offset_consistency", n, |qi| {
        let a = &with_offset[qi].ids;
        let full = &without[qi].ids;
        if full.len() != full_len {
            return Err(format!(
                "query {qi}: the list without an offset holds {} results, not {full_len}",
                full.len()
            ));
        }
        if offset >= full.len() {
            if !a.is_empty() {
                return Err(format!(
                    "query {qi}: offset {offset} past the end but {} results returned",
                    a.len()
                ));
            }
            return Ok(());
        }
        let expect = &full[offset..];
        if a.len() != expect.len() {
            return Err(format!(
                "query {qi}: offset {offset} returned {} results where the unoffset tail has {}",
                a.len(),
                expect.len()
            ));
        }
        let tail = Returned {
            ids: expect.to_vec(),
            scores: without[qi].scores[offset..].to_vec(),
        };
        crate::score::ids_agree_up_to_ties(&with_offset[qi], &tail, eps)
            .map_err(|why| format!("query {qi}: offset slice differs ({a:?} vs {expect:?}): {why}"))
    })
}

/// §8.6: "**Idempotent upsert:** re-upserting identical points changes nothing
/// observable."
///
/// "Nothing observable" is judged up to ε-ties (T1's rule): the same points at
/// the same scores, with the order inside a tie free to differ between the two
/// requests, as it does on Qdrant with duplicate vectors.
pub fn idempotent_upsert(
    before: &[Returned],
    after: &[Returned],
    count_before: u64,
    count_after: u64,
    eps: &Epsilon,
) -> PropertyResult {
    if count_before != count_after {
        return fail(
            "idempotent_upsert",
            format!("points_count changed from {count_before} to {count_after}"),
        );
    }
    each_query_agrees(
        "idempotent_upsert",
        before,
        after,
        eps,
        "results changed after re-upserting identical points",
    )
}

/// §8.6: "**Quantization dominance:** with `rescore = true` and oversampling
/// `n`, recall is monotonically non-decreasing in `n`."
///
/// Takes `(oversampling, recall)` pairs in ascending oversampling order.
pub fn quantization_dominance(points: &[(f64, f64)]) -> PropertyResult {
    if points.len() < 2 {
        return nothing_to_check("quantization_dominance");
    }
    // An unmeasurable recall (NaN: `relevance::evaluate` cannot produce
    // recall@10 below limit 10) compares false against everything, so a
    // curve of NaN used to "hold". A property that could not be measured
    // has not been shown to hold.
    if let Some((ov, _)) = points.iter().find(|(_, r)| r.is_nan()) {
        return fail(
            "quantization_dominance",
            format!("not measurable: recall is n/a at {ov}x (limit below the recall depth?)"),
        );
    }
    // Against the best recall so far, not the step before: a tolerance per
    // step let a curve fall by as much at every step.
    let mut best = points[0];
    for &(ov, r) in &points[1..] {
        // A small tolerance because recall is a sample statistic; a genuine
        // violation shows up as a large drop, not a noisy one.
        if r + 0.01 < best.1 {
            return fail(
                "quantization_dominance",
                format!(
                    "recall fell from {:.4} at {}x to {r:.4} at {ov}x",
                    best.1, best.0
                ),
            );
        }
        if r > best.1 {
            best = (ov, r);
        }
    }
    ok("quantization_dominance")
}

/// Run every property that applies to a pair of engines and report which held
/// where.
///
/// §8.6: "a property that holds for one engine and not the other is a finding."
#[derive(Clone, Debug, serde::Serialize)]
pub struct Comparison {
    pub property: &'static str,
    pub strawmann: bool,
    pub qdrant: bool,
}

impl Comparison {
    pub fn is_finding(&self) -> bool {
        self.strawmann != self.qdrant
    }

    pub fn describe(&self) -> String {
        if self.is_finding() {
            format!(
                "FINDING: {} holds for {} but not for {}",
                self.property,
                if self.strawmann {
                    "strawmann"
                } else {
                    "qdrant"
                },
                if self.strawmann {
                    "qdrant"
                } else {
                    "strawmann"
                }
            )
        } else {
            format!(
                "{}: both {}",
                self.property,
                if self.strawmann { "hold" } else { "FAIL" }
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::ret;

    /// A list scored by id, so distinct ids never tie.
    fn r(ids: &[u32]) -> Returned {
        let scores: Vec<f64> = ids.iter().map(|&i| f64::from(i)).collect();
        crate::fixtures::ret(ids, &scores)
    }

    #[test]
    fn self_retrieval_is_not_asserted_under_dot_and_cosine_compares_stored_rows() {
        // Under Dot, [2, 0] scores 2 against [1, 0] and [1, 0] scores only 1.
        assert!(!self_retrieval_applies(Metric::Dot));
        assert!(self_retrieval_applies(Metric::Cosine));
        assert!(self_retrieval_applies(Metric::Euclid));
        // Parallel rows are one stored vector under Cosine, two elsewhere.
        let (a, b) = ([1.0f32, 2.0], [2.0f32, 4.0]);
        assert!(same_stored_vector(Metric::Cosine, &a, &b));
        assert!(!same_stored_vector(Metric::Euclid, &a, &b));
        assert!(!same_stored_vector(Metric::Cosine, &a, &[2.0, 1.0]));
        assert!(same_stored_vector(Metric::Euclid, &a, &a));
    }

    #[test]
    fn self_retrieval_is_an_assertion_for_exact_and_a_canary_for_ann() {
        let perfect = vec![r(&[0, 5]), r(&[1, 6])];
        assert!(self_retrieval(&perfect, &[0, 1], true, &|_, _| false).held);

        let one_miss = vec![r(&[0, 5]), r(&[9, 6])];
        // Exact: a single miss is a failure.
        assert!(!self_retrieval(&one_miss, &[0, 1], true, &|_, _| false).held);
        // ANN: 50% is below the canary threshold, so still a failure here...
        assert!(!self_retrieval(&one_miss, &[0, 1], false, &|_, _| false).held);

        // ...but at scale a single miss is fine under ANN.
        let mut many: Vec<Returned> = (0..200).map(|i| r(&[i])).collect();
        let ids: Vec<u32> = (0..200).collect();
        many[7] = r(&[999]);
        assert!(!self_retrieval(&many, &ids, true, &|_, _| false).held);
        assert!(self_retrieval(&many, &ids, false, &|_, _| false).held);
    }

    fn eps() -> Epsilon {
        crate::fixtures::abs_eps(1e-6)
    }

    #[test]
    fn permutation_invariance_catches_order_dependence() {
        let a = vec![r(&[1, 2, 3])];
        assert!(permutation_invariance(&a, &a, &eps()).held);
        let b = vec![r(&[1, 3, 2])];
        let res = permutation_invariance(&a, &b, &eps());
        assert!(!res.held);
        assert!(res.detail.contains("insertion order"));

        // §8.7 breaks ties on internal id, which *is* insertion order, so two
        // equidistant points may swap: not a violation.
        let tied_a = vec![ret(&[1, 2, 3], &[5.0, 5.0, 9.0])];
        let tied_b = vec![ret(&[2, 1, 3], &[5.0, 5.0, 9.0])];
        assert!(permutation_invariance(&tied_a, &tied_b, &eps()).held);
        // But a changed score is.
        let drifted = vec![ret(&[1, 2, 3], &[5.0, 5.0, 9.1])];
        assert!(!permutation_invariance(&tied_a, &drifted, &eps()).held);

        // The batch-order check is a different, weaker property under its own
        // name.
        assert!(query_order_invariance(&a, &a, &eps()).held);
        assert!(!query_order_invariance(&a, &b, &eps()).held);
    }

    #[test]
    fn permutation_invariance_excuses_a_boundary_tie_but_not_an_interior_difference() {
        // §8.7 breaks ties on internal id, which is insertion order: the two
        // collections hold the same points inserted in different orders, so
        // whichever of two points tied at the k-th score makes the cut may
        // change. That is not an order dependence.
        let e = eps();
        let a = vec![ret(&[1, 2, 3], &[1.0, 2.0, 3.0])];
        let b = vec![ret(&[1, 2, 4], &[1.0, 2.0, 3.0])];
        assert!(permutation_invariance(&a, &b, &e).held);
        assert!(permutation_invariance(&b, &a, &e).held);
        // Within ε/2 at the cut, still.
        let near = vec![ret(&[1, 2, 4], &[1.0, 2.0, 3.0 + 0.5e-6])];
        assert!(permutation_invariance(&a, &near, &e).held);
        // A three-wide boundary class, cut two ways and shuffled.
        let ta = vec![ret(&[1, 10, 11], &[1.0, 5.0, 5.0])];
        let tb = vec![ret(&[1, 12, 10], &[1.0, 5.0, 5.0])];
        assert!(permutation_invariance(&ta, &tb, &e).held);

        // But a *different* point at the cut, 2ε away, is a real change...
        let far = vec![ret(&[1, 2, 4], &[1.0, 2.0, 3.0 + 2e-6])];
        let res = permutation_invariance(&a, &far, &e);
        assert!(!res.held);
        assert!(
            res.detail
                .contains("insertion order changed the result list"),
            "{}",
            res.detail
        );
        // ...as is an interior id that changed while the cut ties.
        let interior = vec![ret(&[1, 9, 4], &[1.0, 2.0, 3.0])];
        let res = permutation_invariance(&a, &interior, &e);
        assert!(!res.held);
        assert!(res.detail.contains("id sets differ"), "{}", res.detail);
        // ...as is an id moved across a gap with the multiset intact.
        let moved = vec![ret(&[2, 1, 3], &[1.0, 2.0, 3.0])];
        assert!(!permutation_invariance(&a, &moved, &e).held);
        // The batch-order property is judged under the same rule.
        assert!(query_order_invariance(&a, &b, &e).held);
        assert!(!query_order_invariance(&a, &interior, &e).held);
    }

    #[test]
    fn a_property_with_nothing_to_check_has_not_held() {
        // Every one of these returned `ok` on empty input.
        let e = eps();
        assert!(!self_retrieval(&[], &[], true, &|_, _| false).held);
        assert!(!self_retrieval(&[], &[], false, &|_, _| false).held);
        assert!(!permutation_invariance(&[], &[], &e).held);
        assert!(!query_order_invariance(&[], &[], &e).held);
        assert!(!prefix_property(&[], &[], &e).held);
        assert!(!offset_consistency(&[], &[], 3, 3, &e).held);
        assert!(!idempotent_upsert(&[], &[], 1, 1, &e).held);
        assert!(!quantization_dominance(&[]).held);
        assert!(!quantization_dominance(&[(1.0, 0.5)]).held);
    }

    #[test]
    fn prefix_property_holds_and_is_violated_detectably() {
        let e = eps();
        let small = vec![r(&[1, 2])];
        let large = vec![r(&[1, 2, 3])];
        assert!(prefix_property(&small, &large, &e).held);

        let broken = vec![r(&[9, 2, 3])];
        assert!(!prefix_property(&small, &broken, &e).held);
    }

    /// The four positional properties are judged up to ε-ties, like T1: a
    /// tied pair reordered between two requests (Qdrant does this on SIFT's
    /// duplicate vectors) is not a violation, while a real change still is.
    #[test]
    fn positional_properties_excuse_a_reordered_tie_but_not_a_real_change() {
        let e = eps();
        let a = vec![ret(&[1, 2, 3], &[1.0, 2.0, 2.0])];
        let tied = vec![ret(&[1, 3, 2], &[1.0, 2.0, 2.0])];
        let changed = vec![ret(&[9, 2, 3], &[1.0, 2.0, 2.0])];

        assert!(query_order_invariance(&a, &tied, &e).held);
        assert!(!query_order_invariance(&a, &changed, &e).held);
        assert!(idempotent_upsert(&a, &tied, 10, 10, &e).held);
        assert!(!idempotent_upsert(&a, &changed, 10, 10, &e).held);

        // top_3 against a top_5 whose tie is ordered the other way.
        let large = vec![ret(&[1, 3, 2, 4, 5], &[1.0, 2.0, 2.0, 4.0, 5.0])];
        assert!(prefix_property(&a, &large, &e).held);
        assert!(!prefix_property(&changed, &large, &e).held);
        // And a tie exchanged across the cut: top_2 = [1, 3] of that top_5.
        let two = vec![ret(&[1, 2], &[1.0, 2.0])];
        assert!(prefix_property(&two, &large, &e).held);

        // offset 1 of the top_5, with the tie reordered.
        let off = vec![ret(&[2, 3, 4, 5], &[2.0, 2.0, 4.0, 5.0])];
        assert!(offset_consistency(&off, &large, 1, 5, &e).held);
        let off_changed = vec![ret(&[2, 3, 9, 5], &[2.0, 2.0, 4.0, 5.0])];
        assert!(!offset_consistency(&off_changed, &large, 1, 5, &e).held);
    }

    /// §8.7 breaks ties on the lower id, so a duplicate of the query that
    /// carries a lower id is the legitimate exact top-1. Only a duplicate,
    /// though.
    #[test]
    fn self_retrieval_accepts_a_duplicate_of_the_query_at_the_top() {
        let dup = |a: u32, b: u32| (a, b) == (3, 7) || (a, b) == (7, 3);
        let results = vec![r(&[3]), r(&[8])];
        assert!(self_retrieval(&results, &[7, 8], true, &dup).held);
        assert!(!self_retrieval(&results, &[7, 9], true, &dup).held);
        assert!(!self_retrieval(&results, &[7, 8], true, &|_, _| false).held);
    }

    #[test]
    fn offset_consistency_compares_the_right_slice() {
        let e = eps();
        let full = vec![r(&[1, 2, 3, 4, 5])];
        let offset2 = vec![r(&[3, 4, 5])];
        assert!(offset_consistency(&offset2, &full, 2, 5, &e).held);

        let wrong = vec![r(&[4, 5])];
        assert!(!offset_consistency(&wrong, &full, 2, 5, &e).held);

        // An engine that ignores the offset and returns nothing, or a prefix
        // of the tail, is not consistent: the tail is 3 long.
        let nothing = vec![r(&[])];
        assert!(!offset_consistency(&nothing, &full, 2, 5, &e).held);
        let truncated = vec![r(&[3, 4])];
        assert!(!offset_consistency(&truncated, &full, 2, 5, &e).held);

        // An offset past the end must return nothing.
        let empty = vec![r(&[])];
        assert!(offset_consistency(&empty, &full, 99, 5, &e).held);
        assert!(!offset_consistency(&offset2, &full, 99, 5, &e).held);

        // Asked for 10 and cut at 5: both tails are empty, and equal.
        assert!(!offset_consistency(&empty, &full, 5, 10, &e).held);
        assert!(offset_consistency(&empty, &full, 5, 5, &e).held);
    }

    #[test]
    fn idempotent_upsert_watches_both_results_and_the_count() {
        let e = eps();
        let a = vec![r(&[1, 2])];
        assert!(idempotent_upsert(&a, &a, 100, 100, &e).held);
        // §2's `--max-id` case: re-upserting must update in place, not append.
        let res = idempotent_upsert(&a, &a, 100, 200, &e);
        assert!(!res.held);
        assert!(res.detail.contains("points_count"));
    }

    /// `NaN + 0.01 < NaN` is false, so a curve of unmeasurable recalls
    /// (which `relevance::evaluate` yields for recall@10 below limit 10)
    /// used to "hold".
    #[test]
    fn quantization_dominance_is_not_measurable_on_nan_recall() {
        let res = quantization_dominance(&[(1.0, f64::NAN), (4.0, f64::NAN)]);
        assert!(!res.held);
        assert!(res.detail.contains("not measurable"), "{}", res.detail);
        assert!(!quantization_dominance(&[(1.0, 0.5), (4.0, f64::NAN)]).held);
    }

    #[test]
    fn quantization_dominance_accepts_noise_but_not_a_real_drop() {
        assert!(quantization_dominance(&[(1.0, 0.50), (4.0, 0.70), (16.0, 0.90)]).held);
        // Sampling noise.
        assert!(quantization_dominance(&[(1.0, 0.500), (4.0, 0.495)]).held);
        // Steps inside the tolerance that add up to a drop.
        let slide = [(1.0, 0.950), (2.0, 0.941), (4.0, 0.932), (8.0, 0.923)];
        assert!(!quantization_dominance(&slide).held);
        // A real violation.
        let res = quantization_dominance(&[(1.0, 0.90), (4.0, 0.50)]);
        assert!(!res.held);
        assert!(res.detail.contains("fell"));
    }

    #[test]
    fn a_property_holding_for_one_engine_only_is_reported_as_a_finding() {
        // §8.6's closing sentence, made mechanical.
        let same = Comparison {
            property: "prefix_property",
            strawmann: true,
            qdrant: true,
        };
        assert!(!same.is_finding());

        let differ = Comparison {
            property: "prefix_property",
            strawmann: true,
            qdrant: false,
        };
        assert!(differ.is_finding());
        assert!(differ.describe().contains("FINDING"));
        assert!(differ.describe().contains("strawmann"));
    }
}
