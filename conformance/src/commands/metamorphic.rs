//! §8.6's properties, driven against both engines by `differ`.

use crate::differ;
use crate::engine::{self, SearchOpts};
use crate::report::query_first;
use crate::{datasets, metamorphic, oracle};

/// §8.6's properties, run against both engines.
///
/// §8.6: "Each is asserted against strawmann alone, and the interesting ones
/// against Qdrant too - a property that holds for one engine and not the other
/// is a finding."
///
/// Six of the seven §8.6 lists; filter subsetting is phase 3 and not
/// implemented.
///
/// Five of these were implemented, unit-tested, and invoked by nothing. Only
/// `prefix_property` and `offset_consistency` ever ran, while §8.9 described CI
/// as running "metamorphic + T0 + T1 on a 100k slice per commit". That includes
/// `quantization_dominance`, which is the guard against the exact failure T4
/// exists for: a cheaper quantizer that is faster because it is less accurate.
/// This is the third time in this repository that a check was written and never
/// called; the other two are recorded in `differ::quantization_fidelity` and in
/// `results.py`'s sink.
///
/// Returns the verdict as a tier so it enters the row and the hash. `passed`
/// is strawmann's side: a property Qdrant fails is a finding, in the detail.
pub async fn run_metamorphic(
    engines: &[engine::Engine; 2],
    collection: &str,
    base: &datasets::Vectors,
    queries: &datasets::Vectors,
    limit: usize,
    m: oracle::Metric,
    eps: &crate::score::tolerance::Epsilon,
) -> anyhow::Result<differ::TierResult> {
    println!();
    println!("§8.6 metamorphic properties:");

    let nq = queries.n.min(64);
    let mut results: Vec<Vec<metamorphic::PropertyResult>> = Vec::new();

    // §8.6: "Permutation invariance: insertion order must not change
    // exact-search results." A slice of the base, inserted forwards into one
    // collection and backwards into another, then queried exactly. Two small
    // collections rather than a re-insert of the whole corpus: the property
    // is about order, and 10k points exercise it as well as 1M would.
    let n_perm = base.n.min(10_000);
    let perm_fwd = format!("{collection}_perm_fwd");
    let perm_rev = format!("{collection}_perm_rev");
    let fwd: Vec<u32> = (0..n_perm as u32).collect();
    let rev: Vec<u32> = (0..n_perm as u32).rev().collect();

    for e in engines {
        let mut props = Vec::new();
        let small = query_first(e, collection, queries, nq, limit, SearchOpts::exact()).await?;
        // limit + 5 at offset 0, and 5 at offset `limit`: §8.6's
        // `query(limit=L, offset=O) == query(limit=L+O)[O..]` with L=5, O=limit.
        let large = query_first(e, collection, queries, nq, limit + 5, SearchOpts::exact()).await?;
        // §8.6: "Prefix property: top_k is a prefix of top_(k+1)."
        props.push(metamorphic::prefix_property(&small, &large, eps));

        // §8.6: "Offset consistency". A request that carries the offset,
        // compared against the tail of the longer offset-free list. This was
        // `offset_consistency(&small, &large, 0)`: two offset-free lists at
        // offset zero, i.e. `x == x`.
        let offset = query_first(
            e,
            collection,
            queries,
            nq,
            5,
            SearchOpts {
                offset: limit as u64,
                ..SearchOpts::exact()
            },
        )
        .await?;
        props.push(metamorphic::offset_consistency(
            &offset,
            &large,
            limit,
            (limit + 5).min(base.n),
            eps,
        ));

        // §8.6: "`score(x, x)` is maximal, and exact top-1 for an indexed
        // vector as query is that vector itself." Queried with the *base*
        // vectors, whose row index is their id (§4.3), so the expected answer
        // is known without consulting either engine. Not under Dot, where a
        // longer row in the same direction legitimately outscores `x.x`.
        if metamorphic::self_retrieval_applies(m) {
            let nb = base.n.min(64);
            let self_q = e
                .query(collection, &base.data, nb, base.dim, 1, SearchOpts::exact())
                .await?;
            let expected: Vec<u32> = (0..nb as u32).collect();
            // A duplicate stored vector is at the query's own distance too,
            // and §8.7's tie-break returns the lower id: that is a hit.
            let row = |id: u32| -> Option<&[f32]> {
                let (id, d) = (id as usize, base.dim);
                base.data.get(id * d..(id + 1) * d)
            };
            let same_vector = |a: u32, b: u32| match (row(a), row(b)) {
                (Some(x), Some(y)) => metamorphic::same_stored_vector(m, x, y),
                _ => false,
            };
            props.push(metamorphic::self_retrieval(
                &self_q,
                &expected,
                true,
                &same_vector,
            ));
        }

        // §8.6's permutation invariance proper.
        // Sized for the whole base (`base.n`), though they hold `n_perm`
        // rows: the segment ceiling this sets is the main collection's.
        let spec = engine::CollectionSpec::new(base.dim as u64, m, base.n as u64);
        let mut scratch = super::scratch::Scratch::new(engines);
        let permutation: anyhow::Result<_> = async {
            scratch
                .load(e, &perm_fwd, base, spec, Some(&fwd), 600)
                .await?;
            scratch
                .load(e, &perm_rev, base, spec, Some(&rev), 600)
                .await?;
            let from_fwd =
                query_first(e, &perm_fwd, queries, nq, limit, SearchOpts::exact()).await?;
            let from_rev =
                query_first(e, &perm_rev, queries, nq, limit, SearchOpts::exact()).await?;
            Ok(metamorphic::permutation_invariance(
                &from_fwd, &from_rev, eps,
            ))
        }
        .await;
        scratch.cleanup().await;
        props.push(permutation?);

        // The weaker cousin, under its own name: the same queries in reverse
        // batch order, compared position-for-position after reversing back.
        // Exact search over a fixed collection cannot depend on the order the
        // questions were asked in. This used to carry the name
        // "permutation_invariance".
        let mut reversed: Vec<f32> = Vec::with_capacity(nq * queries.dim);
        for qi in (0..nq).rev() {
            reversed.extend_from_slice(&queries.data[qi * queries.dim..(qi + 1) * queries.dim]);
        }
        let mut rev_res = e
            .query(
                collection,
                &reversed,
                nq,
                queries.dim,
                limit as u64,
                SearchOpts::exact(),
            )
            .await?;
        rev_res.reverse();
        props.push(metamorphic::query_order_invariance(&small, &rev_res, eps));

        // §8.6: "Idempotent upsert: re-upserting identical points changes
        // nothing observable." Re-sends the first slice of the base data,
        // which is already in the collection at the same ids.
        let n_re = base.n.min(1000);
        let before = e.count(collection).await?;
        e.upsert(collection, &base.data[..n_re * base.dim], n_re, base.dim)
            .await?;
        let after = e.count(collection).await?;
        let requeried = query_first(e, collection, queries, nq, limit, SearchOpts::exact()).await?;
        props.push(metamorphic::idempotent_upsert(
            &small, &requeried, before, after, eps,
        ));

        results.push(props);
    }

    let (console, tier) = metamorphic_tier(&results[0], &results[1]);
    for line in console {
        println!("{line}");
    }
    Ok(tier)
}

/// §8.6's verdict as a tier, from each engine's properties in the same order,
/// with the console lines that explain it. `passed` is strawmANN's side: a
/// property Qdrant fails is a finding, in the detail.
fn metamorphic_tier(
    strawmann: &[metamorphic::PropertyResult],
    qdrant: &[metamorphic::PropertyResult],
) -> (Vec<String>, differ::TierResult) {
    let mut console: Vec<String> = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut strawmann_failed: Vec<String> = Vec::new();
    for (i, p) in strawmann.iter().enumerate() {
        let q = &qdrant[i];
        let c = metamorphic::Comparison {
            property: p.name,
            strawmann: p.held,
            qdrant: q.held,
        };
        console.push(format!("  {}", c.describe()));
        if !p.held {
            console.push(format!("    strawmann: {}", p.detail));
            strawmann_failed.push(format!("{}: {}", p.name, p.detail));
        }
        if !q.held {
            console.push(format!("    qdrant:    {}", q.detail));
        }
        lines.push(format!(
            "{}={}/{}",
            p.name,
            if p.held { "ok" } else { "FAIL" },
            if q.held { "ok" } else { "FAIL" }
        ));
    }
    let tier = differ::TierResult {
        advisory: false,
        tier: differ::Tier::Metamorphic,
        passed: strawmann_failed.is_empty(),
        detail: format!(
            "{} properties (strawmann/qdrant): {}{}",
            strawmann.len(),
            lines.join(", "),
            if strawmann_failed.is_empty() {
                String::new()
            } else {
                format!("; strawmann violated: {}", strawmann_failed.join("; "))
            }
        ),
        distribution: None,
    };
    (console, tier)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::differ::Tier;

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
