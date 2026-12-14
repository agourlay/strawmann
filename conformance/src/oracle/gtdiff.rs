//! §4.3: our recomputed ground truth against a published one.

use super::*;

/// §4.3: "**Recompute ground truth in fp64 ourselves and diff it against the
/// published file.** Several published GTs were computed in fp32 and have
/// genuine disagreements near the k-th boundary. Use ours, publish the diff
/// once, and note that a disagreement with the shipped GT is expected rather
/// than alarming."
#[derive(Debug, Default)]
pub struct GtDiff {
    pub queries: usize,
    /// Queries where the two lists are identical.
    pub identical: usize,
    /// Queries whose neighbour **set** first diverges at or after the boundary
    /// band, i.e. only at the k-th cut.
    pub boundary_only: usize,
    /// Queries whose neighbour **set** diverges before the boundary — the
    /// alarming case, and the only one that indicates a real disagreement about
    /// which vectors are nearest.
    pub interior: usize,
    pub total_position_mismatches: usize,
    /// Queries whose two lists hold the **same k ids in a different order**.
    ///
    /// Positional equality conflates two very different things. A ground truth
    /// computed with a different tie-breaking convention — or simply in fp32,
    /// where two genuinely-equal distances can land either way round — permutes
    /// tied runs without disagreeing about which vectors are the nearest k.
    /// SIFT descriptors are quantized integers and SIFT1M is known to contain
    /// duplicates, so exact score ties are expected rather than exotic, and a
    /// diff that cannot separate "reordered" from "different" would report a
    /// convention mismatch as a correctness problem.
    pub same_set_different_order: usize,
    /// Σ|A ∩ B| over all queries, against a maximum of `queries × k`.
    pub id_overlap: usize,
    /// `queries × k`, carried so `overlap_fraction` does not need `k` passed in.
    pub id_overlap_max: usize,
}

impl GtDiff {
    /// The headline number: what fraction of the published neighbours we agree
    /// are neighbours at all, ignoring order entirely.
    pub fn overlap_fraction(&self) -> f64 {
        if self.id_overlap_max == 0 {
            return f64::NAN;
        }
        self.id_overlap as f64 / self.id_overlap_max as f64
    }

    pub fn describe(&self) -> String {
        format!(
            "{} queries: {} identical, {} same-set-different-order, {} differ only at the k-th boundary, \
{} differ in the interior ({} positions total); id overlap {}/{} = {:.6}",
            self.queries,
            self.identical,
            self.same_set_different_order,
            self.boundary_only,
            self.interior,
            self.total_position_mismatches,
            self.id_overlap,
            self.id_overlap_max,
            self.overlap_fraction(),
        )
    }
}

/// Diff our recomputed ground truth against a published one.
pub fn diff_against_published(ours: &GroundTruth, published_ids: &[u32]) -> GtDiff {
    let mut d = GtDiff {
        queries: ours.n_queries,
        id_overlap_max: ours.n_queries * ours.k,
        ..Default::default()
    };
    let mut set_a: std::collections::HashSet<u32> =
        std::collections::HashSet::with_capacity(ours.k);
    let mut published_set: std::collections::HashSet<u32> =
        std::collections::HashSet::with_capacity(ours.k);
    for qi in 0..ours.n_queries {
        let a = ours.neighbours(qi);
        let b = &published_ids[qi * ours.k..(qi + 1) * ours.k];
        let mut first_mismatch: Option<usize> = None;
        let mut mismatches = 0;
        for i in 0..ours.k {
            if a[i] != b[i] {
                mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(i);
                }
            }
        }
        d.total_position_mismatches += mismatches;

        set_a.clear();
        set_a.extend(a.iter().copied());
        published_set.clear();
        published_set.extend(b.iter().copied());
        let overlap = b.iter().filter(|id| set_a.contains(id)).count();
        d.id_overlap += overlap;

        if first_mismatch.is_none() {
            d.identical += 1;
            continue;
        }
        // Same members, different order: a tie-breaking artefact, not a
        // disagreement about which vectors are nearest.
        if overlap == ours.k {
            d.same_set_different_order += 1;
            continue;
        }

        // Classify on where the **set** diverges, not on the first positional
        // mismatch.
        //
        // Those are not the same thing, and using the positional one is
        // actively misleading. A query can have its tied runs permuted at rank
        // 3 — no disagreement at all, just the other tie-breaking convention —
        // while the only genuine set difference is the single id at rank 99 cut
        // off by the k-th boundary. Keyed on first positional mismatch that
        // query reports as an "interior" disagreement, which is the alarming
        // bucket, when nothing interior actually differs.
        //
        // Measured on SIFT1M this was not hypothetical: 63 of 10000 queries
        // landed in `interior`, and every one of the 111 differing ids across
        // the whole set turned out to sit at rank 99 with a score exactly equal
        // to the k-th. The alarm was entirely an artefact of this key.
        // "Boundary" is the k-th rank and nothing wider. This was a band of
        // `k/10 + 1` ranks — 11 of 100 — while `docs/ground-truth.md` reports
        // the SIFT1M result as "differ only at the k-th boundary" and shows
        // every differing id sitting at rank 99. A band that wide would have
        // filed a genuine disagreement at rank 90 under the same reassuring
        // label. Any set difference before the last rank is interior.
        let divergence = (0..ours.k)
            .find(|&i| !published_set.contains(&a[i]))
            .unwrap_or(ours.k - 1);
        if divergence == ours.k - 1 {
            d.boundary_only += 1;
        } else {
            d.interior += 1;
        }
    }
    d
}
