//! §8.5 T2: rank agreement under ties, and the rank correlations T4 reads.

use super::*;

/// §8.5 T2: "Equal scores occur constantly (duplicate vectors, quantized
/// encodings, small dims) and their ordering is arbitrary in both engines.
/// Compare results as multisets grouped into score-equivalence classes at width
/// ε, never as ordered lists. Where a soft measure is needed, report Kendall's τ
/// and rank-biased overlap rather than exact-match rate."
///
/// The multiset comparison is done at the class boundaries **both** engines
/// draw. Class-by-class `zip` was fragile: two lists that agree everywhere to
/// within ε can still cut a class one position apart, and then every class
/// after the cut compares unequal. Cutting only where both lists cut, and
/// comparing the ids accumulated since the previous common cut, is the same
/// test without the artefact — and the end of the list is always a common cut,
/// so a differing id multiset overall is always caught.
///
/// `passed` is that comparison, not a constant. It was hard-wired `true` on
/// the grounds that T2 is "soft"; τ and RBO are the soft part, and §8.5 lists
/// them as what to *report*. The multiset test is a yes/no question with an
/// answer, and a tier that cannot fail cannot gate anything.
pub fn compare_ranks(ours: &[Returned], theirs: &[Returned], eps: &Epsilon) -> TierResult {
    let mut mismatched = 0usize;
    let mut segments = 0usize;
    let mut structural = 0usize;
    let mut tau_sum = 0.0f64;
    let mut tau_n = 0usize;
    let mut tau_excluded = 0usize;
    let mut rbo_sum = 0.0f64;
    let mut rbo_n = 0usize;
    let mut first: Option<String> = None;
    // Queries both engines answered with nothing. Two empty lists have no
    // segment to compare, τ of None and an RBO of 1.0, so a run in which
    // every query came back empty used to pass this tier; T1 and T3 already
    // refuse to pass on nothing, and this is the same rule.
    let mut empty = 0usize;
    let n = ours.len().min(theirs.len());
    if ours.len() != theirs.len() {
        structural += 1;
        first = Some(format!(
            "answered {} vs {} queries",
            ours.len(),
            theirs.len()
        ));
    }

    for qi in 0..n {
        let a = &ours[qi];
        let b = &theirs[qi];
        if a.ids.is_empty() && b.ids.is_empty() {
            empty += 1;
            continue;
        }
        if a.ids.len() != b.ids.len() {
            structural += 1;
            first.get_or_insert_with(|| {
                format!("query {qi}: {} vs {} results", a.ids.len(), b.ids.len())
            });
            continue;
        }
        let cuts_a = class_cuts(a, eps);
        let cuts_b = class_cuts(b, eps);
        // The cuts are anchor-based per side, so an id excused at the cut on
        // one side (`excused_at_cut`: within ε of *both* lists' last score)
        // can sit in a non-final segment on that side only, and its
        // counterpart in the final one on the other. From the first excused
        // position on either side, everything is one final segment.
        let len = a.ids.len();
        let first_excused =
            (0..len).find(|&p| excused_at_cut(a, p, b, eps) || excused_at_cut(b, p, a, eps));
        let mut start = 0usize;
        for i in 1..=len {
            let is_cut = i == len || first_excused.is_none_or(|p| i <= p);
            if is_cut && cuts_a.contains(&i) && cuts_b.contains(&i) {
                segments += 1;
                // Minus the boundary-tie members the other side legitimately
                // cut (`excused_at_cut`), same rule as T1.
                let keep = |x: &Returned, y: &Returned| -> Vec<u32> {
                    (start..i)
                        .filter(|&p| y.ids.contains(&x.ids[p]) || !excused_at_cut(x, p, y, eps))
                        .map(|p| x.ids[p])
                        .collect()
                };
                let mut sa = keep(a, b);
                let mut sb = keep(b, a);
                sa.sort_unstable();
                sb.sort_unstable();
                if sa != sb {
                    mismatched += 1;
                    first.get_or_insert_with(|| {
                        format!("query {qi} positions {start}..{i}: {sa:?} vs {sb:?}")
                    });
                }
                start = i;
            }
        }
        // τ needs two common ids to say anything; a query without them is
        // excluded from the average and counted, not averaged in as 0.
        match kendall_tau(&a.ids, &b.ids) {
            Some(t) => {
                tau_sum += t;
                tau_n += 1;
            }
            None => tau_excluded += 1,
        }
        rbo_sum += rank_biased_overlap(&a.ids, &b.ids, 0.9);
        rbo_n += 1;
    }

    // Nothing compared is not agreement: at least one query with results.
    let passed = n > empty && structural == 0 && mismatched == 0;
    TierResult {
        advisory: false,
        tier: Tier::T2RankTies,
        passed,
        detail: format!(
            "{n} queries, {mismatched}/{segments} ε-tie segments differ{}{}; Kendall τ={} over {tau_n} queries ({tau_excluded} with <2 common ids excluded), RBO={}{}",
            if structural > 0 {
                format!(", {structural} structural mismatches")
            } else {
                String::new()
            },
            if empty > 0 {
                format!(", {empty} queries answered empty by both")
            } else {
                String::new()
            },
            if tau_n > 0 {
                format!("{:.4}", tau_sum / tau_n as f64)
            } else {
                "n/a".to_string()
            },
            // Over the queries it was taken on: the empty and the unequal
            // ones, counted above, are not an overlap of 0.
            if rbo_n > 0 {
                format!("{:.4}", rbo_sum / rbo_n as f64)
            } else {
                "n/a".to_string()
            },
            first.map(|f| format!(", first: {f}")).unwrap_or_default()
        ),
        distribution: None,
    }
}

/// The positions at which a result list's ε-tie classes end (always includes
/// `len`, so an empty list has the single cut 0).
fn class_cuts(r: &Returned, eps: &Epsilon) -> std::collections::HashSet<usize> {
    let mut cuts = std::collections::HashSet::new();
    let mut anchor: Option<f64> = None;
    for (i, &s) in r.scores.iter().enumerate().take(r.ids.len()) {
        match anchor {
            Some(a) if eps.holds((s - a).abs(), a) => {}
            _ => {
                if i > 0 {
                    cuts.insert(i);
                }
                anchor = Some(s);
            }
        }
    }
    cuts.insert(r.ids.len());
    cuts
}

/// Kendall's τ over the ids common to both lists; `None` with fewer than two
/// common ids, which is no evidence either way.
pub fn kendall_tau(a: &[u32], b: &[u32]) -> Option<f64> {
    let pos_b: std::collections::HashMap<u32, usize> =
        b.iter().enumerate().map(|(i, &x)| (x, i)).collect();
    let common: Vec<(usize, usize)> = a
        .iter()
        .enumerate()
        .filter_map(|(i, x)| pos_b.get(x).map(|&j| (i, j)))
        .collect();
    // Fewer than two common ids is no evidence of agreement, not perfect
    // agreement: this returned 1.0, so a quantizer returning entirely wrong
    // points passed T4's τ floor. Nor is it disagreement: as 0.0 it made T4
    // fail unconditionally at `--limit 1` and dragged T2's average. The
    // callers exclude such queries from their averages and report how many.
    if common.len() < 2 {
        return None;
    }
    let (mut conc, mut disc) = (0i64, 0i64);
    for i in 0..common.len() {
        for j in (i + 1)..common.len() {
            let s = (common[i].0 as i64 - common[j].0 as i64)
                * (common[i].1 as i64 - common[j].1 as i64);
            if s > 0 {
                conc += 1;
            } else if s < 0 {
                disc += 1;
            }
        }
    }
    let total = conc + disc;
    Some(if total == 0 {
        1.0
    } else {
        (conc - disc) as f64 / total as f64
    })
}

/// Rank-biased overlap, top-weighted list similarity, normalised to [0, 1].
///
/// The raw (un-extrapolated) RBO of two *identical* lists of length `k` is
/// `1 - p^k`, not 1 — at `p = 0.9` and `k = 10` that is 0.651. Reporting the
/// raw value alongside a Kendall τ of 1.0 reads as disagreement where there is
/// none, so it is divided by `1 - p^k`: identical prefixes score exactly 1.0
/// and disjoint ones exactly 0.0, whatever the depth.
///
/// `p` is the top-weighting: 0.9 means the first ~10 positions carry most of
/// the weight, which matches §4.4's focus on recall@10.
pub fn rank_biased_overlap(a: &[u32], b: &[u32], p: f64) -> f64 {
    let depth = a.len().min(b.len());
    if depth == 0 {
        return 1.0;
    }
    let mut sa = std::collections::HashSet::new();
    let mut sb = std::collections::HashSet::new();
    let mut acc = 0.0f64;
    for d in 0..depth {
        sa.insert(a[d]);
        sb.insert(b[d]);
        let overlap = sa.intersection(&sb).count() as f64;
        acc += (overlap / (d + 1) as f64) * p.powi(d as i32);
    }
    // Raw RBO over a finite prefix, then normalised by its own maximum so the
    // scale is interpretable without knowing `depth` and `p`.
    let raw = (1.0 - p) * acc;
    let max = 1.0 - p.powi(depth as i32);
    if max <= 0.0 {
        1.0
    } else {
        (raw / max).clamp(0.0, 1.0)
    }
}
