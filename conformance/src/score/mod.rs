//! The leaf every comparison scores with: a returned list, the ε it is judged
//! under (`tolerance`), and the tie rules that decide when two lists hold the
//! same points. It depends on the oracle's `Metric` alone, so `relevance`,
//! `metamorphic`, `text` and the differ all read it without reading each
//! other.

pub mod tolerance;

use tolerance::Epsilon;

/// One query's returned results, as they came off the wire.
#[derive(Clone, Debug)]
pub struct Returned {
    pub ids: Vec<u32>,
    pub scores: Vec<f64>,
}

/// Do two result lists for one query hold the same ids, up to permutation
/// within ε-ties?
///
/// §8.3: "A divergence in the *ids* or the *number* of results is never
/// excused ... that is a compatibility defect, and no amount of numerical
/// accuracy repairs it." T1 compared `scores[i]` positionally and never looked
/// at `ids[i]`, so an engine returning the right scores against the wrong
/// points — an id-mapping bug — passed the tier that licenses the performance
/// numbers.
///
/// The rule is deliberately not positional equality, because §8.5 T2 is right
/// that the order *within* an ε-tie is arbitrary in both engines. Two checks:
///
/// 1. the id multisets are equal — same points, whatever the order;
/// 2. an id at position `i` in one list and `j` in the other moved only
///    within a tie: positions `i` and `j` are ε-tied in at least one of the
///    two lists. An id that crossed a real score gap fails this even though
///    (1) holds; an id that swapped places with its ε-twin passes.
///
/// (2) is judged on each list's *own* scores, never across the two lists.
/// Comparing an id's score in ours against its score in theirs would fold
/// value drift into the id verdict, and §8.3 excuses value drift when the
/// oracle sides with us; the id verdict must not depend on that.
///
/// (2) is also what "aligned tie classes hold the same ids" reduces to
/// without the fragility of drawing class boundaries: two lists that agree
/// everywhere to within ε can still cut their classes one position apart, and
/// comparing class-by-class would then report a divergence where there is
/// none. T2 keeps the class view, cut only where both lists cut.
pub fn ids_agree_up_to_ties(a: &Returned, b: &Returned, eps: &Epsilon) -> Result<(), String> {
    if a.ids.len() != b.ids.len() {
        return Err(format!("{} vs {} results", a.ids.len(), b.ids.len()));
    }
    // Membership below is by set, so a list that returns one point twice in
    // place of another used to pass whenever the missing id sat on the cut.
    // An engine returning the same point twice is a defect on its own
    // (`relevance::evaluate` counts it once), and it is caught here first.
    for (side, r) in [("ours", a), ("theirs", b)] {
        let mut seen = std::collections::HashSet::with_capacity(r.ids.len());
        if let Some(dup) = r.ids.iter().copied().find(|id| !seen.insert(*id)) {
            return Err(format!("{side} returned id {dup} more than once"));
        }
    }
    // An id one list holds and the other does not is a divergence unless it
    // sits on the cut (`excused_at_cut`): the k-th and (k+1)-th scores tie,
    // and which of the tied points makes the list is arbitrary in both
    // engines. Everything else — a missing interior id, an id at the cut whose
    // score the other list's cut does not tie — remains a violation.
    let unexcused = |x: &Returned, y: &Returned| -> Vec<u32> {
        (0..x.ids.len())
            .filter(|&i| !y.ids.contains(&x.ids[i]) && !excused_at_cut(x, i, y, eps))
            .map(|i| x.ids[i])
            .take(5)
            .collect()
    };
    let (only_a, only_b) = (unexcused(a, b), unexcused(b, a));
    if !only_a.is_empty() || !only_b.is_empty() {
        return Err(format!(
            "id sets differ (only in ours: {only_a:?}, only in theirs: {only_b:?})"
        ));
    }
    let tied_in = |r: &Returned, i: usize, j: usize| -> bool {
        i == j || eps.holds((r.scores[i] - r.scores[j]).abs(), r.scores[i])
    };
    for i in 0..a.ids.len() {
        let id = a.ids[i];
        if !b.ids.contains(&id) {
            continue; // excused at the cut above
        }
        let moved_within_tie = b
            .ids
            .iter()
            .enumerate()
            .filter(|&(_, &oid)| oid == id)
            .any(|(j, _)| tied_in(a, i, j) || tied_in(b, i, j));
        if !moved_within_tie {
            let j = b.ids.iter().position(|&oid| oid == id).unwrap_or(i);
            return Err(format!(
                "id {id} is at pos {i} in ours (score {:.9}) and pos {j} in theirs (score {:.9}), \
across a gap wider than ε in both lists",
                a.scores[i], b.scores[j]
            ));
        }
    }
    Ok(())
}

/// Is the id at position `i` of `r` a member of the boundary tie class the
/// other list could legitimately have cut?
///
/// Both lists are cut at k. When the k-th and (k+1)-th scores tie, which of
/// the tied points makes the list is decided by tie-breaking — internal
/// offset in strawmann, heap and segment-merge order in Qdrant — and the
/// shipped SIFT ground truth has 137 of 10 000 queries with an exact tie
/// across the limit=10 cut. Excused iff the id's score is within ε of its own
/// list's last score (it is in that list's boundary tie class) **and** within
/// ε of the other list's last score (the other side's cut ties it, so cutting
/// it was legitimate). The second clause is what makes a last id whose score
/// is 2ε past the other's cut a violation rather than a coin toss: the last
/// id of any list trivially ties its own cut.
///
/// Used by T1 (`ids_agree_up_to_ties`), T2 (`compare_ranks`) and
/// `metamorphic::permutation_invariance`, so all three excuse the same ids.
pub fn excused_at_cut(r: &Returned, i: usize, other: &Returned, eps: &Epsilon) -> bool {
    let (Some(&own_cut), Some(&other_cut)) = (r.scores.last(), other.scores.last()) else {
        return false;
    };
    let s = r.scores[i];
    eps.holds((s - own_cut).abs(), own_cut) && eps.holds((s - other_cut).abs(), other_cut)
}
