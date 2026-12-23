//! §8.5 T3: ANN statistical equivalence over the `ef` ladder.
//!
//! §8.5 T3: "Held-out query set against the static ground truth of §4.3, *not*
//! against either engine's own exact search, which is what bfb's
//! `--search-quality` does and why it can't be used here." Each engine's
//! results are scored with `relevance::evaluate` into a `T3Step`, and the
//! verdict is `t3_verdict`'s.

use super::*;

/// The `ef` values T3 compares at. Both engines start at the first, 128, the
/// `ef` every search row pins; when their recall@10 intervals do not overlap,
/// the engine whose recall is lower is raised through the rest, since §8.5
/// asks for "overlapping CIs at matched recall", not at equal `ef`. An engine
/// more accurate at equal `ef` (h-and-m 1009: strawmANN 0.9988 against
/// Qdrant's 0.9967 at 128, on two differ runs) otherwise fails the tier for
/// being more accurate.
pub const T3_EF_LADDER: [u64; 3] = [128, 256, 512];

/// The fewest queries T3 can license a comparison on. §8.5 asks for
/// "thousands", and the intervals widen as queries get fewer, so a short set
/// makes the overlap easier: over one query, recall 0 "matched" recall 1. The
/// smallest vector corpus in `datasets.json` has this many.
pub const T3_MIN_QUERIES: usize = 1_000;

/// One T3 comparison: each engine's `ef` and the recall it reached there.
#[derive(Clone, Debug)]
pub struct T3Step {
    pub ef_ours: u64,
    pub ef_theirs: u64,
    pub ours: Geometric,
    pub theirs: Geometric,
}

fn invalid_step(steps: &[T3Step]) -> Option<&T3Step> {
    steps
        .iter()
        .find(|step| step.ours.invalid() || step.theirs.invalid())
}

/// The `(ef_ours, ef_theirs)` to try after `steps`, or `None` when the last
/// step matched or matching is out of reach: only the engine that was less
/// accurate at the shared `ef` is raised, and only while it still is, so an
/// engine that overtakes without the intervals ever meeting ends the search
/// rather than being raised past the point of a match.
pub fn t3_next(steps: &[T3Step]) -> Option<(u64, u64)> {
    let first = steps.first()?;
    let last = steps.last()?;
    if invalid_step(steps).is_some() || relevance::recall_is_matched(&last.ours, &last.theirs) {
        return None;
    }
    let raise_ours = first.ours.recall_at_10 < first.theirs.recall_at_10;
    let still_lower = if raise_ours {
        last.ours.recall_at_10 < last.theirs.recall_at_10
    } else {
        last.theirs.recall_at_10 < last.ours.recall_at_10
    };
    if !still_lower {
        return None;
    }
    let current = if raise_ours {
        last.ef_ours
    } else {
        last.ef_theirs
    };
    let next = T3_EF_LADDER.iter().copied().find(|&e| e > current)?;
    Some(if raise_ours {
        (next, last.ef_theirs)
    } else {
        (last.ef_ours, next)
    })
}

/// T3's verdict over the steps taken: passed when the last one matched. The
/// detail names the `ef` each engine was compared at, and the shared-`ef`
/// comparison it started from when that one did not match. Under
/// `T3_MIN_QUERIES` the result is advisory and never a pass.
pub fn t3_verdict(steps: &[T3Step]) -> TierResult {
    let invalid = invalid_step(steps);
    let last = invalid
        .or_else(|| steps.last())
        .expect("T3 compares at least once");
    let matched = relevance::recall_is_matched(&last.ours, &last.theirs);
    let queries = last.ours.queries.min(last.theirs.queries);
    let enough = queries >= T3_MIN_QUERIES;
    let mut detail = format!(
        "strawmann ef {} {} | qdrant ef {} {} | recall@10 CIs {}",
        last.ef_ours,
        last.ours.describe(),
        last.ef_theirs,
        last.theirs.describe(),
        if invalid.is_some() {
            "cannot license a comparison with invalid ANN results"
        } else if matched && !enough {
            "overlap"
        } else if matched {
            "overlap, so QPS is comparable at matched recall"
        } else {
            "DO NOT overlap at any ef tried, so a QPS comparison here would be at unequal recall (§7.4)"
        }
    );
    if invalid.is_none() && steps.len() > 1 {
        let first = &steps[0];
        detail.push_str(&format!(
            " | at the shared ef {} they did not overlap: strawmann {:.4} [{:.4},{:.4}] qdrant {:.4} [{:.4},{:.4}]",
            first.ef_ours,
            first.ours.recall_at_10,
            first.ours.recall_at_10_ci95.low,
            first.ours.recall_at_10_ci95.high,
            first.theirs.recall_at_10,
            first.theirs.recall_at_10_ci95.low,
            first.theirs.recall_at_10_ci95.high
        ));
    }
    if !enough {
        detail.push_str(&format!(
            " | {queries} queries, and T3 needs {T3_MIN_QUERIES} to license a comparison"
        ));
    }
    TierResult {
        advisory: !enough,
        tier: Tier::T3AnnStatistical,
        passed: matched && enough,
        detail,
        distribution: None,
    }
}
