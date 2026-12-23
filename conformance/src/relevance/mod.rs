//! §4.4: relevance metrics, and §8.5 T3's statistical machinery.
//!
//! §4.4 draws a distinction the rest of this file exists to keep:
//!
//! | | geometric relevance | semantic relevance |
//! |---|---|---|
//! | question | did the index find the true nearest neighbours? | did the system retrieve the documents a human considers relevant? |
//! | ground truth | exact k-NN under the metric (fp64 oracle) | qrels / human judgements |
//! | metrics | **recall@k** (k ∈ {1, 10, 100}), mean relative distance error | **nDCG@10**, MRR |
//! | what it measures | index quality, the engine's own responsibility | the whole pipeline, of which the engine is one part |
//!
//! > "Report both; never substitute one for the other."
//!
//! And on why recall alone is not enough:
//!
//! > "Recall@10 is the primary comparison axis and the thing QPS is normalised
//! > against. But it's brittle near ties, so it is always reported alongside
//! > **mean relative distance error**, the average ratio between returned and
//! > ideal distances, which degrades smoothly and distinguishes 'missed the
//! > true neighbour by a hair' from 'returned something unrelated.'"

use crate::oracle::{GroundTruth, Judgement, Rescorer};
use crate::score::tolerance::Epsilon;

pub use crate::score::Returned;

/// A 95% confidence interval on a recall.
///
/// Named because `(f64, f64)` does not say which end is which, and the one
/// place it is read decides whether *any* throughput comparison is licensed:
/// `recall_is_matched` destructured two anonymous pairs and tested
/// `a_lo <= b_hi && b_lo <= a_hi`. Transposing either destructuring, or
/// building a pair backwards anywhere, inverts that test silently: it would
/// license the comparisons it exists to refuse, and look normal doing it.
///
/// Not the wire format: the recall JSON carries `recall_at_10_ci95_low` and
/// `..._high` from an explicit struct in `main`, so this is an in-memory type.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Ci95 {
    pub low: f64,
    pub high: f64,
}

impl Ci95 {
    /// No interval: the recall it would bracket was never measured. NaN rather
    /// than `[0, 0.79]`, which is what a Wilson interval on zero trials looks
    /// like and reads as a real bound around a number nobody took.
    pub const UNMEASURED: Ci95 = Ci95 {
        low: f64::NAN,
        high: f64::NAN,
    };

    /// §7.4's "statistically indistinguishable": the precondition for
    /// comparing two engines' throughput at all. One expression, one place.
    pub fn overlaps(&self, other: &Ci95) -> bool {
        self.low <= other.high && other.low <= self.high
    }
}

/// §4.4's geometric metrics for one run.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Geometric {
    pub queries: usize,
    pub recall_at_1: f64,
    pub recall_at_10: f64,
    pub recall_at_100: f64,
    /// §4.4's "mean relative distance error".
    pub mean_relative_distance_error: f64,
    /// §7.4: "Publish QPS-vs-recall curves; a single QPS number without its
    /// recall is meaningless and this project should never emit one." The
    /// confidence interval is what makes "equal recall" checkable rather than
    /// asserted.
    pub recall_at_10_ci95: Ci95,
    /// Queries for which the engine returned fewer results than were asked
    /// for (and than the collection could supply). Their missing slots are
    /// misses in every recall@k, and they are excluded from MRDE when they
    /// hold nothing to compare, so the count is printed rather than hidden.
    pub short_lists: usize,
    pub malformed_lists: usize,
    /// Returned points whose reported score beats the k-th truth while the id
    /// is not in the truth: impossible for a correct engine, counted as misses
    /// (`Judgement::ImpossibleScore`).
    pub impossible_scores: usize,
    /// Returned ids outside the base file. Row indices are checked even
    /// when the evaluator has only the ground truth and no base vectors.
    pub unknown_ids: usize,
    /// Returned base rows that an exhaustive truth does not list. Such a
    /// truth names every point the condition keeps, so each one failed the
    /// filter; recall cannot see it, since a short truth is read only to its
    /// own depth.
    pub excess: usize,
    /// docs/workloads.md W12 point 4: "The row reports how many points came
    /// back, and how many could have."
    ///
    /// `returned` is summed over the queries; `asked` is what was requested of
    /// them, already capped by what the corpus (or, under a condition, the
    /// matching set) could supply. A filtered page shorter than `k` is
    /// ambiguous between an index that searched too narrowly and a filter that
    /// simply matches fewer than `k` points, and recall alone cannot separate
    /// them; this pair is what does.
    pub returned: usize,
    pub asked: usize,
    /// How many points satisfied the condition, from the truth. `None` for an
    /// unfiltered sweep, where the answer is the whole corpus.
    pub n_matching: Option<usize>,
}

impl Geometric {
    pub fn invalid(&self) -> bool {
        self.malformed_lists != 0
            || self.unknown_ids != 0
            || self.impossible_scores != 0
            || self.excess != 0
    }

    pub fn describe(&self) -> String {
        // NaN prints as "n/a": the request could not produce that recall, and
        // a number would misrepresent a limit as a measurement.
        let fmt = |v: f64| {
            if v.is_nan() {
                "n/a".to_string()
            } else {
                format!("{v:.4}")
            }
        };
        let mut s = format!(
            "n={} recall@1={} recall@10={} [{},{}] recall@100={} MRDE={:.4e}",
            self.queries,
            fmt(self.recall_at_1),
            fmt(self.recall_at_10),
            fmt(self.recall_at_10_ci95.low),
            fmt(self.recall_at_10_ci95.high),
            fmt(self.recall_at_100),
            self.mean_relative_distance_error
        );
        if self.malformed_lists > 0 {
            s.push_str(&format!(" MALFORMED_LISTS={}", self.malformed_lists));
        }
        if self.short_lists > 0 {
            s.push_str(&format!(" short_lists={}", self.short_lists));
        }
        if self.impossible_scores > 0 {
            s.push_str(&format!(" IMPOSSIBLE_SCORES={}", self.impossible_scores));
        }
        if self.unknown_ids > 0 {
            s.push_str(&format!(" UNKNOWN_IDS={}", self.unknown_ids));
        }
        if self.excess > 0 {
            s.push_str(&format!(" EXCESS={}", self.excess));
        }
        s
    }
}

/// What one query contributed, beyond its recall fractions.
#[derive(Default)]
struct Tally {
    // The same hit can violate several cutoffs. Report each position once.
    impossible_scores: std::collections::HashSet<(usize, usize)>,
    unknown_ids: std::collections::HashSet<(usize, usize)>,
}

/// What a sweep's answers are judged against and how: the truth, the
/// tolerance, what each query asked for, and the base vectors when the caller
/// holds them.
#[derive(Clone, Copy)]
struct RecallRule<'a> {
    gt: &'a GroundTruth,
    eps: &'a Epsilon,
    limit: usize,
    rescorer: Option<&'a Rescorer<'a>>,
}

/// Recall@k for one query, using §4.3's boundary-tie rule.
///
/// Returns `NaN` when the request could not have produced a meaningful value,
/// specifically when fewer than `k` results were **asked for** (`limit < k`),
/// or when ground truth holds fewer than `k` neighbours. A run with
/// `limit = 10` mechanically caps recall@100 at 0.1, and printing "0.1000"
/// invites reading a request parameter as a quality result. §7.4's insistence
/// that "a single QPS number without its recall is meaningless" cuts both
/// ways: a recall number that measures the limit rather than the engine is
/// worse than no number.
///
/// It is **not** `NaN` when `limit >= k` and the engine *returned* fewer than
/// `k`: that is the engine's doing, and every slot it left empty is a miss.
/// The earlier rule keyed on `returned.ids.len() < k` and so dropped exactly
/// the queries an engine answered worst from the mean, flattering it.
///
/// A returned id counts once. An engine repeating its best hit `k` times has
/// found one neighbour, not `k`.
fn recall_one(
    rule: &RecallRule,
    qi: usize,
    returned: &Returned,
    k: usize,
    tally: &mut Tally,
) -> f64 {
    let RecallRule {
        gt,
        eps,
        limit,
        rescorer,
    } = *rule;
    if k == 0 || k > gt.k || limit < k {
        return f64::NAN;
    }
    // §4.3's boundary-tie clause compares against the k-th truth score, so that
    // score is the magnitude the tolerance is read at. Passing `eps.value`
    // straight through treated a *relative* ε as an absolute score distance:
    // at SIFT1M euclid that is 4.172e-7 against distances of ~300, so no tie
    // was ever within tolerance and the clause never fired. §4.3 exists because
    // "strict ID matching understates recall on any dataset containing
    // duplicate or near-duplicate vectors, which is most real ones", and SIFT
    // descriptors are quantized integers with known duplicates, so this
    // understated recall on precisely the data it was written for.
    // docs/workloads.md W12 point 4: "recall is scored against
    // `min(k, |matching set|)`". A condition matching 6 points cannot produce
    // 10 neighbours, and an engine returning all 6 is exactly right -- scored
    // against `k` it reads 0.6, and the §7.4 frontier shows a regression that
    // is the filter's doing rather than the engine's. `None` is §4.3's
    // unfiltered truth, whose matching set is the whole corpus.
    // And per query: a dataset's own test whose condition matches 3 points
    // ships 3 neighbours (h-and-m: 676 of 10,000), padded to `k` with NaN.
    let available = gt.n_matching.map_or(k, |m| k.min(m)).min(gt.depth(qi));
    if available == 0 {
        return f64::NAN;
    }
    // Read at the *available* k-th rather than the requested one: a filtered
    // truth shorter than `k` pads its tail with NaN, and a NaN tolerance judges
    // every tie a miss.
    let kth = gt.scores_for(qi)[available.min(gt.k) - 1];
    let tol = eps.absolute_at(kth);
    let mut hits = 0usize;
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::with_capacity(k);
    // Extra results cannot replace a missing match of an exhaustive truth,
    // even at exactly the boundary score.
    let exhaustive = gt.exhaustive(qi);
    for i in 0..available.min(returned.ids.len()) {
        let id = returned.ids[i];
        if id as usize >= gt.n_base
            || !seen.insert(id)
            || returned
                .scores
                .get(i)
                .is_none_or(|score| !score.is_finite())
        {
            continue;
        }
        // The oracle's own score for this point when the base vectors are to
        // hand, so the tie clause does not take the engine's word for it.
        let oracle_score = match rescorer {
            Some(r) => match r.score(qi, id) {
                Some(s) => Some(s),
                None => {
                    tally.unknown_ids.insert((qi, i));
                    continue;
                }
            },
            None => None,
        };
        // `available`, not `k`: the truth prefix a filtered condition actually
        // has. Identical for the unfiltered case, where they are the same
        // number.
        match gt.judge_at(qi, available, id, returned.scores[i], oracle_score, tol) {
            Judgement::Correct => {
                if exhaustive.is_none_or(|all| all.contains(&id)) {
                    hits += 1;
                }
            }
            Judgement::Miss => {}
            Judgement::ImpossibleScore => {
                tally.impossible_scores.insert((qi, i));
            }
        }
    }
    hits as f64 / available as f64
}

/// Mean relative distance error for one query.
///
/// §4.4: "the average ratio between returned and ideal distances". Defined so
/// that a perfect result is 0 and a result whose distances are twice the ideal
/// is 1.0, for either ordering convention.
///
/// `None` when nothing is comparable: an empty list, or one whose scores are
/// all non-finite. This returned `0.0`, the *best possible* value, for an
/// engine that returned nothing at all; the caller now excludes such queries
/// from the mean and reports how many there were (`Geometric::short_lists`).
fn mrde_one(gt: &GroundTruth, qi: usize, returned: &Returned, k: usize) -> Option<f64> {
    let k = k.min(gt.k).min(returned.ids.len());
    if k == 0 {
        return None;
    }
    let ideal = gt.scores_for(qi);
    let lower_better = gt.metric.lower_is_better();

    let mut acc = 0.0f64;
    let mut n = 0usize;
    for (&got, &want) in returned.scores.iter().zip(ideal.iter()).take(k) {
        if !want.is_finite() || !got.is_finite() {
            continue;
        }
        let e = if lower_better {
            // Distances: how much further than ideal, as a ratio.
            if want.abs() < 1e-30 {
                // Ideal distance is zero (an exact duplicate). Any non-zero
                // returned distance is infinitely worse in ratio terms, so fall
                // back to the absolute difference rather than emitting inf.
                got.abs()
            } else {
                (got - want).abs() / want.abs()
            }
        } else {
            // Similarities: how much less similar than ideal.
            let scale = want.abs().max(1e-30);
            (want - got).abs() / scale
        };
        acc += e;
        n += 1;
    }
    if n == 0 { None } else { Some(acc / n as f64) }
}

/// Wilson score interval for a proportion.
///
/// §8.5 T3 asks for "recall and mean relative distance error for both engines
/// over an `ef` sweep, thousands of queries, **with confidence intervals**",
/// and the publishable statement is "backed by overlapping CIs at matched
/// recall".
///
/// Wilson rather than the normal approximation because recall is often near 1,
/// where the normal interval produces upper bounds above 1 and is badly wrong
/// exactly where the interesting comparisons happen.
pub fn wilson_interval(successes: f64, trials: usize) -> Ci95 {
    if trials == 0 {
        return Ci95 {
            low: 0.0,
            high: 0.0,
        };
    }
    let n = trials as f64;
    let p = successes / n;
    let z = 1.959_963_984_540_054f64; // 95%
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let centre = (p + z2 / (2.0 * n)) / denom;
    let margin = z * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt()) / denom;
    Ci95 {
        low: (centre - margin).max(0.0),
        high: (centre + margin).min(1.0),
    }
}

/// Each query's recall@10, in query order: what `evaluate` averages, kept
/// apart so a run can say which queries an engine answers worst. `NaN` where
/// recall@10 is not measurable (see `recall_one`).
pub fn recall_at_10_per_query(
    gt: &GroundTruth,
    results: &[Returned],
    eps: &Epsilon,
    limit: usize,
    rescorer: Option<&Rescorer>,
) -> Vec<f64> {
    let rule = RecallRule {
        gt,
        eps,
        limit,
        rescorer,
    };
    let mut tally = Tally::default();
    results
        .iter()
        .enumerate()
        .take(gt.n_queries)
        .map(|(qi, r)| recall_one(&rule, qi, r, 10, &mut tally))
        .collect()
}

/// Evaluate a full run against ground truth.
///
/// `limit` is what every query asked for; it decides which recall depths are
/// measurable at all (see `recall_one`). `rescorer`, when the caller holds the
/// base vectors, lets the tie clause use the oracle's fp64 score for each
/// returned point rather than the engine's reported one.
pub fn evaluate(
    gt: &GroundTruth,
    results: &[Returned],
    eps: &Epsilon,
    limit: usize,
    rescorer: Option<&Rescorer>,
) -> Geometric {
    let n = results.len().min(gt.n_queries);
    if n == 0 {
        // Nothing measured is not recall 0 with a CI of (0, 0): that value
        // *overlaps itself*, and `recall_is_matched` then licensed a QPS
        // comparison on zero queries. Every figure is NaN ("not measured"),
        // which the match test refuses.
        return Geometric {
            recall_at_1: f64::NAN,
            recall_at_10: f64::NAN,
            recall_at_100: f64::NAN,
            mean_relative_distance_error: f64::NAN,
            recall_at_10_ci95: Ci95::UNMEASURED,
            ..Geometric::default()
        };
    }

    // Each k is averaged over the queries where it was *measurable*, and stays
    // NaN when none were.
    let mut acc = [0.0f64; 3];
    let mut cnt = [0usize; 3];
    let mut mrde = 0.0;
    let mut mrde_n = 0usize;
    let mut r10_successes = 0.0;
    let rule = RecallRule {
        gt,
        eps,
        limit,
        rescorer,
    };
    let mut tally = Tally::default();
    // Capped by the matching set where there is one: a condition matching 6
    // points cannot fill a 10-slot page, and counting every such query as a
    // "short list" reports the filter's selectivity as though it were the
    // engine answering badly.
    let expected_len = limit.min(gt.n_matching.unwrap_or(gt.n_base));
    let mut returned_total = 0usize;
    let mut asked_total = 0usize;
    let mut short_lists = 0usize;
    let mut malformed_lists = 0;
    let mut excess = 0usize;

    for (qi, r) in results.iter().enumerate().take(n) {
        let mut unique = std::collections::HashSet::with_capacity(r.ids.len());
        // Check the whole response, including hits past the deepest
        // measurable recall cutoff (for example rank 11 at limit 20).
        for (i, &id) in r.ids.iter().enumerate() {
            if id as usize >= gt.n_base {
                tally.unknown_ids.insert((qi, i));
            }
        }
        if let Some(all) = gt.exhaustive(qi) {
            excess += r
                .ids
                .iter()
                .filter(|&&id| (id as usize) < gt.n_base && !all.contains(&id))
                .count();
        }
        if r.ids.len() != r.scores.len()
            || r.scores.iter().any(|score| !score.is_finite())
            || r.ids.iter().any(|id| !unique.insert(id))
        {
            malformed_lists += 1;
        }
        // A query whose own truth is shorter than the page asks no more.
        let expected_len = expected_len.min(gt.depth(qi));
        returned_total += r.ids.len().min(limit);
        asked_total += expected_len;
        if r.ids.len() < expected_len {
            short_lists += 1;
        }
        for (slot, k) in [(0usize, 1usize), (1, 10), (2, 100)] {
            let v = recall_one(&rule, qi, r, k, &mut tally);
            if !v.is_nan() {
                acc[slot] += v;
                cnt[slot] += 1;
                if slot == 1 {
                    r10_successes += v;
                }
            }
        }
        if let Some(m) = mrde_one(gt, qi, r, 10) {
            mrde += m;
            mrde_n += 1;
        }
    }

    let mean = |slot: usize| -> f64 {
        if cnt[slot] == 0 {
            f64::NAN
        } else {
            acc[slot] / cnt[slot] as f64
        }
    };

    Geometric {
        queries: n,
        recall_at_1: mean(0),
        recall_at_10: mean(1),
        recall_at_100: mean(2),
        // Over the queries with something to compare; `NaN` if none had.
        mean_relative_distance_error: if mrde_n == 0 {
            f64::NAN
        } else {
            mrde / mrde_n as f64
        },
        // The interval is over the queries where recall@10 was measurable.
        //
        // `r10_successes` is a sum of per-query recall *fractions*, not a count
        // of successes, so this is Wilson applied to a quantity it was not
        // derived for. Wider intervals make the overlap test easier to pass.
        // Overlap is the reporting criterion, not proof of equivalence.
        // NaN, like the recall it brackets, when no query could measure it:
        // `wilson_interval(0, 1)` is [0, 0.79], a real-looking interval
        // around a number that was never taken.
        recall_at_10_ci95: if cnt[1] == 0 {
            Ci95::UNMEASURED
        } else {
            wilson_interval(r10_successes, cnt[1])
        },
        short_lists,
        malformed_lists,
        returned: returned_total,
        asked: asked_total,
        n_matching: gt.n_matching,
        impossible_scores: tally.impossible_scores.len(),
        unknown_ids: tally.unknown_ids.len(),
        excess,
    }
}

/// §7.4 / §8.5 T3: "The publishable statement is *'equal recall at lower
/// latency'*, backed by overlapping CIs at matched recall, never a raw QPS
/// ratio."
///
/// Require valid results and overlapping measured recall intervals.
pub fn recall_is_matched(a: &Geometric, b: &Geometric) -> bool {
    // An unmeasurable recall cannot be "matched". Saying it is would license a
    // QPS comparison on the strength of a number that was never taken.
    if a.invalid() || b.invalid() || !a.recall_at_10.is_finite() || !b.recall_at_10.is_finite() {
        return false;
    }
    a.recall_at_10_ci95.overlaps(&b.recall_at_10_ci95)
}

// =========================================================================
// §4.4: semantic relevance
// =========================================================================

/// A graded relevance judgement, from a qrels file.
#[derive(Clone, Debug)]
pub struct Qrel {
    pub query: usize,
    pub doc: u32,
    pub grade: u8,
}

/// One query's judgements: each document's grade.
type Grades = std::collections::HashMap<u32, u8>;

/// nDCG@k over graded judgements.
///
/// §4.4: "Semantic relevance answers the question Qdrant users actually have,
/// and almost nobody publishes it: *does aggressive quantization cost anything
/// that matters?* A drop from recall@10 = 0.98 to 0.93 may move nDCG@10 by a
/// rounding error, or may not. Measuring both on the BEIR slice turns 'binary
/// quantization is 8× faster at 93% recall' into a statement someone can make
/// a decision from."
fn ndcg_at_k(grades: &Grades, returned: &[u32], k: usize) -> f64 {
    // Standard graded DCG: (2^g - 1) / log2(i + 2).
    let gain = |i: usize, g: u8| (2f64.powf(f64::from(g)) - 1.0) / ((i + 2) as f64).log2();
    // A document returned twice is credited once, at its first rank, as in
    // `evaluate`: counted again it could push nDCG above 1.
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::with_capacity(k);
    let mut dcg = 0.0f64;
    for (i, doc) in returned.iter().take(k).enumerate() {
        if seen.insert(*doc) {
            dcg += grades.get(doc).map_or(0.0, |&g| gain(i, g));
        }
    }

    // Ideal DCG: the same judgements, best-first.
    let mut ideal: Vec<u8> = grades.values().copied().collect();
    ideal.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = ideal
        .iter()
        .take(k)
        .enumerate()
        .map(|(i, &g)| gain(i, g))
        .sum();

    if idcg == 0.0 { 0.0 } else { dcg / idcg }
}

/// Mean reciprocal rank of the first relevant result.
fn mrr(grades: &Grades, returned: &[u32], k: usize) -> f64 {
    returned
        .iter()
        .take(k)
        .position(|doc| grades.get(doc).is_some_and(|&g| g > 0))
        .map_or(0.0, |i| 1.0 / (i + 1) as f64)
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Semantic {
    /// Queries the means are over, those nobody judged included: each scores 0.
    pub queries: usize,
    /// How many of them the qrels judge.
    pub judged: usize,
    pub ndcg_at_10: f64,
    pub mrr_at_10: f64,
}

/// nDCG@10 and MRR@10 over a judged query set. Reached through
/// `text-relevance --qrels`: the BEIR corpora (scifact, fiqa) are the first
/// judged datasets here (decisions.md, 2026-10-07). §4.4's rule stands: report
/// both, never substitute one for the other. BEIR's grades are binary, where
/// this exponential gain and trec_eval's linear one agree.
pub fn evaluate_semantic(qrels: &[Qrel], results: &[Returned], n_queries: usize) -> Semantic {
    let n = n_queries.min(results.len());
    if n == 0 {
        return Semantic::default();
    }
    let mut by_query: Vec<Grades> = vec![Grades::new(); n];
    for q in qrels.iter().filter(|q| q.query < n) {
        // The first of two judgements of one document stands.
        by_query[q.query].entry(q.doc).or_insert(q.grade);
    }
    let mut ndcg = 0.0;
    let mut rr = 0.0;
    for (r, grades) in results.iter().zip(&by_query) {
        ndcg += ndcg_at_k(grades, &r.ids, 10);
        rr += mrr(grades, &r.ids, 10);
    }
    Semantic {
        queries: n,
        judged: by_query.iter().filter(|g| !g.is_empty()).count(),
        ndcg_at_10: ndcg / n as f64,
        mrr_at_10: rr / n as f64,
    }
}

/// W12 point 3's guard: the sweep's condition and its ground truth's must be
/// the same one.
///
/// Both directions are wrong in the same way and for opposite reasons. An
/// unfiltered search judged against a restricted truth misses every neighbour
/// the filter removed; a filtered search judged against §4.3's unfiltered cache
/// misses every neighbour the filter kept out of the whole-collection top k.
/// Either produces a number shaped exactly like a recall, which is why this
/// refuses rather than warns -- nothing downstream can tell the difference.
///
/// A pure function so the refusals are tested without an engine, a corpus or
/// a tokio runtime.
pub fn validate_condition(
    asked: Option<&str>,
    truth: Option<&str>,
    quantized: bool,
) -> Result<(), String> {
    match (asked, truth) {
        (Some(a), Some(t)) if a != t => {
            return Err(format!(
                "this sweep filters on `{a}` and the ground truth is restricted to \
                 `{t}`: the two are different questions (W12 point 3)"
            ));
        }
        (Some(a), None) => {
            return Err(format!(
                "--filter-values asks for `{a}` but the ground truth is §4.3's \
                 *unfiltered* cache: the neighbours of a query among all points are \
                 not its neighbours among the points the filter keeps. Build one \
                 with `conformance filtered-truth`."
            ));
        }
        (None, Some(t)) => {
            return Err(format!(
                "the ground truth is restricted to `{t}` but this sweep sends no \
                 filter, so it would search the whole collection and be scored \
                 against a fraction of it. Pass --filter-values, or use an \
                 unfiltered ground truth."
            ));
        }
        _ => {}
    }
    if asked.is_some() && quantized {
        return Err(
            "a filtered sweep of a quantized collection is not implemented: \
                    the restricted truth is fp32, and what the rescore pool contains \
                    under a filter is a second question. Sweep the fp32 collection, \
                    or drop --filter-values."
                .into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sweep_and_its_truth_must_share_one_condition() {
        // W12 point 3. The pairs that are fine:
        assert!(validate_condition(None, None, false).is_ok());
        assert!(
            validate_condition(None, None, true).is_ok(),
            "quantized, unfiltered"
        );
        assert!(validate_condition(Some("a in {k0}"), Some("a in {k0}"), false).is_ok());

        // An unfiltered search against a restricted truth: every neighbour the
        // filter removed reads as a miss.
        let e = validate_condition(None, Some("a in {k0}"), false).unwrap_err();
        assert!(e.contains("sends no filter"), "{e}");

        // A filtered search against §4.3's cache: every neighbour the filter
        // kept out of the whole-collection top k reads as a miss.
        let e = validate_condition(Some("a in {k0}"), None, false).unwrap_err();
        assert!(e.contains("unfiltered"), "{e}");

        // Two different conditions is the same error as either half missing.
        let e = validate_condition(Some("a in {k0}"), Some("a in {k1}"), false).unwrap_err();
        assert!(e.contains("different questions"), "{e}");

        // And the combination that is merely unbuilt, refused rather than
        // guessed at.
        let e = validate_condition(Some("a in {k0}"), Some("a in {k0}"), true).unwrap_err();
        assert!(e.contains("quantized"), "{e}");
    }

    // `abs_eps(v)` is an absolute tolerance, which is what these tests mean
    // when they pass a bare number: they use synthetic scores around 1.0,
    // where absolute and relative coincide closely enough not to be the
    // subject.
    use crate::fixtures::{abs_eps, gt, ret};
    use crate::oracle::Metric;

    #[test]
    fn perfect_results_score_perfect_recall_and_zero_mrde() {
        let g = gt(Metric::Euclid, 1000, 3, vec![1, 2, 3], vec![0.1, 0.2, 0.3]);
        let r = vec![ret(&[1, 2, 3], &[0.1, 0.2, 0.3])];
        let out = evaluate(&g, &r, &abs_eps(1e-9), 3, None);
        assert_eq!(out.recall_at_1, 1.0);
        assert!(out.mean_relative_distance_error.abs() < 1e-12);
    }

    #[test]
    fn per_query_recall_is_what_evaluate_averages() {
        // Two queries at k = 10: one answered whole, one with half its
        // neighbours. The per-query values are 1.0 and 0.5, and `evaluate`
        // reports their mean.
        let ids: Vec<u32> = (0..20).collect();
        let scores: Vec<f64> = (0..20).map(|i| 0.1 + f64::from(i % 10) * 0.1).collect();
        let g = gt(Metric::Euclid, 1000, 10, ids, scores);
        let r = vec![
            Returned {
                ids: (0..10).collect(),
                scores: (0..10).map(|i| 0.1 + f64::from(i) * 0.1).collect(),
            },
            ret(
                &[10, 11, 12, 13, 14, 900, 901, 902, 903, 904],
                &[0.1, 0.2, 0.3, 0.4, 0.5, 9.0, 9.1, 9.2, 9.3, 9.4],
            ),
        ];
        let eps = abs_eps(1e-9);
        let each = recall_at_10_per_query(&g, &r, &eps, 10, None);
        assert_eq!(each, vec![1.0, 0.5]);
        assert_eq!(evaluate(&g, &r, &eps, 10, None).recall_at_10, 0.75);
        // Not measurable at a limit below 10: NaN, as `recall_one` says.
        assert!(recall_at_10_per_query(&g, &r, &eps, 5, None)[0].is_nan());
    }

    #[test]
    fn missing_every_neighbour_scores_zero_recall() {
        let g = gt(Metric::Euclid, 1000, 3, vec![1, 2, 3], vec![0.1, 0.2, 0.3]);
        let r = vec![ret(&[90, 91, 92], &[9.0, 9.1, 9.2])];
        let out = evaluate(&g, &r, &abs_eps(1e-9), 3, None);
        assert_eq!(out.recall_at_1, 0.0);
        // And MRDE is large, which is the signal §4.4 wants: "returned
        // something unrelated" rather than "missed by a hair".
        assert!(out.mean_relative_distance_error > 10.0);
    }

    #[test]
    fn mrde_distinguishes_a_near_miss_from_an_unrelated_result() {
        // §4.4's whole reason for reporting MRDE alongside recall: both of
        // these score recall@1 = 0, but they are not the same failure.
        let g = gt(Metric::Euclid, 1000, 1, vec![1], vec![1.0]);

        let near = vec![ret(&[99], &[1.001])];
        let far = vec![ret(&[99], &[50.0])];

        let a = evaluate(&g, &near, &abs_eps(1e-9), 1, None);
        let b = evaluate(&g, &far, &abs_eps(1e-9), 1, None);
        assert_eq!(a.recall_at_1, 0.0);
        assert_eq!(b.recall_at_1, 0.0);
        assert!(a.mean_relative_distance_error < 0.01);
        assert!(b.mean_relative_distance_error > 10.0);
    }

    #[test]
    fn boundary_ties_count_as_correct() {
        // §4.3's duplicate-vector rule, through the recall path.
        let g = gt(Metric::Euclid, 1000, 2, vec![1, 2], vec![0.5, 0.5]);
        // Point 7 is a duplicate of point 2: same distance, different id.
        let r = vec![ret(&[1, 7], &[0.5, 0.5])];
        let out = evaluate(&g, &r, &abs_eps(1e-6), 2, None);
        assert_eq!(out.recall_at_1, 1.0);
        let at = |r: &Returned, eps: f64| {
            let rule = RecallRule {
                gt: &g,
                eps: &abs_eps(eps),
                limit: 2,
                rescorer: None,
            };
            recall_one(&rule, 0, r, 2, &mut Tally::default())
        };
        // An exact tie is a hit by itself: strict id matching would have
        // scored point 7 a miss, and even ε = 0 does not.
        assert_eq!(at(&r[0], 0.0), 1.0);
        // A near tie is a hit only through ε: without it, point 7 is a miss.
        let near = ret(&[1, 7], &[0.5, 0.500_000_1]);
        assert_eq!(at(&near, 1e-6), 1.0);
        assert_eq!(at(&near, 0.0), 0.5);
    }

    #[test]
    fn wilson_interval_stays_inside_zero_one_near_the_edges() {
        // The reason for Wilson over the normal approximation: at recall near 1
        // the normal interval exceeds 1, exactly where the comparisons matter.
        let Ci95 { low: lo, high: hi } = wilson_interval(1000.0, 1000);
        assert!(lo > 0.99 && hi <= 1.0);
        let Ci95 { low: lo, high: hi } = wilson_interval(0.0, 1000);
        assert!(lo >= 0.0 && hi < 0.01);
        let Ci95 { low: lo, high: hi } = wilson_interval(500.0, 1000);
        assert!(lo < 0.5 && hi > 0.5);
    }

    #[test]
    fn ci_overlap_is_symmetric_and_ordered() {
        // The rule `recall_is_matched` rests on, tested as itself rather than
        // through two engines. Overlap is symmetric; a gap is a gap either way.
        let a = Ci95 {
            low: 0.90,
            high: 0.94,
        };
        let b = Ci95 {
            low: 0.93,
            high: 0.97,
        };
        let far = Ci95 {
            low: 0.60,
            high: 0.64,
        };
        assert!(a.overlaps(&b) && b.overlaps(&a));
        assert!(!a.overlaps(&far) && !far.overlaps(&a));
        // Touching at a single point counts: the bounds are inclusive.
        assert!(a.overlaps(&Ci95 {
            low: 0.94,
            high: 0.99
        }));
        // An unmeasured interval overlaps nothing, NaN comparing false
        // throughout. `recall_is_matched` also refuses on the NaN recall, so
        // this is the second of two guards rather than the only one.
        assert!(!Ci95::UNMEASURED.overlaps(&a));
        assert!(!a.overlaps(&Ci95::UNMEASURED));
    }

    #[test]
    fn wilson_interval_narrows_with_more_queries() {
        let Ci95 {
            low: lo_small,
            high: hi_small,
        } = wilson_interval(90.0, 100);
        let Ci95 {
            low: lo_big,
            high: hi_big,
        } = wilson_interval(9000.0, 10000);
        assert!((hi_big - lo_big) < (hi_small - lo_small));
    }

    #[test]
    fn matched_recall_requires_overlapping_intervals() {
        // §7.4: QPS is only comparable at equal recall.
        let a = Geometric {
            recall_at_10_ci95: Ci95 {
                low: 0.90,
                high: 0.94,
            },
            ..Default::default()
        };
        let b = Geometric {
            recall_at_10_ci95: Ci95 {
                low: 0.93,
                high: 0.97,
            },
            ..Default::default()
        };
        let c = Geometric {
            recall_at_10_ci95: Ci95 {
                low: 0.60,
                high: 0.64,
            },
            ..Default::default()
        };
        assert!(recall_is_matched(&a, &b));
        assert!(!recall_is_matched(&a, &c));
    }

    #[test]
    fn ndcg_rewards_putting_relevant_documents_first() {
        let grades = Grades::from([(5, 3), (6, 1)]);
        let best = ndcg_at_k(&grades, &[5, 6, 7], 10);
        let worse = ndcg_at_k(&grades, &[7, 6, 5], 10);
        assert!((best - 1.0).abs() < 1e-12);
        assert!(worse < best);
        assert!(worse > 0.0);
        // The formula, at ranks 2 and 3 against ranks 1 and 2.
        let want = (1.0 / 3f64.log2() + 7.0 / 2.0) / (7.0 + 1.0 / 3f64.log2());
        assert!((worse - want).abs() < 1e-12, "{worse} vs {want}");
    }

    #[test]
    fn ndcg_credits_a_repeated_document_once() {
        // Counted twice, the repeat would score 1 + 1/log2(3), above the ideal.
        assert_eq!(ndcg_at_k(&Grades::from([(5, 1)]), &[5, 5, 5], 10), 1.0);
    }

    #[test]
    fn ndcg_is_zero_with_nothing_relevant_returned_or_nothing_judged() {
        assert_eq!(ndcg_at_k(&Grades::from([(5, 3)]), &[1, 2, 3], 10), 0.0);
        // A query with no qrels, or none but grade 0, must not divide by zero.
        assert_eq!(ndcg_at_k(&Grades::new(), &[1, 2, 3], 10), 0.0);
        assert_eq!(ndcg_at_k(&Grades::from([(1, 0)]), &[1, 2, 3], 10), 0.0);
    }

    #[test]
    fn mrr_is_the_reciprocal_of_the_first_relevant_rank() {
        let grades = Grades::from([(9, 1), (1, 0)]);
        assert_eq!(mrr(&grades, &[1, 2, 9], 10), 1.0 / 3.0);
        assert_eq!(mrr(&grades, &[9], 10), 1.0);
        assert_eq!(mrr(&grades, &[1, 2, 3], 10), 0.0);
    }

    #[test]
    fn semantic_relevance_reads_each_query_under_its_own_judgements() {
        let qrel = |query, doc| Qrel {
            query,
            doc,
            grade: 1,
        };
        let page = |id| ret(&[id, 99], &[2.0, 1.0]);
        // Query 1's document is no answer to query 0, and nobody judged 2.
        let s = evaluate_semantic(&[qrel(1, 7), qrel(0, 5)], &[page(7), page(7), page(7)], 3);
        assert_eq!((s.queries, s.judged), (3, 2));
        assert!((s.ndcg_at_10 - 1.0 / 3.0).abs() < 1e-12, "{s:?}");
        assert!((s.mrr_at_10 - 1.0 / 3.0).abs() < 1e-12, "{s:?}");
        assert_eq!(evaluate_semantic(&[], &[], 3).queries, 0);
    }
}

#[cfg(test)]
mod recall_depth_tests {
    use super::*;
    use crate::fixtures::{abs_eps, gt, ret};
    use crate::oracle::{GroundTruth, Metric};

    /// Ground truth cached at k=100, queried at k=10: ids 0..100, in order,
    /// at increasing distance.
    fn gt100() -> GroundTruth {
        let scores = (0..100).map(f64::from).collect();
        gt(Metric::Euclid, 1000, 100, (0..100u32).collect(), scores)
    }

    /// A truth restricted to 2 points, for W12 point 4's denominator.
    fn gt_matching(n_matching: usize) -> GroundTruth {
        let mut gt = gt100();
        // The restricted scan pads past the matching set, exactly as
        // `oracle::compute_filtered` does.
        gt.ids = (0..n_matching as u32)
            .chain(std::iter::repeat_n(u32::MAX, 100 - n_matching))
            .collect();
        gt.scores = (0..n_matching)
            .map(|i| i as f64)
            .chain(std::iter::repeat_n(f64::NAN, 100 - n_matching))
            .collect();
        gt.condition = Some("a in {keyword_0}".to_string());
        gt.n_matching = Some(n_matching);
        gt
    }

    #[test]
    fn filtered_recall_never_credits_an_outsider_tied_at_the_cut() {
        for n in 1..=10 {
            let gt = gt_matching(n);
            let mut ids = gt.ids[..n].to_vec();
            let mut scores = gt.scores[..n].to_vec();
            ids.push(900);
            scores.push(scores[n - 1]);
            for i in 0..=n {
                ids.swap(i, n);
                let out = evaluate(&gt, &[ret(&ids, &scores)], &abs_eps(1e-9), 10, None);
                let expected = if i == n {
                    1.0
                } else {
                    (n - 1) as f64 / n as f64
                };
                assert_eq!(out.recall_at_10, expected);
                ids.swap(i, n);
            }
        }
    }

    #[test]
    fn a_filtered_truth_is_scored_against_min_k_and_the_matching_set() {
        // docs/workloads.md W12 point 4: an engine that returns all 2 points a
        // condition matched is exactly right. Against `k` that reads 0.2 and
        // the §7.4 frontier shows a regression the filter caused, not the
        // engine.
        let gt = gt_matching(2);
        let all_of_them = ret(&[0, 1], &[0.0, 1.0]);
        let out = evaluate(&gt, &[all_of_them], &abs_eps(1e-9), 10, None);
        assert_eq!(
            out.recall_at_10, 1.0,
            "2 of the 2 points that could match is recall 1, not 0.2"
        );

        // And a miss inside the matching set is still a miss: the denominator
        // moved, the scoring did not become lenient.
        let one_wrong = ret(&[0, 900], &[0.0, 900.0]);
        let out = evaluate(&gt, &[one_wrong], &abs_eps(1e-9), 10, None);
        assert_eq!(out.recall_at_10, 0.5);
    }

    #[test]
    fn a_full_page_under_a_narrow_filter_is_not_a_short_list() {
        // W12 point 4's ambiguity, in the counter that used to create it: with
        // `expected_len` capped only by the corpus, a condition matching 2
        // points made every query a "short list" -- reporting the filter's
        // selectivity as though the engine had answered badly.
        let gt = gt_matching(2);
        let full = ret(&[0, 1], &[0.0, 1.0]);
        let out = evaluate(&gt, &[full], &abs_eps(1e-9), 10, None);
        assert_eq!(out.short_lists, 0, "2 of the 2 that exist is a full page");
        assert_eq!(out.returned, 2);
        assert_eq!(out.asked, 2, "asked is what could have come back, not `k`");
        assert_eq!(out.n_matching, Some(2));

        // Genuinely short under the same condition: one of the two missing.
        let one = ret(&[0], &[0.0]);
        let out = evaluate(&gt, &[one], &abs_eps(1e-9), 10, None);
        assert_eq!(out.short_lists, 1);
        assert_eq!(out.returned, 1);
        assert_eq!(out.asked, 2);
    }

    #[test]
    fn a_point_outside_an_exhaustive_truth_invalidates_the_run() {
        // Two points match; the engine returns both and then eight that fail
        // the filter. Recall reads only the first two.
        let ids: Vec<u32> = (0..10).collect();
        let scores: Vec<f64> = (0..10).map(f64::from).collect();
        let page = ret(&ids, &scores);
        let e = abs_eps(1e-9);
        let out = evaluate(&gt_matching(2), std::slice::from_ref(&page), &e, 10, None);
        assert_eq!((out.recall_at_10, out.excess), (1.0, 8));
        assert!(out.invalid() && out.describe().contains("EXCESS=8"));
        // A dataset's own test says it by its NaN pad alone.
        let own = GroundTruth {
            n_matching: None,
            ..gt_matching(2)
        };
        assert_eq!(
            evaluate(&own, std::slice::from_ref(&page), &e, 10, None).excess,
            8
        );
        // A condition nothing matches has no recall to show it at all.
        let none = evaluate(&gt_matching(0), std::slice::from_ref(&page), &e, 10, None);
        assert!(none.recall_at_10.is_nan() && none.invalid());
        // A truth cut at `k` says nothing about the points past it.
        let deep = ret(&[0, 1, 500], &[0.0, 1.0, 500.0]);
        let cut = GroundTruth {
            n_matching: Some(700),
            ..gt_matching(100)
        };
        for gt in [gt100(), cut] {
            let out = evaluate(&gt, std::slice::from_ref(&deep), &e, 10, None);
            assert!(out.excess == 0 && !out.invalid());
        }
    }

    #[test]
    fn an_unfiltered_sweep_reports_no_matching_set() {
        // `None` rather than the corpus size: the field means "the condition
        // selected this many", and an unfiltered sweep had no condition.
        let ten = Returned {
            ids: (0..10u32).collect(),
            scores: (0..10).map(f64::from).collect(),
        };
        let out = evaluate(&gt100(), &[ten], &abs_eps(1e-9), 10, None);
        assert!(out.n_matching.is_none());
        assert_eq!(out.returned, 10);
        assert_eq!(out.asked, 10);
        assert_eq!(out.short_lists, 0);
    }

    #[test]
    fn an_unfiltered_truth_keeps_scoring_against_k() {
        // The same returned list against §4.3's unfiltered truth: 2 of 10
        // asked-for slots, which is the behaviour every published sift1m
        // recall was measured under and must not move.
        let two = ret(&[0, 1], &[0.0, 1.0]);
        let out = evaluate(&gt100(), &[two], &abs_eps(1e-9), 10, None);
        assert_eq!(out.recall_at_10, 0.2);
    }

    /// Zero queries used to evaluate to recall 0 with a CI of (0, 0), which
    /// overlaps itself: two empty runs were "matched" and T3 passed on
    /// nothing. Nothing measured is NaN throughout, and never matched.
    #[test]
    fn evaluating_no_queries_is_not_measured_and_never_matched() {
        let out = evaluate(&gt100(), &[], &abs_eps(1e-9), 10, None);
        assert_eq!(out.queries, 0);
        assert!(out.recall_at_10.is_nan());
        assert!(out.recall_at_10_ci95.low.is_nan() && out.recall_at_10_ci95.high.is_nan());
        assert!(!recall_is_matched(&out, &out));
    }

    /// An unmeasurable recall@10 has no interval either: `[0.0000,0.7935]`
    /// beside `recall@10=n/a` was Wilson on one imaginary trial.
    #[test]
    fn an_unmeasurable_recall_prints_no_interval() {
        let short = ret(&[0, 1, 2], &[0.0, 1.0, 2.0]);
        let out = evaluate(&gt100(), &[short], &abs_eps(1e-9), 3, None);
        assert!(out.recall_at_10.is_nan());
        assert!(out.recall_at_10_ci95.low.is_nan() && out.recall_at_10_ci95.high.is_nan());
        assert!(
            out.describe().contains("recall@10=n/a [n/a,n/a]"),
            "{}",
            out.describe()
        );
    }

    /// The bug that made every recall-vs-`ef` curve flat.
    ///
    /// Returning the true 91st to 100th neighbours as your top 10 is a recall@10
    /// of 0, not 1. Testing membership against the whole cached truth list
    /// scores it 1.0 because all ten are somewhere in the top 100.
    #[test]
    fn recall_at_10_uses_the_top_10_not_the_cached_k() {
        let gt = gt100();
        let returned = Returned {
            ids: (90..100u32).collect(),
            scores: (90..100).map(f64::from).collect(),
        };
        let out = evaluate(&gt, &[returned], &abs_eps(1e-9), 10, None);
        assert_eq!(
            out.recall_at_10, 0.0,
            "these are the 91st-100th, not the top 10"
        );
        assert_eq!(out.recall_at_1, 0.0);
    }

    #[test]
    fn a_genuinely_perfect_top_10_still_scores_one() {
        let gt = gt100();
        let returned = Returned {
            ids: (0..10u32).collect(),
            scores: (0..10).map(f64::from).collect(),
        };
        let out = evaluate(&gt, &[returned], &abs_eps(1e-9), 10, None);
        assert_eq!(out.recall_at_10, 1.0);
        assert_eq!(out.recall_at_1, 1.0);
    }

    #[test]
    fn half_right_scores_half() {
        let gt = gt100();
        let mut ids: Vec<u32> = (0..5).collect();
        ids.extend(80..85);
        let scores: Vec<f64> = ids.iter().map(|&i| f64::from(i)).collect();
        let out = evaluate(&gt, &[Returned { ids, scores }], &abs_eps(1e-9), 10, None);
        assert_eq!(out.recall_at_10, 0.5);
    }

    /// §8.6's tie clause must key off the k-th score of the *prefix*, so a
    /// vector exactly as far as the 10th true neighbour counts at k=10, but a
    /// vector as far as the 100th does not.
    #[test]
    fn the_tie_clause_uses_the_kth_score_of_the_prefix() {
        let gt = gt100();
        // id 500 is not in the truth at all, but sits exactly at the 10th
        // neighbour's distance (9.0).
        assert_eq!(gt.judge_at(0, 10, 500, 9.0, None, 1e-9), Judgement::Correct);
        // At the 100th neighbour's distance (99.0) it is not a top-10 answer.
        assert_eq!(gt.judge_at(0, 10, 500, 99.0, None, 1e-9), Judgement::Miss);
        // But it is a legitimate top-100 answer.
        assert_eq!(
            gt.judge_at(0, 100, 500, 99.0, None, 1e-9),
            Judgement::Correct
        );
    }

    /// The engine, not the request, came up short: every empty slot is a miss.
    #[test]
    fn an_engine_returning_fewer_than_k_is_scored_not_excused() {
        let gt = gt100();
        // Asked for 10, returned 5, all correct.
        let returned = Returned {
            ids: (0..5u32).collect(),
            scores: (0..5).map(f64::from).collect(),
        };
        let out = evaluate(&gt, &[returned], &abs_eps(1e-9), 10, None);
        assert_eq!(
            out.recall_at_10, 0.5,
            "5 of 10 slots filled correctly is 0.5, not n/a"
        );
        assert_eq!(out.short_lists, 1);
        // recall@100 stays n/a: the *request* was for 10.
        assert!(out.recall_at_100.is_nan());

        // Returned nothing at all: recall 0 and MRDE has nothing to average,
        // which is reported as such rather than as a perfect 0.0.
        let empty = ret(&[], &[]);
        let out = evaluate(&gt, &[empty], &abs_eps(1e-9), 10, None);
        assert_eq!(out.recall_at_10, 0.0);
        assert_eq!(out.recall_at_1, 0.0);
        assert!(
            out.mean_relative_distance_error.is_nan(),
            "got {}",
            out.mean_relative_distance_error
        );
        assert_eq!(out.short_lists, 1);
        assert!(out.describe().contains("short_lists=1"));
    }

    #[test]
    fn unknown_ids_outside_the_recall_prefix_still_block_comparisons() {
        let mut ids: Vec<u32> = (0..10).collect();
        ids.push(1000);
        let scores: Vec<f64> = (0..11).map(f64::from).collect();
        let g = evaluate(&gt100(), &[ret(&ids, &scores)], &abs_eps(1e-9), 11, None);
        assert_eq!(g.recall_at_10, 1.0);
        assert_eq!(g.unknown_ids, 1);
        assert!(!recall_is_matched(&g, &g));
    }

    #[test]
    fn malformed_results_cannot_match_themselves() {
        for r in [
            ret(&[0], &[f64::NAN]),
            ret(&[0], &[]),
            ret(&[0, 0], &[0., 0.]),
        ] {
            let g = evaluate(&gt100(), &[r], &abs_eps(1e-9), 10, None);
            assert!(!recall_is_matched(&g, &g));
        }
    }
    #[test]
    fn a_duplicated_id_counts_once() {
        let gt = gt100();
        // The true nearest, repeated ten times.
        let returned = ret(&[0; 10], &[0.0; 10]);
        let out = evaluate(&gt, &[returned], &abs_eps(1e-9), 10, None);
        assert_eq!(out.recall_at_10, 0.1, "one neighbour found, not ten");
        assert_eq!(out.recall_at_1, 1.0);
    }

    #[test]
    fn a_flattering_score_on_a_wrong_id_is_a_miss_and_a_reported_violation() {
        let gt = gt100();
        // id 500 is not a neighbour. First the engine reports it exactly at
        // the 10th true distance (9.0): a claimed boundary tie.
        let mut ids: Vec<u32> = (0..9).collect();
        ids.push(500);
        let mut scores: Vec<f64> = (0..9).map(f64::from).collect();
        scores.push(9.0);
        let claimed_tie = Returned {
            ids: ids.clone(),
            scores,
        };
        // Without base vectors the tie clause must take the engine's word for
        // a claimed tie: correct.
        let out = evaluate(
            &gt,
            std::slice::from_ref(&claimed_tie),
            &abs_eps(1e-9),
            10,
            None,
        );
        assert_eq!(out.recall_at_10, 1.0);
        assert_eq!(out.impossible_scores, 0);

        // But a claim that *beats* the truth is impossible and is a miss.
        let mut scores: Vec<f64> = (0..9).map(f64::from).collect();
        scores.push(0.5);
        let claimed_better = Returned { ids, scores };
        let out = evaluate(&gt, &[claimed_better], &abs_eps(1e-9), 10, None);
        assert_eq!(out.recall_at_10, 0.9);
        assert_eq!(out.impossible_scores, 1);
        assert!(out.describe().contains("IMPOSSIBLE_SCORES=1"));

        // With the base vectors, the claimed tie is checked against the
        // oracle's own score for id 500. Build a base where rows 0..100 sit at
        // distance i and row 500 sits at 50: the tie claim is false.
        let dim = 1;
        let mut base = vec![0.0f32; 501];
        for (i, v) in base.iter_mut().enumerate().take(100) {
            *v = i as f32;
        }
        base[500] = 50.0;
        let q = [0.0f32];
        let r = Rescorer::new(Metric::Euclid, &base, 501, &q, 1, dim);
        let out = evaluate(&gt, &[claimed_tie], &abs_eps(1e-9), 10, Some(&r));
        assert_eq!(
            out.recall_at_10, 0.9,
            "the oracle says id 500 is at 50, not 9: no tie"
        );
    }
}
