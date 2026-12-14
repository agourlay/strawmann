//! §8.5 T1: exact-search value equality, adjudicated by the fp64 oracle.

use super::*;

/// §8.5 T1: "`params.exact = true`, fp32, every metric, every dimension in the
/// matrix. Element-wise comparison of returned `(id, score)` pairs against
/// Qdrant and against the fp64 oracle. **This is the tier that licenses the
/// performance claim.**"
///
/// `limit` is what every query asked for. Each list must hold exactly
/// `min(limit, n_base)` entries: a run that compared zero queries, or lists
/// the engines had silently truncated, used to pass with an empty
/// distribution — nothing was over tolerance because nothing was measured.
pub fn compare_exact(
    ours: &[Returned],
    theirs: &[Returned],
    oracle_gt: &GroundTruth,
    eps: &Epsilon,
    limit: usize,
    rescorer: Option<&Rescorer>,
) -> TierResult {
    let mut deltas: Vec<f64> = Vec::new();
    let mut magnitudes: Vec<f64> = Vec::new();
    let mut problems: Vec<String> = Vec::new();
    // Structural divergence — differing result counts, differing ids — is
    // tracked separately from value divergence, because only the latter can be
    // excused by being closer to the oracle. Returning a different *number* of
    // results, or different *points*, than Qdrant is a compatibility defect no
    // amount of numerical accuracy fixes, and folding the two together let a
    // count mismatch pass.
    let mut structural: Vec<String> = Vec::new();
    // Every violation is counted even though only the first 8 are quoted.
    // Without this the report cannot distinguish nine bad scores from nine
    // million: both print eight examples and a distribution.
    let mut violations = 0usize;
    let mut id_violations = 0usize;

    let n = ours.len().min(theirs.len());
    // Nothing compared is not a pass. An empty query set, or an engine that
    // answered nothing, produced an empty distribution and `problems.is_empty()`
    // — a green T1 licensing a performance claim on zero evidence.
    if n == 0 {
        structural.push(format!(
            "no queries compared (ours answered {}, theirs {})",
            ours.len(),
            theirs.len()
        ));
        problems.push("no queries compared".into());
    }
    // A differing number of *queries* answered is structural, and was silently
    // truncated: `min` compared the overlap and dropped the rest with nothing
    // said. An engine that answered 50 of 100 queries would be compared on its
    // 50 and pass.
    if ours.len() != theirs.len() {
        structural.push(format!(
            "answered {} vs {} queries; compared the first {n}",
            ours.len(),
            theirs.len()
        ));
        problems.push(format!(
            "answered {} vs {} queries",
            ours.len(),
            theirs.len()
        ));
    }
    // And both must have answered the whole ground-truth query set: the row
    // claims conformance over that set, not over whatever subset came back.
    if ours.len() != oracle_gt.n_queries || theirs.len() != oracle_gt.n_queries {
        structural.push(format!(
            "ground truth covers {} queries; ours answered {}, theirs {}",
            oracle_gt.n_queries,
            ours.len(),
            theirs.len()
        ));
        problems.push(format!(
            "ground truth covers {} queries; ours answered {}, theirs {}",
            oracle_gt.n_queries,
            ours.len(),
            theirs.len()
        ));
    }
    // Every list must be exactly as long as was asked for, or as long as the
    // collection allows. Shorter lists compared equal position-by-position
    // and passed; two engines each returning nothing agree perfectly.
    let expected_len = limit.min(oracle_gt.n_base);
    let mut short_lists = 0usize;
    for qi in 0..n {
        let a = &ours[qi];
        let b = &theirs[qi];
        if a.ids.len() != expected_len || b.ids.len() != expected_len {
            short_lists += 1;
            if short_lists <= 3 {
                let msg = format!(
                    "query {qi}: expected {expected_len} results (limit {limit}, n_base {}), got ours {} theirs {}",
                    oracle_gt.n_base,
                    a.ids.len(),
                    b.ids.len()
                );
                structural.push(msg.clone());
                problems.push(msg);
            }
        }
        if a.ids.len() != b.ids.len() {
            structural.push(format!(
                "query {qi}: {} vs {} results",
                a.ids.len(),
                b.ids.len()
            ));
            problems.push(format!(
                "query {qi}: {} vs {} results",
                a.ids.len(),
                b.ids.len()
            ));
            continue;
        }
        // The *points* first: §8.3's "never excused" clause.
        if let Err(why) = ids_agree_up_to_ties(a, b, eps) {
            id_violations += 1;
            if id_violations <= 3 {
                structural.push(format!("query {qi}: {why}"));
                problems.push(format!("query {qi}: {why}"));
            }
        }
        for i in 0..a.ids.len() {
            let d = (a.scores[i] - b.scores[i]).abs();
            deltas.push(d);
            magnitudes.push(b.scores[i].abs().max(a.scores[i].abs()));
            if !eps.holds(d, b.scores[i]) {
                violations += 1;
                if problems.len() < 8 {
                    // The *allowed* value at this magnitude, and the overshoot
                    // as a multiple. Printing the bare `eps.value` beside an
                    // absolute delta compared a distance against a ratio and
                    // read as a 7000x violation where the real one was 24x.
                    problems.push(format!(
                        "query {qi} pos {i}: |Δ|={d:.3e} exceeds the {:.3e} allowed at |score|={:.3e} ({:.1}x over) \
(ours {} @ {:.9}, theirs {} @ {:.9})",
                        eps.absolute_at(b.scores[i]),
                        b.scores[i].abs(),
                        eps.overshoot(d, b.scores[i]),
                        a.ids[i], a.scores[i], b.ids[i], b.scores[i]
                    ));
                }
            }
        }
    }
    if short_lists > 3 {
        structural.push(format!(
            "{short_lists} queries returned other than {expected_len} results"
        ));
    }
    if id_violations > 3 {
        structural.push(format!(
            "{id_violations} queries with id disagreements (first 3 shown)"
        ));
    }

    // §8.2: "if strawmann and Qdrant disagree beyond ε, compare both to the
    // fp64 oracle." Doing it unconditionally means the arbiter's verdict is
    // always in the report, not only when something went wrong.
    let (ours_oracle, theirs_oracle) = (
        delta_vs_oracle(ours, oracle_gt, eps, rescorer),
        delta_vs_oracle(theirs, oracle_gt, eps, rescorer),
    );
    let (ours_vs_oracle, theirs_vs_oracle) = (ours_oracle.max_abs, theirs_oracle.max_abs);
    // Our ids disagreeing with the *oracle* is a defect in us, whatever Qdrant
    // did. Qdrant's ids disagreeing with the oracle is a finding, reported but
    // not ours to fail on.
    if ours_oracle.id_violations > 0 {
        let msg = format!(
            "{} of our results hold ids the fp64 oracle does not (first: {})",
            ours_oracle.id_violations,
            ours_oracle.first_id_violation.as_deref().unwrap_or("?")
        );
        structural.push(msg.clone());
        problems.push(msg);
    }
    let theirs_ids = if theirs_oracle.id_violations > 0 {
        format!(
            " (Qdrant: {} results hold ids the oracle does not, a finding, first: {})",
            theirs_oracle.id_violations,
            theirs_oracle.first_id_violation.as_deref().unwrap_or("?")
        )
    } else {
        String::new()
    };

    let dist = Distribution::from_samples(deltas, &magnitudes);
    let counted = if violations > 8 {
        format!(" ({violations} scores over tolerance, first 8 shown)")
    } else {
        String::new()
    };
    let verdict = if problems.is_empty() {
        format!(
            "{} | ids agree up to ε-ties | vs fp64 oracle: ours max {:.3e}, Qdrant max {:.3e}{theirs_ids}",
            dist.describe(),
            ours_vs_oracle,
            theirs_vs_oracle
        )
    } else {
        format!(
            "{} | {}{counted} | vs fp64 oracle: ours max {:.3e}, Qdrant max {:.3e}{theirs_ids}: {}",
            dist.describe(),
            problems.join("; "),
            ours_vs_oracle,
            theirs_vs_oracle,
            if ours_vs_oracle > theirs_vs_oracle {
                "the oracle says WE are further off"
            } else {
                "the oracle says QDRANT is further off"
            }
        )
    };

    // The tier is graded against **truth**, not against Qdrant.
    //
    // T1 originally failed whenever the two engines disagreed by more than ε,
    // which silently makes Qdrant the definition of correct. At d=1536 cosine
    // that inverted the verdict: the engines differ by 1.967e-6 against a
    // calibrated ε of 9.537e-7, and the fp64 oracle shows strawmann is 1.501e-7
    // from the true value while Qdrant is 1.358e-6 — nine times further. Under
    // the old rule strawmann *failed a conformance tier for being more
    // accurate*, and the only way to pass would have been to reproduce Qdrant's
    // rounding error deliberately.
    //
    // §8.1 already concedes bit-exactness is unachievable, so equality with
    // Qdrant was never the real requirement; being right was. The rule is
    // therefore:
    //
    //   * agree within ε  -> pass, nothing to arbitrate;
    //   * disagree, but we are within ε of the fp64 oracle -> pass, and record
    //     that Qdrant is the one that drifted;
    //   * disagree and we are further from the oracle than Qdrant -> fail. That
    //     is a real defect and the tier still catches it.
    //
    // A divergence in *ids* is never excused this way: `structural` holds the
    // count mismatches and the id disagreements, and any entry there fails
    // the tier outright.
    // Judged with `OracleDelta::accurate`, which scales by each score's own
    // magnitude. This was `eps.holds(ours_vs_oracle, 1.0)`, which fed a
    // magnitude of 1.0 to a *relative* ε and so demanded an absolute deviation
    // below a dimensionless ratio. For Euclid, Dot and Manhattan — three of the
    // four metrics, including SIFT1M's — that is a bound below one fp32 ulp,
    // so the branch below could never be taken and this whole adjudication was
    // dead code on the metrics that matter. The comment above described a fix
    // that only ever applied to cosine.
    let we_are_accurate = ours_oracle.accurate();
    let we_are_better = ours_vs_oracle <= theirs_vs_oracle;
    let value_ok =
        structural.is_empty() && (problems.is_empty() || (we_are_accurate && we_are_better));

    let detail = if problems.is_empty() {
        verdict
    } else if value_ok && structural.is_empty() {
        format!(
            "{verdict} | ACCEPTED: we are within ε of the fp64 oracle (max deviation {:.3e}, \
at most {:.3} of what ε permits at that score); Qdrant is the engine that drifted, and \
§8.3 does not require reproducing its error",
            ours_vs_oracle, ours_oracle.max_overshoot
        )
    } else {
        verdict
    };

    TierResult {
        advisory: false,
        tier: Tier::T1ExactValue,
        passed: value_ok,
        detail,
        distribution: Some(dist),
    }
}

/// How far a result set is from the fp64 oracle, both ways it can be read.
///
/// `max_abs` is the largest absolute deviation, which is what a reader wants to
/// see. `max_overshoot` is the largest deviation *as a multiple of what ε
/// permits at that score's own magnitude*, which is what a judgement must use:
/// a relative ε says nothing until it is applied to a magnitude.
///
/// `id_violations` counts positions whose *point* the oracle disagrees with,
/// under the same up-to-ε-ties rule `ids_agree_up_to_ties` applies between the
/// engines. The oracle's list is cut at `k`, so a returned id the oracle does
/// not list is excused only if its score ties the cut (§4.3's boundary rule).
#[derive(Clone, Debug, Default)]
struct OracleDelta {
    max_abs: f64,
    max_overshoot: f64,
    id_violations: usize,
    first_id_violation: Option<String>,
}

impl OracleDelta {
    /// Within tolerance everywhere.
    fn accurate(&self) -> bool {
        self.max_overshoot <= 1.0
    }

    fn id_violation(&mut self, msg: String) {
        self.id_violations += 1;
        if self.first_id_violation.is_none() {
            self.first_id_violation = Some(msg);
        }
    }
}

/// With a `rescorer`, an id the oracle does not list is excused at the cut on
/// its fp64 score from the base vectors, not on the score the engine reported
/// for it: an engine that returns a wrong point with the boundary's score is
/// otherwise excused by its own word.
fn delta_vs_oracle(
    results: &[Returned],
    gt: &GroundTruth,
    eps: &Epsilon,
    rescorer: Option<&Rescorer>,
) -> OracleDelta {
    let mut out = OracleDelta::default();
    for (qi, r) in results.iter().enumerate().take(gt.n_queries) {
        let truth = gt.scores_for(qi);
        let truth_ids = gt.neighbours(qi);
        for (i, &s) in r.scores.iter().enumerate() {
            if i >= truth.len() || !truth[i].is_finite() {
                continue;
            }
            let d = (s - truth[i]).abs();
            out.max_abs = out.max_abs.max(d);
            // Scaled by the *truth*, not by the returned score: the oracle is
            // the reference, so it sets the magnitude the tolerance is read at.
            out.max_overshoot = out.max_overshoot.max(eps.overshoot(d, truth[i]));
        }

        // The ids. Compared over the depth both lists cover; a base set
        // smaller than k pads the truth with NaN (see `compute`), and those
        // positions carry no verdict.
        let depth = r.ids.len().min(gt.k);
        let depth = (0..depth).take_while(|&i| truth[i].is_finite()).count();
        if depth == 0 {
            continue;
        }
        // Same rule as `ids_agree_up_to_ties`, judged on each list's own
        // scores: an id at rank `i` here and rank `j` in the truth moved only
        // within a tie. The truth is cut at `depth`, so a returned id the
        // oracle does not list is legitimate only if it sits on *both* cuts,
        // exactly as `excused_at_cut` demands between the engines: within ε
        // of the returned list's own last score **and** within ε of the
        // truth's boundary (§4.3's boundary rule: which of two equidistant
        // points makes the list is arbitrary). The last returned id trivially
        // ties its own cut, so the one-sided form excused any id at rank k
        // whatever its score — and both engines returning the same wrong last
        // point then passed T1, because the score deviation is only consulted
        // when the engines disagree.
        let boundary = truth[depth - 1];
        let own_cut = r.scores[depth - 1];
        let tied_truth =
            |i: usize, j: usize| i == j || eps.holds((truth[i] - truth[j]).abs(), truth[i]);
        let tied_ret = |i: usize, j: usize| {
            i == j || eps.holds((r.scores[i] - r.scores[j]).abs(), r.scores[i])
        };
        for i in 0..depth {
            let (id, s) = (r.ids[i], r.scores[i]);
            let ok = match truth_ids.iter().position(|&tid| tid == id) {
                Some(j) if truth[j].is_finite() => {
                    tied_truth(i, j) || (j < r.scores.len() && tied_ret(i, j))
                }
                _ => {
                    let judged = match rescorer {
                        Some(rs) => rs.score(qi, id),
                        None => Some(s),
                    };
                    judged.is_some_and(|t| eps.holds((t - boundary).abs(), boundary))
                        && tied_ret(i, depth - 1)
                }
            };
            if !ok {
                out.id_violation(format!(
                    "query {qi} pos {i}: id {id} @ {s:.9} is not an oracle neighbour at that rank \
(oracle has {} @ {:.9} there)",
                    truth_ids[i], truth[i]
                ));
            }
        }
        // And every oracle neighbour inside the cut must have been returned,
        // unless it sits on the cut and lost the coin toss: it ties the
        // truth's own boundary and the returned list's cut ties it too. The
        // k-th truth neighbour trivially ties its own boundary, so without the
        // second clause the last oracle neighbour could go missing unnoticed.
        for j in 0..depth {
            let tid = truth_ids[j];
            let excused =
                tied_truth(j, depth - 1) && eps.holds((truth[j] - own_cut).abs(), own_cut);
            if !r.ids.contains(&tid) && !excused {
                out.id_violation(format!(
                    "query {qi}: oracle neighbour {tid} @ {:.9} (rank {j}) was not returned",
                    truth[j]
                ));
            }
        }
    }
    out
}
