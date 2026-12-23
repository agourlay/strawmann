//! §8.5 T4: quantization fidelity.

use super::*;

/// T4 of a collection its engine does not report as `want`: `None` when it
/// does. An engine that ignores the quantization config answers both passes
/// from fp32, where every delta is 0 and τ is 1, and passed.
pub fn unquantized(encoding: &str, want: &str, got: Option<&str>) -> Option<TierResult> {
    (got != Some(want)).then(|| TierResult {
        advisory: false,
        tier: Tier::T4QuantFidelity,
        passed: false,
        detail: format!(
            "{encoding}: the collection reads back quantization `{}`, not `{want}`: nothing to judge",
            got.unwrap_or("none")
        ),
        distribution: None,
    })
}

/// §8.5 T4: "Per encoding: the distribution of `|quantized_score − fp32_score|`,
/// rank correlation against the fp64 oracle, and recall at matched
/// oversampling. This is the tier that catches the most seductive way to fake a
/// win: a cheaper quantizer that is faster because it is less accurate.
/// Comparing at equal recall (§7.4) already guards against it; T4 makes the
/// mechanism visible instead of merely controlling for it."
///
/// `dominance` is §8.6's quantization-dominance property measured on the same
/// collection (recall non-decreasing in oversampling with `rescore = true`),
/// which is the "recall at matched oversampling" clause of the tier. `passed`
/// is that property together with the rank-correlation floor below; it was
/// hard-wired `true` on the grounds that T4 "characterises rather than gates",
/// which left the tier that exists to catch a lossy quantizer unable to
/// report one.
pub fn quantization_fidelity(
    quantized: &[Returned],
    fp32: &[Returned],
    gt: &GroundTruth,
    encoding: &str,
    dominance: &crate::metamorphic::PropertyResult,
) -> TierResult {
    let invalid = |reason: &str| TierResult {
        advisory: false,
        tier: Tier::T4QuantFidelity,
        passed: false,
        detail: format!("{encoding}: {reason}"),
        distribution: None,
    };
    if quantized.len() != fp32.len() || quantized.len() != gt.n_queries {
        return invalid("query counts differ between quantized, fp32 and truth");
    }
    for result in quantized.iter().chain(fp32) {
        if result.ids.len() != result.scores.len() || result.scores.iter().any(|s| !s.is_finite()) {
            return invalid("malformed list or non-finite score");
        }
        let mut ids = std::collections::HashSet::new();
        if result.ids.iter().any(|id| !ids.insert(id)) {
            return invalid("duplicate point id");
        }
    }
    let mut deltas = Vec::new();
    let mut mags = Vec::new();
    // Matched by id, not by position: the two lists are two ANN candidate
    // sets, and position `i` of one need not hold the point at position `i`
    // of the other. Ids only one list holds carry no score delta; they are
    // counted and reported beside the distribution instead.
    let mut uncommon = 0usize;
    let mut slots = 0usize;
    let n = quantized.len();
    for qi in 0..n {
        let a = &quantized[qi];
        let b = &fp32[qi];
        slots += a.ids.len() + b.ids.len();
        for (i, id) in a.ids.iter().enumerate() {
            match b.ids.iter().position(|x| x == id) {
                Some(j) => {
                    deltas.push((a.scores[i] - b.scores[j]).abs());
                    mags.push(b.scores[j].abs());
                }
                None => uncommon += 1,
            }
        }
        uncommon += b.ids.iter().filter(|id| !a.ids.contains(id)).count();
    }
    let dist = Distribution::from_samples(deltas, &mags);

    // A query with fewer than two ids in common with the oracle carries no
    // rank evidence (at `--limit 1`, none can): excluded from the average
    // and counted. No query with evidence at all is a failure, not a pass.
    let mut tau_sum = 0.0f64;
    let mut tau_n = 0usize;
    for (qi, q) in quantized.iter().enumerate() {
        if let Some(t) = kendall_tau(&q.ids, gt.neighbours(qi)) {
            tau_sum += t;
            tau_n += 1;
        }
    }
    let tau_excluded = n - tau_n;
    let tau = if tau_n > 0 {
        tau_sum / tau_n as f64
    } else {
        f64::NAN
    };

    let mut problems: Vec<String> = Vec::new();
    if n == 0 {
        problems.push("no queries scored".into());
    }
    if tau_n == 0 {
        problems.push(format!(
            "no evidence of rank agreement: none of the {n} queries has two or more ids in common with the fp64 oracle"
        ));
    } else if tau.is_nan() || tau < T4_MIN_KENDALL_TAU {
        // The NaN arm is spelled out rather than left to `!(tau >= floor)`: a
        // NaN τ must fail the gate, and a bare `<` would pass it.
        problems.push(format!(
            "Kendall τ vs fp64 oracle {tau:.4} is below the {T4_MIN_KENDALL_TAU} floor: the encoding is reordering neighbours, not merely perturbing scores"
        ));
    }
    // τ is judged over the ids a list shares with the oracle, so two right
    // points in order among eight wrong ones scored τ = 1: the share of ids
    // the two lists hold in common is gated beside it.
    let common = if slots > 0 {
        1.0 - uncommon as f64 / slots as f64
    } else {
        f64::NAN
    };
    if slots > 0 && common < T4_MIN_COMMON_FRACTION {
        problems.push(format!(
            "{common:.2} of the ids are common to the quantized and fp32 lists, below the {T4_MIN_COMMON_FRACTION} floor"
        ));
    }
    if !dominance.held {
        problems.push(format!(
            "quantization_dominance violated: {}",
            dominance.detail
        ));
    }

    TierResult {
        advisory: false,
        tier: Tier::T4QuantFidelity,
        passed: problems.is_empty(),
        detail: format!(
            "{encoding}: |Δscore| over common ids {} ({uncommon} ids not common to both lists) | Kendall τ vs fp64 oracle = {tau:.4} over {tau_n} queries ({tau_excluded} with <2 common ids excluded) | quantization_dominance {}{}",
            dist.describe(),
            if dominance.held { "holds" } else { "VIOLATED" },
            if problems.is_empty() {
                String::new()
            } else {
                format!(" | {}", problems.join("; "))
            }
        ),
        distribution: Some(dist),
    }
}

/// The rank-correlation floor for T4.
///
/// A quantizer's job is to preserve *ordering* while spending fewer bits on
/// the score; τ against the fp64 oracle measures exactly that. The floor is
/// deliberately loose (SQ8 at bfb's 0.99 quantile lands far above it, and the
/// number to *read* is the τ in the detail, per §8.4's reporting rule), but an
/// encoding whose returned order agrees with the truth no better than this is
/// not lossy, it is wrong.
pub const T4_MIN_KENDALL_TAU: f64 = 0.5;

/// The floor on the share of ids the quantized and fp32 lists hold in common,
/// as loose as the τ floor and for the same reason: SQ8 lands far above it,
/// and an encoding that returns mostly other points than fp32 is not lossy,
/// it is searching something else.
pub const T4_MIN_COMMON_FRACTION: f64 = 0.5;
