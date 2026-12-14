//! §8.1's claims and §8.5's tiers: what a row can license, and each
//! tier's verdict.

use super::*;

/// §8.1's three claims, of decreasing strength.
///
/// > "Three distinct claims, of decreasing strength. Conflating them is the
/// > standard way this kind of comparison goes wrong."
#[derive(Copy, Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Claim {
    /// §8.1: "**No.** ... This is not a defect in either engine."
    BitExact,
    /// §8.1: "**Yes, and this is the load-bearing claim.**"
    ValueWithinEpsilon,
    /// §8.1: "**Yes, as distributions.**"
    StatisticalEquivalence,
}

impl Claim {
    /// Is this claim achievable at all? §8.1 answers for each.
    pub fn achievable(self, scope: Scope) -> bool {
        match (self, scope) {
            // "Anything promising ID-level equality for HNSW results is
            // promising something false. The spec does not."
            (Claim::BitExact, _) => false,
            (Claim::ValueWithinEpsilon, Scope::ExactSearch) => true,
            (Claim::ValueWithinEpsilon, Scope::AnnSearch) => false,
            (Claim::StatisticalEquivalence, _) => true,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Scope {
    ExactSearch,
    AnnSearch,
}

#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Tier {
    T0Wire,
    T1ExactValue,
    /// §8.6's oracle-free invariants, recorded as a tier so they enter the
    /// row and its hash.
    ///
    /// They were run and printed and then dropped: `tiers` never saw them, so
    /// a strawmann that violated offset consistency or self-retrieval still
    /// produced a green row with the same hash as one that did not. §8.9 runs
    /// "metamorphic + T0 + T1" per commit as one gate. Ordered after T1 so
    /// the arithmetic verdict stands on its own, and before T2 so a violated
    /// invariant stops tier progression and with it any comparative claim.
    /// `passed` is strawmann's side only: a property Qdrant fails is a finding
    /// (§8.6), reported in the detail, not a defect in the row under test.
    Metamorphic,
    T2RankTies,
    T3AnnStatistical,
    T4QuantFidelity,
}

/// `--max-tier`: §8.5's tiers are cumulative, and this is the highest to
/// attempt. A closed set, so an unknown name is refused by the parser; it was
/// a string compared at each gate, then a bare rank.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum)]
pub enum MaxTier {
    #[value(name = "T0")]
    T0,
    #[value(name = "T1")]
    T1,
    #[value(name = "T2")]
    T2,
    #[value(name = "T3")]
    T3,
    #[value(name = "T4")]
    T4,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::T0Wire => "T0 wire conformance",
            Tier::T1ExactValue => "T1 exact-search value equality",
            Tier::Metamorphic => "§8.6 metamorphic properties",
            Tier::T2RankTies => "T2 rank agreement under ties",
            Tier::T3AnnStatistical => "T3 ANN statistical equivalence",
            Tier::T4QuantFidelity => "T4 quantization fidelity",
        }
    }

    /// A reached tier as the report and `conformance.json` spell it, `none`
    /// when nothing was reached. The console printed `Some(T4QuantFidelity)`.
    pub fn reached_label(reached: Option<Tier>) -> &'static str {
        reached.map_or("none", Tier::as_str)
    }
}

/// §8.1's claims, stated before any tier runs.
///
/// The enum and its `achievable()` existed as executable documentation that
/// nothing executed. Printing it is what makes it documentation an outside
/// reader sees: the differ's output is read by someone deciding whether to
/// believe a comparison, and "bit-exact identity is not claimed" belongs at the
/// top of that output rather than in a spec they have not read.
pub fn claims_banner() -> String {
    let mut s = String::from("§8.1 claims under test:\n");
    for (claim, scope, tier) in [
        (Claim::BitExact, Scope::ExactSearch, "not tested"),
        (Claim::ValueWithinEpsilon, Scope::ExactSearch, "T1"),
        (Claim::ValueWithinEpsilon, Scope::AnnSearch, "not tested"),
        (Claim::StatisticalEquivalence, Scope::AnnSearch, "T3"),
    ] {
        s.push_str(&format!(
            "  {:<22} over {:<12} {:<13} {}\n",
            format!("{claim:?}"),
            format!("{scope:?}"),
            if claim.achievable(scope) {
                "achievable"
            } else {
                "NOT achievable"
            },
            tier,
        ));
    }
    s.push_str("  (bit-exact ID equality for HNSW is not achievable and is not claimed;\n");
    s.push_str("   §8.1: \"anything promising ID-level equality is promising something false\")");
    s
}

/// A tier's outcome.
///
/// §8.4's reporting rule: "conformance reports the **distribution** of
/// `|Δscore|` — max, p99.9, p99, mean — not a pass/fail bit." So `passed` never
/// travels alone.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TierResult {
    pub tier: Tier,
    pub passed: bool,
    pub detail: String,
    pub distribution: Option<Distribution>,
    /// A finding about the *other* engine rather than a tier of the row under
    /// test: Qdrant's T4 fidelity, pushed beside strawmann's. Recorded in the
    /// row and printed, but `tier_reached` does not stop on it — the rule
    /// `Tier::Metamorphic` already states for its properties, applied to the
    /// one other place a Qdrant verdict enters the row.
    pub advisory: bool,
}
