//! The conformance row: what a run reached, what it licenses, and the hash
//! a perf row must carry.

use super::*;

/// §8: "the results sink rejects a perf row whose conformance hash doesn't
/// match a passing run."
#[derive(Clone, Debug)]
pub struct ConformanceRow {
    /// The dataset's **name**, not the path it was read from. See `hash`.
    pub dataset: String,
    pub metric: Metric,
    pub dim: usize,
    pub qdrant_version: String,
    pub strawmann_commit: String,
    pub isa_build: String,
    pub tiers: Vec<TierResult>,
    pub base_checksum: u64,
    pub query_checksum: u64,
    /// The tolerance the tiers were judged under, and whether it is relative.
    ///
    /// Part of the row because it is the parameter that decides the verdicts.
    /// §8.4's whole argument is that ε must be derived rather than chosen, and
    /// a gate that binds the dataset, the builds and the outcomes but not the
    /// tolerance would accept a green row produced with `--epsilon 1.0`.
    pub epsilon: f64,
    pub epsilon_relative: bool,
    /// The `limit` every query was asked with. T1 at `limit=1` and T1 at
    /// `limit=100` are different amounts of evidence, so they are different
    /// rows.
    pub limit: usize,
}

/// The tiers in the order each needs the ones before it (`Tier`'s own order).
const LADDER: [Tier; 6] = [
    Tier::T0Wire,
    Tier::T1ExactValue,
    Tier::Metamorphic,
    Tier::T2RankTies,
    Tier::T3AnnStatistical,
    Tier::T4QuantFidelity,
];

/// Why a row does not license a claim: the first thing missing, in the order
/// the claim needs them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The variables that would have named the builds.
    BuildUnknown(Vec<&'static str>),
    TierFailed(Tier),
    TierNotRun(Tier),
    /// Run, and only reported (`TierResult::advisory`).
    TierAdvisory(Tier),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::BuildUnknown(unset) => write!(
                f,
                "the build under test is not identified ({} unset)",
                unset.join(", ")
            ),
            Refusal::TierFailed(Tier::T3AnnStatistical) => write!(
                f,
                "{} did not pass, so the engines are not shown to be at equal recall \
                 and the faster one may simply be searching less",
                Tier::T3AnnStatistical.as_str()
            ),
            Refusal::TierFailed(t) => write!(f, "{} did not pass", t.as_str()),
            Refusal::TierNotRun(t) => write!(f, "{} was not run", t.as_str()),
            Refusal::TierAdvisory(t) => {
                write!(f, "{} was advisory only, not evidence", t.as_str())
            }
        }
    }
}

impl ConformanceRow {
    /// Whether this row's one result for `tier` passed; `None` when the tier
    /// was not run. Two results for one tier are no pass.
    fn tier_passed(&self, tier: Tier) -> Option<bool> {
        let mut evidence = self.tiers.iter().filter(|t| !t.advisory && t.tier == tier);
        let first = evidence.next()?;
        Some(first.passed && evidence.next().is_none())
    }

    /// What keeps the row from a claim that needs every tier through `needed`.
    fn refusal(&self, needed: Tier) -> Option<Refusal> {
        // §8 binds a perf row to "the same build, on the same data": a row that
        // cannot say which build it judged licenses nothing, whatever its tiers
        // say. The hash is still computed and printed: it is an identity, not
        // a verdict. A `-dirty` commit is a known build with uncommitted
        // changes, and the suffix is in the string the hash binds.
        let unset = unset_builds(
            &self.strawmann_commit,
            &self.qdrant_version,
            &self.isa_build,
        );
        if !unset.is_empty() {
            return Some(Refusal::BuildUnknown(unset));
        }
        LADDER
            .into_iter()
            .filter(|&t| t <= needed)
            .find_map(|t| match self.tier_passed(t) {
                Some(true) => None,
                Some(false) => Some(Refusal::TierFailed(t)),
                None if self.tiers.iter().any(|r| r.tier == t) => Some(Refusal::TierAdvisory(t)),
                None => Some(Refusal::TierNotRun(t)),
            })
    }

    /// Why `licenses_performance_claim` is false, `None` when it is true.
    pub fn performance_refusal(&self) -> Option<Refusal> {
        self.refusal(Tier::T1ExactValue)
    }

    /// Why `licenses_comparative_claim` is false, `None` when it is true.
    pub fn comparative_refusal(&self) -> Option<Refusal> {
        self.refusal(Tier::T3AnnStatistical)
    }

    /// The highest tier reached with everything below it green.
    ///
    /// §8.9's report has a "conformance tier reached" column; a tier that
    /// passed while a lower one failed does not count, because the lower tier
    /// is what licensed it.
    pub fn tier_reached(&self) -> Option<Tier> {
        LADDER
            .into_iter()
            .take_while(|&t| self.tier_passed(t) == Some(true))
            .last()
    }

    /// §8: no performance number publishes without this being true.
    ///
    /// T1 is the right bar for a **single-engine** number: a kernel
    /// microbenchmark, a cost-model row, an ISA-matrix cell. It establishes
    /// that our arithmetic matches Qdrant's, which is what makes our cycles
    /// comparable to theirs *per unit of work*.
    pub fn licenses_performance_claim(&self) -> bool {
        self.performance_refusal().is_none()
    }

    /// A **comparative** throughput or latency claim needs more, and T1 is not
    /// enough.
    ///
    /// §7.4: "Publish QPS-vs-recall curves; a single QPS number without its
    /// recall is meaningless and this project should never emit one." Two
    /// engines at different recall are doing different amounts of work, so
    /// their QPS is not comparable in either direction: the faster one may
    /// simply be searching less.
    ///
    /// T3 is the tier that establishes equal recall with overlapping
    /// confidence intervals, so T3 is the bar here. This split exists because
    /// the differ once printed "this run LICENSES a performance claim" on the
    /// line after "recall@10 CIs DO NOT overlap: a QPS comparison here would
    /// be at unequal recall", which is precisely the wrong number waiting to be
    /// published.
    pub fn licenses_comparative_claim(&self) -> bool {
        self.comparative_refusal().is_none()
    }

    /// The hash a perf row must carry to be accepted.
    pub fn hash(&self) -> u64 {
        let mut h = crate::oracle::Fnv1a::new();
        // The dataset *name*. This mixed `self.dataset` when that field held a
        // full path, which made the hash machine-dependent: the same corpus
        // under a different home directory produced a different identity, so a
        // perf row could never be matched against a conformance row taken
        // elsewhere. The JSON writer had already been fixed to strip the path
        // and the hash had not, so the two disagreed about what identifies a
        // run.
        h.write_str(&self.dataset);
        h.write_str(self.metric.as_str());
        // Widths fixed at u64: `usize::to_le_bytes` is 4 bytes on a 32-bit
        // host, and the hash is an identity that has to be reproducible on
        // whichever machine recomputes it.
        h.write(&(self.dim as u64).to_le_bytes());
        hash_builds(
            &mut h,
            &self.qdrant_version,
            &self.strawmann_commit,
            &self.isa_build,
        );
        h.write(&self.base_checksum.to_le_bytes());
        h.write(&self.query_checksum.to_le_bytes());
        h.write(&self.epsilon.to_le_bytes());
        h.write(&[u8::from(self.epsilon_relative)]);
        h.write(&(self.limit as u64).to_le_bytes());
        // Which tiers ran, how many, and how each came out. Mixing only the
        // pass bits made a row that ran T0+T1 (two passes) collide with one
        // that ran T0+T2 with T1 absent, and a row that never ran T1 hash the
        // same as one that ran it. The gate then accepted evidence that was
        // never gathered.
        h.write(&(self.tiers.len() as u64).to_le_bytes());
        for t in &self.tiers {
            h.write_str(t.tier.as_str());
            h.write(&[u8::from(t.passed)]);
        }
        h.finish()
    }
}
