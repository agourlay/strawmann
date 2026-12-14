//! The conformance row: what a run reached, what it licenses, and the hash
//! a perf row must carry.

use super::*;

/// §8: "the results sink rejects a perf row whose conformance hash doesn't
/// match a passing run."
#[derive(Clone, Debug, serde::Serialize)]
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

impl ConformanceRow {
    /// The highest tier reached with everything below it green.
    ///
    /// §8.9's report has a "conformance tier reached" column; a tier that
    /// passed while a lower one failed does not count, because the lower tier
    /// is what licensed it.
    pub fn tier_reached(&self) -> Option<Tier> {
        let mut sorted: Vec<&TierResult> = self.tiers.iter().filter(|t| !t.advisory).collect();
        sorted.sort_by_key(|t| t.tier);
        let mut reached = None;
        for t in sorted {
            if !t.passed {
                break;
            }
            reached = Some(t.tier);
        }
        reached
    }

    /// Does the row name the builds it was taken on?
    ///
    /// `main` fills these with `COMMIT_UNSET`, `QDRANT_UNSET` and `ISA_UNSET`
    /// when the environment did not say. §8 binds a perf row
    /// to "the same build, on the same data": a row that cannot say which
    /// build it judged licenses nothing, whatever its tiers say. The hash is
    /// still computed and printed — it is an identity, not a verdict — but
    /// the licence bits are false. A `-dirty` commit is a known build with
    /// uncommitted changes; it stays a warning, and the suffix is in the
    /// commit string the hash binds.
    pub fn build_identity_known(&self) -> bool {
        identity_known(
            &self.strawmann_commit,
            &self.qdrant_version,
            &self.isa_build,
        )
    }

    /// §8: no performance number publishes without this being true.
    ///
    /// T1 is the right bar for a **single-engine** number — a kernel
    /// microbenchmark, a cost-model row, an ISA-matrix cell. It establishes
    /// that our arithmetic matches Qdrant's, which is what makes our cycles
    /// comparable to theirs *per unit of work*.
    pub fn licenses_performance_claim(&self) -> bool {
        self.build_identity_known()
            && matches!(self.tier_reached(), Some(t) if t >= Tier::T1ExactValue)
    }

    /// A **comparative** throughput or latency claim needs more, and T1 is not
    /// enough.
    ///
    /// §7.4: "Publish QPS-vs-recall curves; a single QPS number without its
    /// recall is meaningless and this project should never emit one." Two
    /// engines at different recall are doing different amounts of work, so
    /// their QPS is not comparable in either direction — the faster one may
    /// simply be searching less.
    ///
    /// T3 is the tier that establishes equal recall with overlapping
    /// confidence intervals, so T3 is the bar here. This split exists because
    /// the differ once printed "this run LICENSES a performance claim" on the
    /// line after "recall@10 CIs DO NOT overlap — a QPS comparison here would
    /// be at unequal recall", which is precisely the wrong number waiting to be
    /// published.
    pub fn licenses_comparative_claim(&self) -> bool {
        self.build_identity_known()
            && matches!(self.tier_reached(), Some(t) if t >= Tier::T3AnnStatistical)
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
        // same as one that ran it — the gate then accepted evidence that was
        // never gathered.
        h.write(&(self.tiers.len() as u64).to_le_bytes());
        for t in &self.tiers {
            h.write_str(t.tier.as_str());
            h.write(&[u8::from(t.passed)]);
        }
        h.finish()
    }
}

/// §8.6's verdict as a tier, from each engine's properties in the same order,
/// with the console lines that explain it. `passed` is strawmANN's side: a
/// property Qdrant fails is a finding, in the detail.
pub fn metamorphic_tier(
    strawmann: &[crate::metamorphic::PropertyResult],
    qdrant: &[crate::metamorphic::PropertyResult],
) -> (Vec<String>, TierResult) {
    let mut console: Vec<String> = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut strawmann_failed: Vec<String> = Vec::new();
    for (i, p) in strawmann.iter().enumerate() {
        let q = &qdrant[i];
        let c = crate::metamorphic::Comparison {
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
    let tier = TierResult {
        advisory: false,
        tier: Tier::Metamorphic,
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
