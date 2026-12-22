//! A text conformance run's tiers, and the row `results.py` records.

use super::{ORACLE_REVISION, TextParams};

/// The checks a text conformance run makes, in the order it makes them: the
/// three that license strawmANN's rows, then the metamorphic ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextTier {
    RefusalStatuses,
    ScoreValue,
    TieAwareRank,
    DuplicateTerms,
    FilterNarrows,
    LengthIgnored,
    IdfAlone,
    DeleteThenCompare,
}

impl TextTier {
    /// The tiers that license strawmANN's text rows, in order: T1 is the one
    /// §8.5 names, exact value equality against the oracle, and T0 comes
    /// before it.
    const LICENSING: [TextTier; 3] = [
        TextTier::RefusalStatuses,
        TextTier::ScoreValue,
        TextTier::TieAwareRank,
    ];

    /// The spelling the row, the console and the hash use.
    pub fn as_str(self) -> &'static str {
        match self {
            TextTier::RefusalStatuses => "T0 refusal statuses",
            TextTier::ScoreValue => "T1 score value",
            TextTier::TieAwareRank => "T2 tie-aware rank",
            TextTier::DuplicateTerms => "M duplicate query terms",
            TextTier::FilterNarrows => "M filter narrows, statistics stay",
            TextTier::LengthIgnored => "M b = 0 ignores length",
            TextTier::IdfAlone => "M k1 = 0 is idf alone",
            TextTier::DeleteThenCompare => "M delete then compare",
        }
    }
}

/// One tier's outcome in a text conformance run, as `text-differ` reports it.
#[derive(Clone, Debug)]
pub struct TierOutcome {
    pub tier: TextTier,
    pub engine: TierEngine,
    pub outcome: Outcome,
    pub detail: String,
}

/// Which engine a text tier judged, from its `EngineKind` rather than the
/// label it was connected under, or both at once (T0's statuses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierEngine {
    Strawmann,
    Qdrant,
    Both,
}

impl TierEngine {
    /// The spelling the row, the console and the hash use.
    pub fn as_str(self) -> &'static str {
        match self {
            TierEngine::Strawmann => "strawmann",
            TierEngine::Qdrant => "qdrant",
            TierEngine::Both => "both",
        }
    }

    /// Whether the tier counts for strawmANN's licence.
    pub fn includes_strawmann(self) -> bool {
        matches!(self, TierEngine::Strawmann | TierEngine::Both)
    }
}

/// How a text tier came out. Two booleans spelled four states, one of which
/// (passed and only reported) no tier produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Pass,
    Fail,
    /// Run and recorded, gating nothing: a finding about Qdrant.
    Reported,
}

impl Outcome {
    pub fn of(pass: bool) -> Outcome {
        if pass { Outcome::Pass } else { Outcome::Fail }
    }

    /// The row's `(passed, skipped)`, which `compare.py`, the report and the
    /// row hash read.
    pub fn wire(self) -> (bool, bool) {
        match self {
            Outcome::Pass => (true, false),
            Outcome::Fail => (false, false),
            Outcome::Reported => (false, true),
        }
    }
}

impl serde::Serialize for TierOutcome {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        /// `passed` as the vector differ's tiers spell it.
        #[derive(serde::Serialize)]
        struct Wire<'a> {
            tier: &'a str,
            engine: &'a str,
            passed: bool,
            skipped: bool,
            detail: &'a str,
        }
        let (passed, skipped) = self.outcome.wire();
        Wire {
            tier: self.tier.as_str(),
            engine: self.engine.as_str(),
            passed,
            skipped,
            detail: &self.detail,
        }
        .serialize(s)
    }
}

/// Whether the text tiers license a comparison: every one passed or was only
/// reported.
pub fn text_licenses(tiers: &[TierOutcome]) -> bool {
    tiers.iter().all(|t| t.outcome != Outcome::Fail)
}

/// What a text conformance run was, for `results.py`'s conformance table:
/// the vector differ's `ConformanceRow` for the `text` query.
pub struct TextConformanceRow<'a> {
    pub dataset: &'a str,
    pub params: TextParams,
    pub k1: f64,
    pub b: f64,
    pub limit: usize,
    pub value_epsilon: f64,
    pub tie_epsilon: f64,
    pub qdrant_version: &'a str,
    pub strawmann_commit: &'a str,
    pub isa_build: &'a str,
    pub corpus_checksum: u64,
    pub query_checksum: u64,
    pub tiers: &'a [TierOutcome],
}

impl TextConformanceRow<'_> {
    /// The last of `TextTier::LICENSING` strawmANN passed with every one before it
    /// passed too. A tier run for both engines at once counts for strawmANN.
    pub fn tier_reached(&self) -> Option<TextTier> {
        let mut reached = None;
        for tier in TextTier::LICENSING {
            let mut ran = self
                .tiers
                .iter()
                .filter(|t| {
                    t.tier == tier
                        && t.outcome != Outcome::Reported
                        && t.engine.includes_strawmann()
                })
                .peekable();
            if ran.peek().is_none() || !ran.all(|t| t.outcome == Outcome::Pass) {
                break;
            }
            reached = Some(tier);
        }
        reached
    }

    /// Whether the row licenses a performance claim: T1 reached, and builds
    /// that are named (`build::identity_known`).
    pub fn licenses_perf(&self) -> bool {
        matches!(
            self.tier_reached(),
            Some(TextTier::ScoreValue | TextTier::TieAwareRank)
        ) && crate::build::identity_known(
            self.strawmann_commit,
            self.qdrant_version,
            self.isa_build,
        )
    }

    /// Whether the row licenses a strawmANN-vs-Qdrant comparison: every tier
    /// passed or was only reported, and builds that are named, the condition
    /// `ConformanceRow::licenses_comparative_claim` puts on the vector row.
    pub fn licenses_comparative(&self) -> bool {
        text_licenses(self.tiers)
            && crate::build::identity_known(
                self.strawmann_commit,
                self.qdrant_version,
                self.isa_build,
            )
    }

    /// FNV-1a 64 over everything the row is, as `ConformanceRow::hash` is for
    /// vectors: the corpus, the tokenizer and query settings, both builds, the
    /// checksums, and every tier's name, engine and outcome.
    pub fn hash(&self) -> u64 {
        let mut h = crate::oracle::Fnv1a::new();
        h.write(b"text");
        h.write_str(self.dataset);
        h.write(&ORACLE_REVISION.to_le_bytes());
        h.write(&[
            u8::from(self.params.lowercase),
            u8::from(self.params.english_stopwords),
            u8::from(self.params.english_stemmer),
        ]);
        for x in [self.k1, self.b, self.value_epsilon, self.tie_epsilon] {
            h.write(&x.to_le_bytes());
        }
        h.write(&(self.limit as u64).to_le_bytes());
        crate::build::hash_builds(
            &mut h,
            self.qdrant_version,
            self.strawmann_commit,
            self.isa_build,
        );
        h.write(&self.corpus_checksum.to_le_bytes());
        h.write(&self.query_checksum.to_le_bytes());
        h.write(&(self.tiers.len() as u64).to_le_bytes());
        for t in self.tiers {
            h.write_str(t.tier.as_str());
            h.write_str(t.engine.as_str());
            let (passed, skipped) = t.outcome.wire();
            h.write(&[u8::from(passed), u8::from(skipped)]);
        }
        h.finish()
    }
}
