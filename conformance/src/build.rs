//! Which builds a conformance row judged: the identity both the vector and
//! the text row bind into their hash and gate their licence on. A leaf, so
//! neither row type reads the other's module for it.

/// What `main` writes into an identity field when the environment did not say.
///
/// Three fields, two spellings of `None`, because they were written as bare
/// literals at the point of use and the words differ per field. They are
/// constants so the rule below can be one expression rather than a list of
/// comparisons that has to be extended by hand — which is how `isa_build` came
/// to be hashed into the row's identity, named in `main`'s warning, and left
/// out of the check.
pub const COMMIT_UNSET: &str = "unknown";
pub const QDRANT_UNSET: &str = "unpinned";
pub const ISA_UNSET: &str = "unknown";

/// Whether a row can say which builds it judged.
///
/// Free-standing so `main` can ask before it has a row to ask about, and so
/// the warning it prints and the licence bit it sets cannot disagree.
///
/// `isa_build` counts. §8 binds a perf row to "the same build", and T1 — the
/// tier `licenses_performance_claim` gates — is exactly the single-engine
/// case: a kernel microbenchmark, a cost-model row, an ISA-matrix cell. A cell
/// of the ISA matrix that cannot say which ISA it was built for is the one
/// number where the omission matters most.
pub fn identity_known(strawmann_commit: &str, qdrant_version: &str, isa_build: &str) -> bool {
    unset_builds(strawmann_commit, qdrant_version, isa_build).is_empty()
}

/// The environment variables a row's identity is missing, by name: what the
/// reader has to set.
pub fn unset_builds(
    strawmann_commit: &str,
    qdrant_version: &str,
    isa_build: &str,
) -> Vec<&'static str> {
    [
        (strawmann_commit == COMMIT_UNSET, "STRAWMANN_COMMIT"),
        (qdrant_version == QDRANT_UNSET, "QDRANT_VERSION"),
        (isa_build == ISA_UNSET, "STRAWMANN_ISA_BUILD"),
    ]
    .into_iter()
    .filter_map(|(unset, name)| unset.then_some(name))
    .collect()
}

/// The builds into a row hash, as the vector and the text row both bind them.
pub fn hash_builds(
    h: &mut crate::oracle::Fnv1a,
    qdrant_version: &str,
    strawmann_commit: &str,
    isa_build: &str,
) {
    h.write_str(qdrant_version);
    h.write_str(strawmann_commit);
    h.write_str(isa_build);
}

/// The builds a row is about, from `QDRANT_VERSION`, `STRAWMANN_COMMIT` and
/// `STRAWMANN_ISA_BUILD` (`fullrun.py` sets all three), each defaulting to its
/// `*_UNSET` spelling. The vector and the text differ read it the same way.
pub struct BuildIdentity {
    pub qdrant_version: String,
    pub strawmann_commit: String,
    pub isa_build: String,
}

impl BuildIdentity {
    pub fn from_env() -> Self {
        let env = |k: &str, unset: &str| std::env::var(k).unwrap_or_else(|_| unset.into());
        BuildIdentity {
            qdrant_version: env("QDRANT_VERSION", QDRANT_UNSET),
            strawmann_commit: env("STRAWMANN_COMMIT", COMMIT_UNSET),
            isa_build: env("STRAWMANN_ISA_BUILD", ISA_UNSET),
        }
    }

    /// What both differs say on stderr when a build is unnamed. The same rule
    /// as the licence bits, so the warning and the bits cannot disagree.
    pub fn warning(&self) -> Option<String> {
        let unset = unset_builds(
            &self.strawmann_commit,
            &self.qdrant_version,
            &self.isa_build,
        );
        (!unset.is_empty()).then(|| {
            format!(
                "WARNING: this row identifies its builds as strawmann={} qdrant={} isa={}. \
                 §8 binds a perf row to 'the same build'; set {} (fullrun.py does). \
                 The hash is still printed, but the row licenses no claim.",
                self.strawmann_commit,
                self.qdrant_version,
                self.isa_build,
                unset.join(", ")
            )
        })
    }
}
