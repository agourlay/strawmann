//! Known divergences of the pinned Qdrant from the row model.
//!
//! A corpus history listed in the ledger must still pass on Strawmann and
//! must still break the named invariant on Qdrant. Once the pin carries the
//! fix, the history passes on Qdrant and the comparison asks for the entry to
//! be removed, which makes the history an ordinary regression on both engines.

use super::runner::Failure;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// File name of the history in the corpus directory.
    pub history: String,
    /// Model invariant the history breaks on the pinned Qdrant.
    pub violation: String,
    /// Upstream issue or pull request that tracks the fix.
    pub qdrant: String,
}

#[derive(Debug, Default)]
pub struct Ledger(BTreeMap<String, Entry>);

impl Ledger {
    pub fn load(file: &Path, corpus: &BTreeSet<String>) -> Result<Self> {
        let text = fs::read_to_string(file).with_context(|| format!("read {}", file.display()))?;
        Self::parse(&text, corpus).with_context(|| format!("ledger {}", file.display()))
    }

    fn parse(text: &str, corpus: &BTreeSet<String>) -> Result<Self> {
        let entries: Vec<Entry> = serde_json::from_str(text)?;
        let mut ledger = BTreeMap::new();
        for entry in entries {
            ensure!(
                corpus.contains(&entry.history),
                "{} is not in the corpus",
                entry.history
            );
            ensure!(
                !entry.violation.is_empty() && !entry.qdrant.is_empty(),
                "{} needs a violation and a Qdrant reference",
                entry.history
            );
            let name = entry.history.clone();
            ensure!(
                ledger.insert(name.clone(), entry).is_none(),
                "{name} is listed twice"
            );
        }
        Ok(Self(ledger))
    }

    pub fn get(&self, history: &str) -> Option<&Entry> {
        self.0.get(history)
    }
}

/// Checks Qdrant's outcome on a listed history against its entry.
pub fn confirm(entry: &Entry, qdrant: Option<&Failure>) -> Result<()> {
    let Some(failure) = qdrant else {
        anyhow::bail!(
            "{} no longer diverges on Qdrant ({}): remove it from the ledger",
            entry.history,
            entry.qdrant
        );
    };
    ensure!(
        failure.violation() == Some(entry.violation.as_str()),
        "{} diverges on Qdrant at step {} with {:?}, not {:?}: {}",
        entry.history,
        failure.at + 1,
        failure.violation(),
        entry.violation,
        failure.detail
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::runner::Violation;
    use super::super::state::Op;
    use super::*;

    fn corpus() -> BTreeSet<String> {
        ["a.json", "b.json"].map(String::from).into()
    }

    fn entry(violation: &str) -> Entry {
        Entry {
            history: "a.json".into(),
            violation: violation.into(),
            qdrant: "qdrant/qdrant#1".into(),
        }
    }

    fn failure(e: anyhow::Error) -> Failure {
        Failure::new(
            "qdrant",
            3,
            &Op::Facet {
                filter: None,
                limit: 4,
            },
            &e,
        )
    }

    #[test]
    fn ledger_requires_listed_corpus_histories_once() {
        let one = r##"[{"history":"a.json","violation":"facet length","qdrant":"#1"}]"##;
        let ledger = Ledger::parse(one, &corpus()).unwrap();
        assert_eq!(ledger.get("a.json").unwrap().violation, "facet length");
        assert!(ledger.get("b.json").is_none());
        assert!(
            Ledger::parse("[]", &corpus())
                .unwrap()
                .get("a.json")
                .is_none()
        );

        let missing = r##"[{"history":"c.json","violation":"x","qdrant":"#1"}]"##;
        assert!(Ledger::parse(missing, &corpus()).is_err());
        let twice = format!("[{0},{0}]", &one[1..one.len() - 1]);
        assert!(Ledger::parse(&twice, &corpus()).is_err());
        let blank = r##"[{"history":"a.json","violation":"","qdrant":"#1"}]"##;
        assert!(Ledger::parse(blank, &corpus()).is_err());
        let unknown = r##"[{"history":"a.json","violation":"x","qdrant":"#1","fixed":true}]"##;
        assert!(Ledger::parse(unknown, &corpus()).is_err());
    }

    #[test]
    fn confirm_wants_the_listed_violation_and_flags_fixed_divergences() {
        let hit = failure(anyhow::anyhow!("expected [1]").context(Violation("facet length")));
        assert!(confirm(&entry("facet length"), Some(&hit)).is_ok());

        let fixed = confirm(&entry("facet length"), None).unwrap_err();
        assert!(fixed.to_string().contains("no longer diverges"));

        let other = confirm(&entry("facet count"), Some(&hit)).unwrap_err();
        assert!(other.to_string().contains("step 4"));
        let unnamed = failure(anyhow::anyhow!("connection reset"));
        assert!(confirm(&entry("facet length"), Some(&unnamed)).is_err());
    }
}
