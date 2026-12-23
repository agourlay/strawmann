//! Known divergences of the pinned Qdrant from the row model.
//!
//! An entry names either a corpus history or a failure class.
//!
//! A listed corpus history must still pass on Strawmann and must still break
//! the named invariant on Qdrant. Once the pin carries the fix, the history
//! passes on Qdrant and the comparison asks for the entry to be removed, which
//! makes the history an ordinary regression on both engines.
//!
//! A failure class (`ops` and `violation`) covers divergences that no fixed
//! history reproduces, such as races with Qdrant's optimizer. A Qdrant failure
//! of that class in any other history is reported as known instead of failing
//! the run, provided it is transient: once the collection has settled, the same
//! reads must pass. Strawmann must still pass the whole history. Nothing proves
//! a class fixed, so remove its entry by hand once the pin carries the fix.

use super::failure::Failure;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// File name of the history in the corpus directory.
    #[serde(default)]
    pub history: Option<String>,
    /// Operation tags (as in a trace, such as `rank_index`) at which a
    /// Qdrant failure of this class can surface.
    #[serde(default)]
    pub ops: Vec<String>,
    /// Model invariant the divergence breaks on the pinned Qdrant.
    pub violation: String,
    /// Upstream issue or pull request that tracks the fix.
    pub qdrant: String,
}

impl Entry {
    fn name(&self) -> String {
        self.history
            .clone()
            .unwrap_or_else(|| format!("{} at {}", self.violation, self.ops.join("|")))
    }
}

#[derive(Debug, Default)]
pub struct Ledger {
    corpus: BTreeMap<String, Entry>,
    classes: Vec<Entry>,
    excused: Cell<usize>,
}

impl Ledger {
    /// Counts failures that were known and cleared, for the summary, and
    /// answers a line on each.
    pub fn excuse(&self, failures: &[Failure]) -> Vec<String> {
        let known = failures.iter().filter_map(|f| Some((self.known(f)?, f)));
        let lines: Vec<_> = known
            .map(|(entry, f)| format!("known Qdrant divergence ({}): {}", entry.qdrant, f.detail))
            .collect();
        self.excused.set(self.excused.get() + lines.len());
        lines
    }

    pub fn excused(&self) -> usize {
        self.excused.get()
    }

    pub fn load(file: &Path, corpus: &BTreeSet<String>) -> Result<Self> {
        let text = fs::read_to_string(file).with_context(|| format!("read {}", file.display()))?;
        Self::parse(&text, corpus).with_context(|| format!("ledger {}", file.display()))
    }

    pub(super) fn parse(text: &str, corpus: &BTreeSet<String>) -> Result<Self> {
        let entries: Vec<Entry> = serde_json::from_str(text)?;
        let mut ledger = Self::default();
        for entry in entries {
            let name = entry.name();
            ensure!(
                !entry.violation.is_empty() && !entry.qdrant.is_empty(),
                "{name} needs a violation and a Qdrant reference"
            );
            match &entry.history {
                Some(history) => {
                    ensure!(entry.ops.is_empty(), "{name} names a history and ops");
                    ensure!(corpus.contains(history), "{history} is not in the corpus");
                    ensure!(
                        ledger.corpus.insert(history.clone(), entry).is_none(),
                        "{name} is listed twice"
                    );
                }
                None => {
                    ensure!(!entry.ops.is_empty(), "{name} needs a history or ops");
                    ensure!(
                        ledger.classes.iter().all(|e| e.name() != name),
                        "{name} is listed twice"
                    );
                    ledger.classes.push(entry);
                }
            }
        }
        Ok(ledger)
    }

    pub fn get(&self, history: &str) -> Option<&Entry> {
        self.corpus.get(history)
    }

    /// The failure class entry that excuses this Qdrant failure, if any.
    pub fn known(&self, failure: &Failure) -> Option<&Entry> {
        if failure.target() != "qdrant" {
            return None;
        }
        self.classes.iter().find(|entry| {
            failure.violation().as_deref() == Some(entry.violation.as_str())
                && entry.ops.contains(&failure.op)
        })
    }

    /// Repeats an excused observation with `settled_read`, which waits for the
    /// optimizers first, and returns the failure if it does not clear. Without
    /// this a permanently lost index would pass as the race it resembles.
    pub async fn lasting(
        &self,
        mut settled_read: impl AsyncFnMut() -> Option<Failure>,
    ) -> Option<Failure> {
        let mut last = None;
        for _ in 0..SETTLED_READS {
            let failure = settled_read().await?;
            let known = self.known(&failure).is_some();
            last = Some(failure);
            if !known {
                break;
            }
        }
        last
    }
}

/// How often a known failure may come back after settling. One optimization can
/// start another, whose proxy segments misreport in the same way.
const SETTLED_READS: usize = 3;

/// Checks Qdrant's outcome on a listed history against its entry.
pub fn confirm(entry: &Entry, qdrant: Option<&Failure>) -> Result<()> {
    let name = entry.name();
    let Some(failure) = qdrant else {
        anyhow::bail!(
            "{name} no longer diverges on Qdrant ({}): remove it from the ledger",
            entry.qdrant
        );
    };
    ensure!(
        failure.violation().as_deref() == Some(entry.violation.as_str()),
        "{name} diverges on Qdrant at step {} with {:?}, not {:?}: {}",
        failure.at + 1,
        failure.violation(),
        entry.violation,
        failure.detail
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::failure::Violation;
    use super::super::state::Op;
    use super::*;

    fn corpus() -> BTreeSet<String> {
        ["a.json", "b.json"].map(String::from).into()
    }

    fn entry(violation: &str) -> Entry {
        Entry {
            history: Some("a.json".into()),
            ops: Vec::new(),
            violation: violation.into(),
            qdrant: "qdrant/qdrant#1".into(),
        }
    }

    fn failure(target: &'static str, op: &Op, e: anyhow::Error) -> Failure {
        Failure::new(target, 3, op, &e)
    }

    fn facet(e: anyhow::Error) -> Failure {
        failure(
            "qdrant",
            &Op::Facet {
                filter: None,
                limit: 4,
            },
            e,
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
    fn ledger_classes_need_ops_and_not_a_history() {
        let class =
            r##"[{"ops":["rank_index","index"],"violation":"index schema","qdrant":"#2"}]"##;
        assert!(Ledger::parse(class, &corpus()).is_ok());
        let both =
            r##"[{"history":"a.json","ops":["index"],"violation":"index schema","qdrant":"#2"}]"##;
        assert!(Ledger::parse(both, &corpus()).is_err());
        let neither = r##"[{"violation":"index schema","qdrant":"#2"}]"##;
        assert!(Ledger::parse(neither, &corpus()).is_err());
        let twice = format!("[{0},{0}]", &class[1..class.len() - 1]);
        assert!(Ledger::parse(&twice, &corpus()).is_err());
    }

    #[test]
    fn a_class_excuses_only_qdrant_failures_of_its_op_and_violation() {
        let class = r##"[{"ops":["rank_index"],"violation":"index schema","qdrant":"#2"}]"##;
        let ledger = Ledger::parse(class, &corpus()).unwrap();
        let drop = Op::RankIndex { enabled: false };
        let schema = || anyhow::anyhow!("still listed").context(Violation("index schema"));
        assert!(ledger.known(&failure("qdrant", &drop, schema())).is_some());
        assert!(ledger.known(&failure("local", &drop, schema())).is_none());
        let index = Op::Index { enabled: false };
        assert!(ledger.known(&failure("qdrant", &index, schema())).is_none());
        let other = anyhow::anyhow!("x").context(Violation("facet length"));
        assert!(ledger.known(&failure("qdrant", &drop, other)).is_none());
    }

    #[test]
    fn a_class_can_excuse_a_request_qdrant_refuses() {
        let class = r##"[{"ops":["facet"],"violation":"rpc InvalidArgument","qdrant":"#3"}]"##;
        let ledger = Ledger::parse(class, &corpus()).unwrap();
        let refused = |status| {
            facet(anyhow::Error::new(
                qdrant_client::QdrantError::ResponseError { status },
            ))
        };
        let invalid = refused(tonic::Status::invalid_argument("No appropriate index"));
        assert_eq!(invalid.violation().as_deref(), Some("rpc InvalidArgument"));
        assert!(ledger.known(&invalid).is_some());
        assert!(
            ledger
                .known(&refused(tonic::Status::internal("x")))
                .is_none()
        );
    }

    /// qdrant#12351 makes a race's read miss a point. The checks name an answer
    /// that holds too much, or in the wrong order, apart: no class may list one.
    #[test]
    fn the_checked_in_classes_excuse_a_race_no_surplus() {
        let ledger = include_str!("../../model-divergences.json");
        let ledger = Ledger::parse(ledger, &BTreeSet::new()).unwrap();
        for op in [
            "search",
            "approximate",
            "formula",
            "groups",
            "text",
            "facet",
        ] {
            let op = format!("race {op}");
            for violation in [
                "query surplus",
                "query order",
                "ineligible hit",
                "duplicate hit",
                "text surplus",
                "text rank",
                "facet surplus",
                "facet order",
                "group surplus",
                "group order",
            ] {
                let mut listed = ledger.classes.iter();
                let listed = listed.any(|e| e.violation == violation && e.ops.contains(&op));
                assert!(!listed, "{violation} at {op}");
            }
        }
    }

    #[tokio::test]
    async fn an_excused_failure_must_clear_once_the_collection_settles() {
        let class = r##"[{"ops":["rank_index"],"violation":"index schema","qdrant":"#2"}]"##;
        let ledger = Ledger::parse(class, &corpus()).unwrap();
        let drop = Op::RankIndex { enabled: false };
        let fails = |name| {
            let e = anyhow::anyhow!("x").context(Violation(name));
            Some(failure("qdrant", &drop, e))
        };
        let mut reads = 0;
        let cleared = ledger
            .lasting(async || {
                reads += 1;
                if reads == 1 {
                    fails("index schema")
                } else {
                    None
                }
            })
            .await;
        assert!(cleared.is_none());
        assert_eq!(reads, 2);

        let lost = ledger.lasting(async || fails("index schema")).await;
        assert_eq!(lost.unwrap().violation().as_deref(), Some("index schema"));

        let mut reads = 0;
        let other = ledger
            .lasting(async || {
                reads += 1;
                fails("count")
            })
            .await;
        assert_eq!(other.unwrap().violation().as_deref(), Some("count"));
        assert_eq!(reads, 1, "a failure the ledger does not list is final");
    }

    #[test]
    fn a_class_covers_the_same_read_inside_a_rebuild() {
        use super::super::failure::Checkpoint;
        let class = r##"[{"ops":["facet"],"violation":"facet length","qdrant":"#3"}]"##;
        let ledger = Ledger::parse(class, &corpus()).unwrap();
        let read = Op::Facet {
            filter: None,
            limit: 4,
        };
        let order = Op::Order(super::super::state::Order {
            direction: super::super::state::Direction::Asc,
            start: None,
            filter: None,
            page: 4,
        });
        let rebuild = Op::Rebuild {
            probes: vec![order, read],
        };
        let at = |slot| {
            let e = anyhow::anyhow!("x")
                .context(Violation("facet length"))
                .context(Checkpoint::Incremental(slot));
            failure("qdrant", &rebuild, e)
        };
        assert!(ledger.known(&at(1)).is_some());
        assert!(ledger.known(&at(0)).is_none());
    }

    #[test]
    fn confirm_wants_the_listed_violation_and_flags_fixed_divergences() {
        let hit = facet(anyhow::anyhow!("expected [1]").context(Violation("facet length")));
        assert!(confirm(&entry("facet length"), Some(&hit)).is_ok());

        let fixed = confirm(&entry("facet length"), None).unwrap_err();
        assert!(fixed.to_string().contains("no longer diverges"));

        let other = confirm(&entry("facet count"), Some(&hit)).unwrap_err();
        assert!(other.to_string().contains("step 4"));
        let unnamed = facet(anyhow::anyhow!("connection reset"));
        assert!(confirm(&entry("facet length"), Some(&unnamed)).is_err());
    }
}
