//! Findings 55: a vector-db-benchmark `tests.jsonl` read as a filtered
//! workload, with the neighbours it ships as that workload's truth.
//!
//! `npy_convert` leaves `conditions` and `closest_ids` alone on purpose: the
//! filtered entries' ids are neighbours *under that query's condition*, not
//! §4.3's unfiltered truth. This module is the reader for exactly those
//! entries. It turns each record's `conditions` into the Qdrant filter the
//! query is sent with, turns its `closest_ids` / `closest_scores` into a
//! `GroundTruth` that `relevance::evaluate` scores with the §4.3 tie rule, and
//! checks the shipped ids against our own filtered fp64 oracle
//! (`dataset-truth-check`), as `ground-truth.md` §6 did for the unconditional
//! sets.
//!
//! The grammar is vector-db-benchmark's (`engine/base_client/parser.py`):
//! `{"and": [...], "or": [...]}`, each entry `{field: {type: criteria}}`,
//! `and` read as `must` and `or` as `should`. What this reader cannot send the
//! way the dataset means it is refused, naming the query, rather than
//! approximated: a recall scored against a condition the engine was never
//! asked is the W12 defect over again.

mod check;
mod conditions;
mod records;
#[cfg(test)]
mod tests;

pub use check::*;
pub use conditions::*;
pub use records::*;

use anyhow::Context;
use qdrant_client::qdrant::r#match::MatchValue;
use qdrant_client::qdrant::{Condition, Filter, Range};
use rayon::prelude::*;
use serde_json::Value;
use std::io::BufRead;
use std::path::Path;

use crate::oracle::{self, Corpus, GroundTruth, Metric, Neighbour};
use crate::score::tolerance::Epsilon;

/// The `condition` a dataset-tests truth and sweep carry. Each query has its
/// own condition, so no single one names the sweep; this names where they
/// came from, and `RecallSweep::dataset_tests` names the file.
pub const DATASET_CONDITION: &str = "dataset-tests";
