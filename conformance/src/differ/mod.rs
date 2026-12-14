//! §8.5 — the differ, T0 through T4.
//!
//! > "`conformance/` is a Rust binary using the same `qdrant-client` crate that
//! > bfb uses. This is deliberate: one client, one encoder, one decoder, both
//! > engines. Any difference observed is then necessarily server-side, not an
//! > artefact of how the harness talks to each engine."
//!
//! The five tiers, and what each one licenses:
//!
//! - **T0 Wire conformance** — structural comparison. "This catches 'right
//!   numbers, wrong shape,' which no amount of score comparison will find."
//! - **T1 Exact-search value equality** — "**This is the tier that licenses the
//!   performance claim.**"
//! - **T2 Rank agreement under ties** — multisets grouped into
//!   score-equivalence classes at width ε, never ordered lists.
//! - **T3 ANN statistical equivalence** — against §4.3's shared ground truth,
//!   *not* against either engine's own exact search.
//! - **T4 Quantization fidelity** — "the tier that catches the most seductive
//!   way to fake a win: a cheaper quantizer that is faster because it is less
//!   accurate."
//!
//! And the rule that binds them to the performance numbers (§8):
//!
//! > "**no performance number is publishable unless the same build, on the same
//! > data, has a green conformance row.** This is enforced by the harness, not
//! > by convention — the results sink rejects a perf row whose conformance hash
//! > doesn't match a passing run."

pub mod calibrate;
pub mod run;
/// Moved to the `score` leaf, which relevance and metamorphic read without
/// depending on the differ; reachable here as before.
pub use crate::score::tolerance;
pub use crate::score::{excused_at_cut, ids_agree_up_to_ties};

mod claims;
mod row;
mod t0;
mod t1;
mod t2;
mod t3;
mod t4;

pub use claims::*;
pub use row::*;
pub use t0::*;
pub use t1::*;
pub use t2::*;
pub use t3::*;
pub use t4::*;

use crate::build::{hash_builds, identity_known};
use crate::engine::WireShape;
use crate::oracle::{GroundTruth, Metric, Rescorer};
use crate::relevance::{self, Geometric};
use crate::score::Returned;
use tolerance::{Distribution, Epsilon};

#[cfg(test)]
mod tests;
