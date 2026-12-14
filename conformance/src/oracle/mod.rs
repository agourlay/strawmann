//! §8.2 — the oracle hierarchy.
//!
//! > "Neither engine is ground truth. When they disagree we need to know *who
//! > is wrong*, which requires a third, independent reference:
//! >
//! > 1. **fp64 exhaustive oracle.** A straightforward, deliberately unoptimised
//! >    double-precision exhaustive scan (NumPy is fine; correctness here
//! >    matters far more than speed). Computes exact top-k and exact scores for
//! >    the static datasets of §4.2, cached to disk per §4.3 so it is paid for
//! >    once. This is the arbiter, and it is also what produces the ground truth
//! >    files — the same code serves conformance and relevance.
//! > 2. **strawmann's own strict-order fp32 reference.**
//! > 3. **Qdrant.** A peer under test, not an authority."
//!
//! This module is tier 1. It is intentionally the dullest code in the
//! repository: no SIMD, no blocking, no reassociation, no early exit. Every
//! accumulation is `f64` and every loop is written the obvious way, because the
//! only property that matters is that a reader can convince themselves it is
//! right.
//!
//! ## Why the same code serves conformance and relevance
//!
//! §8.2's last clause is a design constraint, not an observation. If the ground
//! truth files were produced by one implementation and the disagreement arbiter
//! were another, a bug in either would show up as an engine defect. One
//! implementation means a bug in the oracle makes *both* engines look equally
//! wrong, which is a signature that is easy to recognise.

pub mod run;

mod gtdiff;
mod metric;
mod scan;
mod truth;

pub use crate::hash::{Fnv1a, checksum_f32, checksum_ids, condition_hash};
pub use gtdiff::*;
pub use metric::*;
pub use scan::*;
pub use truth::*;

#[cfg(test)]
mod tests;
