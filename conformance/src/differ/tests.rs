//! The differ's tests, one module per concern.

use super::*;

mod tier_tests;

mod licensing_tests;

mod t1_adjudication_tests;

/// The boundary-tie exemption: an id at the k-th/(k+1)-th tie is a coin toss
/// in both engines, and must not be a T1 or T2 red. Everything else stays a
/// violation.
mod boundary_tie_tests;

mod kendall_and_t4_tests;
