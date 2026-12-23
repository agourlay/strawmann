//! Several clients change the same few points at once. The engine picks the
//! order, so the check is that some order explains it: one that keeps each
//! client's own order and never puts a request before one that had already
//! been answered, gives every request the status it got, leaves the rows
//! read back afterwards, and passes through everything a reader saw meanwhile.
mod generate;
mod orders;
mod run;

pub(super) use generate::trace;
pub(super) use run::{Refused, check_exercised, summary};
