//! A saved or generated history: its JSON form, and what makes one valid.
use super::artifacts::read_json;
use super::races::REWRITTEN;
use super::state::{Client, Delivery, Dispatch, Layout, Metric, Op, State, Storage};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Trace {
    pub version: u32,
    pub seed: u64,
    pub metric: Metric,
    #[serde(default)]
    pub layout: Layout,
    #[serde(default, skip_serializing_if = "Storage::is_float32")]
    pub storage: Storage,
    /// Build an HNSW graph. Without one every search is a scan.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub graph: bool,
    pub capacity: usize,
    pub ops: Vec<Op>,
}

impl Trace {
    pub(super) fn initial(&self) -> State {
        State {
            layout: self.layout,
            storage: self.storage,
            ..State::default()
        }
    }
    pub(super) fn write_rows(&self) -> usize {
        self.ops
            .iter()
            .filter_map(Op::delivered)
            .map(|op| match op {
                Op::Dispatch(_) => unreachable!(),
                Op::Write { rows, .. } => rows.len(),
                Op::Batch { .. } => 1,
                Op::Race(race) => {
                    let written = |op: &Op| {
                        if let Op::Write { rows, .. } = op {
                            rows.len()
                        } else {
                            0
                        }
                    };
                    // As many as a race can rewrite.
                    REWRITTEN
                        + race.after.len()
                        + race.clients.iter().flatten().map(written).sum::<usize>()
                }
                Op::Reject { .. }
                | Op::RejectBatch { .. }
                | Op::Modify { .. }
                | Op::Vector { .. }
                | Op::Get { .. }
                | Op::RankIndex { .. }
                | Op::Order(_)
                | Op::Rerank { .. }
                | Op::Index { .. }
                | Op::FieldIndex { .. }
                | Op::Aux { .. }
                | Op::Select { .. }
                | Op::Search(_)
                | Op::Approximate(_)
                | Op::Groups(_)
                | Op::Formula(_)
                | Op::Recommend(_)
                | Op::Raw(_)
                | Op::QueryBatch { .. }
                | Op::Rebuild { .. }
                | Op::Optimize
                | Op::Quantize { .. }
                | Op::Restart
                | Op::Text { .. }
                | Op::Facet { .. } => 0,
            })
            .sum()
    }
    pub(super) fn portable(&self) -> bool {
        !self
            .ops
            .iter()
            .any(|op| matches!(op, Op::RejectBatch { .. }))
            && self.valid_from(State {
                portable: true,
                ..self.initial()
            })
    }
    pub(super) fn valid(&self) -> bool {
        self.valid_from(self.initial())
    }
    fn valid_from(&self, mut state: State) -> bool {
        let mut timeline = Timeline::default();
        self.version == 1
            && (self.layout == Layout::Dense || self.metric == Metric::Dot)
            && (!self.graph || matches!(self.layout, Layout::Dense | Layout::Hybrid))
            && self.capacity > 0
            && !self.ops.is_empty()
            && self.ops.iter().all(|op| {
                if !state.valid(op)
                    || !op.unambiguous(&state, self.metric)
                    || matches!(op, Op::Dispatch(event) if !timeline.accept(event))
                {
                    return false;
                }
                state.apply(op);
                true
            })
    }

    pub(super) fn load(path: &Path) -> Result<Self> {
        let trace: Self = read_json(path)?;
        ensure!(
            trace.valid(),
            "invalid operations or unsupported trace version in {}",
            path.display()
        );
        Ok(trace)
    }
}

// A failing prefix may end before a timeout. Gaps in request numbers are
// legal after reduction, but removing the cause of a retry is never legal.
#[derive(Default)]
struct Timeline<'a> {
    tick: u32,
    last: BTreeMap<Client, &'a Dispatch>,
}

impl<'a> Timeline<'a> {
    fn accept(&mut self, event: &'a Dispatch) -> bool {
        if event.tick < self.tick {
            return false;
        }
        self.tick = event.tick;
        match self.last.insert(event.client, event) {
            Some(prev) if matches!(prev.delivery, Delivery::DropRequest | Delivery::LoseReply) => {
                event.delivery == Delivery::Retry
                    && event.tick > prev.tick
                    && event.request == prev.request
                    && event.action == prev.action
            }
            prev => {
                event.delivery != Delivery::Retry
                    && prev.is_none_or(|p| event.request > p.request && event.tick > p.tick)
            }
        }
    }
}
