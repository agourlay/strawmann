//! Count exercised semantics, without consuming any random draws or touching
//! the server. An operation that selected no rows does not count as a hit.
use super::fields::Field;
use super::state::Delivery;
use super::state::{Input, Op, Predicate, Search, State, Target};
use super::trace::Trace;
use std::collections::BTreeSet;

#[derive(Default, Debug)]
pub struct Coverage {
    pub dropped_requests: usize,
    pub lost_replies: usize,
    pub retries: usize,
    pub filter_hits: usize,
    pub skipped_rows: usize,
    pub resurrected: usize,
    pub rejection_checks: usize,
    pub compound_filters: usize,
    pub nonempty_facets: usize,
    pub text_hits: usize,
    pub by_id: usize,
    pub batched_queries: usize,
    pub batch_errors: usize,
    pub paged_hits: usize,
    pub threshold_queries: usize,
    pub peak_rows: usize,
    pub rebuild_probes: usize,
    pub ordered_rows: usize,
    pub split_ties: usize,
    pub dependent_batches: usize,
    pub reranked_hits: usize,
    pub excluded_candidates: usize,
    pub optimizations: usize,
    pub quantizations: usize,
    pub restarts: usize,
    /// Grouped queries with more than three groups and no limit of their own.
    pub default_groups: usize,
    pub formula_hits: usize,
    pub recommended: usize,
    pub raw_requests: usize,
    /// Typed fields a condition admitted some rows on and not others, and
    /// whether the field was indexed.
    pub typed: BTreeSet<(Field, bool)>,
    pub two_part_hits: usize,
    /// Nested filters that an index of elements answered for some rows only.
    pub element_filters: usize,
}

impl Coverage {
    fn typed(&mut self, state: &State, filter: &Predicate) {
        if let Predicate::Not(inner) = filter {
            self.typed(state, inner);
        } else if let Predicate::MinShould { conditions, .. } = filter {
            conditions.iter().for_each(|c| self.typed(state, c));
        } else if let Predicate::Element(_) = filter {
            let hits = state.selected(Some(filter)).len();
            let kind = state.field_indexes.get(&Field::Items);
            if hits > 0
                && hits < state.rows.len()
                && kind == Some(&super::fields::IndexKind::Elements)
            {
                self.element_filters += 1;
            }
        } else if let Predicate::Field { field, parts } = filter {
            let hits = state.selected(Some(filter)).len();
            if hits > 0 && hits < state.rows.len() {
                let indexed = state.field_indexes.contains_key(field);
                self.typed.insert((*field, indexed));
                self.two_part_hits += usize::from(parts.len() > 1);
            }
        }
    }

    fn filter(&mut self, state: &State, filter: &Predicate) {
        let hits = state.selected(Some(filter)).len();
        self.filter_hits += hits;
        self.typed(state, filter);
        if hits > 0 && matches!(filter, Predicate::Not(_) | Predicate::MinShould { .. }) {
            self.compound_filters += 1;
        }
    }

    fn search(&mut self, state: &State, search: &Search, trace: &Trace) {
        if let Some(pred) = &search.filter {
            self.filter(state, pred);
        }
        self.by_id += usize::from(matches!(search.query, Input::ById { .. }));
        self.threshold_queries += usize::from(search.threshold.is_some());
        if search.offset > 0 {
            self.paged_hits += search
                .scores(state, trace.metric)
                .len()
                .saturating_sub(search.offset.into())
                .min(search.limit.into());
        }
    }
}

pub fn summarize(trace: &Trace) -> Coverage {
    let mut state = trace.initial();
    let mut seen = BTreeSet::new();
    let mut stats = Coverage::default();
    for op in &trace.ops {
        if let Op::Dispatch(event) = op {
            match event.delivery {
                Delivery::DropRequest => stats.dropped_requests += 1,
                Delivery::LoseReply => stats.lost_replies += 1,
                Delivery::Retry => stats.retries += 1,
                Delivery::Deliver => {}
            }
        }
        let Some(op) = op.delivered() else { continue };
        match op {
            Op::Dispatch(_) => unreachable!(),
            Op::Write { mode, rows } => {
                for row in rows {
                    let old = state.rows.get(&row.id);
                    if !mode.accepts(old, &state.field_indexes) {
                        stats.skipped_rows += 1;
                    } else if old.is_none() && !seen.insert(row.id) {
                        stats.resurrected += 1;
                    }
                }
            }
            Op::Batch { row, mark, .. } => {
                stats.dependent_batches += usize::from(mark.is_some());
                if !seen.insert(row.id) && !state.rows.contains_key(&row.id) {
                    stats.resurrected += 1;
                }
            }
            Op::Select { filter, .. }
            | Op::Modify {
                target: Target::Filter(filter),
                ..
            } => stats.filter(&state, filter),
            Op::Order(order) => {
                if state.rank_index {
                    let rows = order.expected(&state);
                    stats.ordered_rows += rows.len();
                    stats.split_ties += rows
                        .windows(2)
                        .enumerate()
                        .filter(|(i, w)| (i + 1) % usize::from(order.page) == 0 && w[0].1 == w[1].1)
                        .count();
                }
            }
            Op::Rerank { prefetch, rescore } => {
                let results = prefetch.reranked(&state, trace.metric, rescore);
                stats.reranked_hits += results.len().min(rescore.limit.into());
                stats.excluded_candidates +=
                    rescore.scores(&state, trace.metric).len() - results.len();
            }
            Op::Rebuild { probes } => stats.rebuild_probes += probes.len(),
            Op::Facet { filter, .. } => {
                if let Some(pred) = filter {
                    stats.filter(&state, pred);
                }
                stats.nonempty_facets += usize::from(!state.facets(filter.as_ref()).is_empty());
            }
            Op::Text { query, filter } => {
                stats.text_hits += state.holding(query, filter.as_ref()).len();
            }
            Op::Search(search) | Op::Approximate(search) => stats.search(&state, search, trace),
            Op::Groups(groups) => {
                let many = groups.members(&state, trace.metric).len() > 3;
                stats.default_groups += usize::from(groups.default_limit && many);
                stats.search(&state, &groups.search, trace);
            }
            Op::Formula(formula) => {
                stats.formula_hits += formula.scores(&state, trace.metric).len();
            }
            Op::Recommend(recommend) => stats.recommended += recommend.scores(&state).len(),
            Op::Raw(_) => stats.raw_requests += 1,
            Op::QueryBatch { searches, missing } => {
                stats.batch_errors += usize::from(missing.is_some());
                stats.batched_queries += searches.len();
                for search in searches {
                    stats.search(&state, search, trace);
                }
            }
            Op::Reject { .. } | Op::RejectBatch { .. } => stats.rejection_checks += 1,
            Op::Optimize => stats.optimizations += 1,
            Op::Quantize { .. } => stats.quantizations += 1,
            Op::Restart => stats.restarts += 1,
            // Which rows its filters hit depends on the order.
            Op::Race(_)
            | Op::Modify { .. }
            | Op::Vector { .. }
            | Op::Get { .. }
            | Op::RankIndex { .. }
            | Op::Index { .. }
            | Op::FieldIndex { .. }
            | Op::Aux { .. } => {}
        }
        state.apply(op);
        stats.peak_rows = stats.peak_rows.max(state.rows.len());
    }
    stats
}
