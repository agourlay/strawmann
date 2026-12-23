//! Independent full scans of the reference rows. No gRPC types or index state.
use super::fields::{Field, IndexKind, Part};
use super::state::{Id, Input, Metric, Predicate, Row, Search, Space, State};
use std::collections::{BTreeMap, BTreeSet};

impl State {
    pub fn selected<'a>(&'a self, pred: Option<&Predicate>) -> Vec<&'a Row> {
        self.rows
            .values()
            .filter(|r| pred.is_none_or(|f| f.matches(r, &self.field_indexes)))
            .collect()
    }

    pub fn facets(&self, pred: Option<&Predicate>) -> BTreeMap<&str, u64> {
        let mut counts = BTreeMap::new();
        for row in self.selected(pred) {
            if let Some(tag) = &row.payload.tag {
                *counts.entry(tag.as_str()).or_default() += 1;
            }
        }
        counts
    }

    /// Whether BM25 queries have the index they need.
    pub fn ranks_text(&self) -> bool {
        self.field_indexes.get(&Field::Text) == Some(&IndexKind::Ranked)
    }

    /// The rows whose text holds a word of `query`.
    pub fn holding(&self, query: &str, pred: Option<&Predicate>) -> BTreeSet<Id> {
        let any = Predicate::Field {
            field: Field::Text,
            parts: vec![Part::TextAny(query.into())],
        };
        let rows = self.selected(pred).into_iter();
        rows.filter(|row| any.matches(row, &self.field_indexes))
            .map(|row| row.id)
            .collect()
    }
}

impl Metric {
    pub fn higher_is_better(self) -> bool {
        match self {
            Self::Dot | Self::Cosine => true,
            Self::Euclid | Self::Manhattan => false,
        }
    }

    pub fn best_first(self, scores: &mut [(Id, f32)]) {
        scores.sort_by(|a, b| {
            if self.higher_is_better() {
                b.1.total_cmp(&a.1)
            } else {
                a.1.total_cmp(&b.1)
            }
        });
    }
}

impl Search {
    // Keep every eligible ID until verification. A tie can straddle either
    // boundary of a page and the server may choose any of the tied rows.
    pub fn scores(&self, state: &State, metric: Metric) -> Vec<(Id, f32)> {
        let (query, source) = match self.query {
            Input::Vector(v) if self.space == Space::Main => (state.storage.kept(v), None),
            Input::Vector(v) => (v, None),
            Input::ById { id } => (state.rows[&id].vectors[&self.space], Some(id)),
        };
        state
            .selected(self.filter.as_ref())
            .into_iter()
            .filter_map(|row| {
                if Some(row.id) == source {
                    return None;
                }
                let stored = *row.vectors.get(&self.space)?;
                let score = if self.space == Space::Main {
                    state
                        .storage
                        .score(query, source.is_some(), stored, metric)?
                } else {
                    query.score(stored, metric)?
                };
                // The inverted path drops zero totals. A filtered scan on this
                // small pool keeps cancelling products with shared dimensions.
                if self.space == Space::Sparse
                    && self.filter.is_none()
                    && source.is_none()
                    && score == 0.0
                {
                    return None;
                }
                if let Some(bound) = self.threshold {
                    let bound = f32::from(bound);
                    let passes = if metric.higher_is_better() {
                        score > bound
                    } else {
                        score < bound
                    };
                    if !passes {
                        return None;
                    }
                }
                Some((row.id, score))
            })
            .collect()
    }
}
