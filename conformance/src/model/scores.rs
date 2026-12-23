//! What grouped, reranked, formula and recommendation queries answer, over the
//! reference rows. No gRPC types.
use super::state::{
    Formula, GroupKey, Groups, Id, Input, Layout, Metric, Recommend, Search, Space, State,
    Strategy, Vector,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) type Scores = Vec<(Id, f32)>;

impl Groups {
    pub fn valid(&self, state: &State) -> bool {
        // A sparse search keeps or drops zero scores by the filter it has,
        // and grouping adds one of its own.
        self.search.space != Space::Sparse
            && self.search.offset == 0
            && !self.search.with_data
            && self.size != Some(0)
            && self.search.valid(state)
    }

    pub(super) fn members(&self, state: &State, metric: Metric) -> BTreeMap<GroupValue, Scores> {
        let mut groups = BTreeMap::<_, Scores>::new();
        for (key, score) in self.search.scores(state, metric) {
            let payload = &state.rows[&key].payload;
            let kind = match self.by {
                GroupKey::Tag => payload.tag.clone().map(GroupValue::Tag),
                GroupKey::Rank => payload.rank.map(GroupValue::Rank),
            };
            if let Some(kind) = kind {
                groups.entry(kind).or_default().push((key, score));
            }
        }
        for scores in groups.values_mut() {
            metric.best_first(scores);
        }
        groups
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum GroupValue {
    Tag(String),
    Rank(i64),
}

impl Formula {
    pub fn valid(&self, state: &State) -> bool {
        self.prefetch.valid(state)
            && matches!(self.prefetch.query, Input::Vector(_))
            && self.prefetch.offset == 0
            && !self.prefetch.with_data
            && self.limit > 0
    }

    pub(super) fn scores(&self, state: &State, metric: Metric) -> Scores {
        let mut candidates = self.prefetch.scores(state, metric);
        metric.best_first(&mut candidates);
        candidates.truncate(self.prefetch.limit.into());
        for (key, score) in &mut candidates {
            let payload = &state.rows[key].payload;
            let tagged = payload.tag.as_ref() == Some(&self.tag);
            let rank = payload.rank.unwrap_or(self.rank.into());
            *score = (f64::from(*score) + if tagged { 3.0 } else { 0.0 } + rank as f64) as f32;
        }
        candidates
    }
}

impl Recommend {
    /// Example scores are whole numbers under the dot product, on vectors the
    /// storage keeps as sent.
    pub fn valid(&self, state: &State, metric: Metric) -> bool {
        let stored = |input: &Input| match input {
            Input::Vector(v) => matches!(v, Vector::Dense(_)),
            Input::ById { id } => state
                .rows
                .get(id)
                .is_some_and(|r| matches!(r.vectors.get(&self.space), Some(Vector::Dense(_)))),
        };
        metric == Metric::Dot
            && state.active(self.space)
            && self.space != Space::Sparse
            && (self.space != Space::Main || state.storage.requantizable())
            && (self.space != Space::Main || state.layout != Layout::Multi)
            && !self.positive.is_empty()
            && self.positive.iter().chain(&self.negative).all(stored)
            && self.filter.as_ref().is_none_or(|f| f.valid(state, 0))
            && self.limit > 0
    }

    pub(super) fn scores(&self, state: &State) -> Scores {
        let examples = |inputs: &[Input]| -> Vec<[f32; 3]> {
            let vector = |input: &Input| match input {
                Input::Vector(v) => dense(*v),
                Input::ById { id } => dense(state.rows[id].vectors[&self.space]),
            };
            inputs.iter().map(vector).collect()
        };
        let (positive, negative) = (examples(&self.positive), examples(&self.negative));
        let named = |key| {
            let mut inputs = self.positive.iter().chain(&self.negative);
            inputs.any(|input| matches!(input, Input::ById { id } if *id == key))
        };
        let rows = state.selected(self.filter.as_ref()).into_iter();
        rows.filter(|row| !named(row.id))
            .filter_map(|row| {
                let v = dense(*row.vectors.get(&self.space)?);
                Some((row.id, self.strategy.score(&positive, &negative, v)))
            })
            .collect()
    }
}

impl Strategy {
    fn score(self, positive: &[[f32; 3]], negative: &[[f32; 3]], v: [f32; 3]) -> f32 {
        let dots = |examples: &[[f32; 3]]| -> Vec<f32> {
            let dot = |e: &[f32; 3]| e.iter().zip(v).map(|(a, b)| a * b).sum();
            examples.iter().map(dot).collect()
        };
        let (positive, negative) = (dots(positive), dots(negative));
        let mean = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
        let best = |s: &[f32]| s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sigmoid = |x: f32| 0.5 * (x / (1.0 + x.abs()) + 1.0);
        match self {
            // The dot product with 2 * mean(positive) - mean(negative).
            Self::Average if negative.is_empty() => mean(&positive),
            Self::Average => 2.0 * mean(&positive) - mean(&negative),
            Self::Sum => positive.iter().sum::<f32>() - negative.iter().sum::<f32>(),
            Self::Best if best(&positive) > best(&negative) => sigmoid(best(&positive)),
            Self::Best => -sigmoid(best(&negative)),
        }
    }
}

fn dense(v: Vector) -> [f32; 3] {
    let Vector::Dense(v) = v else {
        unreachable!("valid keeps to dense examples")
    };
    v.map(f32::from)
}

/// A prefetch cutoff determines eligibility before the final scoring pass.
/// Keep whole tie groups at the cutoff so the candidate set is unambiguous.
impl Search {
    fn candidates(&self, state: &State, metric: Metric) -> Vec<(Id, f32)> {
        let mut scores = self.scores(state, metric);
        metric.best_first(&mut scores);
        scores
    }

    pub fn complete_limit(&self, state: &State, metric: Metric) -> usize {
        let scores = self.candidates(state, metric);
        let mut end = usize::from(self.limit);
        while end < scores.len() && end > 0 && (scores[end].1 - scores[end - 1].1).abs() <= 1e-6 {
            end += 1;
        }
        end
    }

    pub fn reranked(&self, state: &State, metric: Metric, rescore: &Search) -> Vec<(Id, f32)> {
        let candidates: BTreeSet<_> = self
            .candidates(state, metric)
            .into_iter()
            .take(self.limit.into())
            .map(|r| r.0)
            .collect();
        rescore
            .scores(state, metric)
            .into_iter()
            .filter(|(k, _)| candidates.contains(k))
            .collect()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::state::{Payload, Row};
    use super::*;

    pub fn state(rows: &[(Id, i8, Option<&str>, Option<i64>)]) -> State {
        let mut state = State::default();
        for &(id, x, tag, rank) in rows {
            let payload = Payload {
                tag: tag.map(Into::into),
                rank,
                ..Payload::default()
            };
            let vectors = [(Space::Main, Vector::Dense([x, 1, 0]))].into();
            state.rows.insert(
                id,
                Row {
                    id,
                    vectors,
                    payload,
                },
            );
        }
        state
    }

    pub fn search(limit: u8) -> Search {
        Search {
            space: Space::Main,
            query: Input::Vector(Vector::Dense([1, 0, 0])),
            filter: None,
            limit,
            offset: 0,
            threshold: None,
            with_data: false,
        }
    }

    #[test]
    fn a_formula_scores_only_what_the_prefetch_kept() {
        let state = state(&[
            (1, 5, None, Some(-9)),
            (2, 4, Some("red"), None),
            (3, 1, None, Some(99)),
        ]);
        let formula = Formula {
            prefetch: search(2),
            tag: "red".into(),
            rank: 7,
            limit: 5,
        };
        assert_eq!(formula.scores(&state, Metric::Dot), [(1, -4.0), (2, 14.0)]);
    }

    #[test]
    fn strategies_score_as_qdrant_documents_them() {
        let (p, n) = ([[4., 0., 0.], [2., 0., 0.]], [[0., 1., 0.]]);
        let v = [1., 2., 0.];
        assert_eq!(Strategy::Average.score(&p, &n, v), 4.0);
        assert_eq!(Strategy::Average.score(&p, &[], v), 3.0);
        assert_eq!(Strategy::Sum.score(&p, &n, v), 4.0);
        assert_eq!(Strategy::Best.score(&p, &n, v), 0.9);
        assert_eq!(Strategy::Best.score(&n, &p, v), -0.9);
    }
}
