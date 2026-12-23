//! Grouped, formula and recommendation queries over the reference rows.
use super::failure::{Phase, Violation, invariant};
use super::response::check_top;
use super::rpc::{Collection, Requests, id, query_input};
use super::state::{
    Formula, GroupKey, Groups, Id, Input, Layout, Metric, Recommend, Space, State, Strategy, Vector,
};
use anyhow::{Context, Result};
use qdrant_client::qdrant as q;
use std::collections::{BTreeMap, HashMap};

/// What Qdrant answers when the request leaves them out. `points.proto` says
/// the reverse, 3 groups of 10.
const DEFAULT_GROUPS: u8 = 10;
const DEFAULT_GROUP_SIZE: u8 = 3;

/// How to compare scores that take divisions or a wide sum to compute: the
/// higher the better, equal up to rounding.
const ROUNDED: Metric = Metric::Cosine;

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

impl GroupValue {
    fn of(id: Option<&q::GroupId>) -> Option<Self> {
        match id?.kind.as_ref()? {
            q::group_id::Kind::StringValue(s) => Some(Self::Tag(s.clone())),
            q::group_id::Kind::IntegerValue(n) => Some(Self::Rank(*n)),
            q::group_id::Kind::UnsignedValue(n) => i64::try_from(*n).ok().map(Self::Rank),
        }
    }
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

fn expression(variant: q::expression::Variant) -> q::Expression {
    q::Expression {
        variant: Some(variant),
    }
}

impl Requests<'_> {
    pub fn groups(&self, groups: &Groups) -> q::QueryPointGroups {
        let search = self.query(&groups.search);
        q::QueryPointGroups {
            collection_name: search.collection_name,
            query: search.query,
            using: search.using,
            filter: search.filter,
            params: search.params,
            score_threshold: search.score_threshold,
            limit: search.limit.filter(|_| !groups.default_limit),
            group_size: groups.size.map(u64::from),
            group_by: match groups.by {
                GroupKey::Tag => "tag".into(),
                GroupKey::Rank => "rank".into(),
            },
            ..Default::default()
        }
    }

    pub fn formula(&self, formula: &Formula) -> q::QueryPoints {
        use q::expression::Variant;
        let tagged = q::MultExpression {
            mult: vec![
                expression(Variant::Constant(3.0)),
                expression(Variant::Condition(q::Condition::matches(
                    "tag",
                    formula.tag.clone(),
                ))),
            ],
        };
        let sum = q::SumExpression {
            sum: vec![
                expression(Variant::Variable("$score".into())),
                expression(Variant::Mult(tagged)),
                expression(Variant::Variable("rank".into())),
            ],
        };
        let query = q::Query::new_formula(q::Formula {
            expression: Some(expression(Variant::Sum(sum))),
            defaults: HashMap::from([("rank".into(), i64::from(formula.rank).into())]),
        });
        q::QueryPoints {
            collection_name: self.name.into(),
            prefetch: vec![self.prefetch(&formula.prefetch)],
            query: Some(query),
            limit: Some(formula.limit.into()),
            ..Default::default()
        }
    }

    pub fn recommend(&self, recommend: &Recommend) -> q::QueryPoints {
        let inputs = |inputs: &[Input]| {
            let input = |input: &Input| match input {
                Input::Vector(v) => query_input(*v),
                Input::ById { id: key } => q::VectorInput::new_id(id(*key)),
            };
            inputs.iter().map(input).collect()
        };
        let strategy = match recommend.strategy {
            Strategy::Average => q::RecommendStrategy::AverageVector,
            Strategy::Best => q::RecommendStrategy::BestScore,
            Strategy::Sum => q::RecommendStrategy::SumScores,
        };
        q::QueryPoints {
            collection_name: self.name.into(),
            query: Some(q::Query::new_recommend(q::RecommendInput {
                positive: inputs(&recommend.positive),
                negative: inputs(&recommend.negative),
                strategy: Some(strategy as i32),
            })),
            using: Some(recommend.space.name().into()),
            filter: recommend.filter.as_ref().map(super::rpc::filter),
            params: Some(q::SearchParamsBuilder::default().exact(true).build()),
            limit: Some(recommend.limit.into()),
            ..Default::default()
        }
    }
}

/// Any of several tied groups may take the last place, and any of several tied
/// members, but the scores at each place are the model's.
fn check_groups(
    groups: &Groups,
    metric: Metric,
    state: &State,
    got: &[q::PointGroup],
) -> Result<()> {
    let members = groups.members(state, metric);
    let limit = if groups.default_limit {
        DEFAULT_GROUPS
    } else {
        groups.search.limit
    };
    let count = members.len().min(limit.into());
    invariant!(
        "group count",
        got.len() == count,
        "expected {count} of {:?}, got {:?}",
        members.keys(),
        got.iter().map(|g| &g.id).collect::<Vec<_>>()
    );
    let mut best: Scores = members.values().map(|m| m[0]).collect();
    metric.best_first(&mut best);
    let mut seen = std::collections::BTreeSet::new();
    let size = groups.size.unwrap_or(DEFAULT_GROUP_SIZE);
    for (place, group) in got.iter().enumerate() {
        let (kind, scores) = GroupValue::of(group.id.as_ref())
            .and_then(|kind| members.get_key_value(&kind))
            .with_context(|| format!("group {:?}", group.id))
            .context(Violation("unknown group"))?;
        invariant!("repeated group", seen.insert(kind), "{kind:?}");
        let level = (scores[0].1 - best[place].1).abs() <= 1e-6;
        invariant!(
            "group rank",
            level,
            "place {place} is {kind:?} with {}, expected {}",
            scores[0].1,
            best[place].1
        );
        check_top(metric, scores.clone(), 0, size.into(), &group.hits)
            .with_context(|| format!("group {kind:?}"))?;
    }
    Ok(())
}

impl Collection<'_> {
    pub async fn check_groups(&self, state: &State, groups: &Groups) -> Result<()> {
        let request = self.requests().groups(groups);
        let result = self.client.query_groups(request).await?.result;
        let got = result.context("missing groups")?.groups;
        check_groups(groups, self.metric, state, &got).context(Phase::Search)
    }

    pub async fn check_formula(&self, state: &State, formula: &Formula) -> Result<()> {
        let request = self.requests().formula(formula);
        let hits = self.client.query(request).await?.result;
        let scores = formula.scores(state, self.metric);
        check_top(ROUNDED, scores, 0, formula.limit.into(), &hits)
            .map(drop)
            .context(Phase::Search)
    }

    pub async fn check_recommend(&self, state: &State, recommend: &Recommend) -> Result<()> {
        let request = self.requests().recommend(recommend);
        let hits = self.client.query(request).await?.result;
        check_top(
            ROUNDED,
            recommend.scores(state),
            0,
            recommend.limit.into(),
            &hits,
        )
        .map(drop)
        .context(Phase::Search)
    }
}

#[cfg(test)]
mod tests {
    use super::super::state::{Payload, Row, Search};
    use super::*;

    fn state(rows: &[(Id, i8, Option<&str>, Option<i64>)]) -> State {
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

    fn search(limit: u8) -> Search {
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

    fn group(rank: i64, hits: &[(Id, f32)]) -> q::PointGroup {
        let hit = |&(key, score): &(Id, f32)| q::ScoredPoint {
            id: Some(id(key)),
            score,
            ..Default::default()
        };
        q::PointGroup {
            id: Some(q::GroupId {
                kind: Some(q::group_id::Kind::IntegerValue(rank)),
            }),
            hits: hits.iter().map(hit).collect(),
            lookup: None,
        }
    }

    #[test]
    fn an_absent_group_limit_means_ten_groups_of_three() {
        let rows: Vec<_> = (0..11)
            .map(|i| (i, 20 - i as i8, None, Some(i.into())))
            .collect();
        let state = state(&rows);
        let groups = Groups {
            search: search(1),
            by: GroupKey::Rank,
            default_limit: true,
            size: None,
        };
        let reply = |n: u8| -> Vec<_> {
            (0..n)
                .map(|i| group(i.into(), &[(i, f32::from(20 - i))]))
                .collect()
        };
        let check = |got: &[_]| check_groups(&groups, Metric::Dot, &state, got);
        check(&reply(10)).unwrap();
        for n in [3, 9, 11] {
            assert!(check(&reply(n)).is_err());
        }
        let mut swapped = reply(10);
        swapped.swap(0, 1);
        assert!(check(&swapped).is_err());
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
