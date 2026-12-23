//! Send grouped, formula and recommendation queries and check the replies.
use super::failure::{Phase, Violation, invariant};
use super::response::{best_first, check_top, matched};
use super::rpc::{Collection, Requests, id, query_input};
use super::scores::{GroupValue, Scores};
use super::state::{Formula, GroupKey, Groups, Input, Metric, Recommend, State, Strategy};
use anyhow::{Context, Result};
use qdrant_client::qdrant as q;
use std::collections::HashMap;

/// What Qdrant answers when the request leaves them out. `points.proto` says
/// the reverse, 3 groups of 10.
const DEFAULT_GROUPS: u8 = 10;
const DEFAULT_GROUP_SIZE: u8 = 3;

/// How to compare scores that take divisions or a wide sum to compute: the
/// higher the better, equal up to rounding.
const ROUNDED: Metric = Metric::Cosine;

impl GroupValue {
    fn of(id: Option<&q::GroupId>) -> Option<Self> {
        match id?.kind.as_ref()? {
            q::group_id::Kind::StringValue(s) => Some(Self::Tag(s.clone())),
            q::group_id::Kind::IntegerValue(n) => Some(Self::Rank(*n)),
            q::group_id::Kind::UnsignedValue(n) => i64::try_from(*n).ok().map(Self::Rank),
        }
    }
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
    let mut seen = std::collections::BTreeSet::new();
    let mut found = Vec::new();
    for group in got {
        let (kind, scores) = GroupValue::of(group.id.as_ref())
            .and_then(|kind| members.get_key_value(&kind))
            .with_context(|| format!("group {:?}", group.id))
            .context(Violation("unknown group"))?;
        invariant!("repeated group", seen.insert(kind), "{kind:?}");
        // The ledger can excuse a group's place, not what a group holds.
        matched(metric, scores, &group.hits).with_context(|| format!("group {kind:?}"))?;
        found.push((kind, scores));
    }
    invariant!(
        "group surplus",
        got.len() <= count,
        "expected {count} of {:?}, got {seen:?}",
        members.keys()
    );
    invariant!(
        "group count",
        got.len() == count,
        "expected {count} of {:?}, got {seen:?}",
        members.keys()
    );
    let mut best: Scores = members.values().map(|m| m[0]).collect();
    metric.best_first(&mut best);
    let size = groups.size.unwrap_or(DEFAULT_GROUP_SIZE);
    let leads = got.iter().filter_map(|g| g.hits.first()).map(|h| h.score);
    let ordered = best_first(metric, leads);
    for (place, (group, (kind, scores))) in got.iter().zip(found).enumerate() {
        let level = (scores[0].1 - best[place].1).abs() <= 1e-6;
        invariant!(
            "group order",
            level || ordered,
            "groups out of order: {got:?}"
        );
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
    use super::super::scores::tests::{search, state};
    use super::super::state::Id;
    use super::*;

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
        let fails = |got: &[_]| {
            let e = check(got).unwrap_err();
            e.downcast_ref::<Violation>().unwrap().0
        };
        assert_eq!(fails(&reply(9)), "group count");
        assert_eq!(fails(&reply(11)), "group surplus");
        let mut swapped = reply(10);
        swapped.swap(0, 1);
        assert_eq!(fails(&swapped), "group order");
        // The best group missed: every other one moves up.
        let missed: Vec<_> = reply(11).split_off(1);
        assert_eq!(fails(&missed), "group rank");
        let mut doubled = missed;
        let hit = doubled[0].hits[0].clone();
        doubled[0].hits.push(hit);
        assert_eq!(fails(&doubled), "duplicate hit");
    }
}
