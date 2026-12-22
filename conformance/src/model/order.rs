//! Ordered scroll has no ID cursor. Resume inclusively at the last value
//! and exclude all rows already returned, including earlier pages of a tie.
use super::failure::{Phase, Violation, invariant, status};
use super::response::check_row;
use super::rpc::{Collection, filter, id};
use super::state::{Direction, Id, Metric, Order, State};
use anyhow::{Context, Result};
use qdrant_client::qdrant as q;
use std::collections::BTreeSet;

impl Order {
    pub fn expected(&self, state: &State) -> Vec<(Id, i16)> {
        let mut rows: Vec<_> = state
            .selected(self.filter.as_ref())
            .into_iter()
            .filter_map(|row| Some((row.id, row.payload.rank?)))
            .filter(|&(_, v)| {
                self.start.is_none_or(|bound| match self.direction {
                    Direction::Asc => v >= bound,
                    Direction::Desc => v <= bound,
                })
            })
            .collect();
        rows.sort_by_key(|r| r.1);
        if self.direction == Direction::Desc {
            rows.reverse();
        }
        rows
    }

    pub(super) fn request(&self, start: Option<i16>) -> q::OrderBy {
        q::OrderBy {
            key: "rank".into(),
            direction: Some(match self.direction {
                Direction::Asc => q::Direction::Asc,
                Direction::Desc => q::Direction::Desc,
            } as i32),
            start_from: start.map(|v| q::StartFrom {
                value: Some(q::start_from::Value::Integer(v.into())),
            }),
        }
    }
}

struct OrderedRows<'a> {
    state: &'a State,
    metric: Metric,
    expected: Vec<(Id, i16)>,
    seen: BTreeSet<Id>,
}

impl OrderedRows<'_> {
    fn page(&mut self, got: Vec<q::RetrievedPoint>, limit: usize) -> Result<()> {
        let count = (self.expected.len() - self.seen.len()).min(limit);
        invariant!(
            "ordered page length",
            got.len() == count,
            "expected {count} ordered rows, got {}",
            got.len()
        );
        for p in got {
            let rank = self.expected[self.seen.len()].1;
            let &(key, own) = self
                .expected
                .iter()
                .find(|(k, _)| p.id == Some(id(*k)))
                .with_context(|| format!("ineligible ordered ID {:?}", p.id))
                .context(Violation("ineligible ordered ID"))?;
            invariant!(
                "duplicate ordered ID",
                self.seen.insert(key),
                "repeated ordered ID {key}"
            );
            invariant!(
                "order value",
                rank == own
                    && p.order_value.and_then(|v| v.variant)
                        == Some(q::order_value::Variant::Int(rank.into())),
                "slot {key} expected rank {rank}, stored {own}, returned {:?}",
                p.order_value
            );
            check_row(&self.state.rows[&key], p, self.metric, self.state.storage)?;
        }
        Ok(())
    }
}

pub(super) fn check_first(
    state: &State,
    order: &Order,
    points: Vec<q::RetrievedPoint>,
) -> Result<()> {
    OrderedRows {
        state,
        metric: Metric::Dot,
        expected: order.expected(state),
        seen: BTreeSet::new(),
    }
    .page(points, order.page.into())
}

impl Collection<'_> {
    pub async fn check_order(&self, state: &State, order: &Order) -> Result<()> {
        let mut rows = OrderedRows {
            state,
            metric: self.metric,
            expected: order.expected(state),
            seen: BTreeSet::new(),
        };
        let limit = usize::from(order.page);
        let mut request = q::QueryPointsBuilder::new(self.name)
            .query(q::Query::new_order_by(order.request(order.start)))
            .with_payload(true)
            .with_vectors(true)
            .limit(order.page.into());
        if let Some(pred) = &order.filter {
            request = request.filter(filter(pred));
        }
        let result = self.client.query(request).await;
        if state.rank_index {
            let points = result
                .context(Phase::OrderQuery)?
                .result
                .into_iter()
                .map(|p| q::RetrievedPoint {
                    id: p.id,
                    order_value: p.order_value,
                    payload: p.payload,
                    vectors: p.vectors,
                    ..Default::default()
                })
                .collect();
            rows.page(points, limit).context(Phase::OrderQuery)?;
        } else {
            status(result, 3).context(Phase::OrderQuery)?;
        }
        rows.seen.clear();
        let mut start = order.start;
        loop {
            let mut request = q::ScrollPointsBuilder::new(self.name)
                .order_by(order.request(start))
                .limit(order.page.into())
                .with_payload(true)
                .with_vectors(true);
            let mut conditions = order.filter.as_ref().map(filter).unwrap_or_default();
            if !rows.seen.is_empty() {
                conditions
                    .must_not
                    .push(q::Condition::has_id(rows.seen.iter().copied().map(id)));
            }
            if order.filter.is_some() || !rows.seen.is_empty() {
                request = request.filter(conditions);
            }
            let page = self.client.scroll(request).await;
            if !state.rank_index {
                return status(page, 3).context(Phase::OrderScroll);
            }
            let page = page.context(Phase::OrderScroll)?;
            if let Some(cursor) = page.next_page_offset {
                return Err(
                    anyhow::anyhow!("unexpected ID cursor {cursor:?} in ordered scroll")
                        .context(Violation("ordered cursor"))
                        .context(Phase::OrderScroll),
                );
            }
            let last = page.result.len() < limit;
            rows.page(page.result, limit).context(Phase::OrderScroll)?;
            if last {
                return Ok(());
            }
            start = Some(rows.expected[rows.seen.len() - 1].1);
        }
    }
}

#[test]
fn tied_rows_can_swap_but_cannot_repeat_or_forge_their_order_value() {
    use super::state::{Payload, Row};
    let mut state = State::default();
    for key in [1, 2] {
        state.rows.insert(
            key,
            Row {
                id: key,
                vectors: Default::default(),
                payload: Payload {
                    rank: Some(3),
                    ..Default::default()
                },
            },
        );
    }
    let point = |key, value| q::RetrievedPoint {
        id: Some(id(key)),
        payload: std::collections::HashMap::from([("rank".into(), 3_i64.into())]),
        order_value: Some(q::OrderValue {
            variant: Some(q::order_value::Variant::Int(value)),
        }),
        ..Default::default()
    };
    let mut bad_payload = point(1, 3);
    bad_payload.payload.clear();
    for (second, violation) in [
        (point(1, 3), None),
        (point(2, 3), Some("duplicate ordered ID")),
        (point(1, 4), Some("order value")),
        (point(3, 3), Some("ineligible ordered ID")),
        (bad_payload, Some("rank")),
    ] {
        let mut rows = OrderedRows {
            state: &state,
            metric: Metric::Dot,
            expected: vec![(1, 3), (2, 3)],
            seen: BTreeSet::new(),
        };
        rows.page(vec![point(2, 3)], 1).unwrap();
        let failure = rows.page(vec![second], 1).err();
        assert_eq!(
            failure.map(|e| *e.downcast_ref::<Violation>().unwrap()),
            violation.map(Violation)
        );
    }
}
