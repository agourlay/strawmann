//! Enumerate the legal orders of two or three handlers. Check real-time
//! precedence before comparing responses and resulting state.
use super::{
    Reply, Request, Round, State,
    audit::{Coverage, Execution},
};
use anyhow::{Result, ensure};

pub(super) fn check(
    state: &State,
    exists: bool,
    order: &[Execution],
    round: &Round,
    replies: &[Reply],
    coverage: &mut Coverage,
) -> Result<(State, bool)> {
    let candidates: &[&[usize]] = match order {
        [_, _] => &[&[0, 1], &[1, 0]],
        [_, _, _] => &[
            &[0, 1, 2],
            &[0, 2, 1],
            &[1, 0, 2],
            &[1, 2, 0],
            &[2, 0, 1],
            &[2, 1, 0],
        ],
        _ => anyhow::bail!("expected two or three handler intervals"),
    };
    let overlap = order.windows(2).any(|p| p[1].at_ms < p[0].end_ms);
    let drops = round.calls.iter().any(|c| c.request == Request::Drop);
    if overlap {
        coverage.overlap += 1;
        coverage.drop_overlap += usize::from(drops);
        if order.len() == 3 && order[2].at_ms < order[0].end_ms.min(order[1].end_ms) {
            coverage.triple += 1;
        }
    }
    // Outside a drop race an acquired handler runs from the first
    // resume through snapshot/commit without yielding. A held collection
    // can outlive a registry drop, so only interval precedence applies there.
    let before = |a: &Execution, b: &Execution| {
        a.end_ms < b.at_ms
            || (!drops && a.acquired_ms.unwrap_or(a.at_ms) < b.acquired_ms.unwrap_or(b.at_ms))
    };
    let trial = |indices: &[usize]| -> Result<(State, bool)> {
        let mut rows = state.clone();
        let mut present = exists;
        for &idx in indices {
            let op = &order[idx];
            let call = &round.calls[op.slot];
            let reply = &replies[op.slot];
            match &call.request {
                Request::Recreate => {
                    ensure!(!present, "duplicate create");
                    present = true;
                }
                Request::Drop => {
                    ensure!(present, "missing collection on drop");
                    present = false;
                }
                Request::Scroll | Request::Upsert(_) if !present => {
                    ensure!(
                        reply.delivered && reply.status == 5 && reply.body.is_empty(),
                        "expected missing collection"
                    );
                    continue;
                }
                Request::Scroll | Request::Upsert(_) => {}
                Request::Model(_)
                | Request::Create
                | Request::Delete(_)
                | Request::Query
                | Request::TimedQuery
                | Request::Limit(_) => anyhow::bail!("unsupported concurrent call"),
            }
            call.check(&mut rows, reply, op.elapsed_ms)?;
        }
        Ok((rows, present))
    };
    let mut accepted = None;
    let mut last_error = None;
    for (i, indices) in candidates.iter().enumerate() {
        if indices.iter().enumerate().any(|(j, &index)| {
            indices[..j]
                .iter()
                .any(|&prior| before(&order[index], &order[prior]))
        }) {
            continue;
        }
        match trial(indices) {
            Ok(next) => {
                if let Some(state) = &accepted {
                    ensure!(*state == next, "ambiguous post-state");
                } else {
                    coverage.reversed_linearization += usize::from(i > 0);
                    accepted = Some(next);
                }
            }
            Err(err) => last_error = Some(err),
        }
    }
    accepted
        .ok_or_else(|| last_error.unwrap_or_else(|| anyhow::anyhow!("no legal execution order")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dss::Mode;
    use prost::Message;
    use qdrant_client::qdrant as q;

    #[test]
    fn three_overlapping_handlers_preserve_snapshot_and_last_writer() {
        let round = Round::case(
            Mode::Foreground,
            [
                Request::Upsert(vec![(2, 7)]),
                Request::Upsert(vec![(2, 9)]),
                Request::Scroll,
            ],
        );
        let mut ops = [0, 1, 2].map(|slot| Execution {
            slot,
            elapsed_ms: 10,
            at_ms: slot as u32 + 1,
            end_ms: 12 - slot as u32,
            acquired_ms: Some(7 - slot as u32),
        });
        let replies = [0, 1, 2].map(|slot| Reply {
            delivered: true,
            status: 0,
            body: if slot == 2 {
                q::ScrollResponse {
                    time: 0.01,
                    ..Default::default()
                }
                .encode_to_vec()
            } else {
                q::PointsOperationResponse {
                    time: 0.01,
                    result: Some(q::UpdateResult {
                        status: q::UpdateStatus::Completed.into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                }
                .encode_to_vec()
            },
        });
        let mut coverage = Coverage::default();
        let (after, _) = check(
            &State::default(),
            true,
            &ops,
            &round,
            &replies,
            &mut coverage,
        )
        .unwrap();
        assert_eq!(coverage.triple, 1);
        assert_eq!(after.rows[&2].payload.rank, Some(7));
        ops[0].acquired_ms = Some(4);
        assert!(
            check(
                &State::default(),
                true,
                &ops,
                &round,
                &replies,
                &mut coverage
            )
            .is_err()
        );
    }

    #[test]
    fn a_stale_read_is_legal_only_while_it_overlaps_the_write() {
        let round = Round::case(
            Mode::Foreground,
            [Request::Upsert(vec![(1, 3)]), Request::Scroll],
        );
        let mut ops = [
            Execution {
                slot: 0,
                elapsed_ms: 5,
                at_ms: 3,
                end_ms: 6,
                acquired_ms: Some(5),
            },
            Execution {
                slot: 1,
                elapsed_ms: 2,
                at_ms: 4,
                end_ms: 4,
                acquired_ms: None,
            },
        ];
        let replies = [
            Reply {
                delivered: true,
                status: 0,
                body: q::PointsOperationResponse {
                    time: 0.005,
                    result: Some(q::UpdateResult {
                        status: q::UpdateStatus::Completed.into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                }
                .encode_to_vec(),
            },
            Reply {
                delivered: true,
                status: 0,
                body: q::ScrollResponse {
                    time: 0.002,
                    ..Default::default()
                }
                .encode_to_vec(),
            },
        ];
        let mut coverage = Coverage::default();
        let (after, _) = check(
            &State::default(),
            true,
            &ops,
            &round,
            &replies,
            &mut coverage,
        )
        .unwrap();
        assert_eq!(after.rows.len(), 1);
        assert_eq!(coverage.reversed_linearization, 1);
        ops[1].at_ms = 5;
        ops[1].end_ms = 5;
        ops[0].acquired_ms = Some(4);
        assert!(
            check(
                &State::default(),
                true,
                &ops,
                &round,
                &replies,
                &mut coverage
            )
            .is_err()
        );
        ops[1].at_ms = 8;
        ops[1].end_ms = 8;
        assert!(
            check(
                &State::default(),
                true,
                &ops,
                &round,
                &replies,
                &mut coverage
            )
            .is_err()
        );
    }
}
