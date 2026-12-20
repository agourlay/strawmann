//! Enumerate both serializations of a two-handler interval. The workload
//! pairs a read and a mutation or a drop and a write. In both cases all
//! legal orders must converge on one post-state.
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
    let [a, b] = order else {
        anyhow::bail!("expected two handler intervals")
    };
    let overlap = b.at_ms <= a.end_ms;
    if overlap {
        coverage.overlap += 1;
        if round.calls.iter().any(|c| c.request == Request::Drop) {
            coverage.drop_overlap += 1;
        }
    }
    let trial = |ops: [&Execution; 2]| -> Result<(State, bool)> {
        let mut rows = state.clone();
        let mut present = exists;
        for op in ops {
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
                Request::Create
                | Request::Delete(_)
                | Request::Query
                | Request::TimedQuery
                | Request::Limit(_) => anyhow::bail!("unsupported concurrent call"),
            }
            call.check(&mut rows, reply, op.elapsed_ms)?;
        }
        Ok((rows, present))
    };
    let forward = trial([a, b]);
    if !overlap {
        return forward;
    }
    let reverse = trial([b, a]);
    // The acquired checkpoint resumes directly into the read or mutation.
    // No yield is possible before encoding or commit. A nested operation
    // must therefore observe the side of that boundary it actually ran on.
    // A drop is different: a held handle outlives removal from the registry.
    if round
        .calls
        .iter()
        .all(|c| matches!(c.request, Request::Scroll | Request::Upsert(_)))
    {
        let acquired = a
            .acquired_ms
            .ok_or_else(|| anyhow::anyhow!("missing acquisition"))?;
        if b.at_ms < acquired {
            ensure!(
                reverse.is_ok(),
                "result contradicts operation before snapshot or commit"
            );
        } else {
            ensure!(
                forward.is_ok(),
                "result contradicts operation after snapshot or commit"
            );
        }
    }
    match (forward, reverse) {
        (Ok(left), Ok(right)) => {
            ensure!(left == right, "ambiguous post-state");
            Ok(left)
        }
        (Ok(next), Err(_)) => Ok(next),
        (Err(_), Ok(next)) => {
            coverage.reversed_linearization += 1;
            Ok(next)
        }
        (Err(left), Err(right)) => anyhow::bail!("forward {left:#}, reverse {right:#}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dss::Mode;
    use prost::Message;
    use qdrant_client::qdrant as q;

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
