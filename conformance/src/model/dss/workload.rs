//! An independent row model linearized at handler execution. Replies may
//! drain in a different order or be suppressed entirely by cancellation.
use super::super::{
    response::{check_row, check_top},
    rpc::{id, point},
    state::{Change, Input, Metric, Mode, Op, Payload, Row, Search, Space, State, Target, Vector},
};
use anyhow::{Result, ensure};
use prost::Message;
use qdrant_client::qdrant as q;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const NAME: &str = "dss";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Request {
    Model(Box<super::features::Probe>),
    Create,
    Upsert(Vec<(u8, i8)>),
    Delete(u8),
    Scroll,
    Query,
    TimedQuery,
    Limit(bool),
    Drop,
    Recreate,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Fault {
    None,
    Reset,
    Disconnect,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Call {
    pub request: Request,
    pub fault: Fault,
    pub stall: bool,
}

#[derive(Deserialize)]
pub(super) struct Reply {
    pub delivered: bool,
    pub status: u32,
    pub body: Vec<u8>,
}

fn rows(points: &[(u8, i8)]) -> Vec<Row> {
    points
        .iter()
        .map(|&(id, value)| Row {
            id,
            vectors: [(Space::Main, Vector::Dense([value, 1, 0]))].into(),
            payload: Payload {
                rank: Some(value.into()),
                ..Default::default()
            },
        })
        .collect()
}

fn search() -> Search {
    Search {
        space: Space::Main,
        query: Input::Vector(Vector::Dense([1, 0, 0])),
        limit: 6,
        offset: 0,
        filter: None,
        threshold: None,
        with_data: false,
    }
}

impl Call {
    pub fn new(request: Request) -> Self {
        Self {
            request,
            fault: Fault::None,
            stall: false,
        }
    }

    pub fn wire(&self) -> Value {
        let (method, body) = match &self.request {
            Request::Model(p) => p.wire(),
            Request::Drop => (
                "drop",
                q::DeleteCollectionBuilder::new(NAME)
                    .build()
                    .encode_to_vec(),
            ),
            Request::Limit(enabled) => (
                "limit",
                q::UpdateCollection {
                    collection_name: NAME.into(),
                    strict_mode_config: Some(q::StrictModeConfig {
                        enabled: Some(*enabled),
                        write_rate_limit: Some(1),
                        ..Default::default()
                    }),
                    ..Default::default()
                }
                .encode_to_vec(),
            ),
            Request::Create | Request::Recreate => {
                let mut vectors = q::VectorsConfigBuilder::default();
                vectors.add_named_vector_params(
                    "main",
                    q::VectorParamsBuilder::new(3, q::Distance::Dot),
                );
                let create = q::CreateCollectionBuilder::new(NAME)
                    .vectors_config(vectors)
                    .hnsw_config(
                        q::HnswConfigDiffBuilder::default()
                            .m(16)
                            .full_scan_threshold(0),
                    )
                    .build();
                (
                    if self.request == Request::Create {
                        "create"
                    } else {
                        "recreate"
                    },
                    create.encode_to_vec(),
                )
            }
            Request::Upsert(points) => (
                "upsert",
                q::UpsertPoints {
                    collection_name: NAME.into(),
                    wait: Some(true),
                    points: rows(points).iter().map(point).collect(),
                    ..Default::default()
                }
                .encode_to_vec(),
            ),
            Request::Delete(key) => (
                "delete",
                q::DeletePoints {
                    collection_name: NAME.into(),
                    wait: Some(true),
                    points: Some(vec![id(*key)].into()),
                    ..Default::default()
                }
                .encode_to_vec(),
            ),
            Request::Scroll => (
                "scroll",
                q::ScrollPointsBuilder::new(NAME)
                    .with_payload(true)
                    .with_vectors(true)
                    .limit(64)
                    .build()
                    .encode_to_vec(),
            ),
            Request::Query | Request::TimedQuery => {
                let mut query = q::QueryPointsBuilder::new(NAME)
                    .using("main")
                    .query(vec![1.0_f32, 0., 0.])
                    .limit(search().limit.into())
                    .params(q::SearchParamsBuilder::default().hnsw_ef(64))
                    .build();
                let method = if self.request == Request::TimedQuery {
                    query.timeout = Some(1);
                    "timed_query"
                } else {
                    "query"
                };
                (method, query.encode_to_vec())
            }
        };
        json!({"method":method, "body":body,"fault":self.fault,"stall":self.stall})
    }

    pub fn check(&self, state: &mut State, reply: &Reply, elapsed_ms: u32) -> Result<()> {
        ensure!(
            reply.delivered == (self.fault == Fault::None),
            "unexpected reply delivery"
        );
        if self.request == Request::TimedQuery && elapsed_ms >= 1000 {
            ensure!(
                reply.status == tonic::Code::DeadlineExceeded as u32 && reply.body.is_empty(),
                "expected deadline exceeded at {elapsed_ms}ms, got status {}",
                reply.status
            );
            return Ok(());
        }
        ensure!(reply.status == 0, "unexpected gRPC status {}", reply.status);
        let body = reply.body.as_slice();
        let seconds = match self.request {
            Request::Model(_) => anyhow::bail!("unexpected model call"),
            Request::Create | Request::Recreate | Request::Drop | Request::Limit(_) => {
                let created = q::CollectionOperationResponse::decode(body)?;
                ensure!(created.result, "create refused");
                created.time
            }
            Request::Upsert(_) | Request::Delete(_) => {
                let response = q::PointsOperationResponse::decode(body)?;
                ensure!(
                    response
                        .result
                        .is_some_and(|r| r.status() == q::UpdateStatus::Completed),
                    "write incomplete"
                );
                response.time
            }
            Request::Scroll => {
                let page = q::ScrollResponse::decode(body)?;
                ensure!(
                    page.next_page_offset.is_none() && page.result.len() == state.rows.len(),
                    "scroll length"
                );
                let mut expected = state.selected(None);
                expected.sort_by_key(|r| (r.id % 2, r.id));
                for (row, got) in expected.into_iter().zip(page.result) {
                    ensure!(got.id == Some(id(row.id)), "scroll ID");
                    check_row(row, got, Metric::Dot, crate::model::state::Storage::Float32)?;
                }
                page.time
            }
            Request::Query | Request::TimedQuery => {
                let top = q::QueryResponse::decode(body)?;
                let probe = search();
                check_top(
                    Metric::Dot,
                    probe.scores(state, Metric::Dot),
                    0,
                    probe.limit.into(),
                    &top.result,
                )?;
                top.time
            }
        };
        // One virtual tick is an exact millisecond. Include queue delay and
        // exclude all publication, flow-control and partial flush events.
        ensure!(
            seconds == f64::from(elapsed_ms) / 1000.0,
            "RPC time {seconds}s, expected {elapsed_ms}ms"
        );
        match &self.request {
            Request::Upsert(points) => state.apply(&Op::Write {
                mode: Mode::Upsert,
                rows: rows(points),
            }),
            Request::Delete(key) => state.apply(&Op::Modify {
                target: Target::Id(*key),
                change: Change::Delete,
            }),
            Request::Model(_) => unreachable!(),
            Request::Drop | Request::Recreate => *state = State::default(),
            Request::Create
            | Request::Limit(_)
            | Request::Scroll
            | Request::Query
            | Request::TimedQuery => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_second_includes_queue_time_but_excludes_reply_delivery() {
        let mut state = State::default();
        let call = Call::new(Request::TimedQuery);
        let mut reply = Reply {
            delivered: true,
            status: 0,
            body: q::QueryResponse {
                time: 0.999,
                ..Default::default()
            }
            .encode_to_vec(),
        };
        call.check(&mut state, &reply, 999).unwrap();
        assert!(call.check(&mut state, &reply, 998).is_err());
        assert!(call.check(&mut state, &reply, 1000).is_err());
        reply.status = 4;
        assert!(call.check(&mut state, &reply, 1000).is_err());
        reply.body.clear();
        assert!(call.check(&mut state, &reply, 999).is_err());
        call.check(&mut state, &reply, 1000).unwrap();
        call.check(&mut state, &reply, 1001).unwrap();
        assert!(
            Call::new(Request::Query)
                .check(&mut state, &reply, 1001)
                .is_err()
        );
    }

    #[test]
    fn cancellation_cannot_hide_a_failed_or_incomplete_write() {
        let mut state = State::default();
        let mut call = Call::new(Request::Upsert(vec![(1, 2)]));
        call.fault = Fault::Reset;
        let mut reply = Reply {
            delivered: false,
            status: 13,
            body: vec![],
        };
        assert!(call.check(&mut state, &reply, 2).is_err());
        reply.status = 0;
        assert!(call.check(&mut state, &reply, 2).is_err());
        assert!(state.rows.is_empty());
        reply.body = q::PointsOperationResponse {
            time: 0.002,
            result: Some(q::UpdateResult {
                status: q::UpdateStatus::Completed.into(),
                ..Default::default()
            }),
            ..Default::default()
        }
        .encode_to_vec();
        call.check(&mut state, &reply, 2).unwrap();
        assert_eq!(state.rows.len(), 1);
    }
}
