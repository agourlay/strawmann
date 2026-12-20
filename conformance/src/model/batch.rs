//! The pinned Rust client does not yet expose BatchErrorMode or BatchResult.error.
//! Use its existing prost types for all fields except the two missing extensions.
use super::runner::status;
use super::runner::{Phase, Violation};
use super::state::MissingKind;
use anyhow::{Context, Result, ensure};
use prost::Message;
use qdrant_client::{Qdrant, qdrant as q};
use std::time::Duration;

#[derive(Clone, PartialEq, Message)]
struct Request {
    #[prost(string, tag = "1")]
    collection: String,
    #[prost(message, repeated, tag = "2")]
    queries: Vec<q::QueryPoints>,
    #[prost(int32, tag = "5")]
    on_error: i32,
}
#[derive(Clone, PartialEq, Message)]
struct Reply {
    #[prost(message, repeated, tag = "1")]
    slots: Vec<Slot>,
}
#[derive(Clone, PartialEq, Message)]
struct Slot {
    #[prost(message, repeated, tag = "1")]
    hits: Vec<q::ScoredPoint>,
    #[prost(message, optional, tag = "2")]
    error: Option<QueryError>,
}
#[derive(Clone, PartialEq, Message)]
struct QueryError {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(message, optional, tag = "3")]
    id: Option<q::PointId>,
}

/// Submit identical inputs under both policies. An invalid query must reject
/// the default request, and only its own slot under FailQuery.
pub(super) async fn with_missing(
    client: &Qdrant,
    name: &str,
    mut queries: Vec<q::QueryPoints>,
    index: usize,
    space: &str,
    id: q::PointId,
    kind: MissingKind,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    queries.insert(
        index,
        q::QueryPointsBuilder::new(name)
            .using(space)
            .query(id.clone())
            .limit(1)
            .build(),
    );
    let result = client
        .query_batch(q::QueryBatchPoints {
            collection_name: name.into(),
            query_points: queries.clone(),
            ..Default::default()
        })
        .await;
    status(result, 5).context(Phase::QueryBatch)?;
    let count = queries.len();
    let channel = tonic::transport::Endpoint::from_shared(client.config.uri.clone())?
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(5))
        .connect()
        .await?;
    let mut rpc = tonic::client::Grpc::new(channel);
    rpc.ready().await?;
    let reply = rpc
        .unary(
            tonic::Request::new(Request {
                collection: name.into(),
                queries,
                on_error: 1,
            }),
            tonic::codegen::http::uri::PathAndQuery::from_static("/qdrant.Points/QueryBatch"),
            tonic_prost::ProstCodec::<Request, Reply>::default(),
        )
        .await
        .context(Phase::QueryBatch)?
        .into_inner();
    let expected = match kind {
        MissingKind::Point => QueryError {
            code: 1,
            id: Some(id),
        },
        MissingKind::Vector => QueryError { code: 2, id: None },
    };
    checked_slots(reply.slots, count, index, &expected)
}

fn checked_slots(
    slots: Vec<Slot>,
    count: usize,
    index: usize,
    expected: &QueryError,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    ensure!(
        slots.len() == count,
        "expected {count} query slots, got {}",
        slots.len()
    );
    let mut results = Vec::new();
    for (i, slot) in slots.into_iter().enumerate() {
        if i == index {
            if !slot.hits.is_empty() || slot.error.as_ref() != Some(expected) {
                return Err(anyhow::anyhow!("expected {expected:?}, got {slot:?}")
                    .context(Violation("missing query error"))
                    .context(Phase::BatchItem(i)));
            }
        } else {
            if let Some(error) = slot.error {
                return Err(anyhow::anyhow!("unexpected query error {error:?}")
                    .context(Violation("unexpected query error"))
                    .context(Phase::BatchItem(i)));
            }
            results.push(slot.hits);
        }
    }
    Ok(results)
}

#[test]
fn missing_query_errors_cannot_move_or_masquerade_as_empty_results() {
    let expected = QueryError {
        code: 1,
        id: Some(42_u64.into()),
    };
    let failure = Slot {
        hits: vec![],
        error: Some(expected.clone()),
    };
    let empty = Slot::default();
    let check = |a, b| checked_slots(vec![a, b], 2, 1, &expected);
    assert!(check(empty.clone(), failure.clone()).is_ok());
    assert!(check(empty.clone(), empty.clone()).is_err());
    assert!(check(failure.clone(), empty.clone()).is_err());
    assert!(
        check(
            empty.clone(),
            Slot {
                hits: vec![q::ScoredPoint::default()],
                ..failure.clone()
            }
        )
        .is_err()
    );
    for wrong in [
        QueryError {
            code: 1,
            id: Some(43_u64.into()),
        },
        QueryError { code: 2, id: None },
    ] {
        assert!(
            check(
                empty.clone(),
                Slot {
                    error: Some(wrong),
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}
