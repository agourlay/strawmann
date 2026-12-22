//! The pinned Rust client does not yet expose BatchErrorMode or BatchResult.error.
//! Use its existing prost types for all fields except the two missing extensions.
use super::failure::{Phase, Violation, status};
use super::rpc::id;
use super::state::{MissingKind, MissingQuery};
use anyhow::{Context, Result, ensure};
use prost::Message;
use qdrant_client::{Qdrant, qdrant as q};
use std::time::Duration;
use tonic::client::Grpc;
use tonic::transport::Channel;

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
    #[prost(double, tag = "2")]
    time: f64,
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

/// Put a search by an ID that `missing` says is not there in its slot.
fn insert_missing(name: &str, queries: &mut Vec<q::QueryPoints>, missing: MissingQuery) {
    queries.insert(
        missing.slot.into(),
        q::QueryPointsBuilder::new(name)
            .using(missing.space.name())
            .query(id(missing.id))
            .limit(1)
            .build(),
    );
}

/// A connection of its own to the client's server, for requests that the
/// client cannot build.
pub(super) async fn connect(client: &Qdrant) -> Result<Grpc<Channel>> {
    let channel = tonic::transport::Endpoint::from_shared(client.config.uri.clone())?
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(5))
        .connect()
        .await?;
    let mut rpc = Grpc::new(channel);
    rpc.ready().await?;
    Ok(rpc)
}

/// Submit identical inputs under both policies. An invalid query must reject
/// the default request, and only its own slot under FailQuery.
pub(super) async fn with_missing(
    client: &Qdrant,
    name: &str,
    mut queries: Vec<q::QueryPoints>,
    missing: MissingQuery,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    insert_missing(name, &mut queries, missing);
    let result = client
        .query_batch(q::QueryBatchPoints {
            collection_name: name.into(),
            query_points: queries.clone(),
            ..Default::default()
        })
        .await;
    status(result, 5).context(Phase::QueryBatch)?;
    let count = queries.len();
    let mut rpc = connect(client).await?;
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
    verify_missing(
        reply,
        count,
        missing.slot.into(),
        id(missing.id),
        missing.kind,
    )
}

pub(super) fn fail_query(
    name: &str,
    mut queries: Vec<q::QueryPoints>,
    missing: MissingQuery,
) -> Vec<u8> {
    insert_missing(name, &mut queries, missing);
    Request {
        collection: name.into(),
        queries,
        on_error: 1,
    }
    .encode_to_vec()
}

// Decode both policies with the extended slot type. The pinned client's
// BatchResult silently drops field 2, making an error look like zero hits.
pub(super) fn check_response(
    bytes: &[u8],
    searches: usize,
    missing: Option<MissingQuery>,
    elapsed_ms: u32,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    let reply = Reply::decode(bytes)?;
    ensure!(reply.time == f64::from(elapsed_ms) / 1000., "batch latency");
    match missing {
        Some(m) => verify_missing(reply, searches + 1, m.slot.into(), id(m.id), m.kind),
        None => checked_slots(reply.slots, searches, None),
    }
}

fn verify_missing(
    reply: Reply,
    count: usize,
    index: usize,
    id: q::PointId,
    kind: MissingKind,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    let expected = match kind {
        MissingKind::Point => QueryError {
            code: 1,
            id: Some(id),
        },
        MissingKind::Vector => QueryError { code: 2, id: None },
    };
    checked_slots(reply.slots, count, Some((index, &expected)))
}

fn checked_slots(
    slots: Vec<Slot>,
    count: usize,
    missing: Option<(usize, &QueryError)>,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    ensure!(
        slots.len() == count,
        "expected {count} query slots, got {}",
        slots.len()
    );
    ensure!(
        missing.is_none_or(|(index, _)| index < count),
        "missing slot out of bounds"
    );
    let mut results = Vec::new();
    for (i, slot) in slots.into_iter().enumerate() {
        if let Some((_, expected)) = missing.filter(|(index, _)| *index == i) {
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
    let check = |a, b| checked_slots(vec![a, b], 2, Some((1, &expected)));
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

#[test]
fn successful_batch_rejects_an_error_in_an_empty_slot() {
    let mut reply = Reply {
        slots: vec![Slot::default(); 2],
        time: 0.012,
    };
    let encoded = reply.encode_to_vec();
    assert!(check_response(&encoded, 2, None, 12).is_ok());
    assert!(check_response(&encoded, 2, None, 13).is_err());
    reply.slots[1].error = Some(QueryError { code: 2, id: None });
    let encoded = reply.encode_to_vec();
    assert!(
        q::QueryBatchResponse::decode(encoded.as_slice())
            .unwrap()
            .result[1]
            .result
            .is_empty()
    );
    assert!(check_response(&encoded, 2, None, 12).is_err());
}
