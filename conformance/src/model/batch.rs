//! Query batches under `BatchErrorMode::FailQuery`, where one query fails alone.
use super::failure::{Phase, Violation, status};
use super::rpc::id;
use super::state::{MissingKind, MissingQuery};
use anyhow::{Context, Result, ensure};
use prost::Message;
use qdrant_client::{Qdrant, qdrant as q};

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

/// The batch, with only a failing query's own slot to fail.
fn failing_alone(name: &str, queries: Vec<q::QueryPoints>) -> q::QueryBatchPoints {
    q::QueryBatchPointsBuilder::new(name, queries)
        .on_error(q::BatchErrorMode::FailQuery)
        .build()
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
    let reply = client
        .query_batch(failing_alone(name, queries))
        .await
        .context(Phase::QueryBatch)?;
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
    failing_alone(name, queries).encode_to_vec()
}

pub(super) fn check_response(
    bytes: &[u8],
    searches: usize,
    missing: Option<MissingQuery>,
    elapsed_ms: u32,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    let reply = q::QueryBatchResponse::decode(bytes)?;
    ensure!(reply.time == f64::from(elapsed_ms) / 1000., "batch latency");
    match missing {
        Some(m) => verify_missing(reply, searches + 1, m.slot.into(), id(m.id), m.kind),
        None => checked_slots(reply.result, searches, None),
    }
}

fn verify_missing(
    reply: q::QueryBatchResponse,
    count: usize,
    index: usize,
    id: q::PointId,
    kind: MissingKind,
) -> Result<Vec<Vec<q::ScoredPoint>>> {
    use q::QueryBatchErrorCode::{NotFound, PointNotFound};
    let expected = match kind {
        MissingKind::Point => (PointNotFound, Some(id)),
        MissingKind::Vector => (NotFound, None),
    };
    checked_slots(reply.result, count, Some((index, &expected)))
}

/// What a failed query reports, without the message, which is free text.
type Cause = (q::QueryBatchErrorCode, Option<q::PointId>);

fn cause(error: &q::QueryBatchError) -> Cause {
    (error.code(), error.point_id.clone())
}

fn checked_slots(
    slots: Vec<q::BatchResult>,
    count: usize,
    missing: Option<(usize, &Cause)>,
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
            if !slot.result.is_empty() || slot.error.as_ref().map(cause).as_ref() != Some(expected)
            {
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
            results.push(slot.result);
        }
    }
    Ok(results)
}

#[cfg(test)]
fn failed(code: q::QueryBatchErrorCode, point: Option<u64>) -> q::BatchResult {
    q::BatchResult {
        result: vec![],
        error: Some(q::QueryBatchError {
            code: code.into(),
            message: "whatever it says".into(),
            point_id: point.map(Into::into),
        }),
    }
}

#[test]
fn missing_query_errors_cannot_move_or_masquerade_as_empty_results() {
    use q::QueryBatchErrorCode::{NotFound, PointNotFound};
    let expected = (PointNotFound, Some(42_u64.into()));
    let failure = failed(PointNotFound, Some(42));
    let empty = q::BatchResult::default();
    let check = |a, b| checked_slots(vec![a, b], 2, Some((1, &expected)));
    assert!(check(empty.clone(), failure.clone()).is_ok());
    assert!(check(empty.clone(), empty.clone()).is_err());
    assert!(check(failure.clone(), empty.clone()).is_err());
    let with_hits = q::BatchResult {
        result: vec![q::ScoredPoint::default()],
        ..failure
    };
    assert!(check(empty.clone(), with_hits).is_err());
    for wrong in [failed(PointNotFound, Some(43)), failed(NotFound, None)] {
        assert!(check(empty.clone(), wrong).is_err());
    }
}

#[test]
fn only_a_batch_with_a_missing_point_asks_for_errors_per_query() {
    let missing = MissingQuery {
        slot: 1,
        id: 3,
        space: super::state::Space::Main,
        kind: MissingKind::Point,
    };
    let bytes = fail_query("c", vec![q::QueryPoints::default()], missing);
    let sent = q::QueryBatchPoints::decode(bytes.as_slice()).unwrap();
    assert_eq!(sent.on_error, Some(q::BatchErrorMode::FailQuery.into()));
    assert_eq!(sent.query_points.len(), 2);
    assert_eq!(sent.query_points[1].using.as_deref(), Some("main"));
}

#[test]
fn successful_batch_rejects_an_error_in_an_empty_slot() {
    let mut reply = q::QueryBatchResponse {
        result: vec![q::BatchResult::default(); 2],
        time: 0.012,
        ..Default::default()
    };
    let encoded = reply.encode_to_vec();
    assert!(check_response(&encoded, 2, None, 12).is_ok());
    assert!(check_response(&encoded, 2, None, 13).is_err());
    reply.result[1] = failed(q::QueryBatchErrorCode::NotFound, None);
    assert!(check_response(&reply.encode_to_vec(), 2, None, 12).is_err());
}
