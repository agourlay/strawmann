//! The shape of a reply, for §8.5 T0.

use super::Engine;
use qdrant_client::qdrant::{QueryBatchPointsBuilder, QueryPointsBuilder};

impl Engine {
    /// §8.5 T0's probes, in `differ::T0_PROBES` order: `query` against
    /// `name`, then two requests each engine must refuse, so the status-code
    /// half of the tier compares something other than two `OK`s: `query` one
    /// component too long, and `query` against a collection that does not
    /// exist.
    pub async fn wire_probes(
        &self,
        name: &str,
        query: &[f32],
        limit: u64,
    ) -> anyhow::Result<Vec<WireShape>> {
        let mut longer = query.to_vec();
        longer.push(0.0);
        Ok(vec![
            self.wire_shape(name, query, limit).await?,
            self.wire_shape(name, &longer, limit).await?,
            self.wire_shape(&format!("{name}-absent"), query, limit)
                .await?,
        ])
    }

    /// §8.5 T0: capture the response *shape*, for structural comparison.
    ///
    /// A gRPC error is a shape too. §8.5 T0: "unsupported operations must
    /// produce the same gRPC status code as Qdrant, not a hang or a
    /// wrong-shaped success." The status was hard-coded to 0 and the error
    /// path returned `Err`, so `compare_shape`'s status comparison could only
    /// ever see two zeros; a run in which one engine refused the request and
    /// the other answered it aborted instead of recording the difference.
    pub async fn wire_shape(
        &self,
        name: &str,
        query: &[f32],
        limit: u64,
    ) -> anyhow::Result<WireShape> {
        let resp = match self
            .client
            .query_batch(QueryBatchPointsBuilder::new(
                name,
                // `with_payload`: T0 compares payload presence, and a probe
                // that asks for none compares two `false`s.
                vec![
                    QueryPointsBuilder::new(name)
                        .query(query.to_vec())
                        .limit(limit)
                        .with_payload(true)
                        .build(),
                ],
            ))
            .await
        {
            Ok(r) => r,
            Err(e) => {
                return match server_status(&e) {
                    Some(code) => Ok(WireShape {
                        result_count: 0,
                        id_variant: IdVariant::Absent,
                        has_time: false,
                        has_payload: false,
                        status_code: code,
                    }),
                    // Not a server verdict, so there is no shape to record.
                    None => Err(e.into()),
                };
            }
        };

        let first = resp.result.first();
        let points = first.map(|b| b.result.as_slice()).unwrap_or(&[]);

        Ok(WireShape {
            result_count: points.len(),
            id_variant: id_variant(points),
            // §8.5 T0 checks *presence*; the value is on the ignore-list
            // because it differs by construction on every call.
            has_time: resp.time > 0.0,
            has_payload: points.iter().any(|p| !p.payload.is_empty()),
            // A successful reply carries `OK`, which is 0 in the gRPC numbering.
            status_code: GRPC_OK,
        })
    }
}

/// The one id variant every point carries, `Mixed` when they differ (a point
/// with no id among numbered ones included), `Absent` for no points.
fn id_variant(points: &[qdrant_client::qdrant::ScoredPoint]) -> IdVariant {
    use qdrant_client::qdrant::point_id::PointIdOptions;
    let mut variants =
        points.iter().map(
            |p| match p.id.as_ref().and_then(|i| i.point_id_options.as_ref()) {
                Some(PointIdOptions::Num(_)) => IdVariant::Num,
                Some(PointIdOptions::Uuid(_)) => IdVariant::Uuid,
                None => IdVariant::Absent,
            },
        );
    let Some(first) = variants.next() else {
        return IdVariant::Absent;
    };
    if variants.all(|v| v == first) {
        first
    } else {
        IdVariant::Mixed
    }
}

/// A response's *shape*, independent of its values.
///
/// §8.5 T0: "Structural comparison of response messages: field presence, ID
/// variant (`num` vs `uuid`), payload round-trip fidelity, `version`/
/// `operation_id` semantics, presence of `time`, and, importantly, **error
/// behaviour**: unsupported operations must produce the same gRPC status code
/// as Qdrant, not a hang or a wrong-shaped success."
///
/// `version` is not here. The tier's own verdict text says versions are on
/// the ignore-list, and they are: strawmann answers `version = 0` on every
/// point (a documented gap, `search.encodeOne`) where Qdrant counts
/// updates, so comparing presence would fail every run on a value §8.5 lists
/// beside timings as ignorable. The struct used to carry a `has_version` the
/// comparison never read, which described a check that was not made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireShape {
    pub result_count: usize,
    pub id_variant: IdVariant,
    pub has_time: bool,
    pub has_payload: bool,
    pub status_code: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IdVariant {
    Num,
    Uuid,
    Absent,
    Mixed,
}

/// `tonic::Code::Ok as i32`.
pub const GRPC_OK: i32 = 0;

/// `tonic::Code::NotFound as i32`.
pub const GRPC_NOT_FOUND: i32 = 5;

/// The gRPC status code a client error carries, if the server sent one.
///
/// `tonic::Code`'s discriminants are the wire numbering (`Ok=0`,
/// `InvalidArgument=3`, `NotFound=5`, `Unimplemented=12`, ...), so `as i32`
/// is the value T0 compares.
pub fn grpc_status_code(e: &qdrant_client::QdrantError) -> Option<i32> {
    // `QdrantError` is theirs, not ours, and the two arms below are the only
    // ones that carry a gRPC status at all. Enumerating the rest (as
    // `wildcard_enum_match_arm` asks) would pin this file to their variant
    // list, so a new error in one of their patch releases would stop the
    // conformance binary compiling for a status code it does not have. The
    // lint is right about our own enums and wrong about this one.
    #[allow(clippy::wildcard_enum_match_arm)]
    match e {
        qdrant_client::QdrantError::ResponseError { status } => Some(status.code() as i32),
        qdrant_client::QdrantError::ResourceExhaustedError { status, .. } => {
            Some(status.code() as i32)
        }
        _ => None,
    }
}

/// The codes the client puts on a channel that failed (its `channel_pool`
/// drops the channel on these); a refused connection is `Internal`.
const CHANNEL_FAULTS: [i32; 4] = [
    tonic::Code::Cancelled as i32,
    tonic::Code::Unknown as i32,
    tonic::Code::Internal as i32,
    tonic::Code::Unavailable as i32,
];

/// The status an engine refused a request with, for T0. `None` for one the
/// client may have made up itself: an engine that cannot be reached refused
/// nothing, and the same on both sides would pass the tier.
pub(super) fn server_status(e: &qdrant_client::QdrantError) -> Option<i32> {
    grpc_status_code(e).filter(|code| !CHANNEL_FAULTS.contains(code))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unreachable_engine_has_no_shape() {
        let eng = Engine::connect_quiet("gone", "http://127.0.0.1:1").unwrap();
        let got = eng.wire_shape("c", &[1.0], 1).await;
        assert!(got.is_err(), "{got:?}");
    }

    #[test]
    fn one_missing_id_is_mixed_wherever_it_sits() {
        use qdrant_client::qdrant::{PointId, ScoredPoint};
        let point = |id: Option<PointId>| ScoredPoint {
            id,
            ..Default::default()
        };
        let num = || point(Some(PointId::from(7u64)));
        assert_eq!(id_variant(&[num(), num()]), IdVariant::Num);
        assert_eq!(id_variant(&[num(), point(None)]), IdVariant::Mixed);
        assert_eq!(id_variant(&[point(None), num()]), IdVariant::Mixed);
        assert_eq!(id_variant(&[point(None)]), IdVariant::Absent);
        assert_eq!(id_variant(&[]), IdVariant::Absent);
    }

    #[test]
    fn a_server_status_is_propagated_as_its_grpc_code_and_a_client_fault_is_not() {
        // §8.5 T0: the *code* is what must match between engines. Built from
        // the same tonic types the client hands back, so the mapping is the
        // one a live run exercises.
        let unimplemented = qdrant_client::QdrantError::ResponseError {
            status: tonic::Status::unimplemented("no such rpc"),
        };
        assert_eq!(grpc_status_code(&unimplemented), Some(12));
        let invalid = qdrant_client::QdrantError::ResponseError {
            status: tonic::Status::invalid_argument("dim mismatch"),
        };
        assert_eq!(grpc_status_code(&invalid), Some(3));
        assert_ne!(Some(GRPC_OK), grpc_status_code(&invalid));

        // A conversion error never reached the server; there is no status.
        let client_side = qdrant_client::QdrantError::ConversionError("bad vector".into());
        assert_eq!(grpc_status_code(&client_side), None);
    }
}
