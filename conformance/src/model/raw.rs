//! Requests an engine may only refuse, most of them no client library builds.
//! It must answer them, stay up and leave the rows alone.
use super::failure::{Phase, Violation, invariant};
use super::rpc::{Collection, Requests, filter, id};
use super::state::{Damage, Id, Predicate, Raw, RawCall, State};
use anyhow::{Context, Result};
use prost::Message;
use prost::bytes::{Buf, BufMut};
use qdrant_client::{Qdrant, qdrant as q};
use std::time::Duration;
use tonic::Code;
use tonic::client::Grpc;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::http::uri::PathAndQuery;
use tonic::transport::Channel;

/// A connection of its own to the client's server, for requests that the
/// client cannot build.
async fn connect(client: &Qdrant) -> Result<Grpc<Channel>> {
    let channel = tonic::transport::Endpoint::from_shared(client.config.uri.clone())?
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(5))
        .connect()
        .await?;
    let mut rpc = Grpc::new(channel);
    rpc.ready().await?;
    Ok(rpc)
}

impl RawCall {
    fn path(self) -> &'static str {
        match self {
            Self::Upsert => "/qdrant.Points/Upsert",
            Self::Delete => "/qdrant.Points/Delete",
            Self::UpdateBatch => "/qdrant.Points/UpdateBatch",
            Self::Query => "/qdrant.Points/Query",
            Self::Count => "/qdrant.Points/Count",
        }
    }

    /// The number of a field that holds a message.
    fn field(self) -> u8 {
        match self {
            Self::Upsert | Self::Delete | Self::UpdateBatch | Self::Query => 3,
            Self::Count => 2,
        }
    }

    fn body(self, requests: &Requests<'_>, key: Id) -> Vec<u8> {
        let collection_name = requests.name.to_owned();
        let wait = Some(true);
        let one = Predicate::Ids(vec![key]);
        match self {
            Self::Upsert => q::UpsertPoints {
                collection_name,
                wait,
                points: vec![q::PointStruct {
                    id: Some(id(key)),
                    vectors: Some(std::collections::HashMap::<String, q::Vector>::new().into()),
                    ..Default::default()
                }],
                ..Default::default()
            }
            .encode_to_vec(),
            Self::Delete => q::DeletePoints {
                collection_name,
                wait,
                points: Some(filter(&one).into()),
                ..Default::default()
            }
            .encode_to_vec(),
            Self::UpdateBatch => {
                use q::points_update_operation::{DeletePoints, Operation};
                let delete = Operation::DeletePoints(DeletePoints {
                    points: Some(filter(&one).into()),
                    ..Default::default()
                });
                q::UpdateBatchPoints {
                    collection_name,
                    wait,
                    operations: vec![q::PointsUpdateOperation {
                        operation: Some(delete),
                    }],
                    ..Default::default()
                }
                .encode_to_vec()
            }
            Self::Query => q::QueryPoints {
                collection_name,
                filter: Some(filter(&one)),
                ..Default::default()
            }
            .encode_to_vec(),
            Self::Count => requests.count(Some(&one)).encode_to_vec(),
        }
    }
}

impl Damage {
    fn bytes(self, field: u8) -> Vec<u8> {
        let tag = |wire_type| field << 3 | wire_type;
        match self {
            // Read as a length, 0 is an empty message: only the type is wrong.
            Self::WireType => vec![tag(0), 0],
            Self::Truncated => vec![tag(2), 5, 0],
            Self::ZeroField => vec![2, 0],
            Self::UnknownWireType => vec![tag(7), 0],
            Self::Overlong => vec![0xff; 11],
            Self::Utf8 => vec![1 << 3 | 2, 1, 0xff],
        }
    }
}

impl Requests<'_> {
    fn raw(&self, raw: &Raw) -> (&'static str, Vec<u8>) {
        match raw {
            Raw::Broken { call, damage, id } => {
                let mut body = call.body(self, *id);
                body.extend(damage.bytes(call.field()));
                (call.path(), body)
            }
            Raw::SliceFormula { total, index } => {
                let slice = q::Condition::from(q::SliceCondition {
                    total: (*total).into(),
                    index: (*index).into(),
                });
                let body = q::QueryPoints {
                    collection_name: self.name.into(),
                    prefetch: vec![q::PrefetchQuery {
                        limit: Some(5),
                        ..Default::default()
                    }],
                    query: Some(q::Query::new_formula(q::Formula {
                        expression: Some(q::Expression {
                            variant: Some(q::expression::Variant::Condition(slice)),
                        }),
                        ..Default::default()
                    })),
                    ..Default::default()
                }
                .encode_to_vec();
                (RawCall::Query.path(), body)
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Bytes;

impl Codec for Bytes {
    type Encode = Vec<u8>;
    type Decode = Vec<u8>;
    type Encoder = Self;
    type Decoder = Self;
    fn encoder(&mut self) -> Self {
        Self
    }
    fn decoder(&mut self) -> Self {
        Self
    }
}

impl Encoder for Bytes {
    type Item = Vec<u8>;
    type Error = tonic::Status;
    fn encode(&mut self, item: Vec<u8>, to: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        to.put_slice(&item);
        Ok(())
    }
}

impl Decoder for Bytes {
    type Item = Vec<u8>;
    type Error = tonic::Status;
    fn decode(&mut self, from: &mut DecodeBuf<'_>) -> Result<Option<Vec<u8>>, Self::Error> {
        Ok(Some(from.copy_to_bytes(from.remaining()).to_vec()))
    }
}

/// The code of a request the server read and turned down. A connection it
/// closed gives `Unavailable`, `Unknown` or `Cancelled` instead.
fn refused(raw: &Raw, code: Code) -> bool {
    match raw {
        // Without decoding it, no collection has that name.
        Raw::Broken {
            damage: Damage::Utf8,
            ..
        } if code == Code::NotFound => true,
        Raw::Broken { .. } => matches!(code, Code::InvalidArgument | Code::Internal),
        Raw::SliceFormula { .. } => matches!(code, Code::Ok | Code::Unimplemented),
    }
}

impl Collection<'_> {
    pub async fn check_raw(&self, state: &State, raw: &Raw) -> Result<()> {
        let (path, body) = self.requests().raw(raw);
        let mut rpc = connect(self.client).await?;
        let reply = rpc
            .unary(
                tonic::Request::new(body),
                PathAndQuery::from_static(path),
                Bytes,
            )
            .await;
        let code = reply.as_ref().err().map_or(Code::Ok, tonic::Status::code);
        invariant!(
            "raw request status",
            refused(raw, code),
            "{path} answered {reply:?}"
        );
        self.post_write(state).await.context(Phase::PostWrite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::state::{Layout, Metric, Storage};

    const CALLS: [RawCall; 5] = [
        RawCall::Upsert,
        RawCall::Delete,
        RawCall::UpdateBatch,
        RawCall::Query,
        RawCall::Count,
    ];

    fn requests() -> Requests<'static> {
        Requests {
            name: "raw",
            metric: Metric::Dot,
            layout: Layout::Dense,
            storage: Storage::Float32,
            graph: None,
        }
    }

    fn decodes(call: RawCall, bytes: &[u8]) -> bool {
        match call {
            RawCall::Upsert => q::UpsertPoints::decode(bytes).is_ok(),
            RawCall::Delete => q::DeletePoints::decode(bytes).is_ok(),
            RawCall::UpdateBatch => q::UpdateBatchPoints::decode(bytes).is_ok(),
            RawCall::Query => q::QueryPoints::decode(bytes).is_ok(),
            RawCall::Count => q::CountPoints::decode(bytes).is_ok(),
        }
    }

    #[test]
    fn each_damage_alone_makes_a_valid_request_unreadable() {
        for call in CALLS {
            assert!(decodes(call, &call.body(&requests(), 3)));
            for damage in [
                Damage::WireType,
                Damage::Truncated,
                Damage::ZeroField,
                Damage::UnknownWireType,
                Damage::Overlong,
                Damage::Utf8,
            ] {
                let raw = Raw::Broken {
                    call,
                    damage,
                    id: 3,
                };
                assert!(!decodes(call, &requests().raw(&raw).1), "{raw:?}");
            }
        }
    }
}
