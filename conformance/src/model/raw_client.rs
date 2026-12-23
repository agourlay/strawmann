//! Requests that the pinned client cannot build go out on a channel of their own.
use anyhow::Result;
use prost::Message;
use qdrant_client::{Qdrant, QdrantError, qdrant as q};
use std::time::Duration;
use tonic::client::Grpc;
use tonic::codegen::http::uri::PathAndQuery;
use tonic::transport::Channel;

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

/// `CreateFieldIndexCollection` with `IntegerIndexParams.nested`, which the
/// pinned client predates.
#[derive(Clone, PartialEq, Message)]
pub(super) struct ElementIndex {
    #[prost(string, tag = "1")]
    collection_name: String,
    #[prost(bool, optional, tag = "2")]
    wait: Option<bool>,
    #[prost(string, tag = "3")]
    field_name: String,
    #[prost(int32, optional, tag = "4")]
    field_type: Option<i32>,
    #[prost(message, optional, tag = "5")]
    params: Option<IndexParams>,
}
#[derive(Clone, PartialEq, Message)]
struct IndexParams {
    #[prost(message, optional, tag = "2")]
    integer: Option<IntegerParams>,
}
#[derive(Clone, PartialEq, Message)]
struct IntegerParams {
    #[prost(string, optional, tag = "7")]
    nested: Option<String>,
}

impl ElementIndex {
    /// An index on `field_name` that keeps the elements of the list `nested` apart.
    pub(super) fn new(
        collection_name: String,
        field_name: String,
        kind: q::FieldType,
        nested: &str,
    ) -> Self {
        let nested = Some(nested.into());
        Self {
            collection_name,
            wait: Some(true),
            field_name,
            field_type: Some(kind as i32),
            params: Some(IndexParams {
                integer: Some(IntegerParams { nested }),
            }),
        }
    }

    pub(super) async fn send(self, client: &Qdrant) -> Result<q::PointsOperationResponse> {
        let mut rpc = connect(client).await?;
        let path = PathAndQuery::from_static("/qdrant.Points/CreateFieldIndex");
        let codec = tonic_prost::ProstCodec::<Self, q::PointsOperationResponse>::default();
        let reply = rpc.unary(tonic::Request::new(self), path, codec).await;
        Ok(reply.map_err(QdrantError::from)?.into_inner())
    }
}
