use super::stable::Shape;
use super::*;
use crate::model::{
    batch,
    rpc::{Mutation, id},
};
use prost::Message;
use qdrant_client::qdrant as q;
type Rpc = (&'static str, Vec<u8>);

fn encode(m: Mutation) -> Rpc {
    match m {
        Mutation::Upsert(r) => ("upsert", Shape::Upsert.encode(r)),
        Mutation::Batch(r) => ("update_batch", Shape::Batch.encode(r)),
        Mutation::UpdateVectors(r) => ("update_vectors", r.encode_to_vec()),
        Mutation::DeleteVectors(r) => ("delete_vectors", r.encode_to_vec()),
        Mutation::Delete(r) => ("delete", r.encode_to_vec()),
        Mutation::Merge(r) => ("merge", Shape::Payload.encode(r)),
        Mutation::Replace(r) => ("replace", Shape::Payload.encode(r)),
        Mutation::Remove(r) => ("remove", r.encode_to_vec()),
        Mutation::Clear(r) => ("clear", r.encode_to_vec()),
        Mutation::CreateIndex(r) => ("create_index", r.encode_to_vec()),
        Mutation::CreateElementIndex(r) => ("create_index", r.encode_to_vec()),
        Mutation::DropIndex(r) => ("drop_index", r.encode_to_vec()),
        Mutation::CreateVector(r) => ("create_vector", r.encode_to_vec()),
        Mutation::DropVector(r) => ("drop_vector", r.encode_to_vec()),
        Mutation::UpdateCollection(_) => {
            unreachable!("simulator workloads never optimize or quantize")
        }
    }
}

impl Probe {
    pub(in crate::model::dss) fn wire(&self) -> Rpc {
        let corpus = matches!(self, Self::CreateCorpus | Self::Corpus(_) | Self::Idf);
        let schema = requests(corpus);
        let name = schema.name;
        let query = |req: q::QueryPoints| ("query", req.encode_to_vec());
        match self {
            Self::Case(step) => step.wire(),
            Self::Create | Self::CreateCorpus => {
                let mut req = schema.create();
                if corpus {
                    req.sparse_vectors_config
                        .as_mut()
                        .unwrap()
                        .map
                        .get_mut("sparse")
                        .unwrap()
                        .modifier = Some(q::Modifier::Idf as i32);
                }
                ("create", req.encode_to_vec())
            }
            Self::Recommend | Self::Discover => {
                let pos = q::VectorInput::new_id(id(2));
                let neg = q::VectorInput::new_id(id(4));
                let literal = q::VectorInput::new_dense([1., 1., 0.]);
                let request = if matches!(self, Self::Recommend) {
                    q::Query::new_recommend(q::RecommendInput {
                        positive: vec![pos, literal],
                        negative: vec![neg],
                        strategy: None,
                    })
                } else {
                    q::Query::new_discover(q::DiscoverInput {
                        target: Some(literal),
                        context: Some(q::ContextInput {
                            pairs: vec![q::ContextInputPair {
                                positive: Some(pos),
                                negative: Some(neg),
                            }],
                        }),
                    })
                };
                query(
                    q::QueryPointsBuilder::new(name)
                        .using("main")
                        .query(request)
                        .limit(12)
                        .build(),
                )
            }
            Self::Groups => {
                let stage = |s: Search, n| {
                    let r = schema.query(&s);
                    q::PrefetchQuery {
                        query: r.query,
                        using: r.using,
                        params: r.params,
                        limit: Some(n),
                        ..Default::default()
                    }
                };
                let mut middle = stage(sparse(), 2);
                middle.prefetch.push(stage(dense(), 3));
                let r = q::QueryPointGroups {
                    collection_name: name.into(),
                    using: Some("main".into()),
                    query: schema.query(&dense()).query,
                    prefetch: vec![middle],
                    group_by: "tag".into(),
                    group_size: Some(1),
                    limit: Some(2),
                    ..Default::default()
                };
                ("groups", r.encode_to_vec())
            }
            Self::Schema => (
                "schema",
                q::GetCollectionInfoRequest {
                    collection_name: name.into(),
                }
                .encode_to_vec(),
            ),
            Self::Idf => query(schema.query(&sparse())),
            Self::Lookup => {
                let mut req = schema.query(&Search {
                    query: Input::ById { id: 2 },
                    ..dense()
                });
                req.lookup_from = Some(q::LookupLocation {
                    collection_name: requests(true).name.into(),
                    vector_name: Some("main".into()),
                    ..Default::default()
                });
                query(req)
            }
            Self::Fusion(f) => {
                let prefetch = [dense(), sparse()]
                    .iter()
                    .map(|s| {
                        let first = schema.query(s);
                        q::PrefetchQuery {
                            query: first.query,
                            using: first.using,
                            params: first.params,
                            limit: Some(3),
                            ..Default::default()
                        }
                    })
                    .collect();
                query(q::QueryPoints {
                    collection_name: name.into(),
                    query: Some(f.request(false)),
                    prefetch,
                    limit: Some(12),
                    ..Default::default()
                })
            }
            Self::Page {
                filter: pred,
                limit,
                offset,
            } => {
                let mut req = schema.scroll(pred.as_ref(), *limit);
                if let Some(k) = offset {
                    req = req.offset(id(*k));
                }
                ("scroll", req.build().encode_to_vec())
            }
            Self::Count(f) => ("count", schema.count(Some(f)).encode_to_vec()),
            Self::Live(Op::Get {
                id: key,
                missing,
                space,
            }) => (
                "get",
                schema
                    .get(*key, *missing, *space)
                    .with_payload(true)
                    .build()
                    .encode_to_vec(),
            ),
            Self::Live(Op::Facet {
                filter: pred,
                limit,
            }) => ("facet", schema.facet(pred.as_ref(), *limit).encode_to_vec()),
            Self::Live(Op::Order(o)) => (
                "scroll",
                schema
                    .order_scroll(o, o.start, &Default::default())
                    .encode_to_vec(),
            ),
            Self::Live(Op::Search(s)) => query(schema.query(s)),
            Self::Live(Op::Rerank { prefetch, rescore }) => query(schema.rerank(prefetch, rescore)),
            Self::Live(Op::QueryBatch { searches, missing }) => {
                let req = schema.query_batch(searches);
                let bytes = match missing {
                    Some(m) => batch::fail_query(name, req.query_points, *m),
                    None => req.encode_to_vec(),
                };
                ("query_batch", bytes)
            }
            Self::Live(op) | Self::Corpus(op) => encode(schema.mutation(op)),
        }
    }
}
