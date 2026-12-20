//! One gRPC encoding for both targets. All mutations wait for completion.
use super::state::{
    Change, Id, Input, Layout, Metric, Mode, Op, Payload, Predicate, Row, Search, Space, Target,
    Vector,
};
use anyhow::{Result, ensure};
use qdrant_client::{Qdrant, qdrant as q};
use std::collections::HashMap;

pub struct Collection<'a> {
    pub client: &'a Qdrant,
    pub name: &'a str,
    pub metric: Metric,
    pub layout: Layout,
}

pub fn id(key: Id) -> q::PointId {
    if key.is_multiple_of(2) {
        u64::from(key).into()
    } else {
        format!("00000000-0000-4000-8000-{key:012x}").into()
    }
}

impl Space {
    pub fn name(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Aux => "aux",
            Self::Sparse => "sparse",
        }
    }
}

impl Metric {
    pub fn distance(self) -> q::Distance {
        match self {
            Self::Dot => q::Distance::Dot,
            Self::Cosine => q::Distance::Cosine,
            Self::Euclid => q::Distance::Euclid,
            Self::Manhattan => q::Distance::Manhattan,
        }
    }
}

pub fn filter(f: &Predicate) -> q::Filter {
    use q::Condition as C;
    let tag = |s: &String| C::matches("tag", s.clone());
    let rank = |n: i16| {
        C::range(
            "rank",
            q::Range {
                gte: Some(n.into()),
                ..Default::default()
            },
        )
    };
    q::Filter::must(match f {
        Predicate::Offer(shop, price) => vec![C::nested(
            "meta.offers",
            q::Filter::must([
                C::matches("shop", shop.clone()),
                C::range(
                    "price",
                    q::Range {
                        lte: Some((*price).into()),
                        ..Default::default()
                    },
                ),
            ]),
        )],
        Predicate::Ids(ids) => vec![C::has_id(ids.iter().copied().map(id))],
        Predicate::Except(tags) => vec![C::matches(
            "tag",
            q::r#match::MatchValue::ExceptKeywords(q::RepeatedStrings {
                strings: tags.clone(),
            }),
        )],
        Predicate::Not(condition) => return q::Filter::must_not([filter(condition).into()]),
        Predicate::MinShould {
            minimum,
            conditions,
        } => {
            return q::Filter::min_should(
                u64::from(*minimum),
                conditions.iter().map(|c| filter(c).into()),
            );
        }
        Predicate::Tag(t) => vec![tag(t)],
        Predicate::AtLeast(n) => vec![rank(*n)],
        Predicate::Both(t, n) => vec![tag(t), rank(*n)],
        Predicate::Has(s) => vec![C::has_vector(s.name())],
        Predicate::MissingTag => vec![C::is_empty("tag")],
        Predicate::Prefix(s) => vec![C::matches_prefix("tag", s.clone())],
    })
}

fn vector(v: Vector) -> q::Vector {
    match v {
        Vector::Dense(d) => q::Vector::new_dense(d.map(f32::from)),
        Vector::Multi(m) => q::Vector::new_multi(m.map(|d| d.map(f32::from).to_vec())),
        Vector::Sparse { indices, values } => q::Vector::new_sparse(indices, values.map(f32::from)),
    }
}

fn query_input(v: Vector) -> q::VectorInput {
    match v {
        Vector::Dense(d) => q::VectorInput::new_dense(d.map(f32::from)),
        Vector::Multi(m) => q::VectorInput::new_multi(m.map(|d| d.map(f32::from).to_vec())),
        Vector::Sparse { indices, values } => {
            q::VectorInput::new_sparse(indices, values.map(f32::from))
        }
    }
}

pub fn payload(p: &Payload) -> HashMap<String, q::Value> {
    let mut m = HashMap::new();
    if let Some(offers) = &p.offers {
        m.insert("meta".into(), serde_json::json!({"offers":offers}).into());
    }
    if let Some(t) = &p.tag {
        m.insert("tag".into(), t.clone().into());
    }
    if let Some(n) = p.rank {
        m.insert("rank".into(), i64::from(n).into());
    }
    m
}

fn invalid_point(key: Id) -> q::PointStruct {
    q::PointStruct {
        id: Some(id(key)),
        vectors: Some(HashMap::from([("main".to_owned(), vec![1.0f32, 2.0])]).into()),
        ..Default::default()
    }
}

pub(super) fn point(r: &Row) -> q::PointStruct {
    let v: HashMap<String, q::Vector> = r
        .vectors
        .iter()
        .map(|(k, v)| (k.name().to_owned(), vector(*v)))
        .collect();
    q::PointStruct {
        id: Some(id(r.id)),
        payload: payload(&r.payload),
        vectors: Some(v.into()),
    }
}

impl Collection<'_> {
    pub fn query(&self, search: &Search) -> q::QueryPoints {
        let input = match search.query {
            Input::Vector(v) => query_input(v),
            Input::ById { id: key } => q::VectorInput::new_id(id(key)),
        };
        let mut req = q::QueryPointsBuilder::new(self.name)
            .using(search.space.name())
            .query(input)
            .limit(search.limit.into())
            .offset(search.offset.into())
            .with_payload(search.with_data)
            .with_vectors(search.with_data)
            .params(q::SearchParamsBuilder::default().exact(true));
        if let Some(pred) = &search.filter {
            req = req.filter(filter(pred));
        }
        if let Some(threshold) = search.threshold {
            req = req.score_threshold(f32::from(threshold));
        }
        req.build()
    }

    pub async fn create(&self) -> Result<()> {
        let mut vectors = q::VectorsConfigBuilder::default();
        let mut main = q::VectorParamsBuilder::new(3, self.metric.distance());
        if self.layout == Layout::Multi {
            main = main.multivector_config(q::MultiVectorConfig {
                comparator: q::MultiVectorComparator::MaxSim as i32,
            });
        }
        if self.layout != Layout::Vectorless {
            vectors.add_named_vector_params(Space::Main.name(), main);
        }
        let mut request = q::CreateCollectionBuilder::new(self.name)
            .vectors_config(vectors)
            .hnsw_config(q::HnswConfigDiffBuilder::default().m(0));
        if self.layout == Layout::Hybrid {
            request = request.sparse_vectors_config(q::SparseVectorConfig {
                map: HashMap::from([("sparse".into(), q::SparseVectorParams::default())]),
            });
        }
        ensure!(
            self.client.create_collection(request).await?.result,
            "collection creation refused"
        );
        Ok(())
    }

    async fn modify(&self, target: &Target, change: &Change) -> Result<q::PointsOperationResponse> {
        let sel: q::PointsSelector = match target {
            Target::Id(key) => vec![id(*key)].into(),
            Target::Filter(f) => filter(f).into(),
        };
        let c = self.client;
        let collection_name = self.name.into();
        let wait = Some(true);
        Ok(match change {
            Change::SetOffers(offers) => {
                c.set_payload(q::SetPayloadPoints {
                    collection_name,
                    wait,
                    points_selector: Some(sel),
                    key: Some("meta".into()),
                    payload: HashMap::from([("offers".into(), serde_json::json!(offers).into())]),
                    ..Default::default()
                })
                .await?
            }
            Change::Delete => {
                c.delete_points(q::DeletePoints {
                    collection_name,
                    wait,
                    points: Some(sel),
                    ..Default::default()
                })
                .await?
            }
            Change::Clear => {
                c.clear_payload(q::ClearPayloadPoints {
                    collection_name,
                    wait,
                    points: Some(sel),
                    ..Default::default()
                })
                .await?
            }
            Change::RemoveTag => {
                c.delete_payload(q::DeletePayloadPoints {
                    collection_name,
                    wait,
                    points_selector: Some(sel),
                    keys: vec!["tag".into()],
                    ..Default::default()
                })
                .await?
            }
            Change::DropVector(s) => {
                c.delete_vectors(q::DeletePointVectors {
                    collection_name,
                    wait,
                    points_selector: Some(sel),
                    vectors: Some(q::VectorsSelector {
                        names: vec![s.name().into()],
                    }),
                    ..Default::default()
                })
                .await?
            }
            Change::Merge(p) | Change::Replace(p) => {
                let req = q::SetPayloadPoints {
                    collection_name,
                    wait,
                    points_selector: Some(sel),
                    payload: payload(p),
                    ..Default::default()
                };
                if matches!(change, Change::Merge(_)) {
                    c.set_payload(req).await?
                } else {
                    c.overwrite_payload(req).await?
                }
            }
        })
    }

    pub async fn mutate(&self, op: &Op) -> Result<()> {
        let c = self.client;
        let collection_name = self.name.into();
        let wait = Some(true);
        let (field_name, kind) = if matches!(op, Op::RankIndex { .. }) {
            ("rank".into(), q::FieldType::Integer)
        } else {
            ("tag".into(), q::FieldType::Keyword)
        };
        let vector_name = Space::Aux.name().into();
        let response = match op {
            Op::Write { mode, rows } => {
                let (update_mode, update_filter) = match mode {
                    Mode::Upsert => (None, None),
                    Mode::Insert => (Some(q::UpdateMode::InsertOnly as i32), None),
                    Mode::Update => (Some(q::UpdateMode::UpdateOnly as i32), None),
                    Mode::If(f) => (None, Some(filter(f))),
                    Mode::UpdateIf(f) => (Some(q::UpdateMode::UpdateOnly as i32), Some(filter(f))),
                };
                c.upsert_points(q::UpsertPoints {
                    collection_name,
                    wait,
                    points: rows.iter().map(point).collect(),
                    update_mode,
                    update_filter,
                    ..Default::default()
                })
                .await?
            }
            Op::RejectBatch { id: key } => {
                use q::points_update_operation::{ClearPayload, Operation, PointStructList};
                let clear = Operation::ClearPayload(ClearPayload {
                    points: Some(vec![id(*key)].into()),
                    ..Default::default()
                });
                let bad = Operation::Upsert(PointStructList {
                    points: vec![invalid_point(*key)],
                    ..Default::default()
                });
                c.update_points_batch(q::UpdateBatchPoints {
                    collection_name,
                    wait,
                    operations: [clear, bad]
                        .into_iter()
                        .map(|op| q::PointsUpdateOperation {
                            operation: Some(op),
                        })
                        .collect(),
                    ..Default::default()
                })
                .await?;
                return Ok(());
            }
            Op::Reject { first, last } => {
                let bad = invalid_point(*last);
                c.upsert_points(q::UpsertPoints {
                    collection_name,
                    wait,
                    points: vec![point(first), bad],
                    ..Default::default()
                })
                .await?
            }
            Op::Batch { row, rank, mark } => {
                use q::points_update_operation::{
                    DeletePayload, Operation, PointStructList, SetPayload,
                };
                let write = Operation::Upsert(PointStructList {
                    points: vec![point(row)],
                    ..Default::default()
                });
                let set = Operation::SetPayload(SetPayload {
                    payload: HashMap::from([("rank".into(), i64::from(*rank).into())]),
                    points_selector: Some(vec![id(row.id)].into()),
                    ..Default::default()
                });
                let mut operations = vec![write, set];
                if let Some(tag) = mark {
                    operations.push(Operation::SetPayload(SetPayload {
                        payload: HashMap::from([("tag".into(), tag.clone().into())]),
                        points_selector: Some(filter(&Predicate::AtLeast(*rank)).into()),
                        ..Default::default()
                    }));
                    operations.push(Operation::DeletePayload(DeletePayload {
                        keys: vec!["rank".into()],
                        points_selector: Some(filter(&Predicate::Tag(tag.clone())).into()),
                        ..Default::default()
                    }));
                }
                let count = operations.len();
                let operations = operations
                    .into_iter()
                    .map(|op| q::PointsUpdateOperation {
                        operation: Some(op),
                    })
                    .collect();
                let result = c
                    .update_points_batch(q::UpdateBatchPoints {
                        collection_name,
                        wait,
                        operations,
                        ..Default::default()
                    })
                    .await?
                    .result;
                ensure!(
                    result.len() == count
                        && result
                            .iter()
                            .all(|r| r.status() == q::UpdateStatus::Completed),
                    "batch completion: expected {count} completed operations, got {result:?}"
                );
                return Ok(());
            }
            Op::Modify { target, change } => self.modify(target, change).await?,
            Op::Vector {
                id: key,
                space,
                value,
            } => {
                let v = HashMap::from([(space.name().to_owned(), vector(*value))]);
                let p = q::PointVectors {
                    id: Some(id(*key)),
                    vectors: Some(v.into()),
                };
                c.update_vectors(q::UpdatePointVectors {
                    collection_name,
                    wait,
                    points: vec![p],
                    ..Default::default()
                })
                .await?
            }
            Op::RankIndex { enabled: true } | Op::Index { enabled: true } => {
                c.create_field_index(q::CreateFieldIndexCollection {
                    collection_name,
                    wait,
                    field_name,
                    field_type: Some(kind as i32),
                    ..Default::default()
                })
                .await?
            }
            Op::RankIndex { enabled: false } | Op::Index { enabled: false } => {
                c.delete_field_index(q::DeleteFieldIndexCollection {
                    collection_name,
                    wait,
                    field_name,
                    ..Default::default()
                })
                .await?
            }
            Op::Aux { enabled: true } => {
                let cfg = q::DenseVectorCreationConfig {
                    size: 3,
                    distance: self.metric.distance() as i32,
                    ..Default::default()
                };
                c.create_vector_name(q::CreateVectorNameRequest {
                    collection_name,
                    wait,
                    vector_name,
                    vector_config: Some(q::create_vector_name_request::VectorConfig::DenseConfig(
                        cfg,
                    )),
                    ..Default::default()
                })
                .await?
            }
            Op::Aux { enabled: false } => {
                c.delete_vector_name(q::DeleteVectorNameRequest {
                    collection_name,
                    wait,
                    vector_name,
                    ..Default::default()
                })
                .await?
            }
            Op::Dispatch(_) => unreachable!("dispatch handled by runner"),
            Op::Order(_)
            | Op::Rerank { .. }
            | Op::Get { .. }
            | Op::Select { .. }
            | Op::Search(_)
            | Op::Rebuild { .. }
            | Op::Facet { .. }
            | Op::QueryBatch { .. } => {
                unreachable!("read on mutation path")
            }
        };
        ensure!(
            response
                .result
                .as_ref()
                .is_some_and(|r| r.status() == q::UpdateStatus::Completed),
            "incomplete write: {:?}",
            response.result
        );
        Ok(())
    }
}
