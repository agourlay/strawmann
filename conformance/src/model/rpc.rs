//! One gRPC encoding for both targets. All mutations wait for completion.
use super::fields::{Bounds, Field, IndexKind, Part, Point};
use super::state::{
    Change, Direction, Id, Input, Layout, Metric, Mode, Op, Order, Payload, Predicate, Row, Search,
    Space, Storage, Target, Vector,
};
use anyhow::{Context, Result, ensure};
use prost::Message;
use qdrant_client::{Qdrant, QdrantError, qdrant as q};
use std::collections::{BTreeSet, HashMap};
use tonic::codegen::http::uri::PathAndQuery;

pub struct Collection<'a> {
    pub client: &'a Qdrant,
    pub name: &'a str,
    pub metric: Metric,
    pub layout: Layout,
    pub storage: Storage,
    pub graph: Option<Graph>,
}

/// Whose HNSW graph a collection builds, or no graph at all (`m: 0`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Graph {
    Strawmann,
    Qdrant,
}

impl Graph {
    /// Kilobytes a search scans rather than walks. Qdrant refuses less than
    /// 10, which covers a whole history: it vacuums graphs but walks none.
    fn full_scan_threshold(self) -> u64 {
        match self {
            Self::Strawmann => 0,
            Self::Qdrant => 10,
        }
    }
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
        Predicate::Field { field, parts } => vec![field_condition(field.path(), parts).into()],
        Predicate::Element(parts) => {
            let each = |p| field_condition("n", std::slice::from_ref(p)).into();
            let all: Vec<C> = parts.iter().map(each).collect();
            vec![C::nested(Field::Items.name(), q::Filter::must(all))]
        }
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

impl IndexKind {
    fn wire(self) -> q::FieldType {
        match self {
            Self::Integer | Self::Elements => q::FieldType::Integer,
            Self::Float => q::FieldType::Float,
            Self::Keyword => q::FieldType::Keyword,
            Self::Text => q::FieldType::Text,
            Self::Datetime => q::FieldType::Datetime,
            Self::Geo => q::FieldType::Geo,
            Self::Uuid => q::FieldType::Uuid,
            Self::Bool => q::FieldType::Bool,
        }
    }

    pub(super) fn schema(self) -> q::PayloadSchemaType {
        match self {
            Self::Integer | Self::Elements => q::PayloadSchemaType::Integer,
            Self::Float => q::PayloadSchemaType::Float,
            Self::Keyword => q::PayloadSchemaType::Keyword,
            Self::Text => q::PayloadSchemaType::Text,
            Self::Datetime => q::PayloadSchemaType::Datetime,
            Self::Geo => q::PayloadSchemaType::Geo,
            Self::Uuid => q::PayloadSchemaType::Uuid,
            Self::Bool => q::PayloadSchemaType::Bool,
        }
    }
}

fn field_condition(key: &str, parts: &[Part]) -> q::FieldCondition {
    use q::r#match::MatchValue;
    let mut out = q::FieldCondition {
        key: key.into(),
        ..Default::default()
    };
    let point = |p: Point| {
        let (lon, lat) = p.degrees();
        Some(q::GeoPoint { lon, lat })
    };
    let strings = |s: &[String]| q::RepeatedStrings {
        strings: s.to_vec(),
    };
    let integers = |n: &[i64]| q::RepeatedIntegers {
        integers: n.to_vec(),
    };
    for part in parts {
        let matched = match part {
            Part::Is(s) => MatchValue::Keyword(s.clone()),
            Part::Any(list) => MatchValue::Keywords(strings(list)),
            Part::Except(list) => MatchValue::ExceptKeywords(strings(list)),
            Part::IsInt(n) => MatchValue::Integer(*n),
            Part::AnyInt(list) => MatchValue::Integers(integers(list)),
            Part::ExceptInt(list) => MatchValue::ExceptIntegers(integers(list)),
            Part::IsBool(b) => MatchValue::Boolean(*b),
            Part::Prefix(s) => MatchValue::Prefix(s.clone()),
            Part::Substring(s) => MatchValue::Substring(s.clone()),
            Part::Text(s) => MatchValue::Text(s.clone()),
            Part::TextAny(s) => MatchValue::TextAny(s.clone()),
            Part::Range(b) => {
                let Bounds { gt, gte, lt, lte } = b.each(|n| n as f64 / 2.0);
                out.range = Some(q::Range { gt, gte, lt, lte });
                continue;
            }
            Part::During(b) => {
                let Bounds { gt, gte, lt, lte } =
                    b.each(|seconds| q::Timestamp { seconds, nanos: 0 });
                out.datetime_range = Some(q::DatetimeRange { gt, gte, lt, lte });
                continue;
            }
            Part::Radius { center, km } => {
                out.geo_radius = Some(q::GeoRadius {
                    center: point(*center),
                    radius: f32::from(*km) * 1000.0,
                });
                continue;
            }
            Part::Box {
                top_left,
                bottom_right,
            } => {
                out.geo_bounding_box = Some(q::GeoBoundingBox {
                    top_left: point(*top_left),
                    bottom_right: point(*bottom_right),
                });
                continue;
            }
            Part::Count(b) => {
                let Bounds { gt, gte, lt, lte } = b.each(u64::from);
                out.values_count = Some(q::ValuesCount { gt, gte, lt, lte });
                continue;
            }
            Part::Empty(want) => {
                out.is_empty = Some(*want);
                continue;
            }
            Part::Null(want) => {
                out.is_null = Some(*want);
                continue;
            }
        };
        out.r#match = Some(q::Match {
            match_value: Some(matched),
        });
    }
    out
}

fn vector(v: Vector) -> q::Vector {
    match v {
        Vector::Dense(d) => q::Vector::new_dense(d.map(f32::from)),
        Vector::Multi(m) => q::Vector::new_multi(m.map(|d| d.map(f32::from).to_vec())),
        Vector::Sparse { indices, values } => q::Vector::new_sparse(indices, values.map(f32::from)),
    }
}

pub(super) fn query_input(v: Vector) -> q::VectorInput {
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
        m.insert("rank".into(), n.into());
    }
    for (field, value) in &p.fields {
        m.insert(field.name().into(), value.clone().into());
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

pub(super) fn completed(r: &q::UpdateResult) -> bool {
    r.status() == q::UpdateStatus::Completed
}

pub(super) struct Requests<'a> {
    pub name: &'a str,
    pub metric: Metric,
    pub layout: Layout,
    pub storage: Storage,
    pub graph: Option<Graph>,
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
    async fn send(self, client: &Qdrant) -> Result<q::PointsOperationResponse> {
        let mut rpc = super::batch::connect(client).await?;
        let path = PathAndQuery::from_static("/qdrant.Points/CreateFieldIndex");
        let codec = tonic_prost::ProstCodec::<Self, q::PointsOperationResponse>::default();
        let reply = rpc.unary(tonic::Request::new(self), path, codec).await;
        Ok(reply.map_err(QdrantError::from)?.into_inner())
    }
}

pub(super) enum Mutation {
    Upsert(q::UpsertPoints),
    Batch(q::UpdateBatchPoints),
    UpdateVectors(q::UpdatePointVectors),
    DeleteVectors(q::DeletePointVectors),
    Delete(q::DeletePoints),
    Merge(q::SetPayloadPoints),
    Replace(q::SetPayloadPoints),
    Remove(q::DeletePayloadPoints),
    Clear(q::ClearPayloadPoints),
    CreateIndex(q::CreateFieldIndexCollection),
    CreateElementIndex(ElementIndex),
    DropIndex(q::DeleteFieldIndexCollection),
    CreateVector(q::CreateVectorNameRequest),
    DropVector(q::DeleteVectorNameRequest),
    UpdateCollection(Box<q::UpdateCollection>),
}

impl Mutation {
    /// The same write as one operation of an update batch, if there is one.
    fn batched(self) -> Option<q::PointsUpdateOperation> {
        use q::points_update_operation as b;
        let operation = match self {
            Self::Upsert(r) => b::Operation::Upsert(b::PointStructList {
                points: r.points,
                shard_key_selector: r.shard_key_selector,
                update_filter: r.update_filter,
                update_mode: r.update_mode,
            }),
            Self::UpdateVectors(r) => b::Operation::UpdateVectors(b::UpdateVectors {
                points: r.points,
                shard_key_selector: r.shard_key_selector,
                update_filter: r.update_filter,
            }),
            Self::DeleteVectors(r) => b::Operation::DeleteVectors(b::DeleteVectors {
                points_selector: r.points_selector,
                vectors: r.vectors,
                shard_key_selector: r.shard_key_selector,
            }),
            Self::Delete(r) => b::Operation::DeletePoints(b::DeletePoints {
                points: r.points,
                shard_key_selector: r.shard_key_selector,
            }),
            Self::Merge(r) => b::Operation::SetPayload(b::SetPayload {
                payload: r.payload,
                points_selector: r.points_selector,
                shard_key_selector: r.shard_key_selector,
                key: r.key,
            }),
            Self::Replace(r) => b::Operation::OverwritePayload(b::OverwritePayload {
                payload: r.payload,
                points_selector: r.points_selector,
                shard_key_selector: r.shard_key_selector,
                key: r.key,
            }),
            Self::Remove(r) => b::Operation::DeletePayload(b::DeletePayload {
                keys: r.keys,
                points_selector: r.points_selector,
                shard_key_selector: r.shard_key_selector,
            }),
            Self::Clear(r) => b::Operation::ClearPayload(b::ClearPayload {
                points: r.points,
                shard_key_selector: r.shard_key_selector,
            }),
            Self::Batch(_)
            | Self::CreateIndex(_)
            | Self::CreateElementIndex(_)
            | Self::DropIndex(_)
            | Self::CreateVector(_)
            | Self::DropVector(_)
            | Self::UpdateCollection(_) => return None,
        };
        Some(q::PointsUpdateOperation {
            operation: Some(operation),
        })
    }
}

impl Order {
    fn by(&self, start: Option<i64>) -> q::OrderBy {
        q::OrderBy {
            key: "rank".into(),
            direction: Some(match self.direction {
                Direction::Asc => q::Direction::Asc,
                Direction::Desc => q::Direction::Desc,
            } as i32),
            start_from: start.map(|v| q::StartFrom {
                value: Some(q::start_from::Value::Integer(v)),
            }),
        }
    }
}

/// The reads the live runner and the server simulation both send.
impl Requests<'_> {
    pub fn scroll(&self, pred: Option<&Predicate>, page: u8) -> q::ScrollPointsBuilder {
        let req = q::ScrollPointsBuilder::new(self.name)
            .with_payload(true)
            .with_vectors(true)
            .limit(page.into());
        match pred {
            Some(pred) => req.filter(filter(pred)),
            None => req,
        }
    }

    /// `seen` are the rows earlier pages returned: ordered scroll has no ID
    /// cursor, so the next page excludes them.
    pub fn order_scroll(
        &self,
        order: &Order,
        start: Option<i64>,
        seen: &BTreeSet<Id>,
    ) -> q::ScrollPoints {
        let req = self.scroll(None, order.page).order_by(order.by(start));
        let mut conditions = order.filter.as_ref().map(filter).unwrap_or_default();
        if !seen.is_empty() {
            conditions
                .must_not
                .push(q::Condition::has_id(seen.iter().copied().map(id)));
        }
        if order.filter.is_some() || !seen.is_empty() {
            req.filter(conditions).build()
        } else {
            req.build()
        }
    }

    pub fn order_query(&self, order: &Order) -> q::QueryPoints {
        let mut req = q::QueryPointsBuilder::new(self.name)
            .query(q::Query::new_order_by(order.by(order.start)))
            .with_payload(true)
            .with_vectors(true)
            .limit(order.page.into());
        if let Some(pred) = &order.filter {
            req = req.filter(filter(pred));
        }
        req.build()
    }

    pub fn count(&self, pred: Option<&Predicate>) -> q::CountPoints {
        let mut req = q::CountPointsBuilder::new(self.name).exact(true);
        if let Some(pred) = pred {
            req = req.filter(filter(pred));
        }
        req.build()
    }

    pub fn facet(&self, pred: Option<&Predicate>, limit: u8) -> q::FacetCounts {
        q::FacetCounts {
            collection_name: self.name.into(),
            key: "tag".into(),
            filter: pred.map(filter),
            limit: Some(limit.into()),
            exact: Some(true),
            ..Default::default()
        }
    }

    /// The caller chooses the payload.
    pub fn get(&self, key: Id, missing: Id, space: Space) -> q::GetPointsBuilder {
        q::GetPointsBuilder::new(self.name, [id(missing), id(key)]).with_vectors(
            q::VectorsSelector {
                names: vec![space.name().into()],
            },
        )
    }

    pub fn rerank(&self, prefetch: &Search, rescore: &Search) -> q::QueryPoints {
        let mut req = self.query(rescore);
        req.prefetch.push(self.prefetch(prefetch));
        req
    }

    pub(super) fn prefetch(&self, search: &Search) -> q::PrefetchQuery {
        let first = self.query(search);
        q::PrefetchQuery {
            query: first.query,
            using: first.using,
            params: first.params,
            filter: first.filter,
            score_threshold: first.score_threshold,
            limit: first.limit,
            ..Default::default()
        }
    }

    pub fn query_batch(&self, searches: &[Search]) -> q::QueryBatchPoints {
        q::QueryBatchPoints {
            collection_name: self.name.into(),
            query_points: searches.iter().map(|s| self.query(s)).collect(),
            ..Default::default()
        }
    }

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

    /// The same search through the approximate path: quantized candidates,
    /// then rescoring with the original vectors.
    pub fn approximate(&self, search: &Search) -> q::QueryPoints {
        let mut req = self.query(search);
        req.params = Some(
            q::SearchParamsBuilder::default()
                .exact(false)
                // Every row an 8-bit slot can name.
                .hnsw_ef(256)
                .quantization(q::QuantizationSearchParamsBuilder::default().rescore(true))
                .build(),
        );
        req
    }

    pub fn create(&self) -> q::CreateCollection {
        let mut vectors = q::VectorsConfigBuilder::default();
        let mut main = q::VectorParamsBuilder::new(3, self.metric.distance());
        if self.layout == Layout::Multi {
            main = main.multivector_config(q::MultiVectorConfig {
                comparator: q::MultiVectorComparator::MaxSim as i32,
            });
        }
        main = match self.storage {
            Storage::Float32 => main,
            Storage::Float16 => main.datatype(q::Datatype::Float16),
            Storage::Uint8 => main.datatype(q::Datatype::Uint8),
            Storage::Scalar => main.quantization_config(scalar()),
            Storage::Binary => main.quantization_config(q::BinaryQuantizationBuilder::default()),
        };
        if self.layout != Layout::Vectorless {
            vectors.add_named_vector_params(Space::Main.name(), main);
        }
        let mut request = q::CreateCollectionBuilder::new(self.name)
            .vectors_config(vectors)
            .hnsw_config(
                self.graph
                    .map_or(q::HnswConfigDiffBuilder::default().m(0), |g| {
                        q::HnswConfigDiffBuilder::default()
                            .m(4)
                            .ef_construct(32)
                            .full_scan_threshold(g.full_scan_threshold())
                    }),
            );
        if self.layout == Layout::Hybrid {
            request = request.sparse_vectors_config(q::SparseVectorConfig {
                map: HashMap::from([("sparse".into(), q::SparseVectorParams::default())]),
            });
        }
        request.build()
    }

    fn modify(&self, target: &Target, change: &Change) -> Mutation {
        let sel: q::PointsSelector = match target {
            Target::Id(key) => vec![id(*key)].into(),
            Target::Filter(f) => filter(f).into(),
        };
        let collection_name = self.name.into();
        let wait = Some(true);
        match change {
            Change::SetOffers(offers) => Mutation::Merge(q::SetPayloadPoints {
                collection_name,
                wait,
                points_selector: Some(sel),
                key: Some("meta".into()),
                payload: HashMap::from([("offers".into(), serde_json::json!(offers).into())]),
                ..Default::default()
            }),
            Change::Delete => Mutation::Delete(q::DeletePoints {
                collection_name,
                wait,
                points: Some(sel),
                ..Default::default()
            }),
            Change::Clear => Mutation::Clear(q::ClearPayloadPoints {
                collection_name,
                wait,
                points: Some(sel),
                ..Default::default()
            }),
            Change::RemoveTag | Change::RemoveField(_) => {
                Mutation::Remove(q::DeletePayloadPoints {
                    collection_name,
                    wait,
                    points_selector: Some(sel),
                    keys: vec![if let Change::RemoveField(field) = change {
                        field.name().into()
                    } else {
                        "tag".into()
                    }],
                    ..Default::default()
                })
            }
            Change::DropVector(s) => Mutation::DeleteVectors(q::DeletePointVectors {
                collection_name,
                wait,
                points_selector: Some(sel),
                vectors: Some(q::VectorsSelector {
                    names: vec![s.name().into()],
                }),
                ..Default::default()
            }),
            Change::Merge(p) | Change::Replace(p) => {
                let req = q::SetPayloadPoints {
                    collection_name,
                    wait,
                    points_selector: Some(sel),
                    payload: payload(p),
                    ..Default::default()
                };
                if matches!(change, Change::Merge(_)) {
                    Mutation::Merge(req)
                } else {
                    Mutation::Replace(req)
                }
            }
        }
    }

    pub fn mutation(&self, op: &Op) -> Mutation {
        let collection_name = self.name.into();
        let wait = Some(true);
        let (field_name, kind) = if let Op::RankIndex { .. } = op {
            ("rank".into(), q::FieldType::Integer)
        } else if let Op::FieldIndex { field, kind } = op {
            let kind = kind.map_or(q::FieldType::Keyword, IndexKind::wire);
            (field.path().into(), kind)
        } else {
            ("tag".into(), q::FieldType::Keyword)
        };
        let vector_name = Space::Aux.name().into();
        match op {
            Op::Write { mode, rows } => {
                let (update_mode, update_filter) = match mode {
                    Mode::Upsert => (None, None),
                    Mode::Insert => (Some(q::UpdateMode::InsertOnly as i32), None),
                    Mode::Update => (Some(q::UpdateMode::UpdateOnly as i32), None),
                    Mode::If(f) => (None, Some(filter(f))),
                    Mode::UpdateIf(f) => (Some(q::UpdateMode::UpdateOnly as i32), Some(filter(f))),
                };
                Mutation::Upsert(q::UpsertPoints {
                    collection_name,
                    wait,
                    points: rows.iter().map(point).collect(),
                    update_mode,
                    update_filter,
                    ..Default::default()
                })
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
                Mutation::Batch(q::UpdateBatchPoints {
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
            }
            Op::Reject { first, last } => {
                let bad = invalid_point(*last);
                Mutation::Upsert(q::UpsertPoints {
                    collection_name,
                    wait,
                    points: vec![point(first), bad],
                    ..Default::default()
                })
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
                let operations = operations
                    .into_iter()
                    .map(|op| q::PointsUpdateOperation {
                        operation: Some(op),
                    })
                    .collect();
                Mutation::Batch(q::UpdateBatchPoints {
                    collection_name,
                    wait,
                    operations,
                    ..Default::default()
                })
            }
            Op::Modify { target, change } => self.modify(target, change),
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
                Mutation::UpdateVectors(q::UpdatePointVectors {
                    collection_name,
                    wait,
                    points: vec![p],
                    ..Default::default()
                })
            }
            Op::FieldIndex {
                kind: Some(IndexKind::Elements),
                ..
            } => Mutation::CreateElementIndex(ElementIndex {
                collection_name,
                wait,
                field_name,
                field_type: Some(kind as i32),
                params: Some(IndexParams {
                    integer: Some(IntegerParams {
                        nested: Some(Field::Items.name().into()),
                    }),
                }),
            }),
            Op::RankIndex { enabled: true }
            | Op::Index { enabled: true }
            | Op::FieldIndex { kind: Some(_), .. } => {
                Mutation::CreateIndex(q::CreateFieldIndexCollection {
                    collection_name,
                    wait,
                    field_name,
                    field_type: Some(kind as i32),
                    ..Default::default()
                })
            }
            Op::RankIndex { enabled: false }
            | Op::Index { enabled: false }
            | Op::FieldIndex { kind: None, .. } => {
                Mutation::DropIndex(q::DeleteFieldIndexCollection {
                    collection_name,
                    wait,
                    field_name,
                    ..Default::default()
                })
            }
            Op::Aux { enabled: true } => {
                let cfg = q::DenseVectorCreationConfig {
                    size: 3,
                    distance: self.metric.distance() as i32,
                    ..Default::default()
                };
                Mutation::CreateVector(q::CreateVectorNameRequest {
                    collection_name,
                    wait,
                    vector_name,
                    vector_config: Some(q::create_vector_name_request::VectorConfig::DenseConfig(
                        cfg,
                    )),
                    ..Default::default()
                })
            }
            Op::Aux { enabled: false } => Mutation::DropVector(q::DeleteVectorNameRequest {
                collection_name,
                wait,
                vector_name,
                ..Default::default()
            }),
            Op::Optimize => Mutation::UpdateCollection(Box::new(optimize(self.name))),
            Op::Quantize { storage } => {
                Mutation::UpdateCollection(Box::new(quantize(self.name, *storage)))
            }
            Op::Dispatch(_) | Op::Race(_) => unreachable!("handled by the runner"),
            Op::Order(_)
            | Op::Rerank { .. }
            | Op::Get { .. }
            | Op::Select { .. }
            | Op::Search(_)
            | Op::Approximate(_)
            | Op::Groups(_)
            | Op::Formula(_)
            | Op::Recommend(_)
            | Op::Raw(_)
            | Op::Rebuild { .. }
            | Op::Facet { .. }
            | Op::Restart
            | Op::QueryBatch { .. } => {
                unreachable!("read on mutation path")
            }
        }
    }
}

impl Collection<'_> {
    pub(super) fn requests(&self) -> Requests<'_> {
        Requests {
            name: self.name,
            metric: self.metric,
            layout: self.layout,
            storage: self.storage,
            graph: self.graph,
        }
    }
    pub async fn create(&self) -> Result<()> {
        ensure!(
            self.client
                .create_collection(self.requests().create())
                .await?
                .result,
            "collection creation refused"
        );
        Ok(())
    }
    pub(super) async fn info(&self) -> Result<q::CollectionInfo> {
        let reply = self.client.collection_info(self.name).await?;
        reply.result.context("missing collection info")
    }

    /// `None` once the collection is green with an idle, healthy optimizer,
    /// else what it reports instead.
    pub(super) async fn busy(&self) -> Result<Option<String>> {
        let info = self.info().await?;
        let idle = info
            .optimizer_status
            .as_ref()
            .is_none_or(|s| s.ok && s.error.is_empty());
        Ok((info.status() != q::CollectionStatus::Green || !idle)
            .then(|| format!("{:?} {:?}", info.status(), info.optimizer_status)))
    }

    /// Send `ops` as one update batch.
    pub async fn mutate_together(&self, ops: &[Op]) -> Result<()> {
        let operations = ops
            .iter()
            .map(|op| self.requests().mutation(op).batched())
            .collect::<Option<_>>()
            .context("a batch holds only writes of points")?;
        self.update_batch(q::UpdateBatchPoints {
            collection_name: self.name.into(),
            wait: Some(true),
            operations,
            ..Default::default()
        })
        .await
    }

    async fn update_batch(&self, req: q::UpdateBatchPoints) -> Result<()> {
        let count = req.operations.len();
        let result = self.client.update_points_batch(req).await?.result;
        ensure!(
            result.len() == count && result.iter().all(completed),
            "batch completion: expected {count} completed operations, got {result:?}"
        );
        Ok(())
    }

    pub async fn mutate(&self, op: &Op) -> Result<()> {
        let c = self.client;
        let response = match self.requests().mutation(op) {
            Mutation::Batch(req) => return self.update_batch(req).await,
            Mutation::UpdateCollection(r) => {
                let done = c.update_collection(*r).await?.result;
                ensure!(done, "collection update not acknowledged");
                return Ok(());
            }
            Mutation::Upsert(r) => c.upsert_points(r).await?,
            Mutation::UpdateVectors(r) => c.update_vectors(r).await?,
            Mutation::DeleteVectors(r) => c.delete_vectors(r).await?,
            Mutation::Delete(r) => c.delete_points(r).await?,
            Mutation::Merge(r) => c.set_payload(r).await?,
            Mutation::Replace(r) => c.overwrite_payload(r).await?,
            Mutation::Remove(r) => c.delete_payload(r).await?,
            Mutation::Clear(r) => c.clear_payload(r).await?,
            Mutation::CreateIndex(r) => c.create_field_index(r).await?,
            Mutation::CreateElementIndex(r) => r.send(c).await?,
            Mutation::DropIndex(r) => c.delete_field_index(r).await?,
            Mutation::CreateVector(r) => c.create_vector_name(r).await?,
            Mutation::DropVector(r) => c.delete_vector_name(r).await?,
        };
        ensure!(
            response.result.as_ref().is_some_and(completed),
            "incomplete write: {:?}",
            response.result
        );
        Ok(())
    }
}

fn scalar() -> q::ScalarQuantizationBuilder {
    q::ScalarQuantizationBuilder::default().r#type(q::QuantizationType::Int8.into())
}

/// The runtime form of a storage. The datatype is fixed at create, so for
/// those storages it only states that nothing is quantized.
fn quantization(storage: Storage) -> q::quantization_config_diff::Quantization {
    use q::quantization_config_diff::Quantization;
    match storage {
        Storage::Scalar => scalar().into(),
        Storage::Binary => q::BinaryQuantizationBuilder::default().into(),
        Storage::Float32 | Storage::Float16 | Storage::Uint8 => {
            Quantization::Disabled(q::Disabled {})
        }
    }
}

/// A runtime quantization change on the main vector, as a per-vector diff.
pub(super) fn quantize(name: &str, storage: Storage) -> q::UpdateCollection {
    let main = q::VectorParamsDiff {
        quantization_config: Some(q::QuantizationConfigDiff {
            quantization: Some(quantization(storage)),
        }),
        ..Default::default()
    };
    q::UpdateCollectionBuilder::new(name)
        .vectors_config(q::VectorsConfigDiff {
            config: Some(q::vectors_config_diff::Config::ParamsMap(
                q::VectorParamsDiffMap {
                    map: [(Space::Main.name().to_owned(), main)].into(),
                },
            )),
        })
        .build()
}

/// Merge into one segment and index it whatever its size, and vacuum any
/// deletion once a segment holds 100 vectors (Qdrant's smallest allowed).
/// Qdrant then holds an immutable indexed segment, and later writes leave
/// outdated copies there. Strawmann applies the vacuum settings and accepts
/// the segment settings, which do not change what a read returns.
pub(super) fn optimize(name: &str) -> q::UpdateCollection {
    q::UpdateCollectionBuilder::new(name)
        .optimizers_config(
            q::OptimizersConfigDiffBuilder::default()
                .default_segment_number(1)
                .indexing_threshold(1)
                .deleted_threshold(0.0)
                .vacuum_min_vector_number(100),
        )
        .build()
}
