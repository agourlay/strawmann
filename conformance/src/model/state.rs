//! Pure reference semantics. Keep this independent of the client and the server.
use super::fields::{self, Field, IndexKind, Part};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub type Id = u8;
pub type Dense = [i8; 3];

// The dense representation keeps existing v1 JSON histories readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Vector {
    Dense(Dense),
    Sparse { indices: [u32; 2], values: [i8; 2] },
    Multi([Dense; 2]),
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    #[default]
    Dense,
    Hybrid,
    Multi,
    Vectorless,
}

impl Layout {
    fn accepts(self, space: Space, v: Vector) -> bool {
        match (space, v) {
            (Space::Sparse, Vector::Sparse { indices, values }) => {
                self == Self::Hybrid && indices[0] < indices[1] && !values.contains(&0)
            }
            (Space::Main, Vector::Multi(_)) => self == Self::Multi,
            (Space::Main, Vector::Dense(_)) => self != Self::Multi,
            (Space::Aux, Vector::Dense(_)) => true,
            _ => false,
        }
    }
}

impl Vector {
    // A disjoint sparse row is absent. Shared dimensions can sum to zero.
    pub fn score(self, stored: Self, metric: Metric) -> Option<f32> {
        match (self, stored) {
            (Self::Dense(a), Self::Dense(b)) => Some(metric.score(a, b)),
            (
                Self::Sparse {
                    indices: a,
                    values: x,
                },
                Self::Sparse {
                    indices: b,
                    values: y,
                },
            ) => {
                let mut score = None;
                for (i, v) in a.into_iter().zip(x) {
                    if let Some(j) = b.iter().position(|k| *k == i) {
                        *score.get_or_insert(0.0) += f32::from(v) * f32::from(y[j]);
                    }
                }
                score
            }
            (Self::Multi(a), Self::Multi(b)) => Some(
                a.into_iter()
                    .map(|q| {
                        b.into_iter()
                            .map(|r| Metric::Dot.score(q, r))
                            .fold(f32::NEG_INFINITY, f32::max)
                    })
                    .sum(),
            ),
            _ => unreachable!("trace validation enforces the space's shape"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Dot,
    Manhattan,
    Euclid,
    Cosine,
}

/// How the main vector is stored. Aux stays float32 and sparse is unaffected.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Storage {
    #[default]
    Float32,
    Float16,
    Uint8,
    Scalar,
    Binary,
    Turbo,
}

impl Storage {
    pub fn is_float32(&self) -> bool {
        *self == Self::Float32
    }

    /// The storages a runtime quantization change moves between: the
    /// datatype is fixed at create, so only float32 vectors qualify.
    pub fn requantizable(self) -> bool {
        self == Self::Float32 || self.quantized()
    }

    /// The next storage in the float32, scalar, binary, turbo rotation.
    pub fn requantized(self, metric: Metric) -> Self {
        match self {
            Self::Scalar => Self::Binary,
            Self::Binary if Self::Turbo.supports(metric) => Self::Turbo,
            Self::Binary | Self::Turbo => Self::Float32,
            Self::Float32 | Self::Float16 | Self::Uint8 => Self::Scalar,
        }
    }

    /// Strawmann does not implement TurboQuant under the Manhattan distance.
    pub fn supports(self, metric: Metric) -> bool {
        self != Self::Turbo || metric != Metric::Manhattan
    }

    /// Exact search reads the original vectors, so quantization only shows in
    /// approximate searches.
    pub fn quantized(self) -> bool {
        matches!(self, Self::Scalar | Self::Binary | Self::Turbo)
    }

    /// What storage keeps of a main vector: uint8 saturates as Rust's `as u8`
    /// does, so negative components become 0. The other storages keep the
    /// model's small integers exactly.
    pub fn kept(self, v: Vector) -> Vector {
        let clamp = |d: Dense| d.map(|x| x.max(0));
        match (self, v) {
            (Self::Uint8, Vector::Dense(d)) => Vector::Dense(clamp(d)),
            (Self::Uint8, Vector::Multi(rows)) => Vector::Multi(rows.map(clamp)),
            _ => v,
        }
    }

    /// The stored components of a main dense vector, as an engine returns them.
    /// Cosine normalises at ingest, and float16 then rounds the unit vector.
    pub fn components(self, metric: Metric, v: Dense) -> [f32; 3] {
        let unit = metric.normalized(v);
        if self == Self::Float16 {
            unit.map(|x| half::f16::from_f32(x).to_f32())
        } else {
            unit
        }
    }

    /// Score of a main vector against a stored one. Float16 cosine rounds both
    /// the stored unit vector and the normalised query to float16 and sums the
    /// products in float32. Every other case is exact on the model's integers.
    ///
    /// A query `by_id` is the stored float16 unit vector, whose squared length
    /// misses 1 by more than Qdrant's 1e-6 (`is_length_zero_or_normalized`), so
    /// both engines normalise it again in float32 and round it once more.
    pub fn score(self, query: Vector, by_id: bool, stored: Vector, metric: Metric) -> Option<f32> {
        match (self, metric, query, stored) {
            (Self::Float16, Metric::Cosine, Vector::Dense(a), Vector::Dense(b)) => {
                let mut q = self.components(metric, a);
                if by_id {
                    q = cosine_preprocess(q).map(|x| half::f16::from_f32(x).to_f32());
                }
                Some(
                    q.into_iter()
                        .zip(self.components(metric, b))
                        .map(|(x, y)| x * y)
                        .sum(),
                )
            }
            _ => query.score(stored, metric),
        }
    }
}

/// Qdrant's `cosine_preprocess`: in float32, and a vector already of unit
/// length (or zero) within 1e-6 of its squared length is left alone.
fn cosine_preprocess(v: [f32; 3]) -> [f32; 3] {
    let length: f32 = v.iter().map(|x| x * x).sum();
    if length < f32::EPSILON || (length - 1.0).abs() <= 1.0e-6 {
        return v;
    }
    let length = length.sqrt();
    v.map(|x| x / length)
}

impl Metric {
    pub fn normalized(self, v: Dense) -> [f32; 3] {
        let v = v.map(f32::from);
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if self == Self::Cosine && norm != 0.0 {
            v.map(|x| x / norm)
        } else {
            v
        }
    }
    fn score(self, a: Dense, b: Dense) -> f32 {
        if self == Self::Cosine {
            let sum = |x: Dense| x.map(f64::from).iter().map(|v| v * v).sum::<f64>();
            let norm = (sum(a) * sum(b)).sqrt();
            if norm == 0.0 {
                return 0.0;
            }
            let dot = a
                .into_iter()
                .zip(b)
                .map(|(x, y)| f64::from(x) * f64::from(y))
                .sum::<f64>();
            return (dot / norm) as f32;
        }
        let terms = a.into_iter().zip(b).map(|(x, y)| {
            let (x, y) = (f32::from(x), f32::from(y));
            match self {
                Self::Dot | Self::Cosine => x * y,
                Self::Manhattan => (x - y).abs(),
                Self::Euclid => (x - y) * (x - y),
            }
        });
        let sum: f32 = terms.sum();
        if self == Self::Euclid {
            sum.sqrt()
        } else {
            sum
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Space {
    Main,
    Aux,
    Sparse,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    pub shop: String,
    pub price: i16,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Payload {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offers: Option<Vec<Offer>>,
    pub tag: Option<String>,
    pub rank: Option<i64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<Field, Value>,
}

impl Payload {
    fn has_null(&self) -> bool {
        self.fields.values().any(Value::is_null)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub id: Id,
    pub vectors: BTreeMap<Space, Vector>,
    pub payload: Payload,
}

impl Row {
    pub fn bare(&self) -> bool {
        self.payload == Payload::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Predicate {
    Tag(String),
    Except(Vec<String>),
    Ids(Vec<Id>),
    Not(Box<Predicate>),
    MinShould {
        minimum: u8,
        conditions: Vec<Predicate>,
    },
    Prefix(String),
    AtLeast(i16),
    Has(Space),
    MissingTag,
    Both(String, i16),
    Offer(String, i16),
    /// One condition on one typed field. Its parts are ORed.
    Field {
        field: Field,
        parts: Vec<Part>,
    },
    /// A nested filter: one element of the items meets every part.
    Element(Vec<Part>),
}

impl Predicate {
    pub(super) fn valid(&self, state: &State, depth: u8) -> bool {
        if depth > 4 {
            return false;
        }
        match self {
            Self::Has(space) => state.active(*space),
            Self::Ids(ids) => !ids.is_empty(),
            Self::Except(tags) => !tags.is_empty(),
            Self::Not(condition) => condition.valid(state, depth + 1),
            Self::MinShould {
                minimum,
                conditions,
            } => {
                (1..=conditions.len()).contains(&usize::from(*minimum))
                    && conditions.len() <= 8
                    && conditions.iter().all(|c| c.valid(state, depth + 1))
            }
            Self::Field { field, parts } => {
                let indexed = state.field_indexes.contains_key(field);
                fields::valid(*field, parts, state.portable && indexed)
            }
            Self::Element(parts) => {
                let index = state.field_indexes.get(&Field::Items).copied();
                fields::valid_together(index.filter(|_| state.portable), parts)
            }
            Self::Tag(_)
            | Self::Prefix(_)
            | Self::AtLeast(_)
            | Self::MissingTag
            | Self::Both(..)
            | Self::Offer(..) => true,
        }
    }

    pub fn matches(&self, row: &Row, indexes: &Indexes) -> bool {
        let p = &row.payload;
        match self {
            Self::Field { field, parts } => fields::matches(
                *field,
                indexes.get(field).copied(),
                parts,
                p.fields.get(field),
            ),
            Self::Element(parts) => {
                let field = Field::Items;
                fields::one_element(indexes.get(&field).copied(), parts, p.fields.get(&field))
            }
            Self::Except(tags) => p.tag.as_ref().is_some_and(|t| !tags.contains(t)),
            Self::Ids(ids) => ids.contains(&row.id),
            Self::Not(condition) => !condition.matches(row, indexes),
            Self::MinShould {
                minimum,
                conditions,
            } => {
                conditions
                    .iter()
                    .filter(|c| c.matches(row, indexes))
                    .count()
                    >= usize::from(*minimum)
            }
            Self::Tag(t) => p.tag.as_ref() == Some(t),
            Self::Prefix(s) => p.tag.as_ref().is_some_and(|t| t.starts_with(s)),
            Self::AtLeast(n) => p.rank.is_some_and(|r| r >= i64::from(*n)),
            Self::Has(v) => row.vectors.contains_key(v),
            Self::MissingTag => p.tag.is_none(),
            Self::Offer(shop, price) => p
                .offers
                .iter()
                .flatten()
                .any(|o| &o.shop == shop && o.price <= *price),
            Self::Both(t, n) => {
                p.tag.as_ref() == Some(t) && p.rank.is_some_and(|r| r >= i64::from(*n))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Id(Id),
    Filter(Predicate),
}

impl Target {
    fn matches(&self, row: &Row, indexes: &Indexes) -> bool {
        match self {
            Self::Id(i) => row.id == *i,
            Self::Filter(f) => f.matches(row, indexes),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Upsert,
    Insert,
    Update,
    If(Predicate),
    UpdateIf(Predicate),
}

impl Mode {
    pub fn accepts(&self, old: Option<&Row>, indexes: &Indexes) -> bool {
        match self {
            Mode::Upsert => true,
            Mode::Insert => old.is_none(),
            Mode::Update => old.is_some(),
            Mode::UpdateIf(f) => old.is_some_and(|r| f.matches(r, indexes)),
            Mode::If(f) => old.is_none_or(|r| f.matches(r, indexes)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Change {
    SetOffers(Vec<Offer>),
    Merge(Payload),
    Replace(Payload),
    RemoveTag,
    RemoveField(Field),
    Clear,
    Delete,
    DropVector(Space),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Input {
    Vector(Vector),
    ById { id: Id },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    pub space: Space,
    pub query: Input,
    pub filter: Option<Predicate>,
    pub limit: u8,
    #[serde(default)]
    pub offset: u8,
    pub threshold: Option<i16>,
    #[serde(default)]
    pub with_data: bool,
}

impl Search {
    pub(super) fn valid(&self, state: &State) -> bool {
        state.active(self.space)
            && self.limit > 0
            && self.filter.as_ref().is_none_or(|f| f.valid(state, 0))
            && match self.query {
                Input::Vector(v) => state.layout.accepts(self.space, v),
                Input::ById { id } => state
                    .rows
                    .get(&id)
                    .is_some_and(|r| r.vectors.contains_key(&self.space)),
            }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Asc,
    Desc,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Order {
    pub direction: Direction,
    pub start: Option<i64>,
    pub filter: Option<Predicate>,
    pub page: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupKey {
    Tag,
    Rank,
}

/// The search's own `limit` is the number of groups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Groups {
    pub search: Search,
    pub by: GroupKey,
    /// Leave `limit` out of the request.
    pub default_limit: bool,
    pub size: Option<u8>,
}

/// `$score + 3 * (tag is "tag") + rank`, over what the prefetch returns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Formula {
    pub prefetch: Search,
    pub tag: String,
    /// The rank of a row that has none.
    pub rank: i8,
    pub limit: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    Average,
    Best,
    Sum,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recommend {
    pub space: Space,
    pub positive: Vec<Input>,
    pub negative: Vec<Input>,
    pub strategy: Strategy,
    pub filter: Option<Predicate>,
    pub limit: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawCall {
    Upsert,
    Delete,
    UpdateBatch,
    Query,
    Count,
}

/// What follows a request that is valid up to there, and would change or read
/// rows were it accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Damage {
    /// A message field as a number.
    WireType,
    /// A field longer than the request.
    Truncated,
    /// Field number 0.
    ZeroField,
    /// A wire type that does not exist.
    UnknownWireType,
    /// A number of eleven bytes.
    Overlong,
    /// A collection name that is not UTF-8.
    Utf8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Raw {
    /// Must be refused.
    Broken {
        call: RawCall,
        damage: Damage,
        id: Id,
    },
    /// A formula that scores the rows of a slice 1 and the others 0. An engine
    /// may answer it or not support it.
    SliceFormula { total: u8, index: u8 },
}

impl Raw {
    pub fn valid(&self) -> bool {
        match self {
            Self::Broken { .. } => true,
            Self::SliceFormula { total, index } => index < total,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MissingQuery {
    pub slot: u8,
    pub kind: MissingKind,
    pub id: Id,
    pub space: Space,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingKind {
    Point,
    Vector,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Client {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Delivery {
    Deliver,
    DropRequest,
    LoseReply,
    Retry,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dispatch {
    pub tick: u32,
    pub client: Client,
    pub request: u32,
    pub delivery: Delivery,
    pub action: Box<Op>,
}

/// Requests from several clients at once, each client's in turn. They touch
/// only the points of `after`, whose rows are written once the outcome has been
/// checked: which outcome it was is the server's choice, and the rest of the
/// history was generated without knowing it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Race {
    pub clients: Vec<Vec<Op>>,
    pub after: Vec<Row>,
    /// How many consecutive writes a client sends as one update batch, 0 for
    /// none.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub batch: usize,
    /// Kill Qdrant once this many requests were answered, 0 for never. It is
    /// started again when every client has noticed. Strawmann keeps nothing
    /// across a restart, so there the race runs to its end.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub kill: usize,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes a reference"
)]
fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl Predicate {
    /// `self` on the given points only.
    pub fn within(self, ids: Vec<Id>) -> Self {
        Self::MinShould {
            minimum: 2,
            conditions: vec![Self::Ids(ids), self],
        }
    }

    /// Whether the condition reads this typed field.
    fn reads(&self, field: Field) -> bool {
        match self {
            Self::Field { field: read, .. } => *read == field,
            Self::Element(_) => field == Field::Items,
            Self::Not(condition) => condition.reads(field),
            Self::MinShould { conditions, .. } => conditions.iter().any(|c| c.reads(field)),
            Self::Tag(_)
            | Self::Except(_)
            | Self::Ids(_)
            | Self::Prefix(_)
            | Self::AtLeast(_)
            | Self::Has(_)
            | Self::MissingTag
            | Self::Both(..)
            | Self::Offer(..) => false,
        }
    }

    /// The points `within` limits a filter to, none for any other filter.
    fn confined_to(&self) -> &[Id] {
        if let Self::MinShould {
            minimum: 2,
            conditions,
        } = self
            && let [Self::Ids(ids), _] = &conditions[..]
        {
            ids
        } else {
            &[]
        }
    }
}

impl Race {
    /// Whether a condition of its writes reads this typed field.
    pub fn reads(&self, field: Field) -> bool {
        let condition = |op: &Op| {
            if let Op::Write {
                mode: Mode::If(f) | Mode::UpdateIf(f),
                ..
            }
            | Op::Modify {
                target: Target::Filter(f),
                ..
            } = op
            {
                f.reads(field)
            } else {
                false
            }
        };
        self.clients.iter().flatten().any(condition)
    }

    fn valid(&self, state: &State) -> bool {
        let raced = |id: &Id| self.after.iter().any(|r| r.id == *id);
        let contained = |op: &Op| {
            if let Op::Write { rows, .. } = op {
                rows.iter().all(|r| raced(&r.id)) && state.valid(op)
            } else if let Op::Vector { id, space, value } = op {
                // The point may be gone by then, which is NOT_FOUND.
                raced(id) && state.active(*space) && state.layout.accepts(*space, *value)
            } else if let Op::Modify { target, change } = op {
                // Any order can leave a point without a payload.
                let stored_null = matches!(change, Change::Merge(p) if p.has_null());
                let ids = match target {
                    Target::Id(id) => std::slice::from_ref(id),
                    Target::Filter(filter) => filter.confined_to(),
                };
                !(state.portable && stored_null)
                    && !ids.is_empty()
                    && ids.iter().all(raced)
                    && state.valid(op)
            } else {
                matches!(op, Op::Optimize)
            }
        };
        let after = Op::Write {
            mode: Mode::Upsert,
            rows: self.after.clone(),
        };
        let calls: usize = self.clients.iter().map(Vec::len).sum();
        (2..=3).contains(&self.clients.len())
            && calls <= 15
            && self.clients.iter().all(|c| !c.is_empty())
            && self.clients.iter().flatten().all(contained)
            && state.valid(&after)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Op {
    Dispatch(Dispatch),
    Race(Race),
    Write {
        mode: Mode,
        rows: Vec<Row>,
    },
    Batch {
        row: Row,
        rank: i16,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mark: Option<String>,
    },
    Modify {
        target: Target,
        change: Change,
    },
    Vector {
        id: Id,
        space: Space,
        value: Vector,
    },
    // The second row is sent with a truncated vector. No row may change.
    Reject {
        first: Row,
        last: Id,
    },
    RejectBatch {
        id: Id,
    },
    Get {
        id: Id,
        missing: Id,
        space: Space,
    },
    RankIndex {
        enabled: bool,
    },
    Order(Order),
    Rerank {
        prefetch: Search,
        rescore: Search,
    },
    Index {
        enabled: bool,
    },
    /// Index one typed field, or drop its index.
    FieldIndex {
        field: Field,
        kind: Option<IndexKind>,
    },
    Aux {
        enabled: bool,
    },
    Select {
        filter: Predicate,
        page: u8,
    },
    Search(Search),
    /// A search with `exact: false` and rescoring, the path that reads
    /// quantized vectors. Its recall is not guaranteed, so the check is that
    /// every hit is eligible, scored and ordered as the model scores it.
    Approximate(Search),
    Groups(Groups),
    Formula(Formula),
    Recommend(Recommend),
    Raw(Raw),
    QueryBatch {
        searches: Vec<Search>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing: Option<MissingQuery>,
    },
    Rebuild {
        probes: Vec<Op>,
    },
    Facet {
        filter: Option<Predicate>,
        limit: u8,
    },
    /// Rank by BM25 every row whose text holds a word of `query`. The scores
    /// are not checked: they depend on every other text of the collection.
    Text {
        query: String,
        filter: Option<Predicate>,
    },
    /// Ask both engines to compact into one optimized segment and vacuum
    /// deletions, then wait until the collection is green. Rows are
    /// unchanged; later reads must not depend on the segment layout.
    Optimize,
    /// Change the main vector's quantization at runtime: switch it on,
    /// change it or remove it (`float32`). Engines re-quantize in the
    /// background, so the op does not wait for green.
    Quantize {
        storage: Storage,
    },
    /// Kill Qdrant without warning and start it again on the same storage,
    /// when the runner owns it. Strawmann does not persist across restarts,
    /// so there, as against a `--qdrant` URL, nothing happens; the reads that
    /// follow check the same model either way.
    Restart,
}

/// The indexed typed fields. They decide which stored values a condition sees.
pub type Indexes = BTreeMap<Field, IndexKind>;

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub layout: Layout,
    pub storage: Storage,
    pub rows: BTreeMap<Id, Row>,
    pub indexed: bool,
    pub rank_index: bool,
    pub field_indexes: Indexes,
    /// Refuse the conditions the two engines answer differently on purpose.
    pub portable: bool,
    pub aux: bool,
}

/// What an operation does to a collection. Lists of operations elsewhere are
/// written in these terms, so a new operation is placed once, here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    /// Changes rows. Only these can be delivered late, twice or never.
    Rows,
    /// A write the server must refuse, leaving the rows alone.
    Refused,
    /// Creates or drops an index or a vector name.
    Schema,
    /// Has the engine rebuild segments. No row changes.
    Segments,
    /// One read, checked against the model's rows.
    Read,
    /// Reads of this collection and of a fresh copy.
    Rebuild,
    Restart,
    /// A row change from a simulated client, with its delivery.
    Dispatch,
    /// Row changes from several clients at once.
    Race,
}

impl Op {
    pub fn kind(&self) -> OpKind {
        match self {
            Self::Write { .. } | Self::Batch { .. } | Self::Modify { .. } | Self::Vector { .. } => {
                OpKind::Rows
            }
            Self::Reject { .. } | Self::RejectBatch { .. } => OpKind::Refused,
            Self::RankIndex { .. }
            | Self::Index { .. }
            | Self::FieldIndex { .. }
            | Self::Aux { .. } => OpKind::Schema,
            Self::Optimize | Self::Quantize { .. } => OpKind::Segments,
            Self::Get { .. }
            | Self::Order(_)
            | Self::Rerank { .. }
            | Self::Select { .. }
            | Self::Search(_)
            | Self::Approximate(_)
            | Self::Groups(_)
            | Self::Formula(_)
            | Self::Recommend(_)
            | Self::Raw(_)
            | Self::QueryBatch { .. }
            | Self::Text { .. }
            | Self::Facet { .. } => OpKind::Read,
            Self::Rebuild { .. } => OpKind::Rebuild,
            Self::Restart => OpKind::Restart,
            Self::Dispatch(_) => OpKind::Dispatch,
            Self::Race(_) => OpKind::Race,
        }
    }

    /// The operation's name in a trace, such as `rank_index`.
    pub fn tag(&self) -> String {
        let value = serde_json::to_value(self).ok();
        let tag = value.and_then(|v| Some(v.get("op")?.as_str()?.to_owned()));
        tag.unwrap_or_default()
    }

    /// Whether the operation only observes the collection.
    pub fn observes(&self) -> bool {
        matches!(self.kind(), OpKind::Read | OpKind::Rebuild)
    }

    pub fn delivered(&self) -> Option<&Self> {
        if let Self::Dispatch(event) = self {
            (event.delivery != Delivery::DropRequest).then_some(&event.action)
        } else {
            Some(self)
        }
    }

    // Removing writes during reduction can move a tie across the cutoff. The
    // rest is what takes the metric to judge.
    pub fn unambiguous(&self, state: &State, metric: Metric) -> bool {
        if let Op::Rerank { prefetch, .. } = self {
            return prefetch.complete_limit(state, metric) == usize::from(prefetch.limit);
        }
        if let Op::Formula(Formula { prefetch, .. }) = self {
            return prefetch.complete_limit(state, metric) == usize::from(prefetch.limit);
        }
        if let Op::Recommend(recommend) = self {
            return recommend.valid(state, metric);
        }
        if let Op::Quantize { storage } = self {
            return storage.supports(metric);
        }
        if let Op::Rebuild { probes } = self {
            return probes.iter().all(|op| op.unambiguous(state, metric));
        }
        true
    }
}

impl State {
    /// The gRPC status an operation must be refused with. A delete of a missing
    /// point succeeds. Payload and vector edits by ID require an existing
    /// point, even when the edit is empty.
    pub fn refusal(&self, op: &Op) -> Option<i32> {
        const INVALID_ARGUMENT: i32 = 3;
        const NOT_FOUND: i32 = 5;
        let edited = if let Op::Modify {
            target: Target::Id(id),
            change,
        } = op
        {
            (!matches!(change, Change::Delete)).then_some(id)
        } else if let Op::Vector { id, .. } = op {
            Some(id)
        } else {
            None
        };
        if op.kind() == OpKind::Refused {
            Some(INVALID_ARGUMENT)
        } else {
            edited
                .is_some_and(|id| !self.rows.contains_key(id))
                .then_some(NOT_FOUND)
        }
    }

    pub fn active(&self, s: Space) -> bool {
        match s {
            Space::Main => self.layout != Layout::Vectorless,
            Space::Aux => self.aux,
            Space::Sparse => self.layout == Layout::Hybrid,
        }
    }

    // Reject invalid subsequences during reduction. Removing a schema change
    // cannot turn an ordinary vector operation into a negative test.
    pub fn valid(&self, op: &Op) -> bool {
        let valid_row = |r: &Row| {
            r.vectors
                .iter()
                .all(|(s, v)| self.active(*s) && self.layout.accepts(*s, *v))
        };
        let valid_filter = |f: &Predicate| f.valid(self, 0);
        match op {
            Op::Dispatch(event) => event.action.kind() == OpKind::Rows && self.valid(&event.action),
            Op::Race(race) => race.valid(self),
            Op::Optimize | Op::Restart => true,
            Op::Quantize { storage } => {
                self.storage.requantizable()
                    && storage.requantizable()
                    && matches!(self.layout, Layout::Dense | Layout::Hybrid)
            }
            Op::Write { mode, rows } => {
                !rows.is_empty()
                    && rows.iter().all(valid_row)
                    && rows
                        .iter()
                        .enumerate()
                        .all(|(i, r)| !rows[..i].iter().any(|a| a.id == r.id))
                    && !matches!(mode, Mode::If(f) | Mode::UpdateIf(f) if !valid_filter(f))
            }
            Op::Batch { row, .. } => valid_row(row),
            Op::RejectBatch { id } => {
                self.active(Space::Main)
                    && self
                        .rows
                        .get(id)
                        .is_some_and(|r| r.payload != Payload::default())
            }
            Op::Get { id, missing, space } => {
                self.rows.contains_key(id)
                    && !self.rows.contains_key(missing)
                    && self.active(*space)
            }
            Op::Reject { first, last } => {
                self.active(Space::Main) && valid_row(first) && first.id != *last
            }
            Op::RankIndex { enabled } => *enabled != self.rank_index,
            Op::Order(order) => order.page > 0 && order.filter.as_ref().is_none_or(valid_filter),
            Op::Rerank { prefetch, rescore } => {
                prefetch.valid(self)
                    && rescore.valid(self)
                    && matches!(prefetch.query, Input::Vector(_))
                    && matches!(rescore.query, Input::Vector(_))
                    && prefetch.offset == 0
                    && !prefetch.with_data
                    && rescore.offset == 0
                    && rescore.filter.is_none()
                    && rescore.space != Space::Sparse
            }
            Op::Index { enabled } => *enabled != self.indexed,
            Op::FieldIndex { field, kind } => {
                kind.is_some() != self.field_indexes.contains_key(field)
                    && kind.is_none_or(|k| field.kinds().contains(&k))
            }
            Op::Aux { enabled } => *enabled != self.aux,
            Op::Vector { id, space, value } => {
                self.layout.accepts(*space, *value)
                    && self.active(*space)
                    && self.rows.contains_key(id)
            }
            Op::Modify { target, change } => {
                // Merged into a point with no payload, the pinned Qdrant
                // stores a null where it otherwise removes the key.
                let stored_null = matches!(change, Change::Merge(p) if p.has_null())
                    && self.rows.values().any(Row::bare);
                !(self.portable && stored_null)
                    && !matches!(target,Target::Filter(f) if !valid_filter(f))
                    && !matches!(change,Change::DropVector(s) if !self.active(*s))
            }
            Op::Select { filter, page } => *page > 0 && valid_filter(filter),
            Op::Rebuild { probes } => {
                (1..=8).contains(&probes.len())
                    && probes.iter().all(|probe| {
                        // Generated checkpoints hold no approximate search.
                        probe.kind() == OpKind::Read
                            && !matches!(probe, Op::Approximate(_))
                            && self.valid(probe)
                    })
            }
            Op::Facet { filter, limit } => {
                self.indexed && *limit > 0 && filter.as_ref().is_none_or(valid_filter)
            }
            Op::Text { query, filter } => {
                self.ranks_text()
                    && fields::valid(Field::Text, &[Part::TextAny(query.clone())], false)
                    && filter.as_ref().is_none_or(valid_filter)
            }
            Op::Search(search) => search.valid(self),
            Op::Approximate(search) => search.offset == 0 && search.valid(self),
            Op::Groups(groups) => groups.valid(self),
            Op::Formula(formula) => formula.valid(self),
            // `unambiguous` checks the rest, which takes the metric.
            Op::Recommend(recommend) => self.active(recommend.space),
            Op::Raw(raw) => raw.valid(),
            Op::QueryBatch { searches, missing } => {
                let valid_error = missing.is_none_or(|m| {
                    usize::from(m.slot) <= searches.len()
                        && self.active(m.space)
                        && match m.kind {
                            MissingKind::Point => !self.rows.contains_key(&m.id),
                            MissingKind::Vector => self
                                .rows
                                .get(&m.id)
                                .is_some_and(|r| !r.vectors.contains_key(&m.space)),
                        }
                });
                valid_error
                    && (2..=4).contains(&searches.len())
                    && searches.iter().all(|s| s.valid(self))
            }
        }
    }

    fn kept_vector(&self, space: Space, v: Vector) -> Vector {
        if space == Space::Main {
            self.storage.kept(v)
        } else {
            v
        }
    }

    fn kept(&self, row: &Row) -> Row {
        let mut row = row.clone();
        for (space, v) in &mut row.vectors {
            *v = self.kept_vector(*space, *v);
        }
        row
    }

    pub fn apply(&mut self, op: &Op) {
        match op {
            Op::Dispatch(_) => {
                if let Some(action) = op.delivered() {
                    self.apply(action);
                }
            }
            Op::Write { mode, rows } => {
                for row in rows {
                    let old = self.rows.get(&row.id);
                    if mode.accepts(old, &self.field_indexes) {
                        self.rows.insert(row.id, self.kept(row));
                    }
                }
            }
            Op::Race(race) => {
                for row in &race.after {
                    self.rows.insert(row.id, self.kept(row));
                }
            }
            Op::Batch { row, rank, mark } => {
                let mut new = self.kept(row);
                new.payload.rank = Some(i64::from(*rank));
                self.rows.insert(new.id, new);
                // Each filter observes the results of all previous operations.
                if let Some(tag) = mark {
                    for row in self.rows.values_mut() {
                        if row.payload.rank.is_some_and(|n| n >= i64::from(*rank)) {
                            row.payload.tag = Some(tag.clone());
                        }
                        if row.payload.tag.as_ref() == Some(tag) {
                            row.payload.rank = None;
                        }
                    }
                }
            }
            Op::Modify { target, change } => self.rows.retain(|_, r| {
                if !target.matches(r, &self.field_indexes) {
                    return true;
                }
                match change {
                    Change::Delete => return false,
                    Change::DropVector(v) => {
                        r.vectors.remove(v);
                    }
                    Change::SetOffers(offers) => r.payload.offers = Some(offers.clone()),
                    Change::Clear => r.payload = Payload::default(),
                    Change::RemoveTag => r.payload.tag = None,
                    Change::RemoveField(field) => {
                        r.payload.fields.remove(field);
                    }
                    Change::Replace(p) => r.payload = p.clone(),
                    Change::Merge(p) => {
                        if p.offers.is_some() {
                            r.payload.offers.clone_from(&p.offers);
                        }
                        if let Some(t) = &p.tag {
                            r.payload.tag = Some(t.clone());
                        }
                        if p.rank.is_some() {
                            r.payload.rank = p.rank;
                        }
                        // A merged null removes the key. A replaced one stays.
                        for (field, value) in &p.fields {
                            if value.is_null() {
                                r.payload.fields.remove(field);
                            } else {
                                r.payload.fields.insert(*field, value.clone());
                            }
                        }
                    }
                }
                true
            }),
            Op::Vector { id, space, value } => {
                let kept = self.kept_vector(*space, *value);
                self.rows.get_mut(id).unwrap().vectors.insert(*space, kept);
            }
            Op::RankIndex { enabled } => self.rank_index = *enabled,
            Op::Index { enabled } => self.indexed = *enabled,
            Op::FieldIndex { field, kind } => {
                match kind {
                    Some(kind) => self.field_indexes.insert(*field, *kind),
                    None => self.field_indexes.remove(field),
                };
            }
            Op::Aux { enabled } => {
                self.aux = *enabled;
                if !enabled {
                    for r in self.rows.values_mut() {
                        r.vectors.remove(&Space::Aux);
                    }
                }
            }
            Op::Order(_)
            | Op::Rerank { .. }
            | Op::Get { .. }
            | Op::RejectBatch { .. }
            | Op::Select { .. }
            | Op::Rebuild { .. }
            | Op::Facet { .. }
            | Op::Text { .. }
            | Op::QueryBatch { .. }
            | Op::Search(_)
            | Op::Approximate(_)
            | Op::Groups(_)
            | Op::Formula(_)
            | Op::Recommend(_)
            | Op::Raw(_)
            | Op::Optimize
            | Op::Restart
            | Op::Reject { .. } => {}
            Op::Quantize { storage } => self.storage = *storage,
        }
    }
}
