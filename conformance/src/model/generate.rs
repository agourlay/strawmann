//! A small, hot ID pool exercises overwrites, deletes and resurrection.
//! Bias selectors towards live rows without excluding misses.
use super::fields::{Field, IndexKind};
use super::generate_fields;
use super::state::{
    Change, Damage, Direction, Formula, GroupKey, Groups, Id, Input, Layout, Metric, MissingKind,
    MissingQuery, Mode, Offer, Op, Order, Payload, Predicate, Raw, RawCall, Recommend, Row, Search,
    Space, State, Storage, Strategy, Target, Vector,
};
use super::trace::Trace;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub(super) struct Generator {
    pub(super) rng: ChaCha8Rng,
    /// Draws for the typed fields, kept apart so that they do not shift the
    /// rest of a history. `None` leaves those fields out.
    typed: Option<ChaCha8Rng>,
    /// A bit per `kind` that `next` does not make.
    off: u32,
    /// Every row has a main vector, see `keeps_main`.
    keep_main: bool,
}

impl Generator {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            typed: None,
            off: 0,
            keep_main: false,
        }
    }

    pub(super) fn with_fields(seed: u64) -> Self {
        Self {
            typed: Some(ChaCha8Rng::seed_from_u64(seed ^ 0xF1E1D)),
            ..Self::new(seed)
        }
    }

    /// The generator of a history's writes.
    pub(super) fn of(trace: &Trace, seed: u64) -> Self {
        Self {
            keep_main: keeps_main(trace),
            ..Self::with_fields(seed)
        }
    }

    /// One of `next`'s choices, passing over the kinds that are turned off.
    fn choice(&mut self) -> u32 {
        loop {
            let choice = self.rng.random_range(0..CHOICES);
            if self.off & (1 << kind(choice)) == 0 {
                return choice;
            }
        }
    }

    /// Three in four of a history's conditions stay on the plain fields.
    fn typed_condition(&mut self, state: &State) -> Option<Predicate> {
        let rng = self.typed.as_mut()?;
        rng.random_ratio(1, 4)
            .then(|| generate_fields::condition(rng, state))
    }

    fn coin(&mut self) -> bool {
        self.rng.random()
    }
    pub(super) fn vector(&mut self, state: &State, space: Space) -> Vector {
        let mut dense = || std::array::from_fn(|_| self.rng.random_range(-4..=4));
        match space {
            Space::Sparse => Vector::Sparse {
                indices: [self.rng.random_range(0..4), self.rng.random_range(100..104)],
                values: std::array::from_fn(|_| if self.coin() { 1 } else { -2 }),
            },
            Space::Main if state.layout == Layout::Multi => Vector::Multi([dense(), dense()]),
            Space::Main | Space::Aux => Vector::Dense(dense()),
        }
    }
    fn tag(&mut self) -> String {
        ["red", "rose", "blue", "绿"][self.rng.random_range(0..4)].into()
    }
    pub(super) fn payload(&mut self) -> Payload {
        let tag = self.coin().then(|| self.tag());
        let rank = (tag.is_none() || self.coin()).then(|| self.rng.random_range(-3..=4));
        let mut payload = Payload {
            tag,
            rank,
            ..Payload::default()
        };
        if let Some(rng) = &mut self.typed {
            generate_fields::fill(rng, &mut payload);
        }
        payload
    }
    pub(super) fn row(&mut self, id: Id, state: &State) -> Row {
        let mut row = Row {
            id,
            payload: self.payload(),
            vectors: Default::default(),
        };
        if state.active(Space::Main) && (self.rng.random_ratio(4, 5) || self.keep_main) {
            row.vectors
                .insert(Space::Main, self.vector(state, Space::Main));
        }
        if state.aux && self.coin() {
            row.vectors
                .insert(Space::Aux, self.vector(state, Space::Aux));
        }
        if state.layout == Layout::Hybrid && self.coin() {
            row.vectors
                .insert(Space::Sparse, self.vector(state, Space::Sparse));
        }
        row
    }
    pub(super) fn drop_vector(&self, space: Space) -> Change {
        if space == Space::Main && self.keep_main {
            Change::RemoveTag
        } else {
            Change::DropVector(space)
        }
    }
    fn live(&mut self, state: &State) -> Id {
        *state
            .rows
            .keys()
            .nth(self.rng.random_range(0..state.rows.len()))
            .unwrap()
    }
    fn space(&mut self, state: &State) -> Space {
        if state.layout == Layout::Hybrid && self.coin() {
            Space::Sparse
        } else if state.aux && (!state.active(Space::Main) || self.coin()) {
            Space::Aux
        } else {
            Space::Main
        }
    }
    pub(super) fn leaf(&mut self, state: &State) -> Predicate {
        let mut tag = self.tag();
        if self.coin()
            && !state.rows.is_empty()
            && let Some(t) = &state.rows[&self.live(state)].payload.tag
        {
            tag = t.clone();
        }
        let n = self.rng.random_range(-3..=4);
        let plain = match self.rng.random_range(0..9) {
            0 if state.active(Space::Main) || state.aux => Predicate::Has(self.space(state)),
            1 => Predicate::AtLeast(n),
            2 => Predicate::Both(tag, n),
            3 => Predicate::MissingTag,
            5 => Predicate::Offer(self.tag(), n),
            4 => Predicate::Prefix("r".into()),
            6 => Predicate::Except(vec![tag]),
            7 => Predicate::Ids(vec![self.live(state), 255]),
            _ => Predicate::Tag(tag),
        };
        self.typed_condition(state).unwrap_or(plain)
    }

    fn predicate(&mut self, state: &State) -> Predicate {
        match self.rng.random_range(0..5) {
            0 => Predicate::Not(Box::new(self.leaf(state))),
            1 => Predicate::MinShould {
                minimum: 2,
                conditions: vec![
                    self.leaf(state),
                    self.leaf(state),
                    Predicate::Not(Box::new(self.leaf(state))),
                ],
            },
            _ => self.leaf(state),
        }
    }

    fn search(&mut self, state: &State, metric: Metric) -> Search {
        let space = self.space(state);
        let candidates: Vec<_> = state
            .rows
            .values()
            .filter(|r| r.vectors.contains_key(&space))
            .collect();
        let query = if !candidates.is_empty() && self.coin() {
            Input::ById {
                id: candidates[self.rng.random_range(0..candidates.len())].id,
            }
        } else {
            Input::Vector(self.vector(state, space))
        };
        // Cosine equality at zero can depend on rounding in normalization.
        let threshold = (metric != Metric::Cosine && self.rng.random_ratio(1, 3)).then(|| {
            if metric.higher_is_better() {
                self.rng.random_range(-2..=2)
            } else {
                self.rng.random_range(1..=12)
            }
        });
        Search {
            space,
            query,
            threshold,
            offset: if self.rng.random_ratio(1, 3) {
                self.rng.random_range(1..=3)
            } else {
                0
            },
            filter: self.coin().then(|| self.predicate(state)),
            limit: self.rng.random_range(1..=8),
            with_data: self.coin(),
        }
    }

    fn rerank(&mut self, state: &State, metric: Metric) -> Option<Op> {
        let output = [Space::Main, Space::Aux]
            .into_iter()
            .find(|space| state.rows.values().any(|r| r.vectors.contains_key(space)))?;
        let initial = if state.layout == Layout::Hybrid {
            Space::Sparse
        } else if output != Space::Aux && state.aux && self.coin() {
            Space::Aux
        } else {
            output
        };
        let filter = self.coin().then(|| self.predicate(state));
        let query = |g: &mut Self, space| Search {
            space,
            query: Input::Vector(g.vector(state, space)),
            filter: None,
            offset: 0,
            limit: g.rng.random_range(1..=5),
            threshold: None,
            with_data: false,
        };
        let mut prefetch = query(self, initial);
        prefetch.filter = filter;
        prefetch.limit = prefetch.complete_limit(state, metric).try_into().ok()?;
        let mut rescore = query(self, output);
        rescore.with_data = true;
        Some(Op::Rerank { prefetch, rescore })
    }

    fn groups(&mut self, state: &State, metric: Metric) -> Option<Op> {
        let mut search = self.search(state, metric);
        search.offset = 0;
        search.with_data = false;
        let groups = Groups {
            search,
            by: if self.coin() {
                GroupKey::Tag
            } else {
                GroupKey::Rank
            },
            default_limit: self.coin(),
            size: self.coin().then(|| self.rng.random_range(1..=4)),
        };
        Some(Op::Groups(groups)).filter(|op| state.valid(op))
    }

    fn formula(&mut self, state: &State, metric: Metric) -> Option<Op> {
        let mut prefetch = self.search(state, metric);
        prefetch.query = Input::Vector(self.vector(state, prefetch.space));
        prefetch.offset = 0;
        prefetch.with_data = false;
        prefetch.limit = prefetch.complete_limit(state, metric).try_into().ok()?;
        Some(Op::Formula(Formula {
            prefetch,
            tag: self.tag(),
            rank: self.rng.random_range(-4..=4),
            limit: self.rng.random_range(1..=8),
        }))
    }

    fn recommend(&mut self, state: &State, metric: Metric) -> Option<Op> {
        let space = if state.aux && self.coin() {
            Space::Aux
        } else {
            Space::Main
        };
        let holders = state
            .rows
            .values()
            .filter(|r| r.vectors.contains_key(&space));
        let ids: Vec<_> = holders.map(|r| r.id).collect();
        let mut examples = |count: std::ops::RangeInclusive<usize>| -> Vec<Input> {
            let example = |g: &mut Self| {
                if !ids.is_empty() && g.coin() {
                    let id = ids[g.rng.random_range(0..ids.len())];
                    Input::ById { id }
                } else {
                    Input::Vector(Vector::Dense(std::array::from_fn(|_| {
                        g.rng.random_range(-4..=4)
                    })))
                }
            };
            (0..self.rng.random_range(count))
                .map(|_| example(self))
                .collect()
        };
        let recommend = Recommend {
            space,
            positive: examples(1..=2),
            negative: examples(0..=2),
            strategy: [Strategy::Average, Strategy::Best, Strategy::Sum]
                [self.rng.random_range(0..3)],
            filter: self.coin().then(|| self.predicate(state)),
            limit: self.rng.random_range(1..=8),
        };
        recommend
            .valid(state, metric)
            .then_some(Op::Recommend(recommend))
    }

    fn raw(&mut self) -> Op {
        const CALLS: [RawCall; 5] = [
            RawCall::Upsert,
            RawCall::Delete,
            RawCall::UpdateBatch,
            RawCall::Query,
            RawCall::Count,
        ];
        const DAMAGE: [Damage; 6] = [
            Damage::WireType,
            Damage::Truncated,
            Damage::ZeroField,
            Damage::UnknownWireType,
            Damage::Overlong,
            Damage::Utf8,
        ];
        Op::Raw(if self.rng.random_ratio(1, 6) {
            let total = self.rng.random_range(1..=4);
            Raw::SliceFormula {
                total,
                index: self.rng.random_range(0..total),
            }
        } else {
            Raw::Broken {
                call: CALLS[self.rng.random_range(0..CALLS.len())],
                damage: DAMAGE[self.rng.random_range(0..DAMAGE.len())],
                id: self.rng.random_range(0..16),
            }
        })
    }

    fn order(&mut self, state: &State) -> Op {
        Op::Order(Order {
            direction: if self.coin() {
                Direction::Asc
            } else {
                Direction::Desc
            },
            start: self.coin().then(|| {
                let near = self.rng.random_range(-3..=4);
                let far = self.typed.as_mut().and_then(|rng| {
                    let far = rng.random_ratio(1, 4);
                    far.then(|| generate_fields::far_start(rng, state))
                });
                far.unwrap_or(near)
            }),
            filter: (!state.rows.is_empty() && self.coin()).then(|| self.predicate(state)),
            page: self.rng.random_range(2..=5),
        })
    }

    pub(super) fn next(&mut self, state: &State, metric: Metric) -> Op {
        let live = !state.rows.is_empty();
        let id = if live && self.coin() {
            self.live(state)
        } else {
            self.rng.random_range(0..16)
        };
        // As the model empties, raise the chance of repopulation.
        let choice = if !live { 0 } else { self.choice() };
        // When the last vector name is absent, keep exercising payload
        // changes, filters and schema transitions without inventing a space.
        let choice = match choice {
            17 if !state.active(Space::Main) => 6,
            12 | 14 | 21..=23 | 26..=27 | 29..=30 if !state.active(Space::Main) && !state.aux => 18,
            _ => choice,
        };
        match choice {
            0..=6 => {
                let mode = match choice {
                    4 => Mode::Insert,
                    5 => Mode::Update,
                    6 if self.coin() => Mode::UpdateIf(self.predicate(state)),
                    6 => Mode::If(self.predicate(state)),
                    _ => Mode::Upsert,
                };
                let mut rows = vec![self.row(id, state)];
                if self.coin() {
                    rows.push(self.row((id + 1) % 16, state));
                }
                Op::Write { mode, rows }
            }
            24 => Op::Batch {
                row: self.row(id, state),
                rank: self.rng.random_range(-4..=5),
                mark: state.rank_index.then(|| "red".into()),
            },
            7..=13 => {
                let target = if self.coin() {
                    Target::Id(id)
                } else {
                    Target::Filter(self.predicate(state))
                };
                let change = match choice {
                    7 | 8 => {
                        let mut merged = self.payload();
                        if state.portable && state.rows.values().any(Row::bare) {
                            merged.fields.retain(|_, v| !v.is_null());
                        }
                        Change::Merge(merged)
                    }
                    9 => Change::Replace(self.payload()),
                    10 => {
                        let field = self.typed.as_mut().and_then(generate_fields::removed);
                        field.map_or(Change::RemoveTag, Change::RemoveField)
                    }
                    11 => Change::Clear,
                    12 => {
                        let space = self.space(state);
                        self.drop_vector(space)
                    }
                    _ => Change::Delete,
                };
                Op::Modify { target, change }
            }
            25 => Op::Modify {
                target: Target::Id(self.live(state)),
                change: Change::SetOffers(
                    (0..2)
                        .map(|_| Offer {
                            shop: self.tag(),
                            price: self.rng.random_range(-3..=4),
                        })
                        .collect(),
                ),
            },
            26..=27 => Op::Get {
                id: self.live(state),
                missing: 255,
                space: self.space(state),
            },
            14 => {
                let space = self.space(state);
                Op::Vector {
                    id: self.live(state),
                    space,
                    value: self.vector(state, space),
                }
            }
            15 => Op::Index {
                enabled: !state.indexed,
            },
            16 => Op::Aux {
                enabled: !state.aux,
            },
            17 => Op::Reject {
                first: self.row(id, state),
                last: (id + 1) % 16,
            },
            18..=20 => Op::Select {
                filter: self.predicate(state),
                page: self.rng.random_range(1..=4),
            },
            28 if !state.indexed => Op::Index { enabled: true },
            28 => Op::Facet {
                filter: self.coin().then(|| self.predicate(state)),
                limit: self.rng.random_range(1..=4),
            },
            29..=30 => {
                let searches = vec![self.search(state, metric), self.search(state, metric)];
                let missing = (choice == 30).then(|| {
                    let space = searches[0].space;
                    let (kind, id) = state
                        .rows
                        .values()
                        .find(|r| !r.vectors.contains_key(&space))
                        .map_or((MissingKind::Point, 255), |r| (MissingKind::Vector, r.id));
                    MissingQuery {
                        slot: id % 3,
                        kind,
                        id,
                        space,
                    }
                });
                Op::QueryBatch { searches, missing }
            }
            _ => Op::Search(self.search(state, metric)),
        }
    }
}

/// How many values `Generator::next` chooses among.
const CHOICES: u32 = 31;

/// The kind of operation a choice makes, named by its first choice.
fn kind(choice: u32) -> u32 {
    match choice {
        0..=3 => 0,
        4..=6 => 4,
        7..=8 => 7,
        18..=20 => 18,
        21..=23 => 21,
        26..=27 => 26,
        29..=30 => 29,
        _ => choice,
    }
}

/// How many steps a history keeps the same kinds turned off.
const SPELL: u32 = 64;

/// The kinds to turn off for a spell: each one half the time, but never all.
/// With every kind on, one undoes what another built up: a history has to go
/// without deletes to fill, or without writes to run on tombstones.
fn turned_off(rng: &mut ChaCha8Rng) -> u32 {
    let off = rng.random::<u32>();
    off & !(1 << kind(rng.random_range(0..CHOICES)))
}

// Do not consume any random draws to construct the checkpoint. Each probe
// is serialized so reduction keeps the original query even if a row changes.
pub(super) fn checkpoint(state: &State) -> Op {
    let mut probes = vec![Op::Select {
        filter: Predicate::Prefix("r".into()),
        page: 3,
    }];
    if state.rank_index {
        probes.push(Op::Order(Order {
            direction: Direction::Desc,
            start: None,
            filter: None,
            page: 5,
        }));
    }
    if state.indexed {
        probes.push(Op::Facet {
            filter: None,
            limit: 4,
        });
    }
    if state.ranks_text() {
        probes.push(Op::Text {
            query: "rose".into(),
            filter: None,
        });
    }
    for space in [Space::Main, Space::Sparse, Space::Aux] {
        if let Some(&v) = state.rows.values().find_map(|r| r.vectors.get(&space)) {
            probes.push(Op::Search(Search {
                space,
                query: Input::Vector(v),
                filter: None,
                limit: 40,
                offset: 0,
                threshold: None,
                with_data: true,
            }));
        }
    }
    Op::Rebuild { probes }
}

/// qdrant#11079: Qdrant replays its WAL against the current vector names, so
/// a write that set `aux` is rejected after `aux` is deleted and the whole
/// write is lost on restart. Qdrant's own model tester keeps vector-name
/// deletion off for this reason. Once a history has deleted `aux` after
/// writing it, it no longer restarts. Remove this when the pin has the fix.
#[derive(Default)]
pub(super) struct Wal {
    aux_written: bool,
    unsafe_replay: bool,
}

impl Wal {
    pub(super) fn observe(&mut self, op: &Op) {
        let sets_aux = |row: &Row| row.vectors.contains_key(&Space::Aux);
        if let Op::Dispatch(event) = op {
            self.observe(&event.action);
        } else if let Op::Write { rows, .. } = op {
            self.aux_written |= rows.iter().any(sets_aux);
        } else if let Op::Batch { row, .. } = op {
            self.aux_written |= sets_aux(row);
        } else if let Op::Vector { space, .. } = op {
            self.aux_written |= *space == Space::Aux;
        } else if let Op::Aux { enabled: false } = op {
            self.unsafe_replay |= self.aux_written;
        }
    }

    pub(super) fn restartable(&self) -> bool {
        !self.unsafe_replay
    }
}

/// Every layout and metric meets every storage over 70 consecutive seeds. The
/// storage repeats every ten seeds, in which binary and TurboQuant each have one
/// and the others two.
/// Uint8 skips cosine: clamping can leave a zero vector, whose cosine neither
/// engine defines. Strawmann has no TurboQuant for Manhattan. The vectorless
/// layout has no main vector to store, and Strawmann does not quantize
/// multivectors.
pub fn storage(seed: u64, layout: Layout, metric: Metric) -> Storage {
    let storage = match seed % 5 {
        0 => Storage::Float32,
        1 => Storage::Float16,
        2 => Storage::Uint8,
        3 => Storage::Scalar,
        _ if seed % 10 == 9 => Storage::Turbo,
        _ => Storage::Binary,
    };
    match (layout, metric, storage) {
        (Layout::Vectorless, _, _)
        | (_, Metric::Cosine, Storage::Uint8)
        | (Layout::Multi, _, Storage::Scalar | Storage::Binary | Storage::Turbo) => {
            Storage::Float32
        }
        _ if !storage.supports(metric) => Storage::Float32,
        _ => storage,
    }
}

/// An empty history with the layout, metric, storage and graph of `seed`.
pub(super) fn profile(seed: u64) -> Trace {
    let (layout, metric) = match seed % 7 {
        0 => (Layout::Dense, Metric::Dot),
        1 => (Layout::Dense, Metric::Manhattan),
        2 => (Layout::Dense, Metric::Euclid),
        3 => (Layout::Dense, Metric::Cosine),
        4 => (Layout::Hybrid, Metric::Dot),
        5 => (Layout::Multi, Metric::Dot),
        _ => (Layout::Vectorless, Metric::Dot),
    };
    let storage = storage(seed, layout, metric);
    // Coprime with the profiles and the storages, so it meets all of them.
    let graph = seed % 3 == 1 && matches!(layout, Layout::Dense | Layout::Hybrid);
    Trace {
        version: 1,
        seed,
        metric,
        layout,
        storage,
        graph,
        capacity: 256,
        ops: Vec::new(),
    }
}

/// Strawmann scans a collection for good once one row went without its main
/// vector, so most graph histories give one to every row, and only their
/// searches walk the graph. The others keep that switch to scans covered.
pub(super) fn keeps_main(trace: &Trace) -> bool {
    trace.graph && trace.seed % 4 != 1
}

/// `portable` keeps to what the pinned Qdrant answers as Strawmann does.
pub fn trace(seed: u64, steps: u32, portable: bool) -> Trace {
    let mut trace = profile(seed);
    let (metric, graph) = (trace.metric, trace.graph);
    let mut g = Generator::of(&trace, seed);
    // Independent draws keep extra observations from perturbing later mutations.
    let mut reads = Generator::with_fields(!seed);
    let mut extra = Generator::with_fields(seed ^ 0xE57A);
    let mut state = State {
        portable,
        ..trace.initial()
    };
    let mut ops = Vec::new();
    // Alternate small histories with a wider initial population. Include
    // cold IDs outside the hot pool and cross the post-write page boundary.
    // Every fourth seed holds over 1 KB of vectors, so Optimize gives Qdrant
    // an immutable indexed segment.
    // A graph history always does: a vacuum needs 100 points in the graph.
    let cold = if graph || seed % 4 == 2 {
        100..196
    } else {
        200..224
    };
    let mut follow_up = (graph || seed.is_multiple_of(2)).then(|| Op::Write {
        mode: Mode::Upsert,
        rows: (0..16).chain(cold).map(|id| g.row(id, &state)).collect(),
    });
    let mut wal = Wal::default();
    // Half the seeds. The others keep every kind on throughout.
    let mut spells = (matches!(seed % 4, 0 | 3)).then(|| ChaCha8Rng::seed_from_u64(seed ^ 0x5BE11));
    for step in 0..steps {
        if let Some(rng) = spells.as_mut().filter(|_| step.is_multiple_of(SPELL)) {
            g.off = turned_off(rng);
        }
        let scheduled = match step % 128 {
            8 | 96 => Some(Op::RankIndex { enabled: true }),
            84 | 127 => Some(Op::RankIndex { enabled: false }),
            9 | 37 | 72 | 85 | 97 | 118 => Some(reads.order(&state)),
            64 => Some(checkpoint(&state)),
            40 | 104 => Some(Op::Optimize),
            // More than a tenth of the graph at once, so a build extends it.
            // Deleting half vacuums, and the next round brings those back.
            28 | 60 | 92 | 124 if graph => Some(Op::Write {
                mode: Mode::Upsert,
                rows: (220..244).map(|id| g.row(id, &state)).collect(),
            }),
            44 | 76 | 108 if graph => Some(Op::Modify {
                target: Target::Filter(Predicate::Ids((220..232).collect())),
                change: Change::Delete,
            }),
            // Crash right after a quantization change, which returns before
            // the segments are rebuilt: at 89 they are indexed (Optimize at
            // 40), so the crash lands mid-optimization, with proxies and
            // pending index changes on disk. And after optimizing and writing.
            25 | 48 => wal.restartable().then_some(Op::Restart),
            89 if wal.restartable() && matches!(ops.last(), Some(Op::Quantize { .. })) => {
                Some(Op::Restart)
            }
            // Rotate float32, scalar, binary, turbo: every eligible history switches
            // quantization on or changes it, and later removes it.
            24 | 88 => Some(Op::Quantize {
                storage: state.storage.requantized(metric),
            })
            .filter(|op| state.valid(op)),
            // For the text query three steps on: left to `generate_fields::index`,
            // the index is seldom there.
            27 if !state.field_indexes.contains_key(&Field::Text) => Some(Op::FieldIndex {
                field: Field::Text,
                kind: Some(IndexKind::Ranked),
            }),
            // Search filters may name a live row, so the collection must not be empty.
            n if (n % 16 == 6 || graph && n % 16 == 13)
                && (graph || state.storage.quantized())
                && state.layout != Layout::Vectorless
                && !state.rows.is_empty() =>
            {
                let mut search = reads.search(&state, metric);
                search.offset = 0;
                if n % 16 == 13 {
                    search.filter = None;
                    search.limit = 40;
                }
                Some(Op::Approximate(search))
            }
            n if n % 16 == 11 => g
                .typed
                .as_mut()
                .map(|rng| generate_fields::index(rng, &state)),
            n if n % 16 == 3 => reads.typed.as_mut().map(|rng| Op::Select {
                filter: generate_fields::telling(rng, &state),
                page: 3,
            }),
            n if n % 32 == 30 && !state.rows.is_empty() && state.ranks_text() => Some(Op::Text {
                query: "red rose".into(),
                filter: reads.coin().then(|| reads.predicate(&state)),
            }),
            n if n % 16 == 14 => reads.rerank(&state, metric),
            n if n % 16 == 15 => Some(extra.raw()),
            // A search may name a live row, and needs a vector space.
            n if n % 8 == 7
                && !state.rows.is_empty()
                && (state.aux || state.active(Space::Main)) =>
            {
                match (seed + u64::from(step / 16)) % 3 {
                    0 => extra.groups(&state, metric),
                    1 => extra.formula(&state, metric),
                    _ => extra.recommend(&state, metric),
                }
            }
            _ => None,
        };
        if let Some(op) = scheduled {
            debug_assert!(state.valid(&op) && op.unambiguous(&state, metric));
            // Outdated copies left in the optimized segment feed exact facet.
            if matches!(op, Op::Optimize) && state.indexed && follow_up.is_none() {
                follow_up = Some(Op::Facet {
                    filter: None,
                    limit: 4,
                });
            }
            wal.observe(&op);
            state.apply(&op);
            ops.push(op);
            continue;
        }
        // A new index can leave a pending two-part condition without an answer.
        let pending = follow_up.take().filter(|op| state.valid(op));
        let op = pending.unwrap_or_else(|| g.next(&state, metric));
        debug_assert!(state.valid(&op));
        wal.observe(&op);
        // Observe an affected key immediately. Store the observation in the
        // trace so a reduced replay never depends on generator state.
        follow_up = match &op {
            Op::Index { enabled: true } => Some(Op::Facet {
                filter: None,
                limit: 4,
            }),
            Op::Modify {
                target: Target::Filter(filter),
                ..
            } if g.coin() => Some(Op::Select {
                filter: filter.clone(),
                page: 2,
            }),
            Op::Vector { id, space, value } => {
                let old = state.rows[id].vectors.get(space).copied();
                Some(Op::Search(Search {
                    space: *space,
                    query: Input::Vector(old.unwrap_or(*value)),
                    limit: 40,
                    offset: 0,
                    threshold: None,
                    filter: None,
                    with_data: true,
                }))
            }
            Op::Write { .. }
            | Op::Order(_)
            | Op::Rerank { .. }
            | Op::RankIndex { .. }
            | Op::Batch { .. }
            | Op::Modify { .. }
            | Op::Reject { .. }
            | Op::Dispatch(_)
            | Op::Race(_)
            | Op::RejectBatch { .. }
            | Op::Get { .. }
            | Op::Index { enabled: false }
            | Op::FieldIndex { .. }
            | Op::Aux { .. }
            | Op::Select { .. }
            | Op::Search(_)
            | Op::Approximate(_)
            | Op::Groups(_)
            | Op::Formula(_)
            | Op::Recommend(_)
            | Op::Raw(_)
            | Op::QueryBatch { .. }
            | Op::Rebuild { .. }
            | Op::Optimize
            | Op::Quantize { .. }
            | Op::Restart
            | Op::Text { .. }
            | Op::Facet { .. } => None,
        };
        state.apply(&op);
        ops.push(op);
    }
    trace.ops = ops;
    // Deleted IDs can leave physical tombstones. Keep the reservation fixed
    // even after reduction drops writes or shrinks a batch.
    trace.capacity = trace.capacity.max(trace.write_rows());
    trace
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_turned_off_is_never_chosen() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        for seed in 0..200 {
            let mut g = Generator::new(seed);
            g.off = turned_off(&mut rng);
            for _ in 0..50 {
                let choice = g.choice();
                assert_eq!(g.off & (1 << kind(choice)), 0);
            }
        }
    }

    #[test]
    fn some_spells_go_without_deletes_or_plain_writes() {
        let state = |seed| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            turned_off(&mut rng)
        };
        let off: Vec<_> = (0..32).map(state).collect();
        for kind in [0, 13] {
            assert!(off.iter().any(|o| o & (1 << kind) != 0));
            assert!(off.iter().any(|o| o & (1 << kind) == 0));
        }
    }
}
