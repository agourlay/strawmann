//! Several clients change the same few points at once. The engine picks the
//! order, so the check is that some order explains it: one that keeps each
//! client's own order and never puts a request before one that had already
//! been answered, gives every request the status it got, leaves the rows
//! read back afterwards, and passes through everything a reader saw meanwhile.
use super::failure::{Phase, Violation, invariant};
use super::fields::Field;
use super::generate::{self, Generator};
use super::generate_fields;
use super::response::{check_payload, check_row, close};
use super::rpc::{Collection, id};
use super::state::{
    Change, Direction, Id, Input, Metric, Mode, Offer, Op, Order, Payload, Predicate, Race, Row,
    Search, Space, State, Storage, Target,
};
use super::trace::Trace;
use anyhow::{Context, Error, Result, ensure};
use qdrant_client::{Qdrant, QdrantError, qdrant as q};
use rand::RngExt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// How many races ran, in how many two clients' requests overlapped, and in
/// how many the order could be told from the result. Without overlap a race
/// checks nothing the ordinary histories do not.
static RAN: AtomicU32 = AtomicU32::new(0);
static OVERLAPPED: AtomicU32 = AtomicU32::new(0);
static CONTESTED: AtomicU32 = AtomicU32::new(0);
/// Points read during races, and the races in which they ruled out a result
/// that the statuses allow.
static READS: AtomicU32 = AtomicU32::new(0);
static NARROWED: AtomicU32 = AtomicU32::new(0);
/// Batches of several writes, and those one of the writes stopped.
static BATCHES: AtomicU32 = AtomicU32::new(0);
static STOPPED: AtomicU32 = AtomicU32::new(0);

pub(super) fn summary() -> String {
    format!(
        "{} races, {} with overlapping requests, {} whose order changes the result, {} points read meanwhile, which rule out a result in {}, {} batches, {} stopped by a refusal",
        RAN.load(Relaxed),
        OVERLAPPED.load(Relaxed),
        CONTESTED.load(Relaxed),
        READS.load(Relaxed),
        NARROWED.load(Relaxed),
        BATCHES.load(Relaxed),
        STOPPED.load(Relaxed)
    )
}

/// The races of a campaign of whole seeds must have checked something.
pub(super) fn check_exercised() -> Result<()> {
    for (count, what) in [
        (&OVERLAPPED, "had overlapping requests"),
        (&CONTESTED, "could end in more than one way"),
        (&READS, "was read meanwhile"),
        (&NARROWED, "was narrowed down by its reads"),
    ] {
        ensure!(count.load(Relaxed) > 0, "no race {what}");
    }
    Ok(())
}

/// One request as its client saw it: one write, or an update batch of several.
/// Times count from the start of the race.
#[derive(Debug, Clone)]
struct Sent<'a> {
    client: usize,
    ops: &'a [Op],
    began: Duration,
    ended: Duration,
    /// The gRPC status, `None` for a completed request.
    status: Option<i32>,
}

/// One write of a request, with the request's times.
#[derive(Debug, Clone)]
struct Call<'a> {
    client: usize,
    /// Its place among its client's writes.
    turn: usize,
    op: &'a Op,
    began: Duration,
    ended: Duration,
    status: Option<i32>,
}

impl Call<'_> {
    fn precedes(&self, other: &Self) -> bool {
        self.ended < other.began || self.client == other.client && self.turn < other.turn
    }
}

/// The writes that may have run. Both engines apply a batch one operation at a
/// time, let other clients in between, and stop at the first one refused
/// without undoing the rest. The answer does not say which one that was, so
/// every refused batch gives one list per operation.
fn readings<'a>(sent: &[Sent<'a>]) -> Vec<Vec<Call<'a>>> {
    let mut lists: Vec<Vec<Call<'a>>> = vec![Vec::new()];
    for (turn, request) in sent.iter().enumerate() {
        let last = request.ops.len() - 1;
        let first = if request.status.is_some() { 0 } else { last };
        let mut longer = Vec::new();
        for list in &lists {
            for stop in first..=last {
                let ran = request.ops[..=stop].iter().enumerate();
                let calls = ran.map(|(i, op)| Call {
                    client: request.client,
                    // `sent` lists each client's requests in its order.
                    turn: turn * MOST_WRITES + i,
                    op,
                    began: request.began,
                    ended: request.ended,
                    status: request.status.filter(|_| i == stop),
                });
                longer.push(list.iter().cloned().chain(calls).collect());
            }
        }
        lists = longer;
    }
    lists
}

/// `outcomes` over every reading.
fn explained(start: &State, readings: &[Vec<Call<'_>>], reads: &[Read]) -> Vec<State> {
    let mut states = Vec::new();
    for state in readings.iter().flat_map(|c| outcomes(start, c, reads)) {
        if !states.contains(&state) {
            states.push(state);
        }
    }
    states
}

/// Strawmann answers ABORTED, for the caller to retry, when it is asked to
/// change a collection's settings while other requests use it.
fn busy(call: &Call<'_>) -> bool {
    const ABORTED: i32 = 10;
    call.status == Some(ABORTED) && matches!(call.op, Op::Optimize)
}

/// What one read said about one point.
#[derive(Debug, Clone)]
enum Seen {
    Row(Option<q::RetrievedPoint>),
    Payload(Option<q::RetrievedPoint>),
    /// The point as a scroll filtered on this tag returned it.
    Tagged(&'static str, Option<q::RetrievedPoint>),
    /// The same, from a scroll ordered by rank, which skips a point without one.
    Ranked(&'static str, Option<q::RetrievedPoint>),
    /// Whether a count filtered on this tag included the point.
    Counted(&'static str, bool),
    /// The score this search gave the point, if it was a hit.
    Found(Arc<Search>, Option<f32>),
}

/// What the reader asks for, in turn. A race is over after a few reads, so
/// each starts elsewhere in the cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ask {
    Rows,
    Search,
    Payloads,
    Scroll,
    SearchWithRows,
    Count,
}

const CYCLE: [Ask; 6] = [
    Ask::Rows,
    Ask::Search,
    Ask::Payloads,
    Ask::Scroll,
    Ask::SearchWithRows,
    Ask::Count,
];

/// One point of one read. Neither engine promises that a read of several
/// points sees all of them at one moment, so each point stands alone.
#[derive(Debug, Clone)]
struct Read {
    point: Id,
    seen: Seen,
    metric: Metric,
    storage: Storage,
    began: Duration,
    ended: Duration,
}

impl Read {
    fn explained_by(&self, state: &State) -> bool {
        let row = state.rows.get(&self.point);
        let tagged = |tag: &str| row.filter(|r| r.payload.tag.as_deref() == Some(tag));
        let whole = |row: Option<&Row>, got: &Option<q::RetrievedPoint>| match (row, got) {
            (Some(row), Some(r)) => check_row(row, r.clone(), self.metric, self.storage).is_ok(),
            (row, got) => row.is_none() && got.is_none(),
        };
        match &self.seen {
            Seen::Row(got) => whole(row, got),
            Seen::Payload(got) => match (row, got) {
                (Some(row), Some(r)) => check_payload(row, r.payload.clone()).is_ok(),
                (row, got) => row.is_none() && got.is_none(),
            },
            Seen::Tagged(tag, got) => whole(tagged(tag), got),
            Seen::Ranked(tag, got) => {
                let ranked = tagged(tag).filter(|r| r.payload.rank.is_some());
                let value = got.as_ref().and_then(|r| r.order_value?.variant);
                whole(ranked, got)
                    && value
                        == ranked
                            .and_then(|r| r.payload.rank)
                            .map(q::order_value::Variant::Int)
            }
            Seen::Counted(tag, counted) => tagged(tag).is_some() == *counted,
            Seen::Found(search, got) => {
                let scores = search.scores(state, self.metric);
                let want = scores.into_iter().find(|(id, _)| *id == self.point);
                match (want, got) {
                    (Some((_, want)), Some(got)) => close(self.metric, want, *got),
                    (want, got) => want.is_none() && got.is_none(),
                }
            }
        }
    }
}

/// The reads done so far, one bit each.
type Done = u128;

/// Do every read that may come next and that `state` explains. A read changes
/// nothing, so doing it as early as possible never rules an order out.
fn read_all(
    state: &State,
    calls: &[Call<'_>],
    pending: u32,
    reads: &[Read],
    mut done: Done,
) -> Done {
    for (i, read) in reads.iter().enumerate() {
        let waits = calls
            .iter()
            .enumerate()
            .any(|(j, call)| pending & (1 << j) != 0 && call.ended < read.began);
        // One reader, so its reads of a point are in order. Reads of two
        // points are not: a write changes one point after the other.
        let behind = reads[..i]
            .iter()
            .enumerate()
            .any(|(j, r)| r.point == read.point && done & (1 << j) == 0);
        if done & (1 << i) == 0 && !waits && !behind && read.explained_by(state) {
            done |= 1 << i;
        }
    }
    done
}

/// Every state an allowed order of `calls` leaves, with the statuses they got
/// and the `reads` explained on the way. Orders that put the same requests
/// first, agree on the state so far and explain the same reads are followed
/// once, so what counts is the states, not the orders.
fn outcomes(start: &State, calls: &[Call<'_>], reads: &[Read]) -> Vec<State> {
    let all = (1u32 << calls.len()) - 1;
    let first = read_all(start, calls, all, reads, 0);
    let mut reached = BTreeMap::from([(0u32, vec![(start.clone(), first)])]);
    for _ in calls {
        let mut next: BTreeMap<u32, Vec<(State, Done)>> = BTreeMap::new();
        for (done, states) in reached {
            let pending = |i: usize| done & (1 << i) == 0;
            for (i, call) in calls.iter().enumerate().filter(|(i, _)| pending(*i)) {
                let mut others = calls.iter().enumerate();
                if others.any(|(j, other)| j != i && pending(j) && other.precedes(call)) {
                    continue;
                }
                for (state, read) in &states {
                    if !busy(call) && state.refusal(call.op) != call.status {
                        continue;
                    }
                    let mut late = reads.iter().enumerate();
                    if late.any(|(j, r)| read & (1 << j) == 0 && r.ended < call.began) {
                        continue;
                    }
                    let mut after = state.clone();
                    if call.status.is_none() {
                        after.apply(call.op);
                    }
                    let done = done | 1 << i;
                    let read = read_all(&after, calls, all & !done, reads, *read);
                    let found = next.entry(done).or_default();
                    if !found.iter().any(|(s, r)| *r == read && *s == after) {
                        found.push((after, read));
                    }
                }
            }
        }
        reached = next;
    }
    let every = |read: Done| read.count_ones() as usize == reads.len();
    let mut states = Vec::new();
    for (state, read) in reached.into_values().flatten() {
        if every(read) && !states.contains(&state) {
            states.push(state);
        }
    }
    states
}

fn overlap(calls: &[Call<'_>]) -> bool {
    let pair = |a: &Call<'_>, b: &Call<'_>| !a.precedes(b) && !b.precedes(a);
    (1..calls.len()).any(|i| calls[..i].iter().any(|a| pair(a, &calls[i])))
}

/// A client's writes as the requests it sends. A settings change is not an
/// update of points, so it goes alone.
fn requests(ops: &[Op], batch: usize) -> impl Iterator<Item = &[Op]> {
    ops.chunk_by(|a, b| !matches!(a, Op::Optimize) && !matches!(b, Op::Optimize))
        .flat_map(move |run| run.chunks(batch.max(1)))
}

/// Reads that Qdrant refused, all with one code: it may while it optimizes.
/// The race goes on, and the ledger judges them once the reads are repeated.
#[derive(Debug, Default)]
pub(super) struct Refused {
    pub first: Option<Error>,
    pub reads: Vec<Op>,
}

impl Refused {
    /// Any failure but another refusal with the same code ends the race: an
    /// excuse for the first must not cover it.
    fn add(&mut self, read: Op, e: Error) -> Result<()> {
        let code = |e: &Error| {
            e.downcast_ref::<QdrantError>()
                .and_then(crate::engine::grpc_status_code)
        };
        if code(&e).is_none() || self.first.as_ref().is_some_and(|f| code(f) != code(&e)) {
            return Err(e);
        }
        self.first.get_or_insert(e);
        if !self.reads.contains(&read) {
            self.reads.push(read);
        }
        Ok(())
    }
}

impl Collection<'_> {
    async fn send<'a>(
        &self,
        connection: Option<&Qdrant>,
        client: usize,
        race: &'a Race,
        start: Instant,
    ) -> Result<Vec<Sent<'a>>> {
        let mut sent = Vec::new();
        let (Some(connection), Some(ops)) = (connection, race.clients.get(client)) else {
            return Ok(sent);
        };
        let sender = Collection {
            client: connection,
            ..*self
        };
        for ops in requests(ops, race.batch) {
            let began = start.elapsed();
            let result = if race.batch > 0 && !matches!(ops, [Op::Optimize]) {
                sender.mutate_together(ops).await
            } else {
                sender.mutate(&ops[0]).await
            };
            let ended = start.elapsed();
            let status = match result {
                Ok(()) => None,
                Err(e) => {
                    let code = e
                        .downcast_ref::<QdrantError>()
                        .and_then(crate::engine::grpc_status_code);
                    if code.is_none() {
                        return Err(e.context(Phase::Mutation));
                    }
                    code
                }
            };
            sent.push(Sent {
                client,
                ops,
                began,
                ended,
                status,
            });
        }
        Ok(sent)
    }

    /// Search the raced points. The rows of the hits may be newer than their
    /// scores: both engines fetch them after the search, without a lock.
    async fn watch_search(
        &self,
        connection: &Qdrant,
        ids: &[Id],
        search: Search,
        start: Instant,
    ) -> Result<Vec<Read>> {
        let began = start.elapsed();
        let hits = connection.query(self.requests().query(&search)).await?;
        let ended = start.elapsed();
        let search = Arc::new(search);
        let mut reads = Vec::new();
        for point in ids {
            let mut found = hits.result.iter().filter(|h| h.id == Some(id(*point)));
            let hit = found.next();
            invariant!(
                "race hits",
                found.next().is_none(),
                "slot {point} is a hit twice: {:?}",
                hits.result
            );
            let row = hit.filter(|_| search.with_data).map(|h| {
                Seen::Row(Some(q::RetrievedPoint {
                    id: h.id.clone(),
                    payload: h.payload.clone(),
                    vectors: h.vectors.clone(),
                    ..Default::default()
                }))
            });
            let score = Seen::Found(search.clone(), hit.map(|h| h.score));
            for seen in [Some(score), row].into_iter().flatten() {
                reads.push(Read {
                    point: *point,
                    seen,
                    metric: self.metric,
                    storage: self.storage,
                    began,
                    ended,
                });
            }
        }
        Ok(reads)
    }

    /// Read the raced points over and over until the writers are `done`. Also
    /// answers the ordered scrolls that were refused.
    async fn watch(
        &self,
        connection: &Qdrant,
        race: &Race,
        before: &State,
        start: Instant,
        done: &AtomicBool,
    ) -> Result<(Vec<Read>, Refused)> {
        let mut reads: Vec<Read> = Vec::new();
        let mut refused = Refused::default();
        let ids: Vec<Id> = race.after.iter().map(|r| r.id).collect();
        let points: Vec<_> = ids.iter().map(|i| id(*i)).collect();
        for turn in RAN.load(Relaxed) as usize * 5.. {
            // A search with rows gives two reads of each point.
            if done.load(Relaxed) || reads.len() + 2 * ids.len() > Done::BITS as usize {
                break;
            }
            let ask = CYCLE[turn % CYCLE.len()];
            let round = turn / CYCLE.len();
            let tag = ["red", "blue"][round % 2];
            let filter = |ids: &[Id]| Predicate::Tag(tag.into()).within(ids.to_vec());
            let began = start.elapsed();
            let read = |point, seen| Read {
                point,
                seen,
                metric: self.metric,
                storage: self.storage,
                began,
                ended: start.elapsed(),
            };
            let get = |vectors: bool| {
                q::GetPointsBuilder::new(self.name, points.clone())
                    .with_payload(true)
                    .with_vectors(vectors)
            };
            let records = match ask {
                Ask::Rows => connection.get_points(get(true)).await?.result,
                Ask::Payloads => connection.get_points(get(false)).await?.result,
                Ask::Search | Ask::SearchWithRows => {
                    // Any vector will do: take one the race writes at its end.
                    let vectors = race.after.iter().flat_map(|r| &r.vectors);
                    let count = vectors.clone().count().max(1);
                    let Some((space, vector)) = vectors.cycle().nth(round % count) else {
                        continue;
                    };
                    let search = Search {
                        space: *space,
                        query: Input::Vector(*vector),
                        filter: Some(filter(&ids)),
                        limit: 10,
                        offset: 0,
                        threshold: None,
                        with_data: ask == Ask::SearchWithRows,
                    };
                    if search.valid(before) {
                        reads.extend(self.watch_search(connection, &ids, search, start).await?);
                    }
                    continue;
                }
                Ask::Count => {
                    let point = ids[round % ids.len()];
                    let request = self.requests().count(Some(&filter(&[point])));
                    let count = connection.count(request).await?.result.map(|r| r.count);
                    invariant!(
                        "race count",
                        matches!(count, Some(0 | 1)),
                        "a count of one point answered {count:?}"
                    );
                    reads.push(read(point, Seen::Counted(tag, count == Some(1))));
                    continue;
                }
                Ask::Scroll if before.rank_index => {
                    let order = Order {
                        direction: Direction::Asc,
                        start: None,
                        filter: Some(filter(&ids)),
                        page: 10,
                    };
                    let request = self.requests().order_scroll(&order, None, &BTreeSet::new());
                    match connection.scroll(request).await {
                        Ok(page) => page.result,
                        Err(e) => {
                            refused.add(Op::Order(order), e.into())?;
                            continue;
                        }
                    }
                }
                Ask::Scroll => {
                    let request = self.requests().scroll(Some(&filter(&ids)), 10);
                    connection.scroll(request).await?.result
                }
            };
            for point in &ids {
                let got = records.iter().find(|r| r.id == Some(id(*point))).cloned();
                let seen = match ask {
                    Ask::Rows => Seen::Row(got),
                    Ask::Payloads => Seen::Payload(got),
                    _ if before.rank_index => Seen::Ranked(tag, got),
                    Ask::Scroll | Ask::Search | Ask::SearchWithRows | Ask::Count => {
                        Seen::Tagged(tag, got)
                    }
                };
                reads.push(read(*point, seen));
            }
        }
        Ok((reads, refused))
    }

    /// `before` is the state the race starts from. The caller applies the
    /// operation, which leaves the rows of `after`. Answers the refused reads.
    pub(super) async fn check_race(
        &self,
        connections: &[Qdrant],
        before: &State,
        race: &Race,
    ) -> Result<Refused> {
        let start = Instant::now();
        let client = |i| self.send(connections.get(i), i, race, start);
        let ids: Vec<Id> = race.after.iter().map(|r| r.id).collect();
        let done = AtomicBool::new(false);
        let writers = async {
            let ended = tokio::join!(client(0), client(1), client(2));
            done.store(true, Relaxed);
            ended
        };
        let reader = connections.last().context("a race needs connections")?;
        let ((a, b, c), reads) =
            tokio::join!(writers, self.watch(reader, race, before, start, &done));
        let calls = [a?, b?, c?].concat();
        let readings = readings(&calls);
        let (reads, mut refused) = reads?;
        // No request reaches the other points, so leave them out of the search.
        let mut raced = before.clone();
        raced.rows.retain(|id, _| ids.contains(id));
        let mut others = before.clone();
        others.rows.retain(|id, _| !ids.contains(id));
        let states = explained(&raced, &readings, &[]);
        READS.fetch_add(reads.len() as u32, Relaxed);
        RAN.fetch_add(1, Relaxed);
        let batches = calls.iter().filter(|c| c.ops.len() > 1);
        BATCHES.fetch_add(batches.clone().count() as u32, Relaxed);
        STOPPED.fetch_add(
            batches.filter(|c| c.status.is_some()).count() as u32,
            Relaxed,
        );
        OVERLAPPED.fetch_add(u32::from(overlap(&readings[0])), Relaxed);
        CONTESTED.fetch_add(u32::from(states.len() > 1), Relaxed);
        invariant!(
            "race statuses",
            !states.is_empty(),
            "no order gives these statuses: {calls:?}"
        );
        let watched = explained(&raced, &readings, &reads);
        if watched.is_empty() {
            let fine = |n: &usize| !explained(&raced, &readings, &reads[..*n]).is_empty();
            let n = (0..reads.len()).take_while(fine).last().unwrap_or(0);
            invariant!(
                "race read",
                false,
                "no order explains {:?} after the {n} reads before it. Same point: {:?}. Writes: {calls:?}",
                reads[n],
                reads[..n]
                    .iter()
                    .filter(|r| r.point == reads[n].point)
                    .collect::<Vec<_>>()
            );
        }
        NARROWED.fetch_add(u32::from(watched.len() < states.len()), Relaxed);
        let states = watched;
        let points: Vec<_> = ids.iter().map(|i| id(*i)).collect();
        let request = q::GetPointsBuilder::new(self.name, points)
            .with_payload(true)
            .with_vectors(true);
        let records = self.client.get_points(request).await?.result;
        let differs = |state: &State| -> Result<()> {
            for key in &ids {
                let mut found = records.iter().filter(|r| r.id == Some(id(*key)));
                match (state.rows.get(key), found.next()) {
                    (Some(row), Some(r)) => check_row(row, r.clone(), self.metric, self.storage)?,
                    (None, None) => {}
                    (want, got) => ensure!(
                        want.is_none() == got.is_none(),
                        "slot {key} expected {want:?}, got {got:?}"
                    ),
                }
            }
            Ok(())
        };
        let outcome = states.iter().find(|s| differs(s).is_ok());
        invariant!(
            "race order",
            outcome.is_some(),
            "none of the {} possible outcomes was read back. The first: {:#}. Read {records:?} after {calls:?}",
            states.len(),
            differs(&states[0]).unwrap_err()
        );
        let mut state = others;
        state
            .rows
            .extend(outcome.into_iter().flat_map(|s| s.rows.clone()));
        self.post_write(&state).await?;
        // The rows are right, so indexes and vectors must now agree with them.
        if let Op::Rebuild { probes } = generate::checkpoint(&state) {
            for probe in &probes {
                if let Err(e) = self.observe(&state, probe).await {
                    refused.add(probe.clone(), e)?;
                }
            }
        }
        self.mutate(&Op::Write {
            mode: Mode::Upsert,
            rows: race.after.clone(),
        })
        .await
        .context(Phase::Mutation)?;
        Ok(refused)
    }
}

const RACES: u32 = 32;
/// Requests each client sends: enough that they still collide when one client
/// starts late.
const REQUESTS: usize = 5;
/// More than any client writes in a race, so that `turn` orders its writes.
const MOST_WRITES: usize = 16;

/// One of the vector names. There always is one: a history of races has `aux`.
fn space(g: &mut Generator, state: &State) -> Space {
    let active = [Space::Main, Space::Aux, Space::Sparse].into_iter();
    let active: Vec<_> = active.filter(|s| state.active(*s)).collect();
    active[g.rng.random_range(0..active.len())]
}

fn change(g: &mut Generator, state: &State) -> Change {
    match g.rng.random_range(0..10) {
        0..=2 => {
            let mut merged = g.payload();
            if state.portable {
                merged.fields.retain(|_, v| !v.is_null());
            }
            Change::Merge(merged)
        }
        3 => Change::Replace(g.payload()),
        4 => Change::Clear,
        5 => Change::RemoveTag,
        6 => Change::DropVector(space(g, state)),
        7 => Change::RemoveField(Field::ALL[g.rng.random_range(0..Field::ALL.len())]),
        8 => Change::SetOffers(vec![Offer {
            shop: "red".into(),
            price: g.rng.random_range(-3..=4),
        }]),
        _ => Change::Delete,
    }
}

fn request(g: &mut Generator, state: &State, ids: &[u8]) -> Op {
    let id = ids[g.rng.random_range(0..ids.len())];
    let rows = |g: &mut Generator| -> Vec<Row> {
        if g.rng.random() {
            ids.iter().map(|id| g.row(*id, state)).collect()
        } else {
            vec![g.row(id, state)]
        }
    };
    match g.rng.random_range(0..16) {
        0..=2 => Op::Write {
            mode: Mode::Upsert,
            rows: rows(g),
        },
        3 => Op::Write {
            mode: Mode::Insert,
            rows: rows(g),
        },
        4 => Op::Write {
            mode: Mode::Update,
            rows: rows(g),
        },
        5 => Op::Write {
            mode: Mode::If(g.leaf(state)),
            rows: rows(g),
        },
        6 => Op::Write {
            mode: Mode::UpdateIf(g.leaf(state)),
            rows: rows(g),
        },
        7..=8 => {
            let space = space(g, state);
            let value = g.vector(state, space);
            Op::Vector { id, space, value }
        }
        9 => Op::Optimize,
        10..=12 => Op::Modify {
            target: Target::Filter(g.leaf(state).within(ids.to_vec())),
            change: change(g, state),
        },
        _ => Op::Modify {
            target: Target::Id(id),
            change: change(g, state),
        },
    }
}

/// Every client changes one point's tag, or changes the point if it has a
/// certain tag. The ranks are all different, so the row says which request
/// changed it last, and the tag whether that request was allowed to.
fn duel(g: &mut Generator, state: &State) -> Race {
    let id = g.rng.random_range(0..16);
    let mut rank = 0;
    let mut request = |g: &mut Generator| {
        rank += 1;
        let [old, new] = [(); 2].map(|()| ["red", "blue"][g.rng.random_range(0..2)]);
        let mut row = g.row(id, state);
        row.payload.tag = Some(new.into());
        row.payload.rank = Some(rank);
        if g.rng.random() {
            let mode = Mode::Upsert;
            let rows = vec![row];
            return Op::Write { mode, rows };
        }
        let merged = Payload {
            rank: Some(rank),
            ..Payload::default()
        };
        Op::Modify {
            target: Target::Filter(Predicate::Tag(old.into()).within(vec![id])),
            change: Change::Merge(merged),
        }
    };
    let mut client = |g: &mut Generator| (0..REQUESTS).map(|_| request(g)).collect();
    Race {
        clients: (0..3).map(|_| client(g)).collect(),
        after: vec![g.row(id, state)],
        batch: 0,
    }
}

fn race(g: &mut Generator, state: &State) -> Race {
    if g.rng.random() {
        return duel(g, state);
    }
    // One to three neighbours: the fewer points, the more the clients collide.
    let first = g.rng.random_range(0..14);
    let ids: Vec<u8> = (first..first + g.rng.random_range(1..=3)).collect();
    let clients = g.rng.random_range(2..=3);
    Race {
        clients: (0..clients)
            .map(|_| (0..REQUESTS).map(|_| request(g, state, &ids)).collect())
            .collect(),
        after: ids.iter().map(|id| g.row(*id, state)).collect(),
        batch: 0,
    }
}

/// A history of races, on the profile the seed gives any other history. An
/// optimizer or an index build is often still running when a race starts.
pub(super) fn trace(seed: u64, portable: bool) -> Trace {
    let mut trace = generate::profile(seed);
    let mut g = Generator::with_fields(seed ^ 0x9ACE);
    let mut state = State {
        portable,
        ..trace.initial()
    };
    let push = |op: Op, state: &mut State, ops: &mut Vec<Op>| {
        debug_assert!(state.valid(&op), "{op:?}");
        state.apply(&op);
        ops.push(op);
    };
    let ops = &mut trace.ops;
    push(Op::Aux { enabled: true }, &mut state, ops);
    push(Op::Index { enabled: true }, &mut state, ops);
    let rows = (0..16)
        .chain(100..196)
        .map(|id| g.row(id, &state))
        .collect();
    let mode = Mode::Upsert;
    push(Op::Write { mode, rows }, &mut state, ops);
    for i in 0..RACES {
        let between = match i % 8 {
            1 => Some(Op::RankIndex {
                enabled: !state.rank_index,
            }),
            2 | 6 => Some(generate_fields::index(&mut g.rng, &state)),
            4 => Some(Op::Quantize {
                storage: state.storage.requantized(),
            }),
            5 => Some(Op::Optimize),
            7 => Some(Op::Restart),
            _ => None,
        };
        if let Some(op) = between.filter(|op| state.valid(op)) {
            push(op, &mut state, ops);
        }
        let race = Race {
            batch: [0, 2, 0, 3][i as usize / 2 % 4],
            ..race(&mut g, &state)
        };
        push(Op::Race(race), &mut state, ops);
    }
    trace.capacity = trace.capacity.max(trace.write_rows());
    trace
}

#[cfg(test)]
mod tests {
    use super::super::state::Vector;
    use super::*;

    fn row(id: u8, tag: &str) -> Row {
        Row {
            id,
            vectors: [(Space::Main, Vector::Dense([1, 0, 0]))].into(),
            payload: Payload {
                tag: Some(tag.into()),
                ..Payload::default()
            },
        }
    }

    fn upsert(id: u8, tag: &str) -> Op {
        Op::Write {
            mode: Mode::Upsert,
            rows: vec![row(id, tag)],
        }
    }

    fn merge(id: u8, payload: Payload) -> Op {
        Op::Modify {
            target: Target::Id(id),
            change: Change::Merge(payload),
        }
    }

    fn call(client: usize, op: &Op, began: u64, ended: u64, status: Option<i32>) -> Call<'_> {
        Call {
            client,
            turn: began as usize,
            op,
            began: Duration::from_millis(began),
            ended: Duration::from_millis(ended),
            status,
        }
    }

    fn tags(states: &[State]) -> Vec<Option<&str>> {
        let tag = |s: &State| s.rows.get(&1).and_then(|r| r.payload.tag.clone());
        let known = [None, Some("red"), Some("blue")];
        let seen: Vec<_> = states.iter().map(tag).collect();
        let hit = |k: Option<&str>| seen.iter().any(|t| t.as_deref() == k);
        known.into_iter().filter(|k| hit(*k)).collect()
    }

    #[test]
    fn overlapping_writers_may_end_either_way_and_ordered_ones_may_not() {
        let (red, blue) = (upsert(1, "red"), upsert(1, "blue"));
        let ended = |second| {
            let calls = [call(0, &red, 0, 5, None), call(1, &blue, second, 9, None)];
            assert_eq!(overlap(&calls), second < 5);
            outcomes(&State::default(), &calls, &[])
        };
        assert_eq!(tags(&ended(3)), [Some("red"), Some("blue")]);
        assert_eq!(tags(&ended(6)), [Some("blue")]);
    }

    #[test]
    fn a_status_rules_out_the_orders_that_would_not_give_it() {
        let (write, delete) = (
            upsert(1, "red"),
            Op::Modify {
                target: Target::Id(1),
                change: Change::Delete,
            },
        );
        let blue = Payload {
            tag: Some("blue".into()),
            ..Payload::default()
        };
        let edit = merge(1, blue);
        let run = |status| {
            let calls = [
                call(0, &write, 0, 1, None),
                call(0, &delete, 2, 9, None),
                call(1, &edit, 2, 9, status),
            ];
            outcomes(&State::default(), &calls, &[])
        };
        // Accepted before the delete or refused after it, but gone either way.
        assert_eq!(tags(&run(None)), [None]);
        assert_eq!(tags(&run(Some(5))), [None]);
        assert!(run(Some(13)).is_empty());
        // Only a settings change may be told to retry.
        assert!(run(Some(10)).is_empty());
        let calls = [
            call(0, &write, 0, 5, None),
            call(1, &Op::Optimize, 0, 5, Some(10)),
        ];
        assert_eq!(
            tags(&outcomes(&State::default(), &calls, &[])),
            [Some("red")]
        );
        // The point was there for as long as the edit ran.
        let calls = [call(0, &write, 0, 1, None), call(1, &edit, 2, 3, Some(5))];
        assert!(outcomes(&State::default(), &calls, &[]).is_empty());
    }

    #[test]
    fn a_lost_update_is_not_an_outcome() {
        let mut start = State::default();
        start.apply(&upsert(1, "red"));
        let tag = merge(
            1,
            Payload {
                tag: Some("blue".into()),
                ..Payload::default()
            },
        );
        let rank = merge(
            1,
            Payload {
                rank: Some(7),
                ..Payload::default()
            },
        );
        let calls = [call(0, &tag, 0, 9, None), call(1, &rank, 0, 9, None)];
        let states = outcomes(&start, &calls, &[]);
        assert_eq!(states.len(), 1);
        let payload = &states[0].rows[&1].payload;
        assert_eq!(
            (payload.tag.as_deref(), payload.rank),
            (Some("blue"), Some(7))
        );
    }

    #[test]
    fn a_refused_batch_keeps_what_ran_before_the_refusal() {
        let delete = [Op::Modify {
            target: Target::Id(1),
            change: Change::Delete,
        }];
        let edit = merge(1, Payload::default());
        let ops = [upsert(1, "red"), edit, upsert(1, "blue")];
        let sent = |ops, client, status| Sent {
            client,
            ops,
            began: Duration::ZERO,
            ended: Duration::from_millis(9),
            status,
        };
        let run = |sent: &[Sent<'_>]| explained(&State::default(), &readings(sent), &[]);
        assert_eq!(tags(&run(&[sent(&ops, 0, None)])), [Some("blue")]);
        // Alone, nothing in it can be refused.
        assert!(run(&[sent(&ops, 0, Some(5))]).is_empty());
        // Another client's delete gets in between, and the last write never runs.
        let raced = [sent(&ops, 0, Some(5)), sent(&delete, 1, None)];
        assert_eq!(tags(&run(&raced)), [None]);
        assert_eq!(readings(&raced).len(), 3);
    }

    #[test]
    fn a_batch_holds_consecutive_writes_but_no_settings_change() {
        let red = upsert(1, "red");
        let ops = [&red, &red, &red, &Op::Optimize, &red].map(Clone::clone);
        let sizes = |batch| requests(&ops, batch).map(<[Op]>::len).collect::<Vec<_>>();
        assert_eq!(sizes(0), [1; 5]);
        assert_eq!(sizes(2), [2, 1, 1, 1]);
        assert_eq!(sizes(3), [3, 1, 1]);
    }

    fn read(seen: Seen, began: u64, ended: u64) -> Read {
        let [began, ended] = [began, ended].map(Duration::from_millis);
        Read {
            point: 1,
            seen,
            metric: Metric::Dot,
            storage: Storage::Float32,
            began,
            ended,
        }
    }

    #[test]
    fn reads_must_follow_one_order_of_the_writes() {
        let (red, blue) = (upsert(1, "red"), upsert(1, "blue"));
        let calls = [call(0, &red, 0, 20, None), call(1, &blue, 0, 20, None)];
        let is = |tag, at| read(Seen::Counted(tag, true), at, at + 1);
        let run = |reads: &[Read]| outcomes(&State::default(), &calls, reads);
        // Seeing one of them says nothing about which came last, seeing both does.
        assert_eq!(tags(&run(&[is("red", 1)])), [Some("red"), Some("blue")]);
        assert_eq!(tags(&run(&[is("red", 1), is("blue", 3)])), [Some("blue")]);
        // The first is back after the second replaced it.
        assert!(run(&[is("red", 1), is("blue", 3), is("red", 5)]).is_empty());
        // Gone again, though nothing deletes it.
        let gone = read(Seen::Counted("red", false), 3, 4);
        assert_eq!(tags(&run(&[is("red", 1), gone.clone()])), [Some("blue")]);
        let missing = read(Seen::Row(None), 3, 4);
        assert!(run(&[is("red", 1), missing.clone()]).is_empty());
        // A row the filter does not admit, and a payload no write left.
        let point = |tag: Option<&str>| q::RetrievedPoint {
            id: Some(id(1)),
            payload: tag.map(|t| ("tag".into(), t.into())).into_iter().collect(),
            ..q::RetrievedPoint::default()
        };
        assert!(run(&[read(Seen::Tagged("red", Some(point(Some("blue")))), 1, 2)]).is_empty());
        assert!(run(&[read(Seen::Payload(Some(point(None))), 1, 2)]).is_empty());
        assert_eq!(
            run(&[read(Seen::Payload(Some(point(Some("red")))), 1, 2)]).len(),
            2
        );
        // An answered write must be seen, and one not yet sent must not.
        let calls = [call(0, &red, 2, 5, None), call(0, &blue, 8, 9, None)];
        let run = |reads: &[Read]| outcomes(&State::default(), &calls, reads);
        assert!(run(&[read(Seen::Row(None), 6, 7)]).is_empty());
        assert!(run(&[is("blue", 6)]).is_empty());
        assert_eq!(run(&[read(Seen::Row(None), 0, 1), is("red", 6)]).len(), 1);
    }

    #[test]
    fn a_hit_has_the_score_of_a_moment_its_filter_admitted_it() {
        let with = |tag: &str, vector| {
            let mut row = row(1, tag);
            row.vectors.insert(Space::Main, Vector::Dense(vector));
            let mode = Mode::Upsert;
            Op::Write {
                mode,
                rows: vec![row],
            }
        };
        let (red, blue) = (with("red", [1, 0, 0]), with("blue", [3, 0, 0]));
        let search = Arc::new(Search {
            space: Space::Main,
            query: Input::Vector(Vector::Dense([1, 0, 0])),
            filter: Some(Predicate::Tag("red".into()).within(vec![1])),
            limit: 10,
            offset: 0,
            threshold: None,
            with_data: false,
        });
        let mut start = State::default();
        start.apply(&red);
        let calls = [call(0, &blue, 0, 9, None)];
        let run = |score| {
            outcomes(
                &start,
                &calls,
                &[read(Seen::Found(search.clone(), score), 1, 2)],
            )
        };
        assert_eq!(run(Some(1.0)).len(), 1);
        assert_eq!(run(None).len(), 1);
        // The filter saw the old row and the score the new one.
        assert!(run(Some(3.0)).is_empty());
    }

    #[test]
    fn a_refused_read_covers_no_other_failure() {
        let refusal = |status| Error::new(QdrantError::ResponseError { status });
        let no_index = || refusal(tonic::Status::invalid_argument("No appropriate index"));
        let facet = Op::Facet {
            filter: None,
            limit: 4,
        };
        let mut refused = Refused::default();
        refused.add(Op::Optimize, no_index()).unwrap();
        // Each refused read has to be repeated, once.
        refused.add(facet.clone(), no_index()).unwrap();
        refused.add(facet.clone(), no_index()).unwrap();
        assert_eq!(refused.reads, [Op::Optimize, facet.clone()]);
        let wrong = Error::msg("x").context(Violation("facet count"));
        for other in [wrong, refusal(tonic::Status::internal("x"))] {
            assert!(refused.add(facet.clone(), other).is_err());
        }
        // Nor does a wrong answer become an excuse of its own.
        let wrong = Error::msg("x").context(Violation("facet count"));
        assert!(Refused::default().add(facet, wrong).is_err());
    }

    #[test]
    fn many_overlapping_requests_are_judged_by_their_states() {
        let ops: Vec<_> = ["red", "blue"].map(|t| upsert(1, t)).into();
        let calls: Vec<_> = (0..15)
            .map(|i| call(i % 3, &ops[i % 2], i as u64, 90 + i as u64, None))
            .collect();
        assert_eq!(outcomes(&State::default(), &calls, &[]).len(), 2);
    }

    #[test]
    fn a_race_stays_within_its_points() {
        let mut state = State::default();
        state.apply(&upsert(1, "red"));
        let race = |ops: [Op; 2]| {
            let [a, b] = ops;
            Op::Race(Race {
                clients: vec![vec![a], vec![b]],
                after: vec![row(1, "red")],
                batch: 0,
            })
        };
        let filtered = |filter| Op::Modify {
            target: Target::Filter(filter),
            change: Change::Clear,
        };
        let red = Predicate::Tag("red".into());
        assert!(state.valid(&race([
            upsert(1, "blue"),
            filtered(red.clone().within(vec![1]))
        ])));
        for stray in [
            upsert(2, "blue"),
            filtered(red.clone()),
            filtered(red.within(vec![1, 2])),
            Op::Restart,
        ] {
            assert!(!state.valid(&race([upsert(1, "blue"), stray])));
        }
    }

    #[test]
    fn generated_races_hold_every_kind_of_write_on_every_vector() {
        let mut seen = BTreeSet::new();
        for op in (0..35).flat_map(|seed| trace(seed, false).ops) {
            let Op::Race(race) = op else { continue };
            for op in race.clients.iter().flatten() {
                if let Op::Vector { space, .. } = op {
                    seen.insert(format!("write {space:?}"));
                } else if let Op::Modify { change, .. } = op {
                    let name = match change {
                        Change::DropVector(space) => format!("drop {space:?}"),
                        Change::RemoveField(field) => format!("remove {field:?}"),
                        Change::SetOffers(_) => "offers".into(),
                        Change::Merge(_) => "merge".into(),
                        Change::Replace(_) => "replace".into(),
                        Change::RemoveTag => "remove tag".into(),
                        Change::Clear => "clear".into(),
                        Change::Delete => "delete".into(),
                    };
                    seen.insert(name);
                }
            }
        }
        assert_eq!(seen.len(), 3 + 3 + Field::ALL.len() + 6, "{seen:?}");
    }

    #[test]
    fn generated_races_are_valid_and_replayable() {
        for seed in 0..35 {
            for portable in [false, true] {
                let trace = trace(seed, portable);
                assert!(trace.valid(), "seed {seed}");
                assert!(!portable || trace.portable(), "seed {seed}");
                let text = serde_json::to_string(&trace).unwrap();
                assert_eq!(serde_json::from_str::<Trace>(&text).unwrap(), trace);
            }
        }
    }
}
