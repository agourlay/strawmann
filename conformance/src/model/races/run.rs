//! Send the requests of a race, read meanwhile, and check the outcome.
use super::orders::{Done, Read, Seen, Sent, explained, overlap, readings};
use crate::model::failure::{Phase, Violation, invariant};
use crate::model::fields::{Field, IndexKind};
use crate::model::generate;
use crate::model::reference::Reference;
use crate::model::response::check_row;
use crate::model::rpc::{Collection, id};
use crate::model::state::{
    Direction, Formula, GroupKey, Groups, Id, Input, Metric, Mode, Op, Order, Predicate, Race, Row,
    Search, Space, State,
};
use anyhow::{Context, Error, Result, ensure};
use qdrant_client::{Qdrant, QdrantError, qdrant as q};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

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
/// Settings changes in a race that were not refused: only those rebuild
/// anything.
static OPTIMIZED: AtomicU32 = AtomicU32::new(0);
/// Payload indexes created and dropped during races.
static INDEXED: AtomicU32 = AtomicU32::new(0);
/// Reads of the points no client changes, by kind: in how many races each kind
/// was due, and how many reads were done.
static ASIDE: Mutex<BTreeMap<String, (u32, u32)>> = Mutex::new(BTreeMap::new());
/// Races that killed the server, and the requests it did not answer.
static KILLED: AtomicU32 = AtomicU32::new(0);
static LOST: AtomicU32 = AtomicU32::new(0);

/// Readers of the raced points.
const READERS: usize = 2;
/// Connections besides the clients': the readers, the one that rewrites other
/// points as they are and the one that reads those.
pub(in crate::model) const OBSERVERS: usize = READERS + 2;
/// How many points a race rewrites. Each moves once: Qdrant takes a rewritten
/// point out of an indexed segment, and the next write finds it outside.
pub(in crate::model) const REWRITTEN: usize = 32;

pub(in crate::model) fn summary() -> String {
    let aside = ASIDE.lock().unwrap();
    let aside: Vec<_> = aside
        .iter()
        .map(|(op, (_, done))| format!("{done} {op}"))
        .collect();
    format!(
        "{} races, {} with overlapping requests, {} whose order changes the result, {} points read meanwhile, which rule out a result in {}, {} batches, {} stopped by a refusal, {} optimizations, {} indexes, reads of other points: {}, {} killed the server, {} requests left unanswered",
        RAN.load(Relaxed),
        OVERLAPPED.load(Relaxed),
        CONTESTED.load(Relaxed),
        READS.load(Relaxed),
        NARROWED.load(Relaxed),
        BATCHES.load(Relaxed),
        STOPPED.load(Relaxed),
        OPTIMIZED.load(Relaxed),
        INDEXED.load(Relaxed),
        if aside.is_empty() {
            "none".into()
        } else {
            aside.join(", ")
        },
        KILLED.load(Relaxed),
        LOST.load(Relaxed)
    )
}

/// The races of a campaign of whole seeds must have checked something. `owned`:
/// there is a server they could kill.
pub(in crate::model) fn check_exercised(owned: bool) -> Result<()> {
    for (count, what) in [
        (&OVERLAPPED, "had overlapping requests"),
        (&CONTESTED, "could end in more than one way"),
        (&READS, "was read meanwhile"),
        (&NARROWED, "was narrowed down by its reads"),
        (&OPTIMIZED, "had its settings change accepted"),
        (&INDEXED, "created and dropped an index"),
    ] {
        ensure!(count.load(Relaxed) > 0, "no race {what}");
    }
    let aside = ASIDE.lock().unwrap();
    ensure!(!aside.is_empty(), "no race had its other points read");
    if let Some(op) = never_read(&aside) {
        anyhow::bail!("no race read its other points with {op}");
    }
    ensure!(
        !owned || KILLED.load(Relaxed) > 0 && LOST.load(Relaxed) > 0,
        "no race killed the server under a request"
    );
    Ok(())
}

/// A kind of read that enough races had to do, and none did. A race is over
/// after a few reads, so a kind only a few races had can be left out by chance.
fn never_read(aside: &BTreeMap<String, (u32, u32)>) -> Option<&str> {
    let mut aside = aside.iter();
    let found = aside.find(|(_, (races, done))| *races >= 8 && *done == 0);
    found.map(|(op, _)| op.as_str())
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

/// A client's writes as the requests it sends. A settings change is not an
/// update of points, so it goes alone.
fn requests(ops: &[Op], batch: usize) -> impl Iterator<Item = &[Op]> {
    ops.chunk_by(|a, b| !matches!(a, Op::Optimize) && !matches!(b, Op::Optimize))
        .flat_map(move |run| run.chunks(batch.max(1)))
}

/// The server to kill during a race.
struct Crash {
    server: &'static Reference,
    after: usize,
    answered: AtomicUsize,
    /// Set before the kill, so that no request it breaks is taken for a failure.
    killed: AtomicBool,
}

impl Crash {
    fn answered(&self) -> Result<()> {
        if self.answered.fetch_add(1, Relaxed) + 1 != self.after {
            return Ok(());
        }
        self.killed.store(true, Relaxed);
        KILLED.fetch_add(1, Relaxed);
        self.server.kill()
    }
}

/// What every reader of one race knows.
#[derive(Clone, Copy)]
struct Round<'a> {
    race: &'a Race,
    before: &'a State,
    start: Instant,
    /// Set once every writer has stopped.
    done: &'a AtomicBool,
    crash: Option<&'a Crash>,
}

/// Whether the kill is why a request failed. A server that answered before it
/// died gave one of the other codes.
fn cut_off(crash: Option<&Crash>, e: &Error) -> bool {
    use tonic::Code::{Cancelled, DeadlineExceeded, Internal, Unavailable, Unknown};
    let code = e
        .downcast_ref::<QdrantError>()
        .map(crate::engine::grpc_status_code);
    let broken = [Cancelled, DeadlineExceeded, Internal, Unavailable, Unknown];
    crash.is_some_and(|c| c.killed.load(Relaxed))
        && code.is_some_and(|c| c.is_none_or(|c| broken.contains(&c.into())))
}

/// Reads that failed without ending the race: Qdrant can refuse one while it
/// optimizes, or answer it wrong while points move between its segments. The
/// ledger judges each kind of failure once the reads are repeated.
#[derive(Debug, Default)]
pub(in crate::model) struct Deferred {
    /// One failure of each kind and the read it hit.
    pub failures: Vec<(Op, Error)>,
    pub reads: Vec<Op>,
}

impl Deferred {
    /// A failure that is neither a refusal nor a wrong answer ends the race.
    fn add(&mut self, read: &Op, e: Error) -> Result<()> {
        let kind = |read: &Op, e: &Error| {
            let violation = e.downcast_ref::<Violation>().copied();
            let code = e
                .downcast_ref::<QdrantError>()
                .and_then(crate::engine::grpc_status_code);
            (std::mem::discriminant(read), violation, code)
        };
        if matches!(kind(read, &e), (_, None, None)) {
            return Err(e);
        }
        let seen = |(r, f): &(Op, Error)| kind(r, f) == kind(read, &e);
        if !self.failures.iter().any(seen) {
            self.failures.push((read.clone(), e));
        }
        if !self.reads.contains(read) {
            self.reads.push(read.clone());
        }
        Ok(())
    }

    fn extend(&mut self, other: Self) -> Result<()> {
        for (read, e) in other.failures {
            self.add(&read, e)?;
        }
        for read in other.reads {
            if !self.reads.contains(&read) {
                self.reads.push(read);
            }
        }
        Ok(())
    }
}

/// Varies what a race reads and rewrites besides its writes. It comes from the
/// race alone, so a replay and a reduction do the same as the first run.
fn turn(race: &Race) -> usize {
    let mut hash = crate::hash::Fnv1a::new();
    hash.write(&serde_json::to_vec(&race.after).unwrap_or_default());
    // Small enough to multiply.
    (hash.finish() % (1 << 20)) as usize
}

/// An index to create and drop while the clients write, on a field that no
/// condition of the race reads: an index can change what a condition matches.
fn index_aside(before: &State, race: &Race, turn: usize) -> Option<(Field, IndexKind)> {
    let mut free = Field::ALL.to_vec();
    free.retain(|f| !before.field_indexes.contains_key(f) && !race.reads(*f));
    let field = *free.get(turn % free.len().max(1))?;
    Some((field, field.kinds()[turn % field.kinds().len()]))
}

/// The reads sent before the last answer to a client. Only those show that a
/// read overlapped the race: the readers go on until the rewriter is done.
fn during(reads: &[Read], calls: &[Sent<'_>]) -> Vec<Read> {
    let last = calls.iter().map(|c| c.ended).max().unwrap_or_default();
    let reads = reads.iter().filter(|r| r.began < last);
    reads.cloned().collect()
}

/// Rows a race leaves alone, a different few each time.
fn rewritten(before: &State, ids: &[Id], turn: usize) -> Vec<Row> {
    let rest = || before.rows.values().filter(|r| !ids.contains(&r.id));
    let skip = (turn * REWRITTEN) % rest().count().max(1);
    let rows = rest()
        .cycle()
        .skip(skip)
        .take(REWRITTEN.min(rest().count()));
    rows.cloned().collect()
}

/// Reads of all points but `ids`, whose answers no race changes. `turn` varies
/// the query vectors.
fn reads_aside(state: &State, metric: Metric, ids: &[Id], turn: usize) -> Vec<Op> {
    let filter = || Predicate::Not(Box::new(Predicate::Ids(ids.to_vec())));
    let mut reads = vec![Op::Select {
        filter: filter(),
        page: 40,
    }];
    if state.indexed {
        reads.push(Op::Facet {
            filter: Some(filter()),
            limit: 4,
        });
    }
    if state.rank_index {
        reads.push(Op::Order(Order {
            direction: Direction::Desc,
            start: None,
            filter: Some(filter()),
            page: 40,
        }));
    }
    if state.ranks_text() {
        reads.push(Op::Text {
            query: "rose".into(),
            filter: Some(filter()),
        });
    }
    for space in [Space::Main, Space::Sparse, Space::Aux] {
        let vectors: Vec<_> = state
            .rows
            .values()
            .filter_map(|r| r.vectors.get(&space))
            .collect();
        let Some(&&vector) = vectors.get(turn % vectors.len().max(1)) else {
            continue;
        };
        let search = Search {
            space,
            query: Input::Vector(vector),
            filter: Some(filter()),
            limit: 20,
            offset: 0,
            threshold: None,
            with_data: false,
        };
        if space == Space::Main && state.storage.quantized() {
            reads.push(Op::Approximate(search.clone()));
        }
        reads.push(Op::Groups(Groups {
            search: search.clone(),
            by: GroupKey::Tag,
            default_limit: false,
            size: Some(3),
        }));
        if let Ok(limit) = search.complete_limit(state, metric).try_into() {
            reads.push(Op::Formula(Formula {
                prefetch: Search {
                    limit,
                    ..search.clone()
                },
                tag: "red".into(),
                rank: 0,
                limit: 20,
            }));
        }
        reads.push(Op::Search(Search {
            with_data: true,
            ..search
        }));
    }
    reads.retain(|op| state.valid(op) && op.unambiguous(state, metric));
    reads
}

impl Collection<'_> {
    async fn send<'a>(
        &self,
        connection: Option<&Qdrant>,
        client: usize,
        race: &'a Race,
        start: Instant,
        crash: Option<&Crash>,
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
            let lost = result.as_ref().is_err_and(|e| cut_off(crash, e));
            let status = match result {
                Ok(()) => None,
                Err(_) if lost => None,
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
                lost,
            });
            if lost {
                LOST.fetch_add(1, Relaxed);
                break;
            }
            if let Some(crash) = crash {
                crash.answered()?;
            }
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
                    reader: 0,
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

    /// Write each row again as it is. Nothing a read returns may change, while
    /// the engine moves the point. The `index` exists for the first half.
    async fn rewrite(
        &self,
        connection: &Qdrant,
        rows: Vec<Row>,
        index: Option<(Field, IndexKind)>,
        crash: Option<&Crash>,
    ) -> Result<()> {
        let sender = Collection {
            client: connection,
            ..*self
        };
        let indexing = |field, kind| Op::FieldIndex { field, kind };
        let half = rows.len() / 2;
        let writes = rows.into_iter().map(|row| Op::Write {
            mode: Mode::Upsert,
            rows: vec![row],
        });
        let mut requests: Vec<_> = writes.collect();
        if let Some((field, kind)) = index {
            requests.insert(half, indexing(field, None));
            requests.insert(0, indexing(field, Some(kind)));
        }
        for write in requests {
            match sender.mutate(&write).await {
                Err(e) if cut_off(crash, &e) => break,
                result => result.context(Phase::Mutation)?,
            }
        }
        INDEXED.fetch_add(u32::from(index.is_some()), Relaxed);
        Ok(())
    }

    /// Read the points no client changes until the writers are `done`, the
    /// ones being rewritten among them. The model has one answer for each read.
    async fn read_aside(
        &self,
        connection: &Qdrant,
        reads: &[Op],
        turn: usize,
        round: Round<'_>,
    ) -> Result<Deferred> {
        let reader = Collection {
            client: connection,
            ..*self
        };
        let mut deferred = Deferred::default();
        let kinds: Vec<_> = reads.iter().map(Op::tag).collect();
        for kind in kinds.iter().collect::<BTreeSet<_>>() {
            ASIDE.lock().unwrap().entry(kind.clone()).or_default().0 += 1;
        }
        let reads = reads.iter().zip(&kinds);
        for (read, kind) in reads.clone().cycle().skip(turn % reads.len()) {
            if round.done.load(Relaxed) {
                break;
            }
            if let Err(e) = Box::pin(reader.observe(round.before, read)).await {
                if cut_off(round.crash, &e) {
                    break;
                }
                deferred.add(read, e.context(format!("beside the race: {read:?}")))?;
            }
            ASIDE.lock().unwrap().entry(kind.clone()).or_default().1 += 1;
        }
        Ok(deferred)
    }

    /// Read the raced points over and over until the writers are `done`. Also
    /// answers the ordered scrolls that were refused.
    async fn watch(
        &self,
        reader: usize,
        connection: &Qdrant,
        round: Round<'_>,
        reads: &mut Vec<Read>,
        deferred: &mut Deferred,
    ) -> Result<()> {
        let Round {
            race,
            before,
            start,
            done,
            crash,
        } = round;
        let ids: Vec<Id> = race.after.iter().map(|r| r.id).collect();
        let points: Vec<_> = ids.iter().map(|i| id(*i)).collect();
        // The readers start half a cycle apart.
        for turn in self::turn(race) * 5 + reader * 3.. {
            // A search with rows gives two reads of each point.
            if done.load(Relaxed) || reads.len() + 2 * ids.len() > Done::BITS as usize / READERS {
                break;
            }
            let ask = CYCLE[turn % CYCLE.len()];
            let round = turn / CYCLE.len();
            let tag = ["red", "blue"][round % 2];
            let filter = |ids: &[Id]| Predicate::Tag(tag.into()).within(ids.to_vec());
            let began = start.elapsed();
            let read = |point, seen| Read {
                reader,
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
                        let found = self.watch_search(connection, &ids, search, start).await?;
                        reads.extend(found.into_iter().map(|r| Read { reader, ..r }));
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
                    match connection.scroll(request).await.map_err(Error::new) {
                        Ok(page) => page.result,
                        Err(e) if cut_off(crash, &e) => return Err(e),
                        Err(e) => {
                            deferred.add(&Op::Order(order), e)?;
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
        Ok(())
    }

    /// `watch` until the writers are done or the server is gone.
    async fn watched(
        &self,
        reader: usize,
        connection: &Qdrant,
        round: Round<'_>,
    ) -> Result<(Vec<Read>, Deferred)> {
        let (mut reads, mut deferred) = (Vec::new(), Deferred::default());
        let watch = self.watch(reader, connection, round, &mut reads, &mut deferred);
        match watch.await {
            Err(e) if !cut_off(round.crash, &e) => Err(e),
            _ => Ok((reads, deferred)),
        }
    }

    /// `before` is the state the race starts from. The caller applies the
    /// operation, which leaves the rows of `after`. Answers the reads that
    /// failed without ending the race.
    ///
    /// `reindex`: also create and drop a payload index meanwhile. Qdrant can
    /// answer from a dropped index until its optimizer is done, so its
    /// comparison leaves that out.
    pub(in crate::model) async fn check_race(
        &self,
        connections: &[Qdrant],
        before: &State,
        race: &Race,
        server: Option<&'static Reference>,
        reindex: bool,
    ) -> Result<Deferred> {
        let start = Instant::now();
        let crash = server.filter(|_| race.kill > 0).map(|server| Crash {
            server,
            after: race.kill,
            answered: AtomicUsize::new(0),
            killed: AtomicBool::new(false),
        });
        let crash = crash.as_ref();
        let client = |i| self.send(connections.get(i), i, race, start, crash);
        let ids: Vec<Id> = race.after.iter().map(|r| r.id).collect();
        let done = AtomicBool::new(false);
        let turn = turn(race);
        let index = index_aside(before, race, turn).filter(|_| reindex);
        let observers = connections.get(race.clients.len()..);
        let Some([first, second, rewriter, bystander, ..]) = observers else {
            anyhow::bail!("a race needs {OBSERVERS} connections besides the clients'");
        };
        let writers = async {
            let rewrite = self.rewrite(rewriter, rewritten(before, &ids, turn), index, crash);
            let ended = tokio::join!(client(0), client(1), client(2), rewrite);
            done.store(true, Relaxed);
            ended
        };
        let round = Round {
            race,
            before,
            start,
            done: &done,
            crash,
        };
        let aside = reads_aside(before, self.metric, &ids, turn);
        let ((a, b, c, rewrite), reads, more, aside) = tokio::join!(
            writers,
            self.watched(0, first, round),
            self.watched(1, second, round),
            self.read_aside(bystander, &aside, turn, round)
        );
        let calls = [a?, b?, c?].concat();
        rewrite?;
        // Not before every client stopped: a request sent again after a broken
        // connection would otherwise run twice.
        if let Some(crash) = crash.filter(|c| c.killed.load(Relaxed)) {
            let back = crash.server.restart(self).await;
            back.context(Phase::Restart)?;
        }
        let readings = readings(&calls);
        let (mut reads, mut deferred) = reads?;
        let (more, others) = more?;
        reads.extend(more);
        // Stable: the reads one search makes of a point keep their order.
        reads.sort_by_key(|r| r.began);
        deferred.extend(others)?;
        deferred.extend(aside?)?;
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
        let settings = calls.iter().filter(|c| matches!(c.ops, [Op::Optimize]));
        let accepted = settings.filter(|c| c.status.is_none() && !c.lost);
        OPTIMIZED.fetch_add(accepted.count() as u32, Relaxed);
        OVERLAPPED.fetch_add(u32::from(overlap(&readings[0])), Relaxed);
        CONTESTED.fetch_add(u32::from(states.len() > 1), Relaxed);
        invariant!(
            "race statuses",
            !states.is_empty(),
            "no order gives these statuses: {calls:?}"
        );
        let watched = loop {
            let watched = explained(&raced, &readings, &reads);
            if !watched.is_empty() {
                break watched;
            }
            let fine = |n: &usize| !explained(&raced, &readings, &reads[..*n]).is_empty();
            let n = (0..reads.len()).take_while(fine).last().unwrap_or(0);
            let read = reads.remove(n);
            let e = anyhow::anyhow!(
                "no order explains {read:?} after the {n} reads before it. Same point: {:?}. Writes: {calls:?}",
                reads[..n]
                    .iter()
                    .filter(|r| r.point == read.point)
                    .collect::<Vec<_>>()
            );
            // Named apart, so that the ledger can list one without the other.
            if let Seen::Found(search, None) = &read.seen {
                let search = Op::Search(Search::clone(search));
                deferred.add(&search, e.context(Violation("race missed hit")))?;
            } else {
                return Err(e.context(Violation("race read")));
            }
        };
        let narrowed = watched.len() < states.len()
            && explained(&raced, &readings, &during(&reads, &calls)).len() < states.len();
        NARROWED.fetch_add(u32::from(narrowed), Relaxed);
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
        // Every other search of a race scans. This one walks the graph the
        // writes were linked into and unlinked from.
        if let Some(search) = self.graph.and_then(|_| every_row(&state)) {
            self.observe(&state, &search).await?;
        }
        // The rows are right, so indexes and vectors must now agree with them.
        if let Op::Rebuild { probes } = generate::checkpoint(&state) {
            for probe in &probes {
                if let Err(e) = self.observe(&state, probe).await {
                    // Every client has stopped, so the ledger's races do not
                    // excuse a wrong answer here.
                    if e.is::<Violation>() {
                        return Err(e);
                    }
                    deferred.add(probe, e)?;
                }
            }
        }
        self.mutate(&Op::Write {
            mode: Mode::Upsert,
            rows: race.after.clone(),
        })
        .await
        .context(Phase::Mutation)?;
        Ok(deferred)
    }
}

/// An approximate search that must find every row with a main vector.
fn every_row(state: &State) -> Option<Op> {
    let vector = |r: &Row| r.vectors.get(&Space::Main).copied();
    Some(Op::Approximate(Search {
        space: Space::Main,
        query: Input::Vector(state.rows.values().find_map(vector)?),
        filter: None,
        limit: u8::MAX,
        offset: 0,
        threshold: None,
        with_data: false,
    }))
}

#[cfg(test)]
mod tests {
    use super::super::orders::tests::upsert;
    use super::*;
    use crate::model::state::{Payload, Target, Vector};
    use std::time::Duration;

    #[test]
    fn each_kind_of_failure_is_kept_for_the_ledger() {
        let refusal = |status| Error::new(QdrantError::ResponseError { status });
        let no_index = || refusal(tonic::Status::invalid_argument("No appropriate index"));
        let wrong = || Error::msg("x").context(Violation("facet count"));
        let facet = Op::Facet {
            filter: None,
            limit: 4,
        };
        let mut deferred = Deferred::default();
        deferred.add(&Op::Optimize, no_index()).unwrap();
        // Each failed read has to be repeated, once.
        deferred.add(&facet, no_index()).unwrap();
        deferred.add(&facet, no_index()).unwrap();
        assert_eq!(deferred.reads, [Op::Optimize, facet.clone()]);
        assert_eq!(deferred.failures.len(), 2);
        // An excuse for the first must not cover another.
        deferred.add(&facet, wrong()).unwrap();
        let mut other = Deferred::default();
        other
            .add(&facet, refusal(tonic::Status::internal("x")))
            .unwrap();
        other.add(&facet, wrong()).unwrap();
        deferred.extend(other).unwrap();
        assert_eq!(deferred.failures.len(), 4);
        assert!(deferred.add(&facet, Error::msg("no connection")).is_err());
    }

    #[test]
    fn only_reads_sent_before_the_last_answer_show_an_overlap() {
        let (red, ms) = ([upsert(1, "red")], Duration::from_millis);
        let sent = |ended| Sent {
            client: 0,
            ops: &red,
            began: ms(0),
            ended: ms(ended),
            status: None,
            lost: false,
        };
        let read = |began| Read {
            reader: 0,
            point: 1,
            seen: Seen::Counted("red", true),
            metric: Metric::Dot,
            storage: crate::model::state::Storage::Float32,
            began: ms(began),
            ended: ms(began + 1),
        };
        let reads = [read(1), read(8), read(9), read(40)];
        let early = during(&reads, &[sent(9), sent(5)]);
        assert_eq!(early.len(), 2);
        assert!(during(&reads, &[]).is_empty());
    }

    #[test]
    fn a_kind_of_read_that_many_races_had_must_have_been_done() {
        let kinds = |facet: (u32, u32), text: (u32, u32)| {
            BTreeMap::from([("facet".to_owned(), facet), ("text".to_owned(), text)])
        };
        assert_eq!(never_read(&kinds((32, 5), (7, 0))), None);
        assert_eq!(never_read(&kinds((32, 5), (8, 0))), Some("text"));
    }

    #[test]
    fn a_race_varies_by_what_it_is_and_not_by_when_it_runs() {
        let race = |tag| Race {
            clients: vec![vec![upsert(1, "red")]; 2],
            after: vec![Row {
                id: 1,
                vectors: Default::default(),
                payload: Payload {
                    tag: Some(String::from(tag)),
                    ..Payload::default()
                },
            }],
            batch: 0,
            kill: 0,
        };
        let mut shorter = race("red");
        shorter.clients[0].clear();
        assert_eq!(turn(&race("red")), turn(&shorter));
        assert_ne!(turn(&race("red")), turn(&race("blue")));
    }

    #[test]
    fn the_index_of_a_race_is_on_a_field_its_conditions_do_not_read() {
        let mut state = State::default();
        let on = |field| Predicate::Field {
            field,
            parts: Vec::new(),
        };
        let mut conditions: Vec<_> = Field::ALL.into_iter().map(on).collect();
        // Items through the other condition that reads them.
        conditions[7] = Predicate::Element(Vec::new());
        let race = |read: &[Predicate]| Race {
            clients: vec![
                vec![Op::Modify {
                    target: Target::Filter(
                        Predicate::Not(Box::new(Predicate::MinShould {
                            minimum: 1,
                            conditions: read.to_vec(),
                        }))
                        .within(vec![1]),
                    ),
                    change: crate::model::state::Change::Clear,
                }],
                vec![Op::Write {
                    mode: Mode::UpdateIf(Predicate::MissingTag),
                    rows: Vec::new(),
                }],
            ],
            after: Vec::new(),
            batch: 0,
            kill: 0,
        };
        assert_eq!(index_aside(&state, &race(&conditions), 5), None);
        for (i, field) in Field::ALL.into_iter().enumerate() {
            let mut others = conditions.clone();
            others.remove(i);
            let found = index_aside(&state, &race(&others), 5);
            assert_eq!(found.map(|(f, _)| f), Some(field));
        }
        state.field_indexes.insert(Field::Num, IndexKind::Integer);
        assert_eq!(index_aside(&state, &race(&conditions[1..]), 5), None);
    }

    #[test]
    fn a_race_reads_and_rewrites_other_points() {
        let mut state = State {
            indexed: true,
            rank_index: true,
            field_indexes: [(Field::Text, IndexKind::Ranked)].into(),
            ..State::default()
        };
        for id in 0..80 {
            let mut row = Row {
                id,
                vectors: Default::default(),
                payload: Payload {
                    tag: Some("red".into()),
                    ..Payload::default()
                },
            };
            row.vectors.insert(Space::Main, Vector::Dense([1, 2, 3]));
            state.rows.insert(id, row);
        }
        let ids = [3, 4];
        let turns: Vec<Vec<Id>> = (0..3)
            .map(|turn| rewritten(&state, &ids, turn).iter().map(|r| r.id).collect())
            .collect();
        assert!(turns.iter().all(|t| t.len() == REWRITTEN));
        assert!(turns.iter().flatten().all(|id| !ids.contains(id)));
        assert_ne!(turns[0], turns[1]);
        let reads = reads_aside(&state, Metric::Dot, &ids, 7);
        let tags: Vec<_> = reads.iter().map(std::mem::discriminant).collect();
        assert_eq!(tags.len(), 7, "{reads:?}");
        assert!(reads.iter().all(|op| state.valid(op)));
        // All points raced: nothing to rewrite.
        let all: Vec<Id> = (0..80).collect();
        assert!(rewritten(&state, &all, 1).is_empty());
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
}
