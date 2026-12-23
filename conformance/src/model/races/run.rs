//! Send the requests of a race, read meanwhile, and check the outcome.
use super::orders::{Done, Read, Seen, Sent, explained, overlap, readings};
use crate::model::failure::{Phase, Violation, invariant};
use crate::model::generate;
use crate::model::response::check_row;
use crate::model::rpc::{Collection, id};
use crate::model::state::{
    Direction, Id, Input, Mode, Op, Order, Predicate, Race, Row, Search, Space, State,
};
use anyhow::{Context, Error, Result, ensure};
use qdrant_client::{Qdrant, QdrantError, qdrant as q};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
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

pub(in crate::model) fn summary() -> String {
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
pub(in crate::model) fn check_exercised() -> Result<()> {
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

/// Reads that Qdrant refused, all with one code: it may while it optimizes.
/// The race goes on, and the ledger judges them once the reads are repeated.
#[derive(Debug, Default)]
pub(in crate::model) struct Refused {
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
    pub(in crate::model) async fn check_race(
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
        // Every other search of a race scans. This one walks the graph the
        // writes were linked into and unlinked from.
        if let Some(search) = self.graph.and_then(|_| every_row(&state)) {
            self.observe(&state, &search).await?;
        }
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
    fn a_batch_holds_consecutive_writes_but_no_settings_change() {
        let red = upsert(1, "red");
        let ops = [&red, &red, &red, &Op::Optimize, &red].map(Clone::clone);
        let sizes = |batch| requests(&ops, batch).map(<[Op]>::len).collect::<Vec<_>>();
        assert_eq!(sizes(0), [1; 5]);
        assert_eq!(sizes(2), [2, 1, 1, 1]);
        assert_eq!(sizes(3), [3, 1, 1]);
    }
}
