//! Several clients change the same few points at once. The engine picks the
//! order, so the check is that some order explains it: one that keeps each
//! client's own order and never puts a request before one that had already
//! been answered, gives every request the status it got, and leaves the rows
//! read back afterwards.
use super::failure::{Phase, Violation, invariant};
use super::generate::{self, Generator};
use super::generate_fields;
use super::response::check_row;
use super::rpc::{Collection, id};
use super::state::{Change, Id, Mode, Op, Payload, Predicate, Race, Row, Space, State, Target};
use super::trace::Trace;
use anyhow::{Context, Result, ensure};
use qdrant_client::{Qdrant, QdrantError, qdrant as q};
use rand::RngExt;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// How many races ran, in how many two clients' requests overlapped, and in
/// how many the order could be told from the result. Without overlap a race
/// checks nothing the ordinary histories do not.
static RAN: AtomicU32 = AtomicU32::new(0);
static OVERLAPPED: AtomicU32 = AtomicU32::new(0);
static CONTESTED: AtomicU32 = AtomicU32::new(0);

pub(super) fn summary() -> String {
    format!(
        "{} races, {} with overlapping requests, {} whose order changes the result",
        RAN.load(Relaxed),
        OVERLAPPED.load(Relaxed),
        CONTESTED.load(Relaxed)
    )
}

/// One request as its client saw it. Times count from the start of the race.
#[derive(Debug, Clone)]
struct Call<'a> {
    client: usize,
    op: &'a Op,
    began: Duration,
    ended: Duration,
    /// The gRPC status, `None` for a completed write.
    status: Option<i32>,
}

impl Call<'_> {
    /// `calls` list each client's requests in its own order.
    fn precedes(&self, other: &Self) -> bool {
        self.ended < other.began || self.client == other.client && self.began < other.began
    }
}

/// Strawmann answers ABORTED, for the caller to retry, when it is asked to
/// change a collection's settings while other requests use it.
fn busy(call: &Call<'_>) -> bool {
    const ABORTED: i32 = 10;
    call.status == Some(ABORTED) && matches!(call.op, Op::Optimize)
}

/// Every state an allowed order of `calls` leaves, with the statuses they got.
/// Orders that put the same requests first and agree on the state so far are
/// followed once, so what counts is the states, not the orders.
fn outcomes(start: &State, calls: &[Call<'_>]) -> Vec<State> {
    let mut reached = BTreeMap::from([(0u32, vec![start.clone()])]);
    for _ in calls {
        let mut next: BTreeMap<u32, Vec<State>> = BTreeMap::new();
        for (done, states) in reached {
            let pending = |i: usize| done & (1 << i) == 0;
            for (i, call) in calls.iter().enumerate().filter(|(i, _)| pending(*i)) {
                let mut others = calls.iter().enumerate();
                if others.any(|(j, other)| j != i && pending(j) && other.precedes(call)) {
                    continue;
                }
                for state in &states {
                    if !busy(call) && state.refusal(call.op) != call.status {
                        continue;
                    }
                    let mut after = state.clone();
                    if call.status.is_none() {
                        after.apply(call.op);
                    }
                    let found = next.entry(done | 1 << i).or_default();
                    if !found.contains(&after) {
                        found.push(after);
                    }
                }
            }
        }
        reached = next;
    }
    reached.into_values().flatten().collect()
}

fn overlap(calls: &[Call<'_>]) -> bool {
    let pair = |a: &Call<'_>, b: &Call<'_>| !a.precedes(b) && !b.precedes(a);
    (1..calls.len()).any(|i| calls[..i].iter().any(|a| pair(a, &calls[i])))
}

impl Collection<'_> {
    async fn calls<'a>(
        &self,
        connection: Option<&Qdrant>,
        client: usize,
        ops: Option<&'a Vec<Op>>,
        start: Instant,
    ) -> Result<Vec<Call<'a>>> {
        let mut calls = Vec::new();
        let (Some(connection), Some(ops)) = (connection, ops) else {
            return Ok(calls);
        };
        let sender = Collection {
            client: connection,
            ..*self
        };
        for op in ops {
            let began = start.elapsed();
            let result = sender.mutate(op).await;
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
            calls.push(Call {
                client,
                op,
                began,
                ended,
                status,
            });
        }
        Ok(calls)
    }

    /// `before` is the state the race starts from. The caller applies the
    /// operation, which leaves the rows of `after`.
    pub(super) async fn check_race(
        &self,
        connections: &[Qdrant],
        before: &State,
        race: &Race,
    ) -> Result<()> {
        let start = Instant::now();
        let client = |i| self.calls(connections.get(i), i, race.clients.get(i), start);
        let (a, b, c) = tokio::join!(client(0), client(1), client(2));
        let calls = [a?, b?, c?].concat();
        let ids: Vec<Id> = race.after.iter().map(|r| r.id).collect();
        // No request reaches the other points, so leave them out of the search.
        let mut raced = before.clone();
        raced.rows.retain(|id, _| ids.contains(id));
        let mut others = before.clone();
        others.rows.retain(|id, _| !ids.contains(id));
        let states = outcomes(&raced, &calls);
        RAN.fetch_add(1, Relaxed);
        OVERLAPPED.fetch_add(u32::from(overlap(&calls)), Relaxed);
        CONTESTED.fetch_add(u32::from(states.len() > 1), Relaxed);
        invariant!(
            "race statuses",
            !states.is_empty(),
            "no order gives these statuses: {calls:?}"
        );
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
                self.observe(&state, probe).await?;
            }
        }
        self.mutate(&Op::Write {
            mode: Mode::Upsert,
            rows: race.after.clone(),
        })
        .await
        .context(Phase::Mutation)
    }
}

const RACES: u32 = 32;
/// Requests each client sends: enough that they still collide when one client
/// starts late.
const REQUESTS: usize = 5;

fn change(g: &mut Generator, state: &State) -> Change {
    let space = [Space::Main, Space::Aux]
        .into_iter()
        .find(|s| state.active(*s));
    match g.rng.random_range(0..8) {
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
        6 => space.map_or(Change::Clear, Change::DropVector),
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
        7..=8 if state.active(Space::Aux) => Op::Vector {
            id,
            space: Space::Aux,
            value: g.vector(state, Space::Aux),
        },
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
        push(Op::Race(race(&mut g, &state)), &mut state, ops);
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
            outcomes(&State::default(), &calls)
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
            outcomes(&State::default(), &calls)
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
        assert_eq!(tags(&outcomes(&State::default(), &calls)), [Some("red")]);
        // The point was there for as long as the edit ran.
        let calls = [call(0, &write, 0, 1, None), call(1, &edit, 2, 3, Some(5))];
        assert!(outcomes(&State::default(), &calls).is_empty());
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
        let states = outcomes(&start, &calls);
        assert_eq!(states.len(), 1);
        let payload = &states[0].rows[&1].payload;
        assert_eq!(
            (payload.tag.as_deref(), payload.rank),
            (Some("blue"), Some(7))
        );
    }

    #[test]
    fn many_overlapping_requests_are_judged_by_their_states() {
        let ops: Vec<_> = ["red", "blue"].map(|t| upsert(1, t)).into();
        let calls: Vec<_> = (0..15)
            .map(|i| call(i % 3, &ops[i % 2], i as u64, 90 + i as u64, None))
            .collect();
        assert_eq!(outcomes(&State::default(), &calls).len(), 2);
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
