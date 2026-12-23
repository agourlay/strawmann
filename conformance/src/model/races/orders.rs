//! Which orders of the requests explain what their clients and the reader saw.
use crate::model::response::{check_payload, check_row, close};
use crate::model::state::{Id, Metric, Op, Row, Search, State, Storage};
use qdrant_client::qdrant as q;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

/// More than any client writes in a race, so that `turn` orders its writes.
const MOST_WRITES: usize = 16;

/// One request as its client saw it: one write, or an update batch of several.
/// Times count from the start of the race.
#[derive(Debug, Clone)]
pub(super) struct Sent<'a> {
    pub client: usize,
    pub ops: &'a [Op],
    pub began: Duration,
    pub ended: Duration,
    /// The gRPC status, `None` for a completed request.
    pub status: Option<i32>,
    /// The server was killed before it answered: none of the writes may have
    /// run, or the first few, or all.
    pub lost: bool,
}

/// One write of a request, with the request's times.
#[derive(Debug, Clone)]
pub(super) struct Call<'a> {
    pub client: usize,
    /// Its place among its client's writes.
    pub turn: usize,
    pub op: &'a Op,
    pub began: Duration,
    pub ended: Duration,
    pub status: Option<i32>,
}

impl Call<'_> {
    fn precedes(&self, other: &Self) -> bool {
        self.ended < other.began || self.client == other.client && self.turn < other.turn
    }
}

/// The writes that may have run. Both engines apply a batch one operation at a
/// time, let other clients in between, and stop at the first one refused
/// without undoing the rest. The answer does not say which one that was, so
/// every refused batch gives one list per operation. A lost request gives those
/// and one without any of its writes.
pub(super) fn readings<'a>(sent: &[Sent<'a>]) -> Vec<Vec<Call<'a>>> {
    let mut lists: Vec<Vec<Call<'a>>> = vec![Vec::new()];
    for (turn, request) in sent.iter().enumerate() {
        let last = request.ops.len() - 1;
        let partial = request.status.is_some() || request.lost;
        let first = if partial { 0 } else { last };
        let mut longer = Vec::new();
        for list in &lists {
            if request.lost {
                longer.push(list.clone());
            }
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
pub(super) fn explained(start: &State, readings: &[Vec<Call<'_>>], reads: &[Read]) -> Vec<State> {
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
pub(super) enum Seen {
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

/// One point of one read. Neither engine promises that a read of several
/// points sees all of them at one moment, so each point stands alone.
#[derive(Debug, Clone)]
pub(super) struct Read {
    pub reader: usize,
    pub point: Id,
    pub seen: Seen,
    pub metric: Metric,
    pub storage: Storage,
    pub began: Duration,
    pub ended: Duration,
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
pub(super) type Done = u128;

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
        // Reads of a point are in order if one reader sent both, or if one
        // was answered before the other was sent. `reads` are sorted by when
        // they were sent. Reads of two points are not in order: a write
        // changes one point after the other.
        let behind = reads[..i].iter().enumerate().any(|(j, r)| {
            r.point == read.point
                && done & (1 << j) == 0
                && (r.reader == read.reader || r.ended < read.began)
        });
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

pub(super) fn overlap(calls: &[Call<'_>]) -> bool {
    let pair = |a: &Call<'_>, b: &Call<'_>| !a.precedes(b) && !b.precedes(a);
    (1..calls.len()).any(|i| calls[..i].iter().any(|a| pair(a, &calls[i])))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::model::rpc::id;
    use crate::model::state::{
        Change, Input, Mode, Payload, Predicate, Race, Space, Target, Vector,
    };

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

    pub fn upsert(id: u8, tag: &str) -> Op {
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
            lost: false,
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
    fn a_lost_batch_may_have_run_up_to_any_of_its_writes() {
        let delete = Op::Modify {
            target: Target::Id(1),
            change: Change::Delete,
        };
        let ops = [delete, upsert(1, "blue")];
        let done = [upsert(1, "red")];
        let sent = |ops, turn, lost| Sent {
            client: 0,
            ops,
            began: Duration::from_millis(turn),
            ended: Duration::from_millis(turn + 1),
            status: None,
            lost,
        };
        let sent = [sent(&done, 0, false), sent(&ops, 5, true)];
        let run = |reads: &[Read]| explained(&State::default(), &readings(&sent), reads);
        // The answered write is there in any case.
        assert_eq!(tags(&run(&[])), [None, Some("red"), Some("blue")]);
        let gone = read(Seen::Row(None), 7, 8);
        assert_eq!(tags(&run(&[gone])), [None]);
        // What a reader saw before the kill has to survive it.
        let seen = read(Seen::Counted("blue", true), 5, 6);
        assert_eq!(tags(&run(&[seen])), [Some("blue")]);
    }

    fn read(seen: Seen, began: u64, ended: u64) -> Read {
        let [began, ended] = [began, ended].map(Duration::from_millis);
        Read {
            reader: 0,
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
    fn readers_agree_unless_their_reads_overlap() {
        let (red, blue) = (upsert(1, "red"), upsert(1, "blue"));
        let calls = [call(0, &red, 0, 1, None), call(0, &blue, 2, 20, None)];
        let by = |reader, tag, began, ended| Read {
            reader,
            ..read(Seen::Counted(tag, true), began, ended)
        };
        let run = |reads: &[Read]| outcomes(&State::default(), &calls, reads);
        // The second reader still saw the old tag after the first saw the new.
        assert!(run(&[by(0, "blue", 3, 4), by(1, "red", 5, 6)]).is_empty());
        assert_eq!(run(&[by(0, "blue", 3, 7), by(1, "red", 5, 6)]).len(), 1);
        assert!(run(&[by(0, "blue", 3, 7), by(0, "red", 5, 6)]).is_empty());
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
                kill: 0,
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
}
