//! Generate histories of races.
use crate::model::fields::{Field, IndexKind};
use crate::model::generate::{self, Generator};
use crate::model::generate_fields;
use crate::model::state::{
    Change, Mode, Offer, Op, Payload, Predicate, Race, Row, Space, State, Target,
};
use crate::model::trace::Trace;
use rand::RngExt;

const RACES: u32 = 32;
/// Requests each client sends: enough that they still collide when one client
/// starts late.
const REQUESTS: usize = 5;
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
        6 => {
            let space = space(g, state);
            g.drop_vector(space)
        }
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
        kill: 0,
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
        kill: 0,
    }
}

/// A history of races, on the profile the seed gives any other history. An
/// optimizer or an index build is often still running when a race starts.
pub(in crate::model) fn trace(seed: u64, portable: bool) -> Trace {
    let mut trace = generate::profile(seed);
    let mut g = Generator::of(&trace, seed ^ 0x9ACE);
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
    let text = Op::FieldIndex {
        field: Field::Text,
        kind: Some(IndexKind::Ranked),
    };
    push(text, &mut state, ops);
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
                storage: state.storage.requantized(trace.metric),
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
            // Early, late, with batches and without. A restart takes a second.
            kill: match i {
                3 => 1,
                8 => 2,
                19 => 4,
                24 => 3,
                _ => 0,
            },
            ..race(&mut g, &state)
        };
        push(Op::Race(race), &mut state, ops);
    }
    trace.capacity = trace.capacity.max(trace.write_rows());
    trace
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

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
    fn every_history_kills_the_server_in_a_few_races() {
        for seed in 0..7 {
            let mut killed = Vec::new();
            for op in trace(seed, true).ops {
                let Op::Race(race) = op else { continue };
                if race.kill > 0 {
                    killed.push((race.kill, race.batch > 0));
                }
                // Someone still has a request to send, or the kill cuts nothing off.
                let writes: usize = race.clients.iter().map(Vec::len).sum();
                assert!(race.kill * race.batch.max(1) < writes, "seed {seed}");
            }
            assert_eq!(killed, [(1, true), (2, false), (4, true), (3, false)]);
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
