//! The virtual clock stops at the public RPC boundary. Compile all randomness
//! into ordinary replayable events before either target starts.
use super::Trace;
use super::state::{
    Change, Client, Delivery, Dispatch, Input, Layout, Metric, Mode, Op, Payload, Predicate, Row,
    Search, Space, Storage, Target, Vector,
};
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;

// A failing prefix may end before a timeout. Gaps in request numbers are
// legal after reduction, but removing the cause of a retry is never legal.
#[derive(Default)]
pub struct Timeline<'a> {
    tick: u32,
    last: BTreeMap<Client, &'a Dispatch>,
}

impl<'a> Timeline<'a> {
    pub fn accept(&mut self, event: &'a Dispatch) -> bool {
        if event.tick < self.tick {
            return false;
        }
        self.tick = event.tick;
        match self.last.insert(event.client, event) {
            Some(prev) if matches!(prev.delivery, Delivery::DropRequest | Delivery::LoseReply) => {
                event.delivery == Delivery::Retry
                    && event.tick > prev.tick
                    && event.request == prev.request
                    && event.action == prev.action
            }
            prev => {
                event.delivery != Delivery::Retry
                    && prev.is_none_or(|p| event.request > p.request && event.tick > p.tick)
            }
        }
    }
}

fn write(mode: Mode, id: u8, tag: &str, value: i8) -> Op {
    Op::Write {
        mode,
        rows: vec![Row {
            id,
            vectors: [(Space::Main, Vector::Dense([value, 1, 0]))].into(),
            payload: Payload {
                tag: Some(tag.into()),
                rank: Some(value.into()),
                ..Default::default()
            },
        }],
    }
}

// Use separate streams so changing the fault policy does not move the
// random draws for network latency or the ordering of simultaneous events.
fn schedule(seed: u64, scripts: [(Client, [Op; 4]); 2]) -> impl Iterator<Item = Op> {
    let mut fault_rng = ChaCha8Rng::seed_from_u64(seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(1);
    let mut queue = Vec::new();
    for (client, script) in scripts {
        let mut faults = [
            Delivery::Deliver,
            Delivery::Deliver,
            Delivery::DropRequest,
            Delivery::LoseReply,
        ];
        faults.shuffle(&mut fault_rng);
        let mut tick = 0;
        let requests = faults.into_iter().zip(script);
        for (request, (delivery, action)) in (1..).zip(requests) {
            tick += rng.random_range(1..=3);
            let tie = rng.random::<u32>();
            let timeout = rng.random_range(2..=5);
            let retry_tie = rng.random::<u32>();
            let mut event = Dispatch {
                tick,
                client,
                request,
                delivery,
                action: Box::new(action),
            };
            if delivery != Delivery::Deliver {
                queue.push((tie, event.clone()));
                tick += timeout;
                event.tick = tick;
                event.delivery = Delivery::Retry;
                queue.push((retry_tie, event));
            } else {
                queue.push((tie, event));
            }
        }
    }
    queue.sort_by_key(|(tie, event)| (event.tick, *tie));
    queue.into_iter().map(|(_, event)| Op::Dispatch(event))
}

pub fn trace(seed: u64) -> Trace {
    let red = Predicate::Tag("red".into());
    let left = [
        write(Mode::Insert, 1, "red", 1),
        write(Mode::UpdateIf(red.clone()), 1, "blue", 2),
        write(Mode::Insert, 2, "red", 3),
        write(Mode::Insert, 1, "red", 4),
    ];
    let right = [
        write(Mode::Update, 1, "blue", 5),
        write(Mode::Upsert, 1, "red", 6),
        Op::Modify {
            target: Target::Filter(red.clone()),
            change: Change::Delete,
        },
        write(Mode::Insert, 2, "blue", 7),
    ];
    let mut ops = vec![Op::Index { enabled: true }];
    ops.extend(schedule(
        seed,
        [(Client::Left, left), (Client::Right, right)],
    ));
    ops.push(Op::Rebuild {
        probes: vec![
            Op::Select {
                filter: red,
                page: 1,
            },
            Op::Search(Search {
                space: Space::Main,
                query: Input::Vector(Vector::Dense([1, 0, 0])),
                filter: None,
                limit: 2,
                offset: 0,
                threshold: None,
                with_data: true,
            }),
        ],
    });
    Trace {
        version: 1,
        seed,
        metric: Metric::Dot,
        layout: Layout::Dense,
        storage: Storage::Float32,
        capacity: 16,
        ops,
    }
}
