//! Inputs are materialized before scheduling. Changing a scheduler seed
//! never consumes draws from the workload or fault generators.
use super::{Call, Fault, History, Request, Round};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Seeds {
    pub workload: u64,
    pub fault: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    #[default]
    Normal,
    Model,
    Persistent,
    Saturate,
    Backpressure,
    Rate,
    Allocation,
    BuildFailure,
    Recovery,
    Foreground,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Options {
    pub mode: Mode,
    pub fragment: Option<u64>,
    pub window: u8,
    pub delay_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fail_after: Option<u16>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mode: Mode::Normal,
            fragment: None,
            window: 2,
            delay_ms: 0,
            fail_after: None,
        }
    }
}

impl Round {
    pub(super) fn case(mode: Mode, requests: impl IntoIterator<Item = Request>) -> Self {
        Self {
            shared: false,
            calls: requests.into_iter().map(Call::new).collect(),
            options: Options {
                mode,
                ..Options::default()
            },
            replay: None,
            fingerprints: vec![],
        }
    }

    pub(super) fn valid_options(&self) -> bool {
        let options = self.options;
        if !(1..=2).contains(&options.window) || options.delay_ms > 60_000 {
            return false;
        }
        use Request::{Drop, Limit, Query, Recreate, Scroll, Upsert};
        if options
            .fail_after
            .is_some_and(|n| n > 256 || !matches!(options.mode, Mode::Model | Mode::BuildFailure))
        {
            return false;
        }
        if options.mode != Mode::Rate && options.delay_ms != 0 {
            return false;
        }
        if options.mode == Mode::Normal {
            return self.calls.len() == 1
                || self
                    .calls
                    .iter()
                    .all(|c| !matches!(c.request, Drop | Limit(_) | Recreate));
        }
        if self.shared
            || self
                .calls
                .iter()
                .any(|c| c.stall || c.fault == Fault::Disconnect)
        {
            return false;
        }
        if options.mode == Mode::Persistent {
            return self.calls.len() == 2
                && self
                    .calls
                    .iter()
                    .all(|c| !matches!(c.request, Drop | Limit(_) | Recreate));
        }
        if self.calls.iter().any(|c| c.fault != Fault::None) {
            return false;
        }
        let requests: Vec<_> = self.calls.iter().map(|c| &c.request).collect();
        match options.mode {
            Mode::Normal | Mode::Persistent => unreachable!(),
            Mode::Model => match requests.as_slice() {
                [Request::Model(_)] => true,
                [Request::Model(a), Request::Model(b)] => {
                    options.fail_after.is_none() && a.can_race(b)
                }
                _ => false,
            },
            Mode::Saturate => matches!(requests.as_slice(), [Upsert(_), Upsert(_)]),
            Mode::Backpressure => matches!(requests.as_slice(), [Query, Scroll]),
            Mode::Rate => requests
                .iter()
                .all(|r| matches!(r, Upsert(rows) if rows.len()==1)),
            Mode::Allocation => matches!(requests.as_slice(), [Upsert(rows)] if rows.len() > 1),
            Mode::BuildFailure | Mode::Recovery => matches!(requests.as_slice(), [Query]),
            Mode::Foreground => matches!(
                requests.as_slice(),
                [Upsert(_), Upsert(_), Scroll]
                    | [Scroll, Upsert(_) | Drop]
                    | [Upsert(_), Scroll | Drop]
                    | [Recreate, Scroll]
            ),
        }
    }
}

impl History {
    // Shrinking may remove a drop or a recreate independently. A race
    // can observe either side of that transition within its own round.
    pub(super) fn valid_lifecycle(&self) -> bool {
        let mut present = true;
        for round in self.rounds.iter().skip(1) {
            let recreates = round.calls.iter().any(|c| c.request == Request::Recreate);
            if present == recreates {
                return false;
            }
            present = !round.calls.iter().any(|c| c.request == Request::Drop);
        }
        true
    }

    pub(super) fn generated(seed: u64, workload: Option<u64>, fault: Option<u64>) -> Self {
        let mut h = Self::base(seed);
        let seeds = Seeds {
            workload: workload.unwrap_or(seed ^ 0x827a_56cf_b921_730d),
            fault: fault.unwrap_or(seed ^ 0xf201_ace0_04b5_c471),
        };
        h.version = 3;
        h.seeds = Some(seeds);
        let mut ops = ChaCha8Rng::seed_from_u64(seeds.workload);
        let mut faults = ChaCha8Rng::seed_from_u64(seeds.fault);
        use Request::{Delete, Query, Scroll, Upsert};
        for n in 0..5 {
            let id = ops.random_range(10..=17);
            let value = ops.random_range(30..=100);
            let mut r = Round::case(
                Mode::Persistent,
                [
                    Upsert(vec![(id, value)]),
                    match ops.random_range(0..3) {
                        0 => Delete(id),
                        1 => Query,
                        _ => Scroll,
                    },
                ],
            );
            if n == 0 || faults.random_bool(0.5) {
                r.calls[faults.random_range(0..2)].fault = Fault::Reset;
            }
            h.rounds.push(r);
        }
        h.rounds
            .push(Round::case(Mode::Persistent, [Scroll, Query]));
        // A full submission queue must shed one write. Full completion
        // queues instead wait for the owner and deliver both replies.
        h.rounds.extend([
            Round::case(
                Mode::Saturate,
                [Upsert(vec![(30, 30)]), Upsert(vec![(31, 31)])],
            ),
            Round::case(Mode::Backpressure, [Query, Scroll]),
            Round::case(Mode::Normal, [Request::Limit(true)]),
            Round::case(Mode::Rate, [Upsert(vec![(32, 32)]), Upsert(vec![(33, 33)])]),
        ]);
        for (delay, key) in [(10_000, 34), (60_000, 35)] {
            let mut r = Round::case(Mode::Rate, [Upsert(vec![(key, key as i8)])]);
            r.options.delay_ms = delay;
            h.rounds.push(r);
        }
        h.rounds.extend([
            Round::case(Mode::Normal, [Request::Limit(false)]),
            Round::case(Mode::Normal, [Scroll, Query]),
        ]);
        let retry = Upsert(vec![(36, 36), (37, 37)]);
        h.rounds.extend([
            Round::case(Mode::Allocation, [retry.clone()]),
            Round::case(Mode::Normal, [Scroll]),
            Round::case(Mode::Normal, [retry]),
            Round::case(Mode::Normal, [Scroll]),
            Round::case(Mode::Normal, [Request::Drop]),
            Round::case(Mode::Normal, [Request::Recreate]),
            Round::case(Mode::Normal, [Scroll]),
            Round::case(
                Mode::Normal,
                [Upsert((1..=16).map(|k| (k, -(k as i8))).collect())],
            ),
            Round::case(Mode::BuildFailure, [Query]),
            Round::case(Mode::Recovery, [Query]),
            Round::case(Mode::Normal, [Scroll]),
        ]);
        h.rounds.extend([
            Round::case(Mode::Foreground, [Scroll, Upsert(vec![(1, 44), (2, 45)])]),
            Round::case(Mode::Normal, [Scroll, Query]),
            Round::case(Mode::Foreground, [Upsert(vec![(1, 46)]), Scroll]),
            Round::case(Mode::Normal, [Scroll, Query]),
            Round::case(Mode::Foreground, [Scroll, Request::Drop]),
            Round::case(Mode::Foreground, [Request::Recreate, Scroll]),
            Round::case(Mode::Normal, [Scroll]),
            Round::case(Mode::Foreground, [Upsert(vec![(3, 47)]), Request::Drop]),
            Round::case(Mode::Foreground, [Request::Recreate, Scroll]),
            Round::case(Mode::Normal, [Scroll, Query]),
        ]);
        for other in [5, 6] {
            h.rounds.push(Round::case(
                Mode::Foreground,
                [Upsert(vec![(5, 31)]), Upsert(vec![(other, 44)]), Scroll],
            ));
            h.rounds.push(Round::case(Mode::Normal, [Scroll, Query]));
        }
        super::features::extend(&mut h.rounds, seeds.workload);
        for round in &mut h.rounds {
            round.options.fragment = Some(faults.random());
            if round.shared {
                round.options.window = faults.random_range(1..=2);
            }
        }
        h
    }
}

impl History {
    fn base(seed: u64) -> Self {
        use Request::{Create, Delete, Query, Scroll, TimedQuery, Upsert};
        let initial = (1..=16_i8).map(|k| (k.unsigned_abs(), k)).collect();
        let rounds = [
            vec![Call::new(Create)],
            vec![Call::new(Upsert(initial))],
            // The first query starts the graph. One append then stays
            // below the rebuild threshold and must be drained into it.
            vec![Call::new(Query), Call::new(Scroll)],
            vec![Call::new(Upsert(vec![(17, 17)])), Call::new(Query)],
            vec![Call::new(Query), Call::new(Upsert(vec![(17, 18)]))],
            vec![Call::new(Scroll), Call::new(Query)],
            vec![
                Call {
                    fault: Fault::Reset,
                    ..Call::new(Upsert(vec![(1, 24)]))
                },
                Call::new(Delete(1)),
            ],
            vec![Call::new(Scroll), Call::new(Query)],
            vec![
                Call {
                    fault: Fault::Disconnect,
                    ..Call::new(Delete(2))
                },
                Call::new(Upsert(vec![(2, 25)])),
            ],
            // Force a rebuild and race a fresh overwrite against publication.
            vec![Call::new(Upsert(vec![(4, 22), (5, 23)]))],
            vec![Call::new(Query), Call::new(Upsert(vec![(3, 26)]))],
            vec![
                Call {
                    stall: true,
                    ..Call::new(Scroll)
                },
                Call::new(Query),
            ],
            // Run a solo deadline boundary, then let an untimed peer
            // compete for the same virtual clock and workers.
            vec![Call::new(TimedQuery)],
            vec![Call::new(TimedQuery), Call::new(Query)],
            // Both writes complete. Neither peer receives the full reply.
            // Reuse both connection slots and observe the committed rows.
            vec![
                Call {
                    fault: Fault::Reset,
                    stall: true,
                    request: Upsert(vec![(6, 27)]),
                },
                Call {
                    fault: Fault::Disconnect,
                    stall: true,
                    request: Delete(7),
                },
            ],
            vec![Call::new(Scroll), Call::new(Query)],
        ]
        .into_iter()
        .map(|calls| Round {
            shared: false,
            options: Options::default(),
            fingerprints: vec![],
            calls,
            replay: None,
        })
        .chain([
            Round::multiplex([Scroll, Query], None),
            Round::multiplex([Upsert(vec![(8, 28)]), Scroll], Some(0)),
            Round::multiplex([Query, Delete(9)], Some(1)),
            Round::multiplex([Query, Scroll], None),
        ])
        .collect();
        Self {
            version: 1,
            deviations: 0,
            exploring: false,
            branches: vec![],
            seed,
            seeds: None,
            rounds,
        }
    }
}

#[derive(Default)]
pub(super) struct Rate {
    enabled: bool,
    next: Option<u64>,
}

impl Rate {
    // At one write per minute the bucket holds exactly one token.
    pub fn denied(
        &mut self,
        request: &Request,
        now: u64,
        coverage: &mut super::audit::Coverage,
    ) -> bool {
        match request {
            Request::Limit(enabled) => self.enabled = *enabled,
            Request::Drop | Request::Recreate => *self = Self::default(),
            Request::Upsert(rows) if self.enabled => {
                if rows.len() > 1 || self.next.is_some_and(|t| t > now) {
                    coverage.rate_denied += 1;
                    return true;
                }
                if self.next.is_some() {
                    coverage.rate_refilled += 1;
                }
                self.next = Some(now + 60_000);
            }
            Request::Create
            | Request::Upsert(_)
            | Request::Delete(_)
            | Request::Scroll
            | Request::Query
            | Request::Model(_)
            | Request::TimedQuery => {}
        }
        false
    }
}

pub(super) fn exhausted(reply: &super::Reply, cause: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        reply.status == 8 && reply.delivered && reply.body.is_empty(),
        "expected RESOURCE_EXHAUSTED for {cause}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dss::audit::Coverage;

    #[test]
    fn workload_and_fault_streams_are_independent_of_schedule_and_each_other() {
        let baseline = History::generated(1, Some(99), Some(42));
        let schedule = History::generated(2, Some(99), Some(42));
        let workload = History::generated(1, Some(100), Some(42));
        let faults = History::generated(1, Some(99), Some(43));
        assert_eq!(baseline.rounds, schedule.rounds);
        assert_ne!(baseline.rounds, workload.rounds);
        assert_ne!(baseline.rounds, faults.rounds);
        // A different workload may generate more pages and a different
        // number of observers. Fragment and fault draws still agree for
        // corresponding rounds and peers.
        for (a, b) in baseline.rounds.iter().zip(workload.rounds) {
            assert_eq!(a.options, b.options);
            for (x, y) in a.calls.iter().zip(b.calls) {
                assert_eq!(x.fault, y.fault);
            }
        }
        assert_eq!(baseline.rounds.len(), faults.rounds.len());
        for (a, b) in baseline.rounds.iter().zip(faults.rounds) {
            assert_eq!(a.calls.len(), b.calls.len());
            for (x, y) in a.calls.iter().zip(b.calls) {
                assert_eq!(x.request, y.request);
            }
        }
    }

    #[test]
    fn reduction_must_preserve_collection_lifetimes() {
        let history = History::new(1);
        for (i, round) in history.rounds.iter().enumerate() {
            if round
                .calls
                .iter()
                .any(|c| matches!(c.request, Request::Drop | Request::Recreate))
            {
                let mut candidate = history.clone();
                candidate.rounds.truncate(i + 1);
                assert!(candidate.valid());
                let mut candidate = history.clone();
                candidate.rounds.remove(i);
                assert!(!candidate.valid());
            }
        }
    }

    #[test]
    fn one_write_per_minute_refills_from_the_last_admission() {
        let mut rate = Rate::default();
        let mut coverage = Coverage::default();
        let request = Request::Upsert(vec![(1, 1)]);
        assert!(!rate.denied(&Request::Limit(true), 0, &mut coverage));
        assert!(!rate.denied(&request, 1, &mut coverage));
        assert!(rate.denied(&request, 60_000, &mut coverage));
        assert!(!rate.denied(&request, 60_001, &mut coverage));
        assert!(rate.denied(&request, 60_001, &mut coverage));
        assert!(!rate.denied(&Request::Limit(false), 60_001, &mut coverage));
        assert!(!rate.denied(&request, 60_001, &mut coverage));
    }
}
