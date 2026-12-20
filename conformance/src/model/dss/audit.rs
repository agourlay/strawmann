//! Reconstruct handler and completion order independently from byte delivery
//! and FIFO queues. A worker remains occupied until it publishes its result.
use super::{Fault, Round};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::VecDeque;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Event {
    Receive(usize),
    Flush(usize),
    Credit(usize),
    Cancel(usize),
    Work(Work),
    Build {},
    DrainTail {},
    ResumeIndex(Point),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Work {
    Dequeue(usize),
    Execute(usize),
    Publish(usize),
    Drain {},
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Point {
    GraphPublish,
    DrainLink,
    DrainPublish,
}

#[derive(Default)]
enum Worker {
    #[default]
    Idle,
    Running(usize),
    Finished(usize),
}

#[derive(Default, Debug)]
pub(super) struct Coverage {
    during_build: usize,
    during_link: usize,
    during_drain_publish: usize,
    resets: usize,
    disconnects: usize,
    window_updates: usize,
    reversed_execution: usize,
}

impl Coverage {
    pub fn audit(&mut self, round: &Round) -> Result<Vec<usize>> {
        let steps = round.replay.as_ref().context("missing steps")?;
        let events: Vec<Event> = steps
            .iter()
            .cloned()
            .map(serde_json::from_value)
            .collect::<Result<_, _>>()?;
        let calls = &round.calls;
        let mut last_input = vec![None; calls.len()];
        for (i, event) in events.iter().enumerate() {
            if let Event::Receive(slot) = event {
                *last_input.get_mut(*slot).context("invalid peer")? = Some(i);
            }
        }

        let mut workers = [Worker::Idle, Worker::Idle];
        let mut requests = VecDeque::new();
        let mut completions = VecDeque::new();
        let mut executed = vec![];
        let mut drained = vec![false; calls.len()];
        let mut controlled = vec![false; calls.len()];
        let mut checkpoint = None;
        let mut start = 0;
        for (i, event) in events.into_iter().enumerate() {
            match event {
                Event::Receive(slot) => {
                    if last_input[slot] == Some(i) {
                        requests.push_back(slot);
                    }
                }
                Event::Flush(slot) => ensure!(slot < calls.len(), "invalid flush peer"),
                Event::Work(Work::Dequeue(id)) => {
                    let worker = workers.get_mut(id).context("invalid worker")?;
                    ensure!(matches!(worker, Worker::Idle), "occupied worker");
                    *worker =
                        Worker::Running(requests.pop_front().context("dequeue before input")?);
                }
                Event::Work(Work::Execute(id)) => {
                    let worker = workers.get_mut(id).context("invalid worker")?;
                    let Worker::Running(slot) = *worker else {
                        anyhow::bail!("execute without dequeue")
                    };
                    executed.push(slot);
                    *worker = Worker::Finished(slot);
                }
                Event::Work(Work::Publish(id)) => {
                    let worker = workers.get_mut(id).context("invalid worker")?;
                    let Worker::Finished(slot) = *worker else {
                        anyhow::bail!("publish without execution")
                    };
                    completions.push_back(slot);
                    *worker = Worker::Idle;
                }
                Event::Work(Work::Drain {}) => {
                    let slot = completions
                        .pop_front()
                        .context("drain before publication")?;
                    ensure!(
                        calls[slot].fault == Fault::None || controlled[slot],
                        "drain before cancellation"
                    );
                    drained[slot] = true;
                }
                Event::Cancel(slot) => {
                    let call = calls.get(slot).context("invalid cancellation peer")?;
                    ensure!(
                        last_input[slot].is_some_and(|end| end < i) && !controlled[slot],
                        "mistimed cancellation"
                    );
                    match call.fault {
                        Fault::Reset => self.resets += 1,
                        Fault::Disconnect => self.disconnects += 1,
                        Fault::None => anyhow::bail!("unexpected cancellation"),
                    }
                    controlled[slot] = true;
                }
                Event::Credit(slot) => {
                    let call = calls.get(slot).context("invalid window peer")?;
                    ensure!(
                        call.stall && drained[slot] && !controlled[slot],
                        "unexpected window update"
                    );
                    controlled[slot] = true;
                    self.window_updates += 1;
                }
                Event::Build {} | Event::DrainTail {} => {
                    checkpoint = Some(if matches!(event, Event::Build {}) {
                        Point::GraphPublish
                    } else {
                        Point::DrainLink
                    });
                    start = executed.len();
                }
                Event::ResumeIndex(point) => {
                    ensure!(
                        checkpoint.take() == Some(point),
                        "unexpected index checkpoint"
                    );
                    let n = executed.len() - start;
                    match point {
                        Point::GraphPublish => self.during_build += n,
                        Point::DrainLink => {
                            self.during_link += n;
                            checkpoint = Some(Point::DrainPublish);
                        }
                        Point::DrainPublish => self.during_drain_publish += n,
                    }
                    start = executed.len();
                }
            }
        }
        ensure!(drained.iter().all(|d| *d), "missing completion");
        ensure!(
            calls
                .iter()
                .enumerate()
                .all(|(i, c)| !c.stall || controlled[i]),
            "missing window update"
        );
        if let [a, b] = executed.as_slice()
            && last_input[*a] > last_input[*b]
        {
            self.reversed_execution += 1;
        }
        Ok(executed)
    }

    pub fn complete(&self) -> bool {
        [
            self.during_build,
            self.during_link,
            self.during_drain_publish,
            self.resets,
            self.disconnects,
            self.window_updates,
            self.reversed_execution,
        ]
        .into_iter()
        .all(|n| n > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::super::History;
    use super::*;
    use serde_json::json;

    #[test]
    fn arrival_order_and_handler_order_can_differ() {
        let mut round = History::new(0).rounds.remove(2);
        let steps = vec![
            json!({"receive":1}),
            json!({"receive":0}),
            json!({"receive":1}),
            json!({"work":{"dequeue":0}}),
            json!({"work":{"dequeue":1}}),
            json!({"work":{"execute":1}}),
            json!({"work":{"execute":0}}),
            json!({"work":{"publish":0}}),
            json!({"work":{"publish":1}}),
            json!({"work":{"drain":{}}}),
            json!({"work":{"drain":{}}}),
        ];
        round.replay = Some(steps.clone());
        let mut coverage = Coverage::default();
        assert_eq!(coverage.audit(&round).unwrap(), [1, 0]);
        assert_eq!(coverage.reversed_execution, 1);
        for i in 3..steps.len() {
            let mut short = steps.clone();
            short.remove(i);
            round.replay = Some(short);
            assert!(coverage.audit(&round).is_err());
        }
        round.calls[1].stall = true;
        let mut steps = steps;
        steps.insert(10, json!({"credit":1}));
        round.replay = Some(steps.clone());
        assert!(coverage.audit(&round).is_err());
        steps.swap(10, 11);
        round.replay = Some(steps);
        coverage.audit(&round).unwrap();
    }
}
