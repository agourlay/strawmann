//! Reconstruct handler and completion order independently from byte delivery
//! and FIFO queues. A worker remains occupied until it publishes its result.
mod flow;
use super::{Call, Fault, Mode, Reply, Request, Round};
use anyhow::{Context, Result, ensure};
pub(super) use flow::Transfer;
use serde::Deserialize;
use std::collections::VecDeque;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Event {
    Receive(usize),
    Flush(usize),
    Credit(usize),
    ConnectionCredit {},
    ResumeStream(usize),
    AdvanceMs(u16),
    Cancel(usize),
    Work(Work),
    InsertNode { lane: usize, node: usize },
    Build {},
    DrainTail {},
    ResumeIndex(Point),
    ResumeRpc { worker: usize, point: RpcPoint },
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

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum RpcPoint {
    ReadAcquired,
    ReadEncoded,
    WriteAcquired,
    WriteCommitted,
}

#[derive(Default)]
enum Worker {
    #[default]
    Idle,
    Running(usize),
    Finished(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Delivery {
    Waiting,
    Cancelled,
    Blocked,
    Competing,
    Partial,
    Flushed,
    Complete,
}

impl Delivery {
    fn drain(self, call: &Call) -> Result<Self> {
        match self {
            Self::Cancelled => Ok(Self::Complete),
            Self::Waiting if call.stall => Ok(Self::Blocked),
            Self::Waiting if call.fault == Fault::None => Ok(Self::Complete),
            Self::Waiting
            | Self::Blocked
            | Self::Competing
            | Self::Partial
            | Self::Flushed
            | Self::Complete => {
                anyhow::bail!("unexpected completion drain")
            }
        }
    }

    fn cancel(self, call: &Call) -> Result<Self> {
        ensure!(call.fault != Fault::None, "unexpected cancellation");
        match (self, call.stall) {
            (Self::Waiting, false) => Ok(Self::Cancelled),
            (Self::Flushed, true) => Ok(Self::Complete),
            _ => anyhow::bail!("mistimed cancellation"),
        }
    }

    fn credit(self, call: &Call, shared: bool) -> Result<Self> {
        ensure!(self == Self::Blocked, "unexpected window update");
        Ok(if shared {
            Self::Competing
        } else if call.fault == Fault::None {
            Self::Complete
        } else {
            Self::Partial
        })
    }
}

#[derive(Default)]
struct Clock {
    now_ms: u32,
    advanced: bool,
}

impl Clock {
    fn advance(
        &mut self,
        delta: u16,
        workers: &[Worker],
        calls: &[Call],
        arrived: &[u32],
    ) -> Result<()> {
        let timed = calls
            .iter()
            .position(|c| c.request == Request::TimedQuery)
            .context("no timed query")?;
        ensure!(
            workers
                .iter()
                .any(|w| matches!(w, Worker::Running(slot) if *slot == timed)),
            "time jump without a waiting timed query"
        );
        self.now_ms += u32::from(delta);
        ensure!(
            !self.advanced
                && delta > 0
                && (999..=1001).contains(&(self.now_ms + 1 - arrived[timed])),
            "invalid deadline jump"
        );
        self.advanced = true;
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Execution {
    pub slot: usize,
    pub elapsed_ms: u32,
    pub at_ms: u32,
    pub end_ms: u32,
    pub acquired_ms: Option<u32>,
}

impl Execution {
    fn resume(&mut self, request: &Request, point: RpcPoint, now: u32) -> Result<()> {
        match (point, request) {
            (RpcPoint::ReadAcquired, Request::Scroll)
            | (RpcPoint::WriteAcquired, Request::Upsert(_)) => {
                ensure!(self.acquired_ms.is_none(), "duplicate acquisition");
                self.acquired_ms = Some(now);
            }
            (RpcPoint::ReadEncoded, Request::Scroll)
            | (RpcPoint::WriteCommitted, Request::Upsert(_)) => {
                ensure!(
                    self.acquired_ms == Some(self.end_ms),
                    "missing acquisition or duplicate completion"
                );
            }
            _ => anyhow::bail!("wrong handler checkpoint"),
        }
        self.elapsed_ms += now - self.end_ms;
        self.end_ms = now;
        Ok(())
    }

    fn validate_interval(&self, nested: bool, call: &Call, reply: &Reply) -> Result<()> {
        // Only a successful outer handler suspends. A nested call finishes
        // synchronously, including when a drop made its collection absent.
        let expected = !nested
            && reply.status == 0
            && matches!(call.request, Request::Scroll | Request::Upsert(_));
        ensure!(
            expected == self.acquired_ms.is_some(),
            "missing or unexpected handler acquisition"
        );
        if let Some(acquired) = self.acquired_ms {
            ensure!(
                self.at_ms < acquired && acquired < self.end_ms,
                "incomplete handler checkpoints"
            );
        }
        Ok(())
    }
}

#[derive(Default, Debug)]
pub(super) struct Coverage {
    pub requests: u64,
    pub schedules: u64,
    pub events: u64,
    pub semantic: super::features::Semantics,
    pub sweep_faults: usize,
    pub subjobs: usize,
    pub triple: usize,
    pub model_read_first: usize,
    pub model_write_first: usize,
    builders: [usize; 2],
    pub overlap: usize,
    pub reversed_linearization: usize,
    pub drop_overlap: usize,
    read_pauses: usize,
    write_pauses: usize,
    shed: usize,
    backpressure: usize,
    pub rate_denied: usize,
    pub rate_refilled: usize,
    during_build: usize,
    during_link: usize,
    during_drain_publish: usize,
    resets: usize,
    disconnects: usize,
    window_updates: usize,
    prefix_resets: usize,
    body_disconnects: usize,
    reversed_execution: usize,
    just_before_deadline: usize,
    at_deadline: usize,
    after_deadline: usize,
    first_credit: [usize; 2],
    first_reply: [usize; 2],
    sibling_before_reset: usize,
    sibling_after_reset: usize,
}

/// The background build or tail drain, between its checkpoints.
#[derive(Default)]
struct IndexWork {
    /// Where the current job waits, if one does.
    checkpoint: Option<Point>,
    inserted: std::collections::BTreeSet<usize>,
    /// Requests executed when the job last moved.
    since: usize,
    may_abort: bool,
}

impl IndexWork {
    /// A build or drain may find no work. Once insertion or linking
    /// starts, only an injected build failure can skip publication.
    fn finish(&mut self) -> Result<()> {
        ensure!(
            self.checkpoint != Some(Point::DrainPublish),
            "unfinished tail drain"
        );
        if self.checkpoint == Some(Point::GraphPublish) && !self.inserted.is_empty() {
            ensure!(self.may_abort, "unfinished parallel build");
            self.may_abort = false;
        }
        Ok(())
    }

    fn begin(&mut self, first: Point, executed: usize) -> Result<()> {
        self.finish()?;
        self.inserted.clear();
        self.checkpoint = Some(first);
        self.since = executed;
        Ok(())
    }

    fn insert(&mut self, lane: usize, node: usize) -> Result<()> {
        ensure!(
            lane < 2
                && node < 64
                && self.checkpoint == Some(Point::GraphPublish)
                && self.inserted.insert(node),
            "invalid parallel insertion"
        );
        Ok(())
    }

    /// Passes a checkpoint, and returns how many requests ran before it.
    fn resume(&mut self, point: Point, executed: usize) -> Result<usize> {
        ensure!(
            self.checkpoint.take() == Some(point),
            "unexpected index checkpoint"
        );
        if point == Point::DrainLink {
            self.checkpoint = Some(Point::DrainPublish);
        }
        let ran = executed - self.since;
        self.since = executed;
        Ok(ran)
    }
}

impl Coverage {
    pub fn audit(
        &mut self,
        round: &Round,
        data: &[Transfer],
        replies: &[Reply],
        injected: bool,
    ) -> Result<Vec<Execution>> {
        let steps = round.replay.as_ref().context("missing steps")?;
        self.requests += round.calls.len() as u64;
        self.events += steps.len() as u64;
        let events: Vec<Event> = steps
            .iter()
            .cloned()
            .map(serde_json::from_value)
            .collect::<Result<_, _>>()?;
        if round.shared {
            flow::check(self, &events, data, replies, round.options.window)?;
        } else {
            ensure!(data.is_empty(), "unexpected shared connection trace");
        }
        let calls = &round.calls;
        let mut last_input = vec![None; calls.len()];
        for (i, event) in events.iter().enumerate() {
            if let Event::Receive(slot) = event {
                *last_input.get_mut(*slot).context("invalid peer")? = Some(i);
            }
        }

        let mut workers: Vec<_> = (0..calls.len().max(2)).map(|_| Worker::Idle).collect();
        let mut requests = VecDeque::new();
        let mut completions = VecDeque::new();
        let mut executed: Vec<Execution> = vec![];
        // A detached batch queues one sub-request for each query after
        // slot zero. Its last finisher publishes the parent directly.
        let mut jobs = if let Request::Model(p) = &calls[0].request {
            p.fanout()
        } else {
            0
        };
        let mut delivery = vec![Delivery::Waiting; calls.len()];
        let mut clock = Clock::default();
        let mut arrived = vec![0; calls.len()];
        let mut index = IndexWork {
            may_abort: injected && round.options.mode == Mode::BuildFailure,
            ..Default::default()
        };
        for (i, event) in events.into_iter().enumerate() {
            clock.now_ms += 1;
            match event {
                Event::AdvanceMs(delta) => clock.advance(delta, &workers, calls, &arrived)?,
                Event::Receive(slot) => {
                    ensure!(
                        !round.shared || slot == 0 || arrived[0] != 0,
                        "interleaved request frame"
                    );
                    if last_input[slot] == Some(i) {
                        if round.options.mode == Mode::Saturate && !requests.is_empty() {
                            let reply = replies.get(slot).context("missing shed reply")?;
                            ensure!(
                                reply.status == 8 && reply.delivered && reply.body.is_empty(),
                                "expected queue exhaustion"
                            );
                            delivery[slot] = Delivery::Complete;
                            self.shed += 1;
                            continue;
                        }
                        arrived[slot] = clock.now_ms;
                        requests.push_back(slot);
                    }
                }
                Event::Flush(slot) => {
                    ensure!(
                        slot < calls.len() && (!round.shared || slot == 0),
                        "invalid flush peer"
                    );
                    for (i, state) in delivery.iter_mut().enumerate() {
                        if (round.shared || i == slot) && *state == Delivery::Partial {
                            *state = Delivery::Flushed;
                        }
                    }
                }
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
                    let elapsed_ms = clock.now_ms - arrived[slot];
                    if calls[slot].request == Request::TimedQuery {
                        match elapsed_ms {
                            999 => self.just_before_deadline += 1,
                            1000 => self.at_deadline += 1,
                            1001 => self.after_deadline += 1,
                            _ => {}
                        }
                    }
                    if jobs > 0 {
                        *worker = Worker::Idle;
                        if let Some(parent) = executed.first_mut() {
                            self.subjobs += 1;
                            jobs -= 1;
                            if jobs == 0 {
                                parent.end_ms = clock.now_ms;
                                parent.elapsed_ms = elapsed_ms;
                                completions.push_back(slot);
                            }
                            continue;
                        }
                        requests.extend(std::iter::repeat_n(slot, jobs));
                    } else {
                        *worker = Worker::Finished(slot);
                    }
                    executed.push(Execution {
                        slot,
                        elapsed_ms,
                        at_ms: clock.now_ms,
                        end_ms: clock.now_ms,
                        acquired_ms: None,
                    });
                }
                Event::ResumeRpc { worker, point } => {
                    ensure!(
                        round.options.mode == Mode::Foreground,
                        "unexpected handler pause"
                    );
                    let Some(Worker::Finished(slot)) = workers.get(worker) else {
                        anyhow::bail!("resumed inactive handler");
                    };
                    let op = executed
                        .iter_mut()
                        .find(|e| e.slot == *slot)
                        .context("unknown handler")?;
                    op.resume(&calls[*slot].request, point, clock.now_ms)?;
                }
                Event::Work(Work::Publish(id)) => {
                    let worker = workers.get_mut(id).context("invalid worker")?;
                    let Worker::Finished(slot) = *worker else {
                        anyhow::bail!("publish without execution")
                    };
                    if round.options.mode == Mode::Backpressure {
                        ensure!(completions.is_empty(), "completion capacity exceeded");
                    }
                    completions.push_back(slot);
                    *worker = Worker::Idle;
                }
                Event::Work(Work::Drain {}) => {
                    if round.options.mode == Mode::Backpressure {
                        ensure!(executed.len() == 2, "premature completion drain");
                        if workers.iter().any(|w| matches!(w, Worker::Finished(_))) {
                            self.backpressure += 1;
                        }
                    }
                    let slot = completions
                        .pop_front()
                        .context("drain before publication")?;
                    delivery[slot] = delivery[slot].drain(&calls[slot])?;
                }
                Event::Cancel(slot) => {
                    let call = calls.get(slot).context("invalid cancellation peer")?;
                    ensure!(arrived[slot] > 0, "cancellation before input");
                    delivery[slot] = delivery[slot].cancel(call)?;
                }
                Event::Credit(slot) => {
                    let call = calls.get(slot).context("invalid window peer")?;
                    delivery[slot] = delivery[slot].credit(call, round.shared)?;
                }
                Event::ConnectionCredit {} => {
                    ensure!(
                        round.shared && delivery.as_slice() == [Delivery::Competing; 2],
                        "connection credit before contention"
                    );
                    delivery.fill(Delivery::Partial);
                }
                Event::ResumeStream(slot) => {
                    let call = calls.get(slot).context("invalid resume peer")?;
                    ensure!(
                        round.shared
                            && calls.len() == 2
                            && call.fault == Fault::None
                            && delivery[slot] == Delivery::Flushed,
                        "unexpected stream resume"
                    );
                    delivery[slot] = Delivery::Complete;
                }
                Event::InsertNode { lane, node } => {
                    index.insert(lane, node)?;
                    self.builders[lane] += 1;
                }
                Event::Build {} => index.begin(Point::GraphPublish, executed.len())?,
                Event::DrainTail {} => index.begin(Point::DrainLink, executed.len())?,
                Event::ResumeIndex(point) => {
                    let n = index.resume(point, executed.len())?;
                    match point {
                        Point::GraphPublish => self.during_build += n,
                        Point::DrainLink => self.during_link += n,
                        Point::DrainPublish => self.during_drain_publish += n,
                    }
                }
            }
        }
        index.finish()?;
        ensure!(
            jobs == 0
                && requests.is_empty()
                && completions.is_empty()
                && workers.iter().all(|w| matches!(w, Worker::Idle))
                && delivery.iter().all(|state| *state == Delivery::Complete),
            "incomplete stream lifecycle"
        );
        if round.options.mode == Mode::Foreground {
            for (i, op) in executed.iter().enumerate() {
                let nested = calls.len() == 2 && i > 0 && op.at_ms < executed[0].end_ms;
                op.validate_interval(
                    nested,
                    &calls[op.slot],
                    replies.get(op.slot).context("missing reply")?,
                )?;
                if op.acquired_ms.is_some() {
                    if calls[op.slot].request == Request::Scroll {
                        self.read_pauses += 1;
                    } else {
                        self.write_pauses += 1;
                    }
                }
            }
        }
        if round.options.mode == Mode::Saturate {
            ensure!(executed.len() == 1, "did not saturate submission queue");
        }
        if !round.shared {
            for call in calls {
                match (call.stall, call.fault) {
                    (false, Fault::None) => {}
                    (false, Fault::Reset) => self.resets += 1,
                    (false, Fault::Disconnect) => self.disconnects += 1,
                    (true, Fault::None) => self.window_updates += 1,
                    (true, Fault::Reset) => self.prefix_resets += 1,
                    (true, Fault::Disconnect) => self.body_disconnects += 1,
                }
            }
        }
        if round.options.mode == Mode::Model && calls.len() == 2 {
            ensure!(executed.len() == 2, "missing concurrent model call");
            if executed[0].slot == 0 {
                self.model_write_first += 1;
            } else {
                self.model_read_first += 1;
            }
        }
        if let [a, b] = executed.as_slice()
            && arrived[a.slot] > arrived[b.slot]
        {
            self.reversed_execution += 1;
        }
        Ok(executed)
    }

    pub fn complete(&self) -> bool {
        self.semantic.covered()
            && [
                self.triple,
                self.model_read_first,
                self.model_write_first,
                self.builders[0],
                self.builders[1],
                self.subjobs,
                self.read_pauses,
                self.write_pauses,
                self.overlap,
                self.drop_overlap,
                self.reversed_linearization,
                self.shed,
                self.backpressure,
                self.rate_denied,
                self.rate_refilled,
                self.during_build,
                self.during_link,
                self.during_drain_publish,
                self.resets,
                self.disconnects,
                self.window_updates,
                self.prefix_resets,
                self.body_disconnects,
                self.reversed_execution,
                self.just_before_deadline,
                self.at_deadline,
                self.after_deadline,
                self.first_credit[0],
                self.first_credit[1],
                self.first_reply[0],
                self.first_reply[1],
                self.sibling_before_reset,
                self.sibling_after_reset,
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
    fn only_a_complete_ordered_checkpoint_pair_can_extend_a_handler() {
        let mut op = Execution {
            slot: 0,
            at_ms: 3,
            elapsed_ms: 2,
            end_ms: 3,
            acquired_ms: None,
        };
        let call = Call::new(Request::Scroll);
        let reply = Reply {
            delivered: true,
            status: 0,
            body: vec![],
        };
        assert!(op.resume(&call.request, RpcPoint::ReadEncoded, 4).is_err());
        op.resume(&call.request, RpcPoint::ReadAcquired, 4).unwrap();
        assert!(op.validate_interval(false, &call, &reply).is_err());
        assert!(op.resume(&call.request, RpcPoint::ReadAcquired, 5).is_err());
        op.resume(&call.request, RpcPoint::ReadEncoded, 6).unwrap();
        op.validate_interval(false, &call, &reply).unwrap();
        assert_eq!(op.elapsed_ms, 5);
        assert!(op.validate_interval(true, &call, &reply).is_err());
        assert!(op.resume(&call.request, RpcPoint::ReadEncoded, 7).is_err());
    }

    #[test]
    fn cancellation_of_a_parked_response_requires_a_partial_flush() {
        let mut round = Round {
            shared: false,
            fingerprints: vec![],
            options: Default::default(),
            calls: vec![Call {
                request: Request::Scroll,
                stall: true,
                fault: Fault::Reset,
            }],
            replay: None,
        };
        let steps = vec![
            json!({"receive":0}),
            json!({"work":{"dequeue":0}}),
            json!({"work":{"execute":0}}),
            json!({"work":{"publish":0}}),
            json!({"work":{"drain":{}}}),
            json!({"credit":0}),
            json!({"flush":0}),
            json!({"cancel":0}),
        ];
        let mut coverage = Coverage::default();
        for i in 4..steps.len() {
            let mut short = steps.clone();
            short.remove(i);
            round.replay = Some(short);
            assert!(coverage.audit(&round, &[], &[], false).is_err());
        }
        round.replay = Some(steps);
        coverage.audit(&round, &[], &[], false).unwrap();
        assert_eq!(coverage.prefix_resets, 1);
        assert_eq!(coverage.resets, 0);
        assert_eq!(coverage.window_updates, 0);
    }

    #[test]
    fn clock_jumps_must_target_a_waiting_query_and_count_both_ticks() {
        let mut round = Round {
            shared: false,
            fingerprints: vec![],
            options: Default::default(),
            calls: vec![Call::new(Request::TimedQuery)],
            replay: None,
        };
        let mut coverage = Coverage::default();
        let mut steps = vec![
            json!({"receive":0}),
            json!({"work":{"dequeue":0}}),
            json!({"advance_ms":997}),
            json!({"work":{"execute":0}}),
            json!({"work":{"publish":0}}),
            json!({"work":{"drain":{}}}),
        ];
        round.replay = Some(steps.clone());
        assert_eq!(
            coverage.audit(&round, &[], &[], false).unwrap()[0].elapsed_ms,
            1000
        );
        assert_eq!(coverage.at_deadline, 1);
        steps.swap(1, 2);
        round.replay = Some(steps.clone());
        assert!(coverage.audit(&round, &[], &[], false).is_err());
        steps.swap(1, 2);
        steps[2] = json!({"advance_ms":999});
        round.replay = Some(steps);
        assert!(coverage.audit(&round, &[], &[], false).is_err());
    }

    #[test]
    fn index_work_requires_publication_before_quiescence_or_the_next_job() {
        let round = Round::case(Mode::Normal, [Request::Query]);
        let mut steps = vec![
            json!({"receive":0}),
            json!({"work":{"dequeue":0}}),
            json!({"work":{"execute":0}}),
            json!({"work":{"publish":0}}),
            json!({"work":{"drain":{}}}),
            json!({"build":{}}),
            json!({"insert_node":{"lane":0,"node":1}}),
        ];
        let check = |steps: &[_], mode, injected| {
            let mut r = round.clone();
            r.options.mode = mode;
            r.replay = Some(steps.to_vec());
            Coverage::default().audit(&r, &[], &[], injected)
        };
        assert!(check(&steps, Mode::Normal, false).is_err());
        assert!(check(&steps, Mode::BuildFailure, false).is_err());
        check(&steps, Mode::BuildFailure, true).unwrap();
        steps.push(json!({"drain_tail":{}}));
        assert!(check(&steps, Mode::Normal, false).is_err());
        steps.insert(7, json!({"resume_index":"graph_publish"}));
        steps.push(json!({"resume_index":"drain_link"}));
        assert!(check(&steps, Mode::Normal, false).is_err());
        steps.push(json!({"resume_index":"drain_publish"}));
        check(&steps, Mode::Normal, false).unwrap();
    }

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
        assert_eq!(
            coverage.audit(&round, &[], &[], false).unwrap(),
            [
                Execution {
                    slot: 1,
                    at_ms: 6,
                    end_ms: 6,
                    acquired_ms: None,
                    elapsed_ms: 3
                },
                Execution {
                    slot: 0,
                    at_ms: 7,
                    end_ms: 7,
                    acquired_ms: None,
                    elapsed_ms: 5
                }
            ]
        );
        assert_eq!(coverage.reversed_execution, 1);
        for i in 3..steps.len() {
            let mut short = steps.clone();
            short.remove(i);
            round.replay = Some(short);
            assert!(coverage.audit(&round, &[], &[], false).is_err());
        }
        round.calls[1].stall = true;
        let mut steps = steps;
        steps.insert(10, json!({"credit":1}));
        round.replay = Some(steps.clone());
        assert!(coverage.audit(&round, &[], &[], false).is_err());
        steps.swap(10, 11);
        round.replay = Some(steps);
        coverage.audit(&round, &[], &[], false).unwrap();
    }
}
