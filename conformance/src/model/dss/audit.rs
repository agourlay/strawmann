//! Reconstruct handler order independently from byte delivery and FIFO
//! dequeue steps. A published completion may arrive in either order.
use super::{History, Round};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::collections::VecDeque;

fn index(value: &Value) -> Result<usize> {
    Ok(usize::try_from(value.as_u64().context("missing slot")?)?)
}

pub(super) fn order(round: &Round) -> Result<Vec<usize>> {
    let events = round.replay.as_ref().context("missing steps")?;
    let mut last_input = vec![None; round.calls.len()];
    for (i, event) in events.iter().enumerate() {
        if let Some(slot) = event.get("receive") {
            *last_input.get_mut(index(slot)?).context("invalid peer")? = Some(i);
        }
    }
    let mut fifo = VecDeque::new();
    let mut workers = [None; 2];
    let mut executed = vec![];
    for (i, event) in events.iter().enumerate() {
        if let Some(slot) = last_input.iter().position(|end| *end == Some(i)) {
            fifo.push_back(slot);
        }
        let work = &event["work"];
        if let Some(id) = work.get("dequeue") {
            let worker = workers.get_mut(index(id)?).context("invalid worker")?;
            ensure!(worker.is_none(), "occupied worker");
            *worker = Some(fifo.pop_front().context("dequeue before input")?);
        }
        if let Some(id) = work.get("execute") {
            let slot = workers
                .get_mut(index(id)?)
                .context("invalid worker")?
                .take()
                .context("execution without dequeue")?;
            executed.push(slot);
        }
    }
    ensure!(executed.len() == round.calls.len(), "missing execution");
    Ok(executed)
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
    pub fn observe(&mut self, history: &History) -> usize {
        let mut events = 0;
        for round in &history.rounds {
            let steps = round.replay.as_ref().unwrap();
            events += steps.len();
            let mut executions = 0;
            let mut first = None;
            for step in steps {
                if step.get("build").is_some() || step.get("drain_tail").is_some() {
                    executions = 0;
                }
                if let Some(id) = step["work"].get("dequeue") {
                    first.get_or_insert(id);
                }
                if let Some(id) = step["work"].get("execute") {
                    if first.take().is_some_and(|worker| worker != id) {
                        self.reversed_execution += 1;
                    }
                    executions += 1;
                }
                if let Some(point) = step.get("resume_index") {
                    match point.as_str() {
                        Some("graph_publish") => self.during_build += executions,
                        Some("drain_link") => self.during_link += executions,
                        Some("drain_publish") => self.during_drain_publish += executions,
                        _ => unreachable!("unknown index checkpoint"),
                    }
                    executions = 0;
                }
                if let Some(id) = step.get("cancel") {
                    match round.calls[index(id).unwrap()].fault {
                        super::Fault::Reset => self.resets += 1,
                        super::Fault::Disconnect => self.disconnects += 1,
                        super::Fault::None => unreachable!("unexpected cancellation"),
                    }
                }
                self.window_updates += usize::from(step.get("credit").is_some());
            }
        }
        events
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
    use super::*;
    use serde_json::json;

    #[test]
    fn arrival_order_and_handler_order_can_differ() {
        let mut round = History::new(0).rounds.remove(2);
        round.replay = Some(vec![
            json!({"receive":1}),
            json!({"receive":0}),
            json!({"receive":1}),
            json!({"work":{"dequeue":0}}),
            json!({"work":{"dequeue":1}}),
            json!({"work":{"execute":1}}),
            json!({"work":{"execute":0}}),
        ]);
        assert_eq!(order(&round).unwrap(), [1, 0]);
        round.replay.as_mut().unwrap().remove(3);
        assert!(order(&round).is_err());
    }
}
