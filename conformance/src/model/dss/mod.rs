//! Run one isolated simulation process per history. Only the JSON protocol
//! crosses the process boundary. No server, listener or data directory.
mod workload;

use super::{Args, State};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use workload::{Call, Fault, Reply, Request};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct History {
    version: u32,
    seed: u64,
    rounds: Vec<Round>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Round {
    calls: Vec<Call>,
    replay: Option<Vec<Value>>,
}

#[derive(Deserialize)]
struct Report {
    order: Vec<usize>,
    steps: Vec<Value>,
    replies: Vec<Option<Reply>>,
}

impl History {
    fn new(seed: u64) -> Self {
        use Request::*;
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
        ]
        .into_iter()
        .map(|calls| Round {
            calls,
            replay: None,
        })
        .collect();
        Self {
            version: 1,
            seed,
            rounds,
        }
    }

    fn valid(&self) -> bool {
        self.version == 1
            && (1..=64).contains(&self.rounds.len())
            && self.rounds[0].calls == [Call::new(Request::Create)]
            && self.rounds.iter().enumerate().all(|(i, r)| {
                (1..=2).contains(&r.calls.len())
                    && r.replay.as_ref().is_none_or(|s| s.len() <= 4096)
                    && r.calls.iter().all(|c| match &c.request {
                        Request::Create => i == 0,
                        Request::Upsert(rows) => {
                            (1..=32).contains(&rows.len())
                                && rows.iter().enumerate().all(|(i, (key, _))| {
                                    *key < 64 && rows[..i].iter().all(|(other, _)| other != key)
                                })
                        }
                        Request::Delete(key) => *key < 64,
                        Request::Scroll | Request::Query => true,
                    })
            })
    }

    fn plan(&self) -> Value {
        let rounds: Vec<_> = self
            .rounds
            .iter()
            .map(|r| {
                let calls: Vec<_> = r.calls.iter().map(Call::wire).collect();
                json!({"calls":calls,"replay":r.replay})
            })
            .collect();
        json!({"seed": self.seed, "rounds":rounds})
    }

    fn check(&mut self, reports: Vec<Report>) -> Result<usize> {
        ensure!(self.rounds.len() == reports.len(), "round count mismatch");
        let mut state = State::default();
        let mut events = 0;
        for (i, (round, report)) in self.rounds.iter_mut().zip(reports).enumerate() {
            ensure!(
                round
                    .replay
                    .as_ref()
                    .is_none_or(|steps| *steps == report.steps),
                "schedule changed at round {i}"
            );
            events += report.steps.len();
            round.replay = Some(report.steps);
            let mut ids = report.order.clone();
            ids.sort_unstable();
            ensure!(
                ids.iter().copied().eq(0..round.calls.len()) && report.replies.len() == ids.len(),
                "invalid execution order"
            );
            for slot in report.order {
                let call = &round.calls[slot];
                call.check(&mut state, report.replies[slot].as_ref())
                    .with_context(|| format!("round {i} slot {slot} {:?}", call.request))?;
            }
        }
        Ok(events)
    }

    fn trial(&mut self, binary: &Path) -> Result<usize> {
        ensure!(self.valid(), "invalid server simulation history");
        let plan = serde_json::to_vec(&self.plan())?;
        let mut child = Command::new(binary)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("start {}", binary.display()))?;
        let sent = child
            .stdin
            .take()
            .context("missing simulator stdin")?
            .write_all(&plan);
        let output = child.wait_with_output()?;
        ensure!(
            output.status.success(),
            "simulator {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        sent?;
        let reports = serde_json::Deserializer::from_slice(&output.stdout)
            .into_iter::<Report>()
            .collect::<Result<Vec<_>, _>>()?;
        self.check(reports)
    }
}

pub(super) fn run(args: &Args, binary: &Path) -> Result<()> {
    let count = if args.replay.is_some() || args.save_dss.is_some() {
        1
    } else {
        args.seeds
    };
    for index in 0..count {
        let mut history: History = if let Some(path) = &args.replay {
            serde_json::from_slice(&fs::read(path)?)?
        } else {
            History::new(
                args.seed
                    .checked_add(index.into())
                    .context("seed overflow")?,
            )
        };
        let result = history.trial(binary);
        if let Some(path) = &args.save_dss {
            fs::File::create_new(path)?.write_all(&serde_json::to_vec_pretty(&history)?)?;
        }
        println!("DSS seed {} passed {} events", history.seed, result?);
    }
    Ok(())
}
