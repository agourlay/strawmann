//! Run one isolated simulation process per history. Only the JSON protocol
//! crosses the process boundary. No server, listener or data directory.
mod audit;
mod reduce;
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
    #[serde(skip)]
    deviations: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Round {
    calls: Vec<Call>,
    replay: Option<Vec<Value>>,
}

#[derive(Deserialize)]
struct Report {
    failure: Option<String>,
    deviations: usize,
    #[serde(default)]
    order: Vec<usize>,
    steps: Vec<Value>,
    #[serde(default)]
    replies: Vec<Reply>,
}

impl History {
    fn new(seed: u64) -> Self {
        use Request::{Create, Delete, Query, Scroll, Upsert};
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
            deviations: 0,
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
                    && r.calls.iter().all(|c| !c.stall || c.fault == Fault::None)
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

    fn plan(&self, reduce: bool) -> Value {
        let rounds: Vec<_> = self
            .rounds
            .iter()
            .map(|r| {
                let calls: Vec<_> = r.calls.iter().map(Call::wire).collect();
                if reduce {
                    json!({"calls":calls,"prefer":r.replay})
                } else {
                    json!({"calls":calls,"replay":r.replay})
                }
            })
            .collect();
        json!({"seed": self.seed, "rounds":rounds})
    }

    fn check(
        &mut self,
        reports: Vec<Report>,
        reduce: bool,
        coverage: &mut audit::Coverage,
    ) -> Result<()> {
        self.deviations = 0;
        let mut state = State::default();
        let count = reports.len();
        for (i, report) in reports.into_iter().enumerate() {
            let round = self.rounds.get_mut(i).context("extra round")?;
            if !reduce && let Some(replay) = &round.replay {
                ensure!(
                    *replay == report.steps
                        || (report.failure.is_some() && replay.starts_with(&report.steps)),
                    "schedule diverged at round {i}: {:?}",
                    report.failure
                );
            }
            self.deviations += report.deviations;
            round.replay = Some(report.steps);
            if let Some(reason) = report.failure {
                ensure!(
                    !matches!(
                        reason.as_str(),
                        "IncompleteSchedule" | "DisabledEvent" | "TrailingEvents"
                    ),
                    "invalid schedule at round {i}: {reason}"
                );
                return Err(reduce::Mismatch {
                    round: i,
                    reason: format!(
                        "server {reason} after {}",
                        round
                            .replay
                            .as_ref()
                            .and_then(|s| s.last())
                            .unwrap_or(&Value::Null)
                    ),
                }
                .into());
            }
            let order = coverage.audit(round).with_context(|| reduce::Mismatch {
                round: i,
                reason: "invalid server event history".into(),
            })?;
            if order != report.order || report.replies.len() != order.len() {
                return Err(reduce::Mismatch {
                    round: i,
                    reason: "unexpected execution order or reply count".into(),
                }
                .into());
            }
            for slot in order {
                let call = &round.calls[slot];
                if let Err(error) = call.check(&mut state, &report.replies[slot]) {
                    let cause = error
                        .downcast_ref::<super::runner::Violation>()
                        .map_or_else(|| error.root_cause().to_string(), |v| v.0.into());
                    return Err(error.context(reduce::Mismatch {
                        round: i,
                        reason: format!("peer {slot} {:?}: {cause}", call.request),
                    }));
                }
            }
        }
        ensure!(count == self.rounds.len(), "incomplete simulation");
        Ok(())
    }

    fn trial(&mut self, binary: &Path, reduce: bool, coverage: &mut audit::Coverage) -> Result<()> {
        ensure!(self.valid(), "invalid server simulation history");
        let plan = serde_json::to_vec(&self.plan(reduce))?;
        ensure!(
            plan.len() < 4 * 1024 * 1024,
            "simulation plan exceeds input bound"
        );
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
        let reports = serde_json::Deserializer::from_slice(&output.stdout)
            .into_iter::<Report>()
            .collect::<Result<Vec<_>, _>>()?;
        if !output.status.success() && !reports.last().is_some_and(|r| r.failure.is_some()) {
            anyhow::bail!(
                "simulator {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
        }
        sent?;
        self.check(reports, reduce, coverage)
    }
}

pub(super) fn run(args: &Args, binary: &Path) -> Result<()> {
    let count = if args.replay.is_some() || args.save_dss.is_some() {
        1
    } else {
        args.seeds
    };
    args.seed
        .checked_add(u64::from(count - 1))
        .context("seed overflow")?;
    let mut coverage = audit::Coverage::default();
    for index in 0..count {
        let mut history: History = if let Some(path) = &args.replay {
            let history: History = serde_json::from_slice(&fs::read(path)?)?;
            ensure!(
                history.rounds.iter().all(|r| r.replay.is_some()),
                "missing server schedule"
            );
            history
        } else {
            History::new(args.seed + u64::from(index))
        };
        let seed = history.seed;
        if let Err(error) = history.trial(binary, false, &mut coverage) {
            if let Some(failure) = error.downcast_ref::<reduce::Mismatch>() {
                history.rounds.truncate(failure.round + 1);
                reduce::save(args, binary, &history, failure, &error)?;
            }
            return Err(error.context(format!("DSS seed {seed}")));
        }
        if let Some(path) = &args.save_dss {
            fs::File::create_new(path)?.write_all(&serde_json::to_vec_pretty(&history)?)?;
        }
        println!(
            "DSS seed {} passed {} events",
            history.seed,
            history
                .rounds
                .iter()
                .map(|r| r.replay.as_ref().map_or(0, Vec::len))
                .sum::<usize>()
        );
    }
    println!("DSS {coverage:?}");
    if args.dss_coverage {
        ensure!(
            coverage.complete(),
            "DSS campaign missed a required interleaving"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_history_round_trips_and_rejects_ambiguous_inputs() {
        let mut history = History::new(u64::MAX);
        assert!(history.valid());
        assert_eq!(
            history,
            serde_json::from_slice(&serde_json::to_vec(&history).unwrap()).unwrap()
        );
        history.rounds[1].calls[0].request = Request::Upsert(vec![(1, 1), (1, 2)]);
        assert!(!history.valid());
        history.rounds[1].calls[0].request = Request::Create;
        assert!(!history.valid());
    }

    #[test]
    fn replay_keeps_a_new_invariant_failure_on_an_exact_prefix() {
        let run = |reason: &str, peer: usize| {
            let mut history = History::new(0);
            history.rounds[0].replay = Some(vec![json!({"receive":0}), json!({"flush":0})]);
            let report = Report {
                failure: Some(reason.into()),
                steps: vec![json!({"receive":peer})],
                deviations: 0,
                order: vec![],
                replies: vec![],
            };
            history
                .check(vec![report], false, &mut audit::Coverage::default())
                .unwrap_err()
        };
        let failure = run("DuplicateOwner", 0);
        assert!(failure.downcast_ref::<reduce::Mismatch>().is_some());
        assert!(
            run("DisabledEvent", 0)
                .downcast_ref::<reduce::Mismatch>()
                .is_none()
        );
        assert!(
            run("DuplicateOwner", 1)
                .downcast_ref::<reduce::Mismatch>()
                .is_none()
        );
    }

    #[test]
    fn server_mode_cannot_silently_ignore_live_options() {
        use clap::Parser;
        let parse = |args: &[&str]| {
            crate::Cli::try_parse_from(
                ["conformance", "model", "--dss", "sim"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
        };
        assert!(parse(&["--seed", "0", "--seeds", "32", "--dss-coverage"]).is_ok());
        assert!(parse(&["--replay", "trace.json"]).is_ok());
        for option in ["--qdrant", "--binary", "--steps", "--simulate"] {
            assert!(parse(&[option, "1"]).is_err());
        }
    }
}
