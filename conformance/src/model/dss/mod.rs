//! Run one isolated simulation process per history. Only the JSON protocol
//! crosses the process boundary. No server, listener or data directory.
mod audit;
mod campaign;
mod explore;
mod features;
use campaign::{Mode, Options, Seeds};
mod linear;
mod process;
mod reduce;
mod workload;

use super::{Args, State};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::Path;
use workload::{Call, Fault, Reply, Request};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct History {
    version: u32,
    seed: u64,
    #[serde(default)]
    seeds: Option<Seeds>,
    rounds: Vec<Round>,
    #[serde(skip)]
    deviations: usize,
    #[serde(skip)]
    exploring: bool,
    #[serde(skip)]
    branches: Vec<Vec<explore::Branch>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Round {
    #[serde(default)]
    shared: bool,
    #[serde(default)]
    options: Options,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    fingerprints: Vec<u64>,
    calls: Vec<Call>,
    replay: Option<Vec<Value>>,
}

impl Round {
    fn multiplex(requests: [Request; 2], reset: Option<usize>) -> Self {
        Self {
            shared: true,
            options: Options::default(),
            fingerprints: vec![],
            calls: requests
                .into_iter()
                .enumerate()
                .map(|(i, request)| Call {
                    request,
                    stall: true,
                    fault: if reset == Some(i) {
                        Fault::Reset
                    } else {
                        Fault::None
                    },
                })
                .collect(),
            replay: None,
        }
    }

    fn verify_replay(&self, round: usize, report: &Report) -> Result<()> {
        let Some(replay) = &self.replay else {
            return Ok(());
        };
        ensure!(
            *replay == report.steps
                || (report.failure.is_some() && replay.starts_with(&report.steps)),
            "schedule diverged at round {round}: {:?}",
            report.failure
        );
        // A state change can disable the very next scheduled event. Compare
        // the available prefix before interpreting a scheduler error.
        for (step, (expected, observed)) in self
            .fingerprints
            .iter()
            .zip(&report.fingerprints)
            .enumerate()
        {
            if expected != observed {
                return Err(reduce::Mismatch {
                    round,
                    reason: format!(
                        "first divergent state after {step} events: expected {expected}, observed {observed}",
                    ),
                }.into());
            }
        }
        Ok(())
    }

    fn valid_transport(&self) -> bool {
        if self.shared {
            self.calls.len() == 2
                && self.calls.iter().all(|c| {
                    c.stall && c.fault != Fault::Disconnect && c.request != Request::TimedQuery
                })
                && self.calls.iter().any(|c| c.fault == Fault::None)
        } else {
            ((1..=2).contains(&self.calls.len())
                || (self.calls.len() == 3 && self.options.mode == Mode::Foreground))
                && self
                    .calls
                    .iter()
                    .filter(|c| c.request == Request::TimedQuery)
                    .count()
                    <= 1
        }
    }
}

#[derive(Deserialize)]
struct Report {
    #[serde(default)]
    injected: bool,
    #[serde(default)]
    branches: Vec<explore::Branch>,
    #[serde(default)]
    fingerprints: Vec<u64>,
    failure: Option<String>,
    deviations: usize,
    #[serde(default)]
    order: Vec<usize>,
    steps: Vec<Value>,
    #[serde(default)]
    replies: Vec<Reply>,
    #[serde(default)]
    data: Vec<audit::Transfer>,
}

impl History {
    #[cfg(test)]
    fn new(seed: u64) -> Self {
        Self::generated(seed, None, None)
    }

    fn valid(&self) -> bool {
        ((self.version == 1 && self.seeds.is_none())
            || (matches!(self.version, 2 | 3) && self.seeds.is_some()))
            && (1..=256).contains(&self.rounds.len())
            && self.rounds[0].calls == [Call::new(Request::Create)]
            && self.valid_lifecycle()
            && features::valid(&self.rounds)
            && self.rounds.iter().enumerate().all(|(i, r)| {
                r.valid_transport()
                    && r.valid_options()
                    && r.fingerprints.len() <= 4097
                    && r.replay.as_ref().is_none_or(|s| s.len() <= 4096)
                    && r.calls.iter().all(|c| match &c.request {
                        Request::Model(_) => self.version == 3,
                        Request::Create => i == 0,
                        Request::Upsert(rows) => {
                            (1..=32).contains(&rows.len())
                                && rows.iter().enumerate().all(|(i, (key, _))| {
                                    *key < 64 && rows[..i].iter().all(|(other, _)| other != key)
                                })
                        }
                        Request::Delete(key) => *key < 64,
                        Request::Scroll
                        | Request::Query
                        | Request::Limit(_)
                        | Request::Drop
                        | Request::Recreate => true,
                        Request::TimedQuery => !c.stall,
                    })
            })
    }

    fn validate_replay(&self) -> Result<()> {
        for (i, round) in self.rounds.iter().enumerate() {
            let steps = round.replay.as_ref().context("missing server schedule")?;
            if self.version >= 2 {
                // A failed step ends the history before the final fingerprint.
                let count = round.fingerprints.len();
                ensure!(
                    count == steps.len() + 1
                        || (i + 1 == self.rounds.len() && count == steps.len()),
                    "incomplete replay fingerprints at round {i}"
                );
            }
        }
        Ok(())
    }

    fn plan(&self, reduce: bool) -> Value {
        let rounds: Vec<_> = self
            .rounds
            .iter()
            .map(|r| {
                let calls: Vec<_> = r.calls.iter().map(Call::wire).collect();
                if reduce {
                    json!({"parallel":self.version>=3,"explore":self.exploring,"options":r.options,"shared":r.shared,"calls":calls,"prefer":r.replay})
                } else {
                    json!({"parallel":self.version>=3,"explore":self.exploring,"options":r.options,"shared":r.shared,"calls":calls,"replay":r.replay})
                }
            })
            .collect();
        json!({"seed": self.seed, "workload": self.seeds.map(|s| s.workload), "rounds":rounds})
    }

    fn check(
        &mut self,
        reports: Vec<Report>,
        reduce: bool,
        coverage: &mut audit::Coverage,
    ) -> Result<()> {
        self.deviations = 0;
        self.branches.clear();
        let mut state = State::default();
        let mut exists = false;
        let mut clock = 0u64;
        let mut rate = campaign::Rate::default();
        let mut models = features::Models::default();
        let count = reports.len();
        for (i, report) in reports.into_iter().enumerate() {
            let round = self.rounds.get_mut(i).context("extra round")?;
            if !reduce {
                round.verify_replay(i, &report)?;
            }
            clock += u64::from(round.options.delay_ms);
            let start = clock;
            for step in &report.steps {
                let delta = u16::try_from(step["advance_ms"].as_u64().unwrap_or_default())?;
                clock += 1 + u64::from(delta);
            }
            if self.exploring {
                self.branches.push(report.branches);
            }
            self.deviations += report.deviations;
            ensure!(
                report.failure.is_some() || report.fingerprints.len() == report.steps.len() + 1,
                "incomplete state fingerprints at round {i}"
            );
            round.replay = Some(report.steps);
            round.fingerprints = report.fingerprints;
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
            let injected = round.options.fail_after.is_some() && report.injected;
            coverage.sweep_faults += usize::from(injected);
            let order = coverage
                .audit(round, &report.data, &report.replies, report.injected)
                .map_err(|error| reduce::Mismatch {
                    round: i,
                    reason: format!("invalid server event history: {error:#}"),
                })?;
            if order
                .iter()
                .map(|execution| execution.slot)
                .ne(report.order)
                || report.replies.len() != round.calls.len()
            {
                return Err(reduce::Mismatch {
                    round: i,
                    reason: "unexpected execution order or reply count".into(),
                }
                .into());
            }
            if round.options.mode == Mode::Foreground {
                let (next, present) =
                    linear::check(&state, exists, &order, round, &report.replies, coverage)
                        .map_err(|error| reduce::Mismatch {
                            round: i,
                            reason: format!("not linearizable: {error:#}"),
                        })?;
                state = next;
                exists = present;
                continue;
            }
            for audit::Execution {
                slot,
                elapsed_ms,
                at_ms,
                ..
            } in order
            {
                let call = &round.calls[slot];
                if matches!(
                    call.request,
                    Request::Create | Request::Recreate | Request::Drop
                ) {
                    exists = call.request != Request::Drop;
                }
                let reply = &report.replies[slot];
                let result = if let Request::Model(p) = &call.request {
                    if injected && reply.status != 0 {
                        ensure_oom(reply)
                    } else {
                        models.check(p, reply, &mut coverage.semantic, elapsed_ms)
                    }
                } else if round.options.mode == Mode::Allocation {
                    campaign::exhausted(reply, "allocation failure")
                } else if rate.denied(&call.request, start + u64::from(at_ms), coverage) {
                    campaign::exhausted(reply, "rate limit")
                } else {
                    call.check(&mut state, reply, elapsed_ms)
                };
                if let Err(error) = result {
                    let cause = error
                        .downcast_ref::<super::runner::Violation>()
                        .map_or_else(|| error.root_cause().to_string(), |v| v.0.into());
                    let operation = match &call.request {
                        Request::Upsert(_) => "Upsert".to_string(),
                        Request::Model(p) => p.describe(),
                        Request::Create
                        | Request::Delete(_)
                        | Request::Scroll
                        | Request::Query
                        | Request::TimedQuery
                        | Request::Limit(_)
                        | Request::Drop
                        | Request::Recreate => format!("{:?}", call.request),
                    };
                    return Err(error.context(reduce::Mismatch {
                        round: i,
                        reason: format!("peer {slot} {operation}: {cause}"),
                    }));
                }
            }
        }
        ensure!(count == self.rounds.len(), "incomplete simulation");
        coverage.schedules += 1;
        Ok(())
    }

    fn trial(&mut self, binary: &Path, reduce: bool, coverage: &mut audit::Coverage) -> Result<()> {
        ensure!(self.valid(), "invalid server simulation history");
        let plan = serde_json::to_vec(&self.plan(reduce))?;
        ensure!(
            plan.len() < 4 * 1024 * 1024,
            "simulation plan exceeds input bound"
        );
        let reports = process::run(binary, plan, self.rounds.len())?;
        self.check(reports, reduce, coverage)
    }
}

fn ensure_oom(reply: &Reply) -> Result<()> {
    // A worker scratch allocation can report INTERNAL. A storage allocation
    // reports RESOURCE_EXHAUSTED. The next read checks rollback in either case.
    ensure!(
        reply.delivered && matches!(reply.status, 8 | 13) && reply.body.is_empty(),
        "unexpected allocation refusal {}",
        reply.status
    );
    Ok(())
}

fn failure_dir(args: &Args, seed: u64, detail: &anyhow::Error) -> Result<std::path::PathBuf> {
    let dir = args
        .artifacts
        .join(format!("dss-{seed}-{:016x}", rand::random::<u64>()));
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("error.txt"), format!("{detail:#}\n"))?;
    Ok(dir)
}

fn checked_trial(
    args: &Args,
    binary: &Path,
    history: &mut History,
    prefer: bool,
    coverage: &mut audit::Coverage,
) -> Result<()> {
    let seed = history.seed;
    if let Err(error) = history.trial(binary, prefer, coverage) {
        if let Some(failure) = error.downcast_ref::<reduce::Mismatch>() {
            history.exploring = false;
            history.branches.clear();
            history.rounds.truncate(failure.round + 1);
            reduce::save(args, binary, history, failure, &error)?;
        } else if let Some(process::Failed(plan)) = error.downcast_ref() {
            let dir = failure_dir(args, seed, &error)?;
            fs::write(dir.join("plan.json"), plan)?;
            super::write_manifest(
                &dir,
                json!({"target":"dss","version":history.version,"seed":seed,"reason":"simulator process failed"}),
            )?;
            eprintln!("DSS simulator input saved in {}", dir.display());
        }
        return Err(error.context(format!("DSS seed {seed}")));
    }
    Ok(())
}

pub(super) fn run(args: &Args, binary: &Path) -> Result<()> {
    let count = if args.replay.is_some() || args.save_dss.is_some() {
        1
    } else {
        args.seeds
    };
    let first = args.schedule_seed.unwrap_or(args.seed);
    if args.allocation_sweep {
        return features::sweep(args, binary, first);
    }
    first
        .checked_add(u64::from(count - 1))
        .context("seed overflow")?;
    // Refuse before the simulation rather than after it.
    if let Some(path) = &args.save_dss {
        ensure!(!path.exists(), "{} already exists", path.display());
    }
    let mut coverage = audit::Coverage::default();
    for index in 0..count {
        let mut history: History = if let Some(path) = &args.replay {
            let history: History = super::read_json(path)?;
            history.validate_replay()?;
            history
        } else {
            History::generated(
                first + u64::from(index),
                args.workload_seed,
                args.fault_seed,
            )
        };
        history.exploring = args.explore.is_some();
        checked_trial(args, binary, &mut history, false, &mut coverage)?;
        if let Some(budget) = args.explore {
            explore::run(&history, budget, |candidate| {
                checked_trial(args, binary, candidate, true, &mut coverage)
            })?;
        }
        if let Some(path) = &args.save_dss {
            fs::File::create_new(path)
                .with_context(|| format!("create {}", path.display()))?
                .write_all(&serde_json::to_vec_pretty(&history)?)?;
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
            "DSS campaign missed a required workload or interleaving"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplexing_requires_two_stalled_streams_and_a_survivor() {
        let mut round = Round::multiplex([Request::Scroll, Request::Query], Some(0));
        assert!(round.valid_transport());
        round.calls[1].fault = Fault::Reset;
        assert!(!round.valid_transport());
        round.calls[1].fault = Fault::None;
        round.calls[0].fault = Fault::Disconnect;
        assert!(!round.valid_transport());
        round.calls[0].fault = Fault::None;
        round.calls[0].stall = false;
        assert!(!round.valid_transport());
        round.calls.remove(0);
        assert!(!round.valid_transport());

        // Saved single-stream histories did not have a shared flag.
        let legacy: Round = serde_json::from_value(json!({
            "calls": [{"request":"query", "fault":"none", "stall":false}],
            "replay": []
        }))
        .unwrap();
        assert!(!legacy.shared && legacy.valid_transport());
    }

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
    fn only_a_failed_final_step_may_lack_a_terminal_fingerprint() {
        let mut history = History::new(0);
        history.rounds.truncate(2);
        for round in &mut history.rounds {
            round.replay = Some(vec![json!({"receive": 0})]);
            round.fingerprints = vec![1, 2];
        }
        history.validate_replay().unwrap();
        history.rounds[1].fingerprints.pop();
        history.validate_replay().unwrap();
        history.rounds[0].fingerprints.pop();
        assert!(history.validate_replay().is_err());
        history.rounds[0].fingerprints.push(2);
        history.rounds[1].fingerprints.clear();
        assert!(history.validate_replay().is_err());
        history.version = 1;
        history.seeds = None;
        history.validate_replay().unwrap();
    }

    #[test]
    fn replay_keeps_a_new_invariant_failure_on_an_exact_prefix() {
        let run = |reason: &str, peer: usize| {
            let mut history = History::new(0);
            history.rounds[0].replay = Some(vec![json!({"receive":0}), json!({"flush":0})]);
            let report = Report {
                injected: false,
                branches: vec![],
                fingerprints: vec![],
                failure: Some(reason.into()),
                steps: vec![json!({"receive":peer})],
                deviations: 0,
                order: vec![],
                replies: vec![],
                data: vec![],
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
    fn replay_locates_first_changed_internal_state() {
        let mut history = History::new(0);
        let steps = vec![json!({"receive":0}), json!({"receive":0})];
        history.rounds[0].replay = Some(steps.clone());
        history.rounds[0].fingerprints = vec![12, 24, 36];
        let saved = history.clone();
        for failure in [None, Some("DisabledEvent".to_owned())] {
            let count = if failure.is_some() { 1 } else { 2 };
            let report = Report {
                injected: false,
                failure,
                steps: steps[..count].to_vec(),
                deviations: 0,
                order: vec![],
                replies: vec![],
                data: vec![],
                fingerprints: [12, 25, 37][..=count].to_vec(),
                branches: vec![],
            };
            let error = history
                .check(vec![report], false, &mut audit::Coverage::default())
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("first divergent state after 1 events")
            );
            assert_eq!(history, saved);
        }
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
        assert!(parse(&["--workload-seed", "9", "--dss-coverage"]).is_err());
        assert!(parse(&["--replay", "trace.json"]).is_ok());
        for option in [
            "--qdrant",
            "--qdrant-binary",
            "--binary",
            "--steps",
            "--simulate",
        ] {
            assert!(parse(&[option, "1"]).is_err());
        }
    }
}
