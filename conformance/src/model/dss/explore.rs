//! Alternate bounded single deviations from the observed schedule with
//! descendants of schedules that discover new event transitions.
use super::{History, Mode, Request};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub(super) struct Branch {
    step: usize,
    action: Value,
}

struct Choice {
    round: usize,
    prefix: Vec<Value>,
}

fn transitions(history: &History, seen: &mut BTreeSet<String>) -> usize {
    let before = seen.len();
    for round in &history.rounds {
        let steps = round.replay.as_deref().unwrap_or_default();
        let family = if let Request::Model(p) = &round.calls[0].request {
            p.label()
        } else {
            ""
        };
        for pair in steps.windows(2) {
            seen.insert(format!(
                "{:?}/{family}:{}>{}",
                round.options.mode, pair[0], pair[1]
            ));
        }
    }
    seen.len() - before
}

// Enumerate deviations one per round before revisiting a round. A generated
// prefix ends with an action known to have been enabled at the branch.
fn choices(history: &History, parent: Option<(usize, usize)>, limit: usize) -> VecDeque<Choice> {
    let mut rounds: Vec<_> = (0..history.rounds.len()).collect();
    // Spread small budgets over different classes of races. Rotate the
    // starting round with the schedule seed, preserving exact replay.
    let length = rounds.len();
    rounds.rotate_left(history.seed as usize % length);
    let mut families = BTreeSet::new();
    let mut priority = vec![0; length];
    for &i in &rounds {
        let r = &history.rounds[i];
        let family = match (&r.calls[0].request, r.options.mode) {
            (_, Mode::Foreground) if r.calls.len() == 3 => 0,
            (Request::Model(p), _) if p.fanout() > 0 => 1,
            (_, Mode::Model) if r.calls.len() == 2 => 2,
            _ if history.branches[i]
                .iter()
                .any(|b| b.action.get("insert_node").is_some()) =>
            {
                3
            }
            (_, Mode::Foreground) => 4,
            (_, Mode::Persistent | Mode::Backpressure | Mode::Saturate) => 5,
            _ => 6,
        };
        priority[i] = family + if families.insert(family) { 0 } else { 7 };
    }
    rounds.sort_by_key(|&i| priority[i]);
    let mut queues = vec![];
    for i in rounds {
        if parent.is_some_and(|(round, _)| i != round) {
            continue;
        }
        let mut branches: Vec<_> = history.branches[i]
            .iter()
            .filter(|b| parent.is_none_or(|(_, step)| b.step > step))
            .collect();
        let steps = history.rounds[i].replay.as_deref().unwrap_or_default();
        branches.sort_by_key(|b| {
            let priority = |a: &Value| {
                a.get("resume_rpc").is_some()
                    || a.get("resume_index").is_some()
                    || a.get("insert_node").is_some()
                    || a.get("cancel").is_some()
                    || a.get("connection_credit").is_some()
            };
            !(priority(&b.action) || steps.get(b.step).is_some_and(priority))
        });
        queues.push((i, branches.into_iter()));
    }
    let mut out = VecDeque::new();
    while out.len() < limit {
        let before = out.len();
        for (i, branches) in &mut queues {
            let Some(branch) = branches.next() else {
                continue;
            };
            let Some(steps) = history.rounds[*i].replay.as_deref() else {
                continue;
            };
            if branch.step >= steps.len() {
                continue;
            }
            let mut prefix = steps[..branch.step].to_vec();
            prefix.push(branch.action.clone());
            out.push_back(Choice { round: *i, prefix });
            if out.len() == limit {
                break;
            }
        }
        if before == out.len() {
            break;
        }
    }
    out
}

pub(super) fn run(
    history: &History,
    budget: u32,
    mut trial: impl FnMut(&mut History) -> Result<()>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    let baseline = transitions(history, &mut seen);
    let mut systematic = choices(history, None, budget as usize);
    let mut guided = VecDeque::new();
    let mut runs = 0;
    let mut descendants = 0;
    for i in 0..budget {
        let use_guidance = !guided.is_empty() && (i % 2 == 1 || systematic.is_empty());
        let Some(choice) = (if use_guidance {
            guided.pop_front()
        } else {
            systematic.pop_front()
        }) else {
            break;
        };
        let mut candidate = history.clone();
        let step = choice.prefix.len() - 1;
        candidate.rounds[choice.round].replay = Some(choice.prefix.clone());
        trial(&mut candidate)?;
        let actual = candidate.rounds[choice.round]
            .replay
            .as_ref()
            .context("missing explored history")?;
        ensure!(
            actual.starts_with(&choice.prefix),
            "exploration did not force the requested prefix"
        );
        runs += 1;
        descendants += usize::from(use_guidance);
        if transitions(&candidate, &mut seen) > 0 && guided.len() < 64 {
            guided.extend(choices(&candidate, Some((choice.round, step)), 4));
        }
    }
    ensure!(runs > 0, "no enabled alternatives");
    println!(
        "DSS explored {runs} schedules ({descendants} guided), {} new event transitions",
        seen.len() - baseline
    );
    Ok(())
}
