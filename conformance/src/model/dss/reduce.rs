//! Simplify failing schedules under a shared budget. Preferences are used
//! only during search. Saved events must replay without any fallback.
use super::{Args, Fault, History, Value};
use anyhow::Result;
use std::{fmt, fs, path::Path};

#[derive(Debug)]
pub(super) struct Mismatch {
    pub round: usize,
    pub reason: String,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DSS round {}: {}", self.round, self.reason)
    }
}
impl std::error::Error for Mismatch {}

fn same_failure(binary: &Path, trace: &mut History, reason: &str, prefer: bool) -> bool {
    trace
        .trial(binary, prefer, &mut super::audit::Coverage::default())
        .is_err_and(|e| {
            e.downcast_ref::<Mismatch>().is_some_and(|failure| {
                failure.round + 1 == trace.rounds.len() && failure.reason == reason
            })
        })
}

fn minimize(
    original: &History,
    budget: u32,
    mut reproduces: impl FnMut(&mut History, bool) -> bool,
) -> History {
    let mut best = original.clone();
    if budget < 3 || !reproduces(&mut best, false) {
        return original.clone();
    }
    let mut remaining = budget - 2;
    // Keep creation and the failing round. Remove entire earlier rounds,
    // repairing only choices disabled by the shorter history.
    let mut width = best.rounds.len().saturating_sub(2);
    while width > 0 && remaining > 0 {
        let mut i = 1;
        while i + width < best.rounds.len() && remaining > 0 {
            let mut candidate = best.clone();
            candidate.rounds.drain(i..i + width);
            remaining -= 1;
            if reproduces(&mut candidate, true) {
                best = candidate;
            } else {
                i += width;
            }
        }
        width /= 2;
    }
    for i in 1..best.rounds.len() {
        for j in (0..best.rounds[i].calls.len()).rev() {
            if remaining == 0 {
                break;
            }
            let mut candidate = best.clone();
            let call = &mut candidate.rounds[i].calls[j];
            if call.fault != Fault::None || call.stall {
                call.fault = Fault::None;
                call.stall = false;
                remaining -= 1;
                if reproduces(&mut candidate, true) {
                    best = candidate;
                }
            }
            if remaining > 0 && i + 1 < best.rounds.len() && best.rounds[i].calls.len() > 1 {
                let mut candidate = best.clone();
                candidate.rounds[i].calls.remove(j);
                remaining -= 1;
                if reproduces(&mut candidate, true) {
                    best = candidate;
                }
            }
        }
    }
    // Erase chunks of scheduling choices, preferring the first runnable
    // action. Retain the fully materialized schedule only if simpler.
    let mut parts = 1;
    while remaining > 0 {
        let n = best
            .rounds
            .iter()
            .map(|r| r.replay.as_ref().unwrap().len())
            .sum::<usize>();
        if n == 0 || best.deviations == 0 {
            break;
        }
        let width = n.div_ceil(parts);
        for start in (0..n).step_by(width) {
            if remaining == 0 {
                break;
            }
            let mut candidate = best.clone();
            for choice in candidate
                .rounds
                .iter_mut()
                .flat_map(|r| r.replay.as_mut().unwrap())
                .skip(start)
                .take(width)
            {
                *choice = Value::Null;
            }
            remaining -= 1;
            if reproduces(&mut candidate, true) && candidate.deviations < best.deviations {
                best = candidate;
            }
        }
        if width == 1 {
            break;
        }
        parts *= 2;
    }
    if best != *original && reproduces(&mut best, false) {
        best
    } else {
        original.clone()
    }
}

pub(super) fn save(
    args: &Args,
    binary: &Path,
    original: &History,
    failure: &Mismatch,
    detail: &anyhow::Error,
) -> Result<()> {
    let dir = args.artifacts.join(format!(
        "dss-{}-{:016x}",
        original.seed,
        rand::random::<u64>()
    ));
    fs::create_dir_all(&dir)?;
    fs::write(
        dir.join("original.json"),
        serde_json::to_vec_pretty(original)?,
    )?;
    fs::write(dir.join("error.txt"), format!("{detail:#}\n"))?;
    super::super::write_manifest(
        &dir,
        serde_json::json!({
            "target":"dss","version":original.version,"seed":original.seed,
            "round":failure.round,"reason":failure.reason,"shrink_attempts":args.shrink_attempts,
        }),
    )?;
    eprintln!("DSS failure saved in {}", dir.display());
    let best = minimize(original, args.shrink_attempts, |trace, prefer| {
        same_failure(binary, trace, &failure.reason, prefer)
    });
    if best != *original {
        fs::write(dir.join("reduced.json"), serde_json::to_vec_pretty(&best)?)?;
        eprintln!(
            "DSS reduced {} rounds to {}, {} non-default decisions to {}",
            original.rounds.len(),
            best.rounds.len(),
            original.deviations,
            best.deviations
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn failing() -> History {
        let mut history = History::new(0);
        history.rounds.truncate(4);
        for round in &mut history.rounds {
            round.replay = Some(vec![json!({"receive":1})]);
        }
        history.deviations = 4;
        history
    }

    #[test]
    fn reduction_saves_only_materialized_choices_and_confirms_them() {
        let original = failing();
        let mut attempts = 0;
        let mut strict = 0;
        let best = minimize(&original, 16, |trial, prefer| {
            attempts += 1;
            if !prefer {
                strict += 1;
            }
            trial.deviations = 0;
            for step in trial
                .rounds
                .iter_mut()
                .flat_map(|r| r.replay.as_mut().unwrap())
            {
                if step.is_null() {
                    assert!(prefer);
                    *step = json!({"receive":0});
                } else if step["receive"] == 1 {
                    trial.deviations += 1;
                }
            }
            true
        });
        assert!(attempts <= 16);
        assert_eq!(strict, 2);
        assert_eq!(best.rounds.len(), 2);
        assert_eq!(best.deviations, 0);
        assert_eq!(best.rounds[1].calls, original.rounds[3].calls);
    }

    #[test]
    fn reduction_retains_a_flaky_original() {
        let original = failing();
        let mut attempts = 0;
        let best = minimize(&original, 5, |_, prefer| {
            attempts += 1;
            attempts == 1 || prefer
        });
        assert!(attempts <= 5);
        assert_eq!(best, original);
    }
}
