use super::{state::Op, trace::Trace};
use anyhow::Result;

// The triggering operation keeps its place, and only a race may lose parts of
// it. Use the same chunk search first on its prefix, then on the rows of the
// writes and the clients of the races that survived that search.
#[derive(Clone, Copy)]
enum Region {
    Prefix,
    Rows(usize),
    /// The writes of one client of a race.
    Client(usize, usize),
}

impl Region {
    fn len(self, trace: &Trace) -> usize {
        match self {
            Self::Prefix => trace.ops.len() - 1,
            Self::Rows(i) => {
                let Op::Write { rows, .. } = &trace.ops[i] else {
                    unreachable!()
                };
                rows.len()
            }
            Self::Client(i, client) => {
                let Op::Race(race) = &trace.ops[i] else {
                    unreachable!()
                };
                race.clients[client].len()
            }
        }
    }

    fn remove(self, trace: &mut Trace, range: std::ops::Range<usize>) {
        match self {
            Self::Prefix => {
                trace.ops.drain(range);
            }
            Self::Rows(i) => {
                let Op::Write { rows, .. } = &mut trace.ops[i] else {
                    unreachable!()
                };
                rows.drain(range);
            }
            Self::Client(i, client) => {
                let Op::Race(race) = &mut trace.ops[i] else {
                    unreachable!()
                };
                race.clients[client].drain(range);
            }
        }
    }

    async fn minimize(
        self,
        best: &mut Trace,
        budget: &mut u32,
        reproduces: &mut impl AsyncFnMut(&Trace) -> Result<bool>,
    ) -> Result<()> {
        let minimum = usize::from(!matches!(self, Self::Prefix));
        let mut parts = 1 + minimum;
        'reduce: while self.len(best) > minimum && *budget > 0 {
            let len = self.len(best);
            let width = len.div_ceil(parts);
            for start in (0..len).step_by(width) {
                let mut candidate = best.clone();
                self.remove(&mut candidate, start..(start + width).min(len));
                if !candidate.valid() {
                    continue;
                }
                *budget -= 1;
                if reproduces(&candidate).await? {
                    *best = candidate;
                    parts = parts.saturating_sub(1).max(1 + minimum);
                    continue 'reduce;
                }
                if *budget == 0 {
                    break 'reduce;
                }
            }
            if width == 1 {
                break;
            }
            parts = (parts * 2).min(len);
        }
        Ok(())
    }
}

/// Trials of the original failure that estimate how reliably it repeats.
const ESTIMATE: u32 = 3;

/// Trials a candidate gets when the original repeated `hits` of `ESTIMATE`
/// times: enough that a candidate keeping the cause is dropped by bad luck
/// less than one time in ten.
pub fn retries(hits: u32) -> u32 {
    match hits {
        ESTIMATE.. => 1,
        2 => 3,
        _ => 6,
    }
}

/// Delta debugging over contiguous chunks of history. Keep the final triggering
/// operation (a race may lose writes), re-check preconditions, and require the same failure on that step.
/// A failure that does not repeat every time (a race) is first measured, and
/// each candidate then gets several trials: one that misses by chance would
/// otherwise be taken for one that lost the cause. Every trial counts toward
/// `budget`.
pub async fn shrink(
    original: &Trace,
    mut budget: u32,
    mut reproduces: impl AsyncFnMut(&Trace) -> Result<bool>,
) -> Result<Trace> {
    let mut best = original.clone();
    let race = matches!(best.ops.last(), Some(Op::Race(_)));
    if budget < ESTIMATE + 1 || best.ops.len() == 1 && !race {
        return Ok(best);
    }
    let mut hits = 0;
    for _ in 0..ESTIMATE {
        hits += u32::from(reproduces(&best).await?);
    }
    budget -= ESTIMATE;
    if hits == 0 {
        eprintln!("failure did not repeat, preserving the original trace");
        return Ok(best);
    }
    let tries = retries(hits);
    if tries > 1 {
        eprintln!(
            "failure repeated {hits} of {ESTIMATE} times, trying each candidate up to {tries} times"
        );
    }
    // From here `budget` counts candidates, each worth `tries` trials, with
    // one candidate's worth reserved to confirm the result.
    budget = budget.saturating_sub(tries) / tries;
    let mut reproduces = async |candidate: &Trace| -> Result<bool> {
        for _ in 0..tries {
            if reproduces(candidate).await? {
                return Ok(true);
            }
        }
        Ok(false)
    };
    // Earlier observations pin unrelated IDs, indexes and vector names.
    // Drop them together only if the same failure still occurs.
    let mut candidate = best.clone();
    let trigger = candidate.ops.pop().unwrap();
    candidate.ops.retain(|op| !op.observes());
    candidate.ops.push(trigger);
    // With just one trial left, try the trigger alone first.
    if budget > 1 && candidate != best && candidate.valid() {
        budget -= 1;
        if reproduces(&candidate).await? {
            best = candidate;
        }
    }
    Region::Prefix
        .minimize(&mut best, &mut budget, &mut reproduces)
        .await?;
    let trigger = best.ops.len() - 1;
    for index in 0..=trigger {
        let mut regions = Vec::new();
        if matches!(best.ops[index], Op::Write { .. }) && index != trigger {
            regions.push(Region::Rows(index));
        } else if let Op::Race(race) = &best.ops[index] {
            regions.extend((0..race.clients.len()).map(|client| Region::Client(index, client)));
        }
        for region in regions {
            region
                .minimize(&mut best, &mut budget, &mut reproduces)
                .await?;
        }
    }
    if best != *original && !reproduces(&best).await? {
        eprintln!("reduced failure did not repeat, preserving the original trace");
        return Ok(original.clone());
    }
    Ok(best)
}
