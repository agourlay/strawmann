use super::{Op, Trace};
use anyhow::Result;

// The triggering operation is immutable. Use the same chunk search first
// on its prefix and then on individual writes that survived that search.
#[derive(Clone, Copy)]
enum Region {
    Prefix,
    Rows(usize),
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
        }
    }

    async fn minimize(
        self,
        best: &mut Trace,
        budget: &mut u32,
        reproduces: &mut impl AsyncFnMut(&Trace) -> Result<bool>,
    ) -> Result<()> {
        let minimum = usize::from(matches!(self, Self::Rows(_)));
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

/// Delta debugging over contiguous chunks of history. Keep the final triggering
/// operation, re-check preconditions, and require the same failure on that step.
pub async fn shrink(
    original: &Trace,
    mut budget: u32,
    mut reproduces: impl AsyncFnMut(&Trace) -> Result<bool>,
) -> Result<Trace> {
    let mut best = original.clone();
    if budget < 3 || best.ops.len() == 1 {
        return Ok(best);
    }
    if !reproduces(&best).await? {
        eprintln!("failure did not repeat, preserving the original trace");
        return Ok(best);
    }
    // Reserve one fresh trial to confirm the final candidate. The search
    // itself already reproduced it once. Both runs count toward the cap.
    budget -= 2;
    // Earlier observations pin unrelated IDs, indexes and vector names.
    // Drop them together only if the same failure still occurs.
    let mut candidate = best.clone();
    let trigger = candidate.ops.pop().unwrap();
    candidate.ops.retain(|op| {
        !matches!(
            op,
            Op::Order(_)
                | Op::Rerank { .. }
                | Op::Select { .. }
                | Op::Get { .. }
                | Op::Rebuild { .. }
                | Op::Facet { .. }
                | Op::Search(_)
                | Op::QueryBatch { .. }
        )
    });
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
    for index in 0..best.ops.len() - 1 {
        if matches!(best.ops[index], Op::Write { .. }) {
            Region::Rows(index)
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
