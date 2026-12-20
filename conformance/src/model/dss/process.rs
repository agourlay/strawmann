//! A wedged handler or broken pipe can prevent the event budget from ever
//! being checked. Bound the child independently of its virtual clock.
use super::Report;
use anyhow::{Context, Result, ensure};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug)]
pub(super) struct Failed(pub Vec<u8>);

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("simulator process failed")
    }
}

pub(super) fn run(binary: &Path, plan: Vec<u8>, rounds: usize) -> Result<Vec<Report>> {
    invoke(
        &mut Command::new(binary),
        &plan,
        rounds,
        Duration::from_secs(10),
    )
    .with_context(|| Failed(plan))
}

fn read(mut pipe: impl Read) -> std::io::Result<Vec<u8>> {
    let mut bytes = vec![];
    pipe.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn invoke(
    command: &mut Command,
    plan: &[u8],
    rounds: usize,
    timeout: Duration,
) -> Result<Vec<Report>> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("start {}", command.get_program().to_string_lossy()))?;
    // Drain both outputs while writing, including for large replay plans.
    // The parent retains the child handle even if any pipe blocks.
    let mut input = child.stdin.take().context("missing stdin")?;
    let output = child.stdout.take().context("missing stdout")?;
    let errors = child.stderr.take().context("missing stderr")?;
    thread::scope(|scope| {
        let sent = scope.spawn(move || input.write_all(plan));
        let stdout = scope.spawn(move || read(output));
        let stderr = scope.spawn(move || read(errors));
        let start = Instant::now();
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if start.elapsed() < timeout => thread::sleep(Duration::from_millis(2)),
                result => {
                    let _ = child.kill();
                    child.wait()?;
                    result?;
                    anyhow::bail!("simulator exceeded {timeout:?}");
                }
            }
        };
        let stdout = stdout.join().expect("stdout reader")?;
        let stderr = stderr.join().expect("stderr reader")?;
        let diagnostic = || format!("simulator {status}: {}", String::from_utf8_lossy(&stderr));
        let reports = serde_json::Deserializer::from_slice(&stdout)
            .into_iter::<Report>()
            .collect::<Result<Vec<_>, _>>()
            .with_context(diagnostic)?;
        let failed = reports.last().is_some_and(|r| r.failure.is_some());
        ensure!(failed || status.success(), "{}", diagnostic());
        sent.join().expect("plan writer")?;
        ensure!(
            failed || reports.len() == rounds,
            "expected {rounds} reports, got {}",
            reports.len()
        );
        Ok(reports)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deadline_covers_a_blocked_plan_writer() {
        let err = invoke(
            Command::new("sleep").arg("60"),
            &vec![0; 2_000_000],
            1,
            Duration::from_millis(50),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("exceeded"));
    }

    #[test]
    fn a_crash_with_partial_output_preserves_stderr() {
        let err = invoke(
            Command::new("sh").args(["-c", "printf '{'; echo 'test crash' >&2; exit 1"]),
            &[],
            1,
            Duration::from_secs(5),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("test crash"));
    }
}
