//! Run histories against each target, and save, reduce and count what fails.
use super::artifacts::write_manifest;
use super::divergence::{self, Ledger};
use super::runner::Target;
use super::state::Op;
use super::trace::Trace;
use super::{Args, coverage, generate, races, reduce, reference, scenarios, simulation};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

impl Args {
    /// The command that repeats a failure from its saved trace on `target`.
    pub(super) fn replay_command(&self, target: &Target<'_>, file: &Path) -> String {
        let reference = match (target, &self.qdrant_binary) {
            (Target::Local(_), _) => String::new(),
            (Target::Reference(_), Some(binary)) => format!("--qdrant-binary {binary:?} "),
            (Target::Reference(url), None) => format!("--qdrant {url} "),
        };
        format!(
            "cargo run --locked -- model --binary {:?} {reference}--replay {file:?}",
            self.binary
        )
    }
}

/// Only a recorded model mismatch is recoverable between generated seeds.
/// Setup, cleanup, serialization and other infrastructure errors stop the run.
#[derive(Debug)]
struct Mismatch(String);

impl std::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Mismatch {}

/// Known Qdrant divergences are excused only in the campaign that loads them.
/// With an empty ledger, as for an explicit replay, the comparison is strict.
struct Campaign {
    args: Args,
    ledger: Ledger,
}

impl Campaign {
    async fn check(&self, trace: &Trace, target: &Target<'_>) -> Result<()> {
        let Some(failure) = target.trial(trace, &self.ledger).await? else {
            return Ok(());
        };
        let label = target.label();
        let mut prefix = trace.clone();
        prefix.ops.truncate(failure.at + 1);
        eprintln!(
            "{label} seed {} step {} {:?}: {}",
            trace.seed,
            prefix.ops.len(),
            prefix.ops.last().unwrap(),
            failure.detail
        );
        let dir = self.args.artifacts.join(format!(
            "{}-{label}-{:016x}",
            trace.seed,
            rand::random::<u64>()
        ));
        fs::create_dir_all(&dir)?;
        write_manifest(
            &dir,
            serde_json::json!({
                "target":label, "step":prefix.ops.len(), "seed":trace.seed,"capacity":trace.capacity,
                "layout":trace.layout,"metric":trace.metric,"storage":trace.storage,
                "version":trace.version,
                "shrink_attempts":self.args.shrink_attempts,
            }),
        )?;
        let mut file = dir.join("original.json");
        fs::write(&file, serde_json::to_vec_pretty(&prefix)?)?;
        fs::write(
            dir.join("error.txt"),
            format!("{label} step {}: {}\n", prefix.ops.len(), failure.detail),
        )?;
        eprintln!("saved failing prefix at {}", file.display());
        // Preserve the local failure even if the second engine is unreachable.
        let comparison = match (target, self.args.qdrant.as_deref()) {
            (Target::Reference(_), _) => {
                Some("Qdrant only. Strawmann passed the full history.".to_owned())
            }
            (Target::Local(_), Some(url)) if prefix.portable() => Some(
                match Target::Reference(url).trial(&prefix, &self.ledger).await {
                    Ok(None) => "Strawmann only. Qdrant passed the failing prefix.".to_owned(),
                    Ok(Some(other)) => format!(
                        "Both targets diverged. Qdrant failed at step {}: {}",
                        other.at + 1,
                        other.detail
                    ),
                    Err(error) => format!("Reference run failed: {error:#}"),
                },
            ),
            (Target::Local(_), _) => None,
        };
        if let Some(message) = comparison {
            use std::io::Write;
            eprintln!("{message}");
            writeln!(
                fs::OpenOptions::new()
                    .append(true)
                    .open(dir.join("error.txt"))?,
                "{message}"
            )?;
        }
        let reduced = reduce::shrink(
            &prefix,
            self.args.shrink_attempts,
            async |candidate: &Trace| {
                let Some(f) = target.trial(candidate, &self.ledger).await? else {
                    return Ok(false);
                };
                Ok(f.at + 1 == candidate.ops.len() && f.class == failure.class)
            },
        )
        .await?;
        if reduced != prefix {
            file = dir.join("reduced.json");
            fs::write(&file, serde_json::to_vec_pretty(&reduced)?)?;
            eprintln!(
                "reduced {} operations to {} ({} to {} written rows)",
                prefix.ops.len(),
                reduced.ops.len(),
                prefix.write_rows(),
                reduced.write_rows()
            );
        }
        // CI only prints the tail of a failed gate. Include the portable trace
        // on one line so a regression survives the ephemeral workspace.
        if std::env::var_os("CI").is_some() {
            eprintln!("trace {}", serde_json::to_string(&reduced)?);
        }
        Err(Mismatch(format!(
            "{label} mismatch. Replay with {}",
            self.args.replay_command(target, &file)
        ))
        .into())
    }

    async fn run_trace(&self, trace: &Trace) -> Result<()> {
        self.check(trace, &Target::Local(&self.args.binary)).await?;
        if let Some(url) = &self.args.qdrant {
            if trace.portable() {
                self.check(trace, &Target::Reference(url)).await?;
            } else {
                println!("not compared with Qdrant: it answers this history otherwise on purpose");
            }
        }
        println!(
            "{} seed {} {:?} {:?}: {} operations passed, {:?}",
            if self.args.qdrant.is_some() && trace.portable() {
                "strawmann + qdrant"
            } else {
                "strawmann"
            },
            trace.seed,
            trace.layout,
            trace.metric,
            trace.ops.len(),
            coverage::summarize(trace)
        );
        Ok(())
    }

    async fn run_corpus(&self, root: &Path) -> Result<()> {
        let cases = corpus_names(root)?;
        let mut stale = Vec::new();
        for name in &cases {
            let file = root.join(name);
            println!("corpus {}", file.display());
            let trace = Trace::load(&file)?;
            let Some(entry) = self.ledger.get(name) else {
                self.run_trace(&trace).await?;
                continue;
            };
            self.check(&trace, &Target::Local(&self.args.binary))
                .await?;
            if trace.portable()
                && let Some(url) = &self.args.qdrant
            {
                let failure = Target::Reference(url).trial(&trace, &self.ledger).await?;
                match divergence::confirm(entry, failure.as_ref()) {
                    Ok(()) => println!("{name}: known Qdrant divergence ({})", entry.qdrant),
                    Err(e) => stale.push(format!("{e:#}")),
                }
            }
        }
        ensure!(
            stale.is_empty(),
            "divergence ledger out of date:\n{}",
            stale.join("\n")
        );
        Ok(())
    }
}

fn corpus_names(root: &Path) -> Result<BTreeSet<String>> {
    let mut cases = BTreeSet::new();
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "json")
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
        {
            cases.insert(name.to_owned());
        }
    }
    Ok(cases)
}

fn strict(args: Args) -> Campaign {
    Campaign {
        args,
        ledger: Ledger::default(),
    }
}

pub(super) async fn run(args: Args) -> Result<()> {
    if let Some(seed) = args.simulate {
        let trace = simulation::trace(seed);
        ensure!(trace.valid(), "invalid simulated history");
        if args.print_trace {
            println!("{}", serde_json::to_string_pretty(&trace)?);
            return Ok(());
        }
        return strict(args).run_trace(&trace).await;
    }
    if let Some(case) = args.scenario {
        return scenarios::run(&args, case).await;
    }
    if let Some(file) = &args.replay {
        let trace = Trace::load(file)?;
        let raced = trace.ops.iter().any(|op| matches!(op, Op::Race(_)));
        let result = strict(args).run_trace(&trace).await;
        if raced {
            // Whether the clients collided this time.
            println!("{}", races::summary());
        }
        return result;
    }
    args.seed
        .checked_add(u64::from(args.seeds - 1))
        .context("seed range overflows u64")?;
    let started = std::time::Instant::now();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("model-corpus");
    let ledger = Ledger::load(
        &root.with_file_name("model-divergences.json"),
        &corpus_names(&root)?,
    )?;
    let campaign = Campaign { args, ledger };
    let args = &campaign.args;
    let directed = if args.races {
        Ok(())
    } else {
        campaign.run_corpus(&root).await?;
        scenarios::run(args, scenarios::Case::All).await
    };
    if let Err(e) = &directed {
        eprintln!("Directed scenarios failed: {e:#}");
    }
    let mut failures = Vec::new();
    let mut seed = args.seed;
    let mut ran = 0;
    while another_seed(
        ran,
        args.seeds,
        started.elapsed(),
        args.budget,
        directed.is_err() || !failures.is_empty(),
    ) {
        let Some(next) = args.seed.checked_add(ran) else {
            break;
        };
        seed = next;
        ran += 1;
        let races = ("races", races::trace(seed, args.qdrant.is_some()));
        let sequential = [
            ("simulation", simulation::trace(seed)),
            (
                "history",
                generate::trace(seed, args.steps, args.qdrant.is_some()),
            ),
        ];
        let sequential = sequential.into_iter().filter(|_| !args.races);
        for (kind, trace) in sequential.chain([races]) {
            ensure!(trace.valid(), "invalid {kind} at seed {seed}");
            println!("{kind} seed {seed}");
            if let Err(error) = campaign.run_trace(&trace).await {
                if !error.is::<Mismatch>() {
                    return Err(error);
                }
                eprintln!("{error}");
                failures.push((kind, seed));
            }
        }
    }
    println!("{}", races::summary());
    println!(
        "ran seeds {}..={seed} ({ran} seeds) in {:.0?}, {} known Qdrant divergences",
        args.seed,
        started.elapsed(),
        campaign.ledger.excused()
    );
    ensure!(
        failures.is_empty(),
        "model mismatches at seeds {failures:?}"
    );
    directed?;
    races::check_exercised(reference::Reference::get().is_some())?;
    let replaced = reference::Reference::get().map_or(0, reference::Reference::replaced);
    ensure!(
        replaced == 0,
        "Qdrant died {replaced} times between histories that passed"
    );
    Ok(())
}

/// The fixed seeds always run. A budget extends the campaign until its
/// deadline, but not past a mismatch: each one costs a reduction, and
/// further seeds mostly find the same bug again.
pub(super) fn another_seed(
    ran: u64,
    seeds: u32,
    elapsed: std::time::Duration,
    budget: Option<u64>,
    failed: bool,
) -> bool {
    ran < u64::from(seeds) || budget.is_some_and(|secs| !failed && elapsed.as_secs() < secs)
}
