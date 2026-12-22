//! Stateful model testing through the public gRPC interface (§8.8).
mod batch;
mod coverage;
mod divergence;
mod dss;
mod failure;
mod generate;
mod observations;
mod order;
mod rebuild;
mod reduce;
mod reference;
mod rerank;
mod response;
mod rpc;
mod runner;
mod scenarios;
mod simulation;
mod state;
#[cfg(test)]
mod tests;
mod verify;
use anyhow::{Context, Result, ensure};
use runner::Target;
use serde::{Deserialize, Serialize};
use state::{Layout, Metric, Op, State, Storage};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Trace {
    version: u32,
    seed: u64,
    metric: Metric,
    #[serde(default)]
    layout: Layout,
    #[serde(default, skip_serializing_if = "Storage::is_float32")]
    storage: Storage,
    capacity: usize,
    ops: Vec<Op>,
}

const DEFAULT_SEEDS: u32 = 7;
const DEFAULT_STEPS: u32 = 150;

#[derive(clap::Args, Clone)]
pub struct Args {
    /// Path to a local Strawmann server. Runs on a private loopback port.
    #[arg(long, default_value = "../zig-out/bin/strawmann")]
    binary: PathBuf,
    /// Also compare against a Qdrant gRPC URL using disposable collections.
    /// A server someone else owns cannot be restarted: Restart is a no-op.
    #[arg(long, conflicts_with = "qdrant_binary")]
    qdrant: Option<String>,
    /// Also compare against a private Qdrant this runner starts, on a fresh
    /// storage directory, and kills and restarts for Restart.
    #[arg(long)]
    qdrant_binary: Option<PathBuf>,
    /// Refuse a `--qdrant-binary` built from another commit.
    #[arg(long, requires = "qdrant_binary")]
    qdrant_commit: Option<String>,
    /// First seed. Subsequent seeds increment by one.
    #[arg(long, default_value_t = 0, conflicts_with = "replay")]
    seed: u64,
    /// How many seeds to run.
    #[arg(long,default_value_t=DEFAULT_SEEDS,value_parser=clap::value_parser!(u32).range(1..),conflicts_with="replay")]
    seeds: u32,
    /// Operations per seed.
    #[arg(long,default_value_t=DEFAULT_STEPS,value_parser=clap::value_parser!(u32).range(1..),conflicts_with="replay")]
    steps: u32,
    /// Run one deterministic scenario or the whole directed suite.
    #[arg(long, conflicts_with_all = ["seed", "steps", "seeds", "replay"])]
    scenario: Option<scenarios::Case>,
    /// Run a two-client schedule generated from this seed.
    #[arg(long, conflicts_with_all = ["seed", "steps", "seeds", "replay", "scenario"])]
    simulate: Option<u64>,
    /// Print the simulated history as JSON without starting any servers.
    #[arg(long, requires = "simulate", conflicts_with_all = ["qdrant", "qdrant_binary"])]
    print_trace: bool,
    /// Run in-process server schedules with the supplied strawmann-sim binary.
    #[arg(long, conflicts_with_all = ["simulate", "scenario", "steps", "binary", "qdrant", "qdrant_binary"])]
    dss: Option<PathBuf>,
    /// Keep the generated operations fixed across schedule seeds.
    #[arg(long, requires = "dss", conflicts_with = "replay")]
    workload_seed: Option<u64>,
    /// Keep delivery faults and network fragmentation fixed across schedule seeds.
    #[arg(long, requires = "dss", conflicts_with = "replay")]
    fault_seed: Option<u64>,
    /// First schedule seed, advanced once per history.
    #[arg(long, requires = "dss", conflicts_with_all = ["seed","replay"])]
    schedule_seed: Option<u64>,
    /// Additional systematic and coverage-guided schedules per seed.
    #[arg(long, requires="dss", conflicts_with_all=["replay","save_dss"], value_parser=clap::value_parser!(u32).range(1..=64))]
    explore: Option<u32>,
    /// Fail each allocation in four isolated operations, through first uninjected success.
    #[arg(long, requires="dss", conflicts_with_all=["replay","save_dss","seeds","explore","workload_seed","fault_seed","dss_coverage"])]
    allocation_sweep: bool,
    /// Require all feature scenarios and standard interleavings (use --seeds 32).
    #[arg(long, requires = "dss", conflicts_with_all = ["replay", "save_dss", "workload_seed"])]
    dss_coverage: bool,
    /// Save a single complete server schedule for exact replay.
    #[arg(long, requires = "dss", conflicts_with = "seeds")]
    save_dss: Option<PathBuf>,
    /// After the fixed seeds, keep starting further seeds until this many
    /// seconds have passed since start, unless one has already failed.
    #[arg(long, conflicts_with_all = ["replay", "scenario", "simulate", "dss"])]
    budget: Option<u64>,
    /// Run one saved JSON trace, bypassing generation and corpus cases.
    #[arg(long)]
    replay: Option<PathBuf>,
    /// Maximum fresh trials to reduce a failing prefix. Zero disables reduction.
    #[arg(long, default_value_t = 64,value_parser=clap::value_parser!(u32).range(0..=64))]
    shrink_attempts: u32,
    /// Directory that receives a failure's trace, error and manifest.
    #[arg(long, default_value = "target/model-failures")]
    artifacts: PathBuf,
}

impl Args {
    /// The command that repeats a failure from its saved trace on `target`.
    fn replay_command(&self, target: &Target<'_>, file: &Path) -> String {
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

impl Trace {
    fn initial(&self) -> State {
        State {
            layout: self.layout,
            storage: self.storage,
            ..State::default()
        }
    }
    fn write_rows(&self) -> usize {
        self.ops
            .iter()
            .filter_map(Op::delivered)
            .map(|op| match op {
                Op::Dispatch(_) => unreachable!(),
                Op::Write { rows, .. } => rows.len(),
                Op::Batch { .. } => 1,
                Op::Reject { .. }
                | Op::RejectBatch { .. }
                | Op::Modify { .. }
                | Op::Vector { .. }
                | Op::Get { .. }
                | Op::RankIndex { .. }
                | Op::Order(_)
                | Op::Rerank { .. }
                | Op::Index { .. }
                | Op::Aux { .. }
                | Op::Select { .. }
                | Op::Search(_)
                | Op::Approximate(_)
                | Op::QueryBatch { .. }
                | Op::Rebuild { .. }
                | Op::Optimize
                | Op::Quantize { .. }
                | Op::Restart
                | Op::Facet { .. } => 0,
            })
            .sum()
    }
    fn portable(&self) -> bool {
        !self
            .ops
            .iter()
            .any(|op| matches!(op, Op::RejectBatch { .. }))
    }
    fn valid(&self) -> bool {
        let mut state = self.initial();
        let mut timeline = simulation::Timeline::default();
        self.version == 1
            && (self.layout == Layout::Dense || self.metric == Metric::Dot)
            && self.capacity > 0
            && !self.ops.is_empty()
            && self.ops.iter().all(|op| {
                if !state.valid(op)
                    || !op.unambiguous(&state, self.metric)
                    || matches!(op, Op::Dispatch(event) if !timeline.accept(event))
                {
                    return false;
                }
                state.apply(op);
                true
            })
    }

    fn load(path: &Path) -> Result<Self> {
        let trace: Self = read_json(path)?;
        ensure!(
            trace.valid(),
            "invalid operations or unsupported trace version in {}",
            path.display()
        );
        Ok(trace)
    }
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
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

fn write_manifest(dir: &Path, mut manifest: serde_json::Value) -> Result<()> {
    for (field, key) in [
        ("commit", "GITHUB_SHA"),
        ("qdrant_revision", "MODEL_QDRANT_REVISION"),
    ] {
        manifest[field] = std::env::var(key).ok().into();
    }
    if let Ok(json) = std::env::var("MODEL_EXECUTABLES")
        && let Ok(hashes) = serde_json::from_str(&json)
    {
        manifest["executable_sha256"] = hashes;
    }
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

async fn check(args: &Args, trace: &Trace, target: &Target<'_>) -> Result<()> {
    let Some(failure) = target.trial(trace).await? else {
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
    let dir = args.artifacts.join(format!(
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
            "shrink_attempts":args.shrink_attempts,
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
    let comparison = match (target, args.qdrant.as_deref()) {
        (Target::Reference(_), _) => {
            Some("Qdrant only. Strawmann passed the full history.".to_owned())
        }
        (Target::Local(_), Some(url)) if prefix.portable() => {
            Some(match Target::Reference(url).trial(&prefix).await {
                Ok(None) => "Strawmann only. Qdrant passed the failing prefix.".to_owned(),
                Ok(Some(other)) => format!(
                    "Both targets diverged. Qdrant failed at step {}: {}",
                    other.at + 1,
                    other.detail
                ),
                Err(error) => format!("Reference run failed: {error:#}"),
            })
        }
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
    let reduced = reduce::shrink(&prefix, args.shrink_attempts, async |candidate: &Trace| {
        let Some(f) = target.trial(candidate).await? else {
            return Ok(false);
        };
        Ok(f.at + 1 == candidate.ops.len() && f.class == failure.class)
    })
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
        args.replay_command(target, &file)
    ))
    .into())
}

async fn run_trace(args: &Args, trace: &Trace) -> Result<()> {
    check(args, trace, &Target::Local(&args.binary)).await?;
    if trace.portable()
        && let Some(url) = &args.qdrant
    {
        check(args, trace, &Target::Reference(url)).await?;
    }
    println!(
        "{} seed {} {:?} {:?}: {} operations passed, {:?}",
        if args.qdrant.is_some() && trace.portable() {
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

/// Known Qdrant divergences, loaded once per campaign. Explicit replays and
/// directed scenarios run without it, so they compare strictly.
static LEDGER: std::sync::OnceLock<divergence::Ledger> = std::sync::OnceLock::new();
static KNOWN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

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

async fn run_corpus(args: &Args, root: &Path) -> Result<()> {
    let cases = corpus_names(root)?;
    let ledger = LEDGER.get_or_init(divergence::Ledger::default);
    let mut stale = Vec::new();
    for name in &cases {
        let file = root.join(name);
        println!("corpus {}", file.display());
        let trace = Trace::load(&file)?;
        let Some(entry) = ledger.get(name) else {
            run_trace(args, &trace).await?;
            continue;
        };
        check(args, &trace, &Target::Local(&args.binary)).await?;
        if trace.portable()
            && let Some(url) = &args.qdrant
        {
            let failure = Target::Reference(url).trial(&trace).await?;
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

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
pub async fn run(mut args: Args) -> Result<()> {
    // Never yields, so it could not be interrupted below. It starts no server.
    if let Some(binary) = &args.dss {
        return dss::run(&args, binary);
    }
    use tokio::signal::unix::{SignalKind, signal};
    let _stop = reference::Stop;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    // Dropping the campaign stops the servers, which would otherwise outlive
    // the runner and leave Qdrant's storage behind.
    tokio::select! {
        result = async {
            if let Some(binary) = &args.qdrant_binary {
                let started =
                    reference::Reference::start(binary, args.qdrant_commit.clone()).await?;
                args.qdrant = Some(started.url.clone());
            }
            campaign(args).await
        } => result,
        _ = interrupt.recv() => anyhow::bail!("interrupted"),
        _ = terminate.recv() => anyhow::bail!("terminated"),
    }
}

async fn campaign(args: Args) -> Result<()> {
    if let Some(seed) = args.simulate {
        let trace = simulation::trace(seed);
        ensure!(trace.valid(), "invalid simulated history");
        if args.print_trace {
            println!("{}", serde_json::to_string_pretty(&trace)?);
            return Ok(());
        }
        return run_trace(&args, &trace).await;
    }
    if let Some(case) = args.scenario {
        return scenarios::run(&args, case).await;
    }
    if let Some(file) = &args.replay {
        return run_trace(&args, &Trace::load(file)?).await;
    }
    args.seed
        .checked_add(u64::from(args.seeds - 1))
        .context("seed range overflows u64")?;
    let started = std::time::Instant::now();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("model-corpus");
    let ledger = divergence::Ledger::load(
        &root.with_file_name("model-divergences.json"),
        &corpus_names(&root)?,
    )?;
    ensure!(LEDGER.set(ledger).is_ok(), "ledger loaded twice");
    run_corpus(&args, &root).await?;
    let directed = scenarios::run(&args, scenarios::Case::All).await;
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
        for (kind, trace) in [
            ("simulation", simulation::trace(seed)),
            ("history", generate::trace(seed, args.steps)),
        ] {
            ensure!(trace.valid(), "invalid {kind} at seed {seed}");
            println!("{kind} seed {seed}");
            if let Err(error) = run_trace(&args, &trace).await {
                if !error.is::<Mismatch>() {
                    return Err(error);
                }
                eprintln!("{error}");
                failures.push((kind, seed));
            }
        }
    }
    println!(
        "ran seeds {}..={seed} ({ran} seeds) in {:.0?}, {} known Qdrant divergences",
        args.seed,
        started.elapsed(),
        KNOWN.load(std::sync::atomic::Ordering::Relaxed)
    );
    ensure!(
        failures.is_empty(),
        "model mismatches at seeds {failures:?}"
    );
    directed?;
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
fn another_seed(
    ran: u64,
    seeds: u32,
    elapsed: std::time::Duration,
    budget: Option<u64>,
    failed: bool,
) -> bool {
    ran < u64::from(seeds) || budget.is_some_and(|secs| !failed && elapsed.as_secs() < secs)
}
