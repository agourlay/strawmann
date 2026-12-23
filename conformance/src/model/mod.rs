//! Stateful model testing through the public gRPC interface (§8.8).
mod artifacts;
mod batch;
mod campaign;
mod coverage;
mod divergence;
mod dss;
mod failure;
mod fields;
mod generate;
mod generate_fields;
mod observations;
mod order;
mod queries;
mod races;
mod raw;
mod raw_client;
mod rebuild;
mod reduce;
mod reference;
mod rerank;
mod response;
mod rpc;
mod runner;
mod scenarios;
mod scores;
mod simulation;
mod state;
#[cfg(test)]
mod tests;
mod trace;
mod verify;
use anyhow::Result;
use std::path::PathBuf;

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
    /// Run only the histories in which several clients write at once.
    #[arg(long, conflicts_with_all = ["replay", "scenario", "simulate", "dss", "steps"])]
    races: bool,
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
            campaign::run(args).await
        } => result,
        _ = interrupt.recv() => anyhow::bail!("interrupted"),
        _ = terminate.recv() => anyhow::bail!("terminated"),
    }
}
