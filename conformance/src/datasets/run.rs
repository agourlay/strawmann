//! The dataset tooling: the `convert-*` commands and the `datasets` list.

use crate::common::read_vectors;
use crate::{datasets, oracle};
use std::path::PathBuf;

/// `convert-vecs`'s arguments.
#[derive(clap::Args)]
pub struct ConvertVecsRun {
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long)]
    pub limit: Option<usize>,
}

/// `convert-npy`'s arguments.
#[derive(clap::Args)]
pub struct ConvertNpyRun {
    /// The extracted bundle directory, holding `vectors.npy` and `tests.jsonl`.
    #[arg(long)]
    pub in_dir: PathBuf,
    #[arg(long)]
    pub out_base: PathBuf,
    #[arg(long)]
    pub out_queries: PathBuf,
}

/// `convert-parquet`'s arguments.
#[derive(clap::Args)]
pub struct ConvertParquetRun {
    /// Directory of `.parquet` shards.
    #[arg(long)]
    pub in_dir: PathBuf,
    #[arg(long, default_value = "openai")]
    pub column: String,
    #[arg(long)]
    pub out_base: PathBuf,
    #[arg(long)]
    pub out_queries: PathBuf,
    /// Rows taken from the tail as the held-out query set (§4.2).
    #[arg(long, default_value_t = 10_000)]
    pub n_queries: usize,
    /// Cap total rows read, for a quick subset.
    #[arg(long)]
    pub limit: Option<usize>,
}

/// §4.2: parquet shards to fbin, base and held-out queries.
pub fn run_convert_parquet(a: ConvertParquetRun) -> anyhow::Result<()> {
    let ConvertParquetRun {
        in_dir,
        column,
        out_base,
        out_queries,
        n_queries,
        limit,
    } = a;

    let c = datasets::parquet_convert::convert(
        &in_dir,
        &column,
        &out_base,
        &out_queries,
        n_queries,
        limit,
    )?;
    println!("{}", c.describe());
    println!("  base    {}", c.base_path.display());
    println!("  queries {}", c.queries_path.display());
    println!();
    println!("§4.2 marks this tier's ground truth 'recompute'; the query split is");
    println!("held out of the base set, so no query is its own nearest neighbour.");
    Ok(())
}

/// §4.2: a .npy corpus to fbin, base and queries.
pub fn run_convert_npy(a: ConvertNpyRun) -> anyhow::Result<()> {
    let ConvertNpyRun {
        in_dir,
        out_base,
        out_queries,
    } = a;

    let c = datasets::npy_convert::convert(&in_dir, &out_base, &out_queries)?;
    println!("{}", c.describe());
    println!("  base    {}", c.base_path.display());
    println!("  queries {}", c.queries_path.display());
    println!();
    println!("§4.2 marks these entries' shipped neighbours filtered or k<100, so the");
    println!("ground truth is the fp64 oracle's: run `oracle` against these two files.");
    Ok(())
}

/// §4.3: fvecs or fbin to fbin, with its checksum.
pub fn run_convert_vecs(a: ConvertVecsRun) -> anyhow::Result<()> {
    let ConvertVecsRun { input, out, limit } = a;

    let v = read_vectors(&input, limit)?;
    datasets::write_fbin(&out, &v)?;
    println!(
        "wrote {} x {} to {} (checksum {:x})",
        v.n,
        v.dim,
        out.display(),
        oracle::checksum_f32(&v.data)
    );
    Ok(())
}

/// §4.2's tiers, and the sets pinned alongside them.
pub fn run_datasets() {
    println!(
        "conformance/datasets/datasets.json: §4.2's tiers, and the sets \
                 pinned alongside them:\n"
    );
    // Widened to the longest name rather than pinned at 20: the
    // filtered-benchmark entries run past it, and a row whose first
    // column overflows shifts every column after it on that row alone.
    let w = datasets::DATASETS
        .iter()
        .map(|d| d.name.len())
        .max()
        .unwrap_or(20)
        .max(20);
    println!(
        "{:<w$} {:<10} {:>11} {:>6} {:>9} {:>10} {:>9}  role",
        "name", "status", "n", "dim", "queries", "metric", "gt"
    );
    for d in datasets::DATASETS.iter() {
        println!(
            "{:<w$} {:<10} {:>11} {:>6} {:>9} {:>10} {:>9}  {}",
            d.name,
            d.status,
            d.n,
            d.dim,
            d.n_queries,
            d.metric.map_or("-", |m| m.as_str()),
            if d.gt_shipped { "shipped" } else { "recompute" },
            d.role
        );
    }
    let declared = datasets::DATASETS.len() - datasets::available().count();
    if declared > 0 {
        println!(
            "\n{declared} dataset(s) are `declared`: §4.2 names them but no files \
                     are pinned yet."
        );
        println!("Pin them with `conformance/datasets/datasets.py add`.");
    }
}
