//! `dataset-truth-check`: a bundle's shipped filtered neighbours against
//! our own fp64 top-k (findings 55).

use crate::{dataset_tests, datasets, oracle};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct DatasetTruthCheckRun {
    /// The extracted bundle: `vectors.npy`, `payloads.jsonl`, `tests.jsonl`.
    #[arg(long)]
    pub dataset_dir: PathBuf,
    /// Check the first N tests only.
    #[arg(long)]
    pub limit_queries: Option<usize>,
    /// Required: no ground truth or dataset descriptor is given to name one.
    #[arg(long, value_enum)]
    pub metric: oracle::Metric,
}

pub fn run_dataset_truth_check(a: DatasetTruthCheckRun) -> anyhow::Result<()> {
    let m = a.metric;
    let (base, _) = datasets::npy_convert::read_npy(&a.dataset_dir.join("vectors.npy"))?;
    let payloads = dataset_tests::read_payloads(&a.dataset_dir.join("payloads.jsonl"))?;
    // §4.3: ids are row indices, so payload row i is point i's. A payload
    // file of another length pairs conditions with the wrong points.
    anyhow::ensure!(
        payloads.len() == base.n,
        "{} payloads for {} vectors: row i must be point i's payload (§4.3)",
        payloads.len(),
        base.n
    );
    let tests_path = a.dataset_dir.join("tests.jsonl");
    let recs = dataset_tests::read_tests(&tests_path, a.limit_queries)?;
    anyhow::ensure!(
        recs[0].query.len() == base.dim,
        "{}: queries are {}-dimensional and the corpus is {}",
        tests_path.display(),
        recs[0].query.len(),
        base.dim
    );
    let (eps, src) = crate::score::tolerance::default_epsilon(m, base.dim);
    eprintln!("tie tolerance: {} [{src:?}]", eps.describe());
    let mut base_pre = base.data;
    if m.normalises_at_ingest() {
        for row in base_pre.chunks_mut(base.dim) {
            row.copy_from_slice(&oracle::preprocess(m, row));
        }
    }
    let t = std::time::Instant::now();
    let c = dataset_tests::check_truth(m, &base_pre, base.n, base.dim, &payloads, &recs, &eps);
    println!(
        "{}: {} tests ({} conditioned): {} exact, {} equal under ties, {} mismatched; \
         max |shipped score - fp64 score| = {:.3e} ({:.1}s)",
        tests_path.display(),
        c.checked,
        c.conditioned,
        c.exact,
        c.equal_under_ties,
        c.mismatched,
        c.max_score_delta,
        t.elapsed().as_secs_f64()
    );
    for q in c.mismatches.iter().take(10) {
        println!(
            "  query {} (line {}): k-th {:.7}; shipped not ours {:?}; failing its condition {:?}; \
             ours not shipped {:?}",
            q.query, q.line, q.kth, q.extra, q.violating, q.missing
        );
    }
    anyhow::ensure!(
        c.mismatched == 0,
        "{} of {} shipped neighbour sets are not the filtered top-k",
        c.mismatched,
        c.checked
    );
    Ok(())
}
