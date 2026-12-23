//! The ground-truth commands: `oracle`, `gt-diff` and `filtered-truth`.

use crate::common::{dataset_name, metric_for_dataset, read_pair};
use crate::{datasets, engine, oracle};
use std::path::PathBuf;

/// `oracle`'s arguments.
///
/// A `clap::Args` struct rather than fields inline on the variant, so the arm
/// is a delegation and the body lives in a named function. Same flags, same
/// help: clap derives both from these fields either way.
#[derive(clap::Args)]
pub struct OracleRun {
    #[arg(long)]
    pub base: PathBuf,
    #[arg(long)]
    pub queries: PathBuf,
    /// The `--dataset` descriptor's when absent; required when there is none.
    #[arg(long, value_enum)]
    pub metric: Option<oracle::Metric>,
    #[arg(long, default_value_t = 100)]
    pub k: usize,
    /// §4.3: GT is cached per (dataset, subset size, metric).
    #[arg(long)]
    pub limit: Option<usize>,
    #[arg(long)]
    pub out: PathBuf,
    /// The corpus's name for the cache key; the base file's stem when empty,
    /// as `differ` infers it (`common::dataset_name`).
    #[arg(long, default_value = "")]
    pub dataset: String,
}

/// `gt-diff`'s arguments.
#[derive(clap::Args)]
pub struct GtDiffRun {
    #[arg(long)]
    pub ours: PathBuf,
    #[arg(long)]
    pub published: PathBuf,
}

/// `filtered-truth`'s arguments.
///
/// docs/workloads.md W12 point 3: "Ground truth is recomputed per condition."
/// The condition's *members* are not derivable here -- bfb assigns keyword
/// payloads from an unseeded RNG, so which point carries which keyword is only
/// knowable by asking the engine that holds them. This scrolls for that, then
/// computes the restricted fp64 truth and caches it under a condition-keyed
/// name.
#[derive(clap::Args)]
pub struct FilteredTruthRun {
    #[arg(long, default_value = "http://localhost:6334")]
    pub engine: String,
    /// The loaded collection whose payloads decide who matches.
    #[arg(long)]
    pub collection: String,
    /// The payload field the condition is on. bfb's first keyword field is `a`.
    #[arg(long, default_value = "a")]
    pub field: String,
    /// The values the condition accepts, comma-separated. With bfb's `-k V`
    /// each value is ~1/V of the collection, so one value and ten values are
    /// the two selectivity grades W12 point 2 asks for.
    #[arg(long, num_args = 1.., value_delimiter = ',')]
    pub values: Vec<String>,
    #[arg(long)]
    pub base: PathBuf,
    #[arg(long)]
    pub queries: PathBuf,
    /// Required: no ground truth or dataset descriptor is given to name one.
    #[arg(long, value_enum)]
    pub metric: oracle::Metric,
    #[arg(long, default_value_t = 10)]
    pub k: usize,
    /// Cap base vectors, to match a collection holding a prefix of the corpus.
    #[arg(long)]
    pub limit: Option<usize>,
    #[arg(long, default_value_t = 4096)]
    pub page: u32,
    #[arg(long)]
    pub out: PathBuf,
    /// Where a truth is kept between runs, under `oracle::filtered_cache_key`,
    /// and read back when everything it was computed from still holds.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
}

// There is deliberately no `--limit-queries` here. `relevance` compares a
// ground truth's `query_checksum` against the *whole* query file and applies
// its own cap afterwards, so a truth computed over a truncated query set is
// refused by §4.3 no matter how right it is otherwise. Measured, as
// `checksum e25ac9eaf10f1b80 vs 1eb61b7e8c2a5b46`. `run_oracle` caps nothing
// either; a truth is over the query file, and how many of it a sweep reads is
// the sweep's business.

/// A truth of no neighbours judges nothing, and T1 read it as agreement.
fn check_k(k: usize) -> anyhow::Result<()> {
    anyhow::ensure!(k > 0, "--k 0 is a ground truth with no neighbours");
    Ok(())
}

/// §8.2 tier 1 / M-1: fp64 ground truth for one corpus, cached.
pub fn run_oracle(a: OracleRun) -> anyhow::Result<()> {
    let OracleRun {
        base,
        queries,
        metric,
        k,
        limit,
        out,
        dataset,
    } = a;

    check_k(k)?;
    let m = metric_for_dataset(metric, &dataset)?;
    let (b, q) = read_pair(&base, limit, &queries, None)?;

    eprintln!(
        "computing fp64 ground truth: {} base x {} queries, d={}, {}, k={} ({} comparisons)",
        b.n,
        q.n,
        b.dim,
        m.as_str(),
        k,
        b.n * q.n
    );
    let gt = oracle::compute(m, &b.data, b.n, &q.data, q.n, b.dim, k);
    oracle::save(&gt, &out)?;
    println!(
        "wrote {} ({}), base checksum {:016x}, query checksum {:016x}",
        out.display(),
        oracle::cache_key(&dataset_name(&dataset, &base), b.n, m, k),
        gt.base_checksum,
        gt.query_checksum
    );
    Ok(())
}

/// §4.3: recomputed ground truth against a published `.ivecs`.
pub fn run_gt_diff(a: GtDiffRun) -> anyhow::Result<()> {
    let GtDiffRun { ours, published } = a;

    let gt = oracle::load(&ours)?;
    let (n, k, ids) = datasets::read_ivecs(&published)?;
    anyhow::ensure!(
        n >= gt.n_queries && k >= gt.k,
        "published GT is {n}x{k}, ours is {}x{}: cannot compare",
        gt.n_queries,
        gt.k
    );
    // Reshape the published rows to our k.
    let mut trimmed = Vec::with_capacity(gt.n_queries * gt.k);
    for qi in 0..gt.n_queries {
        trimmed.extend_from_slice(&ids[qi * k..qi * k + gt.k]);
    }
    let d = oracle::diff_against_published(&gt, &trimmed);
    println!("{}", d.describe());
    println!();
    println!("§4.3: \"Several published GTs were computed in fp32 and have genuine");
    println!("disagreements near the k-th boundary. Use ours, publish the diff once,");
    println!("and note that a disagreement with the shipped GT is expected rather");
    println!("than alarming.\"");
    if d.interior > 0 {
        println!();
        println!(
            "NOTE: {} queries differ in the interior, not just at the boundary. That is",
            d.interior
        );
        println!("not the expected fp32-rounding pattern and is worth investigating.");
    }
    Ok(())
}

/// Whether one point's payload satisfies the condition.
///
/// Both shapes bfb can write are accepted: a bare string when `--max-keywords`
/// is 1, and a list when it is more. Anything else -- a missing field, a number
/// -- is a point the condition does not keep, which is not an error: a
/// collection may legitimately hold points the filter excludes.
fn payload_matches(
    payload: &std::collections::HashMap<String, qdrant_client::qdrant::Value>,
    field: &str,
    wanted: &std::collections::HashSet<String>,
) -> bool {
    use qdrant_client::qdrant::value::Kind;
    let Some(v) = payload.get(field) else {
        return false;
    };
    match v.kind.as_ref() {
        Some(Kind::StringValue(s)) => wanted.contains(s),
        Some(Kind::ListValue(l)) => l.values.iter().any(|x| match x.kind.as_ref() {
            Some(Kind::StringValue(s)) => wanted.contains(s),
            _ => false,
        }),
        _ => false,
    }
}

/// W12 point 3, as a command: which ids the condition keeps, then the fp64
/// truth over exactly those.
#[tokio::main(flavor = "multi_thread")]
pub async fn run_filtered_truth(a: FilteredTruthRun) -> anyhow::Result<()> {
    anyhow::ensure!(!a.values.is_empty(), "--values needs at least one value");
    check_k(a.k)?;
    let m = a.metric;
    let wanted: std::collections::HashSet<String> = a.values.iter().cloned().collect();
    let condition = oracle::condition_in(&a.field, &a.values);

    let eng = engine::Engine::connect_quiet("engine", &a.engine)?;
    let mut matching: Vec<u32> = Vec::new();
    let mut scanned: usize = 0;
    let t = std::time::Instant::now();
    eng.scroll_each(
        &a.collection,
        a.page,
        // The vectors are the corpus and are already on disk here; asking
        // for 200k of them back would dominate the request for no use.
        |b| b.with_payload(true).with_vectors(false),
        |points| {
            for pt in points {
                let id = engine::numeric_id(pt.id.as_ref())
                    .ok_or_else(|| anyhow::anyhow!("non-numeric point id"))?;
                scanned += 1;
                if payload_matches(&pt.payload, &a.field, &wanted) {
                    matching.push(u32::try_from(id)?);
                }
            }
            Ok(true)
        },
    )
    .await?;
    // Ascending, so the restricted scan reads the corpus in order and the
    // condition's id set is comparable between runs.
    matching.sort_unstable();
    anyhow::ensure!(
        !matching.is_empty(),
        "no point in `{}` matches {condition}: the condition would score every \
         query against an empty truth, which is not a recall of 0 but an absence \
         of a measurement",
        a.collection
    );
    eprintln!(
        "condition {condition}: {} of {scanned} points ({:.2}%) in {:.1}s",
        matching.len(),
        100.0 * matching.len() as f64 / scanned.max(1) as f64,
        t.elapsed().as_secs_f64()
    );

    let (b, q) = read_pair(&a.base, a.limit, &a.queries, None)?;
    let cached = a.cache_dir.as_ref().map(|d| {
        d.join(oracle::filtered_cache_key(
            &a.collection,
            b.n,
            m,
            a.k,
            &condition,
            &matching,
        ))
    });
    if let Some(p) = cached.as_ref().filter(|p| p.exists()) {
        let want = oracle::FilteredRequest {
            metric: m,
            n_base: b.n,
            n_queries: q.n,
            dim: b.dim,
            k: a.k,
            base_checksum: oracle::checksum_f32(&b.data),
            query_checksum: oracle::checksum_f32(&q.data),
            condition: &condition,
            n_matching: matching.iter().filter(|&&i| (i as usize) < b.n).count(),
        };
        match oracle::load(p).map(|gt| (gt.reuse_refusal(&want), gt)) {
            Ok((None, gt)) => {
                oracle::save(&gt, &a.out)?;
                println!(
                    "wrote {} (reused {}), {} matching, base checksum {:016x}, \
                     query checksum {:016x}",
                    a.out.display(),
                    p.display(),
                    gt.n_matching.unwrap_or(0),
                    gt.base_checksum,
                    gt.query_checksum
                );
                return Ok(());
            }
            Ok((Some(why), _)) => eprintln!("cached {} not reused: {why}", p.display()),
            Err(e) => eprintln!("cached {} not reused: {e}", p.display()),
        }
    }
    eprintln!(
        "computing fp64 ground truth over the condition: {} of {} base x {} queries, \
         d={}, {}, k={}",
        matching.len(),
        b.n,
        q.n,
        b.dim,
        m.as_str(),
        a.k
    );
    let corpus = oracle::Corpus {
        metric: m,
        data: &b.data,
        n: b.n,
        dim: b.dim,
    };
    let gt = oracle::compute_filtered(&corpus, &q.data, q.n, a.k, &condition, &matching);
    oracle::save(&gt, &a.out)?;
    if let Some(p) = &cached {
        oracle::save(&gt, p)?;
    }
    println!(
        "wrote {} ({}), {} matching, base checksum {:016x}, query checksum {:016x}",
        a.out.display(),
        oracle::cache_key_for(&a.collection, b.n, m, a.k, Some(&condition)),
        gt.n_matching.unwrap_or(0),
        gt.base_checksum,
        gt.query_checksum
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_truth_of_no_neighbours_is_refused_before_the_files_are_read() {
        let e = run_oracle(OracleRun {
            base: "absent.fbin".into(),
            queries: "absent.fbin".into(),
            metric: Some(oracle::Metric::Dot),
            k: 0,
            limit: None,
            out: "absent.json".into(),
            dataset: String::new(),
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("--k 0"), "{e}");
    }
}
