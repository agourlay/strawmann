//! §8.4's ε from measured spread: `dump-scores` writes one arm's exact
//! scores, `calibrate` derives ε from several.

use crate::common::{read_pair, write_file};
use crate::engine::{self, SearchOpts};
use crate::oracle;
use anyhow::Context;
use std::path::{Path, PathBuf};

/// `calibrate`'s arguments.
#[derive(clap::Args)]
pub struct CalibrateRun {
    /// Scores from each ISA arm, one JSON file per arm.
    #[arg(long, num_args = 1..)]
    pub strawmann_arms: Vec<PathBuf>,
    #[arg(long, num_args = 1..)]
    pub qdrant_arms: Vec<PathBuf>,
    /// Required: no ground truth or dataset descriptor is given to name one.
    #[arg(long, value_enum)]
    pub metric: oracle::Metric,
    /// The corpus dimension the cell is for. Required: the old default, 768,
    /// is no corpus's, and a cell filed under it is one nothing looks up.
    #[arg(long)]
    pub dim: usize,
    #[arg(long, default_value_t = crate::score::tolerance::DEFAULT_MULTIPLE)]
    pub multiple: f64,
    #[arg(long)]
    pub out: PathBuf,
}

/// §8.4's ε, derived from measured cross-arm spread.
pub fn run_calibrate(a: CalibrateRun) -> anyhow::Result<()> {
    let CalibrateRun {
        strawmann_arms,
        qdrant_arms,
        metric,
        dim,
        multiple,
        out,
    } = a;

    let m = metric;
    let s = spread_across_arms(&strawmann_arms)?;
    let q = spread_across_arms(&qdrant_arms)?;

    eprintln!("strawmann cross-ISA spread: {}", s.describe());
    eprintln!("qdrant    cross-ISA spread: {}", q.describe());

    let eps = crate::score::tolerance::calibrate(m, dim, q, s, multiple);
    println!("{}", eps.describe());

    // One cell per run, merged into the document rather than
    // replacing it: writing the table from this single entry wiped
    // every other (metric, dim) row.
    let table = crate::score::tolerance::Table {
        entries: vec![eps.clone()],
    };
    write_file(&out, merged_table(&table, &out)?)?;
    println!("wrote {}", out.display());
    // The mirror in `CALIBRATED` is hand-maintained and has drifted
    // from the document before; the exact entry is printed so it is
    // pasted rather than retyped.
    println!("add to `CALIBRATED` in conformance/src/score/tolerance.rs:");
    println!("{}", eps.rust_literal());
    Ok(())
}

/// `table` merged into the document at `out`, or on its own when there is no
/// document. Only a missing file means that: any other read error is the
/// caller's, since writing the table alone drops every other row.
fn merged_table(table: &crate::score::tolerance::Table, out: &Path) -> anyhow::Result<String> {
    match std::fs::read_to_string(out) {
        Ok(existing) => Ok(table.merge_markdown(&existing)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(table.to_markdown()),
        Err(e) => Err(e).with_context(|| format!("reading {}", out.display())),
    }
}

/// §8.4 steps 1 and 2: measure an engine's disagreement with *itself* across
/// ISA arms.
///
/// Each file holds one arm's scores for the same query set. The spread is the
/// max pairwise delta per position, which is what §8.4 means by "the
/// score-delta distribution".
fn spread_across_arms(paths: &[PathBuf]) -> anyhow::Result<crate::score::tolerance::Distribution> {
    if paths.len() < 2 {
        // One arm cannot disagree with itself; §8.4's whole method needs at
        // least two. Returning an empty distribution would silently produce the
        // ε floor rather than a derived value, which is exactly the
        // "unprincipled" outcome §8.4 exists to prevent.
        anyhow::bail!(
            "need at least two ISA arms to measure spread (got {}); §8.4 derives epsilon from how \
             much an engine already disagrees with itself",
            paths.len()
        );
    }
    let mut arms: Vec<Vec<f64>> = Vec::new();
    for p in paths {
        let text =
            std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
        let scores: Vec<f64> =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))?;
        arms.push(scores);
    }
    spread(&arms, paths)
}

/// The max pairwise delta per position over `arms`, which must all hold the
/// same positions: a shorter arm used to cut every other arm to its length
/// with nothing said, measuring the spread over part of the query set.
fn spread(
    arms: &[Vec<f64>],
    paths: &[PathBuf],
) -> anyhow::Result<crate::score::tolerance::Distribution> {
    let len = arms.first().map_or(0, Vec::len);
    // An empty spread reads as "bit-identical", and `calibrate` would file the
    // §8.4 floor as a measured cell.
    anyhow::ensure!(len > 0, "the arms hold no scores, so there is no spread");
    for (a, p) in arms.iter().zip(paths) {
        anyhow::ensure!(
            a.len() == len,
            "{} holds {} scores and {} holds {len}; the arms must score the same queries",
            p.display(),
            a.len(),
            paths[0].display()
        );
    }
    let mut deltas = Vec::with_capacity(len);
    let mut mags = Vec::with_capacity(len);
    for i in 0..len {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for a in arms {
            lo = lo.min(a[i]);
            hi = hi.max(a[i]);
        }
        deltas.push(hi - lo);
        mags.push(hi.abs().max(lo.abs()));
    }
    Ok(crate::score::tolerance::Distribution::from_samples(
        deltas, &mags,
    ))
}

/// `--skip-upload` scores the collection as it is, so it must hold the corpus.
fn check_arm_corpus(collection: &str, held: u64, base: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        held == base as u64,
        "--skip-upload: {collection} holds {held} points and --base has {base}; an arm \
         scored over another corpus measures the corpora's difference, not the kernels'"
    );
    Ok(())
}

#[derive(clap::Args)]
pub struct DumpRun {
    #[arg(long, default_value = "http://localhost:6334")]
    pub engine: String,
    #[arg(long)]
    pub base: PathBuf,
    #[arg(long)]
    pub queries: PathBuf,
    /// Required: no ground truth or dataset descriptor is given to name one.
    #[arg(long, value_enum)]
    pub metric: oracle::Metric,
    #[arg(long, default_value_t = 10)]
    pub limit: u64,
    #[arg(long)]
    pub limit_queries: Option<usize>,
    #[arg(long, default_value = "calib")]
    pub collection: String,
    /// Skip create+upload when the collection is already loaded.
    #[arg(long, default_value_t = false)]
    pub skip_upload: bool,
    #[arg(long)]
    pub out: PathBuf,
}

#[tokio::main(flavor = "multi_thread")]
pub async fn run_dump_scores(d: DumpRun) -> anyhow::Result<()> {
    let m = d.metric;
    let (base, q) = read_pair(&d.base, None, &d.queries, d.limit_queries)?;

    let eng = engine::Engine::connect_quiet("dump", &d.engine)?;
    if d.skip_upload {
        check_arm_corpus(&d.collection, eng.count(&d.collection).await?, base.n)?;
    } else {
        let spec = engine::CollectionSpec::new(base.dim as u64, m, base.n as u64);
        eng.load(&d.collection, &base, spec, None, 3600).await?;
    }

    // `exact: true` — see the doc on `DumpScores`.
    let res = eng
        .query(
            &d.collection,
            &q.data,
            q.n,
            q.dim,
            d.limit,
            SearchOpts::exact(),
        )
        .await?;

    let scores: Vec<f64> = res.iter().flat_map(|r| r.scores.iter().copied()).collect();
    write_file(&d.out, serde_json::to_string(&scores)?)?;
    println!(
        "wrote {} scores from {} queries to {}",
        scores.len(),
        q.n,
        d.out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_arm_over_another_corpus_is_refused() {
        assert!(check_arm_corpus("calib", 100, 100).is_ok());
        let e = check_arm_corpus("calib", 90, 100).unwrap_err().to_string();
        assert!(e.contains("90") && e.contains("100"), "{e}");
    }

    #[test]
    fn calibration_requires_at_least_two_arms() {
        // §8.4's method is "measure the spread"; one arm has none.
        let err = spread_across_arms(&[PathBuf::from("a.json")]).unwrap_err();
        assert!(err.to_string().contains("at least two"));
    }

    #[test]
    fn arms_without_scores_are_no_measurement() {
        let paths = [PathBuf::from("a.json"), PathBuf::from("b.json")];
        let err = spread(&[vec![], vec![]], &paths).unwrap_err();
        assert!(err.to_string().contains("no scores"), "{err}");
    }

    #[test]
    fn only_a_missing_table_starts_a_new_one() {
        let dir = std::env::temp_dir().join(format!("calibrate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let table = crate::score::tolerance::Table { entries: vec![] };
        assert!(merged_table(&table, &dir.join("new.md")).is_ok());
        // Unreadable is not absent: here, a file that is not UTF-8.
        let bad = dir.join("bad.md");
        std::fs::write(&bad, [0xff, 0xfe]).unwrap();
        assert!(merged_table(&table, &bad).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn arms_of_different_lengths_are_refused_not_truncated() {
        let paths = [PathBuf::from("a.json"), PathBuf::from("b.json")];
        let err = spread(&[vec![1.0, 2.0], vec![1.0]], &paths).unwrap_err();
        assert!(err.to_string().contains("b.json holds 1"), "{err}");
        let d = spread(&[vec![1.0, 2.0], vec![1.5, 2.0]], &paths).unwrap();
        assert_eq!((d.count, d.max), (2, 0.5));
    }
}
