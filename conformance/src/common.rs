//! The helpers every subcommand shares: metric and tier flags, reading a
//! corpus, and writing what a run produced.

use crate::{datasets, oracle};
use std::path::Path;

/// One spelling table: `Metric::parse` is what the dataset descriptor goes
/// through, and a second copy here had drifted (`euclidean` was legal in a
/// descriptor and refused on the command line).
pub fn parse_metric(s: &str) -> anyhow::Result<oracle::Metric> {
    oracle::Metric::parse(s)
        .ok_or_else(|| anyhow::anyhow!("unknown metric {s}; expected dot|cosine|euclid|manhattan"))
}

/// `--max-tier` as a rank: T0..T4, and nothing else. It was compared as a
/// string at each gate, so an unknown value ran everything but T4 without a
/// word, and `T2` did not stop before T3.
pub fn parse_max_tier(s: &str) -> anyhow::Result<u8> {
    Ok(match s {
        "T0" => 0,
        "T1" => 1,
        "T2" => 2,
        "T3" => 3,
        "T4" => 4,
        other => anyhow::bail!("unknown --max-tier {other}; expected T0|T1|T2|T3|T4"),
    })
}

pub fn read_vectors(path: &Path, limit: Option<usize>) -> anyhow::Result<datasets::Vectors> {
    // §4.3 makes fbin canonical, but fvecs inputs are common enough that
    // picking by extension avoids a conversion step for a one-off run.
    match path.extension().and_then(|e| e.to_str()) {
        Some("fvecs") => datasets::read_fvecs(path, limit),
        // A vector-db-benchmark bundle's corpus, which `--dataset-tests`
        // reads beside its tests file; same rows as `convert-npy`'s fbin.
        Some("npy") => {
            let (v, _) = datasets::npy_convert::read_npy(path)?;
            Ok(match limit {
                Some(l) if l < v.n => v.prefix(l),
                _ => v,
            })
        }
        _ => datasets::read_fbin(path, limit),
    }
}

/// A base file and a query file of one dataset, each capped, refused when
/// their dimensions differ.
pub fn read_pair(
    base: &Path,
    base_limit: Option<usize>,
    queries: &Path,
    query_limit: Option<usize>,
) -> anyhow::Result<(datasets::Vectors, datasets::Vectors)> {
    let b = read_vectors(base, base_limit)?;
    let q = read_vectors(queries, query_limit)?;
    anyhow::ensure!(
        b.dim == q.dim,
        "base dim {} != query dim {} — these are not the same dataset",
        b.dim,
        q.dim
    );
    Ok((b, q))
}

/// Create the directory `path` is to be written in, if it has one.
pub fn create_parent(path: &Path) -> anyhow::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    Ok(())
}

/// Write `contents` to `path`, creating its directory first.
pub fn write_file(path: &Path, contents: impl AsRef<[u8]>) -> anyhow::Result<()> {
    create_parent(path)?;
    std::fs::write(path, contents)?;
    Ok(())
}

/// Write `value` to `path` as pretty-printed JSON, creating its directory
/// first.
pub fn write_json(path: &Path, value: &impl serde::Serialize) -> anyhow::Result<()> {
    write_file(path, serde_json::to_string_pretty(value)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_parsing_accepts_the_spelling_variants() {
        assert_eq!(parse_metric("euclid").unwrap(), oracle::Metric::Euclid);
        assert_eq!(parse_metric("l2").unwrap(), oracle::Metric::Euclid);
        assert_eq!(parse_metric("l1").unwrap(), oracle::Metric::Manhattan);
        assert_eq!(parse_metric("cosine").unwrap(), oracle::Metric::Cosine);
        assert!(parse_metric("hamming").is_err());
    }

    #[test]
    fn max_tier_is_validated_and_ordered() {
        assert_eq!(parse_max_tier("T0").unwrap(), 0);
        assert_eq!(parse_max_tier("T2").unwrap(), 2);
        assert_eq!(parse_max_tier("T4").unwrap(), 4);
        assert!(parse_max_tier("T2").unwrap() < parse_max_tier("T3").unwrap());
        // Unknown names used to run every tier but T4, silently.
        assert!(parse_max_tier("T9").is_err());
        assert!(parse_max_tier("t1").is_err());
        assert!(parse_max_tier("").is_err());
    }
}
