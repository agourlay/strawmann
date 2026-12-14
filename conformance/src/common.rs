//! The helpers every subcommand shares: the metric a ground truth settles,
//! reading a corpus, and writing what a run produced.

use crate::{datasets, oracle};
use std::path::Path;

/// `--metric` where a ground truth already names one: the flag, if given,
/// must agree with it, and is otherwise the truth's. Two sources that could
/// disagree are one source and a check.
pub fn resolve_metric(
    flag: Option<oracle::Metric>,
    truth: oracle::Metric,
) -> anyhow::Result<oracle::Metric> {
    match flag {
        Some(m) if m != truth => anyhow::bail!(
            "--metric {} but the ground truth was computed under {}",
            m.as_str(),
            truth.as_str()
        ),
        _ => Ok(truth),
    }
}

/// `--metric` where no ground truth names one: the flag, else the metric
/// `datasets.json` gives the corpus `dataset` names, and refused when neither
/// says. A flag that disagrees with the descriptor is refused, as one that
/// disagrees with a ground truth is (`resolve_metric`). The commands that
/// compute or check a truth once each had their own default, Euclid for some
/// and Cosine for others, so a forgotten flag silently scored the other way.
pub fn metric_for_dataset(
    flag: Option<oracle::Metric>,
    dataset: &str,
) -> anyhow::Result<oracle::Metric> {
    let described = datasets::DATASETS
        .iter()
        .find(|d| !dataset.is_empty() && d.name == dataset)
        .and_then(|d| d.metric);
    match (flag, described) {
        (Some(m), Some(d)) => resolve_metric(Some(m), d).map_err(|_| {
            anyhow::anyhow!(
                "--metric {} but datasets.json gives {dataset} {}",
                m.as_str(),
                d.as_str()
            )
        }),
        (Some(m), None) => Ok(m),
        (None, Some(d)) => Ok(d),
        (None, None) => anyhow::bail!(
            "--metric is required: no ground truth or dataset descriptor names one{}",
            if dataset.is_empty() {
                String::new()
            } else {
                format!(" (datasets.json has no vector corpus {dataset:?})")
            }
        ),
    }
}

/// The corpus name for a conformance row: what the caller said, or the base
/// file's stem when it said nothing.
///
/// The stem alone was the rule until a dataset arrived whose fbin is not named
/// after it. §4.3 binds a conformance row to a corpus, and `base.fbin` names
/// two different ones — `dbpedia-openai-1m` and `dbpedia-openai-100K-1536-angular`
/// both convert to it — so a row identified by stem could not tell them apart.
/// The checksums still could, which is why this was wrong without being unsafe.
///
/// The fallback stays, because `differ` and `oracle` are runnable by hand and a name inferred
/// from the file is better than an empty one.
pub fn dataset_name(explicit: &str, base_path: &Path) -> String {
    if !explicit.is_empty() {
        return explicit.to_string();
    }
    base_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| base_path.display().to_string())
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
        "base dim {} != query dim {}: these are not the same dataset",
        b.dim,
        q.dim
    );
    Ok((b, q))
}

/// Create the directory `path` is to be written in, if it has one.
pub fn create_parent(path: &Path) -> anyhow::Result<()> {
    use anyhow::Context;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    Ok(())
}

/// Write `contents` to `path`, creating its directory first.
pub fn write_file(path: &Path, contents: impl AsRef<[u8]>) -> anyhow::Result<()> {
    use anyhow::Context;
    create_parent(path)?;
    std::fs::write(path, contents).with_context(|| format!("writing {}", path.display()))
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
    fn a_missing_input_file_is_named_in_the_error() {
        let dir = std::env::temp_dir().join(format!("no-such-{}", std::process::id()));
        for name in ["base.fbin", "base.fvecs"] {
            let p = dir.join(name);
            let e = format!("{:#}", read_vectors(&p, None).unwrap_err());
            assert!(e.contains(&p.display().to_string()), "{e}");
        }
        let p = dir.join("gt.json");
        let e = format!("{:#}", oracle::load(&p).unwrap_err());
        assert!(e.contains(&p.display().to_string()), "{e}");
    }

    #[test]
    fn outputs_create_their_directory_first() {
        let dir = std::env::temp_dir().join(format!("outputs-{}", std::process::id()));
        write_file(&dir.join("a/b.json"), "{}").unwrap();
        let gt = crate::fixtures::gt(oracle::Metric::Dot, 4, 1, vec![2], vec![3.0]);
        oracle::save(&gt, &dir.join("c/d.gt.json")).unwrap();
        assert_eq!(oracle::load(&dir.join("c/d.gt.json")).unwrap().ids, vec![2]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_flag_may_only_repeat_the_truths_metric() {
        use oracle::Metric::{Cosine, Euclid};
        assert_eq!(resolve_metric(None, Euclid).unwrap(), Euclid);
        assert_eq!(resolve_metric(Some(Euclid), Euclid).unwrap(), Euclid);
        let e = resolve_metric(Some(Cosine), Euclid)
            .unwrap_err()
            .to_string();
        assert!(e.contains("cosine") && e.contains("euclid"), "{e}");
    }

    #[test]
    fn without_a_truth_the_metric_is_the_flag_or_the_descriptors() {
        use oracle::Metric::{Cosine, Euclid};
        assert_eq!(metric_for_dataset(None, "sift1m").unwrap(), Euclid);
        assert_eq!(metric_for_dataset(Some(Euclid), "sift1m").unwrap(), Euclid);
        assert_eq!(metric_for_dataset(Some(Cosine), "").unwrap(), Cosine);
        let e = metric_for_dataset(Some(Cosine), "sift1m")
            .unwrap_err()
            .to_string();
        assert!(e.contains("datasets.json") && e.contains("euclid"), "{e}");
        let e = metric_for_dataset(None, "").unwrap_err().to_string();
        assert!(e.contains("--metric is required"), "{e}");
        let e = metric_for_dataset(None, "base").unwrap_err().to_string();
        assert!(e.contains("\"base\""), "{e}");
    }
}

#[cfg(test)]
mod dataset_name_tests {
    use super::*;

    #[test]
    fn an_explicit_name_wins_over_the_filename() {
        let p = Path::new("/d/dbpedia-openai-100K-1536-angular/base.fbin");
        assert_eq!(
            dataset_name("dbpedia-openai-100K-1536-angular", p),
            "dbpedia-openai-100K-1536-angular"
        );
    }

    #[test]
    fn the_stem_is_the_fallback_and_is_why_this_exists() {
        let p = Path::new("/d/dbpedia-openai-100K-1536-angular/base.fbin");
        assert_eq!(
            dataset_name("", p),
            "base",
            "the old behaviour, kept for hand runs"
        );
        // SIFT1M is the case where the two agree, which is why the stem rule
        // survived as long as it did.
        assert_eq!(
            dataset_name("", Path::new("/d/sift1m/sift1m.fbin")),
            "sift1m"
        );
    }
}
