//! The text layout's files (`datasets.py convert-beir`), and their checksums.

use anyhow::Context;
use std::path::Path;

/// FNV-1a 64 over a file's bytes, the hash `oracle::checksum_f32` uses: a
/// truth names the exact corpus and query files it was computed from (§4.3).
pub(super) fn checksum_bytes(data: &[u8]) -> u64 {
    let mut h = crate::oracle::Fnv1a::new();
    h.write(data);
    h.finish()
}

/// One line of `corpus.jsonl`: a point's field values. The line number is the
/// point id (§4.3: ids are row indices); the line's source `id` is for people.
#[derive(serde::Deserialize)]
struct CorpusLine {
    values: Vec<String>,
}

/// `corpus.jsonl`, in row order, and its checksum.
pub fn read_corpus(path: &Path) -> anyhow::Result<(Vec<Vec<String>>, u64)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text =
        std::str::from_utf8(&bytes).with_context(|| format!("{} is not UTF-8", path.display()))?;
    let docs = text
        .lines()
        .enumerate()
        .map(|(row, line)| {
            serde_json::from_str::<CorpusLine>(line)
                .map(|l| l.values)
                .with_context(|| format!("{}: line {}", path.display(), row + 1))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok((docs, checksum_bytes(&bytes)))
}

/// `queries.txt`, one query per line, every line kept (a blank one is a query
/// that matches nothing), and its checksum. A file with no line is refused:
/// every check over no query passes.
pub fn read_queries(path: &Path) -> anyhow::Result<(Vec<String>, u64)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text =
        std::str::from_utf8(&bytes).with_context(|| format!("{} is not UTF-8", path.display()))?;
    anyhow::ensure!(!text.is_empty(), "{} holds no query", path.display());
    Ok((
        text.lines().map(str::to_string).collect(),
        checksum_bytes(&bytes),
    ))
}

/// `qrels.tsv` (`query row, point row, grade` per line, `convert-beir`'s
/// layout), and its checksum.
pub fn read_qrels(path: &Path) -> anyhow::Result<(Vec<crate::relevance::Qrel>, u64)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text =
        std::str::from_utf8(&bytes).with_context(|| format!("{} is not UTF-8", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(
            cols.len() == 3,
            "{}: line {} is not query\tpoint\tgrade",
            path.display(),
            i + 1
        );
        let parse = || -> anyhow::Result<crate::relevance::Qrel> {
            Ok(crate::relevance::Qrel {
                query: cols[0].parse()?,
                doc: cols[1].parse()?,
                grade: cols[2].parse()?,
            })
        };
        out.push(parse().with_context(|| format!("{}: line {}", path.display(), i + 1))?);
    }
    Ok((out, checksum_bytes(&bytes)))
}
