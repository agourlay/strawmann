//! The dataset's files: `tests.jsonl`, its neighbours as a `GroundTruth`, and
//! `payloads.jsonl`.

use super::*;

/// One line of `tests.jsonl`.
#[derive(Clone, Debug)]
pub struct TestRecord {
    /// 1-based, for messages that name the query.
    pub line: usize,
    pub query: Vec<f32>,
    pub conditions: Option<Conditions>,
    pub closest_ids: Vec<u32>,
    pub closest_scores: Vec<f64>,
}

/// The array under `key` in one test record, each element through `elem`:
/// refused, at `at()`, when the key holds no array or an element is not a
/// `what` (`"non-number"`, `"non-id"`).
fn array_of<T>(
    v: &Value,
    key: &str,
    what: &str,
    at: &dyn Fn() -> String,
    elem: impl Fn(&Value) -> Option<T>,
) -> anyhow::Result<Vec<T>> {
    v.get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("{}: no `{key}` array", at()))?
        .iter()
        .map(elem)
        .collect::<Option<_>>()
        .with_context(|| format!("{}: `{key}` holds a {what}", at()))
}

/// Read the first `limit` records (all when `None`).
///
/// Every refusal names the line and the query index, so a dataset that grows
/// a condition this reader cannot send stops the run at the query that
/// carries it.
pub fn read_tests(path: &Path, limit: Option<usize>) -> anyhow::Result<Vec<TestRecord>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
        if limit.is_some_and(|l| out.len() >= l) {
            break;
        }
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let at = || format!("{}:{} (query {})", path.display(), i + 1, out.len());
        let v: Value =
            serde_json::from_str(&line).with_context(|| format!("{}: not JSON", at()))?;
        let query: Vec<f32> = array_of(&v, "query", "non-number", &at, |x| {
            x.as_f64().map(|f| f as f32)
        })?;
        let conditions =
            parse_conditions(v.get("conditions")).map_err(|e| anyhow::anyhow!("{}: {e}", at()))?;
        let closest_ids: Vec<u32> = array_of(&v, "closest_ids", "non-id", &at, |x| {
            x.as_u64().and_then(|n| u32::try_from(n).ok())
        })?;
        let closest_scores: Vec<f64> =
            array_of(&v, "closest_scores", "non-number", &at, Value::as_f64)?;
        anyhow::ensure!(
            closest_ids.len() == closest_scores.len(),
            "{}: {} closest_ids and {} closest_scores",
            at(),
            closest_ids.len(),
            closest_scores.len()
        );
        out.push(TestRecord {
            line: i + 1,
            query,
            conditions,
            closest_ids,
            closest_scores,
        });
    }
    anyhow::ensure!(!out.is_empty(), "{}: no test records", path.display());
    let dim = out[0].query.len();
    if let Some(r) = out.iter().find(|r| r.query.len() != dim) {
        anyhow::bail!(
            "{}:{}: query is {}-dimensional and the first is {dim}",
            path.display(),
            r.line,
            r.query.len()
        );
    }
    Ok(out)
}

/// The shipped neighbours as a `GroundTruth` at depth `k`.
///
/// `k` is the sweep's `--limit`. A record with a condition may hold fewer
/// than `k` ids: its condition matches fewer points (h-and-m: 676 of 10,000
/// tests ship 1 to 9). Its row is padded with `NaN` scores and an id no base
/// row has, and scoring reads it at its own depth (`GroundTruth::depth`).
/// That reading needs a `k` the file reaches: past its longest list, a list the
/// file cut and one the condition ended look the same, so such a `k` is
/// refused. An unconditioned record shorter than `k` cannot say what its k-th
/// neighbour is and is refused. An id past the corpus is refused too: §4.3
/// makes ids row indices.
pub fn truth_from_tests(
    records: &[TestRecord],
    k: usize,
    metric: Metric,
    n_base: usize,
    base_checksum: u64,
) -> Result<GroundTruth, String> {
    if k == 0 {
        return Err("--limit 0 has no k-th neighbour to score against".into());
    }
    let shipped = records.iter().map(|r| r.closest_ids.len()).max();
    let shipped = shipped.unwrap_or(0);
    if k > shipped {
        return Err(format!(
            "no query read ships more than {shipped} closest_ids and --limit is {k}: \
             the truth cannot be deeper than the dataset's"
        ));
    }
    let dim = records.first().map_or(0, |r| r.query.len());
    let mut ids = Vec::with_capacity(records.len() * k);
    let mut scores = Vec::with_capacity(records.len() * k);
    let mut queries = Vec::with_capacity(records.len() * dim);
    for (qi, r) in records.iter().enumerate() {
        if r.closest_ids.len() < k && r.conditions.is_none() {
            return Err(format!(
                "query {qi} (line {}) ships {} closest_ids and --limit is {k}: \
                 the truth cannot be deeper than the dataset's",
                r.line,
                r.closest_ids.len()
            ));
        }
        let have = r.closest_ids.len().min(k);
        if let Some(&bad) = r.closest_ids[..have]
            .iter()
            .find(|&&id| id as usize >= n_base)
        {
            return Err(format!(
                "query {qi} (line {}) names neighbour {bad}, past the corpus of {n_base} (§4.3)",
                r.line
            ));
        }
        ids.extend_from_slice(&r.closest_ids[..have]);
        scores.extend_from_slice(&r.closest_scores[..have]);
        ids.extend(std::iter::repeat_n(u32::MAX, k - have));
        scores.extend(std::iter::repeat_n(f64::NAN, k - have));
        queries.extend_from_slice(&r.query);
    }
    Ok(GroundTruth {
        metric,
        n_base,
        n_queries: records.len(),
        dim,
        k,
        ids,
        scores,
        base_checksum,
        query_checksum: oracle::checksum_f32(&queries),
        condition: Some(DATASET_CONDITION.to_string()),
        // Per query, and the file does not say: each condition matches its
        // own set. A row shorter than `k` carries its depth in its NaN pad.
        n_matching: None,
    })
}

/// Refuse shipped scores that are not this metric's scores.
///
/// The tie clause compares the oracle's fp64 score of a returned point with
/// the shipped k-th score, so the two must be the same quantity. A file of
/// distances judged as similarities would make every tie a miss, or worse,
/// every near miss a tie. The bound is three orders above the fp32 kernel
/// noise `docs/tolerance.md` measures (2.4e-7 at cosine 512 and 2048) and
/// far below any change of convention, such as `1 - cos`.
pub fn check_shipped_scores(
    records: &[TestRecord],
    k: usize,
    rescore: impl Fn(usize, u32) -> Option<f64>,
) -> Result<(), String> {
    for (qi, r) in records.iter().enumerate() {
        for (&id, &shipped) in r.closest_ids.iter().zip(&r.closest_scores).take(k) {
            let Some(ours) = rescore(qi, id) else {
                return Err(format!(
                    "query {qi} (line {}): id {id} is not a base row",
                    r.line
                ));
            };
            if (ours - shipped).abs() > 1e-3 * shipped.abs().max(1.0) {
                return Err(format!(
                    "query {qi} (line {}): id {id} ships score {shipped} and the oracle \
                     scores it {ours}; the file's scores are not this metric's",
                    r.line
                ));
            }
        }
    }
    Ok(())
}

/// `payloads.jsonl`, one object per row in row order (§4.3: id = row index).
/// Blank lines may only end the file: one between rows was skipped, and every
/// row after it took the id of the row before.
pub fn read_payloads(path: &Path) -> anyhow::Result<Vec<Value>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut out = Vec::new();
    let mut blank: Option<usize> = None;
    for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            blank.get_or_insert(i + 1);
            continue;
        }
        if let Some(b) = blank {
            anyhow::bail!(
                "{}:{b}: a blank line between rows would shift every later row's id",
                path.display()
            );
        }
        out.push(
            serde_json::from_str(&line)
                .with_context(|| format!("{}:{}: not JSON", path.display(), i + 1))?,
        );
    }
    Ok(out)
}
