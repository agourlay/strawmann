//! Compare complete pages, including cursor boundaries, and check exact top-k
//! without requiring any particular order among points tied at the cutoff.
use super::rpc::{Collection, filter, id};
use super::runner::{Phase, Violation};
use super::state::{
    Change, Id, Layout, Metric, MissingQuery, Op, Predicate, Row, Search, Space, State, Storage,
    Target, Vector,
};
use anyhow::{Context, Result, ensure};
use qdrant_client::qdrant as q;

macro_rules! invariant {
    ($name:literal,$condition:expr,$($msg:tt)*) => {
        if !$condition {
            return Err(anyhow::anyhow!($($msg)*).context(Violation($name)));
        }
    };
}

pub(super) use invariant;

// Integer dot products and sparse values are exact. Allow rounding only
// where the metric requires normalization or a square root.
fn close(metric: Metric, a: f32, b: f32) -> bool {
    let tolerance = match metric {
        Metric::Dot | Metric::Manhattan => 0.0,
        Metric::Euclid => f32::EPSILON,
        Metric::Cosine => 4.0 * f32::EPSILON,
    };
    a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance * a.abs().max(1.0)
}

fn check_vector(
    expected: Vector,
    got: q::vector_output::Vector,
    metric: Metric,
    storage: Storage,
) -> bool {
    use q::vector_output::Vector as Output;
    let dense = |v, data: &[f32]| {
        data.len() == 3
            && storage
                .components(metric, v)
                .into_iter()
                .zip(data)
                .all(|(e, a)| close(metric, e, *a))
    };
    match (expected, got) {
        (Vector::Dense(v), Output::Dense(d)) => dense(v, &d.data),
        (Vector::Sparse { indices, values }, Output::Sparse(s)) => {
            s.indices == indices && s.values == values.map(f32::from)
        }
        (Vector::Multi(rows), Output::MultiDense(m)) => {
            m.vectors.len() == rows.len()
                && rows
                    .into_iter()
                    .zip(m.vectors)
                    .all(|(row, d)| dense(row, &d.data))
        }
        _ => false,
    }
}

// Decode responses without calling the write-side point or payload encoders.
pub(super) fn check_row(
    row: &Row,
    got: q::RetrievedPoint,
    metric: Metric,
    storage: Storage,
) -> Result<()> {
    let key = row.id;
    let mut fields = got.payload;
    let take = |v: Option<q::Value>| v.map(|v| v.kind);
    let tag = take(fields.remove("tag"));
    invariant!(
        "tag",
        tag == row
            .payload
            .tag
            .as_ref()
            .map(|t| Some(q::value::Kind::StringValue(t.clone()))),
        "payload tag: slot {key} expected {:?}, got {tag:?}",
        row.payload.tag
    );
    let rank = take(fields.remove("rank"));
    invariant!(
        "rank",
        rank == row
            .payload
            .rank
            .map(|n| Some(q::value::Kind::IntegerValue(n.into()))),
        "payload rank: slot {key} expected {:?}, got {rank:?}",
        row.payload.rank
    );
    let meta = fields.remove("meta").map(q::Value::into_json);
    invariant!(
        "offers",
        meta == row
            .payload
            .offers
            .as_ref()
            .map(|offers| serde_json::json!({"offers":offers})),
        "payload offers: slot {key} got {meta:?}"
    );
    invariant!(
        "extra payload",
        fields.is_empty(),
        "slot {key} got {fields:?}"
    );
    let mut vectors = match got.vectors.and_then(|v| v.vectors_options) {
        Some(q::vectors_output::VectorsOptions::Vectors(m)) => m.vectors,
        None if row.vectors.is_empty() => return Ok(()),
        other => {
            return Err(
                anyhow::anyhow!("slot {key} expected named vectors, got {other:?}")
                    .context(Violation("vector shape")),
            );
        }
    };
    for (space, value) in &row.vectors {
        let v = vectors
            .remove(space.name())
            .with_context(|| format!("slot {key} {space:?}"))
            .context(Violation("missing vector"))?;
        let got = v.into_vector();
        invariant!(
            "vector value",
            check_vector(
                *value,
                got.clone(),
                metric,
                if *space == Space::Main {
                    storage
                } else {
                    Storage::Float32
                }
            ),
            "slot {key} {space:?} expected {value:?}, got {got:?}"
        );
    }
    invariant!(
        "extra vector",
        vectors.is_empty(),
        "slot {key} got {vectors:?}"
    );
    Ok(())
}

pub(super) fn check_top(
    metric: Metric,
    mut scores: Vec<(Id, f32)>,
    offset: usize,
    limit: usize,
    got: &[q::ScoredPoint],
) -> Result<Vec<Id>> {
    scores.sort_by(|a, b| {
        if metric.higher_is_better() {
            b.1.total_cmp(&a.1)
        } else {
            a.1.total_cmp(&b.1)
        }
    });
    let count = scores.len().saturating_sub(offset).min(limit);
    invariant!(
        "query length",
        got.len() == count,
        "expected {count}, got {}",
        got.len()
    );
    let mut seen = std::collections::BTreeSet::new();
    let mut keys = Vec::with_capacity(count);
    for (rank, hit) in got.iter().enumerate() {
        let rank = rank + offset;
        let (key, score) = scores
            .iter()
            .find(|(k, _)| Some(id(*k)) == hit.id)
            .with_context(|| format!("rank {rank} got {:?}", hit.id))
            .context(Violation("ineligible hit"))?;
        keys.push(*key);
        invariant!("duplicate hit", seen.insert(*key), "slot {key}");
        invariant!(
            "query rank",
            *score == scores[rank].1
                || (metric == Metric::Cosine && close(metric, *score, scores[rank].1)),
            "rank {rank} expected {}, got slot {key} (model score {score}, returned {})",
            scores[rank].1,
            hit.score
        );
        invariant!(
            "query score",
            close(metric, *score, hit.score),
            "slot {key} expected {score}, got {}",
            hit.score
        );
    }
    Ok(keys)
}

/// Approximate results may prefer the wrong eligible rows, but whatever they
/// return must be eligible (live, matching filter and threshold), carry the
/// model's score, appear once and come in score order. The page is full: the
/// histories disable the graph (`m: 0`), so a scan always finds enough
/// candidates. Only a threshold may shorten it, as it applies to candidates.
pub(super) fn check_approximate(
    metric: Metric,
    scores: Vec<(Id, f32)>,
    search: &Search,
    got: &[q::ScoredPoint],
) -> Result<()> {
    let full = scores.len().min(search.limit.into());
    invariant!(
        "query length",
        got.len() == full || (search.threshold.is_some() && got.len() < full),
        "expected {full}, got {} (threshold {:?})",
        got.len(),
        search.threshold
    );
    let mut seen = std::collections::BTreeSet::new();
    for (rank, hit) in got.iter().enumerate() {
        let (key, score) = scores
            .iter()
            .find(|(k, _)| Some(id(*k)) == hit.id)
            .with_context(|| format!("rank {rank} got {:?}", hit.id))
            .context(Violation("ineligible hit"))?;
        invariant!("duplicate hit", seen.insert(*key), "slot {key}");
        invariant!(
            "query score",
            close(metric, *score, hit.score),
            "slot {key} expected {score}, got {}",
            hit.score
        );
    }
    let ordered = got.windows(2).all(|w| {
        if metric.higher_is_better() {
            w[0].score >= w[1].score
        } else {
            w[0].score <= w[1].score
        }
    });
    invariant!("query rank", ordered, "scores out of order: {got:?}");
    Ok(())
}

pub(super) fn check_facets(
    state: &State,
    pred: Option<&Predicate>,
    limit: u8,
    hits: &[q::FacetHit],
) -> Result<()> {
    let mut expected = state.facets(pred);
    let mut counts: Vec<_> = expected.values().copied().collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    counts.truncate(limit.into());
    invariant!(
        "facet length",
        hits.len() == counts.len(),
        "expected {counts:?}, got {hits:?}"
    );
    for (hit, count) in hits.iter().zip(counts) {
        let Some(q::facet_value::Variant::StringValue(tag)) =
            hit.value.as_ref().and_then(|v| v.variant.as_ref())
        else {
            return Err(
                anyhow::anyhow!("expected keyword, got {hit:?}").context(Violation("facet type"))
            );
        };
        invariant!(
            "facet count",
            hit.count == count && expected.remove(tag.as_str()) == Some(count),
            "expected a distinct tag with {count} points, got {hit:?}"
        );
    }
    Ok(())
}

impl Collection<'_> {
    async fn scroll(&self, state: &State, pred: Option<&Predicate>, page: u8) -> Result<()> {
        let mut rows = state.selected(pred);
        // Even slots encode numbers. UUID slots follow the numbers.
        rows.sort_by_key(|r| (r.id % 2, r.id));
        let mut request = q::ScrollPointsBuilder::new(self.name)
            .with_payload(true)
            .with_vectors(true)
            .limit(page.into());
        if let Some(f) = pred {
            request = request.filter(filter(f));
        }
        let mut rest = rows.as_slice();
        loop {
            let result = self.client.scroll(request.clone()).await?;
            let (expected, tail) = rest.split_at(rest.len().min(page.into()));
            let actual = &result.result;
            invariant!(
                "page length",
                actual.len() == expected.len(),
                "scroll length: expected {:?}, got {:?}",
                expected.iter().map(|r| r.id).collect::<Vec<_>>(),
                actual.iter().map(|r| &r.id).collect::<Vec<_>>()
            );
            for (p, r) in result.result.into_iter().zip(expected) {
                invariant!(
                    "page id",
                    p.id == Some(id(r.id)),
                    "scroll ID: expected slot {}, got {:?}",
                    r.id,
                    p.id
                );
                check_row(r, p, self.metric, self.storage)?;
            }
            let next = tail.first().map(|r| id(r.id));
            invariant!(
                "cursor",
                result.next_page_offset == next,
                "scroll cursor: expected {next:?}, got {:?}",
                result.next_page_offset
            );
            let Some(cursor) = next else { break };
            request = request.offset(cursor);
            rest = tail;
        }
        Ok(())
    }

    fn check_search(
        &self,
        state: &State,
        search: &Search,
        hits: Vec<q::ScoredPoint>,
    ) -> Result<()> {
        self.check_hits(state, search, search.scores(state, self.metric), hits)
    }

    pub(super) fn check_hits(
        &self,
        state: &State,
        search: &Search,
        scores: Vec<(Id, f32)>,
        hits: Vec<q::ScoredPoint>,
    ) -> Result<()> {
        check_hits(self.metric, state, search, scores, hits)
    }

    async fn query_batch(
        &self,
        state: &State,
        searches: &[Search],
        missing: Option<MissingQuery>,
    ) -> Result<()> {
        let queries = searches.iter().map(|search| self.query(search)).collect();
        let results = if let Some(m) = missing {
            super::batch::with_missing(
                self.client,
                self.name,
                queries,
                m.slot.into(),
                m.space.name(),
                id(m.id),
                m.kind,
            )
            .await?
        } else {
            self.client
                .query_batch(q::QueryBatchPoints {
                    collection_name: self.name.into(),
                    query_points: queries,
                    ..Default::default()
                })
                .await
                .context(Phase::QueryBatch)?
                .result
                .into_iter()
                .map(|r| r.result)
                .collect()
        };
        invariant!(
            "batch length",
            results.len() == searches.len(),
            "expected {}, got {}",
            searches.len(),
            results.len()
        );
        for (index, (search, result)) in searches.iter().zip(results).enumerate() {
            let index = index + usize::from(missing.is_some_and(|m| usize::from(m.slot) <= index));
            self.check_search(state, search, result)
                .context(Phase::BatchItem(index))?;
        }
        Ok(())
    }

    async fn facet(&self, state: &State, pred: Option<&Predicate>, limit: u8) -> Result<()> {
        let hits = self
            .client
            .facet(q::FacetCounts {
                collection_name: self.name.into(),
                key: "tag".into(),
                filter: pred.map(filter),
                limit: Some(limit.into()),
                exact: Some(true),
                ..Default::default()
            })
            .await?
            .hits;
        check_facets(state, pred, limit, &hits)
    }

    async fn count(&self, state: &State, pred: Option<&Predicate>) -> Result<()> {
        let mut req = q::CountPointsBuilder::new(self.name).exact(true);
        if let Some(f) = pred {
            req = req.filter(filter(f));
        }
        let count = self
            .client
            .count(req)
            .await?
            .result
            .context("missing count")?
            .count;
        let expected = state.selected(pred).len();
        invariant!(
            "count",
            count == expected as u64,
            "expected {expected}, got {count}"
        );
        Ok(())
    }

    async fn get(&self, state: &State, key: Id, missing: Id, space: Space) -> Result<()> {
        let request = q::GetPointsBuilder::new(self.name, [id(missing), id(key)])
            .with_payload(q::PayloadIncludeSelector {
                fields: vec!["tag".into()],
            })
            .with_vectors(q::VectorsSelector {
                names: vec![space.name().into()],
            });
        let mut records = self.client.get_points(request).await?.result;
        invariant!(
            "get membership",
            records.len() == 1 && records[0].id == Some(id(key)),
            "expected only slot {key}"
        );
        let mut expected = state.rows[&key].clone();
        expected.payload.rank = None;
        expected.payload.offers = None;
        expected.vectors.retain(|s, _| *s == space);
        check_row(&expected, records.pop().unwrap(), self.metric, self.storage)
    }

    pub(super) async fn check_mutation(&self, state: &State, op: &Op) -> Result<()> {
        // A delete of a missing point succeeds. Payload and vector edits
        // by ID require an existing point, even when the edit is empty.
        let expected_error = if matches!(op, Op::Reject { .. } | Op::RejectBatch { .. }) {
            Some(3) // INVALID_ARGUMENT
        } else if let Op::Modify {
            target: Target::Id(key),
            change,
        } = op
            && !matches!(change, Change::Delete)
            && !state.rows.contains_key(key)
        {
            Some(5) // NOT_FOUND
        } else {
            None
        };
        let result = self.mutate(op).await;
        if let Some(code) = expected_error {
            let actual = result
                .as_ref()
                .err()
                .and_then(|e| e.downcast_ref::<qdrant_client::QdrantError>())
                .and_then(crate::engine::grpc_status_code);
            if actual != Some(code) {
                return Err(
                    anyhow::anyhow!("expected gRPC {code} got {actual:?}: {result:?}")
                        .context(super::runner::StatusMismatch(code, actual))
                        .context(Phase::Mutation),
                );
            }
        } else {
            result.context(Phase::Mutation)?;
        }
        Ok(())
    }

    pub(super) async fn post_write(&self, state: &State) -> Result<()> {
        self.scroll(state, None, 32).await.context(Phase::PostWrite)
    }

    pub async fn check(&self, state: &State, op: &Op) -> Result<()> {
        match op {
            Op::Dispatch(_) => unreachable!("dispatch handled by runner"),
            Op::Order(order) => self.check_order(state, order).await,
            Op::Rerank { prefetch, rescore } => self
                .check_rerank(state, prefetch, rescore)
                .await
                .context(Phase::Rerank),
            Op::Rebuild { probes } => self.check_rebuild(state, probes).await,
            // Everything acknowledged before the crash is read back.
            Op::Restart => {
                self.post_write(state).await?;
                self.count(state, None).await.context(Phase::Count)?;
                self.schema(state).await.context(Phase::Schema)
            }
            Op::Search(search) => {
                let hits = self
                    .client
                    .query(self.query(search))
                    .await
                    .context(Phase::Search)?
                    .result;
                self.check_search(state, search, hits)
                    .context(Phase::Search)
            }
            Op::Approximate(search) => {
                let hits = self
                    .client
                    .query(self.requests().approximate(search))
                    .await
                    .context(Phase::Search)?
                    .result;
                check_approximate(
                    self.metric,
                    search.scores(state, self.metric),
                    search,
                    &hits,
                )
                .context(Phase::Search)
            }
            Op::QueryBatch { searches, missing } => {
                self.query_batch(state, searches, *missing).await
            }
            Op::Facet { filter, limit } => self
                .facet(state, filter.as_ref(), *limit)
                .await
                .context(Phase::Facet),
            Op::Get {
                id: key,
                missing,
                space,
            } => self
                .get(state, *key, *missing, *space)
                .await
                .context(Phase::Get),
            Op::Select { filter, page } => {
                self.count(state, Some(filter))
                    .await
                    .context(Phase::Count)?;
                self.scroll(state, Some(filter), *page)
                    .await
                    .context(Phase::Scroll)
            }
            Op::Write { .. }
            | Op::Batch { .. }
            | Op::Modify { .. }
            | Op::Vector { .. }
            | Op::RejectBatch { .. }
            | Op::Reject { .. }
            | Op::RankIndex { .. }
            | Op::Index { .. }
            | Op::Optimize
            | Op::Quantize { .. }
            | Op::Aux { .. } => {
                self.check_mutation(state, op).await?;
                if matches!(op, Op::Optimize) {
                    self.settle(state).await?;
                }
                self.post_write(state).await?;
                if matches!(
                    op,
                    Op::RankIndex { .. }
                        | Op::Index { .. }
                        | Op::Aux { .. }
                        | Op::Optimize
                        | Op::Quantize { .. }
                ) {
                    self.count(state, None).await.context(Phase::Count)?;
                    self.schema(state).await.context(Phase::Schema)?;
                }
                Ok(())
            }
        }
    }

    /// Wait for the optimizations Optimize starts to finish, reading every
    /// row and the count on each poll: those reads overlap the optimizer
    /// swapping segments, where an engine is most likely to misreport.
    async fn settle(&self, state: &State) -> Result<()> {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let Some(status) = self.busy().await? else {
                return Ok(());
            };
            self.post_write(state).await?;
            self.count(state, None).await.context(Phase::Count)?;
            ensure!(
                tokio::time::Instant::now() < deadline,
                "collection not green 30 s after optimize: {status}"
            );
        }
    }

    pub async fn schema(&self, state: &State) -> Result<()> {
        let info = self
            .client
            .collection_info(self.name)
            .await?
            .result
            .context("missing collection info")?;
        check_schema(self.metric, state, info)
    }
}

pub(super) fn check_schema(metric: Metric, state: &State, info: q::CollectionInfo) -> Result<()> {
    let params = info
        .config
        .and_then(|c| c.params)
        .context("missing collection params")?;
    let sparse = params.sparse_vectors_config.unwrap_or_default().map;
    invariant!(
        "sparse schema",
        sparse.len() == usize::from(state.active(Space::Sparse))
            && sparse.contains_key("sparse") == state.active(Space::Sparse),
        "unexpected names"
    );
    let Some(q::vectors_config::Config::ParamsMap(m)) =
        params.vectors_config.and_then(|c| c.config)
    else {
        anyhow::bail!("missing vector map")
    };
    invariant!(
        "schema size",
        m.map.len() == usize::from(state.active(Space::Main)) + usize::from(state.aux),
        "{:?}",
        m.map.keys()
    );
    for s in [Space::Main, Space::Aux] {
        let config = m.map.get(s.name());
        invariant!(
            "vector name",
            config.is_some() == state.active(s),
            "schema: unexpected presence for {s:?}"
        );
        if let Some(c) = config {
            let multi = s == Space::Main && state.layout == Layout::Multi;
            invariant!(
                "vector params",
                c.size == 3
                    && c.distance == metric.distance() as i32
                    && c.multivector_config.map(|v| v.comparator)
                        == multi.then_some(q::MultiVectorComparator::MaxSim as i32),
                "unexpected {s:?} config {c:?}"
            );
            let storage = if s == Space::Main {
                state.storage
            } else {
                Storage::Float32
            };
            invariant!(
                "vector storage",
                reports_storage(c, storage),
                "{s:?} expected {storage:?}, got datatype {:?} quantization {:?}",
                c.datatype,
                c.quantization_config
            );
        }
    }
    // Last: the ledger can excuse a stale index, and must not hide a wrong
    // vector config behind it.
    for (field, enabled, kind) in [
        ("tag", state.indexed, q::PayloadSchemaType::Keyword),
        ("rank", state.rank_index, q::PayloadSchemaType::Integer),
    ] {
        invariant!(
            "index schema",
            info.payload_schema.get(field).map(|p| p.data_type) == enabled.then_some(kind as i32),
            "expected {field} {kind:?}, enabled={enabled}, got {:?}",
            info.payload_schema
        );
    }
    invariant!(
        "extra indexes",
        info.payload_schema.len() == usize::from(state.indexed) + usize::from(state.rank_index),
        "got {:?}",
        info.payload_schema
    );
    Ok(())
}

/// Whether a vector's reported datatype and quantization are `storage`:
/// float32 may be reported as absent or default, and a runtime `Quantize`
/// to float32 must remove the quantization config.
pub(super) fn reports_storage(params: &q::VectorParams, storage: Storage) -> bool {
    use q::quantization_config::Quantization;
    let datatype = params
        .datatype
        .and_then(|d| q::Datatype::try_from(d).ok())
        .unwrap_or(q::Datatype::Default);
    let quantization = params
        .quantization_config
        .as_ref()
        .and_then(|c| c.quantization.as_ref());
    let float32 = matches!(datatype, q::Datatype::Default | q::Datatype::Float32);
    match storage {
        Storage::Float32 => float32 && quantization.is_none(),
        Storage::Float16 => datatype == q::Datatype::Float16 && quantization.is_none(),
        Storage::Uint8 => datatype == q::Datatype::Uint8 && quantization.is_none(),
        Storage::Scalar => float32 && matches!(quantization, Some(Quantization::Scalar(_))),
        Storage::Binary => float32 && matches!(quantization, Some(Quantization::Binary(_))),
    }
}

pub(super) fn check_hits(
    metric: Metric,
    state: &State,
    search: &Search,
    scores: Vec<(Id, f32)>,
    hits: Vec<q::ScoredPoint>,
) -> Result<()> {
    let keys = check_top(
        metric,
        scores,
        search.offset.into(),
        search.limit.into(),
        &hits,
    )?;
    for (key, hit) in keys.into_iter().zip(hits) {
        if search.with_data {
            check_row(
                &state.rows[&key],
                q::RetrievedPoint {
                    payload: hit.payload,
                    vectors: hit.vectors,
                    ..Default::default()
                },
                metric,
                state.storage,
            )?;
        } else {
            invariant!(
                "unexpected query data",
                hit.payload.is_empty() && hit.vectors.is_none(),
                "slot {key}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn response_checks_reject_wrong_types_shapes_and_unrequested_fields() {
        let row = Row {
            id: 0,
            vectors: Default::default(),
            payload: super::super::state::Payload {
                rank: Some(1),
                ..Default::default()
            },
        };
        let mut reply = q::RetrievedPoint::default();
        reply.payload.insert("rank".into(), 1.0_f64.into());
        assert!(check_row(&row, reply.clone(), Metric::Dot, Storage::Float32).is_err());
        reply.payload.insert("rank".into(), 1_i64.into());
        assert!(check_row(&row, reply.clone(), Metric::Dot, Storage::Float32).is_ok());
        reply.payload.insert("extra".into(), true.into());
        assert!(check_row(&row, reply, Metric::Dot, Storage::Float32).is_err());
        let dense = Vector::Dense([3, 4, 0]);
        for (data, ok) in [
            (vec![0.6, 0.8, 0.0], true),
            (vec![0.6, 0.8], false),
            (vec![3., 4., 0.], false),
        ] {
            let got = q::vector_output::Vector::Dense(q::DenseVector { data });
            assert_eq!(
                check_vector(dense, got, Metric::Cosine, Storage::Float32),
                ok
            );
        }
    }
    fn hit(key: Id, score: f32) -> q::ScoredPoint {
        q::ScoredPoint {
            id: Some(id(key)),
            score,
            ..Default::default()
        }
    }
    #[test]
    fn ties_allow_alternatives_but_not_duplicates_or_forged_scores() {
        let check = |got: [q::ScoredPoint; 2]| {
            check_top(
                Metric::Dot,
                vec![(0, 2.), (1, 2.), (2, 2.), (3, 1.)],
                0,
                2,
                &got,
            )
        };
        assert!(check([hit(2, 2.), hit(0, 2.)]).is_ok());
        assert!(check([hit(0, 2.), hit(0, 2.)]).is_err());
        assert!(check([hit(0, 2.), hit(3, 2.)]).is_err());
        assert!(check([hit(0, 2.), hit(1, f32::NAN)]).is_err());
    }

    #[test]
    fn approximate_pages_are_full_unless_a_threshold_cuts_them() {
        let check = |threshold, got: &[q::ScoredPoint]| {
            let search = Search {
                space: Space::Main,
                query: super::super::state::Input::Vector(Vector::Dense([1, 0, 0])),
                limit: 2,
                offset: 0,
                threshold,
                filter: None,
                with_data: false,
            };
            check_approximate(Metric::Dot, vec![(0, 3.), (1, 2.), (2, 1.)], &search, got).is_ok()
        };
        assert!(check(None, &[hit(1, 2.), hit(2, 1.)]), "a wrong neighbour");
        assert!(!check(None, &[]));
        assert!(!check(None, &[hit(0, 3.)]));
        assert!(!check(None, &[hit(0, 3.), hit(1, 2.), hit(2, 1.)]));
        assert!(check(Some(1), &[]));
        assert!(check(Some(1), &[hit(0, 3.)]));
    }

    #[test]
    fn offset_ties_allow_either_id_but_reject_rows_outside_the_window() {
        let check = |got| {
            check_top(
                Metric::Dot,
                vec![(0, 3.), (1, 2.), (2, 2.), (3, 1.)],
                2,
                1,
                &[got],
            )
        };
        assert!(check(hit(1, 2.)).is_ok());
        assert!(check(hit(2, 2.)).is_ok());
        assert!(check(hit(0, 3.)).is_err());
        assert!(check(hit(3, 1.)).is_err());
    }

    #[test]
    fn facets_reject_stale_zero_buckets_duplicates_and_forged_counts() {
        let mut state = State::default();
        for (key, tag) in ["a", "a", "b", "c"].into_iter().enumerate() {
            let id = key as Id;
            state.rows.insert(
                id,
                Row {
                    id,
                    vectors: Default::default(),
                    payload: super::super::state::Payload {
                        tag: Some(tag.into()),
                        ..Default::default()
                    },
                },
            );
        }
        let facet = |tag: &str, count| q::FacetHit {
            value: Some(q::FacetValue {
                variant: Some(q::facet_value::Variant::StringValue(tag.into())),
            }),
            count,
        };
        let check = |a, b| check_facets(&state, None, 2, &[a, b]);
        assert!(check(facet("a", 2), facet("c", 1)).is_ok());
        assert!(check(facet("b", 2), facet("a", 1)).is_err());
        assert!(check(facet("a", 2), facet("a", 1)).is_err());
        assert!(check(facet("c", 1), facet("a", 2)).is_err());
        assert!(
            check_facets(
                &state,
                None,
                4,
                &[
                    facet("a", 2),
                    facet("c", 1),
                    facet("b", 1),
                    facet("gone", 0)
                ]
            )
            .is_err()
        );
    }
}
