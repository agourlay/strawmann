//! The reads that check one operation on a live collection.
use super::failure::{Phase, Violation, invariant};
use super::response::{
    check_approximate, check_facets, check_hits, check_row, check_schema, check_top,
};
use super::rpc::{Collection, Graph, id};
use super::state::{Change, Id, Kind, MissingQuery, Op, Predicate, Search, Space, State, Target};
use anyhow::{Context, Result, ensure};
use qdrant_client::qdrant as q;

impl Collection<'_> {
    async fn scroll(&self, state: &State, pred: Option<&Predicate>, page: u8) -> Result<()> {
        let mut rows = state.selected(pred);
        // Even slots encode numbers. UUID slots follow the numbers.
        rows.sort_by_key(|r| (r.id % 2, r.id));
        let mut request = self.requests().scroll(pred, page);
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
        let scores = search.scores(state, self.metric);
        check_hits(self.metric, state, search, scores, hits)
    }

    async fn query_batch(
        &self,
        state: &State,
        searches: &[Search],
        missing: Option<MissingQuery>,
    ) -> Result<()> {
        let request = self.requests().query_batch(searches);
        let results = if let Some(m) = missing {
            super::batch::with_missing(self.client, self.name, request.query_points, m).await?
        } else {
            self.client
                .query_batch(request)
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
            .facet(self.requests().facet(pred, limit))
            .await?
            .hits;
        check_facets(state, pred, limit, &hits)
    }

    async fn count(&self, state: &State, pred: Option<&Predicate>) -> Result<()> {
        let count = self
            .client
            .count(self.requests().count(pred))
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
        let request =
            self.requests()
                .get(key, missing, space)
                .with_payload(q::PayloadIncludeSelector {
                    fields: vec!["tag".into()],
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
        expected.payload.fields.clear();
        expected.vectors.retain(|s, _| *s == space);
        check_row(&expected, records.pop().unwrap(), self.metric, self.storage)
    }

    pub(super) async fn check_mutation(&self, state: &State, op: &Op) -> Result<()> {
        // A delete of a missing point succeeds. Payload and vector edits
        // by ID require an existing point, even when the edit is empty.
        let expected_error = if op.kind() == Kind::Refused {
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
                        .context(super::failure::StatusMismatch(code, actual))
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
        match op.kind() {
            Kind::Rows | Kind::Refused | Kind::Schema | Kind::Segments => {
                self.check_mutation(state, op).await?;
            }
            Kind::Read | Kind::Rebuild | Kind::Restart => {}
            Kind::Dispatch => unreachable!("dispatch handled by runner"),
        }
        if matches!(op, Op::Optimize) {
            self.settle(state).await?;
        }
        self.observe(state, op).await
    }

    /// Everything `check` reads, without sending a mutation again.
    pub(super) async fn observe(&self, state: &State, op: &Op) -> Result<()> {
        match op {
            Op::Order(order) => self.check_order(state, order).await,
            Op::Rerank { prefetch, rescore } => self
                .check_rerank(state, prefetch, rescore)
                .await
                .context(Phase::Rerank),
            Op::Rebuild { probes } => self.check_rebuild(state, probes).await,
            Op::Search(search) => {
                let hits = self
                    .client
                    .query(self.requests().query(search))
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
                let scores = search.scores(state, self.metric);
                // The walk is as wide as the collection, so all it may miss
                // is what a filter or a coarser code hides from it. Qdrant
                // reads a segment's old codes until it has rebuilt it.
                let walks = matches!(self.graph, Some(Graph::Strawmann));
                if walks && search.filter.is_none() && !state.storage.quantized() {
                    let limit = search.limit.into();
                    check_top(self.metric, scores, 0, limit, &hits)
                        .map(drop)
                        .context(Phase::Search)
                } else {
                    let full = self.graph.is_none() || search.filter.is_none();
                    check_approximate(self.metric, scores, search, full, &hits)
                        .context(Phase::Search)
                }
            }
            Op::Groups(groups) => self.check_groups(state, groups).await,
            Op::Formula(formula) => self.check_formula(state, formula).await,
            Op::Recommend(recommend) => self.check_recommend(state, recommend).await,
            Op::Raw(raw) => self.check_raw(state, raw).await,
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
            Op::Dispatch(_)
            | Op::Write { .. }
            | Op::Batch { .. }
            | Op::Modify { .. }
            | Op::Vector { .. }
            | Op::RejectBatch { .. }
            | Op::Reject { .. } => self.post_write(state).await,
            // A restart reads back everything acknowledged before the crash.
            Op::RankIndex { .. }
            | Op::Index { .. }
            | Op::FieldIndex { .. }
            | Op::Optimize
            | Op::Quantize { .. }
            | Op::Aux { .. }
            | Op::Restart => {
                self.post_write(state).await?;
                self.count(state, None).await.context(Phase::Count)?;
                self.schema(state).await.context(Phase::Schema)
            }
        }
    }

    /// Wait for running optimizations to finish, reading every row and the
    /// count on each poll: those reads overlap the optimizer swapping
    /// segments, where an engine is most likely to misreport. Qdrant can report
    /// green for a moment before it starts what an update scheduled, so the
    /// first look comes after a pause. A missed optimization weakens coverage,
    /// not the checks: reads must hold whatever the segments.
    pub(super) async fn settle(&self, state: &State) -> Result<()> {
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
                "collection not green after 30 s: {status}"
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
